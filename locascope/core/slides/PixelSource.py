'''Where `SlideReader` gets its pixels from a slide.

    pixels = pixels_for(slide, cache_bytes)
    rgb    = pixels.rgb((x0, y0), level, (w, h))        # level-0 origin, level px

Two sources answer the same call with the same pixels:

    DirectPixels      the slide's own `read_region_rgb`, nothing kept
    BlockCachePixels  the same pixels, the decoded blocks kept in an LRU

WHY A BLOCK CAN BE CUT OUT OF A READ
-------------------------------------
openslide paints every stored tile onto the output with a translation. When the
read's origin is a whole pixel of the level (an integer downsample, and a
level-0 origin that is a multiple of it) the translation is a whole number of
pixels, so the pixels are copied and the value of an absolute level pixel does
not depend on which rectangle was asked for. `read_region_rgb` composites what
is transparent onto the background colour, which is per pixel as well. So a
rectangle on the level's pixel grid is a set of blocks, each read once.

WHY A REQUEST OFF THE GRID IS REUSED WHOLE
-------------------------------------------
A level coordinate is `x / ds` with its fraction kept (a 4.0001 level is not on
whole pixels), so another origin is another sub-pixel phase and different
pixels. Only the identical `(origin, level, size)` request is the same read.

Pure IO, no imports from the rest of the project besides `ReadGeometry`:
`SlideReader` depends on this, so this cannot depend on it.
'''
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Dict, List, Optional, Protocol, Tuple

import numpy as np

from locascope.core.slides.ReadGeometry import integer_downsample

if TYPE_CHECKING:
    from locascope.core.slides.SafeSlide import SafeSlide

Location = Tuple[int, int]
Size = Tuple[int, int]
#: (level, block column, block row)
BlockKey = Tuple[int, int, int]
#: ('rect', level, x0, y0, w, h): a whole request kept as it was asked
RectKey = Tuple[str, int, int, int, int, int]

#: block side when the slide does not say its tile size
DEFAULT_BLOCK: int = 256


class PixelSource(Protocol):
    """What `SlideReader` needs of a pixel source."""

    def rgb(self, location: Location, level: int, size: Size) -> np.ndarray:
        """`size` level px at `level`, from level-0 `location`: a new array."""
        ...

    def stats(self) -> Dict[str, int]:
        """What the source counted; empty when it counts nothing."""
        ...


class DirectPixels:
    """The slide's own `read_region_rgb`, nothing kept."""

    def __init__(self, slide: 'SafeSlide') -> None:
        self.slide: 'SafeSlide' = slide

    def rgb(self, location: Location, level: int, size: Size) -> np.ndarray:
        return self.slide.read_region_rgb(location, level, size)

    def stats(self) -> Dict[str, int]:
        return {}


def consecutive_runs(xs: List[int]) -> List[List[int]]:
    """Sorted `xs` split where they stop being consecutive:
    [1, 2, 3, 5] -> [[1, 2, 3], [5]]."""
    runs: List[List[int]] = []
    for x in xs:
        if runs and x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    return runs


class BlockCachePixels:
    """The same pixels as `DirectPixels`; decoded blocks kept in an LRU of
    `cache_bytes`. Thread-safe: the threads of stage 3 share one instance."""

    def __init__(self, slide: 'SafeSlide', cache_bytes: int) -> None:
        self.slide: 'SafeSlide' = slide
        self.cache_bytes: int = int(cache_bytes)
        # BlockKey or RectKey -> uint8 HxWx3, read-only
        self._lru: 'OrderedDict[Tuple, np.ndarray]' = OrderedDict()
        self._bytes: int = 0
        self._lock: threading.Lock = threading.Lock()
        self._block_wh: Dict[int, Tuple[int, int]] = {}
        self.counts: Dict[str, int] = dict(block_hits=0, block_misses=0, rect_hits=0,
                                           rect_misses=0, fallbacks=0, peak_bytes=0)

    def block_wh(self, level: int) -> Tuple[int, int]:
        """The slide's stored tile size at `level` (openslide.level[N].tile-width
        and -height), DEFAULT_BLOCK when it does not say: a block on the stored
        tile grid decodes each tile once."""
        if level not in self._block_wh:
            props = self.slide.properties
            w: int = int(props.get(f'openslide.level[{level}].tile-width', DEFAULT_BLOCK))
            h: int = int(props.get(f'openslide.level[{level}].tile-height', DEFAULT_BLOCK))
            self._block_wh[level] = (max(1, w), max(1, h))
        return self._block_wh[level]

    def on_grid(self, location: Location, level: int) -> Optional[Location]:
        """(lx, ly), the level px of `location`, when it is a whole level px of
        an integer-ds level; else None."""
        ds: float = float(self.slide.level_downsamples[level])
        if not integer_downsample(ds):
            return None
        k: int = int(round(ds))
        x: int = int(location[0])
        y: int = int(location[1])
        if x % k or y % k:
            return None
        return x // k, y // k

    def rgb(self, location: Location, level: int, size: Size) -> np.ndarray:
        at: Optional[Location] = self.on_grid(location, level)
        if at is None:
            return self._rect(location, level, size)
        return self._blocks(at, level, size, location)

    # -- whole requests (off the grid) --

    def _rect(self, location: Location, level: int, size: Size) -> np.ndarray:
        key: RectKey = ('rect', int(level), int(location[0]), int(location[1]),
                        int(size[0]), int(size[1]))
        got: Optional[np.ndarray] = self._get(key)
        if got is not None:
            self._count(rect_hits=1)
            return got.copy()
        reopens0: int = self.slide.reopens
        img: np.ndarray = self.slide.read_region_rgb(location, level, size)
        self._count(rect_misses=1)
        if self.slide.reopens == reopens0:
            self._put(key, img)
        return img

    # -- block requests (on the grid) --

    def _blocks(self, at: Location, level: int, size: Size, location: Location) -> np.ndarray:
        lx, ly = at
        w: int = int(size[0])
        h: int = int(size[1])
        bw, bh = self.block_wh(level)
        k: int = int(round(float(self.slide.level_downsamples[level])))
        cols: range = range(lx // bw, (lx + w - 1) // bw + 1)
        rows: range = range(ly // bh, (ly + h - 1) // bh + 1)
        have: Dict[Tuple[int, int], np.ndarray] = {}
        missing_by_row: Dict[int, List[int]] = {}
        for by in rows:
            for bx in cols:
                cached: Optional[np.ndarray] = self._get((level, bx, by))
                if cached is None:
                    missing_by_row.setdefault(by, []).append(bx)
                else:
                    have[(bx, by)] = cached
        n_hit: int = len(have)
        n_miss: int = sum(len(v) for v in missing_by_row.values())
        reopens0: int = self.slide.reopens
        fresh: Dict[Tuple[int, int], np.ndarray] = {}
        for by, bxs in missing_by_row.items():
            for run in consecutive_runs(bxs):
                a: int = run[0]
                b: int = run[-1]
                img: np.ndarray = self.slide.read_region_rgb(
                    (a * bw * k, by * bh * k), level, ((b - a + 1) * bw, bh))
                if self.slide.reopens != reopens0:
                    # a hole was healed: this read is not cached and is made as it was asked
                    self._count(fallbacks=1)
                    return self.slide.read_region_rgb(location, level, size)
                for bx in run:
                    fresh[(bx, by)] = img[:, (bx - a) * bw:(bx - a + 1) * bw]
        for (bx, by), blk in fresh.items():
            self._put((level, bx, by), blk)
        have.update(fresh)
        self._count(block_hits=n_hit, block_misses=n_miss)
        out: np.ndarray = np.empty((h, w, 3), np.uint8)
        for (bx, by), blk in have.items():
            # the block's level rect intersected with the requested one
            x0: int = max(lx, bx * bw)
            x1: int = min(lx + w, (bx + 1) * bw)
            y0: int = max(ly, by * bh)
            y1: int = min(ly + h, (by + 1) * bh)
            out[y0 - ly:y1 - ly, x0 - lx:x1 - lx] = \
                blk[y0 - by * bh:y1 - by * bh, x0 - bx * bw:x1 - bx * bw]
        return out

    # -- the LRU --

    def _count(self, **add: int) -> None:
        with self._lock:
            for name, n in add.items():
                self.counts[name] += n

    def _get(self, key: Tuple) -> Optional[np.ndarray]:
        with self._lock:
            v: Optional[np.ndarray] = self._lru.get(key)
            if v is not None:
                self._lru.move_to_end(key)
            return v

    def _put(self, key: Tuple, arr: np.ndarray) -> None:
        """Keep a read-only copy, so neither the caller's array nor a view of
        a larger read can change what is kept; evict the least recent over the budget."""
        a: np.ndarray = np.ascontiguousarray(arr).copy()
        a.setflags(write=False)
        with self._lock:
            if key in self._lru:
                return
            self._lru[key] = a
            self._bytes += a.nbytes
            while self._bytes > self.cache_bytes and self._lru:
                _, old = self._lru.popitem(last=False)
                self._bytes -= old.nbytes
            self.counts['peak_bytes'] = max(self.counts['peak_bytes'], self._bytes)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.counts, bytes=self._bytes, entries=len(self._lru))


#: the pixel sources by name; `pixels_for` is the one place that picks
PIXEL_SOURCES: Dict[str, type] = {'direct': DirectPixels, 'blocks': BlockCachePixels}


def pixels_for(slide: 'SafeSlide', cache_bytes: int) -> PixelSource:
    """DirectPixels when `cache_bytes` is 0, else BlockCachePixels of that size."""
    if cache_bytes < 0:
        raise ValueError(f'cache_bytes must be >= 0, got {cache_bytes}')
    if cache_bytes == 0:
        return PIXEL_SOURCES['direct'](slide)
    return PIXEL_SOURCES['blocks'](slide, cache_bytes)
