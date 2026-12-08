"""One query's context: reading scan tiles, a query's photo and its geometry, and what is made of them in memory (`QueryContext`). No domain and no geometry is named here."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from locascope.core.slides.AccessDatasets import photos_of
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.slides.SlideReader import WORKER_KINDS, SlideReader

from ExpAndVisualization.core.contract import TILE, Condition
from ExpAndVisualization.core.slides.photos import BOX_MARGIN, PhotoGeometry, photo_geometry
from ExpAndVisualization.core.slides.reading import tile_at

DATASET: str = 'ki67_with_photo'       # the Ki67 sets' dataset; readers take the set's own (`EvalSet.slide_dataset` / `.photos`)
READ_WORKERS: int = 12
QUERY_WORKERS_MAX: int = 8             # threads that make queries: each holds one photo's geometry (the photo, its box, the photo on the box), so memory bounds them, not the cpus
WSI_COVER: float = 0.999                   # a wsi / simulated image needs the scan to cover at least this share of the photo
SEED: int = 0                              # the simulators' draws: `seed_of(SEED, qid, k, j)`; the native FoVs' `photo_rng(SEED, qid, k, j, ...)`


# ----------------------------------------------------------------------------------------------------------------------------------
# reading scan tiles
# ----------------------------------------------------------------------------------------------------------------------------------

def read_tiles(reader: SlideReader, topleft: np.ndarray, level: int, ds: float, size: int, workers: int = READ_WORKERS, chunk: int = 2048
               ) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """The scan tiles whose top-left is `topleft` float [n, 2] (y, x; px of the level), in chunks: `(start, tiles uint8 [m, size, size, 3], ok bool [m])`. A tile that
    runs off the slide is zeros with ok False. Each thread reads through its own handle (a handle is not shared between threads). The level-0 position is
    `round(x * ds)`, as `reading.tile_at` rounds it."""
    local: threading.local = threading.local()

    def one(yx: Tuple[float, float]) -> Optional[np.ndarray]:
        if not hasattr(local, 'reader'):
            local.reader = SlideReader(reader.slide.sibling())
        return local.reader.read(int(round(float(yx[1]) * ds)), int(round(float(yx[0]) * ds)), ReadSpec(size, size), ds, level=level)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        start: int
        for start in range(0, len(topleft), chunk):
            got: List[Optional[np.ndarray]] = list(pool.map(one, [(float(a), float(b)) for a, b in topleft[start:start + chunk]]))
            tiles: np.ndarray = np.zeros((len(got), size, size, 3), dtype=np.uint8)
            ok: np.ndarray = np.zeros(len(got), dtype=bool)
            i: int
            t: Optional[np.ndarray]
            for i, t in enumerate(got):
                if t is not None:
                    tiles[i] = t
                    ok[i] = True
            yield start, tiles, ok


# ----------------------------------------------------------------------------------------------------------------------------------
# a query's photo and its geometry
# ----------------------------------------------------------------------------------------------------------------------------------

_PHOTO_FILES: Dict[Tuple[str, str], Dict[int, Path]] = {}


def photo_path(slide: str, index: int, photos: str) -> Path:
    """The file of photo `index` of `slide` in the dataset `photos`."""
    if (photos, slide) not in _PHOTO_FILES:
        _PHOTO_FILES[(photos, slide)] = dict(photos_of(slide, dataset=photos))
    return _PHOTO_FILES[(photos, slide)][index]


def h_of(q: pd.Series) -> np.ndarray:
    """The homography (photo px -> level-0 px) of a query row (`h00 .. h22`)."""
    return np.array([[q[f'h{i}{j}'] for j in range(3)] for i in range(3)], dtype=np.float64)


def load_geometry(q: pd.Series, reader: SlideReader, photos: str) -> PhotoGeometry:
    """The geometry of a query's photo (of the dataset `photos`) on the scan: the same call the evaluation set was built with (`photos.photo_geometry`)."""
    real: np.ndarray = cv2.cvtColor(cv2.imread(str(photo_path(str(q['slide']), int(q['index']), photos))), cv2.COLOR_BGR2RGB)
    h_l0: np.ndarray = h_of(q)
    mid: np.ndarray = h_l0 @ np.array([real.shape[1] / 2.0, real.shape[0] / 2.0, 1.0])
    geo: Optional[PhotoGeometry] = photo_geometry(real, h_l0, (float(mid[0] / mid[2]), float(mid[1] / mid[2])), reader, int(q['level']), float(q['ds']), BOX_MARGIN)
    if geo is None:
        raise RuntimeError(f"{q['qid']}: the photo's box does not read any more")
    return geo


@dataclass
class NativeFov:
    """A simulator's own FoV of one query and draw (`SimDomain.native`): the photo `Render` makes and develops as WinViT's training FoVs are made, placed so that the centre of its
    whole-tile grid stands on the query's place (the photo's own window / tile centre, `BenchCommon.query_grid_centre`)."""
    upright: np.ndarray        # uint8 [h, w, 3] turned upright by the draw's own rot_deg (`matching_rotation`); the angle jitter, the scale, the stage shift and the lens stay in it
    scale: float               # the draw's scale: sensor px a level px, the magnification of its tiles (a photo's raw tile has 1 / s)

    def grid_centre(self) -> Tuple[int, int]:
        """(y, x), px of `upright`, the centre of its whole-tile grid (the tiles are cut from its top-left, as `windows.cut_tiles` cuts them)."""
        return (self.upright.shape[0] // TILE) * TILE // 2, (self.upright.shape[1] // TILE) * TILE // 2

    def tile(self) -> np.ndarray:
        """The TILE px tile centred on the grid's centre: the place of the query."""
        y: int
        x: int
        y, x = self.grid_centre()
        return np.ascontiguousarray(self.upright[y - TILE // 2:y + TILE // 2, x - TILE // 2:x + TILE // 2])


@dataclass
class QueryContext:
    """One query: its row, the scan reader, the photo's geometry, and what was made of them (the images of the domains, the conditions of each domain, the scan tile, the
    native FoVs of the simulators)."""
    q: pd.Series
    reader: SlideReader
    geo: PhotoGeometry
    images: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    conds: Dict[str, Optional[Dict[str, Condition]]] = field(default_factory=dict)
    natives: Dict[str, Optional[NativeFov]] = field(default_factory=dict)
    scan: Optional[np.ndarray] = None

    def scan_tile(self) -> np.ndarray:
        """The positive scan tile, centred on the place (`reading.tile_at`)."""
        if self.scan is None:
            got: Optional[np.ndarray] = tile_at(self.reader, int(self.q['level']), float(self.q['ds']), float(self.q['cy']), float(self.q['cx']))
            if got is None:
                raise RuntimeError(f"{self.q['qid']}: the positive tile does not read")
            self.scan = got
        return self.scan

    def wsi_image(self) -> Optional[np.ndarray]:
        """The scan warped onto the photo's pixel grid by H^-1 (invH); None where the box covers under `WSI_COVER` of the photo."""
        if 'wsi' not in self.images:
            g: PhotoGeometry = self.geo
            h_img: int = g.real.shape[0]
            w_img: int = g.real.shape[1]
            box: Optional[np.ndarray] = self.reader.read(g.ox, g.oy, ReadSpec(g.bw, g.bh), g.ds, level=int(self.q['level']))
            inv: np.ndarray = np.linalg.inv(g.hb)
            cover: np.ndarray = cv2.warpPerspective(np.ones((g.bh, g.bw), np.uint8), inv, (w_img, h_img), flags=cv2.INTER_NEAREST)
            self.images['wsi'] = None if box is None or float(cover.mean()) < WSI_COVER else cv2.warpPerspective(box, inv, (w_img, h_img), flags=cv2.INTER_LINEAR)
        return self.images['wsi']


class QueryJobs:
    """The queries of one cell as a map-style dataset (what `SlideReader.WORKER_KINDS` reads): item i is `make` of query i's context. A thread works on its own shallow copy
    (`_by_threads`), which opens its own slide handle on first use: a handle is not shared between threads."""

    def __init__(self, qs: pd.DataFrame, slide: SafeSlide, make: Callable[[QueryContext], Any], photos: str) -> None:
        self.qs: pd.DataFrame = qs
        self.slide: SafeSlide = slide
        self.make: Callable[[QueryContext], Any] = make
        self.photos: str = photos
        self._reader: Optional[SlideReader] = None

    def __len__(self) -> int:
        return len(self.qs)

    def __getitem__(self, i: int) -> Any:
        if self._reader is None:
            self._reader = SlideReader(self.slide.sibling())
        q: pd.Series = self.qs.iloc[i]
        return self.make(QueryContext(q, self._reader, load_geometry(q, self._reader, self.photos)))      # the context is dropped here: only what `make` returns is kept


def each_query(qs: pd.DataFrame, reader: SlideReader, make: Callable[[QueryContext], Any], workers: int, photos: str) -> Iterator[Any]:
    """`make(context)` of every query of `qs`, in the order of `qs`, made on min(workers, QUERY_WORKERS_MAX) threads; at most 1 + 2 x threads results wait to be taken.
    Order and values do not depend on the threads: a query's pixels come from its own row, its draws from its own seed (`domains`), the simulator's noise from the shot's seed
    under a lock (`locascope.core.query_sim.device`)."""
    yield from WORKER_KINDS['threads'](QueryJobs(qs, reader.slide, make, photos), max(1, min(int(workers), QUERY_WORKERS_MAX)), None, None)
