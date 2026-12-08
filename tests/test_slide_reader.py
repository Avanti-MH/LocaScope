"""test_slide_reader -- SlideReader against the slide itself.

    python tests/test_slide_reader.py --wsi <path> [--level 1]

Run through `TESTS=readpath sbatch deploy/slurm/TestSuite.sh`. Needs a slide; no GPU, no model.

    read   one position. A native read is `read_region_rgb` of the same
           rectangle, untouched; a read off the slide is None; a forced level
           coarser than ds is refused; the output is the spec's shape
           (sensor + margin, or the bounding square); `stack='R'` is the ds 1
           read degraded; `read_samples` refuses a sample off the slide. The
           decoy for "untouched" is the same read one level px over.
    grid   `read_grid` against ONE `read_region_rgb` of the region, main
           tile (r, c) cut at (c*T, r*T), offset tile at (c*T + T/2,
           r*T + T/2). Blocks at an integer ds, one read per region
           otherwise; every tile must equal the reference's to the pixel. The decoy is the reference read one
           level px to the right: it must differ, or the region is blank glass.
    workers  `workers_kind='threads'` against 'processes', for `read_points` and `read_grid`: the same items, order, batches and pixels; an unknown kind is refused.
    scale  `native_scale`: each level, asked 0.04% off, gives back itself and
           its own downsample, which `level_of` maps to the same level; neither
           or both of mpp / ds is refused.
    blocks `SlideReader(cache_bytes=...)` against the same reads with no cache: every pixel equal -- rects on and off the level grid, repeated (hits), overlapping, at the canvas edge, from 8 threads at once, and under a budget smaller than one read (eviction).

The geometry is test_read_geometry.py.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))



import numpy as np                                               # noqa: E402

from locascope.core.slides.PixelSource import pixels_for                               # noqa: E402
from locascope.core.slides.ReadGeometry import ReadSpec, integer_downsample            # noqa: E402
from locascope.core.slides.SafeSlide import SafeSlide                                  # noqa: E402
from locascope.core.slides.SlideReader import SlideReader, degrade_resolution          # noqa: E402
from locascope.core.tiles.PatchingLib import region_grids                             # noqa: E402

TILE = 256
TEXTURE = 2.0       # the decoy's mean |diff| that says "not blank glass"
POSITIONS = [(fx, fy) for fy in (0.5, 0.35, 0.65, 0.2, 0.8)
             for fx in (0.5, 0.35, 0.65, 0.2, 0.8)]


def textured_positions(slide, rw: int, rh: int, n: int = 5) -> list:
    """Up to `n` (fx, fy) fractions of the slide where a region of rw x rh
    level-0 px holds the most edges, found on the smallest level. A MIRAX
    canvas is mostly blank around the tissue, so fixed positions can all
    miss it."""
    top = slide.level_count - 1
    ds = float(slide.level_downsamples[top])
    tw, th = slide.level_dimensions[top]
    grey = slide.read_region_rgb((0, 0), top, (tw, th)).astype(np.float32).mean(-1)
    edges = np.zeros_like(grey)
    edges[:, 1:] += np.abs(np.diff(grey, axis=1))
    edges[1:, :] += np.abs(np.diff(grey, axis=0))
    ww, wh = max(1, int(rw / ds)), max(1, int(rh / ds))
    if ww >= tw or wh >= th:
        return []
    integral = np.pad(edges, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    score = (integral[wh:, ww:] - integral[:-wh, ww:] - integral[wh:, :-ww]
             + integral[:-wh, :-ww])
    out = []
    for flat in np.argsort(score, axis=None)[::-1][:n * 50]:
        y, x = divmod(int(flat), score.shape[1])
        fx, fy = x / max(1, tw - ww), y / max(1, th - wh)
        if all(abs(fx - a) > 0.05 or abs(fy - b) > 0.05 for a, b in out):
            out.append((fx, fy))
        if len(out) == n:
            break
    return out


def _region(slide, ds, rw, rh):
    """A textured region of rw x rh level-0 px, and the decoy distance there."""
    w0, h0 = slide.dimensions
    for fx, fy in textured_positions(slide, rw, rh) + POSITIONS:
        region = SimpleNamespace(x=int(fx * (w0 - rw)), y=int(fy * (h0 - rh)),
                                 w=rw, h=rh)
        yield fx, fy, region


def _expect(failures, ok, what):
    print(f'  {"ok  " if ok else "FAIL"}  {what}', flush=True)
    if not ok:
        failures.append(what)


# ── read ─────────────────────────────────────────────────────────────────────

def run_read(slide, level) -> list:
    failures = []
    ds = float(slide.level_downsamples[level])
    reader = SlideReader(slide)
    spec = ReadSpec(TILE, TILE)
    for fx, fy, region in _region(slide, ds, int(TILE * ds), int(TILE * ds)):
        x, y = region.x, region.y
        native = reader.read(x, y, spec, ds)
        raw = slide.read_region_rgb((x, y), level, (TILE, TILE))
        shifted = slide.read_region_rgb((int(x + ds), y), level, (TILE, TILE))
        far = float(np.abs(raw.astype(np.int16) - shifted.astype(np.int16)).mean())
        if far >= TEXTURE:
            break
    print(f'  level {level} (ds {ds:g}) at ({fx:g}, {fy:g}); decoy |diff| {far:.2f}')
    _expect(failures, native is not None and np.array_equal(native, raw),
            'a native read is read_region_rgb of the same rectangle, untouched')
    _expect(failures, far >= TEXTURE, f'and the decoy one px over differs ({far:.2f})')
    wide = reader.read(x, y, ReadSpec(TILE, TILE // 2), ds, level=level)
    raw_wide = slide.read_region_rgb((x, y), level, (TILE, TILE // 2))
    _expect(failures, wide is not None and np.array_equal(wide, raw_wide),
            'a non-square native read at a forced level is read_region_rgb of '
            'the same rectangle (the plane segmenter reads this way)')
    # openslide's own consistency, measured not asserted: is a shorter read the
    # top of a taller one? The plane segmenter's tiled read assumes so.
    d = np.abs(raw_wide.astype(np.int16) - raw[:TILE // 2].astype(np.int16)).max(-1)
    rows = np.flatnonzero(d.any(1))
    print(f'  openslide {TILE}x{TILE // 2} vs top of {TILE}x{TILE}: '
          f'{int((d > 0).sum())} px differ, max {int(d.max())}, '
          f'mean |diff| {float(d.mean()):.3f}, rows '
          f'{(int(rows[0]), int(rows[-1])) if len(rows) else "none"}')

    w0, h0 = slide.dimensions
    _expect(failures, reader.read(w0 - 10, h0 - 10, spec, ds) is None,
            'a read off the slide is None')
    if level + 1 < slide.level_count:
        try:
            reader.read(x, y, spec, ds, level=level + 1)
            _expect(failures, False, 'a forced level coarser than ds is refused')
        except ValueError:
            _expect(failures, True, 'a forced level coarser than ds is refused')

    pad = reader.read(x, y, ReadSpec(TILE, TILE, margin_out=32), ds)
    rot = reader.plan(x, y, ReadSpec(TILE, TILE, rotates=True), ds)
    _expect(failures, pad is not None and pad.shape == (TILE + 64, TILE + 64, 3)
            and rot.out_wh[0] == rot.out_wh[1] > TILE,
            f'the output is the spec\'s shape: margin {None if pad is None else pad.shape[:2]}, '
            f'rotating square {rot.out_wh}')

    one = reader.read(x, y, spec, 1.0)
    r_read = reader.read(x, y, spec, 4.0, stack='R')
    _expect(failures, one is not None and r_read is not None
            and np.array_equal(r_read, degrade_resolution(one, 4.0, TILE)),
            "stack='R' is the ds 1 read, degraded")

    off = SimpleNamespace(meta=SimpleNamespace(slide='x', x=w0 - 10, y=h0 - 10,
                                               ds=ds, stack_kind='F'))
    try:
        reader.read_samples([off], spec)
        _expect(failures, False, 'read_samples refuses a sample off the slide')
    except RuntimeError:
        _expect(failures, True, 'read_samples refuses a sample off the slide')
    return failures


# ── grid ─────────────────────────────────────────────────────────────────────

def reference_tiles(slide, region, ds, level, grid, shift=0):
    """{(lattice, r, c): tile} from one whole-region read, cut the container's way."""
    size = (int(region.w / ds), int(region.h / ds))
    img = slide.read_region_rgb((int(region.x + shift * ds), int(region.y)), level, size)
    out = {}
    for lattice, off in (('main', 0), ('offset', TILE // 2)):
        rows, cols = grid.lattice_dims(lattice)
        for r in range(rows):
            for c in range(cols):
                y, x = r * TILE + off, c * TILE + off
                out[(lattice, r, c)] = img[y:y + TILE, x:x + TILE]
    return out


def run_grid(slide, level, workers) -> list:
    failures = []
    ds = float(slide.level_downsamples[level])
    # 5 x 7 main tiles: several blocks at block_rows=2, a short last block,
    # and an offset lattice of 4 x 6
    rw, rh = int(7 * TILE * ds), int(5 * TILE * ds)
    for fx, fy, region in _region(slide, ds, rw, rh):
        (grid,) = region_grids([region], ds=ds, level=level, tile_size=TILE,
                               overlap=True)
        ref = reference_tiles(slide, region, ds, level, grid)
        decoy = reference_tiles(slide, region, ds, level, grid, shift=1)
        far = float(np.mean([np.abs(decoy[k].astype(np.int16)
                                    - ref[k].astype(np.int16)).mean() for k in ref]))
        if far >= TEXTURE:
            break
    print(f'  level {level} (ds {ds:g}) region at ({fx:g}, {fy:g}), '
          f'{grid.lattice_dims("main")} main, {grid.lattice_dims("offset")} offset')
    got = {}
    read = SlideReader(slide, workers=workers).read_grid(
        [region], [grid], ds, tile=TILE, block_rows=2, level=level)
    for block in read:
        main, off = block.main.numpy(), block.offset.numpy()
        for i in range(block.main_rows):
            for c in range(block.cols):
                got[('main', block.row0 + i, c)] = main[i * block.cols + c]
        for i in range(block.offset_rows):
            for c in range(block.cols - 1):
                got[('offset', block.row0 + i, c)] = off[i * (block.cols - 1) + c]
    _expect(failures, set(got) == set(ref),
            f'every tile present: {len(got)} ({read.n_tiles} counted, '
            f'{len(ref)} in the reference)')
    diffs = [np.abs(got[k].astype(np.int16) - ref[k].astype(np.int16))
             for k in ref if k in got]
    worst = max(int(d.max()) for d in diffs) if diffs else -1
    how = 'one read per region' if read.one_read_per_region else 'blocks'
    _expect(failures, worst == 0,
            f'pixels equal to the whole-region read, max |diff| {worst} ({how})')
    _expect(failures, far >= TEXTURE, f'decoy: one pixel off differs by {far:.2f}')
    try:
        SlideReader(slide).read_grid([region], [grid], ds * 1.5, tile=TILE)
        _expect(failures, False, "a grid at a ds that is not a level's own is refused")
    except ValueError:
        _expect(failures, True, "a grid at a ds that is not a level's own is refused")
    return failures


# ── workers: threads read what processes read ───────────────────────────────

def run_workers(slide, level, workers) -> list:
    """`workers_kind='threads'` gives `read_points` and `read_grid` exactly what 'processes' gives: the same items, order, batches and pixels."""
    failures = []
    ds = float(slide.level_downsamples[level])
    rw, rh = int(7 * TILE * ds), int(5 * TILE * ds)
    _, _, region = next(_region(slide, ds, rw, rh))
    (grid,) = region_grids([region], ds=ds, level=level, tile_size=TILE, overlap=True)
    points = [(region.x + int(i * TILE * ds), region.y + int(j * TILE * ds)) for j in range(5) for i in range(7)]
    spec = ReadSpec(TILE, TILE)
    batches = {}
    for kind in ('processes', 'threads'):
        batches[kind] = [(img.numpy(), idx.numpy()) for img, idx in
                         SlideReader(slide, workers=workers).read_points(points, spec, ds, level=level, batch=8, workers_kind=kind)]
    same = (len(batches['threads']) == len(batches['processes']) == 5
            and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(batches['threads'], batches['processes'])))
    _expect(failures, same, f'read_points: {len(points)} points in {len(batches["threads"])} batches, threads == processes (pixels, index, order)')
    blocks = {}
    for kind in ('processes', 'threads'):
        blocks[kind] = [(b.region, b.row0, b.main.numpy(), b.offset.numpy()) for b in
                        SlideReader(slide, workers=workers).read_grid([region], [grid], ds, tile=TILE, block_rows=2, level=level, workers_kind=kind)]
    same = (len(blocks['threads']) == len(blocks['processes']) > 1
            and all(a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) for a, b in zip(blocks['threads'], blocks['processes'])))
    _expect(failures, same, f'read_grid: {len(blocks["threads"])} blocks, threads == processes (pixels, order)')
    try:
        SlideReader(slide, workers=workers, workers_kind='fibres')
        _expect(failures, False, 'a workers_kind that is not registered is refused')
    except ValueError:
        _expect(failures, True, 'a workers_kind that is not registered is refused')
    return failures


# ── scale ────────────────────────────────────────────────────────────────────

def run_scale(slide) -> list:
    """native_scale must return a real level and THAT level's own downsample,
    and refuse a call that gives neither or both of mpp / ds."""
    failures = []
    reader = SlideReader(slide)
    for bad in ({}, {'mpp': 0.5, 'ds': 2.0}):
        try:
            reader.native_scale(**bad)
            _expect(failures, False, f'native_scale({bad}) refused')
        except ValueError:
            _expect(failures, True, f'native_scale({bad}) refused')
    for level, ds_true in enumerate(reader.level_downsamples):
        # 0.04% off -- the size of a gap between from_mpp and a level's own ds
        # -- and the level's own value must come back.
        got_level, got_ds = reader.native_scale(ds=ds_true * 1.0004)
        _expect(failures, got_level == level and got_ds == ds_true,
                f'ds {ds_true * 1.0004:.5f} -> level {got_level} ds {got_ds!r} '
                f'(want {level}, {ds_true!r})')
        # native means level_of agrees, so retrieval reads the level it chose
        _expect(failures, reader.level_of(got_ds) == got_level,
                f'level_of({got_ds:.5f}) == {got_level}')
    return failures


# ── blocks: the block cache gives the pixels the slide gives ─────────────────

BLOCK_REQUESTS = 12
BLOCK_CACHE_BYTES = 2 ** 30
BLOCK_THREADS = 8
BLOCK_ROUNDS = 3


def _same(a, b) -> bool:
    """Both reads are off the slide, or both are the same pixels."""
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))


def run_blocks(slide, level) -> list:
    """`SlideReader(cache_bytes=...)` against the same reads with no cache."""
    failures: list = []
    ds: float = float(slide.level_downsamples[level])
    k: int = int(round(ds))
    on_ints: bool = integer_downsample(ds)
    hit_key: str = 'block_hits' if on_ints else 'rect_hits'
    plain: SlideReader = SlideReader(slide)
    cached: SlideReader = SlideReader(slide, cache_bytes=BLOCK_CACHE_BYTES)
    rng: np.random.Generator = np.random.default_rng(0)

    def read(reader: SlideReader, x: int, y: int, w: int, h: int, at_ds: float = ds,
             at_level: Optional[int] = level) -> Optional[np.ndarray]:
        return reader.read(x, y, ReadSpec(w, h), at_ds, level=at_level)

    _, _, region = next(_region(slide, ds, int(1800 * ds), int(1800 * ds)))
    x_base: int = region.x // k * k
    y_base: int = region.y // k * k
    reqs: list = [(x_base + int(rng.integers(0, 700)) * k, y_base + int(rng.integers(0, 700)) * k,
                   int(rng.integers(300, 1101)), int(rng.integers(300, 1101)))
                  for _ in range(BLOCK_REQUESTS)]
    print(f'  level {level} (ds {ds:g}, {"integer grid: blocks" if on_ints else "off the grid: rect memo"}) '
          f'{BLOCK_REQUESTS} requests from ({x_base}, {y_base})')
    want: list = [read(plain, *r) for r in reqs]

    got: list = [read(cached, *r) for r in reqs]
    _expect(failures, all(_same(a, b) for a, b in zip(want, got)),
            'cold cache: every pixel equal to the uncached read')
    before: int = cached.pixels.stats()[hit_key]
    again: list = [read(cached, *r) for r in reqs]
    _expect(failures, all(_same(a, b) for a, b in zip(want, again))
            and cached.pixels.stats()[hit_key] > before,
            f'the same requests again: equal, and {hit_key} rose to {cached.pixels.stats()[hit_key]}')

    shifted: list = [(x + k * 37, y, w, h) for x, y, w, h in reqs]
    want_shifted: list = [read(plain, *r) for r in shifted]
    _expect(failures, all(_same(a, read(cached, *r)) for a, r in zip(want_shifted, shifted)),
            'overlapping requests (origin moved 37 level px): equal')

    misses: int = cached.pixels.stats()['rect_misses']
    off: list = [(x + 1, y, w, h) for x, y, w, h in reqs]
    off_ok: bool = all(_same(read(plain, *r), read(cached, *r)) for r in off)
    off_missed: bool = cached.pixels.stats()['rect_misses'] > misses
    _expect(failures, off_ok and (off_missed or (on_ints and k == 1)),
            f'origin one level-0 px off the grid: equal ({"read whole, rect_misses rose" if off_missed else "level 0 has no off-grid origin"})')

    w0, h0 = slide.dimensions
    edge: list = [((w0 - int(w * ds) - 2) // k * k, y, w, h) for _, y, w, h in reqs[:3]]
    edge += [(x, (h0 - int(h * ds) - 2) // k * k, w, h) for x, _, w, h in reqs[:3]]
    _expect(failures, all(_same(read(plain, *r), read(cached, *r)) for r in edge),
            'requests at the canvas edge: equal')

    threaded: list = reqs + shifted
    wanted: list = want + want_shifted

    def work(worker: int) -> bool:
        return all(_same(want_i, read(cached, *r))
                   for _round in range(BLOCK_ROUNDS) for want_i, r in zip(wanted, threaded))

    from concurrent.futures import ThreadPoolExecutor              # noqa: PLC0415
    with ThreadPoolExecutor(BLOCK_THREADS) as pool:
        verdicts: list = list(pool.map(work, range(BLOCK_THREADS)))
    _expect(failures, all(verdicts),
            f'{BLOCK_THREADS} threads x {BLOCK_ROUNDS} rounds over {len(threaded)} requests: all equal')

    tiny: SlideReader = SlideReader(slide, cache_bytes=1)
    ok: bool = all(_same(a, read(tiny, *r)) for a, r in zip(want, reqs))
    stats: dict = tiny.pixels.stats()
    _expect(failures, ok and (stats['bytes'] <= 1 or stats['entries'] == 0),
            f'a budget smaller than one read: equal, kept {stats["bytes"]} B in {stats["entries"]} entries')

    try:
        pixels_for(slide, -1)
        _expect(failures, False, 'a negative cache budget is refused')
    except ValueError:
        _expect(failures, True, 'a negative cache budget is refused')

    x2: list = [(x // 2 * 2, y // 2 * 2, w // 2, h // 2) for x, y, w, h in reqs[:4]]
    _expect(failures, all(_same(read(plain, *r, 2.0, None), read(cached, *r, 2.0, None)) for r in x2),
            'ds 2 read (from the finer level, filtered down): equal')
    return failures


SECTIONS = ('read', 'grid', 'workers', 'scale', 'blocks')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--wsi', required=True)
    ap.add_argument('--level', type=int, default=None,
                    help='pyramid level to read (default: the second, or 0)')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--only', nargs='+', choices=SECTIONS, default=None)
    args = ap.parse_args()

    slide = SafeSlide(args.wsi)
    level = args.level if args.level is not None else min(1, slide.level_count - 1)
    print(f'slide {os.path.basename(args.wsi)}  level {level}')
    failures = []
    for name in (args.only or SECTIONS):
        print(f'\n[{name}]', flush=True)
        failures += (run_read(slide, level) if name == 'read' else
                     run_scale(slide) if name == 'scale'
                     else run_workers(slide, level, args.workers) if name == 'workers'
                     else run_blocks(slide, level) if name == 'blocks'
                     else run_grid(slide, level, args.workers))
    slide.close()
    print(f'\n{"PASS" if not failures else f"{len(failures)} FAILED"}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
