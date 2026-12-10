"""phasetiles, step 3: the search, run with the repo's own functions on one big crop of the slide round the photo's true place
(RetrieverPhaseTiles.py docstring, steps 2, 4, 5 and 6), and saved as a walk file for the next steps.

Not the whole slide: a crop of the turned photo's size plus MARGIN_PX on every side (rounded up to whole 256 px tiles), centred on the confirmed place.
The window's centre can move about MARGIN_PX - half the photo's long side from the true place, at every rotation: the true window competes with
the look-alike places of the same tissue. The extent is a choice of this demonstration, not a setting of the method.

What it does, in the order of `SlideSearch.run`'s `search`:
    the crop made one block map (`block_map`: grey, taper, FFT, bands, unit vectors, cells), kept in the repo's map dtype
    per rotation:  `SlideSearch.scores`            the window score of every cell (the mean over the tiles of each tile's best within +-pool_px)
                   `PooledRead.read`               every lattice window takes the best score within half a tile and the shift to it
    `top_candidates`                               the list (best raw_topk, min_sep_tiles apart a rotation)
and, for the true window and the list's rank 1, every tile's ZNCC map before and after the max (`provider.match`, `move_max`), the numbers
of steps 4 and 5 in a picture; their mean is checked against the score map (CHECK C). For `main` the list's rank 1 must be the true place at the
photo's rotation (CHECK M).

Figures: 1_<role>_crop (where the crop is, in the slide and as read), 2_<role>_crop_map (the crop's phase map, one block). Walk: walk_<role>.pt.
Usage (CPU; a compute node or the PC, never the login node):  python -m ExpAndVisualization.phasetiles.s03_crop <out dir>
"""
from __future__ import annotations

import dataclasses
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from locascope.core.PlotStyle import picture_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
from locascope.core.FigureFile import save_figure  # noqa: E402
import cv2                                                                           # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
from matplotlib.patches import Polygon, Rectangle                                    # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.Context import query_dims, top_candidates       # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (BlockMapCells, BlockMapProvider, QueryCells, SlideSearch,   # noqa: E402
                                                                      centre_cells, move_max)
from locascope.core.stage2_retrieval.StageInterface import ROTATIONS, Candidate, CandidateSet   # noqa: E402
from locascope.core.tiles.PatchingLib import PatchGrid                               # noqa: E402

from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

MARGIN_PX: int = 2048                            # level px added to the turned photo's size on every side
PAD_CELLS: int = 8                               # cells kept round the +-pool_px box of each tile's ZNCC patch
THUMB_PX: int = 1536                             # the crop's thumbnail, its long side
CHECK_TOL_C: float = 1e-4                        # CHECK C: the tiles' mean best against the window score
CHECK_ROLE: str = 'main'                         # the role CHECK M applies to
CFG_TILE_PX: int = demo.CFG.tile_size            # level px: one tile, the list's "at the true place"


@dataclasses.dataclass
class Found:
    """What the search of one crop gave."""
    dense: Dict[int, torch.Tensor]                                   # rotation -> [hc, wc] window score at the window's centre cell
    offsets: Dict[int, np.ndarray]                                   # rotation -> the tiles' cell offsets [R, C, 2]
    hw: Dict[int, Tuple[int, int]]                                   # rotation -> the turned photo's (h, w) px
    maps: Dict[Tuple[int, int, str], torch.Tensor]                   # (rotation, region, lattice) -> lattice window scores
    shifts: Dict[Tuple[int, int, str], np.ndarray]                   # the same keys -> [rows, cols, 2] (dx, dy) level px
    cs: CandidateSet                                                 # the list as `top_candidates` made it
    cands: List[Candidate]                                           # without the windows that never fit


def crop_size(p: Pick) -> Tuple[int, int]:
    """(width, height) in level px of the crop: the turned photo plus MARGIN_PX each side, up to whole tiles."""
    img: np.ndarray = demo.turned(p.photo, p.rotation)
    t: int = CFG.tile_size
    return (math.ceil((int(img.shape[1]) + 2 * MARGIN_PX) / t) * t, math.ceil((int(img.shape[0]) + 2 * MARGIN_PX) / t) * t)


def read_crop(p: Pick, reader: SlideReader, cw: int, ch: int) -> Tuple[np.ndarray, int, int]:
    """The crop's RGB and its level-0 top-left (x0, y0); stops when the read runs off the slide."""
    x0: int = int(round(p.centre_l0[0] - cw * p.ds / 2))
    y0: int = int(round(p.centre_l0[1] - ch * p.ds / 2))
    rgb: Optional[np.ndarray] = reader.read(x0, y0, ReadSpec(cw, ch), p.ds, level=p.level)
    if rgb is None:
        raise SystemExit(f'{p.role}: the crop x {x0}, y {y0}, {cw} x {ch} level-{p.level} px runs off the slide')
    return rgb, x0, y0


def search_crop(p: Pick, c: BlockMapCells, s: SlideSearch, sheet: torch.Tensor, grid: PatchGrid) -> Found:
    """`SlideSearch.run`'s `search` on one region, the crop: the scores, the lattice read and the list."""
    geo: Any = CFG.geometry()
    frame: CandidateSet = CandidateSet(candidates=(), level=p.level, ds=p.ds, grids=(grid,), irretrievable_lvl=(), alter_lvl=())
    dims: Dict[int, Tuple[int, int]] = query_dims(p.photo, CFG.tile_size, CFG.overlap)
    found: Found = Found(dense={}, offsets={}, hw={}, maps={}, shifts={}, cs=frame, cands=[])
    rot: int
    for rot in ROTATIONS:
        qc: QueryCells = c.query(p.photo, rot)
        found.offsets[rot] = qc.offsets
        found.hw[rot] = qc.hw
        found.dense[rot], _ = s.scores(sheet, qc, None, False)
        read: Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]] = s.read.read({0: found.dense[rot]}, grid, dims[rot][0], dims[rot][1], qc.hw, geo,
                                                                                 CFG.tile_size, CFG.overlap)
        lattice: str
        for lattice, (s_map, sh) in read.items():
            found.maps[(rot, 0, lattice)] = s_map
            found.shifts[(rot, 0, lattice)] = sh

    def make(region: int, lattice: str, row: int, col: int, rotation: int, score: float) -> Candidate:
        return s.read.candidate(found.shifts, region, lattice, row, col, rotation, score)

    found.cs = top_candidates(found.maps, frame, CFG.raw_topk, CFG.min_sep_tiles, make, shifts=found.shifts)
    found.cands = [x for x in found.cs.candidates if np.isfinite(x.score)]
    return found


def list_rows(p: Pick, f: Found) -> List[Tuple[Any, ...]]:
    """The list as rows of `demo.LIST_COLUMNS`: each window's origin, shift, centre (level-0) and its distance d to the confirmed place."""
    rows: List[Tuple[Any, ...]] = []
    k: int
    x: Candidate
    for k, x in enumerate(f.cands, 1):
        ox, oy = f.cs.origin_l0(x)
        dx, dy = x.shift_px()
        h, w = f.hw[x.rotation]
        cx: float = ox + w * p.ds / 2.0
        cy: float = oy + h * p.ds / 2.0
        rows.append((k, x.lattice, x.row, x.col, x.rotation, float(x.score), dx, dy, cx, cy, float(np.hypot(cx - p.centre_l0[0], cy - p.centre_l0[1]))))
    return rows


def patches(arr: torch.Tensor, cy: np.ndarray, cx: np.ndarray, r: int) -> torch.Tensor:
    """[n, 2r+1, 2r+1] of arr [n, H, W]: tile i's map round cell (cy[i], cx[i]), nan outside the map."""
    n, hh, ww = (int(v) for v in arr.shape)
    out: torch.Tensor = torch.full((n, 2 * r + 1, 2 * r + 1), float('nan'))
    i: int
    for i in range(n):
        y0: int = int(cy[i]) - r
        x0: int = int(cx[i]) - r
        ya, yb = max(y0, 0), min(y0 + 2 * r + 1, hh)
        xa, xb = max(x0, 0), min(x0 + 2 * r + 1, ww)
        if ya < yb and xa < xb:
            out[i, ya - y0:yb - y0, xa - x0:xb - x0] = arr[i, ya:yb, xa:xb].float()
    return out


def window_patches(p: Pick, c: BlockMapCells, provider: BlockMapProvider, block: Any, f: Found, rot: int, wy: int, wx: int
                   ) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Every tile's ZNCC patch (before the max) and its best within +-pool_px (after), for the window of rotation `rot` with its top-left cell
    (wy, wx); and CHECK C's gap: |the tiles' mean best - the score map's value at the window's centre cell|."""
    cell: int = CFG.cell
    pr: int = CFG.pool_px // cell
    qc: QueryCells = c.query(p.photo, rot)
    m: torch.Tensor = provider.match(block, qc.kernels)                           # [n, hc-31, wc-31]: every tile at every cell of the crop
    moved: torch.Tensor = move_max(m, pr)
    oy: np.ndarray = qc.offsets[..., 0].ravel()
    ox: np.ndarray = qc.offsets[..., 1].ravel()
    r: int = pr + PAD_CELLS
    before: torch.Tensor = patches(m, wy + oy, wx + ox, r)
    after: torch.Tensor = patches(moved, wy + oy, wx + ox, r)
    h, w = f.hw[rot]
    ref: float = float(f.dense[rot][wy + centre_cells(h, cell), wx + centre_cells(w, cell)])
    gap: float = abs(float(after[:, r, r].mean()) - ref)
    return before, after, gap


def slide_thumb(reader: SlideReader) -> Tuple[np.ndarray, float]:
    """The slide's coarsest level as an image and its downsample."""
    lvl: int = len(reader.level_downsamples) - 1
    return reader.slide.read_region_rgb((0, 0), lvl, reader.slide.level_dimensions[lvl]), float(reader.level_downsamples[lvl])


def fig_crop(out: Path, p: Pick, reader: SlideReader, thumb: np.ndarray, sf: float, crop_l0: Tuple[int, int, float, float], cw: int, ch: int) -> Path:
    """1: the crop in the slide (left) and as read, with the photo's footprint and the true window (right)."""
    x0, y0, w0, h0 = crop_l0
    sl, sds = slide_thumb(reader)
    foot_l0: np.ndarray = demo.photo_to_l0(p, demo.box_corners(0, 0, p.photo.shape[1], p.photo.shape[0]))
    img: np.ndarray = demo.turned(p.photo, p.rotation)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(sl)
    ax[0].add_patch(Polygon(demo.box_corners(x0, y0, w0, h0) / sds, closed=True, fill=False, ec=demo.C_TOP, lw=2))
    ax[0].add_patch(Polygon(foot_l0 / sds, closed=True, fill=False, ec=demo.C_TRUE, lw=2))
    ax[0].set_title(f'{p.slide}: the slide\'s coarsest level (downsample {sds:g})')
    ax[1].imshow(thumb)
    ax[1].add_patch(Polygon(demo.crop_px(foot_l0, x0, y0, p.ds) * sf, closed=True, fill=False, ec=demo.C_TRUE, lw=2))
    c: np.ndarray = demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0]
    ht, wt = int(img.shape[0]), int(img.shape[1])
    ax[1].add_patch(Rectangle(((c[0] - wt / 2) * sf, (c[1] - ht / 2) * sf), wt * sf, ht * sf, fill=False, ec=demo.C_TOP, lw=2, ls='--'))
    ax[1].set_title(f'the crop as read: level {p.level}, ds {p.ds:g}, {cw} x {ch} px = {cw // CFG.cell} x {ch // CFG.cell} cells, margin {MARGIN_PX} px')
    handles: List[Line2D] = [Line2D([], [], color=demo.C_TOP, lw=2, label='the crop (left); the true window, the photo\'s size unscaled (right)'),
                             Line2D([], [], color=demo.C_TRUE, lw=2, label='the photo\'s footprint by stage 3\'s homography')]
    ax[1].legend(handles=handles, fontsize=8, loc='upper right')
    for a in ax:
        picture_axes(a)
    fig.suptitle(f'{p.role}: {p.slide} index {p.index}')
    fig.tight_layout()
    path: Path = save_figure(fig, out / f'1_{p.role}_crop')
    plt.close(fig)
    return path


def fig_crop_map(out: Path, p: Pick, sheet: torch.Tensor, true_win: Tuple[int, int], hw: Tuple[int, int]) -> Path:
    """2: the crop's phase map, one block: the three channels of each band as RGB, the true window drawn on it."""
    cell: int = CFG.cell
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    b: int
    f0: float
    for b, f0 in enumerate(CFG.freqs):
        ax[b].imshow(demo.phase_rgb(sheet, b), extent=[0, sheet.shape[2] * cell, sheet.shape[1] * cell, 0])
        ax[b].add_patch(Rectangle((true_win[1] * cell, true_win[0] * cell), hw[1], hw[0], fill=False, ec=demo.C_TRUE, lw=2))
        ax[b].set_title(f'phase map of the crop, one block, f0 = {f0:g} (channels as RGB, (v + 1) / 2)')
        ax[b].set(xlabel='x (level px)', ylabel='y (level px)')
        picture_axes(ax[b])
    ax[1].legend(handles=[Line2D([], [], color=demo.C_TRUE, lw=2, label='the true window (the photo\'s size)')], fontsize=8, loc='upper right')
    fig.suptitle(f'{p.role}: {p.slide} index {p.index}')
    fig.tight_layout()
    path: Path = save_figure(fig, out / f'2_{p.role}_crop_map')
    plt.close(fig)
    return path


def run_pick(out: Path, p: Pick, reader: SlideReader, c: BlockMapCells, s: SlideSearch) -> List[Path]:
    """One photo: the crop, the search, the checks, the walk file and the two figures."""
    t0: float = time.perf_counter()
    cell: int = CFG.cell
    provider: BlockMapProvider = c.provider
    cw, ch = crop_size(p)
    rgb, x0, y0 = read_crop(p, reader, cw, ch)
    t_read: float = time.perf_counter() - t0
    sheet: torch.Tensor = provider.block_map(rgb).to(provider.dtype).cpu()        # [6, ch / cell, cw / cell]
    t_map: float = time.perf_counter() - t0
    crop_l0: Tuple[int, int, float, float] = (x0, y0, cw * p.ds, ch * p.ds)
    grid: PatchGrid = demo.crop_grid(p.level, p.ds, crop_l0)
    if int(grid.width) != cw or int(grid.height) != ch:
        raise SystemExit(f'{p.role}: the crop\'s grid is {grid.width} x {grid.height} px, the read {cw} x {ch}')
    f: Found = search_crop(p, c, s, sheet, grid)
    t_search: float = time.perf_counter() - t0
    if not f.cands:
        raise SystemExit(f'{p.role}: the search listed no window')
    rows: List[Tuple[Any, ...]] = list_rows(p, f)
    # a listed window is at the true place within one tile at the photo's level (the repo's stage 2 hit rule,
    # `analyze_locascope.evaluate`): the list's windows sit on a lattice, so the stage 3 centre tolerance is too tight here
    list_tol: float = CFG_TILE_PX * p.ds
    crop_rank: Optional[int] = next((int(r[0]) for r in rows if r[10] <= list_tol), None)
    top: Candidate = f.cands[0]
    if p.role == CHECK_ROLE and not (rows[0][10] <= list_tol and top.rotation == p.rotation):
        raise SystemExit(f'CHECK M failed, {p.role}: rank 1 at ({rows[0][8]:.0f}, {rows[0][9]:.0f}) rotation {top.rotation} score {top.score:.4f}, '
                         f'{rows[0][10]:.0f} px from the confirmed place (rotation {p.rotation}); crop_rank {crop_rank}')
    # the tiles of two windows: the true one, and the list's rank 1
    ht, wt = f.hw[p.rotation]
    cc: np.ndarray = np.round(demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0] / cell).astype(int)       # the centre cell (x, y)
    true_cell: Tuple[int, int] = (int(cc[1]), int(cc[0]))
    tx, ty = f.cs.origin_l0(top)
    windows: Dict[str, Tuple[int, int, int]] = {
        'true': (p.rotation, true_cell[0] - centre_cells(ht, cell), true_cell[1] - centre_cells(wt, cell)),
        'top': (top.rotation, int(round((ty - y0) / p.ds / cell)), int(round((tx - x0) / p.ds / cell)))}
    block: Any = provider.block(sheet.float())                                    # the whole crop as one block
    tile_zncc: Dict[str, torch.Tensor] = {}
    tile_moved: Dict[str, torch.Tensor] = {}
    name: str
    rot: int
    wy: int
    wx: int
    gap: float
    for name, (rot, wy, wx) in windows.items():
        tile_zncc[name], tile_moved[name], gap = window_patches(p, c, provider, block, f, rot, wy, wx)
        if not gap <= CHECK_TOL_C:
            raise SystemExit(f'CHECK C failed, {p.role} {name}: the tiles\' mean best differs from the score map by {gap:.3g} > {CHECK_TOL_C:g}')
        print(f'{p.role} {name} window: rotation {rot}, top-left cell ({wy}, {wx}); CHECK C gap {gap:.2g}', flush=True)
    sc: float = THUMB_PX / max(cw, ch)
    thumb: np.ndarray = cv2.resize(rgb, (max(1, round(cw * sc)), max(1, round(ch * sc))), interpolation=cv2.INTER_AREA)
    walk: Dict[str, Any] = {
        'pick': dict(role=p.role, slide=p.slide, index=p.index, level=p.level, ds=p.ds, rotation=p.rotation, slide_rank=p.slide_rank,
                     centre_l0=p.centre_l0, h_l0=p.h_l0),
        'cfg': dataclasses.asdict(CFG), 'cell': cell, 'margin_px': MARGIN_PX,
        'crop_l0': crop_l0, 'crop_hw': (ch, cw), 'thumb': thumb, 'sheet': sheet.half(),
        'photo_hw': f.hw, 'offsets': f.offsets, 'dense': {r: d.half() for r, d in f.dense.items()}, 'true_cell': true_cell,
        'lattice': {(r, lat): (f.maps[(r, 0, lat)], f.shifts[(r, 0, lat)]) for (r, _, lat) in f.maps if r == p.rotation},
        'list': rows, 'list_columns': list(demo.LIST_COLUMNS), 'crop_rank': crop_rank,
        'tile_zncc': tile_zncc, 'tile_moved': tile_moved, 'tile_window': windows}
    torch.save(walk, out / f'walk_{p.role}.pt')
    written: List[Path] = [fig_crop(out, p, reader, thumb, sc, crop_l0, cw, ch), fig_crop_map(out, p, sheet, (windows['true'][1], windows['true'][2]), (ht, wt))]
    best: List[str] = []
    for rot in ROTATIONS:
        v, idx = f.dense[rot].flatten().max(0)
        best.append(f'{rot}: {float(v):.4f} at cell ({int(idx) // sheet.shape[2]}, {int(idx) % sheet.shape[2]})')
    r1: Tuple[Any, ...] = rows[0]
    print(f'{p.role}: crop {cw} x {ch} level-{p.level} px ({sheet.shape[2]} x {sheet.shape[1]} cells) at level-0 ({x0}, {y0}); '
          f'dense max by rotation {best}; list {len(rows)} windows; crop_rank {crop_rank}; rank 1: rotation {r1[4]}, score {r1[5]:.4f}, '
          f'{r1[10]:.0f} level-0 px from the confirmed place; true window score {float(f.dense[p.rotation][true_cell]):.4f}', flush=True)
    print(f'{p.role}: seconds: read {t_read:.1f}, map {t_map - t_read:.1f}, search {t_search - t_map:.1f}, tiles and figures '
          f'{time.perf_counter() - t0 - t_search:.1f}; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB', flush=True)
    return written


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    c: BlockMapCells = demo.cells()
    s: SlideSearch = demo.search(c)
    written: List[Path] = []
    p: Pick
    for p in demo.picks(demo.results_of(out)):
        written += run_pick(out, p, demo.open_reader(p), c, s)
    print(f'wrote {[q.name for q in written]} and the walk files -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
