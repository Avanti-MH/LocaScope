"""phasetiles, step 3: the search, run with the repo's own functions on one big crop of the slide round the photo's true place
(RetrieverPhaseTiles.py docstring, steps 2, 4, 5 and 6), and saved as a walk file for the next steps.

Not the whole slide: a crop of the turned photo's size plus a margin on every side (at least cropbox.MARGIN_PX, rounded up to whole 256 px tiles), centred
on the confirmed place. The window's centre can move about the margin - half the photo's long side from the true place, at every rotation: the true window
competes with the look-alike places of the same tissue. The extent is a choice of this demonstration, not a setting of the method.

What it does, in the order of `SlideSearch.run`'s `search`:
    the crop made one block map (`block_map`: grey, taper, FFT, bands, unit vectors, cells), kept in the repo's map dtype
    per rotation:  `SlideSearch.scores`            the window score of every cell (the mean over the tiles of each tile's best within +-pool_px)
                   `PooledRead.read`               every lattice window takes the best score within half a tile and the shift to it
    `top_candidates`                               the list (best raw_topk, min_sep_tiles apart a rotation)
and, for the true window and the list's rank 1, every tile's ZNCC map before and after the max (`provider.match`, `move_max`), the numbers
of steps 4 and 5 in a picture; their mean is checked against the score map (CHECK C). The list's rank 1 must be the true place at the photo's rotation (CHECK M).

Figures: 1_<role>_crop (where the crop is, among the stage 2 tissue regions it meets, and as read), 2_<role>_crop_map (the crop's phase map, one block). Walk: walk_<role>.pt.
Usage (CPU; a compute node or the PC, never the login node):  python -m ExpAndVisualization.phasetiles.s03_crop <out dir>
"""
from __future__ import annotations

import dataclasses
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import locascope.core.PlotStyle  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
import cv2                                                                          # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
from matplotlib.lines import Line2D                                                 # noqa: E402
from matplotlib.patches import Polygon, Rectangle                                    # noqa: E402
import numpy as np                                                                   # noqa: E402
import pandas as pd                                                                  # noqa: E402
import torch                                                                        # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.Context import SlideLevels, query_dims, top_candidates   # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (BlockMapCells, BlockMapProvider, QueryCells, SlideSearch,   # noqa: E402
                                                                      centre_cells, move_max)
from locascope.core.stage2_retrieval.StageInterface import ROTATIONS, Candidate, CandidateSet   # noqa: E402
from locascope.core.tiles.PatchingLib import PatchGrid                               # noqa: E402
from locascope.core.tiles.TissueMask import TissueMask, TissueRegion                 # noqa: E402

from ExpAndVisualization.core import figure_check, page                              # noqa: E402
from ExpAndVisualization.core.evalsets.sets import EvalSetConfig, load_mask          # noqa: E402
from ExpAndVisualization.core.picture_grid import PictureGrid, picture_grid   # noqa: E402

from ExpAndVisualization.phasetiles import cropbox, demo                             # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

PAD_CELLS: int = 8                               # cells kept round the +-pool_px box of each tile's ZNCC patch
THUMB_PX: int = 1536                             # the crop's thumbnail, its long side
REGION_PX: int = 1200                            # the picture of the regions' box, its long side
CHECK_TOL_C: float = 1e-4                        # CHECK C: the tiles' mean best against the window score
CFG_TILE_PX: int = demo.CFG.tile_size            # level px: one tile, the list's "at the true place"
C_REGION: str = '#555555'                        # the outline of a stage 2 tissue region in figure 1
LEGEND_BAND_IN: float = 0.25                     # the band under a picture grid that holds the figure legend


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


def read_crop(p: Pick, reader: SlideReader, box: Tuple[int, int, int, int]) -> np.ndarray:
    """The RGB of the crop `box` (level-0 top-left x0, y0; size cw, ch level px); stops when the read runs off the slide."""
    x0, y0, cw, ch = box
    rgb: Optional[np.ndarray] = reader.read(x0, y0, ReadSpec(cw, ch), p.ds, level=p.level)
    if rgb is None:
        raise SystemExit(f'{p.role}: the crop x {x0}, y {y0}, {cw} x {ch} level-{p.level} px runs off the slide')
    return rgb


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


def stage2_region(p: Pick, reader: SlideReader, region: int) -> List[TissueRegion]:
    """The tissue regions (level-0 boxes, grown as stage 2 grows them) that stage 2 searched at the pick's level: `SlideLevels.geometry` on the slide's
    stored mask (nothing is segmented). Stops when the mask is not stored, the true window's list row names a region that is not there, or that region
    does not hold the true place."""
    try:
        mask: TissueMask = load_mask(reader, p.slide, EvalSetConfig.mask, EvalSetConfig.mask_job)
    except RuntimeError as e:
        raise SystemExit(f'{p.role}: the tissue region of the true window needs the slide\'s stored mask, which is missing: {e}')
    levels: SlideLevels = SlideLevels(reader.slide, mask, CFG.tile_size, CFG.overlap, CFG.expand_edge)
    levels.fit_photo(p.photo)
    regions: List[TissueRegion] = levels.geometry(p.level)[0]
    if not 0 <= region < len(regions):
        raise SystemExit(f'{p.role}: the true window names region {region}, the mask has {len(regions)} regions at level {p.level}')
    rg: TissueRegion = regions[region]
    cx, cy = p.centre_l0
    if not (rg.x <= cx <= rg.x + rg.w and rg.y <= cy <= rg.y + rg.h):
        raise SystemExit(f'{p.role}: region {region} (x {rg.x}, y {rg.y}, {rg.w} x {rg.h} level-0 px) does not hold the confirmed place ({cx:.0f}, {cy:.0f})')
    return regions


def region_thumb(reader: SlideReader, rg: TissueRegion) -> Tuple[np.ndarray, float]:
    """The box `rg` as an image of REGION_PX on its long side (the coarsest level that has at least that many px, then shrunk) and its scale (image px per level-0 px)."""
    lds: List[float] = [float(d) for d in reader.level_downsamples]
    long0: float = max(float(rg.w), float(rg.h))
    lvl: int = max([i for i, d in enumerate(lds) if long0 / d >= REGION_PX], default=0)
    img: np.ndarray = reader.slide.read_region_rgb((int(rg.x), int(rg.y)), lvl, (max(1, int(round(rg.w / lds[lvl]))), max(1, int(round(rg.h / lds[lvl])))))
    k: float = min(1.0, REGION_PX / float(max(img.shape[0], img.shape[1])))
    if k < 1.0:
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return img, float(img.shape[1]) / float(rg.w)


def fig_crop(out: Path, p: Pick, reader: SlideReader, regions: List[TissueRegion], thumb: np.ndarray, sf: float, crop_l0: Tuple[int, int, float, float],
             cw: int, ch: int) -> Path:
    """1: where the crop is. How to read it: (a) the box that holds the crop and every stage 2 tissue region it meets (outlined grey, numbered by index), with the crop (solid
    blue), the true window (dashed blue, the photo's size unscaled) and the photo's footprint by stage 3's homography (red); (b) the crop as read, with the photo's footprint and the
    true window. Each panel has its own scale bar, in level-0 px."""
    x0, y0, w0, h0 = crop_l0
    meets: List[Tuple[int, TissueRegion]] = [(k, r) for k, r in enumerate(regions)
                                             if r.x < x0 + w0 and r.x + r.w > x0 and r.y < y0 + h0 and r.y + r.h > y0]
    left: float = float(np.floor(min([x0] + [r.x for _, r in meets])))
    top: float = float(np.floor(min([y0] + [r.y for _, r in meets])))
    right: float = float(np.ceil(max([x0 + w0] + [r.x + r.w for _, r in meets])))
    bottom: float = float(np.ceil(max([y0 + h0] + [r.y + r.h for _, r in meets])))
    shown: TissueRegion = TissueRegion(x=left, y=top, w=right - left, h=bottom - top, index=0)       # the box the left panel shows
    reg, rf = region_thumb(reader, shown)
    origin: np.ndarray = np.array([left, top])
    foot_l0: np.ndarray = demo.photo_to_l0(p, demo.box_corners(0, 0, p.photo.shape[1], p.photo.shape[0]))
    img: np.ndarray = demo.turned(p.photo, p.rotation)
    ht, wt = int(img.shape[0]), int(img.shape[1])
    aspects: List[float] = [float(reg.shape[0]) / float(reg.shape[1]), float(thumb.shape[0]) / float(thumb.shape[1])]   # each panel is as tall as its picture
    g: PictureGrid = picture_grid('full', [[1, 1]], [['(a) tissue regions', '(b) crop']], [0.0], aspects=[aspects], legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    ax[0].imshow(reg)
    k: int
    r: TissueRegion
    for k, r in meets:
        ax[0].add_patch(Rectangle(((r.x - origin[0]) * rf, (r.y - origin[1]) * rf), r.w * rf, r.h * rf, fill=False, ec=C_REGION, lw=1))
        ax[0].text((r.x - origin[0]) * rf + 6, (r.y - origin[1]) * rf + 6, str(k), color=C_REGION, va='top', clip_on=True)
    ax[0].add_patch(Polygon((demo.box_corners(x0, y0, w0, h0) - origin) * rf, closed=True, fill=False, ec=demo.C_TOP, lw=1.5))
    ax[0].add_patch(Polygon((foot_l0 - origin) * rf, closed=True, fill=False, ec=demo.C_TRUE, lw=1.5))
    tw: float = wt * p.ds                                                         # the true window's size, level-0 px
    th: float = ht * p.ds
    ax[0].add_patch(Rectangle(((p.centre_l0[0] - tw / 2 - origin[0]) * rf, (p.centre_l0[1] - th / 2 - origin[1]) * rf), tw * rf, th * rf, fill=False,
                              ec=demo.C_TOP, lw=1.5, ls='--'))
    ax[1].imshow(thumb)
    ax[1].add_patch(Polygon(demo.crop_px(foot_l0, x0, y0, p.ds) * sf, closed=True, fill=False, ec=demo.C_TRUE, lw=1.5))
    c: np.ndarray = demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0]
    ax[1].add_patch(Rectangle(((c[0] - wt / 2) * sf, (c[1] - ht / 2) * sf), wt * sf, ht * sf, fill=False, ec=demo.C_TOP, lw=1.5, ls='--'))
    handles: List[Line2D] = [Line2D([], [], color=C_REGION, lw=1, label='tissue regions'),
                             Line2D([], [], color=demo.C_TOP, lw=1.5, label='crop'),
                             Line2D([], [], color=demo.C_TOP, lw=1.5, ls='--', label='true window'),
                             Line2D([], [], color=demo.C_TRUE, lw=1.5, label='photo footprint')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    a: Axes
    for a in ax:
        page.picture(a)
    page.scale_bar(ax[0], 1.0 / rf, 'level-0 px')
    page.scale_bar(ax[1], p.ds / sf, 'level-0 px')
    page.log_values(f'1_{p.role}_crop', {'slide': p.slide, 'index': p.index, 'crop_px': f'{cw} x {ch}', 'crop_cells': f'{cw // CFG.cell} x {ch // CFG.cell}',
                                         'margin_px': cropbox.MARGIN_PX, 'regions_met': len(meets), 'shown_box_level0_px': f'{shown.w:.0f} x {shown.h:.0f}',
                                         'level0_px_per_pixel_left': f'{1.0 / rf:.3g}', 'level': p.level, 'ds': f'{p.ds:g}'})
    path: Path = figure_check.save_checked(fig, out / f'1_{p.role}_crop')
    plt.close(fig)
    return path


def fig_crop_map(out: Path, p: Pick, sheet: torch.Tensor, true_win: Tuple[int, int], hw: Tuple[int, int]) -> Path:
    """2: the crop's phase map, one block. How to read it: the three channels of each band as RGB ((v + 1) / 2), the true window (the photo's size) drawn on it in red; the scale
    bar is in level px."""
    cell: int = CFG.cell
    ratio: float = float(sheet.shape[2]) / float(sheet.shape[1])
    g: PictureGrid = picture_grid('full', [[1] * len(CFG.freqs)], [[rf'$f_0 = {f0:g}$' for f0 in CFG.freqs]], [0.0], aspects=[[1.0 / ratio] * len(CFG.freqs)],
                                  legend_in=LEGEND_BAND_IN, title_loc='center')
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    b: int
    f0: float
    for b, f0 in enumerate(CFG.freqs):
        ax[b].imshow(demo.phase_rgb(sheet, b), extent=[0, sheet.shape[2] * cell, sheet.shape[1] * cell, 0])
        ax[b].add_patch(Rectangle((true_win[1] * cell, true_win[0] * cell), hw[1], hw[0], fill=False, ec=demo.C_TRUE, lw=1.5))
        page.picture(ax[b])
    page.scale_bar(ax[0], 1.0, 'level px')
    fig.legend(handles=[Line2D([], [], color=demo.C_TRUE, lw=1.5, label='true window')], loc='lower center', bbox_to_anchor=(0.5, 0.0), frameon=False)
    page.log_values(f'2_{p.role}_crop_map', {'slide': p.slide, 'index': p.index, 'map_cells': f'{sheet.shape[2]} x {sheet.shape[1]}', 'cell_px': cell})
    path: Path = figure_check.save_checked(fig, out / f'2_{p.role}_crop_map')
    plt.close(fig)
    return path


def run_pick(out: Path, p: Pick, reader: SlideReader, c: BlockMapCells, s: SlideSearch) -> List[Path]:
    """One photo: the crop, the search, the checks, the walk file and the two figures."""
    t0: float = time.perf_counter()
    cell: int = CFG.cell
    provider: BlockMapProvider = c.provider
    img_t: np.ndarray = demo.turned(p.photo, p.rotation)
    true_wh: Tuple[float, float] = (float(img_t.shape[1]), float(img_t.shape[0]))
    if p.slide_rank is None:
        raise SystemExit(f'{p.role}: the true place is not in the whole slide\'s list, the walk needs its window')
    me: pd.Series = p.slide_list[p.slide_list['rank'] == p.slide_rank].iloc[0]       # the true window in the whole slide's cached list
    regions: List[TissueRegion] = stage2_region(p, reader, int(me['region']))      # stops before the search when the region cannot be found
    box: Tuple[int, int, int, int] = cropbox.crop_box(true_wh, p.ds, p.centre_l0)
    x0, y0, cw, ch = box
    crop_mp: float = cw * ch / 1e6
    print(f'{p.role}: margin {cropbox.MARGIN_PX} px; crop {cw} x {ch} px = {crop_mp:.1f} MP', flush=True)
    rgb: np.ndarray = read_crop(p, reader, box)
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
    if not (rows[0][10] <= list_tol and top.rotation == p.rotation):
        raise SystemExit(f'CHECK M failed, {p.role}: rank 1 at ({rows[0][8]:.0f}, {rows[0][9]:.0f}) rotation {top.rotation} score {top.score:.4f}, '
                         f'{rows[0][10]:.0f} px from the confirmed place (rotation {p.rotation}); crop_rank {crop_rank}')
    # the tiles of the windows: the true one and the list's rank 1
    ht, wt = f.hw[p.rotation]
    cc: np.ndarray = np.round(demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0] / cell).astype(int)       # the centre cell (x, y)
    true_cell: Tuple[int, int] = (int(cc[1]), int(cc[0]))
    tx, ty = f.cs.origin_l0(top)
    windows: Dict[str, Tuple[int, int, int]] = {
        'true': (p.rotation, true_cell[0] - centre_cells(ht, cell), true_cell[1] - centre_cells(wt, cell)),
        'top': (top.rotation, int(round((ty - y0) / p.ds / cell)), int(round((tx - x0) / p.ds / cell)))}
    print(f'{p.role}: in the crop\'s own list the true place is at rank {crop_rank}', flush=True)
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
        'cfg': dataclasses.asdict(CFG), 'cell': cell, 'margin_px': cropbox.MARGIN_PX,
        'crop_l0': crop_l0, 'crop_hw': (ch, cw), 'thumb': thumb, 'sheet': sheet.half(),
        'photo_hw': f.hw, 'offsets': f.offsets, 'dense': {r: d.half() for r, d in f.dense.items()}, 'true_cell': true_cell,
        'lattice': {(r, lat): (f.maps[(r, 0, lat)], f.shifts[(r, 0, lat)]) for (r, _, lat) in f.maps if r == p.rotation},
        'list': rows, 'list_columns': list(demo.LIST_COLUMNS), 'crop_rank': crop_rank,
        'tile_zncc': tile_zncc, 'tile_moved': tile_moved, 'tile_window': windows}
    torch.save(walk, out / f'walk_{p.role}.pt')
    written: List[Path] = [fig_crop(out, p, reader, regions, thumb, sc, crop_l0, cw, ch), fig_crop_map(out, p, sheet, (windows['true'][1], windows['true'][2]), (ht, wt))]
    best: List[str] = []
    for rot in ROTATIONS:
        v, idx = f.dense[rot].flatten().max(0)
        best.append(f'{rot}: {float(v):.4f} at cell ({int(idx) // sheet.shape[2]}, {int(idx) % sheet.shape[2]})')
    r1: Tuple[Any, ...] = rows[0]
    print(f'{p.role}: crop {cw} x {ch} level-{p.level} px = {crop_mp:.1f} MP ({sheet.shape[2]} x {sheet.shape[1]} cells) at level-0 ({x0}, {y0}); '
          f'dense max by rotation {best}; list {len(rows)} windows; crop_rank {crop_rank}; rank 1: rotation {r1[4]}, score {r1[5]:.4f}, '
          f'{r1[10]:.0f} level-0 px from the confirmed place; true window score {float(f.dense[p.rotation][true_cell]):.4f}', flush=True)
    print(f'{p.role}: seconds: read {t_read:.1f}, map {t_map - t_read:.1f}, search {t_search - t_map:.1f}, tiles and figures '
          f'{time.perf_counter() - t0 - t_search:.1f}; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB', flush=True)
    return written


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if cropbox.TILE_PX != CFG.tile_size or cropbox.POOL_PX != CFG.pool_px:
        raise SystemExit(f'cropbox assumes tile {cropbox.TILE_PX} px and pool {cropbox.POOL_PX} px, the recipe has {CFG.tile_size} and {CFG.pool_px}')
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
