"""Full Scan: the brute-force baseline. Every real photo is matched against EVERY part of the slide's tissue, and stage 3's matcher decides.

The method. The regions stage 2 searches in RealTest (the same seg and region recipe: `TissueMask.patchable(tile_size)` of the run's mask, no `edge_px`
growth; layout `regions`, `WINDOW_LAYOUTS`) are each cut into windows of `window_px` level-0 px side by side (no overlap unless the recipe's `overlap` says so), row-major from the region's
top-left corner; a window with no tissue cell is left out. A region shorter than a window is one window, the region itself; in a longer one the last
window of a row / column is moved in to end at the region's right / bottom edge (size kept), so every point of a region is in some window. (The older
layout `tissue-bbox`, one box of all the tissue, is the one the entries `fullscan-<px>px-ds<k>-<hex>` were made with.) The windows are one stage 2 list
(a `CandidateSet`: one region per box, `shrink` = the pyramid level whose ds is `shrink`, rank = the scan order, score 0), so the repo's own stage 3
verifies them as it verifies any stage 2 candidate: it reads the photo's tiles at that level + `padding` tiles around the window, clipped to the region,
and stops at the first window whose fit is confirmed (`stop`). `window_px` is the STEP of the scan, not the read size: the read is the photo's tile count + padding at the level (a
1440 x 1024 photo at ds 8 reads 10 x 8 tiles; the step is 8 tiles).

The matcher is stage 3's, chosen by `--stage3 <method>:<recipe>` (`sift:magsac-ncc-stop`, `aliked:ransac-ncc-stop`, `loftr:ransac-ncc-stop`, ...): Full
Scan fixes only where to look, never how to match. The photo's scale is not read: the level is the recipe's and stage 3's homography takes the rest.

Two data conditions give stage 3 its input, neither is a method of the stage packages (nothing is estimated, nothing is ranked):

    FixedLevel         stage 1: every photo is at level 0 (`chosen_ds` 1); the entry id is the literal `level0`.
    FullScanWindows    stage 2: the windows of a slide; the entry id is `fullscan-regions-<window_px>px-ds<shrink>-<hex>` (`fullscan-<window_px>px-ds<shrink>-<hex>`
                       for the `tissue-bbox` layout).

Recipes (`FULLSCAN_RECIPES`, `--baseline fullscan:<recipe>`): `ds8` (16384 px windows read at ds 8) and `ds4` (8192 px at ds 4); both read
`READ_PX` px a window side. `ds8-ov50` and `ds4-ov50` are the same windows with `overlap` 0.5: the starts of neighbouring windows are half a window apart
along both axes (about four times the windows, (2n-1)^2 for an n x n box), so a photo straddling a window border lies whole in some window; a candidate's
row / col are then in steps of half a window (`FullScanWindows.stride_tiles`), the size and read of a window do not change, and the entry name carries
`-ov50` (`fullscan-regions-ov50-16384px-ds8-<hex>`). Known limits, written as the method has them: tissue outside the regions is never searched (as in stage 2); a region under one tile on a side
is one window, the region itself (`region_grid`); a window whose first tile is not on the region's tile lattice is not listed
(`n_past_edge`); without overlap the reads of vertically adjacent windows touch and do not overlap, so a
photo on that seam is seen in two halves; a window in the last column / row counts its tissue at the position the window is moved in to (the slide's
edge), as the tile scan does.

Run (one slide a task; the entries are one per slide, written when the slide is done, so a killed task redoes that slide):

    python -m locascope.baselines.FullScan --baseline fullscan:ds8 --slide-index 15 [--stage3 sift:magsac-ncc-stop] [--stage3-topk 1000]
                                           [--limit N] [--cache-job RealTest] [--dry-run]

`--dry-run` prints the state (hit / miss / stale) of the three entries of every slide and writes nothing. The entries sit in the cache tree RealTest
holds, so the demo lists the arm: `<job>/slide=/seg=/region=/photos=<id>/stage1/`, `.../stage1=level0/stage2/`, `.../stage2=<id>/stage3/`.

The real photos only validate: nothing here is chosen on them (2048 px, the padding and the ncc >= 0.6 of stage 3 were fixed before any photo result).
"""
from __future__ import annotations

import argparse
import math
import time
import traceback
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from locascope.baselines import recipe as baseline_recipe
from locascope.cli.bench.BenchCommon import Stage, Tables, placed_estimate, run_stage3, status
from locascope.cli.locate_photo import (DATASET, ROLES_REAL, answer_row, photo_set_id, write_shots)
from locascope.core import stage3_localization
from locascope.core.cache import Cache
from locascope.core.config.ConfigArgs import add_config_args, config_from_args
from locascope.core.config.ConfigIdentity import environment, short_id
from locascope.core.pipeline import LocaScopePipeline
from locascope.core.slides.AccessDatasets import list_names, locate, photos_of
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.stage1_estimation.StageInterface import EstMppResult
from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet, Stage2Memory
from locascope.core.stage3_localization.PointFit import CONFIDENCE
from locascope.core.stage3_localization.StageInterface import LocalizationResultSet
from locascope.core.tiles.PatchingLib import PatchGrid, QueryPatchContainer
from locascope.core.tiles.TissueMask import SlideMask, TissueMask, TissueRegion
from locascope.core.tiles.TissueMaskConfig import MaskMaker, add_mask_args, mask_cfg_from_args
from locascope.host.cpu import CpuBudget

READ_PX: int = 256 * 8                          # a window's read crop side in px at every shrink (256 px tile x 8); the level-0 step is READ_PX * shrink
STAGE3_SPEC: str = 'sift:magsac-ncc-stop'       # the default matcher: magsac homography, no ECC, ncc >= 0.6 stops
STAGE3_TOPK: int = 1000                         # windows stage 3 verifies: at least a slide's windows (FullScanWindows.raw_topk is the same)
SHRINK_TOL: float = 0.01                        # relative: how far a pyramid level's ds may be from the recipe's `shrink`
CACHE_JOB: str = 'RealTest'                     # the cache the entries are written into (the arms the demo lists)
ROLES_SCAN: Tuple[str, ...] = ('output', 'matches')                       # the tables `run_stage3` fills; `answer` is added by the runner
ROLES_ENTRY: Dict[int, Tuple[str, ...]] = {1: ('output',), 2: ('output',), 3: ROLES_REAL[3]}   # the tables each entry must hold to be a hit

Box = Tuple[int, int, int, int]


# ── the geometry ─────────────────────────────────────────────────────────────

def level_of_shrink(level_downsamples: Sequence[float], shrink: float) -> int:
    """The pyramid level whose downsample is `shrink` within SHRINK_TOL (a native read, no resampling; a pyramid's level is often a hair off the
    round number, e.g. PLISM's 4.000137); the callers map coordinates with the level's own ds. A slide without one is a stop for the caller to report."""
    i: int
    d: float
    for i, d in enumerate(level_downsamples):
        if abs(float(d) / float(shrink) - 1.0) < SHRINK_TOL:
            return i
    raise LookupError(f'no pyramid level with ds {shrink:g}: the slide has {[float(d) for d in level_downsamples]}')


@dataclass(frozen=True)
class Cell:
    """One cell of the grid: its place (level-0, int), its grid index and the mask cells of tissue inside it (0 = no tissue)."""
    i: int
    j: int
    x0: int
    y0: int
    w: int
    h: int
    tissue_cells: int
    edge_x: bool = False    # the last cell of its row, moved in to sit flush against the box's right edge (`flush` layouts only)
    edge_y: bool = False    # the last cell of its column, moved in to sit flush against the box's bottom edge

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x < self.x0 + self.w and self.y0 <= y < self.y0 + self.h

    def centre_distance(self, x: float, y: float) -> float:
        return math.hypot(x - (self.x0 + self.w / 2.0), y - (self.y0 + self.h / 2.0))


def axis_spans(lo: int, hi: int, size: int, stride: int, flush: bool) -> List[Tuple[int, int, bool]]:
    """`(start, size, flushed)` of the cells along one axis of the box [lo, hi): cells of `size`, their starts `stride` apart from `lo` (`stride` = `size`:
    side by side; `size` / 2: each overlaps the next by half). Without `flush` every cell is `size` long, there are just enough to reach `hi`, and the last
    one may hang over `hi`. With `flush` a box shorter than `size` is one cell, the box itself; in a longer one no cell hangs over `hi`: if the strided cells
    stop short of it, one more is moved in so that it ends at `hi` (size kept, `flushed`), so every point of the box is in some cell and none is outside it."""
    spans: List[Tuple[int, int, bool]] = []
    length: int = hi - lo
    if length <= 0:
        return spans
    if flush and length < size:
        return [(lo, length, False)]
    i: int
    if not flush:
        for i in range(max(0, -(-(length - size) // stride)) + 1):
            spans.append((lo + i * stride, size, False))
        return spans
    i = 0
    while lo + i * stride + size <= hi:
        spans.append((lo + i * stride, size, False))
        i += 1
    if spans[-1][0] + size < hi:
        spans.append((hi - size, size, True))
    return spans


def grid_cells(slide_mask: SlideMask, box: Box, cell_wh: Tuple[int, int], stride_wh: Tuple[int, int], slide_wh: Tuple[int, int],
               flush: bool = False) -> List[Cell]:
    """Cells of `cell_wh` (level-0) whose starts are `stride_wh` apart (the cell size: side by side; half of it: overlapping by half), from the top-left of
    `box` over all of it, in row-major order (`axis_spans` says what `flush` does at the box's right and bottom edge). A cell that would run past the slide's
    edge is moved in (its size kept). `Cell.i` / `Cell.j` count strides. `tissue_cells` counts the mask cells inside the cell."""
    mask: np.ndarray = np.asarray(slide_mask.mask)
    rows: int
    cols: int
    rows, cols = mask.shape[:2]
    ox: int
    oy: int
    ox, oy = slide_mask.origin
    ds_x: float = slide_mask.span[0] / cols
    ds_y: float = slide_mask.span[1] / rows
    bx0: int
    by0: int
    bx1: int
    by1: int
    bx0, by0, bx1, by1 = box
    w: int
    h: int
    w, h = cell_wh
    stride_x: int
    stride_y: int
    stride_x, stride_y = stride_wh
    cells: List[Cell] = []
    j: int
    i: int
    sy: int
    hy: int
    fy: bool
    sx: int
    wx: int
    fx: bool
    for j, (sy, hy, fy) in enumerate(axis_spans(by0, by1, h, stride_y, flush)):
        for i, (sx, wx, fx) in enumerate(axis_spans(bx0, bx1, w, stride_x, flush)):
            x0: int = max(0, min(sx, slide_wh[0] - wx))
            y0: int = max(0, min(sy, slide_wh[1] - hy))
            c0: int = max(0, int(math.floor((x0 - ox) / ds_x)))
            c1: int = min(cols, int(math.ceil((x0 + wx - ox) / ds_x)))
            r0: int = max(0, int(math.floor((y0 - oy) / ds_y)))
            r1: int = min(rows, int(math.ceil((y0 + hy - oy) / ds_y)))
            n_tissue: int = int(np.count_nonzero(mask[r0:r1, c0:c1])) if c1 > c0 and r1 > r0 else 0
            cells.append(Cell(i, j, x0, y0, wx, hy, n_tissue, fx, fy))
    return cells


# ── the two data conditions ──────────────────────────────────────────────────

def entry_record(parts: List[str], upstream: Dict[str, str], label: str, hexid: str, versions: Dict[str, int]) -> Dict[str, Any]:
    """The record of a stage 1 / stage 2 entry written by a condition: the keys the repo's own records carry (`id`, `parts`, `versions`, `upstream`, `env`,
    `label`, `limit`; `members` is added by `Entry.writing`)."""
    return {'id': hexid, 'parts': list(parts), 'versions': dict(versions), 'upstream': dict(upstream), 'env': environment(), 'label': label, 'limit': 0}


def versions_of_condition(cls: type) -> Dict[str, int]:
    """`{class name: VERSION}` when the condition was changed to be compared (VERSION > 0), else empty: a bug fix keeps the entries."""
    return {cls.__name__: cls.VERSION} if cls.VERSION else {}


@dataclass(frozen=True)
class FixedLevel:
    """Stage 1 condition: every photo is at `level`. Only level 0 (ds 1) is built: another level needs that level's ds."""
    VERSION: ClassVar[int] = 0
    level: int = 0

    def __post_init__(self) -> None:
        if self.level != 0:
            raise ValueError(f'FixedLevel is level 0 only, got {self.level}')

    def parts(self) -> List[str]:
        return ['condition="fixed-level"', f'level={self.level}']

    @property
    def name(self) -> str:
        return f'level{self.level}'

    def hexid(self) -> str:
        return short_id(self.parts())

    @property
    def id(self) -> str:
        """The entry id, the literal `level0` (a data condition without settings, like the bench's `oracle`: no hex)."""
        return self.name

    def record(self, photos_id: str) -> Dict[str, Any]:
        return entry_record(self.parts(), {'photos': photos_id}, self.id, self.hexid(), versions_of_condition(FixedLevel))


@dataclass
class Windows:
    """One slide's windows: the CandidateSet (stage 3's input without a photo), and what was left out (counts, for the log)."""
    cs: CandidateSet
    n_cells: int            # the grid's cells over all the boxes (one box: the tissue's bounding box; `regions`: each region)
    n_no_tissue: int        # cells with no tissue (not listed)
    n_past_edge: int        # cells whose first tile does not exist on the region's tile lattice (the last strip, under one tile wide; not listed)
    n_regions: int = 0      # the boxes the windows are laid on
    n_own_windows: int = 0  # of them, the boxes under one tile on a side: each one window, the box itself (`region_grid`)
    n_same: int = 0         # cells moved in against a box's edge that start on the same tile as an earlier cell (listed once)


def box_of(region: TissueRegion) -> Box:
    """The region's box (x0, y0, x1, y1), level-0 integers (`tissue_bbox`'s own form)."""
    return int(region.x), int(region.y), int(math.ceil(region.x + region.w)), int(math.ceil(region.y + region.h))


def boxes_tissue_bbox(slide_mask: SlideMask, mask: TissueMask, tile_size: int) -> List[TissueRegion]:
    """One box, the HEST mask's tissue bounding box (none where the mask holds no tissue)."""
    box: Optional[Box] = slide_mask.tissue_bbox()
    if box is None:
        return []
    return [TissueRegion(x=box[0], y=box[1], w=box[2] - box[0], h=box[3] - box[1], index=0)]


def boxes_regions(slide_mask: SlideMask, mask: TissueMask, tile_size: int) -> List[TissueRegion]:
    """The regions stage 2 searches at level 0 (`mask.patchable(tile_size)`, the set `stage2_retrieval/Context.py` takes for FixedLevel's level), each box as
    it is: no `edge_px` growth (that is a retriever's own setting), nothing added to it."""
    return [TissueRegion(x=int(r.x), y=int(r.y), w=r.w, h=r.h, index=r.index) for r in mask.patchable(tile_size * 1.0).tissue_regions]


def region_grid(region: TissueRegion, ds: float, tile_size: int, level: int, own_window: bool) -> Tuple[PatchGrid, bool]:
    """`(grid, is_own_window)` of one box. With `own_window` a box under one tile (`tile_size` px at `ds`) on a side is a window itself: the tile lattice
    has no tile in it, so its grid is cut at tiles of its shorter side, which puts one window at the box's top-left; stage 3's crop is clipped to the
    box, so what it reads is the box and nothing outside it. Every other box has the grid of `tile_size`."""
    small: bool = own_window and (int(region.w / ds) < tile_size or int(region.h / ds) < tile_size)
    tile: int = max(1, min(int(region.w / ds), int(region.h / ds))) if small else tile_size
    return PatchGrid.for_region(region, float(ds), tile, overlap=False, level=int(level)), small


@dataclass(frozen=True)
class WindowLayout:
    """Where the windows of a slide are laid: `boxes` gives the level-0 boxes (in the order of the candidates' `region_index`); `cover` says that every
    point of a box is in some window: the last window of a box is moved in against its right / bottom edge (`axis_spans`) and a box under one tile is a
    window itself (`region_grid`)."""
    boxes: Callable[[SlideMask, TissueMask, int], List[TissueRegion]]
    cover: bool


#: the layouts, `FullScanWindows.layout`: `tissue-bbox` the one box of all the tissue; `regions` the regions stage 2 searches
WINDOW_LAYOUTS: Dict[str, WindowLayout] = {
    'tissue-bbox': WindowLayout(boxes_tissue_bbox, False),
    'regions': WindowLayout(boxes_regions, True),
}


@dataclass(frozen=True)
class FullScanWindows:
    """Stage 2 condition: windows of `window_px` level-0 px, expressed at the level of ds `shrink`, tile `tile_size`, at most `raw_topk`, laid on the boxes of
    `layout` (`WINDOW_LAYOUTS`). `overlap` is the share of a window its neighbour covers along each axis: 0.0 side by side, 0.5 each window starts half a
    window after the previous one (the brute-force scan that does not lose a photo straddling a window border). The windows' size and read do not change."""
    VERSION: ClassVar[int] = 0
    window_px: int = 16384
    shrink: int = 8
    tile_size: int = 256
    raw_topk: int = 1000
    min_tissue_cells: int = 1
    layout: str = 'tissue-bbox'
    overlap: float = 0.0

    def __post_init__(self) -> None:
        if self.window_px % (self.tile_size * self.shrink):
            raise ValueError(f'window_px {self.window_px} is not a whole number of {self.tile_size}-px tiles at ds {self.shrink}')
        if self.layout not in WINDOW_LAYOUTS:
            raise ValueError(f'no layout {self.layout!r}; they are {", ".join(WINDOW_LAYOUTS)}')
        if self.overlap not in (0.0, 0.5):
            raise ValueError(f'overlap {self.overlap!r}: 0.0 or 0.5')
        if (self.cell_tiles * (1.0 - self.overlap)) % 1.0:
            raise ValueError(f'overlap {self.overlap}: a window of {self.cell_tiles} tiles has no whole-tile step')

    @property
    def cell_tiles(self) -> int:
        """Tiles (of the shrunk level) a window is on a side."""
        return self.window_px // (self.tile_size * self.shrink)

    @property
    def stride_tiles(self) -> int:
        """Tiles between the starts of neighbouring windows: the step of the candidates' row / col (`cell_tiles` without overlap). A candidate's row / col is
        a multiple of it, `stride_tiles` x the window's index along the axis (the last window of a box moved in against its edge has the tile it ends on)."""
        return int(self.cell_tiles * (1.0 - self.overlap))

    @property
    def stride_px(self) -> int:
        """Level-0 px between the starts of neighbouring windows."""
        return int(self.window_px * (1.0 - self.overlap))

    def parts(self) -> List[str]:
        """The layout is in the parts only where it is not `tissue-bbox`, and the overlap as `overlap=<share>` only where it is above 0 (0 writes the
        `overlap=false` it always wrote): the entries written before either existed keep their ids."""
        out: List[str] = ['condition="full-scan-windows"', f'window_px={self.window_px}', f'shrink={self.shrink}', f'tile_size={self.tile_size}',
                          'overlap=false' if self.overlap == 0.0 else f'overlap={self.overlap}', f'raw_topk={self.raw_topk}',
                          f'min_tissue_cells={self.min_tissue_cells}']
        if self.layout != 'tissue-bbox':
            out.append(f'layout="{self.layout}"')
        return out

    @property
    def name(self) -> str:
        """The stage 2 entry name, the one place of the naming rule: `fullscan[-<layout>][-ov<percent>]-<window_px>px-ds<shrink>`; the layout is left out for
        `tissue-bbox`, the overlap for 0."""
        layout: str = '' if self.layout == 'tissue-bbox' else f'-{self.layout}'
        ov: str = '' if self.overlap == 0.0 else f'-ov{int(round(self.overlap * 100))}'
        return f'fullscan{layout}{ov}-{self.window_px}px-ds{self.shrink}'

    def hexid(self, seg_id: str, region_id: str) -> str:
        """The parts and the mask the windows are cut from (a different mask is other windows)."""
        return short_id(self.parts() + [f'seg={seg_id}', f'region={region_id}'])

    def id(self, seg_id: str, region_id: str) -> str:
        """The entry id, `fullscan-16384px-ds8-<16 hex>` (`fullscan-regions-16384px-ds8-<16 hex>` for the `regions` layout)."""
        return f'{self.name}-{self.hexid(seg_id, region_id)}'

    def record(self, stage1_id: str, seg_id: str, region_id: str) -> Dict[str, Any]:
        return entry_record(self.parts(), {'after': '', 'region': region_id, 'seg': seg_id, 'stage1': stage1_id},
                            self.id(seg_id, region_id), self.hexid(seg_id, region_id), versions_of_condition(FullScanWindows))

    def windows(self, slide_mask: SlideMask, mask: TissueMask, slide_wh: Tuple[int, int], level: int, ds: float) -> Windows:
        """The slide's windows as a CandidateSet at `level` (ds `ds`), laid on the boxes of `layout` (`WINDOW_LAYOUTS`): one region per box, in its order,
        the windows of a box row-major. The cells are `grid_cells`' (origin at the box's top-left, the tissue count of the cell as moved in at the slide's
        edge); a window that hangs over its box's edge is clipped by stage 3's crop. A cell moved in against the box's edge (`flush`) starts on the
        last tile column / row that leaves a whole window's tiles. More than `raw_topk` windows is an error (nothing is cut silently)."""
        layout: WindowLayout = WINDOW_LAYOUTS[self.layout]
        regions: List[TissueRegion] = layout.boxes(slide_mask, mask, self.tile_size)
        n_own_windows: int = 0
        grids: List[PatchGrid] = []
        found: List[Candidate] = []
        n_cells: int = 0
        n_no_tissue: int = 0
        n_past_edge: int = 0
        n_same: int = 0
        ri: int
        region: TissueRegion
        for ri, region in enumerate(regions):
            grid: PatchGrid
            own: bool
            grid, own = region_grid(region, float(ds), self.tile_size, int(level), layout.cover)
            n_own_windows += int(own)
            grids.append(grid)
            first: int = len(found)
            cells: List[Cell] = grid_cells(slide_mask, box_of(region), (self.window_px, self.window_px), (self.stride_px, self.stride_px), slide_wh,
                                           layout.cover)
            n_cells += len(cells)
            cell: Cell
            for cell in cells:
                if cell.tissue_cells < self.min_tissue_cells:
                    n_no_tissue += 1
                    continue
                row: int = 0 if own else grid.grid_rows - self.cell_tiles if cell.edge_y else self.stride_tiles * cell.j
                col: int = 0 if own else grid.grid_cols - self.cell_tiles if cell.edge_x else self.stride_tiles * cell.i
                if row >= grid.grid_rows or col >= grid.grid_cols:
                    n_past_edge += 1
                    continue
                if any(c.region_index == ri and c.row == row and c.col == col for c in found[first:]):
                    n_same += 1                 # a moved-in cell whose first tile an earlier cell of the region already starts at
                    continue
                found.append(Candidate(ri, 'main', row, col, 0, 0.0))
        if len(found) > self.raw_topk:
            raise ValueError(f'{len(found)} windows, more than raw_topk {self.raw_topk}')
        cs: CandidateSet = CandidateSet(candidates=tuple(found), level=int(level), ds=float(ds), grids=tuple(grids), irretrievable_lvl=(), alter_lvl=())
        return Windows(cs, n_cells, n_no_tissue, n_past_edge, len(regions), n_own_windows, n_same)


#: The recipes: `--baseline fullscan:<recipe>`. Both read READ_PX px a window side, so the level-0 step is READ_PX * shrink. Both lay the windows on
#: the regions stage 2 searches (RealTest's), so what they are compared with has the same search range; the `tissue-bbox` entries written before
#: (`fullscan-16384px-ds8-...`, `fullscan-8192px-ds4-...`) are the old layout's.
FULLSCAN_RECIPES: Dict[str, FullScanWindows] = {
    'ds8': FullScanWindows(window_px=READ_PX * 8, shrink=8, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='regions', overlap=0.0),
    'ds4': FullScanWindows(window_px=READ_PX * 4, shrink=4, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='regions', overlap=0.0),
    'ds8-ov50': FullScanWindows(window_px=READ_PX * 8, shrink=8, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='regions', overlap=0.5),
    'ds4-ov50': FullScanWindows(window_px=READ_PX * 4, shrink=4, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='regions', overlap=0.5),
    # the whole tissue box (layout `tissue-bbox`): a wider search range than stage 2's regions, for the timing and the in/edge/out comparison
    'ds8-bbox': FullScanWindows(window_px=READ_PX * 8, shrink=8, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='tissue-bbox', overlap=0.0),
    'ds4-bbox': FullScanWindows(window_px=READ_PX * 4, shrink=4, tile_size=256, raw_topk=1000, min_tissue_cells=1, layout='tissue-bbox', overlap=0.0),
}
assert all(g.window_px == READ_PX * g.shrink for g in FULLSCAN_RECIPES.values())


# ── the method ───────────────────────────────────────────────────────────────

@dataclass
class PhotoScan:
    """One photo through Full Scan: its stage 2 rows, stage 3's tables (`output`, `matches`) and result set, and the numbers the log prints."""
    s2_rows: List[Dict[str, Any]]
    tables: Tables
    rs: Optional[LocalizationResultSet]
    n_windows: int
    found: bool
    ncc: float
    t_stage3_s: float


class FullScan:
    """Full Scan on one slide: `build` once (the windows, and stage 3 unless only the windows are wanted), then `scan` once per photo."""

    def __init__(self, cfg: FullScanWindows, stage3: Stage, masks: MaskMaker) -> None:
        self.cfg: FullScanWindows = cfg
        self.stage3: Stage = stage3
        self.masks: MaskMaker = masks
        self.pl: Optional[LocaScopePipeline] = None
        self.wsi: Optional[SafeSlide] = None
        self.base_mpp: float = 0.0
        self.level: int = -1
        self.ds: float = 0.0
        self.win: Optional[Windows] = None
        self.slide_mask: Optional[SlideMask] = None
        #: stage 2's memory of the slide (`StageInterface.Stage2Memory`): the windows are its whole search
        self.memory: Stage2Memory = Stage2Memory()

    def map_tensors(self) -> List[np.ndarray]:
        """What Full Scan keeps for its search (`StageInterface.MapHolder`): the slide's raw tissue mask, the one array the windows are cut from. It holds no
        feature or keypoint map: stage 3 reads each window's crop when it verifies it and drops it."""
        return [] if self.slide_mask is None else [np.asarray(self.slide_mask.mask)]

    def map_formula_bytes(self) -> int:
        """The mask's cells (the product of its shape) x bytes of its dtype."""
        if self.slide_mask is None:
            return 0
        mask: np.ndarray = np.asarray(self.slide_mask.mask)
        return int(np.prod(mask.shape)) * int(mask.dtype.itemsize)

    def build(self, slide_path: str, with_stage3: bool = True) -> 'FullScan':
        """The slide's windows. With `with_stage3` the pipeline (mask + the matcher, built here) is made too; without it only the slide is opened, for a run
        that needs the windows and the stage 1 / 2 rows alone."""
        if with_stage3:
            self.pl = LocaScopePipeline(slide_path, self.masks, stage3=self.stage3.obj(), topk=int(self.stage3.cfg.topk)).build()
            self.wsi = self.pl.wsi
        else:
            self.wsi = SafeSlide(slide_path)
        self.base_mpp = float(self.wsi.base_mpp)
        self.level = level_of_shrink(self.wsi.level_downsamples, self.cfg.shrink)
        self.ds = float(self.wsi.level_downsamples[self.level])
        slide_wh: Tuple[int, int] = (int(self.wsi.level_dimensions[0][0]), int(self.wsi.level_dimensions[0][1]))
        slide_mask: SlideMask = self.masks.slide_mask(self.wsi)[0]       # the Masks cache's raw mask of the run's --seg
        self.slide_mask = slide_mask
        mask: TissueMask = self.masks.mask(self.wsi)[0]                  # the regions stage 2 searches (the run's --seg and region recipe)
        self.memory.enter()
        self.win = self.cfg.windows(slide_mask, mask, slide_wh, self.level, self.ds)
        self.memory.leave(self.win.cs)
        if with_stage3 and len(self.win.cs) > int(self.stage3.cfg.topk):
            raise ValueError(f'{len(self.win.cs)} windows, stage 3 verifies {int(self.stage3.cfg.topk)}: raise --stage3-topk')
        return self

    def stage1_row(self) -> Dict[str, Any]:
        """The stage 1 `output` row of every photo: level 0, its scale exact."""
        est: EstMppResult = placed_estimate(1.0, 0, self.base_mpp)
        return dict(est.row(), error='', t_s=0.0)

    def stage2_rows(self, index: int, img: np.ndarray) -> List[Dict[str, Any]]:
        """The photo's stage 2 rows: `CandidateSet.rows` on the photo's tile grid, in the columns every stage 2 `output` has."""
        cs: CandidateSet = self.win.cs
        t_s2: float = time.perf_counter()
        qc: QueryPatchContainer = QueryPatchContainer(img)
        qc.extract_all(self.cfg.tile_size, overlap=False)
        frame: Dict[str, Any] = dict(level=cs.level, ds=cs.ds, irretrievable_lvl='', alter_lvl='')
        if not len(cs):
            return [dict(index=index, **frame, error='no level holds the query', t_s=round(time.perf_counter() - t_s2, 3))]
        t2: float = round(time.perf_counter() - t_s2, 3)
        # A window that is a whole region under one tile (`region_grid`) has its own tile size, so the query's tile grid does not size it: its row is the
        # region's box. The others are `CandidateSet.rows`' (ranks put back).
        own: List[bool] = [g.tile_size != self.cfg.tile_size for g in cs.grids]
        plain: Iterator[Dict[str, Any]] = iter(dataclasses.replace(cs, candidates=tuple(c for c in cs.candidates if not own[c.region_index])).rows(qc))
        rows: List[Dict[str, Any]] = []
        rank: int
        c: Candidate
        for rank, c in enumerate(cs.candidates, 1):
            if own[c.region_index]:
                x0: float
                y0: float
                x0, y0 = cs.origin_l0(c)
                grid: PatchGrid = cs.grids[c.region_index]
                rows.append(dict(rank=rank, region=c.region_index, lattice=c.lattice, row=c.row, col=c.col, rotation=c.rotation, score=c.score,
                                 x0=x0, y0=y0, w0=grid.width * cs.ds, h0=grid.height * cs.ds, **c.extra()))
            else:
                rows.append(dict(next(plain), rank=rank))
        return [dict(index=index, **r, **frame, n_listed=len(cs), error='', t_s=t2) for r in rows]

    def scan(self, index: int, img: np.ndarray) -> PhotoScan:
        """One photo: its stage 2 rows, then stage 3 over the slide's windows (the matcher stops at the first confirmed window)."""
        if self.pl is None:
            raise RuntimeError('FullScan.scan needs build(..., with_stage3=True)')
        cs: CandidateSet = self.win.cs
        s2_rows: List[Dict[str, Any]] = self.stage2_rows(index, img)
        tab: Tables = Tables(None, '', {}, ROLES_SCAN)
        t0: float = time.perf_counter()
        rs: Optional[LocalizationResultSet] = None
        if not len(cs):
            tab.add('output', index, [dict(error='no candidates')])
        else:
            rs = run_stage3(self.pl, img, cs, tab, index)
        t_stage3: float = time.perf_counter() - t0
        best: Any = rs.best if rs is not None and len(rs) else None
        found: bool = bool(best is not None and best.localized and best.confidence >= CONFIDENCE['ncc'].found_at)
        ncc: float = float(best.confidence) if best is not None else float('nan')
        return PhotoScan(s2_rows, tab, rs, len(cs), found, ncc, round(t_stage3, 3))


# ── the runner: one slide, three entries ─────────────────────────────────────

def slide_entries(base: Cache.Address, cond1: FixedLevel, cond2: FullScanWindows, stage3: Stage, mask_cfg: Any,
                  limit: int) -> Dict[int, Tuple[Cache.Entry, str, Dict[str, Any]]]:
    """`{stage: (entry, id, record)}` of the slide's three entries, at the addresses RealTest's own arms sit at. The record carries `limit`, so a smoke
    run's entries are never a hit for a full one."""
    photos_id: str = dict(base.levels)['photos']
    seg_id: str = mask_cfg.seg_id()
    region_id: str = mask_cfg.region_id()
    id2: str = cond2.id(seg_id, region_id)
    at1: Cache.Address = base.at(stage1=cond1.id)
    return {1: (base.entry('stage1'), cond1.id, dict(cond1.record(photos_id), limit=limit)),
            2: (at1.entry('stage2'), id2, dict(cond2.record(cond1.id, seg_id, region_id), limit=limit)),
            3: (at1.at(stage2=id2).entry('stage3'), stage3.id, dict(stage3.record(stage2=id2), limit=limit))}


def entry_states(entries: Dict[int, Tuple[Cache.Entry, str, Dict[str, Any]]]) -> Dict[int, str]:
    """`hit` / `miss` / `stale` of each entry (`BenchCommon.status`: a stale one prints its differing lines)."""
    return {n: status(e, i, r, ROLES_ENTRY[n]) for n, (e, i, r) in entries.items()}


def slide_base(name: str, dataset: str, cache_job: str, mask_cfg: Any) -> Optional[Tuple[Cache.Address, str, List[Tuple[int, Path]]]]:
    """`(address, slide path, every photo)` of a slide of `dataset` as `locate_photo` addresses it (photos by `photos_of`), None where it has no photos."""
    entry: Any = locate(name, dataset=dataset)
    every: List[Tuple[int, Path]] = photos_of(name, dataset=dataset)
    if not every:
        return None
    path: str = str(entry.path)
    base: Cache.Address = Cache.Address(cache_job, slide=Cache.wsi_stem_of(path), seg=mask_cfg.seg_id(), region=mask_cfg.region_id(),
                                        photos=photo_set_id(every))
    return base, path, every


def run_slide(name: str, dataset: str, cond1: FixedLevel, cond2: FullScanWindows, stage3: Stage, mask_cfg: Any, masks: MaskMaker,
              cache_job: str, limit: int, dry_run: bool) -> int:
    """One slide: the state of its three entries, then (not a dry run, not all hits) every photo through Full Scan and the entries that are not hits
    written, stage 1, stage 2, stage 3 last (the demo lists an arm by its stage 3). Returns 0, or 1 when a photo failed (nothing is written then)."""
    located: Optional[Tuple[Cache.Address, str, List[Tuple[int, Path]]]] = slide_base(name, dataset, cache_job, mask_cfg)
    if located is None:
        print(f'== {name}: no photos in {dataset} -- skipped', flush=True)
        return 0
    base: Cache.Address
    path: str
    every: List[Tuple[int, Path]]
    base, path, every = located
    files: List[Tuple[int, Path]] = every[:limit] if limit else every
    entries: Dict[int, Tuple[Cache.Entry, str, Dict[str, Any]]] = slide_entries(base, cond1, cond2, stage3, mask_cfg, limit)
    state: Dict[int, str] = entry_states(entries)
    print(f'== {name}   {len(files)} of {len(every)} photos   stage1 {state[1]}  stage2 {state[2]}  stage3 {state[3]}', flush=True)
    if dry_run or all(s == 'hit' for s in state.values()):
        return 0
    write_shots(base, every)
    need3: bool = state[3] != 'hit'
    gs: FullScan = FullScan(cond2, stage3, masks).build(path, with_stage3=need3)
    print(f'  windows: {len(gs.win.cs)} of {gs.win.n_cells} cells ({gs.win.n_no_tissue} without tissue, {gs.win.n_past_edge} past the region\'s last tile)'
          f'   regions {gs.win.n_regions} ({gs.win.n_own_windows} under one tile, each its own window, {gs.win.n_same} cells on an earlier cell\'s tile)   level {gs.level} ds {gs.ds:g}   stage 3 topk {int(stage3.cfg.topk)}', flush=True)
    tables: Dict[int, Tables] = {n: Tables(e, i, r, ROLES_ENTRY[n]) for n, (e, i, r) in entries.items() if state[n] != 'hit'}
    n_err: int = 0
    index: int
    photo: Path
    for index, photo in files:
        try:
            img: np.ndarray = np.array(Image.open(photo).convert('RGB'))
            row: str = ''
            if need3:
                r: PhotoScan = gs.scan(index, img)
                s2_rows: List[Dict[str, Any]] = r.s2_rows
                row = f'windows {r.n_windows:3d}  found {int(r.found)}  ncc {r.ncc:.3f}  {r.t_stage3_s:.1f} s'
                answer: Dict[str, Any] = (dict(error='no candidates') if not r.n_windows else
                                          answer_row(r.rs) if r.rs is not None else dict(error='stage 3 failed'))
                t3: Tables = tables[3]
                t3.rows['output'].extend(r.tables.rows['output'])
                t3.rows['matches'].extend(r.tables.rows['matches'])
                t3.add('answer', index, [answer])
            else:
                s2_rows = gs.stage2_rows(index, img)
            if 1 in tables:
                tables[1].add('output', index, [gs.stage1_row()])
            if 2 in tables:
                tables[2].rows['output'].extend(s2_rows)
            print(f'  [{index:4d}] {row}', flush=True)
        except Exception:                                            # noqa: BLE001  one photo failing means the slide's entries are not written
            n_err += 1
            traceback.print_exc()
    if n_err:
        print(f'  {n_err} photos failed: no entry of {name} written', flush=True)
        return 1
    n: int
    if 2 in tables:
        tables[2].memory = gs.memory.report(gs)
    for n in sorted(tables):
        tables[n].write()
        print(f'  wrote stage {n} -> {entries[n][0].dir}/*_{entries[n][1]}', flush=True)
    return 0


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument('--baseline', required=True, help='<method>:<recipe> of locascope.baselines.METHODS, e.g. fullscan:ds8')
    ap.add_argument('--stage3', default=STAGE3_SPEC, help='<head>:<tail>: the finder and the fit (stage3_localization.Grammar)')
    add_mask_args(ap)
    ap.add_argument('--mask-cache-job', default='Masks', help="whose mask cache the --seg mask is read from and written to")
    ap.add_argument('--cache-job', default=CACHE_JOB, help='the cache the three entries are read from and written to')
    ap.add_argument('--dataset', default=DATASET, help='the AccessDatasets id (registered or @<name>) whose slides and photos (photos_of) are scanned')
    ap.add_argument('--slides', nargs='*', default=[], help='slide names; default every slide of --dataset')
    ap.add_argument('--slide-index', type=int, default=None, help='only the Nth slide of the list (a Slurm array task)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N photos of each slide (a smoke run); recorded in the entries')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--dry-run', action='store_true', help='print the state of the three entries of each slide and write nothing')
    pre: argparse.Namespace = ap.parse_known_args()[0]
    add_config_args(ap, stage3_localization.recipe(pre.stage3)[2], 'stage3')
    ap.set_defaults(stage3_topk=STAGE3_TOPK)
    args: argparse.Namespace = ap.parse_args()

    names: List[str] = list(args.slides) or list_names(dataset=args.dataset)
    if args.slide_index is not None:
        if not 0 <= args.slide_index < len(names):
            print(f'[skip] --slide-index {args.slide_index} but {len(names)} slides')
            return 0
        names = [names[args.slide_index]]

    device: torch.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if not args.dry_run:
        from locascope.cli.bench.BenchCommon import require_gpu_if_allocated       # noqa: PLC0415
        require_gpu_if_allocated(device, args.device)
    budget: Any = CpuBudget.for_job(processes=1).apply()
    method: str
    name: str
    cond2: FullScanWindows
    method, name, cond2, _ = baseline_recipe(args.baseline)
    m3: str
    n3: str
    c3: Any
    k3: type
    m3, n3, c3, k3 = stage3_localization.recipe(args.stage3)
    c3 = config_from_args(args, c3, 'stage3')
    c3 = dataclasses.replace(c3, schedule='flat')          # the windows have no rank (scan order, score 0): nothing to ramp up on; not identity, so the id is RealTest's arm's
    stage3: Stage = Stage(3, m3, n3, c3, k3, dict(device=device))             # as run_from_args builds it: the same stage 3 id as RealTest's arms
    mask_cfg: Any = mask_cfg_from_args(args)
    cond1: FixedLevel = FixedLevel()
    print('======== full scan: the recipe ========', flush=True)
    print(f'  device {device}   {budget.line()}', flush=True)
    print(f'  baseline {args.baseline}   stage 1 {cond1.id}   stage 2 {cond2.id(mask_cfg.seg_id(), mask_cfg.region_id())}   stage 3 {stage3.id}', flush=True)
    print(f'  stage 2 fields {cond2}   stage 3 {args.stage3} topk {int(c3.topk)}', flush=True)
    print(f'  mask {args.seg} {mask_cfg.seg_id()}/{mask_cfg.region_id()}   cache job {args.cache_job}   slides {len(names)} of {args.dataset}   '
          f'limit {args.limit or "none"}   dry run {args.dry_run}', flush=True)
    masks: MaskMaker = MaskMaker(mask_cfg, args.mask_cache_job, device)
    status_code: int = 0
    for slide in names:
        rc: int = run_slide(slide, args.dataset, cond1, cond2, stage3, mask_cfg, masks, args.cache_job, args.limit, args.dry_run)
        status_code = status_code or rc
    return status_code


if __name__ == '__main__':
    raise SystemExit(main())
