"""phasetiles demo, shared by steps 2-5: the photo, how it and its slide are opened, the map provider and the search object of
`phasetiles:localphase` (built from the repo's recipe, nothing re-tuned), and the walk file s03_crop writes and s04_tiles / s05_list read.

Everything runs on the CPU. The real photos only illustrate: nothing here selects a setting or trains. Imported by the steps; it has no main.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import pandas as pd
import torch

from locascope.cli.metrics.LocalizationAccuracy import back_map
from locascope.core.FigureFile import save_figure
from locascope.core.slides.AccessDatasets import photos_of
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.stage2_retrieval.Context import rotate_query
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import (MAPS, PHASETILES_RECIPES, PHASETILES_SCORE, RetrieverPhaseTilesConfig)
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import BlockMapCells, SlideSearch
from locascope.core.tiles.PatchingLib import PatchGrid, region_grids
from locascope.core.tiles.TissueMask import TissueRegion

from ExpAndVisualization.core.slides.homographies import stage3_h_l0, stage3_rows
from ExpAndVisualization.core.slides.reading import open_slide
from ExpAndVisualization.phasetiles import cropbox
from ExpAndVisualization.phasetiles.s00_pick import STAGE3_ID

CFG: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
#: the only place the photo is named: role (the figures' and the walk file's name part) -> (slide, photo index)
SELECTED: Dict[str, Tuple[str, int]] = {'main': ('S1151088,G7E,111220', 150)}
DATASET: str = 'ki67_with_photo'
DEVICE: torch.device = torch.device('cpu')
WALK_STEP: str = 's03_crop'                      # the step directory the walk files are in
#: the columns of a walk's `list` rows
LIST_COLUMNS: Tuple[str, ...] = ('rank', 'lattice', 'row', 'col', 'rotation', 'score', 'dx', 'dy', 'centre_x', 'centre_y', 'd')
#: one dark colour a rotation, and one a kind of window, the same in every figure
ROT_COLOURS: Dict[int, str] = {0: '#1f4e9c', 90: '#c0392b', 180: '#2e8b57', 270: '#8e44ad'}
C_TRUE: str = '#c0392b'
C_TOP: str = '#1f4e9c'
C_FOUND: str = '#2e8b57'
C_RIGID: str = '#1a1a1a'
#: the columns that name a window in the stage 2 list and in stage 3's output (check L: they agree at the photo's rank)
WINDOW_KEY: Tuple[str, ...] = ('region', 'lattice', 'row', 'col', 'rotation')
CHAR_EM: float = 0.6                             # the width of an average character in font sizes (a little wide, so a wrapped line stays inside its width)
OVERLAP_PX: float = 1.0                          # two boxes overlap when they share more than this many pixels in both directions
MAX_PROBLEMS: int = 20                           # the problems printed for one figure
EDGE_IN: float = 0.12                            # a picture grid's margin between its outermost text and the figure's edge
ROW_GAP_IN: float = 0.15                         # the gap between a row's foot band and the next row's title band
LINE_EM: float = 1.25                            # the height of a text line in font sizes
TITLE_PAD_IN: float = 0.1                        # the space between a panel's title and the panel, and above it
TICK_IN: float = 0.32                            # the band tick labels take under a panel
LABEL_IN: float = 0.28                           # the band a one-line axis label takes
YAXIS_IN: float = 0.85                           # the band tick labels and a y label take left of a panel
CBAR_IN: float = 1.0                             # a colourbar's column: pad, bar and its tick labels and label
CBAR_W_IN: float = 0.16                          # a colourbar's width
CBAR_PAD_IN: float = 0.14                        # the space between a panel and its colourbar
#: the panel size of every picture grid made, by figure: `check_layout` prints it with the figure's size
GRIDS: WeakKeyDictionary[Figure, float] = WeakKeyDictionary()


@dataclass(frozen=True, eq=False)
class Pick:
    """One chosen photo: its place in the slide, its true rotation, the level stage 3 answered with, and its pixels."""
    role: str
    slide: str
    index: int
    level: int
    ds: float
    rotation: int                                # the true rotation (the homography's, snapped), the one the photo is turned by
    s3_rotation: int                             # the rotation of the window stage 3 localized from
    slide_rank: Optional[int]                    # the true place's rank in the whole slide's cached list at the true rotation; None when not listed
    centre_l0: Tuple[float, float]               # the confirmed place (level-0 px)
    h_l0: np.ndarray                             # stage 3's homography: photo px -> level-0 px
    photo: np.ndarray                            # RGB, not turned
    slide_list: pd.DataFrame                     # the photo's windows in the whole slide's cached list (`cropbox.stage2_list`), best first


def picks(results: Path) -> List[Pick]:
    """The `SELECTED` photos, from s00_pick's candidates.tsv and the cached stage 3 answer rows."""
    path: Path = results / 'phasetiles' / 's00_pick' / 'candidates.tsv'
    if not path.is_file():
        raise SystemExit('run s00_pick first')
    c: pd.DataFrame = pd.read_csv(path, sep='\t')
    out: List[Pick] = []
    role: str
    slide: str
    index: int
    for role, (slide, index) in SELECTED.items():
        row: pd.DataFrame = c[(c['slide'] == slide) & (c['index'] == index)]
        if len(row) != 1:
            raise SystemExit(f'{role}: {len(row)} rows of {slide} index {index} in {path}, expected one')
        r: pd.Series = row.iloc[0]
        rows: pd.DataFrame = stage3_rows(Path(str(r['entry'])), STAGE3_ID)
        mine: pd.DataFrame = rows[(rows['index'] == index) & (rows['rank'] == int(r['s3_rank']))]
        if len(mine) != 1:
            raise SystemExit(f'{role}: {len(mine)} stage 3 rows of {slide} index {index} rank {int(r["s3_rank"])}, expected one')
        lst: pd.DataFrame = cropbox.stage2_list(Path(str(r['entry'])))
        mine_list: pd.DataFrame = lst[lst['index'] == index].sort_values('rank')
        cached: pd.DataFrame = mine_list[mine_list['rank'] == int(r['s3_rank'])]
        if len(cached) != 1:
            raise SystemExit(f'{role}: {len(cached)} rows of rank {int(r["s3_rank"])} of index {index} in the slide\'s stage 2 list, expected one')
        key: List[str] = list(WINDOW_KEY)
        if [cached.iloc[0][k] for k in key] != [mine.iloc[0][k] for k in key]:
            raise SystemExit(f'CHECK L failed, {role}: the stage 2 list\'s window of rank {int(r["s3_rank"])} is {cached.iloc[0][key].tolist()}, '
                             f'stage 3\'s is {mine.iloc[0][key].tolist()}')
        file: Path = dict(photos_of(slide, dataset=DATASET))[index]
        bgr: np.ndarray = cv2.imread(str(file))
        if bgr is None:
            raise SystemExit(f'{role}: cannot read {file}')
        out.append(Pick(role=role, slide=slide, index=index, level=int(r['level']), ds=float(r['ds']), rotation=int(r['rotation']), s3_rotation=int(r['s3_rot']),
                        slide_rank=None if pd.isna(r['rank']) else int(r['rank']), centre_l0=(float(r['x0']), float(r['y0'])), h_l0=stage3_h_l0(mine.iloc[0]),
                        photo=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), slide_list=mine_list.reset_index(drop=True)))
    return out


def turned(photo: np.ndarray, rotation: int) -> np.ndarray:
    """The photo turned as every retriever turns it (np.rot90, counter-clockwise)."""
    return rotate_query(photo, rotation)


def tile_origins(h: int, w: int) -> np.ndarray:
    """[n, 2] (y, x) top-lefts of a turned photo's query tiles, row-major: the grid `BlockMapCells.query` cuts, centred on the photo."""
    qt: int = CFG.query_tile
    st: int = CFG.tile_stride
    ys: np.ndarray = np.arange(0, h - qt + 1, st)
    xs: np.ndarray = np.arange(0, w - qt + 1, st)
    ys, xs = ys + (h - qt - ys[-1]) // 2, xs + (w - qt - xs[-1]) // 2
    return np.array([(int(y), int(x)) for y in ys for x in xs])


def centre_tile(img: np.ndarray, tl: np.ndarray) -> int:
    """The index of the tile whose centre is nearest the image's centre."""
    qt: int = CFG.query_tile
    d: np.ndarray = np.hypot(tl[:, 0] + qt / 2.0 - img.shape[0] / 2.0, tl[:, 1] + qt / 2.0 - img.shape[1] / 2.0)
    return int(np.argmin(d))


def open_reader(p: Pick) -> SlideReader:
    """The reader of the pick's slide."""
    return open_slide(p.slide, DATASET)


def cells() -> BlockMapCells:
    """The recipe's `BlockMapCells`, not built on a slide: it makes a photo's tile maps and holds the map provider."""
    return BlockMapCells(CFG.geometry(), CFG.layout(), lambda: MAPS[CFG.rep](CFG, DEVICE), DEVICE, 0, CFG.tile_size, CFG.overlap)


def search(c: BlockMapCells) -> SlideSearch:
    """The recipe's `SlideSearch` on `c`: the parameters `RetrieverPhaseTiles.__init__` gives it."""
    return SlideSearch(c, CFG.layout(), move_px=CFG.pool_px, score=PHASETILES_SCORE, tile_size=CFG.tile_size, overlap=CFG.overlap,
                       raw_topk=CFG.raw_topk, min_sep_tiles=CFG.min_sep_tiles)


def crop_grid(level: int, ds: float, crop_l0: Tuple[float, float, float, float]) -> PatchGrid:
    """The lattice of a crop (x, y, w, h in level-0 px) as one region: what `SlideLevels.geometry` makes of a tissue region."""
    region: TissueRegion = TissueRegion(x=crop_l0[0], y=crop_l0[1], w=crop_l0[2], h=crop_l0[3], index=0)
    return region_grids([region], ds=ds, level=level, tile_size=CFG.tile_size, overlap=CFG.overlap)[0]


def box_corners(x: float, y: float, w: float, h: float) -> np.ndarray:
    """[4, 2] (x, y) corners of a box, clockwise from the top-left."""
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q: np.ndarray = np.concatenate([np.asarray(pts, np.float64), np.ones((len(pts), 1))], axis=1) @ h.T
    return q[:, :2] / q[:, 2:3]


def photo_to_l0(p: Pick, pts: np.ndarray) -> np.ndarray:
    """Points (x, y) [n, 2] of the photo as it is -> level-0 px, by stage 3's homography."""
    return _apply(p.h_l0, pts)


def turned_to_l0(p: Pick, pts: np.ndarray) -> np.ndarray:
    """Points (x, y) [n, 2] of the photo turned by `p.rotation` -> level-0 px: stage 3's homography is of the photo as it is, so they are
    brought back first (`back_map`, the repo's `unrotate_points` as a matrix)."""
    back: np.ndarray = back_map((int(p.photo.shape[0]), int(p.photo.shape[1])), p.rotation)
    return _apply(p.h_l0 @ back, pts)


def crop_px(pts_l0: np.ndarray, x0: float, y0: float, ds: float) -> np.ndarray:
    """Level-0 points [n, 2] -> level px from a crop's top-left corner (x0, y0 level-0)."""
    return (np.asarray(pts_l0, np.float64) - np.array([x0, y0], dtype=np.float64)) / ds


def phase_rgb(m: torch.Tensor, band: int) -> np.ndarray:
    """Channels 3 * band .. 3 * band + 2 of a map [C, H, W] (unit vectors, -1..1) as an RGB image [H, W, 3] in 0..1."""
    return ((m[3 * band:3 * band + 3].float().permute(1, 2, 0).numpy() + 1.0) / 2.0).clip(0.0, 1.0)


def load_walk(results: Path, role: str) -> Dict[str, Any]:
    """The walk file s03_crop wrote for `role`."""
    path: Path = results / 'phasetiles' / WALK_STEP / f'walk_{role}.pt'
    if not path.is_file():
        raise SystemExit('run s03_crop first')
    return torch.load(path, weights_only=False)


def walk_list(w: Dict[str, Any]) -> pd.DataFrame:
    """The walk's candidate list as a table (`LIST_COLUMNS`), best first."""
    return pd.DataFrame(w['list'], columns=list(LIST_COLUMNS))


def results_of(out: Path) -> Path:
    """The results root of a step's output directory (`<results>/phasetiles/<step>`)."""
    return out.parent.parent


def wrap(text: str, width_in: float, fontsize: float = 10.0) -> str:
    """`text` broken into lines that fit `width_in` inches at `fontsize` points (its own line breaks kept)."""
    chars: int = max(12, int(width_in * 72.0 / (fontsize * CHAR_EM)))
    return '\n'.join(textwrap.fill(line, chars, break_long_words=False, break_on_hyphens=False) for line in text.split('\n'))


def panel_title(ax: Axes, text: str, width_in: float, fontsize: float = 10.0) -> None:
    """A panel's title wrapped to the panel's width."""
    ax.set_title(wrap(text, width_in, fontsize), fontsize=fontsize)


def suptitle(fig: Figure, text: str, fontsize: float = 11.0) -> None:
    """The figure's title wrapped to the figure's width: never wider than the figure."""
    fig.suptitle(wrap(text, 0.92 * fig.get_figwidth(), fontsize), fontsize=fontsize)


def bare(ax: Axes) -> None:
    """A picture panel without ticks (its size is said in a label or the title)."""
    ax.set_xticks([])
    ax.set_yticks([])


def text_lines(text: str, width_in: float, fontsize: float) -> int:
    """The number of lines `text` takes wrapped to `width_in` inches at `fontsize` points (0 for an empty text)."""
    return wrap(text, width_in, fontsize).count('\n') + 1 if text.strip() else 0


def text_height_in(lines: int, fontsize: float) -> float:
    """The height in inches of `lines` text lines at `fontsize` points."""
    return lines * fontsize * LINE_EM / 72.0


@dataclass(frozen=True, eq=False)
class PictureGrid:
    """A figure of panels on a fixed-inch grid (`picture_grid`): the panels, the colourbar axes, and where a legend can go."""
    fig: Figure
    axes: List[List[Axes]]                       # [row][panel], the panels in the order of the grid's `rows`
    cbar: Optional[Axes]                         # the shared colourbar on the right (when asked for)
    cbars: Dict[Tuple[int, int], Axes]           # (row, panel) -> the colourbar right of that panel
    side_x: float                                # the left of the side band (figure fraction)
    top_y: float                                # the top of the first row's title band (figure fraction)


def picture_grid(rows: Sequence[Sequence[int]], panel_in: float, gap_in: float, label_in: float, suptitle_text: str, titles: Sequence[Sequence[str]],
                 foot_in: Sequence[float], cbar: bool = False, cbar_rows: Optional[Tuple[int, int]] = None, cbar_cells: Sequence[Tuple[int, int]] = (),
                 aspects: Optional[Sequence[Sequence[Optional[float]]]] = None, cbar_in: float = CBAR_IN, side_in: float = 0.0, legend_in: float = 0.0,
                 title_size: float = 10.0, sup_size: float = 11.0) -> PictureGrid:
    """A figure of panels laid on a fixed grid in inches (no constrained or tight layout): every panel `panel_in` wide, `gap_in` between all columns,
    each row left-aligned on the same columns. `rows[r]` lists the column spans of row r's panels (1 = one column; a panel of span s starts at its
    column and is s * panel_in + (s - 1) * gap_in wide, whatever colourbar columns lie under it). A panel is as tall as its `aspects` entry (height / width) times its width; an entry None, or no entry, takes
    the row's height (the tallest aspect in the row, `panel_in` when none is given); panels sit at the top of the row.
    `label_in`: room left of column 0 for tick labels and a y label; `titles[r][k]`: the panel's title (wrapped to its width; the row reserves its lines);
    `foot_in[r]`: room under row r for tick labels, an x label and anything hung below. `cbar`: one colourbar axes of fixed width right of the grid over
    the rows `cbar_rows` (all by default); `cbar_cells`: (row, panel) cells that get a colourbar right of the panel (their column gets `cbar_in` more).
    `side_in`: a band right of everything for a legend; `legend_in`: a band under everything. The figure size is the sum of these; the suptitle's band
    is as high as the wrapped text."""
    n_rows: int = len(rows)
    first_col: List[List[int]] = [[sum(r[:k]) for k in range(len(r))] for r in rows]
    n_cols: int = max(sum(r) for r in rows)
    extra: List[float] = [0.0] * n_cols
    rr: int
    kk: int
    for rr, kk in cbar_cells:
        extra[first_col[rr][kk] + rows[rr][kk] - 1] = cbar_in
    x_left: List[float] = []
    x: float = EDGE_IN + label_in
    c: int
    for c in range(n_cols):
        x_left.append(x)
        x += panel_in + extra[c] + gap_in
    grid_right: float = x_left[-1] + panel_in + extra[-1]
    width: float = grid_right + (cbar_in if cbar else 0.0) + side_in + EDGE_IN
    widths: List[List[float]] = [[rows[r][k] * panel_in + (rows[r][k] - 1) * gap_in for k in range(len(rows[r]))] for r in range(n_rows)]
    known: List[List[Optional[float]]] = [[None if aspects is None or aspects[r][k] is None else float(aspects[r][k]) * widths[r][k]      # type: ignore[arg-type]
                                           for k in range(len(rows[r]))] for r in range(n_rows)]
    row_h: List[float] = [max([h for h in known[r] if h is not None], default=panel_in) for r in range(n_rows)]
    title_h: List[float] = [TITLE_PAD_IN + text_height_in(max(text_lines(titles[r][k], widths[r][k], title_size) for k in range(len(rows[r]))), title_size)
                            for r in range(n_rows)]
    sup: str = wrap(suptitle_text, 0.92 * width, sup_size)
    sup_h: float = EDGE_IN + text_height_in(sup.count('\n') + 1, sup_size) + TITLE_PAD_IN
    height: float = sup_h + sum(title_h) + sum(row_h) + sum(foot_in) + ROW_GAP_IN * (n_rows - 1) + legend_in + EDGE_IN
    fig: Figure = plt.figure(figsize=(width, height))
    fig.suptitle(sup, fontsize=sup_size, x=0.5, y=1.0 - EDGE_IN / height, va='top')
    axes: List[List[Axes]] = []
    cbars: Dict[Tuple[int, int], Axes] = {}
    row_top: List[float] = []
    row_bottom: List[float] = []
    y: float = height - sup_h                    # inches from the figure's bottom
    r: int
    k: int
    for r in range(n_rows):
        top: float = y - title_h[r]
        row_top.append(top)
        row_bottom.append(top - row_h[r])
        line: List[Axes] = []
        for k in range(len(rows[r])):
            h: float = known[r][k] if known[r][k] is not None else row_h[r]            # type: ignore[assignment]
            left: float = x_left[first_col[r][k]]
            ax: Axes = fig.add_axes((left / width, (top - h) / height, widths[r][k] / width, h / height))
            if titles[r][k].strip():
                ax.set_title(wrap(titles[r][k], widths[r][k], title_size), fontsize=title_size)
            line.append(ax)
            if (r, k) in cbar_cells:
                cbars[(r, k)] = fig.add_axes(((left + widths[r][k] + CBAR_PAD_IN) / width, (top - h) / height, CBAR_W_IN / width, h / height))
        axes.append(line)
        y = top - row_h[r] - foot_in[r] - ROW_GAP_IN
    shared: Optional[Axes] = None
    if cbar:
        r0: int
        r1: int
        r0, r1 = cbar_rows if cbar_rows is not None else (0, n_rows - 1)
        shared = fig.add_axes(((grid_right + CBAR_PAD_IN) / width, row_bottom[r1] / height, CBAR_W_IN / width, (row_top[r0] - row_bottom[r1]) / height))
    GRIDS[fig] = panel_in
    return PictureGrid(fig=fig, axes=axes, cbar=shared, cbars=cbars, side_x=(grid_right + (cbar_in if cbar else 0.0) + 0.1) / width,
                       top_y=(height - sup_h) / height)


def in_view(ax: Axes, x: float, y: float) -> bool:
    """Whether the data point (x, y) lies inside the axes' current limits: a label outside them is not drawn."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    return bool(x0 <= x <= x1 and y0 <= y <= y1)


def _texts(fig: Figure) -> List[Tuple[str, Text]]:
    """Every visible, non-empty text artist of `fig` (titles, suptitle, axis labels, tick labels in view, legends, texts), named by kind and content."""
    found: List[Tuple[str, Text]] = []

    def add(kind: str, t: Text) -> None:
        if t.get_visible() and t.get_text().strip():
            found.append((f'{kind} "{t.get_text().strip()[:28]}"', t))

    t: Text
    for t in fig.texts:
        add('figure text', t)
    for leg in fig.legends:
        for t in leg.get_texts():
            add('legend text', t)
    axes: List[Axes] = [a for a in fig.axes if a.get_visible()]
    a: Axes
    for a in axes + [c for a in axes for c in a.child_axes]:
        add('title', a.title)
        add('x label', a.xaxis.label)
        add('y label', a.yaxis.label)
        for axis in (a.xaxis, a.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps: float = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks():
                if lo - eps <= tick.get_loc() <= hi + eps:
                    add('tick label', tick.label1)
        if a.get_legend() is not None:
            for t in a.get_legend().get_texts():
                add('legend text', t)
        for t in a.texts:
            add('text', t)
    return found


def _overlap(a: Bbox, b: Bbox) -> bool:
    return bool(min(a.x1, b.x1) - max(a.x0, b.x0) > OVERLAP_PX and min(a.y1, b.y1) - max(a.y0, b.y0) > OVERLAP_PX)


def layout_report(fig: Figure) -> List[str]:
    """Draws `fig` and lists what is wrong with its layout: two text artists whose boxes overlap, a text outside the figure, a text anchored in data
    coordinates outside its axes (and not clipped), and two axes that overlap (colorbars and child axes count as axes). An empty list: all is well."""
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    problems: List[str] = []
    named: List[Tuple[str, Text]] = _texts(fig)
    boxes: List[Bbox] = [t.get_window_extent(renderer) for _, t in named]
    fb: Bbox = fig.bbox
    i: int
    j: int
    for i in range(len(named)):
        b: Bbox = boxes[i]
        if b.x0 < fb.x0 - OVERLAP_PX or b.x1 > fb.x1 + OVERLAP_PX or b.y0 < fb.y0 - OVERLAP_PX or b.y1 > fb.y1 + OVERLAP_PX:
            problems.append(f'{named[i][0]} is outside the figure')
        for j in range(i + 1, len(named)):
            if _overlap(b, boxes[j]):
                problems.append(f'{named[i][0]} overlaps {named[j][0]}')
    ax: Axes
    for ax in [a for a in fig.axes if a.get_visible()]:
        t: Text
        for t in ax.texts:
            if t.get_clip_on() or not t.get_visible() or not t.get_transform().contains_branch(ax.transData):
                continue
            pos: Tuple[float, float] = t.get_position()
            if not in_view(ax, float(pos[0]), float(pos[1])):
                problems.append(f'text "{t.get_text().strip()[:28]}" is anchored outside its axes')
    axes: List[Axes] = [a for a in fig.axes if a.get_visible()]
    ext: List[Bbox] = [a.get_window_extent(renderer) for a in axes]
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            if _overlap(ext[i], ext[j]):
                problems.append(f'axes {i} overlaps axes {j}')
    return problems


def check_layout(fig: Figure, name: str) -> None:
    """Prints `layout: <name> ok` or one `layout: <name>: <problem>` line a problem (the first MAX_PROBLEMS); a picture grid's figure also says its
    panel size and the figure's size in inches."""
    problems: List[str] = layout_report(fig)
    info: str = f' (picture grid: panel {GRIDS[fig]:.2f} in, figure {fig.get_figwidth():.2f} x {fig.get_figheight():.2f} in)' if fig in GRIDS else ''
    if not problems:
        print(f'layout: {name} ok{info}', flush=True)
    elif info:
        print(f'layout: {name}:{info}', flush=True)
    p: str
    for p in problems[:MAX_PROBLEMS]:
        print(f'layout: {name}: {p}', flush=True)
    if len(problems) > MAX_PROBLEMS:
        print(f'layout: {name}: ... and {len(problems) - MAX_PROBLEMS} more', flush=True)


def save_checked(fig: Figure, stem: Path) -> Path:
    """`save_figure`, after the layout report of the figure is printed."""
    check_layout(fig, stem.name)
    return save_figure(fig, stem)
