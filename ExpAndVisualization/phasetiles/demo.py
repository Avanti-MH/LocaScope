"""phasetiles demo, shared by steps 2-5: the two photos, how they and their slide are opened, the map provider and the search object of
`phasetiles:localphase` (built from the repo's recipe, nothing re-tuned), and the walk file s03_crop writes and s04_tiles / s05_list read.

Everything runs on the CPU. The real photos only illustrate: nothing here selects a setting or trains. Imported by the steps; it has no main.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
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
from ExpAndVisualization.phasetiles.s00_pick import STAGE3_ID, det_of

CFG: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
#: the only place the two photos are named: role -> (slide, photo index)
SELECTED: Dict[str, Tuple[str, int]] = {'main': ('S1151088,G7E,111220', 150), 'contrast': ('S1104233,G7E,110208', 20)}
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
C_RIVAL: str = '#b9770e'                         # the cached window that ranks above the true one and lies 2-4 FoV away
#: the columns that name a window in the stage 2 list and in stage 3's output (check L: they agree at the photo's rank)
WINDOW_KEY: Tuple[str, ...] = ('region', 'lattice', 'row', 'col', 'rotation')
CHAR_EM: float = 0.6                             # the width of an average character in font sizes (a little wide, so a wrapped line stays inside its width)
OVERLAP_PX: float = 1.0                          # two boxes overlap when they share more than this many pixels in both directions
MAX_PROBLEMS: int = 20                           # the problems printed for one figure


@dataclass(frozen=True, eq=False)
class Pick:
    """One chosen photo: its place in the slide, the rotation and level stage 3 answered with, and its pixels."""
    role: str
    slide: str
    index: int
    level: int
    ds: float
    rotation: int
    slide_rank: int                              # the photo's rank in the whole slide's cached list
    centre_l0: Tuple[float, float]               # the confirmed place (level-0 px)
    h_l0: np.ndarray                             # stage 3's homography: photo px -> level-0 px
    photo: np.ndarray                            # RGB, not turned
    det: float                                   # the determinant of the homography's linear part (its footprint's scale, squared)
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
        mine: pd.DataFrame = rows[(rows['index'] == index) & (rows['rank'] == r['rank'])]
        if len(mine) != 1:
            raise SystemExit(f'{role}: {len(mine)} stage 3 rows of {slide} index {index} rank {r["rank"]}, expected one')
        lst: pd.DataFrame = cropbox.stage2_list(Path(str(r['entry'])))
        mine_list: pd.DataFrame = lst[lst['index'] == index].sort_values('rank')
        cached: pd.DataFrame = mine_list[mine_list['rank'] == r['rank']]
        if len(cached) != 1:
            raise SystemExit(f'{role}: {len(cached)} rows of rank {r["rank"]} of index {index} in the slide\'s stage 2 list, expected one')
        key: List[str] = list(WINDOW_KEY)
        if [cached.iloc[0][k] for k in key] != [mine.iloc[0][k] for k in key]:
            raise SystemExit(f'CHECK L failed, {role}: the stage 2 list\'s window of rank {r["rank"]} is {cached.iloc[0][key].tolist()}, '
                             f'stage 3\'s is {mine.iloc[0][key].tolist()}')
        file: Path = dict(photos_of(slide, dataset=DATASET))[index]
        bgr: np.ndarray = cv2.imread(str(file))
        if bgr is None:
            raise SystemExit(f'{role}: cannot read {file}')
        out.append(Pick(role=role, slide=slide, index=index, level=int(r['level']), ds=float(r['ds']), rotation=int(r['rotation']),
                        slide_rank=int(r['rank']), centre_l0=(float(r['x0']), float(r['y0'])), h_l0=stage3_h_l0(mine.iloc[0]),
                        photo=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det=det_of(mine.iloc[0]), slide_list=mine_list.reset_index(drop=True)))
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
    """Prints `layout: <name> ok` or one `layout: <name>: <problem>` line a problem (the first MAX_PROBLEMS)."""
    problems: List[str] = layout_report(fig)
    if not problems:
        print(f'layout: {name} ok', flush=True)
    p: str
    for p in problems[:MAX_PROBLEMS]:
        print(f'layout: {name}: {p}', flush=True)
    if len(problems) > MAX_PROBLEMS:
        print(f'layout: {name}: ... and {len(problems) - MAX_PROBLEMS} more', flush=True)


def save_checked(fig: Figure, stem: Path) -> Path:
    """`save_figure`, after the layout report of the figure is printed."""
    check_layout(fig, stem.name)
    return save_figure(fig, stem)
