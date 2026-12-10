"""phasetiles demo, shared by steps 2-5: the photo, how it and its slide are opened, the map provider and the search object of
`phasetiles:localphase` (built from the repo's recipe, nothing re-tuned), and the walk file s03_crop writes and s04_tiles / s05_list read.

Everything runs on the CPU. The real photos only illustrate: nothing here selects a setting or trains. Imported by the steps; it has no main.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from locascope.cli.metrics.LocalizationAccuracy import back_map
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
