"""phasetiles demo: the crop round a photo's true place, and the cached windows that rank above the true window and lie near that place.

Shared by s00_pick (which photos have such a competitor) and s03_crop (the crop that holds it). numpy and pandas only: no torch, no slide.

The whole slide's list is the cache's stage 2 output (`CandidateSet.rows`): window top-left x0, y0 (level-0, shift included) and the window's size
w0, h0 (level-0) at its rotation. A window's centre is its top-left plus half its size.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

MARGIN_PX: int = 2048                            # level px added to the turned photo's size on every side, at least
TILE_PX: int = 256                               # the recipe's tile_size (s03_crop asserts it)
POOL_PX: int = 96                                # the recipe's pool_px (s03_crop asserts it)
FOV_MIN: float = 2.0                             # a rival's centre is at least this many FoV from the true place
FOV_WANT: Tuple[float, float] = (2.0, 3.0)       # the distance the choice prefers, in FoV
FOV_MAX: float = 4.0                             # and at most this many
MAX_CROP_MP: float = 130.0                       # the largest crop, in million level px


def stage2_list(entry: Path) -> pd.DataFrame:
    """The whole slide's stage 2 list of a stage 3 entry (`.../stage1=<s1>/stage2=<s2>/stage3`), with each window's centre (centre_x, centre_y; level-0)."""
    s2: str = entry.parent.name.split('=', 1)[1]
    path: Path = entry.parent.parent / 'stage2' / f'output_{s2}.csv'
    if not path.is_file():
        raise SystemExit(f'no stage 2 list at {path}')
    lst: pd.DataFrame = pd.read_csv(path)
    lst['centre_x'] = lst['x0'] + lst['w0'] / 2.0
    lst['centre_y'] = lst['y0'] + lst['h0'] / 2.0
    return lst


def fov_l0(w0: float, h0: float, det: float) -> float:
    """The photo's footprint in level 0, its long side: max(w0, h0) times the scale of the fitted homography's linear part (`det` = h00 h11 - h01 h10)."""
    return float(max(w0, h0) * math.sqrt(abs(det)))


def above(lst: pd.DataFrame, index: int, rank: int, centre_l0: Tuple[float, float], fov: float) -> pd.DataFrame:
    """The photo's windows that rank before `rank` (any rotation), with d_px (their centre to `centre_l0`, level-0) and d_fov = d_px / fov."""
    ab: pd.DataFrame = lst[(lst['index'] == index) & (lst['rank'] < rank)].copy()
    ab['d_px'] = np.hypot(ab['centre_x'] - centre_l0[0], ab['centre_y'] - centre_l0[1])
    ab['d_fov'] = ab['d_px'] / fov
    return ab


def fov_gap(d_fov: float) -> float:
    """How far a distance in FoV lies from the wanted interval (0 inside it)."""
    return float(max(FOV_WANT[0] - d_fov, d_fov - FOV_WANT[1], 0.0))


def rival(ab: pd.DataFrame) -> Optional[pd.Series]:
    """The window of `ab` whose distance is within FOV_MIN..FOV_MAX FoV and nearest the wanted interval (the smaller rank on a tie); None when there is none."""
    near: pd.DataFrame = ab[ab['d_fov'].between(FOV_MIN, FOV_MAX)]
    if not len(near):
        return None
    gap: pd.Series = near['d_fov'].map(fov_gap)
    best: pd.DataFrame = near.assign(gap=gap).sort_values(['gap', 'rank'])
    return best.iloc[0]


def margins(true_wh: Tuple[float, float], ds: float, centre_l0: Tuple[float, float], r: Optional[pd.Series]) -> Tuple[int, int]:
    """(mx, my): the level px added on each side in x and y: at least MARGIN_PX, and enough that `r`'s whole window plus the pool and half a tile is inside."""
    if r is None:
        return MARGIN_PX, MARGIN_PX
    reach: int = POOL_PX + TILE_PX // 2
    need_x: float = abs(float(r['centre_x']) - centre_l0[0]) / ds + float(r['w0']) / ds / 2.0 + reach - true_wh[0] / 2.0
    need_y: float = abs(float(r['centre_y']) - centre_l0[1]) / ds + float(r['h0']) / ds / 2.0 + reach - true_wh[1] / 2.0
    return max(MARGIN_PX, int(math.ceil(need_x))), max(MARGIN_PX, int(math.ceil(need_y)))


def crop_box(true_wh: Tuple[float, float], ds: float, centre_l0: Tuple[float, float], m: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """(x0, y0, cw, ch): the crop's top-left (level-0) and size (level px), centred on `centre_l0`, the turned photo's size plus margins `m`, up to whole tiles."""
    cw: int = int(math.ceil((true_wh[0] + 2 * m[0]) / TILE_PX)) * TILE_PX
    ch: int = int(math.ceil((true_wh[1] + 2 * m[1]) / TILE_PX)) * TILE_PX
    x0: int = int(round(centre_l0[0] - cw * ds / 2))
    y0: int = int(round(centre_l0[1] - ch * ds / 2))
    return x0, y0, cw, ch


def inside(ab: pd.DataFrame, box: Tuple[int, int, int, int], ds: float) -> pd.Series:
    """Per window of `ab`: whether it, plus the pool and half a tile on every side, lies wholly in the crop `box`."""
    x0, y0, cw, ch = box
    reach: float = (POOL_PX + TILE_PX // 2) * ds
    return ((ab['centre_x'] - ab['w0'] / 2.0 - reach >= x0) & (ab['centre_x'] + ab['w0'] / 2.0 + reach <= x0 + cw * ds)
            & (ab['centre_y'] - ab['h0'] / 2.0 - reach >= y0) & (ab['centre_y'] + ab['h0'] / 2.0 + reach <= y0 + ch * ds))
