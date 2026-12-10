"""phasetiles demo: the crop round a photo's true place, the photo's true rotation and the rank of its true place in the cached list.

Shared by s00_pick and s03_crop. numpy and pandas only: no torch, no slide.

The whole slide's list is the cache's stage 2 output (`CandidateSet.rows`): window top-left x0, y0 (level-0, shift included) and the window's size
w0, h0 (level-0) at its rotation. A window's centre is its top-left plus half its size.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

MARGIN_PX: int = 2048                            # level px added to the turned photo's size on every side, at least
TILE_PX: int = 256                               # the recipe's tile_size (s03_crop asserts it)
POOL_PX: int = 96                                # the recipe's pool_px (s03_crop asserts it)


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


def true_rotation(h00: float, h01: float, h10: float, h11: float) -> Tuple[int, float]:
    """(rotation, snap_err_deg): the retriever's `rotation` (0/90/180/270, np.rot90 counter-clockwise) that turns the photo upright against the slide, and how far
    the homography's angle is from it. The homography (photo as it is -> level 0) has the linear part s R(theta) (x right, y down, theta = atan2(h10 - h01, h00 + h11));
    one counter-clockwise turn maps the turned photo's px back to the photo's by A = [[0, -1], [1, 0]] (`unrotate_points`), so `rotation` = 90 k with H A^k = s R(theta + 90 k)
    closest to no turn: k = round(-theta / 90) mod 4."""
    theta: float = math.degrees(math.atan2(h10 - h01, h00 + h11))
    k: int = int(round(-theta / 90.0)) % 4
    err: float = abs((theta + 90.0 * k + 180.0) % 360.0 - 180.0)
    return 90 * k, float(err)


def hit_ranks(lst: pd.DataFrame, index: int, centre_l0: Tuple[float, float], tol_l0: float, rotation: int) -> Tuple[float, float]:
    """(rank, rank_any_rot): the best `rank` of the photo's listed windows whose centre is within `tol_l0` (level-0 px) of `centre_l0`, among those of `rotation` and among
    those of any rotation; NaN when the list holds none."""
    mine: pd.DataFrame = lst[lst['index'] == index]
    d: pd.Series = np.hypot(mine['centre_x'] - centre_l0[0], mine['centre_y'] - centre_l0[1])
    near: pd.DataFrame = mine[d <= tol_l0]
    same: pd.DataFrame = near[near['rotation'].astype(int) == rotation]
    return (float(same['rank'].min()) if len(same) else float('nan')), (float(near['rank'].min()) if len(near) else float('nan'))


def crop_box(true_wh: Tuple[float, float], ds: float, centre_l0: Tuple[float, float]) -> Tuple[int, int, int, int]:
    """(x0, y0, cw, ch): the crop's top-left (level-0) and size (level px), centred on `centre_l0`, the turned photo's size plus MARGIN_PX on every side, up to whole tiles."""
    cw: int = int(math.ceil((true_wh[0] + 2 * MARGIN_PX) / TILE_PX)) * TILE_PX
    ch: int = int(math.ceil((true_wh[1] + 2 * MARGIN_PX) / TILE_PX)) * TILE_PX
    x0: int = int(round(centre_l0[0] - cw * ds / 2))
    y0: int = int(round(centre_l0[1] - ch * ds / 2))
    return x0, y0, cw, ch

