"""The geometry of a real photo against its scan (pure numpy / cv2): the quarter turns, which quarter turn and angle a photo -> scan map leaves,
the grid of photo tiles whose places tile the photo's footprint, and the tiles of the photo cut with part of the map put right (the angle, the
scale, a scale error, a turn error). Only what the card uses."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from locascope.training.Card.Contract import TILE


def quarter_turn(k: int, w: int, h: int) -> np.ndarray:
    """The 3x3 matrix taking pixel (x, y) of a w x h image to where `np.rot90(img, k)` puts it."""
    if k == 0:
        return np.eye(3)
    if k == 1:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1.0], [0.0, 0.0, 1.0]])
    if k == 2:
        return np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])
    return np.array([[0.0, -1.0, h - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def check_quarter_turns() -> None:
    """`quarter_turn` against `np.rot90` itself, on a small image."""
    w: int = 7
    h: int = 5
    img: np.ndarray = np.arange(w * h).reshape(h, w)
    k: int
    y: int
    x: int
    for k in range(4):
        turned: np.ndarray = np.rot90(img, k)
        m: np.ndarray = quarter_turn(k, w, h)
        for y in range(h):
            for x in range(w):
                uv: np.ndarray = m @ np.array([x, y, 1.0])
                assert turned[int(round(uv[1])), int(round(uv[0]))] == img[y, x], (k, x, y)


def facing(hb: np.ndarray, w: int, h: int) -> Tuple[int, float, float, np.ndarray]:
    """For `hb` (photo px -> px of a w x h box): the quarter turns of the box that bring it nearest the photo's orientation, the angle in
    degrees that is left, the scale (box px per photo px) and the matrix photo px -> px of the turned box."""
    best: Optional[Tuple[float, int, float, float, np.ndarray]] = None
    k: int
    for k in range(4):
        m: np.ndarray = quarter_turn(k, w, h) @ hb
        a: np.ndarray = m[:2, :2]
        s: float = float(np.sqrt(abs(np.linalg.det(a))))
        dev: float = float(np.linalg.norm(a / s - np.eye(2)))
        if best is None or dev < best[0]:
            best = (dev, k, s, float(np.degrees(np.arctan2(a[1, 0], a[0, 0]))), m)
    assert best is not None
    return best[1], best[3], best[2], best[4]


def raw_turn(hb: np.ndarray) -> int:
    """The quarter turn k of a photo tile (np.rot90(tile, k)) that brings it nearest the scan's orientation."""
    a: np.ndarray = hb[:2, :2] / np.sqrt(abs(np.linalg.det(hb[:2, :2])))
    best: Tuple[float, int] = (1e9, 0)
    k: int
    for k in range(4):
        q: np.ndarray = quarter_turn(k, TILE, TILE)[:2, :2]
        dev: float = float(np.linalg.norm(a @ np.linalg.inv(q) - np.eye(2)))
        best = min(best, (dev, k))
    return best[1]


def photo_grid(hb: np.ndarray, h_img: int, w_img: int, valid: np.ndarray) -> List[Tuple[int, int]]:
    """Top-lefts (y, x) in photo px of the 256 px photo tiles whose PLACES (256 level px squares at the tile centres) tile the photo's
    footprint without overlapping: centres every ceil(256 / s) + 1 photo px (s = level px a photo px), far enough from the photo's edge that
    the 256 level px square (and the 256 photo px raw tile) lies in the photo, the grid centred; only tiles wholly in `valid`."""
    s: float = float(np.sqrt(abs(np.linalg.det(hb[:2, :2]))))
    foot: float = TILE / s                                                              # a place's side in photo px
    stride: int = int(np.ceil(foot)) + 1
    half: float = max(foot, TILE) / 2 + 4
    out: List[Tuple[int, int]] = []

    def centres(n: int) -> np.ndarray:
        span: float = n - 2 * half
        if span < 0:
            return np.zeros(0)
        k: int = int(span // stride) + 1
        return half + (span - (k - 1) * stride) / 2 + np.arange(k) * stride

    cy: float
    cx: float
    y: int
    x: int
    for cy in centres(h_img):
        for cx in centres(w_img):
            y, x = int(round(cy - (TILE - 1) / 2)), int(round(cx - (TILE - 1) / 2))
            if valid[y:y + TILE, x:x + TILE].mean() > 0.98:
                out.append((y, x))
    return out


def _warp_tile(photo_rgb: np.ndarray, lin: np.ndarray, xc: float, yc: float) -> Optional[np.ndarray]:
    """The photo area round (xc, yc) (photo px) resampled into a TILE tile by the linear map `lin` (the tile's centre = the area's), None when
    the area runs off the photo."""
    h: int = photo_rgb.shape[0]
    w: int = photo_rgb.shape[1]
    c_o: np.ndarray = np.array([(TILE - 1) / 2, (TILE - 1) / 2])
    m: np.ndarray = np.hstack([lin, (c_o - lin @ np.array([xc, yc]))[:, None]])
    cover: np.ndarray = cv2.warpAffine(np.ones((h, w), np.uint8), m, (TILE, TILE), flags=cv2.INTER_NEAREST)
    return cv2.warpAffine(photo_rgb, m, (TILE, TILE), flags=cv2.INTER_LINEAR) if cover.all() else None


def geometry_variants(photo_rgb: np.ndarray, hb: np.ndarray, xc: float, yc: float, scales: Sequence[float]
                      ) -> Tuple[float, float, Dict[str, Optional[np.ndarray]], Dict[float, Optional[np.ndarray]]]:
    """The photo area round (xc, yc) (photo px) resampled into a 256 RGB tile ON THE SCAN'S ORIENTATION, with what of the photo -> scan map `hb`
    (linear part A = s R(theta)) is put right: theta = q + phi, q the nearest quarter turn. Returns s, phi (deg), the tiles
      angle    R(theta)      the angle put right, the scale left (256 photo px ~ 230 scan px)
      scale    s R(q)        the scale put right, the angle left over kept
    and the sweep f in `scales`: f A (the H tile magnified by f against the scan). A tile is None where the area runs off the photo."""
    a: np.ndarray = hb[:2, :2]
    s_: float = float(np.sqrt(abs(np.linalg.det(a))))
    theta: float = float(np.arctan2(a[1, 0], a[0, 0]))
    q: float = float(np.round(theta / (np.pi / 2)) * (np.pi / 2))

    def rot(t: float) -> np.ndarray:
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    kept: Dict[str, Optional[np.ndarray]] = {'angle': _warp_tile(photo_rgb, rot(theta), xc, yc), 'scale': _warp_tile(photo_rgb, s_ * rot(q), xc, yc)}
    sweep: Dict[float, Optional[np.ndarray]] = {float(f_): _warp_tile(photo_rgb, f_ * a, xc, yc) for f_ in scales}
    return s_, float(np.degrees(theta - q)), kept, sweep


def turn_variants(photo_rgb: np.ndarray, hb: np.ndarray, xc: float, yc: float, turns: Sequence[int]) -> Dict[str, np.ndarray]:
    """The H tile (A = H's linear part) of the photo area round (xc, yc), turned by each of `turns` degrees more (`Hr+d`): {geom: rgb};
    a variant whose area runs off the photo is left out."""
    a: np.ndarray = hb[:2, :2]
    out: Dict[str, np.ndarray] = {}
    d: int
    for d in turns:
        t: float = float(np.radians(d))
        got: Optional[np.ndarray] = _warp_tile(photo_rgb, np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ a, xc, yc)
        if got is not None:
            out[f'Hr{d:+d}'] = got
    return out
