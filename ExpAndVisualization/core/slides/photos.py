"""A real photo against its scan: the photo's geometry on the scan, the tiles it is cut into, and the geometries of a query tile.

The names of a geometry. `raw` is the untransformed image: the scan tile itself, or the photo as it is, turned to the scan's quarter turn. `H` is the photo-side image warped by the
homography H into the scan's geometry (the scan's grid); `invH` is the scan-side image warped by H^-1 into the photo's geometry (the photo's grid, scale and residual angle). `H*s<f>`
is H magnified by f, `H*r<d>` is H turned d degrees more; `H-angle` / `H-scale` put the photo's angle / scale right and keep the other as it is (`geometry_queries`).

Contents: the quarter turns and the photo grid (pure numpy / cv2), `PhotoGeometry` (the box round the photo's footprint, hb, the NCC against the scan), `tiles_at` (one photo tile in
every geometry), `PlacedPhoto` (a listed photo with its accepted H), `photo_window` (a photo as a stage 2 query), `region_holding`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from locascope.cli.bench.BenchCommon import turned_to_photo
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.stage2_retrieval.Context import query_dims

from ExpAndVisualization.core.contract import TILE, Condition
from ExpAndVisualization.core.slides.homographies import CHECKLIST_TOL_PX
from ExpAndVisualization.core.slides.reading import grey_np

SCALES: Tuple[float, ...] = (0.71, 0.80, 0.89, 0.95, 1.05, 1.12, 1.25, 1.41)      # `H*s<f>`: the H tile magnified by f
TURNS: Tuple[int, ...] = (2, 5, 10, 20)   # `H*r<d>`: the H tile turned d degrees more (10, 20: C1 / D1's turn axis)
SAME_PX: float = CHECKLIST_TOL_PX             # level-0 px: an H must put the photo's centre within this of the checklist's confirmed place
BOX_MARGIN: int = 32              # level-0 px added each side of the footprint box


# ----------------------------------------------------------------------------------------------------------------------------------
# quarter turns, the photo grid, the tiles of the photo cut with part of the map put right
# ----------------------------------------------------------------------------------------------------------------------------------

def quarter_turn(k: int, w: int, h: int) -> np.ndarray:
    """The 3x3 matrix taking pixel (x, y) of a w x h image to where `np.rot90(img, k)` puts it."""
    if k == 0:
        return np.eye(3)
    if k == 1:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1.0], [0.0, 0.0, 1.0]])
    if k == 2:
        return np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])
    return np.array([[0.0, -1.0, h - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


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


def warp_tile(photo_rgb: np.ndarray, lin: np.ndarray, xc: float, yc: float) -> Optional[np.ndarray]:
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

    kept: Dict[str, Optional[np.ndarray]] = {'angle': warp_tile(photo_rgb, rot(theta), xc, yc), 'scale': warp_tile(photo_rgb, s_ * rot(q), xc, yc)}
    sweep: Dict[float, Optional[np.ndarray]] = {float(f_): warp_tile(photo_rgb, f_ * a, xc, yc) for f_ in scales}
    return s_, float(np.degrees(theta - q)), kept, sweep


def turn_variants(photo_rgb: np.ndarray, hb: np.ndarray, xc: float, yc: float, turns: Sequence[int]) -> Dict[str, np.ndarray]:
    """The H tile (A = H's linear part) of the photo area round (xc, yc), turned by each of `turns` degrees more (`H*r+d`): {geom: rgb};
    a variant whose area runs off the photo is left out."""
    a: np.ndarray = hb[:2, :2]
    out: Dict[str, np.ndarray] = {}
    d: int
    for d in turns:
        t: float = float(np.radians(d))
        got: Optional[np.ndarray] = warp_tile(photo_rgb, np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ a, xc, yc)
        if got is not None:
            out[f'H*r{d:+d}'] = got
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# a photo on its scan and its tiles
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Variants:
    """What a raw tile's photo area gives with a part of the photo -> scan map put right (`geometry_variants`)."""
    s: float                                              # level px a photo px (about 0.89)
    phi: float                                            # degrees left after the nearest quarter turn
    rgb: Dict[str, Optional[np.ndarray]]                  # 'angle' | 'scale' -> uint8 [TILE, TILE, 3], None where the area runs off the photo
    sweep_rgb: Dict[float, Optional[np.ndarray]]          # f in `SCALES` -> the H tile magnified by f


@dataclass
class PhotoTile:
    slide: str
    photo: int
    tile: str                                             # 'y_x': the top-left in photo px
    geom: str                                             # 'H' | 'H*r<+d>' | 'raw'
    rgb: np.ndarray                                       # uint8 [TILE, TILE, 3]
    turn: int                                             # the quarter turns that bring the tile to the scan's orientation (raw only; 0 else)
    cy: float                                             # the place's centre, level px
    cx: float
    x0: float                                             # level-0 centre of the photo
    y0: float
    variants: Optional[Variants] = None                   # raw only


@dataclass
class PhotoGeometry:
    """What one photo and its homography give on the scan: the box round its footprint read at the level, the photo -> box map and the photo on the box's grid."""
    real: np.ndarray                    # uint8 [h, w, 3], the photo
    hb: np.ndarray                      # photo px -> box px
    ox: int                             # the box's top-left, level-0 px
    oy: int
    bw: int                             # the box's size, level px
    bh: int
    ds: float
    cx: float                           # the level-0 centre the box was cut round (x0, y0 of PhotoTile)
    cy: float
    phi: float                          # degrees left after the nearest quarter turn
    s: float                            # level px a photo px
    ncc: float                          # the photo against the scan warped onto it (invH), on `valid`
    valid: np.ndarray                   # bool [h, w]
    real_in_box: np.ndarray             # the photo on the box's pixel grid (H)
    real_cover: np.ndarray              # where `real_in_box` holds the photo (eroded)
    k_raw: int                          # the quarter turns that set the photo upright (`raw_turn`)


def photo_geometry(real: np.ndarray, h_l0: np.ndarray, centre_l0: Tuple[float, float], reader: Any, level: int, ds: float, margin: int) -> Optional[PhotoGeometry]:
    """The geometry of a photo with `h_l0` (photo px -> level-0 px): the box round the footprint (+ `margin` level-0 px), hb = S(1/ds) T(-ox, -oy) h_l0, the scan warped back
    onto the photo (invH), the NCC on the valid area. None where the box does not read, det(hb) <= 0 or the valid area is under half of the photo. The gates on the NCC and the angle
    are the caller's."""
    h_img: int = real.shape[0]
    w_img: int = real.shape[1]
    corners: np.ndarray = np.array([[0, 0, 1], [w_img, 0, 1], [w_img, h_img, 1], [0, h_img, 1]], dtype=np.float64).T
    mapped: np.ndarray = h_l0 @ corners
    quad: np.ndarray = (mapped[:2] / mapped[2]).T
    cx: float = float(centre_l0[0])
    cy: float = float(centre_l0[1])
    half_x: float = float(np.abs(quad[:, 0] - cx).max()) + margin
    half_y: float = float(np.abs(quad[:, 1] - cy).max()) + margin
    ox: int = int(round(cx - half_x))
    oy: int = int(round(cy - half_y))
    bw: int = int(round(2 * half_x / ds))
    bh: int = int(round(2 * half_y / ds))
    box: Optional[np.ndarray] = reader.read(ox, oy, ReadSpec(bw, bh), ds, level=level)
    if box is None:
        return None
    hb: np.ndarray = np.array([[1.0 / ds, 0.0, -ox / ds], [0.0, 1.0 / ds, -oy / ds], [0.0, 0.0, 1.0]]) @ h_l0
    if np.linalg.det(hb[:2, :2]) <= 0:
        return None
    face: Tuple[int, float, float, np.ndarray] = facing(hb, bw, bh)
    inv: np.ndarray = np.linalg.inv(hb)
    inv_h: np.ndarray = cv2.warpPerspective(box, inv, (w_img, h_img), flags=cv2.INTER_LINEAR)
    cover: np.ndarray = cv2.warpPerspective(np.ones(box.shape[:2], np.uint8), inv, (w_img, h_img), flags=cv2.INTER_NEAREST)
    valid: np.ndarray = cv2.erode(cover, np.ones((15, 15), np.uint8)).astype(bool)
    if valid.mean() < 0.5:
        return None
    ncc: float = float(np.corrcoef(grey_np(real)[valid], grey_np(inv_h)[valid])[0, 1])
    real_in_box: np.ndarray = cv2.warpPerspective(real, hb, (bw, bh), flags=cv2.INTER_LINEAR)
    real_cover: np.ndarray = cv2.erode(cv2.warpPerspective(np.ones((h_img, w_img), np.uint8), hb, (bw, bh), flags=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
    return PhotoGeometry(real, hb, ox, oy, bw, bh, ds, cx, cy, face[1], face[2], ncc, valid, real_in_box, real_cover, raw_turn(hb))


def photo_scale(h_l0: np.ndarray, w: int, h: int) -> float:
    """s0: level-0 px a photo px at the centre of a w x h photo, the square root of the area scale (the Jacobian of h_l0 there)."""
    pts: np.ndarray = h_l0 @ np.array([[w / 2.0, w / 2.0 + 1.0, w / 2.0], [h / 2.0, h / 2.0, h / 2.0 + 1.0], [1.0, 1.0, 1.0]])
    pts = pts[:2] / pts[2]
    return float(np.sqrt(abs(np.linalg.det(np.stack([pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]])))))


def scan_read(h_l0: np.ndarray, w: int, h: int, reader: Any) -> Tuple[int, float]:
    """The pyramid level nearest the photo's own scale: s0 = level-0 px a photo px at the photo's centre (`photo_scale`), level = argmin_l |log(level_downsamples[l] / s0)|
    (the finer on a tie), read at that level's own ds (a native read)."""
    lds: List[float] = reader.level_downsamples
    level: int = int(np.argmin(np.abs(np.log(np.asarray(lds, dtype=np.float64) / photo_scale(h_l0, w, h)))))
    return level, float(lds[level])


def tiles_at(g: PhotoGeometry, name: str, index: int, y: int, x: int) -> Optional[List[PhotoTile]]:
    """The tiles of the photo tile whose top-left is (y, x) in photo px, in the geometries `geometry_queries` needs: H (the perspective tile, from `real_in_box`), `H*r<d>` (H turned
    `d` degrees more, d in `TURNS`) and raw (the photo as it is, with its `Variants`, the sweep over `SCALES`), in this order; None where the H tile is not wholly covered by the photo."""
    uvz: np.ndarray = g.hb @ np.array([x + (TILE - 1) / 2, y + (TILE - 1) / 2, 1.0])
    u: float = float(uvz[0] / uvz[2])
    v: float = float(uvz[1] / uvz[2])
    u0: int = int(round(u - (TILE - 1) / 2))
    v0: int = int(round(v - (TILE - 1) / 2))
    if u0 < 0 or v0 < 0 or u0 + TILE > g.bw or v0 + TILE > g.bh or not g.real_cover[v0:v0 + TILE, u0:u0 + TILE].all():
        return None
    tile: str = f'{y}_{x}'
    out: List[PhotoTile] = [PhotoTile(name, index, tile, 'H', np.ascontiguousarray(g.real_in_box[v0:v0 + TILE, u0:u0 + TILE]), 0,
                                      g.oy / g.ds + v0 + (TILE - 1) / 2, g.ox / g.ds + u0 + (TILE - 1) / 2, g.cx, g.cy)]
    s_: float
    phi_v: float
    kept: Dict[str, Optional[np.ndarray]]
    sweep: Dict[float, Optional[np.ndarray]]
    s_, phi_v, kept, sweep = geometry_variants(g.real, g.hb, x + (TILE - 1) / 2, y + (TILE - 1) / 2, SCALES)
    gname: str
    grgb: np.ndarray
    for gname, grgb in turn_variants(g.real, g.hb, x + (TILE - 1) / 2, y + (TILE - 1) / 2, TURNS).items():     # H turned a few degrees more
        out.append(PhotoTile(name, index, tile, gname, grgb, 0, g.oy / g.ds + v, g.ox / g.ds + u, g.cx, g.cy))
    out.append(PhotoTile(name, index, tile, 'raw', np.ascontiguousarray(g.real[y:y + TILE, x:x + TILE]), g.k_raw, g.oy / g.ds + v, g.ox / g.ds + u, g.cx, g.cy,
                         Variants(s_, phi_v, kept, sweep)))
    return out


def geometry_queries(tiles: List[PhotoTile]) -> Dict[str, Condition]:
    """The query tiles of one photo tile by geometry, given its tiles (`tiles_at`): the tile and its magnification against the scan.
    raw (the photo as it is, at its right quarter turn: 1/s); H (1.0); H*s<f> (the H tile magnified by f: f); H*r<d> (1.0); H-angle / H-scale (the angle / the scale put right: 1/s, 1.0)."""
    g: Dict[str, PhotoTile] = {t.geom: t for t in tiles}
    qr: PhotoTile = g['raw']
    assert qr.variants is not None, 'a raw tile carries its variants'
    s: float = float(qr.variants.s)                              # level px a photo px (about 0.89)
    cond: Dict[str, Condition] = {'H': (g['H'].rgb, 1.0), 'raw': (np.ascontiguousarray(np.rot90(qr.rgb, int(qr.turn))), 1.0 / s)}
    f: float
    for f in SCALES:
        t: Optional[np.ndarray] = qr.variants.sweep_rgb.get(f)
        if t is not None:
            cond[f'H*s{f:.2f}'] = (t, f)
    d: int
    for d in TURNS:
        if f'H*r{d:+d}' in g:
            cond[f'H*r{d:+d}'] = (g[f'H*r{d:+d}'].rgb, 1.0)
    key: str
    own: str
    scale: float
    for key, own, scale in (('angle', 'H-angle', 1.0 / s), ('scale', 'H-scale', 1.0)):
        if qr.variants.rgb[key] is not None:
            cond[own] = (qr.variants.rgb[key], scale)
    return cond


# ----------------------------------------------------------------------------------------------------------------------------------
# a listed photo with its accepted homography
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class PlacedPhoto:
    """One listed photo with its accepted homography and the geometry of the photo on the scan."""
    index: int
    real: np.ndarray                  # uint8 [h, w, 3]
    geo: PhotoGeometry
    origin: str                       # `HCandidate.origin` of the H taken
    h_l0: np.ndarray                  # photo px -> level-0 px


def centre_tile(h_img: int, w_img: int) -> Tuple[int, int]:
    """The top-left (y, x) of the TILE px tile centred on the photo's centre."""
    return int(round((h_img - 1) / 2 - (TILE - 1) / 2)), int(round((w_img - 1) / 2 - (TILE - 1) / 2))


def photo_window(photo: PlacedPhoto, tile: int) -> Tuple[int, np.ndarray, Tuple[int, int], Tuple[float, float]]:
    """`(k, query, (rows, cols), (cx, cy))` of a photo as a stage 2 query: `k` the quarter turns that set it upright (`rot = 90 k`), the photo as it is, the tile grid
    at that rotation and the level-0 point the grid stands for (the grid is cut from the top-left of the turned photo, whole tiles: its centre is not the photo's)."""
    h_img: int = photo.real.shape[0]
    w_img: int = photo.real.shape[1]
    k: int = raw_turn(photo.geo.hb)
    turned_w: int = h_img if k % 2 else w_img
    turned_h: int = w_img if k % 2 else h_img
    rows: int
    cols: int
    rows, cols = query_dims(photo.real, tile, True)[90 * k]
    xr: float = (turned_w // tile * tile) / 2.0
    yr: float = (turned_h // tile * tile) / 2.0
    u: float
    v: float
    u, v = turned_to_photo(k, xr, yr, w_img, h_img)
    p: np.ndarray = photo.h_l0 @ np.array([u, v, 1.0])
    return k, photo.real, (rows, cols), (float(p[0] / p[2]), float(p[1] / p[2]))


def region_holding(regions: List[Any], x_lo: float, y_lo: float, x_hi: float, y_hi: float) -> Optional[Any]:
    """The region whose box holds the whole level-0 box (x_lo, y_lo) - (x_hi, y_hi); None when none does."""
    rg: Any
    for rg in regions:
        if rg.x <= x_lo and x_hi <= rg.x + rg.w and rg.y <= y_lo and y_hi <= rg.y + rg.h:
            return rg
    return None
