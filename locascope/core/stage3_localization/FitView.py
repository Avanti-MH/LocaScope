"""The views of a fitted answer and the grey correlation over them: where a stage 3 fit puts the photo on the slide, read back.

`views` re-reads the slide around a fit and warps the photo onto it; `grey_ncc` is the correlation of the two over the photo's footprint; `ecc_refine` refines a fit's map by OpenCV's ECC on grey.
`SIFT_RANSAC`'s `'ncc'` confidence is `grey_ncc` of the `found` view, and the RealTest demo draws the same views, so both read this one
file. The slide reader and the `ReadSpec` maker come in as arguments and the answer's rows are chosen by the caller: nothing here
touches the cache.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import cv2
import numpy as np

View = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]      # (crop, warped, cover, H, (ph, pw))


def views(reader: Any, read_spec: Callable[[int, int], Any], photo: np.ndarray, a: Mapping[str, Any], r: Mapping[str, Any]) -> Dict[str, View]:
    """The two views of one answer (`a`: its answer row, `r`: its stage 3 output row), each `(crop, photo warped onto it, where it
    lands, H, (photo height, width))` with H taking photo px to crop px:

        crop    the crop stage 3 matched on: the candidate window of stage 2 and its margin
        found   the slide read again, centred on the FOUND position (the centre of the photo's footprint), the footprint
                and a quarter of its size of margin each side, at the same level; H carried over (a shift of the origin)

    A photo at the edge of the candidate window, or half outside it, is fitted on a sliver in `crop`: `found` shows (and
    correlates) the whole of it."""
    ds: float = float(a['ds'])
    level: int = int(a['level'])
    crop: Any = reader.read(int(r['crop_x0']), int(r['crop_y0']),
                            read_spec(int(round(r['crop_w0'] / ds)), int(round(r['crop_h0'] / ds))), ds, level=level)
    if crop is None:
        raise RuntimeError('the crop runs off the slide')
    shape: Tuple[int, int] = (photo.shape[0], photo.shape[1])
    H: np.ndarray = np.array([[r['h00'], r['h01'], r['h02']], [r['h10'], r['h11'], r['h12']], [r['h20'], r['h21'], r['h22']]], float)

    def build(img: np.ndarray, M: np.ndarray) -> View:
        h, w = img.shape[:2]
        warped: np.ndarray = cv2.warpPerspective(photo, M, (w, h))
        cover: np.ndarray = cv2.warpPerspective(np.full(photo.shape[:2], 255, np.uint8), M, (w, h)) > 0
        return img, warped, cover, M, shape

    out: Dict[str, View] = {'crop': build(crop, H)}
    corners: np.ndarray = cv2.perspectiveTransform(
        np.float32([[0, 0], [shape[1], 0], [shape[1], shape[0]], [0, shape[0]]]).reshape(-1, 1, 2), H).reshape(4, 2)
    side: float = float(max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1]))) * 1.5
    found: View = out['crop']
    if np.isfinite(corners).all() and 64 <= side <= 6000:
        cx, cy = corners.mean(axis=0)
        nx0: int = int(r['crop_x0'] + (cx - side / 2) * ds)
        ny0: int = int(r['crop_y0'] + (cy - side / 2) * ds)
        view: Any = reader.read(nx0, ny0, read_spec(int(round(side)), int(round(side))), ds, level=level)
        if view is not None:
            shift: np.ndarray = np.array([[1, 0, (int(r['crop_x0']) - nx0) / ds], [0, 1, (int(r['crop_y0']) - ny0) / ds], [0, 0, 1]], float)
            found = build(view, shift @ H)
    if not found[2].any():
        raise RuntimeError('the photo does not land on the slide view')
    out['found'] = found
    return out


def grey_ncc(crop: np.ndarray, warped: np.ndarray, cover: np.ndarray) -> float:
    """The grey correlation of the crop and the warped photo over the photo's footprint (1 for the same picture; a gain
    and an offset do not move it, so the photo needs no tone matching)."""
    g1: np.ndarray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)[cover]
    g2: np.ndarray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)[cover]
    return float(np.corrcoef(g1, g2)[0, 1]) if len(g1) > 100 else float('nan')


def ecc_refine(view: np.ndarray, photo: np.ndarray, M: np.ndarray, motion: int) -> Optional[np.ndarray]:
    """M (photo px -> view px) refined by OpenCV's ECC on grey, from M; None where ECC fails or the result is not a usable map.

    ECC (enhanced correlation coefficient) is invariant to a gain and an offset, as `grey_ncc` is. Its convergence range is a few pixels: it
    does not repair a scale or an angle that is far off. A photo whose linear scale `s` under M is below 1 is first shrunk (INTER_AREA) to the
    footprint's size, so the alignment does not sample a coarse view at sub-pixel steps of a fine template. `motion` is a cv2.MOTION_* flag;
    an affine motion keeps the last row (0, 0, 1)."""
    g_photo: np.ndarray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_view: np.ndarray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g_photo.shape
    centre: np.ndarray = np.float32([[[w / 2.0, h / 2.0]], [[w / 2.0 + 1.0, h / 2.0]], [[w / 2.0, h / 2.0 + 1.0]]])
    p: np.ndarray = cv2.perspectiveTransform(centre, np.asarray(M, np.float64)).reshape(3, 2).astype(np.float64)
    jac: np.ndarray = np.array([p[1] - p[0], p[2] - p[0]], np.float64)
    s: float = float(np.sqrt(abs(np.linalg.det(jac))))
    tmpl: np.ndarray = g_photo
    S: np.ndarray = np.eye(3)
    if s < 1.0:
        w2: int = max(1, int(round(w * s)))
        h2: int = max(1, int(round(h * s)))
        tmpl = cv2.resize(g_photo, (w2, h2), interpolation=cv2.INTER_AREA)
        S = np.diag([w / w2, h / h2, 1.0])
    M0: np.ndarray = np.asarray(M, np.float64) @ S
    M0 = M0 / M0[2, 2]
    warp: np.ndarray = (M0.astype(np.float32) if motion == cv2.MOTION_HOMOGRAPHY else M0[:2].astype(np.float32))
    criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-3)
    try:
        _, warp = cv2.findTransformECC(tmpl, g_view, warp, motion, criteria, None, 5)
    except cv2.error:
        return None
    M1: np.ndarray = np.asarray(warp, np.float64)
    if M1.shape == (2, 3):
        M1 = np.vstack([M1, [0.0, 0.0, 1.0]])
    M_ref: np.ndarray = M1 @ np.linalg.inv(S)
    if not np.isfinite(M_ref).all() or cv2.invert(M_ref, flags=cv2.DECOMP_LU)[0] == 0:
        return None
    return M_ref
