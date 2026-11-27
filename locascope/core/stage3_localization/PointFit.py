from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from locascope.core.config.ConfigIdentity import IdentifiedConfig, parts_of, register   # noqa: E402
from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage3_localization.FitView import ecc_refine, grey_ncc, views  # noqa: E402


# ── homography predicate ──────────────────────────────────────────────────────

def is_invertible(H) -> bool:
    """Can this H be inverted at all? The first line against a degenerate one.

    Ask the question the consumers actually ask, rather than thresholding the
    determinant: a homography is defined only up to scale, so any threshold on
    det(H) is a guess about that scale, and the value being guessed at has no
    fixed meaning between two shots. `cv2.invert` with DECOMP_LU returns 0 when
    the factorisation hits a zero pivot, which is the same condition that makes
    `np.linalg.inv` raise LinAlgError.

    A singular H is not a homography. It collapses the plane onto a line, so
    infinitely many source points share one destination and no inverse mapping
    exists. `cv2.warpPerspective` does NOT say so: it inverts M internally and
    ignores invert()'s return code, so it paints black instead of failing.

    This catches only the exact half of the problem. log/TODO.log:476 records
    the other half as failure mode B: an H degenerate enough to map every match
    to one place, scoring 233-278 inliers with a ratio near 1, because every
    point passes a geometric check made with the broken H itself. Those are
    near-singular rather than singular, so LU still inverts them and this
    returns True.
    """
    ok, _ = cv2.invert(np.asarray(H, dtype=np.float64), flags=cv2.DECOMP_LU)
    return bool(ok)


# ── the confidence of a fit ───────────────────────────────────────────────────

@dataclass(frozen=True)
class FitFrame:
    '''Where a candidate's fit lives: the slide reader, the photo as given, the
    frame (ds, level), the crop's level-0 read origin and its (h, w) in level
    px. What the confidence and the refiners need, without a localizer.'''
    reader: SlideReader
    photo: np.ndarray
    ds: float
    level: int
    crop_origin_l0: Tuple[int, int]
    crop_shape: Tuple[int, int]

    def answer(self) -> Dict[str, Union[float, int]]:
        '''The answer row `FitView.views` reads (`a`).'''
        return dict(ds=float(self.ds), level=int(self.level))

    def fit_row(self, H: np.ndarray) -> Dict[str, float]:
        '''The output row `FitView.views` reads (`r`): the crop box and H.'''
        ox, oy = self.crop_origin_l0
        ds: float = self.ds
        crop_h, crop_w = self.crop_shape
        return dict(
            crop_x0=float(ox), crop_y0=float(oy), crop_w0=crop_w * ds, crop_h0=crop_h * ds,
            **{f'h{i // 3}{i % 3}': float(v)
               for i, v in enumerate(np.asarray(H, np.float64).reshape(-1))})

    def to_l0(self, u: Any, v: Any) -> Tuple[float, float]:
        '''Level-0 position of crop pixel (u, v) -- fractional, through
        openslide's own rule: the read origin plus (u, v) level px times ds.'''
        return self.crop_origin_l0[0] + u * self.ds, self.crop_origin_l0[1] + v * self.ds


def ratio_of_fit(frame: FitFrame, H: np.ndarray, inliers: int,
                 n_matches: int) -> float:
    '''The share of the matches the accepted fit explains.'''
    return inliers / n_matches


def ncc_of_fit(frame: FitFrame, H: np.ndarray, inliers: int,
               n_matches: int) -> float:
    '''The query pasted back on the slide through H, correlated with the slide
    in grey over the `found` view (FitView): it can be negative, and is nan
    where it cannot be made.'''
    try:
        both = views(frame.reader, ReadSpec, frame.photo, frame.answer(), frame.fit_row(H))
        return float(grey_ncc(*both['found'][:3]))
    except Exception:            # noqa: BLE001  no value, as the demo has none
        return float('nan')


@dataclass(frozen=True)
class ConfidenceType:
    '''One way to say how sure a fit is: `of_fit(frame, H, inliers,
    n_matches)` is the value of a candidate that succeeded, as it is; `no_fit`
    is what a candidate that did not succeed is given; `found_at` is the
    threshold the reports and the demo call "found" (stage 3 itself does not
    use it); `is_ncc` says the value is the grey ncc of the final fit.'''
    of_fit: Callable[[FitFrame, np.ndarray, int, int], float]
    no_fit: float
    found_at: float
    is_ncc: bool


CONFIDENCE: Dict[str, ConfidenceType] = {
    'ratio': ConfidenceType(of_fit=ratio_of_fit, no_fit=0.0, found_at=0.5, is_ncc=False),
    'ncc': ConfidenceType(of_fit=ncc_of_fit, no_fit=float('nan'), found_at=0.6, is_ncc=True),
}


# ── the fit: estimator x warp family, and the refinement ──────────────────────

@dataclass(frozen=True)
class EstimatorType:
    '''A robust estimator: the OpenCV method flag every WARPS fit takes.'''
    flag: int


ESTIMATORS: Dict[str, EstimatorType] = {
    'ransac': EstimatorType(cv2.RANSAC),
    'magsac': EstimatorType(cv2.USAC_MAGSAC),
}

FitResult = Tuple[Optional[np.ndarray], Optional[np.ndarray]]


def fit_homography(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under a homography.'''
    return cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), flag, px)


def fit_affine(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under an affine map.'''
    A, mask = cv2.estimateAffine2D(src, dst, method=flag, ransacReprojThreshold=px)
    return (None if A is None else np.vstack([A, [0.0, 0.0, 1.0]])), mask


def fit_similarity(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under a similarity (rotation, uniform scale, shift).'''
    A, mask = cv2.estimateAffinePartial2D(src, dst, method=flag, ransacReprojThreshold=px)
    return (None if A is None else np.vstack([A, [0.0, 0.0, 1.0]])), mask


@dataclass(frozen=True)
class WarpType:
    '''A warp family: the fewest pairs it is fitted from, the estimators its
    OpenCV function takes, the fit (src, dst, flag, px) -> (3x3 H or None,
    inlier mask or None), and the ECC motion that refines it.'''
    min_pairs: int
    estimators: Tuple[str, ...]
    fit: Callable[[np.ndarray, np.ndarray, int, float], FitResult]
    ecc_motion: int


WARPS: Dict[str, WarpType] = {
    'homography': WarpType(4, ('ransac', 'magsac'), fit_homography, cv2.MOTION_HOMOGRAPHY),
    'affine':     WarpType(3, ('ransac', 'magsac'), fit_affine,     cv2.MOTION_AFFINE),
    # OpenCV 4.10: estimateAffinePartial2D takes RANSAC and LMEDS only, no USAC; ECC has no similarity motion, affine is its least superset
    'similarity': WarpType(2, ('ransac',),          fit_similarity, cv2.MOTION_AFFINE),
}


@dataclass(frozen=True)
class RefineOutcome:
    '''What a refiner hands back: the H the result keeps, whether the
    refiner's own H was kept, and ncc_of_fit(frame, H) where the refiner
    computed it (else None).'''
    H: np.ndarray
    refined: bool
    ncc: Optional[float]


@dataclass(frozen=True)
class RefinerType:
    '''A refinement of an accepted fit: (frame, H, warp) -> RefineOutcome.'''
    refine: Callable[[FitFrame, np.ndarray, WarpType], RefineOutcome]


def ecc_refine_fit(frame: FitFrame, H: np.ndarray, warp: WarpType) -> RefineOutcome:
    '''ECC from H on the `found` view; the refined H is kept only where its
    grey ncc is higher than H's (no threshold), else H stays.'''
    try:
        both = views(frame.reader, ReadSpec, frame.photo, frame.answer(), frame.fit_row(H))
    except Exception:            # noqa: BLE001  as ncc_of_fit: no view, no refinement
        return RefineOutcome(H, False, None)
    img, warped, cover, M, _ = both['found']
    ncc0: float = float(grey_ncc(img, warped, cover))          # == ncc_of_fit(frame, H): the same view, the same call
    M_ref: Optional[np.ndarray] = ecc_refine(img, frame.photo, M, warp.ecc_motion)
    if M_ref is None:
        return RefineOutcome(H, False, ncc0)
    H_ref: np.ndarray = np.asarray(H, np.float64) @ np.linalg.inv(M) @ M_ref      # back to the crop frame: M = shift @ H
    if not is_invertible(H_ref) or not np.isfinite(H_ref).all():
        return RefineOutcome(H, False, ncc0)
    ncc1: float = ncc_of_fit(frame, H_ref, 0, 0)                # its own found view, as the demo reads it
    better: bool = bool(np.isfinite(ncc1) and (not np.isfinite(ncc0) or ncc1 > ncc0))
    return RefineOutcome(H_ref, True, ncc1) if better else RefineOutcome(H, False, ncc0)


#: the ops a fit can be given after it is accepted, in the order a config lists them; no op is an empty tuple
OPS: Dict[str, RefinerType] = {
    'ecc': RefinerType(ecc_refine_fit),
}


# ── the small configs: the fitter, the confirmer and the ops ──────────────────

@register('fitter')
@dataclass(frozen=True)
class FitterConfig(IdentifiedConfig):
    '''How the pairs are fitted: `estimator` x `warp` (`ESTIMATORS`, `WARPS`: ransac
    or magsac; homography, affine or similarity -- not magsac with similarity,
    OpenCV has none), `ransac_px` the reprojection threshold, `min_inliers` how
    many inliers make a fit.'''
    estimator: str = 'ransac'
    warp: str = 'homography'
    ransac_px: float = 5.0
    min_inliers: int = 10

    BASELINE = {'estimator': 'ransac', 'warp': 'homography', 'ransac_px': 5.0, 'min_inliers': 10}
    VERSION = 0

    def __post_init__(self) -> None:
        if self.estimator not in ESTIMATORS:
            raise ValueError(f'no estimator {self.estimator!r}; they are {", ".join(ESTIMATORS)}')
        if self.warp not in WARPS:
            raise ValueError(f'no warp {self.warp!r}; they are {", ".join(WARPS)}')
        if self.estimator not in WARPS[self.warp].estimators:
            legal: str = '; '.join(f'{w}: {", ".join(t.estimators)}' for w, t in WARPS.items())
            raise ValueError(f'estimator {self.estimator!r} does not fit warp {self.warp!r}; the legal ones are {legal}')


@register('confirmer')
@dataclass(frozen=True)
class ConfirmerConfig(IdentifiedConfig):
    '''What says how sure a fit is and when the search ends. `kind` is what the
    confidence is (`CONFIDENCE`): 'ratio', inliers over matches, or 'ncc', the
    grey correlation of the fit on the slide. With `stop`, the candidates are
    verified in rank order and the search ends at r*, the first rank that
    succeeded with a confidence of at least `min_confidence`; without, all are
    verified. `min_confidence` is identity only with `stop` (`identity_parts`):
    without it, it changes no output, so it cannot split an id.'''
    kind: str = 'ratio'
    stop: bool = False
    min_confidence: float = 0.0

    BASELINE = {'kind': 'ratio', 'stop': False, 'min_confidence': 0.0}
    VERSION = 0

    def __post_init__(self) -> None:
        if self.kind not in CONFIDENCE:
            raise ValueError(f'no confidence type {self.kind!r}; they are {", ".join(CONFIDENCE)}')

    def stops_at(self, success: bool, confidence: float) -> bool:
        '''Whether a candidate with this outcome is r*: `stop` is on, it
        succeeded and its confidence is at least `min_confidence` (a nan
        confidence is never).'''
        return self.stop and success and confidence >= self.min_confidence

    def identity_parts(self) -> List[str]:
        return parts_of(self, exclude=() if self.stop else ('min_confidence',))


class OpConfig(IdentifiedConfig):
    '''Base of an op's config: `KIND` is its key in `OPS`.'''
    KIND: ClassVar[str]


@register('op_ecc')
@dataclass(frozen=True)
class EccOpConfig(OpConfig):
    '''`ecc`: OpenCV's ECC from the accepted fit, kept where the grey ncc rises (`ecc_refine_fit`). No fields.'''
    KIND: ClassVar[str] = 'ecc'
    BASELINE = {}
    VERSION = 0
