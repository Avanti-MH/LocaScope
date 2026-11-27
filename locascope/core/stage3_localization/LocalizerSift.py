import time                                  # TEMPORARY (stage 3 timing split)
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage3_localization.PointLocalizer import (PointLocalizer,  # noqa: E402
                                                               PointLocalizerConfig)
from locascope.core.stage3_localization.PointMatching import _timed                  # noqa: E402


# ── the matcher ───────────────────────────────────────────────────────────────

def knn_ratio_matches(query_descs: np.ndarray, crop_descs: np.ndarray, ratio: float,
                      device: torch.device, chunk: int = 2048) -> List[cv2.DMatch]:
    """The matches `cv2.BFMatcher(cv2.NORM_L2).knnMatch(query, crop, k=2)` leaves
    after the Lowe ratio test -- a query descriptor whose nearest crop descriptor
    is closer than `ratio` times the second nearest -- computed on `device`:
    each `chunk` of query rows against every crop descriptor in one matrix
    product, the two nearest taken from it.

    The product only picks the two nearest. The distances the test and the
    result use are then taken straight from the differences of those two pairs,
    as OpenCV sums them, so a match's `distance` is the one it reports and the
    ratio test sees the same numbers. What can differ from OpenCV is which two
    are nearest when two crop descriptors tie, which float rounding in the
    product decides. In fp32 (no TF32): the matmul default."""
    q: torch.Tensor = torch.from_numpy(
        np.ascontiguousarray(query_descs, dtype=np.float32)).to(device)
    c: torch.Tensor = torch.from_numpy(
        np.ascontiguousarray(crop_descs, dtype=np.float32)).to(device)
    c_sq: torch.Tensor = (c * c).sum(dim=1)
    out: List[cv2.DMatch] = []
    start: int
    for start in range(0, len(q), chunk):
        block: torch.Tensor = q[start:start + chunk]
        d2: torch.Tensor = ((block * block).sum(dim=1, keepdim=True) + c_sq[None, :]
                            - 2.0 * (block @ c.T))
        near: torch.Tensor = torch.topk(d2, 2, dim=1, largest=False).indices
        first: torch.Tensor = (block - c[near[:, 0]]).norm(dim=1)
        second: torch.Tensor = (block - c[near[:, 1]]).norm(dim=1)
        # compared in double, as OpenCV's results are in Python
        keep: torch.Tensor = torch.nonzero(
            first.double() < ratio * second.double()).flatten()
        row: int
        train: int
        dist: float
        for row, train, dist in zip((keep + start).tolist(), near[keep, 0].tolist(),
                                    first[keep].tolist()):
            out.append(cv2.DMatch(row, train, dist))
    return out


@dataclass(frozen=True)
class SiftFeatures:
    '''A photo's SIFT keypoints and descriptors.'''
    kps: tuple
    descs: Optional[np.ndarray]

    def __len__(self) -> int:
        return len(self.kps)


class SiftMatcher:
    '''SIFT, brute-force L2 with the Lowe ratio test (on the GPU, `knn_ratio_matches`,
    when `device` is CUDA; OpenCV's BFMatcher otherwise; the same matches).
    SIFT is rotation-invariant: `rotation` is ignored.'''

    rotates: ClassVar[bool] = False
    #: OpenCV's SIFT: no package pin, no weights
    PINS: ClassVar[Dict[str, str]] = {}
    WEIGHTS: ClassVar[Dict[str, str]] = {}

    @classmethod
    def from_config(cls, cfg: 'LocalizerSiftConfig', device: Optional[torch.device]) -> 'SiftMatcher':
        return cls(cfg.ratio, device)

    def __init__(self, ratio: float, device: Optional[torch.device]):
        self.ratio: float = ratio
        self.device: Optional[torch.device] = device

    def query_features(self, photo: np.ndarray, rotation: int) -> SiftFeatures:
        gray: np.ndarray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
        kps, descs = cv2.SIFT_create().detectAndCompute(gray, None)
        return SiftFeatures(kps, descs)

    def match(self, qf: SiftFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sift = cv2.SIFT_create()
        c_gray: np.ndarray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        t_sift: float = time.perf_counter()          # TEMPORARY (stage 3 timing split)
        crop_kps, crop_descs = sift.detectAndCompute(c_gray, None)
        if timing is not None:
            _timed(timing, 'crop_sift', t_sift)      # TEMPORARY (stage 3 timing split)
            timing['crop_kps'] = timing.get('crop_kps', 0.0) + len(crop_kps)  # TEMPORARY

        # knnMatch(k=2) needs two crop descriptors to give every query its
        # second neighbour for the ratio test; a blank crop has fewer.
        good: List[cv2.DMatch]
        if qf.descs is None or crop_descs is None or len(crop_descs) < 2:
            good = []
        else:
            t_match: float = time.perf_counter()     # TEMPORARY (stage 3 timing split)
            if self.device is not None and self.device.type == 'cuda':
                good = knn_ratio_matches(qf.descs, crop_descs, self.ratio, self.device)
            else:
                bf = cv2.BFMatcher(cv2.NORM_L2)
                matches = bf.knnMatch(qf.descs, crop_descs, k=2)
                good = [m for m, n in matches if m.distance < self.ratio * n.distance]
            if timing is not None:
                _timed(timing, 'match', t_match)     # TEMPORARY (stage 3 timing split)
        src: np.ndarray = np.float32([qf.kps[m.queryIdx].pt for m in good]).reshape(-1, 2)
        dst: np.ndarray = np.float32([crop_kps[m.trainIdx].pt for m in good]).reshape(-1, 2)
        cost: np.ndarray = np.array([m.distance for m in good], dtype=np.float64)
        return src, dst, cost


# ── config ────────────────────────────────────────────────────────────────────

@register('localizer_sift')
@dataclass(frozen=True)
class LocalizerSiftConfig(PointLocalizerConfig):
    '''`sift`: OpenCV SIFT, brute-force L2 with the Lowe `ratio` test (SiftMatcher).
    Nothing external: VERSION 0.'''
    ratio: float = 0.75

    BASELINE = {'min_inliers': 10, 'padding': 2, 'ratio': 0.75,
                'ransac_px': 5.0, 'topk': 10,
                'stop': False, 'confidence_type': 'ratio', 'min_confidence': 0.0,
                'estimator': 'ransac', 'warp': 'homography', 'refine': 'none', 'coarsen': 1}
    VERSION = 0
    #: ExpStage3Scope: sift holds at a x4 scale gap (98 %)
    MAX_COARSEN: ClassVar[int] = 4


#: Named localizers, every field written out (test_config_identity's recipe
#: lint); `--stage3 sift:<name>`.
SIFT_RECIPES: Dict[str, LocalizerSiftConfig] = {
    'default': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                   ransac_px=5.0, topk=100,
                                   stop=False, confidence_type='ratio',
                                   min_confidence=0.0, estimator='ransac',
                                   warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),   # 8 -> 12 (2026-11-18): ExpStage3 CACHE CHECK PASS, 4800 candidates bit-equal
    'ncc-stop': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                    ransac_px=5.0, topk=100,
                                    stop=True, confidence_type='ncc',
                                    min_confidence=0.6, estimator='ransac',
                                    warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),
    # `ncc-stop` with MAGSAC++ instead of RANSAC and ECC on every accepted fit (a prior choice, not measured; see the ExpStage3 reports).
    # The estimator x warp combinations are ransac and magsac x homography and affine, ransac x similarity; named
    # `ncc-stop-<estimator>-<warp>-<refine>`, the baseline values left out. Listed: magsac-ecc, and the three that take it apart (replay only,
    # to see which of its parts helps): magsac (no ECC), magsac-affine, similarity.
    'ncc-stop-magsac-ecc': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                               ransac_px=5.0, topk=100,
                                               stop=True, confidence_type='ncc',
                                               min_confidence=0.6, estimator='magsac',
                                               warp='homography', refine='ecc', coarsen=1, workers=12, schedule='flat'),
    'ncc-stop-magsac': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                           ransac_px=5.0, topk=100,
                                           stop=True, confidence_type='ncc',
                                           min_confidence=0.6, estimator='magsac',
                                           warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),
    'ncc-stop-magsac-affine': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                                  ransac_px=5.0, topk=100,
                                                  stop=True, confidence_type='ncc',
                                                  min_confidence=0.6, estimator='magsac',
                                                  warp='affine', refine='none', coarsen=1, workers=12, schedule='flat'),
    'ncc-stop-similarity': LocalizerSiftConfig(min_inliers=10, padding=2, ratio=0.75,
                                               ransac_px=5.0, topk=100,
                                               stop=True, confidence_type='ncc',
                                               min_confidence=0.6, estimator='ransac',
                                               warp='similarity', refine='none', coarsen=1, workers=12, schedule='flat'),
}


class LocalizerSift(PointLocalizer):
    '''Stage 3 method `sift` (`--stage3 sift:<recipe>`).'''
    CONFIG: ClassVar[type] = LocalizerSiftConfig
    MATCHER: ClassVar[type] = SiftMatcher
