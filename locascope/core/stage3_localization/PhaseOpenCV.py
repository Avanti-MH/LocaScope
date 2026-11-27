'''The OpenCV providers of stage 3's finder: the extractors `sift` and `akaze`
and the matcher `nn-ratio` (brute force, the Lowe ratio test). Nothing external:
no package pin, no weights, VERSION 0.'''

from dataclasses import dataclass
from typing import Callable, ClassVar, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage3_localization.PointMatching import (ExtractorConfig, Features,  # noqa: E402
                                                              MatcherBase, MatcherConfig,
                                                              Requirements)


# ── the extractors ────────────────────────────────────────────────────────────

def _grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _cv_features(kps: tuple, descs: Optional[np.ndarray], img: np.ndarray) -> Features:
    '''OpenCV's keypoints and descriptors as `Features` (no descriptors: 0 rows).'''
    h: int = int(img.shape[0])
    w: int = int(img.shape[1])
    pts: np.ndarray = np.float32([k.pt for k in kps]).reshape(-1, 2)
    desc: np.ndarray = descs if descs is not None else np.zeros((0, 0), np.float32)
    return Features(points=pts, desc=desc, size=(h, w), px=h * w, extra={'kps': kps})


@register('extractor_sift')
@dataclass(frozen=True)
class SiftExtractorConfig(ExtractorConfig):
    '''`sift`: OpenCV SIFT. `max_keypoints` is `nfeatures` (0: no limit, OpenCV's default).'''
    max_keypoints: int = 0

    KIND: ClassVar[str] = 'sift'
    #: ExpStage3Scope: sift holds at a x4 scale gap (98 %)
    MAX_COARSEN: ClassVar[int] = 4
    BASELINE = {'max_keypoints': 0}
    VERSION = 0


class SiftExtractor:
    '''OpenCV SIFT on the grey image; the descriptors are L2. Rotation-invariant: the photo is not turned.
    Every `extract` makes its own detector (OpenCV's detectors are not promised to be thread-safe).'''
    CONFIG: ClassVar[type] = SiftExtractorConfig
    METRIC: ClassVar[str] = 'l2'
    serial: ClassVar[bool] = False

    @classmethod
    def requirements(cls, cfg: SiftExtractorConfig) -> Requirements:
        return Requirements({}, {})

    @classmethod
    def from_config(cls, cfg: SiftExtractorConfig, device: Optional[torch.device]) -> 'SiftExtractor':
        return cls(cfg)

    def __init__(self, cfg: SiftExtractorConfig) -> None:
        self.cfg: SiftExtractorConfig = cfg
        self.rotates: bool = False

    def extract(self, img: np.ndarray) -> Features:
        kps, descs = cv2.SIFT_create(nfeatures=self.cfg.max_keypoints).detectAndCompute(_grey(img), None)
        return _cv_features(kps, descs, img)


@register('extractor_akaze')
@dataclass(frozen=True)
class AkazeExtractorConfig(ExtractorConfig):
    '''`akaze`: OpenCV AKAZE (MLDB binary descriptors, threshold 0.001, the other OpenCV defaults).
    `max_keypoints` is `max_points` (-1: no limit, OpenCV's default).'''
    max_keypoints: int = -1

    KIND: ClassVar[str] = 'akaze'
    MAX_COARSEN: ClassVar[int] = 4
    BASELINE = {'max_keypoints': -1}
    VERSION = 0


class AkazeExtractor:
    '''OpenCV AKAZE on the grey image; the descriptors are binary (Hamming). Rotation-invariant: the photo is not turned.'''
    CONFIG: ClassVar[type] = AkazeExtractorConfig
    METRIC: ClassVar[str] = 'hamming'
    serial: ClassVar[bool] = False

    @classmethod
    def requirements(cls, cfg: AkazeExtractorConfig) -> Requirements:
        return Requirements({}, {})

    @classmethod
    def from_config(cls, cfg: AkazeExtractorConfig, device: Optional[torch.device]) -> 'AkazeExtractor':
        return cls(cfg)

    def __init__(self, cfg: AkazeExtractorConfig) -> None:
        self.cfg: AkazeExtractorConfig = cfg
        self.rotates: bool = False

    def extract(self, img: np.ndarray) -> Features:
        kps, descs = cv2.AKAZE_create(max_points=self.cfg.max_keypoints).detectAndCompute(_grey(img), None)
        return _cv_features(kps, descs, img)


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


def _ratio_l2(fq: Features, fc: Features, ratio: float, device: Optional[torch.device]) -> List[cv2.DMatch]:
    '''L2 descriptors: on the GPU (`knn_ratio_matches`) when `device` is CUDA; OpenCV's BFMatcher otherwise; the same matches.'''
    if device is not None and device.type == 'cuda':
        return knn_ratio_matches(fq.desc, fc.desc, ratio, device)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(fq.desc, fc.desc, k=2)
    return [m for m, n in matches if m.distance < ratio * n.distance]


def _ratio_hamming(fq: Features, fc: Features, ratio: float, device: Optional[torch.device]) -> List[cv2.DMatch]:
    '''Binary descriptors: OpenCV's BFMatcher with the Hamming norm (CPU).'''
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(fq.desc, fc.desc, k=2)
    return [m for m, n in matches if m.distance < ratio * n.distance]


#: the descriptor metric of an extractor -> how its descriptors are matched
_RATIO_BY_METRIC: Dict[str, Callable[[Features, Features, float, Optional[torch.device]], List[cv2.DMatch]]] = {
    'l2': _ratio_l2,
    'hamming': _ratio_hamming,
}


@register('matcher_nn_ratio')
@dataclass(frozen=True)
class NnRatioMatcherConfig(MatcherConfig):
    '''`nn-ratio`: brute-force nearest neighbour with the Lowe `ratio` test, in the metric of the extractor's descriptors.'''
    ratio: float = 0.75

    KIND: ClassVar[str] = 'nn-ratio'
    BASELINE = {'ratio': 0.75}
    VERSION = 0


class NnRatioMatcher(MatcherBase):
    '''Brute-force L2 or Hamming matching with the Lowe ratio test. The cost is the descriptor distance.'''
    CONFIG: ClassVar[type] = NnRatioMatcherConfig
    serial: ClassVar[bool] = False
    steers: ClassVar[bool] = False
    PINS: ClassVar[Dict[str, str]] = {}
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {'sift': {}, 'akaze': {}}

    @classmethod
    def from_config(cls, cfg: NnRatioMatcherConfig, device: Optional[torch.device], extractor: object) -> 'NnRatioMatcher':
        return cls(cfg.ratio, device, str(getattr(extractor, 'METRIC')))

    def __init__(self, ratio: float, device: Optional[torch.device], metric: str) -> None:
        self.ratio: float = ratio
        self.device: Optional[torch.device] = device
        self.metric: str = metric

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        # knnMatch(k=2) needs two crop descriptors to give every query its
        # second neighbour for the ratio test; a blank crop has fewer.
        good: List[cv2.DMatch]
        if len(fq) == 0 or len(fc) < 2:
            good = []
        else:
            good = _RATIO_BY_METRIC[self.metric](fq, fc, self.ratio, self.device)
        idx: np.ndarray = np.array([[m.queryIdx, m.trainIdx] for m in good], dtype=np.int64).reshape(-1, 2)
        cost: np.ndarray = np.array([m.distance for m in good], dtype=np.float64)
        return idx, cost
