import time                                  # TEMPORARY (stage 3 timing split)
import threading
from dataclasses import dataclass
from typing import ClassVar, Dict, Optional, Tuple

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.PointLocalizer import (PointLocalizer,  # noqa: E402
                                                               PointLocalizerConfig)
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, _timed,  # noqa: E402
                                                              unrotate_points)


#: LoFTR's coarse stride (1/8: an input side is a multiple of 8).
LOFTR_STRIDE: int = 8


@dataclass(frozen=True)
class LoftrFeatures:
    '''What LoFTR keeps of a photo at one rotation: the turned grey image (it has
    no query keypoints of its own; the pairs come from the match against a crop),
    the photo's own (h, w) and the rotation.'''
    grey: np.ndarray
    shape: Tuple[int, int]
    rotation: int

    def __len__(self) -> int:
        # LoFTR has no query keypoints; one per coarse 8 x 8 cell, only for the timing's `query_kps`
        return int(self.grey.size // (LOFTR_STRIDE * LOFTR_STRIDE))


class LoftrMatcher:
    '''LoFTR (kornia, outdoor weights, kornia's default config: coarse threshold
    0.2, border_rm 2, dual-softmax), detector-free semi-dense matching. The
    photo and the crop are scaled by one ratio, so that the crop's long side is
    at most `side` (the config's; stage 2's level makes the photo's pixels about
    the level's, which keeps the two at their relative scale; a `side` no crop
    reaches means no scaling but the rounding), each side rounded down to a
    multiple of `LOFTR_STRIDE` (a resize by at most 7 px a side); the points are brought back to the original resolution
    (pixel centres at integers). fp32, no AMP. The model is
    shared, every inference runs under one lock. The photo is turned by the
    candidate's rotation first, its points turned back.'''

    rotates: ClassVar[bool] = True
    # LoFTR outdoor (kornia code Apache-2.0; the weights were trained on MegaDepth, their terms are not stated: research comparison only)
    PINS: ClassVar[Dict[str, str]] = {'kornia': '0.7.4', 'kornia_rs': '0.2.0'}
    WEIGHTS: ClassVar[Dict[str, str]] = {
        f'{WEIGHTS_DIR}/loftr_outdoor.ckpt': '21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec'}

    @classmethod
    def from_config(cls, cfg: 'LocalizerLoftrConfig', device: Optional[torch.device]) -> 'LoftrMatcher':
        return cls(device, cfg.side)

    def __init__(self, device: Optional[torch.device], side: int):
        from kornia.feature import LoFTR             # noqa: PLC0415  lazy: only this matcher needs the package
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.side: int = side
        self.model = LoFTR(pretrained='outdoor').eval().to(self.device)
        self.lock: threading.Lock = threading.Lock()

    def query_features(self, photo: np.ndarray, rotation: int) -> LoftrFeatures:
        turned: np.ndarray = rotate_query(photo, rotation)
        grey: np.ndarray = cv2.cvtColor(np.ascontiguousarray(turned), cv2.COLOR_RGB2GRAY)
        return LoftrFeatures(grey=grey, shape=(int(photo.shape[0]), int(photo.shape[1])), rotation=rotation)

    def _prep(self, g: np.ndarray, f: float) -> Tuple[torch.Tensor, Tuple[float, float]]:
        '''A grey image scaled by `f` to sides that are multiples of the stride:
        the tensor (1, 1, h', w') in [0, 1] and the scale (sx, sy) it got.'''
        h: int
        w: int
        h, w = g.shape
        w2: int = max(LOFTR_STRIDE, int(round(w * f)) // LOFTR_STRIDE * LOFTR_STRIDE)
        h2: int = max(LOFTR_STRIDE, int(round(h * f)) // LOFTR_STRIDE * LOFTR_STRIDE)
        g2: np.ndarray = g if (w2, h2) == (w, h) else cv2.resize(g, (w2, h2), interpolation=cv2.INTER_AREA)
        t: torch.Tensor = torch.from_numpy(np.ascontiguousarray(g2)).float().div(255.0)[None, None].to(self.device)
        return t, (w2 / w, h2 / h)

    def match(self, qf: LoftrFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g1: np.ndarray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
        f: float = min(1.0, self.side / max(g1.shape))
        t0: torch.Tensor
        t1: torch.Tensor
        sx0: float
        sy0: float
        sx1: float
        sy1: float
        t0, (sx0, sy0) = self._prep(qf.grey, f)
        t1, (sx1, sy1) = self._prep(g1, f)
        if timing is not None:
            # the pixels LoFTR saw are the scaled images' (`CheckTimer`)
            timing['px_q'] = float(t0.shape[2] * t0.shape[3])
            timing['px_c'] = float(t1.shape[2] * t1.shape[3])
        t_match: float = time.perf_counter()         # TEMPORARY (stage 3 timing split)
        with self.lock, torch.no_grad():
            out: Dict[str, torch.Tensor] = self.model({'image0': t0, 'image1': t1})
            k0: np.ndarray = out['keypoints0'].detach().cpu().numpy().astype(np.float64)
            k1: np.ndarray = out['keypoints1'].detach().cpu().numpy().astype(np.float64)
            conf: np.ndarray = out['confidence'].detach().cpu().numpy().astype(np.float64)
        if timing is not None:
            _timed(timing, 'match', t_match)         # TEMPORARY (stage 3 timing split)
        if len(conf) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64)
        # back to the original resolution, pixel centres at integers (as SIFT and ALIKED): x = (x' + 0.5) / s - 0.5
        p0: np.ndarray = np.stack([(k0[:, 0] + 0.5) / sx0 - 0.5, (k0[:, 1] + 0.5) / sy0 - 0.5], axis=1)
        p1: np.ndarray = np.stack([(k1[:, 0] + 0.5) / sx1 - 0.5, (k1[:, 1] + 0.5) / sy1 - 0.5], axis=1)
        src: np.ndarray = unrotate_points(p0, qf.shape, qf.rotation)
        return src.astype(np.float32), p1.astype(np.float32), 1.0 - conf


# ── config ────────────────────────────────────────────────────────────────────

@register('localizer_loftr')
@dataclass(frozen=True)
class LocalizerLoftrConfig(PointLocalizerConfig):
    '''`loftr`: LoFTR outdoor through kornia (LoftrMatcher). `side`: the crop's
    long side is at most this many pixels (the photo is scaled with it); 840 is
    the outdoor weights' training resolution (MegaDepth). A `side` no crop
    reaches (1_000_000) is no scaling at all.'''
    side: int = 840

    BASELINE = {'min_inliers': 10, 'padding': 2, 'side': 840,
                'ransac_px': 5.0, 'topk': 10,
                'stop': False, 'confidence_type': 'ratio', 'min_confidence': 0.0,
                'estimator': 'ransac', 'warp': 'homography', 'refine': 'none', 'coarsen': 1}
    #: LoftrMatcher's PINS and WEIGHTS: bump with them (a package version, a weight file, fine-tuned weights)
    VERSION = 1
    #: LoFTR is run at its native scale only (user decision 2026-11-24)
    MAX_COARSEN: ClassVar[int] = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.side < LOFTR_STRIDE:
            raise ValueError(f'side {self.side} is below the coarse stride {LOFTR_STRIDE}')


#: Named localizers, every field written out (test_config_identity's recipe
#: lint); `--stage3 loftr:<name>`.
LOFTR_RECIPES: Dict[str, LocalizerLoftrConfig] = {
    # `ncc-stop` with LoFTR (outdoor, kornia defaults; photo and crop scaled together to a long side of 840 for the crop) finding the pairs.
    'ncc-stop': LocalizerLoftrConfig(min_inliers=10, padding=2, side=840,
                                     ransac_px=5.0, topk=100,
                                     stop=True, confidence_type='ncc',
                                     min_confidence=0.6, estimator='ransac',
                                     warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),
    # `ncc-stop` without scaling (the 1:1 and fixed-size evaluations): no crop's long side reaches this `side`.
    'ncc-stop-full': LocalizerLoftrConfig(min_inliers=10, padding=2, side=1_000_000,
                                          ransac_px=5.0, topk=100,
                                          stop=True, confidence_type='ncc',
                                          min_confidence=0.6, estimator='ransac',
                                          warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),
}


class LocalizerLoftr(PointLocalizer):
    '''Stage 3 method `loftr` (`--stage3 loftr:<recipe>`).'''
    CONFIG: ClassVar[type] = LocalizerLoftrConfig
    MATCHER: ClassVar[type] = LoftrMatcher
