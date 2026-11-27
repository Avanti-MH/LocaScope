import time                                  # TEMPORARY (stage 3 timing split)
import threading
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.PointLocalizer import (PointLocalizer,  # noqa: E402
                                                               PointLocalizerConfig)
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, _timed,  # noqa: E402
                                                              unrotate_points)


@dataclass(frozen=True)
class AlikedFeatures:
    '''A photo's ALIKED features at one rotation: the extractor's output (what
    LightGlue takes) and the keypoints as they sit on the unturned photo.'''
    feats: Dict[str, Any]
    points: np.ndarray

    def __len__(self) -> int:
        return len(self.points)


class AlikedLightGlueMatcher:
    '''ALIKED keypoints and descriptors, matched by LightGlue; the package
    defaults (ALIKED aliked-n16, max_num_keypoints -1 (the package then keeps at most 20000, lightglue/aliked.py n_limit_max), detection_threshold 0.2,
    nms_radius 2; LightGlue filter_threshold 0.1, depth_confidence 0.95,
    width_confidence 0.99), the images at their own resolution (extract(..., resize=None): lightglue's ALIKED would otherwise resize to 1024). The model is
    loaded once and shared; every inference runs under one lock (the GPU is
    one), the reads, fits and refinements around it stay on the threads. The
    photo is turned by the candidate's rotation first, its keypoints turned back.'''

    rotates: ClassVar[bool] = True
    # ALIKED (BSD-3) + LightGlue (Apache-2.0), installed 2026-11-18: lightglue from git at the commit below (pip says 0.0)
    PINS: ClassVar[Dict[str, str]] = {
        'kornia': '0.7.4', 'kornia_rs': '0.2.0', 'lightglue': '5a650c444718caffc2669dc0094cde908f42dd73'}
    WEIGHTS: ClassVar[Dict[str, str]] = {
        f'{WEIGHTS_DIR}/aliked-n16.pth': '5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2',
        f'{WEIGHTS_DIR}/aliked_lightglue_v0-1_arxiv.pth': 'd975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503'}

    @classmethod
    def from_config(cls, cfg: 'LocalizerAlikedLightGlueConfig',
                    device: Optional[torch.device]) -> 'AlikedLightGlueMatcher':
        return cls(device)

    def __init__(self, device: Optional[torch.device]):
        from lightglue import ALIKED, LightGlue      # noqa: PLC0415  lazy: only this matcher needs the package
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.extractor = ALIKED(model_name='aliked-n16', max_num_keypoints=-1, detection_threshold=0.2,
                                nms_radius=2).eval().to(self.device)
        self.glue = LightGlue(features='aliked', filter_threshold=0.1, depth_confidence=0.95,
                              width_confidence=0.99).eval().to(self.device)
        self.lock: threading.Lock = threading.Lock()

    def _image(self, img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0).to(self.device)

    def query_features(self, photo: np.ndarray, rotation: int) -> AlikedFeatures:
        turned: np.ndarray = rotate_query(photo, rotation)
        with self.lock, torch.no_grad():
            feats: Dict[str, Any] = self.extractor.extract(self._image(turned), resize=None)
            pts: np.ndarray = feats['keypoints'][0].detach().cpu().numpy()
        return AlikedFeatures(feats, unrotate_points(pts, (photo.shape[0], photo.shape[1]), rotation))

    def _sync(self) -> None:
        '''Wait for the GPU, so that a timed span ends when its work does.'''
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def match(self, qf: AlikedFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
            np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64))
        with self.lock, torch.no_grad():
            if timing is not None:
                self._sync()
            t_ext: float = time.perf_counter()       # TEMPORARY (stage 3 timing split)
            feats1: Dict[str, Any] = self.extractor.extract(self._image(crop), resize=None)
            n_crop: int = int(feats1['keypoints'].shape[1])
            if timing is not None:
                self._sync()
                _timed(timing, 'crop_sift', t_ext)   # TEMPORARY (stage 3 timing split)
                timing['crop_kps'] = timing.get('crop_kps', 0.0) + n_crop  # TEMPORARY
                # the pixels the extractor saw: both images at their own resolution (`CheckTimer`)
                size_c: Any = feats1['image_size'][0]
                size_q: Any = qf.feats['image_size'][0]
                timing['px_c'] = float(size_c[0]) * float(size_c[1])
                timing['px_q'] = float(size_q[0]) * float(size_q[1])
            if n_crop == 0 or len(qf) == 0:
                return empty
            t_match: float = time.perf_counter()     # TEMPORARY (stage 3 timing split)
            out: Dict[str, Any] = self.glue({'image0': qf.feats, 'image1': feats1})
            matches: np.ndarray = out['matches'][0].detach().cpu().numpy()
            scores: np.ndarray = out['scores'][0].detach().cpu().numpy()
            dst_all: np.ndarray = feats1['keypoints'][0].detach().cpu().numpy()
            if timing is not None:
                self._sync()
                _timed(timing, 'match', t_match)     # TEMPORARY (stage 3 timing split)
        if len(matches) == 0:
            return empty
        src: np.ndarray = qf.points[matches[:, 0]].astype(np.float32).reshape(-1, 2)
        dst: np.ndarray = dst_all[matches[:, 1]].astype(np.float32).reshape(-1, 2)
        return src, dst, 1.0 - scores.astype(np.float64)


# ── config ────────────────────────────────────────────────────────────────────

@register('localizer_aliked_lightglue')
@dataclass(frozen=True)
class LocalizerAlikedLightGlueConfig(PointLocalizerConfig):
    '''`aliked-lightglue`: ALIKED + LightGlue (AlikedLightGlueMatcher); no fields of its own.'''
    BASELINE = {'min_inliers': 10, 'padding': 2,
                'ransac_px': 5.0, 'topk': 10,
                'stop': False, 'confidence_type': 'ratio', 'min_confidence': 0.0,
                'estimator': 'ransac', 'warp': 'homography', 'refine': 'none', 'coarsen': 1}
    #: AlikedLightGlueMatcher's PINS and WEIGHTS: bump with them (a package version, a weight file, fine-tuned weights)
    VERSION = 1
    #: ALIKED + LightGlue is run at x2 at most (user decision 2026-11-24)
    MAX_COARSEN: ClassVar[int] = 2


#: Named localizers, every field written out (test_config_identity's recipe
#: lint); `--stage3 aliked-lightglue:<name>`.
ALIKED_LIGHTGLUE_RECIPES: Dict[str, LocalizerAlikedLightGlueConfig] = {
    # `ncc-stop` with ALIKED + LightGlue (package defaults, native resolution) finding the pairs; estimator and refinement as `ncc-stop`.
    'ncc-stop': LocalizerAlikedLightGlueConfig(min_inliers=10, padding=2,
                                               ransac_px=5.0, topk=100,
                                               stop=True, confidence_type='ncc',
                                               min_confidence=0.6, estimator='ransac',
                                               warp='homography', refine='none', coarsen=1, workers=12, schedule='flat'),
}


class LocalizerAlikedLightGlue(PointLocalizer):
    '''Stage 3 method `aliked-lightglue` (`--stage3 aliked-lightglue:<recipe>`).'''
    CONFIG: ClassVar[type] = LocalizerAlikedLightGlueConfig
    MATCHER: ClassVar[type] = AlikedLightGlueMatcher
