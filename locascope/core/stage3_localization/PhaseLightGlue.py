'''The `lightglue` package's providers of stage 3's finder: the extractors `aliked`,
`superpoint`, `disk`, `lgsift` and the matcher `lightglue`. Every extractor
runs at the image's own resolution (`extract(..., resize=None)`: the package
would otherwise resize to 1024) and every one is bound to the photo's orientation:
the photo is turned by the candidate's rotation first (`ExtractMatch`). The
package, `kornia` and the weights are pinned (`PINS`, the `WEIGHTS` tables); a
config's VERSION moves with them. `lightglue` is imported where a model is built,
so importing this module loads no model package.'''

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, ExtractorConfig,  # noqa: E402
                                                              Features, MatcherBase,
                                                              MatcherConfig, Requirements, use_local_hub)

# ALIKED (BSD-3) + LightGlue (Apache-2.0): lightglue from git at the commit below (pip says 0.0)
PINS: Dict[str, str] = {
    'kornia': '0.7.4', 'kornia_rs': '0.2.0', 'lightglue': '5a650c444718caffc2669dc0094cde908f42dd73'}

#: extractor KIND -> the weight files its network loads (path -> sha256)
EXTRACTOR_WEIGHTS: Dict[str, Dict[str, str]] = {
    'aliked': {f'{WEIGHTS_DIR}/aliked-n16.pth': '5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2'},
    'superpoint': {f'{WEIGHTS_DIR}/superpoint_v1.pth': '52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e'},
    'disk': {f'{WEIGHTS_DIR}/depth-save.pth': '9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe'},
    'lgsift': {},                                    # the package's SIFT is OpenCV's: no weights
}

#: extractor KIND -> LightGlue's own weights for the pair (torch hub's name of cvg/LightGlue v0.1_arxiv)
LIGHTGLUE_WEIGHTS: Dict[str, Dict[str, str]] = {
    'aliked': {f'{WEIGHTS_DIR}/aliked_lightglue_v0-1_arxiv.pth':
               'd975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503'},
    'superpoint': {f'{WEIGHTS_DIR}/superpoint_lightglue_v0-1_arxiv.pth': '6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a'},
    'disk': {f'{WEIGHTS_DIR}/disk_lightglue_v0-1_arxiv.pth': 'b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335'},
    'lgsift': {f'{WEIGHTS_DIR}/sift_lightglue_v0-1_arxiv.pth': '5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0'},
}


#: extractor KIND -> the name of its features in the `lightglue` package (where it differs: `lgsift` is the package's `sift`)
LIGHTGLUE_FEATURES: Dict[str, str] = {'lgsift': 'sift'}


# ── the extractors ────────────────────────────────────────────────────────────

class LightGlueExtractorBase:
    '''What the four extractors share: the package's extractor is built once, one
    model on the GPU (`serial`), the image given as a float tensor in [0, 1].
    A subclass names its `CONFIG` and builds the package's extractor in `_make`.'''
    CONFIG: ClassVar[type]
    METRIC: ClassVar[str] = 'cosine'
    serial: ClassVar[bool] = True

    @classmethod
    def requirements(cls, cfg: ExtractorConfig) -> Requirements:
        return Requirements(dict(PINS), dict(EXTRACTOR_WEIGHTS[cls.CONFIG.KIND]))     # type: ignore[attr-defined]

    @classmethod
    def from_config(cls, cfg: ExtractorConfig, device: Optional[torch.device]) -> 'LightGlueExtractorBase':
        return cls(cfg, device)

    def __init__(self, cfg: ExtractorConfig, device: Optional[torch.device]) -> None:
        use_local_hub()
        self.cfg: ExtractorConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = True
        self.model: Any = self._make(cfg).eval().to(self.device)

    def _make(self, cfg: ExtractorConfig) -> Any:
        raise NotImplementedError

    def _image(self, img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0).to(self.device)

    def extract(self, img: np.ndarray) -> Features:
        feats: Dict[str, Any] = self.model.extract(self._image(img), resize=None)
        size: Any = feats['image_size'][0]
        return Features(points=feats['keypoints'][0].detach().cpu().numpy(), desc=feats['descriptors'][0],
                        size=(int(img.shape[0]), int(img.shape[1])), px=int(float(size[0]) * float(size[1])),
                        extra={'lg': feats})


@register('extractor_aliked')
@dataclass(frozen=True)
class AlikedExtractorConfig(ExtractorConfig):
    '''`aliked`: ALIKED `aliked-n16` (package defaults: detection_threshold 0.2, nms_radius 2). `max_keypoints` -1: the
    package then keeps at most 20000 (lightglue/aliked.py n_limit_max). Bump VERSION with the pins and weights.'''
    max_keypoints: int = -1

    KIND: ClassVar[str] = 'aliked'
    #: ALIKED + LightGlue is run at x2 at most
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': -1}
    VERSION = 1


class AlikedExtractor(LightGlueExtractorBase):
    CONFIG: ClassVar[type] = AlikedExtractorConfig

    def _make(self, cfg: AlikedExtractorConfig) -> Any:
        from lightglue import ALIKED                 # noqa: PLC0415  lazy: only this provider needs the package
        return ALIKED(model_name='aliked-n16', max_num_keypoints=cfg.max_keypoints, detection_threshold=0.2, nms_radius=2)


@register('extractor_superpoint')
@dataclass(frozen=True)
class SuperPointExtractorConfig(ExtractorConfig):
    '''`superpoint`: SuperPoint (package defaults; `max_keypoints` None: no limit). Magic Leap's weights: for a research
    comparison only (their licence terms were not checked).'''
    max_keypoints: Optional[int] = None

    KIND: ClassVar[str] = 'superpoint'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': None}
    VERSION = 1


class SuperPointExtractor(LightGlueExtractorBase):
    CONFIG: ClassVar[type] = SuperPointExtractorConfig

    def _make(self, cfg: SuperPointExtractorConfig) -> Any:
        from lightglue import SuperPoint             # noqa: PLC0415
        return SuperPoint(max_num_keypoints=cfg.max_keypoints)


@register('extractor_disk')
@dataclass(frozen=True)
class DiskExtractorConfig(ExtractorConfig):
    '''`disk`: DISK, kornia's `depth` weights (package defaults; `max_keypoints` None: no limit).'''
    max_keypoints: Optional[int] = None

    KIND: ClassVar[str] = 'disk'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': None}
    VERSION = 1


class DiskExtractor(LightGlueExtractorBase):
    CONFIG: ClassVar[type] = DiskExtractorConfig

    def _make(self, cfg: DiskExtractorConfig) -> Any:
        from lightglue import DISK                   # noqa: PLC0415
        return DISK(max_num_keypoints=cfg.max_keypoints)


@register('extractor_lgsift')
@dataclass(frozen=True)
class LgSiftExtractorConfig(ExtractorConfig):
    '''`lgsift`: the `lightglue` package's own SIFT (`lightglue/sift.py`), the extractor `sift_lightglue` was trained on: OpenCV backend (no
    pycolmap), RootSIFT descriptors, the package defaults (detection_threshold 0.0066667, edge_threshold 10, num_octaves 4, nms_radius 0) and
    the keypoints' scales and orientations, which LightGlue's SIFT model reads. `max_keypoints` 4096 is the package default (the best by response are kept).
    The cap is OpenCV's nfeatures on the raw detections, applied BEFORE the package's duplicate filter (filter_dog_point), so a crop keeps fewer than
    max_keypoints points.
    Not the stage's `sift` (OpenCV defaults, plain SIFT, no limit), which stays with `nn-ratio`. Bump VERSION with the pins and weights.'''
    max_keypoints: Optional[int] = 4096

    KIND: ClassVar[str] = 'lgsift'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': 4096}
    VERSION = 1


_SAFE_SIFT: Dict[str, type] = {}


def safe_sift_class() -> type:
    '''lightglue's SIFT (pinned 5a650c4) with `extract_single_image` safe on an image where OpenCV finds no point (the package's own breaks:
    run_opencv_sift gives points of shape (0,) and descriptors None, filter_dog_point's np.maximum.at then raises 'array is not broadcastable').
    The opencv branch of the package's method, copied (sift.py:142-198): the same order -- OpenCV's nfeatures limit, filter_dog_point, top-k.'''
    if 'sift' not in _SAFE_SIFT:
        from lightglue import SIFT                                             # noqa: PLC0415  lazy: only this provider needs the package
        from lightglue.sift import filter_dog_point, run_opencv_sift          # noqa: PLC0415

        class SafeSift(SIFT):
            def extract_single_image(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
                image_np: np.ndarray = image.cpu().numpy().squeeze(0)
                keypoints: np.ndarray
                scores: np.ndarray
                scales: np.ndarray
                angles: np.ndarray
                descriptors: Any
                keypoints, scores, scales, angles, descriptors = run_opencv_sift(self.sift, (image_np * 255.0).astype(np.uint8))
                n: int = len(keypoints)
                pred: Dict[str, np.ndarray] = {
                    'keypoints': np.asarray(keypoints, np.float32).reshape(n, 2),
                    'scales': np.asarray(scales, np.float32).reshape(n),
                    'oris': np.asarray(angles, np.float32).reshape(n),
                    'descriptors': (np.asarray(descriptors, np.float32) if n else np.zeros((0, 128), np.float32)),
                    'keypoint_scores': np.asarray(scores, np.float32).reshape(n)}
                if n and self.conf.nms_radius is not None:
                    keep: np.ndarray = filter_dog_point(pred['keypoints'], pred['scales'], pred['oris'], image_np.shape,
                                                        self.conf.nms_radius, scores=pred['keypoint_scores'])
                    pred = {k: v[keep] for k, v in pred.items()}
                out: Dict[str, torch.Tensor] = {k: torch.from_numpy(v) for k, v in pred.items()}
                cap: Optional[int] = self.conf.max_num_keypoints
                if cap is not None and len(out['keypoints']) > cap:
                    idx: torch.Tensor = torch.topk(out['keypoint_scores'], cap).indices
                    out = {k: v[idx] for k, v in out.items()}
                return out
        _SAFE_SIFT['sift'] = SafeSift
    return _SAFE_SIFT['sift']


class LgSiftExtractor(LightGlueExtractorBase):
    CONFIG: ClassVar[type] = LgSiftExtractorConfig

    def __init__(self, cfg: LgSiftExtractorConfig, device: Optional[torch.device], dedupe: bool = True) -> None:
        self.dedupe: bool = dedupe                       # set before super().__init__: _make reads it
        super().__init__(cfg, device)

    def _make(self, cfg: LgSiftExtractorConfig) -> Any:
        # nms_radius 0 = the package default (same as before); None = the duplicate filter off (`raw`)
        return safe_sift_class()(backend='opencv', max_num_keypoints=cfg.max_keypoints, nms_radius=0 if self.dedupe else None)

    def raw(self) -> 'LgSiftExtractor':
        '''The same extractor without the package's duplicate filter: OpenCV's best `max_keypoints` detections (several orientations of a place each a point),
        for a caller that merges images first and filters the merged set in the package's order (the scope tool's tiles).'''
        return LgSiftExtractor(self.cfg, self.device, dedupe=False)


# ── the matcher ───────────────────────────────────────────────────────────────

@register('matcher_lightglue')
@dataclass(frozen=True)
class LightGlueMatcherConfig(MatcherConfig):
    '''`lightglue`: LightGlue with the package defaults (filter_threshold 0.1, depth_confidence 0.95,
    width_confidence 0.99), the weights of the extractor's family. No fields. Bump VERSION with the pins and weights.'''
    KIND: ClassVar[str] = 'lightglue'
    BASELINE = {}
    VERSION = 1


class LightGlueMatcher(MatcherBase):
    '''LightGlue on two extractors' feature dicts. The cost is 1 - the match probability.'''
    CONFIG: ClassVar[type] = LightGlueMatcherConfig
    serial: ClassVar[bool] = True
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = LIGHTGLUE_WEIGHTS

    @classmethod
    def from_config(cls, cfg: LightGlueMatcherConfig, device: Optional[torch.device],
                    extractor: Any) -> 'LightGlueMatcher':
        kind: str = str(extractor.CONFIG.KIND)
        return cls(device, LIGHTGLUE_FEATURES.get(kind, kind))

    def __init__(self, device: Optional[torch.device], features: str) -> None:
        from lightglue import LightGlue              # noqa: PLC0415
        use_local_hub()
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.glue: Any = LightGlue(features=features, filter_threshold=0.1, depth_confidence=0.95,
                                   width_confidence=0.99).eval().to(self.device)

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        out: Dict[str, Any] = self.glue({'image0': fq.extra['lg'], 'image1': fc.extra['lg']})
        matches: np.ndarray = out['matches'][0].detach().cpu().numpy()
        scores: np.ndarray = out['scores'][0].detach().cpu().numpy()
        return matches.astype(np.int64).reshape(-1, 2), 1.0 - scores.astype(np.float64)
