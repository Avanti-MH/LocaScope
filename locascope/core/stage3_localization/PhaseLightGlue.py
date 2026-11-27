'''The `lightglue` package's providers of stage 3's finder: the extractors `aliked`,
`superpoint`, `disk`, `doghardnet` and the matcher `lightglue`. Every extractor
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
                                                              MatcherConfig, Requirements)

# ALIKED (BSD-3) + LightGlue (Apache-2.0), installed 2026-11-18: lightglue from git at the commit below (pip says 0.0)
PINS: Dict[str, str] = {
    'kornia': '0.7.4', 'kornia_rs': '0.2.0', 'lightglue': '5a650c444718caffc2669dc0094cde908f42dd73'}

#: sha256 of a weight file that has not been downloaded and hashed yet: `check_installed` refuses it. FILL after the download
UNPINNED: str = ''

#: extractor KIND -> the weight files its network loads (path -> sha256)
EXTRACTOR_WEIGHTS: Dict[str, Dict[str, str]] = {
    'aliked': {f'{WEIGHTS_DIR}/aliked-n16.pth': '5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2'},
    'superpoint': {f'{WEIGHTS_DIR}/superpoint_v1.pth': UNPINNED},
    'disk': {f'{WEIGHTS_DIR}/depth-save.pth': UNPINNED},
    'doghardnet': {f'{WEIGHTS_DIR}/checkpoint_liberty_with_aug.pth': UNPINNED},
}

#: extractor KIND -> LightGlue's own weights for the pair (torch hub's name of cvg/LightGlue v0.1_arxiv)
LIGHTGLUE_WEIGHTS: Dict[str, Dict[str, str]] = {
    'aliked': {f'{WEIGHTS_DIR}/aliked_lightglue_v0-1_arxiv.pth':
               'd975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503'},
    'superpoint': {f'{WEIGHTS_DIR}/superpoint_lightglue_v0-1_arxiv.pth': UNPINNED},
    'disk': {f'{WEIGHTS_DIR}/disk_lightglue_v0-1_arxiv.pth': UNPINNED},
    'doghardnet': {f'{WEIGHTS_DIR}/doghardnet_lightglue_v0-1_arxiv.pth': UNPINNED},
}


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
    #: ALIKED + LightGlue is run at x2 at most (user decision 2026-11-24)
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


@register('extractor_doghardnet')
@dataclass(frozen=True)
class DogHardNetExtractorConfig(ExtractorConfig):
    '''`doghardnet`: OpenCV DoG keypoints with HardNet descriptors (the package's `DoGHardNet`; `max_keypoints` 4096 is its default).'''
    max_keypoints: Optional[int] = 4096

    KIND: ClassVar[str] = 'doghardnet'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': 4096}
    VERSION = 1


class DogHardNetExtractor(LightGlueExtractorBase):
    CONFIG: ClassVar[type] = DogHardNetExtractorConfig

    def _make(self, cfg: DogHardNetExtractorConfig) -> Any:
        from lightglue import DoGHardNet             # noqa: PLC0415
        return DoGHardNet(max_num_keypoints=cfg.max_keypoints)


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
    steers: ClassVar[bool] = False
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = LIGHTGLUE_WEIGHTS

    @classmethod
    def from_config(cls, cfg: LightGlueMatcherConfig, device: Optional[torch.device],
                    extractor: Any) -> 'LightGlueMatcher':
        return cls(device, str(extractor.CONFIG.KIND))

    def __init__(self, device: Optional[torch.device], features: str) -> None:
        from lightglue import LightGlue              # noqa: PLC0415
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.glue: Any = LightGlue(features=features, filter_threshold=0.1, depth_confidence=0.95,
                                   width_confidence=0.99).eval().to(self.device)

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        out: Dict[str, Any] = self.glue({'image0': fq.extra['lg'], 'image1': fc.extra['lg']})
        matches: np.ndarray = out['matches'][0].detach().cpu().numpy()
        scores: np.ndarray = out['scores'][0].detach().cpu().numpy()
        return matches.astype(np.int64).reshape(-1, 2), 1.0 - scores.astype(np.float64)
