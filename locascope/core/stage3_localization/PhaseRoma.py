'''The `romatch` provider of stage 3's finder: the joint finder `roma` (RoMa outdoor, dense matching, features and matching in
one model). `romatch` is not a pip package here: it is the clone `ROMA_REPO` at commit `ROMA_COMMIT`, put on `sys.path` where a
model is built; the clone's HEAD and the sha256 of every source file the inference imports (`ROMA_SOURCES`) are checked, so a
different checkout is refused. The weights (`roma_outdoor.pth`, `dinov2_vitl14_pretrain.pth`) are read from the local weight
directory, no network. `einops` and `loguru` are `romatch`'s imports; the fused local correlation is not used
(`use_custom_corr=False`). A config's VERSION moves with the commit, the sources and the weights.

Two ways to run it, one config (`RomaConfig`):
  `roma`          (`coarse_res` 0)  the measurement: the images go in at their own size, coarse stage only (tensor input,
                  `upsample_preds=False`); sides a multiple of 14 (the backbone's patch), refused otherwise.
  `roma-builtin`  (`coarse_res` 560, `upsample_res` 864)  RoMa's own default: both images resized to squares (coarse 560, then
                  upsampled to 864); used for the pseudo ground truth only.'''

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import torch

from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, FinderConfig, PhaseClock,  # noqa: E402
                                                              Requirements, unrotate_points)
from locascope.paths import REPOS_DIR                                                # noqa: E402

PINS: Dict[str, str] = {'einops': '0.8.2', 'loguru': '0.8.0'}

#: the RoMa clone (research code, MIT) and the commit it is at (the repo's HEAD when cloned)
ROMA_REPO: str = os.path.join(REPOS_DIR, 'RoMa')
ROMA_COMMIT: str = '77f8d68803526dcddfd9b7a46bc76125bdc25f15'

#: the sources `import romatch` and the outdoor model's inference read (path in the clone -> sha256); the benchmarks, datasets, losses,
#: training and checkpointing sub-packages are never imported and not pinned
_ROMA_SOURCE_SHA: Dict[str, str] = {
    'romatch/__init__.py': '6c02c6a719caa08da5a3c0797774bf3aa1c3d6f78c2ca503cb74c655aa711f3b',
    'romatch/models/__init__.py': '0641a484dd03c6fd4b99fff0e92360aa8492cad8c5510727b69f2fbdfc66b226',
    'romatch/models/encoders.py': '567d87dfe8e4118f2b96a504e32ab421f5c734523c3842ba50aa12acf7c30149',
    'romatch/models/matcher.py': 'acefa44a0d983be14542239b4dd43d939f1fcdd5b1c0a222dc2b964b9ffb8973',
    'romatch/models/tiny.py': '068a111a23bd84bdfa3a40252c1c4684bcca4158243b62d34c97b299d8130af6',
    'romatch/models/model_zoo/__init__.py': 'be696bc2559a367fccdaaf724e61f755c09c32a2fea7e9cd3af5af40d446477a',
    'romatch/models/model_zoo/roma_models.py': '952a417cbe4bf0a510afb011280751e19710f6736c28a0f39776d0b2841169a8',
    'romatch/models/transformer/__init__.py': 'e5c20e82ef55281e6d7dcf0269ed403ae25ef882b2c807a1da133caa5da14508',
    'romatch/models/transformer/dinov2.py': '0b835699807843d883167dd44723150bcbe08973ecb1f2a9d9817a1d962883ed',
    'romatch/models/transformer/layers/__init__.py': '6dbf9db5fd20e694d01c7c6f4bb2709890b65d17d03f666df0fddc1c77a7af28',
    'romatch/models/transformer/layers/attention.py': 'bb25a4d4f5246d68b0435d6eda1d8034562119491320e0ff3ff702734657328e',
    'romatch/models/transformer/layers/block.py': 'd00e51ef630494ca141357c7acbd57c35e4dd6fd9e0a9e3ed52d0191363d4af4',
    'romatch/models/transformer/layers/dino_head.py': '1a8dfb966458a85ba4807604a0842ed22e3ee69e0c20cebcdac99559cbd838a0',
    'romatch/models/transformer/layers/drop_path.py': '949100aac4d9c19c9d65319dbd362886c5d46a72d7586ba4fd500e9f1d51570c',
    'romatch/models/transformer/layers/layer_scale.py': '356817b5d1390737128cbcc03a5333fd3060b73beae478772282ccb851d0ef85',
    'romatch/models/transformer/layers/mlp.py': 'c18c5b3f021408597a473bb710070ec3fb3b39f5a2e42e88ae83ced425a608b5',
    'romatch/models/transformer/layers/patch_embed.py': 'b3f82e19926c9cfb63f10136aca5e8a723bde1ad62dae1d04f90d405f9439baf',
    'romatch/models/transformer/layers/swiglu_ffn.py': 'df81d9901240214edc1831ce1b77558dcd6227b29a2f000fc5f546df55d2d09a',
    'romatch/utils/__init__.py': '503f77ab2b761e3c2e3e20d16db47557cadfb8bf303add0b2435f766cfcb096b',
    'romatch/utils/kde.py': 'd904f813141c42d2a123f21bfcb85bee03d34ef2a3c9d07fe7667b828cce1a6f',
    'romatch/utils/local_correlation.py': '96fae5665a555b52316d3720e7b78c7bf33f5364901420e5bf7ba713e92a0fd2',
    'romatch/utils/transforms.py': '14bb142c7806b556fb2ee529161fafa2b99b1b9c9ae9db5955ce05521525678d',
    'romatch/utils/utils.py': '1166c0b5d942e41a13692d5b6b7fea98f1333c25bc758a27613f161d03863dc9'}
ROMA_SOURCES: Dict[str, str] = {f'{ROMA_REPO}/{rel}': sha for rel, sha in _ROMA_SOURCE_SHA.items()}

ROMA_FILE: str = f'{WEIGHTS_DIR}/roma_outdoor.pth'
DINOV2_FILE: str = f'{WEIGHTS_DIR}/dinov2_vitl14_pretrain.pth'
ROMA_WEIGHTS: Dict[str, str] = {
    ROMA_FILE: 'c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba',
    DINOV2_FILE: 'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}

#: the backbone's patch (DINOv2 ViT-L/14): an input side is a multiple of it
ROMA_PATCH: int = 14

#: the sampling of the matches out of the dense warp is random (`torch.multinomial`): a fixed seed makes one call repeatable
SAMPLE_SEED: int = 0

#: ImageNet mean / std, the normalisation RoMa's own loader applies (a tensor input is taken as already normalised)
_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def roma_head_commit() -> str:
    '''The commit the clone `ROMA_REPO` is at, read from its `.git` (HEAD as a sha, or the ref it names).'''
    git: Path = Path(ROMA_REPO) / '.git'
    head: str = (git / 'HEAD').read_text().strip()
    if head.startswith('ref: '):
        return (git / head[5:]).read_text().strip()
    return head


@dataclass(frozen=True)
class RomaFeatures:
    '''What RoMa keeps of a photo at one rotation: the turned RGB image (it has no query keypoints of its own; the pairs come from
    the match against a crop), the photo's own (h, w) and the rotation.'''
    rgb: np.ndarray
    shape: Tuple[int, int]
    rotation: int

    def __len__(self) -> int:
        # RoMa has no query keypoints; one per coarse 14 x 14 cell, only for the timing's `query_kps`
        return int(self.rgb.shape[0] * self.rgb.shape[1] // (ROMA_PATCH * ROMA_PATCH))


@register('finder_roma')
@dataclass(frozen=True)
class RomaConfig(FinderConfig):
    '''`roma`: RoMa outdoor (RomaFinder), the dense warp sampled to `num_samples` pairs (RoMa's own `sample`, balanced by certainty).
    `coarse_res` 0 (the default): the images go in at their own size and only the coarse stage runs; the two must be of ONE size (the
    model takes a pair of one size; padding the smaller one with zeros breaks the coarse global match: ExpDiagRoma 881096, 76 inliers
    where the same pair unpadded gives thousands) and its sides a multiple of 14. `coarse_res` > 0: RoMa's own way, both images resized to `coarse_res` squares and, where `upsample_res` > 0, the
    warp refined at `upsample_res` squares (560 and 864 are its defaults; recipe `roma-builtin`). Bump VERSION with the commit,
    the sources and the weights.'''
    coarse_res: int = 0
    upsample_res: int = 0
    num_samples: int = 10000

    KIND: ClassVar[str] = 'roma'
    BASELINE = {'coarse_res': 0, 'upsample_res': 0, 'num_samples': 10000}
    VERSION = 1

    def __post_init__(self) -> None:
        if self.coarse_res < 0 or self.coarse_res % ROMA_PATCH:
            raise ValueError(f'coarse_res {self.coarse_res} is neither 0 (native size) nor a multiple of {ROMA_PATCH}')
        if self.upsample_res < 0:                                    # only the coarse stage (DINOv2) needs a multiple of 14; romatch asserts nothing of the upsample resolution
            raise ValueError(f'upsample_res {self.upsample_res} is neither 0 (no upsampling) nor a positive size')
        if self.upsample_res > 0 and self.coarse_res == 0:
            raise ValueError('upsample_res needs a coarse_res: the native-size run is the coarse stage only')
        if self.num_samples < 1:
            raise ValueError(f'num_samples {self.num_samples} must be positive')

    @property
    def same_size(self) -> bool:
        '''The input rule, one owner (read by `RomaFinder`, the tests and the scope tool; not an identity field): the native run takes a pair of ONE size.'''
        return self.coarse_res == 0

    @property
    def side_multiple(self) -> int:
        '''Every side of the native run a multiple of this (the DINOv2 patch); the own-way run resizes itself and asks nothing.'''
        return ROMA_PATCH if self.coarse_res == 0 else 1

    @property
    def max_coarsen(self) -> int:
        '''RoMa is run at its native scale only (as LoFTR).'''
        return 1


class RomaFinder:
    '''RoMa outdoor (romatch at `ROMA_COMMIT`, fp16 on a GPU, `symmetric` both directions, the fused local correlation off), a dense
    matcher: the photo (turned by the candidate's rotation, its points turned back) and the crop go in, `num_samples` pairs come out of
    the warp, the cost is 1 - certainty. Native run (`coarse_res` 0): the photo and the crop must be of one size (a different one is
    refused, nothing is padded) and the model's resolution is set to it, so the refiner's scale is that of a model built for the size;
    the points are in the images' own pixels (pixel centres at integers). Own-way run (`coarse_res` > 0): PIL images, RoMa
    resizes them, the normalised points scale back to the images' own size. The model is shared, every inference runs under one lock.'''
    CONFIG: ClassVar[type] = RomaConfig

    @classmethod
    def requirements(cls, cfg: RomaConfig) -> Requirements:
        return Requirements(dict(PINS), {**ROMA_SOURCES, **ROMA_WEIGHTS})

    @classmethod
    def from_config(cls, cfg: RomaConfig, device: Optional[torch.device]) -> 'RomaFinder':
        return cls(cfg, device)

    def __init__(self, cfg: RomaConfig, device: Optional[torch.device]) -> None:
        head: str = roma_head_commit()
        if head != ROMA_COMMIT:
            raise RuntimeError(f'RoMa is pinned to commit {ROMA_COMMIT}, {ROMA_REPO} is at {head}')
        if ROMA_REPO not in sys.path:
            sys.path.insert(0, ROMA_REPO)
        from romatch import roma_outdoor             # noqa: PLC0415  lazy: only this finder needs the package
        self.cfg: RomaConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = True
        # the input rule, declared here and read by `match`, the tests and the scope tool: native size takes a pair of ONE size, every side a multiple of the patch;
        # the own-way run (PIL) resizes both images itself and asks nothing
        self.same_size: bool = cfg.same_size
        self.side_multiple: int = cfg.side_multiple
        weights: Any = torch.load(ROMA_FILE, map_location=self.device, weights_only=True)
        dinov2: Any = torch.load(DINOV2_FILE, map_location=self.device, weights_only=True)
        # native run: the model's own resolution is set per call (the 560 here only builds it); own-way run: its coarse / upsample squares
        self.model: Any = roma_outdoor(self.device, weights=weights, dinov2_weights=dinov2,
                                       coarse_res=cfg.coarse_res or 560, upsample_res=cfg.upsample_res or 864,
                                       upsample_preds=cfg.upsample_res > 0, use_custom_corr=False).eval()
        self.lock: threading.Lock = threading.Lock()

    def query_features(self, photo: np.ndarray, rotation: int) -> RomaFeatures:
        turned: np.ndarray = rotate_query(photo, rotation)
        return RomaFeatures(rgb=np.ascontiguousarray(turned), shape=(int(photo.shape[0]), int(photo.shape[1])), rotation=rotation)

    def _tensor(self, rgb: np.ndarray) -> torch.Tensor:
        '''An RGB image as the normalised tensor (1, 3, h, w).'''
        mean: torch.Tensor = torch.tensor(_MEAN, dtype=torch.float32).view(3, 1, 1)
        std: torch.Tensor = torch.tensor(_STD, dtype=torch.float32).view(3, 1, 1)
        t: torch.Tensor = (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0) - mean) / std
        return t[None].to(self.device)

    def _sample(self, warp: torch.Tensor, certainty: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        '''RoMa's own `sample` of the dense warp (seeded): the pairs as (n, 4) normalised coordinates (A then B) and their certainty.'''
        devices: List[int] = []
        if self.device.type == 'cuda':
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(SAMPLE_SEED)
            matches: torch.Tensor
            conf: torch.Tensor
            matches, conf = self.model.sample(warp, certainty, num=self.cfg.num_samples)
        return matches.detach().cpu().numpy().astype(np.float64), conf.detach().cpu().numpy().astype(np.float64)

    def match(self, qf: RomaFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgb1: np.ndarray = np.ascontiguousarray(crop)
        h0: int = int(qf.rgb.shape[0])
        w0: int = int(qf.rgb.shape[1])
        h1: int = int(rgb1.shape[0])
        w1: int = int(rgb1.shape[1])
        clock: PhaseClock = PhaseClock(timing, self.device)
        pa: np.ndarray
        pb: np.ndarray
        conf: np.ndarray
        if self.cfg.coarse_res == 0:
            if self.same_size and (h0, w0) != (h1, w1):
                raise ValueError(f'RoMa at native size needs the photo and the crop of one size (no padding), got photo {w0}x{h0}, crop {w1}x{h1}')
            h: int = h0
            w: int = w0
            if h % self.side_multiple or w % self.side_multiple:
                raise ValueError(f'RoMa at native size needs sides that are multiples of {self.side_multiple}, got {w}x{h}')
            if timing is not None:
                timing['px_q'] = float(h * w)
                timing['px_c'] = float(h * w)
            t0: torch.Tensor = self._tensor(qf.rgb)
            t1: torch.Tensor = self._tensor(rgb1)
            with self.lock, torch.no_grad(), clock.span('match'):
                self.model.h_resized = h
                self.model.w_resized = w
                warp: torch.Tensor
                certainty: torch.Tensor
                warp, certainty = self.model.match(t0, t1)
                matches: np.ndarray
                matches, conf = self._sample(warp, certainty)
            pa = np.stack([w / 2.0 * (matches[:, 0] + 1.0), h / 2.0 * (matches[:, 1] + 1.0)], axis=1)
            pb = np.stack([w / 2.0 * (matches[:, 2] + 1.0), h / 2.0 * (matches[:, 3] + 1.0)], axis=1)
        else:
            from PIL import Image                      # noqa: PLC0415
            side: int = self.cfg.upsample_res or self.cfg.coarse_res
            if timing is not None:
                timing['px_q'] = float(side * side)
                timing['px_c'] = float(side * side)
            with self.lock, torch.no_grad(), clock.span('match'):
                warp, certainty = self.model.match(Image.fromarray(qf.rgb), Image.fromarray(rgb1))
                matches, conf = self._sample(warp, certainty)
            pa = np.stack([w0 / 2.0 * (matches[:, 0] + 1.0), h0 / 2.0 * (matches[:, 1] + 1.0)], axis=1)
            pb = np.stack([w1 / 2.0 * (matches[:, 2] + 1.0), h1 / 2.0 * (matches[:, 3] + 1.0)], axis=1)
        if len(conf) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64)
        # RoMa's pixel coordinates have the pixel centres at i + 0.5; the finders' are at integers
        src: np.ndarray = unrotate_points(pa - 0.5, qf.shape, qf.rotation)
        return src.astype(np.float32), (pb - 0.5).astype(np.float32), 1.0 - conf
