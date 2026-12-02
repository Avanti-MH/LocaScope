'''The `kornia` providers of stage 3's finder: the joint finder `loftr`, the
extractors `keynet-affnet-hardnet` and `dedode` (the B and G descriptors), the matcher
`adalam`. `kornia` is imported where a model is built, so importing this
module loads no model package. The package and the weights are pinned (`PINS`, the
weight tables); a config's VERSION moves with them. Every model is built after
`use_local_hub()`: the weights come from the local torch hub directory, no network.

`dual-softmax` is the DeDoDe paper's matcher (kornia has none), written from
the clone `DEDODE_REPO` (`paths.REPOS_DIR`/DeDoDe) at commit `DEDODE_COMMIT`; it is the matcher
of the `dedode` extractor.'''

import os
import threading
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, ExtractorConfig,  # noqa: E402
                                                              Features, FinderConfig, MatcherBase,
                                                              MatcherConfig, PhaseClock, Requirements,
                                                              unrotate_points, use_local_hub)
from locascope.paths import REPOS_DIR                                                # noqa: E402

PINS: Dict[str, str] = {'kornia': '0.7.4', 'kornia_rs': '0.2.0'}

#: LoFTR's coarse stride (1/8: an input side is a multiple of 8).
LOFTR_STRIDE: int = 8


# ── LoFTR: the joint finder ───────────────────────────────────────────────────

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


@register('finder_loftr')
@dataclass(frozen=True)
class LoftrConfig(FinderConfig):
    '''`loftr`: LoFTR outdoor through kornia (LoftrFinder). `side` 0 (the default): the images go in as given, cropped (right / bottom)
    to a multiple of the coarse stride. `side` > 0 (recipe `loftr-builtin`, the pseudo ground truth's only): the crop's long side is at
    most this many pixels and the photo is scaled with it, as LoFTR itself is run; 840 is the outdoor weights' training
    resolution (MegaDepth). Bump VERSION with the pins and weights.'''
    side: int = 0

    KIND: ClassVar[str] = 'loftr'
    BASELINE = {'side': 0}
    VERSION = 1

    def __post_init__(self) -> None:
        if self.side != 0 and self.side < LOFTR_STRIDE:
            raise ValueError(f'side {self.side} is neither 0 (no scaling) nor at least the coarse stride {LOFTR_STRIDE}')

    @property
    def max_coarsen(self) -> int:
        '''LoFTR is run at its native scale only.'''
        return 1


class LoftrFinder:
    '''LoFTR (kornia, outdoor weights, kornia's default config: coarse threshold
    0.2, border_rm 2, dual-softmax), detector-free semi-dense matching. The
    photo and the crop are taken as given (no scaling; stage 2's level makes the photo's pixels about the level's), each
    side cropped down to a multiple of `LOFTR_STRIDE` by cutting the right / bottom remainder (at most 7 px a side; no
    resampling, origin unchanged), so the points need no rescale (pixel centres at integers). With a `side` the photo and the crop are
    instead scaled by one ratio so that the crop's long side is at most `side`, each side rounded to a multiple of the stride, and the
    points are brought back to the original resolution (`loftr-builtin`). fp32, no AMP. The model is
    shared, every inference runs under one lock. The photo is turned by the
    candidate's rotation first, its points turned back.'''
    CONFIG: ClassVar[type] = LoftrConfig
    # LoFTR outdoor (kornia code Apache-2.0; the weights were trained on MegaDepth, their terms are not stated: research comparison only)
    WEIGHTS: ClassVar[Dict[str, str]] = {
        f'{WEIGHTS_DIR}/loftr_outdoor.ckpt': '21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec'}

    @classmethod
    def requirements(cls, cfg: LoftrConfig) -> Requirements:
        return Requirements(dict(PINS), dict(cls.WEIGHTS))

    @classmethod
    def from_config(cls, cfg: LoftrConfig, device: Optional[torch.device]) -> 'LoftrFinder':
        return cls(device, cfg.side)

    def __init__(self, device: Optional[torch.device], side: int) -> None:
        from kornia.feature import LoFTR             # noqa: PLC0415  lazy: only this finder needs the package
        use_local_hub()
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.side: int = side
        self.rotates: bool = True
        self.same_size: bool = False                  # each image is cropped / scaled on its own (`_prep`)
        self.side_multiple: int = 1
        self.model: Any = LoFTR(pretrained='outdoor').eval().to(self.device)
        self.lock: threading.Lock = threading.Lock()

    def query_features(self, photo: np.ndarray, rotation: int) -> LoftrFeatures:
        turned: np.ndarray = rotate_query(photo, rotation)
        grey: np.ndarray = cv2.cvtColor(np.ascontiguousarray(turned), cv2.COLOR_RGB2GRAY)
        return LoftrFeatures(grey=grey, shape=(int(photo.shape[0]), int(photo.shape[1])), rotation=rotation)

    def _prep(self, g: np.ndarray, f: Optional[float]) -> Tuple[torch.Tensor, Tuple[float, float]]:
        '''A grey image as the tensor (1, 1, h', w') in [0, 1] with sides that are multiples of the stride, and the scale
        (sx, sy) it got. `f` None: cropped (right / bottom, origin unchanged, no resampling), scale (1, 1). `f` a ratio: scaled by it
        and each side rounded to a multiple of the stride (INTER_AREA).'''
        h: int
        w: int
        h, w = g.shape
        if f is None:
            w8: int = w // LOFTR_STRIDE * LOFTR_STRIDE
            h8: int = h // LOFTR_STRIDE * LOFTR_STRIDE
            if w8 == 0 or h8 == 0:
                raise ValueError(f'LoFTR needs both sides >= {LOFTR_STRIDE} px, got {w}x{h}')
            return torch.from_numpy(np.ascontiguousarray(g[:h8, :w8])).float().div(255.0)[None, None].to(self.device), (1.0, 1.0)
        w2: int = max(LOFTR_STRIDE, int(round(w * f)) // LOFTR_STRIDE * LOFTR_STRIDE)
        h2: int = max(LOFTR_STRIDE, int(round(h * f)) // LOFTR_STRIDE * LOFTR_STRIDE)
        g2: np.ndarray = g if (w2, h2) == (w, h) else cv2.resize(g, (w2, h2), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(g2)).float().div(255.0)[None, None].to(self.device), (w2 / w, h2 / h)

    def match(self, qf: LoftrFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g1: np.ndarray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
        f: Optional[float] = None if self.side == 0 else min(1.0, self.side / max(g1.shape))
        t0: torch.Tensor
        t1: torch.Tensor
        sx0: float
        sy0: float
        sx1: float
        sy1: float
        t0, (sx0, sy0) = self._prep(qf.grey, f)
        t1, (sx1, sy1) = self._prep(g1, f)
        if timing is not None:
            # the pixels LoFTR saw are the prepared images' (`CheckTimer`)
            timing['px_q'] = float(t0.shape[2] * t0.shape[3])
            timing['px_c'] = float(t1.shape[2] * t1.shape[3])
        clock: PhaseClock = PhaseClock(timing, self.device)
        with self.lock, torch.no_grad(), clock.span('match'):
            out: Dict[str, torch.Tensor] = self.model({'image0': t0, 'image1': t1})
            k0: np.ndarray = out['keypoints0'].detach().cpu().numpy().astype(np.float64)
            k1: np.ndarray = out['keypoints1'].detach().cpu().numpy().astype(np.float64)
            conf: np.ndarray = out['confidence'].detach().cpu().numpy().astype(np.float64)
        if len(conf) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64)
        # cropped images (origin at the top-left) give points already in the input's own pixels; scaled ones go back to the original
        # resolution, pixel centres at integers (as SIFT and ALIKED): x = (x' + 0.5) / s - 0.5 (an identity at s = 1 up to rounding)
        p0: np.ndarray = k0 if f is None else np.stack([(k0[:, 0] + 0.5) / sx0 - 0.5, (k0[:, 1] + 0.5) / sy0 - 0.5], axis=1)
        p1: np.ndarray = k1 if f is None else np.stack([(k1[:, 0] + 0.5) / sx1 - 0.5, (k1[:, 1] + 0.5) / sy1 - 0.5], axis=1)
        src: np.ndarray = unrotate_points(p0, qf.shape, qf.rotation)
        return src.astype(np.float32), p1.astype(np.float32), 1.0 - conf


# ── KeyNet + AffNet + HardNet, and AdaLAM ─────────────────────────────────────

@register('extractor_keynet_affnet_hardnet')
@dataclass(frozen=True)
class KeynetAffnetHardnetExtractorConfig(ExtractorConfig):
    '''`keynet-affnet-hardnet`: kornia's `KeyNetAffNetHardNet` (KeyNet detector, AffNet affine shape, OriNet orientation,
    HardNet descriptors); `max_keypoints` 8000 is kornia's `num_features` default. Not upright: OriNet gives the orientation.'''
    max_keypoints: int = 8000

    KIND: ClassVar[str] = 'keynet-affnet-hardnet'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'max_keypoints': 8000}
    VERSION = 1


class KeynetAffnetHardnetExtractor:
    '''KeyNet + AffNet + OriNet + HardNet on the grey image. It declares `rotates` (needs the upright view): the pipeline turns the photo by the candidate's rotation before extraction and turns the points back.'''
    CONFIG: ClassVar[type] = KeynetAffnetHardnetExtractorConfig
    METRIC: ClassVar[str] = 'l2'
    serial: ClassVar[bool] = True
    WEIGHTS: ClassVar[Dict[str, str]] = {
        f'{WEIGHTS_DIR}/keynet_pytorch.pth': '59d3a46d57b439513acf531877fdfaa95eb550ccd10ec462e23d7c1f7a86d52a',
        f'{WEIGHTS_DIR}/AffNet.pth': '65c8bb2cf71e913818522d09dcc4262bcbcef5d756baa86a41f28526c2d61160',
        f'{WEIGHTS_DIR}/OriNet.pth': '030e7964ae3e136d00431c7e11c6b67df40ad299f02ac384fee0f1c3fd1dcb30',
        f'{WEIGHTS_DIR}/checkpoint_liberty_with_aug.pth':                     # HardNet(True)
        '1e9a41b19f1dc93c986e91df9aaf5696d1a777ac1d67498492856a65d6f49c16'}

    @classmethod
    def requirements(cls, cfg: KeynetAffnetHardnetExtractorConfig) -> Requirements:
        return Requirements(dict(PINS), dict(cls.WEIGHTS))

    @classmethod
    def from_config(cls, cfg: KeynetAffnetHardnetExtractorConfig,
                    device: Optional[torch.device]) -> 'KeynetAffnetHardnetExtractor':
        return cls(cfg, device)

    def __init__(self, cfg: KeynetAffnetHardnetExtractorConfig, device: Optional[torch.device]) -> None:
        from kornia.feature import KeyNetAffNetHardNet   # noqa: PLC0415
        use_local_hub()
        self.cfg: KeynetAffnetHardnetExtractorConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = True
        self.model: Any = KeyNetAffNetHardNet(num_features=cfg.max_keypoints, upright=False, device=self.device).eval()

    def extract(self, img: np.ndarray) -> Features:
        from kornia.feature import get_laf_center    # noqa: PLC0415
        grey: torch.Tensor = torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                                              ).float().div(255.0)[None, None].to(self.device)
        lafs: torch.Tensor
        resp: torch.Tensor
        desc: torch.Tensor
        lafs, resp, desc = self.model(grey)
        pts: np.ndarray = get_laf_center(lafs)[0].detach().cpu().numpy().astype(np.float32).reshape(-1, 2)
        h: int = int(img.shape[0])
        w: int = int(img.shape[1])
        return Features(points=pts, desc=desc[0], size=(h, w), px=h * w, extra={'lafs': lafs, 'scores': resp[0].detach().cpu().numpy()})


@register('matcher_adalam')
@dataclass(frozen=True)
class AdalamMatcherConfig(MatcherConfig):
    '''`adalam`: kornia's `match_adalam` (nearest neighbour then the AdaLAM geometric filter) with kornia's default
    config, on the extractor's device. No fields.'''
    KIND: ClassVar[str] = 'adalam'
    BASELINE = {}
    VERSION = 1


class AdalamMatcher(MatcherBase):
    '''AdaLAM on descriptors and LAFs. The cost is AdaLAM's own quality value.'''
    CONFIG: ClassVar[type] = AdalamMatcherConfig
    serial: ClassVar[bool] = True
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {'keynet-affnet-hardnet': {}}

    @classmethod
    def from_config(cls, cfg: AdalamMatcherConfig, device: Optional[torch.device], extractor: Any) -> 'AdalamMatcher':
        return cls(device)

    def __init__(self, device: Optional[torch.device]) -> None:
        self.device: torch.device = device if device is not None else torch.device('cpu')

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        from kornia.feature import match_adalam      # noqa: PLC0415
        quality: torch.Tensor
        idxs: torch.Tensor
        quality, idxs = match_adalam(fq.desc, fc.desc, fq.extra['lafs'], fc.extra['lafs'],
                                     config={'device': self.device}, hw1=fq.size, hw2=fc.size)
        return (idxs.detach().cpu().numpy().astype(np.int64).reshape(-1, 2),
                quality.detach().cpu().numpy().astype(np.float64).reshape(-1))


# ── DeDoDe ────────────────────────────────────────────────────────────────────

#: kornia's weight names -> the file torch hub saves (the last part of the URL, kornia/feature/dedode/dedode.py)
DEDODE_DETECTOR_FILES: Dict[str, str] = {'L-C4-v2': 'dedode_detector_L_v2.pth'}
DEDODE_DESCRIPTOR_FILES: Dict[str, str] = {'B-upright': 'dedode_descriptor_B.pth', 'G-upright': 'dedode_descriptor_G.pth'}
#: DeDoDe-G's encoder, loaded by kornia from torch hub (the original DINOv2 ViT-L/14)
DINOV2_FILE: str = 'dinov2_vitl14_pretrain.pth'
#: the sha256 of each file above (SHA256SUMS_2026-11-27.txt in the weights directory)
DEDODE_SHA256: Dict[str, str] = {
    'dedode_detector_L_v2.pth': '4113809dd9e0367af013a45fc2255a6b243ff241cd06520d17a65d9e231bdc17',
    'dedode_descriptor_B.pth': '8eccfc270ec990ced60cd54a434411a47c4c504de13586f596d042e005b3022b',
    'dedode_descriptor_G.pth': 'ef6e3f2911bb3c179960db15545a2137d0746054bb5bad75559524ccab1fee41',
    DINOV2_FILE: 'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}
#: DeDoDe's input sides are cropped (right / bottom) to a multiple of this, so kornia's `pad_if_not_divisible` never pads
DEDODE_PATCH: int = 14


@register('extractor_dedode')
@dataclass(frozen=True)
class DedodeExtractorConfig(ExtractorConfig):
    '''`dedode`: kornia's `DeDoDe.from_pretrained(detector, descriptor)`, fp16 on the GPU. `detector` and `descriptor` are
    kornia's weight names (`L-C4-v2`; `B-upright`, `G-upright`: the G descriptor also loads DINOv2 ViT-L/14 from torch hub); `max_keypoints` 10000 is kornia's `n` default. The upright descriptor is
    bound to the orientation (the photo is turned by the candidate's rotation). Only the names in the two weight tables are valid.'''
    detector: str = 'L-C4-v2'
    descriptor: str = 'B-upright'
    max_keypoints: int = 10000

    KIND: ClassVar[str] = 'dedode'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'detector': 'L-C4-v2', 'descriptor': 'B-upright', 'max_keypoints': 10000}
    VERSION = 1

    def __post_init__(self) -> None:
        if self.detector not in DEDODE_DETECTOR_FILES:
            raise ValueError(f'no DeDoDe detector {self.detector!r}; they are {", ".join(DEDODE_DETECTOR_FILES)}')
        if self.descriptor not in DEDODE_DESCRIPTOR_FILES:
            raise ValueError(f'no DeDoDe descriptor {self.descriptor!r}; they are {", ".join(DEDODE_DESCRIPTOR_FILES)}')


class DedodeExtractor:
    '''DeDoDe keypoints and descriptors (kornia). The keypoints kornia gives are in pixel-edge coordinates; they are
    brought to pixel centres at integers (minus 0.5). The descriptors are not unit length: a matcher normalises them.'''
    CONFIG: ClassVar[type] = DedodeExtractorConfig
    METRIC: ClassVar[str] = 'cosine'
    serial: ClassVar[bool] = True

    @classmethod
    def requirements(cls, cfg: DedodeExtractorConfig) -> Requirements:
        names: List[str] = [DEDODE_DETECTOR_FILES[cfg.detector], DEDODE_DESCRIPTOR_FILES[cfg.descriptor]]
        if cfg.descriptor.startswith('G'):
            names.append(DINOV2_FILE)
        return Requirements(dict(PINS), {f'{WEIGHTS_DIR}/{n}': DEDODE_SHA256[n] for n in names})

    @classmethod
    def from_config(cls, cfg: DedodeExtractorConfig, device: Optional[torch.device]) -> 'DedodeExtractor':
        return cls(cfg, device)

    def __init__(self, cfg: DedodeExtractorConfig, device: Optional[torch.device]) -> None:
        from kornia.feature import DeDoDe            # noqa: PLC0415
        use_local_hub()
        self.cfg: DedodeExtractorConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = True
        amp: torch.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.model: Any = DeDoDe.from_pretrained(detector_weights=cfg.detector, descriptor_weights=cfg.descriptor,
                                                 amp_dtype=amp).to(self.device)

    def extract(self, img: np.ndarray) -> Features:
        h: int = int(img.shape[0])
        w: int = int(img.shape[1])
        # Crop the right / bottom remainder to a multiple of 14; never pad. kornia's padding (dedode.py:87-95) normalises the keypoints
        # to the unpadded (h, w) but `describe` (dedode.py:155-164) grid_samples them on the descriptor map of the padded size, so a
        # descriptor is read x * p / n px off (p the pad, n the side). Cropped, both use one extent; the origin stays top-left, so the
        # keypoints are in the input's own pixels.
        h14: int = h // DEDODE_PATCH * DEDODE_PATCH
        w14: int = w // DEDODE_PATCH * DEDODE_PATCH
        if h14 == 0 or w14 == 0:
            raise ValueError(f'DeDoDe needs both sides >= {DEDODE_PATCH} px, got {w}x{h}')
        t: torch.Tensor = torch.from_numpy(np.ascontiguousarray(img[:h14, :w14])).permute(2, 0, 1).float().div(255.0)[None].to(self.device)
        kps: torch.Tensor
        scores: torch.Tensor
        desc: torch.Tensor
        kps, scores, desc = self.model(t, n=self.cfg.max_keypoints)
        pts: np.ndarray = kps[0].detach().cpu().numpy().astype(np.float32).reshape(-1, 2) - np.float32(0.5)
        px: int = h14 * w14
        return Features(points=pts, desc=desc[0], size=(h, w), px=px,
                        extra={'scores': scores[0].detach().cpu().numpy()})


# ── DeDoDe's own matcher: dual-softmax ────────────────────────────────────────

#: the DeDoDe repo the dual-softmax matcher is copied from, and the two files that hold it (path -> sha256; the files are part of the
#: matcher's requirements, so a different checkout is refused). The commit is the repo's HEAD when cloned.
DEDODE_COMMIT: str = '6d156183f4dc84cd704ae779eebc8350995c5b06'
DEDODE_REPO: str = os.path.join(REPOS_DIR, 'DeDoDe')
DEDODE_DUAL_SOFTMAX_FILES: Dict[str, str] = {
    f'{DEDODE_REPO}/DeDoDe/matchers/dual_softmax_matcher.py': 'f3b85f0c3efd49856a9209eecf20ee053f21c04c0ff69e1564dfafaa970b572d',
    f'{DEDODE_REPO}/DeDoDe/utils.py': 'd0c486e0278c59f4941cfb99531e9f22a70aaad1585d51bd4b304751bb92569d'}


@register('matcher_dual_softmax')
@dataclass(frozen=True)
class DualSoftmaxMatcherConfig(MatcherConfig):
    '''`dual-softmax`: the DeDoDe paper's matcher, copied from the DeDoDe repo at `DEDODE_COMMIT`:
    `DeDoDe/utils.py:691-702` (`dual_softmax_matcher`: the descriptors normalised, the similarities times `inv_temperature`, the two
    softmaxes multiplied) and `DeDoDe/matchers/dual_softmax_matcher.py:9-31` (`DualSoftMaxMatcher.match`: a pair is kept when it is the
    maximum of its row and of its column and above `threshold`). The values are those of the repo's demos
    (`demo/demo_match.py:42`: `normalize = True, inv_temp=20, threshold = 0.01`). The match
    function's own defaults (`normalize=False, inv_temp=1, threshold=0.0`) are not the demo's. Bump VERSION with the source files.'''
    inv_temperature: float = 20.0
    threshold: float = 0.01
    normalize: bool = True

    KIND: ClassVar[str] = 'dual-softmax'
    BASELINE = {'inv_temperature': 20.0, 'threshold': 0.01, 'normalize': True}
    VERSION = 1


class DualSoftmaxMatcher(MatcherBase):
    '''Dual-softmax matching of the descriptors of two images. The cost is 1 - the dual-softmax probability of the pair.'''
    CONFIG: ClassVar[type] = DualSoftmaxMatcherConfig
    serial: ClassVar[bool] = True
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {'dedode': dict(DEDODE_DUAL_SOFTMAX_FILES)}

    @classmethod
    def from_config(cls, cfg: DualSoftmaxMatcherConfig, device: Optional[torch.device],
                    extractor: Any) -> 'DualSoftmaxMatcher':
        return cls(cfg)

    def __init__(self, cfg: DualSoftmaxMatcherConfig) -> None:
        self.cfg: DualSoftmaxMatcherConfig = cfg

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        d1: torch.Tensor = fq.desc.float()
        d2: torch.Tensor = fc.desc.float()
        if self.cfg.normalize:                                           # utils.py:695-697
            d1 = d1 / d1.norm(dim=-1, keepdim=True)
            d2 = d2 / d2.norm(dim=-1, keepdim=True)
        corr: torch.Tensor = (d1 @ d2.T) * self.cfg.inv_temperature      # utils.py:698 (the repo's "b n c, b m c -> b n m", one image)
        P: torch.Tensor = corr.softmax(dim=0) * corr.softmax(dim=1)      # utils.py:701: over the photo's points (dim -2) times over the crop's (dim -1)
        # dual_softmax_matcher.py:27-28: the maximum of its row and of its column, and above the threshold
        inds: torch.Tensor = torch.nonzero((P == P.max(dim=1, keepdim=True).values)
                                           * (P == P.max(dim=0, keepdim=True).values) * (P > self.cfg.threshold))
        prob: torch.Tensor = P[inds[:, 0], inds[:, 1]]
        return (inds.detach().cpu().numpy().astype(np.int64).reshape(-1, 2),
                1.0 - prob.detach().cpu().numpy().astype(np.float64).reshape(-1))
