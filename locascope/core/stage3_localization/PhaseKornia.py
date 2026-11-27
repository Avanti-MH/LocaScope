'''The `kornia` providers of stage 3's finder: the joint finder `loftr`, the
extractors `keynet-affnet-hardnet` and `dedode`, the matchers `adalam`, `smnn`
and `steered-smnn`. `kornia` is imported where a model is built, so importing this
module loads no model package. The package and the weights are pinned (`PINS`, the
weight tables); a config's VERSION moves with them.

Not here yet: the `dual-softmax` matcher of the DeDoDe paper (kornia has none). It
is written after `/work/u26130998/repo/DeDoDe/` is cloned, from that repo's
`DeDoDe/matchers/dual_softmax_matcher.py` and the values its demo uses.'''

import threading
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import register                            # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.PointMatching import (WEIGHTS_DIR, ExtractorConfig,  # noqa: E402
                                                              Features, FinderConfig, MatcherBase,
                                                              MatcherConfig, PhaseClock, Requirements,
                                                              unrotate_points)

PINS: Dict[str, str] = {'kornia': '0.7.4', 'kornia_rs': '0.2.0'}

#: sha256 of a weight file that has not been downloaded and hashed yet: `check_installed` refuses it. FILL after the download
UNPINNED: str = ''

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
    '''`loftr`: LoFTR outdoor through kornia (LoftrFinder). `side`: the crop's
    long side is at most this many pixels (the photo is scaled with it); 840 is
    the outdoor weights' training resolution (MegaDepth). A `side` no crop
    reaches (1_000_000) is no scaling at all. Bump VERSION with the pins and weights.'''
    side: int = 840

    KIND: ClassVar[str] = 'loftr'
    BASELINE = {'side': 840}
    VERSION = 1

    def __post_init__(self) -> None:
        if self.side < LOFTR_STRIDE:
            raise ValueError(f'side {self.side} is below the coarse stride {LOFTR_STRIDE}')

    @property
    def max_coarsen(self) -> int:
        '''LoFTR is run at its native scale only (user decision 2026-11-24).'''
        return 1


class LoftrFinder:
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
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.side: int = side
        self.rotates: bool = True
        self.model: Any = LoFTR(pretrained='outdoor').eval().to(self.device)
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
        clock: PhaseClock = PhaseClock(timing, self.device)
        with self.lock, torch.no_grad(), clock.span('match'):
            out: Dict[str, torch.Tensor] = self.model({'image0': t0, 'image1': t1})
            k0: np.ndarray = out['keypoints0'].detach().cpu().numpy().astype(np.float64)
            k1: np.ndarray = out['keypoints1'].detach().cpu().numpy().astype(np.float64)
            conf: np.ndarray = out['confidence'].detach().cpu().numpy().astype(np.float64)
        if len(conf) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64)
        # back to the original resolution, pixel centres at integers (as SIFT and ALIKED): x = (x' + 0.5) / s - 0.5
        p0: np.ndarray = np.stack([(k0[:, 0] + 0.5) / sx0 - 0.5, (k0[:, 1] + 0.5) / sy0 - 0.5], axis=1)
        p1: np.ndarray = np.stack([(k1[:, 0] + 0.5) / sx1 - 0.5, (k1[:, 1] + 0.5) / sy1 - 0.5], axis=1)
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
    '''KeyNet + AffNet + OriNet + HardNet on the grey image. The orientation is estimated, so the photo is not turned.'''
    CONFIG: ClassVar[type] = KeynetAffnetHardnetExtractorConfig
    METRIC: ClassVar[str] = 'l2'
    serial: ClassVar[bool] = True
    WEIGHTS: ClassVar[Dict[str, str]] = {
        f'{WEIGHTS_DIR}/keynet_pytorch.pth': UNPINNED,
        f'{WEIGHTS_DIR}/AffNet.pth': UNPINNED,
        f'{WEIGHTS_DIR}/OriNet.pth': UNPINNED,
        f'{WEIGHTS_DIR}/checkpoint_liberty_with_aug.pth': UNPINNED}          # HardNet(True)

    @classmethod
    def requirements(cls, cfg: KeynetAffnetHardnetExtractorConfig) -> Requirements:
        return Requirements(dict(PINS), dict(cls.WEIGHTS))

    @classmethod
    def from_config(cls, cfg: KeynetAffnetHardnetExtractorConfig,
                    device: Optional[torch.device]) -> 'KeynetAffnetHardnetExtractor':
        return cls(cfg, device)

    def __init__(self, cfg: KeynetAffnetHardnetExtractorConfig, device: Optional[torch.device]) -> None:
        from kornia.feature import KeyNetAffNetHardNet   # noqa: PLC0415
        self.cfg: KeynetAffnetHardnetExtractorConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = False
        self.model: Any = KeyNetAffNetHardNet(num_features=cfg.max_keypoints, upright=False, device=self.device).eval()

    def extract(self, img: np.ndarray) -> Features:
        from kornia.feature import get_laf_center    # noqa: PLC0415
        grey: torch.Tensor = torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                                              ).float().div(255.0)[None, None].to(self.device)
        lafs: torch.Tensor
        lafs, _resp, desc = self.model(grey)
        pts: np.ndarray = get_laf_center(lafs)[0].detach().cpu().numpy().astype(np.float32).reshape(-1, 2)
        h: int = int(img.shape[0])
        w: int = int(img.shape[1])
        return Features(points=pts, desc=desc[0], size=(h, w), px=h * w, extra={'lafs': lafs})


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
    steers: ClassVar[bool] = False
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
DEDODE_DETECTOR_FILES: Dict[str, str] = {
    'L-upright': 'dedode_detector_L.pth', 'L-C4': 'dedode_detector_C4.pth', 'L-SO2': 'dedode_detector_SO2.pth',
    'L-C4-v2': 'dedode_detector_L_v2.pth'}
DEDODE_DESCRIPTOR_FILES: Dict[str, str] = {
    'B-upright': 'dedode_descriptor_B.pth', 'G-upright': 'dedode_descriptor_G.pth',
    'B-C4': 'B_C4_Perm_descriptor_setting_C.pth', 'B-SO2': 'B_SO2_Spread_descriptor_setting_C.pth',
    'G-C4': 'G_C4_Perm_descriptor_setting_C.pth', 'G-SO2': 'G_SO2_Spread_descriptor_setting_C.pth'}
#: DeDoDe-G's encoder, loaded by kornia from torch hub (the original DINOv2 ViT-L/14, put there by the user)
DINOV2_FILE: str = 'dinov2_vitl14_pretrain.pth'
#: the descriptor dimension by descriptor family (kornia/feature/dedode/dedode.py: 256 for B, 512 for G)
DEDODE_DIM: Dict[str, int] = {'B': 256, 'G': 512}
#: DeDoDe pads to a multiple of this (kornia: `pad_if_not_divisible`)
DEDODE_PATCH: int = 14


@register('extractor_dedode')
@dataclass(frozen=True)
class DedodeExtractorConfig(ExtractorConfig):
    '''`dedode`: kornia's `DeDoDe.from_pretrained(detector, descriptor)`, fp16 on the GPU. `detector` and `descriptor` are
    kornia's weight names (`L-C4-v2`; `B-upright`, `G-upright`, `B-C4`, `G-C4`, ...); `max_keypoints` 10000 is kornia's `n`
    default. The upright descriptors are bound to the orientation (the photo is turned by the candidate's rotation); the C4 ones are
    meant for the `steered-smnn` matcher.'''
    detector: str = 'L-C4-v2'
    descriptor: str = 'G-upright'
    max_keypoints: int = 10000

    KIND: ClassVar[str] = 'dedode'
    MAX_COARSEN: ClassVar[int] = 2
    BASELINE = {'detector': 'L-C4-v2', 'descriptor': 'G-upright', 'max_keypoints': 10000}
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
        files: Dict[str, str] = {f'{WEIGHTS_DIR}/{DEDODE_DETECTOR_FILES[cfg.detector]}': UNPINNED,
                                 f'{WEIGHTS_DIR}/{DEDODE_DESCRIPTOR_FILES[cfg.descriptor]}': UNPINNED}
        if cfg.descriptor.startswith('G'):
            files[f'{WEIGHTS_DIR}/{DINOV2_FILE}'] = UNPINNED
        return Requirements(dict(PINS), files)

    @classmethod
    def from_config(cls, cfg: DedodeExtractorConfig, device: Optional[torch.device]) -> 'DedodeExtractor':
        return cls(cfg, device)

    def __init__(self, cfg: DedodeExtractorConfig, device: Optional[torch.device]) -> None:
        from kornia.feature import DeDoDe            # noqa: PLC0415
        self.cfg: DedodeExtractorConfig = cfg
        self.device: torch.device = device if device is not None else torch.device('cpu')
        self.rotates: bool = True
        amp: torch.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.model: Any = DeDoDe.from_pretrained(detector_weights=cfg.detector, descriptor_weights=cfg.descriptor,
                                                 amp_dtype=amp).to(self.device)

    def extract(self, img: np.ndarray) -> Features:
        t: torch.Tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None].to(self.device)
        h: int = int(img.shape[0])
        w: int = int(img.shape[1])
        kps: torch.Tensor
        scores: torch.Tensor
        desc: torch.Tensor
        kps, scores, desc = self.model(t, n=self.cfg.max_keypoints)
        pts: np.ndarray = kps[0].detach().cpu().numpy().astype(np.float32).reshape(-1, 2) - np.float32(0.5)
        px: int = (-(-h // DEDODE_PATCH) * DEDODE_PATCH) * (-(-w // DEDODE_PATCH) * DEDODE_PATCH)
        return Features(points=pts, desc=desc[0], size=(h, w), px=px,
                        extra={'scores': scores[0].detach().cpu().numpy()})


@register('matcher_smnn')
@dataclass(frozen=True)
class SmnnMatcherConfig(MatcherConfig):
    '''`smnn`: kornia's `match_smnn` (mutual nearest neighbours whose nearest to second-nearest distance ratio is at most
    `th`) on unit-length descriptors; 0.98 is the value in kornia's DeDoDe matching example.'''
    th: float = 0.98

    KIND: ClassVar[str] = 'smnn'
    BASELINE = {'th': 0.98}
    VERSION = 1


class SmnnMatcher(MatcherBase):
    '''Mutual nearest neighbours with the ratio test. The cost is the descriptor distance.'''
    CONFIG: ClassVar[type] = SmnnMatcherConfig
    serial: ClassVar[bool] = True
    steers: ClassVar[bool] = False
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {'dedode': {}}

    @classmethod
    def from_config(cls, cfg: SmnnMatcherConfig, device: Optional[torch.device], extractor: Any) -> 'SmnnMatcher':
        return cls(cfg.th)

    def __init__(self, th: float) -> None:
        self.th: float = th

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        from kornia.feature import match_smnn        # noqa: PLC0415
        d1: torch.Tensor = torch.nn.functional.normalize(fq.desc, dim=-1)
        d2: torch.Tensor = torch.nn.functional.normalize(fc.desc, dim=-1)
        dist: torch.Tensor
        idx: torch.Tensor
        dist, idx = match_smnn(d1, d2, self.th)
        return (idx.detach().cpu().numpy().astype(np.int64).reshape(-1, 2),
                dist.detach().cpu().numpy().astype(np.float64).reshape(-1))


@register('matcher_steered_smnn')
@dataclass(frozen=True)
class SteeredSmnnMatcherConfig(MatcherConfig):
    '''`steered-smnn`: kornia's `DescriptorMatcherWithSteerer` (C4 steerer, order 4, `global` steering, `smnn` matching, descriptors
    normalised): the combination of kornia's documentation, for the C4 descriptors (`B-C4`, `G-C4`). It finds the best of the four
    quarter turns itself, so the photo is not turned.'''
    th: float = 0.98

    KIND: ClassVar[str] = 'steered-smnn'
    BASELINE = {'th': 0.98}
    VERSION = 1


class SteeredSmnnMatcher(MatcherBase):
    '''Rotation-steered mutual nearest neighbours: the descriptors of the photo are steered in latent space by 0..3 quarter
    turns and the turn with the most matches is kept. The cost is the descriptor distance.'''
    CONFIG: ClassVar[type] = SteeredSmnnMatcherConfig
    serial: ClassVar[bool] = True
    steers: ClassVar[bool] = True
    PINS: ClassVar[Dict[str, str]] = dict(PINS)
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {'dedode': {}}

    @classmethod
    def from_config(cls, cfg: SteeredSmnnMatcherConfig, device: Optional[torch.device], extractor: Any) -> 'SteeredSmnnMatcher':
        descriptor: str = str(extractor.cfg.descriptor)
        if 'C4' not in descriptor:
            raise ValueError(f'steered-smnn needs a C4 descriptor (B-C4, G-C4), got {descriptor!r}')
        return cls(cfg.th, device, DEDODE_DIM[descriptor[0]])

    def __init__(self, th: float, device: Optional[torch.device], dim: int) -> None:
        from kornia.feature.matching import DescriptorMatcherWithSteerer   # noqa: PLC0415
        from kornia.feature.steerers import DiscreteSteerer              # noqa: PLC0415
        self.device: torch.device = device if device is not None else torch.device('cpu')
        # the C4 generator of kornia's `create_dedode_default` (which is written for 256 dimensions), for `dim` dimensions
        generator: torch.Tensor = torch.block_diag(
            *(torch.tensor([[0.0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]) for _ in range(dim // 4)))
        steerer: Any = DiscreteSteerer(generator).eval().to(self.device)
        self.matcher: Any = DescriptorMatcherWithSteerer(steerer=steerer, steerer_order=4, steer_mode='global',
                                                         match_mode='smnn', th=th)

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]:
        dist: torch.Tensor
        idx: torch.Tensor
        dist, idx, _rot = self.matcher(fq.desc, fc.desc, normalize=True)
        return (idx.detach().cpu().numpy().astype(np.int64).reshape(-1, 2),
                dist.detach().cpu().numpy().astype(np.float64).reshape(-1))
