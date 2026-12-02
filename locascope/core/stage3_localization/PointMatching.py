import contextlib
import importlib
import time                                  # TEMPORARY (stage 3 timing split)
import threading
import json
import os
from dataclasses import dataclass
from importlib import metadata
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Protocol, Tuple

import numpy as np
import torch


from locascope.core.config.ConfigIdentity import (ID_HEX, IdentifiedConfig, file_fingerprint,  # noqa: E402
                                                  register)
from locascope.paths import OUTPUT_ROOT, TORCH_HOME_DIR                              # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402


# TEMPORARY (stage 3 timing split): where a candidate's time goes, to be taken out
# once it is known. Every line marked TEMPORARY is part of it; `last_timing` of
# the localizer is read by BenchCommon.run_slide_stages, also marked.
def _timed(timing: Dict[str, float], key: str, since: float) -> None:
    timing[key] = timing.get(key, 0.0) + (time.perf_counter() - since)


#: Where the learned matchers' weights are: torch hub's `hub/checkpoints` under `paths.TORCH_HOME_DIR` (the compute nodes have no internet).
WEIGHTS_DIR: str = os.path.join(TORCH_HOME_DIR, 'hub', 'checkpoints')
#: torch hub's directory over `WEIGHTS_DIR` (`hub/checkpoints` is where `load_state_dict_from_url` looks for a file by its URL's last part)
TORCH_HUB_DIR: str = os.path.join(TORCH_HOME_DIR, 'hub')


def use_local_hub() -> None:
    '''Points torch hub at `TORCH_HUB_DIR` whatever `TORCH_HOME` says: every package's loader (lightglue, kornia) then finds the
    weight file `check_installed` verified, and none reaches for the network (a file that is not there is an error). A provider calls
    it where it builds a model.'''
    torch.hub.set_dir(TORCH_HUB_DIR)


# ── what a provider hands over and what it depends on ─────────────────────────

@dataclass(frozen=True, eq=False)
class Features:
    '''What an extractor finds in one image. `points` (N, 2) float32 are x y in
    the pixels of the image handed to `extract` (pixel centres at integers);
    `desc` (N, D) is a numpy array for a CPU provider and a tensor on the
    device for a GPU one; `size` is that image's (h, w); `px` the pixels the
    extractor really took in (differs from h * w where it resizes or pads);
    `extra` is the provider's own (LightGlue's feature dict, LAFs, scores,
    cv2 keypoints).'''
    points: np.ndarray
    desc: Any
    size: Tuple[int, int]
    px: int
    extra: Dict[str, Any]

    def __len__(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class Requirements:
    '''What a provider (or a finder made of providers) depends on outside the
    repo: installed packages (`pins`: name -> version, or the git commit of one
    installed from git) and local files (`weights`: path -> sha256).
    `check_installed` and the fingerprint test read it; the config VERSION of
    the provider moves with it.'''
    pins: Dict[str, str]
    weights: Dict[str, str]

    def portable_parts(self) -> List[str]:
        '''`<name>=<value>` of every pin and every weight, sorted by name; a weight is named by its path below the output root
        (`model_weights/torch/hub/checkpoints/<file>`, `repo/<clone>/<file>`). What the fingerprint test hashes: the same on
        every machine, where `weights`' own keys (the paths `check_installed` opens) are not.'''
        named: Dict[str, str] = {**self.pins, **{os.path.relpath(path, OUTPUT_ROOT): digest for path, digest in self.weights.items()}}
        return [f'{name}={value}' for name, value in sorted(named.items())]


# ── the small configs: bases (not dataclasses; the subclasses are) ────────────

class ExtractorConfig(IdentifiedConfig):
    '''Base of an extractor's config. `KIND` is the key in `EXTRACTORS` and the
    name of the descriptor family (LightGlue's `features`); `MAX_COARSEN` the
    largest `coarsen` it is run at (the photo is not shrunk, so the scale gap
    between photo and crop grows with it).'''
    KIND: ClassVar[str]
    MAX_COARSEN: ClassVar[int]


class MatcherConfig(IdentifiedConfig):
    '''Base of a matcher's config. `KIND` is the key in `MATCHERS`.'''
    KIND: ClassVar[str]


class FinderConfig(IdentifiedConfig):
    '''Base of a finder's config (what finds the pairs). `KIND` is the key in `FINDERS`.'''
    KIND: ClassVar[str]

    @property
    def max_coarsen(self) -> int:
        raise NotImplementedError


#: key -> (module, class); imported on first use, so importing this module loads no model package
EXTRACTORS: Dict[str, Tuple[str, str]] = {
    'sift':  ('locascope.core.stage3_localization.PhaseOpenCV', 'SiftExtractor'),
    'akaze': ('locascope.core.stage3_localization.PhaseOpenCV', 'AkazeExtractor'),
    'aliked': ('locascope.core.stage3_localization.PhaseLightGlue', 'AlikedExtractor'),
    'superpoint': ('locascope.core.stage3_localization.PhaseLightGlue', 'SuperPointExtractor'),
    'disk': ('locascope.core.stage3_localization.PhaseLightGlue', 'DiskExtractor'),
    'lgsift': ('locascope.core.stage3_localization.PhaseLightGlue', 'LgSiftExtractor'),
    'keynet-affnet-hardnet': ('locascope.core.stage3_localization.PhaseKornia', 'KeynetAffnetHardnetExtractor'),
    'dedode': ('locascope.core.stage3_localization.PhaseKornia', 'DedodeExtractor'),
}
MATCHERS: Dict[str, Tuple[str, str]] = {
    'nn-ratio': ('locascope.core.stage3_localization.PhaseOpenCV', 'NnRatioMatcher'),
    'lightglue': ('locascope.core.stage3_localization.PhaseLightGlue', 'LightGlueMatcher'),
    'adalam': ('locascope.core.stage3_localization.PhaseKornia', 'AdalamMatcher'),
    'dual-softmax': ('locascope.core.stage3_localization.PhaseKornia', 'DualSoftmaxMatcher'),
}
FINDERS: Dict[str, Tuple[str, str]] = {
    'extract-match': ('locascope.core.stage3_localization.PointMatching', 'ExtractMatch'),
    'loftr': ('locascope.core.stage3_localization.PhaseKornia', 'LoftrFinder'),
    'roma': ('locascope.core.stage3_localization.PhaseRoma', 'RomaFinder'),
}


def phase_class(registry: Dict[str, Tuple[str, str]], cfg: IdentifiedConfig) -> type:
    '''The provider class a phase config builds: `registry[type(cfg).KIND]`.'''
    kind: str = type(cfg).KIND                     # type: ignore[attr-defined]
    if kind not in registry:
        raise KeyError(f'no provider {kind!r}; they are {sorted(registry)}')
    module_name: str
    cls_name: str
    module_name, cls_name = registry[kind]
    return getattr(importlib.import_module(module_name), cls_name)


@register('finder_extract_match')
@dataclass(frozen=True)
class ExtractMatchConfig(FinderConfig):
    '''A finder made of two phases: an extractor (what keypoints and descriptors
    each image gets) and a matcher (what pairs them). A pair the matcher has no
    weights for (akaze + lightglue) is refused here.'''
    extractor: ExtractorConfig
    matcher: MatcherConfig

    KIND: ClassVar[str] = 'extract-match'
    BASELINE = {'extractor': 'SiftExtractorConfig', 'matcher': 'NnRatioMatcherConfig'}
    VERSION = 0

    def __post_init__(self) -> None:
        phase_class(MATCHERS, self.matcher).weights_for(phase_class(EXTRACTORS, self.extractor))     # type: ignore[attr-defined]

    @property
    def max_coarsen(self) -> int:
        return type(self.extractor).MAX_COARSEN


# ── the contracts ─────────────────────────────────────────────────────────────

class Extractor(Protocol):
    '''Keypoints and descriptors of one image. It does not time itself and does
    not lock: `ExtractMatch` owns both.'''
    CONFIG: ClassVar[type]
    #: 'l2' | 'hamming' | 'cosine': what a matcher that follows the metric reads
    METRIC: ClassVar[str]
    #: inference has to queue (one model on the GPU); False: every thread runs its own (cv2)
    serial: ClassVar[bool]
    #: the descriptors are bound to the orientation: the photo is turned by the candidate's rotation first
    rotates: bool

    @classmethod
    def requirements(cls, cfg: ExtractorConfig) -> Requirements: ...

    @classmethod
    def from_config(cls, cfg: ExtractorConfig, device: Optional[torch.device]) -> 'Extractor': ...

    def extract(self, img: np.ndarray) -> Features: ...          # RGB uint8 HxWx3


class PairMatcher(Protocol):
    '''Pairs the features of two images: (M, 2) int indices [query, crop] and the (M,) float64 cost of each.'''
    CONFIG: ClassVar[type]
    serial: ClassVar[bool]
    PINS: ClassVar[Dict[str, str]]
    #: the extractor KINDs it takes -> the weight files the pair needs (path -> sha256; may be empty)
    TAKES: ClassVar[Dict[str, Dict[str, str]]]

    @classmethod
    def weights_for(cls, extractor: type) -> Dict[str, str]: ...

    @classmethod
    def from_config(cls, cfg: MatcherConfig, device: Optional[torch.device],
                    extractor: Extractor) -> 'PairMatcher': ...

    def match(self, fq: Features, fc: Features) -> Tuple[np.ndarray, np.ndarray]: ...


class MatcherBase:
    '''The one implementation of `PairMatcher.weights_for` (a matcher class inherits it): `TAKES[extractor KIND]`; a KIND
    the matcher does not take is a ValueError that lists the ones it does.'''
    TAKES: ClassVar[Dict[str, Dict[str, str]]] = {}
    PINS: ClassVar[Dict[str, str]] = {}

    @classmethod
    def weights_for(cls, extractor: type) -> Dict[str, str]:
        kind: str = extractor.CONFIG.KIND              # type: ignore[attr-defined]
        if kind not in cls.TAKES:
            raise ValueError(f'{cls.__name__} has no weights for the {kind!r} extractor; it takes {sorted(cls.TAKES)}')
        return dict(cls.TAKES[kind])


class PairFinder(Protocol):
    '''What finds the pairs of a photo and a crop: the one contract `PointLocalizer`
    knows. Everything after the pairs (the estimator, the warp, the ops, the
    confidence, the stop) is shared.

    `query_features(photo, rotation)` is what the photo gives once per rotation
    (a finder that is not rotation-bound ignores `rotation`); `len()` of it is its
    keypoint count. `match(qf, crop, timing)` is (src, dst, cost): the pairs' photo
    px (as the photo is given, not turned), crop px, and the finder's own cost --
    SIFT: the L2 distance, LightGlue and LoFTR: 1 - the match probability. `timing`
    is the TEMPORARY (stage 3 timing split) dict. A finder is shared by every
    candidate thread, so anything it holds that is not thread-safe it guards itself.'''
    CONFIG: ClassVar[type]
    #: the photo is turned by the candidate's rotation first (the finder is bound to the orientation); False: the finder orients itself
    rotates: bool
    #: the input a finder needs of the pair (the one owner of the rule; tests and the scope tool read it): the photo and the crop of ONE size
    #: (a finder that takes the pair whole), and every side a multiple of `side_multiple` (1: any)
    same_size: bool
    side_multiple: int

    @classmethod
    def requirements(cls, cfg: FinderConfig) -> Requirements: ...

    @classmethod
    def from_config(cls, cfg: FinderConfig, device: Optional[torch.device]) -> 'PairFinder': ...

    def query_features(self, photo: np.ndarray, rotation: int) -> Any: ...

    def match(self, qf: Any, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def unrotate_points(pts: np.ndarray, shape: Tuple[int, int], rotation: int) -> np.ndarray:
    '''Points (x, y; pixel centres at integers) found on `rotate_query(photo, rotation)`
    (np.rot90, counter-clockwise) as they sit on the photo itself; `shape` is
    the photo's (h, w).'''
    k: int = (rotation // 90) % 4
    sizes: List[Tuple[int, int]] = [(int(shape[0]), int(shape[1]))]
    for _ in range(k):
        sizes.append((sizes[-1][1], sizes[-1][0]))
    out: np.ndarray = np.asarray(pts, np.float64).copy()
    i: int
    for i in range(k - 1, -1, -1):
        w_before: int = sizes[i][1]
        x: np.ndarray = out[:, 0].copy()
        y: np.ndarray = out[:, 1].copy()
        out[:, 0] = w_before - 1 - y
        out[:, 1] = x
    return out.astype(np.float32)


def installed_pin(name: str) -> str:
    '''What a pin of package `name` is compared with: the git commit it was installed from where pip recorded one, else its version.'''
    dist = metadata.distribution(name)
    raw: Optional[str] = dist.read_text('direct_url.json')
    if raw:
        commit: Optional[str] = json.loads(raw).get('vcs_info', {}).get('commit_id')
        if commit:
            return str(commit)
    return str(dist.version)


def check_installed(req: Requirements, name: str) -> None:
    '''`req`'s pins and weights against what is installed (RuntimeError on a
    difference; `name` is the provider it is for). A weight file is read through
    `ConfigIdentity.file_fingerprint` (sha256 truncated to `ID_HEX` hex,
    memoised), so it is compared with the first `ID_HEX` characters of the
    stored digest; `Requirements.weights` keeps the full sha256 for the record.'''
    pkg: str
    want: str
    for pkg, want in req.pins.items():
        have: str = installed_pin(pkg)
        if have != want:
            raise RuntimeError(f'{name} is pinned to {pkg} {want}, installed {have}')
    path: str
    digest: str
    for path, digest in req.weights.items():
        got: str = file_fingerprint(path)
        if got != digest[:ID_HEX]:
            raise RuntimeError(f'{name}: {path} has sha256 {got}.., expected {digest[:ID_HEX]}..')


def merged_requirements(*reqs: Requirements) -> Requirements:
    '''The union of several providers' requirements; one key with two values is an error.'''
    pins: Dict[str, str] = {}
    weights: Dict[str, str] = {}
    r: Requirements
    for r in reqs:
        k: str
        v: str
        for k, v in r.pins.items():
            if pins.setdefault(k, v) != v:
                raise ValueError(f'pin {k!r} is {pins[k]!r} in one provider and {v!r} in another')
        for k, v in r.weights.items():
            if weights.setdefault(k, v) != v:
                raise ValueError(f'weight {k!r} has two digests')
    return Requirements(pins, weights)


# ── the clock ─────────────────────────────────────────────────────────────────

class PhaseClock:
    '''The one owner of a phase's time. `timing` None: nothing is done (the
    production path does not sync the GPU for a clock nobody reads). Otherwise a
    span syncs the GPU on entry and on exit, so it ends when its work does, and
    adds its seconds to `timing[key]`.'''

    def __init__(self, timing: Optional[Dict[str, float]], device: Optional[torch.device]) -> None:
        self.timing: Optional[Dict[str, float]] = timing
        self.device: Optional[torch.device] = device

    def _sync(self) -> None:
        if self.device is not None and self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @contextlib.contextmanager
    def span(self, key: str) -> Iterator[None]:
        if self.timing is None:
            yield
            return
        self._sync()
        t0: float = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            _timed(self.timing, key, t0)


# ── the finder made of an extractor and a matcher ─────────────────────────────

@dataclass(frozen=True, eq=False)
class QueryFeatures:
    '''A photo's features at one rotation: what the extractor gave, and the
    keypoints as they sit on the unturned photo.'''
    feats: Features
    points: np.ndarray

    def __len__(self) -> int:
        return len(self.points)


def _no_pairs() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64)


class ExtractMatch:
    '''`FINDERS['extract-match']`: an extractor and a matcher. It owns the lock
    (one when either runs one model on the GPU), `torch.no_grad`, the turning of
    the photo by the candidate's rotation (when the extractor is bound to the orientation) and the
    timing of the two phases.'''
    CONFIG: ClassVar[type] = ExtractMatchConfig

    @classmethod
    def requirements(cls, cfg: ExtractMatchConfig) -> Requirements:
        e: type = phase_class(EXTRACTORS, cfg.extractor)
        m: type = phase_class(MATCHERS, cfg.matcher)
        er: Requirements = e.requirements(cfg.extractor)                       # type: ignore[attr-defined]
        return merged_requirements(
            er, Requirements(dict(m.PINS), {}),                                # type: ignore[attr-defined]
            Requirements({}, m.weights_for(e)))                                # type: ignore[attr-defined]

    @classmethod
    def from_config(cls, cfg: ExtractMatchConfig, device: Optional[torch.device]) -> 'ExtractMatch':
        e: Any = phase_class(EXTRACTORS, cfg.extractor).from_config(cfg.extractor, device)       # type: ignore[attr-defined]
        m: Any = phase_class(MATCHERS, cfg.matcher).from_config(cfg.matcher, device, e)          # type: ignore[attr-defined]
        return cls(e, m, device)

    def __init__(self, extractor: Any, matcher: Any, device: Optional[torch.device]) -> None:
        self.extractor: Any = extractor
        self.matcher: Any = matcher
        self.device: Optional[torch.device] = device
        self.rotates: bool = bool(extractor.rotates)
        self.same_size: bool = False                  # an extractor takes each image on its own
        self.side_multiple: int = 1
        self.lock: Optional[threading.Lock] = (
            threading.Lock() if (type(extractor).serial or type(matcher).serial) else None)

    def _guard(self) -> Any:
        return self.lock if self.lock is not None else contextlib.nullcontext()

    def query_features(self, photo: np.ndarray, rotation: int) -> QueryFeatures:
        img: np.ndarray = rotate_query(photo, rotation) if self.rotates else photo
        with self._guard(), torch.no_grad():
            f: Features = self.extractor.extract(img)
        pts: np.ndarray = (unrotate_points(f.points, (int(photo.shape[0]), int(photo.shape[1])), rotation)
                           if self.rotates else f.points)
        return QueryFeatures(f, pts)

    def match(self, qf: QueryFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        clock: PhaseClock = PhaseClock(timing, self.device)
        with self._guard(), torch.no_grad():
            with clock.span('crop_sift'):
                fc: Features = self.extractor.extract(crop)
            if timing is not None:
                timing['crop_kps'] = timing.get('crop_kps', 0.0) + len(fc)
                timing['px_c'] = float(fc.px)
                timing['px_q'] = float(qf.feats.px)
            if len(fc) == 0 or len(qf) == 0:
                return _no_pairs()
            with clock.span('match'):
                idx: np.ndarray
                cost: np.ndarray
                idx, cost = self.matcher.match(qf.feats, fc)
        if len(idx) == 0:
            return _no_pairs()
        return (qf.points[idx[:, 0]].astype(np.float32).reshape(-1, 2),
                fc.points[idx[:, 1]].astype(np.float32).reshape(-1, 2),
                np.asarray(cost, np.float64))


class QueryFeatureCache:
    '''A photo's finder features by rotation (one rotation for a finder that
    is not rotation-bound), computed on first ask under a lock, shared by the
    candidate threads of one `localize`.'''

    def __init__(self, finder: PairFinder, photo: np.ndarray):
        self.finder: PairFinder = finder
        self.rotates: bool = finder.rotates
        self.photo: np.ndarray = photo
        self.lock: threading.Lock = threading.Lock()
        self.feats: Dict[int, Any] = {}
        self.seconds: float = 0.0

    def get(self, rotation: int) -> Any:
        key: int = int(rotation) if self.rotates else 0
        with self.lock:
            if key not in self.feats:
                t0: float = time.perf_counter()      # TEMPORARY (stage 3 timing split)
                self.feats[key] = self.finder.query_features(self.photo, key)
                self.seconds += time.perf_counter() - t0   # TEMPORARY (stage 3 timing split)
            return self.feats[key]

    def n_keypoints(self) -> int:
        return sum(len(f) for f in self.feats.values())
