import time                                  # TEMPORARY (stage 3 timing split)
import threading
import json
from importlib import metadata
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch


from locascope.core.config.ConfigIdentity import ID_HEX, file_fingerprint           # noqa: E402

if TYPE_CHECKING:
    from locascope.core.stage3_localization.PointLocalizer import PointLocalizerConfig


# TEMPORARY (stage 3 timing split): where a candidate's time goes, to be taken out
# once it is known. Every line marked TEMPORARY is part of it; `last_timing` of
# the localizer is read by BenchCommon.run_slide_stages, also marked.
def _timed(timing: Dict[str, float], key: str, since: float) -> None:
    timing[key] = timing.get(key, 0.0) + (time.perf_counter() - since)


# ── the matchers: what finds the pairs ────────────────────────────────────────

class PointMatcher(Protocol):
    '''Detect, describe and match: the part of stage 3 a learned matcher
    replaces. Everything after the pairs (the estimator, the warp, the
    refinement, the confidence, the stop) is shared.

    `query_features(photo, rotation)` is what the photo gives once per
    rotation (a matcher that is not rotation-bound ignores `rotation`);
    `len()` of it is its keypoint count. `match(qf, crop, timing)` is
    (src, dst, cost): the pairs' photo px (as the photo is given, not turned),
    crop px, and the matcher's own cost -- SIFT: the L2 distance, LightGlue and LoFTR:
    1 - the match probability. `timing` is the TEMPORARY (stage 3 timing
    split) dict. A matcher is shared by every candidate thread, so anything
    it holds that is not thread-safe it guards itself.'''

    #: the features depend on the candidate's rotation (the photo is turned first, as stage 2 turns it)
    rotates: ClassVar[bool]
    #: installed packages it was made with: name -> version, or the git commit of one installed from git
    PINS: ClassVar[Dict[str, str]]
    #: local files it loads: path -> sha256. PINS and WEIGHTS are checked at build (`check_installed`);
    #: the method's config VERSION moves with them
    WEIGHTS: ClassVar[Dict[str, str]]

    @classmethod
    def from_config(cls, cfg: 'PointLocalizerConfig', device: Optional[torch.device]) -> 'PointMatcher': ...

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


#: Where the learned matchers' weights are (TORCH_HOME=/work/u26130998/model_weights/torch; the compute nodes have no internet).
WEIGHTS_DIR: str = '/work/u26130998/model_weights/torch/hub/checkpoints'


def installed_pin(name: str) -> str:
    '''What a pin of package `name` is compared with: the git commit it was installed from where pip recorded one, else its version.'''
    dist = metadata.distribution(name)
    raw: Optional[str] = dist.read_text('direct_url.json')
    if raw:
        commit: Optional[str] = json.loads(raw).get('vcs_info', {}).get('commit_id')
        if commit:
            return str(commit)
    return str(dist.version)


def check_installed(matcher_cls: type) -> None:
    '''`matcher_cls`'s PINS and WEIGHTS against what is installed (RuntimeError
    on a difference). A weight file is read through
    `ConfigIdentity.file_fingerprint` (sha256 truncated to `ID_HEX` hex,
    memoised), so it is compared with the first `ID_HEX` characters of the
    stored digest; `WEIGHTS` keeps the full sha256 for the record.'''
    name: str
    want: str
    for name, want in matcher_cls.PINS.items():
        have: str = installed_pin(name)
        if have != want:
            raise RuntimeError(f'{matcher_cls.__name__} is pinned to {name} {want}, installed {have}')
    path: str
    digest: str
    for path, digest in matcher_cls.WEIGHTS.items():
        got: str = file_fingerprint(path)
        if got != digest[:ID_HEX]:
            raise RuntimeError(f'{matcher_cls.__name__}: {path} has sha256 {got}.., expected {digest[:ID_HEX]}..')


class QueryFeatureCache:
    '''A photo's matcher features by rotation (one rotation for a matcher that
    is not rotation-bound), computed on first ask under a lock, shared by the
    candidate threads of one `localize`.'''

    def __init__(self, matcher: PointMatcher, photo: np.ndarray):
        self.matcher: PointMatcher = matcher
        self.rotates: bool = matcher.rotates
        self.photo: np.ndarray = photo
        self.lock: threading.Lock = threading.Lock()
        self.feats: Dict[int, Any] = {}
        self.seconds: float = 0.0

    def get(self, rotation: int) -> Any:
        key: int = int(rotation) if self.rotates else 0
        with self.lock:
            if key not in self.feats:
                t0: float = time.perf_counter()      # TEMPORARY (stage 3 timing split)
                self.feats[key] = self.matcher.query_features(self.photo, key)
                self.seconds += time.perf_counter() - t0   # TEMPORARY (stage 3 timing split)
            return self.feats[key]

    def n_keypoints(self) -> int:
        return sum(len(f) for f in self.feats.values())
