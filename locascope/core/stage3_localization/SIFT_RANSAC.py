import time                                  # TEMPORARY (stage 3 timing split)
from concurrent.futures import ThreadPoolExecutor
import threading
import json
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, TypeVar, Union

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import (ID_HEX, IdentifiedConfig, file_fingerprint,   # noqa: E402
                                                 parts_of, register)
from locascope.core.tiles.PatchingLib import QueryPatchContainer                     # noqa: E402
from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet  # noqa: E402
from locascope.core.stage2_retrieval.Context import rotate_query                    # noqa: E402
from locascope.core.stage3_localization.FitView import ecc_refine, grey_ncc, views  # noqa: E402
from locascope.core.stage3_localization.StageInterface import (LocalizationResult,  # noqa: E402
                                                LocalizationResultSet)

R = TypeVar('R')


# ── homography predicate ──────────────────────────────────────────────────────

def is_invertible(H) -> bool:
    """Can this H be inverted at all? The first line against a degenerate one.

    Ask the question the consumers actually ask, rather than thresholding the
    determinant: a homography is defined only up to scale, so any threshold on
    det(H) is a guess about that scale, and the value being guessed at has no
    fixed meaning between two shots. `cv2.invert` with DECOMP_LU returns 0 when
    the factorisation hits a zero pivot, which is the same condition that makes
    `np.linalg.inv` raise LinAlgError.

    A singular H is not a homography. It collapses the plane onto a line, so
    infinitely many source points share one destination and no inverse mapping
    exists. `cv2.warpPerspective` does NOT say so: it inverts M internally and
    ignores invert()'s return code, so it paints black instead of failing.

    This catches only the exact half of the problem. log/TODO.log:476 records
    the other half as failure mode B: an H degenerate enough to map every match
    to one place, scoring 233-278 inliers with a ratio near 1, because every
    point passes a geometric check made with the broken H itself. Those are
    near-singular rather than singular, so LU still inverts them and this
    returns True.
    """
    ok, _ = cv2.invert(np.asarray(H, dtype=np.float64), flags=cv2.DECOMP_LU)
    return bool(ok)


# TEMPORARY (stage 3 timing split): where a candidate's time goes, to be taken out
# once it is known. Every line marked TEMPORARY is part of it; `last_timing` of
# the localizer is read by BenchCommon.run_slide_stages, also marked.
def _timed(timing: Dict[str, float], key: str, since: float) -> None:
    timing[key] = timing.get(key, 0.0) + (time.perf_counter() - since)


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

    def query_features(self, photo: np.ndarray, rotation: int) -> Any: ...

    def match(self, qf: Any, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class MatcherType:
    '''One matcher: `build(cfg, device)` makes it (once per localizer chain),
    `rotates` says its features depend on the candidate's rotation (the photo
    is turned first, as stage 2 turns it), `pins` the installed packages it was
    made with (name -> version, or the git commit of a package installed from
    one) and `weights` the local files it loads (path -> sha256); both are
    checked at build, a difference is a RuntimeError. A new package version or
    new weights is a new matcher name, so an id says which was used.'''
    build: Callable[['SiftRansacConfig', Optional[torch.device]], PointMatcher]
    rotates: bool
    pins: Dict[str, str]
    weights: Dict[str, str]


@dataclass(frozen=True)
class SiftFeatures:
    '''A photo's SIFT keypoints and descriptors.'''
    kps: tuple
    descs: Optional[np.ndarray]

    def __len__(self) -> int:
        return len(self.kps)


class SiftMatcher:
    '''SIFT, brute-force L2 with the Lowe ratio test (on the GPU, `knn_ratio_matches`,
    when `device` is CUDA; OpenCV's BFMatcher otherwise; the same matches).
    SIFT is rotation-invariant: `rotation` is ignored.'''

    def __init__(self, ratio: float, device: Optional[torch.device]):
        self.ratio: float = ratio
        self.device: Optional[torch.device] = device

    def query_features(self, photo: np.ndarray, rotation: int) -> SiftFeatures:
        gray: np.ndarray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
        kps, descs = cv2.SIFT_create().detectAndCompute(gray, None)
        return SiftFeatures(kps, descs)

    def match(self, qf: SiftFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sift = cv2.SIFT_create()
        c_gray: np.ndarray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        t_sift: float = time.perf_counter()          # TEMPORARY (stage 3 timing split)
        crop_kps, crop_descs = sift.detectAndCompute(c_gray, None)
        if timing is not None:
            _timed(timing, 'crop_sift', t_sift)      # TEMPORARY (stage 3 timing split)
            timing['crop_kps'] = timing.get('crop_kps', 0.0) + len(crop_kps)  # TEMPORARY

        # knnMatch(k=2) needs two crop descriptors to give every query its
        # second neighbour for the ratio test; a blank crop has fewer.
        good: List[cv2.DMatch]
        if qf.descs is None or crop_descs is None or len(crop_descs) < 2:
            good = []
        else:
            t_match: float = time.perf_counter()     # TEMPORARY (stage 3 timing split)
            if self.device is not None and self.device.type == 'cuda':
                good = knn_ratio_matches(qf.descs, crop_descs, self.ratio, self.device)
            else:
                bf = cv2.BFMatcher(cv2.NORM_L2)
                matches = bf.knnMatch(qf.descs, crop_descs, k=2)
                good = [m for m, n in matches if m.distance < self.ratio * n.distance]
            if timing is not None:
                _timed(timing, 'match', t_match)     # TEMPORARY (stage 3 timing split)
        src: np.ndarray = np.float32([qf.kps[m.queryIdx].pt for m in good]).reshape(-1, 2)
        dst: np.ndarray = np.float32([crop_kps[m.trainIdx].pt for m in good]).reshape(-1, 2)
        cost: np.ndarray = np.array([m.distance for m in good], dtype=np.float64)
        return src, dst, cost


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
    defaults (ALIKED aliked-n16, max_num_keypoints -1, detection_threshold 0.2,
    nms_radius 2; LightGlue filter_threshold 0.1, depth_confidence 0.95,
    width_confidence 0.99), the images at their own resolution (extract(..., resize=None): lightglue's ALIKED would otherwise resize to 1024). The model is
    loaded once and shared; every inference runs under one lock (the GPU is
    one), the reads, fits and refinements around it stay on the threads. The
    photo is turned by the candidate's rotation first, its keypoints turned back.'''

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

    def match(self, qf: AlikedFeatures, crop: np.ndarray,
              timing: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
            np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float64))
        with self.lock, torch.no_grad():
            t_ext: float = time.perf_counter()       # TEMPORARY (stage 3 timing split)
            feats1: Dict[str, Any] = self.extractor.extract(self._image(crop), resize=None)
            n_crop: int = int(feats1['keypoints'].shape[1])
            if timing is not None:
                _timed(timing, 'crop_sift', t_ext)   # TEMPORARY (stage 3 timing split)
                timing['crop_kps'] = timing.get('crop_kps', 0.0) + n_crop  # TEMPORARY
            if n_crop == 0 or len(qf) == 0:
                return empty
            t_match: float = time.perf_counter()     # TEMPORARY (stage 3 timing split)
            out: Dict[str, Any] = self.glue({'image0': qf.feats, 'image1': feats1})
            matches: np.ndarray = out['matches'][0].detach().cpu().numpy()
            scores: np.ndarray = out['scores'][0].detach().cpu().numpy()
            dst_all: np.ndarray = feats1['keypoints'][0].detach().cpu().numpy()
            if timing is not None:
                _timed(timing, 'match', t_match)     # TEMPORARY (stage 3 timing split)
        if len(matches) == 0:
            return empty
        src: np.ndarray = qf.points[matches[:, 0]].astype(np.float32).reshape(-1, 2)
        dst: np.ndarray = dst_all[matches[:, 1]].astype(np.float32).reshape(-1, 2)
        return src, dst, 1.0 - scores.astype(np.float64)


#: LoFTR outdoor's training resolution (MegaDepth, long side 840) and its coarse stride (1/8: an input side is a multiple of 8).
LOFTR_SIDE: int = 840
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
    at most `LOFTR_SIDE` (stage 2's level makes the photo's pixels about the
    level's, which keeps the two at their relative scale), each side rounded
    down to a multiple of `LOFTR_STRIDE`; the points are brought back to the
    original resolution (pixel centres at integers). fp32, no AMP. The model is
    shared, every inference runs under one lock. The photo is turned by the
    candidate's rotation first, its points turned back.'''

    def __init__(self, device: Optional[torch.device]):
        from kornia.feature import LoFTR             # noqa: PLC0415  lazy: only this matcher needs the package
        self.device: torch.device = device if device is not None else torch.device('cpu')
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
        f: float = min(1.0, LOFTR_SIDE / max(g1.shape))
        t0: torch.Tensor
        t1: torch.Tensor
        sx0: float
        sy0: float
        sx1: float
        sy1: float
        t0, (sx0, sy0) = self._prep(qf.grey, f)
        t1, (sx1, sy1) = self._prep(g1, f)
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


def build_sift(cfg: 'SiftRansacConfig', device: Optional[torch.device]) -> PointMatcher:
    return SiftMatcher(cfg.ratio, device)


def build_aliked_lightglue(cfg: 'SiftRansacConfig', device: Optional[torch.device]) -> PointMatcher:
    return AlikedLightGlueMatcher(device)


def build_loftr(cfg: 'SiftRansacConfig', device: Optional[torch.device]) -> PointMatcher:
    return LoftrMatcher(device)


#: Where the learned matchers' weights are (TORCH_HOME=/work/u26130998/model_weights/torch; the compute nodes have no internet).
WEIGHTS_DIR: str = '/work/u26130998/model_weights/torch/hub/checkpoints'

MATCHERS: Dict[str, MatcherType] = {
    'sift': MatcherType(build=build_sift, rotates=False, pins={}, weights={}),
    # ALIKED (BSD-3) + LightGlue (Apache-2.0), installed 2026-11-18: lightglue from git at the commit below (pip says 0.0)
    'aliked-lightglue': MatcherType(
        build=build_aliked_lightglue, rotates=True,
        pins={'kornia': '0.7.4', 'kornia_rs': '0.2.0', 'lightglue': '5a650c444718caffc2669dc0094cde908f42dd73'},
        weights={f'{WEIGHTS_DIR}/aliked-n16.pth': '5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2',
                 f'{WEIGHTS_DIR}/aliked_lightglue_v0-1_arxiv.pth': 'd975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503'}),
    # LoFTR outdoor (kornia code Apache-2.0; the weights were trained on MegaDepth, their terms are not stated: research comparison only)
    'loftr': MatcherType(
        build=build_loftr, rotates=True,
        pins={'kornia': '0.7.4', 'kornia_rs': '0.2.0'},
        weights={f'{WEIGHTS_DIR}/loftr_outdoor.ckpt': '21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec'}),
}


def installed_pin(name: str) -> str:
    '''What a pin of package `name` is compared with: the git commit it was installed from where pip recorded one, else its version.'''
    dist = metadata.distribution(name)
    raw: Optional[str] = dist.read_text('direct_url.json')
    if raw:
        commit: Optional[str] = json.loads(raw).get('vcs_info', {}).get('commit_id')
        if commit:
            return str(commit)
    return str(dist.version)


def build_matcher(cfg: 'SiftRansacConfig', device: Optional[torch.device]) -> PointMatcher:
    '''The matcher `cfg.matcher` names, built once; its pins and weights are
    checked first (RuntimeError on a difference). A weight file is read through
    `ConfigIdentity.file_fingerprint` (sha256 truncated to `ID_HEX` hex,
    memoised), so it is compared with the first `ID_HEX` characters of the
    stored digest; `MATCHERS[...].weights` keeps the full sha256 for the record.'''
    kind: MatcherType = MATCHERS[cfg.matcher]
    name: str
    want: str
    for name, want in kind.pins.items():
        have: str = installed_pin(name)
        if have != want:
            raise RuntimeError(f'matcher {cfg.matcher!r} is pinned to {name} {want}, installed {have}')
    path: str
    digest: str
    for path, digest in kind.weights.items():
        got: str = file_fingerprint(path)
        if got != digest[:ID_HEX]:
            raise RuntimeError(f'matcher {cfg.matcher!r}: {path} has sha256 {got}.., expected {digest[:ID_HEX]}..')
    return kind.build(cfg, device)


class QueryFeatureCache:
    '''A photo's matcher features by rotation (one rotation for a matcher that
    is not rotation-bound), computed on first ask under a lock, shared by the
    candidate threads of one `localize`.'''

    def __init__(self, matcher: PointMatcher, rotates: bool, photo: np.ndarray):
        self.matcher: PointMatcher = matcher
        self.rotates: bool = rotates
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


# ── the confidence of a fit ───────────────────────────────────────────────────

@dataclass(frozen=True)
class FitFrame:
    '''Where a candidate's fit lives: the slide reader, the photo as given, the
    frame (ds, level), the crop's level-0 read origin and its (h, w) in level
    px. What the confidence and the refiners need, without a localizer.'''
    reader: SlideReader
    photo: np.ndarray
    ds: float
    level: int
    crop_origin_l0: Tuple[int, int]
    crop_shape: Tuple[int, int]

    def answer(self) -> Dict[str, Union[float, int]]:
        '''The answer row `FitView.views` reads (`a`).'''
        return dict(ds=float(self.ds), level=int(self.level))

    def fit_row(self, H: np.ndarray) -> Dict[str, float]:
        '''The output row `FitView.views` reads (`r`): the crop box and H.'''
        ox, oy = self.crop_origin_l0
        ds: float = self.ds
        crop_h, crop_w = self.crop_shape
        return dict(
            crop_x0=float(ox), crop_y0=float(oy), crop_w0=crop_w * ds, crop_h0=crop_h * ds,
            **{f'h{i // 3}{i % 3}': float(v)
               for i, v in enumerate(np.asarray(H, np.float64).reshape(-1))})

    def to_l0(self, u: Any, v: Any) -> Tuple[float, float]:
        '''Level-0 position of crop pixel (u, v) -- fractional, through
        openslide's own rule: the read origin plus (u, v) level px times ds.'''
        return self.crop_origin_l0[0] + u * self.ds, self.crop_origin_l0[1] + v * self.ds


def ratio_of_fit(frame: FitFrame, H: np.ndarray, inliers: int,
                 n_matches: int) -> float:
    '''The share of the matches the accepted fit explains.'''
    return inliers / n_matches


def ncc_of_fit(frame: FitFrame, H: np.ndarray, inliers: int,
               n_matches: int) -> float:
    '''The query pasted back on the slide through H, correlated with the slide
    in grey over the `found` view (FitView): it can be negative, and is nan
    where it cannot be made.'''
    try:
        both = views(frame.reader, ReadSpec, frame.photo, frame.answer(), frame.fit_row(H))
        return float(grey_ncc(*both['found'][:3]))
    except Exception:            # noqa: BLE001  no value, as the demo has none
        return float('nan')


@dataclass(frozen=True)
class ConfidenceType:
    '''One way to say how sure a fit is: `of_fit(frame, H, inliers,
    n_matches)` is the value of a candidate that succeeded, as it is; `no_fit`
    is what a candidate that did not succeed is given; `found_at` is the
    threshold the reports and the demo call "found" (stage 3 itself does not
    use it); `is_ncc` says the value is the grey ncc of the final fit.'''
    of_fit: Callable[[FitFrame, np.ndarray, int, int], float]
    no_fit: float
    found_at: float
    is_ncc: bool


CONFIDENCE: Dict[str, ConfidenceType] = {
    'ratio': ConfidenceType(of_fit=ratio_of_fit, no_fit=0.0, found_at=0.5, is_ncc=False),
    'ncc': ConfidenceType(of_fit=ncc_of_fit, no_fit=float('nan'), found_at=0.6, is_ncc=True),
}


# ── the fit: estimator x warp family, and the refinement ──────────────────────

@dataclass(frozen=True)
class EstimatorType:
    '''A robust estimator: the OpenCV method flag every WARPS fit takes.'''
    flag: int


ESTIMATORS: Dict[str, EstimatorType] = {
    'ransac': EstimatorType(cv2.RANSAC),
    'magsac': EstimatorType(cv2.USAC_MAGSAC),
}

FitResult = Tuple[Optional[np.ndarray], Optional[np.ndarray]]


def fit_homography(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under a homography.'''
    return cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), flag, px)


def fit_affine(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under an affine map.'''
    A, mask = cv2.estimateAffine2D(src, dst, method=flag, ransacReprojThreshold=px)
    return (None if A is None else np.vstack([A, [0.0, 0.0, 1.0]])), mask


def fit_similarity(src: np.ndarray, dst: np.ndarray, flag: int, px: float) -> FitResult:
    '''(3x3 H, inlier mask) of the pairs under a similarity (rotation, uniform scale, shift).'''
    A, mask = cv2.estimateAffinePartial2D(src, dst, method=flag, ransacReprojThreshold=px)
    return (None if A is None else np.vstack([A, [0.0, 0.0, 1.0]])), mask


@dataclass(frozen=True)
class WarpType:
    '''A warp family: the fewest pairs it is fitted from, the estimators its
    OpenCV function takes, the fit (src, dst, flag, px) -> (3x3 H or None,
    inlier mask or None), and the ECC motion that refines it.'''
    min_pairs: int
    estimators: Tuple[str, ...]
    fit: Callable[[np.ndarray, np.ndarray, int, float], FitResult]
    ecc_motion: int


WARPS: Dict[str, WarpType] = {
    'homography': WarpType(4, ('ransac', 'magsac'), fit_homography, cv2.MOTION_HOMOGRAPHY),
    'affine':     WarpType(3, ('ransac', 'magsac'), fit_affine,     cv2.MOTION_AFFINE),
    # OpenCV 4.10: estimateAffinePartial2D takes RANSAC and LMEDS only, no USAC; ECC has no similarity motion, affine is its least superset
    'similarity': WarpType(2, ('ransac',),          fit_similarity, cv2.MOTION_AFFINE),
}


@dataclass(frozen=True)
class RefineOutcome:
    '''What a refiner hands back: the H the result keeps, whether the
    refiner's own H was kept, and ncc_of_fit(frame, H) where the refiner
    computed it (else None).'''
    H: np.ndarray
    refined: bool
    ncc: Optional[float]


@dataclass(frozen=True)
class RefinerType:
    '''A refinement of an accepted fit: (frame, H, warp) -> RefineOutcome.'''
    refine: Callable[[FitFrame, np.ndarray, WarpType], RefineOutcome]


def no_refine(frame: FitFrame, H: np.ndarray, warp: WarpType) -> RefineOutcome:
    return RefineOutcome(H, False, None)


def ecc_refine_fit(frame: FitFrame, H: np.ndarray, warp: WarpType) -> RefineOutcome:
    '''ECC from H on the `found` view; the refined H is kept only where its
    grey ncc is higher than H's (no threshold), else H stays.'''
    try:
        both = views(frame.reader, ReadSpec, frame.photo, frame.answer(), frame.fit_row(H))
    except Exception:            # noqa: BLE001  as ncc_of_fit: no view, no refinement
        return RefineOutcome(H, False, None)
    img, warped, cover, M, _ = both['found']
    ncc0: float = float(grey_ncc(img, warped, cover))          # == ncc_of_fit(frame, H): the same view, the same call
    M_ref: Optional[np.ndarray] = ecc_refine(img, frame.photo, M, warp.ecc_motion)
    if M_ref is None:
        return RefineOutcome(H, False, ncc0)
    H_ref: np.ndarray = np.asarray(H, np.float64) @ np.linalg.inv(M) @ M_ref      # back to the crop frame: M = shift @ H
    if not is_invertible(H_ref) or not np.isfinite(H_ref).all():
        return RefineOutcome(H, False, ncc0)
    ncc1: float = ncc_of_fit(frame, H_ref, 0, 0)                # its own found view, as the demo reads it
    better: bool = bool(np.isfinite(ncc1) and (not np.isfinite(ncc0) or ncc1 > ncc0))
    return RefineOutcome(H_ref, True, ncc1) if better else RefineOutcome(H, False, ncc0)


REFINERS: Dict[str, RefinerType] = {
    'none': RefinerType(no_refine),
    'ecc': RefinerType(ecc_refine_fit),
}


@dataclass(frozen=True)
class PairVerdict:
    '''One candidate's fit: the H kept (None where no usable one), the
    pairs' inlier flags of the fit, inliers, pairs, success, whether the
    refiner's H was kept, and the confidence.'''
    H: Optional[np.ndarray]
    keep: np.ndarray
    inliers: int
    n_matches: int
    success: bool
    refined: bool
    confidence: float


def verify_pairs(cfg: 'SiftRansacConfig', frame: FitFrame, src: np.ndarray, dst: np.ndarray,
                 timing: Optional[Dict[str, float]] = None) -> PairVerdict:
    '''Fit, refine and score one candidate's pairs (src: photo px, dst: crop
    px): the one path the localizer and a replay of cached pairs both take.
    `timing` is the TEMPORARY (stage 3 timing split) dict.'''
    n_matches: int = len(src)
    keep: np.ndarray = np.zeros(n_matches, dtype=bool)
    H: Optional[np.ndarray] = None
    inliers: int = 0
    success: bool = False
    warp: WarpType = WARPS[cfg.warp]
    if n_matches >= warp.min_pairs:
        t_ransac: float = time.perf_counter()        # TEMPORARY (stage 3 timing split)
        H, mask = warp.fit(src, dst, ESTIMATORS[cfg.estimator].flag, cfg.ransac_px)
        if timing is not None:
            _timed(timing, 'ransac', t_ransac)       # TEMPORARY (stage 3 timing split)
        if H is not None:
            # Count first, reject second: the inlier count is what tells the
            # two failure modes apart in the log, and it stays true of the
            # match even when the model fitted to it is thrown away.
            keep = mask.reshape(-1).astype(bool)
            inliers = int(keep.sum())
            if is_invertible(H):
                success = inliers >= cfg.min_inliers
            else:
                # findHomography returns a degenerate H when RANSAC's support
                # is the bare 4-point minimal sample: 4 pairs give exactly the
                # 8 equations H needs, so any quadruple is its own inlier set,
                # and a collinear or coincident one has no inverse. Dropped so
                # consumers' `H is not None` means what it says.
                H = None
    refined: bool = False
    ncc_known: Optional[float] = None
    if success:
        t_refine: float = time.perf_counter()        # TEMPORARY (stage 3 timing split)
        out: RefineOutcome = REFINERS[cfg.refine].refine(frame, H, warp)
        if timing is not None:
            _timed(timing, 'refine', t_refine)       # TEMPORARY (stage 3 timing split)
        H, refined, ncc_known = out.H, out.refined, out.ncc
    # The confidence of an accepted fit, as the config's type says; no fit,
    # the type's own value for none.
    kind: ConfidenceType = CONFIDENCE[cfg.confidence_type]
    t_conf: float = time.perf_counter()              # TEMPORARY (stage 3 timing split)
    confidence: float
    if not success:
        confidence = kind.no_fit
    elif kind.is_ncc and ncc_known is not None:
        confidence = ncc_known                       # already computed: the same value of the same final H
    else:
        confidence = kind.of_fit(frame, H, inliers, n_matches)
    if timing is not None:
        _timed(timing, 'confidence', t_conf)         # TEMPORARY (stage 3 timing split)
    return PairVerdict(H, keep, inliers, n_matches, success, refined, confidence)


# ── the order candidates are verified in ──────────────────────────────────────

def verify_in_rank_order(n: int, workers: int, verify: Callable[[int], R],
                         stops: Optional[Callable[[R], bool]]) -> List[R]:
    '''Ranks 0..n-1 handed out in order to `workers` threads. r* is the
    smallest rank whose result `stops` says yes to. Once r* is known no rank
    above it is handed out; the ones already running finish and their results
    are dropped. Returns the results of ranks 0..r* by rank (0..n-1 where there
    is no r* or `stops` is None). What comes back depends on the ranks alone,
    not on `workers` or on which finished first.'''
    lock: threading.Lock = threading.Lock()
    nxt: int = 0
    r_star: Optional[int] = None
    done: Dict[int, R] = {}

    def work() -> None:
        nonlocal nxt, r_star
        while True:
            with lock:
                k: int = nxt
                if k >= n or (r_star is not None and k > r_star):
                    return
                nxt += 1
            r: R = verify(k)                    # outside the lock
            with lock:
                done[k] = r
                if stops is not None and stops(r) and (r_star is None or k < r_star):
                    r_star = k

    w: int = min(workers, n)
    if w <= 1:
        work()
    else:
        with ThreadPoolExecutor(max_workers=w) as pool:
            for fut in [pool.submit(work) for _ in range(w)]:
                fut.result()
    last: int = n - 1 if r_star is None else r_star
    return [done[k] for k in range(last + 1)]


# ── config ────────────────────────────────────────────────────────────────────

@register('sift-ransac')
@dataclass(frozen=True)
class SiftRansacConfig(IdentifiedConfig):
    '''What stage 3 is: how many inliers make a fit, how far past the window
    the crop reaches, the Lowe ratio, RANSAC's reprojection threshold, and how
    many of stage 2's candidates are verified. `workers` is how many are
    verified at once -- it changes no result.

    `topk` is how many of stage 2's candidates -- the first ones, by stage 2's
    rank -- a caller hands to `localize` when it has no other say (the bench
    and locate_photo do); `localize` itself localizes the `topk` it is given.

    `confidence_type` is what `confidence` is (`CONFIDENCE`): 'ratio', inliers
    over matches, or 'ncc', the grey correlation of the fit on the slide. With
    `stop`, the candidates are verified in rank order and the search ends at
    r*, the first rank that succeeded with a confidence of at least
    `min_confidence`; without, all `topk` are verified. `min_confidence` is
    identity only with `stop` (`identity_parts`): without it, it changes no
    output, so it cannot split an id.

    `matcher` is what finds the pairs (`MATCHERS`: 'sift', 'aliked-lightglue', 'loftr');
    `estimator` x `warp` is how they are fitted (`ESTIMATORS`, `WARPS`: ransac
    or magsac; homography, affine or similarity -- not magsac with similarity,
    OpenCV has none); `refine` is what is done to an accepted fit (`REFINERS`:
    'none', or 'ecc', OpenCV's ECC from the fit, kept where the grey ncc
    rises). The defaults are the original stage 3.'''
    min_inliers: int = 10
    padding:     int = 2
    ratio:       float = 0.75
    ransac_px:   float = 5.0
    topk:        int = 10
    stop:            bool = False
    confidence_type: str = 'ratio'
    min_confidence:  float = 0.0
    matcher:     str = 'sift'
    estimator:   str = 'ransac'
    warp:        str = 'homography'
    refine:      str = 'none'
    workers:     int = 8

    BASELINE = {'min_inliers': 10, 'padding': 2, 'ratio': 0.75,
                'ransac_px': 5.0, 'topk': 10,
                'stop': False, 'confidence_type': 'ratio', 'min_confidence': 0.0,
                'matcher': 'sift', 'estimator': 'ransac', 'warp': 'homography', 'refine': 'none'}
    NOT_IDENTITY = ('workers',)
    #: The crop, the match and the fit (ConfigIdentity rule 3).
    VERSION = 0

    def __post_init__(self) -> None:
        if self.confidence_type not in CONFIDENCE:
            raise ValueError(f'no confidence type {self.confidence_type!r}; '
                             f'they are {", ".join(CONFIDENCE)}')
        if self.matcher not in MATCHERS:
            raise ValueError(f'no matcher {self.matcher!r}; they are {", ".join(MATCHERS)}')
        if self.estimator not in ESTIMATORS:
            raise ValueError(f'no estimator {self.estimator!r}; they are {", ".join(ESTIMATORS)}')
        if self.warp not in WARPS:
            raise ValueError(f'no warp {self.warp!r}; they are {", ".join(WARPS)}')
        if self.refine not in REFINERS:
            raise ValueError(f'no refine {self.refine!r}; they are {", ".join(REFINERS)}')
        if self.estimator not in WARPS[self.warp].estimators:
            legal: str = '; '.join(f'{w}: {", ".join(t.estimators)}' for w, t in WARPS.items())
            raise ValueError(f'estimator {self.estimator!r} does not fit warp {self.warp!r}; the legal ones are {legal}')

    def stops_at(self, success: bool, confidence: float) -> bool:
        '''Whether a candidate with this outcome is r*: `stop` is on, it
        succeeded and its confidence is at least `min_confidence` (a nan
        confidence is never).'''
        return self.stop and success and confidence >= self.min_confidence

    def identity_parts(self) -> List[str]:
        return parts_of(self, exclude=() if self.stop else ('min_confidence',))


#: Named localizers, every field written out (test_config_identity's recipe
#: lint); `--stage3 sift:<name>`.
SIFT_RECIPES: Dict[str, SiftRansacConfig] = {
    'default': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                ransac_px=5.0, topk=100,
                                stop=False, confidence_type='ratio',
                                min_confidence=0.0, matcher='sift', estimator='ransac',
                                warp='homography', refine='none', workers=12),   # 8 -> 12 (2026-11-18): ExpStage3 CACHE CHECK PASS, 4800 candidates bit-equal
    'ncc-stop': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                 ransac_px=5.0, topk=100,
                                 stop=True, confidence_type='ncc',
                                 min_confidence=0.6, matcher='sift', estimator='ransac',
                                 warp='homography', refine='none', workers=12),
    # `ncc-stop` with MAGSAC++ instead of RANSAC and ECC on every accepted fit (a prior choice, not measured; see the ExpStage3 reports).
    # The estimator x warp combinations are ransac and magsac x homography and affine, ransac x similarity; named
    # `ncc-stop-<estimator>-<warp>-<refine>`, the baseline values left out. Listed: magsac-ecc, and the three that take it apart (replay only,
    # to see which of its parts helps): magsac (no ECC), magsac-affine, similarity.
    'ncc-stop-magsac-ecc': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                            ransac_px=5.0, topk=100,
                                            stop=True, confidence_type='ncc',
                                            min_confidence=0.6, matcher='sift', estimator='magsac',
                                            warp='homography', refine='ecc', workers=12),
    'ncc-stop-magsac': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                        ransac_px=5.0, topk=100,
                                        stop=True, confidence_type='ncc',
                                        min_confidence=0.6, matcher='sift', estimator='magsac',
                                        warp='homography', refine='none', workers=12),
    'ncc-stop-magsac-affine': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                               ransac_px=5.0, topk=100,
                                               stop=True, confidence_type='ncc',
                                               min_confidence=0.6, matcher='sift', estimator='magsac',
                                               warp='affine', refine='none', workers=12),
    'ncc-stop-similarity': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                            ransac_px=5.0, topk=100,
                                            stop=True, confidence_type='ncc',
                                            min_confidence=0.6, matcher='sift', estimator='ransac',
                                            warp='similarity', refine='none', workers=12),
    # `ncc-stop` with ALIKED + LightGlue (package defaults, native resolution) finding the pairs; estimator and refinement as `ncc-stop`.
    'ncc-stop-aliked-lightglue': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                                  ransac_px=5.0, topk=100,
                                                  stop=True, confidence_type='ncc',
                                                  min_confidence=0.6, matcher='aliked-lightglue', estimator='ransac',
                                                  warp='homography', refine='none', workers=12),
    # `ncc-stop` with LoFTR (outdoor, kornia defaults; photo and crop scaled together to a long side of 840 for the crop) finding the pairs.
    'ncc-stop-loftr': SiftRansacConfig(min_inliers=10, padding=2, ratio=0.75,
                                       ransac_px=5.0, topk=100,
                                       stop=True, confidence_type='ncc',
                                       min_confidence=0.6, matcher='loftr', estimator='ransac',
                                       warp='homography', refine='none', workers=12),
}


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SiftRansacResult(LocalizationResult):
    '''Where the query is, LEVEL-0 and fractional: the crop's read origin
    plus the homography's offset times ds, with nothing truncated on the way
    (see stage2_retrieval/StageInterface.py for why that matters).

    The fields every localizer has are `LocalizationResult`'s (x0, y0, the
    centre, `confidence`, rank, candidate, ds, level). `x0, y0` is where the
    query's own (0, 0) landed; `center_x0, center_y0` its centre through H. The
    centre is the rotation-invariant anchor -- the query is rotated about it --
    so prefer it when the orientation is unknown. On a failed fit both fall
    back to the candidate window's own position, and `confidence` is the
    `confidence_type`'s `no_fit` (0.0 for 'ratio', nan for 'ncc').

    `confidence` is reported as the config's `confidence_type` says, of an
    accepted fit. 'ratio': `inlier_count / match_count`, the share of the
    matches the fit explains, which log/TODO.log (2026-08-08) measured to
    separate right from wrong where the absolute inlier count does not (that
    measurement is of 'ratio' only). 'ncc': the grey correlation of the fit on
    the slide, negative or nan where it is. `success` is not changed by the
    confidence; `localized` is `success`.

    `crop_l0` is the crop's level-0 box (x, y, w, h). `pairs` holds every
    ratio-test match as rows (qx, qy, x0, y0, distance, inlier): the query
    pixel, where its crop match sits at level 0, the descriptor distance, and
    whether the fit kept it (the fit's own inlier flag, before any
    refinement). `distance` is the matcher's own cost: SIFT's L2 distance,
    LightGlue's 1 - the match probability, LoFTR's 1 - its confidence. `H` is the last one kept: the
    refinement's where it raised the ncc (`refined`), else the fit's.'''
    H: Optional[np.ndarray]  # 3x3, query px -> wsi_crop px; None if failed
    inlier_count: int
    match_count: int
    success: bool
    crop_l0: Optional[Tuple[float, float, float, float]] = None
    pairs: Optional[np.ndarray] = field(default=None, repr=False)
    refined: bool = False

    @property
    def localized(self) -> bool:
        return self.success

    def row(self) -> Dict[str, Optional[Union[int, float, bool, str]]]:
        '''This result as one table row: the candidate it verified, where the
        query landed, the fit and the crop. `pairs` is `pair_rows`'.'''
        c: Candidate = self.candidate
        H: Union[np.ndarray, List[None]] = (
            np.asarray(self.H, dtype=np.float64).reshape(-1) if self.H is not None
            else [None] * 9)
        crop: Tuple[Optional[float], ...] = self.crop_l0 or (None,) * 4
        return dict(
            rank=self.rank + 1, region=c.region_index, lattice=c.lattice,
            row=c.row, col=c.col, rotation=c.rotation,
            success=self.success, n_good=self.match_count,
            n_inliers=self.inlier_count, confidence=self.confidence,
            refined=self.refined,
            x0=self.x0, y0=self.y0,
            center_x0=self.center_x0, center_y0=self.center_y0,
            **{f'h{i // 3}{i % 3}': (None if v is None else float(v))
               for i, v in enumerate(H)},
            crop_x0=crop[0], crop_y0=crop[1], crop_w0=crop[2], crop_h0=crop[3])

    def pair_rows(self) -> List[dict]:
        if self.pairs is None:
            return []
        return [dict(rank=self.rank + 1, qx=float(p[0]), qy=float(p[1]),
                     x0=float(p[2]), y0=float(p[3]), dist=float(p[4]),
                     inlier=bool(p[5])) for p in self.pairs]


# ── Localizer class ───────────────────────────────────────────────────────────

class SiftRansacLocalizer:
    '''
    Stage 3: a matcher (SIFT by default) and a robust fit (RANSAC by default),
    optionally refined, inside the candidate windows of stage 2 (the config
    names the matcher, the estimator, the warp and the refinement).

        loc = SiftRansacLocalizer(SIFT_RECIPES['default']).build(wsi)
        results = loc.localize(query, candidate_set, topk)   # one per verified rank
        result = loc.localize_one(query, candidate_set, rank=0)

    This is stage 3's `Localizer` (StageInterface.py): `localize` returns a
    LocalizationResultSet of SiftRansacResult, each a LocalizationResult.

    Retrieval places the query to a tile; this places it to a pixel:

      read_wsi_crop       the candidate's window +- `padding` tiles, clipped to
                          its region, read on demand at the candidate set's
                          level; `crop_origin_l0` is the level-0 integer the
                          read started at
      detect_and_match    the matcher's pairs of query and crop (SIFT: brute-force
                          match, Lowe ratio, on the GPU when the stage was given
                          a CUDA device, `knn_ratio_matches`; OpenCV's BFMatcher
                          otherwise)
      estimate_homography the fit's H (`verify_pairs`): query px -> crop px; a crop pixel (u, v)
                          is level-0 crop_origin_l0 + (u, v) * ds, so the
                          query's (0, 0) and centre go through H and land at
                          level-0, fractional

    `localize` verifies the first `topk` candidates: the query's SIFT
    once, each candidate's crop, match and fit on its own thread, handed out in
    rank order (with `cfg.stop`, up to r*). A fit with fewer than `min_inliers`
    inliers, or a degenerate H, falls back to the candidate window's own
    position. Intermediate state stays on self for the figures; each step
    builds the ones before it if not called yet.

    THREADS. When `localize` runs more than one thread it sets OpenCV's own to
    1 (`cv2.setNumThreads`, process-wide): the candidates already run
    `workers` at a time and OpenCV's inner threads on top only fight them. This
    is a deliberate exception to host/cpu.py's "a library does not set the
    thread count" (the user agreed): job 793019 measured 12 workers with 1
    OpenCV thread at 9.87 s a photo against 12.34 s for 8 workers with the
    default, with the same candidate results.
    '''

    def __init__(self, cfg: SiftRansacConfig,
                 device: Optional[Union[str, torch.device]] = None,
                 matcher: Optional[PointMatcher] = None):
        '''`device` is how the matching runs, not what the stage is (the same
        split as `workers`): a CUDA device matches on the GPU, anything else --
        None, a CPU -- with OpenCV, as before. The matches are the same.
        `matcher` is the built `cfg.matcher` to share (the candidates' own
        localizers take their parent's: a learned model is loaded once); None
        builds it (`build_matcher`: pins and weights checked).'''
        if not isinstance(cfg, SiftRansacConfig):
            raise TypeError(f'SiftRansacLocalizer takes a SiftRansacConfig (a '
                            f'SIFT_RECIPES entry or a replace of one), got '
                            f'{type(cfg).__name__}')
        self.cfg = cfg
        self.device: Optional[torch.device] = (
            None if device is None else torch.device(device))
        self.matcher: PointMatcher = matcher if matcher is not None else build_matcher(cfg, self.device)
        self.reader: Optional[SlideReader] = None
        self.last_timing: Dict[str, float] = {}      # TEMPORARY (stage 3 timing split)
        self._reset(None, None, 0)

    @property
    def min_inliers(self) -> int:
        return self.cfg.min_inliers

    @property
    def padding(self) -> int:
        return self.cfg.padding

    def build(self, wsi) -> 'SiftRansacLocalizer':
        '''Bind a slide. The localizer reads its own crops: a SlideReader of
        its own, not one borrowed from stage 2.'''
        self.reader = wsi if isinstance(wsi, SlideReader) else SlideReader(wsi)
        return self

    def _reset(self, query, cs, rank) -> None:
        self.query = query
        self.cs = cs
        self.rank = rank
        self.timing: Dict[str, float] = {}           # TEMPORARY (stage 3 timing split)
        self.candidate: Optional[Candidate] = cs[rank] if cs is not None else None
        self.wsi_crop: Optional[np.ndarray] = None
        #: level-0 integer the crop's read started at: wsi_crop[0, 0]
        self.crop_origin_l0: Optional[Tuple[int, int]] = None
        #: the photo's matcher features by rotation (shared by the candidates of one `localize`)
        self.features: Optional[QueryFeatureCache] = None
        #: the matcher's pairs: photo px, crop px, the matcher's cost
        self.src: Optional[np.ndarray] = None
        self.dst: Optional[np.ndarray] = None
        self.cost: Optional[np.ndarray] = None
        self.result: Optional[SiftRansacResult] = None

    def localize_one(self, query: Union[np.ndarray, QueryPatchContainer],
                     cs: CandidateSet, rank: int = 0) -> SiftRansacResult:
        '''Candidate `rank` of `cs` alone, for a caller that steps through the
        stage (the figures, test_locascope_stages).'''
        self.prepare(query, cs, rank)
        return self.estimate_homography()

    def localize(self, query: Union[np.ndarray, QueryPatchContainer],
                 cs: CandidateSet, topk: int) -> LocalizationResultSet:
        '''Stage 3 on stage 2's output: the first `topk` candidates, verified,
        in rank order (position is the rank). The query's keypoints are
        computed once and shared; each rank runs on a localizer of its own,
        `workers` at a time. With `cfg.stop` the set ends at r*, the first rank
        that succeeded with a confidence of at least `cfg.min_confidence`
        (`verify_in_rank_order`); without it, or where there is no r*, it is
        all of them.'''
        n: int = min(int(topk), len(cs))
        if n <= 0:
            return LocalizationResultSet(results=())
        t_wall: float = time.perf_counter()          # TEMPORARY (stage 3 timing split)
        self.prepare(query, cs, 0)
        cut: QueryPatchContainer = self.query
        feats: QueryFeatureCache = QueryFeatureCache(
            self.matcher, MATCHERS[self.cfg.matcher].rotates, cut.img)
        if not feats.rotates:
            feats.get(0)             # a matcher that does not turn the photo: its features once, up front
        kids: List[SiftRansacLocalizer] = []         # TEMPORARY (stage 3 timing split)

        def one(rank: int) -> SiftRansacResult:
            loc: SiftRansacLocalizer = SiftRansacLocalizer(
                self.cfg, self.device, self.matcher).build(self.reader)
            loc._reset(cut, cs, rank)
            loc.features = feats
            kids.append(loc)                         # TEMPORARY (stage 3 timing split)
            return loc.estimate_homography()

        if min(self.cfg.workers, n) > 1 and cv2.getNumThreads() != 1:
            cv2.setNumThreads(1)    # process-wide; see the class docstring (THREADS)
        stops: Optional[Callable[[SiftRansacResult], bool]] = (
            (lambda r: self.cfg.stops_at(r.success, r.confidence))
            if self.cfg.stop else None)         # nan >= x is False: nan is never r*
        results: List[SiftRansacResult] = verify_in_rank_order(
            n, self.cfg.workers, one, stops)
        # TEMPORARY (stage 3 timing split): the candidates' steps added up
        total: Dict[str, float] = {
            'wall': time.perf_counter() - t_wall, 'query_sift': feats.seconds,
            'candidates': float(len(kids)), 'query_kps': float(feats.n_keypoints())}
        for kid in kids:
            for key, seconds in kid.timing.items():
                total[key] = total.get(key, 0.0) + seconds
        self.last_timing = total
        return LocalizationResultSet(results=tuple(results))

    def prepare(self, query, cs: CandidateSet, rank: int = 0) -> 'SiftRansacLocalizer':
        '''Set the query and the candidate without running anything -- for a
        caller that steps through the stages (the figures).'''
        if self.reader is None:
            raise RuntimeError('call build(wsi) first')
        if not isinstance(query, QueryPatchContainer):
            qc = QueryPatchContainer(np.asarray(query))
            qc.extract_all(cs.grids[cs[rank].region_index].tile_size, overlap=True)
            query = qc
        self._reset(query, cs, rank)
        return self

    def frame(self) -> FitFrame:
        '''Where this candidate's fit lives (what the confidence and the refiner read).'''
        return FitFrame(self.reader, self.query.img, self.cs.ds, self.cs.level,
                        self.crop_origin_l0, self.wsi_crop.shape[:2])

    # ── Stage 1 ──────────────────────────────────────────────────────────────

    def read_wsi_crop(self, padding: Optional[int] = None) -> np.ndarray:
        '''Read the candidate's window +- padding tiles, clipped to its region.'''
        pad = padding if padding is not None else self.padding
        cs, c = self.cs, self.candidate
        grid = cs.grids[c.region_index]
        ts = grid.tile_size

        # The window's top-left, level px from the region's own origin
        local_x, local_y = cs.window_local(c)
        # Window covers the query rounded up to whole tiles
        win_w = int(np.ceil(self.query.width  / ts)) * ts
        win_h = int(np.ceil(self.query.height / ts)) * ts

        x0 = max(0, local_x - pad * ts)
        y0 = max(0, local_y - pad * ts)
        x1 = min(grid.width, local_x + win_w + pad * ts)
        y1 = min(grid.height, local_y + win_h + pad * ts)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f'empty WSI crop for candidate {self.rank} '
                f'(region {c.region_index} {c.lattice} r{c.row} c{c.col}): '
                f'window at local ({local_x}, {local_y}) in a {grid.width}x'
                f'{grid.height} region; {win_w}x{win_h} +{pad} tiles gives '
                f'x[{x0}:{x1}] y[{y0}:{y1}]')

        # Anchored at the region's level-0 origin, the region's own phase, at
        # the set's ds: a native read, no resampling. The integer it starts at
        # is what is booked -- not a level-n position, which would truncate.
        self.crop_origin_l0 = grid.local_to_l0(x0, y0)
        t_read: float = time.perf_counter()          # TEMPORARY (stage 3 timing split)
        crop = self.reader.read(self.crop_origin_l0[0], self.crop_origin_l0[1],
                                ReadSpec(x1 - x0, y1 - y0), cs.ds, level=cs.level)
        _timed(self.timing, 'read', t_read)          # TEMPORARY (stage 3 timing split)
        if crop is None:
            raise ValueError(f'crop at level-0 {self.crop_origin_l0} size '
                             f'{x1 - x0}x{y1 - y0} falls off the slide')
        self.wsi_crop = crop
        return self.wsi_crop

    def crop_to_l0(self, u, v) -> Tuple[float, float]:
        '''Level-0 position of crop pixel (u, v) -- fractional, through
        openslide's own rule: the read origin plus (u, v) level px times ds.'''
        return self.frame().to_l0(u, v)

    # ── Stage 2 ──────────────────────────────────────────────────────────────

    def detect_and_match(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''The matcher's pairs of the query and wsi_crop: (src, dst, cost), kept
        on self. The query's features are reused when already set
        (`localize`); a rotation-bound matcher takes the candidate's.'''
        if self.wsi_crop is None:
            self.read_wsi_crop()
        if self.features is None:
            self.features = QueryFeatureCache(
                self.matcher, MATCHERS[self.cfg.matcher].rotates, self.query.img)
        qf: Any = self.features.get(self.candidate.rotation)
        self.src, self.dst, self.cost = self.matcher.match(qf, self.wsi_crop, self.timing)
        return self.src, self.dst, self.cost

    # ── Stage 3 ──────────────────────────────────────────────────────────────

    def estimate_homography(self) -> SiftRansacResult:
        '''The robust fit of the pairs, refined as the config says -> the
        query's top-left and centre at level-0.'''
        if self.src is None:
            self.detect_and_match()

        cs, c = self.cs, self.candidate
        n_matches = len(self.src)

        # Fallback: the candidate window's own place. The query footprint is
        # the ROTATED query's, so width/height swap at 90/270.
        h_q, w_q = self.query.img.shape[:2]
        w_eff, h_eff = (h_q, w_q) if c.rotation in (90, 270) else (w_q, h_q)
        x0, y0 = (float(v) for v in cs.origin_l0(c))
        cx0, cy0 = x0 + w_eff / 2.0 * cs.ds, y0 + h_eff / 2.0 * cs.ds

        src, dst = self.src, self.dst
        frame: FitFrame = self.frame()
        v: PairVerdict = verify_pairs(self.cfg, frame, src, dst, self.timing)
        if v.success:
            pts = np.array([[[0.0, 0.0]], [[w_q / 2.0, h_q / 2.0]]],
                           dtype=np.float32)
            mapped = cv2.perspectiveTransform(pts, v.H).reshape(-1, 2)
            x0, y0 = frame.to_l0(*mapped[0])
            cx0, cy0 = frame.to_l0(*mapped[1])

        ds = cs.ds
        ox, oy = self.crop_origin_l0
        pairs = np.zeros((n_matches, 6), dtype=np.float64)
        if n_matches:
            pairs[:, 0:2] = src
            pairs[:, 2] = ox + dst[:, 0] * ds
            pairs[:, 3] = oy + dst[:, 1] * ds
            pairs[:, 4] = self.cost
            pairs[:, 5] = v.keep
        crop_h, crop_w = self.wsi_crop.shape[:2]
        self.result = SiftRansacResult(
            x0=float(x0), y0=float(y0), center_x0=float(cx0), center_y0=float(cy0),
            confidence=v.confidence,
            H=v.H, inlier_count=v.inliers, match_count=v.n_matches, success=v.success,
            rank=self.rank, candidate=c, ds=ds, level=cs.level,
            crop_l0=(float(ox), float(oy), crop_w * ds, crop_h * ds),
            pairs=pairs, refined=v.refined)
        return self.result
