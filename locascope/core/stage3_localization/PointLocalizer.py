import time                                  # TEMPORARY (stage 3 timing split)
from concurrent.futures import ThreadPoolExecutor
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, TypeVar, Union

import cv2
import numpy as np
import torch


from locascope.core.config.ConfigIdentity import IdentifiedConfig, parts_of          # noqa: E402
from locascope.core.tiles.PatchingLib import QueryPatchContainer                     # noqa: E402
from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet  # noqa: E402
from locascope.core.stage3_localization.PointFit import (CONFIDENCE, ESTIMATORS, REFINERS, WARPS,  # noqa: E402
                                                         ConfidenceType, FitFrame, RefineOutcome,
                                                         WarpType, is_invertible)
from locascope.core.stage3_localization.PointMatching import (PointMatcher, QueryFeatureCache,  # noqa: E402
                                                              _timed, check_installed)
from locascope.core.stage3_localization.StageInterface import (LocalizationResult,  # noqa: E402
                                                LocalizationResultSet)

R = TypeVar('R')

#: the factors `PointLocalizerConfig.coarsen` takes: tile_size (256) is a multiple of each, so a crop's pixel size stays whole
COARSENS: Tuple[int, ...] = (1, 2, 4, 8)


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


def verify_pairs(cfg: 'PointLocalizerConfig', frame: FitFrame, src: np.ndarray, dst: np.ndarray,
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


# ── the timing of one candidate's check ───────────────────────────────────────

@dataclass(frozen=True)
class CheckRecord:
    '''What one candidate's check cost, for the output table (observed, never
    identity): `check_s` its wall time alone, `read_px` the pixels of the crop
    as read (at the read level), `match_px_q` / `match_px_c` the pixels the
    matcher saw of the photo and of the crop, `coarsen` the factor, and the
    steps' seconds -- read the crop, the crop's features, the match, the robust
    fit, the refinement, the confidence -- 0 where a step did not run. The
    steps overlap `check_s` only partly: the rest is waiting and glue. With
    `workers` above 1 the checks of a photo overlap in time, so their `check_s`
    add up to more than the photo's `t_s`.'''
    check_s: float
    read_px: int
    match_px_q: int
    match_px_c: int
    coarsen: int
    read_s: float
    feat_s: float
    match_s: float
    fit_s: float
    refine_s: float
    conf_s: float

    def row(self) -> Dict[str, Union[int, float]]:
        '''The columns the output table gets at its end.'''
        return dict(check_s=round(self.check_s, 4), read_px=self.read_px,
                    match_px_q=self.match_px_q, match_px_c=self.match_px_c, coarsen=self.coarsen,
                    read_s=round(self.read_s, 4), feat_s=round(self.feat_s, 4),
                    match_s=round(self.match_s, 4), fit_s=round(self.fit_s, 4),
                    refine_s=round(self.refine_s, 4), conf_s=round(self.conf_s, 4))


class CheckTimer:
    '''The one owner of a candidate's check timing: started with the candidate
    (`PointLocalizer._reset`), stopped where its result is made. The steps'
    seconds come from the localizer's `timing` dict (read, crop_sift, match,
    ransac, refine, confidence), which the matchers write their own steps into;
    a matcher that shows the matching a different size than the photo and the
    crop it was given (LoFTR scales both) says so with `px_q` and `px_c`.'''

    def __init__(self) -> None:
        self.t0: float = time.perf_counter()

    def stop(self, steps: Dict[str, float], device: Optional[torch.device], coarsen: int,
             photo: np.ndarray, crop: np.ndarray) -> CheckRecord:
        '''The record, the clock read after the GPU work of this check is done.'''
        if device is not None and device.type == 'cuda':
            torch.cuda.synchronize(device)
        check_s: float = time.perf_counter() - self.t0
        return CheckRecord(
            check_s=check_s, read_px=int(crop.shape[0]) * int(crop.shape[1]),
            match_px_q=int(steps.get('px_q', int(photo.shape[0]) * int(photo.shape[1]))),
            match_px_c=int(steps.get('px_c', int(crop.shape[0]) * int(crop.shape[1]))),
            coarsen=coarsen, read_s=steps.get('read', 0.0), feat_s=steps.get('crop_sift', 0.0),
            match_s=steps.get('match', 0.0), fit_s=steps.get('ransac', 0.0),
            refine_s=steps.get('refine', 0.0), conf_s=steps.get('confidence', 0.0))


# ── the order candidates are verified in ──────────────────────────────────────

@dataclass(frozen=True)
class Wave:
    '''One wave of a schedule: how many ranks it hands out (None = all that
    are left) and how many of them run at once (None = `workers`).'''
    ranks: Optional[int]
    width: Optional[int]


@dataclass(frozen=True)
class Schedule:
    '''How the ranks are handed out, in waves: a wave starts when every rank of
    the waves before it is done. The last wave takes all that are left.'''
    waves: Tuple[Wave, ...]

    def __post_init__(self) -> None:
        if not self.waves or self.waves[-1].ranks is not None:
            raise ValueError('a schedule has at least one wave and its last takes all the ranks that are left')
        for wave in self.waves:
            if (wave.ranks is not None and wave.ranks < 1) or (wave.width is not None and wave.width < 1):
                raise ValueError(f'a wave hands out and runs at least one rank, got {wave}')


#: `flat`: every rank, `workers` at once. `ramp`: rank 0 alone, ranks 1..3 three
#: at once, then all: stage 2 ranks the candidates, so the first is the one
#: most likely to be r* and the rest need not start before it is known. The 1
#: and 3 were fixed beforehand, not picked on real photos.
SCHEDULES: Dict[str, Schedule] = {
    'flat': Schedule((Wave(None, None),)),
    'ramp': Schedule((Wave(1, 1), Wave(3, 3), Wave(None, None))),
}


def wave_bounds(schedule: Schedule, n: int, workers: int) -> List[Tuple[int, int]]:
    '''The schedule for `n` ranks and `workers` threads as (end rank exclusive,
    width) per wave; the last end is `n`.'''
    out: List[Tuple[int, int]] = []
    end: int = 0
    for wave in schedule.waves:
        end = n if wave.ranks is None else min(n, end + wave.ranks)
        width: int = workers if wave.width is None else min(wave.width, workers)
        out.append((end, max(1, width)))
    return out


def _never() -> bool:
    return False


def verify_in_rank_order(n: int, workers: int,
                         verify: Callable[[int, Callable[[], bool]], R],
                         stops: Optional[Callable[[R], bool]],
                         schedule: Schedule = SCHEDULES['flat']) -> List[R]:
    '''Ranks 0..n-1 handed out in order to `workers` threads, in the waves of
    `schedule`. r* is the smallest rank whose result `stops` says yes to. Once
    r* is known no rank above it is handed out. Returns the results of ranks
    0..r* by rank (0..n-1 where there is no r* or `stops` is None), as soon as
    they are all in: the ranks above r* still running are not waited for. What
    comes back depends on the ranks alone, not on `workers`, on the schedule or
    on which finished first.

    `verify(k, dropped)`: `dropped()` is True once rank k is known to be above
    r*, its result is thrown away, and `verify` may return at once with any
    value (None). It never turns back to False, so such a value is never in
    what is returned. A rank that raises is an error of the call only if it is
    at or below r*.'''
    cond: threading.Condition = threading.Condition()
    nxt: int = 0
    r_star: Optional[int] = None
    in_flight: int = 0
    wave: int = 0
    done: Dict[int, R] = {}
    errors: Dict[int, BaseException] = {}
    bounds: List[Tuple[int, int]] = wave_bounds(schedule, n, workers)

    def last() -> int:
        return n - 1 if r_star is None else r_star

    def finished(k: int) -> bool:
        return k in done or k in errors

    def complete() -> bool:
        return all(finished(k) for k in range(last() + 1))

    def can_take() -> bool:                     # inside `cond`
        nonlocal wave
        while wave < len(bounds) - 1 and all(finished(k) for k in range(bounds[wave][0])):
            wave += 1
        end, width = bounds[wave]
        return nxt < end and in_flight < width

    def work() -> None:
        nonlocal nxt, r_star, in_flight
        while True:
            with cond:
                while True:
                    if nxt >= n or (r_star is not None and nxt > r_star):
                        return
                    if can_take():
                        break
                    cond.wait()
                k: int = nxt
                nxt += 1
                in_flight += 1
            r: Optional[R] = None
            err: Optional[BaseException] = None
            try:
                r = verify(k, lambda k=k: r_star is not None and k > r_star)    # outside the lock
            except BaseException as e:
                err = e
            with cond:
                in_flight -= 1
                if err is not None:
                    errors[k] = err
                else:
                    done[k] = r
                    if stops is not None and (r_star is None or k < r_star) and stops(r):
                        r_star = k
                cond.notify_all()

    w: int = min(workers, n)
    if w <= 1:
        work()
    else:
        pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=w)
        for _ in range(w):
            pool.submit(work)
        with cond:
            cond.wait_for(complete)
        pool.shutdown(wait=False)               # the dropped ranks give up at their next step boundary
    bad: List[int] = [k for k in sorted(errors) if k <= last()]
    if bad:
        raise errors[bad[0]]
    return [done[k] for k in range(last() + 1)]


# ── config ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PointLocalizerConfig(IdentifiedConfig):
    '''What stage 3 is: how many inliers make a fit, how far past the window
    the crop reaches, RANSAC's reprojection threshold, and how many of stage
    2's candidates are verified. `workers` is how many are verified at once --
    it changes no result.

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

    `estimator` x `warp` is how the pairs are fitted (`ESTIMATORS`, `WARPS`: ransac
    or magsac; homography, affine or similarity -- not magsac with similarity,
    OpenCV has none); `refine` is what is done to an accepted fit (`REFINERS`:
    'none', or 'ecc', OpenCV's ECC from the fit, kept where the grey ncc
    rises). The defaults are the original stage 3.

    The method -- what finds the pairs (sift, loftr, aliked-lightglue) -- is
    the subclass, not a field (`METHODS`); a field one method alone has
    (sift's `ratio`) is on its subclass. Every method's config shares this
    zero point, so two methods with the same fields have the same identity_id;
    their `Stage.id` (`<method>-<recipe>-<hex>`) and their records' `versions`
    tell them apart.

    `coarsen` is the resolution the fit is made at: the candidate set's ds times
    `coarsen` (the photo is not shrunk; `PointLocalizer.fit_scale`). `schedule`
    is how the ranks are handed out (`SCHEDULES`); like `workers` it changes no
    result.'''
    min_inliers: int = 10
    padding:     int = 2
    ransac_px:   float = 5.0
    topk:        int = 10
    stop:            bool = False
    confidence_type: str = 'ratio'
    min_confidence:  float = 0.0
    estimator:   str = 'ransac'
    warp:        str = 'homography'
    refine:      str = 'none'
    coarsen:     int = 1
    workers:     int = 8
    schedule:    str = 'flat'    # flat beat ramp on found and on unfound photos (848901: 2.44 vs 2.57 s, 10.84 vs 12.85 s)

    BASELINE = {'min_inliers': 10, 'padding': 2,
                'ransac_px': 5.0, 'topk': 10,
                'stop': False, 'confidence_type': 'ratio', 'min_confidence': 0.0,
                'estimator': 'ransac', 'warp': 'homography', 'refine': 'none', 'coarsen': 1}
    NOT_IDENTITY = ('workers', 'schedule')
    #: The crop, the fit and the confidence (ConfigIdentity rule 3); a method's own matcher is versioned by its subclass.
    VERSION = 0
    #: The largest `coarsen` the method's matcher is run at (a subclass sets its own): the photo is not shrunk, so the scale gap
    #: between photo and crop grows with it. Not a field, so not identity.
    MAX_COARSEN: ClassVar[int] = 4

    def __post_init__(self) -> None:
        if self.confidence_type not in CONFIDENCE:
            raise ValueError(f'no confidence type {self.confidence_type!r}; '
                             f'they are {", ".join(CONFIDENCE)}')
        if self.estimator not in ESTIMATORS:
            raise ValueError(f'no estimator {self.estimator!r}; they are {", ".join(ESTIMATORS)}')
        if self.warp not in WARPS:
            raise ValueError(f'no warp {self.warp!r}; they are {", ".join(WARPS)}')
        if self.refine not in REFINERS:
            raise ValueError(f'no refine {self.refine!r}; they are {", ".join(REFINERS)}')
        if self.coarsen not in COARSENS:
            raise ValueError(f'coarsen {self.coarsen!r} is not one of {", ".join(map(str, COARSENS))}')
        if self.coarsen > type(self).MAX_COARSEN:
            raise ValueError(f'{type(self).__name__}: coarsen {self.coarsen} is above this matcher\'s limit x{type(self).MAX_COARSEN} '
                             f'(the photo is not shrunk, so the scale gap grows with it)')
        if self.schedule not in SCHEDULES:
            raise ValueError(f'no schedule {self.schedule!r}; they are {", ".join(SCHEDULES)}')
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


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PointLocalizationResult(LocalizationResult):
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
    match as rows (qx, qy, x0, y0, distance, inlier): the query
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
    check: Optional[CheckRecord] = field(default=None, repr=False, compare=False)

    @property
    def localized(self) -> bool:
        return self.success

    def check_row(self) -> Dict[str, Union[int, float]]:
        '''What this candidate's check cost (`CheckRecord.row`): the columns the
        output table appends after `row()`'s.'''
        return {} if self.check is None else self.check.row()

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

class PointLocalizer:
    '''
    Stage 3, the point family: the method's matcher (its `MATCHER`) finds the
    pairs, a robust fit (RANSAC by default), optionally refined, inside the
    candidate windows of stage 2 (the config names the estimator, the warp
    and the refinement).

        loc = LocalizerSift(SIFT_RECIPES['default']).build(wsi)
        results = loc.localize(query, candidate_set, topk)   # one per verified rank
        result = loc.localize_one(query, candidate_set, rank=0)

    This is stage 3's `Localizer` (StageInterface.py): `localize` returns a
    LocalizationResultSet of PointLocalizationResult, each a LocalizationResult.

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

    `localize` verifies the first `topk` candidates: the query's features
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

    #: the method's config class (a PointLocalizerConfig subclass) and its PointMatcher class
    CONFIG: ClassVar[type]
    MATCHER: ClassVar[type]

    def __init__(self, cfg: PointLocalizerConfig,
                 device: Optional[Union[str, torch.device]] = None,
                 matcher: Optional[PointMatcher] = None):
        '''`device` is how the matching runs, not what the stage is (the same
        split as `workers`): a CUDA device matches on the GPU, anything else --
        None, a CPU -- with OpenCV, as before. The matches are the same.
        `matcher` is the built `MATCHER` to share (the candidates' own
        localizers take their parent's: a learned model is loaded once); None
        builds it (`check_installed`: pins and weights checked).'''
        if not isinstance(cfg, self.CONFIG):
            raise TypeError(f'{type(self).__name__} takes a {self.CONFIG.__name__} (a recipe of its method or a '
                            f'replace of one), got {type(cfg).__name__}')
        self.cfg = cfg
        self.device: Optional[torch.device] = (
            None if device is None else torch.device(device))
        if matcher is None:
            check_installed(self.MATCHER)
            matcher = self.MATCHER.from_config(cfg, self.device)
        self.matcher: PointMatcher = matcher
        self.reader: Optional[SlideReader] = None
        self.last_timing: Dict[str, float] = {}      # TEMPORARY (stage 3 timing split)
        self._reset(None, None, 0)

    @property
    def min_inliers(self) -> int:
        return self.cfg.min_inliers

    @property
    def padding(self) -> int:
        return self.cfg.padding

    def build(self, wsi) -> 'PointLocalizer':
        '''Bind a slide. The localizer reads its own crops: a SlideReader of
        its own, not one borrowed from stage 2.'''
        self.reader = wsi if isinstance(wsi, SlideReader) else SlideReader(wsi)
        return self

    def _reset(self, query, cs, rank) -> None:
        self.query = query
        self.cs = cs
        self.rank = rank
        self.timing: Dict[str, float] = {}           # TEMPORARY (stage 3 timing split)
        self.timer: CheckTimer = CheckTimer()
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
        self.result: Optional[PointLocalizationResult] = None
        #: whether this candidate's result is already known to be thrown away (`verify_in_rank_order`)
        self.dropped: Callable[[], bool] = _never

    def localize_one(self, query: Union[np.ndarray, QueryPatchContainer],
                     cs: CandidateSet, rank: int = 0) -> PointLocalizationResult:
        '''Candidate `rank` of `cs` alone, for a caller that steps through the
        stage (the figures, test_locascope_stages).'''
        self.prepare(query, cs, rank)
        result: Optional[PointLocalizationResult] = self.estimate_homography()
        assert result is not None                    # only a `dropped` that says yes gives None; here it is `_never`
        return result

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
        feats: QueryFeatureCache = QueryFeatureCache(self.matcher, cut.img)
        if not feats.rotates:
            feats.get(0)             # a matcher that does not turn the photo: its features once, up front
        kids: List['PointLocalizer'] = []            # TEMPORARY (stage 3 timing split)

        def one(rank: int, dropped: Callable[[], bool]) -> Optional[PointLocalizationResult]:
            loc: PointLocalizer = type(self)(self.cfg, self.device, self.matcher).build(self.reader)
            loc._reset(cut, cs, rank)
            loc.features = feats
            loc.dropped = dropped
            kids.append(loc)                         # TEMPORARY (stage 3 timing split)
            return loc.estimate_homography()

        if min(self.cfg.workers, n) > 1 and cv2.getNumThreads() != 1:
            cv2.setNumThreads(1)    # process-wide; see the class docstring (THREADS)
        stops: Optional[Callable[[PointLocalizationResult], bool]] = (
            (lambda r: self.cfg.stops_at(r.success, r.confidence))
            if self.cfg.stop else None)         # nan >= x is False: nan is never r*
        results: List[PointLocalizationResult] = verify_in_rank_order(
            n, self.cfg.workers, one, stops, SCHEDULES[self.cfg.schedule])
        # TEMPORARY (stage 3 timing split): the candidates' steps added up (the
        # ranks above r* still running are not in it; the copies are taken
        # because they go on writing)
        total: Dict[str, float] = {
            'wall': time.perf_counter() - t_wall, 'query_sift': feats.seconds,
            'candidates': float(len(kids)), 'query_kps': float(feats.n_keypoints())}
        for kid in list(kids):
            for key, seconds in list(kid.timing.items()):
                total[key] = total.get(key, 0.0) + seconds
        self.last_timing = total
        return LocalizationResultSet(results=tuple(results))

    def prepare(self, query, cs: CandidateSet, rank: int = 0) -> 'PointLocalizer':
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
        ds_fit, level_fit = self.fit_scale()
        return FitFrame(self.reader, self.query.img, ds_fit, level_fit,
                        self.crop_origin_l0, self.wsi_crop.shape[:2])

    def fit_scale(self) -> Tuple[float, int]:
        '''The frame (ds, level) the fit lives in, the one owner of it: the
        candidate set's ds times `cfg.coarsen`, and the pyramid level that reads
        it. With coarsen 1 it is the set's own (ds, level).'''
        if self.cfg.coarsen == 1:
            return float(self.cs.ds), int(self.cs.level)
        ds: float = float(self.cs.ds) * self.cfg.coarsen
        return ds, int(self.reader.level_of(ds))

    # ── Stage 1 ──────────────────────────────────────────────────────────────

    def read_wsi_crop(self, padding: Optional[int] = None) -> np.ndarray:
        '''Read the candidate's window +- padding tiles, clipped to its region.'''
        pad = padding if padding is not None else self.padding
        cs, c = self.cs, self.candidate
        grid = cs.grids[c.region_index]
        ts = grid.tile_size

        # The window's top-left, level px from the region's own origin
        local_x, local_y = cs.window_local(c)
        # What the candidate covers: an ordinary window is the query rounded up to whole tiles, a box its own size
        rows, cols = c.read_tiles(self.query.width, self.query.height, ts)
        win_w: int = cols * ts
        win_h: int = rows * ts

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
        # The same level-0 rectangle at the fit's ds: its pixel size is the
        # set's divided by `coarsen` (whole: the sides are multiples of the tile).
        ds_fit, level_fit = self.fit_scale()
        c_fit: int = self.cfg.coarsen
        t_read: float = time.perf_counter()          # TEMPORARY (stage 3 timing split)
        crop = self.reader.read(self.crop_origin_l0[0], self.crop_origin_l0[1],
                                ReadSpec((x1 - x0) // c_fit, (y1 - y0) // c_fit), ds_fit, level=level_fit)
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
            self.features = QueryFeatureCache(self.matcher, self.query.img)
        qf: Any = self.features.get(self.candidate.rotation)
        self.src, self.dst, self.cost = self.matcher.match(qf, self.wsi_crop, self.timing)
        return self.src, self.dst, self.cost

    # ── Stage 3 ──────────────────────────────────────────────────────────────

    def estimate_homography(self) -> Optional[PointLocalizationResult]:
        '''The robust fit of the pairs, refined as the config says -> the
        query's top-left and centre at level-0. None where `dropped` says the
        result is thrown away: asked before each costly step (the read, the
        matching, the fit), the candidate stops at the first yes.'''
        if self.dropped():
            return None
        if self.src is None:
            if self.wsi_crop is None:
                self.read_wsi_crop()
            if self.dropped():
                return None
            self.detect_and_match()
        if self.dropped():
            return None

        cs, c = self.cs, self.candidate
        n_matches = len(self.src)

        # Fallback: the candidate's own place. For a window the query footprint
        # is the ROTATED query's (width/height swap at 90/270); a box is its span.
        h_q, w_q = self.query.img.shape[:2]
        w_eff, h_eff = c.fallback_px(w_q, h_q, cs.grids[c.region_index].tile_size)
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

        ds = frame.ds                    # the fit's frame (`fit_scale`); the fallback above is the set's window
        ox, oy = self.crop_origin_l0
        pairs = np.zeros((n_matches, 6), dtype=np.float64)
        if n_matches:
            pairs[:, 0:2] = src
            pairs[:, 2] = ox + dst[:, 0] * ds
            pairs[:, 3] = oy + dst[:, 1] * ds
            pairs[:, 4] = self.cost
            pairs[:, 5] = v.keep
        crop_h, crop_w = self.wsi_crop.shape[:2]
        check: CheckRecord = self.timer.stop(self.timing, self.device, self.cfg.coarsen,
                                             self.query.img, self.wsi_crop)
        self.result = PointLocalizationResult(
            x0=float(x0), y0=float(y0), center_x0=float(cx0), center_y0=float(cy0),
            confidence=v.confidence,
            H=v.H, inlier_count=v.inliers, match_count=v.n_matches, success=v.success,
            rank=self.rank, candidate=c, ds=ds, level=frame.level,
            crop_l0=(float(ox), float(oy), crop_w * ds, crop_h * ds),
            pairs=pairs, refined=v.refined, check=check)
        return self.result
