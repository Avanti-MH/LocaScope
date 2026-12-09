"""Stage 3 method `cascade-list` (`--stage3 cascade-list:<recipe>`): two candidate lists, two passes.

Stage 2 hands over ONE raw list of windows (`...SlidingWindow::fm_cls+mean@300`, no Merge behind it). `cascade-list` makes two lists of it, each
with a Merge recipe (`RetrieverMergeBoxes.merged_candidates`, the one owner of the merge), and checks them one after the other:

  pass 1  list A (e.g. `nms`)  -> the inner localizer a (e.g. `x4:sift:magsac-ncc-stop`); it ends at its first find
  pass 2  list B (e.g. `seed`) -> the inner localizer b (e.g. `x2:sift:magsac-ncc-stop`); only for a photo pass 1 did not find

The result is one `LocalizationResultSet`: pass 1's checks first, pass 2's after, `rank` their place in that order (position is the rank).
This module owns the order of the two passes and nothing else: the lists are `merged_candidates`', every check an inner localizer's, and
"found" is the inner config's `stops_at`.

THE MERGE'S TIME. Each pass's list is made inside `localize`, so the photo's stage 3 time (`t_s`, which `run_stage3` takes round
`localize`) contains both merges. Each row also says what its pass's merge cost (`merge_s`, from `timed_merge`, the helper stage 2's
`Merge` phase times its merge with too) and what the whole pass cost (`pass_s`, merge included).

`topk` is how many windows of stage 2's list are read: the larger `merge.topk_in` of the passes (RealTest: `STAGE3_TOPK=300`). How many
boxes a pass checks is its inner localizer's own `topk`.
"""

import dataclasses
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

import torch

from locascope.core.config.ConfigIdentity import IdentifiedConfig, register
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.stage2_retrieval.RetrieverMergeBoxes import MERGE_RECIPES, RetrieverMergeBoxesConfig, timed_merge
from locascope.core.stage2_retrieval.StageInterface import CandidateSet
from locascope.core.stage3_localization.PointLocalizer import PointLocalizerConfig
from locascope.core.stage3_localization.StageInterface import LocalizationResult, LocalizationResultSet


# ── config ────────────────────────────────────────────────────────────────────

@register('cascade_pass')
@dataclass(frozen=True)
class CascadePass(IdentifiedConfig):
    """One pass: the Merge recipe that makes its list of the raw windows, and the localizer that checks it. The localizer's own `topk` is
    how many boxes of the list the pass checks; its `coarsen` the resolution; its `stop` has to be on (a pass ends at its first find)."""
    merge:     RetrieverMergeBoxesConfig
    localizer: PointLocalizerConfig

    BASELINE = {'merge': 'RetrieverMergeBoxesConfig', 'localizer': 'PointLocalizerConfig'}
    VERSION = 0

    def __post_init__(self) -> None:
        if not self.localizer.confirmer.stop:
            raise ValueError('a cascade-list pass needs a localizer that stops at its first find (stop=True)')


@register('localizer_cascade_list')
@dataclass(frozen=True)
class LocalizerCascadeListConfig(IdentifiedConfig):
    """`first` then, for a photo it did not find, `second`. `topk` is how many windows of stage 2's list are read (what the caller hands
    `localize`): it has to be the larger `merge.topk_in` of the two passes, so no pass asks for windows the caller did not bring."""
    first:  CascadePass
    second: CascadePass
    topk:   int = 300

    BASELINE = {'first': 'CascadePass', 'second': 'CascadePass', 'topk': 300}
    VERSION = 0

    def __post_init__(self) -> None:
        need: int = max(self.first.merge.topk_in, self.second.merge.topk_in)
        if self.topk != need:
            raise ValueError(f'cascade-list reads topk={need} windows of stage 2 (its passes\' merge.topk_in); got topk={self.topk} '
                             f'(RealTest: STAGE3_TOPK={need})')


def _pass(merge: str, stage3: str) -> CascadePass:
    """A pass named by a Merge recipe and a stage 3 text (`x4:sift:magsac-ncc-stop`): both are looked up in their own tables, so a pass
    IS that arm's Merge and that arm's stage 3 -- nothing is spelled twice."""
    from locascope.core import stage3_localization                                       # noqa: PLC0415
    return CascadePass(merge=MERGE_RECIPES[merge], localizer=stage3_localization.recipe(stage3)[2])


#: `--stage3 cascade-list:<name>`; named `<list A>-x<a>-<list B>-x<b>-<inner method>-<inner recipe>`
CASCADE_LIST_RECIPES: Dict[str, LocalizerCascadeListConfig] = {
    'nms-x4-seed-x2-sift-magsac-ncc-stop':  LocalizerCascadeListConfig(first=_pass('nms',  'x4:sift:magsac-ncc-stop'),
                                                                      second=_pass('seed', 'x2:sift:magsac-ncc-stop'), topk=300),
    'nms-x4-g1c4-x2-sift-magsac-ncc-stop':  LocalizerCascadeListConfig(first=_pass('nms',  'x4:sift:magsac-ncc-stop'),
                                                                      second=_pass('g1c4', 'x2:sift:magsac-ncc-stop'), topk=300),
    'seed-x4-seed-x2-sift-magsac-ncc-stop': LocalizerCascadeListConfig(first=_pass('seed', 'x4:sift:magsac-ncc-stop'),
                                                                      second=_pass('seed', 'x2:sift:magsac-ncc-stop'), topk=300),
}


# ── result ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CascadeListResult(LocalizationResult):
    """One check of a cascade-list run: the inner localizer's result, placed in the run's order. `rank` is its place among all checks of the
    run (pass 1's first); `inner.rank` its place in its own list. `list_pass` is 1 or 2, `list_name` the Merge recipe of its list,
    `merge_s` the wall seconds its pass spent making its list, `pass_s` the wall seconds of its pass (the merge included)."""
    inner:     LocalizationResult
    list_pass: int
    list_name: str
    merge_s:   float
    pass_s:    float

    @property
    def localized(self) -> bool:
        return self.inner.localized

    def row(self) -> Dict[str, Any]:
        # the inner row with the run's rank; the box's columns (span_rows, span_cols, members, first_rank ...) are the candidate's own
        out: Dict[str, Any] = dict(self.inner.row(), rank=self.rank + 1, list_pass=self.list_pass, list_name=self.list_name,
                                   pass_rank=self.inner.rank + 1, merge_s=round(self.merge_s, 3), pass_s=round(self.pass_s, 3))
        out.update(self.inner.candidate.extra())
        return out

    def check_row(self) -> Dict[str, Union[int, float]]:
        return getattr(self.inner, 'check_row', dict)()

    def pair_rows(self) -> List[dict]:
        rows: List[dict] = getattr(self.inner, 'pair_rows', list)()
        return [dict(r, rank=self.rank + 1) for r in rows]


# ── the localizer ─────────────────────────────────────────────────────────────

class LocalizerCascadeList:
    """Stage 3 method `cascade-list` (`--stage3 cascade-list:<recipe>`): see the module docstring. A `Localizer` (StageInterface.py); it owns the
    order of the two passes and nothing else -- the lists are `merged_candidates`', every check an inner localizer's."""
    CONFIG: ClassVar[type] = LocalizerCascadeListConfig

    def __init__(self, cfg: LocalizerCascadeListConfig, device: Optional[Union[str, torch.device]] = None,
                 crop_cache_bytes: int = 0, threads: int = 0) -> None:
        if not isinstance(cfg, self.CONFIG):
            raise TypeError(f'{type(self).__name__} takes a {self.CONFIG.__name__} (a recipe of its method or a '
                            f'replace of one), got {type(cfg).__name__}')
        from locascope.core import stage3_localization                                   # noqa: PLC0415
        self.cfg: LocalizerCascadeListConfig = cfg
        self.crop_cache_bytes: int = int(crop_cache_bytes)
        self.passes: Tuple[Tuple[CascadePass, Any], ...] = tuple(
            (p, stage3_localization.localizer_class(p.localizer)(p.localizer, device, threads=threads)) for p in (cfg.first, cfg.second))
        self.last_timing: Dict[str, float] = {}      # TEMPORARY (stage 3 timing split): the passes' last_timing key by key, plus merge_s

    def build(self, wsi: Any) -> 'LocalizerCascadeList':
        # one reader for both passes: they share one cache and one budget
        reader: SlideReader = wsi if isinstance(wsi, SlideReader) else SlideReader(wsi, cache_bytes=self.crop_cache_bytes)
        for _, loc in self.passes:
            loc.build(reader)
        return self

    def localize(self, query: Any, cs: CandidateSet, topk: int) -> LocalizationResultSet:
        raw: CandidateSet = dataclasses.replace(cs, candidates=cs.candidates[:int(topk)])
        out: List[CascadeListResult] = []
        timing: Dict[str, float] = {'merge_s': 0.0}
        i: int
        p: CascadePass
        for i, (p, loc) in enumerate(self.passes):
            t0: float = time.perf_counter()
            boxes: CandidateSet
            merge_s: float
            boxes, merge_s = timed_merge(raw, query, p.merge)
            rs: LocalizationResultSet = loc.localize(query, boxes, int(p.localizer.topk))
            pass_s: float = time.perf_counter() - t0
            name: str = p.merge.arm_op                                                   # 'nms' / 'seed' / 'g1c4'
            r: LocalizationResult
            for r in rs:
                out.append(CascadeListResult(x0=r.x0, y0=r.y0, center_x0=r.center_x0, center_y0=r.center_y0, confidence=r.confidence,
                                         rank=len(out), candidate=r.candidate, ds=r.ds, level=r.level,
                                         inner=r, list_pass=i + 1, list_name=name, merge_s=merge_s, pass_s=pass_s))
            timing['merge_s'] += merge_s
            key: str
            seconds: float
            for key, seconds in dict(getattr(loc, 'last_timing', None) or {}).items():
                timing[key] = timing.get(key, 0.0) + seconds
            if any(p.localizer.stops_at(r.localized, r.confidence) for r in rs):
                break                                                                    # found: the next pass does not run
        self.last_timing = timing
        return LocalizationResultSet(results=tuple(out))


__all__ = ['LocalizerCascadeList', 'LocalizerCascadeListConfig', 'CASCADE_LIST_RECIPES', 'CascadePass', 'CascadeListResult']
