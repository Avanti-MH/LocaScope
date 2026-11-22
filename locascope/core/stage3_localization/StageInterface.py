'''Stage 3 (localization)'s shared interface: what every localizer hands back
and the shape of the call that produces it. The stage-2 counterpart is
`stage2_retrieval/StageInterface.py`, whose `Candidate` / `CandidateSet` this
mirrors: a `LocalizationResult` is one verified candidate, a
`LocalizationResultSet` the verified candidates of a query.

    stage 2   ret.retrieve(query, EstMppResult)          -> CandidateSet
    stage 3   loc.localize(query, CandidateSet, topk)    -> LocalizationResultSet

A method's own result subclasses `LocalizationResult` and adds what is its
own (`PointLocalizationResult`: the homography, the inlier counts, the matches). The
pipeline, the bench and locate_photo see only the fields here; a method's extras
are asked for with `getattr` and done without when absent (`pair_rows()`).

CONTRACT. `confidence` is the method's own measure, reported as it is; where
the method has no value to report it is 0.0 or nan, whichever the method
uses. Whether a candidate was localized is `localized` (a property), not a
reading of the confidence's value, and a caller that wants to know asks it.
The candidate that did not localize has `x0`, `y0`, `center_x0`, `center_y0`
at the candidate window's own position. The answer is `LocalizationResultSet
.best`: the largest confidence, nan last; where nothing was localized, the
retrieval's. Positions are level-0 and fractional (see
stage2_retrieval/StageInterface.py).
'''
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterator, Optional, Protocol, Tuple, Union

import numpy as np

from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet

if TYPE_CHECKING:       # annotations only
    from locascope.core.slides.SafeSlide import SafeSlide


def answer_key(confidence: float, localized: bool, rank: int) -> Tuple[bool, float, int]:
    '''The order `LocalizationResultSet.best` takes its maximum in (one rule, also
    for a caller that simulates the answer): a number before a nan, the larger
    confidence, the better rank; among nan confidences a localized one first.'''
    nan: bool = math.isnan(confidence)
    return (not nan, (1.0 if localized else 0.0) if nan else confidence, -rank)


@dataclass(frozen=True)
class LocalizationResult:
    '''One verified candidate: where the query is, and how sure the method is.

    `x0, y0` is where the query's own (0, 0) landed and `center_x0, center_y0`
    its centre; the centre is the rotation-invariant anchor, so prefer it when
    the orientation is unknown. `rank` is the candidate's place in the
    CandidateSet (0 is the best); `ds` and `level` are the frame the candidate
    was found in. `confidence` is the method's own measure, as it is.'''
    x0: float
    y0: float
    center_x0: float
    center_y0: float
    confidence: float
    rank: int
    candidate: Candidate
    ds: float
    level: int

    @property
    def localized(self) -> bool:
        '''Whether the method localized the query at this candidate. The
        default: `confidence > 0` (nan and 0.0 are both False). A method whose
        confidence does not say it overrides this.'''
        return self.confidence > 0.0

    def row(self) -> Dict[str, Optional[Union[int, float, bool, str]]]:
        '''This result as one table row, rank first and 1-based. A method that
        has more to say overrides this and keeps these columns.'''
        c: Candidate = self.candidate
        return dict(rank=self.rank + 1, region=c.region_index, lattice=c.lattice,
                    row=c.row, col=c.col, rotation=c.rotation,
                    confidence=self.confidence, x0=self.x0, y0=self.y0,
                    center_x0=self.center_x0, center_y0=self.center_y0)


@dataclass(frozen=True)
class LocalizationResultSet:
    '''The verified candidates, by candidate rank (position is the rank).'''
    results: Tuple[LocalizationResult, ...]

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, rank: int) -> LocalizationResult:
        return self.results[rank]

    def __iter__(self) -> Iterator[LocalizationResult]:
        return iter(self.results)

    @property
    def best(self) -> LocalizationResult:
        '''The answer: the largest confidence, the better-ranked candidate on a
        tie. A nan confidence comes after every number; among the nan ones a
        localized candidate comes first, so where anything was localized the
        answer is a localized candidate. Where nothing was, that is the first
        candidate's own position (the CONTRACT above). With no nan the order is
        `(confidence, -rank)`.'''
        return max(self.results, key=lambda r: answer_key(r.confidence, r.localized, r.rank))


class Localizer(Protocol):
    '''Stage 3 (spec.md in stage2_retrieval): the candidates -> a position.
    Every stage 3 method (PointLocalizer's subclasses, or one that is not a point method) honours this and nothing
    else is assumed of it. `query` is the query image; a method that wants it
    cut does the cutting itself.'''

    def build(self, wsi: Union[str, SafeSlide]) -> 'Localizer': ...

    def localize(self, query: np.ndarray, cs: CandidateSet,
                 topk: int) -> LocalizationResultSet: ...
