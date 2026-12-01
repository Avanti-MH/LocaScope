#!/usr/bin/env python3
"""Tests for `ColumnRanker` (`stage2_retrieval/RerankerScorers.py`), what every method that reorders a candidate list
does around its scoring. No method uses it now (the reranker methods were deleted), so a fake one that reads no
features stands in: it writes the columns, `ColumnRanker` does the rest.

    python tests/TestRetriever/test_rerank.py

No slide, no model, no GPU.

WHAT THIS DEFENDS
-----------------
    reranker   the list is ordered by the config's column, every candidate a reranked one remembering the
               first phase's score and rank (through a chain too); `topk_in` is what it reads, the
               consumer's `topk` a prefix of what it hands back; the columns go downstream (`columns`)
    kinds      the columns choose the kind of candidate: a shift makes it a `ShiftedCandidate`, inliers a
               `TokenMatchCandidate`; with no features a window's shape is cut from the query
    merge      (`RetrieverMergeBoxes`) `merge_boxes`: `seed` does not chain and `g1c4` does, a row of 20 is cut
               into boxes (by the seed, by the cap), `nms` keeps the seeds' windows, a gap of one tile merges and
               one pixel more does not, a window next to two seeds goes to the better, every window is in one
               box; a window kind reads and falls back as before boxes existed; a merged list is `BoxCandidate`s
               that list, write their rows and come back from them
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))



import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

from locascope.core.config import ConfigIdentity as CI                                      # noqa: E402
from tests.TestRetriever.test_context import TILE, _Grid, cset, make_source     # noqa: E402
from locascope.cli.bench.BenchCommon import stored_candidates                               # noqa: E402
from locascope.core.stage2_retrieval.Context import ScoringInput, incoming_table            # noqa: E402
from locascope.core.stage2_retrieval.RerankerScorers import ColumnRanker                    # noqa: E402
from locascope.core.stage2_retrieval.Retriever import RetrievalOutput, RetrieverConfig      # noqa: E402
from locascope.core.stage2_retrieval.RetrieverMergeBoxes import (MERGE_RECIPES, Box, Rect,  # noqa: E402
                                                                 RetrieverMergeBoxes, merge_boxes)
from locascope.core.stage2_retrieval.StageInterface import (BoxCandidate, Candidate, CandidateSet,  # noqa: E402
                                             RerankedCandidate, ShiftedCandidate, TokenMatchCandidate, VoteCandidate)

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


# ── a first phase's output, and some candidates ───────────────────────────────

#: a query of 4 x 5 tiles: the shape of the source's rotation-0 query grid
QUERY: np.ndarray = np.zeros((4 * TILE, 5 * TILE, 3), np.uint8)


def bound(r: Any) -> Any:
    """`r` as if built on a slide: the features it reads come from the upstream, nothing is read."""
    r.wsi = object()
    return r


def random_candidates(ref: Dict[Tuple[int, str], torch.Tensor], n: int, seed: int = 0,
                      qshape: Tuple[int, int] = (4, 5), regions: int = 2) -> List[Candidate]:
    rng: np.random.Generator = np.random.default_rng(seed)
    out: Dict[Tuple[int, str, int, int, int], Candidate] = {}
    while len(out) < n:
        rot: int = int(rng.choice([0, 90, 180, 270]))
        qr, qc = qshape if rot in (0, 180) else (qshape[1], qshape[0])
        region: int = int(rng.integers(0, regions))
        lattice: str = str(rng.choice(['main', 'offset']))
        R, C = ref[(region, lattice)].shape[:2]
        c: Candidate = Candidate(region, lattice, int(rng.integers(0, R - qr + 1)),
                                 int(rng.integers(0, C - qc + 1)), rot, float(rng.random()))
        out.setdefault(c.key(), c)                               # every window once
    return sorted(out.values(), key=lambda c: -c.score)


@CI.register('t_fake_cols')
@dataclass(frozen=True)
class _FakeColsConfig(RetrieverConfig):
    kind: str = 'shift'
    tile_size: int = 256
    topk_in: int = 1000
    order_by: str = 'fake'

    BASELINE = {'kind': 'shift', 'tile_size': 256, 'topk_in': 1000, 'order_by': 'fake'}


class _FakeCols(ColumnRanker):
    """Writes the columns that make a shifted / token-matched candidate, with the candidates' reverse order as
    the score. Reads no features."""
    READS_FEATURES = False

    def encoder_needs(self) -> Dict[str, Any]:
        return {}

    def score(self, inp: ScoringInput) -> Dict[str, torch.Tensor]:
        k: int = len(inp.cs)
        out: Dict[str, torch.Tensor] = {'fake': torch.arange(k, 0, -1, dtype=torch.float32)}
        if self.cfg.kind == 'shift':
            out.update(shift_dx=torch.full((k,), 32.0), shift_dy=torch.full((k,), -64.0))
        else:
            out.update(n_inliers=torch.arange(k).float(), inlier_ratio=torch.linspace(0, 1, k))
        return out


# ── what every reranker does ──────────────────────────────────────────────────

def t_a_reranker_orders_by_its_column_and_remembers_the_first_phase() -> str:
    _, ref = make_source()
    cands: List[Candidate] = random_candidates(ref, 40)
    cs: CandidateSet = cset(cands)
    up: RetrievalOutput = RetrievalOutput(candidates=cs)
    out: RetrievalOutput = bound(_FakeCols(_FakeColsConfig(kind='shift'), 'cpu')).retrieve(up, QUERY)
    listed: CandidateSet = out.candidates
    assert len(listed) == 40 and listed.level == cs.level and listed.grids == cs.grids
    assert all(isinstance(c, RerankedCandidate) for c in listed)
    scores: List[float] = [c.score for c in listed]
    fake: List[float] = out.extras['columns'].value.cols['fake']
    assert scores == sorted(fake, reverse=True), 'ordered by the column, scored by it'
    for c in listed:
        i: int = next(j for j, o in enumerate(cands) if o.key() == c.key())
        assert c.first_rank == i + 1 and c.first_score == cands[i].score
    assert out.parent is up and 'level_features' not in out.extras, 'it read no features, made none'
    return '40 reordered, the first phase remembered, the columns offered'


def t_topk_in_is_what_it_reads_and_topk_a_prefix_of_what_it_hands_back() -> str:
    _, ref = make_source()
    cands: List[Candidate] = random_candidates(ref, 40, seed=3)
    up: RetrievalOutput = RetrievalOutput(candidates=cset(cands))
    r: _FakeCols = bound(_FakeCols(_FakeColsConfig(kind='shift', topk_in=7), 'cpu'))
    seven: RetrievalOutput = r.retrieve(up, QUERY)
    assert sorted(c.key() for c in seven.candidates) == sorted(c.key() for c in cands[:7])
    three: RetrievalOutput = r.retrieve(up, QUERY, topk=3)
    assert [c.key() for c in three.candidates] == [c.key() for c in seven.candidates][:3]
    try:
        r.retrieve(up, QUERY, topk=8)
        raise AssertionError('a topk longer than topk_in was accepted')
    except ValueError:
        pass
    return 'reads 7, hands 3 of them on, refuses 8'


def t_a_chain_keeps_the_first_phases_numbers() -> str:
    _, ref = make_source()
    cands: List[Candidate] = random_candidates(ref, 40, seed=1)
    first: RetrievalOutput = bound(_FakeCols(_FakeColsConfig(kind='shift'), 'cpu')).retrieve(
        RetrievalOutput(candidates=cset(cands)), QUERY)
    second: RetrievalOutput = bound(_FakeCols(_FakeColsConfig(kind='tokens', topk_in=20), 'cpu')).retrieve(
        first, QUERY, topk=5)
    assert len(second.candidates) == 5 and second.parent is first
    for c in second.candidates:
        i: int = next(j for j, o in enumerate(cands) if o.key() == c.key())
        assert c.first_rank == i + 1, 'the rank is the FIRST phase\'s, not the first reranker\'s'
        assert c.first_score == cands[i].score
    return 'two rerankers, the second reading the first one\'s 20'


def t_the_columns_choose_the_kind_of_candidate_and_a_lean_window_is_cut_from_the_query() -> str:
    _, ref = make_source()
    cs: CandidateSet = cset(random_candidates(ref, 6, seed=2))
    up: RetrievalOutput = RetrievalOutput(candidates=cs)
    for kind, want in (('shift', ShiftedCandidate), ('tokens', TokenMatchCandidate)):
        out: RetrievalOutput = bound(_FakeCols(_FakeColsConfig(kind=kind), 'cpu')).retrieve(up, QUERY, topk=4)
        assert all(type(c) is want for c in out.candidates), (kind, [type(c).__name__ for c in out.candidates])
        assert [c.key() for c in out.candidates] == [c.key() for c in cs.candidates[:4]], \
            'the fake score is the reverse of the order: the first stays first'
    shifted: RetrievalOutput = bound(_FakeCols(_FakeColsConfig(kind='shift'), 'cpu')).retrieve(up, QUERY)
    c0: ShiftedCandidate = shifted.candidates.candidates[0]           # type: ignore[assignment]
    assert c0.shift == (32, -64) and c0.shift_px() == (32, -64)
    ox, oy = cs.origin_l0(cs.candidates[0])
    assert shifted.candidates.origin_l0(c0) == (ox + 64, oy - 128), 'level px times ds = 2'
    lean: ScoringInput = ScoringInput(np.zeros((4 * TILE + 5, 5 * TILE + 9, 3), np.uint8), cs, incoming_table(cs),
                                      None, TILE)
    assert lean.shape_of(0) == (4, 5) and lean.shape_of(180) == (4, 5)
    assert lean.shape_of(90) == (5, 4) and lean.shape_of(270) == (5, 4)
    return 'ShiftedCandidate and TokenMatchCandidate; the window of a query of 4 x 5 tiles'


# ── Merge: neighbouring windows into boxes (`RetrieverMergeBoxes`) ─────────────

BIG: Tuple[int, int] = (1000, 1000)        # a region's (grid_rows, grid_cols): far larger than anything below


def merged(rects: List[Rect], recipe: str, regions: Optional[List[int]] = None, rotations: Optional[List[int]] = None) -> List[Box]:
    """`merge_boxes` of windows of 2 x 2 tiles given best first, under the recipe `recipe` of `MERGE_RECIPES`."""
    n: int = len(rects)
    return merge_boxes(regions if regions is not None else [0] * n, rects, rotations if rotations is not None else [0] * n,
                       [(2, 2)] * n, [BIG, BIG], TILE, MERGE_RECIPES[recipe])


def row_of(n: int, step: int) -> List[Rect]:
    """`n` windows of 2 x 2 tiles in a row, `step` px apart."""
    return [(i * step, 0, i * step + 2 * TILE, 2 * TILE) for i in range(n)]


def t_the_seed_recipe_does_not_chain_and_g1c4_does() -> str:
    a: Rect = (0, 0, 2 * TILE, 2 * TILE)
    b: Rect = (3 * TILE, 0, 5 * TILE, 2 * TILE)          # one tile from a: next to it
    c: Rect = (6 * TILE, 0, 8 * TILE, 2 * TILE)          # one tile from b, four from a
    seed: List[Box] = merged([a, b, c], 'seed')
    assert [x.members for x in seed] == [2, 1] and [x.best for x in seed] == [0, 2], [(x.members, x.best) for x in seed]
    assert seed[0].hull == (0, 0, 5 * TILE, 2 * TILE) and seed[0].seed == a and seed[1].hull == c
    snow: List[Box] = merged([a, b, c], 'g1c4')
    assert [x.members for x in snow] == [3] and snow[0].hull == (0, 0, 8 * TILE, 2 * TILE) and snow[0].seed == a
    return 'seed: {a, b} {c}; g1c4: {a, b, c}'


def t_a_row_of_20_is_cut_into_boxes_by_the_seed_and_by_the_cap() -> str:
    row: List[Rect] = row_of(20, TILE)                    # each window half over the next
    seed: List[Box] = merged(row, 'seed')
    assert len(seed) > 1 and max(x.members for x in seed) < 20, [x.members for x in seed]
    assert all(x.hull[2] - x.hull[0] <= 2 * TILE + TILE + 2 * TILE for x in seed), 'seed + a gap + a window\'s side'
    assert sum(x.members for x in seed) == 20
    snow: List[Box] = merged(row, 'g1c4')
    assert len(snow) > 1 and sum(x.members for x in snow) == 20
    for x in snow:
        assert -(-x.hull[2] // TILE) - x.hull[0] // TILE <= 4 * 2, 'each side within 4 times the seed\'s 2 tiles'
    assert [x.best for x in snow] == sorted(x.best for x in snow)
    return f'seed {len(seed)} boxes, g1c4 {len(snow)} boxes'


def t_nms_keeps_the_seeds_alone_and_counts_the_dropped() -> str:
    row: List[Rect] = row_of(20, TILE)
    seed: List[Box] = merged(row, 'seed')
    nms: List[Box] = merged(row, 'nms')
    assert [x.best for x in nms] == [x.best for x in seed] and [x.members for x in nms] == [x.members for x in seed]
    assert all(x.hull == x.seed for x in nms)
    return f'{len(nms)} seeds'


def t_the_gap_is_inclusive_and_the_region_and_rotation_decide() -> str:
    a: Rect = (0, 0, 2 * TILE, 2 * TILE)
    assert len(merged([a, (3 * TILE, 0, 5 * TILE, 2 * TILE)], 'seed')) == 1, 'a gap of exactly one tile merges'
    assert len(merged([a, (3 * TILE + 1, 0, 5 * TILE + 1, 2 * TILE)], 'seed')) == 2, 'a gap of one tile and a pixel does not'
    assert len(merged([a, (0, 3 * TILE + 1, 2 * TILE, 5 * TILE + 1)], 'seed')) == 2, 'the same on the other axis'
    near: Rect = (TILE, TILE, 3 * TILE, 3 * TILE)
    assert len(merged([a, near], 'seed', regions=[0, 1])) == 2, 'two regions never merge'
    one: List[Box] = merged([a, near, (0, 0, 2 * TILE, 2 * TILE), near], 'seed', rotations=[90, 0, 270, 0])
    assert len(one) == 1 and one[0].rotations == [90, 0, 270], 'rotations merge, listed as they come'
    assert one[0].members == 4
    return 'gap <= 1 tile, one region'


def t_a_window_next_to_two_seeds_goes_to_the_better_one() -> str:
    a: Rect = (0, 0, 2 * TILE, 2 * TILE)
    b: Rect = (5 * TILE, 0, 7 * TILE, 2 * TILE)
    w: Rect = (3 * TILE, 0, 4 * TILE, 2 * TILE)           # one tile from each
    rects: List[Rect] = [a, b, w]
    for recipe in MERGE_RECIPES:
        boxes: List[Box] = merged(rects, recipe)
        assert [x.members for x in boxes] == [2, 1] and [x.best for x in boxes] == [0, 1], (recipe, [(x.members, x.best) for x in boxes])
        assert sum(x.members for x in boxes) == len(rects)
        again: List[Box] = merged(rects, recipe)
        assert [(x.region, x.seed, x.hull, x.best, x.members, x.rotations) for x in boxes] == \
               [(x.region, x.seed, x.hull, x.best, x.members, x.rotations) for x in again], 'the same input, the same boxes'
    return 'the window joins the first (best) box'


def t_every_window_kind_reads_and_falls_back_as_it_did_before_boxes() -> str:
    for qw, qh in ((1360, 1024), (1440, 1024), (1024, 1024), (1300, 1000)):
        for rot in (0, 90, 180, 270):
            for kind in (Candidate(0, 'main', 1, 2, rot, 0.5), RerankedCandidate(0, 'main', 1, 2, rot, 0.5),
                         ShiftedCandidate(0, 'main', 1, 2, rot, 0.5, shift=(8, -8)), TokenMatchCandidate(0, 'main', 1, 2, rot, 0.5),
                         VoteCandidate(0, 'main', 1, 2, rot, 0.5)):
                assert kind.read_tiles(qw, qh, TILE) == (int(np.ceil(qh / TILE)), int(np.ceil(qw / TILE))), (qw, qh, rot, kind)
                assert kind.span_tiles() is None
                want: Tuple[float, float] = (float(qh), float(qw)) if rot in (90, 270) else (float(qw), float(qh))
                assert kind.fallback_px(qw, qh, TILE) == want, (qw, qh, rot, kind)
    return '4 queries x 4 rotations x 5 kinds'


class _BoundedGrid(_Grid):
    """`_Grid` that also has the region's main-lattice extent and pixel size (what `RetrieverMergeBoxes` asks of a `PatchGrid`)."""
    grid_rows: int = 40
    grid_cols: int = 40


def t_a_merged_list_is_boxes_that_stage_3_and_the_rows_read_back() -> str:
    q: SimpleNamespace = SimpleNamespace(grid=SimpleNamespace(tile_size=TILE, grid_rows=4, grid_cols=5))      # the query's tile grid, 4 x 5 tiles
    cands: List[Candidate] = [Candidate(0, 'main', 0, 0, 0, 0.9), Candidate(0, 'offset', 0, 4, 90, 0.8), Candidate(0, 'main', 20, 20, 0, 0.7)]
    cs: CandidateSet = cset(cands)
    cs = CandidateSet(candidates=cs.candidates, level=cs.level, ds=cs.ds, grids=(_BoundedGrid(2.0), _BoundedGrid(2.0, (1000, 0))),
                      irretrievable_lvl=(), alter_lvl=())
    up: RetrievalOutput = RetrievalOutput(candidates=cs)
    r: RetrieverMergeBoxes = bound(RetrieverMergeBoxes(MERGE_RECIPES['seed'], 'cpu'))
    out: RetrievalOutput = r.retrieve(up, QUERY, topk=2)
    boxes: Tuple[Candidate, ...] = out.candidates.candidates
    assert len(boxes) == 2 and all(type(b) is BoxCandidate for b in boxes), [type(b).__name__ for b in boxes]
    first: BoxCandidate = boxes[0]                       # type: ignore[assignment]
    # the first window (4 x 5 tiles at (0, 0)) and the second (5 x 4 at half a tile in, turned 90: next to it) are one box of the seed's place
    assert (first.row, first.col, first.rotation, first.score, first.first_rank, first.members) == (0, 0, 0, 0.9, 1, 2), first
    assert first.rotations == (0, 90) and first.lattice == 'main'
    assert first.span == (6, 9), first.span              # the hull (0, 0)-(2176, 1408) px, snapped out to whole tiles
    assert (boxes[1].row, boxes[1].col, boxes[1].members, boxes[1].first_rank, boxes[1].span) == (20, 20, 1, 3, (4, 5)), boxes[1]
    got: CandidateSet = out.candidates
    assert got.window_tiles(first, q) == first.span and got.window_l0(first, q) == (first.span[1] * TILE * 2.0, first.span[0] * TILE * 2.0)
    rows: List[Dict[str, Any]] = got.rows(q)
    cols: set = {k for row in rows for k in row}
    text: List[Dict[str, str]] = [{k: ('' if row.get(k) is None else str(row.get(k))) for k in cols} for row in rows]
    back: List[Candidate] = stored_candidates(text)
    assert all(type(b) is BoxCandidate for b in back), [type(b).__name__ for b in back]
    for b, a in zip(back, boxes):
        assert (b.span, b.members, b.rotations, b.first_rank) == (a.span, a.members, a.rotations, a.first_rank), (b, a)       # type: ignore[attr-defined]
        assert got.origin_l0(b) == got.origin_l0(a) and got.window_l0(b, q) == got.window_l0(a, q)
        assert b.key() == a.key()
    return 'a box lists as a window, writes its span / members / rotations, and comes back from the rows'


_TESTS = [t for n, t in sorted(globals().items(), key=lambda kv: kv[0])
          if n.startswith('t_')]


def main() -> int:
    for fn in _TESTS:
        check(fn.__name__[2:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
