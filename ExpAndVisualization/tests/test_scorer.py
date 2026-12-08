"""Test 4: the scorer on the set of test 2 (`results/tests/datasets/a`): one encode of a cell's candidates a feature, wsi:raw against itself, the overlap rule, a write that fails leaves no leaf,
a resume that computes nothing, a leaf added later leaves the others untouched."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch


from ExpAndVisualization.core.card.cells import ScoreCell
from ExpAndVisualization.core.contract import FeatureProvider
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import SCORE_CACHE, TEST_OUT
from ExpAndVisualization.core.scorecache import Need, ScoreEntry, leaf_entry, leaf_path, leaf_record, leaf_status
from ExpAndVisualization.core.scoring.scorer import TileScorer
from ExpAndVisualization.tests.harness import Checks

MADE_BY: str = 'TestScorer'
FEATURE: str = 'fm:uni2-cls_avg'
SOURCES: List[str] = ['photo:raw', 'wsi:raw']


def main() -> int:
    ck: Checks = Checks('scorer')
    es: EvalSet = EvalSet.load(TEST_OUT / 'datasets' / 'a')
    scorer: TileScorer = TileScorer(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    provider: FeatureProvider = scorer.provider(FEATURE)
    calls: Dict[str, int] = {'n': 0}
    inner: Any = provider.cand.fn            # type: ignore[attr-defined]

    def counting(x: np.ndarray) -> Any:
        calls['n'] += 1
        return inner(x)

    provider.cand.fn = counting              # type: ignore[attr-defined]
    cell: str = es.cells()[0]
    needs: List[Need] = [Need(FEATURE, 'scores', s) for s in SOURCES] + [Need(FEATURE, 'turns', 'photo:raw')]
    n_cells: int = len(es.cells())
    written: int = scorer.fill(es, needs, MADE_BY, 'fresh')
    ck.ok(written == 3 * n_cells, f'three leaves a cell written ({written} of {3 * n_cells})')
    ck.ok(calls['n'] == n_cells, f'each cell\'s candidates were encoded once ({calls["n"]} for {n_cells} cells)')
    c: Optional[ScoreCell] = ScoreCell.fetch(MADE_BY, es.root.name, es.set_id, cell, FEATURE, SOURCES, ['photo:raw'])
    ck.ok(c is not None, 'the leaves of the cell are read back as one cell')
    if c is None:
        return ck.finish()
    s_pos: np.ndarray = c.arrays['s_pos']                      # [1, Q, 2, 4]
    ident: np.ndarray = s_pos[0, :, SOURCES.index('wsi:raw'), 0]
    ck.ok(bool(np.all(ident >= 0.999)), f'wsi:raw against its own positive: cosine >= 0.999 (min {float(np.nanmin(ident)):.5f})')
    ck.ok(bool(np.all(np.isnan(s_pos[0, :, SOURCES.index('wsi:raw'), 1:]))), 'a source that is not a turn source has no wrong turns')
    ck.ok([str(s) for s in c.arrays['turn_sources']] == ['photo:raw'], 'the turn sources are the ones with a turns leaf')
    other: np.ndarray = c.arrays['other_valid']
    ck.ok(not bool(other.diagonal().any()), 'other_valid excludes the query itself')
    q: Any = es.queries[es.queries['cell'] == cell]
    cheb: np.ndarray = np.abs(q[['cy', 'cx']].to_numpy()[:, None, :] - q[['cy', 'cx']].to_numpy()[None, :, :]).max(axis=2)
    off: np.ndarray = ~np.eye(len(q), dtype=bool)
    ck.ok(bool(np.array_equal(other[off], (cheb >= float(es.config['exclude']) * 256)[off])), 'other_valid drops exactly the overlapping queries')
    again: int = scorer.fill(es, needs, MADE_BY, 'resume')
    ck.ok(again == 0 and calls['n'] == n_cells, 'resume computes nothing')
    # a write that fails leaves no leaf
    e: ScoreEntry = leaf_entry(MADE_BY, es.root.name, es.set_id, cell, FEATURE, 'scores')
    n: Need = Need(FEATURE, 'scores', 'never:written')
    try:
        with e.writing(n.variant, leaf_record(es.set_id, n, '', {})) as put:
            put('scores', '.npz').write_bytes(b'x')
            raise RuntimeError('killed')
    except RuntimeError:
        pass
    ck.ok(e.stored(n.variant) is None and not leaf_path(e, n.variant).exists(), 'a write that fails leaves no leaf')
    # stale: another identity
    own: Need = Need(FEATURE, 'scores', 'wsi:raw')
    st: str = leaf_status(e, own, leaf_record(es.set_id, own, 'another content', {}))[0]
    ck.ok(st == 'stale', 'a leaf of another feature identity is stale')
    adding(ck, es, scorer, cell)
    shared_place(ck, es, scorer, cell)
    return ck.finish()


def adding(ck: Checks, es: EvalSet, scorer: TileScorer, cell: str) -> None:
    """Scoring other leaves into a cell keeps the leaves already there bit for bit; the wrong turns of a source are added without scoring the source again."""
    made: str = 'TestScorerAdd'
    shutil.rmtree(SCORE_CACHE / made, ignore_errors=True)          # the test's own root: a leaf left by an earlier run would be a hit and nothing would be added
    scorer.fill(es, [Need(FEATURE, 'scores', 'photo:raw'), Need(FEATURE, 'turns', 'photo:raw'), Need(FEATURE, 'scores', 'wsi:invH')], made, 'fresh')
    e: ScoreEntry = leaf_entry(made, es.root.name, es.set_id, cell, FEATURE, 'scores')
    p: Path = leaf_path(e, Need(FEATURE, 'scores', 'photo:raw').variant)
    before: bytes = p.read_bytes()
    mtime: int = p.stat().st_mtime_ns
    w2: int = scorer.fill(es, [Need(FEATURE, 'scores', 'wsi:invH'), Need(FEATURE, 'scores', 'wsi:raw'), Need(FEATURE, 'turns', 'wsi:raw')], made, 'resume')
    ck.ok(w2 == 2 * len(es.cells()), 'only the missing leaves are scored (wsi:invH is a hit)')
    ck.ok(p.read_bytes() == before and p.stat().st_mtime_ns == mtime, 'the leaf of photo:raw is untouched')
    w3: int = scorer.fill(es, [Need(FEATURE, 'turns', 'wsi:invH')], made, 'resume')
    ck.ok(w3 == len(es.cells()), 'the wrong turns of a source are added without scoring the source again')
    c: Optional[ScoreCell] = ScoreCell.fetch(made, es.root.name, es.set_id, cell, FEATURE, None, None)
    ck.ok(c is not None and c.sources == ['photo:raw', 'wsi:invH', 'wsi:raw'] and c.arrays['s_pos'].shape[2] == 3 and c.arrays['s_pool_wrong'].shape[2] == 3,
          'every source and its wrong turns are read back')


def shared_place(ck: Checks, es: EvalSet, scorer: TileScorer, cell: str) -> None:
    """Two queries of one place (the same top-left) share their rows of the candidate array: the copy of a query scores as the query does (to the tolerance of fp16 and of a GPU batch
    that is made up differently), whatever the source."""
    made: str = 'TestScorerDup'
    shutil.rmtree(SCORE_CACHE / made, ignore_errors=True)
    rows: np.ndarray = es.rows_of(cell)
    dup: pd.DataFrame = es.queries.iloc[rows[:1]].copy()
    qid: str = str(dup['qid'].iloc[0])
    dup['qid'] = qid + '#dup'
    twin: EvalSet = EvalSet(es.root, es.manifest, pd.concat([es.queries, dup], ignore_index=True), np.concatenate([es.soft, es.soft[rows[:1]]]))
    scorer.fill(twin, [Need(FEATURE, 'scores', s) for s in SOURCES], made, 'fresh')
    c: Optional[ScoreCell] = ScoreCell.fetch(made, es.root.name, es.set_id, cell, FEATURE, SOURCES, None)
    ck.ok(c is not None, 'the cell with a copied query is read back')
    if c is None:
        return
    qids: List[str] = [str(s) for s in c.arrays['qid']]
    i: int = qids.index(qid)
    j: int = qids.index(qid + '#dup')
    name: str
    for name in ('s_pos', 's_soft', 's_pool'):
        a: np.ndarray = c.arrays[name].astype(np.float64)
        ck.ok(bool(np.allclose(a[:, i], a[:, j], atol=2e-3, equal_nan=True)), f'a query and its copy at one place score alike: {name} (tolerance 2e-3: fp16 and the batch\'s makeup)')


if __name__ == '__main__':
    sys.exit(main())
