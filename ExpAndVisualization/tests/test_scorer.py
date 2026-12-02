"""Test 4: the scorer on the set of test 2 (`results/tests/datasets/a`): one encode of a cell's candidates a feature, wsi:raw against itself, the overlap rule,
an atomic write, a resume that computes nothing."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


from ExpAndVisualization.core.contract import FeatureProvider
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import TEST_OUT, score_path
from ExpAndVisualization.core.scoring.scorer import ScoreFile, TileScorer
from ExpAndVisualization.tests.harness import Checks

FEATURE: str = 'fm:uni2-cls_avg'
SOURCES: List[str] = ['photo:raw', 'wsi:raw']


def main() -> int:
    ck: Checks = Checks('scorer')
    es: EvalSet = EvalSet.load(TEST_OUT / 'datasets' / 'a')
    root: Path = TEST_OUT / 'scores'
    scorer: TileScorer = TileScorer(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    provider: FeatureProvider = scorer.provider(FEATURE)
    calls: Dict[str, int] = {'n': 0}
    inner: Any = provider.cand.fn            # type: ignore[attr-defined]

    def counting(x: np.ndarray) -> Any:
        calls['n'] += 1
        return inner(x)

    provider.cand.fn = counting              # type: ignore[attr-defined]
    cell: str = es.cells()[0]
    written: List[Path] = scorer.score_cell(es, cell, SOURCES, ['photo:raw'], [FEATURE], root, 'fresh')
    ck.ok(len(written) == 1 and written[0].is_file(), 'one score file written')
    ck.ok(calls['n'] == 1, f'the cell\'s candidates were encoded once ({calls["n"]})')
    f: ScoreFile = ScoreFile.load(score_path(root, es.root.name, FEATURE, cell))
    s_pos: np.ndarray = f.arrays['s_pos']
    ident: np.ndarray = s_pos[0, :, SOURCES.index('wsi:raw'), 0]
    ck.ok(bool(np.all(ident >= 0.999)), f'wsi:raw against its own positive: cosine >= 0.999 (min {float(np.nanmin(ident)):.5f})')
    ck.ok(bool(np.all(np.isnan(s_pos[0, :, SOURCES.index('wsi:raw'), 1:]))), 'a source that is not a turn source has no wrong turns')
    other: np.ndarray = f.arrays['other_valid']
    ck.ok(not bool(other.diagonal().any()), 'other_valid excludes the query itself')
    q: Any = es.queries[es.queries['cell'] == cell]
    cheb: np.ndarray = np.abs(q[['cy', 'cx']].to_numpy()[:, None, :] - q[['cy', 'cx']].to_numpy()[None, :, :]).max(axis=2)
    off: np.ndarray = ~np.eye(len(q), dtype=bool)
    ck.ok(bool(np.array_equal(other[off], (cheb >= float(es.config['exclude']) * 256)[off])), 'other_valid drops exactly the overlapping queries')
    again: List[Path] = scorer.score_cell(es, cell, SOURCES, ['photo:raw'], [FEATURE], root, 'resume')
    ck.ok(again == [] and calls['n'] == 1, 'resume computes nothing')
    target: Path = root / 'atomic' / 'x.npz'
    broken: ScoreFile = ScoreFile({'a': np.zeros(2)}, {'bad': object()})          # a meta that cannot be written
    try:
        broken.save(target)
    except TypeError:
        pass
    ck.ok(not target.exists(), 'a write that fails leaves no readable score file')
    merging(ck, es, scorer, cell)
    return ck.finish()


def merging(ck: Checks, es: EvalSet, scorer: TileScorer, cell: str) -> None:
    """Scoring other sources into a file keeps the sources already there bit for bit; a source asked as a turn source later is scored again with its wrong turns."""
    root: Path = TEST_OUT / 'scores_merge'
    path: Path = score_path(root, es.root.name, FEATURE, cell)
    scorer.score_cell(es, cell, ['photo:raw', 'wsi:invH'], ['photo:raw'], [FEATURE], root, 'fresh')
    first: ScoreFile = ScoreFile.load(path)
    scorer.score_cell(es, cell, ['wsi:invH', 'wsi:raw'], ['wsi:raw'], [FEATURE], root, 'resume')
    second: ScoreFile = ScoreFile.load(path)
    sources: List[str] = [str(s) for s in second.arrays['sources']]
    ck.ok(sorted(sources) == ['photo:raw', 'wsi:invH', 'wsi:raw'], f'merge: the file has the sources of both jobs ({sources})')
    i: int = sources.index('photo:raw')
    same: bool = all(np.array_equal(first.arrays[k][:, :, 0], second.arrays[k][:, :, i], equal_nan=True) for k in ('s_pos', 's_soft', 's_pool', 's_other_pos'))
    ck.ok(same, 'merge: photo:raw is bit for bit what the first job wrote')
    ck.ok([str(s) for s in second.arrays['turn_sources']] == ['photo:raw', 'wsi:raw'], 'merge: the turn sources are the kept ones, then the new ones')
    scorer.score_cell(es, cell, ['wsi:invH'], ['wsi:invH'], [FEATURE], root, 'resume')
    third: ScoreFile = ScoreFile.load(path)
    ck.ok('wsi:invH' in [str(s) for s in third.arrays['turn_sources']] and third.arrays['s_pool_wrong'].shape[2] == 3, 'merge: a source asked as a turn source is scored again with its wrong turns')
    ck.ok(len(third.arrays['sources']) == 3 and third.arrays['s_pos'].shape[2] == 3, 'merge: the source axis keeps three sources')


if __name__ == '__main__':
    sys.exit(main())
