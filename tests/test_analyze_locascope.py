#!/usr/bin/env python3
"""Tests for the analyses in `locascope/cli/metrics/`: `analyze_locascope.py` -- how a stage-2 candidate
list is judged (a hit), and that the tables, the report and every figure run on a table of FoVs -- and the
figures of `analyze_stage1_metrics.py` (the `s1` tests).

    python tests/test_analyze_locascope.py

No slide, no cache, no GPU: candidate lists are small frames, the FoV table is made up, and the stage-1
table is made-up rows with the columns the real one has (two datasets with the pyramids of BRACS and Ki67,
a knn and a classic baseline, classifier and prototype checkpoints each under every vote rule, the `fov_*`
and `risk_*` numbers) that go through the same functions `main` calls.

WHAT THIS DEFENDS
-----------------
    hit        the window of either answer (the truth row's main and offset), or, the suppression having
               dropped it, a window of its rotation within the tolerance (one tile of the placed level)
               that kept its place -- `BenchCommon.listed_places`, the bench's own rule: a window a tile
               away is not near, one a half-tile diagonal away is; a window of any other rotation is not
               a hit, and with no answers nothing is
    tree       the nodes are stage 1's right / coarse / fine and the levels it is off by, and the leaves of a node
               (located, lost at stage 1, 2 or 3) add up to it; every table, the
               text report and every figure run on a table of FoVs
    s1 levels  one pyramid level is a x4 step of ds on BRACS and x2 on Ki67; an estimate that is 4x off is
               one level too fine on the first and two on the second; a right answer is `right`
    s1 names   a label fits on a figure, the vote rule and the repeated encoder dropped
    s1 methods the methods a figure draws are the best `top` voting checkpoints and every baseline
    s1 figures every figure is written (methods, by rung, levels off, native vs resampled, a confusion
               matrix and a per-slide map per dataset, the vote rules and their pairwise comparison,
               risk-coverage, and per dataset and kind the risk flags, the strata and the patch statistics)
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))



import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

from locascope.core.FigureFile import figure_files, figure_path                           # noqa: E402
from locascope.cli.metrics import analyze_locascope as al                                   # noqa: E402
from locascope.cli.bench.BenchCommon import Answer, Answers                          # noqa: E402
from locascope.cli.metrics import analyze_stage1_metrics as s1                              # noqa: E402
from locascope.cli.metrics import LocalizationAccuracy as la                                 # noqa: E402

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []

TILE: int = 256
DS: float = 2.0
STEP: float = TILE * DS                      # 512 level-0 px: a tile at ds 2
W0: float = 5 * TILE * DS                    # a 5 x 4 tile window at ds 2
H0: float = 4 * TILE * DS
BASE: Tuple[float, float] = (1000.0, 2000.0)


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


def win(rank: int, lattice: str, row: int, col: int, rotation: int = 0, region: int = 0) -> Dict[str, Any]:
    """A candidate on the lattices of `BASE`: the offset lattice sits half a tile down and right."""
    shift: float = STEP / 2.0 if lattice == 'offset' else 0.0
    return dict(rank=rank, region=region, lattice=lattice, row=row, col=col, rotation=rotation,
                x0=BASE[0] + shift + col * STEP, y0=BASE[1] + shift + row * STEP, w0=W0, h0=H0, ds=DS)


def cands(*rows: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def answer(lattice: str, row: int, col: int) -> Answer:
    """An answer on the lattices of `BASE`, at rotation 0, where `win` puts that window."""
    w: Dict[str, Any] = win(0, lattice, row, col)
    return Answer(lattice, 0, row, col, 0, (int(w['x0']), int(w['y0']), W0, H0), 0.0)


#: the answers: the main window (row 2, col 3) and the offset one beside it
FOUND: Answers = Answers(answer('main', 2, 3), answer('offset', 1, 2))


def t_a_a_hit_is_either_answer_or_the_window_that_kept_its_place() -> str:
    far = win(1, 'main', 10, 10)
    exact, near, a_tile = win(5, 'main', 2, 3), win(3, 'offset', 2, 3), win(4, 'main', 2, 5)
    assert al.stage2_hit(cands(far, exact), FOUND, STEP) == 5
    assert al.stage2_hit(cands(far, near, exact), FOUND, STEP) == 3, \
        'a window a half-tile diagonal away (362 px < 512) kept the place of the main answer'
    assert al.stage2_hit(cands(far, a_tile, win(6, 'main', 2, 3)), FOUND, STEP) == 6
    assert al.stage2_hit(cands(far, a_tile), FOUND, STEP) is None, 'two tiles away is not near'
    assert al.stage2_hit(cands(far, win(2, 'main', 3, 3)), FOUND, STEP) is None, \
        'one tile away (512 px, not less) is not near either'
    assert al.stage2_hit(cands(far, win(7, 'offset', 1, 2)), FOUND, STEP) == 7, 'the offset answer is a hit'
    return 'exact, near, the offset answer, and not near'


def t_b_the_tolerance_is_the_one_given() -> str:
    near = win(3, 'offset', 2, 3)                      # 362 px from the main answer
    assert al.stage2_hit(cands(win(1, 'main', 10, 10), near), FOUND, 512.0) == 3
    assert al.stage2_hit(cands(win(1, 'main', 10, 10), near), FOUND, 256.0) is None
    assert al.stage2_hit(cands(win(1, 'main', 10, 10), win(4, 'main', 2, 3)), FOUND, 0.0) == 4, \
        'the answer itself is a hit at any tolerance'
    return '362 px: a hit at 512, not at 256'


def t_c_a_window_of_another_rotation_is_not_a_hit() -> str:
    assert al.stage2_hit(cands(win(1, 'main', 2, 3, rotation=90), win(2, 'main', 10, 10)), FOUND, STEP) is None
    assert al.stage2_hit(cands(win(1, 'main', 2, 3, rotation=90), win(2, 'main', 2, 3)), FOUND, STEP) == 2
    assert al.stage2_hit(pd.DataFrame(), FOUND, STEP) is None
    assert al.stage2_hit(cands(win(1, 'main', 2, 3)), None, STEP) is None, 'no answers: nothing to judge on'
    return 'upright rotation only'


def made_up_fov(n: int = 90) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """A table of FoVs with the columns `evaluate` makes, and a table of stage-3 candidates."""
    rng: np.random.Generator = np.random.default_rng(0)
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        dataset: str = 'bracs/test' if i % 2 == 0 else 'ki67_with_photo'
        diff: int = int(rng.choice([0, 0, 0, 1, 2, 3, -1, -2, -3]))
        hit: Optional[int] = int(rng.integers(1, 100)) if rng.random() < 0.7 else None
        located: bool = hit is not None and rng.random() < 0.8
        level_ok: bool = diff == 0 or rng.random() < 0.2
        outcome: str = ('success' if located else ('routing_wrong' if not level_ok else
                                                   ('s2_miss' if hit is None else 's3_wrong')))
        rows.append(dict(
            dataset=dataset, slide=f'S{i % 4}', index=i, level=1, ds=4.0, rung=4.0, native=True,
            chosen_level=1 + diff, routing_ok=diff == 0, s1_level_diff=float(diff), searched_level=1,
            n_cand=100, level_ok=level_ok, moved=False, placed_unsearchable=False,
            truth_rank_all=float(rng.integers(1, 1000)), pool_all=100000.0, s2_hit_rank=hit,
            s2_reach_rank=hit,
            answer_rank=1, answer_confidence=1.0, answer_n_inliers=30.0, answer_n_good=60.0,
            answer_ratio=0.5, localized=located, answer_err_px=3.0 if located else 900.0, answer_err_um=10.0,
            success=located, outcome=outcome))
    fov: pd.DataFrame = pd.DataFrame(rows)
    m: int = 600
    right: np.ndarray = rng.random(m) < 0.2
    good: np.ndarray = np.where(right, rng.integers(30, 3000, m), rng.integers(0, 40, m)).astype(float)
    inliers: np.ndarray = np.where(right, good * rng.uniform(0.3, 0.9, m), rng.integers(0, 9, m)).astype(float)
    cand: pd.DataFrame = pd.DataFrame(dict(
        rank=rng.integers(1, 100, m), n_inliers=inliers, n_good=good,
        ratio=np.where(good > 0, inliers / np.maximum(good, 1.0), np.nan), confidence=inliers / 100.0,
        success_flag=inliers >= 10, right=right, err_px=np.where(right, 4.0, 700.0)))
    return fov, cand


def t_d_tree_tables_report_and_figures_run() -> str:
    fov, cand = made_up_fov()
    kmax: int = 100
    tree: pd.DataFrame = al.tree_table(fov, kmax)
    assert {'all', 'correct', 'coarse', '+1', '+2', '+3', 'fine', '-1', '-2', '-3'} <= set(tree['node']), set(tree['node'])
    for dataset, t in tree.groupby('dataset'):
        by: pd.Series = t.set_index('node')['n']
        assert by['all'] == int((fov['dataset'] == dataset).sum())
        assert by['correct'] + by['coarse'] + by['fine'] == by['all'], dict(by)
        assert by['+1'] + by['+2'] + by['+3'] == by['coarse'] and by['-1'] + by['-2'] + by['-3'] == by['fine']
    assert not [c for c in tree.columns if 'soft' in c or 'hard' in c], list(tree.columns)
    lost = tree['located_n'] + tree['n_fail_s1'] + tree['n_fail_s2'] + tree['n_fail_s3_no_fit'] \
        + tree['n_fail_s3_wrong_place']
    assert (lost == tree['n']).all(), 'the leaves of a node (located, lost at stage 1, 2, 3) add up to the node'
    assert (tree['n_located_without_hit'] <= tree['located_n']).all()
    assert (tree['hit@100'] >= tree['hit@10']).all() and (tree['hit@10'] >= tree['hit@1']).all()
    stages: pd.DataFrame = al.stages_table(fov, kmax)
    slides: pd.DataFrame = al.slides_table(fov, kmax)
    inl, extra = al.inliers_table(cand, fov)
    istats: pd.DataFrame = al.inlier_stats(cand)
    assert set(istats['quantity']) == {'inliers', 'matches', 'inliers / matches'}
    funnel: pd.DataFrame = al.funnel_table(fov.assign(kind='all'), ['dataset', 'kind'])
    by_rung: pd.DataFrame = al.funnel_table(fov, ['dataset', 'rung'])
    cis: Dict[str, Tuple[float, float]] = {d: (0.1, 0.9) for d in fov['dataset'].unique()}
    text: str = al.report(fov, ['header'], funnel, by_rung, cis, stages, inl, extra, istats, slides, tree, None,
                          kmax, 16.0)
    for part in ('6. TREE', 'hit@100', 'hit n', 'located/hit', 'lost@1', 'inliers / matches', '16 px'):
        assert part in text, part
    assert 'soft' not in text.lower() and 'hard' not in text.lower(), 'nothing is called soft or hard any more'
    with tempfile.TemporaryDirectory() as root:
        out: Path = Path(root)
        al.fig_funnel(funnel, by_rung, 'head', out / 'funnel')
        al.fig_recall(fov, kmax, 'head', out / 'recall')
        al.fig_inliers(cand, inl, extra, 'head', 16.0, out / 'inliers')
        al.fig_slides(slides, kmax, 16.0, 'head', out / 'slides')
        al.fig_tree(tree, kmax, 16.0, 'head', out)
        made: List[str] = [p.name for p in figure_files(out)]
        want: List[str] = [figure_path(Path(n)).name for n in ('funnel', 'inliers', 'recall', 'slides', 'tree_bracs_test', 'tree_ki67_with_photo')]
        assert made == sorted(want), made
        assert all((out / m).stat().st_size > 5000 for m in made)
    return f'{len(tree)} tree rows, report {len(text.splitlines())} lines, 6 figures'


# ── analyze_stage1_metrics ────────────────────────────────────────────────────

RULES: Tuple[str, ...] = ('hard_majority', 'mean_probability', 'median_log_rung', 'patch_class_median:lower',
                          'patch_class_median:upper', 'quality_weighted:agree', 'quality_weighted:tissue',
                          'sum_log_probability')
RUNGS_OF: Dict[str, Tuple[float, ...]] = {'bracs/test': (1.0, 4.0, 16.0), 'ki67_with_photo': (1.0, 2.0, 4.0, 8.0, 16.0)}


def made_up_rows() -> List[Dict[str, str]]:
    """Rows in the shape of `stage1_val.csv`, every cell a string."""
    rng = random.Random(0)
    rows: List[Dict[str, str]] = []
    methods: List[Dict[str, Any]] = [
        dict(kind='knn', encoder='gigapath', classifier='', p=0.45, votes=('',)),
        dict(kind='classic', encoder='classic', classifier='', p=0.2, votes=('',))]
    for i, p in enumerate((0.9, 0.8, 0.7)):
        methods.append(dict(kind='classifier', encoder='uni2', classifier=f'uni2_frozen_mlp_{i}_best', p=p,
                            votes=RULES))
    for i, p in enumerate((0.7, 0.55)):
        methods.append(dict(kind='prototype', encoder='uni2', classifier=f'uni2_proto_{i}_native', p=p, votes=RULES))
    for dataset, rungs in RUNGS_OF.items():
        step = rungs[1] / rungs[0]
        for slide in ('A', 'B'):
            for rung in rungs:
                for fov in range(8):
                    base = dict(dataset=dataset, wsi_name=f'{dataset[:3]}_{slide}', x=str(fov), y=str(fov),
                                rung=str(rung), gt_ds=str(rung), gt_mpp=str(0.25 * rung),
                                native=str(rung != 2.0 or fov % 2 == 0), split='val')
                    fov_cols = dict(
                        fov_n_patches='20', fov_n_classes='6', fov_agree_frac=str(rng.random()),
                        fov_n_distinct=str(rng.randint(1, 4)), fov_patch_entropy=str(rng.random()),
                        fov_pooled_entropy=str(rng.random()), fov_pooled_margin=str(rng.random()),
                        fov_argmax_log2_spread=str(rng.random() * 2), fov_gt_reachable='True',
                        fov_gt_prob=str(rng.random()), fov_gt_rank='0', fov_gt_patch_frac=str(rng.random()))
                    for m in methods:
                        for vote in m['votes']:
                            right = rng.random() < m['p'] * (0.9 + 0.2 * RULES.index(vote) / 8 if vote else 1.0)
                            off = 0 if right else rng.choice((-1, 1))
                            est = max(0.5, rung * step ** off)
                            risk = dict(
                                risk_winner_support=str(rng.random()), risk_winner_prob=str(rng.random()),
                                risk_mean_not_mode=str(int(rng.random() < 0.2)), risk_vote_tie=str(int(rng.random() < 0.05)),
                                risk_margin_majority_p50=str(rng.random()), risk_margin_dissent_p50=str(rng.random()),
                                risk_median_split=str(int(rng.random() < 0.1)), risk_top1_p50=str(rng.random()),
                                risk_support_count=str(rng.randint(0, 5)), risk_min_p_winner=str(rng.random() * 0.1),
                                risk_loo_unstable=str(int(rng.random() < 0.1)), risk_flip=str(int(rng.random() < 0.1)),
                                risk_corr_w_e=str(rng.random() * 2 - 1), risk_ess_frac=str(rng.random())) if vote else {}
                            rows.append(dict(base, encoder=m['encoder'], classifier=m['classifier'], reduction='',
                                             loss='', read_level='', kind=m['kind'], vote=vote,
                                             estimator_id=f'{m["kind"]}-{m["classifier"] or m["encoder"]}',
                                             estimated_ds=str(est), estimated_mpp=str(0.25 * est),
                                             chosen_ds=str(est), chosen_mpp=str(0.25 * est), chosen_level='0',
                                             **(fov_cols if vote else {}), **risk))
    return rows


def t_s1_a_a_level_is_one_pyramid_step_on_each_dataset() -> str:
    rows = made_up_rows()
    assert s1.ladder_step(rows, 'bracs/test') == 4.0 and s1.ladder_step(rows, 'ki67_with_photo') == 2.0
    row = dict(rung='4.0', estimated_ds='1.0', gt_ds='4.0')
    assert s1.level_bucket(row, 4.0) == '-1', 'BRACS: 4x too fine is one level'
    assert s1.level_bucket(row, 2.0) == '<=-2', 'Ki67: 4x too fine is two levels'
    assert s1.level_bucket(dict(rung='4.0', estimated_ds='16.0'), 4.0) == '+1'
    assert s1.level_bucket(dict(rung='4.0', estimated_ds='4.0'), 4.0) == 'right'
    assert s1.level_bucket(dict(rung='8.0', estimated_ds='16.0'), 2.0) == '+1'
    return 'x4 on BRACS, x2 on Ki67'


def t_s1_b_labels_fit_and_the_methods_drawn_are_the_best_and_every_baseline() -> str:
    assert s1.short_name('uni2+uni2_frozen_mlp_deep_best@mean_probability') == 'uni2 frozen mlp deep'
    assert s1.short_name('gigapath+pure-train_Ki67--gigapath--frozen--mix_attn_linear--ord_a--best@mean_probability') \
        == 'gigapath frozen mix_attn_linear ord_a'
    assert s1.short_name('gigapath+pure-train_Ki67--gigapath--frozen--mlp--bal--best_unweighted') \
        == 'gigapath frozen mlp bal best_unweighted'
    assert s1.short_name('knn:gigapath') == 'knn:gigapath'
    rows = made_up_rows()
    view3 = s1.overall(rows)
    kinds = {s1.base_method_of(r): s1.kind_of(r) for r in rows}
    picked = s1.pick_methods(view3, kinds, 'bracs/test', top=2)
    voting = [m for m in picked if m['kind'] in ('classifier', 'prototype')]
    baselines = [m for m in picked if m['kind'] in ('knn', 'classic')]
    assert len(voting) == 2 and len(baselines) == 2, [(m['base'], m['kind']) for m in picked]
    accs = [m['acc'] for m in picked]
    assert accs == sorted(accs, reverse=True), accs
    assert all(m['best_acc'] >= m['acc'] - 1e-12 for m in voting)
    return f'{len(picked)} drawn: ' + ', '.join(s1.short_name(m['base'])[:22] for m in picked)


def t_s1_bb_every_dataset_shows_the_same_methods() -> str:
    rows = made_up_rows()
    view3 = s1.overall(rows)
    kinds = {s1.base_method_of(r): s1.kind_of(r) for r in rows}
    shared = s1.pick_shared(view3, kinds, ['bracs/test', 'ki67_with_photo'], top=3)
    sets = {d: {m['base'] for m in ms} for d, ms in shared.items()}
    assert sets['bracs/test'] == sets['ki67_with_photo'], sets
    assert sum(1 for m in shared['bracs/test'] if m['kind'] in ('classifier', 'prototype')) == 3
    assert {m['base'] for m in shared['bracs/test'] if m['kind'] in ('knn', 'classic')} == {'knn:gigapath', 'classic'}
    return 'the same 3 + 2 baselines on both'


def t_s1_c_every_figure_is_written() -> str:
    rows = made_up_rows()
    shown = [r for r in rows if s1.is_default_vote(r)]
    view1, view2, view3 = s1.per_slide_rung(shown), s1.cross_slide_rung(shown), s1.overall(rows)
    paired = s1._paired(rows)
    acc = s1.vote_accuracy(rows)
    tables = dict(acc=acc, summary=s1.vote_summary(acc), pairwise=s1.vote_pairwise(paired),
                  strata=s1.vote_strata(rows, by_method=False), distribution=s1.fov_distribution(rows),
                  rc=s1.risk_coverage(rows), conf=s1.confusion(rows))
    taus = s1.fit_thresholds(rows, 'made_up.csv')['values']
    with tempfile.TemporaryDirectory() as root:
        written = s1.make_figures(rows, view1, view2, view3, tables, taus, root, 'stage1_val', top=4)
        names = sorted(os.path.basename(p) for p in written)
        want = ['methods', 'by_rung', 'levels_off', 'native_vs_resampled', 'votes', 'votes_pairwise', 'risk_coverage']
        for stem in want:
            assert figure_path(Path(f'stage1_val_fig_{stem}')).name in names, (stem, names)
        for d in ('bracs_test', 'ki67_with_photo'):
            for stem in ('confusion', 'per_slide'):
                assert figure_path(Path(f'stage1_val_fig_{stem}_{d}')).name in names, (stem, d, names)
            for kind in ('classifier', 'prototype'):
                for stem in ('risk_flags', 'strata', 'patch_stats'):
                    assert figure_path(Path(f'stage1_val_fig_{stem}_{d}_{kind}')).name in names, (stem, d, kind, names)
        small = [p for p in written if not os.path.isfile(p) or os.path.getsize(p) < 5000]
        assert not small, small
    return f'{len(written)} figures'


def t_s1_d_a_test_set_finds_the_thresholds_its_val_set_wrote() -> str:
    """`--fit-thresholds` on a val set writes `stage1_<set>_thresholds.json`; `--thresholds auto` on the
    test set looks for exactly that file."""
    val: List[str] = ['@legacy-val']
    test: List[str] = ['@legacy-test']
    assert s1.is_val_set(' '.join(val)) and not s1.is_val_set(' '.join(test))
    assert s1.val_set_of(test) == val
    written: str = f'stage1_{s1.set_name(val)}_thresholds.json'
    assert written == 'stage1_legacy-val_thresholds.json', written
    assert s1.val_set_of(['@legacy-test', '@pure-test']) == ['@legacy-val', '@pure-val']
    for no in (['@legacy-val'], ['bracs/test'], ['@legacy-test', 'bracs/test'], []):
        assert s1.val_set_of(no) is None, no
    return f'{test[0]} -> {written}; a set that is not all -test has none'


def _ref(H: Optional[np.ndarray] = None, wh: Tuple[int, int] = (400, 300)) -> la.Reference:
    """A reference of a 400 x 300 photo at ds 2, kappa 0.5 (so 1 level-0 px = 0.5 level px = 1 photo px)."""
    return la.Reference('S', 1, np.eye(3) if H is None else H, wh, 2.0, 0.5, 'sift:magsac-ncc-stop-ecc', 0.9)


def _shift(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def t_la_a_auc_of_known_errors() -> str:
    """All 0 -> 1, all inf -> 0, half 0 half inf -> 0.5, and errors 0 and 5 at t=10 -> 0.875 (SuperGlue's pose_auc, here auc_of_errors, the one definition: recall steps 0.5, 1 at errors 0, 5; (0, 0) prepended; points (0,0) (0,.5) (5,1) (10,1): trapezoids 0 + 3.75 + 5 = 8.75, / 10)."""
    assert la.auc_of_errors(np.zeros(3), (3.0, 5.0, 10.0)) == {3.0: 1.0, 5.0: 1.0, 10.0: 1.0}
    assert la.auc_of_errors(np.full(3, np.inf), (5.0,))[5.0] == 0.0
    assert abs(la.auc_of_errors(np.array([0.0, np.inf]), (5.0,))[5.0] - 0.5) < 1e-12
    got: float = la.auc_of_errors(np.array([0.0, 5.0]), (10.0,))[10.0]
    assert abs(got - 0.875) < 1e-12, got
    return 'all 0 -> 1; all inf -> 0; half inf -> 0.5; [0, 5]@10 -> 0.875'


def t_la_b_corner_error_and_rtre_of_a_shift() -> str:
    """A shifted H is off by the shift at every corner, in level-0 / level / photo px; the identity has rTRE 0; no H is inf."""
    ref: la.Reference = _ref()
    assert abs(la.corner_error_l0(_shift(3.0, 4.0), ref) - 5.0) < 1e-9
    assert abs(la.corner_error_level_px(_shift(3.0, 4.0), ref) - 2.5) < 1e-9
    assert abs(la.corner_error_photo_px(_shift(3.0, 4.0), ref) - 5.0) < 1e-9
    assert la.rtre(np.eye(3), ref) == 0.0
    diag: float = 500.0                                          # 400 x 300 -> 500
    assert abs(la.rtre(_shift(5.0, 0.0), ref) - 5.0 / diag) < 1e-9
    assert la.corner_error_l0(None, ref) == np.inf and la.rtre(np.full((3, 3), np.nan), ref) == np.inf
    return 'shift (3, 4) -> 5; rtre(identity) 0; None / nan -> inf'


def t_la_c_wilson_and_slide_bootstrap() -> str:
    lo, hi = la.wilson_interval(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3, (lo, hi)
    assert all(np.isnan(v) for v in la.wilson_interval(0, 0))
    slides: np.ndarray = np.array(['a'] * 4 + ['b'] * 4)
    vals: np.ndarray = np.array([0.0] * 4 + [1.0] * 4)
    blo, bhi = la.slide_bootstrap(slides, vals, lambda v: float(np.mean(v)), draws=200)
    assert blo == 0.0 and bhi == 1.0, (blo, bhi)
    assert all(np.isnan(v) for v in la.slide_bootstrap(slides[:4], vals[:4], lambda v: float(np.mean(v))))
    return 'wilson(5, 10) = (0.237, 0.763); two slides resample to (0, 1); one slide -> nan'


def t_la_d_centre_table_inf_for_no_answer_and_one_a_place() -> str:
    """Three confirmed photos, two of them one place (dedupe keeps the first); one answer 10 level-0 px off, one missing (inf, stays counted)."""
    ck: Dict[str, pd.DataFrame] = {'S': pd.DataFrame({'index': [1, 2, 3], 'x0': [1000.0, 1010.0, 5000.0], 'y0': [1000.0, 1010.0, 5000.0]})}
    ans: pd.DataFrame = pd.DataFrame({
        'slide': ['S', 'S', 'S'], 'index': [1, 2, 3], 'x0': [1010.0, 1010.0, np.nan], 'y0': [1000.0, 1010.0, np.nan],
        'ds': [2.0] * 3, 'kappa': [0.5] * 3, 'w': [400] * 3, 'h': [300] * 3, 'ncc': [0.8, 0.9, np.nan]})
    t: pd.DataFrame = la.centre_table(ans, ck, radius_l0=100.0)
    assert list(t['index']) == [1, 3], t
    assert abs(t['ce_level_px'][0] - 5.0) < 1e-9 and abs(t['ce_photo_px'][0] - 10.0) < 1e-9
    assert abs(t['center_rtre'][0] - 10.0 / 500.0) < 1e-9
    assert t['ce_l0'][1] == np.inf
    s: Dict[str, float] = la.summarise('centre', t)
    assert s["n"] == 2.0 and s["answered"] == 0.5
    assert s["f0.01_rate"] == 0.0 and s["f0.05_rate"] == 0.5
    assert s["px8_rate"] == 0.5
    assert abs(s["px8_auc"] - 0.34375) < 1e-9, s["px8_auc"]
    return 'one place once; no answer = inf and counted; rates and AUC by hand'


def t_la_e_ncc_precision_recall_and_confident_wrong() -> str:
    ncc: np.ndarray = np.array([0.9, 0.7, 0.65, 0.4, np.nan])
    right: np.ndarray = np.array([True, True, False, True, False])
    pr: Dict[float, Tuple[float, float]] = la.ncc_precision_recall(ncc, right, (0.6, 0.8))
    assert abs(pr[0.6][0] - 2.0 / 3.0) < 1e-12 and abs(pr[0.6][1] - 2.0 / 3.0) < 1e-12, pr
    assert pr[0.8][0] == 1.0 and abs(pr[0.8][1] - 1.0 / 3.0) < 1e-12, pr
    assert abs(la.confident_wrong_rate(ncc, right) - 1.0 / 3.0) < 1e-12
    assert np.isnan(la.confident_wrong_rate(ncc, right, 0.95))
    s: Dict[str, float] = la.summarise('ncc', pd.DataFrame({'ncc': ncc, 'right': right}))
    assert s['n'] == 5.0 and abs(s['precision@0.6'] - 2.0 / 3.0) < 1e-12
    return 'precision / recall / sure-but-wrong at 0.6 and 0.8 by hand'


def t_la_f_corner_summary_and_references() -> str:
    t: pd.DataFrame = pd.DataFrame({'slide': ['a', 'a', 'b', 'b'], 'corner_err': [0.0, 4.0, np.inf, 0.0], 'rtre': [0.0, 0.01, np.inf, 0.0]})
    s: Dict[str, float] = la.summarise('corner', t)
    assert s['n'] == 4.0 and s['robustness'] == 0.75 and s['rtre_median'] == 0.0, s
    assert abs(s['rtre_mean'] - 0.01 / 3.0) < 1e-12
    h: Dict[str, List[float]] = {f'h{i}{j}': [float(i == j)] for i in range(3) for j in range(3)}
    rows: pd.DataFrame = pd.DataFrame(dict(slide=['S'], index=[7], w=[400], h=[300], ds_ref=[2.0], kappa=[0.5], ncc=[0.9], source=['x'], **h))
    refs: List[la.Reference] = la.references_from(rows)
    assert refs[0].index == 7 and np.array_equal(refs[0].H_l0, np.eye(3)) and refs[0].photo_wh == (400, 300)
    assert set(la.FAMILIES) == {'centre', 'corner', 'ncc'}
    return 'robustness, rTRE median / mean, references.csv rows -> Reference, three families registered'


def t_la_g_criteria_registry_and_one_auc_definition() -> str:
    """The criteria are one registry (ncc, centre32, ncc+centre32 and the two `@source` ones, corner-auc and rtre, for every source); the per-photo AUC's mean IS `auc_of_errors`; nan stays nan;
    a criterion without its columns says why."""
    want: set = {'ncc', 'centre32', 'ncc+centre32'} | {f'{c}@{s}' for s in la.GT_SOURCES for c in ('corner-auc', 'rtre')}
    assert set(la.CRITERIA) == want and {'corner-auc@gt', 'rtre@gt'} <= want and not any('pose' in n for n in want), sorted(la.CRITERIA)
    assert {n for n, c in la.CRITERIA.items() if c.drawn_by_default} == {'ncc', 'centre32', 'ncc+centre32', 'corner-auc@gt', 'rtre@gt'}     # @pseudo and @human: selectable, not default
    assert la.CRITERIA['corner-auc@gt'].thresholds == la.CORNER_PX and not la.CRITERIA['rtre@gt'].thresholds
    e: np.ndarray = np.array([0.0, 1.0, 4.0, 12.0, np.inf])
    for t in la.CORNER_PX:
        assert abs(la.mean_auc(pd.Series(e), (t,)) - la.auc_of_errors(e, (t,))[t]) < 1e-12
    assert np.isnan(la.mean_auc(pd.Series([np.nan]), la.CORNER_PX))
    c: la.Criterion = la.CRITERIA['corner-auc@pseudo']
    df: pd.DataFrame = pd.DataFrame({'gt_corner_err_px@pseudo': [0.0, 3.0, np.inf, np.nan]})
    y: pd.Series = c.row(df)
    assert c.agg is not None and abs(c.agg(c.row(df)) - la.mean_auc(pd.Series([0.0, 3.0, np.inf]), la.CORNER_PX)) < 1e-12      # the step's y is the set AUC; nan is left out
    assert la.criterion_available(df, c) == (True, '')
    ok: bool
    why: str
    ok, why = la.criterion_available(df, la.CRITERIA['rtre@human'])
    assert not ok and 'no human ground truth' in why, why
    drawn: List[str]
    notes: List[str]
    drawn, notes = la.chosen_criteria(df, 'corner-auc@pseudo,rtre@human')
    assert drawn == ['corner-auc@pseudo'] and len(notes) == 1
    return 'registry complete; mean_auc == auc_of_errors; nan stays nan; unavailable criteria say why'


def t_la_h_ground_truth_sources_score_rows_in_the_common_frame() -> str:
    """`GT_SOURCES` = pseudo + human; a source without files is None; `score_rows` brings a row to the common frame (a `rot` view through `back_map`), a shifted row is
    off by the shift, a voter is scored against its leave-one-out, no fit = inf px and `RTRE_FAIL`, no ground truth = blank."""
    assert set(la.GT_SOURCES) == {'pseudo', 'human', 'gt'}
    with tempfile.TemporaryDirectory() as d:
        assert la.load_pseudo_gt(Path(d)) is None
    side: int = 64
    full: la.Reference = la.frame_reference(np.eye(3), side)
    left: la.Reference = la.frame_reference(_shift(2.0, 0.0), side)
    table: la.GtTable = la.GtTable({'u1': (full, (5, 6))}, {('u1', 'sift'): left})
    cols: Dict[str, float] = {f'h{i}{j}': float(i == j) for i in range(3) for j in range(3)}
    def row(uid: str, arm: str, h: Optional[np.ndarray], rotation: str = 'pre', angle: float = 0.0, sq: Tuple[int, int] = (5, 6)) -> Dict[str, Any]:
        r: Dict[str, Any] = dict(uid=uid, arm=arm, rotation=rotation, rot_angle=angle, sq_x=sq[0], sq_y=sq[1])
        r.update({f'h{i}{j}': (np.nan if h is None else float(h[i, j])) for i in range(3) for j in range(3)})
        return r
    df: pd.DataFrame = pd.DataFrame([row('u1', 'dedode-g:x', _shift(3.0, 4.0)),         # not a voter: scored against the full one -> 5 px
                                     row('u1', 'sift:x', _shift(2.0, 0.0)),             # a voter: against the leave-one-out (shift 2) -> 0 px
                                     row('u1', 'dedode-g:y', None),                      # no fit -> inf, RTRE_FAIL
                                     row('u2', 'sift:x', np.eye(3)),                    # no ground truth -> blank
                                     row('u1', 'sift:x', np.eye(3), sq=(7, 6))])        # another square than the ground truth's -> blank
    out: pd.DataFrame = la.score_rows(df, table, 'pseudo')
    e: List[float] = list(out['gt_corner_err_px@pseudo'])
    assert abs(e[0] - 5.0) < 1e-9 and abs(e[1]) < 1e-9 and e[2] == np.inf and np.isnan(e[3]) and np.isnan(e[4]), e
    assert list(out['gt_ref@pseudo']) == ['full', 'loo', 'full', '', '']
    assert list(out['gt_rtre@pseudo'])[2] == la.RTRE_FAIL and np.isnan(list(out['gt_rtre@pseudo'])[3])
    assert np.allclose(la.to_common(_shift(1.0, 2.0), 'pre', 0, side), _shift(1.0, 2.0))
    h90: np.ndarray = la.to_common(np.eye(3), 'rot', 90, side)
    assert np.allclose(h90 @ la.back_map((side, side), 90), np.eye(3)), h90
    assert la.h_of_cols(pd.Series(cols)) is not None and la.h_of_cols(pd.Series({**cols, 'h22': np.nan})) is None
    assert not any('pose' in c for c in out.columns), list(out.columns)
    human_table: la.GtTable = la.GtTable({'u1': (full, (5, 6))}, {('u1', 'sift'): left}, frozenset({'u1'}))             # a human truth: no voter made it, every method is scored against it
    h_out: pd.DataFrame = la.score_rows(pd.DataFrame([row('u1', 'sift:x', _shift(1.0, 0.0))]), human_table, 'gt')
    assert list(h_out['gt_ref@gt']) == ['human'] and abs(float(h_out['gt_corner_err_px@gt'][0]) - 1.0) < 1e-9, h_out
    family: pd.DataFrame = la.score_rows(pd.DataFrame([row('u1', 'lgsift:x', _shift(2.0, 0.0)), row('u1', 'sift:x', _shift(2.0, 0.0))]), table, 'pseudo')
    assert la.SCORE_FAMILY == {'lgsift': 'sift'} and list(family['gt_ref@pseudo']) == ['loo', 'loo'] and np.allclose(family['gt_corner_err_px@pseudo'], 0.0), family      # lgsift is scored as sift
    return 'sources pseudo + human + gt; common frame; voter against leave-one-out; lgsift as sift; failed fit inf / RTRE_FAIL; no ground truth blank; human truth'


def t_la_i_human_landmarks_to_a_homography_and_pseudo_gt_files_load() -> str:
    """A landmark file of >= 4 pairs gives the least-squares H (fewer: None; a missing column stops); `pseudo_gt.csv` + `_loo.csv` load only the accepted rows."""
    with tempfile.TemporaryDirectory() as d:
        p: Path = Path(d) / 'S,1_3.csv'
        pts: np.ndarray = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
        pd.DataFrame({'photo_x': pts[:, 0], 'photo_y': pts[:, 1], 'slide_x': pts[:, 0] * 2 + 100, 'slide_y': pts[:, 1] * 2 + 200, 'labelled_at': 'x'}).to_csv(p, index=False)
        got: Optional[Tuple[np.ndarray, int, float]] = la.human_homography(p)
        assert got is not None and got[1] == 5 and got[2] < 1e-6 and np.allclose(got[0] / got[0][2, 2], [[2, 0, 100], [0, 2, 200], [0, 0, 1]], atol=1e-6)
        q: Path = Path(d) / 'S,1_4.csv'
        pd.DataFrame({'photo_x': pts[:3, 0], 'photo_y': pts[:3, 1], 'slide_x': pts[:3, 0], 'slide_y': pts[:3, 1]}).to_csv(q, index=False)
        assert la.human_homography(q) is None
        h: Dict[str, List[float]] = {f'h{i}{j}': [float(i == j)] * 2 for i in range(3) for j in range(3)}
        gt: pd.DataFrame = pd.DataFrame(dict(uid=['a', 'b'], status=['accepted', 'no-consensus'], sq_x=[1, 2], sq_y=[3, 4], photo_side=[64, 64], **h))
        loo: pd.DataFrame = pd.DataFrame(dict(uid=['a', 'a'], left_out=['sift', 'roma'], status=['accepted', 'not-validated'], **h))
        gt.to_csv(Path(d) / la.PSEUDO_GT_FILE, index=False)
        loo.to_csv(Path(d) / la.PSEUDO_GT_LOO_FILE, index=False)
        t: Optional[la.GtTable] = la.load_pseudo_gt(Path(d))
        assert t is not None and set(t.full) == {'a'} and t.full['a'][1] == (1, 3) and set(t.left) == {('a', 'sift')}
    return 'least-squares H of 5 pairs; 3 pairs -> None; pseudo files: accepted rows only'


def t_la_j_combined_gt_is_pseudo_where_accepted_else_human() -> str:
    """The `gt` source: a photo with an accepted pseudo H* and a landmark file takes the pseudo one (not marked human); a photo with only the landmark file is the human one
    (`gt_ref` = human); a photo with neither is not in it; None where neither source has data."""
    with tempfile.TemporaryDirectory() as d:
        out: Path = Path(d) / 'out'
        marks: Path = Path(d) / 'marks'
        out.mkdir()
        marks.mkdir()
        h: Dict[str, List[float]] = {f'h{i}{j}': [float(i == j)] * 2 for i in range(3) for j in range(3)}
        geo: Dict[str, List[Any]] = dict(uid=['S_1', 'S_2'], slide=['S', 'S'], index=[1, 2], status=['accepted', 'no-consensus'], sq_x=[0, 0], sq_y=[0, 0], photo_side=[64, 64],
                                          photo_h=[64, 64], photo_w=[64, 64], rot_true=[0, 0], frame_ds=[1.0, 1.0], frame_x0=[0.0, 0.0], frame_y0=[0.0, 0.0])
        pd.DataFrame(dict(**geo, **h)).to_csv(out / la.PSEUDO_GT_FILE, index=False)
        pd.DataFrame(dict(uid=['S_1'], left_out=['sift'], status=['accepted'], **{k: v[:1] for k, v in h.items()})).to_csv(out / la.PSEUDO_GT_LOO_FILE, index=False)
        pts: np.ndarray = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
        for i in (1, 2):                                                      # both photos have a landmark file
            pd.DataFrame({'photo_x': pts[:, 0], 'photo_y': pts[:, 1], 'slide_x': pts[:, 0], 'slide_y': pts[:, 1]}).to_csv(marks / f'S_{i}.csv', index=False)
        saved: str = la.HUMAN_DIR
        la.HUMAN_DIR = str(marks)
        try:
            table: Optional[la.GtTable] = la.load_combined_gt(out)
            assert table is not None and set(table.full) == {'S_1', 'S_2'} and table.human == frozenset({'S_2'}) and ('S_1', 'sift') in table.left
            assert la.load_combined_gt(Path(d) / 'nothing') is None
        finally:
            la.HUMAN_DIR = saved
    return 'gt = pseudo where accepted (also when a landmark file exists), else human; none without data'


_TESTS =[t for n, t in sorted(globals().items(), key=lambda kv: kv[0])
          if n.startswith('t_')]


def main() -> int:
    for fn in _TESTS:
        check(fn.__name__[4:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
