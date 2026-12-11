"""Test 1: the card's identities on synthetic scores (no GPU, no slide)."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import Boot, mcnemar
from ExpAndVisualization.core.card.cells import ScoreCell, TwinCell, keep_queries
from ExpAndVisualization.core.card.confusion import (BAND_QS, DRAW_SEED, DRAWS, EXAMPLE_MIN_TISSUE, FAMILY_MIN_KEYPOINTS, PLACES, SEEDED, SELECTIONS, TOP, CellPlaces,
                                                     Selection, confuser_band, confusers, outcomes_of, positive_points, score_dist, stratum_draws)
from ExpAndVisualization.core.card.offset import lattice_by_feature, offset_curve
from ExpAndVisualization.core.card.negatives import KS, NEGATIVE_SETS, NEGATIVES, NegativePart, NegativeRecipe, NegTable, block_negatives, neg_table, negative_parts, weighted_stats
from ExpAndVisualization.core.card.stats import LATTICE_KS, STATS, derived, lattice_weights, per_query
from ExpAndVisualization.core.card.tables import (ALL, MARGIN_KS, TableSpec, contrast_table, decompose_table, did_table, margin_table, margin_terms, merged, paired_table,
                                                 population_table, rank_table, table_name, true_place_table)
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.experiment import Experiment, tables_of
from ExpAndVisualization.tests.harness import Checks

N: int = 60
Q: int = 6
WEIGHT: float = 3.0


def synthetic() -> ScoreCell:
    rng: np.random.Generator = np.random.default_rng(1)
    a: Dict[str, np.ndarray] = {
        'qid': np.array([f's{i % 2}|{i}' for i in range(Q)]), 'sources': np.array(['a']), 'turn_sources': np.array(['a']), 'measures': np.array(['m']),
        's_pos': np.concatenate([rng.uniform(0.55, 0.7, (1, Q, 1, 1)), rng.uniform(0.0, 0.3, (1, Q, 1, 3))], axis=3).astype(np.float32),
        's_soft': rng.uniform(0.3, 0.6, (1, Q, 1, 2, 2)).astype(np.float16), 's_pool': rng.normal(0.1, 0.1, (1, Q, 1, N)).astype(np.float16),
        's_pool_wrong': rng.normal(0.05, 0.1, (1, Q, 1, 3, N)).astype(np.float16), 's_other_pos': rng.uniform(0, 0.3, (1, Q, 1, Q)).astype(np.float16),
        's_other_soft': rng.uniform(0, 0.3, (1, Q, 1, Q, 4)).astype(np.float16), 'valid': rng.uniform(size=(Q, N)) > 0.1,
        'other_valid': ~np.eye(Q, dtype=bool), 'weight': np.array(WEIGHT), 's_self': np.ones((1, Q), dtype=np.float32)}
    return ScoreCell('syn', 'cell', a, {'radii': [8, 16], 'dirs': 2, 'stride': 128})


def main() -> int:
    ck: Checks = Checks('card')
    c: ScoreCell = synthetic()
    rec = NEGATIVES['realistic']
    nt = neg_table(c, rec)
    stats: Dict[str, np.ndarray] = {}
    for fn in STATS.values():
        stats.update(fn(c, rec))
    # z = spread x (1 - consumed)
    ck.ok(bool(np.allclose(stats['z'], stats['spread'] * (1 - stats['consumed']), atol=1e-9)), 'z == spread x (1 - consumed)')
    # rank and the weighted mu / sd against the negatives written out one by one (the realistic sets: pool, pool_wrong, pos_wrong, other_pos, other_soft)
    a: Dict[str, np.ndarray] = c.arrays
    worst_rank: float = 0.0
    worst_mu: float = 0.0
    worst_sd: float = 0.0
    for q in range(Q):
        vals: List[float] = []
        ws: List[float] = []
        for k in range(N):
            if a['valid'][q, k]:
                vals += [float(a['s_pool'][0, q, 0, k])] + [float(a['s_pool_wrong'][0, q, 0, t, k]) for t in range(3)]
                ws += [WEIGHT] * 4
        vals += [float(a['s_pos'][0, q, 0, t]) for t in (1, 2, 3)]
        ws += [1.0] * 3
        for j in range(Q):
            if a['other_valid'][q, j]:
                vals += [float(a['s_other_pos'][0, q, 0, j])] + [float(a['s_other_soft'][0, q, 0, j, d]) for d in range(4)]
                ws += [1.0] * 5
        v: np.ndarray = np.repeat(np.array(vals), [int(w) for w in ws])        # weights are whole: expand to repeated samples
        s: float = float(a['s_pos'][0, q, 0, 0])
        worst_rank = max(worst_rank, abs(1 + float((v > s).sum()) - float(nt.rank[0, q, 0])))
        worst_mu = max(worst_mu, abs(float(v.mean()) - float(nt.mu[0, q, 0])))
        worst_sd = max(worst_sd, abs(float(v.std()) - float(nt.sd[0, q, 0])))
    ck.close(worst_rank, 0.0, 1e-9, 'rank against brute force')
    ck.close(worst_mu, 0.0, 1e-6, 'weighted mu against the expanded samples')
    ck.close(worst_sd, 0.0, 1e-6, 'weighted sd against the expanded samples')
    # weight 1: resolved at every K
    _, _, _, rk, tl = weighted_stats(np.array([[0.1, 0.2, 0.3, -np.inf]], dtype=np.float32), np.array([[1, 1, 1, 0]], dtype=np.float32), np.array([[0.25]]), (1, 2))
    ck.ok(float(rk[0, 0]) == 2.0 and float(tl[0, 0]) == np.float32(0.3) and float(tl[0, 1]) == np.float32(0.2), 'weighted_stats: rank 2 and the tails of a hand example')
    c1: ScoreCell = synthetic()
    c1.arrays['weight'] = np.array(1.0)
    ck.ok(bool(np.all(STATS['core'](c1, rec)['resolved1'] == 1.0)), 'weight 1: resolved@K is true for every query')
    # McNemar by hand: b=3, c=0 -> 2 x 1 / 8; b=5, c=1 -> 2 x 7 / 64
    ck.close(mcnemar(3, 0), 0.25, 1e-12, 'mcnemar(3, 0)')
    ck.close(mcnemar(5, 1), 0.21875, 1e-12, 'mcnemar(5, 1)')
    ck.close(mcnemar(0, 0), 1.0, 1e-12, 'mcnemar(0, 0)')
    # the bootstrap is reproducible
    units: np.ndarray = np.array(['x', 'y', 'z'] * 5)
    x: np.ndarray = np.arange(15, dtype=np.float64)
    ck.ok(Boot(units).interval(x, np.ones(15)) == Boot(units).interval(x, np.ones(15)), 'Boot: the same seed, the same interval')
    # decompose: the two terms add up to mean log z
    queries: pd.DataFrame = pd.DataFrame({'qid': c.arrays['qid'], 'slide': [str(q).split('|')[0] for q in c.arrays['qid']],
                                          'h_origin': 'gt', 'ncc': 0.9, 'in_val96': '', 'qweight': 1.0})
    pq: pd.DataFrame = per_query([c], 'realistic', queries)
    t: pd.DataFrame = decompose_table(pq, TableSpec('decompose', 'realistic'))
    diff: float = float((t['mean_log_z'] - t['mean_log_spread'] - t['mean_log_1mc']).abs().max())
    ck.close(diff, 0.0, 1e-9, 'decompose: mean log z = mean log spread + mean log(1 - consumed)')
    # population: three hand queries, the values equal the formulas and z = spread x (1 - consumed)
    mu: np.ndarray = np.array([0.1, 0.2, 0.3])
    sd: np.ndarray = np.array([0.1, 0.2, 0.1])
    sp: np.ndarray = np.array([0.5, 0.6, 0.4])
    tt: Dict[int, np.ndarray] = {1: np.array([3.0, 2.0, 4.0]), 30: np.array([1.0, 1.0, 1.0]), 100: np.array([0.0, 0.5, 1.0]), 300: np.array([-0.5, 0.0, 0.5])}
    hand: pd.DataFrame = pd.DataFrame({'row': 'f|m|a', 'recipe': 'realistic', 'qid': ['q0', 'q1', 'q2'], 'slide': ['x', 'x', 'y'],
                                       'mu': mu, 'sd': sd, 's_pos': sp, 's_self': np.ones(3), 't1': tt[1], 't30': tt[30], 't100': tt[100], 't300': tt[300],
                                       'qweight': np.ones(3)})
    pop: pd.DataFrame = population_table(hand, TableSpec('population', 'realistic'))
    r: pd.Series = pop[pop['col'] == ALL].iloc[0]
    d_: float = float(sd.mean())
    a_: float = float((sp - mu).mean())
    h_: float = float((1.0 - mu).mean())
    l_: float = float((1.0 - sp).mean())
    ck.close(float(r['z']), a_ / d_, 1e-12, 'population: z = A / D')
    ck.close(float(r['spread']), h_ / d_, 1e-12, 'population: spread = H / D')
    ck.close(float(r['consumed']), l_ / h_, 1e-12, 'population: consumed = L / H')
    ck.close(float(r['z']), float(r['spread']) * (1.0 - float(r['consumed'])), 1e-9, 'population: z = spread x (1 - consumed)')
    ck.close(float(r['spread_x_1mc']), float(r['z']), 1e-9, 'population: the spread_x_1mc column equals z')
    for k in KS:
        t_pop: float = float(((mu + tt[k] * sd) - mu).mean()) / d_
        ck.close(float(r[f't{k}']), t_pop, 1e-12, f'population: t{k} = T_K / D')
        ck.close(float(r[f'e{k}']), a_ / d_ - t_pop, 1e-12, f'population: e{k} = z - t{k}')
        ck.close(float(r[f'e{k}']), float(r['spread']) * (1.0 - float(r['consumed'])) - float(r[f't{k}']), 1e-9, f'population: e{k} = spread x (1 - consumed) - t{k}')
    turns(ck)
    lattice(ck)
    margin(ck)
    contrast(ck)
    confusion(ck)
    example_choice(ck)
    family_choice(ck)
    offset(ck)
    weights(ck)
    true_place(ck)
    names(ck)
    reported_queries(ck)
    return ck.finish()


def two_sources() -> ScoreCell:
    """The synthetic file with a second source 'b' that is NOT a turn source (and a `wsi:raw` that is, for the margin)."""
    c: ScoreCell = synthetic()
    a: Dict[str, np.ndarray] = {k: v for k, v in c.arrays.items()}
    a['sources'] = np.array(['a', 'b'])
    a['s_pos'] = np.concatenate([a['s_pos'], a['s_pos'] * 0.5], axis=2)
    a['s_soft'] = np.concatenate([a['s_soft'], a['s_soft']], axis=2)
    a['s_pool'] = np.concatenate([a['s_pool'], a['s_pool']], axis=2)
    a['s_other_pos'] = np.concatenate([a['s_other_pos'], a['s_other_pos']], axis=2)
    a['s_other_soft'] = np.concatenate([a['s_other_soft'], a['s_other_soft']], axis=2)
    return ScoreCell('syn', 'cell', a, c.meta)


def synthetic_queries(c: ScoreCell) -> pd.DataFrame:
    return pd.DataFrame({'qid': c.arrays['qid'], 'slide': [str(q).split('|')[0] for q in c.arrays['qid']],
                         'h_origin': 'gt', 'ncc': 0.9, 'in_val96': '', 'qweight': 1.0})


def turns(ck: Checks) -> None:
    """realistic: a source that is not a turn source has no rows; turn-known: it has; a table that names it raises."""
    c: ScoreCell = two_sources()
    qs: pd.DataFrame = synthetic_queries(c)
    real: pd.DataFrame = per_query([c], 'realistic', qs)
    known: pd.DataFrame = per_query([c], 'turn-known', qs)
    ck.ok(set(real['source']) == {'a'}, 'realistic: the source that is not a turn source has no rows')
    ck.ok(set(known['source']) == {'a', 'b'}, 'turn-known: both sources have rows')
    raised: bool = False
    try:
        paired_table(real, TableSpec('paired', 'realistic', pair=('syn|m|a', 'syn|m|b')))
    except ValueError:
        raised = True
    ck.ok(raised, 'a paired table that names a row without statistics raises')


def lattice(ck: Checks) -> None:
    """hit<K>_lattice equals hit<K> when every soft positive ranks as the centre; the lattice weights add to 1."""
    c: ScoreCell = synthetic()
    pos16: np.ndarray = c.arrays['s_pos'].astype(np.float16).astype(np.float32)
    c.arrays['s_pos'] = pos16
    c.arrays['s_soft'] = np.broadcast_to(pos16[..., :1, None], c.arrays['s_soft'].shape).astype(np.float16).copy()
    rec = NEGATIVES['realistic']
    core: Dict[str, np.ndarray] = STATS['core'](c, rec)
    hits: Dict[str, np.ndarray] = STATS['lattice_hit'](c, rec)
    for k in LATTICE_KS:
        ck.ok(bool(np.allclose(hits[f'hit{k}_lattice'], core[f'hit{k}'], equal_nan=True)), f'hit{k}_lattice equals hit{k} when every soft positive ranks as the centre')
    ck.close(float(lattice_weights((16, 32, 64, 96, 128, 256), 128).sum()), 1.0, 1e-12, 'the lattice weights add to 1 (fov radii and stride)')


def margin(ck: Checks) -> None:
    """base - loss - tail = e_K (z - t_K) on every query, K = 30, 100."""
    c: ScoreCell = two_sources()
    c.arrays['sources'] = np.array(['a', 'wsi:raw'])
    c.arrays['turn_sources'] = np.array(['a', 'wsi:raw'])
    c.arrays['s_pool_wrong'] = np.concatenate([c.arrays['s_pool_wrong'], c.arrays['s_pool_wrong']], axis=2)
    pq: pd.DataFrame = derived(per_query([c], 'realistic', synthetic_queries(c)))
    fa: pd.DataFrame = pq[pq['source'] == 'a'].set_index('qid')
    fb: pd.DataFrame = pq[pq['source'] == 'wsi:raw'].set_index('qid').loc[fa.index]
    for k in MARGIN_KS:
        t: Dict[str, np.ndarray] = margin_terms(fa, fb, k)
        ck.close(float(np.nanmax(np.abs(t['base'] - t['loss'] - t['tail'] - (fa['z'] - fa[f't{k}']).to_numpy()))), 0.0, 1e-9, f'margin: base - loss - tail = z - t{k}')
    table: pd.DataFrame = margin_table(pq, TableSpec('margin', 'realistic'))
    ck.ok(len(table) == 1 and bool(table['loss'].notna().all()), 'margin: one row (all) for the source against wsi:raw')


def contrast(ck: Checks) -> None:
    """A contrast with signs (1, -1, -1, 1) is the did table's value."""
    c: ScoreCell = two_sources()
    c.arrays['turn_sources'] = np.array(['a', 'b'])
    c.arrays['s_pool_wrong'] = np.concatenate([c.arrays['s_pool_wrong'], c.arrays['s_pool_wrong']], axis=2)
    pq: pd.DataFrame = per_query([c], 'realistic', synthetic_queries(c))
    ids: Tuple[str, ...] = ('syn|m|a', 'syn|m|b', 'syn|m|b', 'syn|m|a')
    d: pd.DataFrame = did_table(pq, TableSpec('did', 'realistic', pair=ids))
    k: pd.DataFrame = contrast_table(pq, TableSpec('contrast', 'realistic', pair=ids, signs=(1.0, -1.0, -1.0, 1.0)))
    ck.close(float(np.nanmax(np.abs(d['did_hit30'].to_numpy() - k['contrast_hit30'].to_numpy()))), 0.0, 1e-12, 'did = contrast with signs 1, -1, -1, 1')


def synthetic_places(c: ScoreCell, same_place_px: float) -> CellPlaces:
    """Hand places of the synthetic file: pool tile n at (2n, 2n + 1), query q's true place at (2000q, 2000q + 1000), no soft shift, every query all tissue."""
    return CellPlaces('cell', c.arrays['qid'].astype(str), np.ones(Q), np.ones(Q), np.arange(Q * 2, dtype=np.float64).reshape(Q, 2) * 1000.0,
                      np.arange(N * 2, dtype=np.float64).reshape(N, 2), np.zeros((Q, 2, 2, 2), dtype=np.int16), same_place_px,
                      np.array([str(q).split('|')[0] for q in c.arrays['qid']]), np.arange(Q, dtype=np.int64))


def unread(cell: str, qi: int) -> int:
    """The `Content` of a selection that reads no pixels."""
    raise AssertionError(f'{cell}, query {qi}: its pixels were asked for')


def confusion(ck: Checks) -> None:
    """The labelled parts are the negatives; every negative set has a place; the weighted true place gives R@100_lattice; the shares add to 1; the examples' confusers."""
    c: ScoreCell = synthetic()
    rows: np.ndarray = np.arange(Q)
    name: str
    for name in ('realistic', 'turn-known'):
        parts: List[NegativePart] = negative_parts(c, NEGATIVES[name], 0, 0, rows)
        vals: np.ndarray
        w: np.ndarray
        vals, w = block_negatives(c, NEGATIVES[name], 0, 0, rows)
        ck.ok(np.array_equal(np.concatenate([p[1] for p in parts], axis=1), vals) and np.array_equal(np.concatenate([p[2] for p in parts], axis=1), w),
              f'negative_parts concatenated = block_negatives ({name})')
    ck.ok(set(PLACES) == set(NEGATIVE_SETS), 'every negative set has a place and no place lacks a set')
    # soft positives low enough that some of them rank below 100 (the plain synthetic file's all rank within it, which would make the identity trivial)
    low: ScoreCell = synthetic()
    low.arrays['s_soft'] = np.random.default_rng(2).uniform(0.0, 0.4, low.arrays['s_soft'].shape).astype(np.float16)
    rec: NegativeRecipe = NEGATIVES['realistic']
    want: np.ndarray = STATS['lattice_hit'](low, rec)['hit100_lattice'][0, :, 0]
    worst_mass: float = 0.0
    worst_hit: float = 0.0
    q: int
    for q in range(Q):
        pv: np.ndarray
        pw: np.ndarray
        pv, pw = positive_points(low, 0, 0, q)
        vals, w = block_negatives(low, rec, 0, 0, np.array([q]))
        rank: np.ndarray = weighted_stats(vals, w, pv[None, :], KS)[3][0]
        worst_mass = max(worst_mass, abs(float(pw.sum()) - 1.0))
        worst_hit = max(worst_hit, abs(float((pw * (rank <= 100)).sum()) - float(want[q])))
    ck.close(worst_mass, 0.0, 1e-9, 'positive_points: the masses add to 1')
    ck.close(worst_hit, 0.0, 1e-9, 'positive_points: the mass ranked within 100 = hit100_lattice')
    ck.ok(bool(((want > 1e-9) & (want < 1.0 - 1e-9)).any()), 'positive_points: the identity is checked on a query with a share strictly between 0 and 1')
    places: Dict[str, CellPlaces] = {'cell': synthetic_places(c, 1.0)}
    dist: pd.DataFrame = score_dist([c], places, [('realistic', 'syn|m|a'), ('turn-known', 'syn|m|a')])
    sums: pd.Series = dist.groupby(['row', 'recipe', 'kind'])['share'].sum()
    ck.ok(len(sums) == 4 and bool(np.allclose(sums.to_numpy(), 1.0, rtol=0.0, atol=1e-9)), 'score_dist: the shares of every (row, recipe, kind) add to 1')
    got: pd.DataFrame = confusers([c], places, 'realistic', ('syn|m|a',), unread)
    nt: NegTable = neg_table(c, rec)
    qids: List[str] = [str(s) for s in c.arrays['qid']]
    truth: pd.DataFrame = got[got['slot'] == 0]
    ck.ok(len(truth) > 0 and all(float(r['rank']) == float(nt.rank[0, qids.index(r['qid']), 0]) for _, r in truth.iterrows()), 'confusers: the true place has the card\'s rank')
    falling: bool = True
    qid: str
    for qid in truth['qid']:
        zs: np.ndarray = got[(got['qid'] == qid) & (got['slot'] > 0)].sort_values('slot')['z'].to_numpy(dtype=np.float64)
        falling = falling and len(zs) == TOP and bool(np.all(np.diff(zs) <= 0.0))
    ck.ok(falling, f'confusers: {TOP} confusers a query, z falling with the slot')
    ck.ok(set(got['chosen']) == {SEEDED}, 'confusers: every query is a seeded draw')
    tissue: np.ndarray = np.array([1.0, 0.5, EXAMPLE_MIN_TISSUE, EXAMPLE_MIN_TISSUE - 0.01, 1.0, 0.0])     # 3 queries pass, fewer than DRAWS a stratum: all are drawn
    thin: pd.DataFrame = confusers([c], {'cell': dataclasses.replace(places['cell'], tissue=tissue)}, 'realistic', ('syn|m|a',), unread)
    ck.ok(set(thin['qid']) == {qids[0], qids[2], qids[4]}, 'confusers: no query below EXAMPLE_MIN_TISSUE is an example, one at it is')
    ck.ok(int(thin.drop_duplicates('outcome')['stratum_n'].sum()) == 3, 'confusers: stratum_n counts the queries that pass the tissue share')
    pl: CellPlaces = places['cell']
    ck.ok(PLACES['pool_wrong'](pl, 0, 2 * N + 5) == (float(pl.pool_tl[5, 0]), float(pl.pool_tl[5, 1]), 3), 'place pool_wrong: index 2N + 5 is pool tile 5, turn 3')
    shifted: CellPlaces = synthetic_places(c, 1.0)
    shifted.soft[1, 1, 1] = (7, 9)
    i: int = 1 * (2 * 2) + 3              # query 1, ring 1, direction 1 (R = D = 2)
    ck.ok(PLACES['other_soft'](shifted, 0, i) == (float(shifted.query_tl[1, 0]) + 7.0, float(shifted.query_tl[1, 1]) + 9.0, 0), 'place other_soft: query 1, ring 1, direction 1')


def example_choice(ck: Checks) -> None:
    """Every stratum is the seeded draw of DRAWS over the qids in order, with the outcome's number in `outcomes_of`, all of it when it has fewer; the strata are listed as
    `outcomes_of` enumerates them."""
    qids: np.ndarray = np.array(['q3', 'q1', 'q5', 'a2', 'a0', 'a5', 'a1', 'a4', 'a3'])
    outcomes: Dict[str, np.ndarray] = {'g': np.array([False] * 3 + [True] * 6), 'l': np.ones(len(qids), dtype=bool)}
    got: List[Tuple[Tuple[bool, ...], int, List[int]]] = stratum_draws(outcomes, qids, np.full(len(qids), np.nan), 2)
    by: Dict[Tuple[bool, ...], Tuple[int, List[str]]] = {o: (n, [str(qids[i]) for i in drawn]) for o, n, drawn in got}
    oi: int = outcomes_of(2).index((True, True))
    want: List[str] = [f'a{i}' for i in np.random.default_rng([DRAW_SEED, oi]).choice(6, size=DRAWS, replace=False)]
    ck.ok(DRAWS == 4 and by[(True, True)] == (6, want), 'examples: 4 queries a stratum, the seeded draw, numbered as outcomes_of enumerates it')
    ck.ok(by[(False, True)][0] == 3 and sorted(by[(False, True)][1]) == ['q1', 'q3', 'q5'], 'examples: a stratum smaller than DRAWS gives all of it')
    ck.ok([o for o, _, _ in got] == outcomes_of(2), 'examples: every outcome once, as outcomes_of enumerates them')


def family_choice(ck: Checks) -> None:
    """one-finds-the-other: only the queries exactly one row finds are read; those below FAMILY_MIN_KEYPOINTS are left out; the rest come with the most keypoints first,
    whatever their tissue share."""
    selection: Selection = SELECTIONS['one-finds-the-other']
    qids: np.ndarray = np.array(['q0', 'q1', 'q2', 'q3'])
    hit: np.ndarray = np.array([[True, False], [True, False], [True, False], [True, True]])
    counts: Dict[int, int] = {0: FAMILY_MIN_KEYPOINTS, 1: FAMILY_MIN_KEYPOINTS - 1, 2: FAMILY_MIN_KEYPOINTS + 50}     # query 3 (both find) has none: reading it raises
    passed: np.ndarray
    keypoints: np.ndarray
    passed, keypoints = selection.qualify(hit, np.zeros(len(qids)), counts.__getitem__)
    ck.ok(passed.tolist() == [True, False, True, False], 'families: eligible = exactly one finds and at least FAMILY_MIN_KEYPOINTS keypoints, no tissue share asked')
    outcomes: Dict[str, np.ndarray] = {'g': hit[passed, 0], 'l': hit[passed, 1]}
    got: List[Tuple[Tuple[bool, ...], int, List[int]]] = stratum_draws(outcomes, qids[passed], keypoints[passed], 2, selection)
    by: Dict[Tuple[bool, ...], Tuple[int, List[str]]] = {o: (n, [str(qids[passed][i]) for i in drawn]) for o, n, drawn in got}
    ck.ok(by[(True, False)] == (2, ['q2', 'q0']), 'families: the query below the threshold is not shown, the others from the most keypoints down')
    ck.ok(by[(False, True)] == (0, []), 'families: a stratum without a query draws none')


def offset(ck: Checks) -> None:
    """Σ p · share = R@100_lattice of the rank table, share at 0 = R@100; the band's quantiles on a hand histogram; one lattice a feature."""
    c: ScoreCell = synthetic()
    c.arrays['s_soft'] = np.random.default_rng(2).uniform(0.0, 0.4, c.arrays['s_soft'].shape).astype(np.float16)    # some soft positives below rank 100 (as `confusion`)
    qs: pd.DataFrame = synthetic_queries(c)
    pq: pd.DataFrame = pd.concat([per_query([c], r, qs) for r in ('realistic', 'turn-known')], ignore_index=True)
    wanted: List[Tuple[str, str]] = [('realistic', 'syn|m|a'), ('turn-known', 'syn|m|a')]
    band: pd.DataFrame = confuser_band(score_dist([c], {'cell': synthetic_places(c, 1.0)}, wanted), BAND_QS)
    got: pd.DataFrame = offset_curve(pq, band, wanted, lattice_by_feature([c]))
    worst_lat: float = 0.0
    worst_centre: float = 0.0
    recipe: str
    for recipe in ('realistic', 'turn-known'):
        rk: pd.DataFrame = rank_table(pq, TableSpec('rank', recipe))
        g: pd.DataFrame = got[got['recipe'] == recipe]
        r: pd.Series = rk[(rk['row'] == 'syn|m|a') & (rk['col'] == ALL)].iloc[0]
        worst_lat = max(worst_lat, abs(float(g['lattice_sum'].iloc[0]) - float(r['R@100_lattice'])))
        worst_lat = max(worst_lat, abs(float(g['R_lattice'].iloc[0]) - float(r['R@100_lattice'])))
        if int(g['n_rank'].iloc[0]) == int(g['n_queries'].iloc[0]):
            worst_centre = max(worst_centre, abs(float(g[g['offset'] == 0]['share'].iloc[0]) - float(r['R@100'])))
    ck.close(worst_lat, 0.0, 1e-12, 'offset: Σ p · share = R@100_lattice of the rank table')
    ck.close(worst_centre, 0.0, 1e-12, 'offset: the share at offset 0 = R@100 of the rank table')
    ck.ok(bool(((got['share'] > 1e-9) & (got['share'] < 1 - 1e-9)).any()), 'offset: some share strictly between 0 and 1 (the identity is not trivial)')
    ck.ok(len(got) == 2 * 3 and bool(got['band_lo'].notna().all()), 'offset: 2 recipes x 3 offsets, each with a band')   # synthetic radii (8, 16)
    hand: pd.DataFrame = pd.DataFrame({'row': 'r', 'recipe': 'x', 'kind': 'confuser', 'bin_lo': [0.0, 1.0], 'bin_hi': [1.0, 2.0], 'share': [0.5, 0.5]})
    hb: pd.Series = confuser_band(hand, (0.25, 0.5, 0.75)).iloc[0]
    ck.ok((float(hb['band_lo']), float(hb['band_mid']), float(hb['band_hi'])) == (0.5, 1.0, 1.5), 'confuser_band: linear quantiles of a hand histogram')
    other: ScoreCell = ScoreCell('syn', 'cell2', c.arrays, {**c.meta, 'stride': 64})
    raised: bool = False
    try:
        lattice_by_feature([c, other])
    except ValueError:
        raised = True
    ck.ok(raised, 'lattice_by_feature: two files of one feature with different lattices raise')


def weights(ck: Checks) -> None:
    """A query's weight counts: score_dist's share is the weighted mean of the queries' own shares; a frame whose every query appears twice at weight 0.5 gives the rank
    table's R@100_lattice and the offset curves of the same frame at weight 1."""
    c: ScoreCell = synthetic()
    c.arrays['s_soft'] = np.random.default_rng(2).uniform(0.0, 0.4, c.arrays['s_soft'].shape).astype(np.float16)
    wanted: List[Tuple[str, str]] = [('realistic', 'syn|m|a')]
    kept: List[int] = [0, 2, 4]                              # the queries that weigh; the others weigh 0

    def shares(w: np.ndarray) -> np.ndarray:
        pl: CellPlaces = dataclasses.replace(synthetic_places(c, 1.0), weight=w)
        d: pd.DataFrame = score_dist([c], {'cell': pl}, wanted)
        return d.sort_values(['kind', 'bin_lo'])['share'].to_numpy(np.float64)

    w: np.ndarray = np.array([0.5, 0.0, 2.0, 0.0, 1.5, 0.0])
    own: Dict[int, np.ndarray] = {}
    q: int
    for q in kept:
        one: np.ndarray = np.zeros(Q)
        one[q] = 1.0                                          # the population is this query alone
        own[q] = shares(one)
    expect: np.ndarray = sum(w[q] * own[q] for q in kept) / sum(w[q] for q in kept)
    ck.close(float(np.abs(shares(w) - expect).max()), 0.0, 1e-12, 'score_dist: the share is the weighted mean of the queries\' own shares')
    qs: pd.DataFrame = synthetic_queries(c)
    pq: pd.DataFrame = pd.concat([per_query([c], r, qs) for r in ('realistic', 'turn-known')], ignore_index=True)
    twice: pd.DataFrame = pq.copy()
    twice['qid'] = twice['qid'] + '#2'
    twice = pd.concat([pq, twice], ignore_index=True)
    twice['qweight'] = 0.5
    recipe: str
    for recipe in ('realistic', 'turn-known'):
        one_rank: pd.DataFrame = rank_table(pq, TableSpec('rank', recipe))
        two_rank: pd.DataFrame = rank_table(twice, TableSpec('rank', recipe))
        ck.close(float(np.nanmax(np.abs(one_rank['R@100_lattice'].to_numpy(np.float64) - two_rank['R@100_lattice'].to_numpy(np.float64)))), 0.0, 1e-12,
                 f'rank table [{recipe}]: two queries of weight 0.5 = one of weight 1 (R@100_lattice)')
    band: pd.DataFrame = confuser_band(score_dist([c], {'cell': synthetic_places(c, 1.0)}, [('realistic', 'syn|m|a'), ('turn-known', 'syn|m|a')]), BAND_QS)
    both: List[Tuple[str, str]] = [('realistic', 'syn|m|a'), ('turn-known', 'syn|m|a')]
    one_curve: pd.DataFrame = offset_curve(pq, band, both, lattice_by_feature([c]))
    two_curve: pd.DataFrame = offset_curve(twice, band, both, lattice_by_feature([c]))
    worst: float = max(float(np.nanmax(np.abs(one_curve[col].to_numpy(np.float64) - two_curve[col].to_numpy(np.float64)))) for col in ('z', 'share'))
    ck.close(worst, 0.0, 1e-12, 'offset_curve: two queries of weight 0.5 = one of weight 1 (z, share)')


def true_place(ck: Checks) -> None:
    """true_place on a synthetic per-query frame: 4 slides x 5 queries; rows ref, same (= ref), far (ref + 0.5)."""
    rng: np.random.Generator = np.random.default_rng(3)
    q: List[str] = [f's{i % 4}|{i}' for i in range(20)]
    slides: List[str] = [f's{i % 4}' for i in range(20)]
    base: np.ndarray = rng.uniform(0.3, 0.45, 20)
    frames: List[pd.DataFrame] = [pd.DataFrame({'row': f'f|m|{name}', 'recipe': 'realistic', 'qid': q, 's_pos': base + shift, 'slide': slides, 'qweight': 1.0})
                                  for name, shift in (('ref', 0.0), ('same', 0.0), ('far', 0.5))]
    t: pd.DataFrame = true_place_table(pd.concat(frames, ignore_index=True), TableSpec('true_place', 'realistic', pair=('f|m|ref',)))
    by: pd.DataFrame = t[t['col'] == ALL].set_index('row')
    ck.close(by.loc['f|m|same', 'overlap'], 1.0, 1e-12, 'true_place: a row equal to the reference overlaps it fully')
    ck.close(by.loc['f|m|far', 'overlap'], 0.0, 1e-12, 'true_place: a row 0.5 above the reference does not overlap it')
    ck.close(by.loc['f|m|far', 'd_mean'], 0.5, 1e-9, 'true_place: d = row - reference')
    ck.close(by.loc['f|m|ref', 'mean'], float(base.mean()), 1e-9, 'true_place: the mean of s_pos')
    ck.ok(bool(by.loc['f|m|ref', 'mean_lo'] <= by.loc['f|m|ref', 'mean'] <= by.loc['f|m|ref', 'mean_hi']), 'true_place: the interval holds the mean')
    ck.ok(bool(np.isnan(by.loc['f|m|ref', 'overlap'])), 'true_place: no overlap on the reference itself')
    ck.ok(bool(by.loc['f|m|same', 'overlap_lo'] <= 1.0 + 1e-12 and by.loc['f|m|far', 'overlap_hi'] <= 1e-12), 'true_place: the overlap intervals')


def names(ck: Checks) -> None:
    """The table name (`table_name`), the merge of the frames of one name (`merged`) and the table groups of an experiment (`tables_of`)."""
    ck.ok(table_name('paired', 'realistic') == 'paired [realistic]', 'table_name: <table> [<recipe>]')
    ck.ok(table_name('shift', 'realistic', 'z') == 'shift [realistic, z]', 'table_name: <table> [<recipe>, <tag>]')
    a: pd.DataFrame = pd.DataFrame({'row': ['r1', 'r1'], 'col': ['all', 's=x'], 'v': [1.0, 2.0]})
    b: pd.DataFrame = pd.DataFrame({'row': ['r2'], 'col': ['all'], 'v': [3.0]})
    empty: pd.DataFrame = pd.DataFrame({'row': [], 'col': [], 'v': []})
    out: List[Tuple[str, pd.DataFrame]] = merged([('t [x]', a), ('u [x]', empty), ('t [x]', b)])
    ck.ok([n for n, _ in out] == ['t [x]'], 'merged: two frames of one name are one table; an empty frame is left out')
    ck.ok(len(out[0][1]) == len(a) + len(b) and list(out[0][1]['row']) == ['r1', 'r1', 'r2'], 'merged: the rows add up, in the order given')
    other: List[Tuple[str, pd.DataFrame]] = merged([('v [x]', a), ('t [x]', b)])
    ck.ok([n for n, _ in other] == ['v [x]', 't [x]'] and other[0][1] is a and other[1][1] is b, 'merged: other names are left as they are, in order')
    raised_columns: bool = False
    try:
        merged([('t [x]', a), ('t [x]', b.assign(w=1.0))])
    except ValueError:
        raised_columns = True
    ck.ok(raised_columns, 'merged: one name with other columns raises')
    raised_line: bool = False
    try:
        merged([('t [x]', a), ('t [x]', a)])
    except ValueError:
        raised_line = True
    ck.ok(raised_line, 'merged: one name with the same (row, col) twice raises')
    t0: TableSpec = TableSpec('rank', 'realistic')
    t1: TableSpec = TableSpec('rank', 'turn-known')
    t2: TableSpec = TableSpec('paired', 'realistic', pair=('a', 'b'))
    exp: Experiment = Experiment('syn', 'q', 'set', (), (), (), ('realistic',), (t0,), (), more_tables=(('g1', (t1,)), ('g2', (t2,))))
    ck.ok(tables_of(exp, ()) == (t0,), 'tables_of: no group asked = the always-made tables')
    ck.ok(tables_of(exp, ('g2',)) == (t0, t2), 'tables_of: one group asked')
    ck.ok(tables_of(exp, ('all',)) == (t0, t1, t2), 'tables_of: all = every group, in the experiment\'s order')
    ck.ok(tables_of(exp, ('nope',)) == (t0,), 'tables_of: a name that is no group of the experiment is not an error')


def reported_queries(ck: Checks) -> None:
    """A query whose photo scale is below MIN_LEVEL_SCALE leaves the reported set (queries, soft) and every query axis of the score and twin cells alike."""
    c: ScoreCell = synthetic()
    bad: int = 2
    queries: pd.DataFrame = synthetic_queries(c).assign(cell='cell', s=[0.45 if q == bad else 0.89 for q in range(Q)])
    soft: np.ndarray = np.arange(Q * 2 * 2 * 2, dtype=np.int16).reshape(Q, 2, 2, 2)
    whole: EvalSet = EvalSet(Path('syn'), {'set_id': 'syn', 'config': {}}, queries, soft)
    es: EvalSet = whole.reported()
    left: List[str] = [str(s) for q, s in enumerate(c.arrays['qid']) if q != bad]
    ck.ok(list(es.queries['qid']) == left and list(es.queries.index) == list(range(Q - 1)), 'reported: the query below MIN_LEVEL_SCALE is left out, the index is reset')
    ck.ok(np.array_equal(es.soft, np.delete(soft, bad, axis=0)), 'reported: soft loses the same query')
    ck.ok(np.array_equal(es.rows_of('cell'), np.arange(Q - 1)), 'reported: rows_of is in step with the filtered queries')
    ck.ok(len(whole.queries) == Q and len(whole.soft) == Q, 'reported: the whole set is unchanged')
    got: ScoreCell = keep_queries([c], es.qids)[0]
    axes: Dict[str, Tuple[int, ...]] = {'qid': (0,), 'valid': (0,), 'other_valid': (0, 1), 's_self': (1,), 's_pos': (1,), 's_soft': (1,), 's_pool': (1,), 's_pool_wrong': (1,),
                                        's_other_pos': (1, 3), 's_other_soft': (1, 3)}
    name: str
    for name, whole_array in c.arrays.items():
        want: np.ndarray = whole_array
        axis: int
        for axis in axes.get(name, ()):
            want = np.delete(want, bad, axis=axis)
        ck.ok(np.array_equal(got.arrays[name], want), f'keep_queries: {name} loses the same query on every query axis')
    ck.ok(list(got.arrays['qid'][es.rows_of('cell')]) == list(es.queries['qid']), 'keep_queries: the cell and the reported set hold the same queries in the same order')
    pq: pd.DataFrame = per_query([got], 'realistic', es.queries)
    ck.ok(list(pq['qid']) == left, 'keep_queries: the card reads the filtered cell')
    s_twin: np.ndarray = np.arange(Q * 4, dtype=np.float32).reshape(1, Q, 2, 2)
    twin: TwinCell = TwinCell('syn', 'cell', {'measures': np.array(['m']), 'qid': c.arrays['qid'], 'sources_g0': np.array(['a', 'b']), 's_twin_g0': s_twin},
                              {'groups': [['a', 'b']]})
    kept: TwinCell = keep_queries([twin], es.qids)[0]
    ck.ok(kept.qids == left and np.array_equal(kept.twin(0), np.delete(s_twin, bad, axis=1)) and kept.sources_of(0) == ['a', 'b'],
          'keep_queries: a twin cell loses the same query, its sources stay')
    ck.ok(keep_queries([c], frozenset()) == [], 'keep_queries: a cell without a query left is not in the list')


if __name__ == '__main__':
    sys.exit(main())
