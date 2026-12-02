"""Test 1: the card's identities on synthetic scores (no GPU, no slide)."""
from __future__ import annotations

import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import Boot, mcnemar
from ExpAndVisualization.core.card.cells import ScoreCell
from ExpAndVisualization.core.card.negatives import KS, NEGATIVES, neg_table, weighted_stats
from ExpAndVisualization.core.card.stats import LATTICE_KS, STATS, derived, lattice_weights, per_query
from ExpAndVisualization.core.card.tables import (MARGIN_KS, TableSpec, contrast_table, decompose_table, did_table, margin_table, margin_terms, paired_table, population_table)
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
    queries: pd.DataFrame = pd.DataFrame({'qid': c.arrays['qid'], 'slide': [str(q).split('|')[0] for q in c.arrays['qid']], 'group': ['hard', 'easy'] * (Q // 2),
                                          'h_origin': 'gt', 'ncc': 0.9, 'in_val96': ''})
    pq: pd.DataFrame = per_query([c], 'realistic', queries)
    t: pd.DataFrame = decompose_table(pq, TableSpec('decompose', 'realistic'))
    diff: float = float((t['mean_log_z'] - t['mean_log_spread'] - t['mean_log_1mc']).abs().max())
    ck.close(diff, 0.0, 1e-9, 'decompose: mean log z = mean log spread + mean log(1 - consumed)')
    # population: three hand queries, the values equal the formulas and z = spread x (1 - consumed)
    mu: np.ndarray = np.array([0.1, 0.2, 0.3])
    sd: np.ndarray = np.array([0.1, 0.2, 0.1])
    sp: np.ndarray = np.array([0.5, 0.6, 0.4])
    tt: Dict[int, np.ndarray] = {1: np.array([3.0, 2.0, 4.0]), 30: np.array([1.0, 1.0, 1.0]), 100: np.array([0.0, 0.5, 1.0]), 300: np.array([-0.5, 0.0, 0.5])}
    hand: pd.DataFrame = pd.DataFrame({'row': 'f|m|a', 'recipe': 'realistic', 'group': 'hard', 'qid': ['q0', 'q1', 'q2'], 'slide': ['x', 'x', 'y'],
                                       'mu': mu, 'sd': sd, 's_pos': sp, 's_self': np.ones(3), 't1': tt[1], 't30': tt[30], 't100': tt[100], 't300': tt[300]})
    pop: pd.DataFrame = population_table(hand, TableSpec('population', 'realistic'))
    r: pd.Series = pop[pop['col'] == 'hard'].iloc[0]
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
    return pd.DataFrame({'qid': c.arrays['qid'], 'slide': [str(q).split('|')[0] for q in c.arrays['qid']], 'group': ['hard', 'easy'] * (Q // 2),
                         'h_origin': 'gt', 'ncc': 0.9, 'in_val96': ''})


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
    ck.ok(len(table) == 3 and bool(table['loss'].notna().all()), 'margin: a row a stratum for the source against wsi:raw')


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


if __name__ == '__main__':
    sys.exit(main())
