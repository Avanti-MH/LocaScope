"""Test: the leave-one-family-out `outside` statistic on synthetic twin scores, and the paired differences of the gap plane on synthetic gap frames (no GPU, no slide)."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.tables import TableSpec
from ExpAndVisualization.domaingap_analysis.common.outside import (DRAWS, GAP_MAIN, GAP_TERMS, GROUP_H, NULL_PREFIX, NULL_RATE, Roles, cosine_distance, gap_pair, gap_row,
                                                                   outside_values, pair_col, roles_of)
from ExpAndVisualization.tests.harness import Checks

N_QUERIES: int = 40
REF: str = 'fm:ref'                       # the name of the reference feature in the pair columns


def gram_trial(rng: np.random.Generator, photo_out: bool) -> Dict[str, float]:
    """The H group's twin scores of unit vectors in 64 dimensions: the sources scatter around the WSI vector in coordinates 0..31; the photo is one more draw of the same
    scatter (the null) or sits far along coordinate 63 (outside)."""
    sources: List[str] = list(GROUP_H)
    w: np.ndarray = np.zeros(64)
    w[32] = 1.0
    x: np.ndarray = np.zeros((len(sources), 64))
    for i, s in enumerate(sources):
        noise: np.ndarray = np.zeros(64)
        noise[:32] = rng.normal(0.0, 0.3, 32)
        x[i] = w if s == 'wsi:raw' else w + noise
        if s == 'photo:H' and photo_out:
            x[i] = 0.0
            x[i, 63] = 1.0
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return outside_values(sources, x @ x.T, cosine_distance, roles_of(GROUP_H))


def outside(ck: Checks) -> None:
    """The leave-one-family-out statistic: a photo that is one more draw of the scatter is outside in 1/9 of the families; a photo along a direction nobody moved in is always outside."""
    rng: np.random.Generator = np.random.default_rng(3)
    null: List[Dict[str, float]] = [gram_trial(rng, False) for _ in range(300)]
    ck.close(float(np.mean([t['outside'] for t in null])), NULL_RATE, 0.04, 'outside: a photo drawn like the simulations is outside in about 1/9')
    far: Dict[str, float] = gram_trial(rng, True)
    ck.ok(far['outside'] == 1.0 and far['h_photo'] > 0.4 and far['h_sim'] < 0.2, f'outside: a photo along an unvisited direction: outside 1, h {far["h_photo"]:.3f}')
    # scalar: the same two cases on a signed difference v_i - v_j
    sources: List[str] = list(GROUP_H)
    roles: Roles = roles_of(GROUP_H)
    hits: List[float] = []
    for _ in range(600):
        v: np.ndarray = rng.normal(0.0, 1.0, len(sources))
        v[sources.index('wsi:raw')] = 0.0
        hits.append(outside_values(sources, v[:, None] - v[None, :], None, roles)['outside'])
    ck.close(float(np.mean(hits)), NULL_RATE, 0.04, 'outside (scalar): a photo drawn like the simulations is outside in about 1/9')
    v = rng.normal(0.0, 1.0, len(sources))
    v[sources.index('wsi:raw')] = 0.0
    v[sources.index('photo:H')] = 10.0
    ck.ok(outside_values(sources, v[:, None] - v[None, :], None, roles)['outside'] == 1.0, 'outside (scalar): a photo far beyond the cloud is always outside')


def gap_like(rng: np.random.Generator) -> pd.DataFrame:
    """A synthetic complete gap frame (`gap_frame`'s columns) of `N_QUERIES` hard queries on 4 slides; h = a + l, as in the score files."""
    cols: Dict[str, Any] = {'effect': rng.normal(0.0, 1.0, N_QUERIES)}
    i: int
    for i in range(DRAWS):
        cols[f'{NULL_PREFIX}{i}'] = rng.normal(0.0, 1.0, N_QUERIES)
    c: str
    for c in roles_of(GROUP_H).controls:
        cols[f'cfx_{c}'] = rng.normal(0.0, 1.0, N_QUERIES)
    tag: str
    for tag in ('p', 'i', 'c'):
        a: np.ndarray = rng.uniform(0.2, 0.8, N_QUERIES)
        loss: np.ndarray = rng.uniform(0.05, 0.3, N_QUERIES)
        terms: Dict[str, np.ndarray] = {'d': rng.uniform(0.5, 1.0, N_QUERIES), 'a': a, 'h': a + loss, 'l': loss}
        cols.update({f'{tag}_{k}': terms[k] for k in GAP_TERMS})
    cols['slide'] = [f's{q % 4}' for q in range(N_QUERIES)]
    cols['group'] = 'hard'
    return pd.DataFrame(cols, index=pd.Index([f'q{q}' for q in range(N_QUERIES)], name='qid'))


def without(g: pd.DataFrame, axis: str) -> pd.DataFrame:
    """The gap frame of a feature without the files of `axis`: x = the twin file's columns NaN, y = the pool file's."""
    out: pd.DataFrame = g.copy()
    twin: Tuple[str, ...] = ('effect', NULL_PREFIX, 'cfx_')
    pool: Tuple[str, ...] = ('p_', 'i_', 'c_')
    out.loc[:, [n for n in out.columns if n.startswith(twin if axis == 'x' else pool)]] = np.nan
    return out


def row_frame(g: pd.DataFrame) -> pd.DataFrame:
    """The frame of the queries the table row of `g` is computed on."""
    return gap_row('f', 'hard', g, TableSpec('gap_plane', GAP_MAIN), roles_of(GROUP_H), [])[1]


def pairs(ck: Checks) -> None:
    """The paired differences of the gap plane: each is there when both rows have its axis, and a row that lacks one axis keeps the numbers of the other."""
    rng: np.random.Generator = np.random.default_rng(5)
    ga: pd.DataFrame = gap_like(rng)
    gb: pd.DataFrame = gap_like(rng)
    gb.loc['q0', 'effect'] = np.nan                       # the reference's row is computed without this query
    ref: pd.DataFrame = row_frame(gb)
    full: Dict[str, float] = gap_pair(row_frame(ga), ref, REF)
    x_cols: Set[str] = {pair_col('dx', REF, end) for end in ('', '_lo', '_hi')}
    y_cols: Set[str] = {pair_col(stat, REF, end) for stat in ('dy', 'dz', 'dzp', 'dzw') for end in ('', '_lo', '_hi')}
    count: Set[str] = {f'n@{REF}'}
    ck.ok(set(full) == count | x_cols | y_cols and full[f'n@{REF}'] == N_QUERIES - 1, 'pair: two complete rows give dx, dy, dz, dzp, dzw on the queries both have')
    no_x: Dict[str, float] = gap_pair(row_frame(without(ga, 'x')), ref, REF)
    ck.ok(set(no_x) == count | y_cols, 'pair: a row without x gives the y / z differences and no dx')
    ck.ok(all(np.isfinite(v) and v == full[k] for k, v in no_x.items()), 'pair: without x the y / z differences are those of the complete row (same queries, same resamples)')
    no_y: Dict[str, float] = gap_pair(row_frame(without(ga, 'y')), ref, REF)
    ck.ok(set(no_y) == count | x_cols, 'pair: a row without y gives dx and no y / z difference')
    ck.ok(all(np.isfinite(v) and v == full[k] for k, v in no_y.items()), 'pair: without y dx is that of the complete row')
    ck.ok(gap_pair(row_frame(without(ga, 'x')), row_frame(without(gb, 'y')), REF) == {}, 'pair: no axis in common gives nothing')


def main() -> int:
    ck: Checks = Checks('outside')
    outside(ck)
    pairs(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
