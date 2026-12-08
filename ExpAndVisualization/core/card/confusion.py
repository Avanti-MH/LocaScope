"""Where the true place and the confusers of a query lie: the score distributions of both in z (`score_dist`) and the chosen examples with their top confusers and the places
of those (`confusers`). The negatives, mu, sd, rank and tails are the card's (`neg_table`, `negative_parts`); the true place is weighted as `R@K_lattice` weighs it
(`positive_points`). Where a negative lies is registered by its label (`PLACES`: one entry a label of `NEGATIVE_SETS`). Pure numpy and pandas (no torch, no image, no
evaluation set: `CellPlaces` carries what is needed of it)."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.cells import ScoreCell, row_parts
from ExpAndVisualization.core.card.negatives import BLOCK, NEGATIVES, NegativePart, NegativeRecipe, NegTable, neg_table, negative_parts
from ExpAndVisualization.core.card.stats import STATS, lattice_hit_stats, lattice_of, lattice_weights
from ExpAndVisualization.core.registry import register

DIST_EDGES: np.ndarray = np.arange(-6.0, 30.0 + 1e-9, 0.25)   # z bins; z outside is clipped into the end bins (the figure says so)
DIST_K: int = 100                                              # the rank line drawn and the R@K the figure prints
HIT_K: int = 100                                               # the outcome of a stratum of the examples: centre rank <= HIT_K
TOP: int = 3                                                   # confusers a (query, row) of the examples
DRAWS: int = 2                                                 # queries drawn a stratum of the examples
DRAW_SEED: int = 0
#: the strata of the examples that are not drawn: outcome (hit of each row, in the rows' order) -> how many queries, those with the LARGEST rank of the first row (ties by qid).
#: They are listed first. (False, True): the first row (grey) misses, the second (lp) hits; chosen to show the failure, set after the counts per stratum were seen.
RANKED_STRATA: Dict[Tuple[bool, ...], int] = {(False, True): 4}
SEEDED: str = 'seeded'                                         # `chosen` of a drawn query; a ranked one: `chosen_label`
KINDS: Tuple[str, str] = ('positive', 'confuser')
DIST_COLUMNS: Tuple[str, ...] = ('row', 'recipe', 'stratum', 'kind', 'bin_lo', 'bin_hi', 'share', 'n_queries', 't100_p25', 't100_p50', 't100_p75')
CONFUSER_COLUMNS: Tuple[str, ...] = ('recipe', 'row', 'feature', 'source', 'cell', 'qid', 'group', 'outcome', 'stratum_n', 'draw', 'chosen', 'select', 'slot', 'label', 'index',
                                     'turn', 'top', 'left', 'score', 'z', 'rank', 'weight')


@dataclass(frozen=True)
class CellPlaces:
    """Where the candidates of one cell's score file are (level px, top-left (y, x)); the query axis is the score file's."""
    cell: str
    qid: np.ndarray            # str [Q]
    group: np.ndarray          # str [Q]
    weight: np.ndarray         # float64 [Q]: the query's weight within its group (the set's `qweight`)
    query_tl: np.ndarray       # float64 [Q, 2]
    pool_tl: np.ndarray        # float64 [N, 2]
    soft: np.ndarray           # int16 [Q, R, D, 2]
    same_place_px: float       # two confusers whose top-lefts are closer (Chebyshev) than this are one place


# ----------------------------------------------------------------------------------------------------------------------------------
# where a negative lies
# ----------------------------------------------------------------------------------------------------------------------------------

#: (places, query row qi, index within the label's part) -> (top, left, turn k: the query was turned np.rot90(., k))
Place = Callable[[CellPlaces, int, int], Tuple[float, float, int]]
PLACES: Dict[str, Place] = {}


def place(label: str) -> Callable[[Place], Place]:
    return register(PLACES, label)


@place('pool')
def place_pool(p: CellPlaces, qi: int, i: int) -> Tuple[float, float, int]:
    return float(p.pool_tl[i, 0]), float(p.pool_tl[i, 1]), 0


@place('pool_wrong')
def place_pool_wrong(p: CellPlaces, qi: int, i: int) -> Tuple[float, float, int]:
    """The part is [3, N] flattened: turn k = i // N + 1, pool tile i % N."""
    n_pool: int = len(p.pool_tl)
    n: int = i % n_pool
    return float(p.pool_tl[n, 0]), float(p.pool_tl[n, 1]), i // n_pool + 1


@place('pos_wrong')
def place_pos_wrong(p: CellPlaces, qi: int, i: int) -> Tuple[float, float, int]:
    return float(p.query_tl[qi, 0]), float(p.query_tl[qi, 1]), i + 1


@place('other_pos')
def place_other_pos(p: CellPlaces, qi: int, i: int) -> Tuple[float, float, int]:
    return float(p.query_tl[i, 0]), float(p.query_tl[i, 1]), 0


@place('other_soft')
def place_other_soft(p: CellPlaces, qi: int, i: int) -> Tuple[float, float, int]:
    """The part is [Q, R * D] flattened: query j, ring r, direction d."""
    n_r: int = p.soft.shape[1]
    n_d: int = p.soft.shape[2]
    j: int = i // (n_r * n_d)
    r: int = (i % (n_r * n_d)) // n_d
    d: int = i % n_d
    return float(p.query_tl[j, 0] + p.soft[j, r, d, 0]), float(p.query_tl[j, 1] + p.soft[j, r, d, 1]), 0


def check_places(c: ScoreCell, p: CellPlaces) -> None:
    """The score file and the evaluation set agree: the same qids in the same order, N pool tiles, the soft shape (a ValueError names the cell otherwise)."""
    if not np.array_equal(c.arrays['qid'].astype(str), p.qid.astype(str)):
        raise ValueError(f'{c.feature}, cell {c.cell}: the score file\'s queries are not the evaluation set\'s in the same order')
    if c.arrays['s_pool'].shape[-1] != len(p.pool_tl):
        raise ValueError(f'{c.feature}, cell {c.cell}: the score file has {c.arrays["s_pool"].shape[-1]} pool tiles, the pool file {len(p.pool_tl)}')
    if c.arrays['s_soft'].shape[3:5] != p.soft.shape[1:3]:
        raise ValueError(f'{c.feature}, cell {c.cell}: the score file\'s soft shape {c.arrays["s_soft"].shape[3:5]} is not the evaluation set\'s {p.soft.shape[1:3]}')


# ----------------------------------------------------------------------------------------------------------------------------------
# the score distributions
# ----------------------------------------------------------------------------------------------------------------------------------

def positive_points(c: ScoreCell, m: int, si: int, q: int) -> Tuple[np.ndarray, np.ndarray]:
    """The true place of query q as R@K_lattice weighs it: raw scores float64 [P] and masses [P] (centre p0, ring r: p_r / its finite soft count; rings with p_r = 0 left
    out)."""
    radii: List[int] = [int(r) for r in c.meta['radii']]
    p: np.ndarray = lattice_weights(radii, *lattice_of(c))
    vals: List[float] = [float(c.arrays['s_pos'][m, q, si, 0])]
    ws: List[float] = [float(p[0])]
    ri: int
    for ri in range(len(radii)):
        if p[1 + ri] <= 0.0:
            continue
        ring: np.ndarray = c.arrays['s_soft'][m, q, si, ri].astype(np.float64)
        fin: np.ndarray = np.isfinite(ring)
        n_fin: int = int(fin.sum())
        vals += [float(v) for v in ring[fin]]
        ws += [float(p[1 + ri]) / n_fin for _ in range(n_fin)]          # n_fin 0 cannot happen for a kept query (its hit_lattice would be NaN)
    return np.array(vals, dtype=np.float64), np.array(ws, dtype=np.float64)


def clipped_histogram(z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The mass `w` of the values `z` in the bins of `DIST_EDGES`; a value outside is counted in the end bin."""
    return np.histogram(np.clip(z, DIST_EDGES[0], DIST_EDGES[-1] - 1e-9), DIST_EDGES, weights=w)[0]


def score_dist(cells: Sequence[ScoreCell], places: Mapping[str, CellPlaces], wanted: Sequence[Tuple[str, str]], groups: Sequence[str]) -> pd.DataFrame:
    """One row per (row, recipe, stratum, kind, bin): `share` = the weighted mean over the stratum's queries (weight `CellPlaces.weight`) of the query's mass in the bin (each query mass 1: a confuser weighs its
    recipe weight / the query's total, the true place as `positive_points`); kind 'positive' | 'confuser'; with n_queries and the quartiles t100_p25 / p50 / p75 of the
    queries' own rank-DIST_K line in z. `wanted` is (recipe, row id); the queries are those with a finite hit<DIST_K>_lattice (as the rank table's)."""
    n_bins: int = len(DIST_EDGES) - 1
    acc: Dict[Tuple[str, str, str], Dict[str, Any]] = {}       # (rid, recipe, group) -> {'positive': float [B], 'confuser': float [B], 'w': the weights' sum, 'n': int, 't': List[float]}
    c: ScoreCell
    for c in cells:
        pl: CellPlaces = places[c.cell]
        check_places(c, pl)
        hits: Dict[str, np.ndarray] = {}                        # recipe -> hit<DIST_K>_lattice [M, Q, S] of this file (not memoised by the card: made once here)
        recipe_name: str
        rid: str
        for recipe_name, rid in wanted:
            feature: str
            measure: str
            source: str
            feature, measure, source = row_parts(rid)
            if feature != c.feature or measure not in c.measures or source not in c.sources:
                continue
            m: int = c.measures.index(measure)
            si: int = c.sources.index(source)
            rec: NegativeRecipe = NEGATIVES[recipe_name]
            nt: NegTable = neg_table(c, rec)                     # memoised in c.neg: the same mu, sd, tails as per_query
            if recipe_name not in hits:
                hits[recipe_name] = lattice_hit_stats(c, rec)[f'hit{DIST_K}_lattice']
            keep: np.ndarray = np.nonzero(np.isfinite(hits[recipe_name][m, :, si]) & np.isfinite(nt.sd[m, :, si]))[0]
            b0: int
            for b0 in range(0, len(keep), BLOCK):
                block: np.ndarray = keep[b0:b0 + BLOCK]
                parts: List[NegativePart] = negative_parts(c, rec, m, si, block)
                vals: np.ndarray = np.concatenate([p[1] for p in parts], axis=1)
                weights: np.ndarray = np.concatenate([p[2] for p in parts], axis=1).astype(np.float64)
                row_no: int
                q: int
                for row_no, q in enumerate(block):
                    mu: float = float(nt.mu[m, q, si])
                    sd: float = float(nt.sd[m, q, si])
                    on: np.ndarray = weights[row_no] > 0
                    zn: np.ndarray = (vals[row_no][on].astype(np.float64) - mu) / sd
                    wn: np.ndarray = weights[row_no][on] / weights[row_no][on].sum()
                    pv: np.ndarray
                    pw: np.ndarray
                    pv, pw = positive_points(c, m, si, int(q))   # pw sums to 1 for a kept query
                    a: Dict[str, Any] = acc.setdefault((rid, recipe_name, str(pl.group[q])), {'positive': np.zeros(n_bins), 'confuser': np.zeros(n_bins), 'w': 0.0, 'n': 0, 't': []})
                    wq: float = float(pl.weight[q])
                    a['confuser'] += wq * clipped_histogram(zn, wn)
                    a['positive'] += wq * clipped_histogram((pv - mu) / sd, pw)
                    a['w'] += wq
                    a['n'] += 1
                    a['t'].append(float((nt.tails[DIST_K][m, q, si] - mu) / sd))
    rows: List[Dict[str, Any]] = []
    g: str
    for recipe_name, rid in wanted:
        for g in groups:
            got: Optional[Dict[str, Any]] = acc.get((rid, recipe_name, g))
            if got is None:
                continue
            t: np.ndarray = np.array(got['t'], dtype=np.float64)
            t = t[np.isfinite(t)]                                # NaN where the negatives' total weight is below DIST_K
            quart: List[float] = [float(v) for v in np.percentile(t, (25, 50, 75))] if len(t) else [float('nan')] * 3
            kind: str
            for kind in KINDS:
                b: int
                for b in range(n_bins):
                    rows.append({'row': rid, 'recipe': recipe_name, 'stratum': g, 'kind': kind, 'bin_lo': float(DIST_EDGES[b]), 'bin_hi': float(DIST_EDGES[b + 1]),
                                 'share': float(got[kind][b]) / got['w'], 'n_queries': got['n'], 't100_p25': quart[0], 't100_p50': quart[1], 't100_p75': quart[2]})
    return pd.DataFrame(rows, columns=list(DIST_COLUMNS))


# ----------------------------------------------------------------------------------------------------------------------------------
# are two signals complementary
# ----------------------------------------------------------------------------------------------------------------------------------

PAIR_COLUMNS: Tuple[str, ...] = ('recipe', 'a_row', 'b_row', 'cell', 'qid', 'group', 'z_a', 'z_b', 't100_a', 't100_b', 'hit_a', 'hit_b', 'hit_p', 'neg_corr', 'top_overlap', 'qweight')


@dataclass(frozen=True)
class RowRead:
    """What one (score file, row id) gives a pair: the file, its measure and source numbers, the negatives' table and, per query, z_lattice and hit<DIST_K>_lattice."""
    cell: ScoreCell
    m: int
    si: int
    nt: NegTable
    z: np.ndarray              # float64 [Q]: z_lattice
    hit: np.ndarray            # float64 [Q]: hit<DIST_K>_lattice


def read_row(c: ScoreCell, rec: NegativeRecipe, rid: str) -> RowRead:
    """The per-query statistics of row `rid` in score file `c` under `rec`, as `per_query` computes them (`STATS['lattice']`, `lattice_hit_stats`)."""
    measure: str
    source: str
    _, measure, source = row_parts(rid)
    m: int = c.measures.index(measure)
    si: int = c.sources.index(source)
    return RowRead(c, m, si, neg_table(c, rec), STATS['lattice'](c, rec)['z_lattice'][m, :, si], lattice_hit_stats(c, rec)[f'hit{DIST_K}_lattice'][m, :, si])


def flat_negatives(parts: Sequence[NegativePart], row_no: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The negatives (weight > 0) of query `row_no` of a block: part labels str [K], index within the part [K], raw scores [K], weights float64 [K]."""
    labels: np.ndarray = np.concatenate([np.full(p[1].shape[1], p[0]) for p in parts])
    index: np.ndarray = np.concatenate([np.arange(p[1].shape[1]) for p in parts])
    vals: np.ndarray = np.concatenate([p[1][row_no] for p in parts])
    ws: np.ndarray = np.concatenate([p[2][row_no] for p in parts]).astype(np.float64)
    on: np.ndarray = ws > 0
    return labels[on], index[on], vals[on].astype(np.float64), ws[on]


def weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """The weighted Pearson correlation of x and y with weights w; NaN when one of them has no spread."""
    w = w / w.sum()
    dx: np.ndarray = x - float((w * x).sum())
    dy: np.ndarray = y - float((w * y).sum())
    vx: float = float((w * dx * dx).sum())
    vy: float = float((w * dy * dy).sum())
    return float((w * dx * dy).sum() / np.sqrt(vx * vy)) if vx > 0.0 and vy > 0.0 else float('nan')


def pair_frame(cells: Sequence[ScoreCell], places: Mapping[str, CellPlaces], recipe_name: str, pairs: Sequence[Tuple[str, str]], found_by: str,
               groups: Sequence[str]) -> pd.DataFrame:
    """One row per (pair of row ids, query) under `recipe_name`: z_a, z_b (z_lattice), t100_a, t100_b (each query's own rank-DIST_K line in z, as `score_dist`), hit_a, hit_b
    (hit<DIST_K>_lattice), hit_p (that of row `found_by`), and, over the query's own weighted negatives (the same set for both rows, else a ValueError names the query and the
    two features): neg_corr = the weighted Pearson correlation of the two rows' negative scores, top_overlap = (weight of the negatives above both rows' own rank-DIST_K lines) / min(the weight above A's line, the weight above B's line), by the recipe weights (a sampled
    negative stands for `weight` places); NaN when either top set is empty. The queries are those
    with a finite hit<DIST_K>_lattice and sd in both rows (as `score_dist` keeps them)."""
    rec: NegativeRecipe = NEGATIVES[recipe_name]
    by_file: Dict[Tuple[str, str], ScoreCell] = {}                       # (feature, cell) -> its score file
    c: ScoreCell
    for c in cells:
        check_places(c, places[c.cell])
        by_file[(c.feature, c.cell)] = c
    out: List[Dict[str, Any]] = []
    a_row: str
    b_row: str
    for a_row, b_row in pairs:
        fa: str = row_parts(a_row)[0]
        fb: str = row_parts(b_row)[0]
        fp: str = row_parts(found_by)[0]
        cell: str
        for cell in dict.fromkeys(c.cell for c in cells):
            if any((f, cell) not in by_file for f in (fa, fb, fp)):
                continue
            pl: CellPlaces = places[cell]
            ra: RowRead = read_row(by_file[(fa, cell)], rec, a_row)
            rb: RowRead = read_row(by_file[(fb, cell)], rec, b_row)
            rp: RowRead = read_row(by_file[(fp, cell)], rec, found_by)
            keep: np.ndarray = np.nonzero(np.isfinite(ra.hit) & np.isfinite(rb.hit) & np.isfinite(ra.nt.sd[ra.m, :, ra.si]) & np.isfinite(rb.nt.sd[rb.m, :, rb.si])
                                          & np.isin(pl.group.astype(str), list(groups)))[0]
            b0: int
            for b0 in range(0, len(keep), BLOCK):
                block: np.ndarray = keep[b0:b0 + BLOCK]
                parts_a: List[NegativePart] = negative_parts(ra.cell, rec, ra.m, ra.si, block)
                parts_b: List[NegativePart] = negative_parts(rb.cell, rec, rb.m, rb.si, block)
                row_no: int
                q: int
                for row_no, q in enumerate(block):
                    la, ia, va, wa = flat_negatives(parts_a, row_no)
                    lb, ib, vb, wb = flat_negatives(parts_b, row_no)
                    if not (np.array_equal(la, lb) and np.array_equal(ia, ib) and np.array_equal(wa, wb)):
                        raise ValueError(f'{cell}, query {pl.qid[q]}: {fa} and {fb} do not have the same negatives (labels, index, weights)')
                    top_a: np.ndarray = va > ra.nt.tails[DIST_K][ra.m, q, ra.si]      # the negatives above each row's own rank-DIST_K line (a NaN line: none)
                    top_b: np.ndarray = vb > rb.nt.tails[DIST_K][rb.m, q, rb.si]      # the two negative sets are identical, so a position is one negative
                    mass_a: float = float(wa[top_a].sum())
                    mass_b: float = float(wb[top_b].sum())
                    overlap: float = float(wa[top_a & top_b].sum()) / min(mass_a, mass_b) if mass_a > 0.0 and mass_b > 0.0 else float('nan')
                    out.append({'recipe': recipe_name, 'a_row': a_row, 'b_row': b_row, 'cell': cell, 'qid': str(pl.qid[q]), 'group': str(pl.group[q]),
                                'z_a': float(ra.z[q]), 'z_b': float(rb.z[q]),
                                't100_a': float((ra.nt.tails[DIST_K][ra.m, q, ra.si] - ra.nt.mu[ra.m, q, ra.si]) / ra.nt.sd[ra.m, q, ra.si]),
                                't100_b': float((rb.nt.tails[DIST_K][rb.m, q, rb.si] - rb.nt.mu[rb.m, q, rb.si]) / rb.nt.sd[rb.m, q, rb.si]),
                                'hit_a': float(ra.hit[q]), 'hit_b': float(rb.hit[q]), 'hit_p': float(rp.hit[q]),
                                'neg_corr': weighted_corr(va, vb, wa), 'top_overlap': overlap, 'qweight': float(pl.weight[q])})
    return pd.DataFrame(out, columns=list(PAIR_COLUMNS))


BAND_QS: Tuple[float, float, float] = (0.05, 0.5, 0.95)         # the confusers' band of the offset figure: low, middle, high quantile of z
BAND_COLUMNS: Tuple[str, ...] = ('row', 'recipe', 'stratum', 'band_lo', 'band_mid', 'band_hi')


def confuser_band(dist: pd.DataFrame, qs: Tuple[float, float, float] = BAND_QS) -> pd.DataFrame:
    """The quantiles `qs` of z of the confusers (kind 'confuser' of `score_dist`: each query mass 1) per (row, recipe, stratum), linear within a bin of DIST_EDGES
    (a value clipped into an end bin counts there)."""
    out: List[Dict[str, Any]] = []
    conf: pd.DataFrame = dist[dist['kind'] == 'confuser']
    key: Tuple[str, str, str]
    g: pd.DataFrame
    for key, g in conf.groupby(['row', 'recipe', 'stratum'], sort=False):
        g = g.sort_values('bin_lo')
        share: np.ndarray = g['share'].to_numpy(np.float64)
        cum: np.ndarray = np.cumsum(share)
        lo: np.ndarray = g['bin_lo'].to_numpy(np.float64)
        hi: np.ndarray = g['bin_hi'].to_numpy(np.float64)
        vals: List[float] = []
        q: float
        for q in qs:
            b: int = int(min(np.searchsorted(cum, q * cum[-1], side='left'), len(cum) - 1))
            before: float = float(cum[b - 1]) if b else 0.0
            frac: float = float((q * cum[-1] - before) / share[b]) if share[b] > 0 else 0.0
            vals.append(float(lo[b] + frac * (hi[b] - lo[b])))
        out.append({'row': key[0], 'recipe': key[1], 'stratum': key[2], 'band_lo': vals[0], 'band_mid': vals[1], 'band_hi': vals[2]})
    return pd.DataFrame(out, columns=list(BAND_COLUMNS))


# ----------------------------------------------------------------------------------------------------------------------------------
# the examples
# ----------------------------------------------------------------------------------------------------------------------------------

def outcomes_of(n_rows: int) -> List[Tuple[bool, ...]]:
    """The outcomes (hit or miss of each row, in the rows' order) in the order the strata are enumerated."""
    return list(itertools.product((True, False), repeat=n_rows))


def outcome_label(features: Sequence[str], outcome: Sequence[bool]) -> str:
    """'<feature>+ <feature>-': hit (+) or miss (-) of each row's feature."""
    return ' '.join(f'{f}{"+" if hit else "-"}' for f, hit in zip(features, outcome))


def strata_order(n_rows: int) -> List[Tuple[bool, ...]]:
    """The strata in the order they are listed: those of RANKED_STRATA first, then the others as `outcomes_of` enumerates them."""
    return sorted(outcomes_of(n_rows), key=lambda outcome: outcome not in RANKED_STRATA)


def chosen_label(features: Sequence[str], outcome: Tuple[bool, ...]) -> str:
    """How the queries of a stratum are chosen: 'worst <first row's signal> rank' (RANKED_STRATA) or SEEDED."""
    return f'worst {features[0].rpartition(":")[2]} rank' if outcome in RANKED_STRATA else SEEDED


class Selection(Protocol):
    """Which queries the examples show (a strategy of `confusers`, registered in SELECTIONS by the `select` of the FigureSpec): the groups and the strata (outcomes) it lists, how
    the queries of a stratum are chosen, and the sentences the figure prints about its rule."""

    def groups(self, groups: Sequence[str]) -> List[str]:
        """The groups listed, out of `groups`."""

    def outcomes(self, n_rows: int) -> List[Tuple[bool, ...]]:
        """The strata (hit or miss of each row, in the rows' order) listed, in order."""

    def pick(self, members: np.ndarray, first_rank: np.ndarray, gi: int, outcome: Tuple[bool, ...], features: Sequence[str]) -> List[int]:
        """The chosen positions out of `members` (positions of the stratum's queries, sorted by qid as strings), in their order; `gi` the number of the group among the groups listed."""

    def chosen(self, features: Sequence[str], outcome: Tuple[bool, ...]) -> str:
        """How the queries of a stratum were chosen (the `chosen` column)."""

    def rule(self, features: Sequence[str]) -> str:
        """The sentences of the figure's note that say how the queries are chosen."""

    def title(self, features: Sequence[str], counts: Mapping[str, int]) -> str:
        """What the figure's title adds: `counts` = outcome label -> how many queries of the group qualify (empty: nothing)."""


class RankedAndSeeded:
    """The strata of RANKED_STRATA first (the queries of the largest rank of the first row), every outcome listed, the others a seeded draw of DRAWS (numpy generator seeded with
    (DRAW_SEED, group number, outcome number in `outcomes_of`))."""

    def groups(self, groups: Sequence[str]) -> List[str]:
        return list(groups)

    def outcomes(self, n_rows: int) -> List[Tuple[bool, ...]]:
        return strata_order(n_rows)

    def pick(self, members: np.ndarray, first_rank: np.ndarray, gi: int, outcome: Tuple[bool, ...], features: Sequence[str]) -> List[int]:
        if outcome in RANKED_STRATA:
            return [int(i) for i in members[np.argsort(-first_rank[members], kind='stable')][:RANKED_STRATA[outcome]]]
        if not len(members):
            return []
        rng: np.random.Generator = np.random.default_rng([DRAW_SEED, gi, outcomes_of(len(features)).index(outcome)])
        return [int(members[i]) for i in rng.choice(len(members), size=min(DRAWS, len(members)), replace=False)]

    def chosen(self, features: Sequence[str], outcome: Tuple[bool, ...]) -> str:
        return chosen_label(features, outcome)

    def rule(self, features: Sequence[str]) -> str:
        ranked: str = ''.join(f'{outcome_label(features, o)} (listed first): the {n} queries of the largest {features[0]} rank, ties by qid ("{chosen_label(features, o)}"); '
                              'chosen to show the failure, a rule set after the counts per stratum were seen, not a random sample. '
                              for o, n in RANKED_STRATA.items() if len(o) == len(features))
        return f'{ranked}Every other stratum ("{SEEDED}"): {DRAWS} queries drawn without replacement from the qids in order (seed {DRAW_SEED}). '

    def title(self, features: Sequence[str], counts: Mapping[str, int]) -> str:
        return ''


FAMILY_DRAWS: int = 2                                          # photos drawn a stratum of the one-finds-the-other examples
FAMILY_SEED: int = 20261205                                     # the draws' seed (a redraw: the draw of seed 20261204 was seen first)


class OneFindsTheOther:
    """Only the strata where exactly one row finds (hit) and the others do not, in the groups `groups_listed` only (written before the photos were seen): FAMILY_DRAWS
    queries of each, `random.Random(f'{FAMILY_SEED}:{stratum label}').sample` over the qids sorted (the stratum label = `outcome_label`)."""

    def __init__(self, groups: Tuple[str, ...]) -> None:
        self.groups_listed: Tuple[str, ...] = groups

    def groups(self, groups: Sequence[str]) -> List[str]:
        return [g for g in groups if g in self.groups_listed]

    def outcomes(self, n_rows: int) -> List[Tuple[bool, ...]]:
        return [o for o in outcomes_of(n_rows) if sum(o) == 1]

    def pick(self, members: np.ndarray, first_rank: np.ndarray, gi: int, outcome: Tuple[bool, ...], features: Sequence[str]) -> List[int]:
        rng: random.Random = random.Random(f'{FAMILY_SEED}:{outcome_label(features, outcome)}')
        return [int(i) for i in rng.sample([int(m) for m in members], min(FAMILY_DRAWS, len(members)))]

    def chosen(self, features: Sequence[str], outcome: Tuple[bool, ...]) -> str:
        return SEEDED

    def rule(self, features: Sequence[str]) -> str:
        return (f'Only the strata where one signal finds and the other does not, group {"/".join(self.groups_listed)}: {FAMILY_DRAWS} photos a stratum, a seeded draw '
                f'(random.Random("{FAMILY_SEED}:<stratum label>")) among those that qualify, over the qids in order. ')

    def title(self, features: Sequence[str], counts: Mapping[str, int]) -> str:
        return '. Qualifying: ' + '; '.join(f'{name} {n}' for name, n in counts.items()) + '.'


SELECTIONS: Dict[str, Selection] = {}                          # FigureSpec.select -> its strategy ('' = RankedAndSeeded)
register(SELECTIONS, '')(RankedAndSeeded())
register(SELECTIONS, 'one-finds-the-other')(OneFindsTheOther(('hard',)))
register(SELECTIONS, 'one-finds-the-other-phone')(OneFindsTheOther(('phone',)))


def stratum_draws(outcomes: Dict[str, np.ndarray], first_rank: np.ndarray, qids: np.ndarray, group: np.ndarray, groups: Sequence[str],
                  n_rows: int, selection: Selection = SELECTIONS['']) -> List[Tuple[str, Tuple[bool, ...], int, List[int]]]:
    """Per (group, outcome) the `selection` lists, the eligible count and the chosen positions (into the eligible queries `qids`), in their order. `outcomes`: row id -> bool [n],
    the hit of each eligible query, in the rows' order; `first_rank` [n]: the first row's rank. Within a stratum the queries are sorted by qid (as strings) before
    `selection.pick` chooses (RankedAndSeeded: a stratum of RANKED_STRATA its count of the largest `first_rank`, any other `min(DRAWS, n)` seeded draws)."""
    hit: np.ndarray = np.stack(list(outcomes.values()), axis=1)          # [n, n_rows]
    features: List[str] = [row_parts(r)[0] for r in outcomes]
    out: List[Tuple[str, Tuple[bool, ...], int, List[int]]] = []
    gi: int
    g: str
    for gi, g in enumerate(selection.groups(groups)):
        outcome: Tuple[bool, ...]
        for outcome in selection.outcomes(n_rows):
            members: np.ndarray = np.nonzero((group == g) & (hit == np.array(outcome)).all(axis=1))[0]
            members = members[np.argsort(qids[members].astype(str), kind='stable')]
            out.append((g, outcome, len(members), selection.pick(members, first_rank, gi, outcome, features)))
    return out


def confusers(cells: Sequence[ScoreCell], places: Mapping[str, CellPlaces], recipe_name: str, rows: Sequence[str], groups: Sequence[str], select: str = '') -> pd.DataFrame:
    """The examples (`stratum_draws` of `SELECTIONS[select]` over the queries whose centre-aligned rank is finite in every row of `rows`; outcome = rank <= HIT_K; the column
    `select` says which figure's rows these are). One row per (chosen query,
    row id, slot): slot 0 = the true place (its centre-aligned score, z and rank), slots 1..TOP = its confusers, the negatives from the highest score down, one whose top-left
    is within `same_place_px` (Chebyshev) of a higher one skipped. A confuser's rank is on the true place's scale: 1 + the weight of the negatives above it, + 1 when the true
    place's score is above it, so a confuser below the true place ranks after it. `chosen` says how the query was taken (`chosen_label`), `draw` its place in that order."""
    if not rows:
        return pd.DataFrame(columns=list(CONFUSER_COLUMNS))
    selection: Selection = SELECTIONS[select]
    rec: NegativeRecipe = NEGATIVES[recipe_name]
    by_file: Dict[Tuple[str, str], ScoreCell] = {}                       # (feature, cell) -> its score file
    by_q: Dict[Tuple[str, int], Dict[str, float]] = {}                   # (cell, query row) -> rid -> centre-aligned rank
    c: ScoreCell
    rid: str
    feature: str
    measure: str
    source: str
    for c in cells:
        check_places(c, places[c.cell])
        by_file[(c.feature, c.cell)] = c
        for rid in rows:
            feature, measure, source = row_parts(rid)
            if feature != c.feature or measure not in c.measures or source not in c.sources:
                continue
            ranks: np.ndarray = neg_table(c, rec).rank[c.measures.index(measure), :, c.sources.index(source)]
            q: int
            for q in range(len(ranks)):
                by_q.setdefault((c.cell, q), {})[rid] = float(ranks[q])
    eligible: List[Tuple[str, int]] = [k for k, v in by_q.items() if all(r in v and np.isfinite(v[r]) for r in rows)]
    qids: np.ndarray = np.array([str(places[cell].qid[qi]) for cell, qi in eligible], dtype=str)
    group: np.ndarray = np.array([str(places[cell].group[qi]) for cell, qi in eligible], dtype=str)
    outcomes: Dict[str, np.ndarray] = {r: np.array([by_q[k][r] <= HIT_K for k in eligible], dtype=bool) for r in rows}
    features: List[str] = [row_parts(r)[0] for r in rows]
    first_rank: np.ndarray = np.array([by_q[k][rows[0]] for k in eligible], dtype=np.float64)
    out: List[Dict[str, Any]] = []
    g: str
    outcome: Tuple[bool, ...]
    n_stratum: int
    drawn: List[int]
    for g, outcome, n_stratum, drawn in stratum_draws(outcomes, first_rank, qids, group, groups, len(rows), selection):
        draw: int
        pos: int
        for draw, pos in enumerate(drawn):
            cell: str
            qi: int
            cell, qi = eligible[pos]
            pl: CellPlaces = places[cell]
            for rid in rows:
                feature, measure, source = row_parts(rid)
                c = by_file[(feature, cell)]
                m: int = c.measures.index(measure)
                si: int = c.sources.index(source)
                nt: NegTable = neg_table(c, rec)
                mu: float = float(nt.mu[m, qi, si])
                sd: float = float(nt.sd[m, qi, si])
                head: Dict[str, Any] = {'recipe': recipe_name, 'row': rid, 'feature': feature, 'source': source, 'cell': cell, 'qid': str(pl.qid[qi]), 'group': g,
                                        'outcome': outcome_label(features, outcome), 'stratum_n': n_stratum, 'draw': draw, 'chosen': selection.chosen(features, outcome), 'select': select}
                score: float = float(c.arrays['s_pos'][m, qi, si, 0])
                out.append({**head, 'slot': 0, 'label': 'true', 'index': -1, 'turn': 0, 'top': float(pl.query_tl[qi, 0]), 'left': float(pl.query_tl[qi, 1]), 'score': score,
                            'z': (score - mu) / sd, 'rank': float(nt.rank[m, qi, si]), 'weight': float('nan')})
                parts: List[NegativePart] = negative_parts(c, rec, m, si, np.array([qi]))
                labels: np.ndarray = np.concatenate([np.full(p[1].shape[1], p[0]) for p in parts])
                index: np.ndarray = np.concatenate([np.arange(p[1].shape[1]) for p in parts])
                vals: np.ndarray = np.concatenate([p[1][0] for p in parts])
                ws: np.ndarray = np.concatenate([p[2][0] for p in parts]).astype(np.float64)
                on: np.ndarray = ws > 0
                labels, index, vals, ws = labels[on], index[on], vals[on], ws[on]
                kept: List[Tuple[float, float]] = []             # the top-lefts of the confusers taken
                o: int
                for o in np.argsort(-vals, kind='stable'):
                    top: float
                    left: float
                    turn: int
                    top, left, turn = PLACES[str(labels[o])](pl, qi, int(index[o]))
                    if any(max(abs(top - t2), abs(left - l2)) < pl.same_place_px for t2, l2 in kept):
                        continue
                    kept.append((top, left))
                    out.append({**head, 'slot': len(kept), 'label': str(labels[o]), 'index': int(index[o]), 'turn': turn, 'top': top, 'left': left, 'score': float(vals[o]),
                                'z': (float(vals[o]) - mu) / sd, 'rank': 1.0 + float(ws[vals > vals[o]].sum()) + float(score > float(vals[o])), 'weight': float(ws[o])})
                    if len(kept) == TOP:
                        break
    return pd.DataFrame(out, columns=list(CONFUSER_COLUMNS))
