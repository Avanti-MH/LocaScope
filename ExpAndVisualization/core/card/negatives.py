"""The negatives of a score file and the arithmetic over them: the recipes (`NEGATIVES`), the labelled negative sets (`NEGATIVE_SETS`), and the weighted rank, mean and tail
of a query against them (`neg_table`). Pure numpy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ExpAndVisualization.core.card.cells import ScoreCell
from ExpAndVisualization.core.registry import register

KS: Tuple[int, ...] = (1, 30, 100, 300)
BLOCK: int = 16                      # queries a block of the negative arithmetic


@dataclass(frozen=True)
class NegativeRecipe:
    sets: Tuple[str, ...]            # the labels that are negatives: one group, in the rank and in mu, sd
    turns: str                       # 'all' | 'right' (right: the wrong-turn sets are dropped)


NEGATIVES: Dict[str, NegativeRecipe] = {
    'realistic': NegativeRecipe(('pool', 'pool_wrong', 'pos_wrong', 'other_pos', 'other_soft'), 'all'),     # the conclusions: the turn is unknown
    'turn-known': NegativeRecipe(('pool', 'other_pos', 'other_soft'), 'right'),                             # a ceiling
}

#: label -> (scores float [B, K], tested bool [B, K], weight) of the queries `rows` of source `si`, feature measure `m`; None where the label does not exist for the source
NegativeSet = Callable[[ScoreCell, int, int, np.ndarray], Optional[Tuple[np.ndarray, np.ndarray, float]]]
NEGATIVE_SETS: Dict[str, NegativeSet] = {}
WRONG_TURN_SETS: Tuple[str, ...] = ('pool_wrong', 'pos_wrong')


def negative_set(label: str) -> Callable[[NegativeSet], NegativeSet]:
    return register(NEGATIVE_SETS, label)


@negative_set('pool')
def set_pool(c: ScoreCell, m: int, si: int, rows: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    return c.arrays['s_pool'][m, rows, si, :], c.arrays['valid'][rows], float(c.arrays['weight'])


@negative_set('pool_wrong')
def set_pool_wrong(c: ScoreCell, m: int, si: int, rows: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    ti: Optional[int] = c.turn_index.get(si)
    if ti is None:
        return None
    return c.arrays['s_pool_wrong'][m, rows, ti].reshape(len(rows), -1), np.tile(c.arrays['valid'][rows], (1, 3)), float(c.arrays['weight'])


@negative_set('pos_wrong')
def set_pos_wrong(c: ScoreCell, m: int, si: int, rows: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    if si not in c.turn_index:
        return None
    return c.arrays['s_pos'][m, rows, si, 1:4], np.ones((len(rows), 3), dtype=bool), 1.0


@negative_set('other_pos')
def set_other_pos(c: ScoreCell, m: int, si: int, rows: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    return c.arrays['s_other_pos'][m, rows, si, :], c.arrays['other_valid'][rows], 1.0


@negative_set('other_soft')
def set_other_soft(c: ScoreCell, m: int, si: int, rows: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    v: np.ndarray = c.arrays['s_other_soft'][m, rows, si]
    return v.reshape(len(rows), -1), np.repeat(c.arrays['other_valid'][rows], v.shape[-1], axis=1), 1.0


#: (label, scores float32 [B, K_label] with -inf where a score is not a negative, weights float32 [B, K_label] with 0 there)
NegativePart = Tuple[str, np.ndarray, np.ndarray]


def negative_parts(c: ScoreCell, recipe: NegativeRecipe, m: int, si: int, rows: np.ndarray) -> List[NegativePart]:
    """The negatives of the queries `rows`, one part a label of the recipe in its order (the wrong-turn sets are dropped under turns 'right'; a label the source lacks is
    absent)."""
    parts: List[NegativePart] = []
    label: str
    for label in recipe.sets:
        if recipe.turns == 'right' and label in WRONG_TURN_SETS:
            continue
        got: Optional[Tuple[np.ndarray, np.ndarray, float]] = NEGATIVE_SETS[label](c, m, si, rows)
        if got is None:
            continue
        v: np.ndarray = got[0].astype(np.float32)
        ok: np.ndarray = got[1] & np.isfinite(v)
        parts.append((label, np.where(ok, v, -np.inf).astype(np.float32), np.where(ok, got[2], 0.0).astype(np.float32)))
    return parts


def block_negatives(c: ScoreCell, recipe: NegativeRecipe, m: int, si: int, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The negatives of the queries `rows`: scores float32 [B, K] (-inf where a score is not a negative) and their weights float32 [B, K] (0 there)."""
    parts: List[NegativePart] = negative_parts(c, recipe, m, si, rows)
    return np.concatenate([p[1] for p in parts], axis=1), np.concatenate([p[2] for p in parts], axis=1)


def weighted_stats(vals: np.ndarray, w: np.ndarray, probes: np.ndarray, ks: Sequence[int]
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per row of `vals` [B, K] with weights `w` [B, K] (0 = not a negative): the weighted mean and sd (ddof 0), the total weight, the rank of each of the `probes`
    [B, P] (1 + the weight of the negatives strictly above it; NaN for a NaN probe) and the score where the cumulative weight from the top reaches each k of `ks`
    ([B, len(ks)], NaN where the total weight is below k)."""
    on: np.ndarray = w > 0
    v0: np.ndarray = np.where(on, vals, 0.0).astype(np.float64)
    wd: np.ndarray = w.astype(np.float64)
    total: np.ndarray = wd.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mu: np.ndarray = (wd * v0).sum(axis=1) / total
        sd: np.ndarray = np.sqrt((wd * (v0 - mu[:, None]) ** 2).sum(axis=1) / total)
    order: np.ndarray = np.argsort(vals, axis=1, kind='stable')
    sv: np.ndarray = np.take_along_axis(vals, order, axis=1)
    cum: np.ndarray = np.concatenate([np.zeros((len(vals), 1)), np.cumsum(np.take_along_axis(wd, order, axis=1), axis=1)], axis=1)     # cum[:, i] = weight of the i lowest
    rank: np.ndarray = np.full(probes.shape, np.nan)
    tails: np.ndarray = np.full((len(vals), len(ks)), np.nan)
    r: int
    for r in range(len(vals)):
        idx: np.ndarray = np.searchsorted(sv[r], probes[r], side='right')
        rank[r] = np.where(np.isnan(probes[r]), np.nan, 1.0 + total[r] - cum[r, idx])
        j: int
        k: int
        for j, k in enumerate(ks):
            if total[r] >= k:
                p: int = int(np.searchsorted(cum[r, 1:], total[r] - k, side='right'))
                tails[r, j] = sv[r, min(p, sv.shape[1] - 1)]
    return mu, sd, total, rank, tails


@dataclass
class NegTable:
    """What the negatives of a (score file, recipe) say: arrays [M, Q, S] (soft ranks [M, Q, S, R, D])."""
    mu: np.ndarray
    sd: np.ndarray
    rank: np.ndarray
    rank_soft: np.ndarray
    tails: Dict[int, np.ndarray]


def neg_table(c: ScoreCell, recipe: NegativeRecipe) -> NegTable:
    """The negatives' arithmetic of a score file under a recipe, made once."""
    if recipe in c.neg:
        return c.neg[recipe]
    pos: np.ndarray = c.arrays['s_pos'][..., 0].astype(np.float64)
    soft: np.ndarray = c.arrays['s_soft'].astype(np.float64)
    n_m, n_q, n_s = pos.shape
    n_r, n_d = soft.shape[3], soft.shape[4]
    mu: np.ndarray = np.full((n_m, n_q, n_s), np.nan)
    sd: np.ndarray = np.full((n_m, n_q, n_s), np.nan)
    rank: np.ndarray = np.full((n_m, n_q, n_s), np.nan)
    rank_soft: np.ndarray = np.full((n_m, n_q, n_s, n_r, n_d), np.nan)
    tails: Dict[int, np.ndarray] = {k: np.full((n_m, n_q, n_s), np.nan) for k in KS}
    m: int
    si: int
    b0: int
    wrong_turns: bool = recipe.turns == 'all' and any(s in WRONG_TURN_SETS for s in recipe.sets)
    for m in range(n_m):
        for si in range(n_s):
            if wrong_turns and si not in c.turn_index:
                continue                 # no wrong-turn scores for this source: its statistics under this recipe stay NaN (a source never silently falls back to one turn)
            for b0 in range(0, n_q, BLOCK):
                rows: np.ndarray = np.arange(b0, min(n_q, b0 + BLOCK))
                vals: np.ndarray
                w: np.ndarray
                vals, w = block_negatives(c, recipe, m, si, rows)
                probes: np.ndarray = np.concatenate([pos[m, rows, si][:, None], soft[m, rows, si].reshape(len(rows), -1)], axis=1)
                a: np.ndarray
                b: np.ndarray
                t: np.ndarray
                a, b, _, rk, t = weighted_stats(vals, w, probes, KS)
                mu[m, rows, si] = a
                sd[m, rows, si] = b
                rank[m, rows, si] = rk[:, 0]
                rank_soft[m, rows, si] = rk[:, 1:].reshape(len(rows), n_r, n_d)
                j: int
                for j, k in enumerate(KS):
                    tails[k][m, rows, si] = t[:, j]
    c.neg[recipe] = NegTable(mu, np.where(sd > 1e-9, sd, np.nan), rank, rank_soft, tails)
    return c.neg[recipe]

