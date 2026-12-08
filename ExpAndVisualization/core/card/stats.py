"""The per-query statistics of a score file under a negative recipe (`STATS`, `per_query`) and the per-twin statistics of a twin file (`TWIN_STATS`, `per_twin`). A statistic is
registered with `@stat` / `@twin_stat`; the frame's columns follow the registration order. Pure numpy and pandas."""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.cells import TWIN_KEYS, TWIN_RECIPE, ScoreCell, TwinCell, row_id
from ExpAndVisualization.core.card.negatives import KS, NEGATIVES, NegativeRecipe, NegTable, neg_table
from ExpAndVisualization.core.registry import register


Stat = Callable[[ScoreCell, NegativeRecipe], Dict[str, np.ndarray]]
STATS: Dict[str, Stat] = {}      # name -> the statistics (name -> float [M, Q, S]) of a score file under a recipe


def stat(name: str) -> Callable[[Stat], Stat]:
    return register(STATS, name)


def nanmean(x: np.ndarray, axis: Any) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, axis=axis)


def nanmedian(x: np.ndarray, axis: Any) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


@stat('core')
def core_stats(c: ScoreCell, recipe: NegativeRecipe) -> Dict[str, np.ndarray]:
    nt: NegTable = neg_table(c, recipe)
    pos: np.ndarray = c.arrays['s_pos'][..., 0].astype(np.float64)
    s_self: np.ndarray = c.arrays['s_self'].astype(np.float64)[:, :, None]
    weight: float = float(c.arrays['weight'])
    with np.errstate(invalid='ignore', divide='ignore'):
        out: Dict[str, np.ndarray] = {'s_pos': pos, 's_self': np.broadcast_to(s_self, pos.shape).copy(), 'mu': nt.mu, 'sd': nt.sd, 'z': (pos - nt.mu) / nt.sd,
                                      'spread': (s_self - nt.mu) / nt.sd, 'consumed': (s_self - pos) / (s_self - nt.mu), 'rank': nt.rank}
        k: int
        for k in KS:
            out[f'hit{k}'] = np.where(np.isnan(nt.rank), np.nan, (nt.rank <= k).astype(np.float64))
            out[f'resolved{k}'] = np.where(np.isnan(nt.rank), np.nan, ((k >= weight) | (nt.rank > k)).astype(np.float64))
            out[f't{k}'] = (nt.tails[k] - nt.mu) / nt.sd
        out['e'] = out['z'] - out['t100']
    return out


@stat('soft')
def soft_stats(c: ScoreCell, recipe: NegativeRecipe) -> Dict[str, np.ndarray]:
    nt: NegTable = neg_table(c, recipe)
    soft: np.ndarray = c.arrays['s_soft'].astype(np.float64)
    s_self: np.ndarray = c.arrays['s_self'].astype(np.float64)[:, :, None, None, None]
    mu: np.ndarray = nt.mu[..., None, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        z: np.ndarray = nanmean((soft - mu) / nt.sd[..., None, None], axis=4)
        consumed: np.ndarray = nanmean((s_self - soft) / (s_self - mu), axis=4)
    rank: np.ndarray = nanmedian(nt.rank_soft, axis=4)
    out: Dict[str, np.ndarray] = {}
    ri: int
    r: int
    for ri, r in enumerate(c.meta['radii']):
        out[f'z_r{r}'] = z[:, :, :, ri]
        out[f'consumed_r{r}'] = consumed[:, :, :, ri]
        out[f'rank_r{r}'] = rank[:, :, :, ri]
    return out


def lattice_weights(radii: Sequence[int], step: int, offset: bool = False) -> np.ndarray:
    """float [1 + R]: the chance that the candidate nearest the place is the place itself (offset below the first midpoint) or lies in ring r (between the midpoints of
    its neighbouring radii). The candidates are a square lattice of spacing `step`; with `offset` a second square lattice shifted by (step / 2, step / 2) is also a candidate
    (the pipeline's main and offset lattices). The place is uniform in one period."""
    g: np.ndarray = np.abs(np.arange(step) - (step - 1) / 2.0)           # distance to the nearest point of the first lattice, per axis
    gx: np.ndarray
    gy: np.ndarray
    gx, gy = np.meshgrid(g, g)
    dist: np.ndarray = np.hypot(gx, gy)
    if offset:
        dist = np.minimum(dist, np.hypot(step / 2.0 - gx, step / 2.0 - gy))
    edges: np.ndarray = (np.array([0.0] + list(radii[:-1])) + np.array(list(radii))) / 2.0
    return np.bincount(np.digitize(dist.ravel(), edges), minlength=len(radii) + 1) / float(dist.size)


#: the candidate lattice of a score file that has no `meta['lattice']`, by feature prefix: (spacing, with the half-spacing offset lattice). The window scorers' are their config's
#: `tile_size` and `overlap` (256, True); any other feature is a tile on the pool's own lattice (its `stride`, no offset lattice).
LATTICE_DEFAULT: Dict[str, Tuple[int, bool]] = {'slidewin': (256, True), 'winembed': (256, True)}


def lattice_of(c: ScoreCell) -> Tuple[int, bool]:
    """(spacing, offset) of the candidate lattice of a score file."""
    if 'lattice' in c.meta:
        return int(c.meta['lattice']['step']), bool(c.meta['lattice']['offset'])
    return LATTICE_DEFAULT.get(c.feature.partition(':')[0], (int(c.meta['stride']), False))


@stat('lattice')
def lattice_stats(c: ScoreCell, recipe: NegativeRecipe) -> Dict[str, np.ndarray]:
    p: np.ndarray = lattice_weights(c.meta['radii'], *lattice_of(c))
    zs: List[np.ndarray] = [core_stats(c, recipe)['z']] + [soft_stats(c, recipe)[f'z_r{r}'] for r in c.meta['radii']]
    return {'z_lattice': sum(w * z for w, z in zip(p, zs))}


LATTICE_KS: Tuple[int, ...] = (30, 100, 300)       # K = 1 has a lattice weight too small to measure
NEAR_PX: int = 256                                  # stage 3 verifies a window within this many level px of the truth: the `near` upper bound


@stat('lattice_hit')
def lattice_hit_stats(c: ScoreCell, recipe: NegativeRecipe) -> Dict[str, np.ndarray]:
    """hit{K}_r{r}: the share of the soft positives at radius r (the directions where the window reads) ranked within the top K; hit{K}_lattice: the expectation of hit@K over a
    uniform offset to the nearest candidate window (the place itself, then each ring, weighted as `lattice_weights` on the file's lattice): a lower bound. rank_near = the best
    rank of the centre-aligned positive and of every soft positive within NEAR_PX; hit{K}_near = [rank_near <= K]: an upper bound (some window within +-NEAR_PX is in the top K).
    NaN where the centre-aligned positive has no rank."""
    nt: NegTable = neg_table(c, recipe)
    radii: List[int] = [int(r) for r in c.meta['radii']]
    p: np.ndarray = lattice_weights(radii, *lattice_of(c))
    no_rank: np.ndarray = np.isnan(nt.rank)
    out: Dict[str, np.ndarray] = {}
    near_idx: List[int] = [i for i, r in enumerate(radii) if r <= NEAR_PX]
    soft_best: np.ndarray = np.where(np.isnan(nt.rank_soft[:, :, :, near_idx]), np.inf, nt.rank_soft[:, :, :, near_idx]).min(axis=(3, 4))
    best: np.ndarray = np.minimum(nt.rank, soft_best)
    out['rank_near'] = np.where(no_rank, np.nan, best)
    k: int
    for k in LATTICE_KS:
        out[f'hit{k}_near'] = np.where(no_rank, np.nan, (best <= k).astype(np.float64))
        centre: np.ndarray = (nt.rank <= k).astype(np.float64)
        soft_hit: np.ndarray = np.where(np.isnan(nt.rank_soft), np.nan, (nt.rank_soft <= k).astype(np.float64))
        ring: np.ndarray = nanmean(soft_hit, axis=4)
        lattice: np.ndarray = p[0] * centre
        ri: int
        r: int
        for ri, r in enumerate(radii):
            out[f'hit{k}_r{r}'] = np.where(no_rank, np.nan, ring[..., ri])
            if p[1 + ri] > 0.0:          # a ring beyond the lattice's reach (weight 0) does not enter, whether or not its windows read
                lattice = lattice + p[1 + ri] * ring[..., ri]
        out[f'hit{k}_lattice'] = np.where(no_rank, np.nan, lattice)
    return out


QUERY_COLUMNS: Tuple[str, ...] = ('slide', 'group', 'h_origin', 'ncc', 'in_val96', 'qweight')      # what a per-query frame takes from the evaluation set's query table


def per_query(cells: Sequence[ScoreCell], recipe_name: str, queries: pd.DataFrame, columns: Tuple[str, ...] = QUERY_COLUMNS) -> pd.DataFrame:
    """One row per (feature, measure, source, query) under recipe `recipe_name`: every statistic of `STATS`, the query's `columns` of the evaluation set's query table (QUERY_COLUMNS: slide, group, h_origin, ncc, in_val96, qweight), and
    `row` = `feature|measure|source`."""
    recipe: NegativeRecipe = NEGATIVES[recipe_name]
    meta: pd.DataFrame = queries.drop_duplicates('qid').set_index('qid')
    frames: List[pd.DataFrame] = []
    c: ScoreCell
    for c in cells:
        stats: Dict[str, np.ndarray] = {}
        fn: Stat
        for fn in STATS.values():
            stats.update(fn(c, recipe))
        qid: np.ndarray = c.arrays['qid'].astype(str)
        m: int
        measure: str
        for m, measure in enumerate(c.measures):
            si: int
            source: str
            for si, source in enumerate(c.sources):
                if np.isnan(stats['rank'][m, :, si]).all():
                    continue             # no statistics for this (measure, source) under this recipe: the row does not exist
                f: pd.DataFrame = pd.DataFrame({k: v[m, :, si] for k, v in stats.items()})
                f.insert(0, 'qid', qid)
                f.insert(0, 'row', row_id(c.feature, measure, source))
                f.insert(1, 'feature', c.feature)
                f.insert(2, 'measure', measure)
                f.insert(3, 'source', source)
                f.insert(4, 'recipe', recipe_name)
                frames.append(f)
    out: pd.DataFrame = pd.concat(frames, ignore_index=True)
    col: str
    for col in columns:
        out[col] = out['qid'].map(meta[col])
    return out


def safe_log(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def derived(f: pd.DataFrame) -> pd.DataFrame:
    """The log quantities of a per-query frame."""
    f = f.copy()
    f['log_z'] = safe_log(f['z'].to_numpy())
    f['log_spread'] = safe_log(f['spread'].to_numpy())
    f['log_1mc'] = safe_log(1.0 - f['consumed'].to_numpy())
    f['neglog10rank'] = -np.log10(f['rank'].to_numpy())
    f['z_id'] = f['spread'] * (1.0 - f['consumed'])         # = z; the identity e_K = z_id - t_K
    k: int
    for k in KS:
        f[f'e{k}'] = f['z'] - f[f't{k}']                    # e_K > 0: within the top K
    return f


TwinStat = Callable[[TwinCell], pd.DataFrame]
TWIN_STATS: Dict[str, TwinStat] = {}      # name -> the per-twin frame of a twin file (the columns TWIN_KEYS, then its statistics)


def twin_stat(name: str) -> Callable[[TwinStat], TwinStat]:
    return register(TWIN_STATS, name)


def per_twin(cells: Sequence[TwinCell], queries: pd.DataFrame) -> pd.DataFrame:
    """One row per (feature, measure, group, query): every statistic of `TWIN_STATS`, the query's slide, group, h_origin, ncc, in_val96, `recipe` = TWIN_RECIPE and
    `row` = `feature|measure|<the group's geometry>`."""
    meta: pd.DataFrame = queries.drop_duplicates('qid').set_index('qid')
    parts: List[pd.DataFrame] = []
    c: TwinCell
    for c in cells:
        frames: List[pd.DataFrame] = [fn(c) for fn in TWIN_STATS.values()]
        part: pd.DataFrame = frames[0]
        fr: pd.DataFrame
        for fr in frames[1:]:
            part = part.merge(fr, on=list(TWIN_KEYS))
        parts.append(part)
    out: pd.DataFrame = pd.concat(parts, ignore_index=True)
    out['recipe'] = TWIN_RECIPE
    col: str
    for col in QUERY_COLUMNS:
        out[col] = out['qid'].map(meta[col])
    return out
