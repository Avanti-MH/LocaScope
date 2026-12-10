"""The tables of the factor card: a `TableSpec` names a table kind (`TABLES`), the rows and the strata it is made of; the per-query frame (`stats.per_query`) and the per-twin frame
(`stats.per_twin`) go in, one frame a table comes out (frames of one name are the lines of one table: `merged`), and `write_tables` writes them as `long.tsv`, `table.md` (the sentence under a heading is `TABLE_NOTES`) and `tex/<table>.tex` (booktabs). Pure numpy and
pandas (no torch, no locascope, no image)."""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import Boot, Z95, mcnemar, wmean, wquantile
from ExpAndVisualization.core.card.negatives import KS
from ExpAndVisualization.core.card.stats import LATTICE_KS, derived
from ExpAndVisualization.core.contract import ID_SOURCE
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.table_render import tex

ALL: str = 'all'          # the stratum of every query of the set: the one population a table reads (the splits add rows beside it)

@dataclass(frozen=True)
class TableSpec:
    table: str                         # TABLES key
    recipe: str                        # NEGATIVES key (the conclusions' recipe comes first in an experiment)
    rows: Tuple[str, ...] = ()         # fnmatch patterns on `feature|measure|source`; empty = every row
    pair: Tuple[str, ...] = ()         # true_place: (the reference row id,); paired: (a, b) row ids; did: (a_c1, b_c1, a_c2, b_c2); contrast: n row ids; dose: optionally (a, b); decompose: optionally (a, b)
    stat: str = 'z'                    # dose, shift: the statistic ('z' = z and consumed; hit30 / hit100 = the share within the top K)
    dose: str = 'ncc'                  # dose: the queries.tsv column; the dose is 1 - ncc when it is ncc
    signs: Tuple[float, ...] = ()      # contrast: one coefficient a row id of `pair`
    frame: str = 'query'               # 'query' = the per-query frame of `per_query`; 'twin' = the per-twin frame of `per_twin`
    features: Tuple[str, ...] = ()     # gap_plane: the feature specs whose pool and twin score files are read
    echo: Tuple[str, ...] = ()         # gap_plane: features read and drawn faint, the reference points of the figure
    against: Tuple[str, ...] = ()      # gap_plane: the features each feature is paired with (the differences of x, y and z_loss), among `features` and `echo`
    y_source: str = 'photo:H'          # gap_plane: the source whose `consumed` is y; its geometry names the twin group of x
    sim_y: Tuple[str, ...] = ('sim-ad-chroma4:invH-H',)      # gap_plane: the simulation's y: the first of these sources the feature's file has; must be in the geometry of y_source's twin group (photo:H -> invH-H)
    sim_more: Tuple[str, ...] = ()     # gap_plane: further simulated sources drawn when the file has them
    tag: str = ''                      # the table's name when two tables of one kind and recipe are not lines of one table (other columns): `<table> [<recipe>, <tag>]`
    splits: Tuple[str, ...] = ()       # queries.tsv columns the table is also split by (`<column>=<value>`, each query weight 1), set by the report


def strata(pq: pd.DataFrame, spec: TableSpec) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
    """The subsets of the per-query frame, each with its weight vector: ALL (every query, weight `qweight`), then every value of each of `spec.splits`
    (`<column>=<value>`, each query weighs 1)."""
    out: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {ALL: (pq, pq['qweight'].to_numpy(dtype=np.float64))}
    col: str
    for col in spec.splits:
        v: Any
        for v in sorted(pq[col].unique()):
            part: pd.DataFrame = pq[pq[col] == v]
            out[f'{col}={v}'] = (part, np.ones(len(part)))
    return out


def select_rows(pq: pd.DataFrame, spec: TableSpec) -> List[str]:
    ids: List[str] = list(dict.fromkeys(pq['row']))
    return [r for r in ids if not spec.rows or any(fnmatch.fnmatchcase(r, p) for p in spec.rows)]


def require_rows(pq: pd.DataFrame, ids: Sequence[str], recipe: str) -> None:
    """Every row id of `ids` must have statistics under `recipe`: a table that names a row there is none of silently empty. A row with no scores at all and a row that only this recipe
    lacks are told apart."""
    scored: Set[str] = set(pq['row'])
    have: Set[str] = set(pq.loc[pq['recipe'] == recipe, 'row'])
    rid: str
    for rid in ids:
        if rid not in scored:
            raise ValueError(f'row {rid!r} has no scores under any recipe: the score files do not have this source / measure, or the feature is not scored; '
                             'run the score step of the experiment (resume)')
        if rid not in have:
            raise ValueError(f'row {rid!r} has no statistics under recipe {recipe!r}: this source has no wrong-turn scores in realistic; '
                             'list it in turn_sources, or compare it in turn-known')


Table = Callable[[pd.DataFrame, TableSpec], pd.DataFrame]
TABLES: Dict[str, Table] = {}
#: table key -> the sentence printed under its heading in table.md (`table(name, note=...)` fills it; a table file may register its own)
TABLE_NOTES: Dict[str, str] = {}
#: table key -> True when the table is one statement over ALL of `TableSpec.features` (a count or a rule across them): with a group missing it is skipped, never narrowed
TABLE_WHOLE: Dict[str, bool] = {}


def table(name: str, note: str = '', whole: bool = False) -> Callable[[Table], Table]:
    if note:
        register(TABLE_NOTES, name)(note)
    register(TABLE_WHOLE, name)(whole)
    return register(TABLES, name)


def counts_columns(boot: Boot, n: int) -> Dict[str, float]:
    return {'n': float(n), 'slides': float(len(boot.names)), 'eff_slides': boot.effective()}


POP_TOL: float = 1e-9                # the identities of the population table


def population_ratios(d: Any, a: Any, h: Any, l: Any, tk: Optional[Any]) -> Dict[str, Any]:
    """The population values from the population means (floats or arrays over resamples): d = mean sd, a = mean(s - mu), h = mean(s_self - mu), l = mean(s_self - s), tk = mean(score_K - mu)
    or None. z = a / d, spread = h / d, consumed = l / h; with tk: t = tk / d, e = z - t."""
    with np.errstate(invalid='ignore', divide='ignore'):
        out: Dict[str, Any] = {'z': a / d, 'spread': h / d, 'consumed': l / h}
        out['spread_x_1mc'] = out['spread'] * (1.0 - out['consumed'])
        if tk is not None:
            out['t'] = tk / d
            out['e'] = out['z'] - out['t']
    return out


def population_arrays(f: pd.DataFrame, s_pos: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """The per-query terms whose means make the population values: d = sd, a = s - mu, h = s_self - mu, l = s_self - s, and tk{K} = score_K - mu = t_K x sd (score_K = mu + t_K x sd).
    `s_pos` replaces the positive's score s (the soft positives' ring); a and l both use the replaced s, so z = spread x (1 - consumed) holds for it."""
    mu: np.ndarray = f['mu'].to_numpy(dtype=np.float64)
    sd: np.ndarray = f['sd'].to_numpy(dtype=np.float64)
    s: np.ndarray = f['s_pos'].to_numpy(dtype=np.float64) if s_pos is None else s_pos
    own: np.ndarray = f['s_self'].to_numpy(dtype=np.float64)
    out: Dict[str, np.ndarray] = {'d': sd, 'a': s - mu, 'h': own - mu, 'l': own - s}
    k: int
    for k in KS:
        out[f'tk{k}'] = f[f't{k}'].to_numpy(dtype=np.float64) * sd
    return out


def population_side(arr: Dict[str, np.ndarray], w: np.ndarray, boot: Boot, ok: np.ndarray, k: Optional[int]) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """The population values of one row on the queries `ok` (all terms finite there): the point values and the values of every resample (ratios of resampled means);
    with k the tail t and e at K."""
    names: List[str] = ['d', 'a', 'h', 'l'] + ([f'tk{k}'] if k is not None else [])
    pts: Dict[str, float] = {}
    bts: Dict[str, np.ndarray] = {}
    v: str
    for v in names:
        x: np.ndarray = np.where(ok, arr[v], np.nan)
        pts[v] = wmean(x, w)
        bts[v] = boot.resampled_means(x, w)
    tk_p: Optional[float] = pts[f'tk{k}'] if k is not None else None
    tk_b: Optional[np.ndarray] = bts[f'tk{k}'] if k is not None else None
    point: Dict[str, Any] = population_ratios(pts['d'], pts['a'], pts['h'], pts['l'], tk_p)
    boots: Dict[str, Any] = population_ratios(bts['d'], bts['a'], bts['h'], bts['l'], tk_b)
    if np.isfinite(point['z']) and np.isfinite(point['spread_x_1mc']):
        assert abs(point['z'] - point['spread_x_1mc']) <= POP_TOL, 'population: z != spread x (1 - consumed)'
    if k is not None and np.isfinite(point['e']) and np.isfinite(point['spread_x_1mc']):
        assert abs(point['e'] - (point['spread_x_1mc'] - point['t'])) <= POP_TOL, 'population: e_K != spread x (1 - consumed) - t_K'
    return point, boots


def population_gap(arr: Dict[str, np.ndarray], ident: Dict[str, np.ndarray], w: np.ndarray, boot: Boot, ok: np.ndarray) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """The population `consumed`, `spread` and z of a source `arr` and its `z_loss` = 1 - z(arr) / z(ident) on the queries `ok` (all terms of both finite there), `ident` being the same
    queries' source without the domain gap (`wsi:raw`), and `z_ident` = z of `ident`: the point values and the values of every resample. Unlike `consumed`, `z_loss` does not rise when the
    source's vectors all move away from the negatives (mu falls, L and H grow together; a rank does not change)."""
    p_pts: Dict[str, float]
    p_bts: Dict[str, np.ndarray]
    i_pts: Dict[str, float]
    i_bts: Dict[str, np.ndarray]
    p_pts, p_bts = population_side(arr, w, boot, ok, None)
    i_pts, i_bts = population_side(ident, w, boot, ok, None)
    with np.errstate(invalid='ignore', divide='ignore'):
        pts: Dict[str, float] = {'consumed': p_pts['consumed'], 'spread': p_pts['spread'], 'z': p_pts['z'], 'z_ident': i_pts['z'], 'z_loss': 1.0 - p_pts['z'] / i_pts['z']}
        bts: Dict[str, np.ndarray] = {'consumed': p_bts['consumed'], 'spread': p_bts['spread'], 'z': p_bts['z'], 'z_ident': i_bts['z'], 'z_loss': 1.0 - p_bts['z'] / i_bts['z']}
    return pts, bts


def population_values(arrs: Sequence[Dict[str, np.ndarray]], w: np.ndarray, boot: Boot) -> Tuple[Dict[str, float], Dict[str, np.ndarray], int]:
    """The columns of one population row, name -> (point, resamples), and the number of queries behind z. One array set: the row itself; two: the difference a - b on
    the queries where both are finite (the values and the resamples subtracted). The base values (z, spread, consumed, spread_x_1mc) use the queries with finite d, a,
    h, l; t_K and e_K use those that also have a finite tk{K}, z of that set standing in e_K = z - t_K so the identity is exact."""
    pts: Dict[str, float] = {}
    bts: Dict[str, np.ndarray] = {}
    n_base: int = 0
    k: Optional[int]
    for k in (None, *KS):
        terms: List[str] = ['d', 'a', 'h', 'l'] + ([f'tk{k}'] if k is not None else [])
        ok: np.ndarray = w > 0
        arr: Dict[str, np.ndarray]
        v: str
        for arr in arrs:
            for v in terms:
                ok = ok & np.isfinite(arr[v])
        sides: List[Tuple[Dict[str, float], Dict[str, np.ndarray]]] = [population_side(arr, w, boot, ok, k) for arr in arrs]
        names: Tuple[str, ...] = ('z', 'spread', 'consumed', 'spread_x_1mc') if k is None else ('t', 'e')
        nm: str
        for nm in names:
            col: str = nm if k is None else f'{nm}{k}'
            if len(sides) == 2:
                pts[col] = sides[0][0][nm] - sides[1][0][nm]
                bts[col] = sides[0][1][nm] - sides[1][1][nm]
            else:
                pts[col] = sides[0][0][nm]
                bts[col] = sides[0][1][nm]
        if k is None:
            n_base = int(ok.sum())
    return pts, bts, n_base


def population_row(rid: str, st: str, arrs: Sequence[Dict[str, np.ndarray]], w: np.ndarray, boot: Boot) -> Dict[str, Any]:
    pts: Dict[str, float]
    bts: Dict[str, np.ndarray]
    n: int
    pts, bts, n = population_values(arrs, w, boot)
    row: Dict[str, Any] = {'row': rid, 'col': st, 'n': float(n), 'slides': float(len(boot.names))}
    col: str
    for col in ('z', 'spread', 'consumed', 'spread_x_1mc', *(f't{k}' for k in KS), *(f'e{k}' for k in KS)):
        fin: np.ndarray = bts[col][np.isfinite(bts[col])]
        row[col] = pts[col]
        row[f'{col}_lo'], row[f'{col}_hi'] = (tuple(float(p) for p in np.percentile(fin, Z95)) if len(fin) else (float('nan'), float('nan')))
    return row


@table('population')
def population_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The population statistics: every query's own mu is subtracted first, then the queries are averaged (weights as the other tables). D = mean sd, A = mean(s - mu),
    H = mean(s_self - mu), L = mean(s_self - s), T_K = mean(score_K - mu); z = A / D, spread = H / D, consumed = L / H (so z = spread x (1 - consumed) exactly), t_K = T_K / D,
    e_K = z - t_K. Each with a slide-bootstrap interval of the ratio of the resampled means. With `pair` (a, b): extra rows `a - b` whose columns are the differences
    of the population values (the intervals from the same resamples)."""
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(pq[pq['recipe'] == spec.recipe], spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            out.append(population_row(rid, st, [population_arrays(f)], w[m], Boot(f['slide'].to_numpy())))
        if len(spec.pair) == 2:
            fa: pd.DataFrame
            fb: pd.DataFrame
            ww: np.ndarray
            fa, fb, ww = aligned(sub, spec.pair[0], spec.pair[1], w)
            out.append(population_row(f'{spec.pair[0]} - {spec.pair[1]}', st, [population_arrays(fa), population_arrays(fb)], ww, Boot(fa['slide'].to_numpy())))
    return pd.DataFrame(out)


@table('rank', note='R@K = the centre-aligned positive (the position is known: a ceiling). R@K_lattice = the expectation over a uniform offset to the nearest candidate window '
                    '(the file\'s lattice: a window scorer\'s `tile_size` plus its half-tile offset lattice): READ THIS COLUMN for conclusions, a lower bound (in a real search the windows '
                    'within +-256 px also count as found). R@K_near = some window within +-256 px (the centre or a soft positive) is in the top K: the upper bound.')
def rank_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """R@1 / R@30 / R@100 with their intervals, the share of queries resolved at each K, the median rank. R@K is the centre-aligned read (the position is known: a ceiling);
    R@K_lattice (K = 30, 100) is the expectation over a uniform offset to the nearest lattice window (the lattice's spacing is the population's `stride`): the conclusions read
    that column. In a real search the neighbouring windows within +-256 px also count as found, so it is a lower bound."""
    out: List[Dict[str, Any]] = []
    rid: str
    st: str
    for st, (sub, w) in strata(derived(pq[pq['recipe'] == spec.recipe]), spec).items():
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            boot: Boot = Boot(f['slide'].to_numpy())
            row: Dict[str, Any] = {'row': rid, 'col': st, **counts_columns(boot, len(f))}
            k: int
            for k in KS:
                row[f'R@{k}'] = wmean(f[f'hit{k}'].to_numpy(), w[m])
                row[f'R@{k}_lo'], row[f'R@{k}_hi'] = boot.interval(f[f'hit{k}'].to_numpy(), w[m])
                row[f'resolved@{k}'] = wmean(f[f'resolved{k}'].to_numpy(), w[m])
            for k in LATTICE_KS:
                row[f'R@{k}_lattice'] = wmean(f[f'hit{k}_lattice'].to_numpy(), w[m])
                row[f'R@{k}_lattice_lo'], row[f'R@{k}_lattice_hi'] = boot.interval(f[f'hit{k}_lattice'].to_numpy(), w[m])
                row[f'R@{k}_near'] = wmean(f[f'hit{k}_near'].to_numpy(), w[m])
                row[f'R@{k}_near_lo'], row[f'R@{k}_near_hi'] = boot.interval(f[f'hit{k}_near'].to_numpy(), w[m])
            row['median_rank'] = wquantile(f['rank'].to_numpy(), w[m], [0.5])[0]
            out.append(row)
    return pd.DataFrame(out)


@table('parts', note='`consumed` and `spread` carry the query domain\'s common shift (it does not change a rank): do not compare them across features or scorers; compare with `margin`.')
def parts_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """z, spread, consumed and their logs, and the tail (t_K and e_K = z - t_K for K in KS; e_K > 0 means within the top K): p10 / 25 / 50 / 75 / 90 and the mean,
    with the mean's interval. `consumed` and `spread` carry the query domain's common shift (it does not change a rank), so they cannot be compared across features or
    scorers; the `margin` table is the comparison."""
    out: List[Dict[str, Any]] = []
    cols: Tuple[str, ...] = ('z', 'spread', 'consumed', 'log_z', 'log_spread', 'log_1mc',
                             *(f't{k}' for k in KS), *(f'e{k}' for k in KS))
    st: str
    for st, (sub, w) in strata(derived(pq[pq['recipe'] == spec.recipe]), spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            boot: Boot = Boot(f['slide'].to_numpy())
            row: Dict[str, Any] = {'row': rid, 'col': st, **counts_columns(boot, len(f))}
            c: str
            for c in cols:
                x: np.ndarray = f[c].to_numpy()
                q: List[float] = wquantile(x, w[m], (0.1, 0.25, 0.5, 0.75, 0.9))
                row.update({f'{c}_p{p}': v for p, v in zip((10, 25, 50, 75, 90), q)})
                row[f'{c}_mean'] = wmean(x, w[m])
                row[f'{c}_lo'], row[f'{c}_hi'] = boot.interval(x, w[m])
            out.append(row)
    return pd.DataFrame(out)


@table('decompose')
def decompose_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """mean log z = mean log spread + mean log(1 - consumed) on the queries with z > 0, and the share of queries with z <= 0. With `pair` (a, b): the difference of
    the two rows on the queries where both z > 0, split the same way."""
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(derived(pq[pq['recipe'] == spec.recipe]), spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            ww: np.ndarray = w[m]
            pos: np.ndarray = (f['z'] > 0).to_numpy()
            out.append({'row': rid, 'col': st, 'n': float(len(f)), 'share_z_le0': wmean((~pos).astype(np.float64), ww),
                        'mean_log_z': wmean(f['log_z'].to_numpy()[pos], ww[pos]), 'mean_log_spread': wmean(f['log_spread'].to_numpy()[pos], ww[pos]),
                        'mean_log_1mc': wmean(f['log_1mc'].to_numpy()[pos], ww[pos])})
            # the tail identity e_K = spread x (1 - consumed) - t_K on the means (all queries where the three are finite)
            k: int
            for k in KS:
                ok: np.ndarray = np.isfinite(f['z_id'].to_numpy()) & np.isfinite(f[f't{k}'].to_numpy()) & np.isfinite(f[f'e{k}'].to_numpy())
                out[-1][f'mean_spread_1mc@{k}'] =wmean(f['z_id'].to_numpy()[ok], ww[ok])
                out[-1][f'mean_t{k}'] = wmean(f[f't{k}'].to_numpy()[ok], ww[ok])
                out[-1][f'mean_e{k}'] = wmean(f[f'e{k}'].to_numpy()[ok], ww[ok])
        if len(spec.pair) == 2:
            a: pd.DataFrame = sub[sub['row'] == spec.pair[0]].set_index('qid')
            b: pd.DataFrame = sub[sub['row'] == spec.pair[1]].set_index('qid')
            both: pd.Index = a.index.intersection(b.index)
            both = both[((a.loc[both, 'z'] > 0) & (b.loc[both, 'z'] > 0)).to_numpy()]
            wq: np.ndarray = np.ones(len(both))
            out.append({'row': f'{spec.pair[0]} - {spec.pair[1]}', 'col': st, 'n': float(len(both)),
                        'mean_log_z': wmean((a.loc[both, 'log_z'] - b.loc[both, 'log_z']).to_numpy(), wq),
                        'mean_log_spread': wmean((a.loc[both, 'log_spread'] - b.loc[both, 'log_spread']).to_numpy(), wq),
                        'mean_log_1mc': wmean((a.loc[both, 'log_1mc'] - b.loc[both, 'log_1mc']).to_numpy(), wq)})
    return pd.DataFrame(out)


def aligned(f: pd.DataFrame, a: str, b: str, w: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The queries two rows have in common, in the same order, with their weights."""
    fa: pd.DataFrame = f[f['row'] == a].set_index('qid')
    fb: pd.DataFrame = f[f['row'] == b].set_index('qid')
    wa: pd.Series = pd.Series(w, index=f.index)[f['row'] == a]
    wa.index = fa.index
    both: pd.Index = fa.index.intersection(fb.index)
    return fa.loc[both], fb.loc[both], wa.loc[both].to_numpy()


@table('paired', note='hit<K>_only_a / _only_b are counts of queries (unweighted).')
def paired_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Row `a` against row `b` on the same queries: the mean, median and win rate of the differences in z, consumed, log spread and -log10 rank, and McNemar on hit@K
    (`hit<K>_only_a` / `_only_b` are counts of queries, unweighted)."""
    out: List[Dict[str, Any]] = []
    require_rows(pq, spec.pair, spec.recipe)
    st: str
    for st, (sub, w) in strata(derived(pq[pq['recipe'] == spec.recipe]), spec).items():
        fa: pd.DataFrame
        fb: pd.DataFrame
        ww: np.ndarray
        fa, fb, ww = aligned(sub, spec.pair[0], spec.pair[1], w)
        boot: Boot = Boot(fa['slide'].to_numpy())
        row: Dict[str, Any] = {'row': f'{spec.pair[0]} - {spec.pair[1]}', 'col': st, **counts_columns(boot, len(fa))}
        q: str
        for q in ('z', 'consumed', 'log_spread', 'neglog10rank', 'hit30_lattice', 'hit100_lattice'):
            d: np.ndarray = (fa[q] - fb[q]).to_numpy()
            row[f'd_{q}'] = wmean(d, ww)
            row[f'd_{q}_lo'], row[f'd_{q}_hi'] = boot.interval(d, ww)
            row[f'd_{q}_median'] = wquantile(d, ww, [0.5])[0]
            row[f'd_{q}_win'] = wmean((d > 0).astype(np.float64), ww)
        k: int
        for k in KS:
            ha: np.ndarray = fa[f'hit{k}'].to_numpy() > 0
            hb: np.ndarray = fb[f'hit{k}'].to_numpy() > 0
            only_a: int = int((ha & ~hb).sum())
            only_b: int = int((hb & ~ha).sum())
            row.update({f'hit{k}_only_a': float(only_a), f'hit{k}_only_b': float(only_b), f'hit{k}_p': mcnemar(only_a, only_b)})
        out.append(row)
    return pd.DataFrame(out)


CONTRAST_STATS: Tuple[str, ...] = ('neglog10rank', 'hit30', 'hit100', 'hit30_lattice', 'hit100_lattice', 'hit300_lattice', 'z')
DID_SIGNS: Tuple[float, ...] = (1.0, -1.0, -1.0, 1.0)


def contrast_label(signs: Sequence[float], pair: Sequence[str]) -> str:
    """The `row` label of a contrast table: `<sign> <row id>` for each term (the one place that writes it; a figure looks the row up by it)."""
    return ' '.join(f'{s:+g} {r}' for s, r in zip(signs, pair))


def contrast_rows(pq: pd.DataFrame, spec: TableSpec, label: str, prefix: str) -> pd.DataFrame:
    """sum_i signs[i] x y(pair[i]) per query for each of CONTRAST_STATS, on the queries every row of `pair` has: the weighted mean and its interval over slides, a row a stratum.
    The weight of a query is its stratum's (the first row's queries)."""
    if len(spec.signs) != len(spec.pair):
        raise ValueError(f'{spec.table}: {len(spec.pair)} rows but {len(spec.signs)} signs')
    require_rows(pq, spec.pair, spec.recipe)
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(derived(pq[pq['recipe'] == spec.recipe]), spec).items():
        frames: List[pd.DataFrame] = [sub[sub['row'] == r].set_index('qid') for r in spec.pair]
        common: pd.Index = frames[0].index
        fr: pd.DataFrame
        for fr in frames[1:]:
            common = common.intersection(fr.index)
        w0: pd.Series = pd.Series(w, index=sub.index)[sub['row'] == spec.pair[0]]
        w0.index = frames[0].index
        wq: np.ndarray = w0.loc[common].to_numpy()
        boot: Boot = Boot(frames[0].loc[common, 'slide'].to_numpy())
        row: Dict[str, Any] = {'row': label, 'col': st, **counts_columns(boot, len(common))}
        q: str
        for q in CONTRAST_STATS:
            d: np.ndarray = sum(s * fr.loc[common, q].to_numpy() for s, fr in zip(spec.signs, frames))
            row[f'{prefix}_{q}'] = wmean(d, wq)
            row[f'{prefix}_{q}_lo'], row[f'{prefix}_{q}_hi'] = boot.interval(d, wq)
        out.append(row)
    return pd.DataFrame(out)


@table('contrast')
def contrast_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """sum_i signs[i] x y(pair[i]) per query (a difference, a difference of differences, a triple difference) for -log10 rank, hit@30, hit@100, their lattice versions and z."""
    return contrast_rows(pq, spec, contrast_label(spec.signs, spec.pair), 'contrast')


@table('did')
def did_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """[y(a, c1) - y(b, c1)] - [y(a, c2) - y(b, c2)] per query, the four row ids in `pair` (a `contrast` with signs 1, -1, -1, 1), weighted as the stratum."""
    if len(spec.pair) != len(DID_SIGNS):
        raise ValueError(f'did: four row ids (a_c1, b_c1, a_c2, b_c2), got {len(spec.pair)}')
    return contrast_rows(pq, replace(spec, signs=DID_SIGNS), ' ; '.join(spec.pair), 'did')


MARGIN_KS: Tuple[int, ...] = (30, 100)


def margin_terms(fa: pd.DataFrame, fb: pd.DataFrame, k: int) -> Dict[str, np.ndarray]:
    """The margin of source rows `fa` against their `wsi:raw` rows `fb` (same queries, same order), in z units, at K:
    base = z(id) - t_K(id) (the lead over the K-th negative with no gap: discrimination), loss = z(id) - z(src) (what the correct window loses: invariance),
    tail = t_K(src) - t_K(id) (how much the K-th negative rises: confusers), e = base - loss - tail = z(src) - t_K(src)."""
    z_id: np.ndarray = fb['z'].to_numpy(dtype=np.float64)
    z_src: np.ndarray = fa['z'].to_numpy(dtype=np.float64)
    base: np.ndarray = z_id - fb[f't{k}'].to_numpy(dtype=np.float64)
    loss: np.ndarray = z_id - z_src
    tail: np.ndarray = fa[f't{k}'].to_numpy(dtype=np.float64) - fb[f't{k}'].to_numpy(dtype=np.float64)
    return {'base': base, 'loss': loss, 'tail': tail, 'e': base - loss - tail}


@table('margin', note='base = z(id) - t_K(id) (no gap: discrimination); loss = z(id) - z(source) (invariance); tail = t_K(source) - t_K(id) (confusers); e_K = base - loss - tail; '
                      'share_e_pos = R@K (centre-aligned).')
def margin_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """For each row (feature|measure|source, source other than wsi:raw) against the wsi:raw row of the same feature|measure under the same recipe: base, loss and tail
    (`margin_terms`) at K = 30, 100 (loss does not depend on K), e_K = base - loss - tail with its p10 / 25 / 50 / 75 / 90 and the share of e_K > 0 (= R@K, centre-aligned).
    Means with their intervals over slides, on the queries where all four terms are finite."""
    out: List[Dict[str, Any]] = []
    sub0: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    rids: List[str] = [r for r in select_rows(sub0, spec) if not r.endswith('|' + ID_SOURCE)]
    require_rows(pq, [r.rsplit('|', 1)[0] + '|' + ID_SOURCE for r in rids], spec.recipe)
    st: str
    for st, (sub, w) in strata(sub0, spec).items():
        rid: str
        for rid in rids:
            fa: pd.DataFrame
            fb: pd.DataFrame
            ww: np.ndarray
            fa, fb, ww = aligned(sub, rid, rid.rsplit('|', 1)[0] + '|' + ID_SOURCE, w)
            boot: Boot = Boot(fa['slide'].to_numpy())
            row: Dict[str, Any] = {'row': rid, 'col': st, **counts_columns(boot, len(fa))}
            k: int
            for k in MARGIN_KS:
                t: Dict[str, np.ndarray] = margin_terms(fa, fb, k)
                ok: np.ndarray = np.ones(len(fa), dtype=bool)
                x: np.ndarray
                for x in t.values():
                    ok &= np.isfinite(x)
                names: Tuple[str, ...] = ('base', 'loss', 'tail', 'e') if k == MARGIN_KS[0] else ('base', 'tail', 'e')
                nm: str
                for nm in names:
                    col: str = 'loss' if nm == 'loss' else f'{nm}{k}'
                    v: np.ndarray = np.where(ok, t[nm], np.nan)
                    row[col] = wmean(v, ww)
                    row[f'{col}_lo'], row[f'{col}_hi'] = boot.interval(v, ww)
                e: np.ndarray = np.where(ok, t['e'], np.nan)
                row.update({f'e{k}_p{p}': v for p, v in zip((10, 25, 50, 75, 90), wquantile(e, ww, (0.1, 0.25, 0.5, 0.75, 0.9)))})
                row[f'share_e{k}_pos'] = wmean(np.where(ok, (t['e'] > 0).astype(np.float64), np.nan), ww)
            out.append(row)
    return pd.DataFrame(out)


@table('dose')
def dose_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """A per-query statistic against a dose column: Spearman's rho and the mean of the statistic in each third of the dose, with the third's query count. With `pair` (a, b) the
    statistic is the per-query difference stat(a) - stat(b) (the same queries, matched by qid); without, the statistic of each selected row."""
    out: List[Dict[str, Any]] = []
    sub: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    labelled: List[Tuple[str, pd.Series, pd.Series]] = []        # (row label, dose, statistic) a line of the table
    if len(spec.pair) == 2:
        require_rows(pq, spec.pair, spec.recipe)
        fa: pd.DataFrame = sub[sub['row'] == spec.pair[0]].set_index('qid')
        fb: pd.DataFrame = sub[sub['row'] == spec.pair[1]].set_index('qid')
        both: pd.Index = fa.index.intersection(fb.index)
        labelled.append((f'{spec.pair[0]} - {spec.pair[1]}', fa.loc[both, spec.dose], fa.loc[both, spec.stat] - fb.loc[both, spec.stat]))
    else:
        rid: str
        for rid in select_rows(sub, spec):
            f: pd.DataFrame = sub[sub['row'] == rid]
            labelled.append((rid, f[spec.dose], f[spec.stat]))
    label: str
    dose_col: pd.Series
    stat_col: pd.Series
    for label, dose_col, stat_col in labelled:
        dose: pd.Series = (1.0 - dose_col) if spec.dose == 'ncc' else dose_col
        ok: pd.Series = dose.notna() & stat_col.notna()
        x: pd.Series = dose[ok]
        y: pd.Series = stat_col[ok]
        thirds: np.ndarray = np.quantile(x, [1 / 3, 2 / 3]) if len(x) else np.array([np.nan, np.nan])
        grp: np.ndarray = np.digitize(x.to_numpy(), thirds)
        row: Dict[str, Any] = {'row': label, 'col': f'{spec.stat} ~ {spec.dose}', 'n': float(len(x)), 'spearman': float(x.corr(y, method='spearman'))}
        g: int
        for g in range(3):
            row[f'n_third{g + 1}'] = float((grp == g).sum())
            row[f'mean_third{g + 1}'] = float(y.to_numpy()[grp == g].mean()) if (grp == g).any() else float('nan')
        out.append(row)
    return pd.DataFrame(out)


SHIFT_HIT_STATS: Tuple[str, ...] = tuple(f'hit{k}' for k in LATTICE_KS)


@table('shift')
def shift_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """z_r and consumed_r against the soft positives' radius (the mean, with its interval); with `stat` hit30 / hit100, the share of the soft positives within the top K
    (`hit<K>_r`) instead."""
    out: List[Dict[str, Any]] = []
    radii: List[int] = sorted(int(c[len('z_r'):]) for c in pq.columns if c.startswith('z_r') and c[3:].isdigit())
    measures: Tuple[str, ...] = (spec.stat,) if spec.stat in SHIFT_HIT_STATS else ('z', 'consumed')
    st: str
    for st, (sub, w) in strata(pq[pq['recipe'] == spec.recipe], spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            boot: Boot = Boot(f['slide'].to_numpy())
            r: int
            for r in radii:
                row: Dict[str, Any] = {'row': rid, 'col': f'{st} r{r}', 'radius': float(r), 'n': float(len(f))}
                c: str
                for c in measures:
                    x: np.ndarray = f[f'{c}_r{r}'].to_numpy()
                    row[f'{c}_r'] = wmean(x, w[m])
                    row[f'{c}_r_lo'], row[f'{c}_r_hi'] = boot.interval(x, w[m])
                out.append(row)
    return pd.DataFrame(out)


TRUE_PLACE_BINS: np.ndarray = np.linspace(-1.0, 1.0, 101)          # the overlap's histogram: bins of width 0.02 over the cosine's range
TRUE_PLACE_QS: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
TRUE_PLACE_NAN: Dict[str, float] = {'n_paired': np.nan, 'd_mean': np.nan, 'd_lo': np.nan, 'd_hi': np.nan, 'overlap': np.nan, 'overlap_lo': np.nan, 'overlap_hi': np.nan}


def unit_histograms(x: np.ndarray, w: np.ndarray, code: np.ndarray, units: int) -> np.ndarray:
    """float [units, len(TRUE_PLACE_BINS) - 1]: the weighted histogram of `x` of each unit (`code` = the unit of each value, as `Boot.code`); a value outside the bins
    goes to the nearest end bin. Non-finite x or w <= 0 are left out."""
    ok: np.ndarray = np.isfinite(x) & (w > 0)
    b: np.ndarray = np.clip(np.digitize(x[ok], TRUE_PLACE_BINS) - 1, 0, len(TRUE_PLACE_BINS) - 2)
    out: np.ndarray = np.zeros((units, len(TRUE_PLACE_BINS) - 1))
    np.add.at(out, (code[ok], b), w[ok])
    return out


def overlap_coefficient(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    """sum over the bins of min(ha / sum ha, hb / sum hb), along the last axis (NaN where a histogram is empty): 1 = the same distribution, 0 = disjoint."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.minimum(ha / ha.sum(-1, keepdims=True), hb / hb.sum(-1, keepdims=True)).sum(-1)


@table('true_place', note='s_pos = the query\'s score at its true place (the right quarter turn, centre-aligned): the position is known, so it describes how alike the '
                          'domains are to the scorer, it is not a search result. For a window scorer with a cosine per tile and the mean (slidewin) it is the FM cosine '
                          'between the image and the scan at the true place. d = row - reference per query (the queries both have); overlap = the overlap coefficient of '
                          'the two weighted histograms (bins 0.02) on those queries; intervals: 95 % slide bootstrap.')
def true_place_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Per row of `spec.rows` (and stratum): n, slides, eff_slides, the weighted p10 / p25 / p50 / p75 / p90 and mean of s_pos with the mean's interval; against the
    reference row `spec.pair[0]` (not on the reference itself): n_paired, d_mean with its interval, overlap with its interval. Columns: row, col, reference, n, slides,
    eff_slides, p10, p25, p50, p75, p90, mean, mean_lo, mean_hi, n_paired, d_mean, d_lo, d_hi, overlap, overlap_lo, overlap_hi."""
    if len(spec.pair) != 1:
        raise ValueError(f'true_place: pair = (the reference row id,), got {spec.pair}')
    ref: str = spec.pair[0]
    sub0: pd.DataFrame = pq[pq['recipe'] == spec.recipe]
    ids: List[str] = select_rows(sub0, spec)
    require_rows(pq, ids + [ref], spec.recipe)
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(sub0, spec).items():
        rid: str
        for rid in ids:
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            x: np.ndarray = f['s_pos'].to_numpy(dtype=np.float64)
            boot: Boot = Boot(f['slide'].to_numpy())
            row: Dict[str, Any] = {'row': rid, 'col': st, 'reference': ref, **counts_columns(boot, len(f))}
            row.update({f'p{int(round(100 * q))}': v for q, v in zip(TRUE_PLACE_QS, wquantile(x, w[m], TRUE_PLACE_QS))})
            row['mean'] = wmean(x, w[m])
            row['mean_lo'], row['mean_hi'] = boot.interval(x, w[m])
            row.update(TRUE_PLACE_NAN)
            if rid != ref:
                fa: pd.DataFrame
                fb: pd.DataFrame
                wa: np.ndarray
                fa, fb, wa = aligned(sub, rid, ref, w)                    # the queries both rows have, same order, the row's weights
                xa: np.ndarray = fa['s_pos'].to_numpy(dtype=np.float64)
                xb: np.ndarray = fb['s_pos'].to_numpy(dtype=np.float64)
                ok: np.ndarray = np.isfinite(xa) & np.isfinite(xb)
                bp: Boot = Boot(fa['slide'].to_numpy())
                d: np.ndarray = xa - xb
                ha: np.ndarray = unit_histograms(np.where(ok, xa, np.nan), wa, bp.code, len(bp.names))
                hb: np.ndarray = unit_histograms(np.where(ok, xb, np.nan), wa, bp.code, len(bp.names))
                res: np.ndarray = overlap_coefficient(bp.counts @ ha, bp.counts @ hb)            # one value a resample
                res = res[np.isfinite(res)]
                row.update(n_paired=float(ok.sum()), d_mean=wmean(d, wa), overlap=float(overlap_coefficient(ha.sum(0), hb.sum(0))))
                row['d_lo'], row['d_hi'] = bp.interval(d, wa)
                row['overlap_lo'], row['overlap_hi'] = (tuple(float(v) for v in np.percentile(res, Z95)) if len(res) else (np.nan, np.nan))
            out.append(row)
    return pd.DataFrame(out)


def table_name(table: str, recipe: str, tag: str = '') -> str:
    """The name of a card table: `<table> [<recipe>]`, or `<table> [<recipe>, <tag>]`. The one place that writes it: the report's headings, the `stage3` column of long.tsv,
    the tex file names and the figures that look a table up all come from here."""
    return f'{table} [{", ".join(p for p in (recipe, tag) if p)}]'


KEY_COLUMNS: Tuple[str, str] = ('row', 'col')        # what names a line within a table (`lookup`)


def merged(frames: Sequence[Tuple[str, pd.DataFrame]]) -> List[Tuple[str, pd.DataFrame]]:
    """One frame a name, in first-seen order: the frames of one name are the lines of one table (an experiment lists a `paired` spec a pair; they are one `paired` table).
    Empty frames are left out. Frames of one name with other columns, or with a (row, col) another frame of the name already has, are a ValueError: they are not one table
    (give one of them a `TableSpec.tag`)."""
    by_name: Dict[str, List[pd.DataFrame]] = {}
    name: str
    fr: pd.DataFrame
    for name, fr in frames:
        if len(fr):
            by_name.setdefault(name, []).append(fr)
    out: List[Tuple[str, pd.DataFrame]] = []
    parts: List[pd.DataFrame]
    for name, parts in by_name.items():
        if len(parts) > 1:
            columns: List[str] = list(parts[0].columns)
            if any(list(p.columns) != columns for p in parts):
                raise ValueError(f'{name}: {len(parts)} tables of this name do not have the same columns; they are not the lines of one table: give one a TableSpec.tag')
            keys: pd.DataFrame = pd.concat([p[list(KEY_COLUMNS)].drop_duplicates() for p in parts], ignore_index=True)
            twice: pd.DataFrame = keys[keys.duplicated()]
            if len(twice):
                raise ValueError(f'{name}: the line {tuple(twice.iloc[0])} is in two tables of this name: the same TableSpec twice, or two tables that need a TableSpec.tag')
        out.append((name, pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]))
    return out


def long_table(frames: Sequence[Tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """All the tables one below the other: the columns row, col, stage3 (= the table's name), then the numbers of each."""
    longs: List[pd.DataFrame] = []
    name: str
    fr: pd.DataFrame
    for name, fr in frames:
        if len(fr):
            fr = fr.copy()
            fr.insert(2, 'stage3', name)
            longs.append(fr)
    return pd.concat(longs, ignore_index=True)


def lookup(long: pd.DataFrame, stage3: str, row: str, col: str) -> Optional[pd.Series]:
    """The line of the long table for table `stage3`, row id `row` and stratum `col`; None where there is none."""
    hit: pd.DataFrame = long[(long['stage3'] == stage3) & (long['row'] == row) & (long['col'] == col)]
    return hit.iloc[0] if len(hit) else None


TEX_DIR: str = 'tex'                     # under a report folder: one booktabs file a card table


def tex_name(name: str) -> str:
    """A table's heading as a file name: every run of characters other than letters and digits becomes one '_'."""
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')


def write_tables(frames: Sequence[Tuple[str, pd.DataFrame]], out: Path, header: str = '') -> None:
    """long.tsv (`long_table`), table.md (`header` first, then each table with its note) and tex/ (`write_tex`), of the frames merged by name (`merged`)."""
    frames = merged(frames)
    out.mkdir(parents=True, exist_ok=True)
    md: List[str] = [header, ''] if header else []
    name: str
    fr: pd.DataFrame
    for name, fr in frames:
        if not len(fr):
            continue
        fr = fr.copy()
        fr.insert(2, 'stage3', name)
        note: str = TABLE_NOTES.get(name.partition(' [')[0], '')
        md += [f'## {name}', ''] + ([f'*{note}*', ''] if note else []) + ['| ' + ' | '.join(fr.columns) + ' |', '|' + '---|' * len(fr.columns)]
        for _, r in fr.iterrows():
            md.append('| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
        md.append('')
    long_table(frames).to_csv(out / 'long.tsv', sep='\t', index=False)
    (out / 'table.md').write_text('\n'.join(md))
    write_tex(frames, out / TEX_DIR)


def write_tex(frames: Sequence[Tuple[str, pd.DataFrame]], tex_dir: Path) -> None:
    """One booktabs file a table in `tex_dir`, named by `tex_name`; the folder belongs to this function: the last report's files go first, so a renamed table leaves no
    stale file. Two names that make one file name stop."""
    names: List[str] = [tex_name(name) for name, fr in frames if len(fr)]
    if len(set(names)) != len(names):
        raise ValueError(f'write_tex: two tables share a file name: {sorted(n for n in names if names.count(n) > 1)}')
    tex_dir.mkdir(parents=True, exist_ok=True)
    old: Path
    for old in tex_dir.glob('*.tex'):
        old.unlink()
    name: str
    fr: pd.DataFrame
    for name, fr in frames:
        if not len(fr):
            continue
        head: List[str] = [str(c) for c in fr.columns]
        rows: List[List[str]] = [[f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r] for _, r in fr.iterrows()]
        text: int = next((i for i, c in enumerate(fr.columns) if pd.api.types.is_numeric_dtype(fr[c])), len(head))      # leading non-numeric columns: left
        (tex_dir / f'{tex_name(name)}.tex').write_text(tex((head, rows), 'l' * text + 'r' * (len(head) - text)))


