"""The leave-one-family-out `outside` test on twins, shared by C (`C_outside_domains`: the representations are FM / CoAE / image statistics) and D (`D_signal_choice`, the mirror
experiment: the representations are the phase signals): the twin groups and their roles, the score -> distance table, the statistic (`TWIN_STATS['outside']`), its tables and its figure.
A representation joins the test by its `ScoreKind` (`core.features.registry.score_kind`; `DISTANCES` turns its `meaning` into a distance) and its twin score file; nothing else here knows which representation it is.
The last sections are the gap plane (`gap_plane` table and figure, and the rules C, D and F read it by): x = `effect` of this test, y = `consumed` of the same feature's pool score file.

Per place and per left-out family k: the cloud = the WSI + the 8 draws of each of the other four families; the targets = the photo, the 8 draws of the left-out family and the geometry
controls. a(t) = the distance of t to the nearest point of the cloud (a vector or distance representation), or the excess of its signed difference to the WSI beyond the cloud's range
(a scalar statistic). top(t) = 1 when a(photo) is strictly greater than every a(draw of the left-out family). Under "the photo is just one more unseen simulation" the photo is the
farthest of 9 with probability 1/9 (`NULL_RATE`).
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.legend import Legend     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

from ExpAndVisualization.core.card.boot import Boot, wmean, wquantile                                                     # noqa: E402
from ExpAndVisualization.core.card.cells import ScoreCell, TwinCell, row_id                                          # noqa: E402
from ExpAndVisualization.core.card.stats import nanmean, per_query, per_twin, twin_stat              # noqa: E402
from ExpAndVisualization.core.card.tables import (TableSpec, aligned, counts_columns, lookup, population_arrays, population_gap,   # noqa: E402
                                                  population_side, select_rows, strata, table)
from ExpAndVisualization.core.features.registry import score_kind                                                    # noqa: E402
from ExpAndVisualization.core.figures import (DPI, HUES, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, REFERENCE, FigureSpec, family_of, feature_label,   # noqa: E402
                                               feature_of, figure, flush_headers, mark, mix, ramp, source_colour, source_label, style_axes)
from ExpAndVisualization.core.paths import EVALSET_ROOT, SCORES, score_path, twins_path                              # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import interval_of, long_rows                            # noqa: E402

SIM_FAMILIES: Tuple[str, ...] = ('bench', 'bench-real', 'ad-chroma4', 'ood-heavy', 'ood-soft')
DRAWS: int = 8
GROUP_H: Tuple[str, ...] = (('wsi:raw', 'wsi:invH-H', 'photo:H') + tuple(f'sim-{k}#{j}:invH-H' for k in SIM_FAMILIES for j in range(DRAWS)) + ('wsi:invH-H*r2', 'wsi:invH-H*s0.95', 'wsi:invH-H*s1.05'))      # 46: the main read
GROUP_RAW: Tuple[str, ...] = ('wsi:invH', 'photo:raw') + tuple(f'sim-{k}#{j}:invH' for k in SIM_FAMILIES for j in range(DRAWS))                                                # 42: the secondary
#: the role of each source in a group
REFERENCE_OF: Dict[Tuple[str, ...], str] = {GROUP_H: 'wsi:raw', GROUP_RAW: 'wsi:invH'}
WSI_MEMBERS: Dict[Tuple[str, ...], Tuple[str, ...]] = {GROUP_H: ('wsi:raw', 'wsi:invH-H'), GROUP_RAW: ('wsi:invH',)}
PHOTO: Dict[Tuple[str, ...], str] = {GROUP_H: 'photo:H', GROUP_RAW: 'photo:raw'}
GEOMETRY_CONTROLS: Dict[Tuple[str, ...], Tuple[str, ...]] = {GROUP_H: ('wsi:invH-H*r2', 'wsi:invH-H*s0.95', 'wsi:invH-H*s1.05'), GROUP_RAW: ()}
NULL_RATE: float = 1.0 / (DRAWS + 1)                                       # the photo is the farthest of the left-out family's DRAWS draws and itself: 1 / 9
LOG_EPS: float = 1e-6
NULL_PREFIX: str = 'null_'                 # per-twin columns `null_<i>`: the effect of pseudo-photo i = draw i of every left-out family, averaged over the families (`pseudo_effects`)
SIM_SOURCE = re.compile(r'sim-(.+)#(\d+):')
SEARCHED: str = 'shift searched'          # the measure of a matcher that takes the maximum over shifts: a similarity, not an inner product of two fixed vectors


# ----------------------------------------------------------------------------------------------------------------------------------
# how a feature's twin score becomes a distance
# ----------------------------------------------------------------------------------------------------------------------------------

def cosine_distance(s: np.ndarray) -> np.ndarray:
    """The chord distance of unit vectors from their cosine: sqrt(max(0, 2 - 2 s))."""
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * s))


def searched_distance(s: np.ndarray) -> np.ndarray:
    """The same dissimilarity of a similarity that is a maximum over shifts (`sig:` / `phase:` 'shift searched'): it orders the sources by their best match, but the scores are not the
    inner products of one set of vectors, so no Gram matrix (`outside_fraction`) is built from them."""
    return cosine_distance(s)


def identity(s: np.ndarray) -> np.ndarray:
    return s


#: `ScoreKind.meaning` -> how a score becomes a distance; the phase signals' maps are unit-norm, so their inner product is a ZNCC and sqrt(2 - 2 s) holds; None = a signed difference
#: of one number a tile: a range, not a distance
DISTANCES: Dict[str, Optional[Callable[[np.ndarray], np.ndarray]]] = {'cosine': cosine_distance, 'distance': identity, 'signed': None}


def distance_of(feature: str, measure: str) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """The score -> distance function of a (feature, measure); None for a scalar feature; `searched_distance` for a measure that is a maximum over shifts."""
    fn: Optional[Callable[[np.ndarray], np.ndarray]] = DISTANCES[score_kind(feature).meaning]
    return searched_distance if fn is cosine_distance and measure.endswith(SEARCHED) else fn


@dataclass(frozen=True)
class Roles:
    reference: str
    wsi: Tuple[str, ...]
    photo: str
    controls: Tuple[str, ...]


def roles_of(group: Tuple[str, ...]) -> Roles:
    return Roles(REFERENCE_OF[group], WSI_MEMBERS[group], PHOTO[group], GEOMETRY_CONTROLS[group])


def families(sources: Sequence[str]) -> Dict[str, List[int]]:
    """family k -> the positions of its draws in `sources` (families in SIM_FAMILIES order, draws in the order given)."""
    found: Dict[str, List[int]] = {k: [] for k in SIM_FAMILIES}
    i: int
    s: str
    for i, s in enumerate(sources):
        m: Optional['re.Match[str]'] = SIM_SOURCE.match(s)
        if m is not None and m.group(1) in found:
            found[m.group(1)].append(i)
    return {k: v for k, v in found.items() if v}


# ----------------------------------------------------------------------------------------------------------------------------------
# the leave-one-family-out arithmetic of one (measure, query): pure functions of a score matrix
# ----------------------------------------------------------------------------------------------------------------------------------

def outside_fraction(kern: np.ndarray, ref: int, cloud: Sequence[int], t: int) -> float:
    """The share of the squared displacement of source t from the reference (in the feature space the Gram matrix `kern` describes) that the displacements of the cloud do not span:
    1 = entirely in a direction no cloud member moved in. NaN where t sits on the reference."""
    c: np.ndarray = np.asarray(list(cloud), dtype=np.int64)
    g: np.ndarray = kern[np.ix_(c, c)] - kern[c, ref][:, None] - kern[ref, c][None, :] + kern[ref, ref]
    vec: np.ndarray = kern[t, c] - kern[t, ref] - kern[ref, c] + kern[ref, ref]
    norm: float = float(kern[t, t] - 2.0 * kern[t, ref] + kern[ref, ref])
    if norm < 1e-12:
        return float('nan')
    lam: float = 1e-6 * float(np.trace(g)) / len(c) + 1e-12
    try:
        beta: np.ndarray = np.linalg.solve(g + lam * np.eye(len(c)), vec)
    except np.linalg.LinAlgError:
        return float('nan')
    return float(np.clip((norm - float(vec @ beta)) / norm, 0.0, 1.0))


def beats(x: float, held: np.ndarray) -> float:
    """1 where x is above every held-out draw, 0 where below the largest, and 1 / (ties + 1) where it ties the largest (the chance it is the top of the tied ones under random tie
    breaking). The range-excess of a scalar statistic is exactly 0 for every value inside the cloud's range, so ties are common there; counting them against x would put the null
    below 1 / (DRAWS + 1)."""
    bar: float = float(held.max())
    if x > bar:
        return 1.0
    if x < bar:
        return 0.0
    return 1.0 / (float((held == bar).sum()) + 1.0)


def log_ratio(a_t: float, a_ref: np.ndarray) -> float:
    """log a(t) - log median(a_ref): the `effect` of a target t against a reference set of left-out draws."""
    return float(np.log(a_t + LOG_EPS) - np.log(np.median(a_ref) + LOG_EPS))


def pseudo_effects(a_held: np.ndarray) -> List[float]:
    """The empirical null of `effect`: each draw of the left-out family in turn as a pseudo-photo against the median of the other draws."""
    return [log_ratio(float(a_held[i]), np.delete(a_held, i)) for i in range(len(a_held))]


def value_names(roles: Roles, fams: Sequence[str]) -> List[str]:
    """The statistics one (measure, query) gives."""
    return (['outside', 'outside_all', 'effect', 'h_photo', 'h_sim', 'side', 'from_wsi_photo'] + [f'ctrl_{c}' for c in roles.controls] + [f'cfx_{c}' for c in roles.controls]
            + [f'{NULL_PREFIX}{i}' for i in range(DRAWS)] + [f'from_wsi_{k}' for k in fams])


def outside_values(sources: Sequence[str], score: np.ndarray, to_distance: Optional[Callable[[np.ndarray], np.ndarray]], roles: Roles) -> Dict[str, float]:
    """The leave-one-family-out statistics of one (measure, query) from its twin scores `score` [S, S] ([i, j]: source i as the query against source j as the candidate).
    to_distance None: `score` is the signed difference v_i - v_j of one number a tile (a scalar statistic). A Gram feature (`cosine_distance`) also gets the share of the photo's
    displacement outside the span of the cloud's (`outside_fraction`); `searched_distance` and the others leave h NaN. Every value is NaN where any source has no score."""
    idx: Dict[str, int] = {s: i for i, s in enumerate(sources)}
    fam: Dict[str, List[int]] = families(sources)
    out: Dict[str, float] = {n: float('nan') for n in value_names(roles, tuple(fam))}
    if not np.isfinite(score).all():
        return out
    ref: int = idx[roles.reference]
    photo: int = idx[roles.photo]
    ctrl: Dict[str, int] = {c: idx[c] for c in roles.controls}
    wsi: List[int] = [idx[s] for s in roles.wsi]
    vector: bool = to_distance is cosine_distance
    kern: np.ndarray = (score + score.T) / 2.0
    dist: np.ndarray = to_distance(kern) if to_distance is not None else np.zeros_like(score)
    value: np.ndarray = score[:, ref]                    # scalar: each source's difference to the reference
    tops: List[float] = []
    ctrl_tops: Dict[str, List[float]] = {c: [] for c in ctrl}
    effects: List[float] = []
    ctrl_effects: Dict[str, List[float]] = {c: [] for c in ctrl}
    pseudo: List[List[float]] = []                       # per left-out family: the effect of each of its draws as a pseudo-photo
    h_photo: List[float] = []
    h_sim: List[float] = []
    sides: List[float] = []
    k: str
    held: List[int]
    for k, held in fam.items():
        cloud: List[int] = wsi + [i for kk, v in fam.items() if kk != k for i in v]
        if to_distance is None:
            lo: float = float(value[cloud].min())
            hi: float = float(value[cloud].max())
            a: np.ndarray = np.maximum(0.0, np.maximum(value - hi, lo - value))
            sides.append(float(np.sign(value[photo] - np.median(value[cloud]))))
        else:
            a = dist[:, cloud].min(axis=1)
        tops.append(beats(float(a[photo]), a[held]))
        c: str
        for c in ctrl:
            ctrl_tops[c].append(beats(float(a[ctrl[c]]), a[held]))
        effects.append(log_ratio(float(a[photo]), a[held]))
        for c in ctrl:
            ctrl_effects[c].append(log_ratio(float(a[ctrl[c]]), a[held]))
        pseudo.append(pseudo_effects(a[held]))
        if vector:
            h_photo.append(outside_fraction(kern, ref, cloud, photo))
            h_sim.append(float(np.nanmedian([outside_fraction(kern, ref, cloud, t) for t in held])))
    out['outside'] = float(np.mean(tops))
    out['outside_all'] = float(all(t == 1.0 for t in tops))
    out['effect'] = float(np.mean(effects))
    i: int
    for i in range(DRAWS):                               # pseudo-photo i: draw i of every family, averaged over the families as the photo's effect is
        out[f'{NULL_PREFIX}{i}'] = float(np.mean([p[i] for p in pseudo if len(p) > i])) if any(len(p) > i for p in pseudo) else float('nan')
    if vector:
        out['h_photo'] = float(np.nanmean(h_photo)) if np.isfinite(h_photo).any() else float('nan')
        out['h_sim'] = float(np.nanmean(h_sim)) if np.isfinite(h_sim).any() else float('nan')
    if sides:
        out['side'] = float(np.mean(sides))
    for c in ctrl:
        out[f'ctrl_{c}'] = float(np.mean(ctrl_tops[c]))
        out[f'cfx_{c}'] = float(np.mean(ctrl_effects[c]))
    out['from_wsi_photo'] = float(abs(value[photo])) if to_distance is None else float(dist[photo, ref])
    for k, held in fam.items():
        out[f'from_wsi_{k}'] = float(np.median(np.abs(value[held]))) if to_distance is None else float(np.median(dist[held, ref]))
    return out


@twin_stat('outside')
def outside_stat(c: TwinCell) -> pd.DataFrame:
    """One line a (measure, group, query): `outside_values` of its twin scores."""
    rows: List[Dict[str, Any]] = []
    g: int
    for g in range(c.n_groups):
        group: Tuple[str, ...] = tuple(str(s) for s in c.meta['groups'][g])
        roles: Roles = roles_of(group)
        sources: List[str] = c.sources_of(g)
        geometry: str = roles.photo.partition(':')[2]
        twin: np.ndarray = c.twin(g)
        m: int
        measure: str
        for m, measure in enumerate(c.measures):
            fn: Optional[Callable[[np.ndarray], np.ndarray]] = distance_of(c.feature, measure)
            qi: int
            qid: str
            for qi, qid in enumerate(c.qids):
                rows.append({'row': row_id(c.feature, measure, geometry), 'feature': c.feature, 'measure': measure, 'source': geometry, 'qid': qid,
                             **outside_values(sources, twin[m, qi].astype(np.float64), fn, roles)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------------------------------

def interval(boot: Boot, x: np.ndarray, w: np.ndarray, alpha: float) -> Tuple[float, float]:
    """The (alpha / 2, 1 - alpha / 2) percentiles of the weighted mean over the resamples of slides (alpha 0.05 is the card's interval)."""
    means: np.ndarray = boot.resampled_means(x, w)
    means = means[np.isfinite(means)]
    if not len(means):
        return float('nan'), float('nan')
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def verdict_of(outside_lo: float, diff_lo: float, has_control: bool) -> str:
    """`outside`: the interval of `outside` is above the null and the photo beats the strongest geometry control (lower end of the interval of their difference > 0);
    `undetermined (geometry)`: the first without the second; `inside`: the interval of `outside` contains the null or lies below it. Without a geometry control the first alone decides."""
    if not outside_lo > NULL_RATE:
        return 'inside'
    if not has_control:
        return 'outside (no geometry control)'
    return 'outside' if diff_lo > 0.0 else 'undetermined (geometry)'


def null_band(f: pd.DataFrame, w: np.ndarray) -> Tuple[float, float, float]:
    """The 2.5 %, 50 % and 97.5 % points of the pseudo-photo effects (`NULL_PREFIX` columns) pooled over the places of `f` (8 a place); a place weighs `w` in all, shared
    evenly by its finite pseudo-effects (the weights of the photo's effect)."""
    cols: List[str] = [n for n in f.columns if n.startswith(NULL_PREFIX)]
    x: np.ndarray = f[cols].to_numpy(dtype=np.float64)
    n_ok: np.ndarray = np.isfinite(x).sum(axis=1).astype(np.float64)
    ww: np.ndarray = np.repeat((w / np.maximum(n_ok, 1.0))[:, None], len(cols), axis=1)
    lo, med, hi = wquantile(x.ravel(), ww.ravel(), [0.025, 0.5, 0.975])
    return lo, med, hi


def outside_rows(pt: pd.DataFrame, spec: TableSpec, n_boot: int, alpha: float, with_side: bool) -> pd.DataFrame:
    """Per (row, stratum): `outside` (mean, interval, the null 1/9, the share of queries outside in all five families), `effect` (mean, interval), the medians of h for the photo and
    the left-out families, each geometry control's mean and interval, the photo minus the strongest control (mean, interval) and the verdict (`verdict_of`)."""
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(pt[pt['recipe'] == spec.recipe], spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            ww: np.ndarray = w[m]
            boot: Boot = Boot(f['slide'].to_numpy(), n=n_boot)
            row: Dict[str, Any] = {'row': rid, 'col': st, **counts_columns(boot, len(f)), 'null': NULL_RATE}
            x: np.ndarray = f['outside'].to_numpy()
            row['outside'] = wmean(x, ww)
            row['outside_lo'], row['outside_hi'] = interval(boot, x, ww, alpha)
            row['outside_all'] = wmean(f['outside_all'].to_numpy(), ww)
            e: np.ndarray = f['effect'].to_numpy()
            row['effect'] = wmean(e, ww)
            row['effect_lo'], row['effect_hi'] = interval(boot, e, ww, alpha)
            row['null_lo'], row['null_med'], row['null_hi'] = null_band(f, ww)
            cf: str
            for cf in [n for n in f.columns if n.startswith('cfx_') and f[n].notna().any()]:
                row[cf] = wmean(f[cf].to_numpy(), ww)
            row['h_photo_median'] = wquantile(f['h_photo'].to_numpy(), ww, [0.5])[0]
            row['h_sim_median'] = wquantile(f['h_sim'].to_numpy(), ww, [0.5])[0]
            ctrls: List[str] = [c for c in f.columns if c.startswith('ctrl_') and f[c].notna().any()]
            c: str
            for c in ctrls:
                v: np.ndarray = f[c].to_numpy()
                row[c] = wmean(v, ww)
                row[f'{c}_lo'], row[f'{c}_hi'] = interval(boot, v, ww, alpha)
            diff_lo: float = float('nan')
            if ctrls:
                best: str = max(ctrls, key=lambda name: wmean(f[name].to_numpy(), ww))
                d: np.ndarray = x - f[best].to_numpy()
                row['best_ctrl'] = best
                row['photo_minus_ctrl'] = wmean(d, ww)
                row['photo_minus_ctrl_lo'], row['photo_minus_ctrl_hi'] = interval(boot, d, ww, alpha)
                diff_lo = row['photo_minus_ctrl_lo']
            row['verdict'] = verdict_of(row['outside_lo'], diff_lo, bool(ctrls))
            if with_side:
                side: np.ndarray = f['side'].to_numpy()
                row['side_above'] = wmean(np.where(np.isfinite(side), (side > 0).astype(np.float64), np.nan), ww)
                row['side_below'] = wmean(np.where(np.isfinite(side), (side < 0).astype(np.float64), np.nan), ww)
            out.append(row)
    return pd.DataFrame(out)


@table('outside', note=('outside = share of the five left-out families in which the photo is farther from the cloud than every draw of the left-out family (null 1/9). verdict: '
                        '`outside` needs the interval of outside above 1/9 AND the photo above the strongest geometry control. effect = log(a_photo) - log(median a_draws). '
                        'null_lo / null_med / null_hi = the empirical null band of effect: pseudo-photo i (i = 0..7) = draw i of each left-out family, mean over the 5 families of log(a_draw_i) - log(median a of the other 7 draws of that family), as the photo\'s effect; '
                        'pooled over the 8 pseudo-photos of the places of the stratum (2.5 %, 50 %, 97.5 %). cfx_<control> = effect of that geometry control. '
                        'h_* are NaN for a "shift searched" measure (not an inner product: no Gram matrix).'))
def outside_table(pt: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    return outside_rows(pt, spec, 1000, 0.05, False)


@table('outside_scalars', note='The image statistics; intervals at the level 1 - 0.05 / (the number of statistics). side_above / side_below: the photo is above / below the cloud\'s median.')
def outside_scalars_table(pt: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The same for the image statistics, one row a statistic: the intervals are at the level 1 - 0.05 / (the number of statistics) (5000 resamples), and `side_above` /
    `side_below` say on which side of the cloud the photo lies."""
    n_stats: int = len(select_rows(pt[pt['recipe'] == spec.recipe], spec)) // 2        # a statistic a geometry group
    return outside_rows(pt, spec, 5000, 0.05 / max(n_stats, 1), True)


@table('from_wsi', note='Median distance to the WSI: the photo against each simulator family.')
def from_wsi_table(pt: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The median distance to the WSI of the photo and of each simulator family (its draws' median), per row and stratum: is the photo nearer the WSI than the simulations are."""
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(pt[pt['recipe'] == spec.recipe], spec).items():
        rid: str
        for rid in select_rows(sub, spec):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            row: Dict[str, Any] = {'row': rid, 'col': st, 'n': float(len(f))}
            c: str
            for c in [c for c in f.columns if c.startswith('from_wsi_')]:
                row[f'{c}_median'] = wquantile(f[c].to_numpy(), w[m], [0.5])[0]
            out.append(row)
    return pd.DataFrame(out)


@table('outside_pair', note='outside and effect of the first row minus those of the second, per query (paired; the interval is over slides).')
def outside_pair_table(pt: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """`outside` and `effect` of the row matched by `rows[0]` minus those of `rows[1]` per query (each pattern matches exactly one row): the mean and its interval. Smaller = the first
    representation puts the photo nearer the simulations' range (C: F's mechanism m1; D: the phase signal against the FM)."""
    sub0: pd.DataFrame = pt[pt['recipe'] == spec.recipe]
    ids: List[str] = []
    p: str
    for p in spec.rows:
        hit: List[str] = select_rows(sub0, replace(spec, rows=(p,)))
        if len(hit) != 1:
            raise ValueError(f'outside_pair: {p!r} matches {len(hit)} rows, not one: {hit[:4]}')
        ids.append(hit[0])
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, w) in strata(sub0, spec).items():
        fa: pd.DataFrame
        fb: pd.DataFrame
        ww: np.ndarray
        fa, fb, ww = aligned(sub, ids[0], ids[1], w)
        boot: Boot = Boot(fa['slide'].to_numpy())
        row: Dict[str, Any] = {'row': f'{ids[0]} - {ids[1]}', 'col': st, **counts_columns(boot, len(fa))}
        col: str
        for col in ('outside', 'effect'):
            d: np.ndarray = (fa[col] - fb[col]).to_numpy()
            lo, hi = boot.interval(d, ww)
            row[f'd_{col}'], row[f'd_{col}_lo'], row[f'd_{col}_hi'] = wmean(d, ww), lo, hi
        out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------------------
# the figure: read from the tables the report wrote
# ----------------------------------------------------------------------------------------------------------------------------------

PANELS: Tuple[Tuple[str, str], ...] = (('outside [twins]', 'representations'), ('outside_scalars [twins]', 'image statistics'))
STRATA_ORDER: Tuple[str, str] = ('hard', 'easy')
PHOTO_MARKER: str = '^'                                  # the real photo is a triangle in every figure that does not use the shape for the model
CONTROL_MARKERS: Tuple[str, ...] = ('s', 'D', 'v')       # the geometry controls, hollow: one shape each
ENTRY_IN: float = 0.5                                    # inches of axes width a representation
SLOT: float = 0.2                                        # x distance between the photo and the controls of one representation
MIN_WIDTH_IN: float = 6.0
PHOTO_PX: float = 12.0
CONTROL_PX: float = 9.0
OUTSIDE_SCALE: float = 1.4                              # the marks of the `outside` layout (and their legend symbols) against these sizes and MARKER_PX


def row_label(rid: str, labels: Dict[str, str]) -> str:
    """The tick label of a row: the measure of an image statistic (`img:`), else the feature's short name where `labels` has one, else its spec."""
    feature: str = rid.partition('|')[0]
    return rid.split('|')[1] if feature.startswith('img:') else labels.get(feature, feature)


@dataclass(frozen=True)
class View:
    """What one figure of the `outside` layout draws: the table columns of the photo (`y`, its interval `lo` / `hi`) and of the controls (`ctrl` prefix), and the null's form."""
    file: str
    y: str
    lo: str
    hi: str
    ctrl: str
    ylabel: str
    legend_title: str
    title: str                      # the figure's own title ('' = none)
    top: float                      # the top margin of the axes (figure fraction)
    band: bool                      # True: the empirical null band of each representation; False: the dashed null line at 1/9


OUTSIDE_VIEW: View = View('outside.png', 'outside', 'outside_lo', 'outside_hi', 'ctrl_', 'outside (share of the 5 left-out families)',
                          'outside = share of the 5 left-out families\nin which the photo is the farthest', '', 0.93, False)
EFFECT_VIEW: View = View('effect.png', 'effect', 'effect_lo', 'effect_hi', 'cfx_', 'effect', 'effect',
                         'effect = mean over the 5 left-out families of log a(photo) - log median a(the 8 draws of the left-out family); a = distance to the cloud', 0.90, True)


@figure('outside')
def outside_figure(pt: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """`outside` (the main read of the table) and `effect` (the same layout, y = effect with its empirical null band); the one figure of the shared module, so C and D both get both.
    Read from long.tsv."""
    long: pd.DataFrame = pd.read_csv(out / 'long.tsv', sep='\t')
    path: Path = draw_view(long, spec, out, OUTSIDE_VIEW)
    draw_view(long, spec, out, EFFECT_VIEW)
    return path


def draw_view(long: pd.DataFrame, spec: FigureSpec, out: Path, view: View) -> Path:
    """One figure of `outside` layout, the H group, hard (top) and easy (bottom) in the domain colour scheme: the photo H(photo) filled triangle with its interval, the geometry controls
    hollow, the null (a dashed line at 1/9, or the grey band and median of each representation); the image statistics (when the experiment has them) in a second column in the table's
    fixed order. One legend for the markers right of the axes."""
    labels: Dict[str, str] = dict(spec.labels)
    panels: List[Tuple[str, str]] = []
    orders: Dict[str, List[str]] = {}
    name: str
    title: str
    for name, title in PANELS:
        rows: pd.DataFrame = long[(long['stage3'] == name) & long['row'].str.endswith('|H')]
        if len(rows):
            panels.append((name, title))
            orders[name] = list(dict.fromkeys(rows['row']))
    counts: List[int] = [len(orders[n]) for n, _ in panels]
    width: float = max(MIN_WIDTH_IN, ENTRY_IN * sum(counts) / 0.8)
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(STRATA_ORDER), len(panels), figsize=(width, 7.0), squeeze=False, sharey='col' if view.band else True, sharex='col',
                             gridspec_kw={'width_ratios': counts})                  # the effect of an image statistic is on its own scale: y shared down a column only
    fig.subplots_adjust(left=0.07, right=0.98, top=view.top, bottom=0.22, hspace=0.1, wspace=0.06)
    if view.title:
        fig.suptitle(view.title, x=0.07, y=0.995, ha='left', fontsize=9, color=INK)
    photo_colour: str = source_colour(PHOTO[GROUP_H])
    ctrl_colour: str = ramp(HUES.of(family_of('wsi')))[0]                  # the WSI hue, dark step: a hollow ring in the lightest step would not show on white
    ctrl_names: List[str] = []
    r: int
    p: int
    st: str
    for r, st in enumerate(STRATA_ORDER):
        for p, (name, title) in enumerate(panels):
            ax: plt.Axes = axes[r][p]
            style_axes(ax)
            d: pd.DataFrame = long[(long['stage3'] == name) & (long['col'] == st)].set_index('row').reindex(orders[name])
            ctrl_cols: List[str] = [c for c in d.columns if c.startswith(view.ctrl) and not c.endswith(('_lo', '_hi')) and d[c].notna().any()]
            ctrl_names += [c for c in ctrl_cols if c not in ctrl_names]
            slots: int = 1 + len(ctrl_cols)
            offsets: np.ndarray = (np.arange(slots) - (slots - 1) / 2.0) * SLOT
            y: np.ndarray = d[view.y].to_numpy(dtype=np.float64)
            lo: np.ndarray = d[view.lo].to_numpy(dtype=np.float64)
            hi: np.ndarray = d[view.hi].to_numpy(dtype=np.float64)
            i: int
            for i in range(len(y)):
                if np.isfinite(y[i]):
                    mark(ax, i + offsets[0], y[i], PHOTO_MARKER, photo_colour, yerr=(y[i] - lo[i], hi[i] - y[i]), capsize=2.0, size=PHOTO_PX * OUTSIDE_SCALE)
            j: int
            c: str
            for j, c in enumerate(ctrl_cols):
                ax.plot(np.arange(len(y)) + offsets[1 + j], d[c].to_numpy(dtype=np.float64), marker=CONTROL_MARKERS[j % len(CONTROL_MARKERS)], ls='',
                        markersize=CONTROL_PX * PX * OUTSIDE_SCALE, markerfacecolor='white', markeredgecolor=ctrl_colour, markeredgewidth=1.2, zorder=3)
            if view.band:
                for i in range(len(y)):
                    nlo: float = float(d['null_lo'].iloc[i])
                    nmed: float = float(d['null_med'].iloc[i])
                    nhi: float = float(d['null_hi'].iloc[i])
                    if np.isfinite(nlo) and np.isfinite(nhi):
                        ax.fill_between([i - 0.45, i + 0.45], [nlo, nlo], [nhi, nhi], color=REFERENCE, alpha=0.3, lw=0, zorder=1)
                        ax.hlines(nmed, i - 0.45, i + 0.45, color=REFERENCE, lw=0.8, zorder=1)
            else:
                ax.axhline(NULL_RATE, color=REFERENCE, ls='--', lw=1.0, zorder=1)
                ax.set_ylim(-0.02, 1.02)
            ax.set_xlim(-0.6, len(orders[name]) - 0.4)
            ax.set_title(f'{title}, {st}', loc='left', fontsize=9)
            if p == 0:
                ax.set_ylabel(view.ylabel, fontsize=8)
            if r == len(STRATA_ORDER) - 1:
                ax.set_xticks(np.arange(len(orders[name])))
                ax.set_xticklabels([row_label(rid, labels) for rid in orders[name]], rotation=60, ha='right', rotation_mode='anchor', fontsize=7)
    head_photo: str = 'photo (filled, 95 % interval)'
    head_ctrl: str = 'WSI with a geometry error only (hollow)'
    head_null: str = 'null'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_photo),
                             Line2D([], [], marker=PHOTO_MARKER, color=photo_colour, ls='', markersize=MARKER_PX * PX * OUTSIDE_SCALE, markeredgecolor='white', label=source_label(PHOTO[GROUP_H]))]
    if ctrl_names:
        handles.append(Line2D([], [], ls='', label=head_ctrl))
        j = 0
        for c in ctrl_names:
            handles.append(Line2D([], [], marker=CONTROL_MARKERS[j % len(CONTROL_MARKERS)], ls='', markersize=CONTROL_PX * PX * OUTSIDE_SCALE, markerfacecolor='white', markeredgecolor=ctrl_colour,
                                  markeredgewidth=1.2, label=source_label(c[len(view.ctrl):])))
            j += 1
    handles.append(Line2D([], [], ls='', label=head_null))
    if view.band:
        handles += [Patch(facecolor=REFERENCE, alpha=0.3, lw=0, label='2.5-97.5 % of a pseudo-photo (one draw per family,\naveraged over the 5 families as the photo)'), Line2D([], [], color=REFERENCE, lw=0.8, label='its median')]
    else:
        handles.append(Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=f'1/{round(1 / NULL_RATE)} = {NULL_RATE:.3f}'))
    leg: Legend = axes[0][-1].legend(handles=handles, title=view.legend_title, fontsize=LEGEND_FONT,
                                     title_fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0, labelspacing=0.8)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    plt.setp(leg.get_title(), color=INK)
    flush_headers(leg, [head_photo, head_ctrl, head_null])
    path: Path = out / view.file
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


EFFECT_PAIR_FILE: str = 'effect_pair.png'


@figure('effect_pair')
def effect_pair_figure(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """y = effect(representation) - effect(reference) per query (the `outside_pair` table's d_effect with its paired 95 % interval over slides), x = the representations sorted by
    that value within the panel, hard and easy side by side; the 0 line (below = the photo nearer the simulations' range than in the reference). The geometry controls are not drawn
    (they are in the `outside` table). Read from long.tsv."""
    tab: pd.DataFrame = long_rows(out, 'outside_pair', spec.recipe)
    if not len(tab):
        raise ValueError(f'effect_pair: no rows of `outside_pair [{spec.recipe}]` in {out / "long.tsv"}')
    firsts: List[str] = [str(r).partition(' - ')[0] for r in tab['row']]
    seconds: List[str] = [str(r).rpartition(' - ')[2] for r in tab['row']]
    refs: List[str] = list(dict.fromkeys(feature_of(s) for s in seconds))
    if len(refs) != 1:
        raise ValueError(f'effect_pair: one reference expected, got {refs}')
    if not all(f.endswith('|H') for f in firsts + seconds):
        raise ValueError('effect_pair: every pair must be of the H group')
    tab = tab.assign(feature=[feature_of(f) for f in firsts])
    labels: Dict[str, str] = dict(spec.labels)
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, len(STRATA_ORDER), figsize=(10.0, 4.6), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.30, wspace=0.08)
    vals: List[float] = [0.0] + [v for c in ('d_effect', 'd_effect_lo', 'd_effect_hi') for v in tab[tab['col'].isin(STRATA_ORDER)][c].astype(float) if np.isfinite(v)]
    pad: float = 0.05 * (max(vals) - min(vals) or 1.0)
    p: int
    st: str
    for p, st in enumerate(STRATA_ORDER):
        ax: plt.Axes = axes[0][p]
        style_axes(ax)
        d: pd.DataFrame = tab[tab['col'] == st].sort_values('d_effect')                 # ascending: the nearest (most negative) first
        i: int
        r: pd.Series
        for i, (_, r) in enumerate(d.iterrows()):
            y: float = float(r['d_effect'])
            mark(ax, float(i), y, PHOTO_MARKER, ink_of(str(r['feature'])), yerr=(y - float(r['d_effect_lo']), float(r['d_effect_hi']) - y), capsize=2.0, size=PHOTO_PX * OUTSIDE_SCALE)
        ax.axhline(0.0, color=REFERENCE, ls='--', lw=1.0, zorder=1)
        ax.set_xlim(-0.6, len(d) - 0.4)
        ax.set_ylim(min(vals) - pad, max(vals) + pad)
        ax.set_xticks(np.arange(len(d)))
        ax.set_xticklabels([feature_label(f, labels) for f in d['feature']], rotation=60, ha='right', rotation_mode='anchor', fontsize=7)
        ax.set_title(st, loc='left', fontsize=9)
        if p == 0:
            ax.set_ylabel(f'effect - effect of {feature_label(refs[0], labels)} (paired)', fontsize=8)
    head_colour: str = 'colour = representation'
    head_ref: str = 'reference'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, color=ink_of(f), ls='', markersize=MARKER_PX * PX * OUTSIDE_SCALE, markeredgecolor='white', label=feature_label(f, labels))
                for f in dict.fromkeys(tab['feature'])]
    handles += [Line2D([], [], ls='', label=head_ref),
                Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=f'0 = as far outside as {feature_label(refs[0], labels)}; below = nearer the simulations\' range')]
    leg: Legend = axes[0][-1].legend(handles=handles, fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0, labelspacing=0.8)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    flush_headers(leg, [head_colour, head_ref])
    note: str = ('effect = mean over the 5 left-out families of log a(photo) - log median a(the 8 draws of the left-out family); here its paired difference to the reference per query, '
                 'mean and 95 % interval over slides; twin group H (the photo aligned by H: a ceiling condition). The geometry controls (wsi:invH-H*r2, *s0.95, *s1.05) are not drawn: '
                 'they are the cfx_ / ctrl_ columns of the `outside` table. The signals are sensitive to geometry (a single tile\'s signal distance moves with turn and scale), '
                 'so their controls sit far out: read the table before reading a low value here as invariance.')
    fig.suptitle(f'Is the photo nearer the simulations\' range than in {feature_label(refs[0], labels)}? paired effect, per representation [{spec.recipe}]', x=0.08, y=0.985, ha='left',
                 fontsize=9, color=INK)
    fig.text(0.08, 0.0, textwrap.fill(note, 170), ha='left', va='top', fontsize=6.5, color=INK_SOFT)
    path: Path = out / EFFECT_PAIR_FILE
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------
# the gap plane: x = `effect` (is the photo farther out than an unseen simulation), y = `consumed` (how much of the self-similarity the gap eats)
# ----------------------------------------------------------------------------------------------------------------------------------
# `effect` has an unseen simulation's distance for its denominator: a feature trained to be invariant to the simulations shrinks the photo's distance and the simulation's together and
# the ratio stays. `consumed` = L / H is in the unit of the distance to the other places, so it says how large the gap is against what tells places apart. Both are read from the score
# files at report time (the twin file of the feature for x, its pool file for y), on the same queries.

GAP_EVALSET: str = 'tile256'
GAP_MAIN: str = 'turn-known'                          # the recipe of the main figure: the turn is known, as in the `H` twin group (a ceiling condition); every feature has it
GAP_RAW: str = 'realistic'                            # the recipe of the secondary figure (`photo:raw`: scale and turn unknown)
GAP_TERMS: Tuple[str, ...] = ('d', 'a', 'h', 'l')     # the per-query terms of the population arithmetic (`population_arrays`)
GAP_NONE: str = 'complete'                            # the `missing` column of a feature that has both axes (not 'none': read_csv would read that as NaN)
#: the frame of `gap_plane`, one for every figure (x, y); a value to draw outside it is an error (`gap_plane_figure`)
FRAMES: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {'gap_plane': ((-0.9, 2.5), (0.0, 1.0))}
#: feature spec (or its prefix up to and including the first colon) -> its dark colour, the same in every figure that draws it
GAP_INK: Dict[str, str] = {'fm:uni2-cls_avg': '#1f4e79', 'fm:gigapath-cls_avg': '#6a3d9a', 'coae:': '#b15928', 'sig:grey': '#4d4d4d', 'sig:bp-8': '#1b7837', 'sig:mono-8+24': '#8c510a',
                           'sig:poc-4-48/w': '#c51b7d', 'sig:poc-4-48': '#01665e', 'sig:lp-8+24': '#b2182b'}
ECHO_LIGHTEN: float = 0.55                            # the echoed reference is its colour mixed this far towards white
GAP_SCALE: float = 1.6                                # the marks of this figure (and their legend symbols) against the shared marker sizes
TICK_PT: float = 9.0 * GAP_SCALE                      # the length of a tick on an axis (geometry control, WSI back-and-forth), points
TICK_EDGE_PT: float = 1.6 * GAP_SCALE                 # its width, points
BAND_TOP: float = 0.985                               # the null band's bar of the first drawn feature of a panel (axes fraction)
BAND_STEP: float = 0.018                              # each further feature's bar is this much lower
BAND_PT: float = 3.0                                  # the width of a bar, points
Z_LOSS_DY: Tuple[int, ...] = (5, 16, -9, -20)         # the vertical offsets (points) the z_loss numbers of a panel take in turn
MISSING_INK: str = '#c00000'                          # the line that names what is not drawn
#: the frame of `z_plane` is square and taken from the data (both axes (lo, hi)): lo = min(Z_FRAME_FLOOR, smallest mark - Z_FRAME_PAD_LO * span), hi = largest mark + Z_FRAME_PAD_HI * span
Z_FRAME_FLOOR: float = -1.0
Z_FRAME_PAD_LO: float = 0.05
Z_FRAME_PAD_HI: float = 0.08
CEILING: Dict[str, str] = {GAP_MAIN: 'CEILING: the turn is known and the photo is aligned by H (oracle geometry); conclusions read the photo:raw / realistic figure'}
Z_DIAGONAL_LABEL: str = 'y = x: the gap costs nothing'


def ink_of(feature: str) -> str:
    """The colour of a feature in the gap plane: its own entry of `GAP_INK`, else the entry of its prefix (`coae:`); a feature with neither is an error."""
    return GAP_INK[feature] if feature in GAP_INK else GAP_INK[feature.partition(':')[0] + ':']


def pair_col(stat: str, ref: str, end: str = '') -> str:
    """The table column of the difference `stat` (`dx`, `dy`, `dz`, `dzp`, `dzw`) of a feature minus the feature `ref` (`end` '' | '_lo' | '_hi')."""
    return f'{stat}@{ref}{end}'


def resample_columns(name: str, point: float, boots: np.ndarray) -> Dict[str, float]:
    """`name`, `name_lo`, `name_hi` of a population value: the point and the 2.5 / 97.5 percentiles of its resamples."""
    lo, hi = interval_of(boots)
    return {name: point, f'{name}_lo': lo, f'{name}_hi': hi}


def gap_measure(feature: str, measures: Sequence[str]) -> str:
    """The one measure of a feature the gap plane reads: the searched-shift measure when it has one (`sig:`), else its only measure."""
    ms: List[str] = list(dict.fromkeys(str(m) for m in measures))
    keep: List[str] = [m for m in ms if m.endswith(SEARCHED)] or ms
    if len(keep) != 1:
        raise ValueError(f'gap_plane: {feature!r} has {len(keep)} candidate measures, not one: {keep}')
    return keep[0]


def read_gap_files(es: Any, features: Sequence[str], recipe: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """The per-query frame (pool score files, `recipe`) and the per-twin frame (twin score files) of `features` in the evaluation set `es`, read now (nothing is scored), and per feature
    which axis has no complete set of files (`x` twins, `y` pool; '' = both). A file of another set (its `set_id`) or a feature whose two files do not hold the same queries is an error."""
    cells: List[str] = list(es.cells())
    pool: List[ScoreCell] = []
    twins: List[TwinCell] = []
    absent: Dict[str, str] = {}
    f: str
    c: str
    p: Path
    for f in features:
        y_paths: List[Path] = [score_path(SCORES, GAP_EVALSET, f, c) for c in cells]
        x_paths: List[Path] = [twins_path(SCORES, GAP_EVALSET, f, c) for c in cells]
        has_y: bool = all(p.is_file() for p in y_paths)
        has_x: bool = all(p.is_file() for p in x_paths)
        absent[f] = ('' if has_x else 'x') + ('' if has_y else 'y')
        if has_y:
            for c, p in zip(cells, y_paths):
                sc: ScoreCell = ScoreCell.load(p, f, c, es.set_id)
                pool.append(sc)
        if has_x:
            for c, p in zip(cells, x_paths):
                tc: TwinCell = TwinCell.load(p, f, c, es.set_id)
                twins.append(tc)
    pq: pd.DataFrame = per_query(pool, recipe, es.queries) if pool else pd.DataFrame()
    pt: pd.DataFrame = per_twin(twins, es.queries) if twins else pd.DataFrame()
    for f in features:
        if absent[f] == '':
            qy: Set[str] = set(pq.loc[pq['feature'] == f, 'qid'])
            qx: Set[str] = set(pt.loc[pt['feature'] == f, 'qid'])
            if qy != qx:
                raise ValueError(f'gap_plane: {f!r}: the pool file has {len(qy)} queries and the twin file {len(qx)}; they must be the same ({len(qy ^ qx)} differ)')
    return pq, pt, absent


def gap_terms(pq_f: pd.DataFrame, rid: str, prefix: str) -> pd.DataFrame:
    """The population terms (`GAP_TERMS`, columns `<prefix><term>`) of the row `rid` of a feature's per-query frame, indexed by qid."""
    fr: pd.DataFrame = pq_f[pq_f['row'] == rid].set_index('qid')
    arr: Dict[str, np.ndarray] = population_arrays(fr)
    return pd.DataFrame({f'{prefix}{k}': arr[k] for k in GAP_TERMS}, index=fr.index)


def terms_of(frame: pd.DataFrame, tag: str) -> Dict[str, np.ndarray]:
    """The population terms of the source `tag` (columns `<tag>_<term>`) of a gap frame, as the arrays `population_side` takes."""
    return {k: frame[f'{tag}_{k}'].to_numpy(dtype=np.float64) for k in GAP_TERMS}


def finite_terms(frame: pd.DataFrame, tag: str) -> np.ndarray:
    """Per query: all the terms of the source `tag` are finite."""
    ok: np.ndarray = np.ones(len(frame), dtype=bool)
    v: np.ndarray
    for v in terms_of(frame, tag).values():
        ok = ok & np.isfinite(v)
    return ok


def gap_frame(pq: pd.DataFrame, pt: pd.DataFrame, queries: pd.DataFrame, feature: str, sources: Dict[str, str], roles: Roles) -> pd.DataFrame:
    """One feature's queries as one frame indexed by qid: slide, group, `effect`, the pseudo-photos' `null_<i>`, the geometry controls' `cfx_<c>` (the twin file, the geometry of the photo
    `roles.photo`) and the population terms `<tag>_<term>` of each source of `sources` (tag -> source; the pool file). A column the feature has no file for is NaN."""
    geometry: str = roles.photo.partition(':')[2]
    parts: List[pd.DataFrame] = []
    tw_f: pd.DataFrame = pt[pt['feature'] == feature] if len(pt) else pt
    if len(tw_f):
        tw: pd.DataFrame = tw_f[(tw_f['measure'] == gap_measure(feature, tw_f['measure'])) & (tw_f['source'] == geometry)].set_index('qid')
        parts.append(tw[['effect'] + [n for n in tw.columns if n.startswith(NULL_PREFIX) or n.startswith('cfx_')]])
    pq_f: pd.DataFrame = pq[pq['feature'] == feature] if len(pq) else pq
    if len(pq_f):
        measure: str = gap_measure(feature, pq_f['measure'])
        tag: str
        source: str
        for tag, source in sources.items():
            parts.append(gap_terms(pq_f, row_id(feature, measure, source), f'{tag}_'))
    cols: List[str] = (['effect'] + [f'{NULL_PREFIX}{i}' for i in range(DRAWS)] + [f'cfx_{c}' for c in roles.controls]
                       + [f'{tag}_{k}' for tag in sources for k in GAP_TERMS])
    g: pd.DataFrame = (pd.concat(parts, axis=1) if parts else pd.DataFrame()).reindex(columns=cols)
    return g.join(queries.drop_duplicates('qid').set_index('qid')[['slide', 'group']], how='left')


def gap_row(feature: str, st: str, g: pd.DataFrame, spec: TableSpec, roles: Roles, sim_src: Sequence[str]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """The table row of a feature in a stratum and the frame of the queries it is computed on (those that have both x and y; a query missing either is in neither). x: `effect` and its
    interval, the pseudo-photos' band and centre, `d0` = effect - centre, the geometry controls' effect; y: `consumed`, `z_loss`, `spread` with intervals, the simulation's `consumed`,
    the WSI back-and-forth's (`geo_y`, `roles.wsi[-1]`) and its paired difference to the photo's (`d_geo`); `z_photo` / `z_wsi` = population z of the photo and of wsi:raw with
    intervals."""
    sub: pd.DataFrame = g[g['group'] == st]
    ok_x: np.ndarray = np.isfinite(sub['effect'].to_numpy(dtype=np.float64))
    ok_y: np.ndarray = finite_terms(sub, 'p') & finite_terms(sub, 'i')
    has_x: bool = bool(ok_x.any())
    has_y: bool = bool(ok_y.any())
    valid: np.ndarray = ok_x & ok_y if has_x and has_y else ok_x if has_x else ok_y
    v: pd.DataFrame = sub[valid]
    boot: Boot = Boot(v['slide'].to_numpy())
    w: np.ndarray = np.ones(len(v))
    row: Dict[str, Any] = {'row': feature, 'col': st, 'sim_wanted': ', '.join(spec.sim_y), 'y_source': spec.y_source, 'echo': float(feature in spec.echo),
                           'missing': GAP_NONE if has_x and has_y else ('' if has_x else 'x') + ('' if has_y else 'y'),
                           'n_x': float(ok_x.sum()), 'n_y': float(ok_y.sum()), **counts_columns(boot, len(v))}
    if has_x:
        e: np.ndarray = v['effect'].to_numpy(dtype=np.float64)
        nulls: pd.DataFrame = v[[f'{NULL_PREFIX}{i}' for i in range(DRAWS)]]
        centre: float = wmean(nanmean(nulls.to_numpy(dtype=np.float64), axis=1), w)
        row['effect'] = wmean(e, w)
        row['effect_lo'], row['effect_hi'] = boot.interval(e, w)
        row['null_lo'], row['null_med'], row['null_hi'] = null_band(nulls, w)
        row['null_mean'] = centre
        row['d0'] = wmean(e - centre, w)
        row['d0_lo'], row['d0_hi'] = boot.interval(e - centre, w)
        c: str
        for c in roles.controls:
            if v[f'cfx_{c}'].notna().any():
                row[f'cfx_{c}'] = wmean(v[f'cfx_{c}'].to_numpy(dtype=np.float64), w)
    if has_y:
        arr_p: Dict[str, np.ndarray] = terms_of(v, 'p')
        pts: Dict[str, float]
        bts: Dict[str, np.ndarray]
        pts, bts = population_gap(arr_p, terms_of(v, 'i'), w, boot, np.ones(len(v), dtype=bool))
        k: str
        for k in ('consumed', 'z_loss', 'spread'):
            row.update(resample_columns(k, pts[k], bts[k]))
        row.update(resample_columns('z_photo', pts['z'], bts['z']))          # z of spec.y_source (the photo) on the row's queries
        row.update(resample_columns('z_wsi', pts['z_ident'], bts['z_ident']))  # z of wsi:raw, same queries: no gap
        picked: bool = False
        j: int
        for j, src in enumerate(sim_src):
            ok_s: np.ndarray = finite_terms(v, f's{j}')
            if not ok_s.any():
                continue
            s_pts: Dict[str, float] = population_side(terms_of(v, f's{j}'), w, boot, ok_s, None)[0]
            if j < len(spec.sim_y):
                if not picked:
                    row['sim_source'], row['sim_y'] = src, s_pts['consumed']
                    picked = True
            else:
                row[f'sim_y@{src}'] = s_pts['consumed']
        ok_c: np.ndarray = finite_terms(v, 'c')
        if ok_c.any():
            c_pts: Dict[str, float]
            c_bts: Dict[str, np.ndarray]
            q_pts: Dict[str, float]
            q_bts: Dict[str, np.ndarray]
            c_pts, c_bts = population_side(terms_of(v, 'c'), w, boot, ok_c, None)
            q_pts, q_bts = population_side(arr_p, w, boot, ok_c, None)
            row['geo_source'] = roles.wsi[-1]
            row.update(resample_columns('geo_y', c_pts['consumed'], c_bts['consumed']))
            row.update(resample_columns('d_geo', q_pts['consumed'] - c_pts['consumed'], q_bts['consumed'] - c_bts['consumed']))
    return row, v


def gap_pair(a: pd.DataFrame, b: pd.DataFrame, ref: str) -> Dict[str, float]:
    """The paired differences feature a minus feature `ref` (b) on the queries both have complete (the same resamples of slides): `dx` = effect, `dy` = consumed, `dz` = z_loss,
    `dzp` = z of the photo, `dzw` = z of wsi:raw."""
    idx: pd.Index = a.index.intersection(b.index)
    fa: pd.DataFrame = a.loc[idx]
    fb: pd.DataFrame = b.loc[idx]
    boot: Boot = Boot(fa['slide'].to_numpy())
    w: np.ndarray = np.ones(len(idx))
    ok: np.ndarray = np.ones(len(idx), dtype=bool)
    d: np.ndarray = (fa['effect'] - fb['effect']).to_numpy(dtype=np.float64)
    out: Dict[str, float] = {f'n@{ref}': float(len(idx)), pair_col('dx', ref): wmean(d, w)}
    out[pair_col('dx', ref, '_lo')], out[pair_col('dx', ref, '_hi')] = boot.interval(d, w)
    a_pts: Dict[str, float]
    a_bts: Dict[str, np.ndarray]
    b_pts: Dict[str, float]
    b_bts: Dict[str, np.ndarray]
    a_pts, a_bts = population_gap(terms_of(fa, 'p'), terms_of(fa, 'i'), w, boot, ok)
    b_pts, b_bts = population_gap(terms_of(fb, 'p'), terms_of(fb, 'i'), w, boot, ok)
    stat: str
    key: str
    for stat, key in (('dy', 'consumed'), ('dz', 'z_loss'), ('dzp', 'z'), ('dzw', 'z_ident')):
        out.update(resample_columns(pair_col(stat, ref), a_pts[key] - b_pts[key], a_bts[key] - b_bts[key]))
    return out


@table('gap_plane', note=('x = effect of the twin group of the photo\'s geometry (mean over the 5 left-out families of log a(photo) - log median a(draws); a = distance to the cloud), null_lo / null_med / '
                          'null_hi = the band of the pseudo-photos, null_mean = its centre, d0 = effect - null_mean. y = consumed = L / H of `y_source` under the table\'s recipe '
                          '(L = mean(s_self - s_pos), H = mean(s_self - mu)); z_loss = 1 - z(y_source) / z(wsi:raw) of the same queries (it does not rise when the vectors move away '
                          'from the negatives together); spread = H / sd. sim_y = consumed of `sim_source` (x of the simulation is null_mean); geo_y = consumed of `geo_source` '
                          '(the WSI back-and-forth: no gap), d_geo = consumed(photo) - geo_y paired. dx / dy / dz @ <feature> = this feature minus that one on the queries both have '
                          '(effect, consumed, z_loss; one set of resamples of slides). n_x / n_y = queries with x / y, n = queries with both (the row\'s). cfx_<control> = effect of a '
                          'geometry control (x ticks). z_photo / z_wsi = population z = mean(s_pos - mu) / mean(sd) of y_source / of wsi:raw on the row\'s queries '
                          '(z_loss = 1 - z_photo / z_wsi); dzp / dzw @ <feature> = the paired differences of z_photo / z_wsi. Compare features by z (a common shift of a query\'s scores '
                          'changes neither its rank nor z); consumed and spread carry the query domain\'s common shift and are not comparable across features (see the note of the parts '
                          'table). sim_y is read only from sim_wanted (a source in the geometry of the photo\'s twin group); a feature without it has no sim_y.'))
def gap_plane_table(_: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The gap plane, one row a feature and stratum (hard, easy): x (`effect` of the twin group of `spec.y_source`'s geometry, its interval, the null band, `d0`), y (`consumed`,
    `z_loss`, `spread` of `spec.y_source` under `spec.recipe`), the simulation's y, the WSI back-and-forth's y and the geometry controls' x, and the paired differences to each of
    `spec.against` (`dx`, `dy`, `dz`). Read from the score files of `spec.features` + `spec.echo` in `GAP_EVALSET`, not from the frame the report hands over (an experiment need not have
    twins of its own); both files of a feature must be of the same set and hold the same queries (`read_gap_files`). A feature missing a file is a row with `missing` x / y / xy."""
    from ExpAndVisualization.core.evalsets.sets import EvalSet                      # noqa: PLC0415  (datasets needs locascope; the card and its tests do not)
    group: Tuple[str, ...] = next(g for g, photo in PHOTO.items() if photo == spec.y_source)
    roles: Roles = roles_of(group)
    sim_src: List[str] = list(spec.sim_y) + list(spec.sim_more)
    sim_geometry: Set[str] = {s.partition(':')[2] for s in group if s.startswith('sim-')}     # GROUP_H: {'invH-H'}; GROUP_RAW: {'invH'}
    wrong: List[str] = [s for s in sim_src if s.partition(':')[2] not in sim_geometry]
    if wrong:
        raise ValueError(f'gap_plane [{spec.recipe}, {spec.y_source}]: the simulated sources {wrong} are not in the geometry {sorted(sim_geometry)} of the photo\'s twin group; '
                         'a circle from another geometry is not comparable to the photo')
    sources: Dict[str, str] = {'p': spec.y_source, 'i': 'wsi:raw', 'c': roles.wsi[-1], **{f's{j}': s for j, s in enumerate(sim_src)}}
    feats: List[str] = list(spec.features) + [e for e in spec.echo if e not in spec.features]
    es: Any = EvalSet.load(EVALSET_ROOT / GAP_EVALSET)
    pq: pd.DataFrame
    pt: pd.DataFrame
    absent: Dict[str, str]
    pq, pt, absent = read_gap_files(es, feats, spec.recipe)
    rows: List[Dict[str, Any]] = []
    frames: Dict[Tuple[str, str], pd.DataFrame] = {}
    gaps: Dict[str, pd.DataFrame] = {f: gap_frame(pq, pt, es.queries, f, sources, roles) for f in feats}
    st: str
    f: str
    r: Dict[str, Any]
    v: pd.DataFrame
    for st in STRATA_ORDER:
        for f in feats:
            r, v = gap_row(f, st, gaps[f], spec, roles, sim_src)
            rows.append(r)
            if r['missing'] == GAP_NONE:
                frames[(f, st)] = v
    ref: str
    for r in rows:
        for ref in spec.against:
            a: Optional[pd.DataFrame] = frames.get((r['row'], r['col']))
            b: Optional[pd.DataFrame] = frames.get((ref, r['col']))
            if a is not None and b is not None and r['row'] != ref:
                r.update(gap_pair(a, b, ref))
    for f in feats:
        in_table: str = ', '.join(f'{r["col"]}={r["missing"]} (n_x {int(r["n_x"])}, n_y {int(r["n_y"])})' for r in rows if r['row'] == f)
        print(f'gap_plane [{spec.recipe}, {spec.y_source}] {f}: score files missing for axis {absent[f] or GAP_NONE}; rows {in_table}', flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------------------
# the rules of the gap plane (fixed before the numbers they read; read from the table the report wrote)
# ----------------------------------------------------------------------------------------------------------------------------------

GapRule = Callable[[pd.DataFrame, str, str], Optional[str]]      # (long table, recipe, stratum) -> what the claim does in that stratum; None where a number is missing


def known(r: Optional[pd.Series], *cols: str) -> bool:
    """The row exists and all the named columns are finite in it."""
    return r is not None and all(c in r.index and np.isfinite(float(r[c])) for c in cols)


def gap_summary(words: Dict[str, Optional[str]]) -> Tuple[str, str]:
    """(kind, text) of a claim over the strata: kind = holds | holds on <stratum> only | does not hold | undetermined, text = kind and each stratum's word."""
    detail: str = '; '.join(f'{st}: {w if w is not None else "rows missing"}' for st, w in words.items())
    held: List[str] = [st for st, w in words.items() if w == 'holds']
    kind: str = ('undetermined' if any(w is None for w in words.values()) else 'holds' if len(held) == len(words) else f'holds on {held[0]} only' if held else 'does not hold')
    return kind, f'{kind} ({detail})'


def gap_verdict(long: pd.DataFrame, rule: GapRule) -> str:
    """The rule on the main figure (`GAP_MAIN`, photo:H) and on the secondary one (`GAP_RAW`, photo:raw); said when they differ."""
    main: Tuple[str, str] = gap_summary({st: rule(long, GAP_MAIN, st) for st in STRATA_ORDER})
    raw: Tuple[str, str] = gap_summary({st: rule(long, GAP_RAW, st) for st in STRATA_ORDER})
    return f'{main[1]} [gap plane, {GAP_MAIN}, photo:H]; secondary [{GAP_RAW}, photo:raw]: {raw[1]}' + ('' if main[0] == raw[0] else '; the main and the secondary figure differ')


def gap_row_of(long: pd.DataFrame, recipe: str, feature: str, st: str) -> Optional[pd.Series]:
    return lookup(long, f'gap_plane [{recipe}]', feature, st)


def gap_rule_outside(fm: str) -> GapRule:
    """C (the photo is outside, and the gap is large), on the feature `fm`: x = the lower end of the interval of d0 above 0; y = the lower end of the interval of consumed(photo) minus
    consumed(the WSI back-and-forth) above 0."""
    def word(long: pd.DataFrame, recipe: str, st: str) -> Optional[str]:
        r: Optional[pd.Series] = gap_row_of(long, recipe, fm, st)
        if not known(r, 'd0_lo', 'd_geo_lo'):
            return None
        x_ok: bool = float(r['d0_lo']) > 0.0                                   # type: ignore[index]
        y_ok: bool = float(r['d_geo_lo']) > 0.0                                # type: ignore[index]
        if x_ok and y_ok:
            return 'holds'
        if x_ok:
            return 'outside, but eats no more than the resampling'
        if y_ok:
            return 'eats a lot, but is not farther out than an unseen simulation'
        return 'does not hold'
    return word


def gap_rule_phase(phase: str, control: str, fm: str) -> GapRule:
    """D (the phase signal `phase` makes the gap smaller), against the FM `fm` and the intensity control `control`: (1) consumed(phase) - consumed(fm) has the upper end of its interval below
    0; (2) z_loss(phase) - z_loss(fm) too (else `consumed only`: the common shift went, the positive's z did not); (3) z_photo(phase) - z_photo(control) has the lower end of its interval
    above 0, and the control's own z_photo - z_photo(fm) does not have its lower end above 0. x is not in the rule. Rule 3 reads z of the photo since 2026-12-03 (changed after the numbers
    were seen; it read consumed before)."""
    def word(long: pd.DataFrame, recipe: str, st: str) -> Optional[str]:
        r: Optional[pd.Series] = gap_row_of(long, recipe, phase, st)
        c: Optional[pd.Series] = gap_row_of(long, recipe, control, st)
        if not (known(r, pair_col('dy', fm, '_hi'), pair_col('dz', fm, '_hi'), pair_col('dzp', control, '_lo')) and known(c, pair_col('dzp', fm, '_lo'))):
            return None
        if not float(r[pair_col('dy', fm, '_hi')]) < 0.0:                                      # type: ignore[index]
            return 'consumed is not lower than the FM (rule 1)'
        if not float(r[pair_col('dz', fm, '_hi')]) < 0.0:                                      # type: ignore[index]
            return 'consumed only: z_loss is not lower (rule 2)'
        if not float(r[pair_col('dzp', control, '_lo')]) > 0.0 or float(c[pair_col('dzp', fm, '_lo')]) > 0.0:      # type: ignore[index]
            return 'not the phase\'s credit: the photo\'s z is not above the intensity control\'s, or the control\'s is above the FM\'s too (rule 3, on z of the photo)'
        return 'holds'
    return word


def gap_rule_lower(feature: str, fm: str) -> GapRule:
    """F (the feature makes the gap smaller against the positions' spacing), against the FM `fm`: consumed(feature) - consumed(fm) and z_loss(feature) - z_loss(fm) both have the upper end
    of their interval below 0 (only the first = `consumed only`). x is not in the rule."""
    def word(long: pd.DataFrame, recipe: str, st: str) -> Optional[str]:
        r: Optional[pd.Series] = gap_row_of(long, recipe, feature, st)
        if not known(r, pair_col('dy', fm, '_hi'), pair_col('dz', fm, '_hi')):
            return None
        if not float(r[pair_col('dy', fm, '_hi')]) < 0.0:                                      # type: ignore[index]
            return 'consumed is not lower than the FM'
        if not float(r[pair_col('dz', fm, '_hi')]) < 0.0:                                      # type: ignore[index]
            return 'consumed only: z_loss is not lower'
        return 'holds'
    return word


# ----------------------------------------------------------------------------------------------------------------------------------
# the figure: read from the table the report wrote
# ----------------------------------------------------------------------------------------------------------------------------------

def finite_or(r: pd.Series, col: str) -> Optional[float]:
    """The value of a column of a table row, None where it is absent or NaN."""
    return float(r[col]) if col in r.index and np.isfinite(float(r[col])) else None


def gap_colour(feature: str, echo: float) -> str:
    """The colour a feature is drawn in, on the plane and in the legend: `ink_of`, lightened for a feature of the `echo`."""
    return mix(ink_of(feature), 255, ECHO_LIGHTEN) if echo else ink_of(feature)


def frame_check(kind: str, spec: FigureSpec, fig: plt.Figure, marks: List[Tuple[str, str, str, str, float]], frame: Tuple[Tuple[float, float], Tuple[float, float]]) -> None:
    """Prints the span of the marks against the frame; raises (after closing `fig`) when nothing is drawn or a value lies outside the frame."""
    (x0, x1), (y0, y1) = frame
    seen_x: List[float] = [m[4] for m in marks if m[2] == 'x']
    seen_y: List[float] = [m[4] for m in marks if m[2] == 'y']
    if not seen_x or not seen_y:
        raise ValueError(f'{kind}{spec.tag} [{spec.recipe}]: no feature has both axes in the table; nothing to draw')
    print(f'{kind}{spec.tag} [{spec.recipe}]: marks span x {min(seen_x):.3f} .. {max(seen_x):.3f}, y {min(seen_y):.3f} .. {max(seen_y):.3f}; frame x {x0} .. {x1}, y {y0} .. {y1}',
          flush=True)
    limits: Dict[str, Tuple[float, float]] = {'x': (x0, x1), 'y': (y0, y1)}
    outside: List[str] = list(dict.fromkeys(f'{f} [{s}] {what} = {value:.3f} ({axis})' for f, s, axis, what, value in marks if value < limits[axis][0] or value > limits[axis][1]))
    if outside:
        plt.close(fig)
        raise ValueError(f'{kind}{spec.tag} [{spec.recipe}]: values outside the frame x {x0} .. {x1}, y {y0} .. {y1}: {"; ".join(outside)}')


def red_lines(fig: plt.Figure, lines: List[str]) -> None:
    """The lines that name what is not drawn, under the title in MISSING_INK; the top margin moves down for each wrapped line."""
    text: str = '\n'.join(textwrap.fill(line, 160) for line in lines)
    fig.subplots_adjust(top=0.87 - 0.025 * text.count('\n'))                     # room under the title for the red line(s)
    fig.text(0.07, 0.952, text, ha='left', va='top', fontsize=8, color=MISSING_INK)


@figure('gap_plane')
def gap_plane_figure(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = `effect`, y = `consumed`, hard and easy in two panels, read from the `gap_plane` table of the report (`spec.recipe`). A feature: a filled triangle at (effect, consumed) with
    the 95 % intervals over slides in both directions and its z_loss beside it, a hollow circle at (the null's centre, the simulation's consumed), a short tick on the x axis at the
    effect of each geometry control and on the y axis at the consumed of the WSI back-and-forth; a bar at the top of the panel is the feature's null band of x, and one pale grey band over
    the panel's full height spans the null bands of all its drawn features together (min null_lo .. max null_hi). Features of the `echo`
    are the same in a lighter colour. One colour a feature, the same in every figure. A feature without both axes is not drawn: the legend and a red line under the title say so. The
    frame is `FRAMES['gap_plane']`; the union of the marks is printed, and a value to draw outside the frame is an error (no figure is saved)."""
    tab: pd.DataFrame = long_rows(out, 'gap_plane', spec.recipe)
    if not len(tab):
        raise ValueError(f'gap_plane: no rows of `gap_plane [{spec.recipe}]` in {out / "long.tsv"}')
    labels: Dict[str, str] = dict(spec.labels)
    (x0, x1), (y0, y1) = FRAMES['gap_plane']
    features: List[str] = list(dict.fromkeys(tab['row']))
    y_source: str = str(tab['y_source'].iloc[0])
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, len(STRATA_ORDER), figsize=(12.0, 5.2), squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12, wspace=0.06)
    marks: List[Tuple[str, str, str, str, float]] = []       # every value drawn: (feature, stratum, axis, what, value)
    drawn: Set[str] = set()                                  # the features with a triangle in some panel
    undrawn: Dict[str, List[str]] = {}                       # feature -> per stratum it is not drawn in, the axes it misses
    no_circle: Dict[str, List[str]] = {}                     # feature -> the strata it is drawn in without a simulation circle
    sim_names: List[str] = []
    ctrl_shapes: Dict[str, str] = {}
    p: int
    st: str
    for p, st in enumerate(STRATA_ORDER):
        ax: plt.Axes = axes[0][p]
        style_axes(ax)
        d: pd.DataFrame = tab[tab['col'] == st].set_index('row')
        feature: str
        nth: int = 0                                         # the features drawn in this panel so far
        for feature in features:
            if feature not in d.index:
                continue
            if str(d.loc[feature, 'missing']) != GAP_NONE:
                undrawn.setdefault(feature, []).append(f'{st}: no {d.loc[feature, "missing"]}')
                continue
            r: pd.Series = d.loc[feature]
            colour: str = gap_colour(feature, float(r['echo']))
            x: float = float(r['effect'])
            y: float = float(r['consumed'])
            band_y: float = BAND_TOP - BAND_STEP * nth
            ax.plot([float(r['null_lo']), float(r['null_hi'])], [band_y, band_y], color=colour, lw=BAND_PT, solid_capstyle='butt', transform=ax.get_xaxis_transform(), zorder=1)
            mark(ax, x, y, PHOTO_MARKER, colour, xerr=(x - float(r['effect_lo']), float(r['effect_hi']) - x), yerr=(y - float(r['consumed_lo']), float(r['consumed_hi']) - y), capsize=2.0,
                 size=PHOTO_PX * GAP_SCALE)
            ax.annotate(f'{float(r["z_loss"]):.2f}', (x, y), xytext=(7, Z_LOSS_DY[nth % len(Z_LOSS_DY)]), textcoords='offset points', fontsize=8, color=INK_SOFT, zorder=4)
            nth += 1
            drawn.add(feature)
            marks += [(feature, st, 'x', n, float(r[n])) for n in ('effect', 'effect_lo', 'effect_hi', 'null_lo', 'null_hi')]
            marks += [(feature, st, 'y', n, float(r[n])) for n in ('consumed', 'consumed_lo', 'consumed_hi')]
            sim_y: Optional[float] = finite_or(r, 'sim_y')
            if sim_y is None:
                no_circle.setdefault(feature, []).append(st)
            if sim_y is not None:
                ax.plot([float(r['null_mean'])], [sim_y], marker='o', ls='', markersize=CONTROL_PX * PX * GAP_SCALE, markerfacecolor='white', markeredgecolor=colour, markeredgewidth=1.2,
                        zorder=3)
                marks += [(feature, st, 'x', 'null_mean', float(r['null_mean'])), (feature, st, 'y', 'sim_y', sim_y)]
                sim_names.append(str(r['sim_source']))
            col: str
            for col in [c for c in d.columns if c.startswith('sim_y@')]:
                more: Optional[float] = finite_or(r, col)
                if more is not None:
                    shape: str = ctrl_shapes.setdefault(col[len('sim_y@'):], CONTROL_MARKERS[len(ctrl_shapes) % len(CONTROL_MARKERS)])
                    ax.plot([float(r['null_mean'])], [more], marker=shape, ls='', markersize=CONTROL_PX * PX * GAP_SCALE, markerfacecolor='white', markeredgecolor=colour,
                            markeredgewidth=1.2, zorder=3)
                    marks += [(feature, st, 'x', 'null_mean', float(r['null_mean'])), (feature, st, 'y', col, more)]
            for col in [c for c in d.columns if c.startswith('cfx_')]:
                ctrl: Optional[float] = finite_or(r, col)
                if ctrl is not None:
                    ax.plot([ctrl], [0.0], marker='|', ls='', markersize=TICK_PT, markeredgecolor=colour, markeredgewidth=TICK_EDGE_PT, transform=ax.get_xaxis_transform(), clip_on=False,
                            zorder=3)
                    marks.append((feature, st, 'x', col, ctrl))
            geo: Optional[float] = finite_or(r, 'geo_y')
            if geo is not None:
                ax.plot([0.0], [geo], marker='_', ls='', markersize=TICK_PT, markeredgecolor=colour, markeredgewidth=TICK_EDGE_PT, transform=ax.get_yaxis_transform(), clip_on=False, zorder=3)
                marks.append((feature, st, 'y', 'geo_y', geo))
        nulls: List[float] = [m[4] for m in marks if m[1] == st and m[3] in ('null_lo', 'null_hi')]
        if nulls:                                            # one band a panel: one a feature would stack into darker overlaps
            ax.axvspan(min(nulls), max(nulls), color=REFERENCE, alpha=0.12, lw=0, zorder=1)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(st, loc='left', fontsize=9)
        ax.set_xlabel('effect (how far outside: log distance of the photo to the cloud / that of an unseen simulation)', fontsize=8)
        if p == 0:
            ax.set_ylabel(f'consumed of {y_source} (the gap against the spacing of the places)', fontsize=8)
    frame_check('gap_plane', spec, fig, marks, FRAMES['gap_plane'])
    head_colour: str = 'colour = feature'
    head_shape: str = 'shape = what is drawn'
    handles: List[Union[Line2D, Patch]] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, color=gap_colour(f, float(tab[tab['row'] == f]['echo'].iloc[0])), ls='', markersize=MARKER_PX * PX * GAP_SCALE, markeredgecolor='white',
                       label=feature_label(f, labels) + (' (echo)' if float(tab[tab['row'] == f]['echo'].iloc[0]) else '') + ('' if f in drawn else ' -- not drawn: no data'))
                for f in features]
    handles += [Line2D([], [], ls='', label=head_shape),
                Line2D([], [], marker=PHOTO_MARKER, color=INK_SOFT, ls='', markersize=MARKER_PX * PX * GAP_SCALE, markeredgecolor='white', label='photo (filled), 95 % interval over slides'),
                Line2D([], [], marker='o', ls='', markersize=CONTROL_PX * PX * GAP_SCALE, markerfacecolor='white', markeredgecolor=INK_SOFT, markeredgewidth=1.2, label='simulation: x = null centre'),
                Line2D([], [], marker='|', ls='', markersize=TICK_PT, markeredgecolor=INK_SOFT, markeredgewidth=TICK_EDGE_PT, label='x axis: geometry control'),
                Line2D([], [], marker='_', ls='', markersize=TICK_PT, markeredgecolor=INK_SOFT, markeredgewidth=TICK_EDGE_PT, label='y axis: WSI back-and-forth'),
                Line2D([], [], color=INK_SOFT, lw=BAND_PT, label='null band of x of one feature (bar at the top)'),
                Patch(facecolor=REFERENCE, alpha=0.12, lw=0, label='null band of x, all drawn features together')]
    handles += [Line2D([], [], marker=s, ls='', markersize=CONTROL_PX * PX * GAP_SCALE, markerfacecolor='white', markeredgecolor=INK_SOFT, markeredgewidth=1.2, label=f'simulation: {src}')
                for src, s in ctrl_shapes.items()]
    leg: Legend = axes[0][-1].legend(handles=handles, title='number beside a triangle = z_loss', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE,
                                     loc='upper left', borderaxespad=0.0, labelspacing=1.0)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    plt.setp(leg.get_title(), color=INK)
    flush_headers(leg, [head_colour, head_shape])
    wanted: str = str(tab['sim_wanted'].iloc[0])
    lines: List[str] = []
    if undrawn:
        lines.append('NOT DRAWN (no data): ' + ', '.join(f'{feature_label(f, labels)} [{"; ".join(why)}]' for f, why in undrawn.items()))
    if no_circle:
        lines.append(f'NO SIMULATION CIRCLE (the score file has no {wanted}): ' + ', '.join(f'{feature_label(f, labels)} [{", ".join(sts)}]' for f, sts in no_circle.items()))
    if lines:
        red_lines(fig, lines)
    absent_x: List[str] = [f for f in features if any(str(m) in ('x', 'xy') for m in tab[tab['row'] == f]['missing'])]
    absent_y: List[str] = [f for f in features if any(str(m) in ('y', 'xy') for m in tab[tab['row'] == f]['missing'])]
    sims: str = ', '.join(dict.fromkeys(sim_names)) or 'none'
    note: str = (f'x: effect of the twin group of the geometry of {y_source} (leave-one-family-out over the 5 simulator families; the bar at the top = the 2.5-97.5 % of the pseudo-photos, the grey band = all drawn features\' bars together, the hollow circle sits at '
                 f'its centre, the mean of the left-out families\' sampling). y: consumed = L / H of {y_source} under {spec.recipe} (the circle\'s y: {sims}, one family, not the left-out sampling, '
                 f'in the photo\'s geometry; a feature without {wanted} has no circle and is named in red). z_loss = 1 - z({y_source}) / z(wsi:raw). Not drawn: missing x (twins) [{", ".join(absent_x) or "none"}]; missing y (pool) '
                 f'[{", ".join(absent_y) or "none"}].')
    fig.suptitle(f'gap plane: is the photo outside (x), and how much of the self-similarity does the gap eat (y)  [{spec.recipe}, {y_source}]', x=0.07, y=0.985, ha='left', fontsize=9, color=INK)
    fig.text(0.07, 0.0, textwrap.fill(note, 190), ha='left', va='top', fontsize=6.5, color=INK_SOFT)
    path: Path = out / f'gap_plane{spec.tag}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


@figure('z_plane')
def z_plane_figure(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = z of wsi:raw (no gap: how well the places are told apart), y = z of the photo (`y_source` of the gap_plane table under spec.recipe), hard and easy in two panels, one filled
    triangle a feature with the 95 % intervals over slides in both directions, the diagonal y = x. Read from the `gap_plane` table (long.tsv); a feature without finite z values is named
    in red, not drawn. The frame is square and taken from the data (both axes the same (lo, hi), `Z_FRAME_*`); the span is printed, and a figure with nothing drawn is an error."""
    tab: pd.DataFrame = long_rows(out, 'gap_plane', spec.recipe)
    if not len(tab):
        raise ValueError(f'z_plane: no rows of `gap_plane [{spec.recipe}]` in {out / "long.tsv"}')
    labels: Dict[str, str] = dict(spec.labels)
    features: List[str] = list(dict.fromkeys(tab['row']))
    y_source: str = str(tab['y_source'].iloc[0])
    seen: List[float] = [float(r[n]) for _, r in tab[tab['col'].isin(STRATA_ORDER)].iterrows() if finite_or(r, 'z_wsi') is not None and finite_or(r, 'z_photo') is not None
                         for n in ('z_wsi', 'z_wsi_lo', 'z_wsi_hi', 'z_photo', 'z_photo_lo', 'z_photo_hi') if finite_or(r, n) is not None]
    low: float = min(seen, default=0.0)                      # nothing to draw: any frame, `frame_check` raises
    high: float = max(seen, default=0.0)
    x0: float = min(Z_FRAME_FLOOR, low - Z_FRAME_PAD_LO * (high - low))
    x1: float = high + Z_FRAME_PAD_HI * (high - low)
    frame: Tuple[Tuple[float, float], Tuple[float, float]] = ((x0, x1), (x0, x1))        # square, so the diagonal is at 45 degrees
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, len(STRATA_ORDER), figsize=(12.0, 6.0), squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12, wspace=0.06)
    marks: List[Tuple[str, str, str, str, float]] = []
    drawn: Set[str] = set()
    undrawn: Dict[str, List[str]] = {}
    p: int
    st: str
    for p, st in enumerate(STRATA_ORDER):
        ax: plt.Axes = axes[0][p]
        style_axes(ax)
        ax.plot([x0, x1], [x0, x1], color=REFERENCE, ls='--', lw=1.0, zorder=1)          # the diagonal over the whole (square) frame
        d: pd.DataFrame = tab[tab['col'] == st].set_index('row')
        feature: str
        for feature in features:
            if feature not in d.index:
                continue
            r: pd.Series = d.loc[feature]
            x: Optional[float] = finite_or(r, 'z_wsi')
            y: Optional[float] = finite_or(r, 'z_photo')
            if x is None or y is None:
                undrawn.setdefault(feature, []).append(f'{st}: no {r["missing"]}')
                continue
            colour: str = gap_colour(feature, float(r['echo']))
            mark(ax, x, y, PHOTO_MARKER, colour, xerr=(x - float(r['z_wsi_lo']), float(r['z_wsi_hi']) - x), yerr=(y - float(r['z_photo_lo']), float(r['z_photo_hi']) - y),
                 capsize=2.0, size=PHOTO_PX * GAP_SCALE)
            drawn.add(feature)
            marks += [(feature, st, 'x', n, float(r[n])) for n in ('z_wsi', 'z_wsi_lo', 'z_wsi_hi')]
            marks += [(feature, st, 'y', n, float(r[n])) for n in ('z_photo', 'z_photo_lo', 'z_photo_hi')]
        ax.set_xlim(x0, x1)
        ax.set_ylim(x0, x1)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(st, loc='left', fontsize=9)
        ax.set_xlabel('z of wsi:raw (the WSI tile as its own query: no gap; how well the places are told apart)', fontsize=8)
        if p == 0:
            ax.set_ylabel(f'z of {y_source} (the same places, with the real photo)', fontsize=8)
    frame_check('z_plane', spec, fig, marks, frame)
    head_colour: str = 'colour = feature'
    head_shape: str = 'shape = what is drawn'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, color=gap_colour(f, float(tab[tab['row'] == f]['echo'].iloc[0])), ls='', markersize=MARKER_PX * PX * GAP_SCALE, markeredgecolor='white',
                       label=feature_label(f, labels) + (' (echo)' if float(tab[tab['row'] == f]['echo'].iloc[0]) else '') + ('' if f in drawn else ' -- not drawn: no data'))
                for f in features]
    handles += [Line2D([], [], ls='', label=head_shape),
                Line2D([], [], marker=PHOTO_MARKER, color=INK_SOFT, ls='', markersize=MARKER_PX * PX * GAP_SCALE, markeredgecolor='white', label='photo (filled), 95 % interval over slides, both axes'),
                Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=Z_DIAGONAL_LABEL)]
    leg: Legend = axes[0][-1].legend(handles=handles, title='', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0,
                                     labelspacing=1.0)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    flush_headers(leg, [head_colour, head_shape])
    lines: List[str] = []
    if spec.recipe in CEILING:
        lines.append(CEILING[spec.recipe])
    if undrawn:
        lines.append('NOT DRAWN (no data): ' + ', '.join(f'{feature_label(f, labels)} [{"; ".join(why)}]' for f, why in undrawn.items()))
    if lines:
        red_lines(fig, lines)
    note: str = (f'z = mean(s_pos - mu) / mean(sd) over the queries of a stratum (a ratio of means; the 95 % intervals resample slides). x: z of wsi:raw, y: z of {y_source}, '
                 f'negatives of {spec.recipe}. On the diagonal the gap costs nothing; the drop below it is what the gap costs, in units of the negatives\' spread; 1 - y / x = z_loss of the '
                 'gap_plane table. z is comparable across features (a common shift of a query\'s scores changes neither its rank nor z); consumed and spread are not. '
                 'A feature without both z values is named in red.')
    fig.suptitle(f'z plane: how well the places are told apart without the gap (x) and with the real photo (y)  [{spec.recipe}, {y_source}]', x=0.07, y=0.985, ha='left', fontsize=9, color=INK)
    fig.text(0.07, 0.0, textwrap.fill(note, 190), ha='left', va='top', fontsize=6.5, color=INK_SOFT)
    path: Path = out / f'z_plane{spec.tag}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path
