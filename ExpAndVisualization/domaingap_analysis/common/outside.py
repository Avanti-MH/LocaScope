"""The leave-one-family-out `outside` statistic on twins (`TWIN_STATS['outside']`: the `effect` of a twin group, the x of the gap plane), the score -> distance table, and
the gap plane: the `gap_plane` table (x = `effect` of the feature's twin score file, y = `consumed`, and z of the photo and of wsi:raw, from its pool score file), its rules
and the `z_plane` figure (x = z of wsi:raw, y = z of the photo) that D1 (`D_coae`: the CoAE variants) draws; `ink_of` gives a feature its colour in every figure that uses it.
A representation joins by its `ScoreKind` (`core.features.registry.score_kind`; `DISTANCES` turns its `meaning` into a distance) and its score files; nothing else here knows which representation it is.

Per place and per left-out family k: the cloud = the WSI + the 8 draws of each of the other four families; the targets = the photo, the 8 draws of the left-out family and the geometry
controls. a(t) = the distance of t to the nearest point of the cloud (a vector or distance representation), or the excess of its signed difference to the WSI beyond the cloud's range
(a scalar statistic). top(t) = 1 when a(photo) is strictly greater than every a(draw of the left-out family). Under "the photo is just one more unseen simulation" the photo is the
farthest of 9 with probability 1/9 (`NULL_RATE`).
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.legend import Legend     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.boot import Boot, wmean, wquantile                                                     # noqa: E402
from ExpAndVisualization.core.card.cells import ScoreCell, TwinCell, row_id                                          # noqa: E402
from ExpAndVisualization.core.card.stats import nanmean, per_query, per_twin, twin_stat              # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, counts_columns, lookup, population_arrays, population_gap, population_side, table   # noqa: E402
from ExpAndVisualization.core.features.registry import score_kind                                                    # noqa: E402
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, MISSING_INK, PX, REFERENCE, FigureSpec, feature_label,   # noqa: E402
                                               figure, flush_headers, mark, marker_style, style_axes)
from ExpAndVisualization.core.paths import EVALSET_ROOT                              # noqa: E402
from ExpAndVisualization.core.scorecache import MADE_BY                                                              # noqa: E402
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
SHIFT0: str = 'shift 0'                   # the measure of a matcher at shift 0 (core/features/sig.py names its measures '<arg>, shift 0' / '<arg>, shift searched')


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

def null_band(f: pd.DataFrame, w: np.ndarray) -> Tuple[float, float, float]:
    """The 2.5 %, 50 % and 97.5 % points of the pseudo-photo effects (`NULL_PREFIX` columns) pooled over the places of `f` (8 a place); a place weighs `w` in all, shared
    evenly by its finite pseudo-effects (the weights of the photo's effect)."""
    cols: List[str] = [n for n in f.columns if n.startswith(NULL_PREFIX)]
    x: np.ndarray = f[cols].to_numpy(dtype=np.float64)
    n_ok: np.ndarray = np.isfinite(x).sum(axis=1).astype(np.float64)
    ww: np.ndarray = np.repeat((w / np.maximum(n_ok, 1.0))[:, None], len(cols), axis=1)
    lo, med, hi = wquantile(x.ravel(), ww.ravel(), [0.025, 0.5, 0.975])
    return lo, med, hi


# ----------------------------------------------------------------------------------------------------------------------------------
# the gap plane: x = `effect` (is the photo farther out than an unseen simulation), y = `consumed` (how much of the self-similarity the gap eats)
# ----------------------------------------------------------------------------------------------------------------------------------
# `effect` has an unseen simulation's distance for its denominator: a feature trained to be invariant to the simulations shrinks the photo's distance and the simulation's together and
# the ratio stays. `consumed` = L / H is in the unit of the distance to the other places, so it says how large the gap is against what tells places apart. Both are read from the score
# files at report time (the twin file of the feature for x, its pool file for y), on the same queries.

STRATA_ORDER: Tuple[str, str] = ('hard', 'easy')
PHOTO_MARKER: str = '^'                                  # the real photo is a triangle in every figure that does not use the shape for the model
PHOTO_PX: float = 12.0
GAP_EVALSET: str = 'tile256'
GAP_MAIN: str = 'turn-known'                          # the recipe of the main figure: the turn is known, as in the `H` twin group (a ceiling condition); every feature has it
GAP_RAW: str = 'realistic'                            # the recipe of the secondary figure (`photo:raw`: scale and turn unknown)
GAP_TERMS: Tuple[str, ...] = ('d', 'a', 'h', 'l')     # the per-query terms of the population arithmetic (`population_arrays`)
GAP_NONE: str = 'complete'                            # the `missing` column of a feature that has both axes (not 'none': read_csv would read that as NaN)
#: feature spec (or its prefix up to and including the first colon) -> its dark colour, the same in every figure that draws it. The encoders (uni2, the CoAE variants): one colour each
GAP_INK: Dict[str, str] = {'fm:uni2-cls_avg': '#000000', 'fm:gigapath-cls_avg': '#6a3d9a', 'coae:': '#b15928', 'sig:grey': '#4d4d4d', 'sig:mono-8+24': '#8c510a',
                           'sig:poc-4-48': '#01665e', 'sig:lp-8+24': '#b2182b',
                           'sig:bp-8+24': '#1b7837',                                                     # the band-pass image of C3
                           'sig:poc-8+24': '#d95f02',                                                    # the poc of lp's band (C2)
                           'phase:cofig-pc': '#c51b7d',                                                  # phase congruency, a single signal of xP2's target (C3, C5)
                           'phase:cofig-tw1-8': '#7a8b00',                                               # bp1-8-wimg, the band-pass image of xP2's target (C3, C5)
                           'sig:cofig': '#7b3294',                                                      # the P group (common/signals.py P_GROUP): C3, C2
                           'coae:large-mix-vref-sims-bench+bench-real-uni2-wrecon0:cls': '#d50000',      # CoAE xP2, red (the specs of common/arms.py)
                           'coae:large-mix-vref-sims-bench+bench-real-uni2:cls': '#7b1fa2',              # CoAE RP2, purple
                           'coae:large-mix-vref-sims-bench+bench-real-uni2-vnceonly:cls': '#0d47a1',     # CoAE xV, blue
                           'coae:large-mix-vref-sims-bench+bench-real-uni2-wpool0-vnce:cls': '#e67700',  # CoAE RV2, orange
                           'coae:large-mix-vref-sims-bench+bench-real-uni2-vnce:cls': '#5d3a1a'}         # CoAE RPV2, dark brown
Z_FILLED_LABEL: str = 'filled: the encoder\'s recipe has the V (view contrast) term'     # z_plane: the fill of a mark (`FigureSpec.marked`)
Z_HOLLOW_LABEL: str = 'hollow: it does not'
GAP_SCALE: float = 1.6                                # the marks of this figure (and their legend symbols) against the shared marker sizes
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


def read_gap_files(es: Any, features: Sequence[str], recipe: str, sources: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """The per-query frame (pool leaves of `sources`, `recipe`) and the per-twin frame (twin leaves) of `features` in the evaluation set `es`, read now (nothing is scored), and per feature
    which axis has no complete set of leaves (`x` twins, `y` pool; '' = both). A feature whose two kinds of leaves do not hold the same queries is an error."""
    cells: List[str] = list(es.cells())
    pool: List[ScoreCell] = []
    twins: List[TwinCell] = []
    absent: Dict[str, str] = {}
    f: str
    for f in features:
        ys: List[Optional[ScoreCell]] = [ScoreCell.fetch(MADE_BY, es.root.name, es.set_id, c, f, sources, sources) for c in cells]
        xs: List[Optional[TwinCell]] = [TwinCell.fetch(MADE_BY, es.root.name, es.set_id, c, f, None) for c in cells]
        has_y: bool = all(y is not None for y in ys)
        has_x: bool = all(x is not None for x in xs)
        absent[f] = ('' if has_x else 'x') + ('' if has_y else 'y')
        if has_y:
            pool += [y for y in ys if y is not None]
        if has_x:
            twins += [x for x in xs if x is not None]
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


def finite_x(frame: pd.DataFrame) -> np.ndarray:
    """Per query of a gap frame: x (`effect`) is finite."""
    return np.isfinite(frame['effect'].to_numpy(dtype=np.float64))


def finite_y(frame: pd.DataFrame) -> np.ndarray:
    """Per query of a gap frame: y and z can be read (all the terms of the photo `p` and of wsi:raw `i` are finite)."""
    return finite_terms(frame, 'p') & finite_terms(frame, 'i')


def gap_row(feature: str, st: str, g: pd.DataFrame, spec: TableSpec, roles: Roles, sim_src: Sequence[str]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """The table row of a feature in a stratum and the frame of the queries it is computed on (those that have every axis the row has: with both x and y, a query missing either is
    in neither; with one of them, the queries that have it). x: `effect` and its
    interval, the pseudo-photos' band and centre, `d0` = effect - centre, the geometry controls' effect; y: `consumed`, `z_loss`, `spread` with intervals, the simulation's `consumed`,
    the WSI back-and-forth's (`geo_y`, `roles.wsi[-1]`) and its paired difference to the photo's (`d_geo`); `z_photo` / `z_wsi` = population z of the photo and of wsi:raw with
    intervals."""
    sub: pd.DataFrame = g[g['group'] == st]
    ok_x: np.ndarray = finite_x(sub)
    ok_y: np.ndarray = finite_y(sub)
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
    """The paired differences feature a minus feature `ref` (b), `a` and `b` being the frames of their rows (`gap_row`), on the queries both rows are computed on (the same resamples
    of slides): `dx` = effect where both rows have x; `dy` = consumed, `dz` = z_loss, `dzp` = z of the photo, `dzw` = z of wsi:raw where both rows have y; `n@ref` = the number of
    those queries. A difference an axis of which one row lacks is not in the result; with no axis in common the result is empty."""
    has_x: bool = bool(finite_x(a).any() and finite_x(b).any())
    has_y: bool = bool(finite_y(a).any() and finite_y(b).any())
    if not (has_x or has_y):
        return {}
    idx: pd.Index = a.index.intersection(b.index)
    fa: pd.DataFrame = a.loc[idx]
    fb: pd.DataFrame = b.loc[idx]
    boot: Boot = Boot(fa['slide'].to_numpy())
    w: np.ndarray = np.ones(len(idx))
    out: Dict[str, float] = {f'n@{ref}': float(len(idx))}
    if has_x:
        d: np.ndarray = (fa['effect'] - fb['effect']).to_numpy(dtype=np.float64)
        out[pair_col('dx', ref)] = wmean(d, w)
        out[pair_col('dx', ref, '_lo')], out[pair_col('dx', ref, '_hi')] = boot.interval(d, w)
    if has_y:
        ok: np.ndarray = np.ones(len(idx), dtype=bool)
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
                          '(the WSI back-and-forth: no gap), d_geo = consumed(photo) - geo_y paired. dx / dy / dz @ <feature> = this feature minus that one on the queries both rows are '
                          'computed on (effect, consumed, z_loss; one set of resamples of slides; n@<feature> = their number); dx needs x in both rows, dy / dz need y in both, '
                          'else empty. n_x / n_y = queries with x / y, n = the row\'s queries (those with both, where it has both axes). cfx_<control> = effect of a '
                          'geometry control (x ticks). z_photo / z_wsi = population z = mean(s_pos - mu) / mean(sd) of y_source / of wsi:raw on the row\'s queries '
                          '(z_loss = 1 - z_photo / z_wsi); dzp / dzw @ <feature> = the paired differences of z_photo / z_wsi. Compare features by z (a common shift of a query\'s scores '
                          'changes neither its rank nor z); consumed and spread carry the query domain\'s common shift and are not comparable across features (see the note of the parts '
                          'table). sim_y is read only from sim_wanted (a source in the geometry of the photo\'s twin group); a feature without it has no sim_y.'))
def gap_plane_table(_: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The gap plane, one row a feature and stratum (hard, easy): x (`effect` of the twin group of `spec.y_source`'s geometry, its interval, the null band, `d0`), y (`consumed`,
    `z_loss`, `spread` of `spec.y_source` under `spec.recipe`), the simulation's y, the WSI back-and-forth's y and the geometry controls' x, and the paired differences to each of
    `spec.against` (`dx`, `dy`, `dz`; each where both rows have its axis, `gap_pair`). Read from the leaves of `spec.features` + `spec.echo` in `GAP_EVALSET`, not from the frame the report hands over (an experiment need not have
    twins of its own); both kinds of leaves of a feature must hold the same queries (`read_gap_files`). A feature missing a leaf is a row with `missing` x / y / xy."""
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
    pq, pt, absent = read_gap_files(es, feats, spec.recipe, tuple(dict.fromkeys(sources.values())))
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
            frames[(f, st)] = v
    ref: str
    for r in rows:
        for ref in spec.against:
            if r['row'] != ref:
                r.update(gap_pair(frames[(r['row'], r['col'])], frames[(ref, r['col'])], ref))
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


#: the query sources of a z-plane experiment on `GAP_EVALSET` (D1: every one a turn source): `realistic` needs the wrong turns of y (`photo:raw`) AND of x (`wsi:raw`)
GAP_SOURCES: Tuple[str, ...] = ('photo:raw', 'wsi:invH', 'sim-ad-chroma4:invH', 'photo:H', 'wsi:raw')


def z_plane_figures(filled: Tuple[str, ...]) -> Tuple[FigureSpec, ...]:
    """The two `z_plane` figures of such an experiment: `_H` (the main recipe, a ceiling) and `_raw`; the features of `filled` are drawn filled, the others hollow."""
    return (FigureSpec('z_plane', GAP_MAIN, tag='_H', marked=filled), FigureSpec('z_plane', GAP_RAW, tag='_raw', marked=filled))


def gap_tables(features: Tuple[str, ...], fm: str) -> Tuple[TableSpec, ...]:
    """The main (photo:H, `turn-known`) and the secondary (photo:raw, `realistic`) gap plane of `features` with the FM `fm` as the echo and the reference."""
    return (TableSpec('gap_plane', GAP_MAIN, features=features, echo=(fm,), against=(fm,)),
            TableSpec('gap_plane', GAP_RAW, features=features, echo=(fm,), against=(fm,), y_source='photo:raw', sim_y=('sim-ad-chroma4:invH',),
                      sim_more=('sim-ood-heavy:invH', 'sim-ood-soft:invH')))


def gap_row_of(long: pd.DataFrame, recipe: str, feature: str, st: str) -> Optional[pd.Series]:
    return lookup(long, f'gap_plane [{recipe}]', feature, st)


def gap_rule_lower(feature: str, fm: str) -> GapRule:
    """The gap plane's "why" (the feature makes the gap smaller against the positions' spacing), against the FM `fm`: consumed(feature) - consumed(fm) and z_loss(feature) - z_loss(fm) both have the upper end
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


@figure('z_plane')
def z_plane_figure(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = z of wsi:raw (no gap: how well the places are told apart), y = z of the photo (`y_source` of the gap_plane table under spec.recipe), hard and easy in two panels, one
    triangle a feature (colour `ink_of`; filled for a feature of `spec.marked`, else hollow) with the 95 % intervals over slides in both directions, the diagonal y = x. Read from the
    `gap_plane` table (long.tsv); a feature without finite z values is named in red, not drawn. The frame is square and taken from the data (both axes the same (lo, hi), `Z_FRAME_*`); the span is printed, and a figure with nothing drawn is an error."""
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
            mark(ax, x, y, PHOTO_MARKER, ink_of(feature), xerr=(x - float(r['z_wsi_lo']), float(r['z_wsi_hi']) - x), yerr=(y - float(r['z_photo_lo']), float(r['z_photo_hi']) - y),
                 capsize=2.0, size=PHOTO_PX * GAP_SCALE, filled=feature in spec.marked)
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
    head_shape: str = 'triangle = the photo; fill = the recipe'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, ls='', markersize=MARKER_PX * PX * GAP_SCALE, **marker_style(ink_of(f), f in spec.marked),
                       label=feature_label(f, labels) + (' (echo)' if float(tab[tab['row'] == f]['echo'].iloc[0]) else '') + ('' if f in drawn else ' -- not drawn: no data'))
                for f in features]
    handles += [Line2D([], [], ls='', label=head_shape),
                Line2D([], [], marker=PHOTO_MARKER, ls='', markersize=MARKER_PX * PX * GAP_SCALE, **marker_style(INK_SOFT, True), label=f'photo (triangle), {Z_FILLED_LABEL}'),
                Line2D([], [], marker=PHOTO_MARKER, ls='', markersize=MARKER_PX * PX * GAP_SCALE, **marker_style(INK_SOFT, False), label=f'photo (triangle), {Z_HOLLOW_LABEL}'),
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
                 'The bars are 95 % intervals over slides, both axes. A feature without both z values is named in red.')
    fig.suptitle(f'z plane: how well the places are told apart without the gap (x) and with the real photo (y)  [{spec.recipe}, {y_source}]', x=0.07, y=0.985, ha='left', fontsize=9, color=INK)
    fig.text(0.07, 0.0, textwrap.fill(note, 190), ha='left', va='top', fontsize=6.5, color=INK_SOFT)
    path: Path = out / f'z_plane{spec.tag}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path
