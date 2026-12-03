"""The figures of the domain-gap analyses (registered into `core.figures.FIGURES` with `@figure`): the shift curves, the arms grids, the gain by domain and
the whole pipeline's found by search head, and the helpers the analyses read their long tables with. They draw per-query frames and the card's tables; the means and intervals come from `core.card`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.artist import Artist     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.boot import Boot, Z95                                                         # noqa: E402
from ExpAndVisualization.core.card.stats import derived                                                          # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, population_arrays, population_side, select_rows     # noqa: E402
from ExpAndVisualization.core.figures import (CURVE_DODGE_PX, CURVE_MARKER_PX, CURVE_RING_PX, DPI, ERROR_ALPHA, ERROR_PX, GRID, HUES, INK, INK_SOFT,   # noqa: E402
                                              LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, MARKERS, PX, REFERENCE, FigureSpec, append_note, domain_label, family_of,
                                              feature_label, feature_of, figure, legends, mark, ramp, source_colour, source_label, source_of, style_axes, wrapped_suptitle)


E30_K: int = 30          # the K of the e_K figures
ARMS_DODGE: float = 0.12     # arms_by_source: x distance between the features at one source (the sources are 1 apart), so their error bars do not cover one another


def population_e30(f: pd.DataFrame, w: np.ndarray, boot: Boot, s_pos: np.ndarray | None = None) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """The population values of one row (the card's `population_side` at K = 30: every query's own mu subtracted, then averaged): the points and the resamples of z,
    spread x (1 - consumed), t (= t30) and e (= z - t30). `s_pos` replaces the per-query positive score s (the soft positives' ring mean); z, consumed and e all come from
    that same s, the negatives do not move with the positive, so sd and t30 stay the query's own at every shift."""
    arr: Dict[str, np.ndarray] = population_arrays(f, s_pos)
    ok: np.ndarray = w > 0
    v: str
    for v in ('d', 'a', 'h', 'l', f'tk{E30_K}'):
        ok = ok & np.isfinite(arr[v])
    return population_side(arr, w, boot, ok, E30_K)


def interval_of(resamples: np.ndarray) -> Tuple[float, float]:
    """The 2.5 and 97.5 percentiles of the finite resamples (NaN where there is none)."""
    fin: np.ndarray = resamples[np.isfinite(resamples)]
    if not len(fin):
        return float('nan'), float('nan')
    return float(np.percentile(fin, Z95[0])), float(np.percentile(fin, Z95[1]))


def curve_of(f: pd.DataFrame, radii: List[int], stat: str) -> List[float]:
    """The mean of the share-within-the-top-K statistic `stat` (hit30 / hit100) at radius 0 (the centre-aligned positive) and at each radius of the soft positives."""
    return [float(f[stat].mean())] + [float(f[f'{stat}_r{r}'].mean()) for r in radii]


def e30_curve(f: pd.DataFrame, w: np.ndarray, radii: List[int]) -> Tuple[List[float], List[float], List[float]]:
    """The population e30 (with its slide-bootstrap interval) at shift 0 and at each radius of the soft positives. At radius r the positive's s - mu is the mean over the
    directions of the ring (`z_r` x sd); sd and t30 are the query's own (the negatives do not move), so a ring differs from shift 0 only in the positive's score."""
    boot: Boot = Boot(f['slide'].to_numpy())
    mu: np.ndarray = f['mu'].to_numpy(dtype=np.float64)
    sd: np.ndarray = f['sd'].to_numpy(dtype=np.float64)
    ys: List[float] = []
    los: List[float] = []
    his: List[float] = []
    s_pos: np.ndarray | None
    for s_pos in [None] + [mu + f[f'z_r{r}'].to_numpy(dtype=np.float64) * sd for r in radii]:
        pts: Dict[str, float]
        bts: Dict[str, np.ndarray]
        pts, bts = population_e30(f, w, boot, s_pos)
        lo: float
        hi: float
        lo, hi = interval_of(bts['e'])
        ys.append(pts['e'])
        los.append(lo)
        his.append(hi)
    return ys, los, his


@figure('shift')
def shift_curve(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The population e30 (`stat` e30, with its interval) or the share of the soft positives within the top K (`stat` hit30 / hit100) against their radius, one line a row
    (shape = model, colour = query domain); with `by_source` one panel a source, all on one y range."""
    sub: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    gw: Dict[str, float] = dict(spec.group_weights)
    radii: List[int] = sorted(int(c[3:]) for c in sub.columns if c.startswith('z_r') and c[3:].isdigit())
    labels: Dict[str, str] = dict(spec.labels)
    rids: List[str] = select_rows(sub, TableSpec('rank', spec.recipe, spec.rows))
    panels: List[str] = list(dict.fromkeys(r.rpartition('|')[2] for r in rids)) if spec.by_source else ['']
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False, sharey=spec.by_source)
    rid: str
    k: int
    for k, rid in enumerate(rids):
        source: str = source_of(rid)
        ax: plt.Axes = axes[0][panels.index(source) if spec.by_source else 0]
        f: pd.DataFrame = sub[sub['row'] == rid]
        colour: str = source_colour(source)
        marker: str = MARKERS.of(feature_of(rid))
        dodge: float = (k - (len(rids) - 1) / 2.0) * CURVE_DODGE_PX       # rows side by side at each shift: their error bars do not cover one another
        xs: List[float] = [r + dodge for r in [0] + radii]
        ys: List[float]
        errs: List[Tuple[float, float] | None]
        if spec.stat == 'e30':
            w: np.ndarray = f['group'].map(gw).fillna(1.0).to_numpy(dtype=np.float64)
            los: List[float]
            his: List[float]
            ys, los, his = e30_curve(f, w, radii)
            errs = [(y - lo, hi - y) for y, lo, hi in zip(ys, los, his)]
        else:
            ys = curve_of(f, radii, spec.stat)
            errs = [None] * len(ys)
        ax.plot(xs, ys, color=colour, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
        i: int
        for i in range(len(xs)):
            mark(ax, xs[i], ys[i], marker, colour, None, errs[i], capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
    ylabel: str = 'e30' if spec.stat == 'e30' else f'R@{spec.stat[len("hit"):]}'
    p: int
    for p, name in enumerate(panels):
        axes[0][p].set_xlabel('shift (level px)')
        axes[0][p].set_ylabel(ylabel)
        if spec.stat == 'e30':
            axes[0][p].axhline(0.0, color=REFERENCE, lw=1.0, ls='--', zorder=1)        # e30 = 0: the top-30 boundary
        if name:
            axes[0][p].set_title(source_label(name), fontsize=9)
        style_axes(axes[0][p])
    wrapped_suptitle(fig, f'{ylabel} when the positive is replaced by one soft positive shifted by x px (the other soft positives are not candidates): model = shape, query domain = colour [{spec.recipe}]', 10)
    legends(axes[0][-1], list(dict.fromkeys(feature_of(r) for r in rids)), list(dict.fromkeys(source_of(r) for r in rids)), labels, 'e30 = 0 (the top-30 boundary)' if spec.stat == 'e30' else '')
    path: Path = out / f'shift{spec.tag}_{spec.stat}_{spec.recipe}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


MARK_INK: str = '#0b5394'        # the title of a marked cell of a grid


def long_rows(out: Path, table: str, recipe: str) -> pd.DataFrame:
    """The rows of one table of the report (`<table> [<recipe>]`), read from the `long.tsv` the report wrote; the figures that draw the card's tables read them through here."""
    long: pd.DataFrame = pd.read_csv(out / 'long.tsv', sep='\t')
    return long[long['stage3'] == f'{table} [{recipe}]']


def arm_k(spec: FigureSpec) -> int:
    """The K of the lattice read an arms figure draws: that of `stat` `hit<K>`, else 30."""
    return int(spec.stat[len('hit'):]) if spec.stat.startswith('hit') else 30


def arms_grid(rank: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The grid of `arms_by_source`: a row per tuple of `spec.cells`, a cell per feature spec in it, x = the sources of `spec.x_order`, y = R@K_lattice with its interval;
    a cell is one model, so every point is a circle and the colour is the source; one file a stratum (`arms_by_source_<recipe>_<stratum>.png`), the last path is returned."""
    k: int = arm_k(spec)
    labels: Dict[str, str] = dict(spec.labels)
    n_cols: int = max(len(r) for r in spec.cells)
    path: Path = out
    stratum: str
    for stratum in ('hard', 'easy'):
        fig: plt.Figure
        axes: np.ndarray
        fig, axes = plt.subplots(len(spec.cells), n_cols, figsize=(2.6 * n_cols + 2.5, 2.8 * len(spec.cells)), squeeze=False, sharey=True)
        ri: int
        row_cells: Tuple[str, ...]
        for ri, row_cells in enumerate(spec.cells):
            ci: int
            feature: str
            for ci, feature in enumerate(row_cells):
                ax: plt.Axes = axes[ri][ci]
                ys: List[float] = []
                lo: List[float] = []
                hi: List[float] = []
                source: str
                for source in spec.x_order:
                    hit: pd.DataFrame = rank[(rank['col'] == stratum) & (rank['row'] == f'{feature}|window score|{source}')]
                    ys.append(float(hit[f'R@{k}_lattice'].iloc[0]) if len(hit) else float('nan'))
                    lo.append(float(hit[f'R@{k}_lattice_lo'].iloc[0]) if len(hit) else float('nan'))
                    hi.append(float(hit[f'R@{k}_lattice_hi'].iloc[0]) if len(hit) else float('nan'))
                x: np.ndarray = np.arange(len(spec.x_order))
                y: np.ndarray = np.array(ys)
                ax.plot(x, y, color=INK_SOFT, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
                j: int
                for j, source in enumerate(spec.x_order):
                    mark(ax, float(x[j]), float(y[j]), 'o', source_colour(source), None, (y[j] - lo[j], hi[j] - y[j]), capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
                ax.set_xticks(x)
                ax.set_xticklabels([source_label(s) for s in spec.x_order] if ri == len(spec.cells) - 1 else [], rotation=40, ha='right', fontsize=6)
                ax.set_ylim(0.0, 1.02)
                ax.set_title(feature_label(feature, labels), fontsize=8, color=MARK_INK if feature in spec.marked else INK)
                if ci == 0:
                    ax.set_ylabel(f'R@{k}')
                style_axes(ax)
        wrapped_suptitle(fig, f'R@{k} (the positive at a uniform offset from the nearest candidate window) on each query domain, a cell a model; blue title = marked models [{spec.recipe}, {stratum}]',
                         9)
        handles: List[Line2D] = [Line2D([], [], marker='o', color=source_colour(s), ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=source_label(s)) for s in spec.x_order]
        fig.legend(handles=handles, title='query domain', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left')
        path = out / f'arms_by_source_{spec.recipe}_{stratum}.png'
        fig.savefig(path, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
    return path


@figure('arms_by_source')
def arms_by_source(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the source (`spec.x_order`, a fixed list, not sorted by value), y = R@30_lattice with its interval, a line a feature (the features side by side at each source), hard and easy in
    two panels on one y range; with `spec.cells` a grid of one cell a model, y = R@K_lattice (K from `stat`; `arms_grid`). The values and intervals are read from the `rank` table the report wrote (`long.tsv`); nothing is computed here."""
    rank: pd.DataFrame = long_rows(out, 'rank', spec.recipe)
    if spec.cells:
        return arms_grid(rank, spec, out)
    labels: Dict[str, str] = dict(spec.labels)
    rids: List[str] = select_rows(rank, TableSpec('rank', spec.recipe, spec.rows))
    features: List[str] = list(dict.fromkeys(r.partition('|')[0] for r in rids))
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), squeeze=False, sharey=True)
    p: int
    stratum: str
    for p, stratum in enumerate(('hard', 'easy')):
        n: int
        feature: str
        for n, feature in enumerate(features):
            ys: List[float] = []
            lo: List[float] = []
            hi: List[float] = []
            source: str
            for source in spec.x_order:
                hit: pd.DataFrame = rank[(rank['col'] == stratum) & rank['row'].str.startswith(feature + '|') & rank['row'].str.endswith('|' + source)]
                if len(hit) > 1:
                    raise ValueError(f'arms_by_source: {len(hit)} rank rows for {feature} at {source}; narrow FigureSpec.rows')
                ys.append(float(hit['R@30_lattice'].iloc[0]) if len(hit) else float('nan'))
                lo.append(float(hit['R@30_lattice_lo'].iloc[0]) if len(hit) else float('nan'))
                hi.append(float(hit['R@30_lattice_hi'].iloc[0]) if len(hit) else float('nan'))
            x: np.ndarray = np.arange(len(spec.x_order)) + (n - (len(features) - 1) / 2.0) * ARMS_DODGE
            y: np.ndarray = np.array(ys)
            axes[0][p].plot(x, y, color=INK_SOFT, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
            j: int
            for j, source in enumerate(spec.x_order):
                mark(axes[0][p], float(x[j]), float(y[j]), MARKERS.of(feature), source_colour(source), None, (y[j] - lo[j], hi[j] - y[j]), capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
        axes[0][p].set_xticks(np.arange(len(spec.x_order)))
        axes[0][p].set_xticklabels([source_label(s) for s in spec.x_order], rotation=30, ha='right', fontsize=8)
        axes[0][p].set_title(stratum, fontsize=9)
        axes[0][p].set_ylabel('R@30')
        style_axes(axes[0][p])
    wrapped_suptitle(fig, f'R@30 (the positive at a uniform offset from the nearest lattice window: the search grid) of each model (shape) on each query domain (colour) [{spec.recipe}]', 10)
    legends(axes[0][-1], features, list(spec.x_order), labels)
    path: Path = out / f'arms_by_source_{spec.recipe}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


#: gain_by_domain: the query domains left to right in groups (caption, sources); a thin separator lies between the groups; only the sources the report has rows of are drawn
GAIN_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ('WSI', ('wsi:invH',)),
    ('seen simulations', ('sim-bench:raw', 'sim-bench:invH', 'sim-bench-real:raw', 'sim-bench-real:invH')),      # each simulator's own FoV (raw) next to its photo-grid image (invH)
    ('unseen simulations', ('sim-ad-chroma4:raw', 'sim-ad-chroma4:invH', 'sim-ood-soft:raw', 'sim-ood-soft:invH', 'sim-ood-heavy:raw', 'sim-ood-heavy:invH')),
    ('real photo', ('photo:raw',)))
GAIN_SOURCES: Tuple[str, ...] = tuple(s for _, group in GAIN_GROUPS for s in group)
GAIN_YLIM: Tuple[float, float] = (-0.6, 0.4)        # the y range of gain_by_domain that B and F both pin, so their panels compare
GAIN_MEASURE: str = 'window score'
GAIN_K: int = 100


def gain_row(winvit: str, slidewin: str, source: str) -> str:
    """The `row` of the card's `paired` table for WinViT - slidewin of one feature on `source`."""
    return f'{winvit}|{GAIN_MEASURE}|{source} - {slidewin}|{GAIN_MEASURE}|{source}'


@figure('gain_by_domain')
def gain_by_domain(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the query domains of `GAIN_GROUPS` (those with rows), y = R@100_lattice(WinViT) - R@100_lattice(slidewin) of the same feature, paired per query: the card's `paired` table
    (mean and slide-bootstrap interval), read from `long.tsv` like `arms_by_source`; nothing is computed here. A panel a stratum (hard | easy), a row of panels a (WinViT, slidewin) pair of
    `spec.pairs`; one y range over the figure (`spec.ylim`, else the data's)."""
    paired: pd.DataFrame = long_rows(out, 'paired', spec.recipe)
    labels: Dict[str, str] = dict(spec.labels)
    strata_names: Tuple[str, ...] = ('hard', 'easy')
    column: str = f'd_hit{GAIN_K}_lattice'
    present: List[str] = [s for s in GAIN_SOURCES if any(paired['row'].str.contains(f'|{GAIN_MEASURE}|{s} - ', regex=False))]
    # one table of the figure: (pair, stratum, source) -> (mean, lo, hi)
    values: Dict[Tuple[int, str, str], Tuple[float, float, float]] = {}
    i: int
    winvit: str
    slidewin: str
    stratum: str
    source: str
    for i, (winvit, slidewin) in enumerate(spec.pairs):
        for stratum in strata_names:
            for source in present:
                hit: pd.DataFrame = paired[(paired['col'] == stratum) & (paired['row'] == gain_row(winvit, slidewin, source))]
                if len(hit):
                    values[(i, stratum, source)] = (float(hit[column].iloc[0]), float(hit[f'{column}_lo'].iloc[0]), float(hit[f'{column}_hi'].iloc[0]))
    finite: List[float] = [v for triple in values.values() for v in triple if np.isfinite(v)]
    if not finite:
        raise ValueError(f'gain_by_domain: no paired row of {spec.pairs} in the report [{spec.recipe}]')
    print(f'gain_by_domain [{spec.recipe}]: data range of the means and intervals {min(finite):.3f} .. {max(finite):.3f}, y range drawn {spec.ylim or "from the data"}', flush=True)
    ylim: Tuple[float, float] = (float(spec.ylim[0]), float(spec.ylim[1])) if spec.ylim else (min(finite + [0.0]) - 0.05, max(finite + [0.0]) + 0.05)
    xs: Dict[str, int] = {s: j for j, s in enumerate(present)}
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(spec.pairs), len(strata_names), figsize=(4.2 * len(strata_names), 2.8 * len(spec.pairs) + 1.2), squeeze=False, sharey=True)
    p: int
    for i, (winvit, slidewin) in enumerate(spec.pairs):
        for p, stratum in enumerate(strata_names):
            ax: plt.Axes = axes[i][p]
            ax.axhline(0.0, color=REFERENCE, lw=1.0, ls='--', zorder=1)
            caption: str
            group: Tuple[str, ...]
            first: bool = True
            for caption, group in GAIN_GROUPS:
                members: List[str] = [s for s in group if s in xs]
                if not members:
                    continue
                if not first:
                    ax.axvline(xs[members[0]] - 0.5, color=GRID, lw=0.8, zorder=1)        # the separator between two groups
                first = False
                ax.text((xs[members[0]] + xs[members[-1]]) / 2.0, 0.98, caption, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6, color=INK_SOFT)
                got: List[str] = [s for s in members if (i, stratum, s) in values]
                if len(got) > 1:          # a line joins the points of one group only, never across a separator
                    ax.plot([xs[s] for s in got], [values[(i, stratum, s)][0] for s in got], color=INK_SOFT, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
                for source in got:
                    m: float
                    lo: float
                    hi: float
                    m, lo, hi = values[(i, stratum, source)]
                    mark(ax, float(xs[source]), m, MARKERS.of(winvit), source_colour(source), None, (m - lo, hi - m), capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
            ax.set_xlim(-0.6, len(present) - 0.4)
            ax.set_ylim(ylim)
            ax.set_xticks(np.arange(len(present)))
            ax.set_xticklabels([source_label(s) for s in present] if i == len(spec.pairs) - 1 else [], rotation=40, ha='right', fontsize=6)
            ax.set_title(f'{feature_label(winvit, labels)}, {stratum}', fontsize=8)
            if p == 0:
                ax.set_ylabel(f'ΔR@{GAIN_K} (WinViT − slidewin)')
            style_axes(ax)
    wrapped_suptitle(fig, f'ΔR@{GAIN_K} = R@{GAIN_K}_lattice(WinViT) − R@{GAIN_K}_lattice(slidewin) of the same feature, paired per query, mean with the 95 % slide-bootstrap interval; per query domain [{spec.recipe}]',
                     9)
    path: Path = out / f'gain_by_domain_{spec.recipe}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


#: found_by_search: the search heads left to right (key -> tick label), the strata top to bottom
FOUND_SEARCHES: Dict[str, str] = {'slidewin': 'slidewin (untrained)', 'winvit': 'WinViT (trained)'}
FOUND_STRATA: Tuple[str, ...] = ('hard', 'easy')
FOUND_DODGE: float = 0.08           # x distance between the domains at one search head (the heads are 1 apart), so their error bars do not cover one another
FOUND_PANEL_IN: Tuple[float, float] = (3.6, 3.2)      # width and height of a panel's share of the figure, inches
FOUND_LEGEND_IN: float = 1.4        # the width the figure has for the legend, inches
FOUND_LEGEND_GAP: float = 0.03      # between the last column and the legend, in panel widths
#: the main line of the figure (the real photo; the other domains are simulations): black, thicker, a larger marker, above them
FOUND_MAIN_DOMAIN: str = 'photo'
FOUND_MAIN_COLOUR: str = '#000000'
FOUND_MAIN_LINE_PX: float = 3.5
FOUND_MAIN_MARKER_PX: float = 18.0
FOUND_MAIN_LIFT: float = 3.0        # added to the zorder of every artist of the main line: above all of a simulation's (`mark` draws at 2 and 3)


@dataclass(frozen=True)
class FoundStyle:
    """How found_by_search draws one domain (sizes in output px)."""
    colour: str
    line_px: float
    line_alpha: float
    marker_px: float
    lift: float          # added to the zorder of the domain's artists


def found_style(domain: str) -> FoundStyle:
    """The one place a domain's style comes from: the main line (`FOUND_MAIN_...`), else a simulation (the dark step of the domain's hue)."""
    if domain == FOUND_MAIN_DOMAIN:
        return FoundStyle(FOUND_MAIN_COLOUR, FOUND_MAIN_LINE_PX, 1.0, FOUND_MAIN_MARKER_PX, FOUND_MAIN_LIFT)
    return FoundStyle(ramp(HUES.of(family_of(domain)))[0], ERROR_PX, ERROR_ALPHA, CURVE_MARKER_PX, 0.0)


def found_labels(arms: Sequence[Tuple[str, str, str]]) -> Dict[Tuple[str, str], str]:
    """(feature, search) -> the label of its arm; `arms` is (label, feature, search) per arm. An unknown search or two arms of one (feature, search) is an error."""
    label_of: Dict[Tuple[str, str], str] = {}
    label: str
    feature: str
    search: str
    for label, feature, search in arms:
        if search not in FOUND_SEARCHES:
            raise ValueError(f'found_by_search: arm {label} has search {search!r}; the searches are {tuple(FOUND_SEARCHES)}')
        if (feature, search) in label_of:
            raise ValueError(f'found_by_search: arms {label_of[(feature, search)]} and {label} are both ({feature}, {search})')
        label_of[(feature, search)] = label
    return label_of


def found_missing(rank: pd.DataFrame, arms: Sequence[Tuple[str, str, str]], domains: Sequence[str]) -> List[str]:
    """One line a (feature, stratum) with (search, domain) points that have no row in `rank` (the found_by_search panels): '<feature>, <stratum>: <search>: <domain>, ...'.
    Empty when every point has its row."""
    label_of: Dict[Tuple[str, str], str] = found_labels(arms)
    out: List[str] = []
    stratum: str
    feature: str
    for stratum in FOUND_STRATA:
        for feature in dict.fromkeys(f for _, f, _ in arms):
            missing: List[str] = []
            domain: str
            search: str
            for domain in domains:
                for search in FOUND_SEARCHES:
                    label: str | None = label_of.get((feature, search))
                    if label is None or not ((rank['row'] == f'{label}|stage1|{domain}') & (rank['col'] == stratum)).any():
                        missing.append(f'{search}: {domain}')
            if missing:
                out.append(f'{feature}, {stratum}: {", ".join(missing)}')
    return out


def found_by_search(rank: pd.DataFrame, arms: Sequence[Tuple[str, str, str]], domains: Sequence[str], out: Path) -> Path:
    """The whole pipeline's found rate, stage-1 route, before and after training: a column a feature, a row a stratum, x = the search head (`FOUND_SEARCHES`), y = found
    with its interval, a line a domain, one y range. `arms` is (label, feature, search) per arm; `rank` is A's rank table (`row` = `label|route|domain`, `col` = stratum),
    read as it is, nothing is computed here. An (arm, domain) with no row is not drawn and is named in red under the figure (`found_missing`, `append_note`). The real photo is
    the main line (black, thicker, larger markers, on top), each simulation in its family's colour (`found_style`); the layout is constrained (the rows are only as far apart as
    the tick labels need), the legend sits right of the last column, level with the upper panels."""
    label_of: Dict[Tuple[str, str], str] = found_labels(arms)
    features: List[str] = list(dict.fromkeys(f for _, f, _ in arms))
    styles: Dict[str, FoundStyle] = {d: found_style(d) for d in domains}
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(FOUND_STRATA), len(features), figsize=(FOUND_PANEL_IN[0] * len(features) + FOUND_LEGEND_IN, FOUND_PANEL_IN[1] * len(FOUND_STRATA)),
                             squeeze=False, sharey=True, layout='constrained')
    i: int
    stratum: str
    for i, stratum in enumerate(FOUND_STRATA):
        j: int
        feature: str
        for j, feature in enumerate(features):
            ax: plt.Axes = axes[i][j]
            counts: List[int] = []
            k: int
            domain: str
            for k, domain in enumerate(domains):
                dodge: float = (k - (len(domains) - 1) / 2.0) * FOUND_DODGE
                xs: List[float] = []
                ys: List[float] = []
                lo: List[float] = []
                hi: List[float] = []
                x: int
                search: str
                for x, search in enumerate(FOUND_SEARCHES):
                    label: str | None = label_of.get((feature, search))
                    hit: pd.DataFrame = rank.iloc[0:0] if label is None else rank[(rank['row'] == f'{label}|stage1|{domain}') & (rank['col'] == stratum)]
                    if not len(hit):
                        continue
                    xs.append(x + dodge)
                    ys.append(float(hit['found'].iloc[0]))
                    lo.append(float(hit['found_lo'].iloc[0]))
                    hi.append(float(hit['found_hi'].iloc[0]))
                    counts.append(int(hit['n'].iloc[0]))
                style: FoundStyle = styles[domain]
                before: Set[Artist] = set(ax.get_children())
                ax.plot(xs, ys, color=style.colour, lw=style.line_px * PX, alpha=style.line_alpha, zorder=1)
                p: int
                for p in range(len(xs)):
                    mark(ax, xs[p], ys[p], 'o', style.colour, None, (ys[p] - lo[p], hi[p] - ys[p]), capsize=1.5, size=style.marker_px, ring=CURVE_RING_PX)
                artist: Artist
                for artist in ax.get_children():
                    if artist not in before:
                        artist.set_zorder(artist.get_zorder() + style.lift)
            # the photos of the panel's points: one number, or the range where the (arm, domain) rows do not have the same photos
            n_text: str = '0' if not counts else str(min(counts)) if min(counts) == max(counts) else f'{min(counts)}-{max(counts)}'
            ax.set_xlim(-0.5, len(FOUND_SEARCHES) - 0.5)
            ax.set_ylim(0.0, 1.02)
            ax.set_xticks(np.arange(len(FOUND_SEARCHES)))
            ax.set_xticklabels(list(FOUND_SEARCHES.values()), fontsize=8)
            ax.set_title(f'{feature}, {stratum} (n = {n_text} photos)', fontsize=8)
            if j == 0:
                ax.set_ylabel('found')
            style_axes(ax)
    wrapped_suptitle(fig, 'Whole pipeline, stage 1 route: found rate by query domain, slidewin vs WinViT; 95 % interval over slides', 10)
    handles: List[Line2D] = [Line2D([], [], marker='o', color=styles[d].colour, ls='', markersize=styles[d].marker_px * PX, markeredgecolor='white', label=domain_label(d))
                             for d in domains]
    axes[0][-1].legend(handles=handles, title='query domain', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=(1.0 + FOUND_LEGEND_GAP, 1.0),
                       loc='upper left', borderaxespad=0.0)
    path: Path = out / 'found_by_search.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    lacks: List[str] = found_missing(rank, arms, domains)
    append_note(path, ['MISSING (no rows, not drawn): ' + '; '.join(lacks)] if lacks else [])
    return path
