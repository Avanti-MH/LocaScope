"""The figures of the domain-gap analyses (registered into `core.figures.FIGURES` with `@figure`): the shift curves, the arms grids and the gain by domain (with the tables it
reads), and the helpers the analyses read their long tables with. They draw per-query frames and the card's tables; the means and intervals come from `core.card`."""
from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.boot import Boot, Z95                                                         # noqa: E402
from ExpAndVisualization.core.card.cells import row_id                                             # noqa: E402
from ExpAndVisualization.core.card.stats import derived                                                          # noqa: E402
from ExpAndVisualization.core.card.tables import ALL, TableSpec, population_arrays, population_side, select_rows, table_name     # noqa: E402
from ExpAndVisualization.core import figure_check, page                                                        # noqa: E402
from ExpAndVisualization.core.figures import (CURVE_DODGE_PX, CURVE_MARKER_PX, ERROR_ALPHA, ERROR_PX, GRID, INK, INK_SOFT,   # noqa: E402
                                              LEGEND_COLUMNS, MARKER_PX, MARKERS, PX, marker_style, REFERENCE, FigureSpec, feature_label, feature_of, figure, legends, mark,
                                              source_colour, source_label, source_of)


E30_K: int = 30          # the K of the e_K figures
ARMS_DODGE: float = 0.12     # arms_by_source: x distance between the features at one source (the sources are 1 apart), so their error bars do not cover one another
ARMS_TICK_ROOM_IN: float = 0.4     # arms_by_source: the room the rotated source names take under the axes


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


def curve_marks(width: str) -> Tuple[float, float, float]:
    """(marker diameter in px, error bar line width in px, cap length in pt) of the points of a curve on a figure of the width class `width`: the points of a half-width plot are smaller."""
    return (page.HALF_MARKER_PX, page.HALF_ERROR_PX, page.HALF_CAP_PT) if width == 'half' else (CURVE_MARKER_PX, ERROR_PX, 1.5)


@figure('shift')
def shift_curve(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: the population e30 (`stat` e30, with its interval) or the share of the soft positives within the top K (`stat` hit30 / hit100) against the radius of
    their shift in level px, when the positive is replaced by one soft positive shifted by that many px (the other soft positives are not candidates); one line a row (shape =
    model, colour = query domain), the neutral dashed line at e30 = 0 is the top-30 boundary. With `by_source` one panel a source (full width, all on one y range, the column
    title is the source), else one half-width panel."""
    sub: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    radii: List[int] = sorted(int(c[3:]) for c in sub.columns if c.startswith('z_r') and c[3:].isdigit())
    labels: Dict[str, str] = dict(spec.labels)
    rids: List[str] = select_rows(sub, TableSpec('rank', spec.recipe, spec.rows))
    panels: List[str] = list(dict.fromkeys(r.rpartition('|')[2] for r in rids)) if spec.by_source else ['']
    width: str = 'full' if spec.by_source else 'half'
    size_px: float
    error_px: float
    cap_pt: float
    size_px, error_px, cap_pt = curve_marks(width)
    fig: plt.Figure
    axes: List[List[plt.Axes]]
    fig, axes = page.new_figure(width, page.plot_height(1, 2), nrows=1, ncols=len(panels), sharey=spec.by_source)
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
            w: np.ndarray = f['qweight'].to_numpy(dtype=np.float64)
            los: List[float]
            his: List[float]
            ys, los, his = e30_curve(f, w, radii)
            errs = [(y - lo, hi - y) for y, lo, hi in zip(ys, los, his)]
        else:
            ys = curve_of(f, radii, spec.stat)
            errs = [None] * len(ys)
        ax.plot(xs, ys, color=colour, lw=error_px * PX, alpha=ERROR_ALPHA, zorder=1)
        i: int
        for i in range(len(xs)):
            mark(ax, xs[i], ys[i], marker, colour, None, errs[i], capsize=cap_pt, size=size_px, error_px=error_px)
    ylabel: str = r'$e_{30}$' if spec.stat == 'e30' else f'R@{spec.stat[len("hit"):]} (%)'
    p: int
    for p in range(len(panels)):
        axes[0][p].set_xlabel('shift (px)')
        if spec.stat != 'e30':
            page.percent_axis(axes[0][p])
        if p == 0:
            axes[0][p].set_ylabel(ylabel)
        if spec.stat == 'e30':
            axes[0][p].axhline(0.0, color=REFERENCE, lw=1.0, ls='--', zorder=1)        # e30 = 0: the top-30 boundary
    if spec.by_source:
        page.grid_headers(axes, [source_label(name) for name in panels], [])
    legends(fig, list(dict.fromkeys(feature_of(r) for r in rids)), list(dict.fromkeys(source_of(r) for r in rids)), labels, r'$e_{30} = 0$' if spec.stat == 'e30' else '')
    path: Path = figure_check.save_checked(fig, out / f'shift{spec.tag}_{spec.stat}_{spec.recipe}', note=spec.notes)
    plt.close(fig)
    return path


MARK_INK: str = '#0b5394'        # the title of a marked cell of a grid


def long_rows(out: Path, table: str, recipe: str) -> pd.DataFrame:
    """The rows of one table of the report (`tables.table_name(table, recipe)`), read from the `long.tsv` the report wrote; the figures that draw the card's tables read them through here."""
    long: pd.DataFrame = pd.read_csv(out / 'long.tsv', sep='\t')
    return long[long['stage3'] == table_name(table, recipe)]


def arm_k(spec: FigureSpec) -> int:
    """The K of the lattice read an arms figure draws: that of `stat` `hit<K>`, else 30."""
    return int(spec.stat[len('hit'):]) if spec.stat.startswith('hit') else 30


def arms_grid(rank: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: the grid of `arms_by_source`: a row per tuple of `spec.cells`, a cell per feature spec in it (the cell's title; in the title colour MARK_INK for a model of
    `spec.marked`), x = the sources of `spec.x_order`, y = R@K_lattice (the positive at a uniform offset from the nearest candidate window) with its interval; a cell is one
    model, so every point is a circle and the colour is the source; one file (`arms_by_source<tag>_<recipe>.png`). A row shorter than the widest leaves its last cells blank;
    the source names of the x axis are under the lowest cell of each column."""
    k: int = arm_k(spec)
    labels: Dict[str, str] = dict(spec.labels)
    n_cols: int = max(len(r) for r in spec.cells)
    # the lowest row that has a cell in each column: its cell carries the x tick labels
    bottom: List[int] = [max(ri for ri, r in enumerate(spec.cells) if len(r) > ci) for ci in range(n_cols)]
    fig: plt.Figure
    axes: List[List[plt.Axes]]
    fig, axes = page.new_figure('full', page.plot_height(len(spec.cells), 1), nrows=len(spec.cells), ncols=n_cols, sharey=True)
    ri: int
    row_cells: Tuple[str, ...]
    for ri, row_cells in enumerate(spec.cells):
        ci: int
        feature: str
        for ci in range(len(row_cells), n_cols):
            axes[ri][ci].set_visible(False)            # a row shorter than the widest: its last cells stay blank (figure_check skips invisible axes)
        for ci, feature in enumerate(row_cells):
            ax: plt.Axes = axes[ri][ci]
            ys: List[float] = []
            lo: List[float] = []
            hi: List[float] = []
            source: str
            for source in spec.x_order:
                hit: pd.DataFrame = rank[(rank['col'] == ALL) & (rank['row'] == f'{feature}|window score|{source}')]
                ys.append(float(hit[f'R@{k}_lattice'].iloc[0]) if len(hit) else float('nan'))
                lo.append(float(hit[f'R@{k}_lattice_lo'].iloc[0]) if len(hit) else float('nan'))
                hi.append(float(hit[f'R@{k}_lattice_hi'].iloc[0]) if len(hit) else float('nan'))
            x: np.ndarray = np.arange(len(spec.x_order))
            y: np.ndarray = np.array(ys)
            ax.plot(x, y, color=INK_SOFT, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
            j: int
            for j, source in enumerate(spec.x_order):
                mark(ax, float(x[j]), float(y[j]), 'o', source_colour(source), None, (y[j] - lo[j], hi[j] - y[j]), capsize=1.5, size=CURVE_MARKER_PX)
            ax.set_xticks(x)
            ax.set_xticklabels([source_label(s) for s in spec.x_order] if ri == bottom[ci] else [], rotation=40, ha='right', rotation_mode='anchor', fontsize=page.SMALL_PT)
            ax.set_ylim(0.0, 1.02)
            ax.set_title(feature_label(feature, labels), loc='center', color=MARK_INK if feature in spec.marked else INK)
            page.percent_axis(ax)
            if ci == 0:
                ax.set_ylabel(f'R@{k} (%)')
    handles: List[Line2D] = [Line2D([], [], marker='o', ls='', markersize=MARKER_PX * PX, **marker_style(source_colour(s), True), label=source_label(s)) for s in spec.x_order]
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    path: Path = figure_check.save_checked(fig, out / f'arms_by_source{spec.tag}_{spec.recipe}', note=spec.notes)
    plt.close(fig)
    return path


@figure('arms_by_source')
def arms_by_source(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: x = the source (`spec.x_order`, a fixed list, not sorted by value), y = R@30_lattice (the positive at a uniform offset from the nearest lattice window: the
    search grid) with its interval, a line a feature (the features side by side at each source; shape = model, colour = query domain); with `spec.cells` a grid of one cell a model,
    y = R@K_lattice (K from `stat`; `arms_grid`). The values and intervals are read from the `rank` table the report wrote (`long.tsv`); nothing is computed here."""
    rank: pd.DataFrame = long_rows(out, 'rank', spec.recipe)
    if spec.cells:
        return arms_grid(rank, spec, out)
    labels: Dict[str, str] = dict(spec.labels)
    rids: List[str] = select_rows(rank, TableSpec('rank', spec.recipe, spec.rows))
    features: List[str] = list(dict.fromkeys(r.partition('|')[0] for r in rids))
    size_px: float
    error_px: float
    cap_pt: float
    size_px, error_px, cap_pt = curve_marks('half')
    fig: plt.Figure
    axes: List[List[plt.Axes]]
    fig, axes = page.new_figure('half', page.plot_height(1, 2) + ARMS_TICK_ROOM_IN)
    ax: plt.Axes = axes[0][0]
    n: int
    feature: str
    for n, feature in enumerate(features):
        ys: List[float] = []
        lo: List[float] = []
        hi: List[float] = []
        source: str
        for source in spec.x_order:
            hit: pd.DataFrame = rank[(rank['col'] == ALL) & rank['row'].str.startswith(feature + '|') & rank['row'].str.endswith('|' + source)]
            if len(hit) > 1:
                raise ValueError(f'arms_by_source: {len(hit)} rank rows for {feature} at {source}; narrow FigureSpec.rows')
            ys.append(float(hit['R@30_lattice'].iloc[0]) if len(hit) else float('nan'))
            lo.append(float(hit['R@30_lattice_lo'].iloc[0]) if len(hit) else float('nan'))
            hi.append(float(hit['R@30_lattice_hi'].iloc[0]) if len(hit) else float('nan'))
        x: np.ndarray = np.arange(len(spec.x_order)) + (n - (len(features) - 1) / 2.0) * ARMS_DODGE
        y: np.ndarray = np.array(ys)
        ax.plot(x, y, color=INK_SOFT, lw=error_px * PX, alpha=ERROR_ALPHA, zorder=1)
        j: int
        for j, source in enumerate(spec.x_order):
            mark(ax, float(x[j]), float(y[j]), MARKERS.of(feature), source_colour(source), None, (y[j] - lo[j], hi[j] - y[j]), capsize=cap_pt, size=size_px, error_px=error_px)
    ax.set_xticks(np.arange(len(spec.x_order)))
    ax.set_xticklabels([source_label(s) for s in spec.x_order], rotation=40, ha='right', rotation_mode='anchor', fontsize=page.SMALL_PT)
    ax.set_ylabel('R@30 (%)')
    page.percent_axis(ax)
    legends(fig, features, list(spec.x_order), labels)
    path: Path = figure_check.save_checked(fig, out / f'arms_by_source{spec.tag}_{spec.recipe}', note=spec.notes)
    plt.close(fig)
    return path


#: gain_by_domain: the query domains left to right in groups (caption, sources); a thin separator lies between the groups; only the sources the report has rows of are drawn
GAIN_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ('WSI', ('wsi:invH',)),
    ('seen simulations', ('sim-bench:raw', 'sim-bench:invH', 'sim-bench-real:raw', 'sim-bench-real:invH')),      # each simulator's own FoV (raw) next to its photo-grid image (invH)
    ('unseen simulations', ('sim-ad-chroma4:raw', 'sim-ad-chroma4:invH', 'sim-ood-soft:raw', 'sim-ood-soft:invH', 'sim-ood-heavy:raw', 'sim-ood-heavy:invH')),
    ('real photo', ('photo:raw',)))
GAIN_SOURCES: Tuple[str, ...] = tuple(s for _, group in GAIN_GROUPS for s in group)
GAIN_YLIM: Tuple[float, float] = (-0.6, 0.6)        # the y range of gain_by_domain that A, B and D share, so their panels compare (wide enough for B's gains)
GAIN_MEASURE: str = 'window score'
GAIN_K: int = 100


def gain_row(winvit: str, slidewin: str, source: str) -> str:
    """The `row` of the card's `paired` table for WinViT - slidewin of one feature on `source`."""
    return f'{winvit}|{GAIN_MEASURE}|{source} - {slidewin}|{GAIN_MEASURE}|{source}'


def gain_tables(recipe: str, pairs: Tuple[Tuple[str, str], ...], sources: Sequence[str]) -> Tuple[TableSpec, ...]:
    """The `paired` tables `gain_by_domain` reads for an experiment of several features: WinViT - slidewin of every (WinViT, slidewin) pair of `pairs` on every source of
    `GAIN_SOURCES` that `sources` has."""
    return tuple(TableSpec('paired', recipe, pair=(row_id(winvit, GAIN_MEASURE, s), row_id(slidewin, GAIN_MEASURE, s)))
                 for winvit, slidewin in pairs for s in GAIN_SOURCES if s in sources)


@figure('gain_by_domain')
def gain_by_domain(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: x = the query domains of `GAIN_GROUPS` (those with rows), y = the gain R@100 = R@100_lattice(WinViT) - R@100_lattice(slidewin) of the same feature, paired per
    query; the mark is the mean and the bar the 95 % slide-bootstrap interval. The card's `paired` table, read from `long.tsv` like `arms_by_source`; nothing is computed here.
    A row of panels a (WinViT, slidewin) pair of `spec.pairs` (titled by the feature when there are several); one y range over the figure (`spec.ylim`, else the data's)."""
    paired: pd.DataFrame = long_rows(out, 'paired', spec.recipe)
    labels: Dict[str, str] = dict(spec.labels)
    column: str = f'd_hit{GAIN_K}_lattice'
    present: List[str] = [s for s in GAIN_SOURCES if any(paired['row'].str.contains(f'|{GAIN_MEASURE}|{s} - ', regex=False))]
    # one table of the figure: (pair, source) -> (mean, lo, hi)
    values: Dict[Tuple[int, str], Tuple[float, float, float]] = {}
    i: int
    winvit: str
    slidewin: str
    source: str
    for i, (winvit, slidewin) in enumerate(spec.pairs):
        for source in present:
            hit: pd.DataFrame = paired[(paired['col'] == ALL) & (paired['row'] == gain_row(winvit, slidewin, source))]
            if len(hit):
                values[(i, source)] = (float(hit[column].iloc[0]), float(hit[f'{column}_lo'].iloc[0]), float(hit[f'{column}_hi'].iloc[0]))
    finite: List[float] = [v for triple in values.values() for v in triple if np.isfinite(v)]
    if not finite:
        raise ValueError(f'gain_by_domain: no paired row of {spec.pairs} in the report [{spec.recipe}]')
    print(f'gain_by_domain [{spec.recipe}]: data range of the means and intervals {min(finite):.3f} .. {max(finite):.3f}, y range drawn {spec.ylim or "from the data"}', flush=True)
    ylim: Tuple[float, float] = (float(spec.ylim[0]), float(spec.ylim[1])) if spec.ylim else (min(finite + [0.0]) - 0.05, max(finite + [0.0]) + 0.05)
    xs: Dict[str, int] = {s: j for j, s in enumerate(present)}
    fig: plt.Figure
    axes: List[List[plt.Axes]]
    fig, axes = page.new_figure('full', page.plot_height(len(spec.pairs)), nrows=len(spec.pairs), ncols=1, sharey=True)
    for i, (winvit, slidewin) in enumerate(spec.pairs):
        ax: plt.Axes = axes[i][0]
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
            ax.text((xs[members[0]] + xs[members[-1]]) / 2.0, 0.98, caption, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=page.SMALL_PT, color=INK_SOFT)
            got: List[str] = [s for s in members if (i, s) in values]
            if len(got) > 1:          # a line joins the points of one group only, never across a separator
                ax.plot([xs[s] for s in got], [values[(i, s)][0] for s in got], color=INK_SOFT, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
            for source in got:
                m: float
                lo: float
                hi: float
                m, lo, hi = values[(i, source)]
                mark(ax, float(xs[source]), m, MARKERS.of(winvit), source_colour(source), None, (m - lo, hi - m), capsize=1.5, size=CURVE_MARKER_PX)
        ax.set_xlim(-0.6, len(present) - 0.4)
        ax.set_ylim(ylim)
        ax.set_xticks(np.arange(len(present)))
        ax.set_xticklabels([source_label(s) for s in present] if i == len(spec.pairs) - 1 else [], rotation=40, ha='right', rotation_mode='anchor', fontsize=page.SMALL_PT)
        ax.set_ylabel(rf'$\Delta$R@{GAIN_K} (pp)')
        page.percent_axis(ax)
    if len(spec.pairs) > 1:
        page.panel_titles([axes[i][0] for i in range(len(spec.pairs))], [feature_label(winvit, labels) for winvit, _ in spec.pairs])
    path: Path = figure_check.save_checked(fig, out / f'gain_by_domain_{spec.recipe}', note=spec.notes)
    plt.close(fig)
    return path


TRUE_PLACE_REF_LW: float = 2.2          # the reference row's line (the real photo) is drawn thicker
TRUE_PLACE_LW: float = 1.2


@figure('true_place')
def true_place(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: the weighted ECDF of s_pos (the score at the true place: FM cosine, tile mean) of each row of `spec.rows` (in that order) under `spec.recipe`, one colour a
    source (`source_colour`), the reference row of the card's `true_place` table (the real photo) thicker, a dashed line at the reference's p50. Each row's p50, p10, p90 and, for
    the others, the overlap with the reference and its interval are read from long.tsv (`long_rows`) and printed in the log (`figure true_place...`): nothing is computed here
    but the drawn ECDF."""
    tab: pd.DataFrame = long_rows(out, 'true_place', spec.recipe)
    tab = tab[tab['col'] == ALL]
    if tab.empty:
        raise ValueError(f'true_place: no true_place table [{spec.recipe}] in {out / "long.tsv"}')
    ref: str = str(tab['reference'].iloc[0])
    sub: pd.DataFrame = pq[pq['recipe'] == spec.recipe]
    present: List[str] = list(dict.fromkeys(sub['row']))
    ids: List[str] = list(dict.fromkeys(r for p in spec.rows for r in present if fnmatch.fnmatchcase(r, p)))
    fig: plt.Figure
    grid: List[List[plt.Axes]]
    fig, grid = page.new_figure('half', page.plot_height(1, 2))
    ax: plt.Axes = grid[0][0]
    handles: List[Line2D] = []
    rid: str
    for rid in ids:
        f: pd.DataFrame = sub[sub['row'] == rid]
        x: np.ndarray = f['s_pos'].to_numpy(dtype=np.float64)
        w: np.ndarray = f['qweight'].to_numpy(dtype=np.float64)
        ok: np.ndarray = np.isfinite(x) & (w > 0)
        order: np.ndarray = np.argsort(x[ok])
        xs: np.ndarray = x[ok][order]
        cw: np.ndarray = np.cumsum(w[ok][order]) / w[ok].sum()
        t: pd.Series = tab[tab['row'] == rid].iloc[0]
        src: str = source_of(rid)
        width_pt: float = TRUE_PLACE_REF_LW if rid == ref else TRUE_PLACE_LW
        ax.step(xs, cw, where='post', color=source_colour(src), lw=width_pt)
        handles.append(Line2D([], [], color=source_colour(src), lw=width_pt, label=source_label(src)))
        values: Dict[str, object] = {'row': rid, 'p50': f'{t["p50"]:.3f}', 'p10': f'{t["p10"]:.3f}', 'p90': f'{t["p90"]:.3f}'}
        if rid != ref:
            values.update({'overlap': f'{t["overlap"]:.2f}', 'overlap_lo': f'{t["overlap_lo"]:.2f}', 'overlap_hi': f'{t["overlap_hi"]:.2f}'})
        page.log_values(f'true_place{spec.tag}_{spec.recipe}', values)
    ax.axvline(float(tab.loc[tab['row'] == ref, 'p50'].iloc[0]), color=REFERENCE, ls='--', lw=0.8)
    handles.append(Line2D([], [], color=REFERENCE, ls='--', lw=0.8, label='reference median'))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel('score at true place')
    ax.set_ylabel('share of queries (%)')
    page.percent_axis(ax)
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    path: Path = figure_check.save_checked(fig, out / f'true_place{spec.tag}_{spec.recipe}', note=spec.notes)
    plt.close(fig)
    return path
