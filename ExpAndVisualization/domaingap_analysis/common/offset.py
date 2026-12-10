"""The offset curves (C5 on the signals, D2 on the CoAE features): the experiment builder `offset_experiment` and the offset figure (registered into
`core.figures.FIGURES`): per feature (a signal, an FM, a CoAE usage) the z and the R@K of the true place against the offset of its centre, in the same domain and across it.
The figure draws the `offset` frame of `core.card.offset`; it computes no statistic. One module for both, as `tolerance.py`."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

from ExpAndVisualization.core.card.cells import row_parts                                                                       # noqa: E402
from ExpAndVisualization.core.card.offset import OFFSET_K                                                                       # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec                                                                       # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                                       # noqa: E402
from ExpAndVisualization.core.features.sig import SEARCH_PX                                                                     # noqa: E402
from ExpAndVisualization.core import figure_check, page                                                        # noqa: E402
from ExpAndVisualization.core.figures import (CURVE_DODGE_PX, CURVE_MARKER_PX, ERROR_ALPHA, ERROR_PX, GRID, INK, INK_SOFT, LEGEND_COLUMNS,   # noqa: E402
                                              MARKER_PX, PX, REFERENCE, FigureSpec, feature_label, figure, mark, marker_style, source_colour, source_label)
from ExpAndVisualization.domaingap_analysis.common.outside import SEARCHED, SHIFT0                                              # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import EVALSET_KI67, KNOWN, R100_CEILING, R100_REAL, REAL, row_of                  # noqa: E402

OFFSET: str = 'offset'
OFFSET_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H', 'wsi:raw')
OFFSET_TURN_SOURCES: Tuple[str, ...] = ('photo:raw',)      # NOT turn_of(OFFSET_SOURCES): the sig files have no wrong turns of wsi:raw, uni2's do; asking for them would drop every sig (scan_cells)
OFFSET_SAME: Tuple[str, str] = (KNOWN, 'wsi:raw')          # the same domain: the scan tile itself (no wrong-turn scores in the sig files: turn-known for every signal)
OFFSET_LINES: Tuple[Tuple[str, str], ...] = (OFFSET_SAME, R100_CEILING, R100_REAL)
Z_TICKS: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)     # the labelled z ticks (those inside the drawn range)
Z_LINTHRESH: float = 3.0                # the z axis is linear within +-this, logarithmic beyond (wsi:raw at offset 0 is the tile against itself: z far above the photos')
BAND_ALPHA: float = 0.12
SPAN_ALPHA: float = 0.6                  # the searched span's shade (GRID colour)
BAR_ALPHA: float = 0.45                  # a lattice-weight bar
BAR_COLOUR: str = '#9e9ac8'              # the lattice-weight bars: a light violet, apart from the grey of the negatives' band so the two do not read as one
P_BAR_PX: float = 5.0                    # width of a lattice-weight bar, level px
P_BAR_ROOM: float = 4.0                  # the bars' axis runs to this x the largest p (bars stay in the lower quarter)
HEIGHT_RATIOS: Tuple[float, float] = (1.2, 1.0)      # the height of the z row to that of the share row
X_TICKS: Tuple[int, ...] = (0, 16, 32, 48, 64, 80, 96)
RANDOM_PX: float = 1.5                   # width of the z = 0 line (output px)
RANDOM_LABEL: str = 'random'             # written on the z = 0 line of the first z panel
#: (recipe, source) -> (marker, filled, legend text); any other line: ('o', False, the source's name)
LINE_STYLE: Dict[Tuple[str, str], Tuple[str, bool, str]] = {
    ('turn-known', 'wsi:raw'): ('s', False, 'WSI'),
    ('turn-known', 'photo:H'): ('o', False, 'aligned'),
    ('realistic', 'photo:raw'): ('o', True, 'raw')}


def line_style(recipe: str, source: str) -> Tuple[str, bool, str]:
    """(marker, filled, legend text) of a line (`LINE_STYLE`)."""
    return LINE_STYLE.get((recipe, source), ('o', False, source_label(source)))


def measure_title(measure: str) -> str:
    """'shift searched +-64 px' | 'shift 0' | 'cosine (no shift search)' (an FM measure); '' for a column with no line drawn."""
    if not measure:
        return ''
    if measure.endswith(SEARCHED):
        return f'{SEARCHED} +-{SEARCH_PX} px'
    return SHIFT0 if measure.endswith(SHIFT0) else 'cosine (no shift search)'


def point(ax: plt.Axes, x: float, y: float, err: Tuple[float, float], colour: str, marker: str, filled: bool) -> None:
    """One point of a curve over its interval (`err`: the lower and upper distances): a population point (`mark`), filled or hollow."""
    mark(ax, x, y, marker, colour, yerr=err, capsize=1.5, size=CURVE_MARKER_PX, filled=filled)


def curve(ax: plt.Axes, x: np.ndarray, g: pd.DataFrame, y: str, colour: str, marker: str, filled: bool) -> None:
    """The column `y` of the frame's rows `g` over `x`, with the intervals `<y>_lo` / `<y>_hi`: a thin line and a point an offset."""
    v: np.ndarray = g[y].to_numpy(np.float64)
    lo: np.ndarray = g[f'{y}_lo'].to_numpy(np.float64)
    hi: np.ndarray = g[f'{y}_hi'].to_numpy(np.float64)
    ax.plot(x, v, color=colour, lw=ERROR_PX * PX, alpha=ERROR_ALPHA, zorder=1)
    i: int
    for i in range(len(v)):
        # a percentile interval of one unit equals the mean up to rounding: errorbar rejects a distance of -1e-17
        point(ax, float(x[i]), float(v[i]), (float(np.maximum(v[i] - lo[i], 0.0)), float(np.maximum(hi[i] - v[i], 0.0))), colour, marker, filled)


def legend_handles(spec: FigureSpec) -> List[object]:
    """The legend of the figure: the lines of `spec.columns`, the negatives' band, the rank line and the lattice weight bars."""
    handles: List[object] = []
    recipe: str
    source: str
    for recipe, source in spec.columns:
        marker: str
        filled: bool
        text: str
        marker, filled, text = line_style(recipe, source)
        colour: str = source_colour(source)
        handles.append(Line2D([], [], marker=marker, ls='', markersize=MARKER_PX * PX, **marker_style(colour, filled), label=text))
    handles += [Patch(color=REFERENCE, alpha=BAND_ALPHA, lw=0, label='negatives'),
                Line2D([], [], color=INK_SOFT, ls='--', lw=1.0, label=f'rank-{OFFSET_K} line'),
                Patch(color=BAR_COLOUR, alpha=BAR_ALPHA, lw=0, label=r'weight $p$')]
    return handles


@figure(OFFSET)
def offset_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: one file, `offset<tag>.png`: a column per feature of `spec.rows` (order of appearance, the column title), a line per (recipe, source) of `spec.columns`
    (WSI = the scan tile itself, turn known; aligned = the photo aligned by H, turn known; raw = the photo as it is, scale and turn unknown). Top row: z = (s - mu_q) / sd_q of the
    true place against the query's own negatives (mean over queries, 95 % interval over slides), against the offset of its centre in px; the grey band is the bulk (5-95 %) of the
    negatives, the solid line at z = 0 is a random place (the mean of the query's own negatives), the dashed lines (in the line's colour) are the rank-100 line (the mean over queries
    of t100_q). Bottom row: the share of the true place still within rank 100 at that offset (per query: of the 4 directions of a ring), with the lattice weights p (bars, right axis:
    how often the true place lies this far off; the centre weighs p_0 ~ 0.3 %). With the searched-shift measure the shaded span is the search range (shift searched +-SEARCH_PX px:
    flat inside by construction); the measure of each column is printed in the log. Sum of p times R@100 over the offsets = R@100_lattice of the rank table (printed in the log with n,
    one line a (feature, line)). Draws the `offset` frame only (no statistic here). A (feature, line) without rows is named in the red note under the figure."""
    labels: Dict[str, str] = dict(spec.labels)
    features: List[str] = list(dict.fromkeys(row_parts(r)[0] for r in spec.rows))
    rid_of: Dict[Tuple[str, str], str] = {(row_parts(r)[0], row_parts(r)[2]): r for r in spec.rows}
    sub: pd.DataFrame = frame
    n_entries: int = len(spec.columns) + 3
    fig: plt.Figure
    axes: List[List[plt.Axes]]
    fig, axes = page.new_figure('full', page.plot_height(2, math.ceil(n_entries / LEGEND_COLUMNS)), nrows=2, ncols=len(features), sharex=True, sharey='row',
                                gridspec_kw={'height_ratios': list(HEIGHT_RATIOS)})
    missing: List[str] = []
    ci: int
    f: str
    for ci, f in enumerate(features):
        top: plt.Axes = axes[0][ci]
        bot: plt.Axes = axes[1][ci]
        measure_of_col: str = ''
        p_drawn: bool = False
        li: int
        recipe: str
        source: str
        for li, (recipe, source) in enumerate(spec.columns):
            rid: Optional[str] = rid_of.get((f, source))
            g: pd.DataFrame = sub[(sub['row'] == rid) & (sub['recipe'] == recipe)].sort_values('offset') if rid else sub.iloc[0:0]
            if not len(g):
                missing.append(f'{feature_label(f, labels)} {source} [{recipe}]')
                continue
            measure_of_col = str(g['measure'].iloc[0])
            marker: str
            filled: bool
            marker, filled, _ = line_style(recipe, source)
            colour: str = source_colour(source)
            x: np.ndarray = g['offset'].to_numpy(np.float64) + (li - (len(spec.columns) - 1) / 2.0) * CURVE_DODGE_PX
            top.axhspan(float(g['band_lo'].iloc[0]), float(g['band_hi'].iloc[0]), color=REFERENCE, alpha=BAND_ALPHA, lw=0, zorder=0)
            top.axhline(float(g['t'].iloc[0]), color=colour, ls='--', lw=1.0, zorder=1)
            curve(top, x, g, 'z', colour, marker, filled)
            curve(bot, x, g, 'share', colour, marker, filled)
            page.log_values(f'offset{spec.tag}', {'feature': feature_label(f, labels), 'line': f'{source} [{recipe}]', f'lattice_sum_R@{OFFSET_K}': f'{float(g["lattice_sum"].iloc[0]):.3f}',
                                                  'n': int(g['n_queries'].iloc[0])})
            if not p_drawn:                    # the lattice weights of the feature (one set: lattice_by_feature checked they agree)
                ax2: plt.Axes = bot.twinx()
                ax2.bar(g['offset'], g['p'], width=P_BAR_PX, color=BAR_COLOUR, alpha=BAR_ALPHA, zorder=0)
                ax2.set_ylim(0.0, P_BAR_ROOM * float(g['p'].max()))
                ax2.set_yticks([])
                ax2.spines['top'].set_visible(False)
                if ci == len(features) - 1:
                    ax2.set_ylabel(r'weight $p$')
                p_drawn = True
        if measure_of_col.endswith(SEARCHED):
            ax: plt.Axes
            for ax in (top, bot):
                ax.axvspan(-P_BAR_PX, SEARCH_PX, color=GRID, alpha=SPAN_ALPHA, lw=0, zorder=0)
        top.axhline(0.0, color=INK, ls='-', lw=RANDOM_PX * PX, zorder=1)
        if ci == 0:
            top.text(0.98, 0.0, RANDOM_LABEL, transform=top.get_yaxis_transform(), ha='right', va='bottom', fontsize=page.SMALL_PT, color=INK)      # x in axes, y in z
        page.log_values(f'offset{spec.tag}', {'feature': feature_label(f, labels), 'measure': measure_title(measure_of_col)})
        top.set_yscale('symlog', linthresh=Z_LINTHRESH)
        bot.set_ylim(0.0, 1.02)
        bot.set_xticks(X_TICKS)
        bot.set_xlabel('offset (px)')
        bot.tick_params(axis='x', labelsize=page.SMALL_PT)
    top_ax: plt.Axes
    for top_ax in axes[0]:              # labelled z ticks within the drawn range (symlog's own leave the upper decade unlabelled when it is short)
        lo: float
        hi: float
        lo, hi = top_ax.get_ylim()
        top_ax.set_yticks([t for t in Z_TICKS if lo <= t <= hi])
        top_ax.set_yticklabels([f'{t:g}' for t in Z_TICKS if lo <= t <= hi])
        top_ax.set_ylim(lo, hi)
    page.grid_headers(axes, [feature_label(f, labels) for f in features], [])
    axes[0][0].set_ylabel(r'$z$')
    axes[1][0].set_ylabel(f'R@{OFFSET_K} (%)')
    page.percent_axis(axes[1][0])
    page.legend_below(fig, legend_handles(spec), ncol=min(LEGEND_COLUMNS, n_entries))
    notes: List[str] = list(spec.notes) + (['NOT DRAWN (no rows): ' + ', '.join(missing)] if missing else [])
    path: Path = figure_check.save_checked(fig, out / f'offset{spec.tag}', note=notes)
    plt.close(fig)
    return path


def offset_experiment(name: str, question: str, features: Tuple[str, ...], kinds: Tuple[Tuple[str, str], ...], claim: str, evalset: str = EVALSET_KI67) -> Experiment:
    """Report only (C5, D2): the rank tables of every drawn row of `features` and one offset figure per (file tag, measure kind) of `kinds`, on the lines of OFFSET_LINES."""
    def rows(source: str) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(row_of(f, source, k) for f in features for _, k in kinds))
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL, rows=rows('photo:raw')),
                                     TableSpec('rank', KNOWN, rows=rows('photo:H') + rows('wsi:raw')))
    figures: Tuple[FigureSpec, ...] = tuple(FigureSpec(OFFSET, REAL, rows=tuple(row_of(f, s, k) for f in features for _, s in OFFSET_LINES), frame=OFFSET,
                                                       columns=OFFSET_LINES, tag=tag) for tag, k in kinds)
    return Experiment(name, question, evalset, OFFSET_SOURCES, OFFSET_TURN_SOURCES, features, (REAL, KNOWN), tables, figures, claim=claim)
