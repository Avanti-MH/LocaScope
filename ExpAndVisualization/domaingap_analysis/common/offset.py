"""The offset curves (C5 on the signals, D3 on the CoAE features): the experiment builder `offset_experiment` and the offset figure (registered into
`core.figures.FIGURES`): per feature (a signal, an FM, a CoAE usage) the z and the R@K of the true place against the offset of its centre, in the same domain and across it.
The figure draws the `offset` frame of `core.card.offset`; it computes no statistic. One module for both, as `tolerance.py`."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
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
from ExpAndVisualization.core.figures import (CURVE_DODGE_PX, CURVE_MARKER_PX, CURVE_RING_PX, ERROR_ALPHA, ERROR_PX, GRID, INK, INK_SOFT, LEGEND_FONT,   # noqa: E402
                                              LEGEND_OUTSIDE, MARKER_PX, PX, REFERENCE, FigureSpec, feature_label, figure, mark, source_colour, style_axes, wrapped_suptitle)
from ExpAndVisualization.core.screening import GROUPS                                                                           # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import SEARCHED, SHIFT0, red_lines                                   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import KNOWN, R100_CEILING, R100_REAL, REAL, row_of                  # noqa: E402

OFFSET: str = 'offset'
OFFSET_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H', 'wsi:raw')
OFFSET_TURN_SOURCES: Tuple[str, ...] = ('photo:raw',)      # NOT turn_of(OFFSET_SOURCES): the sig files have no wrong turns of wsi:raw, uni2's do; asking for them would drop every sig (scan_cells)
OFFSET_SAME: Tuple[str, str] = (KNOWN, 'wsi:raw')          # the same domain: the scan tile itself (no wrong-turn scores in the sig files: turn-known for every signal)
OFFSET_LINES: Tuple[Tuple[str, str], ...] = (OFFSET_SAME, R100_CEILING, R100_REAL)
Z_TICKS: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)     # the labelled z ticks (those inside the drawn range)
SUM_TEXT_Y: float = -0.30                # the Σp·R@K lines below a share panel (axes fraction, under the x label), one a line of the figure
SUM_TEXT_STEP: float = 0.10
Z_LINTHRESH: float = 3.0                # the z axis is linear within +-this, logarithmic beyond (wsi:raw at offset 0 is the tile against itself: z far above the photos')
BAND_ALPHA: float = 0.12
SPAN_ALPHA: float = 0.6                  # the searched span's shade (GRID colour)
BAR_ALPHA: float = 0.45                  # a lattice-weight bar
BAR_COLOUR: str = '#9e9ac8'              # the lattice-weight bars: a light violet, apart from the grey of the negatives' band (user 2026-12-04: the two greys were confused)
P_BAR_PX: float = 5.0                    # width of a lattice-weight bar, level px
P_BAR_ROOM: float = 4.0                  # the bars' axis runs to this x the largest p (bars stay in the lower quarter)
PANEL_IN: Tuple[float, float, float] = (3.4, 3.4, 2.8)      # width, height of the z row, height of the share row (inches; 2026-12-04: larger, user)
OFFSET_DPI: int = 220                    # this figure's resolution (2026-12-04: higher than core.figures.DPI, user)
X_TICKS: Tuple[int, ...] = (0, 16, 32, 48, 64, 80, 96)
RANDOM_PX: float = 1.5                   # width of the z = 0 line (output px)
RANDOM_LABEL: str = 'random place'       # written on the z = 0 line of every z panel
#: (recipe, source) -> (marker, filled, legend text); any other line: ('o', False, '<source>, <recipe>')
LINE_STYLE: Dict[Tuple[str, str], Tuple[str, bool, str]] = {
    ('turn-known', 'wsi:raw'): ('s', False, 'wsi:raw, turn-known: the same domain (the scan tile itself)'),
    ('turn-known', 'photo:H'): ('o', False, 'photo:H, turn-known: CEILING (aligned by H, turn known)'),
    ('realistic', 'photo:raw'): ('o', True, 'photo:raw, realistic: the conclusion (scale and turn unknown)')}


def line_style(recipe: str, source: str) -> Tuple[str, bool, str]:
    """(marker, filled, legend text) of a line (`LINE_STYLE`)."""
    return LINE_STYLE.get((recipe, source), ('o', False, f'{source}, {recipe}'))


def measure_title(measure: str) -> str:
    """'shift searched +-64 px' | 'shift 0' | 'cosine (no shift search)' (an FM measure); '' for a column with no line drawn."""
    if not measure:
        return ''
    if measure.endswith(SEARCHED):
        return f'{SEARCHED} +-{SEARCH_PX} px'
    return SHIFT0 if measure.endswith(SHIFT0) else 'cosine (no shift search)'


def point(ax: plt.Axes, x: float, y: float, err: Tuple[float, float], colour: str, marker: str, filled: bool) -> None:
    """One point of a curve over its interval (`err`: the lower and upper distances): filled as every population point (`mark`), hollow as C3's hollow point (white face,
    coloured edge)."""
    if filled:
        mark(ax, x, y, marker, colour, yerr=err, capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
        return
    ax.errorbar([x], [y], yerr=[[err[0]], [err[1]]], fmt='none', ecolor=colour, elinewidth=ERROR_PX * PX, alpha=ERROR_ALPHA, capsize=1.5, zorder=2)
    ax.plot([x], [y], marker=marker, ls='', markersize=CURVE_MARKER_PX * PX, markerfacecolor='white', markeredgecolor=colour, markeredgewidth=1.2, zorder=3)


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


def legend_handles(spec: FigureSpec, searched: bool, row: str) -> List[object]:
    """The legend of one row (`row` 'z' | 'share'): the lines of `spec.columns`, then for the z row the negatives' band, the z = 0 line and the rank line, for the share
    row the lattice bars; (`searched`) the searched span in both."""
    handles: List[object] = []
    recipe: str
    source: str
    for recipe, source in spec.columns:
        marker: str
        filled: bool
        text: str
        marker, filled, text = line_style(recipe, source)
        colour: str = source_colour(source)
        handles.append(Line2D([], [], marker=marker, ls='', markersize=MARKER_PX * PX, markerfacecolor=colour if filled else 'white',
                              markeredgecolor='white' if filled else colour, markeredgewidth=CURVE_RING_PX * PX if filled else 1.2, label=text))
    if row == 'z':
        handles += [Patch(color=REFERENCE, alpha=BAND_ALPHA, lw=0, label='the bulk of the negatives: 5-95 % of their z (each query\'s own: mean 0, sd 1 by construction)'),
                    Line2D([], [], color=INK, ls='-', lw=RANDOM_PX * PX, label=f'z = 0: {RANDOM_LABEL} (the mean of the query\'s own negatives)'),
                    Line2D([], [], color=INK_SOFT, ls='--', lw=1.0, label=f'rank-{OFFSET_K} line (mean over queries of t{OFFSET_K}_q), in the line\'s colour')]
    else:
        handles.append(Patch(color=BAR_COLOUR, alpha=BAR_ALPHA, lw=0, label='lattice weight p_r (bars, right axis): how often the true place lies this far off'))
    if searched:
        handles.append(Patch(color=GRID, alpha=SPAN_ALPHA, lw=0, label=f'{SEARCHED} +-{SEARCH_PX} px: flat inside by construction'))
    return handles


@figure(OFFSET)
def offset_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """One file a stratum (GROUPS), `offset<tag>_<stratum>.png`: a column per feature of `spec.rows` (order of appearance), the z row over the share row; a line per
    (recipe, source) of `spec.columns`. Draws the `offset` frame only (no statistic here). A (feature, line, stratum) without rows is named in red. Returns the last path."""
    labels: Dict[str, str] = dict(spec.labels)
    features: List[str] = list(dict.fromkeys(row_parts(r)[0] for r in spec.rows))
    rid_of: Dict[Tuple[str, str], str] = {(row_parts(r)[0], row_parts(r)[2]): r for r in spec.rows}
    path: Path = out
    stratum: str
    for stratum in GROUPS:
        sub: pd.DataFrame = frame[frame['stratum'] == stratum]
        fig: plt.Figure
        axes: np.ndarray
        fig, axes = plt.subplots(2, len(features), figsize=(PANEL_IN[0] * len(features) + 2.8, PANEL_IN[1] + PANEL_IN[2]),
                                 squeeze=False, sharex=True, sharey='row', gridspec_kw={'height_ratios': [PANEL_IN[1], PANEL_IN[2]]})
        missing: List[str] = []
        searched: bool = False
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
                # below the panel, under the x label: inside it the numbers lay over the curves (2026-12-04)
                bot.text(0.0, SUM_TEXT_Y - SUM_TEXT_STEP * li, f'Σp·R@{OFFSET_K} = {float(g["lattice_sum"].iloc[0]):.3f}  n = {int(g["n_queries"].iloc[0])}',
                         transform=bot.transAxes, ha='left', va='top', fontsize=7, color=colour)
                if not p_drawn:                    # the lattice weights of the feature (one set: lattice_by_feature checked they agree)
                    ax2: plt.Axes = bot.twinx()
                    ax2.bar(g['offset'], g['p'], width=P_BAR_PX, color=BAR_COLOUR, alpha=BAR_ALPHA, zorder=0)
                    ax2.set_ylim(0.0, P_BAR_ROOM * float(g['p'].max()))
                    ax2.set_yticks([])
                    ax2.spines['top'].set_visible(False)
                    if ci == len(features) - 1:
                        ax2.set_ylabel('lattice weight p (bars)', fontsize=7)
                    p_drawn = True
            if measure_of_col.endswith(SEARCHED):
                searched = True
                ax: plt.Axes
                for ax in (top, bot):
                    ax.axvspan(-P_BAR_PX, SEARCH_PX, color=GRID, alpha=SPAN_ALPHA, lw=0, zorder=0)
            top.axhline(0.0, color=INK, ls='-', lw=RANDOM_PX * PX, zorder=1)
            top.text(0.98, 0.0, RANDOM_LABEL, transform=top.get_yaxis_transform(), ha='right', va='bottom', fontsize=6.5, color=INK)      # x in axes, y in z
            top.set_title(f'{feature_label(f, labels)}\n{measure_title(measure_of_col)}', fontsize=8)
            top.set_yscale('symlog', linthresh=Z_LINTHRESH)
            bot.set_ylim(0.0, 1.02)
            bot.set_xticks(X_TICKS)
            bot.set_xlabel('centre offset (level px)', fontsize=7)
            style_axes(top)
            style_axes(bot)
            for ax in (top, bot):            # every panel its own x and y tick labels (shared axes hide the inner ones; user 2026-12-04)
                ax.tick_params(labelleft=True, labelbottom=True, labelsize=7)
        top_ax: plt.Axes
        for top_ax in axes[0]:              # labelled z ticks within the drawn range (symlog's own leave the upper decade unlabelled when it is short)
            lo: float
            hi: float
            lo, hi = top_ax.get_ylim()
            top_ax.set_yticks([t for t in Z_TICKS if lo <= t <= hi])
            top_ax.set_yticklabels([f'{t:g}' for t in Z_TICKS if lo <= t <= hi])
            top_ax.set_ylim(lo, hi)
        axes[0][0].set_ylabel('z = (s - mu_q) / sd_q\n(mean over queries)', fontsize=7)
        axes[1][0].set_ylabel(f'R@{OFFSET_K} at this offset\n(share in the top {OFFSET_K})', fontsize=7)
        row: str
        ri: int
        for ri, row in enumerate(('z', 'share')):      # one legend a row, beside it
            axes[ri][-1].legend(handles=legend_handles(spec, searched, row), bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', fontsize=LEGEND_FONT, borderaxespad=0.0,
                                labelcolor=INK)
        if missing:
            red_lines(fig, ['NOT DRAWN (no rows): ' + ', '.join(missing)])
        wrapped_suptitle(fig, f'The true place offset from the centre, per feature [{stratum}]: top = z against the query\'s own negatives (mean over queries, 95 % interval over '
                              f'slides), grey band = the bulk (5-95 %) of the negatives, solid z = 0 = a {RANDOM_LABEL}, dashed = the rank-{OFFSET_K} line; bottom = the share still within rank {OFFSET_K} (per '
                              f'query: of the 4 directions of a ring). Σ p_r R@{OFFSET_K}(r) = R@{OFFSET_K}_lattice of the rank table; the centre weighs p_0 ~ 0.3 %. '
                              'Hollow = turn-known, filled = realistic (the conclusion).', 9)
        path = out / f'offset{spec.tag}_{stratum}.png'
        fig.savefig(path, dpi=OFFSET_DPI, bbox_inches='tight')
        plt.close(fig)
    return path


def offset_experiment(name: str, question: str, features: Tuple[str, ...], kinds: Tuple[Tuple[str, str], ...], claim: str) -> Experiment:
    """Report only (C5, D3): the rank tables of every drawn row of `features` and one offset figure per (file tag, measure kind) of `kinds`, on the lines of OFFSET_LINES."""
    def rows(source: str) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(row_of(f, source, k) for f in features for _, k in kinds))
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL, rows=rows('photo:raw')),
                                     TableSpec('rank', KNOWN, rows=rows('photo:H') + rows('wsi:raw')))
    figures: Tuple[FigureSpec, ...] = tuple(FigureSpec(OFFSET, REAL, rows=tuple(row_of(f, s, k) for f in features for _, s in OFFSET_LINES), frame=OFFSET,
                                                       columns=OFFSET_LINES, tag=tag) for tag, k in kinds)
    return Experiment(name, question, 'tile256', OFFSET_SOURCES, OFFSET_TURN_SOURCES, features, (REAL, KNOWN), tables, figures, claim=claim)
