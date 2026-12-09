"""The figures of the stage 3 diagnostics: they draw the frames of `diagnostics.py` and the per-photo values in them (ECDFs, scatters, bars); the statistics (counts, shares,
intervals, p values) are computed there and in `core/screening.py`, never here."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.axes import Axes         # noqa: E402
from matplotlib.figure import Figure     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from locascope.core.FigureFile import save_figure     # noqa: E402

from ExpAndVisualization.core.figures import INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, REFERENCE, Assigner, style_axes   # noqa: E402
from ExpAndVisualization.stage3_merge.diagnostics import BOX_GROUPS, OUTCOMES   # noqa: E402

LIST_PALETTE: Tuple[str, ...] = ('#1f3a93', '#b30000', '#006400', '#7a3b00', '#6a1b9a', '#00838f', '#ad1457', '#37474f')   # dark, distinct, on white
READ_MARKERS: Tuple[str, ...] = ('o', '^', 's', 'D', 'v', 'P')
OUTCOME_COLOURS: Dict[str, str] = {'first': '#1b5e20', 'later': '#0d47a1', 'missed': '#4e342e'}
LISTS: Assigner = Assigner('stage 3 lists', LIST_PALETTE, {})          # colour by the line's `row` (windows / seed / nms / g1c4 / Cascaded Lists)
READS: Assigner = Assigner('read scales', READ_MARKERS, {})             # marker by the line's `col` (x1 / x2 / x4 / the cascade's text)
PAIRS: Assigner = Assigner('answer_move pairs', LIST_PALETTE, {})       # colour by the pair label
MARKER_SIZE: float = 6.0
LINE_WIDTH: float = 1.2
TICK_ROW_PT: float = 16.0                # the height of one row of the numbers under the ticks, points (about TICK_ROW_STEP of the axes' height)
TICK_ROW_STEP: float = 0.07              # the distance of two such rows, in axes units
TICK_ROW_START: float = -0.13            # the first row of those numbers, in axes units below the x axis
ABSENT_TICK: float = -0.04               # answer_move (b): where the tick of a photo only one line found stands
WIDE_SPACE: float = 0.65                 # time_found: the gap between the panels, a share of an axes' width (the legend of (a) stands in it)


def line_handle(row: str, col: str, label: str) -> Line2D:
    """A legend entry of a line: the colour of its `row`, the marker of its `col`."""
    return Line2D([], [], color=LISTS.of(row), marker=READS.of(col), lw=LINE_WIDTH, ms=MARKER_SIZE, label=label)


def box_size_figure(tab: pd.DataFrame, out: Path) -> Path:
    """Two panels, x = BOX_GROUPS: (a) share_confirmed; (b) share_of_found. One line a `line` (colour LISTS.of(row), marker READS.of(col)); under the ticks of each panel the n
    of each point (a: n_checked, b: n_found), one text row a line in its colour. Legend (all lines) above the panels, plus a colourless entry 'numbers under the ticks: n, one
    row a line'. x label 'crop area / the photo's single-window area'. Titles 'a  confirmed (NCC >= 0.6), by box size', 'b  where the finds come from'."""
    lines: List[str] = list(dict.fromkeys(tab['line']))
    fig: Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    panels: Tuple[Tuple[str, str, str, str], ...] = (('share_confirmed', 'n_checked', 'a  confirmed (NCC >= 0.6), by box size', 'share of the checked boxes'),
                                                      ('share_of_found', 'n_found', 'b  where the finds come from', 'share of the found photos'))
    handles: List[Line2D] = [line_handle(str(tab[tab['line'] == k]['row'].iloc[0]), str(tab[tab['line'] == k]['col'].iloc[0]), k) for k in lines]
    handles.append(Line2D([], [], color='none', label='numbers under the ticks: n, one row a line'))
    for ax, (share_col, n_col, title, ylabel) in zip(axes, panels):
        i: int
        k: str
        for i, k in enumerate(lines):
            part: pd.DataFrame = tab[tab['line'] == k].set_index('group').reindex(list(BOX_GROUPS))
            colour: str = LISTS.of(str(part['row'].iloc[0]))
            ax.plot(np.arange(len(BOX_GROUPS)), part[share_col].to_numpy(dtype=float), color=colour, marker=READS.of(str(part['col'].iloc[0])), lw=LINE_WIDTH, ms=MARKER_SIZE)
            g: int
            for g in range(len(BOX_GROUPS)):
                ax.text(g, TICK_ROW_START - TICK_ROW_STEP * i, f'{int(part[n_col].iloc[g])}', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=LEGEND_FONT, color=colour)
        ax.set_xticks(np.arange(len(BOX_GROUPS)))
        ax.set_xticklabels(list(BOX_GROUPS))
        ax.set_xlim(-0.3, len(BOX_GROUPS) - 0.7)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("crop area / the photo's single-window area", labelpad=14.0 + TICK_ROW_PT * len(lines))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8, color=INK)
        style_axes(ax)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=LEGEND_FONT, frameon=False)
    fig.subplots_adjust(wspace=0.3)
    path: Path = save_figure(fig, out / 'box_size')
    plt.close(fig)
    return path


def answer_move_figure(photos: pd.DataFrame, tab: pd.DataFrame, out: Path) -> Path:
    """(a) ECDF of `dist` per pair (photos both found), x to the 99th percentile of all distances (the maxima are in the legend); legend entry per pair:
    '<pair> (max <dist_max> px) both <n_both>, only first <n_only_first>, only second <n_only_second>, McNemar p <mcnemar_p:.3g>' from `tab`.
    (b) ncc_second against ncc_first on the photos both found (one colour a pair), the diagonal dashed (REFERENCE); photos only the first found: a '|' tick at y = ABSENT_TICK
    at x = ncc_first; only the second: a '_' tick at x = ABSENT_TICK, y = ncc_second (NaN NCC drawn at 0); the corner note says what the ticks are."""
    fig: Figure
    ax_d: Axes
    ax_n: Axes
    fig, (ax_d, ax_n) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    finite: np.ndarray = photos['dist'].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    ax_d.set_xlim(0.0, float(np.quantile(finite, 0.99)) if len(finite) else 1.0)
    pair: str
    for pair in dict.fromkeys(tab['pair']):
        t: pd.Series = tab[tab['pair'] == pair].iloc[0]
        p: pd.DataFrame = photos[photos['pair'] == pair]
        colour: str = PAIRS.of(pair)
        d: np.ndarray = np.sort(p['dist'].to_numpy(dtype=float))
        d = d[np.isfinite(d)]
        label: str = (f'{pair} (max {t["dist_max"]:.0f} px) both {int(t["n_both"])}, only first {int(t["n_only_first"])}, only second {int(t["n_only_second"])}, '
                      f'McNemar p {t["mcnemar_p"]:.3g}')
        ax_d.step(d, np.arange(1, len(d) + 1) / max(len(d), 1), where='post', color=colour, lw=LINE_WIDTH, label=label)
        first: np.ndarray = p['found_first'].to_numpy(dtype=bool)
        second: np.ndarray = p['found_second'].to_numpy(dtype=bool)
        n1: np.ndarray = np.nan_to_num(p['ncc_first'].to_numpy(dtype=float))
        n2: np.ndarray = np.nan_to_num(p['ncc_second'].to_numpy(dtype=float))
        ax_n.plot(n1[first & second], n2[first & second], ls='', marker='o', ms=3.0, color=colour, alpha=0.6)
        ax_n.plot(n1[first & ~second], np.full(int((first & ~second).sum()), ABSENT_TICK), ls='', marker='|', ms=6.0, color=colour)
        ax_n.plot(np.full(int((second & ~first).sum()), ABSENT_TICK), n2[second & ~first], ls='', marker='_', ms=6.0, color=colour)
    ax_n.plot([0.0, 1.0], [0.0, 1.0], ls='--', lw=0.8, color=REFERENCE)
    ax_n.set_xlim(-0.08, 1.02)
    ax_n.set_ylim(-0.08, 1.02)
    ax_n.text(0.98, 0.02, "ticks at -0.04: a photo only one line found\n('|' only the first, '_' only the second)", transform=ax_n.transAxes, ha='right', va='bottom',
              fontsize=LEGEND_FONT, color=INK_SOFT)
    ax_d.set_ylim(0.0, 1.0)
    ax_d.set_xlabel('distance between the two answers (level-0 px)')
    ax_d.set_ylabel('share of the photos both found')
    ax_d.set_title('a  how far the answer moves', fontsize=8, color=INK)
    ax_d.legend(loc='upper left', bbox_to_anchor=(0.0, -0.18), fontsize=LEGEND_FONT, frameon=False)
    ax_n.set_xlabel('NCC of the first line')
    ax_n.set_ylabel('NCC of the second line')
    ax_n.set_title('b  NCC before and after', fontsize=8, color=INK)
    style_axes(ax_d)
    style_axes(ax_n)
    path: Path = save_figure(fig, out / 'answer_move')
    plt.close(fig)
    return path


def time_found_figure(tab: pd.DataFrame, out: Path) -> Path:
    """(a) one point a line: x = t_stage3_s, y = rate (found / needed) with the vertical Wilson bar [lo95, hi95]; colour LISTS.of(row), marker READS.of(col); legend right
    of the axes lists every line by its key; y label f'found / {needed} (screening list)'. (b) stacked bars a line (x tick = key, rotated 40 degrees): t_first_s, t_later_s,
    t_missed_s in OUTCOME_COLOURS, legend with OUTCOMES labels; y label 'stage 3 s/photo, split by the photo's outcome'."""
    fig: Figure
    ax_p: Axes
    ax_b: Axes
    fig, (ax_p, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    r: pd.Series
    for _, r in tab.iterrows():
        rate: float = float(r['rate'])
        ax_p.errorbar([float(r['t_stage3_s'])], [rate], yerr=[[rate - float(r['lo95'])], [float(r['hi95']) - rate]], color=LISTS.of(str(r['row'])),
                      marker=READS.of(str(r['col'])), ms=MARKER_SIZE, lw=LINE_WIDTH, capsize=2.0, label=str(r['line']))
    ax_p.set_xlabel('stage 3 s/photo')
    ax_p.set_ylabel(f'found / {int(tab["needed"].iloc[0])} (screening list)')
    ax_p.set_title('a  found against stage 3 time (95 % Wilson bars)', fontsize=8, color=INK)
    ax_p.legend(loc='upper left', bbox_to_anchor=LEGEND_OUTSIDE, fontsize=LEGEND_FONT, frameon=False)
    x: np.ndarray = np.arange(len(tab))
    bottom: np.ndarray = np.zeros(len(tab))
    name: str
    for name in OUTCOMES:
        h: np.ndarray = tab[f't_{name}_s'].to_numpy(dtype=float)
        ax_b.bar(x, h, bottom=bottom, color=OUTCOME_COLOURS[name], label=OUTCOMES[name])
        bottom = bottom + h
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([str(v) for v in tab['line']], rotation=40, ha='right', fontsize=LEGEND_FONT)
    ax_b.set_ylabel("stage 3 s/photo, split by the photo's outcome")
    ax_b.set_title('b  where the time goes', fontsize=8, color=INK)
    ax_b.legend(loc='upper left', fontsize=LEGEND_FONT, frameon=False)
    style_axes(ax_p)
    style_axes(ax_b)
    fig.subplots_adjust(wspace=WIDE_SPACE)
    path: Path = save_figure(fig, out / 'time_found')
    plt.close(fig)
    return path
