"""The figures of the stage 3 diagnostics: they draw the frames of `diagnostics.py` and the per-photo values in them (ECDFs, scatters, bars); the statistics (counts, shares,
intervals, p values) are computed there and in `core/screening.py`, never here."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.axes import Axes         # noqa: E402
from matplotlib.figure import Figure     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

from ExpAndVisualization.core import figure_check, page                                       # noqa: E402
from ExpAndVisualization.core.figures import LEGEND_COLUMNS, REFERENCE, Assigner               # noqa: E402
from ExpAndVisualization.stage3_merge.diagnostics import BOX_GROUPS, OUTCOMES   # noqa: E402

LIST_PALETTE: Tuple[str, ...] = ('#1f3a93', '#b30000', '#006400', '#7a3b00', '#6a1b9a', '#00838f', '#ad1457', '#37474f')   # dark, distinct, on white
READ_MARKERS: Tuple[str, ...] = ('o', '^', 's', 'D', 'v', 'P')
OUTCOME_COLOURS: Dict[str, str] = {'first': '#1b5e20', 'later': '#0d47a1', 'missed': '#4e342e'}
LISTS: Assigner = Assigner('stage 3 lists', LIST_PALETTE, {})          # colour by the line's `row` (windows / seed / nms / g1c4 / Cascaded Lists)
READS: Assigner = Assigner('read scales', READ_MARKERS, {})             # marker by the line's `col` (x1 / x2 / x4 / the cascade's text)
PAIRS: Assigner = Assigner('answer_move pairs', LIST_PALETTE, {})       # colour by the pair label
MARKER_SIZE: float = 6.0
LINE_WIDTH: float = 1.2
ABSENT_TICK: float = -0.04               # answer_move (b): where the tick of a photo only one line found stands
TICK_ROOM_IN: float = 0.4                # the room the rotated line names take under the axes of time_found (b)


def line_handle(row: str, col: str, label: str) -> Line2D:
    """A legend entry of a line: the colour of its `row`, the marker of its `col`."""
    return Line2D([], [], color=LISTS.of(row), marker=READS.of(col), lw=LINE_WIDTH, ms=MARKER_SIZE, label=label)


def box_size_figure(tab: pd.DataFrame, out: Path) -> Path:
    """How to read it: two panels, x = BOX_GROUPS (the crop area over the photo's single-window area), (a) the share of the checked boxes that are confirmed (NCC >= 0.6)
    (`share_confirmed`), (b) the share of the found photos each box size gives (`share_of_found`). One line a `line` (colour LISTS.of(row), marker READS.of(col)); one legend under
    the figure names every line. The number of boxes checked (a, n_checked) and of photos found (b, n_found) of each point is printed in the log, one line a (line, group)."""
    lines: List[str] = list(dict.fromkeys(tab['line']))
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('full', page.plot_height(1, math.ceil(len(lines) / LEGEND_COLUMNS)), nrows=1, ncols=2)
    panels: Tuple[Tuple[str, str, str, str], ...] = (('share_confirmed', 'n_checked', 'share of boxes (%)', 'confirmed boxes'), ('share_of_found', 'n_found', 'share of found photos (%)', 'source of finds'))
    handles: List[Line2D] = [line_handle(str(tab[tab['line'] == k]['row'].iloc[0]), str(tab[tab['line'] == k]['col'].iloc[0]), k) for k in lines]
    for ax, (share_col, n_col, ylabel, _) in zip(axes[0], panels):
        i: int
        k: str
        for i, k in enumerate(lines):
            part: pd.DataFrame = tab[tab['line'] == k].set_index('group').reindex(list(BOX_GROUPS))
            colour: str = LISTS.of(str(part['row'].iloc[0]))
            ax.plot(np.arange(len(BOX_GROUPS)), part[share_col].to_numpy(dtype=float), color=colour, marker=READS.of(str(part['col'].iloc[0])), lw=LINE_WIDTH, ms=MARKER_SIZE)
            page.log_values('box_size', {'line': k, 'column': n_col, 'n': [int(v) for v in part[n_col].to_numpy()]})
        ax.set_xticks(np.arange(len(BOX_GROUPS)))
        ax.set_xticklabels(list(BOX_GROUPS), fontsize=page.SMALL_PT)
        ax.set_xlim(-0.3, len(BOX_GROUPS) - 0.7)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel('crop area / window area')
        ax.set_ylabel(ylabel)
        page.percent_axis(ax)
    page.panel_titles(axes[0], [p[3] for p in panels])
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    path: Path = figure_check.save_checked(fig, out / 'box_size')
    plt.close(fig)
    return path


def answer_move_figure(photos: pd.DataFrame, tab: pd.DataFrame, out: Path) -> Path:
    """How to read it: (a) ECDF of `dist`, the distance between the two answers in level-0 px, per pair (photos both found), x to the 99th percentile of all distances. (b) ncc_second
    against ncc_first on the photos both found (one colour a pair), the diagonal dashed (REFERENCE); photos only the first line found: a '|' tick at y = ABSENT_TICK (-0.04) at
    x = ncc_first; only the second: a '_' tick at x = ABSENT_TICK, y = ncc_second (NaN NCC drawn at 0). One legend under the figure names the pairs. The largest distance, the
    counts of photos both / only the first / only the second found and the McNemar p of each pair (from `tab`) are printed in the log."""
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, math.ceil(len(list(dict.fromkeys(tab['pair']))) / LEGEND_COLUMNS)), nrows=1, ncols=2)
    ax_d: Axes = grid[0][0]
    ax_n: Axes = grid[0][1]
    finite: np.ndarray = photos['dist'].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    ax_d.set_xlim(0.0, float(np.quantile(finite, 0.99)) if len(finite) else 1.0)
    handles: List[Line2D] = []
    pair: str
    for pair in dict.fromkeys(tab['pair']):
        t: pd.Series = tab[tab['pair'] == pair].iloc[0]
        p: pd.DataFrame = photos[photos['pair'] == pair]
        colour: str = PAIRS.of(pair)
        d: np.ndarray = np.sort(p['dist'].to_numpy(dtype=float))
        d = d[np.isfinite(d)]
        ax_d.step(d, np.arange(1, len(d) + 1) / max(len(d), 1), where='post', color=colour, lw=LINE_WIDTH)
        handles.append(Line2D([], [], color=colour, lw=LINE_WIDTH, label=pair))
        page.log_values('answer_move', {'pair': pair, 'dist_max_px': f'{t["dist_max"]:.0f}', 'both': int(t['n_both']), 'only_first': int(t['n_only_first']),
                                        'only_second': int(t['n_only_second']), 'mcnemar_p': f'{t["mcnemar_p"]:.3g}'})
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
    ax_d.set_ylim(0.0, 1.0)
    ax_d.set_xlabel('distance (level-0 px)')
    ax_d.set_ylabel('share of photos (%)')
    page.percent_axis(ax_d)
    ax_n.set_xlabel('NCC, first line')
    ax_n.set_ylabel('NCC, second line')
    page.panel_titles([ax_d, ax_n], ['answer distance', 'NCC of both'])
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    path: Path = figure_check.save_checked(fig, out / 'answer_move')
    plt.close(fig)
    return path


def time_found_figure(tab: pd.DataFrame, out: Path) -> Path:
    """How to read it: (a) one point a line: x = t_stage3_s, y = rate (found / needed, the screening list's photos; `needed` is printed in the log) with the vertical 95 % Wilson bar
    [lo95, hi95]; colour LISTS.of(row), marker READS.of(col). (b) stacked bars a line (x tick = the line's key, rotated): t_first_s, t_later_s, t_missed_s in OUTCOME_COLOURS, the
    stage 3 time split by the photo's outcome (OUTCOMES). One legend under the figure: the lines, then the outcomes."""
    entries: int = len(tab) + len(OUTCOMES)
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, math.ceil(entries / LEGEND_COLUMNS)) + TICK_ROOM_IN, nrows=1, ncols=2)
    ax_p: Axes = grid[0][0]
    ax_b: Axes = grid[0][1]
    handles: List[object] = []
    r: pd.Series
    for _, r in tab.iterrows():
        rate: float = float(r['rate'])
        ax_p.errorbar([float(r['t_stage3_s'])], [rate], yerr=[[rate - float(r['lo95'])], [float(r['hi95']) - rate]], color=LISTS.of(str(r['row'])),
                      marker=READS.of(str(r['col'])), ms=MARKER_SIZE, lw=LINE_WIDTH, capsize=2.0)
        handles.append(line_handle(str(r['row']), str(r['col']), str(r['line'])))
    ax_p.set_xlabel('stage 3 time (s/photo)')
    ax_p.set_ylabel('found (%)')
    page.percent_axis(ax_p)
    page.log_values('time_found', {'needed': int(tab['needed'].iloc[0])})
    x: np.ndarray = np.arange(len(tab))
    bottom: np.ndarray = np.zeros(len(tab))
    name: str
    for name in OUTCOMES:
        h: np.ndarray = tab[f't_{name}_s'].to_numpy(dtype=float)
        ax_b.bar(x, h, bottom=bottom, color=OUTCOME_COLOURS[name])
        handles.append(Patch(color=OUTCOME_COLOURS[name], label=OUTCOMES[name]))
        bottom = bottom + h
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([str(v) for v in tab['line']], rotation=40, ha='right', rotation_mode='anchor', fontsize=page.SMALL_PT)
    ax_b.set_ylabel('stage 3 time (s/photo)')
    page.panel_titles([ax_p, ax_b], ['found by time', 'time by outcome'])
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    path: Path = figure_check.save_checked(fig, out / 'time_found')
    plt.close(fig)
    return path
