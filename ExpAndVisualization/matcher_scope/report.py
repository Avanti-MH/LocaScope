"""The matcher scope's report: the cost table of the matchers (the fastest whole-slide search seconds a photo, with the known rotation TABLE_ROTATION, of the steps that ran for
every photo unstopped with at least RIGHT_FLOOR right: the 1:1 box and the boxes shrunk to a fixed pixel count) and four figures (time and memory, share right; each for the
1:1 and the fixed-size regime) of the rotation mode ROTATION; the accuracy criterion is CRITERION.
The data is results/matcher_scope/input (the copy of the scope run); nothing is measured here.
    python -m ExpAndVisualization.matcher_scope.report      -> results/matcher_scope/{table.md,table_matchers.tex,points_rot.tsv,time_memory_<regime>_rot.png|pdf,accuracy_<regime>_rot.png|pdf}"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.axes import Axes         # noqa: E402
from matplotlib.figure import Figure     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core import figure_check, page                                              # noqa: E402
from ExpAndVisualization.core.figures import INK_SOFT                                                # noqa: E402
from ExpAndVisualization.core.paths import report_root                                               # noqa: E402
from ExpAndVisualization.core.table_render import Cells, markdown, tex                               # noqa: E402
from ExpAndVisualization.matcher_scope.steps import (CRITERION, HEAD_X, PLOT_HEADS, REASON_TEXT, REGIMES, RIGHT_FLOOR, ROTATION, STALE,   # noqa: E402
                                                     TABLE_ROTATION, line_rows, load, method_of, points, ran_for_all)
from locascope.cli.metrics.LocalizationAccuracy import CRITERIA                                      # noqa: E402

INPUT: Path = report_root('matcher_scope') / 'input'
OUT: Path = report_root('matcher_scope')
DISPLAY: Dict[str, str] = {'sift': 'SIFT', 'lgsift': 'LightGlue-SIFT', 'akaze': 'AKAZE', 'aliked': 'ALIKED', 'loftr': 'LoFTR', 'roma': 'RoMa',
                           'dedode-b': 'DeDoDe-B', 'dedode-g': 'DeDoDe-G', 'keynet-affnet-hardnet': 'KeyNet-AffNet-HardNet'}
SEARCH_MODE: str = TABLE_ROTATION        # search_time_<mode>.tsv the table reads (the known-rotation mode of the table)
SEARCH_LAYOUT: str = 'regions'
SEARCH_THREADS: str = 'one'
WORKERS: Tuple[int, ...] = (1, 12)
FIXED_KS: Tuple[int, ...] = (0, 1, 2)    # the fixed-px steps whose seconds the table gives (the box shrunk 1x, 2x, 4x to 896 px)
BOX0_PX: int = 896                       # the box side of step 0; step k is BOX0_PX * 2**k
COLOURS: Dict[str, str] = {'time': '#1f3a93', 'gpu_net': '#b30000', 'host_net': '#006400', 'right': '#7a3b00'}
LINE_STYLE: Dict[str, str] = {'stop': '-', 'tiled': '--'}
MEMORY_NAME: Dict[str, str] = {'time': 'step time', 'gpu_net': 'GPU memory', 'host_net': 'host memory'}
PANEL_COLS: int = 3
DASH: str = '—'


def table_line(pts: pd.DataFrame, head: str) -> str:
    """The line a head has in the table: `stop` when its 1:1 points have a `stop` line, else `tiled` (RoMa's 1:1 has only the tiled line)."""
    lines: pd.Series = pts[(pts['head'] == head) & (pts['regime'] == '1to1')]['line']
    return 'stop' if (lines == 'stop').any() else 'tiled'


def seconds(search: pd.DataFrame, arm: str, regime: str, line: str, k: int, workers: int) -> float:
    """The seconds one photo takes to scan the whole slide (every box, no stop at the first hit) with the arm in `regime`, its line at step `k`, on `workers` workers:
    t_q + n / workers x kappa x (t_box + t_read) + t_hit from the row of search_time_<SEARCH_MODE>.tsv (n = the mean number of boxes over the photos; a wrong box's
    confirmation is not counted, so a lower bound); NaN when the file has no such row, ValueError when it has more than one."""
    hit: pd.DataFrame = search[(search['arm'] == f'{arm}@{regime}') & (search['threads'] == SEARCH_THREADS) & (search['line'] == line) & (search['k'] == k)
                               & (search['layout'] == SEARCH_LAYOUT) & (search['workers'] == workers)]
    if len(hit) > 1:
        raise ValueError(f'search_time: {len(hit)} rows for {arm} {regime} {line} k {k} workers {workers}')
    if not len(hit):
        return float('nan')
    r: pd.Series = hit.iloc[0]
    return float(r['t_query_s'] + r['n_boxes_mean'] / workers * r['kappa'] * (r['t_box_s'] + r['t_read_s']) + r['t_hit_s'])


def right_at(pts: pd.DataFrame, head: str, regime: str, line: str, k: int) -> float:
    """The share right of a head's line in `regime` at step `k` (NaN where it has no point), ValueError for more than one point."""
    hit: pd.DataFrame = pts[(pts['head'] == head) & (pts['regime'] == regime) & (pts['line'] == line) & (pts['metric'] == 'right') & (pts['k'] == k)]
    if len(hit) > 1:
        raise ValueError(f'points: {len(hit)} right values for {head} {regime} {line} at k {k}')
    return float(hit.iloc[0]['value']) if len(hit) else float('nan')


def qualified(pts: pd.DataFrame, rows: pd.DataFrame, head: str, regime: str, line: str, k: int) -> bool:
    """Whether a step may stand in the table: the line ran it for every photo without being stopped (`ran_for_all` of `rows`, one arm's rows of the regime) and the share
    right is at least RIGHT_FLOOR."""
    right: float = right_at(pts, head, regime, line, k)
    return (not math.isnan(right)) and right >= RIGHT_FLOOR and ran_for_all(line_rows(rows, line), k)


def secs_text(search: pd.DataFrame, arm: str, regime: str, line: str, k: int) -> List[str]:
    """The seconds of the step with each of WORKERS workers as text (a dash where the search table has no row)."""
    vals: List[float] = [seconds(search, arm, regime, line, k, w) for w in WORKERS]
    return [DASH if math.isnan(v) else f'{v:.1f}' for v in vals]


def matcher_cells(pts: pd.DataFrame, search: pd.DataFrame, df: pd.DataFrame) -> Cells:
    """One row a head of PLOT_HEADS (`pts`, `df` of TABLE_ROTATION): the fastest 1:1 step that is `qualified` (fewest seconds with the last of WORKERS workers, the smaller
    step on a tie) as its box side and the seconds with each of WORKERS workers, then the seconds of each FIXED_KS step of the fixed-pixel regime where it is `qualified`;
    a dash where no step qualifies; the header has an upper level."""
    head: List[str] = ['Matcher', 'box (px)'] + [f'{w} worker{"s" if w > 1 else ""} (s)' for w in WORKERS]
    groups: List[Tuple[str, int]] = [('', 1), ('1:1 (photo scale)', 1 + len(WORKERS))]
    k: int
    for k in FIXED_KS:
        head += [f'{w} w (s)' for w in WORKERS]
        groups.append((f'shrink {2 ** k}×', len(WORKERS)))
    rows: List[List[str]] = []
    pre: pd.DataFrame = df[df['rotation'] == TABLE_ROTATION]
    h: str
    for h in PLOT_HEADS:
        one: pd.DataFrame = pre[(pre['regime'] == '1to1') & (pre['arm'].map(method_of) == h)]
        fixed: pd.DataFrame = pre[(pre['regime'] == 'fixedpx-own') & (pre['arm'].map(method_of) == h)]
        if one.empty:
            continue
        arm: str = str(one['arm'].iloc[0])
        line: str = table_line(pts, h)
        ks: List[int] = sorted(int(x) for x in pts[(pts['head'] == h) & (pts['regime'] == '1to1') & (pts['line'] == line)]['k'].unique())
        fast: List[Tuple[float, int]] = [(seconds(search, arm, '1to1', line, x, WORKERS[-1]), x) for x in ks if qualified(pts, one[one['arm'] == arm], h, '1to1', line, x)]
        fast = [(t, x) for t, x in fast if not math.isnan(t)]
        cells: List[str] = [DISPLAY[h] + (' (tiled)' if line == 'tiled' else '')]
        if fast:
            best: int = min(fast)[1]
            cells += [str(BOX0_PX * 2 ** best)] + secs_text(search, arm, '1to1', line, best)
        else:
            cells += [DASH] * (1 + len(WORKERS))
        for k in FIXED_KS:
            if fixed.empty or not qualified(pts, fixed[fixed['arm'] == str(fixed['arm'].iloc[0])], h, 'fixedpx-own', 'stop', k):
                cells += [DASH] * len(WORKERS)
            else:
                cells += secs_text(search, str(fixed['arm'].iloc[0]), 'fixedpx-own', 'stop', k)
        rows.append(cells)
    return Cells(head, rows, groups)


def panel_grid() -> Tuple[Figure, List[List[Axes]]]:
    """A figure of the page's width with one panel a head of PLOT_HEADS (PANEL_COLS columns, the rows sharing their y range and every panel the x ticks); the grid of axes, the
    panels of PLOT_HEADS first in reading order."""
    n_rows: int = math.ceil(len(PLOT_HEADS) / PANEL_COLS)
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('full', page.plot_height(n_rows, 1), nrows=n_rows, ncols=PANEL_COLS, sharex=True, sharey='row')
    ax: Axes
    for ax in [a for row in grid for a in row][len(PLOT_HEADS):]:
        ax.set_visible(False)
    return fig, grid


def label_panels(grid: List[List[Axes]], regime: str) -> None:
    """The head names as the panel titles (centred, one per panel), the regime's x label under the last row of panels."""
    flat: List[Axes] = [ax for row in grid for ax in row]
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, flat):
        ax.set_title(DISPLAY[h], loc='center')
    c: int
    for c in range(PANEL_COLS):
        last: int = max(r for r in range(len(grid)) if r * PANEL_COLS + c < len(PLOT_HEADS))
        grid[last][c].set_xlabel(HEAD_X[regime][1])


def set_ticks(ax: Axes, regime: str, ks: List[int]) -> None:
    ax.set_xticks(ks)
    ax.set_xticklabels([HEAD_X[regime][0](k) for k in ks], fontsize=page.SMALL_PT, rotation=45, ha='right', rotation_mode='anchor')


def plot_time_memory(pts: pd.DataFrame, regime: str, stem: Path) -> None:
    """How to read it: step time, net GPU and net host peak by step (log y; seconds and GB on one axis) of the rotation mode ROTATION (the regime and the rotation are in the file
    name), one panel a head, the line style by line (`stop`: the search stops at the first hit or the cap, `tiled`: the box is tiled); a line's stop reason is written, short, at its
    time series' last point. The full stop text of each (head, line) (the reason, the n / N photos it stopped) and the meaning of each reason (`REASON_TEXT`) are printed in the log."""
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = panel_grid()
    sub: pd.DataFrame = pts[pts['regime'] == regime]
    ks: List[int] = sorted(int(k) for k in sub['k'].unique())
    reasons: List[str] = []
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, [a for row in grid for a in row]):
        line: str
        for line in LINE_STYLE:
            metric: str
            for metric in MEMORY_NAME:
                s: pd.DataFrame = sub[(sub['head'] == h) & (sub['line'] == line) & (sub['metric'] == metric)].sort_values('k')
                if s.empty:
                    continue
                ax.plot(s['k'], s['value'], LINE_STYLE[line], color=COLOURS[metric], marker='o', ms=3, lw=1.2)
                stop: str = str(s.iloc[0]['stop'])
                if metric == 'time' and stop:
                    ax.annotate(stop.split()[0], (float(s.iloc[-1]['k']), float(s.iloc[-1]['value'])), xytext=(3, 3), textcoords='offset points', fontsize=page.SMALL_PT)
                    reasons.append(stop.split()[0])
                    page.log_values(stem.name, {'head': h, 'line': line, 'stop': stop})
        ax.set_yscale('log')
        set_ticks(ax, regime, ks)
    label_panels(grid, regime)
    r: str
    for r in sorted(set(reasons)):
        page.log_values(stem.name, {'reason': r, 'meaning': REASON_TEXT.get(r, r)})
    handles: List[Line2D] = ([Line2D([], [], color=COLOURS[m], marker='o', ms=3, label=MEMORY_NAME[m]) for m in MEMORY_NAME]
                             + [Line2D([], [], color=INK_SOFT, ls=LINE_STYLE[ln], label=ln) for ln in LINE_STYLE])
    page.legend_below(fig, handles, ncol=len(handles))
    for row in grid:
        row[0].set_ylabel('time (s), memory (GB)')
    figure_check.save_checked(fig, stem)
    plt.close(fig)


def plot_accuracy(pts: pd.DataFrame, regime: str, stem: Path) -> None:
    """How to read it: the share of photos whose step is right (the accuracy criterion CRITERION, y from the criterion's own range, in percent) by step of the rotation mode ROTATION
    (the regime and the rotation are in the file name), one panel a head, the line style by line (`stop`, `tiled`)."""
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = panel_grid()
    sub: pd.DataFrame = pts[(pts['regime'] == regime) & (pts['metric'] == 'right')]
    ks: List[int] = sorted(int(k) for k in sub['k'].unique())
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, [a for row in grid for a in row]):
        line: str
        for line in LINE_STYLE:
            s: pd.DataFrame = sub[(sub['head'] == h) & (sub['line'] == line)].sort_values('k')
            if not s.empty:
                ax.plot(s['k'], s['value'], LINE_STYLE[line], color=COLOURS['right'], marker='o', ms=3, lw=1.2)
        ax.set_ylim(*CRITERIA[CRITERION].ylim)
        set_ticks(ax, regime, ks)
        page.percent_axis(ax)
    label_panels(grid, regime)
    page.legend_below(fig, [Line2D([], [], color=INK_SOFT, ls=LINE_STYLE[ln], label=ln) for ln in LINE_STYLE], ncol=len(LINE_STYLE))
    for row in grid:
        row[0].set_ylabel('share right (%)')
    figure_check.save_checked(fig, stem)
    plt.close(fig)


def intro_lines(df: pd.DataFrame) -> List[str]:
    """The paragraph under the title: where the data is from, what the seconds are, which steps qualify for the table, the rows left out."""
    run: Dict[str, object] = json.loads((INPUT / 'run.json').read_text())
    stale: str = ', '.join(f'{h} {r} {ln}' for h, r, ln in STALE)
    return [f'Data: the scope run, {df["uid"].nunique()} photos, arm set {run["arm_set"]}, one cv2 thread; the table uses the known rotation (mode {TABLE_ROTATION}), the figures '
            f'rotation mode {ROTATION} (the upright photo turned by 90 / 180 / 270).',
            'Seconds: one photo scanning the whole slide (every box, no stop at the first hit), T = t_q + n / w (t_box + t_read) + t_hit, n the mean number of boxes, w the '
            'workers, the box time measured, the confirmation of wrong boxes not counted (a lower bound).',
            f'A step qualifies when the search ran it for every photo and was not stopped on the way, and at least {100 * RIGHT_FLOOR:.0f}% of the photos are right '
            f'({CRITERIA[CRITERION].title}). 1:1: the qualifying box with the fewest seconds with {WORKERS[-1]} workers. Shrink: the box shrunk to 896 px. A dash: no step qualifies.',
            f'Left out of the table and the figures: {stale} (measured before a fix of the matcher code, not rerun).', '']


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df: pd.DataFrame = load(INPUT / 'units')
    pts: pd.DataFrame = points(df)
    pts.to_csv(OUT / 'points_rot.tsv', sep='\t', index=False, float_format='%.6g')
    search: pd.DataFrame = pd.read_csv(INPUT / 'report' / f'search_time_{SEARCH_MODE}.tsv', sep='\t')
    cells: Cells = matcher_cells(points(df, TABLE_ROTATION), search, df)
    (OUT / 'table.md').write_text('\n'.join(['# matcher scope', ''] + intro_lines(df) + markdown(cells)) + '\n')
    (OUT / 'table_matchers.tex').write_text(tex(cells, 'l' + 'r' * (1 + len(WORKERS)) + 'r' * (len(WORKERS) * len(FIXED_KS))))
    regime: str
    for regime in REGIMES:
        plot_time_memory(pts, regime, OUT / f'time_memory_{regime}_{ROTATION}')
        plot_accuracy(pts, regime, OUT / f'accuracy_{regime}_{ROTATION}')
    print((OUT / 'table.md').read_text(), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
