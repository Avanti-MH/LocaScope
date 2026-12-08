"""The matcher scope's report: the cost table of the matchers (seconds a photo of the box search, the largest 1:1 box, what stopped it, the share right at fixed pixel counts)
and four figures (time and memory, share right; each for the 1:1 and the fixed-size regime), all of the rotation mode ROTATION and the accuracy criterion CRITERION.
The data is results/matcher_scope/input (the copy of the scope run); nothing is measured here.
    python -m ExpAndVisualization.matcher_scope.report      -> results/matcher_scope/{table.md,table_matchers.tex,points_rot.tsv,time_memory_<regime>_rot.png,accuracy_<regime>_rot.png}"""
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

from ExpAndVisualization.core.figures import style_axes                                              # noqa: E402
from ExpAndVisualization.core.paths import report_root                                               # noqa: E402
from ExpAndVisualization.core.table_render import Cells, markdown, tex                               # noqa: E402
from ExpAndVisualization.matcher_scope.steps import (CRITERION, HEAD_X, PLOT_HEADS, REASON_READER, REASON_TEXT, REGIMES, ROTATION, STALE,   # noqa: E402
                                                     line_rows, load, method_of, points, stop_label)
from locascope.cli.metrics.LocalizationAccuracy import CRITERIA                                      # noqa: E402

INPUT: Path = report_root('matcher_scope') / 'input'
OUT: Path = report_root('matcher_scope')
DISPLAY: Dict[str, str] = {'sift': 'SIFT', 'lgsift': 'LightGlue-SIFT', 'akaze': 'AKAZE', 'aliked': 'ALIKED', 'loftr': 'LoFTR', 'roma': 'RoMa',
                           'dedode-b': 'DeDoDe-B', 'dedode-g': 'DeDoDe-G', 'keynet-affnet-hardnet': 'KeyNet-AffNet-HardNet'}
SEARCH_MODE: str = 'rot'                 # search_time_<mode>.tsv the table reads (rot, as the figures)
SEARCH_LAYOUT: str = 'regions'
SEARCH_THREADS: str = 'one'
WORKERS: Tuple[int, ...] = (1, 12)
FIXED_KS: Tuple[int, ...] = (0, 2, 4)    # the fixed-px steps whose share right the table gives (the box shrunk 1x, 4x, 16x to 896 px)
BOX0_PX: int = 896                       # the box side of step 0; step k is BOX0_PX * 2**k
COLOURS: Dict[str, str] = {'time': '#1f3a93', 'gpu_net': '#b30000', 'host_net': '#006400', 'right': '#7a3b00'}
LINE_STYLE: Dict[str, str] = {'stop': '-', 'tiled': '--'}
MEMORY_NAME: Dict[str, str] = {'time': 'step time t_arm (s)', 'gpu_net': 'GPU net peak (GB)', 'host_net': 'host net peak (GB)'}
PANEL_COLS: int = 3
DASH: str = '—'


def pct(v: float) -> str:
    """A fraction as a percent with one decimal."""
    return f'{100 * v:.1f}'


def table_line(pts: pd.DataFrame, head: str) -> str:
    """The line a head has in the table: `stop` when its 1:1 points have a `stop` line, else `tiled` (RoMa's 1:1 has only the tiled line)."""
    lines: pd.Series = pts[(pts['head'] == head) & (pts['regime'] == '1to1')]['line']
    return 'stop' if (lines == 'stop').any() else 'tiled'


def seconds(search: pd.DataFrame, arm: str, line: str, workers: int) -> float:
    """The mean seconds of a photo's box search (`T_mean_s` of search_time_<SEARCH_MODE>.tsv) of the 1:1 arm's line at step 0 with `workers` workers; NaN when the file has
    no such row, ValueError when it has more than one."""
    hit: pd.DataFrame = search[(search['arm'] == f'{arm}@1to1') & (search['threads'] == SEARCH_THREADS) & (search['line'] == line) & (search['k'] == 0)
                               & (search['layout'] == SEARCH_LAYOUT) & (search['workers'] == workers)]
    if len(hit) > 1:
        raise ValueError(f'search_time: {len(hit)} rows for {arm} {line} workers {workers}')
    return float(hit.iloc[0]['T_mean_s']) if len(hit) else float('nan')


def largest_box(rows: pd.DataFrame) -> Tuple[int, str]:
    """(the box side in px of the step most photos ended at, the stop label of the rows): each photo's last measured step (`kind` not empty), the commonest one (the smaller
    on a tie), box = BOX0_PX * 2^k. `rows` are the 1:1 rows of one head's line."""
    measured: pd.DataFrame = rows[rows['kind'] != '']
    last: pd.Series = measured.sort_values('k', kind='stable').groupby('uid')['k'].max()
    counts: pd.Series = last.value_counts()
    k: int = int(min(counts[counts == counts.max()].index))
    return BOX0_PX * 2 ** k, stop_label(rows)


def right_at(pts: pd.DataFrame, head: str, k: int) -> float:
    """The share right of a head's `stop` line at fixed-px step `k` (NaN where it has no point), ValueError for more than one point."""
    hit: pd.DataFrame = pts[(pts['head'] == head) & (pts['regime'] == 'fixedpx-own') & (pts['line'] == 'stop') & (pts['metric'] == 'right') & (pts['k'] == k)]
    if len(hit) > 1:
        raise ValueError(f'points: {len(hit)} right values for {head} at k {k}')
    return float(hit.iloc[0]['value']) if len(hit) else float('nan')


def reader_stop(stop: str) -> str:
    """The stop label of `steps.stop_label` ('<code> n/N') as '<REASON_READER text> (n/N)'; a dash for a line that was not stopped."""
    if not stop:
        return DASH
    code: str
    share: str
    code, share = stop.split()
    return f'{REASON_READER[code]} ({share})'


def matcher_cells(pts: pd.DataFrame, search: pd.DataFrame, df: pd.DataFrame) -> Tuple[Cells, List[str]]:
    """One row a head of PLOT_HEADS: the box-search seconds with each of WORKERS workers, the largest 1:1 box and what stopped it, the share right at FIXED_KS (a dash where
    the head has no number); the header has an upper level. Also the stop codes that appear, in order."""
    head: List[str] = (['Matcher'] + [f'{w} worker{"s" if w > 1 else ""} (s)' for w in WORKERS] + ['Max 1:1 box (px)', 'Stopped by'] + [f'{2 ** k}×' for k in FIXED_KS])
    groups: List[Tuple[str, int]] = [('', 1), ('s / photo', len(WORKERS)), ('', 2), ('Right (%) at shrink', len(FIXED_KS))]
    codes: List[str] = []
    rows: List[List[str]] = []
    one: pd.DataFrame = df[(df['rotation'] == ROTATION) & (df['regime'] == '1to1')]
    h: str
    for h in PLOT_HEADS:
        arms: List[str] = [a for a in dict.fromkeys(one['arm']) if method_of(a) == h]
        if not arms:
            continue
        line: str = table_line(pts, h)
        box: int
        stop: str
        box, stop = largest_box(line_rows(one[one['arm'] == arms[0]], line))
        name: str = DISPLAY[h] + (' (tiled)' if line == 'tiled' else '')
        secs: List[str] = [DASH if math.isnan(seconds(search, arms[0], line, w)) else f'{seconds(search, arms[0], line, w):.1f}' for w in WORKERS]
        rights: List[str] = [DASH if math.isnan(right_at(pts, h, k)) else pct(right_at(pts, h, k)) for k in FIXED_KS]
        if stop and stop.split()[0] not in codes:
            codes.append(stop.split()[0])
        rows.append([name] + secs + [str(box), reader_stop(stop)] + rights)
    return Cells(head, rows, groups), codes


def panel_grid(title: str) -> Tuple[Figure, List[Axes]]:
    """A figure with one panel a head of PLOT_HEADS (PANEL_COLS columns), the panels styled; the axes in PLOT_HEADS order."""
    n_rows: int = math.ceil(len(PLOT_HEADS) / PANEL_COLS)
    fig: Figure
    grid: np.ndarray
    fig, grid = plt.subplots(n_rows, PANEL_COLS, figsize=(4.2 * PANEL_COLS, 3.0 * n_rows + 0.8), squeeze=False)
    axes: List[Axes] = [ax for row in grid for ax in row]
    ax: Axes
    for ax in axes:
        style_axes(ax)
    fig.suptitle(title)
    return fig, axes


def label_panels(axes: List[Axes], regime: str) -> None:
    """Head names as the panel titles, the regime's x ticks and label (set by plot functions after the points are drawn)."""
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, axes):
        ax.set_title(DISPLAY[h], fontsize=9)
        ax.set_xlabel(HEAD_X[regime][1], fontsize=8)


def set_ticks(ax: Axes, regime: str, ks: List[int]) -> None:
    ax.set_xticks(ks)
    ax.set_xticklabels([HEAD_X[regime][0](k) for k in ks])


def plot_time_memory(pts: pd.DataFrame, regime: str, path: Path) -> None:
    """One panel a head: step time, net GPU and net host peak by step (log y), the line style by line; a line's stop reason is written at its time series' last point; the
    legend under the panels names the three quantities, the two line styles and the stop reasons that appear."""
    fig: Figure
    axes: List[Axes]
    fig, axes = panel_grid(f'time and memory by step, {regime}, rotation {ROTATION}')
    sub: pd.DataFrame = pts[pts['regime'] == regime]
    ks: List[int] = sorted(int(k) for k in sub['k'].unique())
    reasons: List[str] = []
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, axes):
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
                    ax.annotate(stop, (float(s.iloc[-1]['k']), float(s.iloc[-1]['value'])), xytext=(3, 3), textcoords='offset points', fontsize=6.5)
                    reasons.append(stop.split()[0])
        ax.set_yscale('log')
        set_ticks(ax, regime, ks)
    label_panels(axes, regime)
    handles: List[Line2D] = ([Line2D([], [], color=COLOURS[m], marker='o', ms=3, label=MEMORY_NAME[m]) for m in MEMORY_NAME]
                             + [Line2D([], [], color='#444444', ls=LINE_STYLE[ln], label=f'{ln} line') for ln in LINE_STYLE]
                             + [Line2D([], [], color='none', label=f'{r} n/N: {REASON_TEXT.get(r, r)}') for r in sorted(set(reasons))])
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(pts: pd.DataFrame, regime: str, path: Path) -> None:
    """One panel a head: the share right by step (the accuracy criterion CRITERION), the line style by line."""
    fig: Figure
    axes: List[Axes]
    fig, axes = panel_grid(f'share right ({CRITERION}) by step, {regime}, rotation {ROTATION}')
    sub: pd.DataFrame = pts[(pts['regime'] == regime) & (pts['metric'] == 'right')]
    ks: List[int] = sorted(int(k) for k in sub['k'].unique())
    h: str
    ax: Axes
    for h, ax in zip(PLOT_HEADS, axes):
        line: str
        for line in LINE_STYLE:
            s: pd.DataFrame = sub[(sub['head'] == h) & (sub['line'] == line)].sort_values('k')
            if not s.empty:
                ax.plot(s['k'], s['value'], LINE_STYLE[line], color=COLOURS['right'], marker='o', ms=3, lw=1.2)
        ax.set_ylim(*CRITERIA[CRITERION].ylim)
        set_ticks(ax, regime, ks)
    label_panels(axes, regime)
    fig.legend(handles=[Line2D([], [], color='#444444', ls=LINE_STYLE[ln], label=f'{ln} line') for ln in LINE_STYLE], loc='lower center', ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def intro_lines(df: pd.DataFrame, codes: List[str]) -> List[str]:
    """The paragraph under the title: where the data is from, the accuracy criterion, what each 'Stopped by' text of the table means (REASON_TEXT of `codes`), the rows left
    out."""
    run: Dict[str, object] = json.loads((INPUT / 'run.json').read_text())
    stale: str = ', '.join(f'{h} {r} {ln}' for h, r, ln in STALE)
    return [f'Data: the scope run, {df["uid"].nunique()} photos, arm set {run["arm_set"]}, one cv2 thread; rotation mode {ROTATION} (the upright photo turned by 90 / 180 / 270).',
            f'Share right: {CRITERIA[CRITERION].title}.',
            'Stopped by: ' + '; '.join(f'{REASON_READER[c]} = {REASON_TEXT[c]}' for c in codes) + ' (n/N: photos whose line ended this way of all photos).',
            f'Left out of the table and the figures: {stale} (measured before a fix of the matcher code, not rerun).', '']


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df: pd.DataFrame = load(INPUT / 'units')
    pts: pd.DataFrame = points(df)
    pts.to_csv(OUT / 'points_rot.tsv', sep='\t', index=False, float_format='%.6g')
    search: pd.DataFrame = pd.read_csv(INPUT / 'report' / f'search_time_{SEARCH_MODE}.tsv', sep='\t')
    cells: Cells
    codes: List[str]
    cells, codes = matcher_cells(pts, search, df)
    (OUT / 'table.md').write_text('\n'.join(['# matcher scope', ''] + intro_lines(df, codes) + markdown(cells)) + '\n')
    (OUT / 'table_matchers.tex').write_text(tex(cells, 'l' + 'r' * len(WORKERS) + 'r' + 'l' + 'r' * len(FIXED_KS)))
    regime: str
    for regime in REGIMES:
        plot_time_memory(pts, regime, OUT / f'time_memory_{regime}_{ROTATION}.png')
        plot_accuracy(pts, regime, OUT / f'accuracy_{regime}_{ROTATION}.png')
    print((OUT / 'table.md').read_text(), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
