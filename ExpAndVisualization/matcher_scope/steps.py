"""The steps of the matcher scope run, reduced to the numbers the figures and the cost table draw.

Every photo of the run has one `steps.csv` (a row a step of an arm: the box grows or shrinks by 2^k). `load` reads them all and applies the time stop; `points` gives, for each
(head, arm, regime, line, k) of the rotation mode ROTATION, the median step time, the median net GPU and host memory peaks and the share of photos whose step is right (the
CRITERION). The time stop, the lines (`stop`, `tiled`) and the stop labels are the scope run's own rules."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pandas as pd

from locascope.cli.metrics.LocalizationAccuracy import CRITERIA, Criterion

STEP_TIME_STOP_S: float = 60.0         # a line takes no larger box for a photo once one of its steps took more than this many seconds of t_arm
#: the censor reasons of a size limit: the whole-box line ends there and the tiled line goes on (`mem`: out of memory; `index32`: a tensor over PyTorch's 32-bit index limit)
SIZE_LIMITS: Tuple[str, ...] = ('mem', 'index32')
GPU_CAP_GB: float = 96.0               # a process may use this much GPU memory; an OOM is censor `mem`
HOST_CAP_GB: float = 64.0              # and this much host RSS; a read that would need more is censor `mem` unread
#: the heads the figures plot, in panel order
PLOT_HEADS: Tuple[str, ...] = ('sift', 'lgsift', 'akaze', 'aliked', 'loftr', 'roma', 'dedode-b', 'dedode-g', 'keynet-affnet-hardnet')
#: 1to1: nothing is shrunk, the image grows with the box. fixedpx-own: every box at the pixel count of step 0, the photo untouched
REGIMES: Tuple[str, ...] = ('1to1', 'fixedpx-own')
ROTATION: str = 'rot'                  # the upright photo turned by 90 / 180 / 270, the finder told 0
TABLE_ROTATION: str = 'pre'            # the cost table's rotation mode: the finder is told the true turn (told nothing, most learned matchers find no photo)
RIGHT_FLOOR: float = 0.9               # the cost table takes a step only where at least this share of the photos is right
CRITERION: str = 'ncc+centre32'       # the accuracy criterion (LocalizationAccuracy.CRITERIA): NCC >= the found line and the centre within the tolerance
#: (head, regime, line) the points leave out: the lgsift 1:1 tiled rows were measured before a fix of the repo and not rerun
STALE: Tuple[Tuple[str, str, str], ...] = (('lgsift', '1to1', 'tiled'),)
NET_COLS: Dict[str, str] = {'gpu_net': 'gpu_net_gb', 'host_net': 'host_net_gb'}
METRICS: Tuple[str, ...] = ('time', 'gpu_net', 'host_net', f'accuracy:{CRITERION}')
#: regime -> (x tick label of step k, x axis label): fixed size shrinks the box by 2^k, 1:1 grows the image to 896 x 2^k px
HEAD_X: Dict[str, Tuple[Callable[[int], str], str]] = {
    'fixedpx-own': (lambda k: f'{2 ** k}×', 'shrink of the box to 896 px (×)'), '1to1': (lambda k: f'{896 * 2 ** k}', 'box side = image side the matcher took (px)')}
REASON_SHORT: Dict[str, str] = {'mem': 'mem', 'index32': 'index32', 'time': 'time', 'slide': 'slide', 'cap': 'cap', 'error': 'error', 'read': 'read'}
#: the meaning of each stop tag written at a line's end (`pred` is a `mem` whose box was not tried: the host memory was predicted over the cap)
REASON_TEXT: Dict[str, str] = {
    'mem': f'next box over the memory cap (GPU {GPU_CAP_GB:g} GB a process, or its read over host {HOST_CAP_GB:g} GB)',
    'pred': f'host memory predicted over {HOST_CAP_GB:g} GB, next box not tried', 'index32': 'next tensor over PyTorch\'s 32-bit indexing',
    'slide': 'next box larger than the slide', 'time': f'step over {STEP_TIME_STOP_S:g} s of t_arm, larger boxes not run', 'cap': 'next box over the pixel cap',
    'error': 'the step failed with an error', 'read': 'the next box could not be read'}


def method_of(spec: str) -> str:
    """The head of an arm or a matcher spec (`sift:magsac-ncc-stop` -> `sift`)."""
    return spec.split(':')[0]


def load(units: Path) -> pd.DataFrame:
    """Every unit's steps.csv in one table (a unit without rows adds nothing), typed: `kind censor error ncc_view line rotation` as str ('' for empty), `success refined
    clipped` as bool, `rot_true rot_angle` as numbers; `regime` = the `mode` column, `uid` = the photo's own name; the time stop applied."""
    paths: List[Path] = sorted(units.glob('*/steps.csv'))
    if not paths:
        raise SystemExit(f'no unit under {units}')
    frames: List[pd.DataFrame] = [d for d in (pd.read_csv(p, low_memory=False) for p in paths) if len(d)]
    if not frames:
        raise SystemExit(f'no unit under {units} has a step row')
    df: pd.DataFrame = pd.concat(frames, ignore_index=True)
    c: str
    for c in ('kind', 'censor', 'error', 'ncc_view', 'line', 'rotation'):
        df[c] = df[c].fillna('').astype(str)
    for c in ('success', 'refined', 'clipped'):
        df[c] = df[c].astype(str).str.lower().eq('true')
    df['rot_true'] = pd.to_numeric(df['rot_true'])
    df['rot_angle'] = pd.to_numeric(df['rot_angle'])
    df['regime'] = df['mode']
    df['uid'] = df['slide'].str.replace(',', '_', regex=False) + '_' + df['index'].astype(str)
    return apply_time_stop(df)


def apply_time_stop(df: pd.DataFrame) -> pd.DataFrame:
    """The time stop (STEP_TIME_STOP_S) applied to every unit as it is read, whether or not the run applied it: for each photo and arm (arm, regime, rotation) the rows after
    the first measured step whose `t_arm` is over the limit are dropped, and that step is kept with the censor `time`. A failed step (a size limit, `error`, `read`) is not
    that step."""
    t_arm: pd.Series = pd.to_numeric(df['t_arm'], errors='coerce')
    over: pd.Series = (t_arm > STEP_TIME_STOP_S) & ~df['censor'].isin([*SIZE_LIMITS, 'error', 'read'])
    keys: List[str] = ['uid', 'arm', 'mode', 'rotation']
    key_cols: List[pd.Series] = [df[c].fillna('') for c in keys]
    order: pd.Index = df.assign(_k=pd.to_numeric(df['k'])).sort_values([*keys, '_k'], kind='stable').index        # the file order within a step is kept (a stable sort)
    before: pd.Series = over.astype(int).loc[order].groupby([c.loc[order] for c in key_cols]).cumsum().reindex(df.index) - over.astype(int)      # the over-limit steps before a row
    df = df[before == 0].copy()
    df.loc[over[df.index], 'censor'] = 'time'
    return df


def line_rows(d: pd.DataFrame, line: str) -> pd.DataFrame:
    """The rows of one memory line: `stop` = everything but the tiled steps, `tiled` = everything but the stop row (the whole box that did not fit)."""
    return d[d['line'] != ('tiled' if line == 'stop' else 'stop')]


def arm_lines(d: pd.DataFrame) -> List[str]:
    """The lines an arm has: `stop`, and `tiled` where a step ran tiled."""
    return ['stop', 'tiled'] if bool((d['line'] == 'tiled').any()) else ['stop']


def is_accuracy(metric: str) -> bool:
    return metric.startswith('accuracy')


def criterion_of(metric: str) -> Criterion:
    """`accuracy:<criterion>` -> the criterion."""
    return CRITERIA[metric.split(':', 1)[1]]


def step_value(m: pd.DataFrame, metric: str) -> pd.Series:
    """The y of each step `k` from the rows `m` (column `y`): the criterion's `agg` of the step's photos (the AUCs), else its mean or median."""
    if is_accuracy(metric):
        c: Criterion = criterion_of(metric)
        if c.agg is not None:
            return m.groupby('k')['y'].agg(c.agg)
        if c.stat == 'mean':
            return m.groupby('k')['y'].mean()
    return m.groupby('k')['y'].median()


def metric_values(m: pd.DataFrame, metric: str) -> pd.Series:
    """One number for each measured row of a head: right (1 / 0), the seconds of the step, or a net memory peak. Not positive or missing values of a log metric are dropped by
    the caller."""
    if is_accuracy(metric):
        return criterion_of(metric).row(m)
    if metric == 'time':
        return pd.to_numeric(m['t_arm'], errors='coerce')
    return pd.to_numeric(m[NET_COLS[metric]], errors='coerce')


def metric_rows(h: pd.DataFrame, line: str, metric: str) -> pd.DataFrame:
    """The measured rows of one head's line with the metric in column `y` (log metrics keep their positive values)."""
    rows: pd.DataFrame = line_rows(h, line)
    m: pd.DataFrame = rows[rows['kind'] != ''].copy()
    m['y'] = metric_values(m, metric)
    return m[m['y'].notna() & ((m['y'] > 0) if not is_accuracy(metric) else True)]


def stop_label(rows: pd.DataFrame) -> str:
    """Why the photos' last rows of a line ended it: the commonest reason with how many photos (`pred` = predicted host memory over the cap, otherwise the censor); blank when
    the line ran to its last step (`kmax`) or ended no other way."""
    last: pd.DataFrame = rows.sort_values('k', kind='stable').groupby('uid').tail(1)
    bad: pd.DataFrame = last[~last['censor'].isin(['', 'kmax'])]
    if bad.empty:
        return ''
    why: pd.Series = pd.Series(['pred' if (c == 'mem' and str(e).startswith('predicted host')) else REASON_SHORT.get(c, c) for c, e in zip(bad['censor'], bad['error'])])
    return f'{why.value_counts().index[0]} {int(why.value_counts().iloc[0])}/{len(last)}'


def plot_head_arms(r: pd.DataFrame) -> List[str]:
    """The arms of PLOT_HEADS found in `r`, in PLOT_HEADS order."""
    found: List[str] = list(dict.fromkeys(r['arm']))
    return [a for p in PLOT_HEADS for a in found if method_of(a) == p]


def ran_for_all(rows: pd.DataFrame, k: int) -> bool:
    """Whether a line ran step `k` for every photo and was not stopped on the way: every photo of `rows` (one arm's rows of one line, one rotation mode) has a measured row
    (`kind` not empty) at `k`, and no row of step `k` or earlier carries a censor (`kmax`, the end of the ladder, is no stop)."""
    upto: pd.DataFrame = rows[rows['k'] <= k]
    if bool((~upto['censor'].isin(['', 'kmax'])).any()):
        return False
    measured: pd.DataFrame = rows[(rows['k'] == k) & (rows['kind'] != '')]
    return measured['uid'].nunique() == rows['uid'].nunique()


def points(df: pd.DataFrame, rotation: str = ROTATION) -> pd.DataFrame:
    """The numbers the figures draw, one row a (head, arm, regime, line, k, metric): value = step_value of the rows of that step (the median of t_arm / the net GPU / the net
    host peak, the share right), n = the photos of that step; the rows of `rotation` only; STALE lines left out. Columns head, arm, regime, line, k, metric ('time' | 'gpu_net' |
    'host_net' | 'right'), value, n, stop (the line's stop_label, on every row of the line)."""
    d: pd.DataFrame = df[df['rotation'] == rotation]
    rows: List[Dict[str, object]] = []
    regime: str
    for regime in REGIMES:
        r: pd.DataFrame = d[d['regime'] == regime]
        arm: str
        for arm in plot_head_arms(r):
            h: pd.DataFrame = r[r['arm'] == arm]
            head: str = method_of(arm)
            line: str
            for line in arm_lines(h):
                if (head, regime, line) in STALE:
                    continue
                stop: str = stop_label(line_rows(h, line))
                metric: str
                for metric in METRICS:
                    m: pd.DataFrame = metric_rows(h, line, metric)
                    if m.empty:
                        continue
                    v: pd.Series = step_value(m, metric)
                    n: pd.Series = m.groupby('k').size()
                    k: int
                    rows += [{'head': head, 'arm': arm, 'regime': regime, 'line': line, 'k': int(k), 'metric': 'right' if is_accuracy(metric) else metric,
                              'value': float(v[k]), 'n': int(n[k]), 'stop': stop} for k in v.index]
    return pd.DataFrame(rows)
