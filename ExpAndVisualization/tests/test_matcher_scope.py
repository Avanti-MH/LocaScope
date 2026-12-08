"""Test: the matcher scope's steps (matcher_scope/steps.py) reproduce the scope run's own report tables kept in results/matcher_scope/input/report: the median step time of
every (regime, step, line, arm) of step_time_rot.tsv and the share right of every (arm, regime, step) of by_angle.tsv (the rot angles summed). Reads the copied
steps.csv files only; no GPU."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pandas as pd

from ExpAndVisualization.matcher_scope.report import INPUT
from ExpAndVisualization.matcher_scope.steps import PLOT_HEADS, ROTATION, STALE, load, method_of, points
from ExpAndVisualization.tests.harness import Checks

N_PHOTOS: int = 55
TIME_REL_TOL: float = 1e-3        # the report stores four significant digits
SHARE_TOL: float = 1e-9


def check_time(ck: Checks, pts: pd.DataFrame, report: Path) -> None:
    """Every row of step_time_rot.tsv of a PLOT_HEADS matcher has the same point (median, photos) in `pts`; a (regime, step, line, arm) the report lists twice is skipped and printed."""
    ref: pd.DataFrame = pd.read_csv(report / 'step_time_rot.tsv', sep='\t', keep_default_na=False)
    times: pd.DataFrame = pts[pts['metric'] == 'time']
    dup: pd.Series = ref.duplicated(['regime', 'k', 'line', 'arm'], keep=False)
    if dup.any():
        print(f'skipped (listed twice in step_time_rot.tsv): {ref[dup][["regime", "k", "line", "arm"]].drop_duplicates().to_dict("records")}', flush=True)
    bad: List[str] = []
    n_checked: int = 0
    i: int
    r: pd.Series
    for i, r in ref[~dup].iterrows():
        if method_of(str(r["arm"])) not in PLOT_HEADS or (method_of(str(r["arm"])), str(r["regime"]), str(r["line"])) in STALE:
            continue
        hit: pd.DataFrame = times[(times['arm'] == r['arm']) & (times['regime'] == r['regime']) & (times['line'] == r['line']) & (times['k'] == int(r['k']))]
        want: float = float(r['t_arm_med'])
        if len(hit) != 1 or abs(float(hit.iloc[0]['value']) - want) > TIME_REL_TOL * max(1.0, want) or int(hit.iloc[0]['n']) != int(r['n']):
            bad.append(f'{r["arm"]} {r["regime"]} {r["line"]} k{r["k"]}')
        n_checked += 1
    ck.ok(n_checked > 0 and not bad, f'step time: {n_checked} points equal the report (differing: {bad})')


def check_right(ck: Checks, pts: pd.DataFrame, report: Path) -> None:
    """The share right of the rot angles of by_angle.tsv summed over (arm, regime, step) equals the `right` points of the stop line."""
    ang: pd.DataFrame = pd.read_csv(report / 'by_angle.tsv', sep='\t')
    ang = ang[ang['mode'].str.startswith(ROTATION)]
    tot: pd.DataFrame = ang.groupby(['arm', 'regime', 'k'], as_index=False)[['right', 'n']].sum()
    rights: pd.DataFrame = pts[(pts['metric'] == 'right') & (pts['line'] == 'stop')]
    bad: List[str] = []
    n_checked: int = 0
    i: int
    r: pd.Series
    for i, r in tot.iterrows():
        hit: pd.DataFrame = rights[(rights['arm'] == r['arm']) & (rights['regime'] == r['regime']) & (rights['k'] == int(r['k']))]
        if len(hit) != 1:
            if len(hit) == 0:
                continue
            bad.append(f'{r["arm"]} {r["regime"]} k{r["k"]}: {len(hit)} points')
            continue
        n_checked += 1
        if abs(float(hit.iloc[0]['value']) - float(r['right']) / float(r['n'])) > SHARE_TOL or int(hit.iloc[0]['n']) != int(r['n']):
            bad.append(f'{r["arm"]} {r["regime"]} k{r["k"]}')
    ck.ok(n_checked > 0 and not bad, f'share right: {n_checked} points equal the report (differing: {bad})')


def main() -> int:
    ck: Checks = Checks('matcher_scope')
    df: pd.DataFrame = load(INPUT / 'units')
    ck.ok(len(df['uid'].unique()) == N_PHOTOS, f'{len(df["uid"].unique())} photos, expected {N_PHOTOS}')
    pts: pd.DataFrame = points(df)
    ck.ok(not pts.empty and set(pts['metric']) <= {'time', 'gpu_net', 'host_net', 'right'}, 'points: the four metrics')
    ck.ok(not ((pts['head'] == 'lgsift') & (pts['regime'] == '1to1') & (pts['line'] == 'tiled')).any(), 'points: the stale lgsift 1:1 tiled line is left out')
    check_time(ck, pts, INPUT / 'report')
    check_right(ck, pts, INPUT / 'report')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
