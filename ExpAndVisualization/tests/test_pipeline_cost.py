"""Test: the found-against-cost report of whole pipelines (`domaingap_analysis/common/pipeline_cost.py`): the real table file passes and broken ones stop, the lines of a
role as screening reads them, where an arm sits on the candidates axis, the state of a role, and which panel draws an arm. No cache is read (the cache search is replaced),
no GPU."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd

from ExpAndVisualization.core import screening
from ExpAndVisualization.core.paths import TEST_OUT
from ExpAndVisualization.core.screening import DEFAULT_S1, Line
from ExpAndVisualization.domaingap_analysis.S_phasetiles import PIPELINE_TABLE
from ExpAndVisualization.domaingap_analysis.common import pipeline_cost
from ExpAndVisualization.tests.harness import Checks

OUT: Path = TEST_OUT / 'pipeline_cost'


def stops(ck: Checks, t: pd.DataFrame, name: str, what: str) -> None:
    """Check that reading the table `t`, written as `name` under OUT, stops (SystemExit)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path: Path = OUT / name
    t.to_csv(path, sep='\t', index=False)
    stopped: bool = False
    try:
        pipeline_cost.read_table(path)
    except SystemExit:
        stopped = True
    ck.ok(stopped, what)


def table_errors(ck: Checks, t: pd.DataFrame) -> None:
    """Broken copies of the real table: each stops."""
    first_arm: str = str(t['arm'].iloc[0])
    stops(ck, pd.concat([t, t.iloc[[0]]]), 'twice.tsv', 'a role twice in an arm stops')
    ink: pd.DataFrame = t.copy()
    ink.loc[ink.index[0], 'ink'] = 'fm:uni2-cls_avg' if ink['ink'].iloc[0] != 'fm:uni2-cls_avg' else 'sig:grey'
    stops(ck, ink, 'ink.tsv', 'an arm whose lines have two inks stops')
    timed: pd.DataFrame = t.copy()
    timed.loc[timed.index[timed['role'] == 'cost'][0], 'timed_on'] = 'laptop'
    stops(ck, timed, 'timed.tsv', 'a cost line timed on a node outside TIMED_ON stops')
    stops(ck, t[~((t['arm'] == first_arm) & (t['role'] == 'found'))], 'no_found.tsv', 'an arm without a found line stops')


def lines_by_role(ck: Checks, t: pd.DataFrame) -> None:
    """`role_lines` gives screening the arm's columns and the role's sample (the cache search replaced: no cache is read)."""
    real: Callable[..., Tuple[str, bool]] = screening.find_cache
    screening.find_cache = lambda *args: ('X', True)
    try:
        role: str
        for role in pipeline_cost.ROLES:
            rows: pd.DataFrame = t[t['role'] == role]
            lines: List[Line] = pipeline_cost.role_lines(t, role, 'test')
            ck.ok(len(lines) == len(rows), f'{role}: a line a row ({len(lines)} of {len(rows)})')
            ck.ok(all(ln.sample == pipeline_cost.ROLES[role].sample and ln.col == role and ln.dataset == 'ki67' for ln in lines), f'{role}: sample, col and dataset')
            same: bool = all((ln.row, ln.stage3, ln.s2, ln.s3, ln.s1, ln.seg, ln.pending, ln.ranked)
                             == (r['arm'], r['list'], r['s2'], r['s3'], r['s1'] or DEFAULT_S1, r['seg'], r['pending'], r['ranked'] == 'yes')
                             for ln, (_, r) in zip(lines, rows.iterrows()))
            ck.ok(same, f'{role}: arm, list, entry prefixes, seg, pending and ranked are the table\'s')
    finally:
        screening.find_cache = real


def arm_row(**values: Any) -> pd.Series:
    """A hand-made line of `measure_arms`: found and cost complete, a ranked arm of the main figure timed on nano4, `values` over it."""
    base: Dict[str, Any] = {'arm': 'a', 'figures': 'main', 'ranked': 'yes', 'found.missing': False, 'found.ran': 729, 'found.needed': 729, 'cost.missing': False,
                            'cost.ran': 729, 'cost.needed': 729, 'cost.windows_checked': 5.0, 'cost.windows_expected': 40.0, 'cost.timed_on': 'nano4'}
    return pd.Series({**base, **values})


def cells_and_panels(ck: Checks) -> None:
    ck.close(pipeline_cost.x_candidates(arm_row()), 5.0, 0.0, 'a ranked arm is at the candidates checked')
    ck.close(pipeline_cost.x_candidates(arm_row(ranked='no')), 40.0, 0.0, 'a scan is at the expected candidates')
    ck.ok(pipeline_cost.state(arm_row(), 'all') == 'none', 'state: none (no line of the role)')
    ck.ok(pipeline_cost.state(arm_row(**{'found.missing': float('nan')}), 'found') == 'none', 'state: none (the role\'s columns are empty)')
    ck.ok(pipeline_cost.state(arm_row(**{'found.missing': True}), 'found') == 'todo', 'state: todo')
    ck.ok(pipeline_cost.state(arm_row(**{'found.ran': 16}), 'found') == 'partial', 'state: partial')
    ck.ok(pipeline_cost.state(arm_row(), 'found') == 'ok', 'state: ok')
    ck.ok(pipeline_cost.drawn(arm_row(), 'main', 'candidates') and pipeline_cost.drawn(arm_row(), 'main', 'seconds'), 'a complete nano4 arm is in both panels')
    pc: pd.Series = arm_row(**{'cost.timed_on': 'PC'})
    ck.ok(pipeline_cost.drawn(pc, 'main', 'candidates') and not pipeline_cost.drawn(pc, 'main', 'seconds'), 'an arm timed on the PC is in the candidates panel only')
    ck.ok(not pipeline_cost.drawn(arm_row(), 'ablation', 'candidates'), 'a figure that does not list the arm does not draw it')
    ck.ok(not pipeline_cost.drawn(arm_row(**{'cost.ran': 16}), 'main', 'candidates'), 'a partial arm is not drawn')


def main() -> int:
    ck: Checks = Checks('pipeline_cost')
    t: pd.DataFrame = pipeline_cost.read_table(PIPELINE_TABLE)
    ck.ok(len(t) > 0, f'{PIPELINE_TABLE.name} passes ({t["arm"].nunique()} arms, {len(t)} lines)')
    table_errors(ck, t)
    lines_by_role(ck, t)
    cells_and_panels(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
