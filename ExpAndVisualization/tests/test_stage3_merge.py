"""Test: stage3_merge on the real cache (read only) and on synthetic rows: the lines file, the box groups, the answer move, the time split, the two lists."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.paths import TEST_OUT
from ExpAndVisualization.core.screen_layouts import render
from ExpAndVisualization.core.screening import Key, Line, Population, read_lines
from ExpAndVisualization.stage3_merge.diagnostics import BOX_GROUPS, OUTCOMES, answer_move, box_group, cascade_lists, time_found, with_cascade
from ExpAndVisualization.stage3_merge.report import DIAGNOSTICS, LINES
from ExpAndVisualization.stage3_merge.rows import LineRows, read_all
from ExpAndVisualization.tests.harness import Checks

OUT: Path = TEST_OUT / 'stage3_merge'
NEEDED: int = 729                                  # the photos of the screening list
TIME_TOL: float = 1e-6
SYN_PHOTOS: Set[Key] = {('s', 1), ('s', 2), ('s', 3), ('s', 4)}


def synthetic_line(key: str, answered: List[Tuple[int, bool, float, float]]) -> LineRows:
    """A LineRows on SYN_PHOTOS whose answers are `answered` = (photo, found, x0, y0); the confidence is 0.9 where found, else 0.3; no output rows."""
    line: Line = Line(key, '', key, '', '', '', '', '', 'screen', 'hest', 'ki67', '', True, False)
    answers: pd.DataFrame = pd.DataFrame({'slide': 's', 'index': [a[0] for a in answered], 'rank': 1.0, 'confidence': [0.9 if a[1] else 0.3 for a in answered],
                                          'x0': [a[2] for a in answered], 'y0': [a[3] for a in answered], 'found': [a[1] for a in answered]})
    found: Set[Key] = {('s', a[0]) for a in answered if a[1]}
    return LineRows(key, line, SYN_PHOTOS, found, answers, pd.DataFrame())


def main() -> int:
    ck: Checks = Checks('stage3_merge')
    # 1. the lines file: read_lines works; the stage3 keys are unique; every key of every DIAGNOSTICS entry is a line
    lines: List[Line] = read_lines(LINES)
    keys: List[str] = [ln.stage3 for ln in lines]
    ck.ok(len(keys) > 0 and len(set(keys)) == len(keys), f'the lines file has {len(keys)} lines with unique stage3 keys')
    wanted: List[str] = sorted({k for d in DIAGNOSTICS.values() for k in d.keys} - set(keys))
    ck.ok(not wanted, f'every key a diagnostic reads is a line (not: {wanted})')
    # 2. the box groups
    got: List[str] = [str(g) for g in box_group(np.array([1.0, 1.5, 1.51, 5.0, 5.01]), (1.5, 5.0))]
    ck.ok(got == [BOX_GROUPS[0], BOX_GROUPS[0], BOX_GROUPS[1], BOX_GROUPS[1], BOX_GROUPS[2]], f'box_group at the edges: {got}')
    # 3. a synthetic answer move: the first line finds 1 at (0, 0) and 2; the second finds 1 at (3, 4) and 3; nobody finds 4
    first: LineRows = synthetic_line('first', [(1, True, 0.0, 0.0), (2, True, 9.0, 9.0), (3, False, 0.0, 0.0)])
    second: LineRows = synthetic_line('second', [(1, True, 3.0, 4.0), (3, True, 7.0, 7.0), (4, False, 0.0, 0.0)])
    photos: pd.DataFrame
    summary: pd.DataFrame
    photos, summary = answer_move({'first': first, 'second': second}, (('first', 'second'),))
    s: pd.Series = summary.iloc[0]
    ck.ok((int(s['n_both']), int(s['n_only_first']), int(s['n_only_second']), int(s['n_neither'])) == (1, 1, 1, 1),
          f'answer_move counts both/only first/only second/neither: {(s["n_both"], s["n_only_first"], s["n_only_second"], s["n_neither"])}')
    ck.close(float(s['dist_median']), 5.0, 1e-12, 'answer_move: the distance of (0, 0) and (3, 4)')
    ck.close(float(s['share_dist0']), 0.0, 1e-12, 'answer_move: no answer stays in place')
    ck.close(float(s['mcnemar_p']), 1.0, 1e-12, 'answer_move: McNemar of 1 against 1')
    ck.ok(len(photos) == 2, f'answer_move: the photos both lines answered: {len(photos)}')
    # 4. real: the counts and the rows of every line
    long: pd.DataFrame
    pops: Dict[str, Population]
    rows: Dict[str, LineRows]
    long, pops, rows = read_all(LINES, tuple(sorted({k for d in DIAGNOSTICS.values() for k in d.keys})))
    ck.ok(bool((long['needed'] == NEEDED).all()), f'every line needs {NEEDED} photos: {sorted(set(long["needed"]))}')
    # 5. real: the parts of the time add up
    tf: pd.DataFrame = time_found(rows, long)
    parts: np.ndarray = sum(tf[f't_{k}_s'].to_numpy(dtype=float) for k in OUTCOMES)
    ck.ok(bool(np.all(np.abs(parts - tf['t_stage3_s'].to_numpy(dtype=float)) <= TIME_TOL * np.maximum(1.0, tf['t_stage3_s'].to_numpy(dtype=float)))),
          'time_found: the parts add up to the stage 3 seconds of every line')
    ck.ok(bool((sum(tf[f'n_{k}'] for k in OUTCOMES) == tf['photos_timed']).all()), 'time_found: the outcomes count every timed photo')
    # 6. real: the two lists
    cascade: pd.DataFrame = cascade_lists(rows)
    two_lists: List[str] = [k for k, r in rows.items() if r.line.row == 'Cascaded Lists']
    ck.ok(sorted(cascade['line']) == sorted(two_lists), f'cascade_lists has exactly the Cascaded Lists lines: {sorted(cascade["line"])}')
    c: pd.Series
    for _, c in cascade.iterrows():
        ck.ok(int(c['found_first_list']) + int(c['found_second_list']) == int(c['found']), f'{c["line"]}: found = found in the first list + found in the second')
        ck.ok(int(c['second_list_photos']) >= int(c['found_second_list']), f'{c["line"]}: the second list found no more photos than it ran')
        ck.ok(int(c['second_list_photos']) + int(c['found_first_list']) == int(c['photos']),
              f'{c["line"]}: second list photos {int(c["second_list_photos"])} + found by the first list {int(c["found_first_list"])} vs photos {int(c["photos"])}')
    # 7. the readscale layout
    render(with_cascade(long, cascade), pops, ['readscale'], OUT, 'test')
    tex: List[str] = (OUT / 'table_readscale.tex').read_text().splitlines()
    ck.ok(tex[0] == r'\begin{tabular}{llrrrrr}', f'table_readscale.tex starts with {tex[0]}')
    body: List[str] = tex[tex.index(r'\midrule') + 1:tex.index(r'\bottomrule')]
    ck.ok(len(body) == len(keys) and all(f'/{NEEDED}' in b for b in body), f'every data line has /{NEEDED} ({len(body)} lines)')
    plain: List[str] = [b for b, ln in zip(body, lines) if ln.row != 'Cascaded Lists']
    ck.ok(all(b.split(' & ')[-1].strip().startswith('---') for b in plain), 'the lines that are not two-list have a dash in the last column')
    k: str
    for k in keys:
        r: pd.Series = long[long['stage3'] == k].iloc[0]
        print(f'{k}: found {int(r["found"])}/{int(r["needed"])}, stage 3 {float(r["t_stage3_s"]):.2f} s/photo', flush=True)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
