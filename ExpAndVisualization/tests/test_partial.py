"""Test: the reports from partial data (`core/availability.py`, `core.figures.append_note`): the groups, the tables and figures narrowed, the text, the exit codes and the red
note under a PNG (no GPU, no slide, no score file)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import FrozenSet, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

from ExpAndVisualization.core.availability import (Availability, Groups, Lack, availability_of, enough, narrow_figure, narrow_table, note_lines, partial_head,   # noqa: E402
                                                   resolve_groups, table_needs, worst_rc)
from ExpAndVisualization.core.card.tables import TABLE_WHOLE, TableSpec                                                                                       # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec, append_note                                                                                          # noqa: E402
from ExpAndVisualization.core.paths import TEST_OUT                                                                                                           # noqa: E402
from ExpAndVisualization.core.registry import register                                                                                                        # noqa: E402
from ExpAndVisualization.tests.harness import Checks                                                                                                          # noqa: E402

WHOLE_KEY: str = 'test-partial-whole'          # a table key of this test only: registered as `whole`


def raises(features: List[str], declared: Groups) -> bool:
    try:
        resolve_groups(features, declared)
    except ValueError:
        return True
    return False


def groups_checks(ck: Checks) -> None:
    ck.ok(resolve_groups(['a', 'b'], ()) == (('a', ('a',)), ('b', ('b',))), 'resolve_groups: by default a feature is a group of its own')
    ck.ok(resolve_groups(['a', 'b', 'c'], (('g', ('b', 'c')),)) == (('g', ('b', 'c')), ('a', ('a',))), 'resolve_groups: the declared groups first, the rest after')
    ck.ok(raises(['a', 'b'], (('g', ('a',)), ('h', ('a',)))), 'resolve_groups: a feature in two groups raises')
    ck.ok(raises(['a'], (('g', ('z',)),)), 'resolve_groups: a group with a feature the experiment has not raises')
    four: Groups = resolve_groups(['a1', 'a2', 'b', 'c', 'd'], (('A', ('a1', 'a2')),))
    av: Availability = availability_of(four, [Lack('a1', 'no score file x', 'score file')])
    ck.ok(av.dropped == ('A',) and av.dropped_features == frozenset(('a1', 'a2')), 'availability_of: one lacking feature drops its whole group')
    ck.ok(enough(av) and len(av.kept) == 3, 'enough: 3 groups left')
    ck.ok(not enough(availability_of(four, [Lack('a1', 'x', 'x'), Lack('b', 'x', 'x')])), 'enough: false with 2 groups left')
    ck.ok(enough(availability_of(resolve_groups(['a', 'b'], ()), [])), 'enough: a complete experiment of 2 groups is fine')


def narrow_checks(ck: Checks) -> None:
    register(TABLE_WHOLE, WHOLE_KEY)(True)
    groups: Groups = resolve_groups(['f:a', 'f:b', 'f:c', 'f:d'], ())
    full: Availability = availability_of(groups, [])
    part: Availability = availability_of(groups, [Lack('f:a', 'no score file x', 'score file')])
    paired: TableSpec = TableSpec('paired', 'realistic', pair=('f:a|m|s', 'f:b|m|s'))
    rank: TableSpec = TableSpec('rank', 'realistic')
    whole: TableSpec = TableSpec(WHOLE_KEY, 'realistic', features=('f:a', 'f:b'))
    listed: TableSpec = TableSpec('rank', 'realistic', features=('f:a', 'f:b'))
    ck.ok(table_needs(paired) == frozenset(('f:a', 'f:b')) and narrow_table(paired, part) is None, 'narrow_table: a paired table that names a dropped feature is skipped')
    ck.ok(narrow_table(rank, part) is rank, 'narrow_table: a table of rows is returned as it is')
    ck.ok(narrow_table(whole, part) is None, 'narrow_table: a whole table with a dropped feature in `features` is skipped')
    narrowed: Optional[TableSpec] = narrow_table(listed, part)
    ck.ok(narrowed is not None and narrowed.features == ('f:b',), 'narrow_table: another table has its `features` narrowed')
    ck.ok(narrow_table(paired, full) is paired and narrow_table(whole, full) is whole and narrow_table(listed, full) is listed, 'narrow_table: complete data, the same object')
    figure: FigureSpec = FigureSpec('arms_by_source', 'realistic', rows=('f:a|*', 'f:b|*', 'f:*'), cells=(('f:a', 'f:b'), ('f:a',)), pairs=(('f:a', 'f:b'), ('f:c', 'f:d')),
                                    marked=('f:a', 'f:c'), features=('f:a', 'f:d'))
    got: FigureSpec = narrow_figure(figure, frozenset(('f:a',)))
    ck.ok(got.rows == ('f:b|*', 'f:*') and got.cells == (('f:b',),) and got.pairs == (('f:c', 'f:d'),) and got.marked == ('f:c',) and got.features == ('f:d',),
          'narrow_figure: rows, cells, pairs, marked and features filtered, a wildcard pattern kept')
    ck.ok(narrow_figure(figure, frozenset()) is figure, 'narrow_figure: nothing dropped, the same object')


def text_checks(ck: Checks) -> None:
    groups: Groups = resolve_groups(['x1', 'x2', 'b', 'c', 'd'], (('RPV2', ('x1', 'x2')),))
    av: Availability = availability_of(groups, [Lack('x1', 'no score file p', 'score file'), Lack('x1', 'no score file q', 'score file'),
                                                Lack('x1', 'its score files have no source photo:raw', 'source photo:raw'),
                                                Lack('x2', 'its score files have no source photo:raw', 'source photo:raw')])
    note: str = '\n'.join(note_lines(av, {}))
    skipped: List[Tuple[str, FrozenSet[str]]] = [('paired [realistic]', frozenset(('x1', 'b')))]
    head: str = partial_head(av, skipped, {})
    ck.ok('PARTIAL DATA' in note and 'RPV2' in note and '2 score files' in note and note.count('source photo:raw') == 1 and note.isascii(),
          'note_lines: names the group, counts its files, lists a source once, ASCII')
    ck.ok('PARTIAL REPORT' in head and 'MISSING RPV2' in head and 'SKIPPED `paired [realistic]`: needs RPV2' in head and head.isascii(),
          'partial_head: names the group and the skipped table, ASCII')
    ck.ok(worst_rc(0, 3) == 3 and worst_rc(3, 1) == 1 and worst_rc(1, 3) == 1 and worst_rc(3, 0) == 3 and worst_rc(2, 1) == 2, 'worst_rc: 0 < 3 < any other')


def note_checks(ck: Checks) -> None:
    out: Path = TEST_OUT / 'partial'
    out.mkdir(parents=True, exist_ok=True)
    path: Path = out / 'note.png'
    fig: plt.Figure
    ax: plt.Axes
    fig, ax = plt.subplots(figsize=(2.0, 1.0), dpi=100)
    ax.plot([0, 1], [1, 0])
    fig.savefig(path, dpi=100)
    plt.close(fig)
    before: bytes = path.read_bytes()
    old: np.ndarray = plt.imread(path).copy()
    append_note(path, [])
    ck.ok(path.read_bytes() == before, 'append_note: no lines, the file\'s bytes are unchanged')
    append_note(path, ['PARTIAL DATA: one line'])
    new: np.ndarray = plt.imread(path)
    ck.ok(new.shape[1] == old.shape[1] and new.shape[0] > old.shape[0], f'append_note: the width is unchanged, the height grows ({old.shape[:2]} -> {new.shape[:2]})')
    top: np.ndarray = new[:old.shape[0], :old.shape[1], :3]
    ck.ok(top.shape == old[:, :, :3].shape and np.array_equal(top, old[:, :, :3]), f'append_note: the top {old.shape[0]} rows are the old pixels')


def main() -> int:
    ck: Checks = Checks('partial')
    groups_checks(ck)
    narrow_checks(ck)
    text_checks(ck)
    note_checks(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
