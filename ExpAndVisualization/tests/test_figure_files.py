"""The report draws first and deletes after: `remove_stale_figures` removes only the old figures a run did not write again, and nothing when it is not called."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from locascope.core.FigureFile import figure_snapshot, remove_stale_figures
from ExpAndVisualization.tests.harness import Checks

OLD_TIME: float = 1_000_000_000.0           # an mtime clearly before any write of this test


def put(path: Path, mtime: float) -> None:
    path.write_bytes(b'x')
    os.utime(path, (mtime, mtime))


def stale_checks(ck: Checks) -> None:
    with tempfile.TemporaryDirectory() as d:
        folder: Path = Path(d)
        put(folder / 'a.png', OLD_TIME)
        put(folder / 'c.png', OLD_TIME)
        put(folder / 'notes.tsv', OLD_TIME)
        before: Dict[Path, float] = figure_snapshot(folder)
        ck.ok(sorted(p.name for p in before) == ['a.png', 'c.png'], 'snapshot: the figures only')
        ck.ok(sorted(p.name for p in folder.iterdir()) == ['a.png', 'c.png', 'notes.tsv'], 'snapshot: deletes nothing (a run that fails half way keeps the old figures)')
        (folder / 'b.pdf').write_bytes(b'x')                    # a new figure
        (folder / 'a.png').write_bytes(b'y')                    # an old figure written again
        removed: List[Path] = remove_stale_figures(folder, before)
        ck.ok([p.name for p in removed] == ['c.png'], f'removed only the figure not written again ({[p.name for p in removed]})')
        ck.ok(sorted(p.name for p in folder.iterdir()) == ['a.png', 'b.pdf', 'notes.tsv'], 'the rewritten, the new and the non-figure files stay')


def main() -> int:
    ck: Checks = Checks('figure_files')
    stale_checks(ck)
    rc: int = ck.finish()
    print('ALL PASS' if rc == 0 else f'FAILED (exit {rc})', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
