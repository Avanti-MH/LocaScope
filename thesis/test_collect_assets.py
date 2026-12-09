"""Test: the thesis asset collector on a fake source tree (table copy, both figure formats, stale file of the other format, duplicate dest, missing source), and the real manifest against the .tex files
(every dest is used, nothing refers outside `thesis/`). No GPU, no result file."""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from typing import List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_assets import MANIFEST, THESIS, Asset, collect, read_manifest  # noqa: E402


class Checks:
    """Counts the checks of one test and prints each as PASS / FAIL."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.n: int = 0
        self.failed: int = 0

    def ok(self, cond: bool, what: str) -> None:
        self.n += 1
        self.failed += 0 if cond else 1
        print(f'{"PASS" if cond else "FAIL"}  {self.name}: {what}', flush=True)

    def finish(self) -> int:
        print(f'{self.name}: {self.n - self.failed} of {self.n} checks passed')
        return 1 if self.failed else 0

NOT_YET_USED: Set[str] = set()      # manifest entries not yet placed in a .tex file


def fake_tree(ck: Checks) -> None:
    """A source tree in a temporary directory: one table, one figure in both formats, one figure in .png only, one asset without a source."""
    with tempfile.TemporaryDirectory() as tmp:
        repo: Path = Path(tmp) / 'repo'
        thesis: Path = Path(tmp) / 'thesis'
        (repo / 'res').mkdir(parents=True)
        (repo / 'res' / 't.tex').write_text('table')
        (repo / 'res' / 'a.pdf').write_text('pdf')
        (repo / 'res' / 'a.png').write_text('png')
        (repo / 'res' / 'b.png').write_text('png')
        (thesis / 'figures').mkdir(parents=True)
        (thesis / 'figures' / 'b.pdf').write_text('stale')
        assets: List[Asset] = [Asset('tables/t.tex', 'res/t.tex'), Asset('figures/a', 'res/a'), Asset('figures/b', 'res/b'), Asset('figures/c', 'res/c')]
        written: List[Path]
        missing: List[str]
        written, missing = collect(assets, repo, thesis)
        ck.ok((thesis / 'tables' / 't.tex').read_text() == 'table', 'a table is copied')
        ck.ok((thesis / 'figures' / 'a.pdf').exists() and (thesis / 'figures' / 'a.png').exists(), 'a figure is copied in both formats')
        ck.ok((thesis / 'figures' / 'b.png').exists() and not (thesis / 'figures' / 'b.pdf').exists(), 'the stale file of the other format is removed')
        ck.ok(missing == ['missing: figures/c <- res/c'], f'a missing source is recorded ({missing})')
        ck.ok(len(written) == 4, f'four files written ({len(written)})')
        manifest: Path = Path(tmp) / 'dup.tsv'
        manifest.write_text('# c\n\nfigures/a\tres/a\nfigures/a\tres/b\n')
        raised: bool = False
        try:
            read_manifest(manifest)
        except ValueError:
            raised = True
        ck.ok(raised, 'a dest listed twice is an error')


def real_manifest(ck: Checks) -> None:
    """Every dest of `assets.tsv` appears in a section (the whole path, or its directory and its name); `main.tex` and the sections name no path above `thesis/`."""
    tex_files: List[Path] = sorted(THESIS.glob('sections/*.tex')) + [THESIS / 'main.tex']
    code: str = '\n'.join(line for f in tex_files for line in f.read_text().splitlines() if not line.lstrip().startswith('%'))
    asset: Asset
    for asset in read_manifest(MANIFEST):
        directory: str
        name: str
        directory, name = asset.dest.rsplit('/', 1)
        stem: str = name[:-len('.tex')] if name.endswith('.tex') else name
        used: bool = asset.dest in code or (directory in code and re.search(r'(?<![\w])' + re.escape(stem) + r'(?![\w])', code) is not None)
        ck.ok(used or asset.dest in NOT_YET_USED, f'{asset.dest} is used by a .tex file')
    ck.ok('../' not in code, 'no .tex file refers to a path above thesis/')


def main() -> int:
    ck: Checks = Checks('collect_assets')
    fake_tree(ck)
    real_manifest(ck)
    rc: int = ck.finish()
    print('ALL PASS' if rc == 0 else f'FAILED (exit {rc})')
    return rc


if __name__ == '__main__':
    sys.exit(main())
