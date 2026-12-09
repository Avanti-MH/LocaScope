"""The thesis's figures and tables: `assets.tsv` lists, per file the thesis uses, the reviewed result file it comes from (a row is
added once the result has been looked at and accepted); `python thesis/collect_assets.py` copies them into `thesis/`, so the
.tex files refer to nothing outside `thesis/`. Only files under `thesis/` are written or removed; the sources are only read."""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple

THESIS: Path = Path(os.path.dirname(os.path.abspath(__file__)))       # LocaScope/thesis
REPO: Path = THESIS.parent                                            # LocaScope/
sys.path.insert(0, str(REPO))                                         # run as a script from anywhere: locascope is importable

from locascope.core.FigureFile import FIGURE_SUFFIXES, figure_files  # noqa: E402
MANIFEST: Path = THESIS / 'assets.tsv'
TABLE_SUFFIX: str = '.tex'


@dataclass(frozen=True)
class Asset:
    """One thesis file: `dest` relative to `thesis/`, `source` relative to `REPO` (a figure without suffix, a table with `.tex`)."""
    dest: str
    source: str


def read_manifest(path: Path) -> List[Asset]:
    """The rows of the manifest (tab separated; empty lines and lines starting with '#' are skipped); a dest listed twice is an error."""
    assets: List[Asset] = []
    seen: Set[str] = set()
    line: str
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        dest: str
        source: str
        dest, source = line.split('\t')
        if dest in seen:
            raise ValueError(f'{path}: dest listed twice: {dest}')
        seen.add(dest)
        assets.append(Asset(dest, source))
    return assets


def copy_file(src: Path, dst: Path) -> Path:
    """Copies `src` to `dst` (made directories, overwritten file); returns `dst`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def collect(assets: List[Asset], repo: Path = REPO, thesis: Path = THESIS) -> Tuple[List[Path], List[str]]:
    """Copies every asset into `thesis`; returns (the files written, one 'missing: <dest> <- <source>' line per asset whose source is not there).
    A figure is copied in each format it exists in; a file of the same stem in a format the source lacks is removed from `thesis`, so LaTeX never finds a stale one."""
    written: List[Path] = []
    missing: List[str] = []
    asset: Asset
    for asset in assets:
        src: Path = repo / asset.source
        dst: Path = thesis / asset.dest
        if asset.dest.endswith(TABLE_SUFFIX):
            if src.is_file():
                written.append(copy_file(src, dst))
            else:
                missing.append(f'missing: {asset.dest} <- {asset.source}')
            continue
        found: List[Path] = figure_files(src.parent, src.name)
        if not found:
            missing.append(f'missing: {asset.dest} <- {asset.source}')
            continue
        suffix: str
        for suffix in FIGURE_SUFFIXES:
            if suffix not in {f.suffix for f in found}:
                dst.with_name(dst.name + suffix).unlink(missing_ok=True)
        f: Path
        for f in found:
            written.append(copy_file(f, dst.with_name(dst.name + f.suffix)))
    return written, missing


def main() -> int:
    """Collects the assets of `MANIFEST` and prints what was written and what is missing; exit 1 when something is missing."""
    written: List[Path]
    missing: List[str]
    written, missing = collect(read_manifest(MANIFEST))
    w: Path
    for w in written:
        print(f'wrote {w.relative_to(THESIS)}')
    m: str
    for m in missing:
        print(m)
    if missing:
        print('FAILED (exit 1)')
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
