"""Fills the tables of the story from the results: every table of a markdown file is a block between two HTML comments, and everything
between them is owned by this program.

    <!-- table: <experiment>/<table name> | stage3=<label> | layout=<name> | rows=<row label>[,<row label>...] | cols=<col>[,<col>...] -->
    ...the table...
    <!-- /table -->

<experiment>/<table name> is results/<experiment>/<table name>/long.tsv (written by core/screening.py). `stage3` picks the stage 3
section; `layout` (optional, default long) picks a renderer of screening.LAYOUTS; `rows` / `cols` (optional) keep the lines whose `row` /
`col` label is listed (exact; omitted: all); the rows come in the order of the `rows` list, else of long.tsv.
The table is the renderer of core/screening.py (the one of table.md). A block whose long.tsv is missing, or whose filter keeps nothing,
stops the run with the block named. Every other byte of the file stays; the file is replaced atomically; a second run changes nothing.

Usage (a compute node; never the login node):  python fill_tables.py <markdown file> <results root>
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

from ExpAndVisualization.core import screening   # the renderer; one owner

OPEN: re.Pattern[str] = re.compile(r'^<!-- table: (?P<spec>.*) -->\s*$')
CLOSE: str = '<!-- /table -->'
FILTER_COLUMNS: Dict[str, str] = {'rows': 'row', 'cols': 'col'}              # block key -> long.tsv column it keeps by exact label


@dataclass(frozen=True)
class Block:
    """One marked block: the table it shows (<experiment>/<table name>), the stage 3 label and the optional label filters."""
    spec: str
    table: str
    stage3: str
    layout: str                                # a key of screening.LAYOUTS
    keep: Dict[str, List[str]]                 # long.tsv column -> the labels kept, in the order the block lists them


def parse_block(spec: str) -> Block:
    """The block described by the text of its opening comment (after `table: `)."""
    parts: List[str] = [p.strip() for p in spec.split(' | ')]
    keep: Dict[str, List[str]] = {}
    stage3: str = ''
    layout: str = 'long'
    p: str
    for p in parts[1:]:
        key, _, value = p.partition('=')
        if key == 'stage3':
            stage3 = value
        elif key == 'layout':
            layout = value
        elif key in FILTER_COLUMNS:
            keep[FILTER_COLUMNS[key]] = value.split(',')
        else:
            raise SystemExit(f'block {spec!r}: unknown key {key!r} (known: stage3, layout, {", ".join(FILTER_COLUMNS)})')
    if not stage3:
        raise SystemExit(f'block {spec!r}: stage3=<label> is missing')
    if layout not in screening.LAYOUTS:
        raise SystemExit(f'block {spec!r}: unknown layout {layout!r} (known: {", ".join(screening.LAYOUTS)})')
    return Block(spec, parts[0], stage3, layout, keep)


def render(block: Block, root: Path, pop: screening.Population) -> List[str]:
    """The table lines of `block`, read from <root>/<experiment>/<table name>/long.tsv."""
    path: Path = root / block.table / 'long.tsv'
    if not path.is_file():
        raise SystemExit(f'block {block.spec!r}: {path} does not exist')
    long: pd.DataFrame = pd.read_csv(path, sep='\t', dtype={'row': str, 'col': str, 'stage3': str})
    long = long[long['stage3'] == block.stage3]
    column: str
    labels: List[str]
    for column, labels in block.keep.items():
        long = long[long[column].isin(labels)]
        if column == 'row':                    # the rows come in the block's list order (stable: long.tsv order inside a row)
            order: Dict[str, int] = {label: i for i, label in enumerate(labels)}
            long = long.sort_values(column, key=lambda s: s.map(order), kind='stable')
    if long.empty:
        raise SystemExit(f'block {block.spec!r}: no line of {path} matches the filters')
    return screening.LAYOUTS[block.layout](long, pop)


def fill(text: str, root: Path, pop: screening.Population, report: Callable[[str], None]) -> str:
    """`text` with the inside of every marked block replaced by its table."""
    lines: List[str] = text.splitlines(keepends=True)
    out: List[str] = []
    i: int = 0
    while i < len(lines):
        out.append(lines[i])
        m: Optional[re.Match[str]] = OPEN.match(lines[i].rstrip('\r\n'))
        i += 1
        if m is None:
            continue
        end: int = next((j for j in range(i, len(lines)) if lines[j].rstrip('\r\n') == CLOSE), -1)
        if end < 0:
            raise SystemExit(f'block {m["spec"]!r}: no closing {CLOSE}')
        table: List[str] = render(parse_block(m['spec']), root, pop)
        out += [t + '\n' for t in table]
        report(f'filled {m["spec"]}: {len(table)} lines')
        i = end
    return ''.join(out)


def main() -> int:
    story: Path = Path(sys.argv[1])
    root: Path = Path(sys.argv[2])
    pop: screening.Population = screening.population()
    text: str = story.read_bytes().decode('utf-8')
    new: str = fill(text, root, pop, lambda s: print(s, flush=True))
    tmp: Path = story.with_name(story.name + '.tmp')
    tmp.write_bytes(new.encode('utf-8'))
    os.replace(tmp, story)
    return 0


if __name__ == '__main__':
    sys.exit(main())
