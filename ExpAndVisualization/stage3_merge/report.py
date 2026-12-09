"""Stage 3 read scale, box merging and Cascaded Lists on one stage 2 list, on the photos of the screening list: the counts (core/screening.measure, layout `readscale`)
and the diagnostics of DIAGNOSTICS (box sizes, how far the answer moves with the read scale, time against found, the two lists). Reads the RealTest / ExpRealTest caches
only; the lines are tables/lines.tsv (the one place their cache names are written).
    python -m ExpAndVisualization.stage3_merge.report     -> results/stage3_merge/{counts/{long.tsv,table.md,table_<layout>.tex},<diagnostic>.tsv,box_size|answer_move|time_found.(png|pdf),table.md,run.json}"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
from locascope.core.FigureFile import figure_snapshot, remove_stale_figures

from ExpAndVisualization.core.paths import report_root
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.screen_layouts import render
from ExpAndVisualization.core.screening import FOUND_NCC, Population
from ExpAndVisualization.core.table_render import Cells, markdown
from ExpAndVisualization.stage3_merge.diagnostics import answer_move, box_size, cascade_lists, time_found, with_cascade
from ExpAndVisualization.stage3_merge.figures import answer_move_figure, box_size_figure, time_found_figure
from ExpAndVisualization.stage3_merge.rows import LineRows, read_all

LINES: Path = Path(__file__).parent / 'tables' / 'lines.tsv'
OUT: Path = report_root('stage3_merge')
COUNT_LAYOUTS: Tuple[str, ...] = ('readscale', 'long', 'time')
TITLE: str = 'stage 3: read scale, box merging, Cascaded Lists'
BOX_UNIT: str = 'windows x2'                     # the line whose smallest checked crop of a photo is that photo's single-window area
BOX_LINES: Tuple[str, ...] = ('seed x1', 'seed x2', 'nms x2', 'g1c4 x2')
BOX_EDGES: Tuple[float, float] = (1.5, 5.0)      # area ratio: <= 1.5 one window, <= 5 two to five, above more
MOVE_PAIRS: Tuple[Tuple[str, str], ...] = (('windows x1', 'windows x2'), ('windows x2', 'windows x4'), ('seed x1', 'seed x2'))
PER_PHOTO_SUFFIX: str = '_photos'                # the file stem of a diagnostic's per-photo table


@dataclass(frozen=True)
class Reads:
    long: pd.DataFrame
    rows: Dict[str, LineRows]


@dataclass(frozen=True)
class Diagnostic:
    keys: Tuple[str, ...]                                                     # the line keys it reads (checked before any row is read); () = every line
    make: Callable[[Reads], Dict[str, pd.DataFrame]]                          # file stem -> its table
    draw: Optional[Callable[[Dict[str, pd.DataFrame], Path], Path]]           # the figure from those tables (None: a table only)


DIAGNOSTICS: Dict[str, Diagnostic] = {}
register(DIAGNOSTICS, 'box_size')(Diagnostic((BOX_UNIT,) + BOX_LINES,
                                             lambda r: {'box_size': box_size(r.rows, BOX_UNIT, BOX_LINES, BOX_EDGES)},
                                             lambda t, out: box_size_figure(t['box_size'], out)))
register(DIAGNOSTICS, 'answer_move')(Diagnostic(tuple(k for p in MOVE_PAIRS for k in p),
                                                lambda r: dict(zip(('answer_move_photos', 'answer_move'), answer_move(r.rows, MOVE_PAIRS))),
                                                lambda t, out: answer_move_figure(t['answer_move_photos'], t['answer_move'], out)))
register(DIAGNOSTICS, 'time_found')(Diagnostic((), lambda r: {'time_found': time_found(r.rows, r.long)}, lambda t, out: time_found_figure(t['time_found'], out)))
register(DIAGNOSTICS, 'cascade_lists')(Diagnostic((), lambda r: {'cascade_lists': cascade_lists(r.rows)}, None))


def frame_cells(df: pd.DataFrame) -> Cells:
    """A frame as table_render cells: floats '{:.4g}', the rest str."""
    rows: List[List[str]] = [[f'{v:.4g}' if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False, name=None)]
    return Cells([str(c) for c in df.columns], rows)


def cache_notes(long: pd.DataFrame) -> List[str]:
    """When the lines are read from more than one cache: a sentence per cache naming its lines, and that their stage 3 seconds were timed in separate runs."""
    caches: Dict[str, List[str]] = {str(c): [str(s) for s in g['stage3']] for c, g in long.groupby('cache', sort=False)}
    if len(caches) < 2:
        return []
    note: str = ('The lines come from separate runs: ' + '; '.join(f'{", ".join(names)} from {cache}' for cache, names in caches.items())
                 + '. Their stage 3 seconds were timed in different jobs (the worker count may differ), so they are side by side, not one measurement.')
    return [note, '']


def main() -> int:
    """Every diagnostic, always all of them (so the stale-figure removal at the end is safe)."""
    needed: Tuple[str, ...] = tuple(dict.fromkeys(k for d in DIAGNOSTICS.values() for k in d.keys))
    long: pd.DataFrame
    pops: Dict[str, Population]
    rows: Dict[str, LineRows]
    long, pops, rows = read_all(LINES, needed)
    OUT.mkdir(parents=True, exist_ok=True)
    before: Dict[Path, float] = figure_snapshot(OUT)
    reads: Reads = Reads(long, rows)
    tables: Dict[str, pd.DataFrame] = {}
    name: str
    d: Diagnostic
    for name, d in DIAGNOSTICS.items():
        made: Dict[str, pd.DataFrame] = d.make(reads)
        stem: str
        fr: pd.DataFrame
        for stem, fr in made.items():
            fr.to_csv(OUT / f'{stem}.tsv', sep='\t', index=False, float_format='%.6g')
        tables.update(made)
        if d.draw is not None:
            d.draw(made, OUT)
    render(with_cascade(long, tables['cascade_lists']), pops, COUNT_LAYOUTS, OUT / 'counts', TITLE)
    md: List[str] = [f'# {TITLE}', '', f'Lines: {LINES.name}; photos: the screening list; found = NCC >= {FOUND_NCC}; box sizes relative to line {BOX_UNIT!r}.', ''] + cache_notes(long)
    for stem, fr in tables.items():
        if stem.endswith(PER_PHOTO_SUFFIX):
            continue                                     # a row a photo: in its .tsv, not in table.md
        md += [f'## {stem}', ''] + markdown(frame_cells(fr)) + ['']
    (OUT / 'table.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)
    (OUT / 'run.json').write_text(json.dumps({'lines': LINES.read_text().splitlines(), 'box_unit': BOX_UNIT, 'box_lines': BOX_LINES, 'box_edges': BOX_EDGES,
                                              'move_pairs': MOVE_PAIRS, 'count_layouts': COUNT_LAYOUTS}, indent=1))
    stale: List[Path] = remove_stale_figures(OUT, before)
    print(f'stage3_merge: {len(stale)} stale figures removed', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
