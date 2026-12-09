"""The stage 3 rows of the lines of a table file (`core/screening.py` columns), on the photos of each line's sample: every photo's answer and every row of its stage 3
output, read once with the checks done once. Found = the photo is in the line's `Found.rank` (the dataset's found rule): the same set the counts use."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from ExpAndVisualization.core.screening import SAMPLES, Found, Key, Line, Population, line_found, measure, read_lines
from ExpAndVisualization.core.slides.homographies import answer_rows

ANSWER_COLUMNS: Tuple[str, ...] = ('index', 'rank', 'confidence', 'x0', 'y0')
OUTPUT_COLUMNS: Tuple[str, ...] = ('index', 'rank', 'confidence', 'crop_w0', 'crop_h0', 't_s')
CASCADE_COLUMN: str = 'list_pass'        # the output column of a two-list stage 3 (1 or 2): read when the output has it


@dataclass(frozen=True)
class LineRows:
    key: str                     # the line's `stage3` label (unique in the table file)
    line: Line
    photos: Set[Key]             # the photos of the line's sample (SAMPLES[line.sample] of its dataset's population)
    found: Set[Key]              # set(Found.rank) & photos
    answers: pd.DataFrame        # one row a photo of `photos` with an answer (answer_rows): slide, ANSWER_COLUMNS, found (bool)
    outputs: pd.DataFrame        # EVERY row of the output files for the photos of `photos` (error rows too, rank NaN there: the rows time_of reads):
                                 # slide, OUTPUT_COLUMNS, and CASCADE_COLUMN when the output has it


def of_photos(table: pd.DataFrame, slide: str, photos: Set[Key]) -> pd.DataFrame:
    """The rows of `table` (a column `index` = the photo) that belong to a photo of `photos` of `slide`."""
    keep: List[bool] = [(slide, int(i)) in photos for i in table['index']]
    return table[keep]


def read_line(line: Line, photos: Set[Key]) -> LineRows:
    """The answers and the output rows of one line on `photos`; stops where a photo has answers in two stage 3 directories or has two answer rows, or where the
    output files of the line do not all have (or all lack) CASCADE_COLUMN."""
    s2: str
    f: Found
    s2, f = line_found(line)
    owner: Dict[Key, Path] = {}                           # photo -> the stage 3 dir its answer came from
    a_parts: List[pd.DataFrame] = []
    o_parts: List[pd.DataFrame] = []
    layouts: Set[bool] = set()                            # whether an output file has CASCADE_COLUMN
    slide: str
    stage3: Path
    for slide, stage3 in f.stage3_dirs:
        a: pd.DataFrame = answer_rows(pd.read_csv(stage3 / f'answer_{f.stage3_name}.csv'))
        o: pd.DataFrame = pd.read_csv(stage3 / f'output_{f.stage3_name}.csv')
        keys: Set[Key] = {(slide, int(i)) for i in a['index']}
        twice: List[Key] = sorted(k for k in keys if k in owner)
        if twice:
            raise SystemExit(f'{line.stage3}: photos {twice[:5]} have answers in {owner[twice[0]]} and {stage3}: one photo, one stage 3 directory')
        owner.update({k: stage3 for k in keys})
        layouts.add(CASCADE_COLUMN in o.columns)
        cols_o: List[str] = list(OUTPUT_COLUMNS) + ([CASCADE_COLUMN] if CASCADE_COLUMN in o.columns else [])
        a = a[list(ANSWER_COLUMNS)].assign(slide=slide)
        o = o[cols_o].assign(slide=slide)
        a_parts.append(of_photos(a, slide, photos))
        o_parts.append(of_photos(o, slide, photos))
    if len(layouts) > 1:
        raise SystemExit(f'{line.stage3}: some output files have {CASCADE_COLUMN} and some do not: one stage 3, one output layout')
    answers: pd.DataFrame = pd.concat(a_parts, ignore_index=True)
    answers['index'] = answers['index'].astype(int)
    answers['found'] = [(s, int(i)) in f.rank for s, i in zip(answers['slide'], answers['index'])]
    outputs: pd.DataFrame = pd.concat(o_parts, ignore_index=True)
    outputs['index'] = outputs['index'].astype(int)
    if answers.duplicated(['slide', 'index']).any():
        raise SystemExit(f'{line.stage3}: a photo has two answer rows')
    return LineRows(line.stage3, line, photos, set(f.rank) & photos, answers, outputs)


def read_all(table: Path, keys_needed: Tuple[str, ...]) -> Tuple[pd.DataFrame, Dict[str, Population], Dict[str, LineRows]]:
    """The counts of the table file (`measure`) and the rows of every line. Stops before reading any row when the `stage3` keys are not unique or a key of
    `keys_needed` is not a line; stops after reading when a line's found photos differ in number from its `found` in the counts."""
    lines: List[Line] = read_lines(table)
    keys: List[str] = [ln.stage3 for ln in lines]
    dup: List[str] = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise SystemExit(f'{table}: the stage3 keys {dup} are not unique')
    missing: List[str] = [k for k in keys_needed if k not in keys]
    if missing:
        raise SystemExit(f'{table}: the lines {missing} are not in the table file (it has {keys})')
    long: pd.DataFrame
    pops: Dict[str, Population]
    long, pops = measure(table)
    rows: Dict[str, LineRows] = {}
    ln: Line
    for ln in lines:
        photos: Set[Key] = SAMPLES[ln.sample](pops[ln.dataset])
        rows[ln.stage3] = read_line(ln, photos)
        want: int = int(long.loc[long['stage3'] == ln.stage3, 'found'].iloc[0])
        if len(rows[ln.stage3].found) != want:
            raise SystemExit(f'{ln.stage3}: {len(rows[ln.stage3].found)} found photos in the rows, {want} in the counts')
    return long, pops, rows
