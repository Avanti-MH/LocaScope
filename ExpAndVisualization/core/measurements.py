"""Numbers measured outside the cache, as files a person or a measuring job writes under results/measurements/ (one tab-separated file a measure): the seconds a
photo on one GPU + one CPU with the map built (`pc_timing`, measured on the PC) and the map size a slide (`map_size`). A line of a table file gets a measure's values
when the file has a row whose keys equal the line's own `s2` (and `s3`) prefixes, as written in the table file; no file, or no row: the values stay empty and the
layouts write TODO. Never computed here.

Files (a header line, `note` free text):
    pc_timing.tsv   s2  s3  pc_s_photo  pc_map_build_s  note
    map_size.tsv    s2  map_mb_slide  note
`s2`, `s3` are copied from the table file as written there."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from ExpAndVisualization.core.paths import RESULTS

MEASURE_ROOT: Path = RESULTS / 'measurements'


@dataclass(frozen=True)
class Measure:
    file: str                          # under MEASURE_ROOT
    keys: Tuple[str, ...]              # columns that must equal the line's own columns of the same name (s2, s3 as in the table file)
    values: Tuple[str, ...]            # numeric columns copied to the long table


MEASURES: Dict[str, Measure] = {
    'pc_timing': Measure('pc_timing.tsv', ('s2', 's3'), ('pc_s_photo', 'pc_map_build_s')),
    'map_size': Measure('map_size.tsv', ('s2',), ('map_mb_slide',))}


def attach(long: pd.DataFrame, name: str) -> pd.DataFrame:
    """`long` with the values of measure `name` (NaN where the file or its row is missing; two rows for one line stop)."""
    spec: Measure = MEASURES[name]
    out: pd.DataFrame = long.copy()
    value: str
    for value in spec.values:
        out[value] = float('nan')
    path: Path = MEASURE_ROOT / spec.file
    if not path.is_file():
        return out
    table: pd.DataFrame = pd.read_csv(path, sep='\t', dtype={k: str for k in spec.keys}).fillna({k: '' for k in spec.keys})
    i: int
    for i in range(len(out)):
        hit: pd.Series = pd.Series(True, index=table.index)
        key: str
        for key in spec.keys:
            hit &= table[key] == str(out.iloc[i][key])
        rows: pd.DataFrame = table[hit]
        if len(rows) > 1:
            raise SystemExit(f'{path}: {len(rows)} rows for the line {out.iloc[i]["row"]!r} | {out.iloc[i]["col"]!r} (keys {list(spec.keys)})')
        if len(rows):
            for value in spec.values:
                out.iloc[i, out.columns.get_loc(value)] = float(rows.iloc[0][value])
    return out
