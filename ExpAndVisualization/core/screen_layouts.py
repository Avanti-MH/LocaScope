"""The layouts of a screening table: each turns the long table (core/screening.LONG_COLUMNS, plus any measured columns) into cells; `render` writes long.tsv,
table.md (every layout asked, in order) and table_<layout>.tex (booktabs, core/table_render). A cell is TODO where the line's entry is missing (pending) or a
measured value is not there, '—' where the number does not exist for the line (no rank).
    python -m ExpAndVisualization.core.screen_layouts <table.tsv> <out dir> [layout,...]      (a compute node)"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from ExpAndVisualization.core import screening
from ExpAndVisualization.core.screening import DATASETS, FOUND_NCC, KS, PARTS, SAMPLES, TEXT_COLUMNS, Population, measure
from ExpAndVisualization.core.table_render import Cells, markdown, tex

TODO: str = 'TODO'
DASH: str = '—'
#: found rule -> how a note under a table says it
FOUND_TEXT: Dict[str, str] = {'ncc': f'NCC >= {FOUND_NCC}',
                              'ncc+centre32': f'NCC >= {FOUND_NCC} and the centre within {screening.CHECKLIST_TOL_PX:g} px of the confirmed place'}
if set(FOUND_TEXT) != set(screening.FOUND_RULES):
    raise ValueError(f'screen_layouts: FOUND_TEXT {sorted(FOUND_TEXT)} and FOUND_RULES {sorted(screening.FOUND_RULES)} name different rules')
#: sample -> how a note under a table says which photos it counts
SAMPLE_TEXT: Dict[str, str] = {'screen': 'the screening list', 'full': 'every photo'}
if set(SAMPLE_TEXT) != set(SAMPLES):
    raise ValueError(f'screen_layouts: SAMPLE_TEXT {sorted(SAMPLE_TEXT)} and SAMPLES {sorted(SAMPLES)} name different samples')


def pct(v: float) -> str:
    """A fraction as a percent with one decimal (the one number format of every layout)."""
    return f'{100 * v:.1f}'


def method(r: pd.Series) -> str:
    """The row label, or 'row, col' when the column label is not empty."""
    return str(r['row']) if not str(r['col']) else f'{r["row"]}, {r["col"]}'


def todo_or(r: pd.Series, text: Callable[[], str]) -> str:
    """TODO when the line is missing, else `text()`."""
    return TODO if r['missing'] else text()


def number(r: pd.Series, key: str, fmt: Callable[[float], str]) -> str:
    """`fmt` of the number `key` of the line; TODO when the line is missing, a dash when the number does not exist (NaN)."""
    return todo_or(r, lambda: DASH if pd.isna(r[key]) else fmt(float(r[key])))


def measured(r: pd.Series, key: str, fmt: Callable[[float], str]) -> str:
    """`fmt` of an externally measured number (core/measurements); TODO when the line is missing or the measure is not there (no column, or NaN)."""
    return TODO if r['missing'] or key not in r.index or pd.isna(r[key]) else fmt(float(r[key]))


def found(r: pd.Series, key: str) -> str:
    """A found rate (a fraction column of the long table) as a percent."""
    return todo_or(r, lambda: DASH if pd.isna(r[key]) else pct(float(r[key])))


def found_of_needed(r: pd.Series) -> str:
    """'<found>/<needed>'; TODO for a missing line."""
    return todo_or(r, lambda: f"{int(r['found'])}/{int(r['needed'])}")


def found_interval(r: pd.Series) -> str:
    """'<rate %> [<lo95 %>, <hi95 %>]'; TODO for a missing line, a dash where the rate does not exist."""
    return todo_or(r, lambda: DASH if pd.isna(r['rate']) else f"{pct(r['rate'])} [{pct(r['lo95'])}, {pct(r['hi95'])}]")


def extra(r: pd.Series, key: str, fmt: Callable[[float], str]) -> str:
    """A column only some lines have (joined by a report, e.g. second_list_photos): TODO for a missing line, a dash where the table or the line has no value."""
    return TODO if r['missing'] else DASH if key not in r.index or pd.isna(r[key]) else fmt(float(r[key]))


def ranks(r: pd.Series) -> List[str]:
    """R@K of every K in KS (of the line's sample); a dash each when the line has no stage 2 rank (a missing line is still TODO)."""
    if not r['missing'] and not r['ranked']:
        return [DASH for _ in KS]
    return [found(r, f'R@{k}') for k in KS]


def rank_heads() -> List[str]:
    return [f'R@{k} (%)' for k in KS]


def long_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Row', 'Column', 'Stage 3', 'Dataset', 'Sample', 'Found', 'Found (%) [95%]'] + rank_heads() + ['Status']
    rows: List[List[str]] = []
    r: pd.Series
    for _, r in long.iterrows():
        rows.append([str(r['row']), str(r['col']), str(r['stage3']), str(r['dataset']), str(r['sample']),
                     found_of_needed(r), found_interval(r)] + ranks(r)
                    + [f'pending: {r["pending"]}' if r['missing'] else ''])
    return head, rows


def time_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Row', 'Column', 'Stage 3', 'Stage 1 s', 'Stage 2 search s', 'Map build s/slide', 'Stage 3 s', 'Stage 3 1 worker s', 'Total s',
                       'Total 1 worker s', 'Windows checked', 'Photos timed']
    rows: List[List[str]] = []
    r: pd.Series
    for _, r in long.iterrows():
        rows.append([str(r['row']), str(r['col']), str(r['stage3']), number(r, 't_stage1_s', '{:.2f}'.format), number(r, 't_stage2_search_s', '{:.2f}'.format),
                     number(r, 't_map_build_s', '{:.1f}'.format), number(r, 't_stage3_s', '{:.2f}'.format), number(r, 't_stage3_serial_s', '{:.2f}'.format),
                     number(r, 't_total_s', '{:.2f}'.format), number(r, 't_total_serial_s', '{:.2f}'.format), number(r, 'windows_checked', '{:.1f}'.format),
                     number(r, 'timed_photos', lambda v: f'{int(v)}')])
    return head, rows


def found_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Method', 'Found (%)'] + rank_heads()
    return head, [[method(r), found(r, 'rate')] + ranks(r) for _, r in long.iterrows()]


#: the metrics of a variants / grid cell: (header suffix, long column, whether it is a rank)
GRID_METRICS: Tuple[Tuple[str, str, bool], ...] = (('found', 'rate', False),) + tuple((f'R@{k}', f'R@{k}', True) for k in KS)
#: the R@K a grid shows in the .tex (table.md shows every K)
TEX_GRID_KS: Tuple[int, ...] = (1, 10)


def grid_cell(r: pd.Series, key: str, is_rank: bool) -> str:
    """The plain text of one grid cell: TODO for a missing line, a dash where the number does not exist or the line has no rank."""
    if r['missing']:
        return TODO
    if pd.isna(r[key]) or (is_rank and not r['ranked']):
        return DASH
    return pct(float(r[key]))


def grid_metrics(for_tex: bool) -> Tuple[Tuple[str, str, bool], ...]:
    """The metrics a grid col shows: all of GRID_METRICS in table.md, the found rate and the R@K of TEX_GRID_KS in the .tex."""
    return tuple(m for m in GRID_METRICS if not for_tex or m[0] == 'found' or int(m[0].split('@')[1]) in TEX_GRID_KS)


def shown_parts(long: pd.DataFrame) -> Tuple[str, ...]:
    """The parts of PARTS that at least one row of the table has, in PARTS' order (a table of no R variant has no R column)."""
    have: Set[str] = {p for s in long['parts'] for p in str(s).split(',') if p}
    return tuple(p for p in PARTS if p in have)


def no_mid(long: pd.DataFrame) -> int:
    """No centred column."""
    return 0


def parts_mid(long: pd.DataFrame) -> int:
    """A centred column a part the table shows."""
    return len(shown_parts(long))


def grid_cells(long: pd.DataFrame, with_parts: bool, for_tex: bool = False) -> Cells:
    """A line a row (in the order of `long`), then per col (in the order of `long`) the found rate and R@K (`grid_metrics`); with `with_parts` a check / cross a part of
    `shown_parts` (a dash for a row with none: an FM) after the row label. The best of each metric column over the lines that have the number is bold (every tie). For the
    .tex the header is two-level: the col name over its metrics ('Found (%)', 'R@K (%)'), the parts under 'Loss terms'."""
    rows: List[str] = list(dict.fromkeys(long['row']))
    cols: List[str] = list(dict.fromkeys(long['col']))
    metrics: Tuple[Tuple[str, str, bool], ...] = grid_metrics(for_tex)
    cell: Dict[Tuple[str, str], pd.Series] = {(str(r['row']), str(r['col'])): r for _, r in long.iterrows()}
    parts: Tuple[str, ...] = shown_parts(long) if with_parts else ()
    head: List[str] = ['Feature'] + list(parts)
    groups: List[Tuple[str, int]] = []
    if for_tex:
        head += [f'{"Found" if name == "found" else name} (%)' for _ in cols for name, _, _ in metrics]
        groups = [('', 1)] + ([('Loss terms', len(parts))] if parts else []) + [(c, len(metrics)) for c in cols]
    else:
        head += [f'{c} {name}' for c in cols for name, _, _ in metrics]
    best: Dict[Tuple[str, str], float] = {}
    c: str
    key: str
    is_rank: bool
    for c in cols:
        for _, key, is_rank in metrics:
            seen: List[float] = [round(100 * float(cell[(r, c)][key]), 1) for r in rows
                                 if (r, c) in cell and not cell[(r, c)]['missing'] and not pd.isna(cell[(r, c)][key]) and not (is_rank and not cell[(r, c)]['ranked'])]
            best[(c, key)] = max(seen) if seen else float('nan')
    out: List[List[str]] = []
    row: str
    for row in rows:
        row_parts: List[str] = [p for p in str(long[long['row'] == row]['parts'].iloc[0]).split(',') if p]
        cells: List[str] = [row] + [DASH if not row_parts else '✓' if p in row_parts else '✗' for p in parts]
        for c in cols:
            for _, key, is_rank in metrics:
                if (row, c) not in cell:
                    cells.append(DASH)
                    continue
                r1: pd.Series = cell[(row, c)]
                text: str = grid_cell(r1, key, is_rank)
                top: bool = text not in (TODO, DASH) and round(100 * float(r1[key]), 1) == best[(c, key)]
                cells.append(f'**{text}**' if top else text)
        out.append(cells)
    return Cells(head, out, groups)


def routes_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Route', 'Found (%)', 's/photo', 'Map MB/slide']
    return head, [[method(r), found(r, 'rate'), number(r, 't_total_s', '{:.2f}'.format), measured(r, 'map_mb_slide', '{:.1f}'.format)]
                  for _, r in long.iterrows()]


def main_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Method', 'Found (%)'] + rank_heads() + ['s/photo', 'Map build s/slide']
    return head, [[method(r), found(r, 'rate')] + ranks(r) + [measured(r, 'pc_s_photo', '{:.2f}'.format), measured(r, 'pc_map_build_s', '{:.1f}'.format)]
                  for _, r in long.iterrows()]


def stage3_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Stage 3', 'Found (%)', 'Stage 3 s/photo', 'Stage 3 s/photo (1 worker)', 'Windows checked']
    return head, [[str(r['row']), found(r, 'rate'), number(r, 't_stage3_s', '{:.2f}'.format), number(r, 't_stage3_serial_s', '{:.2f}'.format),
                   number(r, 'windows_checked', '{:.1f}'.format)] for _, r in long.iterrows()]


def size_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['Model', 'Found (%)'] + rank_heads() + ['s/photo', 'WinViT parameters', 'Map MB/slide']
    return head, [[method(r), found(r, 'rate')] + ranks(r)
                  + [number(r, 't_total_s', '{:.2f}'.format), measured(r, 'params', lambda v: f'{v / 1e6:.1f} M'), measured(r, 'map_mb_slide', '{:.1f}'.format)]
                  for _, r in long.iterrows()]


def readscale_cells(long: pd.DataFrame) -> Cells:
    head: List[str] = ['List', 'Read', 'Found', 'Found (%) [95%]', 'Stage 3 s/photo', 'Candidates checked', 'Second list (photos)']
    return head, [[str(r['row']), str(r['col']), found_of_needed(r), found_interval(r), number(r, 't_stage3_s', '{:.2f}'.format),
                   number(r, 'windows_checked', '{:.1f}'.format), extra(r, 'second_list_photos', lambda v: f'{int(v)}')] for _, r in long.iterrows()]


@dataclass(frozen=True)
class LayoutSpec:
    cells: Callable[[pd.DataFrame], Cells]
    text_cols: int                     # leading columns aligned left
    mid_cols: Callable[[pd.DataFrame], int] = no_mid      # then the centred columns (the R / P / V marks the table has); the rest right
    tex_cells: Optional[Callable[[pd.DataFrame], Cells]] = None      # the cells of the .tex when they differ from table.md's


LAYOUTS: Dict[str, LayoutSpec] = {
    'long': LayoutSpec(long_cells, 5), 'time': LayoutSpec(time_cells, 3), 'found': LayoutSpec(found_cells, 1),
    'variants': LayoutSpec(partial(grid_cells, with_parts=True), 1, parts_mid, partial(grid_cells, with_parts=True, for_tex=True)),
    'grid': LayoutSpec(partial(grid_cells, with_parts=False), 1, no_mid, partial(grid_cells, with_parts=False, for_tex=True)),
    'routes': LayoutSpec(routes_cells, 1), 'main': LayoutSpec(main_cells, 1), 'stage3': LayoutSpec(stage3_cells, 1), 'size': LayoutSpec(size_cells, 1),
    'readscale': LayoutSpec(readscale_cells, 2)}


def read_long(path: Path) -> pd.DataFrame:
    """long.tsv as render wrote it: TEXT_COLUMNS as str ('' for empty), `missing` and `ranked` as bool."""
    t: pd.DataFrame = pd.read_csv(path, sep='\t', dtype={c: str for c in TEXT_COLUMNS})
    c: str
    for c in TEXT_COLUMNS:
        t[c] = t[c].fillna('')
    for c in ('missing', 'ranked'):
        t[c] = t[c].astype(bool)
    return t


def note_lines(long: pd.DataFrame, pops: Dict[str, Population]) -> List[str]:
    """Per (dataset, sample) of the table: its photos and its found rule; then what Found (%) and R@K mean."""
    out: List[str] = []
    d: str
    s: str
    for d, s in dict.fromkeys(zip(long['dataset'], long['sample'])):
        out.append(f'{d}: {len(SAMPLES[s](pops[d]))} photos ({SAMPLE_TEXT[s]}); found = {FOUND_TEXT[DATASETS[d].found]}.')
    return out + ['Found (%) = the photos found / the photos above (the 95 % Wilson interval of the share in brackets, in the long layout); '
                  'R@K (%): the same, found with the stage 2 rank <= K.']


def render(long: pd.DataFrame, pops: Dict[str, Population], layouts: Sequence[str], out: Path, title: str) -> None:
    """Write long.tsv, table.md (the layouts in order) and table_<layout>.tex of each layout into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / 'long.tsv', sep='\t', index=False, float_format='%.4f')
    long = read_long(out / 'long.tsv')                         # table.md and the .tex render the stored numbers: they never differ from long.tsv
    md: List[str] = [f'# {title}', ''] + note_lines(long, pops) + ['']
    name: str
    for name in layouts:
        spec: LayoutSpec = LAYOUTS[name]
        cells: Cells = spec.cells(long)
        md += [f'## {name}', ''] + markdown(cells) + ['']
        tex_cells: Cells = Cells(*(spec.tex_cells(long) if spec.tex_cells is not None else cells))
        n: int = len(tex_cells.head)
        mid: int = spec.mid_cols(long)
        (out / f'table_{name}.tex').write_text(tex(tex_cells, 'l' * spec.text_cols + 'c' * mid + 'r' * (n - spec.text_cols - mid)))
    (out / 'table.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)


def screen_report(table: Path, out: Path, layouts: Sequence[str] = ('long', 'time'), title: str = '') -> int:
    """Count the table file (`screening.measure`) and write its layouts."""
    long: pd.DataFrame
    pops: Dict[str, Population]
    long, pops = measure(table)
    render(long, pops, layouts, out, title or table.stem)
    return 0


def main() -> int:       # argv: table, out, [layouts comma separated]
    layouts: List[str] = sys.argv[3].split(',') if len(sys.argv) > 3 else ['long', 'time']
    unknown: List[str] = [name for name in layouts if name not in LAYOUTS]
    if unknown:
        raise SystemExit(f'layouts {unknown} are not in {sorted(LAYOUTS)}')
    return screen_report(Path(sys.argv[1]), Path(sys.argv[2]), layouts)


if __name__ == '__main__':
    sys.exit(main())
