"""Test: the screening counts on the real cache (read only): the found rules (`ncc`, `ncc+centre32`) on every photo, the counts of the two samples (every photo, the
screening list), the mask recipes' directories, a table file with pending lines through `measure` and `render` (the .tex files), the table-file errors (a mixed-sample
table stops), the PLISM population, and the cell rendering."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from ExpAndVisualization.core import screen_layouts, screening
from ExpAndVisualization.core.paths import TEST_OUT
from ExpAndVisualization.core.screening import DATASETS, DEFAULT_S1, MISSING_S, Found, Population
from ExpAndVisualization.core.table_render import Cells, tex, tex_cell
from ExpAndVisualization.tests.harness import Checks

S3_CASCADE: str = 'cascade-list-nms-x4-seed-x2-sift-magsac-ncc-stop-'
CASES: Tuple[Tuple[str, str, str, int, int], ...] = (           # (s1, s2 prefix, s3 prefix, found by ncc, found by ncc+centre32) on RealTest, every photo
    ('level0', 'fullscan-8192px-ds4-', 'sift-nn-ratio-magsac-ncc-stop-', 1903, 1622),
    ('level0', 'fullscan-16384px-ds8-', 'sift-nn-ratio-magsac-ncc-stop-', 1701, 1467),
    (DEFAULT_S1, 'winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-', S3_CASCADE, 1819, 1609),
    (DEFAULT_S1, 'slidewin-uni2-cls-avg-mean-', 'sift-nn-ratio-magsac-ncc-stop-b98e8f7c9605ab00', 1691, 1503))
LIST_FLOOR: Tuple[Tuple[str, int], ...] = (                   # ExpRealTest, cascade, the photos found of the 531 of the list's first part (stored S report): a floor of the count on the 729; the other 198 bound it above
    ('phasetiles-raw-localphase-cf65f987a76f50ec', 508), ('phasetiles-raw-grey-7097f6d90f74f01c', 495),
    ('slidewin-uni2-cls-avg-edge1024-mean-', 480), ('winembed-uni2-cls-avg-edge1024-vit1024-RankInfoNCE-SubJitter-', 444),
    ('winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-', 509))
N_ALL: int = 2009
N_LISTED: int = 729
WINVIT: str = CASES[2][1]                                     # the WinViT xP2 vit1024 stage 2 prefix of the table files below
TABLE_HEAD: str = 'row\tcol\tstage3\ts2\ts3\tcache\tsample\tseg\tdataset\tpending'
OUT: Path = TEST_OUT / 'screening'


def found_in(job: str, s1: str, prefix: str, s3: str, rule: str) -> Found:
    """What the stage 3 entry starting `s3` under the one stage 2 entry starting `prefix` of cache `job` found by `rule`."""
    entries: Dict[str, List[Tuple[str, Path]]] = screening.entry_names(job, s1, 'hest')
    s2: str = screening.one(prefix, sorted(entries), f'stage 2 ({job})')
    return screening.found_of(entries[s2], s3, rule)


def table_line(row: str, s2: str, s3: str, cache: str, seg: str, dataset: str, pending: str, sample: str = 'full') -> str:
    """One line of a table file (columns TABLE_HEAD); `sample` is the line's counting sample."""
    return '\t'.join([row, '', 'cascade', s2, s3, cache, sample, seg, dataset, pending])


def write_table(name: str, lines: List[str]) -> Path:
    """A table file under OUT."""
    OUT.mkdir(parents=True, exist_ok=True)
    path: Path = OUT / name
    path.write_text('\n'.join([TABLE_HEAD] + lines) + '\n')
    return path


def stops(ck: Checks, path: Path, what: str) -> None:
    """Check that reading the table file `path` stops (SystemExit)."""
    stopped: bool = False
    try:
        screening.read_lines(path)
    except SystemExit:
        stopped = True
    ck.ok(stopped, what)


def main() -> int:
    ck: Checks = Checks('screening')
    pop: Population = screening.ki67_population()
    ck.ok(DATASETS['ki67'].found == 'ncc', f'the default found rule of the Ki67 set is ncc ({DATASETS["ki67"].found})')
    ck.ok(DATASETS['ki67-centre32'].found == 'ncc+centre32', 'the optional Ki67 rule is ncc+centre32')
    ck.ok(len(pop.every) == N_ALL, f'every photo is {N_ALL} ({len(pop.every)})')
    ck.ok(len(pop.listed) == N_LISTED, f'the screening list is {N_LISTED} photos ({len(pop.listed)})')
    ck.ok(pop.listed <= pop.every, 'the screening list is within every photo')
    ck.ok(screening.seg_dir('hest') == 'hest-caadecfe1e1afe67', f'seg_dir hest ({screening.seg_dir("hest")})')
    ck.ok(screening.seg_dir('hest_ft') == 'hest-2bd6414b1a93191d', f'seg_dir hest_ft ({screening.seg_dir("hest_ft")})')
    s1: str
    prefix: str
    s3: str
    want_ncc: int
    want_centre: int
    for s1, prefix, s3, want_ncc, want_centre in CASES:
        by_ncc: Found = found_in('RealTest', s1, prefix, s3, DATASETS['ki67'].found)
        by_centre: Found = found_in('RealTest', s1, prefix, s3, DATASETS['ki67-centre32'].found)
        ck.ok(len(set(by_ncc.rank) & pop.every) == want_ncc, f'{prefix}: found by ncc {len(set(by_ncc.rank) & pop.every)} (want {want_ncc})')
        ck.ok(len(set(by_centre.rank) & pop.every) == want_centre,
              f'{prefix}: found by ncc+centre32 {len(set(by_centre.rank) & pop.every)} (want {want_centre})')
        ck.ok(set(by_centre.rank) <= set(by_ncc.rank), f'{prefix}: ncc+centre32 finds a subset of ncc')
    full: Found = found_in('RealTest', DEFAULT_S1, CASES[2][1], S3_CASCADE, DATASETS['ki67'].found)
    rates_full: Dict[str, object] = screening.count(full, screening.SAMPLES['full'](pop), None)
    ck.ok(rates_full['found'] == 1819, f'full: found {rates_full["found"]} of {N_ALL} (want 1819)')
    ck.close(float(rates_full['rate']), 1819 / N_ALL, 1e-12, f'full: rate is 1819 / {N_ALL}')
    floor: int
    for prefix, floor in LIST_FLOOR:
        f: Found = found_in('ExpRealTest', DEFAULT_S1, prefix, S3_CASCADE, DATASETS['ki67'].found)
        rates: Dict[str, object] = screening.count(f, screening.SAMPLES['screen'](pop), None)
        n_found: int = int(rates['found'])
        ck.ok(n_found == len(set(f.rank) & pop.listed), f'{prefix}: found {n_found} is the found photos on the screening list')
        ck.ok(floor <= n_found <= floor + (N_LISTED - 531), f'{prefix}: found {n_found} of {N_LISTED} (floor {floor})')
        ck.close(float(rates['rate']), n_found / N_LISTED, 1e-12, f'{prefix}: rate is found / {N_LISTED}')
        ck.ok(0.0 <= float(rates['lo95']) <= float(rates['rate']) <= float(rates['hi95']) <= 1.0, f'{prefix}: the Wilson interval holds the rate')
        print(f'{prefix}: found {n_found} of {N_LISTED}', flush=True)

    # a table file with a counted line, a pending line of another mask (no entry yet), a pending line with no names, and the stricter rule
    table: Path = write_table('pending.tsv', [
        table_line('a', WINVIT, S3_CASCADE, 'RealTest', 'hest', 'ki67', ''),
        table_line('b', WINVIT, S3_CASCADE, 'RealTest', 'hest_ft', 'ki67', 'test'),
        table_line('c', MISSING_S, MISSING_S, '', 'hest', 'ki67', 'test'),
        table_line('e', WINVIT, S3_CASCADE, 'RealTest', 'hest', 'ki67-centre32', '')])
    long: pd.DataFrame
    pops: Dict[str, Population]
    long, pops = screening.measure(table)
    by_row: pd.DataFrame = long.set_index('row')
    ck.close(float(by_row.loc['a', 'rate']), 1819 / N_ALL, 1e-9, 'line a: rate is 1819 / 2009 (ncc)')
    ck.close(float(by_row.loc['e', 'rate']), 1609 / N_ALL, 1e-9, 'line e: rate is 1609 / 2009 (ncc+centre32)')
    ck.ok(int(by_row.loc['a', 'found']) == 1819 and int(by_row.loc['a', 'needed']) == N_ALL, 'line a: found 1819 of the 2009 needed')
    miss_row: str
    for miss_row in ('b', 'c'):
        ck.ok(bool(by_row.loc[miss_row, 'missing']), f'line {miss_row}: missing')
        ck.ok(bool(by_row.loc[miss_row, list(screening.RATE_COLUMNS + screening.TIME_COLUMNS)].isna().all()), f'line {miss_row}: every number is empty')
    screen_layouts.render(long, pops, ['long', 'time', 'found', 'main'], OUT / 'pending', 'pending')
    found_tex: str = (OUT / 'pending' / 'table_found.tex').read_text()
    ck.ok(r'\begin{tabular}{lrrrrr}' in found_tex and r'\toprule' in found_tex and r'\bottomrule' in found_tex, 'table_found.tex is a booktabs tabular lrrrrr')
    found_lines: List[str] = found_tex.splitlines()
    ck.ok(all('TODO' in next(ln for ln in found_lines if ln.startswith(f'{r} &')) for r in ('b', 'c')), 'table_found.tex: the missing lines are TODO')
    ck.ok(not any('TODO' in ln for ln in found_lines if ln.startswith(('a &', 'e &'))), 'table_found.tex: the counted lines have no TODO')
    main_line: str = next(ln for ln in (OUT / 'pending' / 'table_main.tex').read_text().splitlines() if ln.startswith('a &'))
    ck.ok('TODO' in main_line, 'table_main.tex: s/photo of line a is TODO (no pc_timing.tsv)')

    # table-file errors: a mask recipe that does not exist; a hest_ft line without pending whose entry is not in the cache
    stops(ck, write_table('bad_seg.tsv', [table_line('x', WINVIT, S3_CASCADE, 'RealTest', 'hest_fx', 'ki67', '')]), 'a misspelt seg stops')
    stops(ck, write_table('no_pending.tsv', [table_line('x', WINVIT, S3_CASCADE, 'RealTest', 'hest_ft', 'ki67', '')]), 'a hest_ft line without pending stops')
    stops(ck, write_table('mixed.tsv', [table_line('x', WINVIT, S3_CASCADE, 'RealTest', 'hest', 'ki67', ''),
                                        table_line('y', WINVIT, S3_CASCADE, 'RealTest', 'hest', 'ki67', '', 'screen')]), 'a table file with two samples stops')

    # PLISM: the population is the 780 photos of the stage 1 outputs
    plism: Path = write_table('plism.tsv', [table_line('plism', 'slidewin-uni2-cls-avg-edge1024-mean-', S3_CASCADE, 'ExpPlismRealTest', 'hest_ft', 'plism', '')])
    plism_long: pd.DataFrame
    plism_pops: Dict[str, Population]
    plism_long, plism_pops = screening.measure(plism)
    ck.ok(len(plism_pops['plism'].every) == screening.PLISM_PHOTOS, f'plism: {len(plism_pops["plism"].every)} photos')
    ck.ok(int(plism_long.iloc[0]['needed']) == screening.PLISM_PHOTOS, f'plism: needed {plism_long.iloc[0]["needed"]}')
    print(f'plism found: {int(plism_long.iloc[0]["found"])} of {screening.PLISM_PHOTOS}', flush=True)

    # cells
    ck.ok(tex_cell('Sliding-Window Retrieval + WinViT vit1024') == 'Sliding-Window Retrieval + WinViT vit1024', 'tex_cell keeps the plain names')
    ck.ok(tex_cell('**97.1**') == r'\textbf{97.1}', 'tex_cell bold')
    plain: Cells = Cells(['a', 'b', 'c'], [['1', '2', '3']])
    grouped: Cells = Cells(['a', 'b', 'c'], [['1', '2', '3']], [('', 1), ('G', 2)])
    ck.ok(r'\multicolumn' not in tex(plain, 'lrr') and r'\cmidrule' not in tex(plain, 'lrr'), 'tex without groups has no upper header')
    ck.ok(r'\multicolumn{2}{c}{G}' in tex(grouped, 'lrr') and r'\cmidrule(lr){2-3}' in tex(grouped, 'lrr'), 'tex with groups has \\multicolumn and \\cmidrule')
    ck.ok(tex_cell('≥ 80.1') == r'$\ge$ 80.1', 'tex_cell >=')
    marks: pd.DataFrame = pd.DataFrame({'parts': ['P', 'V', 'P,V', '']})
    ck.ok(screen_layouts.shown_parts(marks) == ('P', 'V'), 'shown_parts: a table without R has no R column')
    ck.ok(screen_layouts.shown_parts(pd.DataFrame({'parts': ['R,P', '']})) == ('R', 'P'), 'shown_parts: in PARTS order')
    ck.ok(screen_layouts.parts_mid(marks) == 2 and screen_layouts.no_mid(marks) == 0, 'mid columns follow the parts shown')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
