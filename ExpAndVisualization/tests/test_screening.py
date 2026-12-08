"""Test: the screening counts on the real cache (read only): the found rules (`ncc`, `ncc+centre32`) on every photo, the hard count of the stored S report, the
all-photo rates of the two samples, the mask recipes' directories, a table file with pending lines through `measure` and `render` (the .tex files), the
table-file errors, the PLISM population, and the names / cell rendering."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from ExpAndVisualization.core import names, screen_layouts, screening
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
HARD_NCC: Tuple[Tuple[str, int], ...] = (                     # ExpRealTest, cascade, the hard photos found by the ncc rule
    ('phasetiles-raw-localphase-cf65f987a76f50ec', 508), ('phasetiles-raw-grey-7097f6d90f74f01c', 495),
    ('slidewin-uni2-cls-avg-edge1024-mean-', 480), ('winembed-uni2-cls-avg-edge1024-vit1024-RankInfoNCE-SubJitter-', 444),
    ('winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-', 509))
N_ALL: int = 2009
N_MASTER: int = 1819
WINVIT: str = CASES[2][1]                                     # the WinViT xP2 vit1024 stage 2 prefix of the table files below
TABLE_HEAD: str = 'row\tcol\tstage3\ts2\ts3\tcache\tsample\tseg\tdataset\tpending'
OUT: Path = TEST_OUT / 'screening'


def found_in(job: str, s1: str, prefix: str, s3: str, rule: str) -> Found:
    """What the stage 3 entry starting `s3` under the one stage 2 entry starting `prefix` of cache `job` found by `rule`."""
    entries: Dict[str, List[Tuple[str, Path]]] = screening.entry_names(job, s1, 'hest')
    s2: str = screening.one(prefix, sorted(entries), f'stage 2 ({job})')
    return screening.found_of(entries[s2], s3, rule)


def table_line(row: str, s2: str, s3: str, cache: str, seg: str, dataset: str, pending: str) -> str:
    """One line of a full-sample table file (columns TABLE_HEAD)."""
    return '\t'.join([row, '', 'cascade', s2, s3, cache, 'full', seg, dataset, pending])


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
    rates_full: Dict[str, object] = screening.full_rates(full, pop, None)
    ck.close(float(rates_full['rate_all_low']), float(rates_full['rate_all']), 1e-12, 'full: rate_all_low is rate_all')
    ck.ok(rates_full['rate_all_kind'] == 'counted', 'full: rate_all_kind is counted')
    hard: int
    for prefix, hard in HARD_NCC:
        f: Found = found_in('ExpRealTest', DEFAULT_S1, prefix, S3_CASCADE, DATASETS['ki67'].found)
        rates: Dict[str, object] = screening.screen_rates(f, pop, None)
        ck.ok(rates['hard'] == hard, f'{prefix}: hard found {rates["hard"]} (want {hard})')
        ck.close(float(rates['rate_all_low']), float(rates['rate1819']) * N_MASTER / N_ALL, 1e-12, f'{prefix}: rate_all_low is rate1819 x {N_MASTER} / {N_ALL}')
        ck.ok(rates['rate_all_kind'] == 'lower bound', f'{prefix}: rate_all_kind is lower bound')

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
    ck.close(float(by_row.loc['a', 'rate_all_low']), N_MASTER / N_ALL, 1e-9, 'line a: rate_all_low is 1819 / 2009 (ncc)')
    ck.close(float(by_row.loc['e', 'rate_all_low']), 1609 / N_ALL, 1e-9, 'line e: rate_all_low is 1609 / 2009 (ncc+centre32)')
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

    # PLISM: the population is the 780 photos of the stage 1 outputs
    plism: Path = write_table('plism.tsv', [table_line('plism', 'slidewin-uni2-cls-avg-edge1024-mean-', S3_CASCADE, 'ExpPlismRealTest', 'hest_ft', 'plism', '')])
    plism_long: pd.DataFrame
    plism_pops: Dict[str, Population]
    plism_long, plism_pops = screening.measure(plism)
    ck.ok(len(plism_pops['plism'].every) == screening.PLISM_PHOTOS, f'plism: {len(plism_pops["plism"].every)} photos')
    ck.ok(int(plism_long.iloc[0]['needed']) == screening.PLISM_PHOTOS, f'plism: needed {plism_long.iloc[0]["needed"]}')
    print(f'plism found: {float(plism_long.iloc[0]["rate_all"]) * screening.PLISM_PHOTOS:.0f} of {screening.PLISM_PHOTOS}', flush=True)

    # names and cells
    ck.ok(names.tex_names('Sliding-Window Retrieval + WinViT vit1024') == r'\slidewin{} + \WinViT{} vit1024', 'tex_names')
    ck.ok(tex_cell('**97.1**') == r'\textbf{97.1}', 'tex_cell bold')
    plain: Cells = Cells(['a', 'b', 'c'], [['1', '2', '3']])
    grouped: Cells = Cells(['a', 'b', 'c'], [['1', '2', '3']], [('', 1), ('G', 2)])
    ck.ok(r'\multicolumn' not in tex(plain, 'lrr') and r'\cmidrule' not in tex(plain, 'lrr'), 'tex without groups has no upper header')
    ck.ok(r'\multicolumn{2}{c}{G}' in tex(grouped, 'lrr') and r'\cmidrule(lr){2-3}' in tex(grouped, 'lrr'), 'tex with groups has \\multicolumn and \\cmidrule')
    ck.ok(tex_cell('≥ 80.1') == r'$\ge$ 80.1', 'tex_cell >=')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
