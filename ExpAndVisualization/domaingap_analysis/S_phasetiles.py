"""S_phasetiles -- the question: is there a method as accurate as phasetiles and as fast as slidewin? The candidate is CoAE (the P family) + WinViT.

CONTEXT. Observation: the signal C chose, searched directly (phasetiles), finds the photos, but costs more a photo than slidewin. Claim: both can be had at once. Its result: CoAE +
WinViT does it.

1. CLAIM. One method finds as many photos as phasetiles and costs as many seconds a photo as slidewin: CoAE xP2 + WinViT vit1024.
2. THE TEST (same stage 1, same stage 3 (cascade), same screening list): the paired counts on the screening list's photos between phasetiles and CoAE + WinViT, the photos found beyond uni2 + slidewin, and seconds a photo (stage 1 + 2 + 3) against slidewin's and phasetiles' (the times come from different nodes: only the ratios are read).
3. CONTROLS. The cells of the same family are listed side by side (xP2, RP2 x vit512 / vit1024), so the conclusion does not rest on picking one cell; the paired counts (the same photos or
   complementary ones); the right panel spreads the map build over the photos of a slide.
4. NOT SHOWN. The screening list has no held-out part; the order quality differs (R@1 86 against
   97); photos outside the region; the level comes from stage 1; one training seed.

Nothing is scored here: the RealTest caches already hold every number, and `core/screening.py` (counting) and `core/screen_layouts.py` (the tables) read them. This file is the table file
`tables/S_phasetiles.tsv` (the columns `core/screening.py` documents: row, col, stage3, s2, s3, cache, s1), the paired counts and one figure, `found_vs_cost`.

    python -m ExpAndVisualization.domaingap_analysis.S_phasetiles     -> its folder in common/layout.py: {long.tsv,table.md,paired.tsv,found_vs_cost.png|pdf}

Two more tables are counted the same way and written to their own folders: `S2_routes` (the found rate of four routes, the seconds a photo from the cache's `t_s` (different nodes) and the map
size a slide from `results/measurements/map_size.tsv`, TODO until that file has the row) and `S3_ladder` (UNI2 and CoAE xP2 under slidewin, WinConv and WinViT vit1024).
`S4_pipeline` (`common/pipeline_cost.py`, `tables/S4_pipeline.tsv`) writes whole pipelines' found rate against the candidates and the seconds a photo: two figures (the
main one, the ablation), table.md, table_pipeline.tex and arms.tsv.

Conditions to state with the numbers: phasetiles searches the level stage 1 gives; the times are the cache's `t_s`, taken on different nodes in different jobs. If C's winner is not (8, 24)
the extra line comes from one more screening run (-J ExpRealTest, STAGE2=phasetiles:localphase EXTRA="--stage2-freqs <f...>"), a validation, not a choice on real photos.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core import figure_check, measurements, page, screen_layouts, screening     # noqa: E402
from ExpAndVisualization.core.figures import CURVE_MARKER_PX, INK_SOFT, LEGEND_COLUMNS, PX, mark, marker_style      # noqa: E402
from ExpAndVisualization.core.screen_layouts import render                                 # noqa: E402
from ExpAndVisualization.core.screening import Found, Key, Line, Population, measure                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common import pipeline_cost                                # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir                             # noqa: E402

NAME: str = 'S_phasetiles'
TABLE: Path = Path(__file__).parent / 'tables' / f'{NAME}.tsv'
ROUTES_NAME: str = 'S2_routes'
LADDER_NAME: str = 'S3_ladder'
ROUTES_TABLE: Path = Path(__file__).parent / 'tables' / f'{ROUTES_NAME}.tsv'
LADDER_TABLE: Path = Path(__file__).parent / 'tables' / f'{LADDER_NAME}.tsv'
PIPELINE_NAME: str = 'S4_pipeline'
PIPELINE_TABLE: Path = Path(__file__).parent / 'tables' / f'{PIPELINE_NAME}.tsv'

RowKey = Tuple[str, str]                                           # (row, col) of a line of the table file
PHASE: RowKey = ('phasetiles localphase (8, 24)', 'screening list')
SLIDEWIN: RowKey = ('uni2 cls_avg (FM)', 'slidewin')
CANDIDATE: RowKey = ('CoAE xP2 cls', 'WinViT vit1024')
GREY: RowKey = ('phasetiles grey (control)', 'screening list')      # phasetiles:grey: the grey image pooled on cells, the control of the local phase map
UNI2_WINVIT: RowKey = ('uni2 cls_avg (FM)', 'WinViT vit1024')
SCAN_DS8: RowKey = ('FullScan (stage 3 sift ncc-stop only)', 'ds8 region')
SCAN_DS4: RowKey = ('FullScan (stage 3 sift ncc-stop only)', 'ds4 tissue box')
#: the legend name of a line of found_vs_cost (at most three words)
SHORT: Dict[RowKey, str] = {PHASE: 'phasetiles', GREY: 'phasetiles grey', SLIDEWIN: 'uni2 slidewin', UNI2_WINVIT: 'uni2 WinViT', CANDIDATE: 'CoAE WinViT', SCAN_DS8: 'scan ds8',
                            SCAN_DS4: 'scan ds4'}
#: the pairs whose found photos are counted (a, b): the same photos or complementary ones
PAIRS: Tuple[Tuple[RowKey, RowKey], ...] = ((PHASE, CANDIDATE), (SLIDEWIN, CANDIDATE), (PHASE, SLIDEWIN), (PHASE, GREY))
LISTED_SLIDES: int = 16                   # slides of the screening list: 729 photos, about 46 a slide
LISTED_PHOTOS: int = 729
#: found_vs_cost, right panel: a line style a line, so lines that lie on one another still show (the first is solid, the later ones leave gaps)
LINE_STYLES: Tuple[Any, ...] = ('-', '--', '-.', ':', (0, (9, 4)), (0, (3, 1, 1, 1, 1, 1)))

READING: str = '\n'.join([
    '## reading', '',
    '1. As accurate = the photos found of the screening list (found / 729); R@1 differs (both numbers are written out).',
    '2. The times come from different jobs and nodes (`t_s`): read a difference only when it is a factor of two or more.',
    '3. The speed advantage over phasetiles is a photo\'s; the map build is cheaper for phasetiles (right panel).',
    '4. The other cells of the family of CoAE xP2 + WinViT vit1024 (xP2 / RP2 x WinViT vit512) are in results/domaingap_analysis/D/3_variants.',
    '5. The photos: the 729 of the screening list (inside the region and its edge); the level comes from stage 1; one microscope; one training seed.', ''])


def short(r: pd.Series) -> str:
    """The legend name of a line (`SHORT`)."""
    return SHORT[(str(r['row']), str(r['col']))]


def seconds(r: pd.Series) -> float:
    """Seconds a photo: stage 1 + stage 2 search + stage 3 (the map build apart)."""
    return float(np.nansum([r['t_stage1_s'], r['t_stage2_search_s'], r['t_stage3_s']]))


def found_by_line(table: Path) -> Dict[RowKey, Found]:
    """The found photos of every line of the table file (the same reading `screening.measure` does)."""
    out: Dict[RowKey, Found] = {}
    line: Line
    for line in screening.read_lines(table):
        out[(line.row, line.col)] = screening.line_found(line)[1]
    return out


def paired_counts(table: Path, pairs: Sequence[Tuple[RowKey, RowKey]]) -> pd.DataFrame:
    """For each pair (a, b) the photos of the screening list both found / only a / only b / neither."""
    pop: Population = screening.ki67_population()
    found: Dict[RowKey, Found] = found_by_line(table)
    rows: List[Dict[str, Any]] = []
    keys: List[Key] = sorted(pop.listed)
    a: RowKey
    b: RowKey
    for a, b in pairs:
        fa: List[bool] = [k in found[a].rank for k in keys]
        fb: List[bool] = [k in found[b].rank for k in keys]
        rows.append({'a': ' | '.join(a), 'b': ' | '.join(b), 'photos': len(keys),
                     'both': sum(x and y for x, y in zip(fa, fb)), 'only_a': sum(x and not y for x, y in zip(fa, fb)),
                     'only_b': sum(y and not x for x, y in zip(fa, fb)), 'neither': sum(not x and not y for x, y in zip(fa, fb))})
    return pd.DataFrame(rows)


def found_vs_cost(long: pd.DataFrame, out: Path) -> Path:
    """How to read it: (a) found rate of the screening list's photos (the bars are the 95 % Wilson interval over the photos; the number of photos is printed in the log) against
    seconds a photo (stage 1 + stage 2 search + stage 3, linear; the map build apart), a cascade line a filled point, a sift300 line hollow. (b) seconds a photo with the map build
    spread over n photos of a slide (t + build / n), n from 1 to 200 (log), one line a row, the screening list's n (729 photos over 16 slides, 46 a slide, printed in the log) marked
    by the dotted line. One colour a line (in (b) also its own line style); one legend under the figure for both panels."""
    fig: plt.Figure
    grid: List[List[plt.Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, math.ceil((len(long) + 3) / LEGEND_COLUMNS)), nrows=1, ncols=2)
    ax: plt.Axes = grid[0][0]
    bx: plt.Axes = grid[0][1]
    n: np.ndarray = np.logspace(0, np.log10(200), 100)
    handles: List[Line2D] = []
    i: int
    r: pd.Series
    for i, (_, r) in enumerate(long.iterrows()):
        c: Any = plt.cm.tab10(i % 10)
        style: Any = LINE_STYLES[i % len(LINE_STYLES)]
        x: float = seconds(r)
        cascade: bool = r['stage3'] == 'cascade'
        mark(ax, x, float(r['rate']), 'o', c, yerr=(float(r['rate'] - r['lo95']), float(r['hi95'] - r['rate'])), capsize=1.5, size=CURVE_MARKER_PX, filled=cascade)
        build: float = 0.0 if pd.isna(r['t_map_build_s']) else float(r['t_map_build_s'])
        bx.plot(n, x + build / n, color=c, linestyle=style)
        handles.append(Line2D([], [], color=c, linestyle=style, marker='o', markersize=CURVE_MARKER_PX * PX, **marker_style(c, cascade), label=short(r)))
    ax.set_xlabel('time per photo (s)')
    ax.set_ylabel('found (%)')
    page.percent_axis(ax)
    n_photos: int = int(long['needed'].iloc[0])
    per_slide: float = LISTED_PHOTOS / LISTED_SLIDES
    bx.axvline(per_slide, color=INK_SOFT, linestyle=':')
    handles.append(Line2D([], [], color=INK_SOFT, linestyle=':', label='this list'))
    handles += [Line2D([], [], linestyle='', marker='o', markersize=CURVE_MARKER_PX * PX, **marker_style(INK_SOFT, filled), label=text) for filled, text in ((True, 'cascade'), (False, 'sift300'))]
    bx.set_xscale('log')
    bx.set_xlabel('photos per slide')
    bx.set_ylabel('time per photo (s)')
    page.panel_titles([ax, bx], ['found rate', 'time with map build'])
    page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    page.log_values('found_vs_cost', {'photos': n_photos, 'photos_per_slide': f'{per_slide:.0f}'})
    path: Path = figure_check.save_checked(fig, out / 'found_vs_cost')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = report_dir(NAME)
    rc: int = screen_layouts.screen_report(TABLE, out, ('long', 'time'))
    long: pd.DataFrame = pd.read_csv(out / 'long.tsv', sep='\t')
    found_vs_cost(long, out)
    paired: pd.DataFrame = paired_counts(TABLE, PAIRS)
    paired.to_csv(out / 'paired.tsv', sep='\t', index=False)
    body: str = (out / 'table.md').read_text()
    head: str = '\n'.join([f'# {NAME}', '', '```', (__doc__ or '').split('Nothing is scored here')[0].strip(), '```', ''])
    paired_md: str = '\n'.join(['## paired counts (photos)', '', 'Photos of the screening list: both found / only a / only b / neither.', '',
                                '```', paired.to_string(index=False), '```', ''])
    (out / 'table.md').write_text(head + '\n' + body + '\n' + paired_md + '\n' + READING)
    cols: List[str] = ['row', 'col', 'stage3', 'found', 'needed', 'rate', 'R@1', 'R@30', 'R@100', 't_stage1_s', 't_stage2_search_s', 't_map_build_s', 't_stage3_s']
    print(long[cols].to_string(), flush=True)
    print(paired.to_string(), flush=True)
    routes: pd.DataFrame
    pops: Dict[str, Population]
    routes, pops = measure(ROUTES_TABLE)
    routes = measurements.attach(routes, 'map_size')
    render(routes, pops, ('routes', 'long', 'time'), report_dir(ROUTES_NAME), ROUTES_NAME)
    rc = max(rc, screen_layouts.screen_report(LADDER_TABLE, report_dir(LADDER_NAME), ('grid', 'long', 'time'), LADDER_NAME))
    rc = max(rc, pipeline_cost.report(PIPELINE_TABLE, report_dir(PIPELINE_NAME), PIPELINE_NAME))
    return rc


if __name__ == '__main__':
    sys.exit(main())
