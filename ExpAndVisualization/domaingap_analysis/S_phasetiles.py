"""S_phasetiles -- the question: is there a method as accurate as phasetiles and as fast as slidewin? The candidate is CoAE (the P family) + WinViT.

CONTEXT. Observation: the signal C chose, searched directly (phasetiles), finds the photos, but costs more a photo than slidewin. Claim: both can be had at once. Its result: CoAE +
WinViT does it.

1. CLAIM. One method finds as many photos as phasetiles and costs as many seconds a photo as slidewin: CoAE xP2 + WinViT vit1024.
2. THE TEST THAT CAN FAIL (same stage 1, same stage 3 (cascade), same screening list; the bounds are the constants below).
   Accurate: in the paired counts of the hard photos |only phasetiles - only CoAE + WinViT| <= `HARD_BAND` photos (about twice the +-2.5 photos of training-seed noise); in the easy photos
   neither side finds a photo the other misses; and the hard photos found beyond uni2 + slidewin are more than `HARD_BAND`.
   Fast: seconds a photo (stage 1 + 2 + 3) <= `SLOW_VS_SLIDEWIN` x slidewin's and <= `SLOW_VS_PHASE` x phasetiles' (the times come from different nodes: only the ratios are read).
   Stated as it is: these numbers had been seen before the bounds were set (509 against 508 hard photos, 1.01 against 0.98 s); the bounds are fixed so a rerun with another seed or variant
   has a standard.
3. CONTROLS. The cells of the same family are listed side by side (xP2, RP2 x vit512 / vit1024), so the conclusion does not rest on picking one cell; the paired counts (the same photos or
   complementary ones); the right panel spreads the map build over the photos of a slide.
4. NOT SHOWN. This cell was chosen after the real results were seen and the hard photos have no held-out part (all 531 are on the screening list); the order quality differs (R@1 86 against
   97); photos outside the region; the level comes from stage 1; one training seed.
5. IF IT DOES NOT HOLD. Both "only" counts large: "equally many are found but not the same ones: the two are complementary", and the main line is rewritten to combine them. Not fast
   enough: "the found rate is the same and the time a photo lies between the two". Not claimed: "phasetiles finds them but is too slow" (phasetiles costs 2.6 s a
   photo, below FullScan: it is the benchmark for accuracy, not an infeasible method).

Nothing is scored here: the RealTest caches already hold every number, and `core/screening.py` (counting) and `core/screen_layouts.py` (the tables) read them. This file is the table file
`tables/S_phasetiles.tsv` (the columns `core/screening.py` documents: row, col, stage3, s2, s3, cache, s1), the paired counts and one figure, `found_vs_cost`.

    python -m ExpAndVisualization.domaingap_analysis.S_phasetiles     -> its folder in common/layout.py: {long.tsv,table.md,paired.tsv,found_vs_cost.png}

Two more tables are counted the same way and written to their own folders: `S2_routes` (the found rate of four routes, the seconds a photo from the cache's `t_s` (different nodes) and the map
size a slide from `results/measurements/map_size.tsv`, TODO until that file has the row) and `S3_ladder` (UNI2 and CoAE xP2 under slidewin, WinConv and WinViT vit1024).

Conditions to state with the numbers: phasetiles searches the level stage 1 gives; the times are the cache's `t_s`, taken on different nodes in different jobs. If C's winner is not (8, 24)
the extra line comes from one more screening run (-J ExpRealTest, STAGE2=phasetiles:localphase EXTRA="--stage2-freqs <f...>"), a validation, not a choice on real photos.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core import measurements, screen_layouts, screening                # noqa: E402
from ExpAndVisualization.core.figures import style_axes                                    # noqa: E402
from ExpAndVisualization.core.screen_layouts import render                                 # noqa: E402
from ExpAndVisualization.core.screening import Found, Key, Line, Population, measure                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir                             # noqa: E402

NAME: str = 'S_phasetiles'
TABLE: Path = Path(__file__).parent / 'tables' / f'{NAME}.tsv'
ROUTES_NAME: str = 'S2_routes'
LADDER_NAME: str = 'S3_ladder'
ROUTES_TABLE: Path = Path(__file__).parent / 'tables' / f'{ROUTES_NAME}.tsv'
LADDER_TABLE: Path = Path(__file__).parent / 'tables' / f'{LADDER_NAME}.tsv'

RowKey = Tuple[str, str]                                           # (row, col) of a line of the table file
PHASE: RowKey = ('phasetiles localphase (8, 24)', 'screening list')
SLIDEWIN: RowKey = ('uni2 cls_avg (FM)', 'slidewin')
CANDIDATE: RowKey = ('CoAE xP2 cls', 'WinViT vit1024')
GREY: RowKey = ('phasetiles grey (control)', 'screening list')      # phasetiles:grey: the grey image pooled on cells, the control of the local phase map
#: the pairs whose found photos are counted (a, b): the same photos or complementary ones
PAIRS: Tuple[Tuple[RowKey, RowKey], ...] = ((PHASE, CANDIDATE), (SLIDEWIN, CANDIDATE), (PHASE, SLIDEWIN), (PHASE, GREY))
HARD_BAND: int = 10                       # photos: the allowed |only phasetiles - only candidate|, and the least gain over slidewin
SLOW_VS_SLIDEWIN: float = 1.25            # the candidate's seconds a photo against slidewin's, at most
SLOW_VS_PHASE: float = 0.5                # and against phasetiles', at most
LISTED_SLIDES: int = 16                   # slides of the screening list: 729 photos, about 46 a slide
LISTED_PHOTOS: int = 729
#: found_vs_cost, right panel: a line style a line, so lines that lie on one another still show (the first is solid, the later ones leave gaps)
LINE_STYLES: Tuple[Any, ...] = ('-', '--', '-.', ':', (0, (9, 4)), (0, (3, 1, 1, 1, 1, 1)))
DEMO_GREY: str = '#7f7f7f'                # found_vs_cost: the legend's marks that show filled against hollow

READING: str = '\n'.join([
    '## reading', '',
    '1. As accurate = the found rate and the number of hard photos found; R@1 differs (both numbers are written out).',
    '2. The times come from different jobs and nodes (`t_s`): read a difference only when it is a factor of two or more.',
    '3. The speed advantage over phasetiles is a photo\'s; the map build is cheaper for phasetiles (right panel).',
    '4. CoAE xP2 + WinViT vit1024 was chosen after the real photos were seen; the other cells of its family (xP2 / RP2 x WinViT vit512) find within 3 hard photos of it '
    '(results/domaingap_analysis/D/3_variants); the 531 hard photos are all on the screening list, there is no held-out hard photo.',
    '5. Population 1819 (inside the region and its edge); the level comes from stage 1; one microscope; one training seed.', ''])


def short(r: pd.Series) -> str:
    """The legend name of a line: the row and the search."""
    return f"{r['row']} | {r['col']}"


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
    """For each pair (a, b) and each group (hard, easy) the photos both found / only a / only b / neither, counted on the screening list's photos (a photo of the master list that
    both lines ran: the hard photos all, the easy photos those listed; the easy count is the listed photos', not scaled)."""
    pop: Population = screening.ki67_population()
    found: Dict[RowKey, Found] = found_by_line(table)
    rows: List[Dict[str, Any]] = []
    a: RowKey
    b: RowKey
    for a, b in pairs:
        group: str
        for group in ('hard', 'easy'):
            keys: List[Key] = [k for k, g in pop.group.items() if g[0] == group and k in pop.listed]
            fa: List[bool] = [k in found[a].rank for k in keys]
            fb: List[bool] = [k in found[b].rank for k in keys]
            rows.append({'a': ' | '.join(a), 'b': ' | '.join(b), 'group': group, 'photos': len(keys),
                         'both': sum(x and y for x, y in zip(fa, fb)), 'only_a': sum(x and not y for x, y in zip(fa, fb)),
                         'only_b': sum(y and not x for x, y in zip(fa, fb)), 'neither': sum(not x and not y for x, y in zip(fa, fb))})
    return pd.DataFrame(rows)


def line_of(long: pd.DataFrame, key: RowKey) -> pd.Series:
    """The row of `long` for a (row, col) key."""
    return long[(long['row'] == key[0]) & (long['col'] == key[1])].iloc[0]


def verdict(long: pd.DataFrame, paired: pd.DataFrame) -> str:
    """holds | does not hold, by the bounds in the docstring: accurate (hard band, easy nothing one-sided, gain over slidewin) and fast (against slidewin and against phasetiles)."""
    hard_pc: pd.Series = paired[(paired['a'] == ' | '.join(PHASE)) & (paired['b'] == ' | '.join(CANDIDATE)) & (paired['group'] == 'hard')].iloc[0]
    easy_pc: pd.Series = paired[(paired['a'] == ' | '.join(PHASE)) & (paired['b'] == ' | '.join(CANDIDATE)) & (paired['group'] == 'easy')].iloc[0]
    gain: int = int(line_of(long, CANDIDATE)['hard'] - line_of(long, SLIDEWIN)['hard'])
    band: int = abs(int(hard_pc['only_a']) - int(hard_pc['only_b']))
    accurate: bool = band <= HARD_BAND and int(easy_pc['only_a']) == 0 and int(easy_pc['only_b']) == 0 and gain > HARD_BAND
    t_c: float = seconds(line_of(long, CANDIDATE))
    ratio_s: float = t_c / seconds(line_of(long, SLIDEWIN))
    ratio_p: float = t_c / seconds(line_of(long, PHASE))
    fast: bool = ratio_s <= SLOW_VS_SLIDEWIN and ratio_p <= SLOW_VS_PHASE
    detail: str = (f'|only phasetiles - only candidate| on hard = {band} (<= {HARD_BAND}); easy one-sided {int(easy_pc["only_a"])} / {int(easy_pc["only_b"])}; hard gain over slidewin {gain} '
                   f'(> {HARD_BAND}); seconds against slidewin {ratio_s:.2f} (<= {SLOW_VS_SLIDEWIN}), against phasetiles {ratio_p:.2f} (<= {SLOW_VS_PHASE})')
    return f'{"holds" if accurate and fast else "does not hold"} (accurate: {accurate}, fast: {fast}; {detail})'


def found_vs_cost(long: pd.DataFrame, out: Path) -> Path:
    """Left: found rate (1819, with its 95 % interval) against seconds a photo (stage 1 + 2 + 3, linear), a cascade line a filled point, a sift300 line hollow. Right: seconds a photo
    with the map build spread over n photos of a slide (t + build / n), n from 1 to 200, one line a row, the screening list's n marked. One dark colour a line (on the right also its
    own line style); one legend for the figure, outside on the right, for both panels."""
    fig: plt.Figure
    ax: plt.Axes
    bx: plt.Axes
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.5))
    n: np.ndarray = np.logspace(0, np.log10(200), 100)
    handles: List[Line2D] = []
    i: int
    r: pd.Series
    for i, (_, r) in enumerate(long.iterrows()):
        c: Any = plt.cm.tab10(i % 10)
        style: Any = LINE_STYLES[i % len(LINE_STYLES)]
        x: float = seconds(r)
        cascade: bool = r['stage3'] == 'cascade'
        face: Any = c if cascade else 'white'
        ax.errorbar([x], [100 * r['rate1819']], yerr=[[100 * (r['rate1819'] - r['lo95'])], [100 * (r['hi95'] - r['rate1819'])]], fmt='o', color=c,
                    markerfacecolor=face, markersize=9)
        build: float = 0.0 if pd.isna(r['t_map_build_s']) else float(r['t_map_build_s'])
        bx.plot(n, x + build / n, color=c, linestyle=style)
        handles.append(Line2D([], [], color=c, linestyle=style, marker='o', markerfacecolor=face, label=short(r)))
    ax.set_xlabel('seconds a photo: stage 1 + stage 2 search + stage 3 (the map build apart)')
    ax.set_ylabel('found rate of the 1819 photos (%)')
    ax.set_title('bars: 95 % interval')
    handles.append(bx.axvline(LISTED_PHOTOS / LISTED_SLIDES, color='black', linestyle=':', label=f'this list: {LISTED_PHOTOS / LISTED_SLIDES:.0f} photos a slide'))
    handles += [Line2D([], [], linestyle='', marker='o', color=DEMO_GREY, markerfacecolor=face_of, label=text)
                for face_of, text in ((DEMO_GREY, 'filled = cascade'), ('white', 'hollow = sift300'))]
    bx.set_xscale('log')
    style_axes(ax)
    style_axes(bx)
    bx.set_xlabel('photos n on one slide')
    bx.set_ylabel('seconds a photo with the map build / n')
    fig.legend(handles=handles, fontsize=7, handlelength=4.0, loc='upper left', bbox_to_anchor=(0.91, 0.88))
    path: Path = out / 'found_vs_cost.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = report_dir(NAME)
    rc: int = screen_layouts.screen_report(TABLE, out, ('long', 'time'))
    long: pd.DataFrame = pd.read_csv(out / 'long.tsv', sep='\t')
    found_vs_cost(long, out)
    paired: pd.DataFrame = paired_counts(TABLE, PAIRS)
    paired.to_csv(out / 'paired.tsv', sep='\t', index=False)
    result: str = verdict(long, paired)
    body: str = (out / 'table.md').read_text()
    head: str = '\n'.join([f'# {NAME}', '', '```', (__doc__ or '').split('Nothing is scored here')[0].strip(), '```', '', f'**verdict: {result}**', ''])
    paired_md: str = '\n'.join(['## paired counts (photos)', '', 'Photos of the screening list: both found / only a / only b / neither (easy: the listed photos, not scaled).', '',
                                '```', paired.to_string(index=False), '```', ''])
    (out / 'table.md').write_text(head + '\n' + body + '\n' + paired_md + '\n' + READING)
    cols: List[str] = ['row', 'col', 'stage3', 'rate1819', 'hard', 'R@1', 'R@30', 'R@100', 't_stage1_s', 't_stage2_search_s', 't_map_build_s', 't_stage3_s']
    print(long[cols].to_string(), flush=True)
    print(paired.to_string(), flush=True)
    print(f'verdict: {result}', flush=True)
    routes: pd.DataFrame
    pops: Dict[str, Population]
    routes, pops = measure(ROUTES_TABLE)
    routes = measurements.attach(routes, 'map_size')
    render(routes, pops, ('routes', 'long', 'time'), report_dir(ROUTES_NAME), ROUTES_NAME)
    rc = max(rc, screen_layouts.screen_report(LADDER_TABLE, report_dir(LADDER_NAME), ('grid', 'long', 'time'), LADDER_NAME))
    return rc


if __name__ == '__main__':
    sys.exit(main())
