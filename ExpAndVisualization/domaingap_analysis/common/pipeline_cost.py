"""Found rate against cost of whole pipelines: a table file with a line per (arm, role) is counted by `core/screening.py`, merged to a line per arm, and written as two
figures (`found_vs_cost_main`, `found_vs_cost_ablation`), a table (table.md, table_pipeline.tex) and arms.tsv. Scores nothing and reads nothing but the caches.

The table file (tab separated, a header line): ARM_COLUMNS, the same on every line of an arm, and LINE_COLUMNS, the cache entry of one role.
    arm      the arm's name (a table line)        label    its legend name
    figures  the figures that draw it, comma separated from FIGURES; empty = the table only
    ink      its colour, a key of `outside.GAP_INK`     matcher  its marker, a key of MATCHER_MARKERS
    list     what stage 3 goes down: a list of FILLED_LISTS is a filled marker, any other a hollow one
    ranked   'yes' | 'no': whether the list has a stage 2 rank (CANDIDATE_COLUMN)
    role     a key of ROLES: `found` (the y of both panels; every arm has it), `cost` (the x), `all` (the count on every photo, the table only)
    s2 s3 cache s1 seg pending     as `core/screening.py` documents them
    timed_on a `cost` line: where its seconds were measured, one of TIMED_ON; empty on the other roles
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core import figure_check, page, screening                                       # noqa: E402
from ExpAndVisualization.core.figures import CURVE_MARKER_PX, LEGEND_COLUMNS, PX, mark, marker_style      # noqa: E402
from ExpAndVisualization.core.screen_layouts import DASH, TODO, pct                                       # noqa: E402
from ExpAndVisualization.core.screening import Line                                                       # noqa: E402
from ExpAndVisualization.core.table_render import Cells, markdown, tex                                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common import outside                                         # noqa: E402


@dataclass(frozen=True)
class Role:
    """What one cache line of an arm is read for."""
    sample: str                          # a key of screening.SAMPLES
    what: str                            # what the numbers are, for the table's notes


ROLES: Dict[str, Role] = {'found': Role('screen', 'found rate (y)'), 'cost': Role('screen', 'candidates and seconds (x)'), 'all': Role('full', 'found, every photo')}
#: an arm's own properties: the same on every line of the arm
ARM_COLUMNS: Tuple[str, ...] = ('arm', 'label', 'figures', 'ink', 'matcher', 'list', 'ranked')
#: one line: the cache entry of one role of an arm
LINE_COLUMNS: Tuple[str, ...] = ('role', 's2', 's3', 'cache', 's1', 'seg', 'pending', 'timed_on')
FIGURES: Tuple[str, ...] = ('main', 'ablation')
MATCHER_MARKERS: Dict[str, str] = {'sift': 'o', 'aliked': '^', 'loftr': 's'}
FILLED_LISTS: Tuple[str, ...] = ('cascade',)                 # filled = two passes of lists; hollow = one list (top 300 / the scan)
SECONDS_FROM: Tuple[str, ...] = ('nano4',)                   # the right panel draws only seconds measured on these (the others go to the table only)
TIMED_ON: Tuple[str, ...] = ('nano4', 'PC')
#: where an arm sits on the candidates axis, by `ranked`: a ranked arm at the candidates it checked (the order is part of the method); a scan at the expected number
#: (its order does not know the place)
CANDIDATE_COLUMN: Dict[bool, str] = {True: 'windows_checked', False: 'windows_expected'}


def read_table(path: Path) -> pd.DataFrame:
    """The table file as str columns ('' for empty); stops on a missing column, an unknown value, a role twice, an arm whose lines disagree or an arm without `found`."""
    t: pd.DataFrame = pd.read_csv(path, sep='\t', dtype=str).fillna('')
    miss: List[str] = [c for c in ARM_COLUMNS + LINE_COLUMNS if c not in t.columns]
    if miss:
        raise SystemExit(f'{path}: the columns {miss} are missing')
    seen: List[Tuple[str, str]] = []
    r: pd.Series
    for _, r in t.iterrows():
        what: str = f'{path}: arm {r["arm"]!r}'
        if r['role'] not in ROLES:
            raise SystemExit(f'{what}: role {r["role"]!r} is not in {sorted(ROLES)}')
        if (r['arm'], r['role']) in seen:
            raise SystemExit(f'{what}: role {r["role"]!r} is there twice')
        seen.append((r['arm'], r['role']))
        unknown: List[str] = [f for f in r['figures'].split(',') if f and f not in FIGURES]
        if unknown:
            raise SystemExit(f'{what}: figures {unknown} are not in {FIGURES}')
        if r['matcher'] not in MATCHER_MARKERS:
            raise SystemExit(f'{what}: matcher {r["matcher"]!r} is not in {sorted(MATCHER_MARKERS)}')
        if r['role'] == 'cost' and r['timed_on'] not in TIMED_ON:
            raise SystemExit(f'{what}: timed_on {r["timed_on"]!r} is not in {TIMED_ON}')
        if r['ranked'] not in ('yes', 'no'):
            raise SystemExit(f'{what}: ranked {r["ranked"]!r} is not yes or no')
    arm: str
    g: pd.DataFrame
    for arm, g in t.groupby('arm', sort=False):
        c: str
        for c in ARM_COLUMNS[1:]:
            if g[c].nunique() > 1:
                raise SystemExit(f'{path}: arm {arm!r}: column {c!r} differs between its lines: {sorted(g[c].unique())}')
        if 'found' not in set(g['role']):
            raise SystemExit(f'{path}: arm {arm!r}: no line of the role found')
    ink: str
    for ink in t['ink'].unique():
        try:
            outside.ink_of(ink)
        except KeyError:
            raise SystemExit(f'{path}: ink {ink!r} has no colour in outside.GAP_INK')
    return t


def role_lines(t: pd.DataFrame, role: str, source: str) -> List[Line]:
    """The screening lines of one role: a line's row is its arm, its col the role, its stage 3 label the arm's list."""
    r: pd.DataFrame = t[t['role'] == role]
    frame: pd.DataFrame = pd.DataFrame({'row': r['arm'], 'col': role, 'stage3': r['list'], 's2': r['s2'], 's3': r['s3'], 'cache': r['cache'], 's1': r['s1'],
                                        'seg': r['seg'], 'pending': r['pending'], 'sample': ROLES[role].sample, 'dataset': 'ki67', 'ranked': r['ranked']})
    return screening.lines_of(frame, f'{source}: role {role}')


def measure_arms(t: pd.DataFrame, source: str) -> pd.DataFrame:
    """A line per arm (in the table's order): ARM_COLUMNS, then every number of each role's line as `<role>.<column of screening.LONG_COLUMNS>`, and `cost.timed_on`."""
    arms: pd.DataFrame = t.drop_duplicates('arm')[list(ARM_COLUMNS)].set_index('arm')
    role: str
    for role in ROLES:
        lines: List[Line] = role_lines(t, role, source)
        if not lines:
            continue
        long: pd.DataFrame = screening.measure_lines(lines)[0]
        arms = arms.join(long.set_index('row').rename_axis('arm').add_prefix(f'{role}.'), how='left')
    arms['cost.timed_on'] = t[t['role'] == 'cost'].set_index('arm')['timed_on']
    return arms.reset_index()


def state(r: pd.Series, role: str) -> str:
    """'none' (the arm has no line of the role) | 'todo' (pending, no entry yet) | 'partial' (the entry ran fewer photos than the role needs) | 'ok'."""
    missing: Any = r.get(f'{role}.missing')
    if pd.isna(missing):
        return 'none'
    if missing:
        return 'todo'
    return 'partial' if r[f'{role}.ran'] < r[f'{role}.needed'] else 'ok'


def x_candidates(r: pd.Series) -> float:
    """The arm's place on the candidates axis (CANDIDATE_COLUMN)."""
    return float(r['cost.' + CANDIDATE_COLUMN[r['ranked'] == 'yes']])


def drawn(r: pd.Series, which: str, panel: str) -> bool:
    """Whether the figure `which` draws the arm in the panel `panel` ('candidates' | 'seconds'): it lists the arm, found and cost are complete, and the seconds panel
    takes only the times of SECONDS_FROM."""
    if which not in r['figures'].split(',') or state(r, 'found') != 'ok' or state(r, 'cost') != 'ok':
        return False
    return panel == 'candidates' or r['cost.timed_on'] in SECONDS_FROM


def left_out(r: pd.Series) -> str:
    """Why the arm is not in a panel of a figure that lists it."""
    if state(r, 'found') != 'ok' or state(r, 'cost') != 'ok':
        return f'{r["arm"]}: found {state(r, "found")}, cost {state(r, "cost")}'
    return f'{r["arm"]}: no seconds point, timed on {r["cost.timed_on"]}'


def found_vs_cost(arms: pd.DataFrame, which: str, out: Path) -> Path:
    """How to read it: the found rate of the screening list's photos (the bars are the 95 % Wilson interval) against (a) the candidates checked a photo (an exhaustive
    scan: the expected number) and (b) the seconds a photo (stage 1 + stage 2 search + stage 3), both log. One colour a feature or scan, one shape a stage 3 matcher,
    filled = Cascaded Lists, hollow = one list. One legend under the figure; the arms left out are printed in the log."""
    shown: List[pd.Series] = [r for _, r in arms.iterrows() if drawn(r, which, 'candidates') or drawn(r, which, 'seconds')]
    fig: plt.Figure
    grid: List[List[plt.Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, math.ceil(len(shown) / LEGEND_COLUMNS)), nrows=1, ncols=2)
    ax: plt.Axes = grid[0][0]
    bx: plt.Axes = grid[0][1]
    handles: List[Line2D] = []
    r: pd.Series
    for r in shown:
        colour: str = outside.ink_of(r['ink'])
        marker: str = MATCHER_MARKERS[r['matcher']]
        filled: bool = r['list'] in FILLED_LISTS
        rate: float = float(r['found.rate'])
        yerr: Tuple[float, float] = (rate - float(r['found.lo95']), float(r['found.hi95']) - rate)
        if drawn(r, which, 'candidates'):
            mark(ax, x_candidates(r), rate, marker, colour, yerr=yerr, capsize=1.5, size=CURVE_MARKER_PX, filled=filled)
        if drawn(r, which, 'seconds'):
            mark(bx, float(r['cost.t_total_s']), rate, marker, colour, yerr=yerr, capsize=1.5, size=CURVE_MARKER_PX, filled=filled)
        handles.append(Line2D([], [], linestyle='', marker=marker, markersize=CURVE_MARKER_PX * PX, **marker_style(colour, filled), label=r['label']))
    a: plt.Axes
    label: str
    for a, label in ((ax, 'candidates checked per photo'), (bx, 'time per photo (s)')):
        a.set_xscale('log')
        a.set_xlabel(label)
        a.set_ylabel('found (%)')
        page.percent_axis(a)
    page.panel_titles([ax, bx], ['candidates', 'seconds'])
    if handles:
        page.legend_below(fig, handles, ncol=min(LEGEND_COLUMNS, len(handles)))
    listed: List[pd.Series] = [r for _, r in arms.iterrows() if which in r['figures'].split(',')]
    skipped: List[str] = [left_out(r) for r in listed if not (drawn(r, which, 'candidates') and drawn(r, which, 'seconds'))]
    photos: List[int] = sorted({int(r['found.needed']) for r in shown})
    page.log_values(f'found_vs_cost_{which}', {'photos': ', '.join(map(str, photos)) or 'none drawn', 'not drawn': ' | '.join(skipped) or 'none'})
    path: Path = figure_check.save_checked(fig, out / f'found_vs_cost_{which}')
    plt.close(fig)
    return path


def cell(r: pd.Series, role: str, text: Callable[[], str]) -> str:
    """A table cell that reads the role `role`: `text()` when the role is complete; TODO, the partial count, or a dash when the arm has no such line."""
    s: str = state(r, role)
    if s == 'partial':
        ran: int = int(r[f'{role}.ran'])
        return f'partial {ran}/{int(r[f"{role}.needed"])}: {int(r[f"{role}.found"])}/{ran}'
    return {'none': lambda: DASH, 'todo': lambda: TODO, 'ok': text}[s]()


def value(r: pd.Series, column: str, fmt: str) -> str:
    """A number of the cost line in the format `fmt`; the cell states of `cell`, a dash where the number does not exist."""
    return cell(r, 'cost', lambda: DASH if pd.isna(r[f'cost.{column}']) else fmt.format(float(r[f'cost.{column}'])))


def count_cell(r: pd.Series, role: str) -> str:
    """'<found>/<needed>' of the role."""
    return cell(r, role, lambda: f'{int(r[f"{role}.found"])}/{int(r[f"{role}.needed"])}')


def source_cell(r: pd.Series, role: str) -> str:
    """The cache, the mask recipe and the stage 2 entry (its prefix) the role reads; a dash when the arm has no such line."""
    return DASH if state(r, role) == 'none' else f'{r[f"{role}.cache"]}, {r[f"{role}.seg"]}, {str(r[f"{role}.s2"]).rstrip("-")}'


def table_cells(arms: pd.DataFrame) -> Cells:
    """A line per arm: found (screen, every photo), the cost numbers, and where found and cost each come from."""
    head: List[str] = ['Method', 'Found (screen) [95%]', 'Found: cache, seg, stage 2', 'Found (every photo)', 'Candidates checked', 'Expected candidates (scan)',
                       'Stage 2 list', 'Read MP/photo', 's/photo', 'Timed on', 'Found where timed', 'Cost: cache, seg, stage 2']
    rows: List[List[str]] = []
    r: pd.Series
    for _, r in arms.iterrows():
        found: str = cell(r, 'found', lambda: f'{int(r["found.found"])}/{int(r["found.needed"])}, {pct(r["found.rate"])} [{pct(r["found.lo95"])}, {pct(r["found.hi95"])}]')
        rows.append([r['arm'], found, source_cell(r, 'found'), count_cell(r, 'all'), value(r, 'windows_checked', '{:.1f}'),
                     value(r, 'windows_expected', '{:.1f}') if r['ranked'] == 'no' else DASH, value(r, 'windows_listed', '{:.1f}'), value(r, 'read_mp', '{:.1f}'),
                     value(r, 't_total_s', '{:.2f}'), DASH if pd.isna(r['cost.timed_on']) else r['cost.timed_on'], count_cell(r, 'cost'), source_cell(r, 'cost')])
    return Cells(head, rows)


def notes() -> List[str]:
    """What the columns of the table are."""
    return [f'Found (screen): the 729 photos of the screening list; found = NCC >= {screening.FOUND_NCC}.',
            'Candidates: a ranked method at the candidates it checked; an exhaustive scan at the expected number over a scan order that does not know the place '
            '((N+1)/2 found, N not found).',
            'Seconds: stage 1 + stage 2 search (median) + stage 3, the map build (once a slide) not in them; the right panel draws only times measured on '
            + ', '.join(SECONDS_FROM) + '.',
            'Found and cost come from the caches named in their columns; where they differ, x and y are different runs.']


def report(table: Path, out: Path, name: str) -> int:
    """Count the table file and write arms.tsv, table.md, table_pipeline.tex and the figures into `out`."""
    t: pd.DataFrame = read_table(table)
    arms: pd.DataFrame = measure_arms(t, str(table))
    out.mkdir(parents=True, exist_ok=True)
    arms.to_csv(out / 'arms.tsv', sep='\t', index=False, float_format='%.4f')
    cells: Cells = table_cells(arms)
    md: List[str] = [f'# {name}', ''] + notes() + ['', '## pipeline', ''] + markdown(cells)
    (out / 'table.md').write_text('\n'.join(md) + '\n')
    (out / 'table_pipeline.tex').write_text(tex(cells, 'l' + 'r' * (len(cells.head) - 1)))
    print('\n'.join(md), flush=True)
    which: str
    for which in FIGURES:
        found_vs_cost(arms, which, out)
    return 0
