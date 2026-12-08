"""The three figures of the confusers (registered into `core.figures.FIGURES`): `score_dist` (the scores of the true place against those of the confusers, per signal),
`confusers` (the drawn photos with their true place and their top confusers) and `pairs` (are two signals fooled by the same places). They draw the frames of `core.card.confusion` (and read `long.tsv` and the tiles); they compute
no statistic."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.cells import row_parts                                                                    # noqa: E402
from ExpAndVisualization.core.card.confusion import (DIST_EDGES, DIST_K, HIT_K, SELECTIONS, TOP, Selection,   # noqa: E402
                                                     outcome_label)
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, REFERENCE, FigureSpec, feature_label, figure, style_axes,   # noqa: E402
                                              wrapped_suptitle)
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import ink_of, red_lines                                          # noqa: E402

SCORE_DIST: str = 'score_dist'
CONFUSERS: str = 'confusers'
PAIRS: str = 'pairs'
PAIR_FOUND: float = 0.5                         # a dot of the pairs figure is filled when the marking row's hit<DIST_K>_lattice is at least this
PAIRS_IN: Tuple[float, float] = (8.2, 3.2)    # width of one stratum's three panels and height of a pair's row, inches
PAIRS_DOT: float = 9.0                          # area of a dot of the pairs figure
PAIRS_BINS: int = 20                            # bins of the neg_corr and top_overlap histograms
PAIRS_HIST_ALPHA: float = 0.35                  # both histograms in INK at this alpha (neutral: they are not a feature's)
PAIRS_TEXT_Y: float = -0.32                     # the quadrant counts below a scatter panel (axes fraction, under the x label), one a line
PAIRS_TEXT_STEP: float = 0.11
Y_FLOOR: float = 1e-6
X_PAD: float = 0.5
CONFUSER_INK: str = '#8c8c8c'
FILL_ALPHA: float = 0.35
PANEL_IN: Tuple[float, float] = (5.6, 2.3)      # width and height of a panel of the distributions, inches
TILE_IN: float = 1.55                           # inches a tile in the examples figure
TITLE_IN: float = 0.75                          # inches above a tile for its title
UNREAD_GREY: int = 200                          # the grey of a tile that does not read
TITLE_CHARS: int = 28                           # characters a line of a tile's title
LABEL_TEXT: Dict[str, str] = {'true': 'true place', 'pool': 'pool', 'pool_wrong': 'pool, query turned {k}x90', 'pos_wrong': 'TRUE place, query turned {k}x90',
                              'other_pos': "another photo's place", 'other_soft': "near another photo's place"}
#: (recipe, source) of a column of the distributions -> its title
COLUMN_TITLES: Dict[Tuple[str, str], str] = {('turn-known', 'photo:H'): 'photo:H, turn-known: CEILING (aligned by H, turn known)',
                                             ('realistic', 'photo:raw'): 'photo:raw, realistic: the conclusion (scale and turn unknown)'}


@figure(SCORE_DIST)
def score_dist_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """One file a stratum (`spec.group_weights`: the set's groups), `score_dist_<stratum>.png`: a row per feature of `spec.rows` (in the order of appearance), a column per (recipe, source) of
    `spec.columns`; each panel the shares of the true place (the feature's colour) and of the confusers (grey) over z, log y, the rank-DIST_K line (median over queries, band =
    quartiles) and R@DIST_K_lattice read from the rank tables of long.tsv. A (feature, column) without rows is not drawn and is named in red. Returns the last path."""
    labels: Dict[str, str] = dict(spec.labels)
    features: List[str] = list(dict.fromkeys(row_parts(r)[0] for r in spec.rows))
    rid_of: Dict[Tuple[str, str], str] = {(row_parts(r)[0], row_parts(r)[2]): r for r in spec.rows}
    ranks: Dict[str, pd.DataFrame] = {recipe: long_rows(out, 'rank', recipe) for recipe, _ in spec.columns}
    column: str = f'R@{DIST_K}_lattice'
    path: Path = out
    stratum: str
    for stratum in [g for g, _ in spec.group_weights]:
        sub: pd.DataFrame = frame[frame['stratum'] == stratum]
        shown: pd.DataFrame = sub[sub['share'] > 0]
        x0: float = float(shown['bin_lo'].min()) - X_PAD if len(shown) else float(DIST_EDGES[0])
        x1: float = float(shown['bin_hi'].max()) + X_PAD if len(shown) else float(DIST_EDGES[-1])
        fig: plt.Figure
        axes: np.ndarray
        fig, axes = plt.subplots(len(features), len(spec.columns), figsize=(PANEL_IN[0] * len(spec.columns), PANEL_IN[1] * len(features)), squeeze=False, sharex=True, sharey=True)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.05, wspace=0.06, hspace=0.14)
        missing: List[str] = []
        ri: int
        f: str
        for ri, f in enumerate(features):
            ci: int
            recipe: str
            source: str
            for ci, (recipe, source) in enumerate(spec.columns):
                ax: plt.Axes = axes[ri][ci]
                style_axes(ax)
                ax.set_yscale('log')
                ax.set_ylim(Y_FLOOR, 1.0)
                ax.set_xlim(x0, x1)
                if ri == 0:
                    ax.set_title(COLUMN_TITLES.get((recipe, source), f'{source}, {recipe}'), fontsize=9)
                if ci == 0:
                    ax.set_ylabel(f'{feature_label(f, labels)}\nshare (log)', fontsize=8)
                if ri == len(features) - 1:
                    ax.set_xlabel('z = (s - mu_q) / sd_q', fontsize=8)
                rid: Optional[str] = rid_of.get((f, source))
                cell: pd.DataFrame = sub[(sub['row'] == rid) & (sub['recipe'] == recipe)]
                if not len(cell):
                    missing.append(f'{feature_label(f, labels)} {source} {recipe}')
                    continue
                kind: str
                colour: str
                for kind, colour in (('confuser', CONFUSER_INK), ('positive', ink_of(f))):
                    k: pd.DataFrame = cell[cell['kind'] == kind].sort_values('bin_lo')
                    edges: np.ndarray = np.append(k['bin_lo'].to_numpy(dtype=np.float64), float(k['bin_hi'].iloc[-1]))
                    y: np.ndarray = np.maximum(k['share'].to_numpy(dtype=np.float64), Y_FLOOR)
                    steps: np.ndarray = np.append(y, y[-1])
                    ax.fill_between(edges, Y_FLOOR, steps, step='post', color=colour, alpha=FILL_ALPHA, lw=0.0, zorder=2)
                    ax.step(edges, steps, where='post', color=colour, lw=0.9, zorder=3)
                first: pd.Series = cell.iloc[0]
                if np.isfinite(float(first['t100_p50'])):
                    ax.axvspan(float(first['t100_p25']), float(first['t100_p75']), color=REFERENCE, alpha=0.15, lw=0.0, zorder=1)
                    ax.axvline(float(first['t100_p50']), color=REFERENCE, ls='--', lw=1.0, zorder=4)
                hit: pd.DataFrame = ranks[recipe][(ranks[recipe]['row'] == rid) & (ranks[recipe]['col'] == stratum)]
                text: str = f'n = {int(first["n_queries"])}'
                if len(hit):
                    text = f'{column} {float(hit[column].iloc[0]):.3f} [{float(hit[f"{column}_lo"].iloc[0]):.3f}, {float(hit[f"{column}_hi"].iloc[0]):.3f}]  {text}'
                ax.text(0.01, 0.97, text, transform=ax.transAxes, ha='left', va='top', fontsize=7, color=INK, zorder=5)
        if missing:
            red_lines(fig, ['NOT DRAWN (no scores): ' + ', '.join(missing)])
        wrapped_suptitle(fig, f'Score of the true place (colour) and of the confusers (grey) per signal, {stratum}: x = z = (s - mu_q) / sd_q against the query\'s own negatives (the '
                              f'recipe\'s weighted mean and sd), y = share of a query\'s mass (each query 1; the true place weighted as R@{DIST_K}_lattice), log; dashed = rank '
                              f'{DIST_K} (median over queries of each query\'s own line; band = quartiles)', 10)
        note: str = (f'A true place with z at or above its query\'s own rank-{DIST_K} line ranks within about {DIST_K} (with non-whole weights the line is off by the weight of one '
                     f'pool tile); the exact share is {column} in the panel. z outside [{DIST_EDGES[0]:g}, {DIST_EDGES[-1]:g}] is counted in the end bins. Shares below {Y_FLOOR:g} '
                     'are not visible.')
        fig.text(0.08, 0.0, textwrap.fill(note, 190), ha='left', va='top', fontsize=7, color=INK_SOFT)
        path = out / f'score_dist_{stratum}.png'
        fig.savefig(path, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
    return path


@figure(PAIRS)
def pairs_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """`pairs_<recipe>.png`: a row of panels per pair of signals (A, B; the pairs of `frame`, in its order), per stratum (`spec.group_weights`) three panels: (scatter) x = z of A, y = z of B,
    one dot a query, dashed lines at the medians of the queries' own rank-DIST_K lines (the four quadrants; below the panel, under its x label, the counts and, on a second line,
    'neither' with how many of them the marking row finds), a dot filled dark when the marking row (hit<DIST_K>_lattice >= PAIR_FOUND) finds the place, hollow grey when not; (histograms) neg_corr and
    top_overlap of the queries in one neutral grey, the median printed. Draws the frame of `core.card.confusion.pair_frame`; computes no statistic but the counts and medians printed. Returns the path
    (`out` when the frame has no row of the recipe)."""
    labels: Dict[str, str] = dict(spec.labels)
    data: pd.DataFrame = frame[frame['recipe'] == spec.recipe]
    if not len(data):
        print(f'{PAIRS} [{spec.recipe}]: no pair rows; no figure', flush=True)
        return out
    pairs: List[Tuple[str, str]] = list(dict.fromkeys(zip(data['a_row'], data['b_row'])))
    groups: List[str] = [g for g, _ in spec.group_weights]
    n_cols: int = 3 * len(groups)
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(pairs), n_cols, figsize=(PAIRS_IN[0] * len(groups), PAIRS_IN[1] * len(pairs)), squeeze=False,
                             gridspec_kw={'width_ratios': [2.2, 1.0, 1.0] * len(groups)})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.07, wspace=0.32, hspace=0.95)
    pi: int
    a_row: str
    b_row: str
    for pi, (a_row, b_row) in enumerate(pairs):
        fa: str = row_parts(a_row)[0]
        fb: str = row_parts(b_row)[0]
        gi: int
        group: str
        for gi, group in enumerate(groups):
            sub: pd.DataFrame = data[(data['a_row'] == a_row) & (data['b_row'] == b_row) & (data['group'] == group)]
            ax: plt.Axes = axes[pi][3 * gi]
            style_axes(ax)
            title: str = f'{feature_label(fa, labels)} (x) and {feature_label(fb, labels)} (y), {group}'
            ax.set_title(title, fontsize=8, loc='left')
            ax.set_xlabel(f'z of {feature_label(fa, labels)}', fontsize=7)
            ax.set_ylabel(f'z of {feature_label(fb, labels)}', fontsize=7)
            if not len(sub):
                ax.text(0.5, 0.5, 'no queries', transform=ax.transAxes, ha='center', va='center', fontsize=8, color=INK)
                continue
            x: np.ndarray = sub['z_a'].to_numpy(np.float64)
            y: np.ndarray = sub['z_b'].to_numpy(np.float64)
            tx: float = float(sub['t100_a'].median())
            ty: float = float(sub['t100_b'].median())
            found: np.ndarray = sub['hit_p'].to_numpy(np.float64) >= PAIR_FOUND
            wt: np.ndarray = sub['qweight'].to_numpy(np.float64)
            ax.scatter(x[~found], y[~found], s=PAIRS_DOT, facecolors='none', edgecolors=CONFUSER_INK, linewidths=0.6, zorder=2)
            ax.scatter(x[found], y[found], s=PAIRS_DOT, color=INK, linewidths=0.0, zorder=3)
            ax.axvline(tx, color=REFERENCE, ls='--', lw=1.0, zorder=1)
            ax.axhline(ty, color=REFERENCE, ls='--', lw=1.0, zorder=1)
            a_ok: np.ndarray = x >= tx
            b_ok: np.ndarray = y >= ty
            neither: np.ndarray = ~a_ok & ~b_ok
            # below the panel, under the x label: the counts of the four quadrants, then the neither line (inside the panel they lay over the dots)
            counts: List[str] = [f'both: {float(wt[a_ok & b_ok].sum()):g}', f'{feature_label(fa, labels)} only: {float(wt[a_ok & ~b_ok].sum()):g}',
                                 f'{feature_label(fb, labels)} only: {float(wt[~a_ok & b_ok].sum()):g}']
            below: List[str] = ['   '.join(counts), f'neither: {float(wt[neither].sum()):g}, found by the P group: {float(wt[neither & found].sum()):g}']
            li: int
            line: str
            for li, line in enumerate(below):
                ax.text(0.0, PAIRS_TEXT_Y - PAIRS_TEXT_STEP * li, line, transform=ax.transAxes, ha='left', va='top', fontsize=6.5, color=INK)
            col: str
            ci: int
            for ci, (col, name) in enumerate((('neg_corr', 'neg_corr'), ('top_overlap', 'top_overlap'))):
                hx: plt.Axes = axes[pi][3 * gi + 1 + ci]
                style_axes(hx)
                vals: np.ndarray = sub[col].to_numpy(np.float64)
                shown: np.ndarray = np.isfinite(vals)
                vals = vals[shown]
                hx.hist(vals, weights=wt[shown], bins=np.linspace(0.0 if col == 'top_overlap' else -1.0, 1.0, PAIRS_BINS + 1), color=INK, alpha=PAIRS_HIST_ALPHA)
                hx.set_xlabel(name, fontsize=7)
                hx.set_title(f'median {float(np.median(vals)):.2f}' if len(vals) else 'no value', fontsize=7, loc='left')
                if ci == 0:
                    hx.set_ylabel('queries', fontsize=7)
    handles: List[Line2D] = [Line2D([], [], marker='o', ls='', markersize=5, markerfacecolor=INK, markeredgecolor=INK, label=f'found by the P group (hit{DIST_K}_lattice >= {PAIR_FOUND:g})'),
                             Line2D([], [], marker='o', ls='', markersize=5, markerfacecolor='none', markeredgecolor=CONFUSER_INK, label='not found by the P group'),
                             Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=f'median of the queries\' own rank-{DIST_K} lines')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=LEGEND_FONT, frameon=False)
    wrapped_suptitle(fig, f'Are two signals complementary? [{spec.recipe}] A dot is one query: x = z of A\'s, y = z of B\'s true place against the query\'s own negatives; the dashed '
                          f'lines are the medians of the queries\' own rank-{DIST_K} lines, so the quadrants are: both signals within rank {DIST_K}, one of them, neither. neg_corr = the '
                          'weighted Pearson correlation, over the query\'s own negatives, of A\'s and B\'s scores; top_overlap = the share of the confusers above the rank-100 line that both signals share, by weight. '
                          'Low = A and B are fooled by different places (complementary information); neg_corr near 1 = the same confusers (combining only averages noise). '
                          'The counts use each query\'s own rank-100 line; the dashed lines are only their medians, so dots near a line may sit in another quadrant than they are counted in. '
                          'Real photos: describes, does not select the signals.', 10)
    path: Path = out / f'{PAIRS}_{spec.recipe}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


def tile_title(text: str) -> str:
    """The lines of a tile's title, each wrapped to the tile's width."""
    return '\n'.join(textwrap.fill(line, TITLE_CHARS) for line in text.split('\n'))


@figure(CONFUSERS)
def confusers_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """One file a stratum (the `spec.select` strategy's groups), `confusers<tag>_<recipe>_<group>.png`, from the frame rows of its own `select`: a row per chosen query (the outcomes of the strategy, then the draws; an empty outcome is a row that
    says none; the query's title says how it was chosen), the columns the query tile, the true place and per row id of `spec.rows` its top TOP confusers. A candidate scored against the query turned k times is shown
    turned back (np.rot90(tile, -k)): in the query's direction. Returns the last path (`out` when nothing is drawn)."""
    from ExpAndVisualization.core.contract import TILE                                                     # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.context import QueryContext, load_geometry, read_tiles  # noqa: PLC0415  (datasets needs locascope)
    from ExpAndVisualization.core.evalsets.queries import tile_queries                                      # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.sets import EvalSet                                              # noqa: PLC0415
    from ExpAndVisualization.core.paths import EVALSET_ROOT                                                 # noqa: PLC0415
    from ExpAndVisualization.core.slides.reading import open_slide                                          # noqa: PLC0415
    labels: Dict[str, str] = dict(spec.labels)
    rids: Tuple[str, ...] = spec.rows
    selection: Selection = SELECTIONS[spec.select]
    data: pd.DataFrame = frame[(frame['recipe'] == spec.recipe) & frame['row'].isin(rids) & (frame['select'] == spec.select)]
    if not len(data):
        print(f'{CONFUSERS} [{spec.recipe}]: no drawn example of the rows {rids}; no figure', flush=True)
        return out
    sources: Set[str] = {row_parts(r)[2] for r in rids}
    if len(sources) != 1:
        raise ValueError(f'{CONFUSERS}: the rows must share one query source, got {sorted(sources)}')
    source: str = next(iter(sources))
    features: List[str] = [row_parts(r)[0] for r in rids]
    es: EvalSet = EvalSet.load(EVALSET_ROOT / str(data['evalset'].iloc[0]))
    n_cols: int = 2 + len(rids) * TOP
    blank: np.ndarray = np.full((TILE, TILE, 3), UNREAD_GREY, dtype=np.uint8)
    path: Path = out
    group: str
    for group in selection.groups([g for g, _ in spec.group_weights]):
        sub: pd.DataFrame = data[data['group'] == group]
        lines: List[Tuple[str, Optional[int]]] = []                 # (outcome, draw); draw None: the outcome has no query
        counts: Dict[str, int] = {}                                 # outcome label -> how many queries of the group qualify
        outcome: Tuple[bool, ...]
        for outcome in selection.outcomes(len(rids)):
            name: str = outcome_label(features, outcome)
            draws: List[int] = sorted(int(d) for d in sub.loc[sub['outcome'] == name, 'draw'].unique())
            lines += [(name, d) for d in draws] if draws else [(name, None)]
            counts[name] = int(sub.loc[sub['outcome'] == name, 'stratum_n'].iloc[0]) if draws else 0
        fig: plt.Figure
        axes: np.ndarray
        fig, axes = plt.subplots(len(lines), n_cols, figsize=(TILE_IN * n_cols, (TILE_IN + TITLE_IN) * len(lines)), squeeze=False)
        fig.subplots_adjust(left=0.01, right=0.99, top=1.0 - TITLE_IN / ((TILE_IN + TITLE_IN) * len(lines)), bottom=0.01, wspace=0.06, hspace=TITLE_IN / TILE_IN)
        ax: plt.Axes
        for ax in axes.ravel():
            ax.axis('off')
        li: int
        draw: Optional[int]
        for li, (name, draw) in enumerate(lines):
            if draw is None:
                axes[li][0].text(0.0, 0.5, f'{group} {name}: none', transform=axes[li][0].transAxes, ha='left', va='center', fontsize=8, color=INK)
                continue
            got: pd.DataFrame = sub[(sub['outcome'] == name) & (sub['draw'] == draw)]
            qid: str = str(got['qid'].iloc[0])
            q: pd.Series = es.queries[es.queries['qid'].astype(str) == qid].iloc[0]
            reader: Any = open_slide(str(q['slide']), es.slide_dataset)
            made: Any = tile_queries(QueryContext(q, reader, load_geometry(q, reader, es.photos)), [source])[source]
            cand: pd.DataFrame = got.drop_duplicates(['row', 'slot']).set_index(['row', 'slot'])
            true_key: Optional[Tuple[str, int]] = next(((r, 0) for r in rids if (r, 0) in cand.index), None)       # the first row id that has the true place
            wanted: List[Tuple[str, int]] = ([] if true_key is None else [true_key]) + [(r, s) for r in rids for s in range(1, TOP + 1)]     # the true place, then each row's confusers
            present: List[Tuple[str, int]] = [key for key in wanted if key in cand.index]
            yx: np.ndarray = np.array([[float(cand.loc[key, 'top']), float(cand.loc[key, 'left'])] for key in present], dtype=np.float64)
            tiles: Dict[Tuple[str, int], np.ndarray] = {}
            readable: Dict[Tuple[str, int], bool] = {}
            start: int
            batch: np.ndarray
            ok: np.ndarray
            for start, batch, ok in read_tiles(reader, yx, int(q['level']), float(q['ds']), TILE):
                j: int
                for j in range(len(batch)):
                    readable[present[start + j]] = bool(ok[j])
                    tiles[present[start + j]] = batch[j] if ok[j] else blank
            # the query
            axes[li][0].imshow(blank if made is None else made[0])
            head: str = 'query\n' if li == 0 else ''
            axes[li][0].set_title(tile_title(f'{head}{str(q["slide"])[:8]} #{int(q["index"])}\n{name}\n{got["chosen"].iloc[0]}: {draw + 1} of {int(got["stratum_n"].iloc[0])}'
                                             + ('' if made is not None else '\nno query tile')), fontsize=6, color=INK)
            # the true place: one line of z and rank a row id, in the feature's colour
            if true_key is None:
                axes[li][1].text(0.5, 0.5, 'no true place', transform=axes[li][1].transAxes, ha='center', va='center', fontsize=7, color=INK)
            else:
                axes[li][1].imshow(tiles[true_key])
            if li == 0:
                axes[li][1].text(0.5, 1.04 + 0.09 * len(rids), 'true place', transform=axes[li][1].transAxes, ha='center', va='bottom', fontsize=6, color=INK)
            n: int
            rid: str
            for n, rid in enumerate(rids):
                if (rid, 0) not in cand.index:
                    continue
                row: pd.Series = cand.loc[(rid, 0)]
                axes[li][1].text(0.5, 1.02 + 0.09 * (len(rids) - 1 - n), f'{feature_label(features[n], labels)}: z {float(row["z"]):.2f}  rank {float(row["rank"]):.0f}',
                                 transform=axes[li][1].transAxes, ha='center', va='bottom', fontsize=6, color=ink_of(features[n]))
            if true_key is not None and not readable[true_key]:
                axes[li][1].text(0.5, 0.5, 'does not read', transform=axes[li][1].transAxes, ha='center', va='center', fontsize=7, color=INK)
            # the confusers
            for n, rid in enumerate(rids):
                slot: int
                for slot in range(1, TOP + 1):
                    ax = axes[li][2 + n * TOP + slot - 1]
                    if (rid, slot) not in cand.index:
                        continue
                    row = cand.loc[(rid, slot)]
                    turn: int = int(row['turn'])
                    ax.imshow(np.rot90(tiles[(rid, slot)], -turn))
                    head = f'{feature_label(features[n], labels)} #{slot}\n' if li == 0 else ''
                    ax.set_title(tile_title(f'{head}{LABEL_TEXT[str(row["label"])].format(k=turn)}\nz {float(row["z"]):.2f}  rank {float(row["rank"]):.0f}'), fontsize=6,
                                 color=ink_of(features[n]))
                    if not readable[(rid, slot)]:
                        ax.text(0.5, 0.5, 'does not read', transform=ax.transAxes, ha='center', va='center', fontsize=7, color=INK)
        wrapped_suptitle(fig, f'Examples of confusers, {group}: the query ({source}), its true place and the top {TOP} confusers of each signal [{spec.recipe}]; a turned candidate is '
                              f'shown turned back to the query\'s direction{selection.title(features, counts)}', 10)
        note: str = (f'Strata = group x (hit: centre-aligned rank <= {HIT_K}, per signal). {selection.rule(features)}Distinct places: a confuser within '
                     f'{float(es.config["same_place"]) * TILE:g} px (Chebyshev) of a higher one is skipped.')
        fig.text(0.01, 0.0, textwrap.fill(note, 190), ha='left', va='top', fontsize=7, color=INK_SOFT)
        path = out / f'{CONFUSERS}{spec.tag}_{spec.recipe}_{group}.png'
        fig.savefig(path, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
    return path
