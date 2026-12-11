"""The three figures of the confusers (registered into `core.figures.FIGURES`): `score_dist` (the scores of the true place against those of the confusers, per signal),
`confusers` (the drawn photos with their true place and their top confusers) and `pairs` (are two signals fooled by the same places). They draw the frames of `core.card.confusion` (and read `long.tsv` and the tiles); they compute
no statistic."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core import figure_check, page                                                                      # noqa: E402
from ExpAndVisualization.core.card.cells import row_parts                                                                    # noqa: E402
from ExpAndVisualization.core.card.tables import ALL                                                                         # noqa: E402
from ExpAndVisualization.core.card.confusion import (DIST_EDGES, DIST_K, HIT_K, SELECTIONS, TOP, Selection,   # noqa: E402
                                                     outcome_label)
from ExpAndVisualization.core.figures import INK, REFERENCE, FigureSpec, feature_label, figure, marker_style, source_label   # noqa: E402
from ExpAndVisualization.core.picture_grid import EDGE_IN, GAP_IN, LINE_EM, ROW_GAP_IN, TITLE_PAD_IN, PictureGrid, picture_grid   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import ink_of                                                     # noqa: E402

SCORE_DIST: str = 'score_dist'
CONFUSERS: str = 'confusers'
PAIRS: str = 'pairs'
PAIR_FOUND: float = 0.5                         # a dot of the pairs figure is filled when the marking row's hit<DIST_K>_lattice is at least this
PAIRS_ROW_IN: float = 1.90                      # the height of a pair's row, inches
SCORE_ROW_IN: float = 1.30                      # the height of a feature's row of the distributions, inches
PAIRS_DOT: float = 9.0                          # area of a dot of the pairs figure
PAIRS_BINS: int = 20                            # bins of the neg_corr and top_overlap histograms
PAIRS_HIST_ALPHA: float = 0.35                  # both histograms in INK at this alpha (neutral: they are not a feature's)
Y_FLOOR: float = 1e-6
X_PAD: float = 0.5
CONFUSER_INK: str = '#8c8c8c'
FILL_ALPHA: float = 0.35
UNREAD_GREY: int = 200                          # the grey of a tile that does not read
#: (kind, whether an outcome (hit or miss per signal) is of it) of the confusers' files: the first that holds is the outcome's kind
OUTCOME_KINDS: Tuple[Tuple[str, Callable[[Tuple[bool, ...]], bool]], ...] = (('both', all), ('neither', lambda outcome: not any(outcome)), ('one', lambda outcome: True))
FOOT_LINES: int = 2                             # the lines of text under a tile of the confusers
FOOT_LINE_IN: float = page.SMALL_PT * LINE_EM / 72.0
FOOT_IN: float = TITLE_PAD_IN + FOOT_LINES * FOOT_LINE_IN      # the band under a row of tiles of the confusers, inches
LEGEND_BAND_IN: float = 0.25                    # the band under the confusers' grid that holds the figure legend
LEGEND_LW: float = 3.0                          # the line width of a signal's entry in that legend
#: (recipe, source) of a column of the distributions -> its title
COLUMN_TITLES: Dict[Tuple[str, str], str] = {('turn-known', 'photo:H'): 'aligned', ('realistic', 'photo:raw'): 'raw'}


@figure(SCORE_DIST)
def score_dist_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: one file, `score_dist.png`, a row per feature of `spec.rows` (in the order of appearance, the row's y label), a column per (recipe, source) of
    `spec.columns` (`aligned` = the photo aligned by H, turn known, the ceiling: the geometry removed; `raw` = the photo as it is, scale and turn unknown); each panel the shares
    of the true place (the feature's colour) and of the confusers (grey) over z = (s - mu_q) / sd_q against the query's own negatives (the recipe's weighted mean and sd), y = the
    share of a query's mass (each query 1; the true place weighted as R@DIST_K_lattice), log; the dashed line is the rank-DIST_K line (the median over queries of each query's own
    line; the band = the quartiles). A true place with z at or above its query's own rank-DIST_K line ranks within about DIST_K (with non-whole weights the line is off by the weight of
    one pool tile); z outside the end of DIST_EDGES is counted in the end bins; shares below Y_FLOOR are not visible. R@DIST_K_lattice (read from the rank tables of long.tsv, with
    its interval) and the number of queries of each panel are printed in the log. More rows than a page holds go to further pages, `score_dist_p2.png` ... A (feature, column)
    without rows is not drawn and is named in the red note under the figure."""
    labels: Dict[str, str] = dict(spec.labels)
    features: List[str] = list(dict.fromkeys(row_parts(r)[0] for r in spec.rows))
    rid_of: Dict[Tuple[str, str], str] = {(row_parts(r)[0], row_parts(r)[2]): r for r in spec.rows}
    ranks: Dict[str, pd.DataFrame] = {recipe: long_rows(out, 'rank', recipe) for recipe, _ in spec.columns}
    column: str = f'R@{DIST_K}_lattice'
    sub: pd.DataFrame = frame
    shown: pd.DataFrame = sub[sub['share'] > 0]
    x0: float = float(shown['bin_lo'].min()) - X_PAD if len(shown) else float(DIST_EDGES[0])
    x1: float = float(shown['bin_hi'].max()) + X_PAD if len(shown) else float(DIST_EDGES[-1])
    missing: List[str] = []
    slices: List[range] = page.page_slices(len(features), SCORE_ROW_IN, page.PLOT_BASE_IN)
    stems: List[Path] = page.page_stems(out / SCORE_DIST, len(slices))
    first: Optional[Path] = None
    pi: int
    rng: range
    for pi, rng in enumerate(slices):
        fig: plt.Figure
        axes: List[List[plt.Axes]]
        fig, axes = page.new_figure('full', page.PLOT_BASE_IN + SCORE_ROW_IN * len(rng), nrows=len(rng), ncols=len(spec.columns), sharex=True, sharey=True)
        ri: int
        for ri in range(len(rng)):
            f: str = features[rng[ri]]
            ci: int
            recipe: str
            source: str
            for ci, (recipe, source) in enumerate(spec.columns):
                ax: plt.Axes = axes[ri][ci]
                ax.set_yscale('log')
                ax.set_ylim(Y_FLOOR, 1.0)
                ax.set_xlim(x0, x1)
                if ri == len(rng) - 1:
                    ax.set_xlabel(r'$z$')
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
                head: pd.Series = cell.iloc[0]
                if np.isfinite(float(head['t100_p50'])):
                    ax.axvspan(float(head['t100_p25']), float(head['t100_p75']), color=REFERENCE, alpha=0.15, lw=0.0, zorder=1)
                    ax.axvline(float(head['t100_p50']), color=REFERENCE, ls='--', lw=1.0, zorder=4)
                hit: pd.DataFrame = ranks[recipe][(ranks[recipe]['row'] == rid) & (ranks[recipe]['col'] == ALL)]
                values: Dict[str, object] = {'feature': feature_label(f, labels), 'column': COLUMN_TITLES.get((recipe, source), source_label(source)), 'n': int(head['n_queries'])}
                if len(hit):
                    values[column] = f'{float(hit[column].iloc[0]):.3f} [{float(hit[f"{column}_lo"].iloc[0]):.3f}, {float(hit[f"{column}_hi"].iloc[0]):.3f}]'
                page.log_values(SCORE_DIST, values)
            axes[ri][0].set_ylabel(feature_label(f, labels))
        page.grid_headers(axes, [COLUMN_TITLES.get((recipe, source), source_label(source)) for recipe, source in spec.columns], [])
        fig.supylabel('share (%)', fontsize=page.FONT_PT)
        page.percent_axis(axes[0][0], decimals=None)
        saved: Path = figure_check.save_checked(fig, stems[pi], note=list(spec.notes) + (['NOT DRAWN (no scores): ' + ', '.join(missing)] if missing else []))
        first = first if first is not None else saved
        plt.close(fig)
    if first is None:
        raise ValueError(f'{SCORE_DIST}: no feature in spec.rows')
    return first


@figure(PAIRS)
def pairs_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: `pairs_<recipe>.png`, a row of panels per pair of signals (A, B; the pairs of `frame`, in its order; the title of the row is `A vs B`), three panels:
    (scatter) x = z of A, y = z of B against the query's own negatives, one dot a query; the dashed lines are the medians of the queries' own rank-DIST_K lines, so the quadrants
    are: both signals within rank DIST_K, one of them, neither (the counts use each query's own rank line; the dashed lines are only their medians, so dots near a line may sit in
    another quadrant than they are counted in). A dot is filled dark when the marking row (hit<DIST_K>_lattice >= PAIR_FOUND) finds the place, hollow grey when not. (histograms)
    neg_corr = the weighted Pearson correlation, over the query's own negatives, of A's and B's scores; top_overlap = the share of the confusers above the rank-100 line that both
    signals share, by weight; both in one neutral grey. Low = A and B are fooled by different places; neg_corr near 1 = the same confusers (combining only averages noise). The
    quadrant counts (both / A only / B only / neither, and how many of the neither the marking row finds) and the medians of the histograms are printed in the log. Real photos:
    it describes, it does not select the signals. Draws the frame of `core.card.confusion.pair_frame`; computes no statistic but the counts and medians printed. More pairs than a
    page holds go to further pages, `pairs_<recipe>_p2.png` ... Returns the path of the first page (`out` when the frame has no row of the recipe)."""
    labels: Dict[str, str] = dict(spec.labels)
    data: pd.DataFrame = frame[frame['recipe'] == spec.recipe]
    if not len(data):
        print(f'{PAIRS} [{spec.recipe}]: no pair rows; no figure', flush=True)
        return out
    pairs: List[Tuple[str, str]] = list(dict.fromkeys(zip(data['a_row'], data['b_row'])))
    stem: str = f'{PAIRS}_{spec.recipe}'
    slices: List[range] = page.page_slices(len(pairs), PAIRS_ROW_IN, page.PLOT_BASE_IN + page.LEGEND_ROW_IN)
    stems: List[Path] = page.page_stems(out / stem, len(slices))
    handles: List[Line2D] = [Line2D([], [], marker='o', ls='', markersize=5, **marker_style(INK, True), label='found'),
                             Line2D([], [], marker='o', ls='', markersize=5, **marker_style(CONFUSER_INK, False), label='not found'),
                             Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=f'rank-{DIST_K} line')]
    first: Optional[Path] = None
    pi: int
    rng: range
    for pi, rng in enumerate(slices):
        fig: plt.Figure
        axes: List[List[plt.Axes]]
        fig, axes = page.new_figure('full', page.PLOT_BASE_IN + PAIRS_ROW_IN * len(rng) + page.LEGEND_ROW_IN, nrows=len(rng), ncols=3, gridspec_kw={'width_ratios': [2.2, 1.0, 1.0]})
        ri: int
        for ri in range(len(rng)):
            a_row: str
            b_row: str
            a_row, b_row = pairs[rng[ri]]
            fa: str = row_parts(a_row)[0]
            fb: str = row_parts(b_row)[0]
            sub: pd.DataFrame = data[(data['a_row'] == a_row) & (data['b_row'] == b_row)]
            ax: plt.Axes = axes[ri][0]
            ax.set_title(f'{feature_label(fa, labels)} vs {feature_label(fb, labels)}')
            ax.set_xlabel(rf'$z$, {feature_label(fa, labels)}')
            ax.set_ylabel(rf'$z$, {feature_label(fb, labels)}')
            if not len(sub):
                ax.text(0.5, 0.5, 'no queries', transform=ax.transAxes, ha='center', va='center', color=INK)
                continue
            x: np.ndarray = sub['z_a'].to_numpy(np.float64)
            y: np.ndarray = sub['z_b'].to_numpy(np.float64)
            tx: float = float(sub['t100_a'].median())
            ty: float = float(sub['t100_b'].median())
            found: np.ndarray = sub['hit_p'].to_numpy(np.float64) >= PAIR_FOUND
            wt: np.ndarray = sub['qweight'].to_numpy(np.float64)
            ax.scatter(x[~found], y[~found], s=PAIRS_DOT, facecolors='none', edgecolors=CONFUSER_INK, linewidths=page.MARKER_EDGE_PT, zorder=2)
            ax.scatter(x[found], y[found], s=PAIRS_DOT, facecolors=INK, edgecolors=INK, linewidths=page.MARKER_EDGE_PT, zorder=3)
            ax.axvline(tx, color=REFERENCE, ls='--', lw=1.0, zorder=1)
            ax.axhline(ty, color=REFERENCE, ls='--', lw=1.0, zorder=1)
            a_ok: np.ndarray = x >= tx
            b_ok: np.ndarray = y >= ty
            neither: np.ndarray = ~a_ok & ~b_ok
            values: Dict[str, object] = {'pair': f'{feature_label(fa, labels)} vs {feature_label(fb, labels)}', 'both': f'{float(wt[a_ok & b_ok].sum()):g}',
                                         'A_only': f'{float(wt[a_ok & ~b_ok].sum()):g}', 'B_only': f'{float(wt[~a_ok & b_ok].sum()):g}', 'neither': f'{float(wt[neither].sum()):g}',
                                         'neither_found': f'{float(wt[neither & found].sum()):g}'}
            col: str
            ci: int
            for ci, col in enumerate(('neg_corr', 'top_overlap')):
                hx: plt.Axes = axes[ri][1 + ci]
                vals: np.ndarray = sub[col].to_numpy(np.float64)
                shown: np.ndarray = np.isfinite(vals)
                vals = vals[shown]
                hx.hist(vals, weights=wt[shown], bins=np.linspace(0.0 if col == 'top_overlap' else -1.0, 1.0, PAIRS_BINS + 1), color=INK, alpha=PAIRS_HIST_ALPHA)
                hx.set_xlabel(col)
                if ci == 0:
                    hx.set_ylabel('queries')
                values[f'median_{col}'] = f'{float(np.median(vals)):.2f}' if len(vals) else 'none'
            page.log_values(stem, values)
        page.legend_below(fig, handles, ncol=3)
        saved: Path = figure_check.save_checked(fig, stems[pi], note=spec.notes)
        first = first if first is not None else saved
        plt.close(fig)
    if first is None:
        raise ValueError(f'{PAIRS}: no pair in the frame')
    return first


def under_tile(ax: plt.Axes, line: int, text: str, colour: str) -> None:
    """Writes `text` centred under the panel `ax`, as line `line` (0 the upper) of the foot band."""
    drop_pt: float = (TITLE_PAD_IN + line * FOOT_LINE_IN) * 72.0
    ax.annotate(text, xy=(0.5, 0.0), xycoords='axes fraction', xytext=(0.0, -drop_pt), textcoords='offset points', ha='center', va='top', fontsize=page.SMALL_PT, color=colour)


@figure(CONFUSERS)
def confusers_figure(frame: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """How to read it: `confusers<tag>_<recipe>.png`, from the frame rows of its own `select`: a row per chosen query (the outcomes of the strategy, then the draws; an
    empty outcome is a row that says `none`), the columns the query tile, the true place and per row id of `spec.rows` its top TOP confusers. Strata = hit or miss
    (centre-aligned rank <= HIT_K) per signal; when the strategy's outcomes are of more than one kind of OUTCOME_KINDS (every signal finds the place: `both`, none does:
    `neither`, otherwise: `one`), each kind has its own file, `confusers<tag>_<recipe>_<kind>.png`. Under each tile: the query `#<index>` (the query's index in its slide); the
    true place a line per signal, in the order of `spec.rows`, `rank <r>` and a check mark (rank <= HIT_K) or a cross; a confuser `rank <r>` and `rot <degrees>`, the turn of the
    query it was scored against. The signal's lines and confusers are in its colour (`ink_of`), named in the legend under the figure. A candidate scored against the query turned
    k times is shown turned back (np.rot90(tile, -k)): in the query's direction. A tile that cannot be read says `does not read`. A confuser within the set's `same_place`
    of a higher one is skipped (distinct places). The slide, the way the query was chosen, the stratum, z, rank, label and turns of each tile, the strategy's rule and the counts
    that qualify are printed in the log. More rows than a page holds go to further pages, `..._p2.png` ... Returns the path of the first page saved (`out` when nothing is
    drawn)."""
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
    sub: pd.DataFrame = data
    base: str = f'{CONFUSERS}{spec.tag}_{spec.recipe}'
    outcomes: List[Tuple[bool, ...]] = selection.outcomes(len(rids))
    kinds: List[str] = [next(kind for kind, holds in OUTCOME_KINDS if holds(o)) for o in outcomes]
    files: Dict[str, List[Tuple[str, Optional[int]]]] = {}      # file stem -> its rows (outcome, draw); draw None: the outcome has no query
    counts: Dict[str, int] = {}                                 # outcome label -> how many queries qualify
    outcome: Tuple[bool, ...]
    kind: str
    for outcome, kind in zip(outcomes, kinds):
        name: str = outcome_label(features, outcome)
        draws: List[int] = sorted(int(d) for d in sub.loc[sub['outcome'] == name, 'draw'].unique())
        files.setdefault(f'{base}_{kind}' if len(set(kinds)) > 1 else base, []).extend([(name, d) for d in draws] if draws else [(name, None)])
        counts[name] = int(sub.loc[sub['outcome'] == name, 'stratum_n'].iloc[0]) if draws else 0
    page.log_values(base, {'source': source, 'rule': selection.rule(features).strip(), 'qualifying': counts,
                           'same_place_px': f'{float(es.config["same_place"]) * TILE:g}'})
    panel_in: float = (page.WIDTHS['full'] - 2.0 * EDGE_IN - (n_cols - 1) * GAP_IN) / n_cols
    row_in: float = panel_in + FOOT_IN + ROW_GAP_IN
    pages: List[Tuple[str, Path, List[Tuple[str, Optional[int]]]]] = []     # (file stem, the page's path stem, its rows)
    file_stem: str
    lines: List[Tuple[str, Optional[int]]]
    for file_stem, lines in files.items():
        slices: List[range] = page.page_slices(len(lines), row_in, 2.0 * EDGE_IN + LEGEND_BAND_IN)
        pages += [(file_stem, path, [lines[i] for i in rng]) for path, rng in zip(page.page_stems(out / file_stem, len(slices)), slices)]
    handles: List[Line2D] = [Line2D([], [], color=ink_of(f), lw=LEGEND_LW, label=feature_label(f, labels)) for f in features]
    first: Optional[Path] = None
    stem: str
    page_path: Path
    chunk: List[Tuple[str, Optional[int]]]
    for stem, page_path, chunk in pages:
        grid: PictureGrid = picture_grid('full', [[1] * n_cols for _ in chunk], [[''] * n_cols for _ in chunk], [FOOT_IN] * len(chunk), legend_in=LEGEND_BAND_IN)
        ax: plt.Axes
        for ax in [a for row in grid.axes for a in row]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('off')
        li: int
        draw: Optional[int]
        for li, (name, draw) in enumerate(chunk):
            if draw is None:
                grid.axes[li][0].text(0.0, 0.5, 'none', transform=grid.axes[li][0].transAxes, ha='left', va='center', color=INK)
                page.log_values(stem, {'outcome': name, 'rows': 'none'})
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
            page.log_values(stem, {'row': f'#{int(q["index"])}', 'slide': str(q['slide'])[:8], 'outcome': name, 'chosen': f'{got["chosen"].iloc[0]}: {draw + 1} of {int(got["stratum_n"].iloc[0])}'})
            # the query, its index under it
            grid.axes[li][0].axis('on')
            grid.axes[li][0].imshow(blank if made is None else made[0])
            page.picture(grid.axes[li][0])
            under_tile(grid.axes[li][0], 0, f'#{int(q["index"])}', INK)
            if made is None:
                grid.axes[li][0].text(0.5, 0.5, 'no query tile', transform=grid.axes[li][0].transAxes, ha='center', va='center', color=INK)
            # the true place
            if true_key is None:
                grid.axes[li][1].text(0.5, 0.5, 'no true place', transform=grid.axes[li][1].transAxes, ha='center', va='center', fontsize=page.SMALL_PT, color=INK)
            else:
                grid.axes[li][1].axis('on')
                grid.axes[li][1].imshow(tiles[true_key])
                page.picture(grid.axes[li][1])
                if not readable[true_key]:
                    grid.axes[li][1].text(0.5, 0.5, 'does not read', transform=grid.axes[li][1].transAxes, ha='center', va='center', fontsize=page.SMALL_PT, color=INK)
                n: int
                rid: str
                for n, rid in enumerate(rids):
                    if (rid, 0) in cand.index:
                        true_row: pd.Series = cand.loc[(rid, 0)]
                        true_rank: float = float(true_row['rank'])
                        under_tile(grid.axes[li][1], n, f'rank {true_rank:.0f} {"✓" if true_rank <= HIT_K else "✗"}', ink_of(features[n]))
                        page.log_values(stem, {'row': f'#{int(q["index"])}', 'tile': 'true place', 'feature': feature_label(features[n], labels), 'z': f'{float(true_row["z"]):.2f}',
                                               'rank': f'{float(true_row["rank"]):.0f}'})
            # the confusers
            for n, rid in enumerate(rids):
                slot: int
                for slot in range(1, TOP + 1):
                    ax = grid.axes[li][2 + n * TOP + slot - 1]
                    if (rid, slot) not in cand.index:
                        continue
                    row: pd.Series = cand.loc[(rid, slot)]
                    turn: int = int(row['turn'])
                    ax.axis('on')
                    ax.imshow(np.rot90(tiles[(rid, slot)], -turn))
                    page.picture(ax)
                    under_tile(ax, 0, f'rank {float(row["rank"]):.0f}', ink_of(features[n]))
                    under_tile(ax, 1, f'rot {turn * 90}°', ink_of(features[n]))
                    page.log_values(stem, {'row': f'#{int(q["index"])}', 'tile': f'{feature_label(features[n], labels)} #{slot}', 'label': str(row['label']), 'turn': turn,
                                           'z': f'{float(row["z"]):.2f}', 'rank': f'{float(row["rank"]):.0f}'})
                    if not readable[(rid, slot)]:
                        ax.text(0.5, 0.5, 'does not read', transform=ax.transAxes, ha='center', va='center', fontsize=page.SMALL_PT, color=INK)
        grid.fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
        saved: Path = figure_check.save_checked(grid.fig, page_path, note=spec.notes)
        first = first if first is not None else saved
        plt.close(grid.fig)
    if first is None:
        raise ValueError(f'{CONFUSERS}: no row drawn')
    return first
