"""D_signal_validation -- does the chosen signal hold on the real photos?
D1 (tolerance curves on the real photos: the scale and turn panels of C1, the same axes, lines and colours; the photo aligned by H, then the error added): not built yet, no
experiment here.
D2 (`D_signal_r100`, `signal_r100`): R@100 of each signal at one band (8 + 24) and of uni2 on the real photos, aligned by H (hollow, `turn-known`: a ceiling) and at the
photo's own scale and turn (filled, `photo:raw`, `realistic`: the conclusion). Aux: `D_a_phase_is_structure` (`swap_examples`: does a matcher follow the phase or the
amplitude), the ladder table `D_c_local_phase_ladder` (poc -> bp -> lpe -> lp -> pooling, and the `select` table), `D_d_amplitude` (amplitude kept against phase only).

    python -m ExpAndVisualization.domaingap_analysis.D_signal_validation <score|report> [a|ladder|d|r100|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.tables import TableSpec, table                                            # noqa: E402
from ExpAndVisualization.core.evalsets.queries import grid_source                                            # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                   # noqa: E402
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, FigureSpec, feature_label, figure, flush_headers, mark,   # noqa: E402
                                              style_axes)
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                          # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import PHOTO_MARKER, PHOTO_PX, SEARCHED, ink_of, red_lines      # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import (CONTEXT, F0_BAND, KNOWN, REAL, SIMS, STRATA, back_srcs, combine, grid_srcs, interval_of, paired,   # noqa: E402
                                                                   recipe_for, row_of, turn_of)

SIX: Tuple[str, ...] = ('photo', 'swap-PaWp', 'swap-WaPp', 'sim-ad-chroma4', 'swap-SaWp', 'swap-WaSp')
F0_SWEEP: Tuple[str, ...] = ('2', '4', '6', '8', '12', '16', '24', '32', '48', '4+16', '8+24', '8+32', '16+48')
SIGMAS: Tuple[str, ...] = ('0.35', '0.55', '0.75')
EXAMPLES: Tuple[Tuple[str, int], ...] = (('S1151088', 150), ('S1104233', 20))                              # the two photos of the `swap_examples` figure (slide prefix, index)


# ----------------------------------------------------------------------------------------------------------------------------------
# the experiments
# ----------------------------------------------------------------------------------------------------------------------------------

def exp_a() -> Experiment:
    """(a) Phase is the signal of structure: each matcher on photo / WSI amplitude-phase swaps, the simulator pair (S, pixel-aligned) as the reference."""
    matchers: Tuple[str, ...] = ('sig:grey', 'fm:uni2-cls_avg', 'fm:gigapath-cls_avg', COAE_XP2, 'sig:lp-8+24')
    pairs: List[TableSpec] = []
    m: str
    for m in ('sig:grey', 'fm:uni2-cls_avg', 'fm:gigapath-cls_avg', 'sig:lp-8+24'):
        # the matcher follows the phase  <=>  z(XaWp) ~ z(wsi) and z(WaXp) ~ z(X)
        # the swaps are on the scan's grid (`H` / `invH-H`): a ceiling, so under `turn-known`
        pairs += [paired(KNOWN, row_of(m, 'swap-PaWp:invH-H'), row_of(m, 'wsi:invH-H')), paired(KNOWN, row_of(m, 'swap-WaPp:invH-H'), row_of(m, 'photo:H')),
                  paired(KNOWN, row_of(m, 'swap-SaWp:invH-H'), row_of(m, 'wsi:invH-H')), paired(KNOWN, row_of(m, 'swap-WaSp:invH-H'), row_of(m, 'sim-ad-chroma4:invH-H'))]
    sources: Tuple[str, ...] = back_srcs(SIX) + grid_srcs(SIX) + ('wsi:invH-H', 'wsi:invH', 'wsi:raw')
    return Experiment(
        'D_a_phase_is_structure', 'Does a matcher follow the phase or the amplitude of an image? (photo / wsi / simulator swaps)', 'tile256',
        sources, turn_of(sources),
        matchers + ('sig:grad', 'sig:ngf', 'phase:cofig-pc'), (REAL, KNOWN),
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN), *pairs),
        (FigureSpec('swap_examples', REAL),), claim=CLAIMS['a'], verdict=verdict_a)


def ladder(f0: str) -> Tuple[str, ...]:
    """The one-change-at-a-time ladder of a band: BLPOC of the log-Gabor band's rings, band-pass image, cos phi, the local phase vector, then its pooling."""
    lo, hi = F0_BAND[f0]
    return (f'sig:poc-{lo}-{hi}', f'sig:bp-{f0}', f'sig:lpe-{f0}', f'sig:lp-{f0}', f'sig:lp-{f0}/p4', f'sig:lp-{f0}/p16')


def exp_c() -> Experiment:
    """(c) What local phase is and where it beats band phase agreement: the ladder (each step one change), then the band sweep."""
    steps: Tuple[str, ...] = tuple(s for f0 in F0_BAND for s in ladder(f0))
    sweep: Tuple[str, ...] = tuple(f'sig:lp-{f}' for f in F0_SWEEP) + tuple(f'sig:lp-{f}@{s}' for f in ('8', '24') for s in SIGMAS if s != '0.55')
    sources: Tuple[str, ...] = grid_srcs(('photo', 'wsi') + SIMS) + ('photo:H', 'wsi:raw')
    pairs: List[TableSpec] = []
    f0: str
    for f0 in F0_BAND:
        lad: Tuple[str, ...] = ladder(f0)
        i: int
        for i in range(1, len(lad)):
            # step i against the one before it (the pooling steps are against the default pooling lp-<f0>)
            a: str = lad[i]
            b: str = lad[i - 1] if i <= 3 else lad[3]
            s: str
            for s in ('photo:raw', 'sim-ad-chroma4:invH', 'sim-ood-heavy:invH', 'sim-ood-soft:invH'):
                pairs.append(paired(REAL, row_of(a, s), row_of(b, s)))
        pairs.append(paired(REAL, row_of(lad[3], 'photo:raw'), row_of(lad[0], 'photo:raw')))      # the last step of the ladder against the first: the claim's own test
    return Experiment(
        'D_c_local_phase_ladder', 'What does local phase add over band phase agreement: spatial comparison, local amplitude, orientation, pooling; and which band?', 'tile256',
        sources, turn_of(sources), tuple(dict.fromkeys(steps + sweep)), (REAL, KNOWN),
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN), TableSpec('select', REAL, rows=('sig:lp-*|*shift searched|*',)), *pairs), (),
        claim=CLAIMS['c'], verdict=verdict_c)


def exp_d() -> Experiment:
    """(d) Amplitude kept against phase only: each pair differs only in the amplitude."""
    pairs: List[TableSpec] = []
    s: str
    f0: str
    for f0 in F0_BAND:
        lo, hi = F0_BAND[f0]
        for s in ('photo:raw', 'photo:H', 'sim-ad-chroma4:invH', 'sim-ood-heavy:invH', 'sim-ood-soft:invH'):
            pairs += [paired(recipe_for(s), row_of(f'sig:mono-{f0}', s), row_of(f'sig:lp-{f0}', s)), paired(recipe_for(s), row_of(f'sig:poc-{lo}-{hi}/w', s), row_of(f'sig:poc-{lo}-{hi}', s))]
    feats: Tuple[str, ...] = (tuple(f'sig:mono-{f0}' for f0 in F0_BAND) + tuple(f'sig:lp-{f0}' for f0 in F0_BAND) + tuple(f'sig:poc-{lo}-{hi}/w' for lo, hi in F0_BAND.values())
                              + tuple(f'sig:poc-{lo}-{hi}' for lo, hi in F0_BAND.values()) + tuple(f'sig:bp-{f0}' for f0 in F0_BAND) + ('phase:cofig-tw1-8', 'phase:cofig-tw5-48'))
    sources: Tuple[str, ...] = grid_srcs(('photo', 'wsi') + SIMS) + ('photo:H', 'wsi:raw')
    return Experiment(
        'D_d_amplitude', 'Where does keeping the amplitude lose against phase alone (twins = photometric, siblings = photo:H vs photo:raw)?', 'tile256',
        sources, turn_of(sources), feats, (REAL, KNOWN),
        (TableSpec('rank', REAL), TableSpec('parts', REAL), *pairs), (), claim=CLAIMS['d'], verdict=verdict_d)


CLAIMS: Dict[str, str] = {
    'a': CONTEXT + '\n\n(a) CLAIM. The identity of a place is in the phase, not in the amplitude. TEST. On amplitude-phase swaps a matcher follows the phase: z(X amplitude + WSI phase) - z(WSI) has an '
         'interval that contains 0 and z(WSI amplitude + X phase) - z(X) has an interval that contains 0, X = the simulation (pixel-aligned: the main read; the photo pair carries H\'s error). '
         'Does not hold = the matcher follows the amplitude. CONTROLS. The simulator pair is the reference; the real pair is listed (a ceiling: `H` geometry). IF IT DOES NOT HOLD. "The identity '
         'is carried by phase and amplitude together; phase alone still finds the place (E)": phase stays the choice, justified by contrast invariance being given by construction.',
    'c': CONTEXT + '\n\n(c) CLAIM. Local phase beats the global phase agreement of the same band; the ladder says which step contributes. TEST. The last step (local phase vector) against the first '
         '(BLPOC) on `photo:raw`: the lower end of the interval of the difference in R@100_lattice > 0, in each of the three bands. Does not hold = the last step is not better than the first. '
         'The selection rule (the band chosen on the simulations alone must rank in the first third on `photo:raw` and its Spearman must have a lower end above 0) is read from the `select` '
         'table by hand: the table has the Spearman without an interval, so it is not in the verdict. IF IT DOES NOT HOLD. "Local phase is as good as the band phase agreement; it is chosen because '
         'it is a map that can be learned (CoAE\'s reconstruction target)".',
    'd': CONTEXT + '\n\n(d) CLAIM. The version that keeps the amplitude loses to the phase-only version on the real photos. TEST. For every pair that differs only in the amplitude, the upper end of the '
         'interval of the paired difference in R@100_lattice on `photo:raw` is below 0. Does not hold = a pair with no such loss. IF IT DOES NOT HOLD. "They are equally accurate; the phase-only '
         'version does not need the contrast to be estimated".'}


def verdict_a(long: pd.DataFrame) -> str:
    """`sig:lp-8+24` follows the phase on the simulator pair: both intervals of the z difference contain 0 (the photo pair is not in the verdict)."""
    m: str = 'sig:lp-8+24'
    pairs: List[Tuple[str, str]] = [(row_of(m, 'swap-SaWp:invH-H'), row_of(m, 'wsi:invH-H')), (row_of(m, 'swap-WaSp:invH-H'), row_of(m, 'sim-ad-chroma4:invH-H'))]
    out: List[Optional[bool]] = []
    st: str
    for st in STRATA:
        ivs: List[Optional[Tuple[float, float]]] = [interval_of(long, KNOWN, a, b, st, 'z') for a, b in pairs]
        out.append(None if any(i is None for i in ivs) else all(i[0] <= 0.0 <= i[1] for i in ivs if i is not None))
    return combine(out, f'{m}, simulator pair, turn-known')


def verdict_c(long: pd.DataFrame) -> str:
    """The last step of the ladder beats the first on photo:raw in each band (the lower end of the R@100_lattice difference above 0)."""
    out: List[Optional[bool]] = []
    st: str
    for st in STRATA:
        ivs: List[Optional[Tuple[float, float]]] = []
        f0: str
        for f0 in F0_BAND:
            lad: Tuple[str, ...] = ladder(f0)
            ivs.append(interval_of(long, REAL, row_of(lad[3], 'photo:raw'), row_of(lad[0], 'photo:raw'), st, 'hit100_lattice'))
        out.append(None if any(i is None for i in ivs) else all(i[0] > 0.0 for i in ivs if i is not None))
    return combine(out, 'lp against BLPOC, photo:raw, every band')


def verdict_d(long: pd.DataFrame) -> str:
    """Every amplitude-kept signal loses to its phase-only twin on photo:raw (the upper end of the R@100_lattice difference below 0)."""
    out: List[Optional[bool]] = []
    st: str
    for st in STRATA:
        ivs: List[Optional[Tuple[float, float]]] = []
        f0: str
        for f0 in F0_BAND:
            lo, hi = F0_BAND[f0]
            ivs.append(interval_of(long, REAL, row_of(f'sig:mono-{f0}', 'photo:raw'), row_of(f'sig:lp-{f0}', 'photo:raw'), st, 'hit100_lattice'))
            ivs.append(interval_of(long, REAL, row_of(f'sig:poc-{lo}-{hi}/w', 'photo:raw'), row_of(f'sig:poc-{lo}-{hi}', 'photo:raw'), st, 'hit100_lattice'))
        out.append(None if any(i is None for i in ivs) else all(i[1] < 0.0 for i in ivs if i is not None))
    return combine(out, 'every amplitude-kept signal against its phase-only twin, photo:raw')


# ----------------------------------------------------------------------------------------------------------------------------------
# the selection rule: read on the simulated columns only
# ----------------------------------------------------------------------------------------------------------------------------------

@table('select')
def select_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The local-phase band chosen on the simulators alone: for each candidate (the rows of `spec.rows`, a searched-shift measure) the mean over `SIMS` (invH geometry) of the median z;
    the winner is the largest. Listed with the candidate's median z on `photo:raw` and both rankings, and the Spearman of the two; the real photo changes nothing."""
    sub: pd.DataFrame = pq[pq['recipe'] == spec.recipe]
    feats: List[str] = [f for f in dict.fromkeys(sub['feature']) if any(fnmatch.fnmatchcase(r, p) for r in sub[sub['feature'] == f]['row'] for p in spec.rows)]
    out: List[Dict[str, Any]] = []
    f: str
    for f in feats:
        g: pd.DataFrame = sub[(sub['feature'] == f) & sub['measure'].str.endswith(SEARCHED)]
        med: Callable[[str], float] = lambda src: float(g[g['source'] == src]['z'].median())
        out.append({'row': f, 'sim_score': float(np.nanmean([med(grid_source(s)) for s in SIMS])), 'photo_raw_median_z': med('photo:raw')})
    t: pd.DataFrame = pd.DataFrame(out)
    if not len(t):
        return t
    t['sim_rank'] = t['sim_score'].rank(ascending=False)
    t['photo_rank'] = t['photo_raw_median_z'].rank(ascending=False)
    t['col'] = 'median z, searched shift'
    t.loc[t['sim_rank'] == 1, 'col'] = 'WINNER on the simulators'
    t = t.sort_values('sim_rank')
    rho: float = float(t['sim_score'].corr(t['photo_raw_median_z'], method='spearman'))
    today: pd.DataFrame = t[t['row'] == 'sig:lp-8+24']
    summary: Dict[str, Any] = {'row': 'Spearman(simulator order, photo order); today (8+24) photo rank', 'col': 'summary', 'sim_score': rho,
                               'photo_rank': float(today['photo_rank'].iloc[0]) if len(today) else float('nan')}
    return pd.concat([t, pd.DataFrame([summary])], ignore_index=True)


# ----------------------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------------------

@figure('swap_examples')
def swap_examples(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The images of the six domains of (a) side by side at two places: what the swap does to a photo."""
    from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, load_geometry             # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.domains import domain_image                                     # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.sets import EvalSet                                             # noqa: PLC0415
    from ExpAndVisualization.core.paths import EVALSET_ROOT                                                # noqa: PLC0415
    from ExpAndVisualization.core.slides.reading import open_slide                                         # noqa: PLC0415
    es: EvalSet = EvalSet.load(EVALSET_ROOT / 'tile256')
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(EXAMPLES), len(SIX), figsize=(3 * len(SIX), 2.6 * len(EXAMPLES)), squeeze=False)
    r: int
    for r, (slide, index) in enumerate(EXAMPLES):
        hit: pd.DataFrame = es.queries[es.queries['slide'].str.startswith(slide) & (es.queries['index'] == index)]
        c: int
        d: str
        if not len(hit):
            for c in range(len(SIX)):
                axes[r][c].axis('off')
            continue
        q: pd.Series = hit.iloc[0]
        reader: Any = open_slide(str(q['slide']), DATASET)
        ctx: QueryContext = QueryContext(q, reader, load_geometry(q, reader))
        for c, d in enumerate(SIX):
            img: Any = domain_image(ctx, d)
            axes[r][c].axis('off')
            if img is not None:
                axes[r][c].imshow(img)
                axes[r][c].set_title(d if r == 0 else '', fontsize=8)
    path: Path = out / 'swap_examples.png'
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------
# D2: R@100 of each signal on the real photos, aligned by H (a ceiling) and at the photo's own scale and turn (the conclusion)
# ----------------------------------------------------------------------------------------------------------------------------------

#: the signals of D2 (and of C1 / D1 later) at ONE band, 8 + 24 (poc's rings 4-48 = F0_BAND['8+24']), in the order drawn, then the FM
SIGNAL_ORDER: Tuple[str, ...] = ('sig:grey', 'sig:bp-8+24', 'sig:mono-8+24', 'sig:poc-4-48', 'sig:lp-8+24', 'fm:uni2-cls_avg')
R100_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H')
R100_CEILING: Tuple[str, str] = (KNOWN, 'photo:H')          # hollow: the photo aligned by H, the turn known
R100_REAL: Tuple[str, str] = (REAL, 'photo:raw')            # filled: the photo as it is, the four quarter turns candidates (the conclusion)
R100_DODGE: float = 0.12                                    # x distance between the hollow and the filled point of one signal
R100_COLUMN: str = 'R@100_lattice'                          # the column the conclusions read (`core.experiment.REPORT_HEADER` (3))

CLAIMS['r100'] = ('CONTEXT. C chooses the signal on the simulations; D asks whether it holds on the real photos. D2 lists R@100_lattice of each signal at one band '
                  '(8 + 24) and of uni2 on the real photos: aligned by H (`photo:H`, `turn-known`: a ceiling, geometry removed) and as they are (`photo:raw`, '
                  '`realistic`: scale and turn unknown, the conclusion). Descriptive: no verdict. How the story writes it (fixed 2026-12-03, together with C1 and D1, '
                  'which are not built yet): the simulations and the real photos agree -> keep `sig:lp-8+24`; they disagree -> "the simulations are not enough to choose '
                  'the signal", both listed; another signal beats `sig:lp-8+24` on `photo:raw` -> the choice was wrong, said so. Stated as it is: a scratch run '
                  '(scratch/diag ExpPhaseSeparation) had already shown poc about as good as lp under H and far worse on raw photos before this rule was written.')


def exp_r100() -> Experiment:
    """D2: the rank tables of the signals of SIGNAL_ORDER on `photo:H` (turn-known) and `photo:raw` (realistic), the searched-shift measure of a `sig:`, and their figure."""
    rows: Dict[str, Tuple[str, ...]] = {r: tuple(row_of(f, s) for f in SIGNAL_ORDER) for r, s in (R100_CEILING, R100_REAL)}
    return Experiment('D_signal_r100', 'R@100 of each signal (one band) and of uni2 on the real photos: aligned by H (a ceiling) and as they are (the conclusion)', 'tile256',
                      R100_SOURCES, turn_of(R100_SOURCES), SIGNAL_ORDER, (REAL, KNOWN),
                      (TableSpec('rank', REAL, rows=rows[REAL]), TableSpec('rank', KNOWN, rows=rows[KNOWN])), (FigureSpec('signal_r100', REAL),), claim=CLAIMS['r100'])


@figure('signal_r100')
def signal_r100(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the signals of SIGNAL_ORDER, y = R@100_lattice with its 95 % interval over slides; filled = `photo:raw` under `realistic` (the conclusion), hollow = `photo:H` under
    `turn-known` (aligned by H: a ceiling), one colour a signal (`ink_of`), hard and easy panels on one y range. Read from the rank tables of long.tsv; nothing is computed
    here. A (signal, source, stratum) without a row is not drawn and is named in red."""
    labels: Dict[str, str] = dict(spec.labels)
    tabs: Dict[Tuple[str, str], pd.DataFrame] = {k: long_rows(out, 'rank', k[0]) for k in (R100_CEILING, R100_REAL)}
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(1, len(STRATA), figsize=(11.0, 4.6), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.22, wspace=0.06)
    missing: List[str] = []
    p: int
    st: str
    for p, st in enumerate(STRATA):
        ax: plt.Axes = axes[0][p]
        style_axes(ax)
        i: int
        f: str
        for i, f in enumerate(SIGNAL_ORDER):
            colour: str = ink_of(f)
            key: Tuple[str, str]
            for key in (R100_CEILING, R100_REAL):
                tab: pd.DataFrame = tabs[key]
                hit: pd.DataFrame = tab[(tab['col'] == st) & (tab['row'] == row_of(f, key[1]))]
                if not len(hit):
                    missing.append(f'{feature_label(f, labels)} {key[1]} {st}')
                    continue
                x: float = i + (-R100_DODGE if key == R100_CEILING else R100_DODGE)
                y: float = float(hit[R100_COLUMN].iloc[0])
                err: Tuple[float, float] = (y - float(hit[f'{R100_COLUMN}_lo'].iloc[0]), float(hit[f'{R100_COLUMN}_hi'].iloc[0]) - y)
                if key == R100_REAL:
                    mark(ax, x, y, PHOTO_MARKER, colour, yerr=err, capsize=2.0, size=PHOTO_PX)
                else:
                    ax.errorbar([x], [y], yerr=[[err[0]], [err[1]]], fmt='none', ecolor=colour, capsize=2.0, zorder=2)
                    ax.plot([x], [y], marker=PHOTO_MARKER, ls='', markersize=PHOTO_PX * PX, markerfacecolor='white', markeredgecolor=colour, markeredgewidth=1.2, zorder=3)
        ax.set_xlim(-0.6, len(SIGNAL_ORDER) - 0.4)
        ax.set_ylim(0.0, 1.02)
        ax.set_xticks(np.arange(len(SIGNAL_ORDER)))
        ax.set_xticklabels([feature_label(f, labels) for f in SIGNAL_ORDER], rotation=40, ha='right', rotation_mode='anchor', fontsize=8)
        ax.set_title(st, loc='left', fontsize=9)
        if p == 0:
            ax.set_ylabel('R@100 (lattice)', fontsize=8)
    head_colour: str = 'colour = signal'
    head_shape: str = 'shape = query'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, color=ink_of(f), ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=feature_label(f, labels)) for f in SIGNAL_ORDER]
    handles += [Line2D([], [], ls='', label=head_shape),
                Line2D([], [], marker=PHOTO_MARKER, color=INK_SOFT, ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label='filled: photo:raw, realistic (the conclusion)'),
                Line2D([], [], marker=PHOTO_MARKER, ls='', markersize=MARKER_PX * PX, markerfacecolor='white', markeredgecolor=INK_SOFT, markeredgewidth=1.2,
                       label='hollow: photo:H, turn-known (CEILING: aligned by H)')]
    leg: Any = axes[0][-1].legend(handles=handles, fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0, labelspacing=1.0)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    flush_headers(leg, [head_colour, head_shape])
    if missing:
        red_lines(fig, ['NOT DRAWN (no rank row): ' + ', '.join(missing)])
    fig.suptitle('R@100 of each signal (band 8 + 24) and of uni2 on the real photos: aligned by H (hollow, a ceiling) and as they are (filled); 95 % interval over slides',
                 x=0.07, y=0.985, ha='left', fontsize=9, color=INK)
    path: Path = out / 'signal_r100.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (exp_r100(), exp_a(), exp_c(), exp_d())}
NAMED: Dict[str, Experiment] = dict(EXPERIMENTS)
ALIASES: Dict[str, str] = {'r100': 'D_signal_r100', 'a': 'D_a_phase_is_structure', 'ladder': 'D_c_local_phase_ladder', 'd': 'D_d_amplitude'}


def main() -> int:
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
