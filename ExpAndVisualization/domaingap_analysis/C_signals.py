"""C_signals -- step C: which signal to depend on, and does it hold on the real photos? Every report of the folders C/ (common/layout.py).
C1 (`C1_phase_or_amplitude`, `a`): does a matcher follow the phase or the amplitude (`swap_examples`).
C2 (`common/tolerance.py`): the tolerance curves: `C2_tolerance_sim` (`tol_sim`) on the SIMULATIONS (scale and turn errors on sim-ad-chroma4, imaging strength on
the WSI + `sim-imaging-x<k>`; the real photo is never used); `C2_tolerance_photo` (`tol_photo`) the scale and turn panels of C2 sim on the real photos (the photo aligned by
H with the error added, plus `photo:raw`); its verdict reads C2 sim's report (`all` reports C2 sim first). Both score into the space `tolerance` (`results/scores/spaces/tolerance/`).
C3 (`C3_signal_r100`, `r100`): R@100 of each signal at one band (8 + 24) and of uni2 on the real photos, aligned by H (hollow, `turn-known`: a ceiling) and at the
photo's own scale and turn (filled, `photo:raw`, `realistic`: the conclusion), with the paired tables of lp-8+24 against each other signal (report only); the P group (P_GROUP:
the xP2 target's signals as one matcher) beside them, report only.
C4 (`C4_confusion`, `confusion`, report only, not in `all`; never `score` it): per signal of C3 the scores of the true place against those of the confusers (`score_dist`) and
example photos with their top confusers (`confusers`; `common/confusion_figures.py`), from the existing score files.
C5 (`C5_offset`, `offset`, report only, not in `all`; score only to fill the wsi:raw leaves of OFFSET_ORDER): per signal of OFFSET_ORDER (the kept signals, uni2 and the counter-example poc-4-48) the z and R@100 of the true
place against the offset of its centre, for the same domain (`wsi:raw`), the photo aligned by H and the photo as it is, with the searched-shift and the shift-0 measure
(`common/offset.py`), from the existing score files. The same curves for the CoAE features are D2 (`D_coae.py`).
XC (`XC3_signal_r100`, `XC4_confusion`, `XC5_offset`; `xc_r100`, `xc_confusion`, `xc_offset`): the reports of C3, C4 and C5 on the PLISM evaluation set (`plism256`), written to `XC/`, by name only, never part of `all`:
`score xc_r100,xc_offset` (XC4 reads the same leaves and is never scored), `report xc_r100,xc_confusion,xc_offset`.

    python -m ExpAndVisualization.domaingap_analysis.C_signals <score|report> [a|tol_sim|tol_photo|r100|confusion|offset|xc_r100|xc_confusion|xc_offset|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

import locascope.core.PlotStyle  # noqa: E402,F401  (the shared plot style: Agg, grid on every axis)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.tables import TableSpec                                                   # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                   # noqa: E402
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, FigureSpec, feature_label, figure, flush_headers, mark,   # noqa: E402
                                              style_axes)
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                          # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.confusion_figures import CONFUSERS, PAIRS, SCORE_DIST     # noqa: E402  (the import registers the three figures)
from ExpAndVisualization.domaingap_analysis.common.examples import Place, domain_picture, write_examples      # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset import offset_experiment                           # noqa: E402  (the import registers the figure)
from ExpAndVisualization.domaingap_analysis.common.outside import PHOTO_MARKER, PHOTO_PX, SEARCHED, SHIFT0, ink_of, red_lines   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import (CONTEXT, EVALSET_KI67, EVALSET_PLISM, KNOWN, P_GROUP, PHASE_SIGNALS, R100_CEILING, R100_REAL, REAL, STRATA, back_srcs,   # noqa: E402
                                                                   combine, grid_srcs, interval_of, paired, row_of, turn_of)
from ExpAndVisualization.domaingap_analysis.common.tolerance import photo_experiment, sim_experiment          # noqa: E402

SIX: Tuple[str, ...] = ('photo', 'swap-PaWp', 'swap-WaPp', 'sim-ad-chroma4', 'swap-SaWp', 'swap-WaSp')
LP: str = 'sig:lp-8+24'                                             # the phase family
GREY: str = 'sig:grey'                                              # the intensity family, one member
BP: str = 'phase:cofig-tw1-8'                                       # the intensity family, the other member (bp1-8-wimg)
CONFUSER_FEATURES: Tuple[str, ...] = (GREY, LP)                     # the rows of the C4 confusers examples, grey first
EXAMPLE_EVALSET: str = 'tile256'                                    # the evaluation set the `swap_examples` places are queries of
EXAMPLE_STRATUM: str = 'hard'                                     # the stratum the `swap_examples` photos are taken from
EXAMPLE_SOURCE: str = 'photo:raw'                                   # the query source whose ranks choose them (recipe: the spec's, `realistic`)
EXAMPLE_K: int = 100                                                # "finds" = the centre-aligned rank of the true place <= this (the rank-100 line every figure draws)
EXAMPLE_SEED: int = 20261204                                        # the seeded draw of the `swap_examples` place of each group
#: (label in the file name, finder feature, other feature) of the `swap_examples` groups: the finder's rank <= EXAMPLE_K and the other's > EXAMPLE_K
EXAMPLE_GROUPS: Tuple[Tuple[str, str, str], ...] = (('lp-finds-grey', LP, GREY), ('grey-finds-lp', GREY, LP), ('lp-finds-bp', LP, BP), ('bp-finds-lp', BP, LP))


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
        'C1_phase_or_amplitude', 'Does a matcher follow the phase or the amplitude of an image? (photo / wsi / simulator swaps)', 'tile256',
        sources, turn_of(sources),
        matchers + ('sig:grad', 'sig:ngf', 'phase:cofig-pc', BP), (REAL, KNOWN),
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN), *pairs),
        (FigureSpec('swap_examples', REAL),), claim=CLAIMS['a'], verdict=verdict_a)


CLAIMS: Dict[str, str] = {
    'a': CONTEXT + '\n\n(a) CLAIM. The identity of a place is in the phase, not in the amplitude. TEST. On amplitude-phase swaps a matcher follows the phase: z(X amplitude + WSI phase) - z(WSI) has an '
         'interval that contains 0 and z(WSI amplitude + X phase) - z(X) has an interval that contains 0, X = the simulation (pixel-aligned: the main read; the photo pair carries H\'s error). '
         'Does not hold = the matcher follows the amplitude. CONTROLS. The simulator pair is the reference; the real pair is listed (a ceiling: `H` geometry). EXAMPLES. The four photos of '
         '`swap_examples` are chosen by a rule, written on 2026-12-04 before the photos it picks were seen: the phase family (`sig:lp-8+24`) against each member of the intensity '
         'family (`sig:grey`, `phase:cofig-tw1-8` = bp1-8-wimg); of the hard photos (`photo:raw`, `realistic`, the centre-aligned rank of the true place), per pair one photo where '
         'lp finds the place within rank 100 and the other does not, and one the other way, each a seeded draw among those that qualify; descriptive, no verdict reads them. '
         'bp1-8-wimg is in the rank tables of C1, not in its verdict. IF IT DOES NOT HOLD. "The identity '
         'is carried by phase and amplitude together; phase alone still finds the place (S_phasetiles)": phase stays the choice, justified by contrast invariance being given by construction.'}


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


# ----------------------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------------------

def choose_examples(pq: pd.DataFrame, recipe: str) -> Dict[str, Optional[Tuple[str, float, float]]]:
    """Per label of EXAMPLE_GROUPS the chosen query of the per-query frame `pq` (the centre-aligned `rank` of the true place, as the C4 examples read it): of the queries of
    EXAMPLE_STRATUM under `recipe` with a finite rank in the EXAMPLE_SOURCE rows of the group's finder and other feature, those where the finder has rank <= EXAMPLE_K and the
    other has rank > EXAMPLE_K; one of them by the seeded draw `random.Random(f'{EXAMPLE_SEED}:{label}')` over the sorted qids (as strings). The number that qualified is
    printed per group. Value (qid, finder's rank, other's rank); None when the group is empty."""
    sub: pd.DataFrame = pq[(pq['recipe'] == recipe) & (pq['group'] == EXAMPLE_STRATUM)]
    chosen: Dict[str, Optional[Tuple[str, float, float]]] = {}
    label: str
    finder: str
    other: str
    for label, finder, other in EXAMPLE_GROUPS:
        ranks: List[pd.Series] = [sub[sub['row'] == row_of(f, EXAMPLE_SOURCE)].drop_duplicates('qid').set_index('qid')['rank'].astype(np.float64) for f in (finder, other)]
        both: pd.DataFrame = pd.concat(ranks, axis=1, keys=['finder', 'other'], join='inner').dropna()
        hit: pd.Series = (both['finder'] <= float(EXAMPLE_K)) & (both['other'] > float(EXAMPLE_K))
        qids: List[str] = sorted(str(q) for q in both.index[hit.to_numpy()])
        print(f'swap_examples: {label}: {len(qids)} queries of {EXAMPLE_STRATUM} qualify (finder {finder}, other {other}, {EXAMPLE_SOURCE}, {recipe})', flush=True)
        qid: str = random.Random(f'{EXAMPLE_SEED}:{label}').choice(qids) if qids else ''
        chosen[label] = (qid, float(both['finder'][qid]), float(both['other'][qid])) if qids else None
    return chosen


@figure('swap_examples')
def swap_examples(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The images of the six domains of C1 at four places: what the swap does to a photo. The places are chosen by `choose_examples` from the ranks of `pq` (per group of
    EXAMPLE_GROUPS one place where the finder is within rank EXAMPLE_K and the other is not: lp against grey and against bp1-8-wimg, both ways, a seeded draw each). One PNG per chosen query in the evaluation set and domain of SIX, `swap_<label>_<slide>_<index>_<domain>.png` in
    `out` (`<slide>` the first 8 characters of the slide name): the image at its native pixels, nothing drawn on it. A group with no query is said and not written. Returns the
    first path written."""
    chosen: Dict[str, Optional[Tuple[str, float, float]]] = choose_examples(pq, spec.recipe)
    places: List[Place] = []
    label: str
    finder: str
    other: str
    for label, finder, other in EXAMPLE_GROUPS:
        pick: Optional[Tuple[str, float, float]] = chosen[label]
        if pick is None:
            print(f'swap_examples: no query of {EXAMPLE_STRATUM} is in the group {label} (finder {finder}, other {other}, {EXAMPLE_SOURCE}, {spec.recipe}) -- no example written', flush=True)
            continue
        places.append((f'swap_{label}', pick[0], f', rank {finder} {pick[1]:.0f}, {other} {pick[2]:.0f}'))
    written: List[Path] = write_examples('swap_examples', EXAMPLE_EVALSET, places, tuple(domain_picture(d) for d in SIX), out)
    if not written:
        raise ValueError(f'swap_examples: no example written: {chosen}')
    return written[0]


# ----------------------------------------------------------------------------------------------------------------------------------
# C3: R@100 of each signal on the real photos, aligned by H (a ceiling) and at the photo's own scale and turn (the conclusion)
# ----------------------------------------------------------------------------------------------------------------------------------

#: the signals of C3 (and of C2 sim / C2 photo) at ONE band, 8 + 24 (poc's rings 4-48: `common/signals.py`), in the order drawn, then the FM
SIGNAL_ORDER: Tuple[str, ...] = ('sig:grey', 'sig:bp-8+24', 'sig:mono-8+24', 'sig:poc-4-48', 'sig:lp-8+24', 'fm:uni2-cls_avg')
R100_ORDER: Tuple[str, ...] = SIGNAL_ORDER[:-1] + PHASE_SIGNALS + (P_GROUP,) + SIGNAL_ORDER[-1:]    # C3's x axis: the signals, pc and bp1-8-wimg, the P group, uni2 last (C4 confusion draws the same lines)
R100_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H')
R100_DODGE: float = 0.12                                    # x distance between the hollow and the filled point of one signal
R100_COLUMN: str = 'R@100_lattice'                          # the column the conclusions read (`core.experiment.REPORT_HEADER` (3))

CLAIMS['r100'] = ('CONTEXT. C2 sim chooses the signal on the simulations; C2 photo and C3 ask whether it holds on the real photos. C3 lists R@100_lattice of each signal at one band '
                  '(8 + 24) and of uni2 on the real photos: aligned by H (`photo:H`, `turn-known`: a ceiling, geometry removed) and as they are (`photo:raw`, '
                  '`realistic`: scale and turn unknown, the conclusion). Descriptive: no verdict. How the story writes it (fixed 2026-12-03, together with C2 sim and C2 photo, '
                  'before they were built): the simulations and the real photos agree -> keep `sig:lp-8+24`; they disagree -> "the simulations are not enough to choose '
                  'the signal", both listed; another signal beats `sig:lp-8+24` on `photo:raw` -> the choice was wrong, said so. Stated as it is: a scratch run '
                  '(scratch/diag ExpPhaseSeparation) had already shown poc about as good as lp under H and far worse on raw photos before this rule was written. The paired tables '
                  '(sig:lp-8+24 against each other signal, the same queries) are report only: added 2026-12-03 after C3\'s numbers were seen; no verdict. The P group (`sig:cofig`, '
                  'xP2\'s target\'s signals as one matcher: lp 8 + 24, pc, bp1-8-wimg, each channel normalised on its own and weighted 1 / 10) is drawn beside the signals: report only, '
                  'added 2026-12-03 after C3\'s other numbers were seen and before any P group number; its weights were fixed in the change spec before it was scored. It is a '
                  'stand-in for what the target holds, not the training loss.')


def exp_r100(name: str = 'C3_signal_r100', evalset: str = EVALSET_KI67, claim: str = CLAIMS['r100']) -> Experiment:
    """C3: the rank tables of the lines of R100_ORDER on `photo:H` (turn-known) and `photo:raw` (realistic), the searched-shift measure of a `sig:`, and their figure."""
    rows: Dict[str, Tuple[str, ...]] = {r: tuple(row_of(f, s) for f in R100_ORDER) for r, s in (R100_CEILING, R100_REAL)}
    return Experiment(name, 'R@100 of each signal (one band) and of uni2 on the real photos: aligned by H (a ceiling) and as they are (the conclusion)', evalset,
                      R100_SOURCES, turn_of(R100_SOURCES), R100_ORDER, (REAL, KNOWN),
                      (TableSpec('rank', REAL, rows=rows[REAL]), TableSpec('rank', KNOWN, rows=rows[KNOWN]),
                       *(paired(r, row_of('sig:lp-8+24', s), row_of(f, s)) for r, s in (R100_REAL, R100_CEILING) for f in R100_ORDER if f != 'sig:lp-8+24')),
                      (FigureSpec('signal_r100', REAL),), claim=claim)


@figure('signal_r100')
def signal_r100(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the lines of R100_ORDER, y = R@100_lattice with its 95 % interval over slides; filled = `photo:raw` under `realistic` (the conclusion), hollow = `photo:H` under
    `turn-known` (aligned by H: a ceiling), one colour a signal (`ink_of`), a panel a group of the set (hard and easy; PLISM: phone) on one y range. Read from the rank tables of long.tsv; nothing is computed
    here. A (signal, source, stratum) without a row is not drawn and is named in red."""
    labels: Dict[str, str] = dict(spec.labels)
    tabs: Dict[Tuple[str, str], pd.DataFrame] = {k: long_rows(out, 'rank', k[0]) for k in (R100_CEILING, R100_REAL)}
    fig: plt.Figure
    axes: np.ndarray
    groups: List[str] = [g for g, _ in spec.group_weights]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.6), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.22, wspace=0.06)
    missing: List[str] = []
    p: int
    st: str
    for p, st in enumerate(groups):
        ax: plt.Axes = axes[0][p]
        style_axes(ax)
        i: int
        f: str
        for i, f in enumerate(R100_ORDER):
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
        ax.set_xlim(-0.6, len(R100_ORDER) - 0.4)
        ax.set_ylim(0.0, 1.02)
        ax.set_xticks(np.arange(len(R100_ORDER)))
        ax.set_xticklabels([feature_label(f, labels) for f in R100_ORDER],rotation=40, ha='right', rotation_mode='anchor', fontsize=8)
        ax.set_title(st, loc='left', fontsize=9)
        if p == 0:
            ax.set_ylabel('R@100 (lattice)', fontsize=8)
    head_colour: str = 'colour = signal'
    head_shape: str = 'shape = query'
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker=PHOTO_MARKER, color=ink_of(f), ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=feature_label(f, labels)) for f in R100_ORDER]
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
    fig.suptitle('R@100 of each signal (band 8 + 24), the P group (xP2 target, report only) and uni2 on the real photos: aligned by H (hollow, a ceiling) and as they are (filled); 95 % interval over slides',
                 x=0.07, y=0.985, ha='left', fontsize=9, color=INK)
    path: Path = out / 'signal_r100.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------
# C4: where the true place and the confusers overlap per signal, and what the confusers look like (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

CONFUSION_ROWS: Tuple[str, ...] = tuple(row_of(f, s) for f in R100_ORDER for s in R100_SOURCES)      # C3's lines (pc, bp1-8-wimg and the P group too)
CLAIMS['confusion'] = (
    'CONTEXT. C3 gives R@100 of each signal; this shows why: the score of the true place against the scores of everything else, per signal, aligned by H (`photo:H`, '
    '`turn-known`: a ceiling) and as the photo is (`photo:raw`, `realistic`: the conclusion). The more the two distributions overlap above the rank-100 line, the more places are '
    'confused with the true one. x = z against the query\'s own negatives (the recipe\'s weighted mean and sd), y = share (each query mass 1; the true place weighted as '
    'R@100_lattice weighs it, so the share of its mass at rank <= 100 is C3\'s R@100_lattice, printed in each panel; the drawn rank-100 line is the median of the queries\' own thresholds and only approximates it). The examples: strata = group x '
    '(grey hit@100, lp hit@100) on photo:raw, realistic (centre-aligned rank), a rule written on 2026-12-03 before any example was seen: a seeded draw of 2 per stratum. One '
    'stratum is chosen otherwise (grey misses rank 100, lp is within it; listed first): per group the 4 queries of the largest grey rank (ties by qid). That rule was changed on '
    '2026-12-03 AFTER the counts per stratum had been seen, so those examples are chosen to show the failure and are not a random sample. Of each example the top 3 distinct '
    'confusers of each signal. Why phase: whether a matcher follows the phase or the amplitude is C1 (`C1_phase_or_amplitude`, `swap_examples`). '
    'The `pairs` figure (added 2026-12-04, report only) asks per pair of signals (lp-bp1-8-wimg, lp-pc, lp-uni2, and bp1-8-wimg-grey as the control) whether they are fooled by '
    'different places: per query the z of the true place under A and under B against the medians of the queries\' own rank-100 lines (four quadrants, dots marked by whether the '
    'P group finds the place), and, over the query\'s own weighted negatives, the weighted correlation of A\'s and B\'s negative scores (neg_corr) and the share of the '
    'confusers above the rank-100 line that both signals share, by weight (top_overlap); real photos: it describes, it does not select the signals. '
    'A second examples figure (`confusers_families`, added 2026-12-04, the rule written before its photos were seen; the photos redrawn once with a new seed after the first draw had been seen, at the user\'s request) shows the two families of the xP2 target, the phase family '
    '`sig:lp-8+24` and the intensity family `phase:cofig-tw1-8` (bp1-8-wimg), on photo:raw, realistic: only the strata where one finds the place (centre-aligned rank <= 100) and '
    'the other does not, group hard, 2 photos each by a seeded draw (seed 20261205; the first draw, seed 20261204, was seen and replaced) among those that qualify, the count that qualifies printed in the title, the top 3 distinct '
    'confusers of each signal as above. '
    'Descriptive: no verdict. Report only, from the existing score files.')

#: the signals of the C4 families examples figure: the phase family, then the intensity family; the selection strategy of `core.card.confusion.SELECTIONS` it draws by
FAMILY_FEATURES: Tuple[str, ...] = ('sig:lp-8+24', 'phase:cofig-tw1-8')
FAMILY_SELECT: str = 'one-finds-the-other'

#: the rows of the C4 `pairs` figure (`photo:raw`): the pairs (A, B) as consecutive row ids, then the row that marks the dots (the P group; `core.experiment.pair_rows`)
PAIRS_ROWS: Tuple[str, ...] = tuple(row_of(f, 'photo:raw') for f in ('sig:lp-8+24', 'phase:cofig-tw1-8', 'sig:lp-8+24', 'phase:cofig-pc', 'sig:lp-8+24', 'fm:uni2-cls_avg',
                                                                      'phase:cofig-tw1-8', 'sig:grey', P_GROUP))


#: the figures of C4: the score distributions, the examples of grey and lp, the examples where one family finds and the other does not, the pairs
CONFUSION_FIGURES: Tuple[FigureSpec, ...] = (
    FigureSpec(SCORE_DIST, REAL, rows=CONFUSION_ROWS, frame=SCORE_DIST, columns=(R100_CEILING, R100_REAL)),
    FigureSpec(CONFUSERS, REAL, rows=tuple(row_of(f, 'photo:raw') for f in CONFUSER_FEATURES), frame=CONFUSERS),
    FigureSpec(CONFUSERS, REAL, rows=tuple(row_of(f, 'photo:raw') for f in FAMILY_FEATURES), frame=CONFUSERS, tag='_families', select=FAMILY_SELECT),
    FigureSpec(PAIRS, REAL, rows=PAIRS_ROWS, frame=PAIRS))
#: the figures of XC4 (PLISM): C4's score distributions, families examples (the group `phone`) and pairs; no grey / lp examples
CONFUSION_FIGURES_XC: Tuple[FigureSpec, ...] = (
    FigureSpec(SCORE_DIST, REAL, rows=CONFUSION_ROWS, frame=SCORE_DIST, columns=(R100_CEILING, R100_REAL)),
    FigureSpec(CONFUSERS, REAL, rows=tuple(row_of(f, 'photo:raw') for f in FAMILY_FEATURES), frame=CONFUSERS, tag='_families', select='one-finds-the-other-phone'),
    FigureSpec(PAIRS, REAL, rows=PAIRS_ROWS, frame=PAIRS))


def exp_confusion(name: str = 'C4_confusion', evalset: str = EVALSET_KI67, claim: str = CLAIMS['confusion'], figures: Tuple[FigureSpec, ...] = CONFUSION_FIGURES) -> Experiment:
    """Report only: the rank tables of C3 (the numbers the panels print) and the figures `figures`."""
    rows: Dict[str, Tuple[str, ...]] = {r: tuple(row_of(f, s) for f in R100_ORDER) for r, s in (R100_CEILING, R100_REAL)}
    return Experiment(name, 'Where do the true place and the confusers overlap, per signal, and what do the confusers of grey and of lp look like?', evalset,
                      R100_SOURCES, turn_of(R100_SOURCES), R100_ORDER, (REAL, KNOWN),
                      (TableSpec('rank', REAL, rows=rows[REAL]), TableSpec('rank', KNOWN, rows=rows[KNOWN])),
                      figures, claim=claim)


# ----------------------------------------------------------------------------------------------------------------------------------
# C5: the score and R@100 of the true place against the offset of its centre (report only, from the existing score files; D2 draws the same for the CoAE features)
# ----------------------------------------------------------------------------------------------------------------------------------

#: C5's columns, in C3's order; poc-4-48 is the counter-example (poor on photo:raw in C3, not chosen)
OFFSET_ORDER: Tuple[str, ...] = ('sig:grey', 'sig:poc-4-48', 'sig:lp-8+24') + PHASE_SIGNALS + (SIGNAL_ORDER[-1],)
OFFSET_KINDS: Tuple[Tuple[str, str], ...] = (('_searched', SEARCHED), ('_shift0', SHIFT0))     # (file tag, measure kind); the searched one is C3's
CLAIMS['offset'] = ('CONTEXT. C3 gives R@100_lattice of each signal; this draws what it is made of: the true place offset from the centre by 0, 8, ..., 96 level px, per '
                    'signal, for the same domain (wsi:raw: the scan tile against the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the '
                    'photo as it is (photo:raw, realistic: the conclusion). Top: mean z against the query\'s own negatives with the confusers\' 5-95 % band (mean 0, sd 1 by '
                    'construction) and the mean rank-100 line; bottom: the share of the soft positives of a ring within rank 100. Exactly: R@100_lattice = Σ_r p_r R@100(r) on '
                    'the same queries, p = the lattice weights (stride 128: p_0 about 0.003, p_96 = 0), so the centre hardly enters C3\'s number; R@100(0) is the rank table\'s '
                    'centre-aligned R@100. Two files a stratum: the searched-shift measure (C3\'s; flat within +-64 px by construction, shaded) and shift 0 (the signal\'s own '
                    'tolerance); uni2 has one measure (cosine). The negatives lie >= 1.5 tiles away, so offsets between 96 and 384 px are not measured. '
                    'The features: the signals of C3 that the story keeps (grey, lp 8 + 24, pc, bp1-8-wimg) and uni2, with sig:poc-4-48 as the counter-example (poor on photo:raw in C3, not chosen); '
                    'bp-8+24, mono-8+24 and the P group are not drawn here. This set was fixed on 2026-12-07 after C3\'s numbers had been seen. Descriptive: no verdict. '
                    'Report only, from the existing score files.')


def exp_offset(name: str = 'C5_offset', evalset: str = EVALSET_KI67, claim: str = CLAIMS['offset']) -> Experiment:
    """C5_offset: the signals of C3 that were kept and the counter-example poc-4-48; its searched photo rows are C3's, number for number."""
    return offset_experiment(name, 'How do the score and R@100 of the true place fall as its centre is offset, per signal, in the same domain and across it?', OFFSET_ORDER,
                             OFFSET_KINDS, claim, evalset)


# ----------------------------------------------------------------------------------------------------------------------------------
# XC: the C3 / C4 / C5 reports on PLISM
# ----------------------------------------------------------------------------------------------------------------------------------

CONTEXT_XC: str = ('CONTEXT. XC asks whether the signals chosen on Ki67 (C) hold across the H&E stain x phone gap of PLISM: 13 stain conditions scanned by the Aperio AT2 (the WSI side: the true place '
                   'and every negative read from the scan) and photographed by 6 phones through a microscope, 20 places a condition drawn on the AT2 images. The truth: PLISM registered every '
                   'phone image onto the AT2 image of its place (AKAZE, manual check); each AT2 image is put on its scan by its own stage 3 H, kept where the AT2 image and the scan correlate '
                   '(NCC >= 0.6). A place is kept only where all 6 phones are placed on one centre, so every phone has the same places. No phone photo sets anything. Group: one, `phone`, each of '
                   'a place\'s 6 queries weighted 1/6 (a place weighs 1); the tables also split by phone (`device=<phone>`, weight 1 a query); the interval is over the 13 slides (= stain '
                   'conditions). NOT SHOWN: the phone tiles are PLISM\'s registered and centre-cropped images, not raw photos: their scale differs from the scan by about 0.87 and their turn is '
                   'about 0, so `photo:raw, realistic` here carries a milder geometry than Ki67\'s and the main gap is photometric (stain and device). How it is written (fixed before any XC '
                   'number): the signals rank as in C3 on photo:raw -> the choice holds on H&E phones; another signal beats sig:lp-8+24 on photo:raw -> said so; uni2 is the FM reference. '
                   'Descriptive: no verdict.')
CLAIMS['xc_r100'] = (CONTEXT_XC + ' XC3 lists R@100_lattice of each signal at one band (8 + 24), pc, bp1-8-wimg, the P group and uni2: aligned by H (photo:H, turn-known: a ceiling) and as they are '
                     '(photo:raw, realistic: the conclusion), with the paired tables of lp-8+24 against each other signal.')
CLAIMS['xc_confusion'] = (CONTEXT_XC + ' XC4 draws, per signal of XC3, the scores of the true place against those of the confusers (score_dist), the pairs of signals (pairs: lp-bp1-8-wimg, lp-pc, '
                          'lp-uni2, bp1-8-wimg-grey; the counts are weighted, a place 1) and the examples where one of lp and bp1-8-wimg finds the place and the other does not '
                          '(confusers_families: 2 a stratum, the seeded rule of C4). Report only.')
CLAIMS['xc_offset'] = (CONTEXT_XC + ' XC5 draws the z and R@100 of the true place against the offset of its centre, for the same domain (wsi:raw), photo:H and photo:raw, on the signals of C5 '
                       '(the kept signals, uni2 and the counter-example poc-4-48). Report only.')


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

#: the experiments of `all`, in folder order: C2 sim before C2 photo (C2 photo's verdict reads C2 sim's report)
EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (exp_a(), sim_experiment(), photo_experiment(), exp_r100())}
XC: Tuple[Experiment, ...] = (exp_r100('XC3_signal_r100', EVALSET_PLISM, CLAIMS['xc_r100']),
                              exp_confusion('XC4_confusion', EVALSET_PLISM, CLAIMS['xc_confusion'], CONFUSION_FIGURES_XC),
                              exp_offset('XC5_offset', EVALSET_PLISM, CLAIMS['xc_offset']))      # PLISM: by name only, never part of `all`
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for e in (exp_confusion(), exp_offset()) + XC}}      # C4, C5, XC: report only (XC3, XC5 are scored), by name, never part of `all`
ALIASES: Dict[str, str] = {'a': 'C1_phase_or_amplitude', 'tol_sim': 'C2_tolerance_sim', 'tol_photo': 'C2_tolerance_photo', 'r100': 'C3_signal_r100',
                           'confusion': 'C4_confusion', 'offset': 'C5_offset', 'xc_r100': 'XC3_signal_r100', 'xc_confusion': 'XC4_confusion', 'xc_offset': 'XC5_offset'}


def main() -> int:
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
