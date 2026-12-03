"""D_signal_validation -- does the chosen signal hold on the real photos?
D1 (`D_tolerance`, `tolerance`; `common/tolerance.py`): the tolerance curves on the real photos: the scale and turn panels of C1, the same axes, lines and colours; the query is
the photo aligned by H with the error added, plus `photo:raw`; its verdict reads C1's report (run C's report first).
D2 (`D_signal_r100`, `signal_r100`): R@100 of each signal at one band (8 + 24) and of uni2 on the real photos, aligned by H (hollow, `turn-known`: a ceiling) and at the
photo's own scale and turn (filled, `photo:raw`, `realistic`: the conclusion), with the paired tables of lp-8+24 against each other signal (report only); the P group (P_GROUP:
the xP2 target's signals as one matcher) beside them, report only.
`D_confusion` (`confusion`, report only, not in `all`; never `score` it): per signal of D2 the scores of the true place against those of the confusers (`score_dist`) and example
photos with their top confusers (`confusers`; `common/confusion_figures.py`), from the existing score files.
`D_offset` (`offset`, report only, not in `all`; never `score` it unless the user asks for the P group's wsi:raw): D's main figure, per signal of D2 the z and R@100 of the true
place against the offset of its centre, for the same domain (`wsi:raw`), the photo aligned by H and the photo as it is, with the searched-shift and the shift-0 measure
(`common/offset_figures.py`), from the existing score files.
`D_offset_coae` (`offset_coae`, report only, not in `all`; never `score` it): the same curves, tables and figure for the CoAE step's features (uni2, xV, xP2, RPV2: the tile
specs of `coae_factors.VARIANTS`, one cosine each), from the `tile256` score files E1 wrote; its report folder is step D's.
Aux: `D_a_phase_is_structure` (`swap_examples`: does a matcher follow the phase or the amplitude).

    python -m ExpAndVisualization.domaingap_analysis.D_signal_validation <score|report> [tol|a|r100|confusion|offset|offset_coae|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from PIL import Image                    # noqa: E402

from ExpAndVisualization.core.card.tables import TableSpec                                                   # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                   # noqa: E402
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, FigureSpec, feature_label, figure, flush_headers, mark,   # noqa: E402
                                              style_axes)
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                          # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.coae_factors import FOV_FEATURES, VARIANTS                 # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.confusion_figures import CONFUSERS, SCORE_DIST            # noqa: E402  (the import registers the two figures)
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset_figures import OFFSET                              # noqa: E402  (the import registers the figure)
from ExpAndVisualization.domaingap_analysis.common.outside import PHOTO_MARKER, PHOTO_PX, SEARCHED, SHIFT0, ink_of, red_lines   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import (CONTEXT, KNOWN, P_GROUP, REAL, STRATA, back_srcs, combine, grid_srcs, interval_of, paired,   # noqa: E402
                                                                   row_of, turn_of)
from ExpAndVisualization.domaingap_analysis.common.tolerance import d1_experiment                              # noqa: E402

SIX: Tuple[str, ...] = ('photo', 'swap-PaWp', 'swap-WaPp', 'sim-ad-chroma4', 'swap-SaWp', 'swap-WaSp')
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


CLAIMS: Dict[str, str] = {
    'a': CONTEXT + '\n\n(a) CLAIM. The identity of a place is in the phase, not in the amplitude. TEST. On amplitude-phase swaps a matcher follows the phase: z(X amplitude + WSI phase) - z(WSI) has an '
         'interval that contains 0 and z(WSI amplitude + X phase) - z(X) has an interval that contains 0, X = the simulation (pixel-aligned: the main read; the photo pair carries H\'s error). '
         'Does not hold = the matcher follows the amplitude. CONTROLS. The simulator pair is the reference; the real pair is listed (a ceiling: `H` geometry). IF IT DOES NOT HOLD. "The identity '
         'is carried by phase and amplitude together; phase alone still finds the place (E)": phase stays the choice, justified by contrast invariance being given by construction.'}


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

@figure('swap_examples')
def swap_examples(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The images of the six domains of (a) at two places: what the swap does to a photo. One PNG per example of EXAMPLES in the evaluation set and domain of SIX,
    `swap_<slide>_<index>_<domain>.png` in `out`: the image at its native pixels, nothing drawn on it. Returns the first path written."""
    from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, load_geometry             # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.domains import domain_image                                     # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.sets import EvalSet                                             # noqa: PLC0415
    from ExpAndVisualization.core.paths import EVALSET_ROOT                                                # noqa: PLC0415
    from ExpAndVisualization.core.slides.reading import open_slide                                         # noqa: PLC0415
    es: EvalSet = EvalSet.load(EVALSET_ROOT / 'tile256')
    written: List[Path] = []
    slide: str
    index: int
    for slide, index in EXAMPLES:
        hit: pd.DataFrame = es.queries[es.queries['slide'].str.startswith(slide) & (es.queries['index'] == index)]
        if not len(hit):
            print(f'swap_examples: {slide} index {index} is not a query of {es.root.name} ({es.set_id}) -- row left out', flush=True)      # no file of this example
            continue
        q: pd.Series = hit.iloc[0]
        reader: Any = open_slide(str(q['slide']), DATASET)
        ctx: QueryContext = QueryContext(q, reader, load_geometry(q, reader))
        d: str
        for d in SIX:
            img: Optional[np.ndarray] = domain_image(ctx, d)
            if img is None:
                print(f'swap_examples: {slide} index {index} has no image of domain {d} -- no file written', flush=True)
                continue
            path: Path = out / f'swap_{slide}_{index}_{d}.png'
            Image.fromarray(img).save(path)
            written.append(path)
    if not written:
        raise ValueError(f'swap_examples: no example is a query of {es.root.name} ({es.set_id}): ' + ', '.join(f'{slide} index {index}' for slide, index in EXAMPLES))
    return written[0]


# ----------------------------------------------------------------------------------------------------------------------------------
# D2: R@100 of each signal on the real photos, aligned by H (a ceiling) and at the photo's own scale and turn (the conclusion)
# ----------------------------------------------------------------------------------------------------------------------------------

#: the signals of D2 (and of C1 / D1 later) at ONE band, 8 + 24 (poc's rings 4-48: `common/signals.py`), in the order drawn, then the FM
SIGNAL_ORDER: Tuple[str, ...] = ('sig:grey', 'sig:bp-8+24', 'sig:mono-8+24', 'sig:poc-4-48', 'sig:lp-8+24', 'fm:uni2-cls_avg')
R100_ORDER: Tuple[str, ...] = SIGNAL_ORDER[:-1] + (P_GROUP,) + SIGNAL_ORDER[-1:]    # D2's x axis: the signals, the P group, uni2 last (SIGNAL_ORDER stays: confusion)
R100_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H')
R100_CEILING: Tuple[str, str] = (KNOWN, 'photo:H')          # hollow: the photo aligned by H, the turn known
R100_REAL: Tuple[str, str] = (REAL, 'photo:raw')            # filled: the photo as it is, the four quarter turns candidates (the conclusion)
R100_DODGE: float = 0.12                                    # x distance between the hollow and the filled point of one signal
R100_COLUMN: str = 'R@100_lattice'                          # the column the conclusions read (`core.experiment.REPORT_HEADER` (3))

CLAIMS['r100'] = ('CONTEXT. C chooses the signal on the simulations; D asks whether it holds on the real photos. D2 lists R@100_lattice of each signal at one band '
                  '(8 + 24) and of uni2 on the real photos: aligned by H (`photo:H`, `turn-known`: a ceiling, geometry removed) and as they are (`photo:raw`, '
                  '`realistic`: scale and turn unknown, the conclusion). Descriptive: no verdict. How the story writes it (fixed 2026-12-03, together with C1 and D1, '
                  'before they were built): the simulations and the real photos agree -> keep `sig:lp-8+24`; they disagree -> "the simulations are not enough to choose '
                  'the signal", both listed; another signal beats `sig:lp-8+24` on `photo:raw` -> the choice was wrong, said so. Stated as it is: a scratch run '
                  '(scratch/diag ExpPhaseSeparation) had already shown poc about as good as lp under H and far worse on raw photos before this rule was written. The paired tables '
                  '(sig:lp-8+24 against each other signal, the same queries) are report only: added 2026-12-03 after D2\'s numbers were seen; no verdict. The P group (`sig:cofig`, '
                  'xP2\'s target\'s signals as one matcher: lp 8 + 24, pc, tw, each channel normalised on its own and weighted 1 / 10) is drawn beside the signals: report only, '
                  'added 2026-12-03 after D2\'s other numbers were seen and before any P group number; its weights were fixed in the change spec before it was scored. It is a '
                  'stand-in for what the target holds, not the training loss.')


def exp_r100() -> Experiment:
    """D2: the rank tables of the lines of R100_ORDER on `photo:H` (turn-known) and `photo:raw` (realistic), the searched-shift measure of a `sig:`, and their figure."""
    rows: Dict[str, Tuple[str, ...]] = {r: tuple(row_of(f, s) for f in R100_ORDER) for r, s in (R100_CEILING, R100_REAL)}
    return Experiment('D_signal_r100', 'R@100 of each signal (one band) and of uni2 on the real photos: aligned by H (a ceiling) and as they are (the conclusion)', 'tile256',
                      R100_SOURCES, turn_of(R100_SOURCES), R100_ORDER, (REAL, KNOWN),
                      (TableSpec('rank', REAL, rows=rows[REAL]), TableSpec('rank', KNOWN, rows=rows[KNOWN]),
                       *(paired(r, row_of('sig:lp-8+24', s), row_of(f, s)) for r, s in (R100_REAL, R100_CEILING) for f in R100_ORDER if f != 'sig:lp-8+24')),
                      (FigureSpec('signal_r100', REAL),), claim=CLAIMS['r100'])


@figure('signal_r100')
def signal_r100(_: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the lines of R100_ORDER, y = R@100_lattice with its 95 % interval over slides; filled = `photo:raw` under `realistic` (the conclusion), hollow = `photo:H` under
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
# D_confusion: where the true place and the confusers overlap per signal, and what the confusers look like (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

CONFUSION_ROWS: Tuple[str, ...] = tuple(row_of(f, s) for f in SIGNAL_ORDER for s in R100_SOURCES)
EXAMPLE_FEATURES: Tuple[str, ...] = ('sig:grey', 'sig:lp-8+24')
CLAIMS['confusion'] = (
    'CONTEXT. D2 gives R@100 of each signal; this shows why: the score of the true place against the scores of everything else, per signal, aligned by H (`photo:H`, '
    '`turn-known`: a ceiling) and as the photo is (`photo:raw`, `realistic`: the conclusion). The more the two distributions overlap above the rank-100 line, the more places are '
    'confused with the true one. x = z against the query\'s own negatives (the recipe\'s weighted mean and sd), y = share (each query mass 1; the true place weighted as '
    'R@100_lattice weighs it, so the share of its mass at rank <= 100 is D2\'s R@100_lattice, printed in each panel; the drawn rank-100 line is the median of the queries\' own thresholds and only approximates it). The examples: strata = group x '
    '(grey hit@100, lp hit@100) on photo:raw, realistic (centre-aligned rank), a rule written on 2026-12-03 before any example was seen: a seeded draw of 2 per stratum. One '
    'stratum is chosen otherwise (grey misses rank 100, lp is within it; listed first): per group the 4 queries of the largest grey rank (ties by qid). That rule was changed on '
    '2026-12-03 AFTER the counts per stratum had been seen, so those examples are chosen to show the failure and are not a random sample. Of each example the top 3 distinct '
    'confusers of each signal. Why phase: whether a matcher follows the phase or the amplitude is D(a) (`D_a_phase_is_structure`, `swap_examples`). '
    'Descriptive: no verdict. Report only, from the existing score files.')


def exp_confusion() -> Experiment:
    """Report only: the rank tables of D2 (the numbers the panels print) and the two figures."""
    rows: Dict[str, Tuple[str, ...]] = {r: tuple(row_of(f, s) for f in SIGNAL_ORDER) for r, s in (R100_CEILING, R100_REAL)}
    return Experiment('D_confusion', 'Where do the true place and the confusers overlap, per signal, and what do the confusers of grey and of lp look like?', 'tile256',
                      R100_SOURCES, turn_of(R100_SOURCES), SIGNAL_ORDER, (REAL, KNOWN),
                      (TableSpec('rank', REAL, rows=rows[REAL]), TableSpec('rank', KNOWN, rows=rows[KNOWN])),
                      (FigureSpec(SCORE_DIST, REAL, rows=CONFUSION_ROWS, frame=SCORE_DIST, columns=(R100_CEILING, R100_REAL)),
                       FigureSpec(CONFUSERS, REAL, rows=tuple(row_of(f, 'photo:raw') for f in EXAMPLE_FEATURES), frame=CONFUSERS)),
                      claim=CLAIMS['confusion'])


# ----------------------------------------------------------------------------------------------------------------------------------
# D_offset, D_offset_coae: the score and R@100 of the true place against the offset of its centre (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

OFFSET_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H', 'wsi:raw')
OFFSET_TURN_SOURCES: Tuple[str, ...] = ('photo:raw',)      # NOT turn_of(OFFSET_SOURCES): the sig files have no wrong turns of wsi:raw, uni2's do; asking for them would drop every sig (scan_cells)
OFFSET_SAME: Tuple[str, str] = (KNOWN, 'wsi:raw')          # the same domain: the scan tile itself (no wrong-turn scores in the sig files: turn-known for every signal)
OFFSET_LINES: Tuple[Tuple[str, str], ...] = (OFFSET_SAME, R100_CEILING, R100_REAL)
OFFSET_KINDS: Tuple[Tuple[str, str], ...] = (('_searched', SEARCHED), ('_shift0', SHIFT0))     # (file tag, measure kind); the searched one is D2's
CLAIMS['offset'] = ('CONTEXT. D2 gives R@100_lattice of each signal; this draws what it is made of: the true place offset from the centre by 0, 8, ..., 96 level px, per '
                    'signal, for the same domain (wsi:raw: the scan tile against the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the '
                    'photo as it is (photo:raw, realistic: the conclusion). Top: mean z against the query\'s own negatives with the confusers\' 5-95 % band (mean 0, sd 1 by '
                    'construction) and the mean rank-100 line; bottom: the share of the soft positives of a ring within rank 100. Exactly: R@100_lattice = Σ_r p_r R@100(r) on '
                    'the same queries, p = the lattice weights (stride 128: p_0 about 0.003, p_96 = 0), so the centre hardly enters D2\'s number; R@100(0) is the rank table\'s '
                    'centre-aligned R@100. Two files a stratum: the searched-shift measure (D2\'s; flat within +-64 px by construction, shaded) and shift 0 (the signal\'s own '
                    'tolerance); uni2 has one measure (cosine). The negatives lie >= 1.5 tiles away, so offsets between 96 and 384 px are not measured. Descriptive: no verdict. '
                    'Report only, from the existing score files.')


#: the CoAE step's curves: uni2, xV, xP2, RPV2 as tile features (the specs E1 scored on `tile256`, in the shared score files: its experiment has no score space of its own)
OFFSET_COAE_FEATURES: Tuple[str, ...] = tuple(VARIANTS[n].tile for n in FOV_FEATURES)
OFFSET_COAE_KINDS: Tuple[Tuple[str, str], ...] = (('', SEARCHED),)      # one figure file a stratum: each of these features has one measure (a cosine), `measure_of` does not read the kind
CLAIMS['offset_coae'] = ('CONTEXT. E1 (`E_coae_zplane`) gives the z of the true place at its centre for the CoAE variants; this draws, for uni2, xV, xP2 and RPV2, that z and '
                         'the share within rank 100 as the true place is offset from the centre by 0, 8, ..., 96 level px, for the same domain (wsi:raw: the scan tile against '
                         'the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the photo as it is (photo:raw, realistic: the conclusion). '
                         'z = 0 is the mean of the query\'s own negatives (a random place), the dashed line the mean rank-100 line, the band the confusers\' 5-95 % (mean 0, sd 1 '
                         'by construction). Exactly: R@100_lattice = Σ_r p_r R@100(r) on the same queries, p = the lattice weights. One measure a feature (cosine, no shift '
                         'search). Offsets beyond 96 px are not measured. Descriptive: no verdict. Written on 2026-12-03 AFTER E1\'s z values had been seen. Report only, from '
                         'the existing score files.')


def offset_experiment(name: str, question: str, features: Tuple[str, ...], kinds: Tuple[Tuple[str, str], ...], claim: str) -> Experiment:
    """Report only: the rank tables of every drawn row of `features` and one offset figure per (file tag, measure kind) of `kinds`, on the lines of OFFSET_LINES."""
    def rows(source: str) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(row_of(f, source, k) for f in features for _, k in kinds))
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL, rows=rows('photo:raw')),
                                     TableSpec('rank', KNOWN, rows=rows('photo:H') + rows('wsi:raw')))
    figures: Tuple[FigureSpec, ...] = tuple(FigureSpec(OFFSET, REAL, rows=tuple(row_of(f, s, k) for f in features for _, s in OFFSET_LINES), frame=OFFSET,
                                                       columns=OFFSET_LINES, tag=tag) for tag, k in kinds)
    return Experiment(name, question, 'tile256', OFFSET_SOURCES, OFFSET_TURN_SOURCES, features, (REAL, KNOWN), tables, figures, claim=claim)


def exp_offset() -> Experiment:
    """D_offset: the signals of D2; its searched photo rows are D2's, number for number."""
    return offset_experiment('D_offset', 'How do the score and R@100 of the true place fall as its centre is offset, per signal, in the same domain and across it?', R100_ORDER,
                             OFFSET_KINDS, CLAIMS['offset'])


def exp_offset_coae() -> Experiment:
    """D_offset_coae: the same curves for the CoAE step's features, from the score files of E1."""
    return offset_experiment('D_offset_coae', 'How far must the centre be offset until the true place scores as a random place does, for uni2, xV, xP2 and RPV2?',
                             OFFSET_COAE_FEATURES, OFFSET_COAE_KINDS, CLAIMS['offset_coae'])


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (exp_r100(), d1_experiment(), exp_a())}
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for e in (exp_confusion(), exp_offset(), exp_offset_coae())}}      # D_confusion, D_offset, D_offset_coae: report only, by name, never part of `all`
ALIASES: Dict[str, str] = {'tol': 'D_tolerance', 'r100': 'D_signal_r100', 'a': 'D_a_phase_is_structure', 'confusion': 'D_confusion', 'offset': 'D_offset', 'offset_coae': 'D_offset_coae'}


def main() -> int:
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
