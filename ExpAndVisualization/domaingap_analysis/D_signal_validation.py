"""D_signal_validation -- does the chosen signal hold on the real photos?
D1 (`D_tolerance`, `tolerance`; `common/tolerance.py`): the tolerance curves on the real photos: the scale and turn panels of C1, the same axes, lines and colours; the query is
the photo aligned by H with the error added, plus `photo:raw`; its verdict reads C1's report (run C's report first).
D2 (`D_signal_r100`, `signal_r100`): R@100 of each signal at one band (8 + 24) and of uni2 on the real photos, aligned by H (hollow, `turn-known`: a ceiling) and at the
photo's own scale and turn (filled, `photo:raw`, `realistic`: the conclusion), with the paired tables of lp-8+24 against each other signal (report only); the P group (P_GROUP:
the xP2 target's signals as one matcher) beside them, report only.
`D_signal_zplane` (`zplane`, descriptive): the signals on the z plane (x = z of wsi:raw, y = z of the photo), uni2 the echo; the tables and figures are E1's
(`common/outside.py`: `gap_tables`, `Z_PLANE_FIGURES`).
`D_gap_split` (`gapsplit`, report only, not in `all`; never `score` it): for each signal of D2, what the appearance gap costs (`wsi:invH` - `photo:raw`) apart from what the
geometry costs (`wsi:raw` - `wsi:invH`), under `turn-known`, from the existing score files.
`D_confusion` (`confusion`, report only, not in `all`; never `score` it): per signal of D2 the scores of the true place against those of the confusers (`score_dist`) and example
photos with their top confusers (`confusers`; `common/confusion_figures.py`), from the existing score files.
`D_offset` (`offset`, report only, not in `all`; never `score` it unless the user asks for the P group's wsi:raw): D's main figure, per signal of D2 the z and R@100 of the true
place against the offset of its centre, for the same domain (`wsi:raw`), the photo aligned by H and the photo as it is, with the searched-shift and the shift-0 measure
(`common/offset_figures.py`), from the existing score files.
Aux:`D_a_phase_is_structure` (`swap_examples`: does a matcher follow the phase or the
amplitude), the ladder table `D_c_local_phase_ladder` (poc -> bp -> lpe -> lp -> pooling, and the `select` table), `D_d_amplitude` (amplitude kept against phase only).

    python -m ExpAndVisualization.domaingap_analysis.D_signal_validation <score|report> [tol|a|ladder|d|r100|zplane|gapsplit|confusion|offset|all] [resume|fresh] [k/n]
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
from PIL import Image                    # noqa: E402

from ExpAndVisualization.core.card.tables import TableSpec, lookup, table                                    # noqa: E402
from ExpAndVisualization.core.evalsets.queries import grid_source                                            # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                   # noqa: E402
from ExpAndVisualization.core.figures import (DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, FigureSpec, feature_label, figure, flush_headers, mark,   # noqa: E402
                                              style_axes)
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                          # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.confusion_figures import CONFUSERS, SCORE_DIST            # noqa: E402  (the import registers the two figures)
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset_figures import OFFSET                              # noqa: E402  (the import registers the figure)
from ExpAndVisualization.domaingap_analysis.common.outside import (GAP_EVALSET, GAP_SOURCES, PHOTO_MARKER, PHOTO_PX, SEARCHED, SHIFT0, Z_PLANE_FIGURES, gap_tables,   # noqa: E402
                                                                   ink_of, red_lines)
from ExpAndVisualization.domaingap_analysis.common.signals import (CONTEXT, F0_BAND, KNOWN, P_GROUP, REAL, SIMS, STRATA, back_srcs, combine, grid_srcs, interval_of,   # noqa: E402
                                                                   paired, recipe_for, row_of, turn_of)
from ExpAndVisualization.domaingap_analysis.common.tolerance import d1_experiment                              # noqa: E402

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
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN),
         TableSpec('select', REAL, rows=('sig:lp-*|*shift searched|*',), features=tuple(f for f in dict.fromkeys(steps + sweep) if f.startswith('sig:lp-'))), *pairs), (),   # whole: a winner needs every candidate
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

@table('select', whole=True)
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

#: the signals of D2 (and of C1 / D1 later) at ONE band, 8 + 24 (poc's rings 4-48 = F0_BAND['8+24']), in the order drawn, then the FM
SIGNAL_ORDER: Tuple[str, ...] = ('sig:grey', 'sig:bp-8+24', 'sig:mono-8+24', 'sig:poc-4-48', 'sig:lp-8+24', 'fm:uni2-cls_avg')
R100_ORDER: Tuple[str, ...] = SIGNAL_ORDER[:-1] + (P_GROUP,) + SIGNAL_ORDER[-1:]    # D2's x axis: the signals, the P group, uni2 last (SIGNAL_ORDER stays: gap split, confusion)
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


# ----------------------------------------------------------------------------------------------------------------------------------
# D_signal_zplane: the signals on the z plane (how well the places are told apart without the gap, and with the real photo)
# ----------------------------------------------------------------------------------------------------------------------------------

ZPLANE_FM: str = 'fm:uni2-cls_avg'                # the echo and the reference of the paired differences
ZPLANE_SIGNALS: Tuple[str, ...] = ('sig:grey', 'sig:bp-8', 'sig:mono-8+24', 'sig:poc-4-48/w', 'sig:poc-4-48', 'sig:lp-8+24', 'sig:poc-8+24')
CLAIMS['zplane'] = ('CONTEXT. D asks whether the chosen signal holds on the real photos. D_signal_zplane draws each signal on the z plane: x = z of wsi:raw (the WSI tile as its own '
                    'query: no gap), y = z of the photo, hard and easy apart, uni2 cls_avg the echo; `z_plane_H` (`photo:H`, `turn-known`: a ceiling, aligned by H and the turn known) '
                    'and `z_plane_raw` (`photo:raw`, `realistic`: the conclusion). Descriptive: no verdict. The old experiment of this form (D_mirror) had a rule, but that rule was '
                    'changed after its numbers had been seen, so it is not a test fixed before the numbers and is not carried over. The bands are not one: bp-8 is the band 8, mono and '
                    'lp the band 8 + 24, `poc-4-48` and `poc-4-48/w` the rings 4-48, `poc-8+24` the rings 1-127 under lp\'s envelope. `poc-8+24` has no twin score file: its rows have '
                    'no x of the gap plane (`effect`) and no paired differences to uni2; its z values are complete.')


def exp_zplane() -> Experiment:
    """The z plane of the signals, built as E1 is: the pool score files of `GAP_SOURCES`, the two gap plane tables (uni2 the echo) and their figures. The turn sources are
    `turn_of(GAP_SOURCES)`, as D's other experiments score these signals: `wsi:invH` and `photo:H` are not turn sources, so `score` does not re-score them in the shared files
    (the signals then have no `geo_y` in the raw table)."""
    return Experiment('D_signal_zplane', 'How well does each signal keep the places apart with the real photo, against without the gap (z plane)?', GAP_EVALSET, GAP_SOURCES,
                      turn_of(GAP_SOURCES), (ZPLANE_FM,) + ZPLANE_SIGNALS, (REAL, KNOWN), gap_tables(ZPLANE_SIGNALS, ZPLANE_FM), Z_PLANE_FIGURES, claim=CLAIMS['zplane'])


# ----------------------------------------------------------------------------------------------------------------------------------
# D_gap_split: is a signal's lead on photo:raw a crossing of the domain gap, or tolerance of the geometry? (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

GAP_SPLIT_SOURCES: Tuple[str, ...] = ('photo:raw', 'photo:H', 'wsi:invH', 'wsi:raw')
CLAIMS['gapsplit'] = (
    'CONTEXT. On D2\'s photo:raw, sig:grey is above sig:lp-8+24: grey may cross the gap between the photo and the scan, or it may only tolerate the scale error (about 12 %) better. '
    'MEASURE, under `turn-known` (`wsi:invH` has no wrong-turn scores; both sides of a difference use the same recipe: a comparison of the domain gap, not the conclusions\' '
    '`realistic`). `wsi:invH` is the scan warped onto the photo\'s grid: the geometry of `photo:raw`, the appearance of the scan. Per signal f: the appearance gap '
    'A(f) = y(f, wsi:invH) - y(f, photo:raw), the geometry cost G(f) = y(f, wsi:raw) - y(f, wsi:invH) (paired tables); the total gap is G + A. TEST. The difference of differences '
    'A(grey) - A(lp) in hit100_lattice, hard and easy: lower end above 0 in both = grey loses more to the appearance gap than lp (its lead on photo:raw is not a crossing of the '
    'domain gap but tolerance of the geometry); upper end below 0 in both = grey loses less (grey crosses the gap at least as well as lp: the doubt does not hold); otherwise, or the '
    'strata differ = they cannot be separated. The other signals\' did tables are report only. BIAS. `wsi:invH` has H\'s geometry; the photo also has what H does not capture (lens '
    'distortion, H\'s error), which is counted in A. A signal that is more sensitive to small geometry errors (presumably lp more than grey, not measured) gets an A that is too high: '
    '"grey loses more" is a safe conclusion, "grey loses less" is to be discounted. NOT SHOWN: the same split in H geometry (`wsi:invH-H` is not in the score files of every signal). '
    'The rule was written after D2\'s numbers were seen.')


def verdict_gap_split(long: pd.DataFrame) -> str:
    """A(grey) - A(lp) in hit100_lattice (the `did` table): above 0 in hard and easy, below 0 in both, or not separated."""
    pair: Tuple[str, ...] = gap_split_pair('sig:grey')
    ivs: List[Tuple[float, float]] = []
    st: str
    for st in STRATA:
        r: Optional[pd.Series] = lookup(long, f'did [{KNOWN}]', ' ; '.join(pair), st)
        if r is None:
            return 'undetermined (rows missing)'
        ivs.append((float(r['did_hit100_lattice_lo']), float(r['did_hit100_lattice_hi'])))
    detail: str = ', '.join(f'{st}: A(grey) - A(lp) in [{lo:.3f}, {hi:.3f}]' for st, (lo, hi) in zip(STRATA, ivs))
    if all(lo > 0.0 for lo, _ in ivs):
        return f'grey loses more to the appearance gap than lp: its lead on photo:raw is not a crossing of the domain gap but tolerance of the geometry ({detail})'
    if all(hi < 0.0 for _, hi in ivs):
        return f'grey loses less to the appearance gap than lp: grey crosses the gap at least as well as lp, the doubt does not hold ({detail})'
    return f'cannot be separated ({detail})'


def gap_split_pair(f: str) -> Tuple[str, ...]:
    """The rows of the `did` table of signal f against lp: (f@wsi:invH, f@photo:raw, lp@wsi:invH, lp@photo:raw), i.e. A(f) - A(lp)."""
    return (row_of(f, 'wsi:invH'), row_of(f, 'photo:raw'), row_of('sig:lp-8+24', 'wsi:invH'), row_of('sig:lp-8+24', 'photo:raw'))


def exp_gap_split() -> Experiment:
    """Report only, from the existing tile256 score files: per signal of SIGNAL_ORDER the appearance gap and the geometry cost (paired), and per signal other than lp the
    difference of the appearance gaps against lp (`did`)."""
    tables: Tuple[TableSpec, ...] = (
        TableSpec('rank', KNOWN),
        *(paired(KNOWN, row_of(f, 'wsi:invH'), row_of(f, 'photo:raw')) for f in SIGNAL_ORDER),
        *(paired(KNOWN, row_of(f, 'wsi:raw'), row_of(f, 'wsi:invH')) for f in SIGNAL_ORDER),
        *(TableSpec('did', KNOWN, pair=gap_split_pair(f)) for f in SIGNAL_ORDER if f != 'sig:lp-8+24'))
    return Experiment('D_gap_split', 'Does grey cross the domain gap, or only tolerate the geometry error better? (the appearance gap and the geometry cost of each signal)', 'tile256',
                      GAP_SPLIT_SOURCES, turn_of(GAP_SPLIT_SOURCES), SIGNAL_ORDER, (KNOWN,), tables, (), claim=CLAIMS['gapsplit'], verdict=verdict_gap_split)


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
# D_offset: the score and R@100 of the true place against the offset of its centre (report only, from the existing score files)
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


def exp_offset() -> Experiment:
    """Report only: the rank tables of every drawn row (the searched photo rows are D2's, number for number) and the offset figures."""
    def rows(source: str) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(row_of(f, source, k) for f in R100_ORDER for _, k in OFFSET_KINDS))
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL, rows=rows('photo:raw')),
                                     TableSpec('rank', KNOWN, rows=rows('photo:H') + rows('wsi:raw')))
    figures: Tuple[FigureSpec, ...] = tuple(FigureSpec(OFFSET, REAL, rows=tuple(row_of(f, s, k) for f in R100_ORDER for _, s in OFFSET_LINES), frame=OFFSET,
                                                       columns=OFFSET_LINES, tag=tag) for tag, k in OFFSET_KINDS)
    return Experiment('D_offset', 'How do the score and R@100 of the true place fall as its centre is offset, per signal, in the same domain and across it?', 'tile256',
                      OFFSET_SOURCES, OFFSET_TURN_SOURCES, R100_ORDER, (REAL, KNOWN), tables, figures, claim=CLAIMS['offset'])


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (exp_r100(), d1_experiment(), exp_zplane(), exp_a(), exp_c(), exp_d())}
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for e in (exp_gap_split(), exp_confusion(), exp_offset())}}      # D_gap_split, D_confusion, D_offset: report only, by name, never part of `all`
ALIASES: Dict[str, str] = {'tol': 'D_tolerance', 'r100': 'D_signal_r100', 'zplane': 'D_signal_zplane', 'a':'D_a_phase_is_structure', 'ladder': 'D_c_local_phase_ladder', 'd': 'D_d_amplitude',
                           'gapsplit': 'D_gap_split', 'confusion': 'D_confusion', 'offset': 'D_offset'}


def main() -> int:
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
