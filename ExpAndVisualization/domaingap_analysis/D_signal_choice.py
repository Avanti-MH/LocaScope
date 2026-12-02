"""D_signal_choice -- why phase, which band, why LOCAL phase, and where the amplitude version differs (spec_evalset 7, D). Four experiments (a-d), each only an `Experiment` constant:
the scorer, the card and the figures are the shared ones; what is here is the choice of sources and of signals (`sig:` of `core/features/sig.py`, the fair path) and the selection rule.

A fifth experiment, `D_mirror` (name `m`), is C's leave-one-family-out `outside` test (`domaingap_analysis/common/outside.py`, shared with C) run on the same twins with the phase signals as the
representations: it has no pool and writes its own twin score files (`<cell>.twins.npz` of the `sig:` features; the FM row reads C's file of `fm:uni2-cls_avg`, written with the same groups,
so `resume` skips it). It is not in `all`: name it.

    python -m ExpAndVisualization.domaingap_analysis.D_signal_choice <score|report> [names|all] [resume|fresh] [k/n]
        score  the missing score files of the experiments; `k/n` takes every n-th feature from the k-th (1-based), so one experiment is packed into jobs of 6-8 features
        report the tables and figures of the experiments (all their features' score files must be there)

The positions are the real photos' (the set `tile256`): D takes them as they are and says so in the report; the signal is chosen on the SIMULATED columns only (`select`), the real
photo is never used to set anything. The band edges of the ladder's first step are the half-height rings of a log-Gabor band (sigma / f0 = 0.55): r / f0 = exp(+-|ln 0.55| sqrt(2 ln 2))
= 0.50 .. 2.02, i.e. f0 = 8 -> rings 4-16, 24 -> 12-48, 8 + 24 -> 4-48.
"""
from __future__ import annotations

import dataclasses
import fnmatch
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

from ExpAndVisualization.core.card.boot import wmean                                                     # noqa: E402
from ExpAndVisualization.core.card.cells import TWIN_RECIPE, row_id                                       # noqa: E402
from ExpAndVisualization.core.card.stats import derived                                                   # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, lookup, table                                 # noqa: E402
from ExpAndVisualization.core.evalsets.queries import back_source, grid_source                          # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec, figure                                           # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, OUT, run                         # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import (GAP_MAIN, GAP_RAW, GROUP_H, GROUP_RAW, SEARCHED, gap_rule_phase, gap_verdict)      # noqa: E402  (importing it adds the `outside` statistic, tables and figures)

REAL: str = 'realistic'
KNOWN: str = 'turn-known'
SIMS: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')               # the simulators no arm trained on: where the signal is chosen
ONLY: Tuple[str, ...] = tuple(f'sim-only-{f}' for f in ('blur', 'noise', 'colour', 'chroma', 'soft', 'level'))
SIX: Tuple[str, ...] = ('photo', 'swap-PaWp', 'swap-WaPp', 'sim-ad-chroma4', 'swap-SaWp', 'swap-WaSp')
BANDS: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))      # octave bands, cycles / 256 px
F0_BAND: Dict[str, Tuple[int, int]] = {'8': (4, 16), '24': (12, 48), '8+24': (4, 48)}                       # the rings of a log-Gabor band's half height (module docstring)
F0_SWEEP: Tuple[str, ...] = ('2', '4', '6', '8', '12', '16', '24', '32', '48', '4+16', '8+24', '8+32', '16+48')
SIGMAS: Tuple[str, ...] = ('0.35', '0.55', '0.75')
#: the measure name of a matcher's searched-shift row (`SEARCHED`, outside.py); `sig:<arg>` names its measures `<arg>, shift ...`
FM_MEASURE: Dict[str, str] = {'fm:uni2-cls_avg': 'FM uni2 cls_avg cosine', 'fm:gigapath-cls_avg': 'FM gigapath cls_avg cosine'}
EXAMPLES: Tuple[Tuple[str, int], ...] = (('S1151088', 150), ('S1104233', 20))                              # the two photos of the `swap_examples` figure (slide prefix, index)


def measure_of(feature: str) -> str:
    """The measure of a feature the tables read: the searched-shift row of a `sig:` feature, the cosine of an FM."""
    return FM_MEASURE[feature] if feature in FM_MEASURE else f'{feature[len("sig:"):]}, {SEARCHED}'


def row_of(feature: str, source: str) -> str:
    """The `feature|measure|source` row id of the card's tables."""
    return row_id(feature, measure_of(feature), source)


def back_srcs(domains: Sequence[str]) -> Tuple[str, ...]:
    """Per domain the source of its image back on the scan's grid (`H` of a photo-side domain, `invH-H` = H(H⁻¹(.)) of a WSI-side one)."""
    return tuple(back_source(d) for d in domains)


def grid_srcs(domains: Sequence[str]) -> Tuple[str, ...]:
    """Per domain the source of its image at the photo's own scale and turn (`raw` of a photo-side domain, `invH` of a WSI-side one)."""
    return tuple(grid_source(d) for d in domains)


def paired(recipe: str, a: str, b: str) -> TableSpec:
    return TableSpec('paired', recipe, pair=(a, b))


#: the sources compared with each other under `realistic` (the four quarter turns are candidates); every other source only exists under `turn-known` (a ceiling)
TURN_SOURCES: Tuple[str, ...] = ('photo:raw', 'sim-ad-chroma4:invH', 'sim-ood-heavy:invH', 'sim-ood-soft:invH', 'wsi:raw')


def turn_of(sources: Sequence[str]) -> Tuple[str, ...]:
    """The turn sources an experiment has."""
    return tuple(s for s in TURN_SOURCES if s in sources)


def recipe_for(*sources: str) -> str:
    """`realistic` where every source is a turn source, else `turn-known` (a pair that names a source without wrong turns is a ceiling)."""
    return REAL if all(s in TURN_SOURCES for s in sources) else KNOWN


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


def exp_b() -> Experiment:
    """(b) Phase agreement per octave band (BLPOC): which bands are invariant and still discriminate, and which factor each band's consumed follows."""
    sources: Tuple[str, ...] = grid_srcs(('photo', 'wsi', 'sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft', 'sim-bench-real') + ONLY) + ('photo:H', 'wsi:raw')
    return Experiment(
        'D_b_band_phase', 'Which bands\' phase survives photo vs scan, and which single factor does a band\'s loss resemble?', 'tile256',
        sources, turn_of(sources),
        tuple(f'sig:poc-{lo}-{hi}' for lo, hi in BANDS) + ('sig:grey',), (REAL, KNOWN),         # sig:grey: the baseline of the claim
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN)),
        (FigureSpec('band_profile', REAL),), claim=CLAIMS['b'], verdict=verdict_b)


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


STRATA: Tuple[str, ...] = ('hard', 'easy')
CONTEXT: str = ('CONTEXT. Observation: learning the simulated gap did not work (A, B, C). The way out is a signal that is invariant by construction and still tells places apart; D shows which '
                'one is chosen and why. Its result (the chosen signal) goes to E\'s phasetiles rows. Common to all four: the fair path of `core/features/sig.py`, the "shift searched" measure, '
                'R@K_lattice, `realistic`; the choice reads simulated columns only. NOT SHOWN (all four): optimality; that the positions are the real photos\' (they are taken as they are); '
                'a single 256 px tile (low frequencies are affected by the taper: a lower bound).')
CLAIMS: Dict[str, str] = {
    'a': CONTEXT + '\n\n(a) CLAIM. The identity of a place is in the phase, not in the amplitude. TEST. On amplitude-phase swaps a matcher follows the phase: z(X amplitude + WSI phase) - z(WSI) has an '
         'interval that contains 0 and z(WSI amplitude + X phase) - z(X) has an interval that contains 0, X = the simulation (pixel-aligned: the main read; the photo pair carries H\'s error). '
         'Does not hold = the matcher follows the amplitude. CONTROLS. The simulator pair is the reference; the real pair is listed (a ceiling: `H` geometry). IF IT DOES NOT HOLD. "The identity '
         'is carried by phase and amplitude together; phase alone still finds the place (E)": phase stays the choice, justified by contrast invariance being given by construction.',
    'b': CONTEXT + '\n\n(b) CLAIM. There are frequency bands whose phase survives in the real photo and in the simulations and still tells places apart. TEST. At least one octave band has the lower end '
         'of the interval of R@100_lattice above the value of `sig:grey` on `photo:raw` and on the three unseen simulators. Does not hold = no band has both. IF IT DOES NOT HOLD. "One band is '
         'not enough, several bands are used together" (phasetiles uses two); the chain is unchanged.',
    'c': CONTEXT + '\n\n(c) CLAIM. Local phase beats the global phase agreement of the same band; the ladder says which step contributes. TEST. The last step (local phase vector) against the first '
         '(BLPOC) on `photo:raw`: the lower end of the interval of the difference in R@100_lattice > 0, in each of the three bands. Does not hold = the last step is not better than the first. '
         'The selection rule (the band chosen on the simulations alone must rank in the first third on `photo:raw` and its Spearman must have a lower end above 0) is read from the `select` '
         'table by hand: the table has the Spearman without an interval, so it is not in the verdict. IF IT DOES NOT HOLD. "Local phase is as good as the band phase agreement; it is chosen because '
         'it is a map that can be learned (CoAE\'s reconstruction target)".',
    'd': CONTEXT + '\n\n(d) CLAIM. The version that keeps the amplitude loses to the phase-only version on the real photos. TEST. For every pair that differs only in the amplitude, the upper end of the '
         'interval of the paired difference in R@100_lattice on `photo:raw` is below 0. Does not hold = a pair with no such loss. IF IT DOES NOT HOLD. "They are equally accurate; the phase-only '
         'version does not need the contrast to be estimated".'}


def combine(results: Sequence[Optional[bool]], detail: str) -> str:
    """The verdict of one claim from its result in hard and easy: holds | holds on <stratum> only | does not hold | undetermined (a row is missing)."""
    if any(r is None for r in results):
        return 'undetermined (rows missing)'
    if all(results):
        return f'holds ({detail})'
    if any(results):
        return f'holds on {STRATA[list(results).index(True)]} only ({detail})'
    return f'does not hold ({detail})'


def interval_of(long: pd.DataFrame, recipe: str, a: str, b: str, st: str, y: str) -> Optional[Tuple[float, float]]:
    """The interval of the paired difference of rows a - b in measure y (a column `d_<y>`) of the `paired [recipe]` table, in stratum st."""
    r: Optional[pd.Series] = lookup(long, f'paired [{recipe}]', f'{a} - {b}', st)
    return None if r is None else (float(r[f'd_{y}_lo']), float(r[f'd_{y}_hi']))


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


def verdict_b(long: pd.DataFrame) -> str:
    """At least one band has the lower end of R@100_lattice above sig:grey's value on photo:raw and on the three unseen simulators."""
    sources: Tuple[str, ...] = ('photo:raw',) + tuple(grid_source(s) for s in SIMS)
    out: List[Optional[bool]] = []
    st: str
    for st in STRATA:
        grey: List[Optional[pd.Series]] = [lookup(long, f'rank [{REAL}]', row_of('sig:grey', s), st) for s in sources]
        if any(g is None for g in grey):
            out.append(None)
            continue
        best: bool = False
        lo: int
        hi: int
        for lo, hi in BANDS:
            rows: List[Optional[pd.Series]] = [lookup(long, f'rank [{REAL}]', row_of(f'sig:poc-{lo}-{hi}', s), st) for s in sources]
            if any(r is None for r in rows):
                continue
            best = best or all(float(r['R@100_lattice_lo']) > float(g['R@100_lattice']) for r, g in zip(rows, grey) if r is not None and g is not None)
        out.append(best)
    return combine(out, 'a band above sig:grey on photo:raw and the unseen simulators')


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
# the mirror of C: the `outside` test on the twins, with the phase signals as the representations
# ----------------------------------------------------------------------------------------------------------------------------------

FM_FEATURE: str = 'fm:uni2-cls_avg'                  # the pipeline's FM representation: C's first row (its twin file is C's)
LOCAL_PHASE: str = 'sig:lp-8+24'                     # the phase signal the pipeline uses today
GREY_CONTROL: str = 'sig:grey'                       # not a phase: if it comes back inside as well, the credit is not the phase's
#: the ladder in the order the figure shows it, after the FM: intensity (control), global phase agreement (BLPOC of the rings of band 8+24), local phase (current), the band-pass image,
#: the monogenic signal that keeps the amplitude, the amplitude-weighted BLPOC
MIRROR_SIGNALS: Tuple[str, ...] = (GREY_CONTROL, 'sig:poc-4-48', LOCAL_PHASE, 'sig:bp-8', 'sig:mono-8+24', 'sig:poc-4-48/w')
MIRROR_FEATURES: Tuple[str, ...] = (FM_FEATURE,) + MIRROR_SIGNALS
MIRROR_NAME: str = 'D_mirror'
#: the gap plane's features in a fixed order: intensity, then the signals that keep the amplitude, then the phase-only ones; the FM is the echo. `GAP_AGAINST`: the signals each is paired with
#: besides the FM (the intensity control, the local phase, the global phase agreement: the amplitude-kept against the phase-only versions are the `dy@` / `dz@` columns of the table;
#: they are listed, not in the verdict)
GAP_SIGNALS: Tuple[str, ...] = (GREY_CONTROL, 'sig:bp-8', 'sig:mono-8+24', 'sig:poc-4-48/w', 'sig:poc-4-48', LOCAL_PHASE)
GAP_AGAINST: Tuple[str, ...] = (GREY_CONTROL, LOCAL_PHASE, 'sig:poc-4-48')
MIRROR_CONTEXT: str = ('CONTEXT. C found the real photo OUTSIDE the cloud of the WSI and the five simulator families in the FM\'s tile space. D\'s signals are meant to be invariant by construction; '
                       'this is the mirror of C: the same leave-one-family-out test on the same twins (H group, hard and easy apart), the representation changed from the FM to the phase signals.')
CLAIMS['m'] = (MIRROR_CONTEXT + '\n\n(m) CLAIM. In the phase signal `sig:lp-8+24` the real photo is no longer outside the simulations\' range (strong), or at least nearer to it than in the FM (weak). '
               'TEST (fixed before any number). Strong: the `verdict` of `sig:lp-8+24` is `inside` (the interval of `outside` contains 1/9 or lies below it). Weak: the paired per-photo '
               'differences `outside(sig:lp-8+24) - outside(fm:uni2-cls_avg)` and `effect(...) - effect(...)` both have an upper interval end below 0. Both strata (hard, easy) must pass for '
               '`holds`; one only is printed as `holds on <stratum> only`. CONTROLS. (i) `sig:grey` (not a phase) must not show the same (inside, or the same paired closeness), else the credit is not the phase\'s '
               'and the claim becomes "any image signal that does not go through the FM"; (ii) the geometry controls (`wsi:invH-H*r2`, `*s0.95`, `*s1.05`): a phase signal is sensitive to shifts, so a row whose '
               'controls are outside as well is `undetermined (geometry)` and is not evidence; (iii) the left-out families calibrate "an unseen simulation"; (iv) the signals are the "shift searched" '
               'measures (a maximum over shifts: no Gram matrix, so `h_*` are NaN; `outside` and `effect` use the dissimilarity sqrt(2 - 2 s)). NOT SHOWN. Only the CURRENT five simulator families and '
               'the WSI, only the listed signals, 256 px tiles, one microscope; "inside" would not mean the search works (that is E, F); `H` geometry is a ceiling condition. IF IT DOES NOT HOLD. '
               '"The phase signal does not pull the real photo back into the simulations\' range; it helps because the place\'s identity survives in it (a-d, E), not because the gap is removed" '
               '-- the mirror cell is then written as asymmetric, not forced. '
               'UPDATE (2026-12-02, spec_fixes 14): the verdict is no longer the `outside` rule above (the tables stay and are listed) but the gap plane\'s (`outside.gap_rule_phase`, hard and easy '
               'each, on the main figure photo:H / `turn-known` and the secondary photo:raw / `realistic`): (1) consumed(lp) - consumed(uni2) has the upper end of its interval below 0; (2) the same of '
               'z_loss (else `consumed only`: the common shift went, the positive\'s z did not); (3) consumed(lp) - consumed(`sig:grey`) below 0 and grey\'s own difference to uni2 not below 0 '
               '(else "the choice of phase rests on a-d, not on a smaller gap"). x (`effect`, already known to be lowest for lp but outside the band) is listed, not in the rule; the geometry '
               'controls are x-axis ticks only (they have no consumed). This is the claim\'s test that can fail: no `sig:` consumed had been seen when the rule was written.'
               ' UPDATE (2026-12-03): rule (3) is now judged on z of the photo, not on consumed: z_photo(lp) - z_photo(sig:grey) has the lower end of its interval above 0 and grey\'s own z_photo - z_photo(uni2) has not; '
               'consumed and spread carry the query domain\'s common shift (it changes no rank) and are not comparable across features, z is. THIS CHANGE WAS MADE AFTER the gap-plane numbers (consumed, z_loss '
               'of every signal) had been seen: rule (3) is no longer a test fixed before the numbers. Rules (1) and (2) are unchanged. The main `outside` figure of D is replaced by `effect_pair` (effect of '
               'each signal minus that of uni2, paired); the z plane (x = z of wsi:raw, y = z of the photo) shows the gap and the discriminability of each signal on the axes of C\'s.')


def verdict_m(long: pd.DataFrame) -> str:
    """The gap plane's rule for the phase signal (`outside.gap_rule_phase`; spec_fixes 14.4), hard and easy each, on the main figure (photo:H, `turn-known`) and the secondary one
    (photo:raw, `realistic`): (1) consumed(`sig:lp-8+24`) - consumed(FM) has the upper end of its interval below 0; (2) z_loss(lp) - z_loss(FM) too (else `consumed only`); (3) z_photo(lp) -
    z_photo(`sig:grey`) has the lower end of its interval above 0 and grey's own z_photo - z_photo(FM) does not have its lower end above 0 (on z of the photo since 2026-12-03, changed
    after the numbers were seen). x (`effect`) and the geometry controls are listed, not in the rule: a phase signal is sensitive to shifts and
    scales, so its controls sit high on x (a single tile's signal distance is sensitive to turn and scale)."""
    return gap_verdict(long, gap_rule_phase(LOCAL_PHASE, GREY_CONTROL, FM_FEATURE)) + ' [rule 3 reads z of the photo since 2026-12-03, changed after the numbers were seen]'


def exp_mirror() -> Experiment:
    """(m) C's `outside` test on the phase signals: the FM row against the ladder of signals, the paired closeness of each signal to the FM."""
    rows: Tuple[str, ...] = (f'{FM_FEATURE}|*', f'sig:*|*{SEARCHED}|*')
    pairs: Tuple[TableSpec, ...] = tuple(TableSpec('outside_pair', TWIN_RECIPE, rows=(f'{f}|*{SEARCHED}|H', f'{FM_FEATURE}|*|H'), frame='twin') for f in MIRROR_SIGNALS)
    gap: Dict[str, Any] = dict(frame='twin', features=GAP_SIGNALS, echo=(FM_FEATURE,), against=(FM_FEATURE,) + GAP_AGAINST)
    gap_tables: Tuple[TableSpec, ...] = (TableSpec('gap_plane', GAP_MAIN, **gap),
                                         TableSpec('gap_plane', GAP_RAW, y_source='photo:raw', sim_y=('sim-ad-chroma4:invH',), sim_more=('sim-ood-heavy:invH', 'sim-ood-soft:invH'), **gap))
    figures: Tuple[FigureSpec, ...] = (FigureSpec('effect_pair', TWIN_RECIPE, frame='twin'), FigureSpec('gap_plane', GAP_MAIN, frame='twin', tag='_H'),
                                       FigureSpec('gap_plane', GAP_RAW, frame='twin', tag='_raw'), FigureSpec('z_plane', GAP_MAIN, frame='twin', tag='_H'),
                                       FigureSpec('z_plane', GAP_RAW, frame='twin', tag='_raw'))
    return Experiment(MIRROR_NAME, 'Does the real photo come back inside the cloud of the WSI and the simulators in the phase signals (C\'s test)?', 'tile256', (), (), MIRROR_FEATURES, (),
                      (TableSpec('outside', TWIN_RECIPE, rows=rows, frame='twin'), TableSpec('from_wsi', TWIN_RECIPE, rows=rows, frame='twin')) + pairs + gap_tables,
                      figures, twin_groups=(GROUP_H, GROUP_RAW), claim=CLAIMS['m'], verdict=verdict_m)


EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (exp_a(), exp_b(), exp_c(), exp_d())}
MIRROR: Experiment = exp_mirror()
ALIASES: Dict[str, str] = {'a': 'D_a_phase_is_structure', 'b': 'D_b_band_phase', 'c': 'D_c_local_phase_ladder', 'd': 'D_d_amplitude', 'm': MIRROR_NAME}
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, MIRROR_NAME: MIRROR}      # `all` is the four of EXPERIMENTS; the mirror is asked for by name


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

@figure('band_profile')
def band_profile(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the octave band, y = mean consumed (solid) and mean spread (dashed), one line a domain."""
    sub: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    sub = sub[sub['feature'].str.startswith('sig:poc-') & sub['measure'].str.endswith(SEARCHED)]
    fig: plt.Figure
    ax: plt.Axes
    fig, ax = plt.subplots(figsize=(8, 5))
    ax2: plt.Axes = ax.twinx()
    names: List[str] = [f'sig:poc-{lo}-{hi}' for lo, hi in BANDS if f'sig:poc-{lo}-{hi}' in set(sub['feature'])]
    i: int
    src: str
    for i, src in enumerate(dict.fromkeys(sub['source'])):
        c: Any = plt.cm.tab20(i % 20)
        ys: List[float] = [wmean(sub[(sub['feature'] == n) & (sub['source'] == src)]['consumed'].to_numpy(), np.ones(int(((sub['feature'] == n) & (sub['source'] == src)).sum()))) for n in names]
        sp: List[float] = [wmean(sub[(sub['feature'] == n) & (sub['source'] == src)]['spread'].to_numpy(), np.ones(int(((sub['feature'] == n) & (sub['source'] == src)).sum()))) for n in names]
        ax.plot(range(len(names)), ys, marker='o', color=c, label=src)
        ax2.plot(range(len(names)), sp, ls='--', color=c)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[len('sig:poc-'):] for n in names])
    ax.set_xlabel('band (cycles / 256 px)')
    ax.set_ylabel('mean consumed (solid)')
    ax2.set_ylabel('mean spread (dashed)')
    ax.legend(fontsize=6)
    path: Path = out / f'band_profile_{spec.recipe}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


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
# main
# ----------------------------------------------------------------------------------------------------------------------------------

def part_of(exp: Experiment, part: str) -> Experiment:
    """`k/n` (1-based): every n-th feature from the k-th, so a job scores 6-8 of an experiment's features; '' = all."""
    if not part:
        return exp
    k, _, n = part.partition('/')
    return dataclasses.replace(exp, features=exp.features[int(k) - 1::int(n)])


def main() -> int:
    mode: str = sys.argv[1]
    names: List[str] = list(EXPERIMENTS) if len(sys.argv) < 3 or sys.argv[2] == 'all' else [ALIASES.get(n, n) for n in sys.argv[2].split(',')]
    run_kind: str = sys.argv[3] if len(sys.argv) > 3 else 'resume'
    part: str = sys.argv[4] if len(sys.argv) > 4 else ''
    rc: int = 0
    n: str
    for n in names:
        exp: Experiment = part_of(NAMED[n], part) if mode == 'score' else NAMED[n]
        print(f'{n}: {len(exp.features)} features, {len(exp.sources)} sources, mode {mode} {part}', flush=True)
        rc = max(rc, run(exp, mode, run_kind))
    return rc


if __name__ == '__main__':
    sys.exit(main())
