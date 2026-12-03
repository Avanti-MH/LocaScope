"""The shared parts of the signal experiments of C (`C_signal_direction`: which cue to depend on, on the simulations) and D (`D_signal_validation`: does the chosen signal
hold on the real photos): the recipes, the sources and the row ids they read, the common context of their claims and the verdict helpers. Every experiment of both uses `sig:`
of `core/features/sig.py` (the fair path) and the "shift searched" measure; the signal is chosen on the SIMULATED columns only, the real photo is never used to set anything.
The positions are the real photos' (the set `tile256`), taken as they are. The band edges of the ladder's first step (`F0_BAND`) are the half-height rings of a log-Gabor band
(sigma / f0 = 0.55): r / f0 = exp(+-|ln 0.55| sqrt(2 ln 2)) = 0.50 .. 2.02, i.e. f0 = 8 -> rings 4-16, 24 -> 12-48, 8 + 24 -> 4-48. Registers nothing."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

from ExpAndVisualization.core.card.cells import row_id
from ExpAndVisualization.core.card.tables import TableSpec, lookup
from ExpAndVisualization.core.evalsets.queries import back_source, grid_source
from ExpAndVisualization.domaingap_analysis.common.outside import SEARCHED

REAL: str = 'realistic'
KNOWN: str = 'turn-known'
SIMS: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')               # the simulators no arm trained on: where the signal is chosen
F0_BAND: Dict[str, Tuple[int, int]] = {'8': (4, 16), '24': (12, 48), '8+24': (4, 48)}                       # the rings of a log-Gabor band's half height (module docstring)
#: the measure name of a matcher's searched-shift row (`SEARCHED`, outside.py); `sig:<arg>` names its measures `<arg>, shift ...`
FM_MEASURE: Dict[str, str] = {'fm:uni2-cls_avg': 'FM uni2 cls_avg cosine', 'fm:gigapath-cls_avg': 'FM gigapath cls_avg cosine'}
#: the P group: CoAE xP2's place target's signals as ONE matcher (`sig:cofig`, core/features/sig.py: lp 8 + 24, pc, tw; each channel normalised on its own, the ten
#: channels weighted equally, as the target's loss weighs its channels, each by its own sd). A stand-in for what the target holds, not the training loss. Report only.
P_GROUP: str = 'sig:cofig'


def measure_of(feature: str, kind: str = SEARCHED) -> str:
    """The measure of a feature the tables read: `<arg>, <kind>` of a `sig:` feature (kind SEARCHED = the searched-shift row, SHIFT0 = shift 0), the cosine of an FM (it has one
    measure: `kind` is not used)."""
    return FM_MEASURE[feature] if feature in FM_MEASURE else f'{feature[len("sig:"):]}, {kind}'


def row_of(feature: str, source: str, kind: str = SEARCHED) -> str:
    """The `feature|measure|source` row id of the card's tables (`measure_of`)."""
    return row_id(feature, measure_of(feature, kind), source)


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


STRATA: Tuple[str, ...] = ('hard', 'easy')
CONTEXT: str = ('CONTEXT. Observation: learning the simulated gap did not work (A, B, C). The way out is a signal that is invariant by construction and still tells places apart; D shows which '
                'one is chosen and why. Its result (the chosen signal) goes to E\'s phasetiles rows. Common to all four: the fair path of `core/features/sig.py`, the "shift searched" measure, '
                'R@K_lattice, `realistic`; the choice reads simulated columns only. NOT SHOWN (all four): optimality; that the positions are the real photos\' (they are taken as they are); '
                'a single 256 px tile (low frequencies are affected by the taper: a lower bound).')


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
