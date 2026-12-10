"""The setting A_phenomenon and B_intervention's `B2_cause` share: the two window scorers on uni2, the query domains and their sources on the whole-photo set `fov`.
A_phenomenon's score step fills PHENOMENON_SOURCES, B2_cause's fills SOURCES (the same leaves, and the four back on the scan's grid). Registers nothing."""
from __future__ import annotations

from typing import Tuple

from ExpAndVisualization.core.card.cells import row_id
from ExpAndVisualization.core.card.tables import TableSpec
from ExpAndVisualization.core.evalsets.queries import back_source, grid_source
from ExpAndVisualization.domaingap_analysis.common.arms import RAW_SIMS, SW_UNI2, WV_UNI2

REAL: str = 'realistic'
KNOWN: str = 'turn-known'
EVALSET: str = 'fov'
SLIDEWIN: str = SW_UNI2
WINVIT: str = WV_UNI2
MEASURE: str = 'window score'
SEEN: Tuple[str, ...] = ('sim-bench', 'sim-bench-real')                         # in WinViT's training
UNSEEN: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')
DOMAINS: Tuple[str, ...] = ('wsi',) + SEEN + UNSEEN + ('photo-rt', 'photo')
H_DOMAINS: Tuple[str, ...] = ('photo', 'wsi', 'sim-bench-real', 'sim-ad-chroma4')
#: the sources of the phenomenon (A_phenomenon): each domain at the photo's own scale and turn, the scan window itself (the baseline of the self score), the simulators' own FoVs
PHENOMENON_SOURCES: Tuple[str, ...] = tuple(grid_source(d) for d in DOMAINS) + ('wsi:raw',) + RAW_SIMS
#: the sources of the cause (B2_cause): the phenomenon's, and the images back on the scan's grid (aligned by H: a ceiling)
SOURCES: Tuple[str, ...] = PHENOMENON_SOURCES + tuple(back_source(d) for d in H_DOMAINS)


def row(feature: str, source: str) -> str:
    """The `feature|measure|source` row id of the card's tables."""
    return row_id(feature, MEASURE, source)


def did(recipe: str, c1: str, c2: str) -> TableSpec:
    """d(c1) - d(c2) with d = WinViT - slidewin."""
    return TableSpec('did', recipe, pair=(row(WINVIT, c1), row(SLIDEWIN, c1), row(WINVIT, c2), row(SLIDEWIN, c2)))
