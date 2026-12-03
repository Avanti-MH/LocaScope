"""The factor table of the CoAE variants: one `Feature` a variant (its encoder, pooling, P and V flags, and its tile feature spec on `tile256`), the whole-photo set's
sources, and the subsets the tests of D2 and the B2 grid read. Shared by `B_intervention` (B2 `arms_by_source`) and `D_coae` (D2's tables, D1's z plane, D3's curves).
Registers nothing; importing it adds the legend names of the window scorers to `arms.LABELS`."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple

from ExpAndVisualization.domaingap_analysis.common.arms import COAE_RP2, COAE_RPV2, COAE_RV2, COAE_XP2, COAE_XV, LABELS, WINVIT_NAME

EVALSET: str = 'fov'
UNSEEN: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')
SOURCES: Tuple[str, ...] = ('photo:raw', 'wsi:invH') + tuple(f'{d}:invH' for d in UNSEEN) + ('sim-bench-real:invH', 'wsi:raw')        # every one a turn source


def slug(text: str) -> str:
    """The cache's spelling of an arm's text (`Uni2CoAE+xV2.weightV1` -> `Uni2CoAE-xV2-weightV1`, `cls_avg` -> `cls-avg`): `stage2_retrieval/Naming.py`."""
    return re.sub(r'[^A-Za-z0-9]+', '-', text).strip('-')


@dataclass(frozen=True)
class Feature:
    """One tile feature of the factor table: its encoder (the first segment of an arm), its pooling, whether it has P (phase) and V (view contrast)."""
    name: str
    encoder: str
    pooling: str
    p: bool
    v: bool
    tile: str                     # the variant's tile feature spec on `tile256` (D1's z plane): `fm:` for uni2, `coae:<run directory>:<usage>` for a CoAE variant

    @property
    def sw(self) -> str:
        """The slidewin scorer spec of the feature (the arm text of the screening, without `arm:` and `@300`)."""
        return f'slidewin:{self.encoder}:SlidingWindow::{self.pooling}-edge1024+mean'

    @property
    def wv(self) -> str:
        """The WinViT (vit1024) scorer spec."""
        return f'winembed:{self.encoder}:WinEmbed::{self.pooling}-edge1024+vit1024-RankInfoNCE+SubJitter'

    @property
    def sw_entry(self) -> str:
        """The start of the slidewin's stage 2 cache entry name."""
        return f'slidewin-{slug(self.encoder)}-{slug(self.pooling)}-edge1024-mean-'

    @property
    def wv_entry(self) -> str:
        return f'winembed-{slug(self.encoder)}-{slug(self.pooling)}-edge1024-vit1024-RankInfoNCE-SubJitter-'


#: the factor table; the arm names are those of story/tables/story02_coae_variants.tsv (cache prefixes `Uni2CoAE-<variant>`; the weights of a variant are found by its name)
#: every variant of the story (D1 draws them all); the names follow story/tables/story02_coae_variants.tsv (xV = xV2.weightV1)
VARIANTS: Dict[str, Feature] = {f.name: f for f in (
    Feature('uni2', 'uni2', 'cls_avg', False, False, 'fm:uni2-cls_avg'),
    Feature('xP2', 'Uni2CoAE+xP2', 'cls', True, False, COAE_XP2),
    Feature('xV', 'Uni2CoAE+xV2.weightV1', 'cls', False, True, COAE_XV),
    Feature('RP2', 'Uni2CoAE+RP2', 'cls', True, False, COAE_RP2),
    Feature('RV2', 'Uni2CoAE+RV2', 'cls', False, True, COAE_RV2),
    Feature('RPV2', 'Uni2CoAE+RPV2', 'cls', True, True, COAE_RPV2))}
#: the variants of the whole-photo (`fov`) factor table, in B1's order: user 2026-12-03, the full 2 x 2 of P and V (neither, V only, P only, P and V); D2's L1 / L2 pairs and B2's grid
#: follow from it
FOV_FEATURES: Tuple[str, ...] = ('uni2', 'xV', 'xP2', 'RPV2')
FEATURES: Dict[str, Feature] = {n: VARIANTS[n] for n in FOV_FEATURES}
WITH_P: Tuple[Feature, ...] = tuple(f for f in FEATURES.values() if f.p)
WITHOUT_P: Tuple[Feature, ...] = tuple(f for f in FEATURES.values() if not f.p)
WITH_V: Tuple[Feature, ...] = tuple(f for f in FEATURES.values() if f.v)
P_ONLY: Tuple[Feature, ...] = tuple(f for f in FEATURES.values() if f.p and not f.v)
GAIN_PAIRS: Tuple[Tuple[str, str], ...] = tuple((f.wv, f.sw) for f in FEATURES.values())      # (WinViT, slidewin) of each feature: the panel rows of gain_by_domain (B2, D2_transfer)

_f: Feature
for _f in FEATURES.values():      # the legend names of the new scorers (`common/arms.py: LABELS`, which the report hands to every figure)
    LABELS.setdefault(_f.sw, f'{_f.name} + slidewin')
    LABELS.setdefault(_f.wv, f'{_f.name} + {WINVIT_NAME}')
