"""The factor table of the CoAE variants: one `Feature` a variant (its encoder, pooling, P and V flags, and its tile feature spec on `tile256`), the whole-photo set's
sources, the subsets the B1 grid reads and the batches of D's reports. Shared by `B_intervention` (B1 `arms_by_source`) and `D_coae` (D1's z plane, D2's curves, D3's table).
Registers nothing; importing it adds the legend names of the window scorers to `arms.LABELS`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from ExpAndVisualization.domaingap_analysis.common.arms import arm_label, COAE_RP2, COAE_RPV2, COAE_RV2, COAE_XP2, COAE_XPV2, COAE_XV, LABELS, WINVIT_NAME

EVALSET: str = 'fov'
UNSEEN: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')
SOURCES: Tuple[str, ...] = ('photo:raw', 'wsi:invH') + tuple(f'{d}:invH' for d in UNSEEN) + ('sim-bench-real:invH', 'wsi:raw')        # every one a turn source


@dataclass(frozen=True)
class Feature:
    """One tile feature of the factor table: its encoder (the first segment of an arm), its pooling, whether it has P (phase) and V (view contrast)."""
    name: str
    encoder: str
    pooling: str
    p: bool
    v: bool
    tile: str                     # the variant's tile feature spec on `tile256` (D1's z plane): `fm:` for uni2, `coae:<run directory>:<usage>` for a CoAE variant
    numerics: str = ''            # the numerics of the window scorers' FM encoder (`slidewin@<numerics>:`); '' = the arm's own, fp16
    winvit: bool = True           # the feature has a trained WinViT (vit1024); False: slidewin only, no WinViT scorer and no gain row

    @property
    def sw(self) -> str:
        """The slidewin scorer spec of the feature (the arm text of the screening, without `arm:` and `@300`)."""
        return f'slidewin{"@" + self.numerics if self.numerics else ""}:{self.encoder}:SlidingWindow::{self.pooling}-expedge+mean'

    @property
    def wv(self) -> str:
        """The WinViT (vit1024) scorer spec."""
        if not self.winvit:
            raise ValueError(f'{self.name} has no WinViT scorer')
        return f'winembed{"@" + self.numerics if self.numerics else ""}:{self.encoder}:WinEmbed::{self.pooling}-expedge+vit1024-RankInfoNCE+SubJitter'

    @property
    def scorers(self) -> Tuple[str, ...]:
        """The window scorer specs the feature has: slidewin, then WinViT when it has one."""
        return (self.sw,) + ((self.wv,) if self.winvit else ())


@dataclass(frozen=True)
class Batch:
    """One set of D's reports: the variants it draws and the suffix of its report names (`D1_zplane<suffix>`, folders in common/layout.py)."""
    name: str                     # the key of BATCHES, the command-line word
    suffix: str                   # '' keeps the main batch's report names and folders
    tile: Tuple[str, ...]         # keys of VARIANTS drawn on tile256 (D1)
    offset: Tuple[str, ...]       # keys of VARIANTS whose offset curves are drawn (D2)


#: the factor table; the variant names follow domaingap_analysis/tables/D3_variants*.tsv (xV = xV2.weightV1, xPV2 = xPV2.weightV1; cache prefixes `Uni2CoAE-<variant>`; the
#: weights of a variant are found by its name); which of them each batch draws is `BATCHES`
VARIANTS: Dict[str, Feature] = {f.name: f for f in (
    Feature('uni2', 'uni2', 'cls_avg', False, False, 'fm:uni2-cls_avg', 'bf16'),
    Feature('xP2', 'Uni2CoAE+xP2', 'cls', True, False, COAE_XP2),
    Feature('xV', 'Uni2CoAE+xV2.weightV1', 'cls', False, True, COAE_XV),
    Feature('xPV2', 'Uni2CoAE+xPV2.weightV1', 'cls', True, True, COAE_XPV2, winvit=False),
    Feature('RP2', 'Uni2CoAE+RP2', 'cls', True, False, COAE_RP2),
    Feature('RV2', 'Uni2CoAE+RV2', 'cls', False, True, COAE_RV2),
    Feature('RPV2', 'Uni2CoAE+RPV2', 'cls', True, True, COAE_RPV2))}
#: the 2 x 2 of P and V (neither, V only, P only, P and V) without the reconstruction term: the main batch, and B1
MAIN_VARIANTS: Tuple[str, ...] = ('uni2', 'xV', 'xP2', 'xPV2')
#: the variants with the reconstruction term R: only in the discussion batch
R_VARIANTS: Tuple[str, ...] = ('RP2', 'RV2', 'RPV2')
#: the variants of the whole-photo (`fov`) factor table; B1's grid follows from it
FOV_FEATURES: Tuple[str, ...] = MAIN_VARIANTS
FEATURES: Dict[str, Feature] = {n: VARIANTS[n] for n in FOV_FEATURES}

BATCHES: Dict[str, Batch] = {b.name: b for b in (
    Batch('main', '', MAIN_VARIANTS, MAIN_VARIANTS),                                   # thesis and defence: no reconstruction term
    Batch('withR', '_R', MAIN_VARIANTS + R_VARIANTS, MAIN_VARIANTS + ('RPV2',)))}      # the discussion: where CoAE's signals are trained
_b: Batch
_n: str
for _b in BATCHES.values():
    for _n in _b.tile + _b.offset:
        if _n not in VARIANTS:
            raise ValueError(f'coae_factors: batch {_b.name!r} names {_n!r}, which is not in VARIANTS')

WITH_P: Tuple[Feature, ...] = tuple(f for f in FEATURES.values() if f.p)
#: (WinViT, slidewin) of each feature: the panel rows of gain_by_domain (B1); a feature without WinViT has no gain row
GAIN_PAIRS: Tuple[Tuple[str, str], ...] = tuple((f.wv, f.sw) for f in FEATURES.values() if f.winvit)

_f: Feature
for _f in FEATURES.values():      # the legend names of the new scorers (`common/arms.py: LABELS`, which the report hands to every figure)
    LABELS.setdefault(_f.sw, arm_label(_f.name, 'slidewin'))
    if _f.winvit:
        LABELS.setdefault(_f.wv, arm_label(_f.name, WINVIT_NAME))
