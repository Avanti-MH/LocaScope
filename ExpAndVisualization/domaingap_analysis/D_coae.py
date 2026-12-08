"""D_coae -- step D, the CoAE check: do the CoAE features get invariance from P and discrimination from contrast? Every report of the folders D/ (common/layout.py).
D1 (`D1_zplane`, `zplane`): the z plane of the variants (uni2, xP2, xV, RP2, RV2, RPV2: `coae_factors.VARIANTS`) on `tile256`, x = z of wsi:raw, y = z of the photo, with the
gap plane tables (the "why": the feature makes the gap smaller against the positions' spacing).
D2 (`D2_offset`, `offset_coae`, report only, not in `all`; never `score` it): the offset curves of C5 (`common/offset.py`) for uni2, xV, xP2, RPV2 (the tile specs of
`coae_factors.VARIANTS`, one cosine each), from the `tile256` score files D1 wrote.
D3 (`D3_variants`, `table`): the found rate of the CoAE variants and untrained uni2 under slidewin and WinViT vit512 on the real photos (`tables/D3_variants.tsv`, counted from
the RealTest caches; a variant not yet run is a TODO row).

    python -m ExpAndVisualization.domaingap_analysis.D_coae table

    python -m ExpAndVisualization.domaingap_analysis.D_coae <score|report> [zplane|offset_coae|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from ExpAndVisualization.core.experiment import Experiment                                                 # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                        # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.coae_factors import FOV_FEATURES, VARIANTS             # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset import offset_experiment                        # noqa: E402  (the import registers the `offset` figure)
from ExpAndVisualization.domaingap_analysis.common.screen_tables import TABLE_STEP, write_screen_table     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import (GAP_EVALSET, GAP_SOURCES, SEARCHED, gap_rule_lower, gap_tables, gap_verdict, z_plane_figures)   # noqa: E402

ZPLANE_CLAIM: str = """THE GAP PLANE (`outside.py`, spec_fixes 14). CoAE xP2 is still outside the simulations on `effect` (the distance of the photo is divided by an unseen simulation's, and CoAE is
   trained to be invariant to simulations, so both shrink and the ratio stays); `consumed` is in the unit of the distance to the other places. Tables `gap_plane [turn-known]` (photo:H: a ceiling) and `gap_plane [realistic]` (photo:raw), read from the `tile256` score files, now for every variant of `coae_factors.VARIANTS` with uni2 cls_avg as the echo; figures `z_plane_H`, `z_plane_raw` (x = z of wsi:raw, y = z of the photo).
   Rule (hard and easy each): consumed(xP2) -
   consumed(uni2) and z_loss(xP2) - z_loss(uni2) (paired, 95 % intervals over slides) both with the upper end below 0 = holds; only the first = `consumed only` (the shift that carries no rank went,
   the positive's z did not: "the gap is smaller" is not written). x is reported, not in the rule. Written after xP2's consumed was seen: not a prediction."""

REAL: str = 'realistic'
KNOWN: str = 'turn-known'

#: the gap plane's reference: the CoAE variants against uni2 cls_avg (the echo and the reference), read from the score files of `tile256` (the twin files for x, the
#: pool files for y); the tables, sources and figures are `common/outside.py`'s
GAP_FM: str = VARIANTS['uni2'].tile


def verdict_gap(long: pd.DataFrame) -> str:
    """The gap plane's rule for CoAE xP2 (consumed and z_loss of xP2 both below uni2's, hard and easy each; written after xP2's consumed had been seen, so it is not a
    prediction)."""
    return f'gap plane (the "why"): {gap_verdict(long, gap_rule_lower(COAE_XP2, GAP_FM))}'


# ----------------------------------------------------------------------------------------------------------------------------------
# D1: the z plane of the variants
# ----------------------------------------------------------------------------------------------------------------------------------

def zplane_experiment() -> Experiment:
    """D1: every variant of `VARIANTS` on the tile set: the pool score files of `GAP_SOURCES` (the sources M1Real scored uni2 and xP2 with, every one a turn source), the two
    gap plane tables (uni2 the echo) and their z plane: filled = a variant with V (`Feature.v`), hollow = without."""
    tiles: Tuple[str, ...] = tuple(v.tile for v in VARIANTS.values())
    coae: Tuple[str, ...] = tuple(t for t in tiles if t != GAP_FM)
    with_v: Tuple[str, ...] = tuple(v.tile for v in VARIANTS.values() if v.v)
    return Experiment('D1_zplane', 'Do the CoAE variants keep the places apart with the real photo as well as without the gap (z plane)?', GAP_EVALSET, GAP_SOURCES, GAP_SOURCES,
                      tiles, (REAL, KNOWN), gap_tables(coae, GAP_FM), z_plane_figures(with_v), claim=ZPLANE_CLAIM, verdict=verdict_gap)


# ----------------------------------------------------------------------------------------------------------------------------------
# D2: the offset curves of C5 for the CoAE step's features (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

#: uni2, xV, xP2, RPV2 as tile features (the specs D1 scored on `tile256`, in the shared score files: D1 has no score space of its own)
OFFSET_COAE_FEATURES: Tuple[str, ...] = tuple(VARIANTS[n].tile for n in FOV_FEATURES)
OFFSET_COAE_KINDS: Tuple[Tuple[str, str], ...] = (('', SEARCHED),)      # one figure file a stratum: each of these features has one measure (a cosine), `measure_of` does not read the kind
OFFSET_CLAIM: str = ('CONTEXT. D1 (`D1_zplane`) gives the z of the true place at its centre for the CoAE variants; this draws, for uni2, xV, xP2 and RPV2, that z and '
                     'the share within rank 100 as the true place is offset from the centre by 0, 8, ..., 96 level px, for the same domain (wsi:raw: the scan tile against '
                     'the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the photo as it is (photo:raw, realistic: the conclusion). '
                     'z = 0 is the mean of the query\'s own negatives (a random place), the dashed line the mean rank-100 line, the band the confusers\' 5-95 % (mean 0, sd 1 '
                     'by construction). Exactly: R@100_lattice = Σ_r p_r R@100(r) on the same queries, p = the lattice weights. One measure a feature (cosine, no shift '
                     'search). Offsets beyond 96 px are not measured. Descriptive: no verdict. Written on 2026-12-03 AFTER D1\'s z values had been seen. Report only, from '
                     'the existing score files.')


def offset_coae_experiment() -> Experiment:
    """D2: the offset curves of C5 for the CoAE step's features, from the score files of D1."""
    return offset_experiment('D2_offset', 'How far must the centre be offset until the true place scores as a random place does, for uni2, xV, xP2 and RPV2?',
                             OFFSET_COAE_FEATURES, OFFSET_COAE_KINDS, OFFSET_CLAIM)


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (zplane_experiment(),)}      # `all`, in folder order
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for e in (offset_coae_experiment(),)}}             # D2: report only, by name, never part of `all`
ALIASES: Dict[str, str] = {'zplane': 'D1_zplane', 'offset_coae': 'D2_offset'}


#: D3: the CoAE variants' found rate on the real photos, untrained uni2 beside them, from the RealTest caches (no scoring)
TABLE_NAME: str = 'D3_variants'
TABLE_FILE: Path = Path(__file__).parent / 'tables' / f'{TABLE_NAME}.tsv'
TABLE_LAYOUTS: Tuple[str, ...] = ('variants', 'long', 'time')


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == TABLE_STEP:
        return write_screen_table(TABLE_NAME, TABLE_FILE, TABLE_LAYOUTS)
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
