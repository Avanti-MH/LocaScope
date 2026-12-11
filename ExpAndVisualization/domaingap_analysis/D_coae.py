"""D_coae -- step D, the CoAE check: do the CoAE features get invariance from P and discrimination from contrast? Every report of the folders D/ (common/layout.py).
D1, D2 and D3 each come in two batches (`coae_factors.BATCHES`): `main` = uni2, xV, xP2, xPV2; `withR` = the discussion batch, which adds the variants with the
reconstruction term (RP2, RV2, RPV2) and whose report names end in `_R`.
D1 (`D1_zplane`, `zplane`): the z plane of the batch's variants on `tile256`, x = z of wsi:raw, y = z of the photo, with the gap plane tables (the "why": the feature makes
the gap smaller against the positions' spacing).
D2 (`D2_offset`, `offset_coae`, report only, not in `all`; never `score` it): the offset curves of C5 (`common/offset.py`) for the batch's offset variants (the tile specs
of `coae_factors.VARIANTS`, one cosine each), from the `tile256` score files D1 wrote.
D3 (`D3_variants`, `table`): the found rate of the CoAE variants and untrained uni2 under slidewin and WinViT vit512 on the real photos (`tables/D3_variants*.tsv`, a file
a batch, counted from the RealTest caches; a variant not yet run is a TODO row).

    python -m ExpAndVisualization.domaingap_analysis.D_coae table [main|withR|all]

    python -m ExpAndVisualization.domaingap_analysis.D_coae <score|report> [zplane|offset_coae|zplane_R|offset_coae_R|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

from ExpAndVisualization.core.availability import worst_rc                                                  # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                 # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run_named                        # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.coae_factors import BATCHES, Batch, Feature, VARIANTS    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset import offset_experiment                        # noqa: E402  (the import registers the `offset` figure)
from ExpAndVisualization.domaingap_analysis.common.screen_tables import TABLE_STEP, write_screen_table     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import GAP_EVALSET, GAP_SOURCES, SEARCHED, gap_tables, z_plane_figures   # noqa: E402


def zplane_claim(batch: Batch) -> str:
    """The claim of D1 for the variants of `batch`."""
    return f"""THE GAP PLANE (`outside.py`, spec_fixes 14). CoAE xP2 is still outside the simulations on `effect` (the distance of the photo is divided by an unseen simulation's, and CoAE is
   trained to be invariant to simulations, so both shrink and the ratio stays); `consumed` is in the unit of the distance to the other places. Tables `gap_plane [turn-known]` (photo:H: a ceiling) and `gap_plane [realistic]` (photo:raw), read from the `tile256` score files, for the variants of the batch `{batch.name}` ({', '.join(batch.tile)}) with uni2 cls_avg as the echo; figures `z_plane_H`, `z_plane_raw` (x = z of wsi:raw, y = z of the photo).
   The tables hold consumed(variant) - consumed(uni2) and z_loss(variant) - z_loss(uni2) (paired, 95 % intervals over slides) over the set's queries; x is reported beside them."""


REAL: str = 'realistic'
KNOWN: str = 'turn-known'

#: the gap plane's reference: the CoAE variants against uni2 cls_avg (the echo and the reference), read from the score files of `tile256` (the twin files for x, the
#: pool files for y); the tables, sources and figures are `common/outside.py`'s
GAP_FM: str = VARIANTS['uni2'].tile


# ----------------------------------------------------------------------------------------------------------------------------------
# D1: the z plane of the variants
# ----------------------------------------------------------------------------------------------------------------------------------

def zplane_experiment(batch: Batch) -> Experiment:
    """D1: the variants of `batch.tile` on the tile set: the pool score files of `GAP_SOURCES` (the sources M1Real scored uni2 and xP2 with, every one a turn source), the two
    gap plane tables (uni2 the echo) and their z plane: filled = a variant with V (`Feature.v`), hollow = without."""
    feats: Tuple[Feature, ...] = tuple(VARIANTS[n] for n in batch.tile)
    tiles: Tuple[str, ...] = tuple(f.tile for f in feats)
    coae: Tuple[str, ...] = tuple(t for t in tiles if t != GAP_FM)
    with_v: Tuple[str, ...] = tuple(f.tile for f in feats if f.v)
    return Experiment(f'D1_zplane{batch.suffix}', 'Do the CoAE variants keep the places apart with the real photo as well as without the gap (z plane)?', GAP_EVALSET,
                      GAP_SOURCES, GAP_SOURCES, tiles, (REAL, KNOWN), gap_tables(coae, GAP_FM), z_plane_figures(with_v), claim=zplane_claim(batch))


# ----------------------------------------------------------------------------------------------------------------------------------
# D2: the offset curves of C5 for the CoAE step's features (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

OFFSET_COAE_KINDS: Tuple[Tuple[str, str], ...] = (('', SEARCHED),)      # one figure file: each of these features has one measure (a cosine), `measure_of` does not read the kind


def offset_claim(batch: Batch) -> str:
    """The claim of D2 for the offset variants of `batch`."""
    return (f'CONTEXT. D1 (`D1_zplane`) gives the z of the true place at its centre for the CoAE variants; this draws, for {", ".join(batch.offset)}, that z and '
            'the share within rank 100 as the true place is offset from the centre by 0, 8, ..., 96 level px, for the same domain (wsi:raw: the scan tile against '
            'the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the photo as it is (photo:raw, realistic: the conclusion). '
            'z = 0 is the mean of the query\'s own negatives (a random place), the dashed line the mean rank-100 line, the band the confusers\' 5-95 % (mean 0, sd 1 '
            'by construction). Exactly: R@100_lattice = Σ_r p_r R@100(r) on the same queries, p = the lattice weights. One measure a feature (cosine, no shift '
            'search). Offsets beyond 96 px are not measured. Descriptive. Report only, from '
            'the existing score files.')


def offset_coae_experiment(batch: Batch) -> Experiment:
    """D2: the offset curves of C5 for the offset variants of `batch` as tile features, from the score files of D1 (the shared `tile256` score files: D1 has no score
    space of its own)."""
    feats: Tuple[str, ...] = tuple(VARIANTS[n].tile for n in batch.offset)
    names: str = ', '.join(batch.offset)
    return offset_experiment(f'D2_offset{batch.suffix}', f'How far must the centre be offset until the true place scores as a random place does, for {names}?',
                             feats, OFFSET_COAE_KINDS, offset_claim(batch))


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

MAIN: Batch = BATCHES['main']
#: `all`: the main batch's D1 (its score step fills every tile256 leaf both batches read)
EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (zplane_experiment(MAIN),)}
#: by name: D1 and D2 of every batch (D2 and the discussion batch are never part of `all`; D2 is report only)
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for b in BATCHES.values() for e in (zplane_experiment(b), offset_coae_experiment(b))}}
ALIAS_STEMS: Tuple[Tuple[str, str], ...] = (('zplane', 'D1_zplane'), ('offset_coae', 'D2_offset'))
ALIASES: Dict[str, str] = {f'{alias}{b.suffix}': f'{name}{b.suffix}' for b in BATCHES.values() for alias, name in ALIAS_STEMS}


#: D3: the CoAE variants' found rate on the real photos, untrained uni2 beside them, from the RealTest caches (no scoring)
TABLE_STEM: str = 'D3_variants'
TABLE_NAMES: Dict[str, str] = {b.name: f'{TABLE_STEM}{b.suffix}' for b in BATCHES.values()}      # batch -> report name (common/layout.py)
TABLE_LAYOUTS: Tuple[str, ...] = ('variants', 'long', 'time')


def table_file(name: str) -> Path:
    """The table file of the report `name`."""
    return Path(__file__).parent / 'tables' / f'{name}.tsv'


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == TABLE_STEP:
        keys: List[str] = list(BATCHES) if len(sys.argv) < 3 or sys.argv[2] == 'all' else sys.argv[2].split(',')
        rc: int = 0
        k: str
        for k in keys:                             # KeyError on an unknown batch: the known ones are BATCHES' keys
            rc = worst_rc(rc, write_screen_table(TABLE_NAMES[k], table_file(TABLE_NAMES[k]), TABLE_LAYOUTS))
        return rc
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
