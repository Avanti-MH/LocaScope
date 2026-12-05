"""N_numerics -- what changes when uni2 runs in bf16 (bfloat16 weights, no autocast: the numerics of the CoAE FM) instead of fp16 (float32 weights under fp16 autocast): the same queries,
the same candidates, the same scorers and card, a row of each numerics side by side. Not in the story. Whether bf16 is adopted is read off by the user, nothing here decides it.
N1 (`N1_numerics_tile`, `tile`): the `fm:` features on `tile256`. N2 (`N2_numerics_fov`, `fov`): uni2's window scorers on `fov` (the WinViT is the one trained on fp16 features; only
its input features' numerics change). Read the lattice columns of `realistic`; `turn-known` and the centre-aligned reads are ceilings.

    python -m ExpAndVisualization.domaingap_analysis.N_numerics <score|report> [tile|fov|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from typing import Dict, Tuple

from ExpAndVisualization.core.card.tables import TableSpec
from ExpAndVisualization.core.experiment import Experiment
from ExpAndVisualization.domaingap_analysis.M1_real import M1_SOURCES
from ExpAndVisualization.domaingap_analysis.common.arms import run_named
from ExpAndVisualization.domaingap_analysis.common.coae_factors import EVALSET, SOURCES, VARIANTS

REAL: str = 'realistic'
KNOWN: str = 'turn-known'

#: the tile features, each fp16 (no `@`) beside its bf16
TILE_FEATURES: Tuple[str, ...] = ('fm:uni2-cls_avg', 'fm:uni2-cls_avg@bf16', 'fm:uni2-cls', 'fm:uni2-cls@bf16')


def bf16_scorer(spec: str) -> str:
    """The window scorer spec `spec` (`<prefix>:<arm>`) with its encoder in bf16."""
    prefix: str
    arm: str
    prefix, _, arm = spec.partition(':')
    return f'{prefix}@bf16:{arm}'


#: uni2 under slidewin and WinViT vit1024, each fp16 beside its bf16
FOV_SCORERS: Tuple[str, ...] = (VARIANTS['uni2'].sw, bf16_scorer(VARIANTS['uni2'].sw), VARIANTS['uni2'].wv, bf16_scorer(VARIANTS['uni2'].wv))

#: the tables both experiments have
TABLES_REAL: Tuple[TableSpec, ...] = (TableSpec('rank', REAL), TableSpec('margin', REAL), TableSpec('shift', REAL, stat='hit30'), TableSpec('shift', REAL, stat='z'))

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (
    Experiment('N1_numerics_tile', 'Position known (a ceiling) and the lattice columns: do the uni2 tile features rank the places differently in bf16 than in fp16?',
               'tile256', M1_SOURCES, M1_SOURCES, TILE_FEATURES, (REAL, KNOWN), TABLES_REAL + (TableSpec('rank', KNOWN),), ()),
    Experiment('N2_numerics_fov', 'Do uni2\'s window searches (slidewin, WinViT) rank the places of a whole photo differently in bf16 than in fp16?',
               EVALSET, SOURCES, SOURCES, FOV_SCORERS, (REAL,), TABLES_REAL, ()))}
ALIASES: Dict[str, str] = {'tile': 'N1_numerics_tile', 'fov': 'N2_numerics_fov'}


def main() -> int:
    return run_named(EXPERIMENTS, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
