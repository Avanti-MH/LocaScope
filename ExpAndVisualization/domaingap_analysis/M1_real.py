"""M1Real -- position known (a ceiling): the centre-aligned read of tile256, uni2 cls_avg and CoAE xP2 cls; conclusions come from the lattice columns and from F. The first read of
the tile256 evaluation set; B and F draw their figures from these score files (`FigureSpec.evalset`).

    python -m ExpAndVisualization.domaingap_analysis.M1_real <score|report> [all] [resume|fresh]     -> its folder in common/layout.py (M1Real)
    EXPVIS_TABLES=ceiling,controls,decomposition|all adds the tables beyond the rank table of `realistic`.
"""
from __future__ import annotations

import sys
from typing import Tuple

from ExpAndVisualization.core.card.tables import TableSpec
from ExpAndVisualization.core.experiment import Experiment
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, RAW_SIMS, run

M1_SOURCES: Tuple[str, ...] = ('photo:raw', 'wsi:invH', 'sim-ad-chroma4:invH', 'photo:H', 'wsi:raw') + RAW_SIMS

EXPERIMENT: Experiment = (
    Experiment('M1Real', 'Position known (a ceiling): the centre-aligned read of tile256, uni2 cls_avg and CoAE xP2 cls; conclusions come from the lattice columns and from F',
               'tile256', M1_SOURCES, M1_SOURCES,
               ('fm:uni2-cls_avg', COAE_XP2), ('realistic', 'turn-known'),
               (TableSpec('rank', 'realistic'),),      # the read: the lattice columns under realistic
               (),      # no figures: B and F draw the ones that support their claims from these score files (`FigureSpec.evalset`)
               more_tables=(('ceiling', (TableSpec('rank', 'turn-known'),)),
                            ('controls', (TableSpec('shift', 'realistic', stat='hit30'), TableSpec('shift', 'realistic', stat='z', tag='z'))),
                            ('decomposition', (TableSpec('margin', 'realistic'), TableSpec('parts', 'realistic'), TableSpec('population', 'realistic'))))))


def main() -> int:
    mode: str = sys.argv[1]
    run_kind: str = sys.argv[3] if len(sys.argv) > 3 else 'resume'      # run.sh MODE=analysis passes: STEP NAMES RUN
    return run(EXPERIMENT, mode, run_kind)


if __name__ == '__main__':
    sys.exit(main())
