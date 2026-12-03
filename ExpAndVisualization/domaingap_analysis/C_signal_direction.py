"""C_signal_direction -- which cue to depend on, judged on the SIMULATIONS (the real photo is never used here).
C1 (`C_tolerance`, `tolerance`; `common/tolerance.py`): the tolerance curves on the simulations: scale and turn errors on sim-ad-chroma4, imaging strength on the WSI +
`sim-imaging-x<k>`; y = R@100; lines = grey, bp, mono, poc, lp at one band and uni2; D1 draws the same form on the real photos. Its score files are in a space of their own,
`results/scores/spaces/tolerance/`.

    python -m ExpAndVisualization.domaingap_analysis.C_signal_direction <score|report> [tol|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from typing import Dict

from ExpAndVisualization.core.experiment import Experiment                                                # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run_named                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.tolerance import c1_experiment                           # noqa: E402

# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (c1_experiment(),)}
ALIASES: Dict[str, str] = {'tol': 'C_tolerance'}


def main() -> int:
    return run_named(EXPERIMENTS, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
