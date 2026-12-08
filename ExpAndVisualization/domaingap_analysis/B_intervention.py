"""B_intervention -- with the pool target P first, does the direction of contrastive search training reverse? B1: the card's arms_by_source and gain_by_domain (`card`).

    python -m ExpAndVisualization.domaingap_analysis.B_intervention card <score|report> [resume|fresh]
        B1: the card's R@100 grid of every feature of `coae_factors.FEATURES` under slidewin and WinViT vit1024 on each query domain, and A_phenomenon's `gain_by_domain`
        (WinViT - slidewin of the same feature, paired per query), a row of panels a feature, a panel a stratum (its folder in common/layout.py). The figure form is descriptive.
"""
from __future__ import annotations

import sys
from typing import Callable, Dict, List, Tuple

from locascope import paths as _paths                                                       # noqa: F401

from ExpAndVisualization.core.card.tables import TableSpec                                               # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                            # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec                                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common import coae_factors                                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run as run_experiment                      # noqa: E402  (`run` is the harness's own entry)
from ExpAndVisualization.domaingap_analysis.common.figures import GAIN_YLIM, gain_tables                  # noqa: E402

REAL: str = 'realistic'
X_ORDER: Tuple[str, ...] = ('wsi:invH', 'sim-ad-chroma4:invH', 'sim-ood-soft:invH', 'sim-ood-heavy:invH', 'photo:raw')     # the x axis of `arms_by_source`: a fixed list, not sorted


def card_experiment() -> Experiment:
    """B1: R@100_lattice of every feature of the fov factor table under slidewin (first row) and WinViT vit1024 (second row) on each query domain; the features with P are marked.
    `gain_by_domain` is A_phenomenon's figure (the same function, measure and y range) with a row of panels a feature, on the sources of `GAIN_SOURCES` this report scores."""
    feats: Tuple[coae_factors.Feature, ...] = tuple(coae_factors.FEATURES.values())
    sw: Tuple[str, ...] = tuple(f.sw for f in feats)
    wv: Tuple[str, ...] = tuple(f.wv for f in feats)
    grid: FigureSpec = FigureSpec('arms_by_source', REAL, x_order=X_ORDER, stat='hit100', cells=(sw, wv),
                                  marked=tuple(f.sw for f in coae_factors.WITH_P) + tuple(f.wv for f in coae_factors.WITH_P))
    gain: FigureSpec = FigureSpec('gain_by_domain', REAL, pairs=coae_factors.GAIN_PAIRS, ylim=GAIN_YLIM)
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL),) + gain_tables(REAL, coae_factors.GAIN_PAIRS, coae_factors.SOURCES)    # `paired`: the gain_by_domain figure's data
    return Experiment('B1_arms_by_source', 'Under which search head does a feature with P keep its R@100 from the simulations to the real photo?', coae_factors.EVALSET,
                      coae_factors.SOURCES, coae_factors.SOURCES, sw + wv, (REAL,), tables, (grid, gain),
                      groups=tuple((f.name, (f.sw, f.wv)) for f in feats))


CARD: Experiment = card_experiment()


def card(argv: List[str]) -> int:
    """`card <score|report> [resume|fresh]`: B1 through the one harness (`core.experiment.run`)."""
    mode: str = argv[0] if argv else 'report'
    run_kind: str = argv[1] if len(argv) > 1 else 'resume'
    return run_experiment(CARD, mode, run_kind)


COMMANDS: Dict[str, Callable[[List[str]], int]] = {'card': card}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'usage: B_intervention.py {"|".join(COMMANDS)} [options]')
    return COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == '__main__':
    sys.exit(main())
