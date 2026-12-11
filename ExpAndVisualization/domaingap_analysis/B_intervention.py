"""B_intervention -- with the pool target P first, does the direction of contrastive search training reverse? B1: the card's arms_by_source and gain_by_domain (`card`).

    python -m ExpAndVisualization.domaingap_analysis.B_intervention card <score|report> [resume|fresh]
        B1: the card's R@100 grid of every feature of `coae_factors.FEATURES` (uni2, xV, xP2, xPV2) under slidewin and WinViT vit1024 on each query domain, and
        A_phenomenon's `gain_by_domain` (WinViT - slidewin of the same feature, paired per query), a row of panels a feature (its folder in common/layout.py). xPV2 has
        slidewin only (it has no WinViT): the grid's WinViT row is one cell short and `gain_by_domain` has no xPV2 row. The figure form is descriptive.

    python -m ExpAndVisualization.domaingap_analysis.B_intervention cause <score|report> [resume|fresh]
        B2: on uni2, what the real photo costs slidewin and WinViT each (paired, per scorer, photo against every domain), from the score files of A_phenomenon's setting
        (`common/scorer_gap.py`); nothing more is scored. EXPVIS_TABLES=factors,decomposition|all adds the tables on the scan's grid (aligned by H: a ceiling) and the terms of the score.
"""
from __future__ import annotations

import sys
from typing import Callable, Dict, List, Tuple

from locascope import paths as _paths                                                       # noqa: F401

from ExpAndVisualization.core.card.tables import TableSpec                                               # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                            # noqa: E402
from ExpAndVisualization.core.evalsets.queries import grid_source                                          # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec                                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common import coae_factors                                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run as run_experiment                      # noqa: E402  (`run` is the harness's own entry)
from ExpAndVisualization.domaingap_analysis.common.figures import GAIN_YLIM, gain_tables                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.scorer_gap import DOMAINS, EVALSET, SLIDEWIN, SOURCES, WINVIT, did, row     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import paired                                  # noqa: E402

REAL: str = 'realistic'
X_ORDER: Tuple[str, ...] = ('wsi:invH', 'sim-ad-chroma4:invH', 'sim-ood-soft:invH', 'sim-ood-heavy:invH', 'photo:raw')     # the x axis of `arms_by_source`: a fixed list, not sorted


def card_experiment() -> Experiment:
    """B1: R@100_lattice of every feature of the fov factor table under slidewin (first row) and, for those that have one, WinViT vit1024 (second row) on each query domain;
    the features with P are marked. `gain_by_domain` is A_phenomenon's figure (the same function, measure and y range) with a row of panels a feature with WinViT, on the
    sources of `GAIN_SOURCES` this report scores."""
    feats: Tuple[coae_factors.Feature, ...] = tuple(coae_factors.FEATURES.values())
    with_wv: Tuple[coae_factors.Feature, ...] = tuple(f for f in feats if f.winvit)
    if feats[:len(with_wv)] != with_wv:
        raise ValueError('B1: the features without WinViT must come last in FOV_FEATURES (the grid columns align by position)')
    sw: Tuple[str, ...] = tuple(f.sw for f in feats)
    wv: Tuple[str, ...] = tuple(f.wv for f in with_wv)
    grid: FigureSpec = FigureSpec('arms_by_source', REAL, x_order=X_ORDER, stat='hit100', cells=(sw, wv),
                                  marked=tuple(s for f in coae_factors.WITH_P for s in f.scorers))
    gain: FigureSpec = FigureSpec('gain_by_domain', REAL, pairs=coae_factors.GAIN_PAIRS, ylim=GAIN_YLIM)
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL),) + gain_tables(REAL, coae_factors.GAIN_PAIRS, coae_factors.SOURCES)    # `paired`: the gain_by_domain figure's data
    return Experiment('B1_arms_by_source', 'Under which search head does a feature with P keep its R@100 from the simulations to the real photo?', coae_factors.EVALSET,
                      coae_factors.SOURCES, coae_factors.SOURCES, sw + wv, (REAL,), tables, (grid, gain),
                      groups=tuple((f.name, f.scorers) for f in feats))


CARD: Experiment = card_experiment()


def cause_experiment() -> Experiment:
    """B2: on uni2, what the real photo costs each window scorer, read from the score files A_phenomenon's setting fills (`scorer_gap`: nothing more is scored).
    Always made: each scorer's own loss from every domain to the photo at the photo's own scale and turn (slidewin equal in every term, WinViT not = the simulation is aligned
    with the photo in the FM's untrained statistics, and the trained head tells them apart). Groups: `factors` (the images back on the scan's grid, aligned by H: a ceiling) and
    `decomposition` (which term of the score)."""
    # what a domain costs each scorer: photo against each domain, per scorer
    tables: Tuple[TableSpec, ...] = tuple(paired(REAL, row(f, 'photo:raw'), row(f, grid_source(d))) for f in (WINVIT, SLIDEWIN) for d in DOMAINS if d != 'photo')
    more: Tuple[Tuple[str, Tuple[TableSpec, ...]], ...] = (
        # which factor: the photo against the simulation and against the scan on the scan's grid (photometry alone), the photo as it is against the photo aligned (geometry alone),
        # per scorer and as the difference of the scorer differences; the dose = the scorer difference against 1 - ncc of the photo's own H
        ('factors', (*(paired(REAL, row(f, 'photo:H'), row(f, 'sim-ad-chroma4:invH-H')) for f in (WINVIT, SLIDEWIN)),
                     *(paired(REAL, row(f, 'photo:H'), row(f, 'wsi:invH-H')) for f in (WINVIT, SLIDEWIN)),
                     *(paired(REAL, row(f, 'photo:raw'), row(f, 'photo:H')) for f in (WINVIT, SLIDEWIN)),
                     did(REAL, 'photo:H', 'wsi:invH-H'), did(REAL, 'photo:raw', 'photo:H'),
                     *(TableSpec('dose', REAL, pair=(row(WINVIT, s), row(SLIDEWIN, s)), stat='neglog10rank', dose='ncc') for s in ('photo:raw', 'sim-ad-chroma4:invH')))),
        # which term of the score: margin (base, loss, tail against wsi:raw), parts and decompose (spread, consumed)
        ('decomposition', (TableSpec('margin', REAL), TableSpec('parts', REAL), TableSpec('decompose', REAL))))
    return Experiment('B2_cause', 'On uni2, what does the real photo cost each window scorer, and which factor and which term of the score is it?', EVALSET,
                      SOURCES, SOURCES, (SLIDEWIN, WINVIT), (REAL,), tables, (), more_tables=more)


CAUSE: Experiment = cause_experiment()


def command(exp: Experiment) -> Callable[[List[str]], int]:
    """`<name> <score|report> [resume|fresh]`: one experiment through the one harness (`core.experiment.run`)."""
    def go(argv: List[str]) -> int:
        mode: str = argv[0] if argv else 'report'
        run_kind: str = argv[1] if len(argv) > 1 else 'resume'
        return run_experiment(exp, mode, run_kind)
    return go


COMMANDS: Dict[str, Callable[[List[str]], int]] = {'card': command(CARD), 'cause': command(CAUSE)}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'usage: B_intervention.py {"|".join(COMMANDS)} [options]')
    return COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == '__main__':
    sys.exit(main())
