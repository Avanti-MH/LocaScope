"""C_signal_direction -- which cue to depend on, judged on the SIMULATIONS (the real photo is never used here).
C1 (`C_tolerance`, `tolerance`; `common/tolerance.py`): the tolerance curves on the simulations: scale and turn errors on sim-ad-chroma4, imaging strength on the WSI +
`sim-imaging-x<k>`; y = R@100; lines = grey, bp, mono, poc, lp at one band and uni2; D1 draws the same form on the real photos. Its score files are in a space of their own,
`results/scores/spaces/tolerance/`.
C2 (`C_band_phase`, `band_profile`): the octave bands' phase agreement (BLPOC), a line a simulation: which bands survive and which single factor a band's loss resembles.

    python -m ExpAndVisualization.domaingap_analysis.C_signal_direction <score|report> [band|tol|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

from ExpAndVisualization.core.card.boot import wmean                                                     # noqa: E402
from ExpAndVisualization.core.card.stats import derived                                                   # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, lookup                                        # noqa: E402
from ExpAndVisualization.core.evalsets.queries import grid_source                                         # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec, figure                                           # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run_named                                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import SEARCHED                                # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import CONTEXT, KNOWN, REAL, SIMS, STRATA, combine, grid_srcs, row_of, turn_of      # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.tolerance import c1_experiment                           # noqa: E402

ONLY: Tuple[str, ...] = tuple(f'sim-only-{f}' for f in ('blur', 'noise', 'colour', 'chroma', 'soft', 'level'))
BANDS: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))      # octave bands, cycles / 256 px


# ----------------------------------------------------------------------------------------------------------------------------------
# the experiments
# ----------------------------------------------------------------------------------------------------------------------------------

def exp_b() -> Experiment:
    """(b) Phase agreement per octave band (BLPOC): which bands are invariant and still discriminate, and which factor each band's consumed follows."""
    sources: Tuple[str, ...] = grid_srcs(('photo', 'wsi', 'sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft', 'sim-bench-real') + ONLY) + ('photo:H', 'wsi:raw')
    return Experiment(
        'C_band_phase', 'Which bands\' phase survives photo vs scan, and which single factor does a band\'s loss resemble?', 'tile256',
        sources, turn_of(sources),
        tuple(f'sig:poc-{lo}-{hi}' for lo, hi in BANDS) + ('sig:grey',), (REAL, KNOWN),         # sig:grey: the baseline of the claim
        (TableSpec('rank', REAL), TableSpec('parts', REAL), TableSpec('rank', KNOWN)),
        (FigureSpec('band_profile', REAL),), claim=CLAIMS['b'], verdict=verdict_b)


CLAIMS: Dict[str, str] = {
    'b': CONTEXT + '\n\n(b) CLAIM. There are frequency bands whose phase survives in the real photo and in the simulations and still tells places apart. TEST. At least one octave band has the lower end '
         'of the interval of R@100_lattice above the value of `sig:grey` on `photo:raw` and on the three unseen simulators. Does not hold = no band has both. IF IT DOES NOT HOLD. "One band is '
         'not enough, several bands are used together" (phasetiles uses two); the chain is unchanged.'}


def verdict_b(long: pd.DataFrame) -> str:
    """At least one band has the lower end of R@100_lattice above sig:grey's value on photo:raw and on the three unseen simulators."""
    sources: Tuple[str, ...] = ('photo:raw',) + tuple(grid_source(s) for s in SIMS)
    out: List[Optional[bool]] = []
    st: str
    for st in STRATA:
        grey: List[Optional[pd.Series]] = [lookup(long, f'rank [{REAL}]', row_of('sig:grey', s), st) for s in sources]
        if any(g is None for g in grey):
            out.append(None)
            continue
        best: bool = False
        lo: int
        hi: int
        for lo, hi in BANDS:
            rows: List[Optional[pd.Series]] = [lookup(long, f'rank [{REAL}]', row_of(f'sig:poc-{lo}-{hi}', s), st) for s in sources]
            if any(r is None for r in rows):
                continue
            best = best or all(float(r['R@100_lattice_lo']) > float(g['R@100_lattice']) for r, g in zip(rows, grey) if r is not None and g is not None)
        out.append(best)
    return combine(out, 'a band above sig:grey on photo:raw and the unseen simulators')


# ----------------------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------------------

@figure('band_profile')
def band_profile(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """x = the octave band, y = mean consumed (solid) and mean spread (dashed), one line a domain."""
    sub: pd.DataFrame = derived(pq[pq['recipe'] == spec.recipe])
    sub = sub[sub['feature'].str.startswith('sig:poc-') & sub['measure'].str.endswith(SEARCHED)]
    fig: plt.Figure
    ax: plt.Axes
    fig, ax = plt.subplots(figsize=(8, 5))
    ax2: plt.Axes = ax.twinx()
    names: List[str] = [f'sig:poc-{lo}-{hi}' for lo, hi in BANDS if f'sig:poc-{lo}-{hi}' in set(sub['feature'])]
    i: int
    src: str
    for i, src in enumerate(dict.fromkeys(sub['source'])):
        c: Any = plt.cm.tab20(i % 20)
        ys: List[float] = [wmean(sub[(sub['feature'] == n) & (sub['source'] == src)]['consumed'].to_numpy(), np.ones(int(((sub['feature'] == n) & (sub['source'] == src)).sum()))) for n in names]
        sp: List[float] = [wmean(sub[(sub['feature'] == n) & (sub['source'] == src)]['spread'].to_numpy(), np.ones(int(((sub['feature'] == n) & (sub['source'] == src)).sum()))) for n in names]
        ax.plot(range(len(names)), ys, marker='o', color=c, label=src)
        ax2.plot(range(len(names)), sp, ls='--', color=c)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[len('sig:poc-'):] for n in names])
    ax.set_xlabel('band (cycles / 256 px)')
    ax.set_ylabel('mean consumed (solid)')
    ax2.set_ylabel('mean spread (dashed)')
    ax.legend(fontsize=6)
    path: Path = out / f'band_profile_{spec.recipe}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (c1_experiment(), exp_b())}
ALIASES: Dict[str, str] = {'band': 'C_band_phase', 'tol': 'C_tolerance'}


def main() -> int:
    return run_named(EXPERIMENTS, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())
