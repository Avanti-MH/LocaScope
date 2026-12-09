"""The example figure of the simulated photos: ONE WSI field of view (a query of the whole-photo set `fov`, a seeded draw), shown as the scan, through each single change alone
(the `sim-only-*` domains of `core.evalsets.domains`) and through each of the five named simulators (`sim-<k>`). Every image is made by the existing domain code (`domain_picture`,
`write_examples`: one PNG per image, nothing drawn on it); the figure only lays the same PNGs side by side, each labelled by its domain's display name (`SIM_NAMES`). All images
are on the photo's grid, photometric only, so the panels differ in the change alone.

    python -m ExpAndVisualization.sim_params.examples
        -> results/sim_params/examples/examples.<png|pdf> (the figure) and results/sim_params/examples/panels/<one PNG per image>
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from locascope.core.FigureFile import figure_snapshot, remove_stale_figures, save_figure
from locascope.core.PlotStyle import INK, INK_SOFT
from locascope.training.CoAE.Config import ProbeConfig
from locascope.training.CoAE.Sims import probe_labs

from ExpAndVisualization.core.evalsets.domains import SIM_ONLY, make_domain
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import EVALSET_ROOT, report_root
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.domaingap_analysis.common.examples import ExampleImage, Place, domain_picture, write_examples

EXAMPLE_EVALSET: str = 'fov'                                  # the evaluation set whose queries are the fields of view
EXAMPLE_SEED: int = 20261209                                  # the seeded draw of the field of view among the queries
PLACE_PREFIX: str = 'example_field'
OUT: Path = report_root('sim_params') / 'examples'
PANELS: Path = OUT / 'panels'
FIGURE_STEM: str = 'examples'
PANEL_INCH: float = 2.2                                       # the width of one panel
FONT_PT: float = 8.0

#: the rows of the figure: row name -> the domains it shows, left to right
GROUPS: Dict[str, Callable[[], Tuple[str, ...]]] = {}


@register(GROUPS, 'the scan and each change alone')
def single_changes() -> Tuple[str, ...]:
    return ('wsi',) + tuple('sim-only-' + f for f in SIM_ONLY)


@register(GROUPS, 'the named simulators')
def named_simulators() -> Tuple[str, ...]:
    return tuple('sim-' + k for k in probe_labs(ProbeConfig().ood))


def chosen_qid() -> str:
    """The field of view: a seeded draw among the sorted query ids of EXAMPLE_EVALSET."""
    es: EvalSet = EvalSet.load(EVALSET_ROOT / EXAMPLE_EVALSET)
    qids: List[str] = sorted(es.queries['qid'].astype(str))
    return random.Random(f'{EXAMPLE_SEED}').choice(qids)


def panel_images(written: List[Path], domains: Tuple[str, ...]) -> Dict[str, Optional[np.ndarray]]:
    """Each domain's PNG that `write_examples` wrote (it is named `..._<domain>.png`); None for a domain the place has no image of."""
    found: Dict[str, Optional[np.ndarray]] = {}
    d: str
    for d in domains:
        hit: List[Path] = [p for p in written if p.name.endswith(f'_{d}.png')]
        found[d] = np.asarray(Image.open(hit[0]).convert('RGB')) if hit else None
    return found


def draw(images: Dict[str, Optional[np.ndarray]]) -> plt.Figure:
    """One row a GROUPS entry, one panel a domain, titled with the domain's display name; the row's name on the left of its first panel."""
    rows: Dict[str, Tuple[str, ...]] = {name: make() for name, make in GROUPS.items()}
    ncols: int = max(len(d) for d in rows.values())
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(rows), ncols, figsize=(PANEL_INCH * ncols, PANEL_INCH * 0.8 * len(rows)), squeeze=False)
    r: int
    name: str
    domains: Tuple[str, ...]
    for r, (name, domains) in enumerate(rows.items()):
        c: int
        for c in range(ncols):
            ax: plt.Axes = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(domains):
                ax.axis('off')
                continue
            d: str = domains[c]
            img: Optional[np.ndarray] = images[d]
            if img is None:
                ax.text(0.5, 0.5, 'no image', ha='center', va='center', fontsize=FONT_PT, color=INK_SOFT)
            else:
                ax.imshow(img)
            ax.set_title(make_domain(d).label(d), fontsize=FONT_PT, color=INK)
            if c == 0:
                ax.set_ylabel(name, fontsize=FONT_PT, color=INK)
    fig.tight_layout()
    return fig


def main() -> int:
    """Writes the panel PNGs and the figure, then removes the figures of an earlier run that this run did not write again."""
    OUT.mkdir(parents=True, exist_ok=True)
    PANELS.mkdir(parents=True, exist_ok=True)
    before_figure: Dict[Path, float] = figure_snapshot(OUT)
    before_panels: Dict[Path, float] = figure_snapshot(PANELS)
    domains: Tuple[str, ...] = tuple(d for make in GROUPS.values() for d in make())
    pictures: Tuple[ExampleImage, ...] = tuple(domain_picture(d) for d in domains)
    qid: str = chosen_qid()
    places: List[Place] = [(PLACE_PREFIX, qid, f', a seeded draw among the queries of {EXAMPLE_EVALSET}')]
    written: List[Path] = write_examples('sim_examples', EXAMPLE_EVALSET, places, pictures, PANELS)
    if not written:
        raise ValueError(f'sim_examples: no image written for qid {qid}')
    fig: plt.Figure = draw(panel_images(written, domains))
    path: Path = save_figure(fig, OUT / FIGURE_STEM)
    plt.close(fig)
    stale: List[Path] = remove_stale_figures(OUT, before_figure) + remove_stale_figures(PANELS, before_panels)
    print(f'sim_examples: wrote {path} and {len(written)} panel images; {len(stale)} stale figures removed', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
