"""The example panels of the simulated photos: ONE WSI field of view (a query of the whole-photo set `fov`: the photo the phase-tile demo shows), shown as the scan, through each single change alone
(the `sim-only-*` domains of `core.evalsets.domains`) and through each of the five named simulators (`sim-<k>`). Every image is made by the existing domain code (`domain_picture`,
`write_examples`: one PNG per image, nothing drawn on it). `panels.tsv` lists the panels in order with their group and display name (`SIM_NAMES`), so the reader lays them out and
labels them. All images are on the photo's grid, photometric only, so the panels differ in the change alone.

    python -m ExpAndVisualization.sim_params.examples
        -> results/sim_params/examples/<one PNG per image> and results/sim_params/examples/panels.tsv (file, group, domain, label; one row per domain, GROUPS order)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from locascope.core.FigureFile import figure_snapshot, remove_stale_figures
from locascope.training.CoAE.Config import ProbeConfig
from locascope.training.CoAE.Sims import probe_labs

from ExpAndVisualization.core.evalsets.domains import SIM_ONLY, make_domain
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import EVALSET_ROOT, report_root
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.domaingap_analysis.common.examples import ExampleImage, Place, domain_picture, write_examples
from ExpAndVisualization.phasetiles.demo import SELECTED

EXAMPLE_EVALSET: str = 'fov'                                  # the evaluation set whose queries are the fields of view
PLACE_PREFIX: str = 'example_field'
OUT: Path = report_root('sim_params') / 'examples'
PANEL_COLUMNS: Tuple[str, ...] = ('file', 'group', 'domain', 'label')

#: the groups of panels: group name -> the domains it holds, in order
GROUPS: Dict[str, Callable[[], Tuple[str, ...]]] = {}


@register(GROUPS, 'the scan and each change alone')
def single_changes() -> Tuple[str, ...]:
    return ('wsi',) + tuple('sim-only-' + f for f in SIM_ONLY)


@register(GROUPS, 'the named simulators')
def named_simulators() -> Tuple[str, ...]:
    return tuple('sim-' + k for k in probe_labs(ProbeConfig().ood))


def chosen_qid() -> str:
    """The field of view: the phase-tile demo's main photo (`demo.SELECTED`), which must be a reported query of EXAMPLE_EVALSET."""
    es: EvalSet = EvalSet.load(EVALSET_ROOT / EXAMPLE_EVALSET).reported()
    slide: str
    index: int
    slide, index = SELECTED['main']
    qid: str = f'{slide}|{index}'
    if qid not in es.qids:
        raise ValueError(f'sim_examples: {qid} is not a query of {EXAMPLE_EVALSET}')
    return qid


def panel_file(written: List[Path], domain: str) -> str:
    """The name of the PNG that `write_examples` wrote for the domain (it is named `..._<domain>.png`); empty for a domain the place has no image of."""
    hit: List[Path] = [p for p in written if p.name.endswith(f'_{domain}.png')]
    return hit[0].name if hit else ''


def write_panel_table(written: List[Path]) -> Path:
    """`panels.tsv` beside the PNGs: one row per domain in GROUPS order (file, group, domain, label), so the reader can order and label the panels."""
    rows: List[str] = ['\t'.join(PANEL_COLUMNS)]
    group: str
    make: Callable[[], Tuple[str, ...]]
    for group, make in GROUPS.items():
        d: str
        for d in make():
            rows.append('\t'.join((panel_file(written, d), group, d, make_domain(d).label(d))))
    path: Path = OUT / 'panels.tsv'
    path.write_text('\n'.join(rows) + '\n')
    return path


def main() -> int:
    """Writes the panel PNGs and panels.tsv, then removes the figures of an earlier run that this run did not write again."""
    OUT.mkdir(parents=True, exist_ok=True)
    before: Dict[Path, float] = figure_snapshot(OUT)
    domains: Tuple[str, ...] = tuple(d for make in GROUPS.values() for d in make())
    pictures: Tuple[ExampleImage, ...] = tuple(domain_picture(d) for d in domains)
    qid: str = chosen_qid()
    places: List[Place] = [(PLACE_PREFIX, qid, f', the phase-tile demo photo, a query of {EXAMPLE_EVALSET}')]
    written: List[Path] = write_examples('sim_examples', EXAMPLE_EVALSET, places, pictures, OUT)
    if not written:
        raise ValueError(f'sim_examples: no image written for qid {qid}')
    table: Path = write_panel_table(written)
    stale: List[Path] = remove_stale_figures(OUT, before)
    print(f'sim_examples: wrote {len(written)} panel images and {table}; {len(stale)} stale figures removed', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
