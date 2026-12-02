"""The arms of the domain-gap analyses: the feature specs they compare (CoAE xP2, the four window scorers), their legend names, the simulators' own FoVs, the report directory, and
`run`, which gives `core.experiment.run` the directory and the names of this user of core."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from ExpAndVisualization.core import experiment
from ExpAndVisualization.core.evalsets.queries import native_source      # noqa: F401  (RAW_SIMS, once the raw sims are scored)
from ExpAndVisualization.core.experiment import Experiment
from ExpAndVisualization.core.paths import report_root

OUT: Path = report_root('domaingap_analysis')
COAE_XP2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-wrecon0:cls'      # CoAE xP2 (no local loss, descriptor loss, two simulated sources), cls usage
#: the four window scorers of the whole-photo set (`windows.py`; the arm text of `tables/A_problem_demo.tsv` without `arm:` and `@300`)
SW_UNI2: str = 'slidewin:uni2:SlidingWindow::cls_avg-edge1024+mean'
WV_UNI2: str = 'winembed:uni2:WinEmbed::cls_avg-edge1024+vit1024-RankInfoNCE+SubJitter'
SW_XP2: str = 'slidewin:Uni2CoAE+xP2:SlidingWindow::cls-edge1024+mean'
WV_XP2: str = 'winembed:Uni2CoAE+xP2:WinEmbed::cls-edge1024+vit1024-RankInfoNCE+SubJitter'

#: feature spec -> its short name in a legend (a spec that is not here is shown as what follows its first colon)
LABELS: Dict[str, str] = {
    'fm:uni2-cls_avg': 'uni2 cls_avg', 'fm:uni2-cls': 'uni2 cls', 'fm:gigapath-cls_avg': 'gigapath cls_avg', 'fm:gigapath-cls': 'gigapath cls',
    COAE_XP2: 'CoAE xP2', SW_UNI2: 'uni2 + slidewin', WV_UNI2: 'uni2 + WinViT', SW_XP2: 'xP2 + slidewin', WV_XP2: 'xP2 + WinViT'}

#: the simulators' own FoVs (`<sim>:raw`, one draw a query): the simulators B uses, seen in WinViT's training (bench, bench-real) and not seen. Scored on tile256 by M1Real (B's tile figures read
#: them), on fov by B.
RAW_SIMS: Tuple[str, ...] = ()      # held (budget, 2026-12-02): set back to tuple(native_source(d) for d in ('sim-bench', 'sim-bench-real', 'sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')) when the raw sims are scored (WAITING.md)


def run(exp: Experiment, mode: str, run_kind: str) -> int:
    return experiment.run(exp, mode, run_kind, OUT, LABELS)      # LABELS is read at the call: F's LABELS.setdefault takes effect
