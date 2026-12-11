"""The arms of the domain-gap analyses: the feature specs they compare (uni2, the CoAE variants, the four window scorers), their legend names, the simulators' own FoVs,
`run` (one experiment through `core.experiment.run`, into its folder of `layout.FOLDERS`) and `run_named` (the command line of a file with several named experiments)."""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Tuple

from ExpAndVisualization.core import experiment
from ExpAndVisualization.core.availability import worst_rc
from ExpAndVisualization.core.evalsets.queries import native_source      # noqa: F401  (RAW_SIMS, once the raw sims are scored)
from ExpAndVisualization.core.experiment import Experiment
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir
from ExpAndVisualization.domaingap_analysis.common.signals import P_GROUP

COAE_XP2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-wrecon0:cls'      # CoAE xP2 (no local loss, descriptor loss, two simulated sources), cls usage
COAE_XV: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-vnceonly:cls'          # CoAE xV2.weightV1 (view contrast only), cls usage
COAE_RP2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2:cls'                   # CoAE RP2 (reconstruction + descriptor loss)
COAE_RV2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-wpool0-vnce:cls'       # CoAE RV2 (reconstruction + view contrast, no descriptor loss)
COAE_RPV2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-vnce:cls'             # CoAE RPV2 (reconstruction + descriptor loss + view contrast)
COAE_XPV2: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-wrecon0-vnce-wvnce1:cls'   # CoAE xPV2.weightV1 (descriptor loss + view contrast at weight 1, no local loss)
COAE_SIGGREY: str = 'coae:large-mix-vref-sims-bench+bench-real-uni2-wrecon0-siggrey:cls'     # CoAE xP2 whose only signal is grey (the control target)
#: the four window scorers of the whole-photo set (`windows.py`; the screening's arm text without `arm:` and `@300`)
SW_UNI2: str = 'slidewin@bf16:uni2:SlidingWindow::cls_avg-expedge+mean'
WV_UNI2: str = 'winembed@bf16:uni2:WinEmbed::cls_avg-expedge+vit1024-RankInfoNCE+SubJitter'
SW_XP2: str = 'slidewin:Uni2CoAE+xP2:SlidingWindow::cls-expedge+mean'
WV_XP2: str = 'winembed:Uni2CoAE+xP2:WinEmbed::cls-expedge+vit1024-RankInfoNCE+SubJitter'

WINVIT_NAME: str = 'WinViT1024'      # the legend name of the trained window search (its ViT size appended): every WinViT scorer's label is built from it
#: a backbone's name in an arm label
BACKBONE_NAMES: Dict[str, str] = {'uni2': 'Uni2'}


def arm_label(backbone: str, method: str) -> str:
    """The legend name of an arm: `<backbone>-<method>` (e.g. Uni2-slidewin, xP2-WinViT1024)."""
    return f'{BACKBONE_NAMES.get(backbone, backbone)}-{method}'



#: feature spec -> its short name in a legend (a spec that is not here is shown as what follows its first colon)
LABELS: Dict[str, str] = {
    'fm:uni2-cls_avg': 'uni2 cls_avg', 'fm:uni2-cls': 'uni2 cls', 'fm:gigapath-cls_avg': 'gigapath cls_avg', 'fm:gigapath-cls': 'gigapath cls',
    COAE_XP2: 'CoAE xP2', COAE_XV: 'CoAE xV', COAE_RP2: 'CoAE RP2', COAE_RV2: 'CoAE RV2', COAE_RPV2: 'CoAE RPV2', COAE_XPV2: 'CoAE xPV2', COAE_SIGGREY: 'CoAE siggrey', SW_UNI2: arm_label('uni2', 'slidewin'), WV_UNI2: arm_label('uni2', WINVIT_NAME), SW_XP2: arm_label('xP2', 'slidewin'), WV_XP2: arm_label('xP2', WINVIT_NAME),
    'phase:cofig-pc': 'phase congruency', 'phase:cofig-tw1-8': 'bp1-8-wimg', P_GROUP: 'P group (lp, pc, bp1-8-wimg)'}

#: the simulators' own FoVs (`<sim>:raw`, one draw a query): the simulators A_phenomenon uses, seen in WinViT's training (bench, bench-real) and not seen. Scored on tile256 by M1Real,
#: on fov by A_phenomenon.
RAW_SIMS: Tuple[str, ...] = ()      # empty while the raw sims are not scored (budget, WAITING.md); scored: tuple(native_source(d) for d in ('sim-bench', 'sim-bench-real', 'sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft'))


def run(exp: Experiment, mode: str, run_kind: str) -> int:
    return experiment.run(exp, mode, run_kind, report_dir(exp.name), LABELS)      # LABELS is read at the call: coae_factors' LABELS.setdefault takes effect


def part_of(exp: Experiment, part: str) -> Experiment:
    """`k/n` (1-based): every n-th feature from the k-th, so a job scores 6-8 of an experiment's features; '' = all."""
    if not part:
        return exp
    k, _, n = part.partition('/')
    return dataclasses.replace(exp, features=exp.features[int(k) - 1::int(n)])


def run_named(named: Dict[str, Experiment], everyday: Tuple[str, ...], aliases: Dict[str, str], argv: List[str], runner: Callable[[Experiment, str, str], int] = run) -> int:
    """The command line of a file with several experiments: `<score|report> [names|all] [resume|fresh] [k/n]`. `all` (or no name) = `everyday`; a name is an
    experiment name of `named` or a key of `aliases`; `k/n` (score only) takes every n-th feature from the k-th (`part_of`). Score mode fills all the names at once.
    `runner` runs one experiment in a mode (default `run`: the report goes to its folder of `layout.FOLDERS`)."""
    mode: str = argv[1]
    names: List[str] = list(everyday) if len(argv) < 3 or argv[2] == 'all' else [aliases.get(n, n) for n in argv[2].split(',')]
    run_kind: str = argv[3] if len(argv) > 3 else 'resume'
    part: str = argv[4] if len(argv) > 4 else ''
    if mode == 'score':
        exps: List[Experiment] = [part_of(named[n], part) for n in names]
        e: Experiment
        for e in exps:
            print(f'{e.name}: {len(e.features)} features, {len(e.sources)} sources, mode {mode} {part}', flush=True)
        return experiment.run_score(exps, run_kind)
    rc: int = 0
    n: str
    for n in names:
        exp: Experiment = named[n]
        print(f'{n}: {len(exp.features)} features, {len(exp.sources)} sources, mode {mode} {part}', flush=True)
        rc = worst_rc(rc, runner(exp, mode, run_kind))
    return rc
