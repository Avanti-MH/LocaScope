"""The phase feature providers: `phase:<kind>`, the kinds being registered in `PHASES` (`lp` the local phase map, `pc` the phase congruency map,
`T18` the T score of the `weighted` amplitude under the rings 1-8; the three are `phase_signals`, not the repo's localphase). The `cofig-*` kinds
are maps made by the repo's engine (`cofig_signals`: the CoAE Co-figure) and pooled and scored as `lp` and `pc` are. Which engine makes a map kind is its builder
in `MAP_BUILDERS` (`rings` | `cofig`)."""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, ClassVar, Dict, List, Tuple

import numpy as np
import torch

from locascope.core.config.ConfigIdentity import versions_of

from ExpAndVisualization.core.contract import FeatureIdentity, FeatureProvider, ScoreKind
from ExpAndVisualization.core.features.cofig_signals import COFIG_KINDS, cofig_maps
from ExpAndVisualization.core.features.phase_signals import (KIT_CHUNK, MAP_SHIFT, amp_bins, correlate_amp, map_score, rep_maps, ring_masks, spectra,
                                                        zero_shift)
from ExpAndVisualization.core.features.registry import FEATURES, Memo
from ExpAndVisualization.core.slides.reading import grey_np
from ExpAndVisualization.core.registry import register

PHASES: Dict[str, Callable[[torch.device], FeatureProvider]] = {}             # 'phase:<kind>'


def ring_maps(kit: 'PhaseKit', grey: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The maps of grey tiles [n, 256, 256]: `phase_signals.rep_maps` of their spectra ({'localphase', 'congruency'})."""
    return rep_maps(spectra(grey, kit.union), kit.union)


def cofig_builder(kit: 'PhaseKit', grey: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The Co-figure's maps of grey tiles [n, 256, 256] (`cofig_signals.cofig_maps`: one key a kind of `COFIG_KINDS`)."""
    return cofig_maps(grey)


#: the map builders (strategy): name -> the maps of a chunk of grey tiles, {map key: [n, C, 32, 32]}; a provider of a map names its builder
MAP_BUILDERS: Dict[str, Callable[['PhaseKit', torch.Tensor], Dict[str, torch.Tensor]]] = {'rings': ring_maps, 'cofig': cofig_builder}


class PhaseKit:
    """What the phase providers share on one device: the bins and bands, and the spectra of a candidate set and of a query, and the maps of each builder
    (`MAP_BUILDERS`) (each made once, however many providers ask)."""

    def __init__(self, device: torch.device) -> None:
        union: torch.Tensor
        per: Dict[str, torch.Tensor]
        union, per = ring_masks(device)
        self.device: torch.device = device
        self.union: torch.Tensor = union
        self.per: Dict[str, torch.Tensor] = per
        self.ab: Dict[str, torch.Tensor] = amp_bins(union, device)
        self.cand_spec: Memo = Memo(self._spectra)
        self.cand_maps: Dict[str, Memo] = {b: Memo(partial(self._maps, b)) for b in MAP_BUILDERS}
        self.query_spec: Memo = Memo(self._query_spectra)
        self.query_maps: Dict[str, Memo] = {b: Memo(partial(self._query_maps, b)) for b in MAP_BUILDERS}

    def _grey(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.stack([grey_np(t) for t in rgb]), device=self.device)

    def _spectra(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.cat([spectra(self._grey(rgb[s:s + KIT_CHUNK]), self.union) for s in range(0, len(rgb), KIT_CHUNK)])

    def _maps(self, builder: str, cand: np.ndarray) -> Dict[str, torch.Tensor]:
        parts: List[Dict[str, torch.Tensor]] = [MAP_BUILDERS[builder](self, self._grey(cand[s:s + KIT_CHUNK])) for s in range(0, len(cand), KIT_CHUNK)]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def _query_spectra(self, query: np.ndarray) -> torch.Tensor:
        return self._spectra(query[None])

    def _query_maps(self, builder: str, query: np.ndarray) -> Dict[str, torch.Tensor]:
        return MAP_BUILDERS[builder](self, self._grey(query[None]))


PHASE_KITS: Dict[str, PhaseKit] = {}


def phase_kit(device: torch.device) -> PhaseKit:
    if str(device) not in PHASE_KITS:
        PHASE_KITS[str(device)] = PhaseKit(device)
    return PHASE_KITS[str(device)]


class PhaseFeature:
    """The family `phase:<kind>`, the kinds being registered in PHASES. The scores depend on nothing but the code and the kind's measure label (`PHASE_LABELS`: a score file stores the
    measure names, so the label is the identity's content)."""
    VERSION: ClassVar[int] = 1

    @staticmethod
    def kind(arg: str) -> Callable[[torch.device], FeatureProvider]:
        if arg not in PHASES:
            raise ValueError(f'phase:{arg}: the kinds are {", ".join(PHASES)}')
        return PHASES[arg]

    def identity(self, arg: str) -> FeatureIdentity:
        self.kind(arg)
        return FeatureIdentity(PHASE_LABELS[arg], versions_of(type(self)))

    def score_kind(self, arg: str) -> ScoreKind:
        return ScoreKind(1.0, 'cosine', True)

    def __call__(self, arg: str, device: torch.device) -> FeatureProvider:
        return self.kind(arg)(device)


register(FEATURES, 'phase')(PhaseFeature())


def score_many_by_one(p: Any, cand: np.ndarray, queries: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
    """`score_many` of a provider that scores one query at a time: its `score` for each query, stacked to float32 [q, n] on the device."""
    each: List[Dict[str, np.ndarray]] = [p.score(cand, q) for q in queries]
    return {m: torch.as_tensor(np.stack([e[m] for e in each]), dtype=torch.float32, device=device) for m in p.measures}


def t_rows(kit: PhaseKit, cand: np.ndarray, query: np.ndarray, amp: str, band: str) -> Dict[str, np.ndarray]:
    """The two T rows of one amplitude and band: at shift 0 (`zero_shift`) and with the shift searched within +-HALF (`correlate_amp`), the
    candidates KIT_CHUNK at a step."""
    cf: torch.Tensor = kit.cand_spec(cand)
    qf: torch.Tensor = kit.query_spec(query)
    keep: torch.Tensor = kit.per[band]
    zero: List[torch.Tensor] = []
    peak: List[torch.Tensor] = []
    s: int
    for s in range(0, len(cf), KIT_CHUNK):
        zero.append(zero_shift(cf[s:s + KIT_CHUNK], qf, keep, amp, kit.ab))
        peak.append(correlate_amp(cf[s:s + KIT_CHUNK], qf, kit.union, keep, amp, kit.ab)[0][:, 0])
    return {f'T {amp} {band}, shift 0': torch.cat(zero).float().cpu().numpy(), f'T {amp} {band}, shift searched': torch.cat(peak).float().cpu().numpy()}


def map_rows(kit: PhaseKit, cand: np.ndarray, query: np.ndarray, key: str, label: str, builder: str) -> Dict[str, np.ndarray]:
    """The two rows of a phase map (`key`: a key of the maps of `builder`): its score at shift 0 and with the shift searched within +-MAP_SHIFT cells
    (`map_score`), the candidates KIT_CHUNK at a step."""
    am: Dict[str, torch.Tensor] = kit.cand_maps[builder](cand)
    qm: Dict[str, torch.Tensor] = kit.query_maps[builder](query)
    zero: List[torch.Tensor] = []
    peak: List[torch.Tensor] = []
    s: int
    for s in range(0, len(am[key]), KIT_CHUNK):
        zero.append(map_score(am[key][s:s + KIT_CHUNK], qm[key], 0)[:, 0])
        peak.append(map_score(am[key][s:s + KIT_CHUNK], qm[key], MAP_SHIFT)[:, 0])
    return {f'{label}, shift 0': torch.cat(zero).float().cpu().numpy(), f'{label}, shift searched': torch.cat(peak).float().cpu().numpy()}


class PhaseMapPart:
    """One phase map's two rows (shift 0, shift searched), nothing else: `phase:lp` the local phase map, `phase:pc` the phase congruency map (builder `rings`),
    `phase:cofig-*` the Co-figure's maps (builder `cofig`)."""

    def __init__(self, kind: str, key: str, label: str, device: torch.device, builder: str = 'rings') -> None:
        self.name: str = f'phase:{kind}'
        self.measures: Tuple[str, ...] = (f'{label}, shift 0', f'{label}, shift searched')
        self.info: Dict[str, Any] = {}
        self.key: str = key
        self.label: str = label
        self.builder: str = builder
        self.kit: PhaseKit = phase_kit(device)

    def score(self, cand: np.ndarray, query: np.ndarray) -> Dict[str, np.ndarray]:
        return map_rows(self.kit, cand, query, self.key, self.label, self.builder)

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        return score_many_by_one(self, cand, queries, self.kit.device)


class PhaseTPart:
    """The T scores of one amplitude and band, nothing else: `phase:T18` = `weighted` under the rings 1-8."""

    def __init__(self, kind: str, amp: str, band: str, device: torch.device) -> None:
        self.name: str = f'phase:{kind}'
        self.measures: Tuple[str, ...] = (f'T {amp} {band}, shift 0', f'T {amp} {band}, shift searched')
        self.info: Dict[str, Any] = {}
        self.amp: str = amp
        self.band: str = band
        self.kit: PhaseKit = phase_kit(device)

    def score(self, cand: np.ndarray, query: np.ndarray) -> Dict[str, np.ndarray]:
        return t_rows(self.kit, cand, query, self.amp, self.band)

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        return score_many_by_one(self, cand, queries, self.kit.device)


#: the Co-figure kinds' labels; the kinds are `CofigSignals.COFIG_KINDS`; the band-pass image's label is made from its `t_band`
#: (the kind keys `cofig-tw1-8` / `cofig-tw5-48` stay: they are in score-file paths and cache ids)
COFIG_LABELS: Dict[str, str] = {'cofig-lp': 'local phase map (Co-figure)', 'cofig-pc': 'phase congruency map (Co-figure)',
                                **{k: f'bp{c.t_band[0]}-{c.t_band[1]}-wimg map (Co-figure)' for k, c in COFIG_KINDS.items() if 't_weighted' in c.signals}}
#: the ONE owner of a kind's measure stem: the measures of `phase:<kind>` read `<label>, shift 0` / `<label>, shift searched` (the T kind's rows `<label>, shift ...` too); the providers below are
#: built from it, `PhaseFeature.identity` records it (a score file stores the measure names, so a renamed label must rescore), and the tables read it through `phase_measure`
PHASE_LABELS: Dict[str, str] = {'lp': 'local phase map', 'pc': 'phase congruency map', 'T18': 'T weighted 1-8', **COFIG_LABELS}


def phase_measure(kind: str, shift: str) -> str:
    """The measure of `phase:<kind>` at `shift` ('shift 0' | 'shift searched'): what its provider names its row."""
    return f'{PHASE_LABELS[kind]}, {shift}'


register(PHASES, 'lp')(partial(PhaseMapPart, 'lp', 'localphase', PHASE_LABELS['lp']))
register(PHASES, 'pc')(partial(PhaseMapPart, 'pc', 'congruency', PHASE_LABELS['pc']))
register(PHASES, 'T18')(partial(PhaseTPart, 'T18', 'weighted', '1-8'))
_kind: str
for _kind in COFIG_KINDS:
    register(PHASES, _kind)(partial(PhaseMapPart, _kind, _kind, PHASE_LABELS[_kind], builder='cofig'))
