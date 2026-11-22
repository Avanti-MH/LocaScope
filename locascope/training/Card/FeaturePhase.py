"""The phase feature providers: `phase:<kind>`, the kinds being registered in `PHASES` (`lp` the local phase map, `pc` the phase congruency map,
`T18` the T score of the `weighted` amplitude under the rings 1-8). The signals are `PhaseSignals` (the card's own, not the repo's localphase)."""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, ClassVar, Dict, List, Tuple

import numpy as np
import torch

from locascope.core.config.ConfigIdentity import versions_of
from locascope.training.Card.Contract import FeatureIdentity, FeatureProvider
from locascope.training.Card.Features import FEATURES, Memo
from locascope.training.Card.PhaseSignals import (KIT_CHUNK, MAP_SHIFT, amp_bins, correlate_amp, map_score, rep_maps, ring_masks, spectra,
                                                  zero_shift)
from locascope.training.Card.Read import grey_np
from locascope.training.Card.Registry import register

PHASES: Dict[str, Callable[[torch.device], FeatureProvider]] = {}             # 'phase:<kind>'


class PhaseKit:
    """What the phase providers share on one device: the bins and bands, and the spectra and maps of a candidate set and of a query (each made
    once, however many providers ask)."""

    def __init__(self, device: torch.device) -> None:
        union: torch.Tensor
        per: Dict[str, torch.Tensor]
        union, per = ring_masks(device)
        self.device: torch.device = device
        self.union: torch.Tensor = union
        self.per: Dict[str, torch.Tensor] = per
        self.ab: Dict[str, torch.Tensor] = amp_bins(union, device)
        self.cand_spec: Memo = Memo(self._spectra)
        self.cand_maps: Memo = Memo(self._maps)
        self.query_spec: Memo = Memo(self._query_spectra)
        self.query_maps: Memo = Memo(self._query_maps)

    def _spectra(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.cat([spectra(torch.as_tensor(np.stack([grey_np(t) for t in rgb[s:s + KIT_CHUNK]]), device=self.device), self.union)
                          for s in range(0, len(rgb), KIT_CHUNK)])

    def _maps(self, cand: np.ndarray) -> Dict[str, torch.Tensor]:
        spec: torch.Tensor = self.cand_spec(cand)
        parts: List[Dict[str, torch.Tensor]] = [rep_maps(spec[s:s + KIT_CHUNK], self.union) for s in range(0, len(spec), KIT_CHUNK)]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def _query_spectra(self, query: np.ndarray) -> torch.Tensor:
        return self._spectra(query[None])

    def _query_maps(self, query: np.ndarray) -> Dict[str, torch.Tensor]:
        return rep_maps(self.query_spec(query), self.union)


PHASE_KITS: Dict[str, PhaseKit] = {}


def phase_kit(device: torch.device) -> PhaseKit:
    if str(device) not in PHASE_KITS:
        PHASE_KITS[str(device)] = PhaseKit(device)
    return PHASE_KITS[str(device)]


class PhaseFeature:
    """The family `phase:<kind>`, the kinds being registered in PHASES. The scores depend on nothing but the code (the kind is in the spec)."""
    VERSION: ClassVar[int] = 1

    @staticmethod
    def kind(arg: str) -> Callable[[torch.device], FeatureProvider]:
        if arg not in PHASES:
            raise ValueError(f'phase:{arg}: the kinds are {", ".join(PHASES)}')
        return PHASES[arg]

    def identity(self, arg: str) -> FeatureIdentity:
        self.kind(arg)
        return FeatureIdentity('', versions_of(type(self)))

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


def map_rows(kit: PhaseKit, cand: np.ndarray, query: np.ndarray, key: str, label: str) -> Dict[str, np.ndarray]:
    """The two rows of a phase map (`key`: 'localphase' | 'congruency'): its score at shift 0 and with the shift searched within +-MAP_SHIFT cells
    (`map_score`), the candidates KIT_CHUNK at a step."""
    am: Dict[str, torch.Tensor] = kit.cand_maps(cand)
    qm: Dict[str, torch.Tensor] = kit.query_maps(query)
    zero: List[torch.Tensor] = []
    peak: List[torch.Tensor] = []
    s: int
    for s in range(0, len(am[key]), KIT_CHUNK):
        zero.append(map_score(am[key][s:s + KIT_CHUNK], qm[key], 0)[:, 0])
        peak.append(map_score(am[key][s:s + KIT_CHUNK], qm[key], MAP_SHIFT)[:, 0])
    return {f'{label}, shift 0': torch.cat(zero).float().cpu().numpy(), f'{label}, shift searched': torch.cat(peak).float().cpu().numpy()}


class PhaseMapPart:
    """One phase map's two rows (shift 0, shift searched), nothing else: `phase:lp` the local phase map, `phase:pc` the phase congruency map."""

    def __init__(self, kind: str, key: str, label: str, device: torch.device) -> None:
        self.name: str = f'phase:{kind}'
        self.measures: Tuple[str, ...] = (f'{label}, shift 0', f'{label}, shift searched')
        self.info: Dict[str, Any] = {}
        self.key: str = key
        self.label: str = label
        self.kit: PhaseKit = phase_kit(device)

    def score(self, cand: np.ndarray, query: np.ndarray) -> Dict[str, np.ndarray]:
        return map_rows(self.kit, cand, query, self.key, self.label)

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


register(PHASES, 'lp')(partial(PhaseMapPart, 'lp', 'localphase', 'local phase map'))
register(PHASES, 'pc')(partial(PhaseMapPart, 'pc', 'congruency', 'phase congruency map'))
register(PHASES, 'T18')(partial(PhaseTPart, 'T18', 'weighted', '1-8'))
