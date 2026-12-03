"""The phase maps made by the repo's own engine, the CoAE Co-figure (`CoFigure.signal_pixels`, which calls `monogenic_signals`: what phasetiles and the
Co-figure targets use), pooled and normalised exactly as `PhaseSignals.rep_maps` ends: average pool CELL px -> 32 x 32 cells, each channel minus its mean over the cells,
the whole map divided by its norm (a dot product is a correlation), fp16. No signal formula is written here: a kind is a `CoFigureConfig`."""
from __future__ import annotations

from typing import Dict

import torch

from locascope.training.CoAE.CoFigure import signal_pixels
from locascope.training.CoAE.Config import CoFigureConfig

from ExpAndVisualization.core.features.phase_signals import pool_cells

#: the map kinds of `phase:<kind>` made by the Co-figure engine: kind -> its configuration (the other fields are the Co-figure's, phasetiles' settings)
COFIG_KINDS: Dict[str, CoFigureConfig] = {
    'cofig-lp': CoFigureConfig(signals=('localphase',)),                                   # 6 channels (2 frequencies x [even, odd x, odd y])
    'cofig-pc': CoFigureConfig(signals=('congruency',)),                                   # 3 channels
    'cofig-tw1-8': CoFigureConfig(signals=('t_weighted',), t_band=(1, 8)),                 # 1 channel
    'cofig-tw5-48': CoFigureConfig(signals=('t_weighted',), t_band=(5, 48)),               # 1 channel
}

#: CoAE xP2's place target's signals (its config.json `cofig`: the defaults; no `.sig` part in its name): what the P group matches on
P_TARGET: CoFigureConfig = CoFigureConfig()


def cofig_pooled(grey: torch.Tensor, cfg: CoFigureConfig) -> torch.Tensor:
    """The signals of `cfg` of grey tiles [n, 256, 256] (float, 0-255) averaged over CELL x CELL px: [n, C, 32, 32] (float32, before the normalisation)."""
    return pool_cells(signal_pixels(grey, cfg))


def cofig_maps(grey: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The maps of every kind of `COFIG_KINDS` of grey tiles [n, 256, 256] (float, 0-255): {kind: [n, C, 32, 32] fp16}, each zero-mean per channel and unit-norm."""
    out: Dict[str, torch.Tensor] = {}
    kind: str
    cfg: CoFigureConfig
    for kind, cfg in COFIG_KINDS.items():
        m: torch.Tensor = cofig_pooled(grey, cfg)
        m = m - m.mean(dim=(2, 3), keepdim=True)
        out[kind] = (m / m.flatten(1).norm(dim=1)[:, None, None, None].clamp(min=1e-6)).half()
    return out
