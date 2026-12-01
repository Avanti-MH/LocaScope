'''The losses of WinViT, in a registry: the trainer takes a weighted sum of the ones `--losses` names and depends on nothing else of them.

    LOSSES[name](batch, outputs, cfg) -> scalar                the mean over the FoVs of a step
    MONITORS[name](batch, outputs, cfg) -> {key: float}        what to watch while a loss trains (no gradient)

`batch` holds what is known about each FoV (its labels), `outputs` what the network made of it (the scores); both are lists, one entry a FoV
(`train.forward_pools`).

    rank      the pool softmax over the FoV's candidate windows (`WinEmbed.Losses.pool_softmax_loss`: answers, soft near windows, the rest negative), on
              the first d dimensions of the vector for d in `cfg.prefixes` (Matryoshka), the mean
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

from locascope.training.WinEmbed.Losses import pool_softmax_loss


@dataclass(frozen=True)
class LossCfg:
    '''`temperature` of the score softmax, `prefixes` the widths of the vector the rank loss is taken on (the last is the vector's own).'''
    temperature: float = 0.05
    prefixes: Tuple[int, ...] = (512, 1024)


@dataclass
class FovBatch:
    '''What is known about one FoV: the candidates' labels `[N]` (answer, near, the near windows' soft target).'''
    pos: torch.Tensor
    near: torch.Tensor
    target: torch.Tensor


@dataclass
class FovOutputs:
    '''What the network made of one FoV: the candidates' scores `[N]` by prefix width.'''
    scores: Dict[int, torch.Tensor]


Batch = List[FovBatch]
Outputs = List[FovOutputs]
LossFn = Callable[[Batch, Outputs, LossCfg], torch.Tensor]
MonitorFn = Callable[[Batch, Outputs, LossCfg], Dict[str, float]]


def _mean(terms: List[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    '''The mean of `terms`; a zero that keeps the graph's device when there is none.'''
    return torch.stack(terms).mean() if terms else like.sum() * 0.0


def rank_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        every: torch.Tensor = torch.ones_like(b.pos)
        per: List[torch.Tensor] = [pool_softmax_loss(o.scores[d], b.pos, every, cfg.temperature, b.near, b.target) for d in cfg.prefixes]
        terms.append(torch.stack(per).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


LOSSES: Dict[str, LossFn] = {'rank': rank_loss}

#: the weights of the losses when `--loss-weights` does not say
DEFAULT_WEIGHTS: Dict[str, float] = {'rank': 1.0}


def weighted(names: Tuple[str, ...], weights: Dict[str, float], batch: Batch, outputs: Outputs,
             cfg: LossCfg) -> Tuple[torch.Tensor, Dict[str, float]]:
    '''`(sum of weight * loss over names, {name: its value})`.'''
    total: Optional[torch.Tensor] = None
    parts: Dict[str, float] = {}
    for name in names:
        value: torch.Tensor = LOSSES[name](batch, outputs, cfg)
        parts[name] = float(value.detach())
        total = weights[name] * value if total is None else total + weights[name] * value
    assert total is not None
    return total, parts


#: loss name -> what to watch while it trains (the losses with no entry have nothing beyond their own value; `rank` has none)
MONITORS: Dict[str, MonitorFn] = {}


def monitored(names: Tuple[str, ...], batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''The monitors of the losses in `names`, each once, merged.'''
    out: Dict[str, float] = {}
    for name in names:
        if name in MONITORS:
            out.update(MONITORS[name](batch, outputs, cfg))
    return out
