'''Scoring steps shared by the heads of `WinEmbed`. The head (`winembed`) ranks a whole pool of
windows and is trained and scored in `Embed.py`; what is here is what every head's training
and validation use alike.'''
from __future__ import annotations

from typing import Callable, List

import numpy as np
import torch
import torch.nn as nn

from locascope.training.WinEmbed.Metrics import first_hit_rank
from locascope.training.WinEmbed.Visits import FovResult

#: the FoVs of a step (all the processes together) the learning rates were set at (the first runs: 8 a process)
REF_FOVS_PER_STEP: int = 8


def scaled_lr(lr: float, rule: str, world: int, fovs_per_step: int) -> float:
    '''`lr` for a step that averages over `world` x `fovs_per_step` FoVs, in units of `REF_FOVS_PER_STEP`: `none` as given, `sqrt` (the rule for Adam), `linear`.'''
    units: float = world * fovs_per_step / REF_FOVS_PER_STEP
    return lr * {'none': 1.0, 'sqrt': units ** 0.5, 'linear': units}[rule]


def grads_finite(module: nn.Module, *also: torch.Tensor) -> bool:
    '''Whether the sum of every parameter's gradient, and every scalar of `also` (the loss), is finite: one check, one synchronisation (a gradient whose
    sum overflows is looked at one parameter at a time by the caller).'''
    sums: List[torch.Tensor] = [p.grad.sum().float() for p in module.parameters() if p.grad is not None] + [x.detach().float().reshape(()) for x in also]
    return not sums or bool(torch.isfinite(torch.stack(sums)).all())


def idle_step(model: nn.Module, opt: torch.optim.Optimizer, clip: float,
              sync: Callable[[nn.Module], None]) -> None:
    """The step a process takes when it has no data and the others do: it adds nothing to the averaged
    gradient and takes the same optimiser step, so the models stay one model."""
    model.train()
    opt.zero_grad(set_to_none=True)
    sync(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()


def first_phase_rank(res: FovResult) -> float:
    """The same figure for the order the retriever gave (the baseline)."""
    return first_hit_rank(-np.arange(len(res.cs), dtype=np.float64), res.labels.hit)
