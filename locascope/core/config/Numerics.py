"""The numerics of a network's forward: the dtype its weights are held in and the autocast its forward runs under. ONE table (`NUMERICS`) for every owner of a frozen
network: a tile encoder (`ModelConfig.dtype`, `TileEncoder._set_model` / `_run`) and the CoAE network's FM (`FmConfig.weights_dtype`, `training/CoAE/Model.FmTokens`),
so the two cannot drift.

    fp16   float32 weights, the forward under its own float16 autocast            (the tile encoders' default)
    fp32   float32 weights, no autocast of its own: the caller's, if any, applies
    bf16   bfloat16 weights and activations, autocast switched OFF in the forward (whatever the caller's)
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import ContextManager, Dict, Optional

import torch


@dataclass(frozen=True)
class Numerics:
    name: str
    weights: torch.dtype                  # the dtype the parameters are held in (and the input is cast to)
    autocast: Optional[torch.dtype]       # the autocast the forward opens itself; None: it opens none
    alone: bool                           # True: the forward switches the caller's autocast off (the weights' dtype is the whole computation)

    @property
    def computes(self) -> torch.dtype:
        """The dtype the forward computes in (what `ModelConfig.torch_dtype` has always answered)."""
        return self.autocast if self.autocast is not None else self.weights

    def cast(self, model: torch.nn.Module) -> torch.nn.Module:
        """`model` with its weights in `weights` (in place; float32 weights are left untouched)."""
        return model if self.weights is torch.float32 else model.to(self.weights)

    def context(self, device_type: str) -> ContextManager[None]:
        """The context a forward runs in."""
        if self.autocast is not None:
            return torch.autocast(device_type=device_type, dtype=self.autocast)
        if self.alone:
            return torch.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()

    def prepares(self, device_type: str) -> ContextManager[None]:
        """The context the input is prepared in (the transform, the cast): autocast OFF for a numerics that is `alone` (its forward never sees the caller's), else none of its own
        (`TileEncoder._run` prepares before it opens the forward's autocast; `FmTokens._run` prepares inside its own context: the two agree only this way)."""
        return torch.autocast(device_type=device_type, enabled=False) if self.alone else contextlib.nullcontext()

    def inputs(self, x: torch.Tensor) -> torch.Tensor:
        """`x` in the weights' dtype (the same tensor when it already is)."""
        return x.to(self.weights)


NUMERICS: Dict[str, Numerics] = {n.name: n for n in (
    Numerics('fp16', torch.float32, torch.float16, False),
    Numerics('fp32', torch.float32, None, False),
    Numerics('bf16', torch.bfloat16, None, True))}


def numerics(name: str) -> Numerics:
    """The entry of `NUMERICS`; ValueError for a name the table does not have."""
    try:
        return NUMERICS[name]
    except KeyError:
        raise ValueError(f'dtype must be one of {", ".join(repr(k) for k in NUMERICS)}, got {name!r}') from None
