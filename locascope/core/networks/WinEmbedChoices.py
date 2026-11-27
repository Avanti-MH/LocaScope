'''The registry of the second phase's networks: name -> (module, its
hyper-parameter dataclass). `cli/train.py` builds from it and
`common/Checkpoints.build_rerank_from_checkpoint` rebuilds from it, so the
generic checkpoint layer never imports a training package (the reason
`PrototypeChoices` lives here too).

    model = build_rerank('winembed', {'in_dim': 3072, 'dim': 512})
'''
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable, Dict

import torch.nn as nn

from locascope.core.networks.WinEmbedNet import EmbedCfg, ProjCfg, WinEmbedder, WinProjector
from locascope.core.networks.WinViTNet import WinViT, WinViTCfg


def _tuple_shapes(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """A JSON round trip turns the shapes into lists of lists."""
    out: Dict[str, Any] = dict(cfg)
    if 'shapes' in out:
        out['shapes'] = tuple(tuple(int(v) for v in s) for s in out['shapes'])
    return out


def _proj_cfg(cfg: Dict[str, Any]) -> ProjCfg:
    """`ProjCfg` of a saved hyper-parameter dict: the shapes and the levels are tuples again."""
    out: Dict[str, Any] = _tuple_shapes(cfg)
    out['levels'] = tuple(int(v) for v in out.get('levels', ()))
    return ProjCfg(**out)


RERANK_CHOICES: Dict[str, Callable[[Dict[str, Any]], nn.Module]] = {
    'winembed': lambda cfg: WinEmbedder(EmbedCfg(**_tuple_shapes(cfg))),
    'winproj': lambda cfg: WinProjector(_proj_cfg(cfg)),
    'winvit': lambda cfg: WinViT(WinViTCfg(**cfg)),
}


def build_rerank(arch: str, cfg: Dict[str, Any]) -> nn.Module:
    """The network `arch` with hyper-parameters `cfg` (a dict, as a checkpoint
    holds it)."""
    try:
        return RERANK_CHOICES[arch](dict(cfg))
    except KeyError:
        raise KeyError(f'no network {arch!r}; the networks are {sorted(RERANK_CHOICES)}') from None


def hparams_of(model: nn.Module) -> Dict[str, Any]:
    """The hyper-parameters of a network `build_rerank` made, as a dict."""
    cfg = getattr(model, 'cfg', None)
    if cfg is None:
        raise TypeError(f'{type(model).__name__} has no cfg to record')
    return asdict(cfg)


__all__ = ['RERANK_CHOICES', 'build_rerank', 'hparams_of']
