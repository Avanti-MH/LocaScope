'''The student: HEST's DeepLabV3 with only some of its parts learning, and its checkpoint in the shape `ModelConfig.weights` loads.

    seg = load_hest(cfg, device)                       # the deployed segmenter of the base recipe (published weights); `seg.model` is the network
    model = freeze_for_training(seg.model, cfg.train_parts)
    groups = param_groups(model, cfg)                  # one lr per part
    set_training_mode(model)                           # train(), every BatchNorm back to eval()
    save_checkpoint(model, path); verify_checkpoint(path)

A checkpoint is `model.state_dict()` of `deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2)`: no wrapper prefix, no aux head.
`ModelConfig.build` loads it STRICTLY, so a file that does not fit is an error; `verify_checkpoint` does exactly that load.
'''
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from locascope.core.backbones.HestSeg import HEST_ARCH
from locascope.core.config.ConfigIdentity import ModelConfig
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES
from locascope.training.HestFt.Config import HestFtConfig

#: the learning rate a part trains with: the name of the config field
PART_LR: Dict[str, str] = {'classifier': 'lr_head', 'backbone.layer4': 'lr_layer4'}


def load_hest(cfg: HestFtConfig, device: torch.device) -> Any:
    """The segmenter of the base recipe built as deployed (so the weights are the published ones); its `model`, `_mean`, `_std` are what training uses."""
    return MASK_RECIPES[cfg.base_recipe].seg.build(device)


def _in_part(name: str, part: str) -> bool:
    return name == part or name.startswith(part + '.')


def freeze_for_training(model: torch.nn.Module, train_parts: tuple) -> torch.nn.Module:
    """Only the parameters under `train_parts` learn, and no BatchNorm parameter does."""
    for p in model.parameters():
        p.requires_grad_(False)
    for part in train_parts:
        found: bool = False
        for name, p in model.named_parameters():
            if _in_part(name, part):
                p.requires_grad_(True)
                found = True
        if not found:
            raise ValueError(f'no parameter of the model is under {part!r}')
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            for p in m.parameters():
                p.requires_grad_(False)
    return model


def set_training_mode(model: torch.nn.Module) -> None:
    """train() for the rest (the ASPP dropout), every BatchNorm in eval(): its statistics stay HEST's."""
    model.train()
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m.eval()


def param_groups(model: torch.nn.Module, cfg: HestFtConfig) -> List[Dict[str, Any]]:
    """One optimiser group per trained part, with its own learning rate; a part with no rate is an error."""
    groups: List[Dict[str, Any]] = []
    for part in cfg.train_parts:
        if part not in PART_LR:
            raise ValueError(f'no learning rate for the part {part!r}; known: {sorted(PART_LR)}')
        params: List[torch.nn.Parameter] = [p for n, p in model.named_parameters() if _in_part(n, part) and p.requires_grad]
        groups.append(dict(params=params, lr=float(getattr(cfg, PART_LR[part])), name=part))
    return groups


def save_checkpoint(model: torch.nn.Module, path: Path) -> None:
    """`state_dict()` on the CPU, as torchvision's own network spells it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def verify_checkpoint(path: Path) -> torch.nn.Module:
    """The checkpoint loaded the way a recipe loads it (`ModelConfig.weights`, strict): the network, or the error."""
    return ModelConfig(source='torchvision', arch=HEST_ARCH, dtype='fp32', weights=str(path)).build(
        weights=None, weights_backbone=None, num_classes=2)
