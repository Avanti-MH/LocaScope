'''Augmentations of a training batch, strategies by name (`AUGMENTS`, `HestFtConfig.augment`). Training only: validation and inference see the crop as read.

    x, y = AUGMENTS['geom+hed'](x, y, rng)       # x uint8 [B, H, W, 3], y uint8 [B, H, W] torch tensors on one device; a numpy generator draws

GEOMETRY (`geom`): a flip and a rotation by a multiple of 90 degrees, per sample, applied to the image and its labels alike. COLOUR (`+hed`): a
jitter of the haematoxylin / eosin / DAB concentrations (Ruifrok's stain vectors; a scale of 1 +- HED_SCALE and a shift of +- HED_SHIFT, in optical
density), then brightness, contrast and gamma. The aim is for pale tissue to be called tissue; the colour changes are the WSI's own, not a
simulator's. The output is uint8 again, so the network sees the value domain it sees at inference.
'''
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import torch

HED_SCALE: float = 0.25
HED_SHIFT: float = 0.05
BRIGHTNESS: float = 0.08           # of 255, added
CONTRAST: float = 0.2              # a factor of 1 +- this around the crop's mean
GAMMA: float = 0.25                # an exponent of 1 +- this (0.8 .. 1.25 in effect)

#: rows: haematoxylin, eosin, DAB (Ruifrok & Johnston), each a unit vector in optical-density space
_STAINS: np.ndarray = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], np.float32)
_STAINS = _STAINS / np.linalg.norm(_STAINS, axis=1, keepdims=True)
_STAINS_INV: np.ndarray = np.linalg.inv(_STAINS).astype(np.float32)

Augment = Callable[[torch.Tensor, torch.Tensor, np.random.Generator], Tuple[torch.Tensor, torch.Tensor]]


def geom(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """A flip and a quarter-turn count per sample, the same for the image and its labels."""
    xs: list = []
    ys: list = []
    for i in range(x.shape[0]):
        k: int = int(rng.integers(0, 4))
        flip: bool = bool(rng.integers(0, 2))
        xi: torch.Tensor = torch.rot90(x[i], k, dims=(0, 1))
        yi: torch.Tensor = torch.rot90(y[i], k, dims=(0, 1))
        if flip:
            xi, yi = torch.flip(xi, dims=(1,)), torch.flip(yi, dims=(1,))
        xs.append(xi)
        ys.append(yi)
    return torch.stack(xs), torch.stack(ys)


def colour(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """HED jitter, brightness, contrast, gamma on uint8 [B, H, W, 3]; uint8 out."""
    b: int = x.shape[0]
    dev: torch.device = x.device
    f: torch.Tensor = x.float().clamp(min=1.0)
    od: torch.Tensor = -torch.log(f / 255.0)                                       # optical density, [B, H, W, 3]
    inv: torch.Tensor = torch.from_numpy(_STAINS_INV).to(dev)
    st: torch.Tensor = torch.from_numpy(_STAINS).to(dev)
    alpha: torch.Tensor = torch.from_numpy(rng.uniform(1 - HED_SCALE, 1 + HED_SCALE, (b, 1, 1, 3)).astype(np.float32)).to(dev)
    beta: torch.Tensor = torch.from_numpy(rng.uniform(-HED_SHIFT, HED_SHIFT, (b, 1, 1, 3)).astype(np.float32)).to(dev)
    od = ((od @ inv) * alpha + beta) @ st
    f = torch.exp(-od) * 255.0
    add: torch.Tensor = torch.from_numpy(rng.uniform(-BRIGHTNESS, BRIGHTNESS, (b, 1, 1, 1)).astype(np.float32)).to(dev) * 255.0
    con: torch.Tensor = torch.from_numpy(rng.uniform(1 - CONTRAST, 1 + CONTRAST, (b, 1, 1, 1)).astype(np.float32)).to(dev)
    gam: torch.Tensor = torch.from_numpy(np.exp(rng.uniform(-GAMMA, GAMMA, (b, 1, 1, 1))).astype(np.float32)).to(dev)
    mean: torch.Tensor = f.mean(dim=(1, 2, 3), keepdim=True)
    f = (f - mean) * con + mean + add
    f = 255.0 * (f.clamp(0.0, 255.0) / 255.0) ** gam
    return f.round().clamp(0, 255).to(torch.uint8)


def geom_only(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    return geom(x, y, rng)


def geom_hed(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    x, y = geom(x, y, rng)
    return colour(x, rng), y


#: name -> augmentation (the name is `HestFtConfig.augment`)
AUGMENTS: Dict[str, Augment] = {'geom': geom_only, 'geom+hed': geom_hed}
