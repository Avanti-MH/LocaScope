"""Test: the image statistics and the two `img:` providers on constant, noisy and blurred images (no slide, no model)."""
from __future__ import annotations

import sys
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as TF

from ExpAndVisualization.core.features.registry import FEATURES
from ExpAndVisualization.core.features.img import IMAGE_STATS, HistProvider, ScalarsProvider
from ExpAndVisualization.tests.harness import Checks

SIDE: int = 256
SIGMA: float = 0.05


def stat(name: str, rgb: torch.Tensor) -> float:
    return float(IMAGE_STATS[name](rgb)[0])


def main() -> int:
    ck: Checks = Checks('imagestats')
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    grey: torch.Tensor = torch.full((1, 3, SIDE, SIDE), 0.5, device=device)
    ck.close(stat('Y mean', grey), 0.5, 1e-6, 'a grey 0.5 image: Y mean')
    ck.close(stat('Y sd', grey), 0.0, 1e-6, 'a grey 0.5 image: Y sd')
    ck.close(stat('Cb mean', grey), 0.0, 1e-6, 'a grey image: Cb mean')
    ck.close(stat('saturation mean', grey), 0.0, 1e-6, 'a grey image: saturation mean')
    ck.close(stat('laplacian var', grey), 0.0, 1e-9, 'a constant image: laplacian var')
    ck.close(stat('noise sigma', grey), 0.0, 1e-6, 'a constant image: noise sigma')
    ck.close(stat('illumination slope', grey), 0.0, 1e-6, 'a constant image: illumination slope')
    ck.close(stat('blockiness 8', grey), 0.0, 1e-6, 'a constant image: blockiness')
    ck.close(sum(stat(n, grey) for n in IMAGE_STATS if n.startswith('band share')), 0.0, 1e-6, 'a constant image: the band shares are 0 (no power off the DC)')
    colour: torch.Tensor = torch.zeros(1, 3, SIDE, SIDE, device=device)
    colour[:, 0], colour[:, 1], colour[:, 2] = 0.8, 0.4, 0.2
    y: float = 0.299 * 0.8 + 0.587 * 0.4 + 0.114 * 0.2
    ck.close(stat('Y mean', colour), y, 1e-6, 'a colour image: Y mean')
    ck.close(stat('Cb mean', colour), 0.2 - y, 1e-6, 'a colour image: Cb mean = B - Y')
    ck.close(stat('Cr mean', colour), 0.8 - y, 1e-6, 'a colour image: Cr mean = R - Y')
    ck.close(stat('saturation mean', colour), 0.6 / (0.8 + 1e-6), 1e-6, 'a colour image: saturation mean')
    # noise of a known sigma (the same noise on the three channels, so Y carries sigma); a blur lowers the sharpness
    noise: torch.Tensor = torch.from_numpy(np.random.default_rng(0).normal(0.0, SIGMA, (1, 1, SIDE, SIDE)).astype(np.float32)).to(device)
    noisy: torch.Tensor = 0.5 + noise.expand(1, 3, SIDE, SIDE)
    est: float = stat('noise sigma', noisy)
    ck.ok(abs(est - SIGMA) <= 0.15 * SIGMA, f'noise sigma of a noisy image is within 15 % of the true sigma ({est:.4f} vs {SIGMA})')
    k: torch.Tensor = torch.ones(1, 1, 5, 5, device=device) / 25.0
    blurred: torch.Tensor = TF.conv2d(TF.pad(noisy[:, :1], (2, 2, 2, 2), mode='replicate'), k).expand(1, 3, SIDE, SIDE)
    ck.ok(stat('laplacian var', blurred) < stat('laplacian var', noisy), 'a blur lowers the laplacian var')
    ck.ok(stat('noise sigma', blurred) < est, 'a blur lowers the noise sigma')
    # the providers: a tile against itself is 0
    tiles: np.ndarray = np.random.default_rng(1).integers(0, 256, (6, SIDE, SIDE, 3), dtype=np.uint8)
    sc: Dict[str, Any] = ScalarsProvider(device).score_many(tiles, tiles)
    worst: float = max(float(torch.diagonal(v).abs().max()) for v in sc.values())
    ck.close(worst, 0.0, 1e-6, 'img:scalars: score_many(x, x) has a zero diagonal for every statistic')
    ck.ok(set(sc) == set(IMAGE_STATS), 'img:scalars: one measure a statistic')
    hs: Dict[str, Any] = HistProvider(device).score_many(tiles, tiles)
    ck.close(max(float(torch.diagonal(v).abs().max()) for v in hs.values()), 0.0, 1e-5, 'img:hist: score_many(x, x) has a zero diagonal')
    ck.ok(float(hs['W1 Y'][0, 1]) >= 0.0 and float(hs['W1 rgb'][0, 1]) > 0.0, 'img:hist: different tiles are at a positive distance')
    ck.ok(FEATURES['img'].identity('hist').content == '', 'img: the family is registered and has no content identity')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
