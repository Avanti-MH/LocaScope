"""Test: the leave-one-family-out `outside` statistic on synthetic twin scores (no GPU, no slide)."""
from __future__ import annotations

import sys
from typing import Dict, List

import numpy as np

from ExpAndVisualization.domaingap_analysis.common.outside import GROUP_H, NULL_RATE, Roles, cosine_distance, outside_values, roles_of
from ExpAndVisualization.tests.harness import Checks


def gram_trial(rng: np.random.Generator, photo_out: bool) -> Dict[str, float]:
    """The H group's twin scores of unit vectors in 64 dimensions: the sources scatter around the WSI vector in coordinates 0..31; the photo is one more draw of the same
    scatter (the null) or sits far along coordinate 63 (outside)."""
    sources: List[str] = list(GROUP_H)
    w: np.ndarray = np.zeros(64)
    w[32] = 1.0
    x: np.ndarray = np.zeros((len(sources), 64))
    for i, s in enumerate(sources):
        noise: np.ndarray = np.zeros(64)
        noise[:32] = rng.normal(0.0, 0.3, 32)
        x[i] = w if s == 'wsi:raw' else w + noise
        if s == 'photo:H' and photo_out:
            x[i] = 0.0
            x[i, 63] = 1.0
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return outside_values(sources, x @ x.T, cosine_distance, roles_of(GROUP_H))


def outside(ck: Checks) -> None:
    """The leave-one-family-out statistic: a photo that is one more draw of the scatter is outside in 1/9 of the families; a photo along a direction nobody moved in is always outside."""
    rng: np.random.Generator = np.random.default_rng(3)
    null: List[Dict[str, float]] = [gram_trial(rng, False) for _ in range(300)]
    ck.close(float(np.mean([t['outside'] for t in null])), NULL_RATE, 0.04, 'outside: a photo drawn like the simulations is outside in about 1/9')
    far: Dict[str, float] = gram_trial(rng, True)
    ck.ok(far['outside'] == 1.0 and far['h_photo'] > 0.4 and far['h_sim'] < 0.2, f'outside: a photo along an unvisited direction: outside 1, h {far["h_photo"]:.3f}')
    # scalar: the same two cases on a signed difference v_i - v_j
    sources: List[str] = list(GROUP_H)
    roles: Roles = roles_of(GROUP_H)
    hits: List[float] = []
    for _ in range(600):
        v: np.ndarray = rng.normal(0.0, 1.0, len(sources))
        v[sources.index('wsi:raw')] = 0.0
        hits.append(outside_values(sources, v[:, None] - v[None, :], None, roles)['outside'])
    ck.close(float(np.mean(hits)), NULL_RATE, 0.04, 'outside (scalar): a photo drawn like the simulations is outside in about 1/9')
    v = rng.normal(0.0, 1.0, len(sources))
    v[sources.index('wsi:raw')] = 0.0
    v[sources.index('photo:H')] = 10.0
    ck.ok(outside_values(sources, v[:, None] - v[None, :], None, roles)['outside'] == 1.0, 'outside (scalar): a photo far beyond the cloud is always outside')


def main() -> int:
    ck: Checks = Checks('outside')
    outside(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
