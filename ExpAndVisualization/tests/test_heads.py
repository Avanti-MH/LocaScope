"""Test: the head-fidelity measurement (`core/heads/`) on synthetic data: the channel groups, the place statistics and their summary, the found rule of the stage 3 photo
list, the level the real photos' scan is read at, and `homographies.stage3_h_l0` (shared with the H source `stage3`). CPU only; no file is read or written."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.training.CoAE.CoFigure import n_moments
from locascope.training.CoAE.Config import CoFigureConfig

from ExpAndVisualization.core.card.boot import Boot
from ExpAndVisualization.core.heads.fidelity import PlaceStats, Summary, descriptor_groups, paired_diff, place_stats, summarize
from ExpAndVisualization.core.slides.photos import scan_read
from ExpAndVisualization.core.slides.homographies import HCandidate, HSourceConfig, Stage3Homography, found_rows, stage3_h_l0
from ExpAndVisualization.tests.harness import Checks


def groups(ck: Checks) -> None:
    cfg: CoFigureConfig = CoFigureConfig()
    g: Dict[str, torch.Tensor] = descriptor_groups(cfg)
    ck.ok(len(g['all']) == 29 == n_moments(cfg), 'the default descriptor has 29 channels')
    sizes: Dict[str, int] = {'lp8:m1': 3, 'lp8:m2': 6, 'pc:m1': 3, 'pc:m2': 6, 'bp1-8-wimg:m1': 1, 'bp1-8-wimg:m2': 1}
    ck.ok(all(len(g[k]) == n for k, n in sizes.items()), f'the sizes of the moment groups: {sizes}')
    parts: List[str] = ['lp8', 'lp24', 'pc', 'bp1-8-wimg']
    union: List[int] = [int(i) for p in parts for i in g[p]]
    ck.ok(len(union) == len(set(union)) and sorted(union) == g['all'].tolist(), 'the parts do not overlap and cover all')
    ck.ok(all(sorted(g[f'{p}:dir'].tolist() + g[f'{p}:iso'].tolist()) == sorted(g[p].tolist()) for p in ('lp8', 'lp24', 'pc')), 'dir + iso = part (turned parts)')
    ck.ok(len(descriptor_groups(CoFigureConfig(signals=('grey',)))['all']) == 2, 'grey alone: 2 channels')


def synthetic() -> pd.DataFrame:
    """48 places on 4 slides (a cell each, 12 places) in 2 strata."""
    slide: np.ndarray = np.repeat(np.arange(4), 12)
    return pd.DataFrame({'slide': [f's{i}' for i in slide], 'stratum': [f'ds{1 + i // 2}' for i in slide], 'place': [f'p{i}' for i in range(48)], 'weight': 1.0})


def statistics(ck: Checks) -> None:
    meta: pd.DataFrame = synthetic()
    cell: np.ndarray = np.repeat(np.arange(4), 12)
    boot: Boot = Boot(meta['slide'].to_numpy(), 1000, 0)
    gen: torch.Generator = torch.Generator().manual_seed(0)
    ref: torch.Tensor = torch.randn(48, 3, 4, generator=gen, dtype=torch.float64)
    idx: torch.Tensor = torch.arange(3)

    def of(pred: torch.Tensor) -> Summary:
        return summarize([(place_stats(pred, ref, idx, meta, cell), 1.0)], meta, boot)

    s: Summary = of(ref)
    ck.close(s.point['R2'], 1.0, 1e-12, 'pred = ref: R2')
    ck.close(s.point['r'], 1.0, 1e-12, 'pred = ref: r')
    ck.close(s.point['nrank'], 0.0, 0.0, 'pred = ref: nrank')
    ck.close(s.point['id1'], 1.0, 0.0, 'pred = ref: id1')
    mean: torch.Tensor = torch.empty_like(ref)
    mean[:24] = ref[:24].mean(0)
    mean[24:] = ref[24:].mean(0)
    s = of(mean)
    ck.close(s.point['R2'], 0.0, 1e-6, 'pred = the stratum mean: R2')
    ck.ok(np.isnan(s.point['r']), 'a constant prediction has no r')
    s = of(ref + 0.5)
    ck.close(s.point['r'], 1.0, 1e-12, 'pred = ref + a constant: r')
    ck.ok(s.point['bias'] > 0, 'pred = ref + a constant: a bias')
    ck.close(s.point['R2'], 1.0 - s.point['bias'], 1e-12, 'pred = ref + a constant: R2 = 1 - bias')
    s = of(torch.randn(48, 3, 4, generator=gen, dtype=torch.float64))
    ck.ok(0.4 <= s.point['nrank'] <= 0.6, f'a random prediction: nrank near 0.5 ({s.point["nrank"]:.3f})')
    noisy: Summary = of(ref + 0.5 * torch.randn(48, 3, 4, generator=gen, dtype=torch.float64))
    ck.ok(noisy.lo['R2'] <= noisy.point['R2'] <= noisy.hi['R2'], 'the bootstrap interval holds the point')
    ck.ok(paired_diff(noisy, noisy) == (0.0, 0.0, 0.0), 'paired_diff(a, a) = 0')


def places(ck: Checks) -> None:
    """Two rows of one place (one of them closer to the prediction) are not each other's candidates; weights 1 / n make a place weigh 1."""
    meta: pd.DataFrame = pd.DataFrame({'slide': ['s'] * 3, 'stratum': ['photo'] * 3, 'place': ['a', 'a', 'b'], 'weight': [0.5, 0.5, 1.0]})
    ref: torch.Tensor = torch.tensor([[[0.0]], [[0.9]], [[5.0]]], dtype=torch.float64)
    pred: torch.Tensor = torch.tensor([[[1.0]], [[0.9]], [[5.0]]], dtype=torch.float64)
    s: PlaceStats = place_stats(pred, ref, torch.arange(1), meta, np.zeros(3, dtype=np.int64))
    ck.ok(s.nrank.tolist() == [0.0, 0.0, 0.0], f'a closer target of the same place is no candidate: {s.nrank.tolist()}')
    ck.close(float(meta.loc[meta['place'] == 'a', 'weight'].sum()), 1.0, 0.0, 'the weights of a place sum to 1')


def found(ck: Checks) -> None:
    table: pd.DataFrame = pd.DataFrame({'index': [1] * 5, 'rank': [1, 2, 3, 4, 5], 'confidence': [float('nan'), 0.59, 0.9, 0.9, 0.6],
                                        'retrieval_only': [0, 0, 1, 0, 0], 'h00': [1.0, 1.0, 1.0, float('nan'), 1.0]})
    got: List[int] = found_rows(table, 1, 0.6)['rank'].tolist()
    ck.ok(got == [5], f'NaN, 0.59, retrieval only and no fit are not found; 0.6 is: {got}')
    ck.ok(not len(found_rows(table, 2, 0.6)) and not len(found_rows(pd.DataFrame(), 1, 0.6)), 'another photo, or no table: nothing')


class Pyramid:
    """Of a slide reader, the one thing `scan_read` looks at."""

    def __init__(self, level_downsamples: Sequence[float]) -> None:
        self.level_downsamples: List[float] = [float(d) for d in level_downsamples]


def scan_levels(ck: Checks) -> None:
    cases: Tuple[Tuple[Tuple[int, ...], float, Tuple[int, float]], ...] = (
        ((1, 4, 16), 0.87, (0, 1.0)), ((1, 2, 4), 0.9, (0, 1.0)), ((1, 2, 4), 1.8, (1, 2.0)), ((1, 2, 4), 3.6, (2, 4.0)))
    lds: Tuple[int, ...]
    s0: float
    want: Tuple[int, float]
    for lds, s0, want in cases:
        got: Tuple[int, float] = scan_read(np.diag([s0, s0, 1.0]), 1440, 1024, Pyramid(lds))          # type: ignore[arg-type]
        ck.ok(got == want, f'levels {lds}, s0 {s0:g}: the scan is read at (level, ds) {got}, want {want}')


def homography(ck: Checks) -> None:
    row: Dict[str, Any] = {'index': 1, 'rank': 1, 'retrieval_only': 0, 'h00': 0.2, 'h01': 0.01, 'h02': 5.0, 'h10': -0.01, 'h11': 0.2, 'h12': 7.0, 'h20': 0.0,
                           'h21': 0.0, 'h22': 1.0, 'ds': 4.0, 'crop_x0': 1000.0, 'crop_y0': 2000.0}
    want: np.ndarray = np.array([[0.8, 0.04, 1020.0], [-0.04, 0.8, 2028.0], [0.0, 0.0, 1.0]])
    ck.ok(np.allclose(stage3_h_l0(pd.Series(row)), want), 'stage3_h_l0 = T(crop) S(ds) H')
    source: Stage3Homography = Stage3Homography(HSourceConfig())
    source.directory = lambda slide, s1, s2: Path('entry')                     # type: ignore[method-assign]
    source.rows = lambda d, s3: pd.DataFrame([row])                            # type: ignore[method-assign]
    got: List[HCandidate] = source.candidates('slide', 1, pd.Series({'arm': 'stage1=a|stage2=b|stage3=c'}), (512, 512))
    ck.ok(len(got) == 1 and np.allclose(got[0].h_l0, want) and got[0].origin == 'stage3:b' and got[0].min_ncc == 0.6, 'the stage3 H source gives the same H')


def main() -> int:
    ck: Checks = Checks('heads')
    groups(ck)
    statistics(ck)
    places(ck)
    found(ck)
    scan_levels(ck)
    homography(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
