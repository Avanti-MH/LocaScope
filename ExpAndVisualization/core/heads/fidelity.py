"""How close a prediction is to its target, place by place: the channel groups of the place descriptor and of the Co-figure, the sums of a place (`place_stats`) and their
summary with a bootstrap over units (`summarize`, `paired_diff`). Pure torch / numpy; the tensors may sit on any device.

    R2     1 - SSE / SST, SST about the weighted mean of the stratum (chance 0)
    r      SPT / sqrt(SPP SST): whether the differences between places are predicted (NaN for a constant prediction)
    bias   the share of SST that is the stratum's mean offset
    nrank  among the other places of the cell, the share of targets closer to the prediction than its own (a tie half; chance 0.5); id1: its own is strictly the closest
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.training.CoAE.CoFigure import layout, n_channels, n_moments, part_names
from locascope.training.CoAE.Config import CoFigureConfig

from ExpAndVisualization.core.card.boot import Z95, Boot

#: a prediction whose spread over places is below this share of the target's is constant (the float rounding of a weighted mean of one value): r is NaN
CONSTANT: float = 1e-12
#: elements (queries x candidates x dimensions) of one step of the distances
DISTANCE_STEP: int = 2 ** 24


def descriptor_groups(cfg: CoFigureConfig) -> Dict[str, torch.Tensor]:
    """Channel groups of the place descriptor (`CoFigure.place_moments`: the first moments in `layout` order, then each part's products in `second_moments`' order): per part
    `<part>:m1`, `<part>:m2`, `<part>` (both); a turned part also `<part>:dir` (the channels that turn with the tile) and `<part>:iso` (the rest); `all`."""
    at2: int = n_channels(cfg)
    out: Dict[str, List[int]] = {}
    for p, name in zip(layout(cfg), part_names(cfg)):
        m1: List[int] = list(range(p.start, p.start + p.size))
        prods: List[Tuple[int, int]] = [(i, i) for i in range(p.size)] + [(i, j) for i in range(p.size) for j in range(i + 1, p.size)]
        m2: List[int] = list(range(at2, at2 + len(prods)))
        at2 += len(prods)
        out[f'{name}:m1'] = m1
        out[f'{name}:m2'] = m2
        out[name] = m1 + m2
        if p.turn:
            directed: List[int] = [p.start + 1, p.start + 2] + [m2[q] for q, (i, j) in enumerate(prods) if i in (1, 2) or j in (1, 2)]
            out[f'{name}:dir'] = directed
            out[f'{name}:iso'] = [x for x in out[name] if x not in directed]
    if at2 != n_moments(cfg):
        raise ValueError(f'the groups count {at2} channels, the descriptor has {n_moments(cfg)}')
    out['all'] = list(range(n_moments(cfg)))
    return {k: torch.tensor(v, dtype=torch.int64) for k, v in out.items()}


def map_groups(cfg: CoFigureConfig) -> Dict[str, torch.Tensor]:
    """Channel groups of a Co-figure: a part each, `:dir` / `:iso` for the turned parts, `all`."""
    out: Dict[str, List[int]] = {}
    for p, name in zip(layout(cfg), part_names(cfg)):
        out[name] = list(range(p.start, p.start + p.size))
        if p.turn:
            out[f'{name}:dir'] = [p.start + 1, p.start + 2]
            out[f'{name}:iso'] = [x for x in out[name] if x not in out[f'{name}:dir']]
    out['all'] = list(range(n_channels(cfg)))
    return {k: torch.tensor(v, dtype=torch.int64) for k, v in out.items()}


@dataclass
class PlaceStats:
    sse: np.ndarray                    # float64 [P]
    sst: np.ndarray                    # float64 [P]
    spp: np.ndarray                    # float64 [P]
    spt: np.ndarray                    # float64 [P]
    bias2: Dict[str, float]            # a stratum -> |mean prediction - mean target|^2
    nrank: np.ndarray                  # float64 [P], NaN where a query has no other place in its cell
    id1: np.ndarray                    # float64 [P], NaN likewise


def place_stats(pred: torch.Tensor, ref: torch.Tensor, idx: torch.Tensor, meta: pd.DataFrame, cell: np.ndarray) -> PlaceStats:
    """The sums of each place for the channels `idx` of pred, ref [P, C, S]. The means are the weighted (`meta.weight`) means of the place's stratum (`meta.stratum`), per
    element. nrank: the candidates of query i are i and every place of its cell (`cell` [P]) whose `meta.place` is another one."""
    ix: torch.Tensor = idx.to(pred.device)
    yh: torch.Tensor = pred.index_select(1, ix).flatten(1).double()
    y: torch.Tensor = ref.index_select(1, ix).flatten(1).double()
    dev: torch.device = y.device
    n: int = y.shape[0]
    d: int = y.shape[1]
    weight: torch.Tensor = torch.as_tensor(meta['weight'].to_numpy(dtype=np.float64), device=dev)
    strata: np.ndarray = meta['stratum'].to_numpy().astype(str)
    sse: torch.Tensor = ((yh - y) ** 2).sum(1)
    sst: torch.Tensor = torch.zeros(n, dtype=torch.float64, device=dev)
    spp: torch.Tensor = torch.zeros_like(sst)
    spt: torch.Tensor = torch.zeros_like(sst)
    bias2: Dict[str, float] = {}
    s: str
    for s in sorted(set(strata)):
        m: torch.Tensor = torch.as_tensor(np.nonzero(strata == s)[0], device=dev)
        w: torch.Tensor = weight[m][:, None]
        ybar: torch.Tensor = (y[m] * w).sum(0) / w.sum()
        yhbar: torch.Tensor = (yh[m] * w).sum(0) / w.sum()
        sst[m] = ((y[m] - ybar) ** 2).sum(1)
        spp[m] = ((yh[m] - yhbar) ** 2).sum(1)
        spt[m] = ((yh[m] - yhbar) * (y[m] - ybar)).sum(1)
        bias2[s] = float(((yhbar - ybar) ** 2).sum())
    nrank: np.ndarray = np.full(n, np.nan)
    id1: np.ndarray = np.full(n, np.nan)
    places: np.ndarray = pd.factorize(meta['place'])[0]
    c: int
    for c in np.unique(cell):
        rows: np.ndarray = np.nonzero(cell == c)[0]
        at: torch.Tensor = torch.as_tensor(rows, device=dev)
        codes: torch.Tensor = torch.as_tensor(places[rows], device=dev)
        others: torch.Tensor = codes[:, None] != codes[None, :]                  # [m, m]: a candidate that is another place
        cand: torch.Tensor = y[at]                                               # [m, d]
        step: int = max(1, DISTANCE_STEP // (len(rows) * d))
        a: int
        for a in range(0, len(rows), step):
            q: torch.Tensor = yh[at[a:a + step]]                                 # [b, d]
            dist: torch.Tensor = ((q[:, None, :] - cand[None, :, :]) ** 2).sum(-1)       # [b, m]
            own: torch.Tensor = dist[torch.arange(len(q), device=dev), torch.arange(a, a + len(q), device=dev)][:, None]
            use: torch.Tensor = others[a:a + step]
            less: np.ndarray = ((dist < own) & use).sum(1).cpu().numpy().astype(np.float64)
            tie: np.ndarray = ((dist == own) & use).sum(1).cpu().numpy().astype(np.float64)
            count: np.ndarray = use.sum(1).cpu().numpy().astype(np.float64)
            has: np.ndarray = count >= 1
            nrank[rows[a:a + step][has]] = (less[has] + 0.5 * tie[has]) / count[has]
            id1[rows[a:a + step][has]] = ((less[has] == 0) & (tie[has] == 0)).astype(np.float64)
    return PlaceStats(sse.cpu().numpy(), sst.cpu().numpy(), spp.cpu().numpy(), spt.cpu().numpy(), bias2, nrank, id1)


@dataclass
class Summary:
    point: Dict[str, float]            # R2, r, bias, nrank, id1
    lo: Dict[str, float]
    hi: Dict[str, float]
    resampled_r2: np.ndarray           # float64 [n]


def _interval(x: np.ndarray) -> Tuple[float, float]:
    """The 2.5 and 97.5 percentiles of the finite values of x (NaN where there is none)."""
    kept: np.ndarray = x[np.isfinite(x)]
    if not len(kept):
        return float('nan'), float('nan')
    bounds: np.ndarray = np.percentile(kept, Z95)
    return float(bounds[0]), float(bounds[1])


def _r2(sums: Dict[str, np.ndarray]) -> np.ndarray:
    return np.where(sums['sst'] > 0, 1.0 - sums['sse'] / sums['sst'], np.nan)


def _corr(sums: Dict[str, np.ndarray]) -> np.ndarray:
    return np.where(sums['spp'] > CONSTANT * sums['sst'], sums['spt'] / np.sqrt(sums['spp'] * sums['sst']), np.nan)


def summarize(members: List[Tuple[PlaceStats, float]], meta: pd.DataFrame, boot: Boot, keep: Optional[np.ndarray] = None) -> Summary:
    """The statistics pooled over `members` (a view kind each and its share, 1 / the members): a place weighs meta.weight x share, 0 outside `keep` (bool [P]). The interval
    is the bootstrap over `boot`'s units (the slides); bias has the point only."""
    units: int = len(boot.names)
    base: np.ndarray = meta['weight'].to_numpy(dtype=np.float64) * (1.0 if keep is None else keep.astype(np.float64))
    strata: np.ndarray = meta['stratum'].to_numpy().astype(str)
    unit: Dict[str, np.ndarray] = {k: np.zeros(units) for k in ('sse', 'sst', 'spp', 'spt', 'nrank', 'nrank_w', 'id1', 'id1_w')}
    offset: float = 0.0
    stats: PlaceStats
    share: float
    for stats, share in members:
        w: np.ndarray = base * share
        k: str
        x: np.ndarray
        for k, x in (('sse', stats.sse), ('sst', stats.sst), ('spp', stats.spp), ('spt', stats.spt)):
            unit[k] += np.bincount(boot.code, weights=w * x, minlength=units)
        for k, x in (('nrank', stats.nrank), ('id1', stats.id1)):
            ok: np.ndarray = np.isfinite(x)
            unit[k] += np.bincount(boot.code, weights=w * np.where(ok, x, 0.0), minlength=units)
            unit[f'{k}_w'] += np.bincount(boot.code, weights=w * ok, minlength=units)
        s: str
        for s, b in stats.bias2.items():
            offset += b * float(w[strata == s].sum())
    total: Dict[str, np.ndarray] = {k: np.asarray(v.sum()) for k, v in unit.items()}
    drawn: Dict[str, np.ndarray] = {k: boot.counts @ v for k, v in unit.items()}
    point: Dict[str, float] = {}
    lo: Dict[str, float] = {}
    hi: Dict[str, float] = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        point['R2'] = float(_r2(total))
        point['r'] = float(_corr(total))
        point['bias'] = float(offset / total['sst']) if total['sst'] > 0 else float('nan')
        resampled_r2: np.ndarray = _r2(drawn)
        lo['R2'], hi['R2'] = _interval(resampled_r2)
        lo['r'], hi['r'] = _interval(_corr(drawn))
        lo['bias'] = hi['bias'] = float('nan')
        name: str
        for name in ('nrank', 'id1'):
            point[name] = float(total[name] / total[f'{name}_w']) if total[f'{name}_w'] > 0 else float('nan')
            lo[name], hi[name] = _interval(drawn[name] / drawn[f'{name}_w'])
    return Summary(point, lo, hi, resampled_r2)


def paired_diff(a: Summary, b: Summary) -> Tuple[float, float, float]:
    """R2 of a less R2 of b, and its interval over the same resamples (both summaries of one `Boot`)."""
    lo: float
    hi: float
    lo, hi = _interval(a.resampled_r2 - b.resampled_r2)
    return a.point['R2'] - b.point['R2'], lo, hi
