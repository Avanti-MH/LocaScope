"""Intervals and tests: the exact McNemar p, the unit bootstrap (`Boot`), the weighted mean and quantile. Pure numpy."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

Z95: Tuple[float, float] = (2.5, 97.5)


def mcnemar(b: int, c: int) -> float:
    """The exact two-sided McNemar p of b (only the first right) and c (only the second right): a binomial test of b against b + c at 1/2."""
    n: int = b + c
    if n == 0:
        return 1.0
    tail: int = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / 2 ** n)


class Boot:
    """The unit resamples of an interval: `n` draws (seed `seed`) of the units with replacement, as counts [n, U] of each sorted unit."""

    def __init__(self, units: np.ndarray, n: int = 1000, seed: int = 0) -> None:
        names: List[str] = sorted(set(str(u) for u in units))
        self.names: List[str] = names
        self.code: np.ndarray = np.array([names.index(str(u)) for u in units], dtype=np.int64)
        self.counts: np.ndarray = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1.0 / max(len(names), 1)), size=n) if names else np.zeros((n, 0))

    def interval(self, x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
        """The 2.5 and 97.5 percentiles of the weighted mean of `x` over the resamples (NaN where there is none)."""
        ok: np.ndarray = np.isfinite(x) & (w > 0)
        sx: np.ndarray = np.bincount(self.code[ok], weights=(w * np.where(ok, x, 0.0))[ok], minlength=len(self.names))
        sw: np.ndarray = np.bincount(self.code[ok], weights=w[ok], minlength=len(self.names))
        with np.errstate(invalid='ignore', divide='ignore'):
            means: np.ndarray = (self.counts @ sx) / (self.counts @ sw)
        means = means[np.isfinite(means)]
        if not len(means):
            return float('nan'), float('nan')
        return tuple(float(v) for v in np.percentile(means, Z95))      # type: ignore[return-value]

    def resampled_means(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The weighted mean of `x` in every resample, float [n] (NaN where a resample has no finite weighted value); the ratios of the population table are formed from these."""
        ok: np.ndarray = np.isfinite(x) & (w > 0)
        sx: np.ndarray = np.bincount(self.code[ok], weights=(w * np.where(ok, x, 0.0))[ok], minlength=len(self.names))
        sw: np.ndarray = np.bincount(self.code[ok], weights=w[ok], minlength=len(self.names))
        with np.errstate(invalid='ignore', divide='ignore'):
            return (self.counts @ sx) / (self.counts @ sw)

    def effective(self) -> float:
        """(sum n)^2 / sum n^2 over the units' query counts."""
        n: np.ndarray = np.bincount(self.code, minlength=len(self.names)).astype(np.float64)
        return float(n.sum() ** 2 / (n ** 2).sum()) if n.sum() else 0.0


def wmean(x: np.ndarray, w: np.ndarray) -> float:
    ok: np.ndarray = np.isfinite(x) & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float('nan')


def wquantile(x: np.ndarray, w: np.ndarray, qs: Sequence[float]) -> List[float]:
    ok: np.ndarray = np.isfinite(x) & (w > 0)
    if not ok.any():
        return [float('nan')] * len(qs)
    order: np.ndarray = np.argsort(x[ok])
    xs: np.ndarray = x[ok][order]
    cw: np.ndarray = np.cumsum(w[ok][order])
    return [float(xs[min(int(np.searchsorted(cw, q * cw[-1])), len(xs) - 1)]) for q in qs]

