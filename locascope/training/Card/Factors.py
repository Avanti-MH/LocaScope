"""The card's quantities: from the value rows of a feature file the statistics by name, the z scores, the tail's score, the distance of the
positive to it (`card_parts`); the unit resamples of an interval (`Boot`); one feature file as the metrics read it (`CardCells`) and all of
the cache (`CardValues`, `card_values`)."""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.paths import job_name
from locascope.training.Card.CardConfig import CardRun
from locascope.training.Card.Contract import LocationProvider
from locascope.training.Card.Registry import SOURCES
from locascope.training.Card.Features import FEATURES
from locascope.training.Card.Files import PLACES_KEY, FeatureTable, Gathered, LocationTable, gather
from locascope.training.Card.Schedule import CARD_DIRS, CARD_N_NEAR, CARD_NB0, CARD_RADII, CARD_RANKS, CARD_SLOT, CardSchedule


def nan_stat(fn: Callable[..., np.ndarray], *args: Any, **kw: Any) -> np.ndarray:
    """A nan-reducing numpy function without its all-NaN warnings (an empty slice is a NaN, said by the table)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(*args, **kw)


def nan_mean(x: np.ndarray) -> float:
    return float(nan_stat(np.nanmean, x))


def nan_median(x: np.ndarray) -> float:
    return float(nan_stat(np.nanmedian, x))


def pct(x: np.ndarray, qs: Tuple[float, ...]) -> List[float]:
    """The percentiles of the finite values of x; NaN for every q when there is none."""
    ok: np.ndarray = x[np.isfinite(x)]
    return [float(v) for v in nan_stat(np.nanpercentile, ok, list(qs))] if len(ok) else [float('nan')] * len(qs)


def hit_of(rank: np.ndarray, k: int) -> np.ndarray:
    """1.0 where the rank is within k, 0.0 where not, NaN where there is no rank."""
    return np.where(np.isnan(rank), np.nan, (rank <= k).astype(np.float64))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method='spearman'))


def card_parts(x: np.ndarray) -> Dict[str, np.ndarray]:
    """From the values of a feature file [P, C, M, S] (float64) the quantities of the card, each [P, C, M]: the statistics by name (`CARD_SLOT`),
    z(x) = (x - mu) / sd at the centre (z_c0), the nearest lattice tile (z_lat), the best overlapping tile (z_best) and each ring (z_r<r>, the mean of
    its directions); t<K> = the same of the score at rank K (t = t100); e_<position> = z_<position> - t (the positive's distance to the tail: > 0 =
    within the top 100); the descriptor's consumption and spread; the rank a normal tail of the same mu and sd would give (`normal`)."""
    q: Dict[str, np.ndarray] = {n: x[..., s] for n, s in CARD_SLOT.items()}
    sd: np.ndarray = np.where(q['sd'] > 1e-9, q['sd'], np.nan)
    mu: np.ndarray = q['mu']

    def z(s: np.ndarray) -> np.ndarray:
        return (s - mu) / sd

    q['z_c0'] = z(x[..., 0])
    q['z_lat'] = z(q['lat'])
    q['z_best'] = z(q['best'])
    i: int
    r: int
    for i, r in enumerate(CARD_RADII):
        q[f'z_r{r}'] = z(nan_stat(np.nanmean, x[..., 1 + CARD_DIRS * i:1 + CARD_DIRS * (i + 1)], axis=-1))
    k: int
    for k in CARD_RANKS:
        q[f't{k}'] = z(q[f's{k}'])
    q['t'] = q['t100']
    pos: str
    for pos in('c0', 'lat', 'best') + tuple(f'r{r}' for r in CARD_RADII):
        q[f'e_{pos}'] = q[f'z_{pos}'] - q['t']
    q['consumed'] = (1.0 - q['lat']) / np.maximum(1.0 - mu, 1e-9)
    q['spread'] = (1.0 - mu) / sd
    q['normal'] = 1.0 + q['weight'] * q['n_far'] * 0.5 * np.vectorize(math.erfc, otypes=[np.float64])(q['z_lat'] / math.sqrt(2.0))
    return q


class Boot:
    """The unit resamples of an interval: `n` draws (default_rng(0)) of the units with replacement, each a vector of place indices. The units are
    drawn from their sorted names, so the same places give the same resamples in whatever order they are stored."""

    def __init__(self, unit: np.ndarray, n: int) -> None:
        names: List[str] = sorted(set(unit.tolist()))
        groups: List[np.ndarray] = [np.nonzero(unit == u)[0] for u in names]
        rng: np.random.Generator = np.random.default_rng(0)
        self.idx: List[np.ndarray] = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n)] if groups else []

    def interval(self, x: np.ndarray, fn: Callable[[np.ndarray], float]) -> Tuple[float, float]:
        """The 2.5 and 97.5 percentiles of fn(x) over the resamples (NaN when there is none)."""
        got: List[float] = pct(np.array([fn(x[ix]) for ix in self.idx]), (2.5, 97.5)) if self.idx else [float('nan')] * 2
        return got[0], got[1]


class CardCells:
    """One feature file as the card metrics read it: its places' unit, window, scales and neighbourhood offsets from the location file, its
    quantities (`card_parts`) and the resamples of its units."""

    def __init__(self, f: FeatureTable, loc: LocationTable, boot: int) -> None:
        index: Dict[Tuple[str, ...], int] = {k: i for i, k in enumerate(loc.keys)}
        rows: List[int] = [index[tuple(str(x) for x in k)] for k in f.keys]
        n_c: int = len(f.sources)
        self.f: FeatureTable = f
        self.n_boot: int = boot
        self.unit: np.ndarray = np.array([loc.units[i] for i in rows], dtype=str)
        self.window: np.ndarray = np.array([loc.windows[i] for i in rows], dtype=str)
        self.scale: np.ndarray = np.array([loc.scales[i] for i in rows], dtype=np.float64).reshape(len(rows), n_c)
        self.nb_dy: np.ndarray = np.array([loc.points[i][CARD_NB0:, 0] - loc.centres[i][0] for i in rows], dtype=np.float64).reshape(len(rows), CARD_N_NEAR)
        self.nb_dx: np.ndarray = np.array([loc.points[i][CARD_NB0:, 1] - loc.centres[i][1] for i in rows], dtype=np.float64).reshape(len(rows), CARD_N_NEAR)
        self.q: Dict[str, np.ndarray] = card_parts(f.values.astype(np.float64))
        self.boot_of: Optional[Boot] = None

    @property
    def boot(self) -> Boot:
        if self.boot_of is None:
            self.boot_of = Boot(self.unit, self.n_boot)
        return self.boot_of

    def col(self, cond: str) -> int:
        return self.f.sources.index(cond)

    def v(self, cond: str, key: str, mi: int) -> np.ndarray:
        """The quantity `key` of condition `cond` and measure number mi: [P]."""
        return self.q[key][:, self.col(cond), mi]


class CardValues:
    """The complete features of the cache's cells asked for, with the places: what a card metric reads. `by_key`: (feature, measure) -> (its cells, the
    measure's number); `memo`: what a metric computes once for the report. `source`: the place source's key (the report's first line); `gathered`: what
    `Files.gather` read (the cells, the places variants, what is missing)."""

    def __init__(self, gathered: Gathered, source: str, files: List[FeatureTable], schedule: CardSchedule, boot: int) -> None:
        self.gathered: Gathered = gathered
        self.source: str = source
        self.schedule: CardSchedule = schedule
        self.cells: List[CardCells] = [CardCells(f, gathered.table, boot) for f in files]
        self.by_key: Dict[Tuple[str, str], Tuple[CardCells, int]] = {(c.f.name, m): (c, mi) for c in self.cells for mi, m in enumerate(c.f.measures)}
        self.cache: Dict[str, Any] = {}

    @property
    def n_places(self) -> int:
        return len({tuple(k) for c in self.cells for k in c.f.keys})

    def memo(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]


def feature_order(name: str) -> Tuple[int, str]:
    """The order of the report's rows: the registry's prefix order (`Features.FEATURES`: fm, phase, coae), then the name."""
    return list(FEATURES).index(name.partition(':')[0]), name


def card_values(run: CardRun, device: torch.device) -> Tuple[CardValues, List[FeatureTable]]:
    """The features of `run` in the cache of `run.cache_job` (this job's, when None), for the cells `run.slides` asks for: the complete ones as
    `CardValues`, and every feature that has a cell (the unfinished ones too), each in the registry's order."""
    src: LocationProvider = SOURCES[run.source](device, run)
    gathered: Gathered = gather(run, src, run.cache_job or job_name('Card'))
    files: List[FeatureTable] = sorted(gathered.features, key=lambda f: feature_order(f.name))
    if not files:
        raise FileNotFoundError(f'no feature of {list(run.features)} in the cache of {gathered.job} for the cells asked for ({len(gathered.cells)} of {gathered.n_cells}); '
                                f'cells without places: {gathered.missing[PLACES_KEY]}')
    return CardValues(gathered, run.source, [f for f in files if f.complete], CardSchedule(run.card), run.card.boot), files
