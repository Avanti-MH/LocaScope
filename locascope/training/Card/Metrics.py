"""The card's metrics: tables read from `CardValues` (the complete feature files of a card directory), one registered class a metric in `METRICS`
(`rank`, `parts`, `tail`, `overlap`, `source`; `factors` is `FactorRows`, `agree` is `Agree`), and the long-row helpers the metrics and the report
share (`card_row`, `cells_of`, `card_table`). A metric is built with the run (`METRICS[name](run)`) and gives `rows(values)` and `notes(values)`."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from locascope.training.Card.CardConfig import CardRun
from locascope.training.Card.Contract import Metric
from locascope.training.Card.Factors import CardCells, CardValues, hit_of, nan_mean, nan_median, pct
from locascope.training.Card.Registry import register
from locascope.training.Card.Schedule import CARD_N_NEAR, CARD_NB0, CARD_RANKS, overlap

CardRowValue = Tuple[str, str, str, str, float]                       # feature, measure, row label, column, value
ROW_COLUMNS: List[str] = ['feature', 'measure', 'source', 'column', 'value']
NB_BANDS: Tuple[Tuple[str, float, float], ...] = (('>=0.75', 0.75, 9.0), ('0.5-0.75', 0.5, 0.75), ('0.25-0.5', 0.25, 0.5), ('0-0.25', 1e-9, 0.25))   # [lo, hi) of the overlap
TAIL_CLASSES: Tuple[str, ...] = ('wrong turn', 'overlap', 'adjacent', 'near-blank', 'same band', 'far')   # the first distractor's kind, judged in this order
COUNT_COLUMNS: Tuple[str, ...] = ('n', 'n pairs', 'median rank')   # printed as whole numbers
BLANK_SD_HIGH: float = 8.0                                             # a second, stricter blank threshold the ranks are also given at
QUANTS: Tuple[Tuple[str, str], ...] = (('z(lat)', 'z_lat'), ('t', 't'), ('e(lat)', 'e_lat'), ('consumed', 'consumed'), ('spread', 'spread'))

METRICS: Dict[str, Callable[[CardRun], Metric]] = {}                   # metric name -> builder (given the run)


def card_row(out: List[CardRowValue], c: CardCells, mi: int, label: str, cols: List[Tuple[str, float]]) -> None:
    """Add the columns of one row (feature c.f, measure number mi, `label`) to the long rows."""
    out.extend((c.f.name, c.f.measures[mi], label, name, float(v)) for name, v in cols)


def cells_of(df: pd.DataFrame) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    """(feature, measure, source) -> {column: value}, in the order the rows came."""
    out: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    r: Any
    for r in df.itertuples():
        out.setdefault((r.feature, r.measure, r.source), {})[r.column] = r.value
    return out


def card_table(df: pd.DataFrame) -> List[str]:
    """A metric's rows as a text table: a row a (feature, measure, label); the header again where the columns change."""
    cells: Dict[Tuple[str, str, str], Dict[str, float]] = cells_of(df)
    if not cells:
        return ['(no rows)']
    fw: int = max(len(k[0]) for k in cells) + 2
    mw: int = max(len(k[1]) for k in cells) + 2
    lw: int = max(len(k[2]) for k in cells) + 2
    lines: List[str] = []
    last: Tuple[str, ...] = ()
    feature: str
    measure: str
    label: str
    row: Dict[str, float]
    for (feature, measure, label), row in cells.items():
        if tuple(row) != last:
            last = tuple(row)
            lines.append(f'{"feature":<{fw}}{"measure":<{mw}}{"row":<{lw}}' + ''.join(f'{c:>{max(9, len(c) + 1)}}' for c in row))
        lines.append(f'{feature:<{fw}}{measure:<{mw}}{label:<{lw}}' + ''.join(
            f'{"n/a":>{max(9, len(c) + 1)}}' if np.isnan(v) else (f'{v:>{max(9, len(c) + 1)}.0f}' if c in COUNT_COLUMNS else f'{v:>{max(9, len(c) + 1)}.3f}')
            for c, v in row.items()))
    return lines


class RunMetric:
    """What every metric holds: the run it reads for (its recipe, its configs)."""
    name: str
    title: str

    def __init__(self, run: CardRun) -> None:
        self.run: CardRun = run


@register(METRICS, 'rank')
class RankMetric(RunMetric):
    name: str = 'rank'
    title: str = ('RANK: a row a (feature, measure, condition); n = places; R@100 = the share of places whose nearest lattice tile ranks within 100 '
                  'among the distractors (rank_lat) with its 95 % interval (units resampled); best = the same with the best overlapping tile the positive '
                  '(rank_best); c0 = the tile centred on the place (rank_c0); R@10 (n/a when a gallery tile stands for more than 5); the median rank')

    def rows(self, values: CardValues) -> pd.DataFrame:
        out: List[CardRowValue] = []
        c: CardCells
        mi: int
        ci: int
        cond: str
        for c in values.cells:
            for mi in range(len(c.f.measures)):
                for ci, cond in enumerate(c.f.sources):
                    r: np.ndarray = c.q['rank_lat'][:, ci, mi]
                    if not np.isfinite(r).any():
                        continue
                    hit: np.ndarray = hit_of(r, 100)
                    lo: float
                    hi: float
                    lo, hi = c.boot.interval(hit, nan_mean)
                    card_row(out, c, mi, cond, [('n', float(np.isfinite(r).sum())), ('R@100', nan_mean(hit)), ('lo', lo), ('hi', hi),
                                                ('best', nan_mean(hit_of(c.q['rank_best'][:, ci, mi], 100))), ('c0', nan_mean(hit_of(c.q['rank_c0'][:, ci, mi], 100))),
                                                ('R@10', nan_mean(hit_of(r, 10)) if nan_median(c.q['weight'][:, ci, mi]) <= 5 else float('nan')),
                                                ('median rank', nan_median(r))])
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        """The identity (lat > s100) == (rank_lat <= 100), counted over every (place, condition, measure); ties (lat == s100) are listed apart."""
        bad: int = 0
        ties: int = 0
        total: int = 0
        c: CardCells
        for c in values.cells:
            lat: np.ndarray = c.q['lat']
            s100: np.ndarray = c.q['s100']
            rank: np.ndarray = c.q['rank_lat']
            ok: np.ndarray = np.isfinite(lat) & np.isfinite(s100) & np.isfinite(rank)
            wrong: np.ndarray = ok & ((lat > s100) != (rank <= 100))
            bad += int(wrong.sum())
            ties += int((wrong & (lat == s100)).sum())
            total += int(ok.sum())
        return ['', f'identity (lat > s100) == (rank_lat <= 100): {bad} of {total} (place, condition, measure) differ, {ties} of them ties (lat == s100); expected 0 apart from ties']


@register(METRICS, 'parts')
class PartsMetric(RunMetric):
    name: str = 'parts'
    title: str = ('PARTS: the 10 / 25 / 50 / 75 / 90th percentiles over places of z(lat) (the nearest lattice tile\'s distance from the distractors\' mean in '
                  'their sd), t (the distractor at rank 100, the same units), e(lat) = z(lat) - t (> 0: within the top 100), consumed = (1 - lat) / (1 - mu), '
                  'spread = (1 - mu) / sd; tail ratio = the median rank over the median rank a normal tail of the same mu and sd gives')

    def rows(self, values: CardValues) -> pd.DataFrame:
        out: List[CardRowValue] = []
        c: CardCells
        mi: int
        ci: int
        cond: str
        label: str
        key: str
        for c in values.cells:
            for mi in range(len(c.f.measures)):
                for ci, cond in enumerate(c.f.sources):
                    if not np.isfinite(c.q['rank_lat'][:, ci, mi]).any():
                        continue
                    for label, key in QUANTS:
                        p: List[float] = pct(c.q[key][:, ci, mi], (10, 25, 50, 75, 90))
                        card_row(out, c, mi, f'{cond} {label}', list(zip(('p10', 'p25', 'p50', 'p75', 'p90'), p)))
                    ratio: float = nan_median(c.q['rank_lat'][:, ci, mi]) / nan_median(c.q['normal'][:, ci, mi])
                    card_row(out, c, mi, f'{cond} tail ratio', [('p50', ratio)])
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        return []


@register(METRICS, 'tail')
class TailMetric(RunMetric):
    name: str = 'tail'
    title: str = ('TAIL: the median over places of t<K> (the distractor at rank K, K = 1 .. 1000, in sd from the distractors\' mean), the share of NaN '
                  '(fewer than K distractors), the slope (t100 - t1000) / ln 10; then the kind of the first distractor (the highest score), over all '
                  'queries and over those whose positive is not within the top 100: wrong turn = at the place (|dy|, |dx| <= 64) at a wrong turn; overlap = '
                  'a right-turn neighbour overlapping the query; adjacent = within 320 px; near-blank = grey sd < BLANK_SD_HIGH; same band = within 2048 px; far')

    def rows(self, values: CardValues) -> pd.DataFrame:
        out: List[CardRowValue] = []
        c: CardCells
        mi: int
        ci: int
        cond: str
        label: str
        sel: np.ndarray
        for c in values.cells:
            for mi in range(len(c.f.measures)):
                for ci, cond in enumerate(c.f.sources):
                    r: np.ndarray = c.q['rank_lat'][:, ci, mi]
                    if not np.isfinite(r).any():
                        continue
                    t: List[np.ndarray] = [c.q[f't{k}'][:, ci, mi] for k in CARD_RANKS]
                    names: List[str] = [f't{k}' for k in CARD_RANKS]
                    card_row(out, c, mi, f'{cond} median', [(n, nan_median(x)) for n, x in zip(names, t)]
                             + [('slope', (nan_median(c.q['t100'][:, ci, mi]) - nan_median(c.q['t1000'][:, ci, mi])) / math.log(10.0))])
                    card_row(out, c, mi, f'{cond} NaN share', [(n, float(np.isnan(x).mean())) for n, x in zip(names, t)])
                    kind: np.ndarray = self.first_kind(c, ci, mi)
                    for label, sel in (('first distractor', np.isfinite(kind)), ('first distractor, not in top 100', np.isfinite(kind) & (r > 100))):
                        card_row(out, c, mi, f'{cond} {label}', [(name, float(((kind == k) & sel).sum() / max(int(sel.sum()), 1))) for k, name in enumerate(TAIL_CLASSES)])
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    @staticmethod
    def first_kind(c: CardCells, ci: int, mi: int) -> np.ndarray:
        """The kind of each place's first distractor, an index into TAIL_CLASSES as a float (NaN where the query has none)."""
        dy: np.ndarray
        dx: np.ndarray
        turn: np.ndarray
        gsd: np.ndarray
        dy, dx, turn, gsd = (c.q[f'top1_{w}'][:, ci, mi] for w in ('dy', 'dx', 'turn', 'gsd'))
        ov: np.ndarray = overlap(dy, dx, c.scale[:, ci])
        cheb: np.ndarray = np.maximum(np.abs(dy), np.abs(dx))
        kind: np.ndarray = np.select([(np.abs(dy) <= 64) & (np.abs(dx) <= 64) & (turn != 0), (turn == 0) & (ov > 0), cheb <= 320, gsd < BLANK_SD_HIGH, cheb < 2048],
                                     [0, 1, 2, 3, 4], default=5).astype(np.float64)
        return np.where(np.isfinite(c.q['top1_s'][:, ci, mi]) & np.isfinite(dy), kind, np.nan)

    def notes(self, values: CardValues) -> List[str]:
        return []


@register(METRICS, 'overlap')
class OverlapMetric(RunMetric):
    name: str = 'overlap'
    title: str = ('OVERLAP: the median of (score - mu) / (1 - mu) of the 25 lattice tiles round the nearest position (right turn), by how much each '
                  'overlaps the query (`overlap`, the turn left out): the bands >= 0.75, 0.5-0.75, 0.25-0.5, 0-0.25 and no overlap (0)')

    def rows(self, values: CardValues) -> pd.DataFrame:
        out: List[CardRowValue] = []
        c: CardCells
        mi: int
        ci: int
        cond: str
        for c in values.cells:
            nb: np.ndarray = c.f.values[..., CARD_NB0:CARD_NB0 + CARD_N_NEAR].astype(np.float64)               # [P, C, M, 25]
            for mi in range(len(c.f.measures)):
                for ci, cond in enumerate(c.f.sources):
                    mu: np.ndarray = c.q['mu'][:, ci, mi][:, None]
                    norm: np.ndarray = (nb[:, ci, mi, :] - mu) / np.maximum(1.0 - mu, 1e-9)
                    ov: np.ndarray = overlap(c.nb_dy, c.nb_dx, c.scale[:, ci][:, None])                         # [P, 25]
                    cols: List[Tuple[str, float]] = [(name, nan_median(norm[(ov >= lo) & (ov < hi)])) for name, lo, hi in NB_BANDS]
                    cols.append(('0', nan_median(norm[ov == 0])))
                    if np.isfinite(c.q['rank_lat'][:, ci, mi]).any():
                        card_row(out, c, mi, cond, cols)
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        return []


@register(METRICS, 'source')
class SourceMetric(RunMetric):
    name: str = 'source'
    title: str = ('SOURCE: r = the cross-domain cost of a source (the median over places of e(scan, c0) - e(twin:<s>, c0), factor 3) over the same cost of '
                  'fm:gigapath-cls; GAP (a CoAE feature) = the mean r of the sources it was not trained on less that of the ones it was (`info[sims]`); '
                  'n/a where the places have no twin: condition')
    REFERENCE: str = 'fm:gigapath-cls'

    @staticmethod
    def cost(c: CardCells, mi: int, cond: str) -> np.float64:
        return np.float64(nan_median(c.v('scan', 'e_c0', mi) - c.v(cond, 'e_c0', mi)))       # a numpy float: a zero cost divides to inf, not an error

    def rows(self, values: CardValues) -> pd.DataFrame:
        return values.memo('source', lambda: self.make_rows(values))

    def make_rows(self, values: CardValues) -> pd.DataFrame:
        out: List[CardRowValue] = []
        base: Optional[CardCells] = next((c for c in values.cells if c.f.name == self.REFERENCE), None)
        c: CardCells
        mi: int
        for c in values.cells:
            twins: List[str] = [s for s in c.f.sources if s.startswith('twin:')]
            if base is None or not twins:
                continue
            for mi in range(len(c.f.measures)):
                r: Dict[str, float] = {s: self.cost(c, mi, s) / self.cost(base, 0, s) for s in twins}
                card_row(out, c, mi, 'r', list(r.items()))
                seen: List[float] = [v for s, v in r.items() if s[len('twin:'):] in c.f.info.get('sims', [])]
                new: List[float] = [v for s, v in r.items() if s[len('twin:'):] not in c.f.info.get('sims', [])]
                if 'sims' in c.f.info and seen and new:
                    card_row(out, c, mi, 'GAP', [('GAP', float(np.mean(new) - np.mean(seen)))])
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        return [] if len(self.rows(values)) else ['n/a: no twin: condition (or no fm:gigapath-cls file) in this directory']
