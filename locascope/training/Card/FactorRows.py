"""The card's factors: the rows of a recipe (`CardRow`: a condition and a quantity, or a step between two states), the row kinds (`ROWS`: level, cost,
actual, predict, window), the recipe of each card (`ROW_CARDS`: `realphoto`, `dense`) and the metric `factors` that fills them in for every feature.
The factors are those of CoAE.Q11: 1 distinctness, 2 tail, 3 cross-domain, 4 shift, 5 scale and turn, 6 window."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from locascope.training.Card.CardConfig import CardRun
from locascope.training.Card.Factors import CardCells, CardValues, nan_mean, nan_median, pct, spearman
from locascope.training.Card.Metrics import METRICS, ROW_COLUMNS, CardRowValue, RunMetric, card_row
from locascope.training.Card.Registry import register


@dataclass(frozen=True)
class Ref:
    cond: str                      # a condition of the card source
    key: str                       # a level row: the quantity ('z_c0', 'e_c0', 't'); a step or an actual row: the position ('c0', 'r16', 'lat')


@dataclass(frozen=True)
class Step:
    a: Ref                         # the state before ...
    b: Ref                         # ... and after: its cost d_e = e(a) - e(b) = d_z + d_t, d_z = z(a) - z(b), d_t = t(b) - t(a)


@dataclass(frozen=True)
class CardRow:
    kind: str                      # a key of ROWS
    label: str
    refs: Tuple[Ref, ...] = ()
    steps: Tuple[Step, ...] = ()
    pair: str = ''                 # the same factor in the other place source's recipe (check D)


RowFn = Callable[[CardCells, CardRow, int], Dict[str, List[Tuple[str, float]]]]
ROWS: Dict[str, RowFn] = {}                                            # a recipe row's kind -> {label suffix: columns}
ROW_CARDS: Dict[str, Callable[[CardRun], List[CardRow]]] = {}        # a recipe -> its card


def applicable(c: CardCells, row: CardRow) -> bool:
    """Every condition the row names is one of the file's."""
    return all(r.cond in c.f.sources for r in row.refs) and all(s.a.cond in c.f.sources and s.b.cond in c.f.sources for s in row.steps)


def step_delta(c: CardCells, st: Step, mi: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(d_e, d_z, d_t) of a step, each [P]."""
    return (c.v(st.a.cond, f'e_{st.a.key}', mi) - c.v(st.b.cond, f'e_{st.b.key}', mi), c.v(st.a.cond, f'z_{st.a.key}', mi) - c.v(st.b.cond, f'z_{st.b.key}', mi),
            c.v(st.b.cond, 't', mi) - c.v(st.a.cond, 't', mi))


def share_above_zero(x: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(x), np.nan, (x > 0).astype(np.float64))


@register(ROWS, 'level')
def level_row(c: CardCells, row: CardRow, mi: int) -> Dict[str, List[Tuple[str, float]]]:
    x: np.ndarray = c.v(row.refs[0].cond, row.refs[0].key, mi)
    p: List[float] = pct(x, (10, 50, 90))
    return {'': [('n', float(np.isfinite(x).sum())), ('p10', p[0]), ('p50', p[1]), ('p90', p[2])]}


@register(ROWS, 'cost')
def cost_row(c: CardCells, row: CardRow, mi: int) -> Dict[str, List[Tuple[str, float]]]:
    de: np.ndarray
    dz: np.ndarray
    dt: np.ndarray
    de, dz, dt = step_delta(c, row.steps[0], mi)
    lo: float
    hi: float
    lo, hi = c.boot.interval(de, nan_median)
    return {'': [('n', float(np.isfinite(de).sum())), ('d_e', nan_median(de)), ('lo', lo), ('hi', hi), ('d_z', nan_median(dz)), ('d_t', nan_median(dt))]}


@register(ROWS, 'actual')
def actual_row(c: CardCells, row: CardRow, mi: int) -> Dict[str, List[Tuple[str, float]]]:
    """e of the actual condition at the nearest lattice tile, and R = the share of places with e > 0 (= R@100 of the condition)."""
    e: np.ndarray = c.v(row.refs[0].cond, f'e_{row.refs[0].key}', mi)
    hit: np.ndarray = share_above_zero(e)
    lo: float
    hi: float
    lo, hi = c.boot.interval(hit, nan_mean)
    return {'': [('n', float(np.isfinite(e).sum())), ('e median', nan_median(e)), ('R', nan_mean(hit)), ('R lo', lo), ('R hi', hi)]}


@register(ROWS, 'predict')
def predict_row(c: CardCells, row: CardRow, mi: int) -> Dict[str, List[Tuple[str, float]]]:
    """The additive prediction: e_hat = e(pre) - the sum of the steps' costs; R_hat = the share with e_hat > 0 against R of the actual condition;
    the interaction I = e_hat - e(actual). refs = (the actual condition's position, the state the steps start from)."""
    actual: np.ndarray = c.v(row.refs[0].cond, f'e_{row.refs[0].key}', mi)
    pre: np.ndarray = c.v(row.refs[1].cond, f'e_{row.refs[1].key}', mi)
    e_hat: np.ndarray = pre - sum(step_delta(c, st, mi)[0] for st in row.steps)
    inter: np.ndarray = e_hat - actual
    p: List[float] = pct(inter, (25, 50, 75))
    return {'': [('n', float(np.isfinite(inter).sum())), ('R', nan_mean(share_above_zero(actual))), ('R_hat', nan_mean(share_above_zero(e_hat))),
                 ('I p25', p[0]), ('I p50', p[1]), ('I p75', p[2])]}


@register(ROWS, 'window')
def window_row(c: CardCells, row: CardRow, mi: int) -> Dict[str, List[Tuple[str, float]]]:
    """The window aggregation (factor 6): the places of a window that has two, their e at the actual condition: the Spearman rank correlation, and
    the shares of windows with both / one / none within the top 100 against what independent places of the same rate would give."""
    e: np.ndarray = c.v(row.refs[0].cond, f'e_{row.refs[0].key}', mi)
    by: Dict[str, List[int]] = {}
    i: int
    w: str
    for i, w in enumerate(c.window):
        if w and np.isfinite(e[i]):
            by.setdefault(str(w), []).append(i)
    pairs: List[List[int]] = [ix for ix in by.values() if len(ix) == 2]
    if len(pairs) < 3:
        return {'': [('n pairs', float(len(pairs)))]}
    a: np.ndarray = np.array([e[ix[0]] for ix in pairs])
    b: np.ndarray = np.array([e[ix[1]] for ix in pairs])
    ha: np.ndarray = a > 0
    hb: np.ndarray = b > 0
    p: float = float((ha.mean() + hb.mean()) / 2)
    return {'': [('n pairs', float(len(pairs))), ('rho', spearman(a, b))],
            ' share': [('both', float((ha & hb).mean())), ('one', float((ha ^ hb).mean())), ('none', float((~ha & ~hb).mean()))],
            ' independent': [('both', p * p), ('one', 2 * p * (1 - p)), ('none', (1 - p) ** 2)]}


@register(ROW_CARDS, 'realphoto')
def recipe_realphoto(run: CardRun) -> List[CardRow]:
    """The card of the real photo tiles (`realphoto`): the factors of CoAE.Q11 against the conditions of `RealPhotoSource`."""
    sc: str = 'scan'
    h: str = 'H'
    own_scale: Step = Step(Ref(h, 'c0'), Ref('Hs', 'c0'))
    own_turn: Step = Step(Ref(h, 'c0'), Ref('Ha', 'c0'))
    rows: List[CardRow] = [CardRow('level', '1 distinctness: z(scan, c0)', (Ref(sc, 'z_c0'),), pair='z0'),
                           CardRow('level', '1 distinctness: e(scan, c0)', (Ref(sc, 'e_c0'),)),
                           CardRow('level', '2 tail: t(scan)', (Ref(sc, 't'),), pair='t0'), CardRow('level', '2 tail: t(H)', (Ref(h, 't'),)),
                           CardRow('level', '2 tail: t(raw)', (Ref('raw', 't'),)),
                           CardRow('cost', '3 domain: scan c0 -> H c0', steps=(Step(Ref(sc, 'c0'), Ref(h, 'c0')),), pair='domain')]
    rows += [CardRow('cost', f'4 shift: H c0 -> H r{r}', steps=(Step(Ref(h, 'c0'), Ref(h, f'r{r}')),), pair=f'shift{r}') for r in run.card.radii]
    rows.append(CardRow('cost', '4 shift: H c0 -> H lat', steps=(Step(Ref(h, 'c0'), Ref(h, 'lat')),), pair='shiftlat'))
    rows += [CardRow('cost', f'5 scale: H c0 -> Hx{f:.2f} c0', steps=(Step(Ref(h, 'c0'), Ref(f'Hx{f:.2f}', 'c0')),), pair=f'scale{f:.2f}') for f in run.card.scales]
    rows.append(CardRow('cost', '5 scale, the photo\'s own: H c0 -> Hs c0', steps=(own_scale,)))
    rows += [CardRow('cost', f'5 turn: H c0 -> Hr{d:+d} c0', steps=(Step(Ref(h, 'c0'), Ref(f'Hr{d:+d}', 'c0')),), pair=f'turn{d:+d}') for d in run.card.turns]
    rows.append(CardRow('cost', '5 turn, the photo\'s own: H c0 -> Ha c0', steps=(own_turn,)))
    rows += [CardRow('actual', 'actual: e(raw, lat)', (Ref('raw', 'lat'),)),
             CardRow('predict', 'additive: e(H, lat) less own scale and turn', (Ref('raw', 'lat'), Ref(h, 'lat')), (own_scale, own_turn)),
             CardRow('window', '6 window: e(raw, lat)', (Ref('raw', 'lat'),))]
    return rows


@register(ROW_CARDS, 'dense')
def recipe_dense(run: CardRun) -> List[CardRow]:
    """The card of the simulated queries (`dense`): the same factors against the conditions of `DenseSource` (a row a source where it differs)."""
    sc: str = 'scan'
    base: str = f'twin:{run.dense.grid_base}'
    rows: List[CardRow] = [CardRow('level', '1 distinctness: z(scan, c0)', (Ref(sc, 'z_c0'),), pair='z0'),
                           CardRow('level', '1 distinctness: e(scan, c0)', (Ref(sc, 'e_c0'),)),
                           CardRow('level', '2 tail: t(scan)', (Ref(sc, 't'),), pair='t0')]
    rows += [CardRow('level', f'2 tail: t({k}:{s})', (Ref(f'{k}:{s}', 't'),)) for s in run.dense.sims for k in ('twin', 'both')]
    rows += [CardRow('cost', f'3 domain: scan c0 -> twin:{s} c0', steps=(Step(Ref(sc, 'c0'), Ref(f'twin:{s}', 'c0')),), pair='domain') for s in run.dense.sims]
    rows += [CardRow('cost', f'4 shift: {base} c0 -> r{r}', steps=(Step(Ref(base, 'c0'), Ref(base, f'r{r}')),), pair=f'shift{r}') for r in run.card.radii]
    rows.append(CardRow('cost', f'4 shift: {base} c0 -> lat', steps=(Step(Ref(base, 'c0'), Ref(base, 'lat')),), pair='shiftlat'))
    rows += [CardRow('cost', f'5 scale: {base} c0 -> x{f:.2f} c0', steps=(Step(Ref(base, 'c0'), Ref(f'x{f:.2f}', 'c0')),), pair=f'scale{f:.2f}') for f in run.card.scales]
    rows += [CardRow('cost', f'5 turn: {base} c0 -> r{d:+d} c0', steps=(Step(Ref(base, 'c0'), Ref(f'r{d:+d}', 'c0')),), pair=f'turn{d:+d}') for d in run.card.turns]
    s: str
    for s in run.dense.conclusion:
        own: Tuple[Step, ...] = tuple(Step(Ref(f'twin:{s}', 'c0'), Ref(f'{k}:{s}', 'c0')) for k in ('scale', 'turn', 'lens'))
        rows += [CardRow('cost', f'5 {k}, the window\'s own ({s}): twin c0 -> {k} c0', steps=(st,)) for k, st in zip(('scale', 'turn', 'lens'), own)]
        rows += [CardRow('actual', f'actual ({s}): e(both, lat)', (Ref(f'both:{s}', 'lat'),)),
                 CardRow('predict', f'additive ({s}): e(twin, lat) less own scale, turn, lens', (Ref(f'both:{s}', 'lat'), Ref(f'twin:{s}', 'lat')), own),
                 CardRow('window', f'6 window ({s}): e(both, lat)', (Ref(f'both:{s}', 'lat'),))]
    return rows


@register(METRICS, 'factors')
class FactorsMetric(RunMetric):
    name: str = 'factors'
    title: str = ('FACTORS: the card of each feature. 1 distinctness (z, e at the place against scan queries), 2 tail (t: the distractor at rank 100 in sd), '
                  '3 cross-domain, 4 shift, 5 scale and turn: the cost of a step d_e = e(before) - e(after) = d_z + d_t (d_t = t(after) - t(before)), the median '
                  'over the places that have both conditions with its 95 % interval; actual = e and R (R@100) of the actual condition; additive = the prediction '
                  'R_hat and the interaction I = e_hat - e(actual); 6 window = the two places of a window: rank correlation of e, and the shares with both / one / '
                  'none within the top 100 against independent places')

    def rows(self, values: CardValues) -> pd.DataFrame:
        return self.rows_of(values, self.run.recipe)

    def rows_of(self, values: CardValues, recipe_name: str) -> pd.DataFrame:
        """The factor rows of `values` by the recipe `recipe_name` (the run's own, or another card's: check D reads the realphoto card)."""
        out: List[CardRowValue] = []
        recipe: List[CardRow] = ROW_CARDS[recipe_name](self.run)
        c: CardCells
        mi: int
        row: CardRow
        suffix: str
        cols: List[Tuple[str, float]]
        for c in values.cells:
            for mi in range(len(c.f.measures)):
                for row in recipe:
                    if not applicable(c, row):
                        continue
                    for suffix, cols in ROWS[row.kind](c, row, mi).items():
                        card_row(out, c, mi, row.label + suffix, cols)
        return pd.DataFrame(out, columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        return []
