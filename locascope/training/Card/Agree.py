"""The card's fixed checks against M-tile and the other card (`agree`; CoAE.Q11): A sampling and B additivity on `realphoto`; B, C the probe and D the
simulation on `dense`. The rules are written here; nothing is tuned after a look. The reference numbers (M-tile, M-realtest) are a tsv the driver names
(`CardConfig.card_reference`); the realphoto card check D compares with is the realphoto cells of the same cache (`CardRun.cache_job`)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.paths import job_name
from locascope.training.Card.CardConfig import CARD_RUNS, CardRun, need_path
from locascope.training.Card.Factors import CardCells, CardValues, hit_of, nan_mean, nan_median, spearman
from locascope.training.Card.FactorRows import ROW_CARDS, ROWS, CardRow, FactorsMetric, applicable
from locascope.training.Card.FeatureFm import FM_MEASURE
from locascope.training.Card.Files import PLACES_KEY, FeatureTable, Gathered, gather
from locascope.training.Card.Metrics import METRICS, ROW_COLUMNS, CardRowValue, RunMetric, cells_of
from locascope.training.Card.Registry import SOURCES, register
from locascope.training.Card.Schedule import CardSchedule

AgreeResult = Tuple[List[CardRowValue], List[str]]


def sentinel_of(dirname: str, usage: str) -> Tuple[str, str]:
    """(feature, measure) of a CoAE run's usage as `CoaeFeature` names them."""
    return f'coae:{dirname}:{usage}', f'CoAE {dirname} {usage} cosine'


RP3: str = 'large-mix-vref'
RN3: str = 'large-mix-vref-nce'
XV2: str = 'large-mix-vref-sims-bench+bench-real-vnceonly'
GIGA: Tuple[str, str] = ('fm:gigapath-cls', FM_MEASURE['gigapath-cls'])
UNI2: Tuple[str, str] = ('fm:uni2-cls_avg', 'FM uni2 cls_avg cosine')
LOCAL_PHASE: Tuple[str, str] = ('phase:lp', 'local phase map, shift searched')
SENTINELS: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (        # (lower, higher): the nine pairs of CoAE.Q11 whose real difference is >= 0.10
    (sentinel_of(XV2, 'cls'), sentinel_of(RP3, 'head')), (sentinel_of(XV2, 'cls'), sentinel_of(RN3, 'head')), (sentinel_of(XV2, 'cls'), sentinel_of(XV2, 'latent4')),
    (GIGA, UNI2), (GIGA, sentinel_of(RP3, 'head')), (sentinel_of(RP3, 'latent'), sentinel_of(RP3, 'latent4')), (sentinel_of(RP3, 'latent'), sentinel_of(XV2, 'latent')),
    (sentinel_of(RP3, 'head'), sentinel_of(RP3, 'fm_head')), (UNI2, LOCAL_PHASE))
GATE_SAMPLING: float = 0.02                  # check A: |R@100 of the card - R@100 of M-tile| at most this
GATE_PREDICT_R: float = 0.05                 # check B: |R_hat - R| at most this ...
GATE_PREDICT_I: float = 0.3                  # ... and |median I| at most this (sd)
GATE_RHO: Tuple[float, float] = (0.8, 0.6)   # check C: Spearman rho of the probe against M-tile: consistent from, within a family from
GATE_ROWS: int = 12                          # check C: fewer reference rows than this: not enough
GATE_ORDER: float = 0.05                     # check C: the local phase map's probe at least every other M-realtest row's less this
GATE_SIM: Tuple[float, float] = (0.25, 0.25)  # check D: accurate when |sim - real| <= max(first, second x |real|)
MAIN_COLUMN: Dict[str, str] = {'level': 'p50', 'cost': 'd_e'}      # the column of a recipe row that check D compares


def card_reference(path: Optional[Path]) -> pd.DataFrame:
    """The reference tsv: feature, measure, family, mtile_r100, mtile_z, mtile_spread, realtest (blank = not measured)."""
    return pd.read_csv(need_path(path, 'the reference numbers (card_reference)'), sep='\t')


def check_sampling(values: CardValues, run: CardRun) -> AgreeResult:
    """A, sampling (realphoto): the card's R@100 of `raw` (rank_lat) against M-tile's raw R@100 of the same feature, the same queries."""
    rows: List[CardRowValue] = []
    lines: List[str] = [f'A sampling (the card\'s gallery is 1/8 of a large region): R@100 of raw against M-tile\'s, |d| <= {GATE_SAMPLING}']
    r: Any
    for r in card_reference(run.card.card_reference).itertuples():
        held: Optional[Tuple[CardCells, int]] = values.by_key.get((r.feature, r.measure))
        if held is None or np.isnan(r.mtile_r100) or 'raw' not in held[0].f.sources:
            continue
        c: CardCells
        mi: int
        c, mi = held
        got: float = nan_mean(hit_of(c.v('raw', 'rank_lat', mi), 100))
        d: float = got - float(r.mtile_r100)
        rows.append((r.feature, r.measure, 'A sampling', 'diff', d))
        lines.append(f'  {r.feature:<62}{r.measure:<40} card {got:.3f}  M-tile {r.mtile_r100:.3f}  d {d:+.3f}  '
                     + ('ok' if abs(d) <= GATE_SAMPLING else 'the 1/8 gallery is not enough for this feature'))
    return rows, lines


def check_additivity(values: CardValues, run: CardRun) -> AgreeResult:
    """B, additivity (both sources): per feature and prediction row, 'additive' when |R_hat - R| <= GATE_PREDICT_R and |median I| <= GATE_PREDICT_I."""
    rows: List[CardRowValue] = []
    lines: List[str] = [f'B additivity: |R_hat - R| <= {GATE_PREDICT_R} and |median I| <= {GATE_PREDICT_I} sd']
    recipe: List[CardRow] = [r for r in ROW_CARDS[run.recipe](run) if r.kind == 'predict']
    c: CardCells
    mi: int
    m: str
    row: CardRow
    for c in values.cells:
        for mi, m in enumerate(c.f.measures):
            for row in recipe:
                if not applicable(c, row):
                    continue
                got: Dict[str, float] = dict(ROWS['predict'](c, row, mi)[''])
                ok: bool = abs(got['R_hat'] - got['R']) <= GATE_PREDICT_R and abs(got['I p50']) <= GATE_PREDICT_I
                rows += [(c.f.name, m, row.label, k, v) for k, v in got.items()]
                lines.append(f'  {c.f.name:<62}{m:<40}{row.label[:30]:<32} R {got["R"]:.3f}  R_hat {got["R_hat"]:.3f}  I {got["I p50"]:+.2f}  '
                             + ('additive' if ok else 'interaction'))
    return rows, lines


def probe_value(c: CardCells, mi: int, conclusion: Tuple[str, ...]) -> float:
    """The probe of a feature: the mean over `conclusion` of R@100 of `both:<s>` (rank_best)."""
    return float(np.mean([nan_mean(hit_of(c.v(f'both:{s}', 'rank_best', mi), 100)) for s in conclusion]))


def check_probe(values: CardValues, run: CardRun) -> AgreeResult:
    """C, the probe (dense): the probe against M-tile's R@100 over the reference rows (Spearman rho), the spread of scan against M-tile's, the nine
    sentinel pairs (an inversion = probe(lower) >= probe(higher)), the M-realtest order (gigapath cls the lowest, the local phase map at least every
    other row's less GATE_ORDER); the verdict consistent / within family / not usable / not enough rows."""
    ref: pd.DataFrame = card_reference(run.card.card_reference)
    conclusion: Tuple[str, ...] = run.dense.conclusion
    probe: Dict[Tuple[str, str], float] = {k: probe_value(c, mi, conclusion) for k, (c, mi) in values.by_key.items()}
    rows: List[CardRowValue] = [(k[0], k[1], 'C probe', 'probe', v) for k, v in probe.items()]
    family: Dict[Tuple[str, str], str] = {(r.feature, r.measure): str(r.family) for r in ref.itertuples()}
    have: pd.DataFrame = ref[[(r.feature, r.measure) in probe for r in ref.itertuples()]]
    ranked: pd.DataFrame = have[have['mtile_r100'].notna()]
    spreaded: pd.DataFrame = have[have['mtile_spread'].notna()]
    rho_rank: float = spearman(np.array([probe[(r.feature, r.measure)] for r in ranked.itertuples()]), ranked['mtile_r100'].to_numpy()) if len(ranked) >= 3 else float('nan')
    rho_spread: float = (spearman(np.array([nan_median(values.by_key[(r.feature, r.measure)][0].v('scan', 'spread', values.by_key[(r.feature, r.measure)][1]))
                                            for r in spreaded.itertuples()]), spreaded['mtile_spread'].to_numpy()) if len(spreaded) >= 3 else float('nan'))
    inversions: List[Tuple[Tuple[str, str], Tuple[str, str]]] = [(lo, hi) for lo, hi in SENTINELS if lo in probe and hi in probe and probe[lo] >= probe[hi]]
    across: bool = all(family.get(lo, '') != family.get(hi, '') for lo, hi in inversions)
    real: pd.DataFrame = have[have['realtest'].notna()]
    tested: Dict[Tuple[str, str], float] = {(r.feature, r.measure): probe[(r.feature, r.measure)] for r in real.itertuples()}
    order: bool = bool(tested) and GIGA in tested and LOCAL_PHASE in tested and tested[GIGA] == min(tested.values()) \
        and tested[LOCAL_PHASE] >= max(v for k, v in tested.items() if k != LOCAL_PHASE) - GATE_ORDER
    verdict: str = ('not enough rows' if len(ranked) < GATE_ROWS else
                    'consistent' if rho_rank >= GATE_RHO[0] and not inversions and order else
                    'within family' if rho_rank >= GATE_RHO[1] and len(inversions) <= 2 and across else 'not usable')
    rows += [('*', '*', 'C probe', 'rho_rank', rho_rank), ('*', '*', 'C probe', 'rho_spread', rho_spread), ('*', '*', 'C probe', 'inversions', float(len(inversions)))]
    lines: List[str] = ['C probe (dense): mean R@100 of both:<s> over ' + ', '.join(conclusion) + f' (rank_best) against M-tile\'s R@100 and the sentinel pairs; {len(ranked)} reference rows',
                        f'  Spearman rho (probe, M-tile R@100) {rho_rank:.3f}; rho (spread of scan, M-tile spread) {rho_spread:.3f} ({len(spreaded)} rows)',
                        f'  sentinel inversions {len(inversions)} of {len(SENTINELS)} (a pair with a feature not measured here counts as no inversion): '
                        + '; '.join(f'{lo[0]} {lo[1]} >= {hi[0]} {hi[1]}' for lo, hi in inversions),
                        f'  M-realtest order (gigapath cls the lowest, local phase map within {GATE_ORDER} of the highest): {"holds" if order else "does not hold"} ({len(tested)} rows)',
                        f'  verdict: {verdict}']
    return rows, lines


def check_simulation(values: CardValues, run: CardRun) -> AgreeResult:
    """D, the simulation, a factor (dense): the median of each paired recipe row against the same feature's in the realphoto card
    (the `realphoto` recipe's cells of the same cache, every one of them, the same features); d = sim - real; 'accurate' when |d| <= max(GATE_SIM[0],
    GATE_SIM[1] x |real|), 'underestimates' when sim is lower beyond that, else 'overestimates'. Printed, not tuned."""
    job: str = run.cache_job or job_name('Card')
    lines: List[str] = ['D the simulation, a factor: dense against the realphoto card (d = sim - real; accurate when |d| <= max(' f'{GATE_SIM[0]}, {GATE_SIM[1]} x |real|))']
    sibling: CardRun = replace(CARD_RUNS['realphoto'], features=run.features, cache_job=run.cache_job, photos=run.photos, card=run.card)
    got: Gathered = gather(sibling, SOURCES['realphoto'](torch.device('cpu'), sibling), job)           # the realphoto source reads no pixel and holds no model: no device
    complete: List[FeatureTable] = [f for f in got.features if f.complete]
    if not complete:
        return [], lines + [f'  n/a: no complete realphoto feature in the cache of {job} (cells without places: {got.missing[PLACES_KEY]})']
    real_values: CardValues = CardValues(got, 'realphoto', complete, CardSchedule(run.card), run.card.boot)
    factors: FactorsMetric = FactorsMetric(run)
    real_tab: Dict[Tuple[str, str, str], Dict[str, float]] = cells_of(factors.rows_of(real_values, 'realphoto'))
    sim_tab: Dict[Tuple[str, str, str], Dict[str, float]] = cells_of(factors.rows_of(values, run.recipe))
    real_row: Dict[str, CardRow] = {r.pair: r for r in ROW_CARDS['realphoto'](run) if r.pair}
    rows: List[CardRowValue] = []
    sim_row: CardRow
    for sim_row in (r for r in ROW_CARDS[run.recipe](run) if r.pair in real_row):
        col: str = MAIN_COLUMN[sim_row.kind]
        feature: str
        m: str
        label: str
        cols: Dict[str, float]
        for (feature, m, label), cols in sim_tab.items():
            if label != sim_row.label or col not in cols:
                continue
            real: float = real_tab.get((feature, m, real_row[sim_row.pair].label), {}).get(col, float('nan'))
            if np.isnan(real) or np.isnan(cols[col]):
                continue
            d: float = cols[col] - real
            ok: bool = abs(d) <= max(GATE_SIM[0], GATE_SIM[1] * abs(real))
            rows.append((feature, m, sim_row.label, 'D diff', d))
            lines.append(f'  {feature:<62}{label[:44]:<46} sim {cols[col]:+.2f}  real {real:+.2f}  d {d:+.2f}  ' + ('accurate' if ok else 'underestimates' if d < 0 else 'overestimates'))
    return rows, lines


AGREE_CHECKS: Dict[str, Tuple[Callable[[CardValues, CardRun], AgreeResult], ...]] = {'realphoto': (check_sampling, check_additivity),
                                                                                    'dense': (check_additivity, check_probe, check_simulation)}


@register(METRICS, 'agree')
class AgreeMetric(RunMetric):
    name: str = 'agree'
    title: str = ('AGREE: the fixed checks of CoAE.Q11 against the reference tsv (M-tile and M-realtest) and the other card (the rules are written in the '
                  'code; nothing is tuned after a look): A sampling and B additivity on realphoto; B, C the probe and D the simulation on dense')

    def checks(self, values: CardValues) -> AgreeResult:
        def make() -> AgreeResult:
            rows: List[CardRowValue] = []
            lines: List[str] = []
            check: Callable[[CardValues, CardRun], AgreeResult]
            for check in AGREE_CHECKS[self.run.recipe]:
                got: AgreeResult = check(values, self.run)
                rows += got[0]
                lines += got[1] + ['']
            return rows, lines
        return values.memo('agree', make)

    def rows(self, values: CardValues) -> pd.DataFrame:
        return pd.DataFrame(self.checks(values)[0], columns=ROW_COLUMNS)

    def notes(self, values: CardValues) -> List[str]:
        return self.checks(values)[1]
