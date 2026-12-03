"""D_coae -- step D, the CoAE check: do the CoAE features get invariance from P and discrimination from contrast? Every report of the folders D/ (common/layout.py).
D1 (`D1_zplane`, `zplane`): the z plane of the variants (uni2, xP2, xV, RP2, RV2, RPV2: `coae_factors.VARIANTS`) on `tile256`, x = z of wsi:raw, y = z of the photo, with the
gap plane tables (D2's "why").
D2 (`D2_transfer`, `transfer`): what P and V of a CoAE feature do for slidewin (not trained) and WinViT (trained on simulations) on `fov`: the card against the pipeline (F1),
the pipeline's contrasts (L1), the card's transfer contrasts (L2), the verdict; the shift curves (`shift_hit30_realistic.png`). Its features: uni2, xV, xP2,
RPV2 (`coae_factors.FEATURES`), each under slidewin and WinViT vit1024.
D3 (`D3_offset`, `offset_coae`, report only, not in `all`; never `score` it): the offset curves of C5 (`common/offset.py`) for uni2, xV, xP2, RPV2 (the tile specs of
`coae_factors.VARIANTS`, one cosine each), from the `tile256` score files D1 wrote.

    python -m ExpAndVisualization.domaingap_analysis.D_coae <score|report> [zplane|transfer|offset_coae|all] [resume|fresh] [k/n]
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import Boot                                                      # noqa: E402
from ExpAndVisualization.core.card.cells import row_id                                                    # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, contrast_label, counts_columns, lookup, strata, table   # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                 # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec                                                    # noqa: E402
from ExpAndVisualization.core.paths import EVALSET_ROOT                                                   # noqa: E402
from ExpAndVisualization.core.screening import DEFAULT_S1, entry_names                                       # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, run_named                        # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.coae_factors import (EVALSET, FEATURES, FOV_FEATURES, GAIN_PAIRS, P_ONLY, SOURCES, UNSEEN, VARIANTS, WITH_P,   # noqa: E402
                                                                        WITH_V, WITHOUT_P, Feature)
from ExpAndVisualization.domaingap_analysis.common.figures import GAIN_YLIM, gain_tables                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.offset import offset_experiment                        # noqa: E402  (the import registers the `offset` figure)
from ExpAndVisualization.domaingap_analysis.common.outside import (GAP_EVALSET, GAP_SOURCES, SEARCHED, gap_rule_lower, gap_tables, gap_verdict, z_plane_figures)   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.pipeline_ranks import JOB, LIST_LEN, photo_ranks        # noqa: E402

TRANSFER_CLAIM: str = """D2_transfer -- what P and V of a CoAE feature do for the searches that sit on it: slidewin (not trained) and WinViT (trained on simulations).

CONTEXT. Observation (story02, whose WinViT is not the one of this experiment): the P-only CoAE feature xP2 is low under slidewin (70.4 %) and high under that WinViT (98.9 %); the
V-only xV (xV2.weightV1) is good under slidewin (94.5 %) and lower under that WinViT (86.2 %); RPV2 (P and V): 98.3 under slidewin, 95.3 under that WinViT; uni2 itself: 97.2 under
slidewin, 90.2 under that WinViT. Step 0 of the chain: a WinViT trained on simulations loses on real photos. D2 is the join of the side branch (the invariance has to come from
the signal) and the main line (CoAE): its result is the explanation of main line M4, and a check that the card counts what the pipeline counts.

1. CLAIM. (a) For a scorer that is not trained (slidewin), a CoAE feature needs a discriminating term (V; or N) to be good: P alone is not enough. (b) P lets a scorer trained
   contrastively on simulations (WinViT, InfoNCE) keep its effect across the real domain gap: on a feature with P it falls little from the simulated to the real photos, on a
   feature without P it falls.
   FEATURES (below) is the factor table, the 2 x 2 of P and V: uni2 (neither), xV (V only), xP2 (P only), RPV2 (P and V), each under slidewin and under WinViT vit1024 (user
   2026-12-03). RPV2 was moved out of this table and put back on 2026-12-03, after D1's and B2's numbers had been seen. (a) is each feature with V (xV, RPV2) against the P-only
   xP2 under slidewin; (b) is each feature with P (xP2, RPV2) against each without P (uni2, xV). N (RN3) is not tested: the cache has no
   `Uni2CoAE+RN3:SlidingWindow::cls-edge1024+mean` entry (only latent-map-move96, a different usage) and no WinViT of it.
2. THE TESTS THAT CAN FAIL (these rules were REWRITTEN 2026-12-03, AFTER B2's whole-pipeline numbers of uni2, xV and xP2 had been seen, and with the story02 screening numbers of
   RPV2 known (slidewin 98.3, that screening's WinViT 95.3): they are not blind tests; the measures are hit100_lattice and hit300_lattice of `realistic`, both must be above 0 with
   an interval above 0; hard and easy apart, both must pass for `holds`).
   F1  (first) the card against the pipeline, on the same photos and the same K (30, 100, 300): the pipeline's stage 2 rank of the truth comes from the cached lists of ExpRealTest
       (`pipeline_ranks.py`: the first candidate within 256 px of the photo's place, any turn). Table `card_vs_pipeline`, `f1_pairs`, `f1_rules`:
       rule 1  per arm the pipeline's hit@300 interval meets [the card's lattice interval's lower end, the card's `near` interval's upper end];
       rule 2  for every pair of arms whose pipeline hit@300 difference interval excludes 0, the card's lattice difference has the same sign (every such pair);
       rule 3  per arm the Spearman rank correlation of the photos' -log10 ranks (the pipeline's, the card's `near`) has an interval above 0.
       all three: `card matches pipeline`; only rule 1 fails: `card ranks arms as the pipeline does, levels differ` (the card's differences are read, its levels are not); rule 2 or 3
       fails: `card does not match`: L2 is `undetermined` and the conclusion uses L1 alone ("across the gap" is then not shown).
   L1  the pipeline, real photos (ExpRealTest, 8 arms; paired by photo, intervals resampled by slide; the difference of `found` must have a lower end above 0):
       (a) each V feature against each P-only feature under slidewin (xV - xP2, RPV2 - xP2: 2 pairs); (b) each P feature against each feature without P under WinViT vit1024
       (xP2 - uni2, xP2 - xV, RPV2 - uni2, RPV2 - xV: 4 pairs); the pairs follow from FEATURES' P / V flags. L1 says the level on real photos; it cannot say "across the gap"
       (no simulated side).
   L2  the card (the same places as real photo and as three simulations): T_s(f) = y_s(f, photo:raw) - mean over the three unseen simulations of y_s(f, sim:invH), per photo;
       (b-L2) T_WV(P) - T_WV(not P), 4 pairs; (a-L2) y_SW(V, photo:raw) - y_SW(P only, photo:raw), 2 pairs. The WinViT level on the simulations is listed beside T (a variant
       whose WinViT is low on simulations has a small T for that reason). Read only when F1 is at least `levels differ`.
   The verdict line states each claim per stratum from L1 and L2.
3. CONTROLS. The three unseen simulations and `wsi:invH`; T does not go through slidewin (the first version's DiD used a slidewin baseline that collapses on `sim-ood-soft`); the same
   WinViT setting (vit1024, B2's) for all four features; (a) also at `wsi:invH` and the simulations (is the weakness there without a gap?);
   mechanism, not tested: the `margin` and `shift` tables. Every source is a turn source (the quarter turns of a window are candidates, as in the pipeline).
4. NOT SHOWN. Why P does it (CoAE is trained on the same simulations); N; one variant per factor cell, one training seed each; V's effect alone (neither pair of (a) differs in V
   only: xV differs from xP2 in P too, RPV2 in reconstruction (R) too); V and WinViT (no test of its own); whether CoAE's and WinViT's training slides overlap the evaluation slides
   (not checked); one microscope; photos inside the tissue. The rules are not blind (item 2).
5. IF IT DOES NOT HOLD. F1 fails: the card says nothing for the pipeline, the conclusion is L1 alone and A extended to these variants' simulated photos is the open cost. A claim
   holds in a stratum only if every one of its pairs passes. (b) fails in one of its four pairs: (b) does not hold there, the pairs that passed are observations. (a) fails in one of
   its two pairs: "P alone is enough or not depending on the feature it is compared with", (a) is a description; (b) and the main line stand. S_phasetiles' result (CoAE P + WinViT: found rate
   and speed) stays in every case; A, B, C are not affected."""

ZPLANE_CLAIM: str = """6. THE GAP PLANE (D2's "why"; `outside.py`, spec_fixes 14). CoAE xP2 is still outside the simulations on `effect` (the distance of the photo is divided by an unseen simulation's, and CoAE is
   trained to be invariant to simulations, so both shrink and the ratio stays); `consumed` is in the unit of the distance to the other places. Tables `gap_plane [turn-known]` (photo:H: a ceiling) and `gap_plane [realistic]` (photo:raw), read from the `tile256` score files, now for every variant of `coae_factors.VARIANTS` with uni2 cls_avg as the echo; figures `z_plane_H`, `z_plane_raw` (x = z of wsi:raw, y = z of the photo).
   Rule (hard and easy each): consumed(xP2) -
   consumed(uni2) and z_loss(xP2) - z_loss(uni2) (paired, 95 % intervals over slides) both with the upper end below 0 = holds; only the first = `consumed only` (the shift that carries no rank went,
   the positive's z did not: "the gap is smaller" is not written). x is reported, not in the rule. Written after xP2's consumed was seen: not a prediction. It does not replace (a), (b)."""

REAL: str = 'realistic'
KNOWN: str = 'turn-known'
MEASURE: str = 'window score'
STRATA: Tuple[str, ...] = ('hard', 'easy')
VERDICT_Y: Tuple[str, ...] = ('hit100_lattice', 'hit300_lattice')      # the measures of the rules: both must be above 0 with an interval above 0
PIPE_KS: Tuple[int, ...] = (30, 100, 300)
S3_PREFIX: str = 'cascade-list-nms-x4-seed-x2-sift-magsac-ncc-stop-'      # the stage 3 of `found` (the one of the story02 tables)


def row(feature: str, source: str) -> str:
    """The `feature|measure|source` row id of the card's tables."""
    return row_id(feature, MEASURE, source)


# ----------------------------------------------------------------------------------------------------------------------------------
# contrasts: a list of (row id, coefficient) is one `contrast` table
# ----------------------------------------------------------------------------------------------------------------------------------

Terms = List[Tuple[str, float]]


def at(spec: str, where: str) -> Terms:
    """y(spec) at `where`: a source, or `sims` = the mean over the three unseen simulations."""
    if where == 'sims':
        return [(row(spec, f'{d}:invH'), 1.0 / len(UNSEEN)) for d in UNSEEN]
    return [(row(spec, where), 1.0)]


def scaled(terms: Terms, c: float) -> Terms:
    return [(r, s * c) for r, s in terms]


def transfer(spec: str) -> Terms:
    """T(spec) = y(photo:raw) - the mean of y over the three unseen simulations."""
    return at(spec, 'photo:raw') + scaled(at(spec, 'sims'), -1.0)


def contrast_spec(terms: Terms) -> TableSpec:
    return TableSpec('contrast', REAL, pair=tuple(r for r, _ in terms), signs=tuple(s for _, s in terms))


def label_of(terms: Terms) -> str:
    return contrast_label([s for _, s in terms], [r for r, _ in terms])


def pairs_b() -> List[Tuple[str, Terms]]:
    """(b-L2): T_WV of each feature with P minus T_WV of each feature without P."""
    return [(f'{p.name} - {n.name}', transfer(p.wv) + scaled(transfer(n.wv), -1.0)) for p in WITH_P for n in WITHOUT_P]


def pooled_b() -> Terms:
    """The mean T_WV of the features with P minus that of the features without P (the effect size)."""
    return sum((scaled(transfer(p.wv), 1.0 / len(WITH_P)) for p in WITH_P), []) + sum((scaled(transfer(n.wv), -1.0 / len(WITHOUT_P)) for n in WITHOUT_P), [])


def pairs_a(where: str) -> List[Tuple[str, Terms]]:
    """(a-L2): y_SW of each feature with V minus y_SW of each P-only feature, at `where` (`photo:raw` is the test; `wsi:invH` and `sims` describe)."""
    return [(f'{v.name} - {p.name}', at(v.sw, where) + scaled(at(p.sw, where), -1.0)) for v in WITH_V for p in P_ONLY]


def contrast_tables() -> List[TableSpec]:
    out: List[TableSpec] = [contrast_spec(transfer(f.sw)) for f in FEATURES.values()] + [contrast_spec(transfer(f.wv)) for f in FEATURES.values()]
    out += [contrast_spec(t) for _, t in pairs_b()] + [contrast_spec(pooled_b())]
    where: str
    for where in ('photo:raw', 'wsi:invH', 'sims'):
        out += [contrast_spec(t) for _, t in pairs_a(where)]
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# the pipeline side: stage 2 ranks of the real photos from ExpRealTest
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    """One arm of the screening: a feature under one scorer, its card feature spec and the start of its stage 2 cache entry."""
    label: str
    feature: Feature
    kind: str
    spec: str
    entry: str


ARMS: Tuple[Arm, ...] = tuple(Arm(f'{f.name} + {k}', f, k, f.sw if k == 'slidewin' else f.wv, f.sw_entry if k == 'slidewin' else f.wv_entry)
                              for k in ('slidewin', 'WinViT') for f in FEATURES.values())
PIPE: Dict[str, pd.DataFrame] = {}
QUERIES: List[pd.DataFrame] = []


def arms_of(specs: Sequence[str]) -> Tuple[Arm, ...]:
    """The arms whose card spec is in `specs`, in ARMS order (the arms a table is given: `TableSpec.features`)."""
    return tuple(a for a in ARMS if a.spec in specs)


def pipeline_probe(spec: str) -> Optional[str]:
    """report probe: an arm with no stage 2 entry in the ExpRealTest cache lacks the pipeline side (several entries stay an error, `one`); a spec that is no arm lacks nothing."""
    arm: Optional[Arm] = next((a for a in ARMS if a.spec == spec), None)
    if arm is None:
        return None
    hits: List[str] = [n for n in entry_names(JOB, DEFAULT_S1) if n.startswith(arm.entry)]
    return None if hits else f'no stage 2 entry {arm.entry}* of {arm.label} in the {JOB} cache'


def fov_queries() -> pd.DataFrame:
    """The photos of the evaluation set with their truth (level-0 centre `x0`, `y0`, `ds`, the turn `k_raw`) and the slide / index that name them in the cache."""
    if not QUERIES:
        QUERIES.append(pd.read_csv(EVALSET_ROOT / EVALSET / 'queries.tsv', sep='\t', usecols=['qid', 'slide', 'index', 'group', 'x0', 'y0', 'ds', 'k_raw']))
    return QUERIES[0]


def pipe_frame(arm: Arm) -> pd.DataFrame:
    """The photos the arm ran: qid, slide, group, found, rank_any, rank_turn and the hits at 30 / 100 / 300 (the truth's rank over every turn), `p_hit300_turn` (its own turn only)."""
    if arm.label not in PIPE:
        q: pd.DataFrame = fov_queries()
        p: pd.DataFrame = photo_ranks(q, arm.entry, S3_PREFIX).merge(q[['qid', 'slide', 'group']], on='qid')
        k: int
        for k in PIPE_KS:
            p[f'p_hit{k}'] = (p['rank_any'] <= k).astype(np.float64)
        p['p_hit300_turn'] = (p['rank_turn'] <= 300).astype(np.float64)
        p['neglog_pipe'] = -np.log10(np.minimum(p['rank_any'], LIST_LEN + 1))
        PIPE[arm.label] = p
    return PIPE[arm.label]


def card_frame(pq: pd.DataFrame, arm: Arm, recipe: str) -> pd.DataFrame:
    """The card's `photo:raw` rows of the arm on the photos the pipeline ran too: the card's lattice / near columns beside the pipeline's."""
    c: pd.DataFrame = pq[(pq['recipe'] == recipe) & (pq['row'] == row(arm.spec, 'photo:raw'))]
    m: pd.DataFrame = c.merge(pipe_frame(arm).drop(columns=['slide', 'group']), on='qid')
    m['neglog_near'] = -np.log10(m['rank_near'])
    return m


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx: np.ndarray = pd.Series(x).rank().to_numpy()
    ry: np.ndarray = pd.Series(y).rank().to_numpy()
    if rx.std() == 0.0 or ry.std() == 0.0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_interval(x: np.ndarray, y: np.ndarray, boot: Boot) -> Tuple[float, float, float]:
    """(rho, lower, upper): Spearman's rho and the 2.5 / 97.5 percentiles over the slide resamples (a photo enters as many times as its slide is drawn)."""
    rhos: List[float] = []
    mult: np.ndarray
    for mult in boot.counts[:, boot.code]:
        idx: np.ndarray = np.repeat(np.arange(len(x)), mult.astype(np.int64))
        if len(idx) > 2:
            rhos.append(spearman(x[idx], y[idx]))
    fin: np.ndarray = np.array([r for r in rhos if np.isfinite(r)])
    if not len(fin):
        return spearman(x, y), float('nan'), float('nan')
    return spearman(x, y), float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))


def read_strata(frame: pd.DataFrame, spec: TableSpec) -> Dict[str, pd.DataFrame]:
    """The hard and easy photos of a frame (the main reading; the weights of `all` are not needed here)."""
    return {st: sub for st, (sub, _) in strata(frame, spec).items() if st in STRATA}


@table('card_vs_pipeline')
def card_vs_pipeline_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Per arm and stratum, on the photos both sides have: the pipeline's hit@30 / 100 / 300 (the truth's stage 2 rank, any turn), the card's lattice (lower bound) and `near` (upper
    bound) hits at the same K on `photo:raw`, rule 1 (the pipeline's hit@300 interval meets [the lattice interval's lower end, the near interval's upper end]), the Spearman of -log10
    rank (pipeline, card near) with its interval (rule 3), and the 2 x 2 count of the pipeline's hit@300 against the card's near hit@300."""
    out: List[Dict[str, object]] = []
    arm: Arm
    for arm in arms_of(spec.features):
        st: str
        sub: pd.DataFrame
        for st, sub in read_strata(card_frame(pq, arm, spec.recipe), spec).items():
            boot: Boot = Boot(sub['slide'].to_numpy())
            w: np.ndarray = np.ones(len(sub))
            r: Dict[str, object] = {'row': arm.label, 'col': st, **counts_columns(boot, len(sub)), 'found': float(sub['found'].mean()), 'pipe_hit300_turn': float(sub['p_hit300_turn'].mean())}
            k: int
            for k in PIPE_KS:
                name: str
                col: str
                for name, col in ((f'pipe_hit{k}', f'p_hit{k}'), (f'card_lattice{k}', f'hit{k}_lattice'), (f'card_near{k}', f'hit{k}_near')):
                    x: np.ndarray = sub[col].to_numpy()
                    r[name] = float(np.nanmean(x))
                    r[f'{name}_lo'], r[f'{name}_hi'] = boot.interval(x, w)
            r['rule1'] = float(r['pipe_hit300_hi'] >= r['card_lattice300_lo'] and r['pipe_hit300_lo'] <= r['card_near300_hi'])      # type: ignore[operator]
            r['rho'], r['rho_lo'], r['rho_hi'] = spearman_interval(sub['neglog_pipe'].to_numpy(), sub['neglog_near'].to_numpy(), boot)
            pipe: np.ndarray = sub['p_hit300'].to_numpy() > 0
            near: np.ndarray = sub['hit300_near'].to_numpy() > 0
            r.update({'both_hit300': float((pipe & near).sum()), 'only_pipe_hit300': float((pipe & ~near).sum()), 'only_card_hit300': float((~pipe & near).sum()),
                      'neither_hit300': float((~pipe & ~near).sum())})
            out.append(r)
    return pd.DataFrame(out)


@table('f1_pairs')
def f1_pairs_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Per pair of arms and stratum, on the photos both ran: the difference of the pipeline's hit@300 and of the card's lattice hit@300 (lower bound) with their intervals;
    `pipe_sig` = the pipeline's interval excludes 0, `same_sign` = the card's difference has the pipeline's sign (read where `pipe_sig`)."""
    out: List[Dict[str, object]] = []
    arms: Tuple[Arm, ...] = arms_of(spec.features)
    frames: Dict[str, pd.DataFrame] = {a.label: card_frame(pq, a, spec.recipe).set_index('qid') for a in arms}
    i: int
    a: Arm
    for i, a in enumerate(arms):
        b: Arm
        for b in arms[i + 1:]:
            common: pd.Index = frames[a.label].index.intersection(frames[b.label].index)
            fa: pd.DataFrame = frames[a.label].loc[common]
            fb: pd.DataFrame = frames[b.label].loc[common]
            st: str
            for st in STRATA:
                m: np.ndarray = (fa['group'] == st).to_numpy()
                boot: Boot = Boot(fa['slide'].to_numpy()[m])
                w: np.ndarray = np.ones(int(m.sum()))
                dp: np.ndarray = (fa['p_hit300'] - fb['p_hit300']).to_numpy()[m]
                dc: np.ndarray = (fa['hit300_lattice'] - fb['hit300_lattice']).to_numpy()[m]
                plo: float
                phi: float
                plo, phi = boot.interval(dp, w)
                clo: float
                chi: float
                clo, chi = boot.interval(dc, w)
                d_pipe: float = float(np.nanmean(dp)) if len(dp) else float('nan')
                d_card: float = float(np.nanmean(dc)) if len(dc) else float('nan')
                sig: bool = bool(plo > 0 or phi < 0)
                out.append({'row': f'{a.label} - {b.label}', 'col': st, 'n': float(m.sum()), 'pipe_d300': d_pipe, 'pipe_d300_lo': plo, 'pipe_d300_hi': phi, 'card_d300': d_card,
                            'card_d300_lo': clo, 'card_d300_hi': chi, 'pipe_sig': float(sig), 'same_sign': float(sig and d_pipe * d_card > 0)})
    return pd.DataFrame(out)


def f1_outcome(rule1: bool, rule2: bool, rule3: bool) -> str:
    if rule1 and rule2 and rule3:
        return 'card matches pipeline'
    if rule2 and rule3:
        return 'card ranks arms as the pipeline does, levels differ'
    return 'card does not match'


@table('f1_rules', whole=True)
def f1_rules_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The three rules of F1 per stratum (counts) and the outcome: `card matches pipeline` | `card ranks arms as the pipeline does, levels differ` | `card does not match`."""
    arms: pd.DataFrame = card_vs_pipeline_table(pq, spec)
    pairs: pd.DataFrame = f1_pairs_table(pq, spec)
    out: List[Dict[str, object]] = []
    st: str
    for st in STRATA:
        a: pd.DataFrame = arms[arms['col'] == st]
        p: pd.DataFrame = pairs[(pairs['col'] == st) & (pairs['pipe_sig'] > 0)]
        r1: int = int(a['rule1'].sum())
        same: int = int(p['same_sign'].sum())
        r3: int = int((a['rho_lo'] > 0).sum())
        out.append({'row': 'F1', 'col': st, 'n_arms': float(len(a)), 'rule1_arms_met': float(r1), 'rule2_same_sign': float(same), 'rule2_pairs': float(len(p)),
                    'rule3_arms_above0': float(r3), 'outcome': f1_outcome(r1 == len(a), same == len(p), r3 == len(a))})
    return pd.DataFrame(out)


L1_CLAIMS: Tuple[str, ...] = ('a', 'b')


def l1_pairs() -> List[Tuple[str, str, Arm, Arm]]:
    """(claim, row label, the arm that should be higher, the arm it is paired with): (a) slidewin, V against P only; (b) WinViT, P against not P."""
    by: Dict[Tuple[str, str], Arm] = {(a.feature.name, a.kind): a for a in ARMS}
    out: List[Tuple[str, str, Arm, Arm]] = [('a', f'a: {v.name} - {p.name} (slidewin)', by[(v.name, 'slidewin')], by[(p.name, 'slidewin')]) for v in WITH_V for p in P_ONLY]
    return out + [('b', f'b: {p.name} - {n.name} (WinViT)', by[(p.name, 'WinViT')], by[(n.name, 'WinViT')]) for p in WITH_P for n in WITHOUT_P]


@table('pipeline_contrast', whole=True)
def pipeline_contrast_table(pq: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """L1: per pair of arms and stratum, on the photos both ran, the difference of `found` (stage 3) and of the pipeline's hit@300 (the truth's stage 2 rank), with intervals
    resampled by slide."""
    out: List[Dict[str, object]] = []
    claim: str
    label: str
    hi_arm: Arm
    lo_arm: Arm
    for claim, label, hi_arm, lo_arm in l1_pairs():
        pa: pd.DataFrame = pipe_frame(hi_arm).set_index('qid')
        pb: pd.DataFrame = pipe_frame(lo_arm).set_index('qid')
        common: pd.Index = pa.index.intersection(pb.index)
        pa = pa.loc[common]
        pb = pb.loc[common]
        st: str
        for st in STRATA:
            m: np.ndarray = (pa['group'] == st).to_numpy()
            boot: Boot = Boot(pa['slide'].to_numpy()[m])
            w: np.ndarray = np.ones(int(m.sum()))
            r: Dict[str, object] = {'row': label, 'col': st, **counts_columns(boot, int(m.sum()))}
            name: str
            col: str
            for name, col in (('found', 'found'), ('hit300', 'p_hit300')):
                d: np.ndarray = (pa[col] - pb[col]).to_numpy()[m]
                r[f'{name}_d'] = float(np.mean(d)) if len(d) else float('nan')
                r[f'{name}_lo'], r[f'{name}_hi'] = boot.interval(d, w)
            out.append(r)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------------------
# the experiment
# ----------------------------------------------------------------------------------------------------------------------------------

def scorers_of(names: Sequence[str]) -> Tuple[str, ...]:
    """The scorer specs of the named features (slidewin and WinViT vit1024 each)."""
    unknown: List[str] = [n for n in names if n not in FEATURES]
    if unknown:
        raise ValueError(f'D2_transfer: {unknown} are not features; the features are {tuple(FEATURES)}')
    out: List[str] = []
    n: str
    for n in names:
        out += [FEATURES[n].sw, FEATURES[n].wv]
    return tuple(out)


#: the gap plane of D2's "why" (spec_fixes 14): the CoAE variants against uni2 cls_avg (the echo and the reference), read from the score files of `tile256` (the twin files for x, the
#: pool files for y); the tables, sources and figures are `common/outside.py`'s
GAP_FM: str = VARIANTS['uni2'].tile


def transfer_experiment(names: Sequence[str] = tuple(FEATURES)) -> Experiment:
    scorers: Tuple[str, ...] = scorers_of(names)
    shift_rows: Tuple[str, ...] = tuple(row(s, src) for f in FEATURES.values() for s in (f.sw, f.wv) for src in ('photo:raw', 'wsi:invH'))
    tables: List[TableSpec] = ([TableSpec('rank', REAL), TableSpec('margin', REAL), TableSpec('card_vs_pipeline', REAL, features=scorers),
                                TableSpec('f1_pairs', REAL, features=scorers), TableSpec('f1_rules', REAL, features=scorers),
                                TableSpec('pipeline_contrast', REAL, features=scorers)] + contrast_tables()
                               + [TableSpec('shift', REAL, rows=shift_rows, stat='hit30'), TableSpec('shift', REAL, rows=shift_rows, stat='z'), TableSpec('rank', KNOWN)]
                               + list(gain_tables(REAL, GAIN_PAIRS, SOURCES)))    # the gain_by_domain figure's data
    figures: Tuple[FigureSpec, ...] = (
        FigureSpec('gain_by_domain', REAL, pairs=GAIN_PAIRS, ylim=GAIN_YLIM),
        FigureSpec('shift', REAL, rows=shift_rows, stat='hit30', by_source=True))
    return Experiment(
        'D2_transfer', 'What do P and V of a CoAE feature do for slidewin (not trained) and for WinViT (trained on simulations) across the real domain gap?',
        EVALSET, SOURCES, SOURCES, scorers, (REAL, KNOWN), tuple(tables), figures, claim=TRANSFER_CLAIM, verdict=verdict,
        groups=tuple((n, (FEATURES[n].sw, FEATURES[n].wv)) for n in names), probes=(pipeline_probe,))


# ----------------------------------------------------------------------------------------------------------------------------------
# the verdict
# ----------------------------------------------------------------------------------------------------------------------------------

def contrast_above0(r: pd.Series) -> bool:
    """Both measures of the rules above 0 with an interval above 0."""
    return all(float(r[f'contrast_{y}']) > 0.0 and float(r[f'contrast_{y}_lo']) > 0.0 for y in VERDICT_Y)


def l2_holds(long: pd.DataFrame, claim: str, st: str) -> Optional[bool]:
    """L2 of one claim in one stratum: every pair's contrast above 0 (None where a row is missing)."""
    pairs: List[Tuple[str, Terms]] = pairs_b() if claim == 'b' else pairs_a('photo:raw')
    rows: List[Optional[pd.Series]] = [lookup(long, f'contrast [{REAL}]', label_of(t), st) for _, t in pairs]
    if any(r is None for r in rows):
        return None
    return all(contrast_above0(r) for r in rows if r is not None)


def l1_holds(long: pd.DataFrame, claim: str, st: str) -> Optional[bool]:
    """L1 of one claim in one stratum: every pair's difference of `found` has an interval above 0 (None where a row is missing)."""
    rows: List[Optional[pd.Series]] = [lookup(long, f'pipeline_contrast [{REAL}]', label, st) for c, label, _, _ in l1_pairs() if c == claim]
    if any(r is None for r in rows):
        return None
    return all(float(r['found_lo']) > 0.0 for r in rows if r is not None)


def verdict(long: pd.DataFrame) -> str:
    """holds | holds in part | does not hold | undetermined, then the detail. Per claim and stratum: L1 (the pipeline) must hold and L2 (the card) must not fail; L2 is read only
    where F1 is `card matches pipeline` or `card ranks arms as the pipeline does, levels differ`, else it is `undetermined` and the stratum rests on L1."""
    outcome: Dict[str, str] = {}
    st: str
    for st in STRATA:
        r: Optional[pd.Series] = lookup(long, f'f1_rules [{REAL}]', 'F1', st)
        if r is None:
            return 'undetermined (F1 rows missing)'
        outcome[st] = str(r['outcome'])
    states: Dict[str, List[Optional[bool]]] = {}
    parts: List[str] = []
    claim: str
    for claim in L1_CLAIMS:
        states[claim] = []
        for st in STRATA:
            l1: Optional[bool] = l1_holds(long, claim, st)
            l2: Optional[bool] = l2_holds(long, claim, st) if outcome[st] != 'card does not match' else None
            if l1 is None:
                states[claim].append(None)
                parts.append(f'({claim}) {st}: L1 rows missing')
                continue
            states[claim].append(l1 and l2 is not False)
            parts.append(f'({claim}) {st}: L1 {"holds" if l1 else "does not hold"}, L2 {"undetermined" if l2 is None else "holds" if l2 else "does not hold"}')
    flat: List[Optional[bool]] = [v for vs in states.values() for v in vs]
    detail: str = f'F1 {outcome["hard"]} (hard) / {outcome["easy"]} (easy); ' + '; '.join(parts)
    if any(v is None for v in flat):
        return f'undetermined ({detail})'
    if all(flat):
        return f'holds ({detail})'
    if any(flat):
        return f'holds in part ({detail})'
    return f'does not hold ({detail})'


def verdict_gap(long: pd.DataFrame) -> str:
    """The gap plane's rule for CoAE xP2 (D2's "why": consumed and z_loss of xP2 both below uni2's, hard and easy each; written after xP2's consumed had been seen, so it is not a
    prediction); the behavioural verdict of `D2_transfer` does not depend on it."""
    return f'gap plane (the "why"): {gap_verdict(long, gap_rule_lower(COAE_XP2, GAP_FM))}'


# ----------------------------------------------------------------------------------------------------------------------------------
# D1: the z plane of the variants
# ----------------------------------------------------------------------------------------------------------------------------------

def zplane_experiment() -> Experiment:
    """D1: every variant of `VARIANTS` on the tile set: the pool score files of `GAP_SOURCES` (the sources M1Real scored uni2 and xP2 with, every one a turn source), the two
    gap plane tables (uni2 the echo) and their z plane: filled = a variant with V (`Feature.v`), hollow = without."""
    tiles: Tuple[str, ...] = tuple(v.tile for v in VARIANTS.values())
    coae: Tuple[str, ...] = tuple(t for t in tiles if t != GAP_FM)
    with_v: Tuple[str, ...] = tuple(v.tile for v in VARIANTS.values() if v.v)
    return Experiment('D1_zplane', 'Do the CoAE variants keep the places apart with the real photo as well as without the gap (z plane)?', GAP_EVALSET, GAP_SOURCES, GAP_SOURCES,
                      tiles, (REAL, KNOWN), gap_tables(coae, GAP_FM), z_plane_figures(with_v), claim=ZPLANE_CLAIM, verdict=verdict_gap)


# ----------------------------------------------------------------------------------------------------------------------------------
# D3: the offset curves of C5 for the CoAE step's features (report only, from the existing score files)
# ----------------------------------------------------------------------------------------------------------------------------------

#: uni2, xV, xP2, RPV2 as tile features (the specs D1 scored on `tile256`, in the shared score files: D1 has no score space of its own)
OFFSET_COAE_FEATURES: Tuple[str, ...] = tuple(VARIANTS[n].tile for n in FOV_FEATURES)
OFFSET_COAE_KINDS: Tuple[Tuple[str, str], ...] = (('', SEARCHED),)      # one figure file a stratum: each of these features has one measure (a cosine), `measure_of` does not read the kind
OFFSET_CLAIM: str = ('CONTEXT. D1 (`D1_zplane`) gives the z of the true place at its centre for the CoAE variants; this draws, for uni2, xV, xP2 and RPV2, that z and '
                     'the share within rank 100 as the true place is offset from the centre by 0, 8, ..., 96 level px, for the same domain (wsi:raw: the scan tile against '
                     'the scan shifted; turn-known), the photo aligned by H (photo:H, turn-known: a ceiling) and the photo as it is (photo:raw, realistic: the conclusion). '
                     'z = 0 is the mean of the query\'s own negatives (a random place), the dashed line the mean rank-100 line, the band the confusers\' 5-95 % (mean 0, sd 1 '
                     'by construction). Exactly: R@100_lattice = Σ_r p_r R@100(r) on the same queries, p = the lattice weights. One measure a feature (cosine, no shift '
                     'search). Offsets beyond 96 px are not measured. Descriptive: no verdict. Written on 2026-12-03 AFTER D1\'s z values had been seen. Report only, from '
                     'the existing score files.')


def offset_coae_experiment() -> Experiment:
    """D3: the offset curves of C5 for the CoAE step's features, from the score files of D1."""
    return offset_experiment('D3_offset', 'How far must the centre be offset until the true place scores as a random place does, for uni2, xV, xP2 and RPV2?',
                             OFFSET_COAE_FEATURES, OFFSET_COAE_KINDS, OFFSET_CLAIM)


# ----------------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in (zplane_experiment(), transfer_experiment())}      # `all`, in folder order
NAMED: Dict[str, Experiment] = {**EXPERIMENTS, **{e.name: e for e in (offset_coae_experiment(),)}}             # D3: report only, by name, never part of `all`
ALIASES: Dict[str, str] = {'zplane': 'D1_zplane', 'transfer': 'D2_transfer', 'offset_coae': 'D3_offset'}


def main() -> int:
    return run_named(NAMED, tuple(EXPERIMENTS), ALIASES, sys.argv)


if __name__ == '__main__':
    sys.exit(main())


