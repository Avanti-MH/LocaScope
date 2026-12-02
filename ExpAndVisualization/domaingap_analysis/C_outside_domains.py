"""C_outside_domains -- do the real photos lie OUTSIDE the domains of the WSI and of the simulators we have? (the proof of one cause: step 1 of the chain)

The test itself (twin groups, the statistic `TWIN_STATS['outside']`, its tables and the `outside` figure) is `domaingap_analysis/common/outside.py`, shared with D's mirror experiment;
what is here is C's choice of representations, its reading rule and the dose table that needs B.

CONTEXT. Observation (A, B): a head trained on simulated photos wins on simulated photos and loses on real ones; simulating the real gap (bench-real) did not help, and the simulators
already match the real photos in the plain scalar statistics of an FM (B's "scalars aligned" table). Claim: the cause is that the real photos fall outside what the WSI and the five
simulator families span. Its result (a signal has to be invariant by construction, not learned from simulations) goes to D.

1. CLAIM. At one place, geometry aligned (`H`), the real photo lies outside the cloud of the WSI and of the simulator families, farther out than a simulator family that was left out of
   the cloud.
2. THE TEST THAT CAN FAIL (leave-one-family-out). Per place and per left-out family k: the cloud = the WSI (`wsi:raw`, `wsi:invH-H`) + the 8 draws of each of the other four families; the targets =
   the photo and the 8 draws of the left-out family. a(t) = the distance of t to the nearest point of the cloud (a vector or distance feature), or the excess of its signed difference
   to the WSI beyond the cloud's range (a scalar statistic). top(t) = 1 when a(photo) is strictly greater than every a(draw of the left-out family). Under "the photo is just one more
   unseen simulation" the photo is the farthest of 9 with probability 1/9. `outside` = the mean of top over the five families; the claim fails in a representation when the lower end of
   the 95 % interval over slides of `outside` is not above 1/9.
3. CONTROLS. (i) the left-out families are the calibration (they ARE "unseen simulations"); (ii) geometry controls: the WSI with only a geometry error (`wsi:invH-H*r2`, `wsi:invH-H*s0.95`,
   `wsi:invH-H*s1.05`; 2 deg and 5 % set before, from `photos.SCALES` and `photos.TURNS`) taken as the target: a representation that finds them outside as well cannot tell a misalignment from a photometric
   gap (verdict `undetermined (geometry)`); (iii) several representations (two FMs x two poolings, CoAE, W1 of histograms, 20+ image statistics); (iv) hard and easy apart;
   (v) the same at the photo's own scale and turn (`photo:raw`, the WSI-side images `:invH`) as a secondary read.
4. NOT SHOWN. No training is done: only that the photos lie outside the CURRENT five simulator families and the WSI, in the listed representations; not that no simulator could reach them.
   One microscope; the tile (256 px) level only; "outside" is not "makes the search fail" (that is B and F); `H` is a ceiling condition, used so that only photometry and imaging differ.
5. IF IT DOES NOT HOLD. FM representations inside, image statistics outside: "the gap is in the image properties listed, the FM's tile feature absorbs most of it, but the head
   trained on simulations still uses it (B)"; chain B -> D unchanged. Everything inside: "at the tile level the photos are not outside the current simulations; the difference shows only
   in the behaviour of a trained head (B)"; C becomes a note, A, B, D, E, F do not lean on it. A representation whose geometry controls are outside too is not evidence.
   The CoAE xP2 row is not in the verdict: it is the evidence for F's mechanism m1 (`effect` of xP2 against uni2, paired).

Reading rule of the verdict (fixed before any number; `H` group, hard and easy each): (i) `fm:uni2-cls_avg` (the pipeline's representation) has verdict `outside`, and (ii) at least one image
statistic of `img:scalars` has verdict `outside`. Both in both strata: holds; both in one stratum: holds on that stratum only; else: does not hold. fm:uni2-cls, gigapath, img:hist and
the `raw` group are listed (do they agree) and do not change it. Effective slides: about 6 (three slides hold 70 % of the queries).

The gap plane (`outside.py`, `gap_plane`; spec_fixes 14) adds the second axis: x = `effect` (is the photo farther out than an unseen simulation), y = `consumed` (how much of the
self-similarity the gap eats, in the unit of the distance to the other places), read from the twin and the pool score files of `fm:uni2-cls_avg` (the rule's feature) and
`fm:gigapath-cls_avg`. Main figure `gap_plane_H` (photo:H, `turn-known`: the same condition in C, D and F), secondary `gap_plane_raw` (photo:raw, `realistic`). Rule (hard and easy
each): x = the lower end of the interval of (effect - the null band's centre) of uni2 above 0, and y = the lower end of the interval of (consumed(photo:H) - consumed(wsi:invH-H), paired)
above 0; both = holds; x only = "outside, but eats no more than the resampling"; y only = "eats a lot, but is not farther out than an unseen simulation". It was written after uni2's
consumed and every effect had been seen: not a prediction. A feature missing a file is listed in the figure's note, not drawn.
The z plane (`z_plane_H`, `z_plane_raw`; 2026-12-03) draws the same features on x = z of wsi:raw (no gap: how well the places are told apart) and y = z of the photo; the diagonal =
the gap costs nothing. It is not in the rule; z is drawn because consumed and spread carry the query domain's common shift and do not compare across features. photo:H / turn-known is a
ceiling.

    python -m ExpAndVisualization.domaingap_analysis.C_outside_domains <score|report> [all] [resume|fresh]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.cells import TWIN_RECIPE                                           # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, lookup, strata, table          # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                       # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec                                              # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_XP2, OUT, run                          # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import (GAP_MAIN, GAP_RAW, GROUP_H, GROUP_RAW, gap_rule_outside, gap_verdict)      # noqa: E402  (importing it adds the `outside` statistic, tables and figures)

FEATURES: Tuple[str, ...] = ('fm:uni2-cls_avg', 'fm:uni2-cls', 'fm:gigapath-cls_avg', 'fm:gigapath-cls', COAE_XP2, 'img:hist', 'img:scalars')
FM_FEATURE: str = 'fm:uni2-cls_avg'                  # the pipeline's representation: the gap plane's rule reads it, gigapath is listed beside it (same direction: robustness, not in the rule)
GAP_FEATURES: Tuple[str, ...] = (FM_FEATURE, 'fm:gigapath-cls_avg')
B_PER_QUERY: Path = OUT / 'B_gap_factors' / 'per_query.tsv'

DOSE_ROW: str = 'fm:uni2-cls_avg|FM uni2 cls_avg cosine|H'
B_ROWS: Tuple[str, str] = ('winembed:uni2:WinEmbed::cls_avg-edge1024+vit1024-RankInfoNCE+SubJitter|window score|photo:raw',
                           'slidewin:uni2:SlidingWindow::cls_avg-edge1024+mean|window score|photo:raw')


@table('outside_dose', note='Descriptive; not in the verdict.')
def outside_dose_table(pt: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Descriptive, not part of the verdict: B's loss of WinViT against slidewin on the real photo (-log10 rank difference, `realistic`) against this photo's `effect`
    (uni2 cls_avg, H group): Spearman and the mean in each third of `effect`. Needs B's per_query.tsv; without it the table is empty and one line says so."""
    if not B_PER_QUERY.is_file():
        print(f'outside_dose: {B_PER_QUERY} is not there (run the B report first); the table is skipped', flush=True)
        return pd.DataFrame()
    b: pd.DataFrame = pd.read_csv(B_PER_QUERY, sep='\t', usecols=['row', 'recipe', 'qid', 'rank'])
    b = b[b['recipe'] == 'realistic']
    wv: pd.Series = -np.log10(b[b['row'] == B_ROWS[0]].set_index('qid')['rank'])
    sw: pd.Series = -np.log10(b[b['row'] == B_ROWS[1]].set_index('qid')['rank'])
    loss: pd.Series = (wv - sw).rename('d_neglog10rank')
    out: List[Dict[str, Any]] = []
    st: str
    for st, (sub, _) in strata(pt[(pt['recipe'] == spec.recipe) & (pt['row'] == DOSE_ROW)], spec).items():
        j: pd.DataFrame = sub.set_index('qid')[['effect']].join(loss, how='inner').dropna()
        thirds: np.ndarray = np.quantile(j['effect'], [1 / 3, 2 / 3]) if len(j) else np.array([np.nan, np.nan])
        grp: np.ndarray = np.digitize(j['effect'].to_numpy(), thirds)
        row: Dict[str, Any] = {'row': f'{DOSE_ROW} vs B (WinViT - slidewin, photo:raw)', 'col': st, 'n': float(len(j)),
                     'spearman': float(j['effect'].corr(j['d_neglog10rank'], method='spearman'))}
        g: int
        for g in range(3):
            row[f'n_third{g + 1}'] = float((grp == g).sum())
            row[f'mean_third{g + 1}'] = float(j['d_neglog10rank'].to_numpy()[grp == g].mean()) if (grp == g).any() else float('nan')
        out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------------------
# the verdict (rules above, fixed before any number)
# ----------------------------------------------------------------------------------------------------------------------------------

def verdict(long: pd.DataFrame) -> str:
    """holds | does not hold | undetermined: for each of hard and easy, (i) the `fm:uni2-cls_avg` row of the H group has verdict `outside` and (ii) at least one `img:scalars`
    row of the H group does; both in both strata = holds; both in one stratum only = holds on that stratum only; else does not hold (undetermined when the FM row is `undetermined
    (geometry)` in a stratum and nothing holds)."""
    ok: List[str] = []
    notes: List[str] = []
    geometry_flag: bool = False
    st: str
    for st in ('hard', 'easy'):
        fm: Optional[pd.Series] = lookup(long, 'outside [twins]', DOSE_ROW, st)
        sc: pd.DataFrame = long[(long['stage3'] == 'outside_scalars [twins]') & (long['col'] == st) & long['row'].str.endswith('|H')]
        i_ok: bool = fm is not None and str(fm['verdict']).startswith('outside')
        ii_ok: bool = bool(len(sc)) and bool((sc['verdict'].astype(str).str.startswith('outside')).any())
        geometry_flag = geometry_flag or (fm is not None and str(fm['verdict']) == 'undetermined (geometry)')
        notes.append(f'{st}: FM {"outside" if i_ok else "not outside"}, image statistic {"outside" if ii_ok else "not outside"}')
        if i_ok and ii_ok:
            ok.append(st)
    if len(ok) == 2:
        word: str = 'holds'
    elif ok:
        word = f'holds on {ok[0]} only'
    else:
        word = 'undetermined' if geometry_flag else 'does not hold'
    return f'{word} ({"; ".join(notes)}); gap plane (rule written after uni2\'s consumed and every effect were seen): {gap_verdict(long, gap_rule_outside(FM_FEATURE))}'


# ----------------------------------------------------------------------------------------------------------------------------------
# the experiment
# ----------------------------------------------------------------------------------------------------------------------------------

def experiment() -> Experiment:
    robust: Tuple[str, ...] = ('fm:*', 'coae:*', 'img:hist|*')
    tables: Tuple[TableSpec, ...] = (
        TableSpec('outside', TWIN_RECIPE, rows=robust, frame='twin'),
        TableSpec('outside_scalars', TWIN_RECIPE, rows=('img:scalars|*',), frame='twin'),
        TableSpec('from_wsi', TWIN_RECIPE, rows=robust, frame='twin'),
        TableSpec('outside_pair', TWIN_RECIPE, rows=('coae:*|*|H', 'fm:uni2-cls_avg|*|H'), frame='twin'),
        TableSpec('outside_dose', TWIN_RECIPE, frame='twin'),
        TableSpec('gap_plane', GAP_MAIN, frame='twin', features=GAP_FEATURES, against=(FM_FEATURE,)),
        TableSpec('gap_plane', GAP_RAW, frame='twin', features=GAP_FEATURES, against=(FM_FEATURE,), y_source='photo:raw', sim_y=('sim-ad-chroma4:invH',),
                  sim_more=('sim-ood-heavy:invH', 'sim-ood-soft:invH')))
    figures: Tuple[FigureSpec, ...] = (FigureSpec('outside', TWIN_RECIPE, frame='twin'), FigureSpec('gap_plane', GAP_MAIN, frame='twin', tag='_H'),
                                       FigureSpec('gap_plane', GAP_RAW, frame='twin', tag='_raw'), FigureSpec('z_plane', GAP_MAIN, frame='twin', tag='_H'),
                                       FigureSpec('z_plane', GAP_RAW, frame='twin', tag='_raw'))
    return Experiment('C_outside_domains', 'Do the real photos lie outside the domains of the WSI and of the five simulator families?', 'tile256', (), (), FEATURES, (), tables,
                      figures, twin_groups=(GROUP_H, GROUP_RAW), claim=(__doc__ or '').split('    python -m')[0].strip(), verdict=verdict)


EXPERIMENT: Experiment = experiment()


def main() -> int:
    mode: str = sys.argv[1]
    run_kind: str = sys.argv[3] if len(sys.argv) > 3 else 'resume'      # run.sh MODE=analysis passes: STEP NAMES RUN
    return run(EXPERIMENT, mode, run_kind)


if __name__ == '__main__':
    sys.exit(main())
