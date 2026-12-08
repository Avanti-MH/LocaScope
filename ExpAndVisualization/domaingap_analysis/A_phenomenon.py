"""A_phenomenon -- the observed phenomenon: the search trained on simulated photos gains on simulations and loses on the real photos, where the untrained search does not (spec_evalset 7, B).

CONTEXT. Observation (A): at the same place and geometry, the search trained on simulated photos (uni2 + WinViT) finds the simulated photo and not the real one; the untrained uni2 + slidewin
does not show the gap. B asks for the cause. Its result (even simulators that match the real photos in the FM's scalar statistics are not enough) goes to C.

1. CLAIM. What stops the WinViT trained on the FM's features is what is specific to the real photos: at the same place, geometry, features and candidates, WinViT does not lose to
   slidewin on simulated photos it has not seen, and loses on the real photos.
2. THE TEST THAT CAN FAIL (the three rules below, fixed before any number; the measures are R@30_lattice, R@100_lattice and -log10 rank, `realistic`). d(source) = y(WinViT) -
   y(slidewin) per query. Holds = on each of the three unseen simulators the lower end of the 95 % interval over slides of d is >= 0 and on `photo:raw` the upper end is < 0 (a crossing).
   Does not hold = the interval of d on `photo:raw` reaches 0, or d is below 0 on the unseen simulators (then it is "not seen", not something of the real photo).
   THE VERDICT LINE (it decides over the one above: per measure and unseen simulators only; the numbers of the `gain_by_domain` figure were seen before this rule was written). Per
   stratum (hard, easy), on d = R@100_lattice(WinViT) - R@100_lattice(slidewin), paired per query (the `paired` tables, the numbers of `gain_by_domain`): condition 1 `gain on simulations`:
   every simulated source of the figure (`sim-*:invH`, and `sim-*:raw` once scored; a missing row is not read and is named) has the lower end of its interval > 0; condition 2 `gain gone on
   the real photo`: `photo:raw` has the upper end of its interval <= 0. Both in both strata: `holds`; both in one stratum: `holds on <stratum> only`; else `does not hold`, with the
   condition that failed.
3. CONTROLS. `wsi:invH` (geometry only), `photo-rt` (interpolation only), the `shift` table (the ground truth's position error: both scorers are flat to 96 px on photos and simulations),
   seen and unseen simulators apart, `H` / `invH-H` against `raw` / `invH`, and the "scalars aligned" tables (slidewin equal in every term on the photo and on `sim-ad-chroma4`, WinViT not: in the FM's
   untrained statistics the simulation is aligned with the real photo; the trained head tells them apart).
   Not excluded, said so: whether the evaluation slides overlap WinViT's training slides (to be checked in the lists), the split by `h_origin`, the removal of the 96 validation photos.
4. NOT SHOWN. Which factor of the real photo it is; "unseen" means unseen parameters (the five simulators are one kind of generator); one microscope; photos inside the tissue only.
5. IF IT DOES NOT HOLD. WinViT also loses on the unseen simulators: "a head trained on simulations fails outside its training settings, the real photos being one case": it still supports
   "the invariance cannot be learned from simulating the gap", D's premise stands. WinViT does not lose on the photos: the lag of the pipeline (90.2 against 97.2) is not a score-level
   matter; it is in the list and in stage 3, and the A-D branch hangs on a gap at the pipeline level.

One experiment on the whole-photo set `fov`: the same places, the same geometry, the same tile features (a cell's tiles are encoded once), the same candidate windows; only the window
scorer changes (sliding window mean against WinViT), and only the domain of the query. Every source is a turn source: the four quarter turns of a window are four candidates, as the
pipeline counts them. Domains, all at the photo's own scale and turn (`raw` for the photo, `invH` for the WSI-side images: the conclusions): `wsi` (the scan on the photo's grid: geometry only), the simulators seen in training
(`sim-bench`, `sim-bench-real`) and not seen (`sim-ad-chroma4`, `sim-ood-heavy`, `sim-ood-soft`), `photo-rt` (the real photo through one interpolation: the cost of the interpolation
alone), `photo`; `wsi:raw` (the scan window itself) is the baseline of the self score and of the `margin` table. B3 adds the geometry back on the scan's grid (`H` of the photo, `invH-H` = H(H⁻¹(.)) of the WSI-side images) of photo / wsi /
bench-real / ad-chroma4.
`<sim>:raw` (RAW_SIMS) is the simulator's OWN FoV (rotation, scale, stage shift and lens drawn as WinViT's training FoVs are drawn, one draw a query): it is scored beside each simulator's
`invH` (scorer difference and the `gain_by_domain` figure) and is not pixel-paired with `photo:raw`, so it enters no photo-against-simulation pairing and no verdict.
EXAMPLES (the rule written before the places it picks were seen): the example images of `gain_examples` (per stratum, hard and easy, two places: one where WinViT finds the place within rank 100 on `photo:raw` and slidewin does not, one the other way; the images of every source of `gain_by_domain` at that place) are descriptive: each is a seeded draw (`EXAMPLE_SEED`) among the queries the figure uses that qualify, no verdict reads them.

THE READING RULES, fixed before any number is seen (the report starts with them and does not change them):
  1. crossing: d = y(WinViT) - y(slidewin) per query, per domain (see 2 above). z is secondary: the two scorers' z have other units.
  2. no crossing: look at did = d(photo) - d(sim); it counts only when the measures agree in sign and every interval excludes 0.
  3. seen and unseen simulators are listed apart: if WinViT already loses on the unseen simulators, what stops it is "not seen in training", not something of the real photo: the
     conclusion is rewritten.
WHAT IT CAN AND CANNOT SAY: `photo - sim` is everything the simulator lacks (optics, focus, what happens between scan and photo) and one microscope only.
NOT BUILT: the split by `h_origin` and the removal of the validation photos (the card's tables cannot filter rows by those columns); the overlap of the evaluation slides with WinViT's
training slides (not checked). Excluded by a table here: the ground truth's position error (`shift`), the interpolation (`photo-rt`).

    python -m ExpAndVisualization.domaingap_analysis.A_phenomenon <score|report> [all] [resume|fresh]
    python -m ExpAndVisualization.domaingap_analysis.A_phenomenon table     -> A/2_motivation (the motivating table, from the RealTest caches)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.cells import row_id                                                    # noqa: E402
from ExpAndVisualization.core.card.tables import TableSpec, lookup                                         # noqa: E402
from ExpAndVisualization.core.evalsets.queries import back_source, grid_source, native_source           # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                 # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec, figure                                            # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import RAW_SIMS, SW_UNI2, WV_UNI2, run              # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.examples import ExampleImage, Place, domain_picture, source_picture, write_examples   # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import GAIN_SOURCES, GAIN_YLIM                  # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.screen_tables import TABLE_STEP, write_screen_table     # noqa: E402

REAL: str = 'realistic'
KNOWN: str = 'turn-known'
SLIDEWIN: str = SW_UNI2
WINVIT: str = WV_UNI2
MEASURE: str = 'window score'
SEEN: Tuple[str, ...] = ('sim-bench', 'sim-bench-real')                         # in WinViT's training
UNSEEN: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-ood-heavy', 'sim-ood-soft')
DOMAINS: Tuple[str, ...] = ('wsi',) + SEEN + UNSEEN + ('photo-rt', 'photo')
H_DOMAINS: Tuple[str, ...] = ('photo', 'wsi', 'sim-bench-real', 'sim-ad-chroma4')
VERDICT_MEASURE: str = 'hit100_lattice'                                                    # the verdict's measure: R@100_lattice, as the gain_by_domain figure
GAIN_SIMS: Tuple[str, ...] = tuple(grid_source(d) for d in SEEN + UNSEEN) + RAW_SIMS       # the simulated sources of gain_by_domain: each simulator's invH and its own FoV (raw)
STRATA: Tuple[str, ...] = ('hard', 'easy')
EXAMPLE_EVALSET: str = 'fov'                                                               # the evaluation set the `gain_examples` places are queries of
EXAMPLE_SEED: int = 20261204                                                               # the seeded draw of the `gain_examples` place of each stratum
EXAMPLE_PHOTO: str = 'photo:raw'
EXAMPLE_K: int = 100                                                                       # "finds" = the centre-aligned rank of the true place <= this (the rank-100 line every figure draws)
#: (label in the file name, the scorer that must find, the scorer that must not) of the `gain_examples` places of a stratum: the finder's rank <= EXAMPLE_K < the other's, on EXAMPLE_PHOTO
EXAMPLE_GROUPS: Tuple[Tuple[str, str, str], ...] = (('winvit-finds', WINVIT, SLIDEWIN), ('slidewin-finds', SLIDEWIN, WINVIT))
#: the images of a place, in the order written: the WSI on the photo's grid, each simulator's own FoV (`<sim>:raw`) and its image on the photo's grid (`<sim>:invH`), the photo as it was
#: taken, the photo turned to its known quarter turn (what the scorer's `photo:raw` is; `wsi:raw`, a window of the scan, has no image-making code: not written)
EXAMPLE_IMAGES: Tuple[ExampleImage, ...] = (
    (source_picture('wsi:invH'),)
    + tuple(img for d in SEEN + UNSEEN for img in (source_picture(native_source(d)), source_picture(grid_source(d))))
    + (domain_picture('photo', 'photo-raw'), source_picture(EXAMPLE_PHOTO, 'photo-raw-turnknown')))


def row(feature: str, source: str) -> str:
    """The `feature|measure|source` row id of the card's tables."""
    return row_id(feature, MEASURE, source)


def paired(recipe: str, a: str, b: str) -> TableSpec:
    return TableSpec('paired', recipe, pair=(a, b))


def did(recipe: str, c1: str, c2: str) -> TableSpec:
    """d(c1) - d(c2) with d = WinViT - slidewin."""
    return TableSpec('did', recipe, pair=(row(WINVIT, c1), row(SLIDEWIN, c1), row(WINVIT, c2), row(SLIDEWIN, c2)))


def experiment() -> Experiment:
    raw: Tuple[str, ...] = tuple(grid_source(d) for d in DOMAINS) + ('wsi:raw',)
    sources: Tuple[str, ...] = raw + RAW_SIMS + tuple(back_source(d) for d in H_DOMAINS)
    tables: List[TableSpec] = [TableSpec('rank', REAL), TableSpec('margin', REAL)]
    d: str
    r: str
    for r in (REAL, KNOWN):
        # B1: the scorer difference in each domain (WinViT - slidewin), and the interaction with the real photo
        tables += [paired(r, row(WINVIT, grid_source(d)), row(SLIDEWIN, grid_source(d))) for d in DOMAINS]
        tables += [paired(r, row(WINVIT, s), row(SLIDEWIN, s)) for s in RAW_SIMS]       # the simulators' own FoVs: the scorer difference on the same query's own draw (never against photo:raw: not pixel-paired)
        tables += [did(r, 'photo:raw', grid_source(d)) for d in DOMAINS if d != 'photo']
    tables += [TableSpec('parts', REAL), TableSpec('decompose', REAL), TableSpec('rank', KNOWN)]
    # what a domain costs each scorer: photo against each simulator, per scorer (slidewin equal in every term, WinViT not = the scalar statistics of the simulation are aligned)
    tables += [paired(REAL, row(f, 'photo:raw'), row(f, grid_source(d))) for f in (WINVIT, SLIDEWIN) for d in DOMAINS if d != 'photo']
    tables += [paired(REAL, row(f, 'photo:H'), row(f, 'sim-ad-chroma4:invH-H')) for f in (WINVIT, SLIDEWIN)]
    # B3: photometry alone (twins on the scan's grid), geometry alone (siblings), and the dose of the real gap
    tables += [paired(REAL, row(f, 'photo:H'), row(f, 'wsi:invH-H')) for f in (WINVIT, SLIDEWIN)]
    tables += [paired(REAL, row(f, 'photo:raw'), row(f, 'photo:H')) for f in (WINVIT, SLIDEWIN)]
    tables += [did(REAL, 'photo:H', 'wsi:invH-H'), did(REAL, 'photo:raw', 'photo:H')]
    # the dose: how much WinViT loses to slidewin on a photo against how far the photo's own H is from perfect (1 - ncc); on the simulation the two should be unrelated
    tables += [TableSpec('dose', REAL, pair=(row(WINVIT, s), row(SLIDEWIN, s)), stat='neglog10rank', dose='ncc') for s in ('photo:raw', 'sim-ad-chroma4:invH')]
    # the ground truth's position error: both scorers' share within the top 30 against the radius of the soft positives, on the photo and on the simulation
    tables += [TableSpec('shift', REAL, rows=tuple(row(f, s) for f in (WINVIT, SLIDEWIN) for s in ('photo:raw', 'sim-ad-chroma4:invH')), stat='hit30')]
    return Experiment(
        'A_phenomenon', 'Is what stops WinViT the domain gap (same places, same geometry, same features, same candidates; only the window scorer and the domain change)?',
        'fov', sources, sources, (SLIDEWIN, WINVIT), (REAL, KNOWN), tuple(tables), (FigureSpec('gain_by_domain', REAL, pairs=((WINVIT, SLIDEWIN),), ylim=GAIN_YLIM), FigureSpec('gain_examples', REAL, pairs=((WINVIT, SLIDEWIN),))),
        claim=(__doc__ or '').split('THE READING RULES')[0].strip(), verdict=verdict)


def paired_row(source: str) -> str:
    """The `row` of the paired table for WinViT - slidewin on `source`."""
    return f'{row(WINVIT, source)} - {row(SLIDEWIN, source)}'


def stratum_verdict(long: pd.DataFrame, st: str) -> Tuple[bool, str]:
    """(both conditions hold, what to say) of one stratum, on d = R@100_lattice(WinViT) - R@100_lattice(slidewin) paired per query. Condition 1 `gain on simulations`: every simulated source of
    `GAIN_SIMS` that has a row has the lower end of its interval > 0 (missing rows are named, not counted); condition 2 `gain gone on the real photo`: `photo:raw` has the upper end <= 0."""
    column: str = f'd_{VERDICT_MEASURE}'
    missing: List[str] = []
    bad_sims: List[str] = []
    source: str
    for source in GAIN_SIMS:
        r: Optional[pd.Series] = lookup(long, f'paired [{REAL}]', paired_row(source), st)
        if r is None:
            missing.append(source)
        elif not float(r[f'{column}_lo']) > 0.0:
            bad_sims.append(f'{source} lo {float(r[f"{column}_lo"]):+.3f}')
    photo: Optional[pd.Series] = lookup(long, f'paired [{REAL}]', paired_row('photo:raw'), st)
    cond1: bool = len(missing) < len(GAIN_SIMS) and not bad_sims
    cond2: bool = photo is not None and float(photo[f'{column}_hi']) <= 0.0
    failed: List[str] = []
    if not cond1:
        failed.append('condition 1 (gain on simulations) failed: ' + ('; '.join(bad_sims) if bad_sims else 'no simulated row'))
    if not cond2:
        failed.append('condition 2 (gain gone on photo:raw) failed: ' + (f'photo:raw hi {float(photo[f"{column}_hi"]):+.3f}' if photo is not None else 'no photo:raw row'))
    text: str = '; '.join(failed) if failed else 'both conditions hold'
    if missing:
        text += f' [rows missing, not read: {", ".join(missing)}]'
    return cond1 and cond2, text


def verdict(long: pd.DataFrame) -> str:
    """holds | holds on <stratum> only | does not hold, by the two conditions of the docstring; each stratum is told why."""
    per: List[Tuple[bool, str]] = [stratum_verdict(long, st) for st in STRATA]
    detail: str = ' | '.join(f'{st}: {text}' for st, (_, text) in zip(STRATA, per))
    ok: List[bool] = [o for o, _ in per]
    if all(ok):
        return f'holds ({detail})'
    if any(ok):
        return f'holds on {STRATA[ok.index(True)]} only ({detail})'
    return f'does not hold ({detail})'


def example_places(pq: pd.DataFrame, recipe: str, features: Tuple[str, ...]) -> List[Place]:
    """Per stratum of STRATA two places, one a label of EXAMPLE_GROUPS: `winvit-finds` (WINVIT's centre-aligned `rank` on EXAMPLE_PHOTO <= EXAMPLE_K, SLIDEWIN's > EXAMPLE_K) and
    `slidewin-finds` (the other way), each by a seeded draw (`random.Random(f'{EXAMPLE_SEED}:{stratum}:{label}')`) among the qualifying queries of the stratum under `recipe`. The
    candidates are the queries that have a finite `rank` for every feature of `features` on every source `gain_by_domain` draws that has rows (GAIN_SOURCES in the per-query frame
    `pq`, and EXAMPLE_PHOTO), so the places shown are ones the figure uses; the qualifying qids are sorted (as strings) before the draw. The number that qualified is printed; a
    (stratum, label) without a query is said and left out."""
    sub: pd.DataFrame = pq[(pq['recipe'] == recipe) & (pq['measure'] == MEASURE) & pq['feature'].isin(features)]
    drawn: List[str] = [s for s in dict.fromkeys(GAIN_SOURCES + (EXAMPLE_PHOTO,)) if (sub['source'] == s).any()]     # once each: GAIN_SOURCES holds photo:raw too
    wanted: List[str] = [row_id(f, MEASURE, s) for f in features for s in drawn]
    photo_rows: List[str] = [row_id(f, MEASURE, EXAMPLE_PHOTO) for f in features]
    places: List[Place] = []
    st: str
    for st in STRATA:
        have: pd.DataFrame = sub[(sub['group'] == st) & sub['row'].isin(wanted) & np.isfinite(sub['rank'].astype(np.float64))].drop_duplicates(['qid', 'row'])
        count: pd.Series = have.groupby(have['qid'].astype(str))['row'].nunique()
        cands: List[str] = sorted(count.index[count == len(wanted)])
        photo_rank: pd.DataFrame = have[have['row'].isin(photo_rows)].assign(qid=have['qid'].astype(str)).pivot(index='qid', columns='row', values='rank').reindex(columns=photo_rows).astype(np.float64)
        label: str
        finder: str
        other: str
        for label, finder, other in EXAMPLE_GROUPS:
            ok: pd.Series = (photo_rank[row_id(finder, MEASURE, EXAMPLE_PHOTO)] <= float(EXAMPLE_K)) & (photo_rank[row_id(other, MEASURE, EXAMPLE_PHOTO)] > float(EXAMPLE_K))
            qids: List[str] = sorted(q for q in cands if bool(ok.get(q, False)))
            print(f'gain_examples: {st} {label}: {len(qids)} of {len(cands)} candidate queries qualify [{recipe}]', flush=True)
            if not qids:
                continue
            places.append((f'example_{st}_{label}', random.Random(f'{EXAMPLE_SEED}:{st}:{label}').choice(qids),
                           f', {label}: rank {finder} <= {EXAMPLE_K} < rank {other} on {EXAMPLE_PHOTO}, drawn among {len(qids)} queries'))
    return places


@figure('gain_examples')
def gain_examples(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """The images behind `gain_by_domain`: at the two places of each stratum (`example_places`) the images of EXAMPLE_IMAGES, one PNG each at its native pixels, nothing drawn on it,
    `example_<stratum>_<slide8>_<index>_<source with ':' as '-'>.png` in `out`. Descriptive, no statistic. Returns the first path written."""
    places: List[Place] = example_places(pq, spec.recipe, tuple(f for pair in spec.pairs for f in pair))
    written: List[Path] = write_examples('gain_examples', EXAMPLE_EVALSET, places, EXAMPLE_IMAGES, out)
    if not written:
        raise ValueError(f'gain_examples: no example written: {places}')
    return written[0]


#: the motivating table: the pipeline's found rate on the real photos with uni2 features, untrained slidewin against the two window embeddings trained on simulated photos
TABLE_NAME: str = 'A2_motivation'
TABLE_FILE: Path = Path(__file__).parent / 'tables' / f'{TABLE_NAME}.tsv'
TABLE_LAYOUTS: Tuple[str, ...] = ('found', 'long', 'time')

EXPERIMENT: Experiment = experiment()


def main() -> int:
    if sys.argv[1] == TABLE_STEP:
        return write_screen_table(TABLE_NAME, TABLE_FILE, TABLE_LAYOUTS)
    mode: str = sys.argv[1]
    run_kind: str = sys.argv[3] if len(sys.argv) > 3 else 'resume'      # run.sh MODE=analysis passes: STEP NAMES RUN
    return run(EXPERIMENT, mode, run_kind)


if __name__ == '__main__':
    sys.exit(main())
