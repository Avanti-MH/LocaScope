# locascope/training/Card: the factor card

One tool that scores a feature (an FM embedding, a phase signal, a CoAE usage) on a set of places and reports, per feature and condition, how
well the true place ranks among distractor tiles and why (factors). Entry point: `run.py`; the runner: `Runner.py:131` (`card_run`).

## What it measures

Two location sources (`Registry.SOURCES`, `Contract.py:68` `LocationProvider`):

| source | file | places | role |
|---|---|---|---|
| `realphoto` | `SourceRealPhoto.py:27` | tiles of the confirmed real photos (the sample list) | **validation only**: never used to choose a design, a prior or a cap |
| `dense` | `SourceDense.py:84` | simulated queries of `Data.probe` cells (`DenseConfig.windows` windows a cell, two places each) | the design probe |

Distractors are the non-blank lattice tiles (stride 128 px, tile 256 px, `Contract.py:26-27`) of the HEST region holding the photo (realphoto:
the whole region, or one row in 4 and one column in 2 when it has more than `CardConfig.full` positions) or of a 64 x 64 block round the cell's
median centre (dense). Blank = grey sd below `CardConfig.blank_sd` (`Runner.py:40`).

Conditions (the C axis; `SourceRealPhoto.py:37`, `SourceDense.py:77`):
- realphoto: `scan`, `H` (photo on the scan grid by stage 3's homography), `Hx1.05/1.07/1.12` (scaled), `Hr+2/+5` (turned more), `Hs` (angle put right,
  own scale), `Ha` (scale put right, own angle), `raw` (the photo as it is, at its right quarter turn).
- dense: `scan`, `twin:<sim>` (photometric alone), `both:<sim>` (photometric plus the window's geometry) for each of `sims`; `scale|turn|lens:<sim>` for
  the `conclusion` sims; fixed `x1.05/1.07/1.12` and `r+2/+5` on the `grid_base` shot.

Features (`Features.FEATURES`, spec `<prefix>:<arg>`):
- `fm:<encoder>-<pooling>` (`FeatureFm.py:35`), e.g. `fm:gigapath-cls`, `fm:gigapath-cls_avg`: cosine of the FM features.
- `phase:<kind>` (`FeaturePhase.py:156-158`): `lp` (local phase map), `pc` (phase congruency map), `T18` (weighted phasors, ring band 1-8).
- `coae:<run dir>:<usage>` (`FeatureCoae.py:221`): cosine of a CoAE usage of the run's last checkpoint. `coae:<dir>:@card` stands for all of
  `CARD_USAGES` (`Features.py:14`).

Each place's candidates are its own 50 (centre, rings of `radii` x `dirs`, the 5 x 5 lattice neighbourhood) plus the gallery; `Schedule.py` reduces the
scores to slots (`CARD_STATS`).

### Output (`card.txt`, `card.csv` long rows `metric, feature, measure, source, column, value`, `run.json`)

Sections, in the order of `CardConfig.CARD_METRICS` (the headers below are the `title`s in `Metrics.py`, `FactorRows.py`, `Agree.py`):
- **RANK**: n places; R@100 = share of places whose nearest lattice tile (`rank_lat`) ranks within 100 among the distractors, with the 95 % interval
  (units resampled, `boot` = 1000); `best` = same with the best overlapping tile as positive; `c0` = tile centred on the place; R@10; median rank.
  A note checks `(lat > s100) == (rank_lat <= 100)`.
- **PARTS**: p10/25/50/75/90 over places of z(lat) = (lat - mu) / sd (`Factors.py:55-66`); t = the same for the distractor at rank 100;
  e(lat) = z(lat) - t (> 0: within the top 100); consumed = (1 - lat) / (1 - mu); spread = (1 - mu) / sd; tail ratio = median rank over the median
  rank a normal tail of the same mu and sd gives.
- **TAIL**: median over places of t<K> (K = 1, 10, 30, 100, 300, 1000), NaN share, slope (t100 - t1000) / ln 10; the kind of the first distractor
  (wrong turn / overlap / adjacent / near-blank / same band / far), over all queries and over those whose positive is not in the top 100.
- **OVERLAP**: median of (score - mu) / (1 - mu) of the 25 lattice tiles by overlap with the query (bands >= 0.75, 0.5-0.75, 0.25-0.5, 0-0.25, 0).
- **SOURCE**: r = cross-domain cost of a source (median of e(scan, c0) - e(twin:<s>, c0)) over the same cost of `fm:gigapath-cls`; GAP = mean r of
  the sources a CoAE was not trained on less that of the ones it was.
- **FACTORS** (`FactorRows.py:174`, recipes `ROW_CARDS['realphoto' | 'dense']`): 1 distinctness (z, e at the place against scan queries), 2 tail
  (t), 3 cross-domain, 4 shift, 5 scale and turn: the cost of a step d_e = e(before) - e(after) = d_z + d_t (d_t = t(after) - t(before)), median
  over places having both conditions with its 95 % interval; `actual` = e and R@100 of the actual condition; `additive` = predicted R_hat and the
  interaction I = e_hat - e(actual); 6 window = the two places of a window: rank correlation of e and the shares with both / one / none in the top
  100 against independent places.
- **AGREE** (`Agree.py:57-175`): fixed checks against the reference tsv (M-tile, M-realtest) and the other card: A sampling and B additivity
  (realphoto); B, C probe and D simulation (dense). Rules are in the code.

## How to run

`deploy/slurm/Card/Card.sh` (job name `Card`, 8gpus, 1 GPU, 1 h). Settings are environment variables (overwrite in the script or export):

| variable | meaning |
|---|---|
| `CARD_RECIPE` | `realphoto` (default) or `dense` |
| `CARD_FEATURES` | comma-separated specs; required |
| `CARD_SLIDES` | indices into the source's slides (a trial); empty = all |
| `CARD_REPORT_ONLY` / `CARD_MEASURE_ONLY` | 1 = report from the cache, no measuring / measure only, no report (exclusive) |
| `CARD_CACHE_JOB` | cache job to read and write; empty = the job name |
| `CARD_SAMPLES` | sample list csv (slide, photo, tile) of the realphoto tiles; the repo names no data file |
| `CARD_REFERENCE` | reference tsv of the agree checks |

```
sbatch deploy/slurm/Card/Card.sh          # smoke: sbatch -J SmokeCard with CARD_SLIDES=0 and one feature
```

Equivalent command line: `python -m locascope.training.Card.run --recipe realphoto --features fm:gigapath-cls,phase:lp --samples <csv>
--reference <tsv> --out <dir> [--slides 0,15] [--report-only | --measure-only] [--cache-job <job>]` (`run.py:1-7`).

Results: reports in `result/Card/<recipe>/` (`card.txt`, `card.csv`, `run.json`; `<recipe>` = `realphoto` or `dense`, the `<source>` of this
tool). Places and scores are in the cache `result/cache/Card/`, written through the repo cache API (`Files.py:1-17`): per cell the `stage2` entry
at the slide's address with `stage1=oracle` (the card measures with the level given), one variant of places (`<part>-places-<id>`: tables `places`,
`slots`, `scales`) and one variant of scores a feature (`<part>-<feature tag>-<id>`: `.npy` float32 [place, condition, measure, slot]). `part` is
`photos` (realphoto) or `ds<rung>` (dense). A crashed run resumes at its cell; a cell whose places and scores are in the cache is not made again, so
a report from the cache needs no model (`feature_identity`). The report lists features whose cells are not all done as "in progress".

## The contract and a scratch plug-in

`Contract.py` holds only types: `Place`, `Gallery`, `Site`, `LocationProvider`, `FeatureProvider`, `FeatureFamily`, `Metric`, `ReportWriter`.
Registry tables: `SOURCES` (`Registry.py:13`), `FEATURES`, `METRICS`, `REPORTS`, `ROWS`, `CARD_RUNS`; `Registry.register(table, key)`
(`Registry.py:16`) fills them (a key twice is an error). The repo never imports scratch; a scratch file imports the package, registers its own
provider and calls the runner. What a place set is = a config (`Files.PlacesSpec`) plus code `VERSION`s, no contract number.

```python
import torch
from dataclasses import replace
import locascope.training.Card as C
from locascope.training.Card.CardConfig import CARD_RUNS, CardRun
from locascope.training.Card.Files import PlacesSpec

@C.Registry.register(C.SOURCES, 'myplaces')
class MyPlaces:                                   # implements Contract.LocationProvider
    name: str = 'myplaces'
    unit_kind: str = 'photo'                      # 'photo' | 'cell'
    def __init__(self, device: torch.device, run: CardRun) -> None:
        self.conditions = ('scan', 'raw')         # the C axis
        self.spec = PlacesSpec(source='myplaces', samples='', card=run.card, dense=run.dense)
    def slides(self): ...                         # cell names
    def site(self, slide): ...                    # Site(address, part, path): where the cell lives in the cache
    def upstream(self, slide): ...                # ids of what the places come from
    def shot(self, place, row): ...               # number a row carries in the stage tables
    def skip(self, slide): ...                    # make the same random draws as `places` when the slide is not run
    def places(self, slide): ...                  # List[Place], places of one gallery next to each other
    def gallery(self, place): ...                 # the SAME Gallery object for places that share it
    def read(self, slide, cy, cx): ...            # uint8 [256, 256, 3] or None
    def queries(self, place): ...                 # {condition: (uint8 tile at its right turn, magnification)}

run = replace(CARD_RUNS['dense'], source='myplaces', features=('fm:gigapath-cls',), out=out_dir)
C.Runner.card_run(run, torch.device('cuda'))      # measures into the cache; reports: C.REPORTS['card'](None).write(values, run, out_dir)
```

A feature plug-in is the same: a `FeatureFamily` (`identity(arg)`, `__call__(arg, device)`) registered with `register(C.FEATURES, '<prefix>')`; its
provider has `name`, `measures`, `info` and `score_many(cand, queries)` returning measure -> float32 [q, n] (memo by id: the same `cand` object comes
again and again, `Features.Memo`).

## PhaseSignals.py

Card-only. It differs on purpose from `RetrieverPhaseTiles.monogenic_signals` (what training and stage 2 use) and from `CoFigure`: the tile
spectrum is cut to the rings 1-48 (cycles per 256 px) and tapered (Tukey, alpha 0.125, `PhaseSignals.py:28`), so that the maps and the T scores read
one and the same band-limited spectrum and the card can say which band carries the place. Do not take it for `localphase` (`PhaseSignals.py:1-10`).

## Not done

Per-epoch dense measurement (the planned `dense-epoch` batch 3) is cancelled (user decision 2026-11-22). Training keeps only the latest epoch's
checkpoint, so the card measures the final epoch only.
