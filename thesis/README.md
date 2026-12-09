# LocaScope master thesis (English; later cut to a paper)

## Build

```
cd LocaScope/thesis
latexmk -pdf main.tex
```
Two layouts of one text: `main.tex` (paper, article) and `ncku.tex` (NCKU master thesis: A4, NCKU margins, front matter, chapters, table captions above). Both read `preamble.tex` (packages, method names, `\TitleEn`), `sections/`, `figures/`, `tables/` and `refs.bib`; write in `\section`/`\subsection` and refer with `\Cref` (Section in the paper, Chapter or Section in the thesis). Thesis-only pages are in `frontmatter/` (cover facts in `frontmatter/info.tex`, the signed approval page as `frontmatter/approval.pdf`).

Figures and tables are in `figures/<chapter>/` and `tables/<chapter>/`, listed in `assets.tsv`; a row is added once its result has been reviewed, and `python thesis/collect_assets.py` (locascope env) copies the listed files from the result directories (`thesis/test_collect_assets.py` tests it). The .tex files refer to nothing outside `thesis/`; build from this directory.
A missing figure or table prints a red TODO instead of stopping the build (`\resultfig`, `\IfFileExists`).
The bibliography is on (`\cite`, `plain` style). Every entry of `refs.bib` is checked against a DOI record
(Crossref) or the publisher's proceedings page (see the header of `refs.bib`); a claim without a verified source is a
`\todo{cite: ...}`. `plain` does not print `doi`/`url`; use a style that does if they should appear.
Stage names: `\StageOne` Mpp Estimation, `\StageTwo` Retrieval, `\StageThree` Localization (macros in `preamble.tex`).
On nano4 (no system LaTeX): `/home/u26130998/.conda/envs/tex/bin/tectonic -X compile main.tex` (paper) or `... compile ncku.tex` (NCKU thesis) (conda env `tex`, tectonic only; the first run downloads the packages, so build on the login node, not a compute node).


## Rules for the text

- Trends and numbers only; no pass/fail rules or verdicts.
- Ki67 test set = 2009 photos. Found = stage 3 NCC >= 0.6 (Ki67 and PLISM).
- Stage 3 in every number = Cascaded Lists; Exhaustive Scan uses its own scan crops.
- Formal names via macros (appendix table `tab:names`); repo names are not renamed.
- The text refers to nothing outside `thesis/`: no paths, no source comments, no result-file names (a `\todo{...}` says what is needed: which numbers, which comparison, which figure; it is removed once filled). Which result feeds which figure or table is listed only in `assets.tsv`; a figure or table dropped from `assets.tsv` is no longer mentioned.

## Evidence chain

Each step answers one question; its answer raises the next. "pending" = the generator or job does not exist yet.

### 1. Can existing matchers locate a photo on a whole slide? (Problem)

| # | question | table / figure | owner (ExpAndVisualization) | status |
|---|---|---|---|---|
| 1 | Matcher cost over a whole slide: unscaled is too slow, scaled down loses the photo | matcher table (sift, lgsift, akaze, aliked, LoFTR, RoMa, DeDoDe-B/G, KeyNet-AffNet-HardNet: s/photo 1 and 12 workers, largest box at 1:1, accuracy at fixed px); figures from `combined-ncc+centre32_1to1_rot.png` and `combined-ncc+centre32_fixedpx-own_rot.png`, each split into time/memory and accuracy | `matcher_scope/` (reads results copied from `result/ExpStage3Scope/`) | done |

→ a pipeline must first narrow the search.

### 2. The pipeline (Method)

| # | question | figure | status |
|---|---|---|---|
| 2 | Overview: Mpp Estimation → Retrieval → Localization (X, Y) | `figures/overview.pdf` | author |
| 3 | Stage 1: per-tile level classification against the WSI's own prototypes, then a vote | `figures/stage1.pdf` | author |
| 4 | Stage 2: sliding-window retrieval; window embedding (WinConv, WinViT) trades training for speed | `figures/stage2.pdf` | author |

→ photos never enter training: does a window embedding trained on simulated photos work on real ones?

### 3. Training on simulated photos does not carry to real photos (Method, motivating experiment)

| # | question | table / figure | owner | status |
|---|---|---|---|---|
| 5 | Pipeline found rate on real photos, uni2 features: slidewin (untrained), WinConv, WinViT vit512 (trained on simulations), /2009, mask hest_ft | motivating table (the uni2 row of the stage 2 ladder) | A (`A_phenomenon.py`) | jobs pending |
| 6 | Where does the drop occur? Paired R@100 WinViT − slidewin per simulator and on photos | `A/1_gain_by_domain/gain_by_domain_realistic.png` | A | done |

→ simulation does not close the gap: what is invariant between photo and WSI?

### 4. What crosses the gap (Method, signals and CoAE)

| # | question | table / figure | owner | status |
|---|---|---|---|---|
| 7 | Which signals are invariant and discriminative | `C/3_signal_r100/signal_r100.png`, `C/2_tolerance/photo/tolerance_realistic.png` (figure only, no table) | C | done |
| 8 | CoAE trained on those signals: which loss term matters | CoAE variant table: xP2, xPV2.weightV1, xV2.weightV1, plus RP2 vs xP2 (reconstruction adds nothing); uni2 as reference; each with slidewin and WinViT vit512; `D/1_zplane/z_plane_raw.png` | D | table pending |
| 9 | Does CoAE turn the training gain positive on photos | `B/1_arms_by_source/gain_by_domain_realistic.png`, `arms_by_source_realistic.png` | B | done |

→ accuracy is there; what about speed and storage?

### 5. Accurate, fast and small (Method)

| # | question | table / figure | owner | status |
|---|---|---|---|---|
| 10 | Routes of sliding-window retrieval and why WinViT: slidewin (FM), slidewin on the CoAE latent map (per-cell, slow, large), phasetiles (signals directly, accurate but slower), WinViT vit512 on CoAE xP2 | found, s/photo, map size per slide; plus the stage 2 ladder (uni2 / xP2 × slidewin, WinConv, WinViT vit512); all photos, mask hest_ft; `S/1_phasetiles_search/found_vs_cost.png` | S | jobs pending; map size not measured |
| 11 | Stage 3: how to confirm and speed up | single SIFT, Cascaded Lists, Cascaded Lists without NCC Early Stopping after WinViT vit512 xP2, mask hest_ft: found, stage 3 s/photo, windows checked | ablation | jobs pending |

### 6. Results (Experiments, Ablation)

| # | question | table | owner | status |
|---|---|---|---|---|
| 12 | Pipeline vs Exhaustive Scan and other FMs, mask hest_ft, 2009 photos, edge1024 | main table rows: Exhaustive Scan ds4 and ds8 (tissue box, mask hest); prototype + slidewin uni2 cls_avg; prototype + slidewin gigapath cls_avg; prototype + WinViT xP2 vit512. Columns: found, R@1/10/30/100 (— for Exhaustive Scan), s/photo (1 GPU + 1 CPU, map prebuilt), map build s/slide. Note: Exhaustive Scan searches the larger tissue box | `main_table/` | jobs pending |
| 13 | Stage 1: knn vs prototype | knn + slidewin uni2 vs prototype + slidewin uni2, Ki67 (all photos) and PLISM, mask hest_ft | ablation | jobs pending |
| 14 | vit512 vs vit1024 | found, R@K, s/photo, parameters, map memory (screening subset, found / 729) | ablation | memory not measured |
| 15 | H&E generalisation | PLISM | — | waits for HE50 |

Appendix: name table; WinViT training repeatability (two reruns, seed noise); stage 3 details.

## Chapters

Introduction (two images, localization, why it is hard, contributions; Figure 1 = one place as photo and WSI) → Related
work → Problem (matcher cost table, rot) → Method (pipeline, simulated photos, stage 1, stage 2, motivating experiment,
CoAE, routes of window retrieval, stage 3, Exhaustive Scan) → Experiments (protocol, main comparison, PLISM) → Ablation
(stage 1, stage 2 ladder, FM against CoAE with the variant table, stage 3, vit512 against vit1024) → Discussion →
Conclusion → Appendix.

## Slides (oral defence)

1. Microscope and WSI: what each image has and lacks (Figure 1) → the task.
2. The task: photo + WSI in, region out.
3. Why it is hard: time and memory (matcher cost table), no position labels, unknown scale and rotation, domain gap.
4. Pipeline overview: which stage answers which difficulty.
5. Stage 1 (scale) and stage 3 (Cascaded Lists).
6. Stage 2's problem: the motivating experiment.
7. Invariant signals → CoAE: signal figures (C), the ladder flip, routes.
8. Main table.
9. Ablations: stage 1, stage 3, vit size, CoAE variants.
10. PLISM.
11. Conclusion and limitations.

## Open items

- Figures from the author: stage 3 architecture, CoAE architecture.
- Bib style with DOIs (`plainnat`)?
- Unify the names winembed / WinConv?
