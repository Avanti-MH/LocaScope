"""phasetiles, step 0: which photo to walk through the demo with.

Reads the RealTest cache entry of the phasetiles arm the report counts (stage 1 the prototype, stage 2 `phasetiles:localphase`, stage 3
sift ncc-stop) and lists, for every photo a person confirmed AND phasetiles' answer lies at (the repo's `chosen_checklist`, the stage 3
scope's tolerance): the stage 2 rank of the confirmed place (`cropbox.hit_ranks`: the best listed window of the true rotation whose centre lies within one tile of it; NaN when none
is listed; `rank_any_rot` ignores the rotation; `s3_rank`, `s3_rot` are the window stage 3 localized from), the true rotation (`cropbox.true_rotation`: the homography's
angle snapped to 0/90/180/270; `snap_err_deg` the snap's distance), the photo's zoom against level 0 (1 / sqrt|det| of the
fitted homography's linear part times the photo's downsample ds, level-0 px per photo px), the inliers, and whether the merged ground truth has an accepted pseudo GT.

It writes candidates.tsv, prints the photos whose stage 3 row's rank or rotation differs from the true place's, and suggests the main photo (the user decides):
    main      rank 1, zoom within ZOOM_MAIN of the typical value, accepted pseudo GT, the most inliers (a clear case)

Usage (a compute node; never the login node):  python -m ExpAndVisualization.phasetiles.s00_pick <out dir>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from locascope.paths import RESULT_DIR

from ExpAndVisualization.core.paths import CHECKLISTS
from ExpAndVisualization.core.slides.homographies import CHECKLIST_TOL_PX, confirmed_rows, stage3_entries, stage3_rows
from ExpAndVisualization.phasetiles import cropbox

CACHE_JOB: str = 'RealTest'
STAGE1_GLOB: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-*'
STAGE2_GLOB: str = 'phasetiles-raw-localphase-cf65f987a76f50ec'           # the entry of LocalizationReport's phasetiles row
STAGE3_ID: str = 'sift-nn-ratio-magsac-ncc-stop-b98e8f7c9605ab00'         # its stage 3 (sift ncc-stop)
CK_DIR: str = str(CHECKLISTS)
TOL_PX: float = CHECKLIST_TOL_PX                                                # found = the answer within CHECKLIST_TOL_PX level-0 px of the checklist's place
PSEUDO_GT: str = os.path.join(RESULT_DIR, 'ExpStage3Scope', 'pseudo_gt.csv')
ZOOM_MAIN: Tuple[float, float] = (1.08, 1.16)                             # the main example's zoom: this dataset's typical ~1.12


def det_of(r: pd.Series) -> float:
    """The determinant of the fitted homography's linear part (h00 h11 - h01 h10) of a merged answer row."""
    return float(r['h00'] * r['h11'] - r['h01'] * r['h10'])


def zoom_of(r: pd.Series) -> float:
    """Photo px -> level px of the fitted homography's linear part, inverted, times ds: how much the photo is magnified against level 0 (a level-2 photo shows ~4.4)."""
    return float(1.0 / np.sqrt(abs(det_of(r))) * float(r['ds']))


def found_rows(stage3: Path, slide: str) -> pd.DataFrame:
    """This entry's STAGE3_ID answers (the repo's `stage3_rows`: answer + output merged) of the photos a person confirmed, where the answer lies within
    TOL_PX level-0 px of the checklist's place and a homography was fitted (what `chosen_checklist` keeps, but for the named stage 3, not the first file)."""
    if not (stage3 / f'answer_{STAGE3_ID}.csv').is_file():
        return pd.DataFrame()
    rows: pd.DataFrame = stage3_rows(stage3, STAGE3_ID)
    ck: pd.DataFrame = confirmed_rows(CK_DIR, slide).set_index('index')
    if not len(rows) or not len(ck):
        return rows.iloc[0:0]
    rows = rows[(rows['retrieval_only'] == 0) & rows['h00'].notna() & rows['index'].isin(ck.index)].reset_index(drop=True)
    at: pd.DataFrame = ck.loc[rows['index']]
    near: np.ndarray = np.hypot(rows['x0'].to_numpy() - at['x0'].to_numpy(), rows['y0'].to_numpy() - at['y0'].to_numpy()) <= TOL_PX
    return rows[near].reset_index(drop=True)


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pseudo: pd.DataFrame = pd.read_csv(PSEUDO_GT, usecols=['slide', 'index', 'status'])
    accepted: set = {(str(s), int(i)) for s, i, st in pseudo.itertuples(index=False) if st == 'accepted'}
    parts: List[pd.DataFrame] = []
    for addr, stage3 in stage3_entries(CACHE_JOB, STAGE1_GLOB, STAGE2_GLOB):
        slide: str = dict(addr.levels)['slide']
        if not (stage3 / f'answer_{STAGE3_ID}.csv').is_file():
            continue
        rows: pd.DataFrame = found_rows(stage3, slide)
        if not len(rows):
            continue
        lst: pd.DataFrame = cropbox.stage2_list(stage3)
        turns: List[Tuple[int, float]] = [cropbox.true_rotation(float(r['h00']), float(r['h01']), float(r['h10']), float(r['h11'])) for _, r in rows.iterrows()]
        hits: List[Tuple[float, float]] = [cropbox.hit_ranks(lst, int(r['index']), (float(r['x0']), float(r['y0'])), cropbox.TILE_PX * float(r['ds']), rot)
                                           for (_, r), (rot, _) in zip(rows.iterrows(), turns)]
        t: pd.DataFrame = pd.DataFrame({'slide': slide, 'index': rows['index'].astype(int), 'rank': [h[0] for h in hits], 'rank_any_rot': [h[1] for h in hits],
                                        'rotation': [tr[0] for tr in turns], 'snap_err_deg': [tr[1] for tr in turns],
                                        's3_rank': rows['rank'].astype(int), 's3_rot': rows['rotation'].astype(int), 'n_inliers': rows['n_inliers'],
                                        'zoom': [zoom_of(r) for _, r in rows.iterrows()], 'x0': rows['x0'], 'y0': rows['y0'],
                                        'level': rows['level'], 'ds': rows['ds'], 'entry': str(stage3)})
        parts.append(t)
    if not parts:
        print('no confirmed phasetiles answers found: check STAGE2_GLOB / STAGE3_ID', flush=True)
        return 1
    c: pd.DataFrame = pd.concat(parts, ignore_index=True)
    c['pseudo_gt'] = [(s, i) in accepted for s, i in zip(c['slide'], c['index'])]
    c = c.sort_values(['rank', 'n_inliers'], ascending=[True, False]).reset_index(drop=True)
    c.to_csv(out / 'candidates.tsv', sep='\t', index=False)
    print(f'{len(c)} confirmed photos phasetiles found ({c["slide"].nunique()} slides); rank 1: {(c["rank"] == 1).sum()}; not listed: {int(c["rank"].isna().sum())}; '
          f'zoom median {c["zoom"].median():.3f} [{c["zoom"].quantile(0.1):.3f}, {c["zoom"].quantile(0.9):.3f}]; pseudo GT accepted {int(c["pseudo_gt"].sum())}', flush=True)
    differ: pd.DataFrame = c[~((c['s3_rank'] == c['rank']) & (c['s3_rot'] == c['rotation']))]
    print(f'stage 3 row\'s rank/rotation differs from the true place\'s: {len(differ)} of {len(c)} photos', flush=True)
    print(differ[['slide', 'index', 's3_rank', 's3_rot', 'rank', 'rotation', 'rank_any_rot', 'snap_err_deg']].to_string(index=False), flush=True)
    m: pd.DataFrame = c[(c['rank'] == 1) & c['zoom'].between(*ZOOM_MAIN) & c['pseudo_gt']].sort_values('n_inliers', ascending=False)
    print('main candidates (rank 1, typical zoom, pseudo GT; most inliers first):', flush=True)
    print(m.head(8)[['slide', 'index', 'rank', 'rotation', 'zoom', 'n_inliers']].to_string(index=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
