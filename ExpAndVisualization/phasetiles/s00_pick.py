"""phasetiles, step 0: which photos to walk through the demo with.

Reads the RealTest cache entry of the phasetiles arm the report counts (stage 1 the prototype, stage 2 `phasetiles:localphase`, stage 3
sift ncc-stop) and lists, for every photo a person confirmed AND phasetiles' answer lies at (the repo's `chosen_checklist`, the stage 3
scope's tolerance): the stage 2 rank of the confirmed window, the rotation, the photo's zoom against level 0 (1 / sqrt|det| of the
fitted homography's linear part times the photo's downsample ds, level-0 px per photo px), the inliers, and whether the merged ground truth has an accepted pseudo GT.

It writes candidates.tsv and prints two suggestions (the user decides):
    main      rank 1, zoom within ZOOM_MAIN of the typical value, accepted pseudo GT, the most inliers (a clear case)
    contrast  found below rank 1, with a window ranked above it that lies FOV_MIN..FOV_MAX FoV from the confirmed place (a distractor in the same tissue):
              contrast_candidates.tsv lists every such photo, the ones nearest the wanted distance first (FoV = the long side of the photo's level-0 footprint)

Usage (a compute node; never the login node):  python -m ExpAndVisualization.phasetiles.s00_pick <out dir>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
TYPICAL: Tuple[float, float] = ZOOM_MAIN                                  # the zoom against its own level (zoom / ds) the contrast is judged typical by
TOP_PRINT: int = 10                                                       # the contrast table's rows printed


def det_of(r: pd.Series) -> float:
    """The determinant of the fitted homography's linear part (h00 h11 - h01 h10) of a merged answer row."""
    return float(r['h00'] * r['h11'] - r['h01'] * r['h10'])


def zoom_of(r: pd.Series) -> float:
    """Photo px -> level px of the fitted homography's linear part, inverted, times ds: how much the photo is magnified against level 0 (a level-2 photo shows ~4.4)."""
    return float(1.0 / np.sqrt(abs(det_of(r))) * float(r['ds']))


def contrast_table(c: pd.DataFrame) -> pd.DataFrame:
    """One row per found photo below rank 1: the windows the whole slide's list ranks above its true window (distance in FoV from the confirmed place), the
    rival among them (FOV_MIN..FOV_MAX FoV, nearest FOV_WANT) and how large the crop that holds it is (cropbox), the nearest-to-wanted rivals first."""
    rows: List[Dict[str, Any]] = []
    entry: str
    g: pd.DataFrame
    for entry, g in c[c['rank'] > 1].groupby('entry'):
        lst: pd.DataFrame = cropbox.stage2_list(Path(entry))
        r: pd.Series
        for _, r in g.iterrows():
            index: int = int(r['index'])
            rank: int = int(r['rank'])
            ds: float = float(r['ds'])
            centre: Tuple[float, float] = (float(r['x0']), float(r['y0']))
            me: pd.Series = lst[(lst['index'] == index) & (lst['rank'] == rank)].iloc[0]
            true_wh: Tuple[float, float] = (float(me['w0']) / ds, float(me['h0']) / ds)
            fov: float = cropbox.fov_l0(float(me['w0']), float(me['h0']), float(r['det']))
            ab: pd.DataFrame = cropbox.above(lst, index, rank, centre, fov)
            rv: Optional[pd.Series] = cropbox.rival(ab)
            base: Tuple[int, int, int, int] = cropbox.crop_box(true_wh, ds, centre, (cropbox.MARGIN_PX, cropbox.MARGIN_PX))
            box: Tuple[int, int, int, int] = cropbox.crop_box(true_wh, ds, centre, cropbox.margins(true_wh, ds, centre, rv))
            has: bool = rv is not None
            rows.append({'slide': r['slide'], 'index': index, 'rank': rank, 'level': int(r['level']), 'rotation': int(r['rotation']), 'zoom': float(r['zoom']),
                         'pseudo_gt': bool(r['pseudo_gt']), 'n_inliers': r['n_inliers'], 'n_above': len(ab),
                         'nearest_px': float(ab['d_px'].min()) if len(ab) else float('nan'), 'nearest_fov': float(ab['d_fov'].min()) if len(ab) else float('nan'),
                         'n_near': int((ab['d_fov'] < cropbox.FOV_MIN).sum()), 'n_rival': int(ab['d_fov'].between(cropbox.FOV_MIN, cropbox.FOV_MAX).sum()),
                         'has_rival': has, 'rival_rank': int(rv['rank']) if has else None, 'rival_rotation': int(rv['rotation']) if has else None,
                         'rival_score': float(rv['score']) if has else None, 'rival_d_px': float(rv['d_px']) if has else None,
                         'rival_d_fov': float(rv['d_fov']) if has else None, 'gap': cropbox.fov_gap(float(rv['d_fov'])) if has else float('inf'),
                         'n_in_base': int(cropbox.inside(ab, base, ds).sum()), 'n_in_crop': int(cropbox.inside(ab, box, ds).sum()),
                         'crop_mp': box[2] * box[3] / 1e6, 'typical': bool(TYPICAL[0] <= float(r['zoom']) / ds <= TYPICAL[1])})
    t: pd.DataFrame = pd.DataFrame(rows)
    return t.sort_values(['has_rival', 'gap', 'rank', 'level', 'typical', 'n_in_crop'], ascending=[False, True, True, True, False, False]).reset_index(drop=True)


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
        t: pd.DataFrame = pd.DataFrame({'slide': slide, 'index': rows['index'].astype(int), 'rank': rows['rank'].astype(int),
                                        'rotation': rows['rotation'], 'n_inliers': rows['n_inliers'],
                                        'zoom': [zoom_of(r) for _, r in rows.iterrows()], 'det': [det_of(r) for _, r in rows.iterrows()], 'x0': rows['x0'], 'y0': rows['y0'],
                                        'level': rows['level'], 'ds': rows['ds'], 'entry': str(stage3)})
        parts.append(t)
    if not parts:
        print('no confirmed phasetiles answers found: check STAGE2_GLOB / STAGE3_ID', flush=True)
        return 1
    c: pd.DataFrame = pd.concat(parts, ignore_index=True)
    c['pseudo_gt'] = [(s, i) in accepted for s, i in zip(c['slide'], c['index'])]
    c = c.sort_values(['rank', 'n_inliers'], ascending=[True, False]).reset_index(drop=True)
    c.to_csv(out / 'candidates.tsv', sep='\t', index=False)
    print(f'{len(c)} confirmed photos phasetiles found ({c["slide"].nunique()} slides); rank 1: {(c["rank"] == 1).sum()}; '
          f'zoom median {c["zoom"].median():.3f} [{c["zoom"].quantile(0.1):.3f}, {c["zoom"].quantile(0.9):.3f}]; pseudo GT accepted {int(c["pseudo_gt"].sum())}', flush=True)
    m: pd.DataFrame = c[(c['rank'] == 1) & c['zoom'].between(*ZOOM_MAIN) & c['pseudo_gt']].sort_values('n_inliers', ascending=False)
    print('main candidates (rank 1, typical zoom, pseudo GT; most inliers first):', flush=True)
    print(m.head(8)[['slide', 'index', 'rank', 'rotation', 'zoom', 'n_inliers']].to_string(index=False), flush=True)
    t: pd.DataFrame = contrast_table(c)
    t.to_csv(out / 'contrast_candidates.tsv', sep='\t', index=False)
    print(f'contrast candidates: {len(t)} found photos with rank > 1; {int(t["has_rival"].sum())} with an above-ranked window '
          f'{cropbox.FOV_MIN:g}..{cropbox.FOV_MAX:g} FoV away (FoV = long side of the level-0 footprint)', flush=True)
    shown: List[str] = ['slide', 'index', 'rank', 'level', 'rotation', 'zoom', 'n_above', 'n_near', 'rival_rank', 'rival_d_fov', 'rival_d_px', 'nearest_px',
                        'n_in_base', 'n_in_crop', 'crop_mp', 'pseudo_gt']
    print(t.head(TOP_PRINT)[shown].to_string(index=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
