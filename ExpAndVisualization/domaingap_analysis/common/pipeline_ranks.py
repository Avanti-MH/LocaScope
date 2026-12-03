"""The pipeline's stage 2 ranks of the real photos of an evaluation set, read from the screening cache (`ExpRealTest`), for the card-against-pipeline check of E (`E_closed_loop`).

A stage 2 entry's `stage2/output_<entry>.csv` lists, for every photo of a slide, its candidate windows by `rank`: `x0`, `y0` the window's top-left and `w0`, `h0` its size
(level-0 px), `rotation` its quarter turn in degrees. The truth of a photo is the level-0 centre `(x0, y0)` of `queries.tsv` and the turn `90 * k_raw` (the turn `B_intervention`
gives its shots as `Truth.rot`). The rank of the truth is the rank of the first candidate whose centre is within `tol_l0` of it. The stage 3 answer tables of the same
entry say which photos were run and which were found (`FOUND_NCC`). Only imports the repo's and `core/screening.py`'s readers; it changes neither.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.screening import DEFAULT_S1, FOUND_NCC, entry_names, one
from ExpAndVisualization.core.slides.homographies import answer_rows

JOB: str = 'ExpRealTest'                       # the cache of the screening runs
NEAR_L1_PX: float = 256.0                      # a window whose centre is this many level px from the truth counts as the truth's window (stage 3's tolerance)
LIST_LEN: int = 1000                           # the length of a stage 2 list (`n_listed`)

LISTS: Dict[Tuple[str, str, str], Dict[str, pd.DataFrame]] = {}      # (job, s1, entry) -> slide -> the stage 2 candidate table


def entry_of(job: str, s1: str, s2_prefix: str) -> str:
    """The one stage 2 entry name of the cache starting with `s2_prefix` (stops when there are none or several)."""
    return one(s2_prefix, list(entry_names(job, s1)), f'stage 2 of {job}')


def slide_dirs(job: str, s1: str, entry: str) -> Dict[str, Path]:
    """slide -> the stage 3 directory of the entry (its parent's parent holds `stage2/output_<entry>.csv`)."""
    return {slide: stage3 for slide, stage3 in entry_names(job, s1)[entry]}


def stage2_table(job: str, s1: str, entry: str, slide: str) -> pd.DataFrame:
    """The candidate table of every photo of one slide under one entry (read once)."""
    key: Tuple[str, str, str] = (job, s1, entry)
    if key not in LISTS:
        LISTS[key] = {}
    if slide not in LISTS[key]:
        stage3: Path = slide_dirs(job, s1, entry)[slide]
        path: Path = stage3.parent.parent / 'stage2' / f'output_{entry}.csv'
        t: pd.DataFrame = pd.read_csv(path, usecols=['index', 'rank', 'rotation', 'x0', 'y0', 'w0', 'h0'])
        t['cx0'] = t['x0'] + t['w0'] / 2.0
        t['cy0'] = t['y0'] + t['h0'] / 2.0
        LISTS[key][slide] = t
    return LISTS[key][slide]


def stage2_list(job: str, s1: str, s2_prefix: str, slide: str, index: int) -> Optional[pd.DataFrame]:
    """The stage 2 list of one photo under one arm: a row per candidate (`rank`, window centre `cx0` / `cy0` at level 0, `rotation`); None where the cache has no entry for the
    slide or the photo."""
    entry: str = entry_of(job, s1, s2_prefix)
    if slide not in slide_dirs(job, s1, entry):
        return None
    t: pd.DataFrame = stage2_table(job, s1, entry, slide)
    got: pd.DataFrame = t[t['index'] == index]
    return got if len(got) else None


def truth_rank(cands: pd.DataFrame, cx0: float, cy0: float, tol_l0: float, rotation: Optional[int]) -> float:
    """The rank of the first candidate whose centre is within `tol_l0` of (cx0, cy0) (and, when `rotation` is given, whose turn it is); inf where there is none."""
    near: np.ndarray = np.hypot(cands['cx0'].to_numpy() - cx0, cands['cy0'].to_numpy() - cy0) <= tol_l0
    if rotation is not None:
        near &= (cands['rotation'].to_numpy() % 360) == (rotation % 360)
    hit: pd.DataFrame = cands[near]
    return float(hit['rank'].min()) if len(hit) else float('inf')


def found_of_entry(job: str, s1: str, entry: str, s3_prefix: str) -> Dict[Tuple[str, int], bool]:
    """(slide, photo index) -> whether stage 3 found it, for every photo the entry's stage 3 table `answer_<s3_prefix>*.csv` has a row for (an answer row with a confidence
    >= FOUND_NCC is found; an error row is not)."""
    out: Dict[Tuple[str, int], bool] = {}
    slide: str
    stage3: Path
    for slide, stage3 in slide_dirs(job, s1, entry).items():
        files: List[Path] = [p for p in stage3.glob('answer_*.csv') if p.stem[len('answer_'):].startswith(s3_prefix)]
        if not files:
            continue
        if len(files) > 1:
            raise SystemExit(f'stage 3 prefix {s3_prefix!r} matches {[p.name for p in files]} in {stage3}')
        a: pd.DataFrame = pd.read_csv(files[0])
        won: pd.DataFrame = answer_rows(a)
        won = won[won['confidence'].astype(float) >= FOUND_NCC]
        found: set = {int(i) for i in won['index']}
        i: int
        for i in {int(i) for i in a['index']}:
            out[(slide, i)] = i in found
    return out


def photo_ranks(queries: pd.DataFrame, s2_prefix: str, s3_prefix: str, job: str = JOB, s1: str = DEFAULT_S1) -> pd.DataFrame:
    """One row per photo of `queries` (columns qid, slide, index, x0, y0, ds, k_raw) that the arm ran: `found` (stage 3), `rank_any` (the truth's rank in the stage 2 list over
    every turn, inf where it is not listed) and `rank_turn` (only the candidates of the photo's own turn `90 * k_raw`). A photo the arm did not run has no row."""
    entry: str = entry_of(job, s1, s2_prefix)
    ran: Dict[Tuple[str, int], bool] = found_of_entry(job, s1, entry, s3_prefix)
    rows: List[Dict[str, object]] = []
    q: pd.Series
    for _, q in queries.iterrows():
        key: Tuple[str, int] = (str(q['slide']), int(q['index']))
        if key not in ran:
            continue
        cands: Optional[pd.DataFrame] = stage2_list(job, s1, s2_prefix, key[0], key[1])
        if cands is None:
            continue
        tol: float = NEAR_L1_PX * float(q['ds'])
        rows.append({'qid': str(q['qid']), 'found': float(ran[key]),
                     'rank_any': truth_rank(cands, float(q['x0']), float(q['y0']), tol, None),
                     'rank_turn': truth_rank(cands, float(q['x0']), float(q['y0']), tol, 90 * int(q['k_raw']))})
    return pd.DataFrame(rows, columns=['qid', 'found', 'rank_any', 'rank_turn'])
