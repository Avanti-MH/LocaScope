"""Where a confirmed photo's homography (photo px -> level-0 px) comes from, and the tables it is read from: the checklists a person confirmed, the stage 3 entries and answer tables
of the cached RealTest job.

The strategy table `H_SOURCES` is tried in the order the evaluation set's `h_sources` gives:

    gt      the merged ground truth of `LocalizationAccuracy` (the accepted pseudo H*, else the user's landmark H), read from `HSourceConfig.gt_dir`
    stage3  the stage 3 homography of an arm the checklist row lists, read from the cached RealTest entry (`HSourceConfig.stage3_job`)

A source gives candidates (each with what it requires of its fit: a ground-truth H is accepted by its own rules, a stage 3 H must correlate with its scan by `min_ncc`),
and says what its answers of a slide come from (`fingerprint`).
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

from locascope.cli.metrics.LocalizationAccuracy import (CENTRE_TOL_PX, HUMAN_DIR, PSEUDO_GT_FILE, PSEUDO_GT_LOO_FILE, GtTable, photo_to_level0, read_combined_gt,
                                                        read_gt_geometry)
from locascope.core.cache.Cache import Address
from locascope.core.config.ConfigIdentity import file_fingerprint, short_id

from ExpAndVisualization.core.registry import register


# ----------------------------------------------------------------------------------------------------------------------------------
# the tables: stage 3 entries, answer rows, the checklist
# ----------------------------------------------------------------------------------------------------------------------------------

def stage3_entries(job: str, s1: str, s2: str) -> List[Tuple[Address, Path]]:
    """The stage 3 entries of the cache of `job` for the arm `s1 | s2` (globs of the `stage1=` and `stage2=` values): each one's address
    (`slide/seg/region/photos/stage1/stage2`) and its directory, in the order of the levels (slide, seg, region, photos, stage1, stage2, each
    sorted)."""
    out: List[Tuple[Address, Path]] = []
    root: Address = Address(job)
    slide: str
    seg: str
    region: str
    photos: str
    one: str
    two: str
    for slide in root.children('slide'):
        a_slide: Address = root.at(slide=slide)
        for seg in a_slide.children('seg'):
            a_seg: Address = a_slide.at(seg=seg)
            for region in a_seg.children('region'):
                a_region: Address = a_seg.at(region=region)
                for photos in a_region.children('photos'):
                    a_photos: Address = a_region.at(photos=photos)
                    for one in a_photos.children('stage1'):
                        if not fnmatch.fnmatchcase(one, s1):
                            continue
                        a_one: Address = a_photos.at(stage1=one)
                        for two in a_one.children('stage2'):
                            if not fnmatch.fnmatchcase(two, s2):
                                continue
                            a_two: Address = a_one.at(stage2=two)
                            if a_two.entry('stage3').dir.is_dir():
                                out.append((a_two, a_two.entry('stage3').dir))
    return out


#: the separator of the arms in a checklist row's `arm` cell: the arms whose answer agreed on that place, one row each place (the demo's `verify_rules.ARM_SEP`);
#: an arm id carries `|`. A row a person placed by hand has the cell `manual`.
ARM_SEP: str = ';'

#: level-0 px: an answer (or an H) is at the checklist's confirmed place when its centre is within this (the repo's centre32 rule)
CHECKLIST_TOL_PX: float = CENTRE_TOL_PX


def checklist_arms(cell: Any) -> List[Tuple[str, str, str]]:
    """The (stage 1 id, stage 2 id, stage 3 id) of every arm of a checklist row's `arm` cell, in the cell's order (`ARM_SEP`); an arm with no stage 1 or no stage 2
    gives none; a missing stage 3 id is ''. A cell with no arm (`manual`) gives none."""
    arms: List[Tuple[str, str, str]] = []
    one: str
    for one in str(cell).split(ARM_SEP):
        parts: Dict[str, str] = dict(p.partition('=')[::2] for p in one.split('|'))
        if 'stage1' in parts and 'stage2' in parts:
            arms.append((parts['stage1'], parts['stage2'], parts.get('stage3', '')))
    return arms


def checklist_arm_pairs(cell: Any) -> List[Tuple[str, str]]:
    """The (stage 1 id, stage 2 id) of every arm of the cell (the scope tool's view of `checklist_arms`)."""
    return [(a, b) for a, b, _ in checklist_arms(cell)]


def answer_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The answer rows of a stage 3 `answer_*.csv` / `output_*.csv`. The writers (`locate_photo.add_answer`, FullScan, the benches) put one row for every photo:
    an answer row (`rank`, `confidence`, ...) or an error row (`error` set: `no candidates`, `stage 3 failed`, ...), and the table's columns are the union of its rows, so
    a table in which no photo has an answer has no `rank` column at all. Only the rows with a `rank` are answers; no such row gives the empty frame."""
    if 'rank' not in table.columns:
        return table.iloc[0:0]
    return table[table['rank'].notna()]


def stage3_rows(stage3: Path, stage3_id: Optional[str]) -> pd.DataFrame:
    """The answer rows of a stage 3 entry merged with their output rows on (index, rank): `answer_<id>.csv` and `output_<id>.csv` (None: the first of each, what
    `chosen_checklist` always read). No answer in either file gives the empty answer frame."""
    a_path: Path = next(stage3.glob('answer_*.csv')) if stage3_id is None else stage3 / f'answer_{stage3_id}.csv'
    o_path: Path = next(stage3.glob('output_*.csv')) if stage3_id is None else stage3 / f'output_{stage3_id}.csv'
    answer: pd.DataFrame = answer_rows(pd.read_csv(a_path))
    output: pd.DataFrame = answer_rows(pd.read_csv(o_path))
    if not len(answer) or not len(output):
        return answer.iloc[0:0]
    return answer.merge(output, on=['index', 'rank'], how='inner', suffixes=('', '_o'))


def stage3_h_l0(r: pd.Series) -> np.ndarray:
    """The homography (photo px -> level-0 px) of a merged answer row (`stage3_rows`): T(crop) S(ds) H, H = `h00 .. h22` (photo px -> px of the candidate crop at ds)."""
    h: np.ndarray = np.array([[r['h00'], r['h01'], r['h02']], [r['h10'], r['h11'], r['h12']], [r['h20'], r['h21'], r['h22']]], dtype=np.float64)
    ds: float = float(r['ds'])
    to_l0: np.ndarray = np.array([[ds, 0.0, float(r['crop_x0'])], [0.0, ds, float(r['crop_y0'])], [0.0, 0.0, 1.0]])
    return to_l0 @ h


def found_rows(table: pd.DataFrame, index: int, min_conf: float) -> pd.DataFrame:
    """The answer rows of photo `index` that count as found, best rank first: a fit (not retrieval only, `h00`) with confidence >= `min_conf`; NaN is never found."""
    if not len(table) or 'h00' not in table.columns:
        return table.iloc[0:0]
    hit: pd.DataFrame = table[(table['index'] == index) & (table['retrieval_only'] == 0) & table['h00'].notna()
                              & table['confidence'].notna() & (table['confidence'] >= min_conf)]
    return hit.sort_values('rank')


def confirmed_rows(ck_dir: str, slide: str) -> pd.DataFrame:
    """The checklist rows a person confirmed (`correct` == 1): index, x0, y0 (the level-0 centre of the confirmed place), level, ds, arm; empty where the slide has
    no checklist file."""
    cols: List[str] = ['index', 'x0', 'y0', 'level', 'ds', 'arm']
    path: Path = Path(ck_dir) / f"{slide.replace(',', '_')}_mrxs.csv"
    if not path.is_file():
        return pd.DataFrame(columns=cols)
    ck: pd.DataFrame = pd.read_csv(path)
    return ck[ck['correct'] == 1][cols].reset_index(drop=True)


def chosen_checklist(stage3: Path, slide: str, ck_dir: str, tol: float) -> pd.DataFrame:
    """The photos of one slide whose answer a person confirmed (the checklist's `correct` rows), with the homography and crop of this
    stage 3 entry, where the entry's own answer is that place (within `tol` level-0 px of the checklist's position) and fitted a
    homography. No confidence or inlier bar: the confirmed place is the evidence, and the fit's quality is checked after, by the
    photo and its scan (invH) correlating (`min_ncc`)."""
    rows: pd.DataFrame = stage3_rows(stage3, None)
    if not len(rows):                                            # no photo of this entry has an answer: nothing was confirmed against it
        return rows
    ck_path: Path = Path(ck_dir) / f"{slide.replace(',', '_')}_mrxs.csv"
    if not ck_path.is_file():
        return rows.iloc[0:0]
    ck: pd.DataFrame = pd.read_csv(ck_path)
    ck = ck[ck['correct'] == 1].set_index('index')
    rows = rows[(rows['retrieval_only'] == 0) & rows['h00'].notna() & rows['index'].isin(ck.index)].reset_index(drop=True)
    at: pd.DataFrame = ck.loc[rows['index']]
    near: np.ndarray = np.hypot(rows['x0'].to_numpy() - at['x0'].to_numpy(), rows['y0'].to_numpy() - at['y0'].to_numpy()) <= tol
    return rows[near].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------------------------------
# the sources of a photo's homography
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class HSourceConfig:
    """What the H sources read from: the cache job whose stage 3 entries the `stage3` source reads, the NCC it requires of its fit, the directory of `pseudo_gt.csv` (None:
    the `gt` source gives nothing, said)."""
    stage3_job: str = 'RealTest'
    min_ncc: float = 0.6                  # the `stage3` source only (the found criterion); gt H's are accepted by their own rules
    gt_dir: Optional[Path] = None


@dataclass(frozen=True)
class HCandidate:
    h_l0: np.ndarray          # photo px -> level-0 px
    origin: str               # 'gt:pseudo' | 'gt:human' | 'stage3:<stage2 id>'
    min_ncc: float            # what the caller requires of it (gt: -inf; stage3: cfg.min_ncc)


class HSource(Protocol):
    name: str

    def candidates(self, slide: str, index: int, row: pd.Series, photo_hw: Tuple[int, int]) -> List[HCandidate]: ...
    def fingerprint(self, slide: str, rows: pd.DataFrame) -> str: ...      # what its H's of the slide come from


H_SOURCES: Dict[str, Callable[[HSourceConfig], HSource]] = {}


@register(H_SOURCES, 'gt')
class GtHomography:
    """The merged ground truth: `read_combined_gt` (a photo's pseudo H* where accepted, else its human landmark H) with the photo's frame (`read_gt_geometry`),
    both read once. A photo is found by (slide, index); its H must have been made on a photo of the size the file has."""
    name: str = 'gt'

    def __init__(self, cfg: HSourceConfig) -> None:
        self.cfg: HSourceConfig = cfg
        self.table: Optional[GtTable] = None
        self.geo: Optional[pd.DataFrame] = None
        self.uid: Dict[Tuple[str, int], str] = {}
        if cfg.gt_dir is None:
            print('gt H source: no gt_dir was given, it gives no homography', flush=True)
            return
        self.table = read_combined_gt(cfg.gt_dir)
        self.geo = read_gt_geometry(cfg.gt_dir)
        if self.geo is not None:
            self.uid = {(str(r['slide']), int(r['index'])): str(uid) for uid, r in self.geo.iterrows()}

    def candidates(self, slide: str, index: int, row: pd.Series, photo_hw: Tuple[int, int]) -> List[HCandidate]:
        uid: Optional[str] = self.uid.get((slide, index))
        if uid is None or self.table is None or self.geo is None or uid not in self.table.full:
            return []
        g: pd.Series = self.geo.loc[uid]
        if (int(g['photo_h']), int(g['photo_w'])) != tuple(photo_hw):
            return []
        h_common: np.ndarray = self.table.full[uid][0].H_l0
        return [HCandidate(photo_to_level0(h_common, g), 'gt:human' if uid in self.table.human else 'gt:pseudo', float('-inf'))]

    def fingerprint(self, slide: str, rows: pd.DataFrame) -> str:
        if self.cfg.gt_dir is None:
            return 'none'
        parts: List[str] = []
        f: str
        for f in (PSEUDO_GT_FILE, PSEUDO_GT_LOO_FILE):
            p: Path = self.cfg.gt_dir / f
            parts.append(file_fingerprint(p) if p.is_file() else '')
        i: int
        for i in sorted(int(x) for x in rows['index']):
            lm: Path = Path(HUMAN_DIR) / f'{slide}_{i}.csv'
            parts.append(f'{i}:{file_fingerprint(lm) if lm.is_file() else ""}')
        return short_id(parts)


@register(H_SOURCES, 'stage3')
class Stage3Homography:
    """The stage 3 homography of each arm the checklist row lists (`checklist_arms`), in the cell's order: the entry of (slide, stage 1 id, stage 2 id) in the
    cache of `cfg.stage3_job`, its answer row of the photo (an answer with a fit, not retrieval only), h_l0 = T(crop) S(ds) H."""
    name: str = 'stage3'

    def __init__(self, cfg: HSourceConfig) -> None:
        self.cfg: HSourceConfig = cfg
        self.by_arm: Dict[Tuple[str, str], Dict[str, List[Path]]] = {}      # (stage 1 id, stage 2 id) -> slide -> its stage 3 directories
        self.tables: Dict[Tuple[Path, str], pd.DataFrame] = {}

    def directory(self, slide: str, s1: str, s2: str) -> Optional[Path]:
        if (s1, s2) not in self.by_arm:
            found: Dict[str, List[Path]] = {}
            a: Address
            d: Path
            for a, d in stage3_entries(self.cfg.stage3_job, s1, s2):
                found.setdefault(dict(a.levels)['slide'], []).append(d)
            self.by_arm[(s1, s2)] = found
        dirs: List[Path] = self.by_arm[(s1, s2)].get(slide, [])
        if len(dirs) > 1:
            raise ValueError(f'{slide}: more than one {self.cfg.stage3_job} stage 3 entry for stage 1 {s1}, stage 2 {s2}: {[str(d) for d in dirs]}')
        return dirs[0] if dirs else None

    def rows(self, d: Path, s3: str) -> Optional[pd.DataFrame]:
        """The answer rows (merged with their output rows) of the stage 3 id `s3` in directory `d`; None where its files are not there."""
        if not ((d / f'answer_{s3}.csv').is_file() and (d / f'output_{s3}.csv').is_file()):
            return None
        if (d, s3) not in self.tables:
            self.tables[(d, s3)] = stage3_rows(d, s3)
        return self.tables[(d, s3)]

    def candidates(self, slide: str, index: int, row: pd.Series, photo_hw: Tuple[int, int]) -> List[HCandidate]:
        out: List[HCandidate] = []
        s1: str
        s2: str
        s3: str
        for s1, s2, s3 in checklist_arms(row['arm']):
            d: Optional[Path] = self.directory(slide, s1, s2)
            table: Optional[pd.DataFrame] = self.rows(d, s3) if d is not None and s3 else None
            if table is None or not len(table):
                continue
            hit: pd.DataFrame = table[(table['index'] == index) & (table['retrieval_only'] == 0) & table['h00'].notna()].sort_values('rank')
            if not len(hit):
                continue
            out.append(HCandidate(stage3_h_l0(hit.iloc[0]), f'stage3:{s2}', self.cfg.min_ncc))
        return out

    def fingerprint(self, slide: str, rows: pd.DataFrame) -> str:
        parts: List[str] = []
        r: pd.Series
        for _, r in rows.iterrows():
            s1: str
            s2: str
            s3: str
            for s1, s2, s3 in checklist_arms(r['arm']):
                d: Optional[Path] = self.directory(slide, s1, s2)
                if d is None or not s3:
                    continue
                f: str
                for f in (f'answer_{s3}.csv', f'output_{s3}.csv'):
                    if (d / f).is_file():
                        parts.append(f'{d.parent.name}/{f}:{file_fingerprint(d / f)}')
        return short_id(sorted(set(parts)))
