"""ExpAndVisualization / pseudogt: the pseudo ground truth of the screening photos (user 2026-11-28, Addendum v7; moved here from the scratch scope tool 2026-12-01).

One homography H* for each photo, made from the fits of five voters at step 0 and refined once by ECC, accepted only where the voters agree with it. The voters
(`VOTERS`: sift, aliked + LightGlue, loftr and roma in their own way, dedode-b) each fit the photo's 896 x 896 tissue square against the 896 x 896 slide crop read at
the photo's own level on the true place of the square (the 1:1 step-0 box, the photo as the pipeline gives it: upright). H0 = the median of every voter's fit, H1 = the
median of those within PSEUDO_CONSENSUS_PX of H0, H* = H1 refined by ECC (once, homography motion, grey) against the frame's own image; the photo is accepted where at least
PSEUDO_MIN_VOTERS voters are within PSEUDO_VALID_PX of H*. The leave-one-out ground truths (H* made without one voter) are what that voter's own method is scored against.

THE COMMON FRAME (every homography here is in it, and every reader of the files, `LocalizationAccuracy`, expects it): the photo's px are those of the upright 896 x 896 square
(`SquareBase.base`, x to the right, y down, pixel centres at integers); the reference's px are those of the virtual step-0 frame (`frame_of`: the crop of the case at its ds
and level, 896 x 896 px, read at level-0 origin `crop_l0`). A homography takes square px -> frame px; the level-0 position of a frame px (u, v) is
(frame_x0 + u * frame_ds, frame_y0 + v * frame_ds).

Inputs: the sample file (`--sample-list`, tab separated, columns slide, index, sq_x, sq_y, share: the photo and its tissue square; the scratch tool's MODE=draw wrote
result/ExpStage3Scope/samples/screen_all.tsv, this tool only reads it), the checklists and the RealTest / ExpRealTest caches (the photo-to-slide homography and crop of the
photo's cached stage 3 answer), the stage 1 output of the prototype in the same caches (the photo's level), the weights of the voters. Output under OUT:
`pseudo_gt.csv` (a row for each photo: status accepted | no-consensus | not-validated | skipped, H*, each voter's corner error to H0 and to H*, the ECC's numbers, the
frame) and `pseudo_gt_loo.csv` (a row for each photo and left-out voter), written after every photo; `manifest_pseudogt.txt`. Repo code only (locascope.*).

RUN=fresh removes the two csv files and makes them again; RUN=resume keeps the rows already made (a photo that has a row is not run again) and adds the rest.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
import socket
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from locascope.cli.locate_photo import photo_files
from locascope.cli.metrics.LocalizationAccuracy import (PSEUDO_GT_FILE, PSEUDO_GT_LOO_FILE, PSEUDO_VOTERS, back_map, corner_error_l0, frame_reference)
from locascope.core.backbones.TissueSeg import scanned_rect
from locascope.core.cache.Cache import Address
from locascope.core.slides.AccessDatasets import list_names, locate
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.stage2_retrieval.Context import rotate_query
from locascope.core.stage3_localization import recipe
from locascope.core.stage3_localization.FitView import ecc_refine, grey_ncc
from locascope.core.stage3_localization.PointFit import FitFrame
from locascope.core.stage3_localization.PointLocalizer import PairVerdict, verify_pairs

from ExpAndVisualization.core.paths import CHECKLISTS
from ExpAndVisualization.core.slides.homographies import checklist_arm_pairs, chosen_checklist, stage3_entries

# ── constants (fixed before any result is seen) ──────────────────────────────

DATASET: str = 'ki67_with_photo'
CK_DIR: str = str(CHECKLISTS)
SELECT_TOL_PX: float = 24.0                # `chosen_checklist`'s tol: the cached answer within 24 level-0 px of the checklist
SOURCE_JOBS: Tuple[str, ...] = ('RealTest', 'ExpRealTest')     # the caches the photo-to-slide mapping and the stage 1 answer are looked for in (RealTest first)
PROTOTYPE_STAGE1: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-dc132d8fc6aa7833'   # the stage 1 whose answer is a photo's level (the scale "1")
UNIT: int = 224
PHOTO_SIDE: int = 4 * UNIT                 # the photo is the upright 4U x 4U square
CV2_THREADS: int = 1                       # cv2's threads for every read, step and ECC (the scope tool's one-thread setting: the files of the first run)

#: the voters: family (the head of the arm's spec) -> the stage 3 spec that votes, at step 0 of `1to1` with the photo as it is. LoFTR and RoMa vote with their own default way
#: (`-builtin` recipes), the others as they are measured. A new voter is a new entry (and a new name in the repo's `PSEUDO_VOTERS`, which scores them).
VOTERS: Dict[str, str] = {
    'sift': 'sift:magsac-ncc-stop', 'aliked': 'aliked:ransac-ncc-stop', 'loftr': 'loftr-builtin:ransac-ncc-stop',
    'roma': 'roma-builtin:ransac-ncc-stop', 'dedode-b': 'dedode-b:ransac-ncc-stop'}
assert tuple(VOTERS) == PSEUDO_VOTERS, (tuple(VOTERS), PSEUDO_VOTERS)       # the repo's LocalizationAccuracy scores these families against the leave-one-out ground truth
PSEUDO_GRID: int = 5                       # the photo's lattice (cell centres, PSEUDO_GRID x PSEUDO_GRID) projected next to its 4 corners
PSEUDO_CONSENSUS_PX: float = 3.0           # a voter agrees with the median homography H0 within this corner error (frame px)
PSEUDO_VALID_PX: float = 2.0               # a voter validates H* within this corner error (frame px)
PSEUDO_MIN_VOTERS: int = 3                 # voters needed for the consensus, and to validate
SAMPLE_COLS: Tuple[str, ...] = ('slide', 'index', 'sq_x', 'sq_y', 'share')       # the columns of a sample file: the photo and its tissue square
MANIFEST_FILE: str = 'manifest_pseudogt.txt'
OUTPUT_FILES: Tuple[str, ...] = (PSEUDO_GT_FILE, PSEUDO_GT_LOO_FILE)       # what RUN=fresh removes: exactly what this tool writes (the manifest is rewritten)


# ── files ────────────────────────────────────────────────────────────────────

def write_text(path: Path, text: str) -> None:
    """Write whole, then rename (a reader never sees half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def unit_id(name: str, index: int) -> str:
    return f"{name.replace(',', '_')}_{index}"


# ── small geometry ───────────────────────────────────────────────────────────

def persp(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """The points (N, 2) through the 3x3 map `H`, (N, 2) float64."""
    p: np.ndarray = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2), np.float64)
    h: np.ndarray = np.asarray(H, np.float64)
    with np.errstate(all='ignore'):
        num: np.ndarray = p @ h[:2, :2].T + h[:2, 2]
        den: np.ndarray = p @ h[2, :2] + h[2, 2]
        return num / den[:, None]


def quarter_turn_of(H_cache: np.ndarray) -> int:
    """The rotation (0/90/180/270, as `rotate_query`: np.rot90, counter-clockwise) that brings the photo upright against the crop, from the linear part A of the cached
    homography (photo px -> crop px). The turned photo p' = M_k p must map to the crop by a pure scale, A = s M_k, so the k that maximises trace(M_k^T A) is the turn."""
    a: np.ndarray = np.asarray(H_cache, np.float64)[:2, :2]
    m1: np.ndarray = np.array([[0.0, 1.0], [-1.0, 0.0]])          # one counter-clockwise quarter turn: x' = y, y' = -x (+ w - 1)
    scores: List[float] = [float(np.trace(np.linalg.matrix_power(m1, k).T @ a)) for k in range(4)]
    return 90 * int(np.argmax(scores))


# ── the photo and its case ───────────────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class PhotoCase:
    """One photo and the crop stage 2 got right for it (the cached answer's crop, in the cache's own frame)."""
    name: str                               # the dataset name of the slide
    index: int
    photo_path: str
    slide_path: str
    crop_l0: Tuple[float, float, float, float]   # the cached crop's level-0 box (x, y, w, h)
    ds: float
    level: int
    rotation: int                           # what a finder is told
    H_cache: np.ndarray                     # photo px -> the cached crop's px (at ds)
    ck_xy: Tuple[float, float]              # the checklist's place: the photo's centre, level-0
    true_rotation: int                      # the photo's true 90 degree turn (the cached homography's)
    stage1_ds: float                        # the downsample of the photo's stage 1 level, where the photo is "1" by our scale definition; nan = no stage 1 answer
    stage1_level: int                       # that level's index in the slide's pyramid
    square_xy: Tuple[int, int] = (0, 0)     # the offset of the photo's 896 square in the upright photo (px)
    hest_share: float = float('nan')        # the share of that square the slide's tissue mask marks as tissue

    def H_l0(self) -> np.ndarray:
        """Photo px -> level-0 px."""
        shift: np.ndarray = np.array([[1.0, 0.0, self.crop_l0[0]], [0.0, 1.0, self.crop_l0[1]], [0.0, 0.0, 1.0]])
        return shift @ np.diag([self.ds, self.ds, 1.0]) @ np.asarray(self.H_cache, np.float64)


@dataclass(frozen=True, eq=False)
class Handed:
    """What the crop read gives a matcher: the pixels, where they start (level-0), their ds and the scale against the case's ds."""
    img: np.ndarray
    origin_l0: Tuple[int, int]
    ds_in: float
    scale: float


class ReadOffSlide(RuntimeError):
    """A box read ran off the slide."""


class SkipPhoto(Exception):
    """A photo the sample cannot use: `reason` (`short_side`) and what it measured (`info`); it gets a `skipped` row."""

    def __init__(self, reason: str, info: Dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason: str = reason
        self.info: Dict[str, Any] = info


def frame_of(reader: SlideReader, photo: np.ndarray, case: PhotoCase) -> FitFrame:
    """The virtual step-0 frame: the case's crop place, ds and level, where every fit is scored and read."""
    return FitFrame(reader, photo, case.ds, case.level, (int(case.crop_l0[0]), int(case.crop_l0[1])),
                    (int(round(case.crop_l0[3] / case.ds)), int(round(case.crop_l0[2] / case.ds))))


class SquareBase:
    """The base photo and the step-0 box. The base photo is the 4U x 4U square of the upright photo that the sample file names (`square_xy`: the one with the most tissue,
    measured when the sample was drawn; a photo with a short side under 4U raises `SkipPhoto`). The base case lives at the photo's stage 1 level (`stage1_ds`, `stage1_level`:
    scale 1 by definition; the photo keeps its own pixels), rotation 0 (the photo is upright), the cached homography composed to it; its `crop_l0` is the step-0 box, the
    square 4U centred on the true place of the square's centre (the reference answer through the square)."""

    def base(self, case: PhotoCase, photo: np.ndarray) -> Tuple[np.ndarray, PhotoCase]:
        upright: np.ndarray = rotate_query(photo, int(case.true_rotation))
        h: int = int(upright.shape[0])
        w: int = int(upright.shape[1])
        if min(h, w) < PHOTO_SIDE:
            raise SkipPhoto('short_side', {'photo_w': w, 'photo_h': h})
        ox: int = int(case.square_xy[0])
        oy: int = int(case.square_xy[1])
        share: float = float(case.hest_share)
        square: np.ndarray = np.ascontiguousarray(upright[oy:oy + PHOTO_SIDE, ox:ox + PHOTO_SIDE])
        ds_p: float = float(case.stage1_ds)                            # the crops are read at the photo's stage 1 level, not at the cached crop's ds
        shift: np.ndarray = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]])
        back: np.ndarray = back_map((int(photo.shape[0]), int(photo.shape[1])), int(case.true_rotation)) @ shift       # square px -> the photo's px
        centre: np.ndarray = persp(case.H_l0(), persp(back, np.array([[PHOTO_SIDE / 2.0, PHOTO_SIDE / 2.0]])))[0]        # the TRUE place of the square's centre, level-0
        side0: float = PHOTO_SIDE * ds_p
        crop_l0: Tuple[float, float, float, float] = (float(centre[0]) - side0 / 2.0, float(centre[1]) - side0 / 2.0, side0, side0)
        # square px -> the new crop's px at ds_p: through level 0 (`H_l0` of the old case reads the old crop's origin and ds, the new case's its own)
        old_to_l0: np.ndarray = np.array([[1.0, 0.0, case.crop_l0[0] - crop_l0[0]], [0.0, 1.0, case.crop_l0[1] - crop_l0[1]], [0.0, 0.0, 1.0]]) @ np.diag([case.ds, case.ds, 1.0])
        h_new: np.ndarray = np.diag([1.0 / ds_p, 1.0 / ds_p, 1.0]) @ old_to_l0 @ np.asarray(case.H_cache, np.float64) @ back
        return square, dataclasses.replace(case, ds=ds_p, level=int(case.stage1_level), rotation=0, H_cache=h_new, crop_l0=crop_l0,
                                           ck_xy=(float(centre[0]), float(centre[1])), square_xy=(ox, oy), hest_share=share)

    def box0(self, case: PhotoCase, bounds: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int]]:
        """The step-0 box of the base case: (x0, y0, side) in level-0 px, the square of side 4U (level px) on the true place of the square's centre, moved whole inside the
        scanned area (`bounds`: x, y, w, h, level-0); None where it is larger than the area (the step does not exist)."""
        bx: int = int(bounds[0])
        by: int = int(bounds[1])
        bw: int = int(bounds[2])
        bh: int = int(bounds[3])
        side: int = int(round(PHOTO_SIDE * case.ds))
        if side > min(bw, bh):
            return None
        x0: int = min(max(int(round(case.ck_xy[0] - side / 2.0)), bx), bx + bw - side)
        y0: int = min(max(int(round(case.ck_xy[1] - side / 2.0)), by), by + bh - side)
        return x0, y0, side

    def read(self, reader: SlideReader, case: PhotoCase, box: Tuple[int, int, int]) -> Handed:
        """The box at the case's own level and ds, as it is (`1to1`: nothing shrunk). `ReadOffSlide` where the read runs off the slide."""
        img: Optional[np.ndarray] = reader.read(box[0], box[1], ReadSpec(PHOTO_SIDE, PHOTO_SIDE), case.ds, level=case.level)
        if img is None:
            raise ReadOffSlide('read off slide')
        return Handed(img, (box[0], box[1]), case.ds, 1.0)


# ── the sample and its cases ─────────────────────────────────────────────────

def read_sample(path: Path) -> Dict[Tuple[str, int], Tuple[int, int, float]]:
    """A sample file: each photo's tissue square (x, y, share), by (slide, index), in the file's order."""
    d: pd.DataFrame = pd.read_csv(path, sep='\t')
    missing: List[str] = [c for c in SAMPLE_COLS if c not in d.columns]
    if missing:
        raise SystemExit(f'{path}: not a sample file (no column {missing}); columns are {list(SAMPLE_COLS)}')
    return {(str(s), int(i)): (int(x), int(y), float(h)) for s, i, x, y, h in zip(d['slide'], d['index'], d['sq_x'], d['sq_y'], d['share'])}


def stage1_answers(slide: str) -> Dict[int, Tuple[int, float]]:
    """The photos' stage 1 level of the slide `slide` (the dataset name): photo index -> (`chosen_level`, `chosen_ds`) of `PROTOTYPE_STAGE1`, read from its stage 1 output
    (`<photos>/stage1/output_<id>.csv`, the file RealTest writes) in the caches of SOURCE_JOBS (the first one that has a photo's row wins). A photo without a row, or whose
    row has an error, has no answer."""
    out: Dict[int, Tuple[int, float]] = {}
    job: str
    seg: str
    region: str
    photos: str
    for job in SOURCE_JOBS:
        a_slide: Any = Address(job).at(slide=slide)
        for seg in a_slide.children('seg'):
            a_seg: Any = a_slide.at(seg=seg)
            for region in a_seg.children('region'):
                a_region: Any = a_seg.at(region=region)
                for photos in a_region.children('photos'):
                    path: Path = Path(a_region.at(photos=photos).entry('stage1').path('output', PROTOTYPE_STAGE1, '.csv'))
                    if not path.is_file():
                        continue
                    table: pd.DataFrame = pd.read_csv(path)
                    idx: int
                    err: Any
                    level: int
                    ds: float
                    for idx, err, level, ds in zip(table['index'], table['error'], table['chosen_level'], table['chosen_ds']):
                        if not isinstance(err, str) and int(idx) not in out:                      # an empty error cell is nan
                            out[int(idx)] = (int(level), float(ds))
    return out


class CaseFactory:
    """The cases of the sample's photos: for each slide the stage 3 entries of the caches of `SOURCE_JOBS` whose answer is within SELECT_TOL_PX of the checklist's place (the
    crop and homography are that answer's; the first entry that has the photo wins), the photo files, the photo's stage 1 level; the tissue square from the sample file."""

    def __init__(self, squares: Dict[Tuple[str, int], Tuple[int, int, float]]) -> None:
        self.squares: Dict[Tuple[str, int], Tuple[int, int, float]] = squares
        names: Set[str] = {name for name, _ in squares}
        self.frames: Dict[str, pd.DataFrame] = {}
        self.paths: Dict[str, Dict[int, Path]] = {}
        self.stage1: Dict[str, Dict[int, Tuple[int, float]]] = {}
        checklists: Dict[str, pd.DataFrame] = {}
        pairs: Set[Tuple[str, str]] = set()
        name: str
        for name in list_names(dataset=DATASET):
            if name not in names:
                continue
            folder: Optional[str] = locate(name, dataset=DATASET).related.get('photos')
            ck_path: Path = Path(CK_DIR) / f"{name.replace(',', '_')}_mrxs.csv"
            if not folder or not Path(folder).is_dir() or not ck_path.is_file():
                continue
            ck: pd.DataFrame = pd.read_csv(ck_path)
            ck = ck[ck['correct'] == 1]
            checklists[name] = ck.set_index('index')
            pairs.update(p for c in ck['arm'] for p in checklist_arm_pairs(c))
        by_slide: Dict[str, List[pd.DataFrame]] = {}
        pair: Tuple[str, str]
        for pair in sorted(pairs):
            for address, stage3 in [e for job in SOURCE_JOBS for e in stage3_entries(job, pair[0], pair[1])]:
                name = dict(address.levels)['slide']
                if name not in checklists:
                    continue
                rows: pd.DataFrame = chosen_checklist(stage3, name, CK_DIR, SELECT_TOL_PX)
                if not len(rows):
                    continue
                ck = checklists[name]
                rows = rows[[pair in checklist_arm_pairs(ck.loc[i, 'arm']) for i in rows['index']]].copy()     # the photos whose checklist row lists this arm
                at: pd.DataFrame = ck.loc[rows['index']]
                rows['ck_x'] = at['x0'].to_numpy()
                rows['ck_y'] = at['y0'].to_numpy()
                by_slide.setdefault(name, []).append(rows)
        for name in sorted(by_slide):
            self.frames[name] = pd.concat(by_slide[name]).drop_duplicates('index', keep='first').set_index('index')
            self.paths[name] = dict(photo_files(locate(name, dataset=DATASET).related['photos']))

    def photos(self) -> List[Tuple[str, int]]:
        """The sample's photos in order (slide name, then index); SystemExit where a photo has no cached stage 3 answer to take its crop from."""
        found: List[Tuple[str, int]] = [(name, i) for name in sorted(self.frames) for i in sorted(int(v) for v in self.frames[name].index) if (name, i) in self.squares]
        if len(found) != len(self.squares):
            lost: List[str] = sorted(unit_id(n, i) for n, i in set(self.squares) - set(found))
            raise SystemExit(f'{len(lost)} photos of the sample file are not in the checklist rows with a cached stage 3 answer: {lost[:5]}')
        return found

    def case(self, name: str, index: int) -> PhotoCase:
        r: pd.Series = self.frames[name].loc[index]
        if name not in self.stage1:
            self.stage1[name] = stage1_answers(name)
        s1_level: int
        s1_ds: float
        s1_level, s1_ds = self.stage1[name].get(index, (-1, float('nan')))        # nan: no prototype stage 1 answer
        h: np.ndarray = np.array([[r['h00'], r['h01'], r['h02']], [r['h10'], r['h11'], r['h12']], [r['h20'], r['h21'], r['h22']]], np.float64)
        sx: int
        sy: int
        share: float
        sx, sy, share = self.squares[(name, index)]
        return PhotoCase(name=name, index=index, photo_path=str(self.paths[name][index]), slide_path=str(locate(name, dataset=DATASET).path),
                         crop_l0=(float(r['crop_x0']), float(r['crop_y0']), float(r['crop_w0']), float(r['crop_h0'])), ds=float(r['ds']), level=int(r['level']),
                         rotation=quarter_turn_of(h), H_cache=h, ck_xy=(float(r['ck_x']), float(r['ck_y'])), true_rotation=quarter_turn_of(h),
                         stage1_ds=s1_ds, stage1_level=s1_level, square_xy=(sx, sy), hest_share=share)


# ── the voters ───────────────────────────────────────────────────────────────

class VoterFits:
    """The five voters' fits of one photo at step 0: one finder for each entry of `VOTERS` (the repo's own, `PointLocalizer.finder`), the photo's features, the 1:1 box read
    once for all of them, and the repo's `verify_pairs` (fit, refine, confidence) on the pairs, in the virtual step-0 frame. A voter that fails (no fit, an error) does not vote."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        self.cfgs: Dict[str, Any] = {}
        self.finders: Dict[str, Any] = {}
        self.warm: Set[Tuple[str, Tuple[int, int]]] = set()          # (family, photo shape): the first call of a learned finder on a shape is not used
        self.geometry: SquareBase = SquareBase()
        family: str
        spec: str
        for family, spec in VOTERS.items():
            cfg: Any
            cls: type
            _, _, cfg, cls = recipe(spec)
            self.cfgs[family] = cfg
            self.finders[family] = cls(cfg, device).finder                 # builds it: `check_installed` of its pins and weights

    @staticmethod
    def repeats(finder: Any) -> bool:
        """The finder runs a model on the GPU (it holds a lock): its first call on a new shape is made once more before the one that counts."""
        return getattr(finder, 'lock', None) is not None

    def clean(self) -> None:
        """What a step left (images, features, matches) is collected and the GPU cache emptied."""
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def fits(self, case_sq: PhotoCase, square: np.ndarray, reader: SlideReader) -> Dict[str, np.ndarray]:
        """Family -> the voter's homography in the common frame (the square's px -> the frame's), for each voter that fitted."""
        self.clean()
        slide_wh: Tuple[int, int] = (int(reader.slide.dimensions[0]), int(reader.slide.dimensions[1]))
        origin_wh: Tuple[Tuple[int, int], Tuple[int, int]] = scanned_rect(reader.slide, True)          # the repo's own scanned area
        bounds: Tuple[int, int, int, int] = (origin_wh[0][0], origin_wh[0][1], origin_wh[1][0], origin_wh[1][1])
        frame0: FitFrame = frame_of(reader, square, case_sq)
        qfs: Dict[str, Any] = {}
        family: str
        for family in VOTERS:
            finder: Any = self.finders[family]
            warm: Tuple[str, Tuple[int, int]] = (family, (int(square.shape[0]), int(square.shape[1])))
            if self.repeats(finder) and warm not in self.warm:
                finder.query_features(square, int(case_sq.rotation))
                if self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                self.warm.add(warm)
            qfs[family] = finder.query_features(square, int(case_sq.rotation))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        self.clean()
        hs: Dict[str, np.ndarray] = {}
        box: Optional[Tuple[int, int, int]] = self.geometry.box0(case_sq, bounds)
        if box is None:                                                    # the box is larger than the scanned area: the step does not exist
            return hs
        cv2.setNumThreads(CV2_THREADS)
        handed: Handed
        try:
            handed = self.geometry.read(reader, case_sq, box)
        except (ReadOffSlide, MemoryError) as exc:
            traceback.print_exc()
            print(f'the 1:1 box could not be read ({type(exc).__name__}: {exc}): no voter fitted', flush=True)
            return hs
        for family in VOTERS:
            try:
                h: Optional[np.ndarray] = self.fit(family, qfs[family], handed, frame0, case_sq)
            except Exception:                                              # noqa: BLE001  a voter that cannot go on does not vote, the photo goes on
                traceback.print_exc()
                gc.collect()
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue
            if h is not None:
                hs[family] = h
            self.clean()
        del handed
        return hs

    def fit(self, family: str, qf: Any, handed: Handed, frame0: FitFrame, case: PhotoCase) -> Optional[np.ndarray]:
        """One voter's step 0: the finder's pairs of the photo and the box, `verify_pairs` on them in the frame (RANSAC's threshold on the image the matcher saw); the
        homography where the fit succeeded and is finite, else None."""
        cv2.setNumThreads(CV2_THREADS)
        finder: Any = self.finders[family]
        cfg: Any = self.cfgs[family]
        if self.repeats(finder):                                           # the first call on this crop (a new shape) is not the one that counts
            finder.match(qf, handed.img, {})
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        src: np.ndarray
        dst: np.ndarray
        src, dst, _ = finder.match(qf, handed.img, {})
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        shift: np.ndarray = np.array(handed.origin_l0, np.float64) - np.array(frame0.crop_origin_l0, np.float64)
        dst0: np.ndarray = ((dst.astype(np.float64) * handed.ds_in + shift) / case.ds).astype(np.float32)
        scaled: Any = dataclasses.replace(cfg, fitter=dataclasses.replace(cfg.fitter, ransac_px=cfg.fitter.ransac_px * handed.scale))
        verdict: PairVerdict = verify_pairs(scaled, frame0, src, dst0, {})
        if not verdict.success or verdict.H is None:
            return None
        h: np.ndarray = np.asarray(verdict.H, np.float64).reshape(3, 3)
        return h if bool(np.isfinite(h).all()) else None


# ── the pseudo ground truth ──────────────────────────────────────────────────

def corner_error(h_a: np.ndarray, h_b: np.ndarray) -> float:
    """The mean corner distance of two common-frame homographies (the repo's `corner_error_l0` on the photo's `PHOTO_SIDE` square, frame px): inf where either is not finite."""
    return corner_error_l0(h_a, frame_reference(h_b, PHOTO_SIDE))


def median_homography(hs: List[np.ndarray]) -> Optional[np.ndarray]:
    """The homography of the photo's 4 corners and its `PSEUDO_GRID` x `PSEUDO_GRID` lattice of cell centres put through every `hs`, each point at the median (per
    coordinate) of its projections, fitted to them by least squares (None where the fit fails)."""
    s: float = float(PHOTO_SIDE)
    cells: np.ndarray = (np.arange(PSEUDO_GRID) + 0.5) * s / PSEUDO_GRID
    grid: np.ndarray = np.array([[x, y] for y in cells for x in cells], np.float64)
    pts: np.ndarray = np.vstack([np.array([[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]], np.float64), grid])
    med: np.ndarray = np.median(np.stack([persp(h, pts) for h in hs]), axis=0)
    h: Optional[np.ndarray]
    h, _ = cv2.findHomography(pts, med, 0)
    return None if h is None or not bool(np.isfinite(h).all()) else np.asarray(h, np.float64)


@dataclass(frozen=True, eq=False)
class PseudoGt:
    """One photo's (or one leave-one-out's) pseudo ground truth: `status` accepted | no-consensus | not-validated; H0 (the median of every voter), H1 (of those
    within `PSEUDO_CONSENSUS_PX` of H0), H* (H1 refined by ECC); each voter's corner error to H0 (`err0`) and to H* (`err`); the ECC's numbers (`ecc`: ncc_before, ncc_after,
    shift_px; `ecc_status` ok | failed | not-run)."""
    status: str
    voters: List[str]
    consensus: List[str]
    n_valid: int
    h0: Optional[np.ndarray]
    h1: Optional[np.ndarray]
    h_star: Optional[np.ndarray]
    err0: Dict[str, float]
    err: Dict[str, float]
    ecc_status: str
    ecc: Dict[str, float]


#: the refiner of H1: H1 -> (H*, {ncc_before, ncc_after, shift_px}), None where ECC fails
EccRefiner = Callable[[np.ndarray], Optional[Tuple[np.ndarray, Dict[str, float]]]]


class FrameEcc:
    """Step 4 of the pseudo ground truth: ECC (the repo's `FitView.ecc_refine`, homography motion, grey) of a photo-to-frame map against the frame's own image, once.
    `__call__(h1)` -> (H*, {ncc_before, ncc_after, shift_px}); `ncc_*` = the grey correlation of the frame and the warped photo over the footprint (`grey_ncc`)
    before and after, `shift_px` = the corner error between H1 and H*. None where ECC fails."""

    def __init__(self, frame_img: np.ndarray, photo: np.ndarray) -> None:
        self.frame_img: np.ndarray = frame_img
        self.photo: np.ndarray = photo

    def ncc(self, h: np.ndarray) -> float:
        hh: int = int(self.frame_img.shape[0])
        ww: int = int(self.frame_img.shape[1])
        warped: np.ndarray = cv2.warpPerspective(self.photo, h, (ww, hh))
        cover: np.ndarray = cv2.warpPerspective(np.full(self.photo.shape[:2], 255, np.uint8), h, (ww, hh)) > 0
        return float(grey_ncc(self.frame_img, warped, cover))

    def __call__(self, h1: np.ndarray) -> Optional[Tuple[np.ndarray, Dict[str, float]]]:
        m: Optional[np.ndarray] = ecc_refine(self.frame_img, self.photo, h1, cv2.MOTION_HOMOGRAPHY)
        if m is None:
            return None
        return m, {'ncc_before': self.ncc(h1), 'ncc_after': self.ncc(m), 'shift_px': corner_error(h1, m)}


def make_pseudo_gt(hs: Dict[str, np.ndarray], refine: EccRefiner) -> PseudoGt:
    """Steps 1-5 on the voters' homographies `hs` (family -> common homography; a voter without a fit is not in it): H0 = the median of all; the voters within
    `PSEUDO_CONSENSUS_PX` of it, at least `PSEUDO_MIN_VOTERS` of them, give H1 (no-consensus otherwise); `refine` (ECC, once) gives H*; H* is accepted where at least
    `PSEUDO_MIN_VOTERS` voters (all of them counted, not only the consensus) are within `PSEUDO_VALID_PX` of it (not-validated otherwise, also where ECC failed)."""
    voters: List[str] = [f for f, h in hs.items() if bool(np.isfinite(h).all())]
    none: Dict[str, float] = {}
    if len(voters) < PSEUDO_MIN_VOTERS:
        return PseudoGt('no-consensus', voters, [], 0, None, None, None, none, none, 'not-run', {})
    h0: Optional[np.ndarray] = median_homography([hs[f] for f in voters])
    if h0 is None:
        return PseudoGt('no-consensus', voters, [], 0, None, None, None, none, none, 'not-run', {})
    err0: Dict[str, float] = {f: corner_error(hs[f], h0) for f in voters}
    consensus: List[str] = [f for f in voters if err0[f] <= PSEUDO_CONSENSUS_PX]
    if len(consensus) < PSEUDO_MIN_VOTERS:
        return PseudoGt('no-consensus', voters, consensus, 0, h0, None, None, err0, none, 'not-run', {})
    h1: Optional[np.ndarray] = median_homography([hs[f] for f in consensus])
    if h1 is None:
        return PseudoGt('no-consensus', voters, consensus, 0, h0, None, None, err0, none, 'not-run', {})
    refined: Optional[Tuple[np.ndarray, Dict[str, float]]] = refine(h1)
    if refined is None:                                                # ECC failed: H* is not made, the photo is not validated (H1 is kept for the record)
        return PseudoGt('not-validated', voters, consensus, 0, h0, h1, None, err0, none, 'failed', {})
    h_star: np.ndarray = refined[0]
    err: Dict[str, float] = {f: corner_error(hs[f], h_star) for f in voters}
    n_valid: int = sum(1 for f in voters if err[f] <= PSEUDO_VALID_PX)
    return PseudoGt('accepted' if n_valid >= PSEUDO_MIN_VOTERS else 'not-validated', voters, consensus, n_valid, h0, h1, h_star, err0, err, 'ok', refined[1])


def leave_one_out(hs: Dict[str, np.ndarray], refine: EccRefiner) -> Dict[str, PseudoGt]:
    """Step 6: for each voter that has a fit, steps 1-5 again without it (what that voter's own method is scored against)."""
    return {f: make_pseudo_gt({g: h for g, h in hs.items() if g != f}, refine) for f in hs}


# ── the rows ─────────────────────────────────────────────────────────────────

def pseudo_cols(res: PseudoGt) -> Dict[str, Any]:
    """H* (h00..h22; blank where it was not made) and the ECC's numbers of a `PseudoGt`."""
    row: Dict[str, Any] = {f'h{i}{j}': (float(res.h_star[i, j]) if res.h_star is not None else '') for i in range(3) for j in range(3)}
    row.update(ecc_status=res.ecc_status, ecc_ncc_before=res.ecc.get('ncc_before', ''), ecc_ncc_after=res.ecc.get('ncc_after', ''), ecc_shift_px=res.ecc.get('shift_px', ''))
    return row


def pseudo_row(uid: str, case: PhotoCase, case_sq: PhotoCase, frame0: FitFrame, photo: np.ndarray, n_fit: int, res: PseudoGt) -> Dict[str, Any]:
    """One photo's row of pseudo_gt.csv (the frame of its homography: see the common frame above)."""
    row: Dict[str, Any] = {'uid': uid, 'slide': case.name, 'index': case.index, 'status': res.status, 'n_fit': n_fit, 'n_consensus': len(res.consensus),
                           'n_valid': res.n_valid, 'sq_x': case_sq.square_xy[0], 'sq_y': case_sq.square_xy[1], 'frame_x0': frame0.crop_origin_l0[0],
                           'frame_y0': frame0.crop_origin_l0[1], 'frame_ds': frame0.ds, 'frame_level': frame0.level, 'frame_w': frame0.crop_shape[1],
                           'frame_h': frame0.crop_shape[0], 'photo_side': PHOTO_SIDE, 'rot_true': case.true_rotation, 'photo_h': int(photo.shape[0]),
                           'photo_w': int(photo.shape[1])}
    row.update(pseudo_cols(res))
    f: str
    for f in VOTERS:
        row[f'fit_{f}'] = f in res.voters
        row[f'consensus_{f}'] = f in res.consensus
        row[f'err0_{f}'] = res.err0.get(f, '')
        row[f'err_{f}'] = res.err.get(f, '')
    return row


def loo_row(uid: str, left_out: str, case_sq: PhotoCase, n_fit: int, res: PseudoGt) -> Dict[str, Any]:
    """One row of pseudo_gt_loo.csv: the H* made without voter `left_out`."""
    row: Dict[str, Any] = {'uid': uid, 'left_out': left_out, 'status': res.status, 'n_fit': n_fit, 'n_consensus': len(res.consensus), 'n_valid': res.n_valid,
                           'sq_x': case_sq.square_xy[0], 'sq_y': case_sq.square_xy[1]}
    row.update(pseudo_cols(res))
    row.update({f'err_{f}': res.err.get(f, '') for f in VOTERS})
    return row


class PseudoGtTable:
    """The two csv files in memory: the photo's row by uid (in the order the rows were made) and the photo's leave-one-out rows. Rows read from an earlier file stay as the
    text they were (a row kept by RUN=resume is written back as it was, bit for bit); `write` makes both files whole after every photo."""

    def __init__(self, out: Path) -> None:
        self.out: Path = out
        self.gt: Dict[str, Dict[str, Any]] = {}
        self.loo: Dict[str, List[Dict[str, Any]]] = {}

    def load(self) -> None:
        """RUN=resume: the rows the files hold (as text; a blank cell stays blank)."""
        gt_path: Path = self.out / PSEUDO_GT_FILE
        loo_path: Path = self.out / PSEUDO_GT_LOO_FILE
        if gt_path.is_file():
            r: Dict[str, Any]
            for r in pd.read_csv(gt_path, dtype=str, keep_default_na=False).to_dict('records'):
                self.gt[str(r['uid'])] = r
        if loo_path.is_file():
            for r in pd.read_csv(loo_path, dtype=str, keep_default_na=False).to_dict('records'):
                self.loo.setdefault(str(r['uid']), []).append(r)

    def add(self, uid: str, gt_row: Dict[str, Any], loo_rows: List[Dict[str, Any]]) -> None:
        self.gt[uid] = gt_row
        self.loo[uid] = loo_rows

    def write(self) -> None:
        write_text(self.out / PSEUDO_GT_FILE, pd.DataFrame(list(self.gt.values())).to_csv(index=False))
        write_text(self.out / PSEUDO_GT_LOO_FILE, pd.DataFrame([r for rows in self.loo.values() for r in rows]).to_csv(index=False))

    def counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        r: Dict[str, Any]
        for r in self.gt.values():
            counts[str(r['status'])] = counts.get(str(r['status']), 0) + 1
        return counts


# ── the run ──────────────────────────────────────────────────────────────────

def begin_run(out: Path, run: str) -> PseudoGtTable:
    """RUN=fresh | resume (no default). The manifest (the job, the run kind, the files this tool writes) is written. fresh: the two csv files are removed (nothing else under
    OUT: it is the directory of the results of the experiment); resume: nothing is removed and the rows the files hold are kept."""
    if run not in ('fresh', 'resume'):
        raise SystemExit('--run fresh|resume is required (it has no default): fresh removes the files this tool wrote before, resume goes on with them')
    out.mkdir(parents=True, exist_ok=True)
    job: str = os.environ.get('SLURM_JOB_ID') or 'local'
    removed: List[str] = []
    table: PseudoGtTable = PseudoGtTable(out)
    if run == 'fresh':
        name: str
        for name in OUTPUT_FILES:
            if (out / name).is_file():
                (out / name).unlink()
                removed.append(name)
        print(f'RUN=fresh (job {job}): removed {len(removed)} files: {removed}', flush=True)
    else:
        table.load()
        print(f'RUN=resume (job {job}): nothing removed, {len(table.gt)} photos already have a row', flush=True)
    write_text(out / MANIFEST_FILE, f'job {job}\nrun {run}\n' + ''.join(f'{n}\n' for n in OUTPUT_FILES))
    return table


def resolve_device() -> torch.device:
    """The GPU with its index, else the cpu."""
    return torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')


def run_pseudogt(args: argparse.Namespace) -> int:
    """The pseudo ground truth of every photo of the sample file (or of `--units`, the named photos in the order given), the rows of `begin_run`'s table kept under RUN=resume."""
    out: Path = args.out
    table: PseudoGtTable = begin_run(out, args.run)
    cv2.setNumThreads(CV2_THREADS)
    squares: Dict[Tuple[str, int], Tuple[int, int, float]] = read_sample(Path(args.sample_list))
    factory: CaseFactory = CaseFactory(squares)
    photos: List[Tuple[str, int]] = factory.photos()
    if args.units:
        by_uid: Dict[str, Tuple[str, int]] = {unit_id(n, i): (n, i) for n, i in photos}
        wanted: List[str] = [u for u in args.units.split(',') if u]
        unknown: List[str] = [u for u in wanted if u not in by_uid]
        if unknown:
            raise SystemExit(f'--units: not photos of the sample file: {unknown}')
        photos = [by_uid[u] for u in wanted]
    todo: List[Tuple[str, int]] = [p for p in photos if unit_id(*p) not in table.gt]
    device: torch.device = resolve_device()
    voters: VoterFits = VoterFits(device)
    print(f'pseudo ground truth: {len(todo)} photos to do of {len(photos)}, voters {list(VOTERS.values())}, device {device}   node {socket.gethostname()}', flush=True)
    name: str
    index: int
    for name, index in todo:
        uid: str = unit_id(name, index)
        case: PhotoCase = factory.case(name, index)
        photo: np.ndarray = np.array(Image.open(case.photo_path).convert('RGB'))
        reader: SlideReader = SlideReader(case.slide_path)
        try:
            square: np.ndarray
            case_sq: PhotoCase
            square, case_sq = voters.geometry.base(case, photo)
        except SkipPhoto as skip:
            print(f'{uid}: photo skipped, {skip.reason} {skip.info}', flush=True)
            table.add(uid, {'uid': uid, 'slide': name, 'index': index, 'status': 'skipped'}, [])
            table.write()
            continue
        hs: Dict[str, np.ndarray] = voters.fits(case_sq, square, reader)
        frame0: FitFrame = frame_of(reader, square, case_sq)
        frame_img: Optional[np.ndarray] = reader.read(frame0.crop_origin_l0[0], frame0.crop_origin_l0[1], ReadSpec(frame0.crop_shape[1], frame0.crop_shape[0]), frame0.ds,
                                                      level=frame0.level)
        if frame_img is None:
            raise RuntimeError(f'{uid}: the frame runs off the slide')
        refine: FrameEcc = FrameEcc(np.ascontiguousarray(frame_img), square)
        full: PseudoGt = make_pseudo_gt(hs, refine)
        loo_rows: List[Dict[str, Any]] = []
        left_out: str
        res: PseudoGt
        for left_out, res in leave_one_out(hs, refine).items():
            loo_rows.append(loo_row(uid, left_out, case_sq, len(hs) - 1, res))
        table.add(uid, pseudo_row(uid, case, case_sq, frame0, photo, len(hs), full), loo_rows)
        table.write()
        errs: str = '  '.join(f'{f} {full.err[f]:.2f}' for f in VOTERS if f in full.err)
        print(f'{uid}: {full.status}   fits {sorted(hs)}   consensus {full.consensus}   valid {full.n_valid}   ecc {full.ecc_status} {full.ecc}   corner error to H*: {errs}', flush=True)
        gc.collect()
    table.write()
    print(f'pseudo ground truth: {table.counts()}   written {out / PSEUDO_GT_FILE}, {out / PSEUDO_GT_LOO_FILE}', flush=True)
    return 0


def main() -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='the result directory (pseudo_gt.csv, pseudo_gt_loo.csv, manifest_pseudogt.txt)')
    ap.add_argument('--run', default='', choices=('', 'fresh', 'resume'), help='fresh = remove the two csv files and make them again; resume = keep the rows already made (required)')
    ap.add_argument('--sample-list', required=True, help='the sample file (tab separated, a header, columns slide, index, sq_x, sq_y, share): the photos and their tissue squares')
    ap.add_argument('--units', default='', help='comma list of unit ids (<slide>_<index>) to run, in this order, instead of the whole sample file')
    return run_pseudogt(ap.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
