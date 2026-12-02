"""LocalizationAccuracy -- how close a stage 3 answer is to the place, in numbers every method and every report share. Pure functions: no slide, no
cache, no GPU; the tables they take are frames the callers (RealTest's analysis, the scope tool's report) build.

THREE FAMILIES, one registry (`FAMILIES`), each `table -> {name: number}`:

    centre   the MAIN metric. The truth is the checklist's centre (a person confirmed that place; it is independent of every matcher). Per photo
             (`correct == 1`, one a place, `one_per_place`): the distance of the answer's centre to the checklist's centre, in level px and in
             photo px, and `center_rtre` = that distance / the photo's diagonal (a rTRE with ONE landmark, the centre). No answer = inf, and it
             stays in the denominator. Success curves and AUC at thresholds given as a fraction of the diagonal (1 / 2 / 5 %) and in level px,
             a Wilson interval on each success rate, a slide bootstrap on each AUC.
    corner   the SECONDARY metric, against a PSEUDO-truth (`Reference`: the homography of an accepted run, not a measured one -- say so in the
             header, and mark the method the reference comes from as the same source). Corner error AUC@3/5/10 and a 5 x 5 rTRE (ANHIR's
             median / mean of the per-photo rTRE and the robustness).
    ncc      NCC is a CONFIDENCE, not a truth: at each threshold t the share of the answers with NCC >= t that sit on the checklist (precision), the
             share of the answers on the checklist that have NCC >= t (recall), and the share of NCC >= 0.6 answers that are wrong.

Units. `ds` = level-0 px per level px of the level the photo was placed at; `kappa` = level px per photo px (the photo's scale to that level), so a
level-0 length / ds is level px and / (ds * kappa) is photo px. A homography `H_l0` maps photo px (x right, y down) to level-0 px.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from locascope.paths import DEMO_DIR

#: Thresholds, fixed before any result: the share of the photo's diagonal, level px, corner-error px (SuperGlue / LoFTR's 3 / 5 / 10), NCC.
CENTRE_FRACTIONS: Tuple[float, ...] = (0.01, 0.02, 0.05)
CENTRE_LEVEL_PX: Tuple[float, ...] = (8.0, 16.0, 32.0, 64.0)
CORNER_PX: Tuple[float, ...] = (3.0, 5.0, 10.0)
NCC_SWEEP: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
NCC_FOUND: float = 0.6                    # PointFit.CONFIDENCE['ncc'].found_at
BOOTSTRAP_DRAWS: int = 2000
BOOTSTRAP_SEED: int = 0
WILSON_Z: float = 1.96                    # 95 %
RTRE_GRID: int = 5
RTRE_INSET: float = 0.10                  # the grid stays 10 % inside the photo's border


# ── one place, one photo ─────────────────────────────────────────────────────

def one_per_place(table: pd.DataFrame, radius_l0: float) -> pd.DataFrame:
    """Each place once: per slide, in the order of `index`, a row whose centre (`x0`, `y0`, level-0 px) is within `radius_l0` of a row already
    kept is dropped. `radius_l0` is the photo's footprint (the caller's choice)."""
    keep: List[int] = []
    kept: Dict[str, List[Tuple[float, float]]] = {}
    ordered: pd.DataFrame = table.sort_values(['slide', 'index'])
    pos: int
    row: pd.Series
    for pos, (_, row) in enumerate(ordered.iterrows()):
        centres: List[Tuple[float, float]] = kept.setdefault(str(row['slide']), [])
        x: float = float(row['x0'])
        y: float = float(row['y0'])
        if any(math.hypot(x - cx, y - cy) <= radius_l0 for cx, cy in centres):
            continue
        centres.append((x, y))
        keep.append(pos)
    return ordered.iloc[keep].reset_index(drop=True)


def read_checklist(ck_dir: str, slide: str) -> pd.DataFrame:
    """The photos a person confirmed on one slide (`correct == 1`): `index`, `x0`, `y0` (level-0 px). The file naming of
    `RealPhotos.chosen_checklist`; that one keeps only the photos whose answer was the confirmed place, so it cannot give the misses this metric
    must count, and it is used (by the refs mode) for the references only. A slide without a checklist gives an empty frame."""
    path: Path = Path(ck_dir) / f"{slide.replace(',', '_')}_mrxs.csv"
    if not path.is_file():
        return pd.DataFrame({'index': [], 'x0': [], 'y0': []})
    ck: pd.DataFrame = pd.read_csv(path)
    return ck[ck['correct'] == 1][['index', 'x0', 'y0']].reset_index(drop=True)


# ── intervals ────────────────────────────────────────────────────────────────

def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Tuple[float, float]:
    """Wilson score interval of a rate k / n (nan, nan when n is 0)."""
    if n <= 0:
        return math.nan, math.nan
    p: float = k / n
    d: float = 1.0 + z * z / n
    mid: float = (p + z * z / (2.0 * n)) / d
    half: float = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return mid - half, mid + half


def slide_bootstrap(slides: np.ndarray, values: np.ndarray, stat: Callable[[np.ndarray], float],
                    draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> Tuple[float, float]:
    """95 % interval of `stat(values)` resampling whole slides (the photos of one slide are not independent). nan, nan under two slides."""
    names: np.ndarray = np.unique(slides)
    if len(names) < 2:
        return math.nan, math.nan
    groups: List[np.ndarray] = [values[slides == s] for s in names]
    rng: np.random.Generator = np.random.default_rng(seed)
    pick: np.ndarray = rng.integers(0, len(groups), size=(draws, len(groups)))
    out: np.ndarray = np.array([stat(np.concatenate([groups[i] for i in row])) for row in pick], dtype=float)
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


# ── curves and AUC ───────────────────────────────────────────────────────────

def success_curve(errors: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """The share of photos with error <= t, per threshold; inf (no answer) never succeeds and stays in the denominator."""
    if len(errors) == 0:
        return np.full(len(thresholds), math.nan)
    return np.array([float(np.mean(errors <= t)) for t in thresholds])


def auc_of_errors(errors: np.ndarray, thresholds: Sequence[float] = CORNER_PX) -> Dict[float, float]:
    """AUC at each threshold, the ONE definition (the corner-auc@ criteria and the corner summary use it): SuperGlue's `pose_auc` (here `auc_of_errors`) (SuperGluePretrainedNetwork
    models/utils.py, also LoFTR's and LightGlue's): errors sorted, recall = arange(1, n + 1) / n, (0, 0) prepended, the curve cut at t, trapezoid area / t. inf stays in the
    denominator (no answer = not matched). Works for any error unit, with thresholds in that unit."""
    n: int = len(errors)
    if n == 0:
        return {float(t): math.nan for t in thresholds}
    e: np.ndarray = np.concatenate([[0.0], np.sort(np.asarray(errors, dtype=float))])
    r: np.ndarray = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    out: Dict[float, float] = {}
    t: float
    for t in thresholds:
        last: int = int(np.searchsorted(e, t))
        xs: np.ndarray = np.concatenate([e[:last], [t]])
        ys: np.ndarray = np.concatenate([r[:last], [r[last - 1]]])
        out[float(t)] = float(np.sum(np.diff(xs) * (ys[:-1] + ys[1:]) / 2.0) / t)          # np.trapz(ys, x=xs) / t
    return out


def mean_auc(errors: pd.Series, thresholds: Sequence[float]) -> float:
    """The mean of `auc_of_errors` over `thresholds` (the corner criterion's y of a step); nan (no ground truth) is left out, nan where none is left."""
    v: np.ndarray = pd.to_numeric(errors, errors='coerce').dropna().to_numpy(np.float64)
    return math.nan if len(v) == 0 else float(np.mean(list(auc_of_errors(v, thresholds).values())))


# ── the checklist centre (main) ──────────────────────────────────────────────

def centre_error_l0(answer_xy_l0: Optional[Tuple[float, float]], truth_xy_l0: Tuple[float, float]) -> float:
    """Level-0 distance of the answer's centre to the checklist's centre; inf for no answer (None or not finite)."""
    if answer_xy_l0 is None or not (math.isfinite(answer_xy_l0[0]) and math.isfinite(answer_xy_l0[1])):
        return math.inf
    return math.hypot(answer_xy_l0[0] - truth_xy_l0[0], answer_xy_l0[1] - truth_xy_l0[1])


def photo_diagonal_px(photo_wh: Tuple[int, int]) -> float:
    """The photo's diagonal, photo px."""
    return math.hypot(photo_wh[0], photo_wh[1])


def centre_table(answers: pd.DataFrame, checklist: Dict[str, pd.DataFrame], radius_l0: float) -> pd.DataFrame:
    """One row a checklist-confirmed place. `answers`: `slide`, `index`, `x0`, `y0` (the answer's centre, level-0 px; NaN = no answer), `ds`,
    `kappa`, `w`, `h` (the photo, px), optionally `ncc`; `checklist`: slide -> `read_checklist`. Gives `slide`, `index`, `ce_l0`, `ce_level_px`,
    `ce_photo_px`, `center_rtre` (inf where there is no answer; `ncc` carried). `answers` must hold a row for every photo (a photo with no answer: NaN
    `x0`, `y0`, but its `ds`, `kappa`, `w`, `h`); a confirmed photo with no row cannot be scaled and is left out."""
    ck_rows: List[pd.DataFrame] = []
    slide: str
    ck: pd.DataFrame
    for slide, ck in checklist.items():
        ck_rows.append(ck.assign(slide=slide))
    if not ck_rows:
        return pd.DataFrame(columns=['slide', 'index', 'ce_l0', 'ce_level_px', 'ce_photo_px', 'center_rtre', 'ncc'])
    places: pd.DataFrame = one_per_place(pd.concat(ck_rows, ignore_index=True), radius_l0)
    merged: pd.DataFrame = places.merge(answers, on=['slide', 'index'], how='inner', suffixes=('_ck', ''))
    rows: List[Dict[str, object]] = []
    r: pd.Series
    for _, r in merged.iterrows():
        ans: Optional[Tuple[float, float]] = None if pd.isna(r['x0']) or pd.isna(r['y0']) else (float(r['x0']), float(r['y0']))
        ce: float = centre_error_l0(ans, (float(r['x0_ck']), float(r['y0_ck'])))
        ds: float = float(r['ds'])
        photo_px: float = ce / (ds * float(r['kappa']))
        rows.append(dict(slide=r['slide'], index=int(r['index']), ce_l0=ce, ce_level_px=ce / ds, ce_photo_px=photo_px,
                         center_rtre=photo_px / photo_diagonal_px((int(r['w']), int(r['h']))),
                         ncc=float(r['ncc']) if 'ncc' in merged.columns else math.nan))
    return pd.DataFrame(rows, columns=['slide', 'index', 'ce_l0', 'ce_level_px', 'ce_photo_px', 'center_rtre', 'ncc'])


def summarise_centre(table: pd.DataFrame) -> Dict[str, float]:
    """The main numbers of a `centre_table`: n, the median and P90 of the finite centre errors, the success rate with its Wilson interval at every
    threshold (fractions of the diagonal `f<frac>`, level px `px<t>`), and the AUC of each family with its slide-bootstrap interval."""
    out: Dict[str, float] = {'n': float(len(table))}
    slides: np.ndarray = table['slide'].to_numpy()
    fin: np.ndarray = table['ce_level_px'].to_numpy(dtype=float)
    fin = fin[np.isfinite(fin)]
    out['ce_level_px_median'] = float(np.median(fin)) if len(fin) else math.nan
    out['ce_level_px_p90'] = float(np.percentile(fin, 90)) if len(fin) else math.nan
    out['answered'] = float(len(fin) / len(table)) if len(table) else math.nan
    families: List[Tuple[str, str, Tuple[float, ...]]] = [('f', 'center_rtre', CENTRE_FRACTIONS), ('px', 'ce_level_px', CENTRE_LEVEL_PX)]
    prefix: str
    col: str
    ths: Tuple[float, ...]
    for prefix, col, ths in families:
        err: np.ndarray = table[col].to_numpy(dtype=float)
        rate: np.ndarray = success_curve(err, ths)
        auc: Dict[float, float] = auc_of_errors(err, ths)
        t: float
        p: float
        for t, p in zip(ths, rate):
            k: int = int(np.sum(err <= t))
            lo: float
            hi: float
            lo, hi = wilson_interval(k, len(err))
            out[f'{prefix}{t:g}_rate'] = float(p)
            out[f'{prefix}{t:g}_rate_lo'] = lo
            out[f'{prefix}{t:g}_rate_hi'] = hi
            out[f'{prefix}{t:g}_auc'] = auc[float(t)]
            blo: float
            bhi: float
            blo, bhi = slide_bootstrap(slides, err, lambda v, tt=t: auc_of_errors(v, (tt,))[float(tt)])
            out[f'{prefix}{t:g}_auc_lo'] = blo
            out[f'{prefix}{t:g}_auc_hi'] = bhi
    return out


# ── the pseudo-truth (secondary) ─────────────────────────────────────────────

@dataclass(frozen=True)
class Reference:
    """The pseudo-truth of one photo: the homography of an accepted run (`H_l0`: photo px -> level-0 px), the photo's size, the level's `ds`, the
    photo -> level scale `kappa`, the run it comes from (`source`) and its NCC."""
    slide: str
    index: int
    H_l0: np.ndarray
    photo_wh: Tuple[int, int]
    ds_ref: float
    kappa: float
    source: str
    ncc: float


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Points [N, 2] through a 3 x 3 homography."""
    p: np.ndarray = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def _valid(H: Optional[np.ndarray]) -> bool:
    return H is not None and H.shape == (3, 3) and bool(np.all(np.isfinite(H)))


def _corners(wh: Tuple[int, int]) -> np.ndarray:
    w: int
    h: int
    w, h = wh
    return np.array([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]])


def corner_error_l0(H_l0: Optional[np.ndarray], ref: Reference) -> float:
    """The photo's four corners through the answer's and the reference's homography to level 0: the mean of the four distances. None or not
    finite -> inf."""
    if not _valid(H_l0):
        return math.inf
    c: np.ndarray = _corners(ref.photo_wh)
    a: np.ndarray = _apply(H_l0, c)
    if not np.all(np.isfinite(a)):
        return math.inf
    return float(np.mean(np.hypot(*(a - _apply(ref.H_l0, c)).T)))


def corner_error_level_px(H_l0: Optional[np.ndarray], ref: Reference) -> float:
    """`corner_error_l0` in level px."""
    return corner_error_l0(H_l0, ref) / ref.ds_ref


def corner_error_photo_px(H_l0: Optional[np.ndarray], ref: Reference) -> float:
    """`corner_error_l0` in photo px."""
    return corner_error_l0(H_l0, ref) / (ref.ds_ref * ref.kappa)


def rtre(H_l0: Optional[np.ndarray], ref: Reference, grid: int = RTRE_GRID) -> float:
    """A grid x grid lattice inside the photo (10 % in from the border) through both homographies to level 0: the median distance over the mean
    diagonal of the reference's quadrilateral. None or not finite -> inf."""
    if not _valid(H_l0):
        return math.inf
    w: int
    h: int
    w, h = ref.photo_wh
    xs: np.ndarray = np.linspace(RTRE_INSET * w, (1.0 - RTRE_INSET) * w, grid)
    ys: np.ndarray = np.linspace(RTRE_INSET * h, (1.0 - RTRE_INSET) * h, grid)
    pts: np.ndarray = np.array([[x, y] for y in ys for x in xs])
    a: np.ndarray = _apply(H_l0, pts)
    if not np.all(np.isfinite(a)):
        return math.inf
    q: np.ndarray = _apply(ref.H_l0, _corners(ref.photo_wh))
    diag: float = 0.5 * (float(np.hypot(*(q[2] - q[0]))) + float(np.hypot(*(q[3] - q[1]))))
    return float(np.median(np.hypot(*(a - _apply(ref.H_l0, pts)).T)) / diag)


def references_from(rows: pd.DataFrame) -> List[Reference]:
    """`references.csv` (slide, index, h00..h22 in level 0, w, h, ds_ref, kappa, ncc, source) -> the references."""
    cols: List[str] = [f'h{i}{j}' for i in range(3) for j in range(3)]
    out: List[Reference] = []
    r: pd.Series
    for _, r in rows.iterrows():
        H: np.ndarray = r[cols].to_numpy(dtype=float).reshape(3, 3)
        out.append(Reference(str(r['slide']), int(r['index']), H, (int(r['w']), int(r['h'])), float(r['ds_ref']), float(r['kappa']),
                             str(r['source']), float(r['ncc'])))
    return out


def summarise_corner(table: pd.DataFrame) -> Dict[str, float]:
    """`slide`, `corner_err` (one unit, the caller's: level px or photo px; the thresholds are in it), `rtre`: n, AUC@3/5/10 with a slide
    bootstrap interval, the median (ANHIR's MMrTRE) and mean (AMrTRE, finite ones) of the rTRE, and the robustness (the share with a finite
    rTRE)."""
    out: Dict[str, float] = {'n': float(len(table))}
    err: np.ndarray = table['corner_err'].to_numpy(dtype=float)
    slides: np.ndarray = table['slide'].to_numpy()
    auc: Dict[float, float] = auc_of_errors(err, CORNER_PX)
    t: float
    lo: float
    hi: float
    for t in CORNER_PX:
        lo, hi = slide_bootstrap(slides, err, lambda v, tt=t: auc_of_errors(v, (tt,))[float(tt)])
        out[f'auc{t:g}'] = auc[float(t)]
        out[f'auc{t:g}_lo'] = lo
        out[f'auc{t:g}_hi'] = hi
    rt: np.ndarray = table['rtre'].to_numpy(dtype=float)
    fin: np.ndarray = rt[np.isfinite(rt)]
    out['rtre_median'] = float(np.median(fin)) if len(fin) else math.nan
    out['rtre_mean'] = float(np.mean(fin)) if len(fin) else math.nan
    out['robustness'] = float(len(fin) / len(rt)) if len(rt) else math.nan
    return out


# ── NCC as a confidence ──────────────────────────────────────────────────────

def ncc_precision_recall(ncc: np.ndarray, right: np.ndarray, thresholds: Sequence[float] = NCC_SWEEP) -> Dict[float, Tuple[float, float]]:
    """Per threshold t: (precision, recall). Precision = of the answers with NCC >= t, the share on the checklist; recall = of the answers on
    the checklist, the share with NCC >= t. `ncc` NaN (no answer) is never >= t; nan where a denominator is 0."""
    out: Dict[float, Tuple[float, float]] = {}
    ok: np.ndarray = np.nan_to_num(ncc.astype(float), nan=-math.inf)
    t: float
    for t in thresholds:
        sure: np.ndarray = ok >= t
        prec: float = float(np.mean(right[sure])) if sure.any() else math.nan
        rec: float = float(np.mean(sure[right])) if right.any() else math.nan
        out[float(t)] = (prec, rec)
    return out


def confident_wrong_rate(ncc: np.ndarray, right: np.ndarray, t: float = NCC_FOUND) -> float:
    """Of the answers with NCC >= t, the share that is off the checklist (sure but wrong); nan when no answer reaches t."""
    sure: np.ndarray = np.nan_to_num(ncc.astype(float), nan=-math.inf) >= t
    return float(np.mean(~right[sure])) if sure.any() else math.nan


def summarise_ncc(table: pd.DataFrame) -> Dict[str, float]:
    """`ncc` (NaN = no answer), `right` (bool: the answer is on the checklist): precision and recall at every threshold of `NCC_SWEEP`, the
    sure-but-wrong rate at `NCC_FOUND`, n."""
    ncc: np.ndarray = table['ncc'].to_numpy(dtype=float)
    right: np.ndarray = table['right'].to_numpy(dtype=bool)
    out: Dict[str, float] = {'n': float(len(table)), 'confident_wrong': confident_wrong_rate(ncc, right)}
    t: float
    pr: Tuple[float, float]
    for t, pr in ncc_precision_recall(ncc, right).items():
        out[f'precision@{t:g}'] = pr[0]
        out[f'recall@{t:g}'] = pr[1]
    return out


#: The metric families: a name -> the function that turns that family's table into numbers. A new family is a new entry.
FAMILIES: Dict[str, Callable[[pd.DataFrame], Dict[str, float]]] = {
    'centre': summarise_centre,
    'corner': summarise_corner,
    'ncc': summarise_ncc,
}


def summarise(family: str, table: pd.DataFrame) -> Dict[str, float]:
    """The numbers of one family (`FAMILIES`)."""
    return FAMILIES[family](table)


# ── the per-step criteria and the ground-truth sources (ONE copy of the evaluation) ─────────────────────────
# A step table (the scope tool's steps.csv: one row per photo, arm, step) is scored by a CRITERION: a per-row y and how the photos of a step are summarised. The criteria
# that need a ground truth are `<criterion>@<source>`, one for each source of `GT_SOURCES`; the table gets the columns `gt_corner_err_px@<source>`, `gt_rtre@<source>`
# (`score_all_sources`) from the stored per-step homographies h00..h22, so a source that appears later needs no measurement rerun.
#
# THE COMMON FRAME of the stored homographies: photo = the upright `side` x `side` square of the photo (x right, y down, pixel centres at integers), reference = the
# px of a frame at the level `ds`, read at level-0 origin (frame_x0, frame_y0): a homography in it takes square px -> frame px. It is a `Reference` with `ds_ref` 1 and
# `kappa` 1, so `corner_error_l0` and `rtre` above score it in frame px. A row's own h00..h22 are view px -> frame px; `to_common` puts a `rot` view back on the square.

CENTRE_TOL_PX: float = 32.0                          # `centre32`: the fit's centre within this of the checklist's centre (level-0 px)
PSEUDO_VOTERS: Tuple[str, ...] = ('sift', 'aliked', 'loftr', 'roma', 'dedode-b')      # the families that vote for the pseudo ground truth (scope_parts.VOTERS names their arms)
#: a method family scored as another one (the owner of this map: nothing else spells it): the family's arms are scored against the H* made without THAT voter's vote, as the voter's own are. lgsift is sift's features through LightGlue, so it
#: is scored as the SIFT family; the voting itself is unchanged (`PSEUDO_VOTERS`).
SCORE_FAMILY: Dict[str, str] = {'lgsift': 'sift'}
PSEUDO_GT_FILE: str = 'pseudo_gt.csv'              # under the job's result directory: one row per photo (MODE=pseudogt)
PSEUDO_GT_LOO_FILE: str = 'pseudo_gt_loo.csv'        # one row per (photo, left-out voter): the H* of the others (what a voter is scored against)
HUMAN_DIR: str = os.path.join(DEMO_DIR, 'result', 'verify', 'landmarks')
#: the demo page owns the landmark files (DemoLocaScope verify.py `landmark_file`: `<slide>_<index>[.relabel].csv`, the slide with its commas; verify_rules.LANDMARK_COLUMNS)
HUMAN_COLS: Tuple[str, str, str, str] = ('photo_x', 'photo_y', 'slide_x', 'slide_y')
HUMAN_MIN_PAIRS: int = 4
HUMAN_FIT_FILE: str = 'human_fit.tsv'
RTRE_FAIL: float = 1.0                               # `gt_rtre` of a failed fit: an error of the whole footprint diagonal (so the plotted medians and means stay finite)


def _num(m: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(m[col], errors='coerce')


@dataclass(frozen=True)
class Criterion:
    """One way to say a step is accurate. `row`: the y of each row of a step's photos; `stat`: how the photos of a step are summarised (`median` or `mean`);
    `agg`: when set, `row` is the per-photo error and the step's y is `agg` of them (`stat` is then only the label); `right`: whether a row is right, for the heatmap (None: the criterion has no right / wrong); `needs`: the table columns it reads (a criterion whose column is absent or
    empty is not available); `source`: the ground-truth source it needs, else blank."""
    name: str
    title: str
    ylabel: str
    ylim: Optional[Tuple[float, float]]
    row: Callable[[pd.DataFrame], pd.Series]
    stat: str
    right: Optional[Callable[[pd.DataFrame], pd.Series]]
    needs: Tuple[str, ...]
    source: str = ''
    agg: Optional[Callable[[pd.Series], float]] = None      # set: the step's y is `agg(row of its photos)` (a set-level number such as the AUC), not a `stat` of per-photo y
    drawn_by_default: bool = True                            # False: selectable by name (`chosen_criteria`), not drawn when no choice is given
    thresholds: Tuple[float, ...] = ()                       # an AUC criterion: the thresholds (in the error's unit) whose AUCs `agg` averages; the report also shows the first and the last one


DEFAULT_GT_SOURCE: str = 'gt'     # the ground-truth source whose criteria are drawn by default (the others are selectable by name)


def gt_criteria(source: str) -> List[Criterion]:
    """The two criteria that score against ground-truth source `source` (corner AUC, rTRE; drawn by default only for `DEFAULT_GT_SOURCE`)."""
    err: str = f'gt_corner_err_px@{source}'
    rt: str = f'gt_rtre@{source}'
    return [
        Criterion(f'corner-auc@{source}', 'corner AUC, mean of ' + ' / '.join(f'@{t:g}' for t in CORNER_PX) + f' px ({source} ground truth, px of the stage-1 level)',
                  'corner AUC (mean of ' + '/'.join(f'@{t:g}' for t in CORNER_PX) + ' px)', (-0.08, 1.12),
                  lambda m: _num(m, err), 'AUC', None, (err,), source, lambda s: mean_auc(s, CORNER_PX), source == DEFAULT_GT_SOURCE, CORNER_PX),
        Criterion(f'rtre@{source}', f'relative target registration error ({source} ground truth; lower is better)', 'rTRE', None,
                  lambda m: _num(m, rt), 'median', None, (rt,), source, None, source == DEFAULT_GT_SOURCE)]


#: criterion name -> the criterion; the ground-truth ones are made for every source of `GT_SOURCES` (below)
CRITERIA: Dict[str, Criterion] = {c.name: c for c in (
    Criterion('ncc', 'NCC (the value itself; a failed fit counts 0)', 'NCC', (-0.08, 1.12), lambda m: _num(m, 'ncc').fillna(0.0), 'median',
              lambda m: _num(m, 'ncc') >= NCC_FOUND, ('ncc',)),
    Criterion('centre32', f'centre within {CENTRE_TOL_PX:g} px of the checklist (regardless of NCC)', 'share centre ok', (-0.08, 1.12),
              lambda m: (_num(m, 'err_ck') <= CENTRE_TOL_PX).astype(float), 'mean', lambda m: _num(m, 'err_ck') <= CENTRE_TOL_PX, ('err_ck',)),
    Criterion('ncc+centre32', f'NCC >= {NCC_FOUND:g} and centre within {CENTRE_TOL_PX:g} px (the step\'s `right`)', 'share right', (-0.08, 1.12),
              lambda m: (m['kind'] == 'ok').astype(float), 'mean', lambda m: m['kind'] == 'ok', ('kind',)),
)}


def criterion_available(df: pd.DataFrame, c: Criterion) -> Tuple[bool, str]:
    """(available, why not): every column the criterion needs is in the table and holds a value."""
    missing: List[str] = [col for col in c.needs if col not in df.columns or (col != 'kind' and not pd.to_numeric(df[col], errors='coerce').notna().any())]
    why: str = f'not available yet: no {c.source} ground truth' if c.source else f'not available: {", ".join(missing)} not in the steps tables'
    return (not missing), ('' if not missing else why)


def chosen_criteria(df: pd.DataFrame, choice: str) -> Tuple[List[str], List[str]]:
    """(the criteria drawn, the lines that say why a chosen one is not): the comma list `choice`, or every registered one that is drawn by default; the unavailable are only reported."""
    names: List[str] = [n for n in choice.split(',') if n] or [n for n, c in CRITERIA.items() if c.drawn_by_default]
    unknown: List[str] = [n for n in names if n not in CRITERIA]
    if unknown:
        raise SystemExit(f'--criteria: unknown {unknown}; they are {list(CRITERIA)}')
    drawn: List[str] = []
    notes: List[str] = []
    n: str
    for n in names:
        ok: bool
        why: str
        ok, why = criterion_available(df, CRITERIA[n])
        if ok:
            drawn.append(n)
        else:
            notes.append(f'criterion {n}: {why}')
    return drawn, notes


# ── the common frame ─────────────────────────────────────────────────────────

def back_map(photo_hw: Tuple[int, int], turn: int) -> np.ndarray:
    """The 3 x 3 map from the px of `rotate_query(photo, turn)` (np.rot90, counter-clockwise) to the photo's own (the repo's `unrotate_points`, as an affine map)."""
    from locascope.core.stage3_localization.PointMatching import unrotate_points      # noqa: PLC0415  (torch is imported with it: only where a map is made)
    pts: np.ndarray = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], np.float64)
    q: np.ndarray = unrotate_points(pts, photo_hw, turn).astype(np.float64)
    return np.array([[q[1, 0] - q[0, 0], q[2, 0] - q[0, 0], q[0, 0]], [q[1, 1] - q[0, 1], q[2, 1] - q[0, 1], q[0, 1]], [0.0, 0.0, 1.0]], np.float64)


def to_common(h_row: np.ndarray, rotation: str, angle: int, side: int) -> np.ndarray:
    """A row's homography (the view's px -> the frame's) as the common one (the upright square's px -> the frame's): `pre` is as it is, a `rot` view (the square turned by
    `angle`) is brought back through `back_map`."""
    if rotation == 'pre':
        return np.asarray(h_row, np.float64)
    return np.asarray(h_row, np.float64) @ np.linalg.inv(back_map((side, side), int(angle)))


def frame_reference(h: np.ndarray, side: int) -> Reference:
    """A common-frame homography as a `Reference` (frame px: `ds_ref` 1, `kappa` 1), so the functions above score against it."""
    return Reference('', 0, np.asarray(h, np.float64), (side, side), 1.0, 1.0, 'frame', math.nan)


def h_of_cols(r: Any, prefix: str = 'h') -> Optional[np.ndarray]:
    """The 3 x 3 homography of a row's (or a csv row's) `<prefix>00` .. `<prefix>22`; None where a cell is blank."""
    v: np.ndarray = pd.to_numeric(pd.Series([r[f'{prefix}{i}{j}'] for i in range(3) for j in range(3)]), errors='coerce').to_numpy(np.float64)
    return None if not bool(np.isfinite(v).all()) else v.reshape(3, 3)


# ── the ground-truth sources ─────────────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class GtTable:
    """The ground truth of one source: `full[uid]` = (the photo's H as a `Reference` in the common frame, the photo's square (sq_x, sq_y) it was made on);
    `left[(uid, voter family)]` = the same made without that voter (only the pseudo source has them: a voter is scored against it; every other method against `full`);
    `human`: the uids whose `full` is a human landmark homography (no voter made it, so every method is scored against `full`; `gt_ref` says `human`)."""
    full: Dict[str, Tuple[Reference, Tuple[int, int]]]
    left: Dict[Tuple[str, str], Reference]
    human: FrozenSet[str] = frozenset()


def load_pseudo_gt(out: Path) -> Optional[GtTable]:
    """The `pseudo` source: `pseudo_gt.csv` and `pseudo_gt_loo.csv` of MODE=pseudogt, the accepted photos only; None where the files are not there."""
    gt_path: Path = out / PSEUDO_GT_FILE
    loo_path: Path = out / PSEUDO_GT_LOO_FILE
    if not gt_path.is_file() or not loo_path.is_file():
        return None
    gt: pd.DataFrame = pd.read_csv(gt_path)
    loo: pd.DataFrame = pd.read_csv(loo_path)
    side: Dict[str, int] = {str(u): int(s) for u, s in zip(gt['uid'], gt['photo_side'])} if 'photo_side' in gt.columns else {}
    full: Dict[str, Tuple[Reference, Tuple[int, int]]] = {}
    r: Any
    for _, r in gt[gt['status'] == 'accepted'].iterrows():
        h: Optional[np.ndarray] = h_of_cols(r)
        if h is not None:
            full[str(r['uid'])] = (frame_reference(h, side[str(r['uid'])]), (int(r['sq_x']), int(r['sq_y'])))
    left: Dict[Tuple[str, str], Reference] = {}
    for _, r in loo[loo['status'] == 'accepted'].iterrows():
        h = h_of_cols(r)
        if h is not None and str(r['uid']) in side:
            left[(str(r['uid']), str(r['left_out']))] = frame_reference(h, side[str(r['uid'])])
    return GtTable(full, left)


def human_homography(path: Path) -> Optional[Tuple[np.ndarray, int, float]]:
    """(H photo px -> level-0 px by least squares (no RANSAC), the number of pairs, the RMS residual in level-0 px) of a landmark file; None where it has fewer than
    `HUMAN_MIN_PAIRS` pairs or the fit fails."""
    d: pd.DataFrame = pd.read_csv(path)
    missing: List[str] = [c for c in HUMAN_COLS if c not in d.columns]
    if missing:
        raise SystemExit(f'{path}: landmark columns {missing} missing (want {list(HUMAN_COLS)})')
    d = d.dropna(subset=list(HUMAN_COLS))
    if len(d) < HUMAN_MIN_PAIRS:
        return None
    src: np.ndarray = d[[HUMAN_COLS[0], HUMAN_COLS[1]]].to_numpy(np.float64)
    dst: np.ndarray = d[[HUMAN_COLS[2], HUMAN_COLS[3]]].to_numpy(np.float64)
    h: Optional[np.ndarray]
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None or not bool(np.isfinite(h).all()):
        return None
    res: np.ndarray = np.hypot(*(_apply(h, src) - dst).T)
    return np.asarray(h, np.float64), len(d), float(np.sqrt((res ** 2).mean()))


def human_common(h_l0: np.ndarray, g: Any) -> np.ndarray:
    """A human H (photo px -> level-0 px) in the common frame (square px -> frame px): the square's px to the photo's (the upright square cut at (sq_x, sq_y) of the photo
    turned by its true rotation), through H to level 0, then to the frame's px (origin `frame_x0`, `frame_y0`, step `frame_ds`). `g` = a row of pseudo_gt.csv."""
    shift: np.ndarray = np.array([[1.0, 0.0, float(g['sq_x'])], [0.0, 1.0, float(g['sq_y'])], [0.0, 0.0, 1.0]])
    to_photo: np.ndarray = back_map((int(g['photo_h']), int(g['photo_w'])), int(g['rot_true'])) @ shift
    ds: float = float(g['frame_ds'])
    to_frame: np.ndarray = np.array([[1.0 / ds, 0.0, -float(g['frame_x0']) / ds], [0.0, 1.0 / ds, -float(g['frame_y0']) / ds], [0.0, 0.0, 1.0]])
    return to_frame @ np.asarray(h_l0, np.float64) @ to_photo


def photo_to_level0(h_common: np.ndarray, g: Any) -> np.ndarray:
    """The inverse of `human_common`: a common-frame homography (square px -> frame px) as the photo's own map (photo px -> level-0 px).
    `g` = a row of pseudo_gt.csv."""
    shift: np.ndarray = np.array([[1.0, 0.0, float(g['sq_x'])], [0.0, 1.0, float(g['sq_y'])], [0.0, 0.0, 1.0]])
    to_photo: np.ndarray = back_map((int(g['photo_h']), int(g['photo_w'])), int(g['rot_true'])) @ shift
    ds: float = float(g['frame_ds'])
    from_frame: np.ndarray = np.array([[ds, 0.0, float(g['frame_x0'])], [0.0, ds, float(g['frame_y0'])], [0.0, 0.0, 1.0]])
    return from_frame @ np.asarray(h_common, np.float64) @ np.linalg.inv(to_photo)


def read_gt_geometry(out: Path) -> Optional[pd.DataFrame]:
    """pseudo_gt.csv of `out` indexed by uid (the photo's slide, index, size, square and frame); None where the file is not there."""
    gt_path: Path = out / PSEUDO_GT_FILE
    return pd.read_csv(gt_path).set_index('uid') if gt_path.is_file() else None


def read_human_gt(out: Path) -> Tuple[Optional[GtTable], List[Dict[str, Any]]]:
    """`load_human_gt` without the write: the table (None where there is no landmark file) and the fits (pairs and residual of every photo and set)."""
    gt_path: Path = out / PSEUDO_GT_FILE
    if not Path(HUMAN_DIR).is_dir() or not gt_path.is_file():
        return None, []
    geometry: pd.DataFrame = pd.read_csv(gt_path).set_index('uid')
    full: Dict[str, Tuple[Reference, Tuple[int, int]]] = {}
    fits: List[Dict[str, Any]] = []
    uid: Any
    g: Any
    for uid, g in geometry.iterrows():
        if 'frame_ds' not in geometry.columns or pd.isna(g['frame_ds']):
            continue
        p: Path = Path(HUMAN_DIR) / f'{g["slide"]}_{int(g["index"])}.csv'          # the demo's own spelling: the slide with its commas
        if not p.is_file():
            continue
        got: Optional[Tuple[np.ndarray, int, float]] = human_homography(p)
        if got is None:
            continue
        uid = str(uid)
        side: int = int(g['photo_side'])
        full[uid] = (frame_reference(human_common(got[0], g), side), (int(g['sq_x']), int(g['sq_y'])))
        fits.append({'uid': uid, 'set': 'label', 'n_pairs': got[1], 'rms_l0_px': got[2]})
        again: Path = p.with_name(f'{g["slide"]}_{int(g["index"])}.relabel.csv')
        if again.is_file():
            second: Optional[Tuple[np.ndarray, int, float]] = human_homography(again)
            if second is not None:
                fits.append({'uid': uid, 'set': 'relabel', 'n_pairs': second[1], 'rms_l0_px': second[2],
                             'noise_corner_px': corner_error_l0(human_common(second[0], g), full[uid][0])})      # the annotation noise: label vs re-label
    if not full:
        return None, fits
    return GtTable(full, {}), fits


def load_human_gt(out: Path) -> Optional[GtTable]:
    """The `human` source: the demo's landmark files (`HUMAN_DIR`) of the photos that have a row in pseudo_gt.csv (it holds the photo's frame and square; the pseudo run covers
    every photo of the sample), in the common frame; writes `human_fit.tsv` (pairs and residual of every photo and set, the annotation noise label vs re-label) under `out`.
    None where there is no landmark file."""
    table: Optional[GtTable]
    fits: List[Dict[str, Any]]
    table, fits = read_human_gt(out)
    if table is None:
        return None
    (out / HUMAN_FIT_FILE).write_text(pd.DataFrame(fits).to_csv(sep='\t', index=False))
    return table


def merge_gt(pseudo: Optional[GtTable], human: Optional[GtTable]) -> Optional[GtTable]:
    """The `gt` source, ONE ground truth: per photo the accepted pseudo H* where there is one (with its leave-one-voter-out H*s), else the human landmark homography
    (`load_human_gt`). A photo that has both takes the pseudo one (the human file is then not used for it; today no photo has both: the human photos are the non-accepted pseudo
    rows). None where neither source has data."""
    if pseudo is None and human is None:
        return None
    full: Dict[str, Tuple[Reference, Tuple[int, int]]] = dict(human.full) if human is not None else {}
    if pseudo is not None:
        full.update(pseudo.full)
    only_human: FrozenSet[str] = frozenset(human.full if human is not None else {}) - frozenset(pseudo.full if pseudo is not None else {})
    return GtTable(full, dict(pseudo.left) if pseudo is not None else {}, only_human)


def load_combined_gt(out: Path) -> Optional[GtTable]:
    """The `gt` source (`merge_gt` of the pseudo and the human tables); writes `human_fit.tsv` as `load_human_gt` does."""
    return merge_gt(load_pseudo_gt(out), load_human_gt(out))


def read_combined_gt(out: Path) -> Optional[GtTable]:
    """`load_combined_gt`'s table WITHOUT writing into another job's directory (the card reads the scope job's result, it does not add to it)."""
    return merge_gt(load_pseudo_gt(out), read_human_gt(out)[0])


#: the ground-truth sources (one place): name -> its loader (None where it has no data yet). The criteria `<criterion>@<source>` and the columns `gt_*@<source>` follow it.
#: `gt` is the one the report draws by default (`DEFAULT_GT_SOURCE`): pseudo where accepted, else human.
GT_SOURCES: Dict[str, Callable[[Path], Optional[GtTable]]] = {'pseudo': load_pseudo_gt, 'human': load_human_gt, 'gt': load_combined_gt}
CRITERIA.update({c.name: c for s in GT_SOURCES for c in gt_criteria(s)})


def score_rows(df: pd.DataFrame, table: GtTable, source: str, voters: Sequence[str] = PSEUDO_VOTERS) -> pd.DataFrame:
    """The steps table with `gt_corner_err_px@<source>`, `gt_rtre@<source>` (`rtre`) and `gt_ref@<source>` (`full` | `loo` | `human`,
    blank where there is no ground truth): every row's homography is brought to the common frame (`to_common`) and scored against the photo's ground truth, for a method of a voting
    family (`SCORE_FAMILY` maps lgsift to sift) the H made without that voter (`table.left`), for the others the full one; a photo whose truth is a human landmark homography
    (`table.human`) is scored against it by every method. A row without a fit on a photo that has a ground truth is the worst (inf, all three). A photo with no ground truth is
    blank (nan: not counted)."""
    err: List[float] = []
    rt: List[float] = []
    ref: List[str] = []
    n_moved: int = 0
    row: Any
    for row in df.to_dict('records'):
        uid: str = str(row['uid'])
        family: str = str(row['arm']).split(':')[0]
        family = SCORE_FAMILY.get(family, family)
        votes: bool = family in voters and bool(table.left) and uid not in table.human           # a voter is scored against the H made without it (a source with none: the full H)
        h_ref: Optional[Reference] = table.left.get((uid, family)) if votes else (table.full[uid][0] if uid in table.full else None)
        sq: Tuple[float, float] = (float(pd.to_numeric(row['sq_x'], errors='coerce')), float(pd.to_numeric(row['sq_y'], errors='coerce')))
        if h_ref is not None and uid in table.full and sq != (float(table.full[uid][1][0]), float(table.full[uid][1][1])):
            n_moved += 1                                               # the photo's square is not the one the ground truth was made on: no ground truth for this row
            h_ref = None
        if h_ref is None:
            err.append(math.nan)
            rt.append(math.nan)
            ref.append('')
            continue
        h_row: Optional[np.ndarray] = h_of_cols(row)
        ref.append('human' if uid in table.human else ('loo' if votes else 'full'))
        if h_row is None:
            err.append(math.inf)
            rt.append(RTRE_FAIL)
            continue
        h_c: np.ndarray = to_common(h_row, str(row['rotation']), int(float(row['rot_angle'] or 0)), h_ref.photo_wh[0])
        e: float = corner_error_l0(h_c, h_ref)
        t: float = rtre(h_c, h_ref)
        err.append(e)
        rt.append(t if math.isfinite(t) else RTRE_FAIL)
    if n_moved:
        print(f'ground truth {source}: {n_moved} rows are on a square that is not the one it was made on (blank)', flush=True)
    out_df: pd.DataFrame = df.copy()
    out_df[f'gt_corner_err_px@{source}'] = err
    out_df[f'gt_rtre@{source}'] = rt
    out_df[f'gt_ref@{source}'] = ref
    return out_df


def score_all_sources(df: pd.DataFrame, out: Path, voters: Sequence[str] = PSEUDO_VOTERS) -> pd.DataFrame:
    """The steps table with the columns of every source that has data (the criteria of a source without data say they are not available yet), and `gt_pseudo_vs_human.tsv`
    under `out` (the pseudo ground truth's own error: per photo, its corner error and rTRE against the human H)."""
    out_df: pd.DataFrame = df
    tables: Dict[str, GtTable] = {}
    name: str
    for name, load in GT_SOURCES.items():
        table: Optional[GtTable] = load(out)
        if table is not None:
            tables[name] = table
            out_df = score_rows(out_df, table, name, voters)
    if 'pseudo' in tables and 'human' in tables:
        rows: List[Dict[str, Any]] = [{'uid': uid, 'corner_px_pseudo_vs_human': corner_error_l0(r.H_l0, tables['human'].full[uid][0]), 'rtre': rtre(r.H_l0, tables['human'].full[uid][0])}
                                      for uid, (r, _sq) in tables['pseudo'].full.items() if uid in tables['human'].full]
        (out / 'gt_pseudo_vs_human.tsv').write_text(pd.DataFrame(rows).to_csv(sep='\t', index=False, float_format='%.4g'))
    return out_df
