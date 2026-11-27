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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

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


def pose_auc(errors: np.ndarray, thresholds: Sequence[float] = CORNER_PX) -> Dict[float, float]:
    """SuperGlue / LoFTR's AUC: errors sorted, the recall staircase integrated over [0, t] and divided by t. inf stays in the denominator (no
    answer = not matched). Works for any error unit, with thresholds in that unit."""
    out: Dict[float, float] = {}
    n: int = len(errors)
    if n == 0:
        return {float(t): math.nan for t in thresholds}
    e: np.ndarray = np.concatenate([[0.0], np.sort(errors.astype(float))])
    r: np.ndarray = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    t: float
    for t in thresholds:
        last: int = int(np.searchsorted(e, t))
        xs: np.ndarray = np.concatenate([e[:last], [t]])
        ys: np.ndarray = np.concatenate([r[:last], [r[last - 1]]])
        out[float(t)] = float(np.sum(np.diff(xs) * (ys[:-1] + ys[1:]) / 2.0) / t)
    return out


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
        auc: Dict[float, float] = pose_auc(err, ths)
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
            blo, bhi = slide_bootstrap(slides, err, lambda v, tt=t: pose_auc(v, (tt,))[float(tt)])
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
    auc: Dict[float, float] = pose_auc(err, CORNER_PX)
    t: float
    lo: float
    hi: float
    for t in CORNER_PX:
        lo, hi = slide_bootstrap(slides, err, lambda v, tt=t: pose_auc(v, (tt,))[float(tt)])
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
