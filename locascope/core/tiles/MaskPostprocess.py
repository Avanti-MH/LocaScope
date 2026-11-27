"""Tissue mask from a stored PC1, with every step after the projection in ONE place: threshold, close, open, fill holes, remove small
blobs, and an optional edge refinement on a slide thumbnail. Pure numpy / cv2; the one implementation both the label builder
(`training/HestFt/Teacher`) and the demo's tuning tool call, so the two cannot disagree.

    cfg   = MaskPostConfig(threshold=0.5, otsu=False, close=7, open=7, fill_holes=False, min_blob_cells=0, refine='',
                           refine_ds=16.0, refine_radius=8, refine_eps=1e-3, refine_band=8, refine_sat=None)   # these are the defaults
    cells = postprocess_cells(pc1, cfg)                       # [rows, cols] bool on the PC1 grid, no slide needed
    mask  = postprocess_slide(stored, cfg, thumb)             # a SlideMask in, a SlideMask out; `thumb` only when cfg.refine

WHAT THE DEFAULTS ARE. Today's `uni2_pca` recipe: PC1 above 0.5 is tissue (`larger_pca_as_fg`), then a close and an open with a 7 x 7
kernel, in that order (`Uni2PcaSegmenter._clean`). A cell whose PC1 is exactly 0 was NOT ENCODED (a tile touching the unscanned canvas or
flat glass is skipped and its components stay 0, `Uni2PcaSegmenter.components_wsi`): it is background, and it is left out of an Otsu
threshold. So with the defaults the result is the stored uni2_pca mask, cell for cell (`postprocess_slide` reports how many cells differ).

THE STEPS, in this order: threshold (a value, or the Otsu threshold of the slide's encoded PC1), close, open (kernel sizes in cells, 0 = off),
fill the holes inside a blob, drop the blobs under `min_blob_cells` cells (8-connected), then the refinement.

REFINEMENT (`REFINERS`, chosen by name): the cell mask is enlarged to a thumbnail of the slide (`refine_ds`) and its edge is moved onto the
tissue the image shows. `guided`: a guided filter of the mask with the grey thumbnail as the guide (`refine_radius` px, `refine_eps`),
cut at 0.5. `saturation`: only inside a band of `refine_band` px around the mask's edge, a pixel is tissue when its HSV saturation reaches
`refine_sat` (0..255; None = the Otsu threshold of the thumbnail's saturation); outside the band the mask stays. The result is at the
thumbnail's resolution, its own grid (`SlideMask.mask_ds`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from locascope.core.config.ConfigIdentity import IdentifiedConfig
from locascope.core.slides.ReadGeometry import ReadSpec, nearest_level
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.tiles.TissueMask import SlideMask


@dataclass(frozen=True)
class MaskPostConfig(IdentifiedConfig):
    """What turns a PC1 plane into a mask. Every field moves the mask, so every field is identity."""
    threshold:      float = 0.5               # PC1 above it is tissue (ignored when `otsu`)
    otsu:           bool = False              # the slide's own Otsu threshold of its encoded PC1
    close:          int = 7                   # cells; 0 = off
    open:           int = 7                   # cells; 0 = off
    fill_holes:     bool = False
    min_blob_cells: int = 0                   # 0 = keep every blob
    refine:         str = ''                  # a REFINERS name; '' = none
    refine_ds:      float = 16.0              # the thumbnail's downsample
    refine_radius:  int = 8                   # guided: window radius, thumbnail px
    refine_eps:     float = 1e-3              # guided: regularisation, on a guide in 0..1
    refine_band:    int = 8                   # saturation: band around the mask edge, thumbnail px
    refine_sat:     Optional[float] = None    # saturation: threshold on 0..255; None = Otsu

    BASELINE = {'threshold': 0.5, 'otsu': False, 'close': 7, 'open': 7, 'fill_holes': False, 'min_blob_cells': 0, 'refine': '',
                'refine_ds': 16.0, 'refine_radius': 8, 'refine_eps': 1e-3, 'refine_band': 8, 'refine_sat': None}

    def __post_init__(self) -> None:
        if self.refine and self.refine not in REFINERS:
            raise ValueError(f'refine must be one of {sorted(REFINERS)} or empty, got {self.refine!r}')
        if min(self.close, self.open, self.min_blob_cells, self.refine_radius, self.refine_band) < 0:
            raise ValueError('sizes are cells or pixels, not negative')


# ── the steps on the cell grid ───────────────────────────────────────────────

def otsu_threshold(values: np.ndarray) -> float:
    """The Otsu threshold of `values` (any shape, float): the cut of a 256-bin histogram over [min, max] that maximises the variance
    between the two sides. A constant input has no cut: its value."""
    v: np.ndarray = np.asarray(values, np.float64).ravel()
    lo: float = float(v.min())
    hi: float = float(v.max())
    if hi <= lo:
        return lo
    hist: np.ndarray = np.histogram(v, bins=256, range=(lo, hi))[0].astype(np.float64)
    centres: np.ndarray = lo + (np.arange(256) + 0.5) * (hi - lo) / 256
    w0: np.ndarray = np.cumsum(hist)
    w1: np.ndarray = w0[-1] - w0
    m0: np.ndarray = np.cumsum(hist * centres) / np.maximum(w0, 1.0)
    m1: np.ndarray = (np.sum(hist * centres) - np.cumsum(hist * centres)) / np.maximum(w1, 1.0)
    between: np.ndarray = w0 * w1 * (m0 - m1) ** 2
    # Between two separated modes the variance is flat over every cut in the empty gap; `argmax` alone takes the gap's first edge, hugging the
    # lower mode. Every cut that ties the maximum is as good, so the threshold is the middle of that plateau.
    best: np.ndarray = np.flatnonzero(between >= between.max() * (1.0 - 1e-9))
    cut: float = 0.5 * float(best[0] + best[-1])
    return float(lo + (cut + 1.0) * (hi - lo) / 256)           # the bin edge between the two sides (the plateau's middle edge)


def _open_close(mask: np.ndarray, op: int, size: int) -> np.ndarray:
    if size <= 0:
        return mask
    return cv2.morphologyEx(mask, op, np.ones((size, size), np.uint8))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """bool: every background region that does not touch the plane's border becomes tissue."""
    inv: np.ndarray = (~mask).astype(np.uint8)
    n: int
    labels: np.ndarray
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    border: np.ndarray = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside: np.ndarray = np.zeros(n, bool)
    outside[border] = True
    return mask | ((labels > 0) & ~outside[labels])


def remove_small_blobs(mask: np.ndarray, min_cells: int) -> np.ndarray:
    """bool: the 8-connected blobs of at least `min_cells` cells."""
    if min_cells <= 0:
        return mask
    n: int
    labels: np.ndarray
    stats: np.ndarray
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep: np.ndarray = stats[:, cv2.CC_STAT_AREA] >= min_cells
    keep[0] = False
    return keep[labels]


def postprocess_cells(pc1: np.ndarray, cfg: MaskPostConfig) -> np.ndarray:
    """bool [rows, cols]: threshold, close, open, fill, small blobs of one PC1 plane. A PC1 of exactly 0 is a cell nobody encoded."""
    p: np.ndarray = np.asarray(pc1, np.float32)
    encoded: np.ndarray = p != 0
    thr: float = otsu_threshold(p[encoded]) if cfg.otsu and encoded.any() else float(cfg.threshold)
    mask: np.ndarray = ((p > thr) & encoded).astype(np.uint8)
    mask = _open_close(mask, cv2.MORPH_CLOSE, cfg.close)
    mask = _open_close(mask, cv2.MORPH_OPEN, cfg.open)
    out: np.ndarray = mask.astype(bool)
    if cfg.fill_holes:
        out = fill_holes(out)
    return remove_small_blobs(out, cfg.min_blob_cells)


# ── cell classes read from a thumbnail or from the mask's own shape (the teacher's fixes) ─────

def _cell_share(plane: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """float32 [rows, cols]: the share of each cell (the plane resized onto the `shape` grid, area average) that `plane` holds."""
    return cv2.resize(plane.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def ink_cells(thumb: np.ndarray, shape: Tuple[int, int], frac: float, hue_lo: int, hue_hi: int, sat_min: int, val_max: int,
              black_val: int) -> np.ndarray:
    """bool [rows, cols] on the `shape` grid: the cells where at least `frac` of the thumbnail looks like pen ink. A pixel is ink when it
    is dark (HSV V <= `black_val`, any hue) or dark and coloured: hue in [hue_lo, hue_hi] (OpenCV 0..179; blue and green), S >= `sat_min`
    and V <= `val_max`. H&E pink / purple and brown DAB lie outside the hue band."""
    hsv: np.ndarray = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    h: np.ndarray = hsv[..., 0]
    s: np.ndarray = hsv[..., 1]
    v: np.ndarray = hsv[..., 2]
    black: np.ndarray = v <= black_val
    coloured: np.ndarray = (h >= hue_lo) & (h <= hue_hi) & (s >= sat_min) & (v <= val_max)
    return _cell_share(black | coloured, shape) >= frac


def edge_line_cells(mask: np.ndarray, cell_px: Tuple[float, float], aspect: float, width_px: float) -> np.ndarray:
    """bool plane: the cells of the 8-connected blobs of `mask` that touch the plane's border and are thin and long -- a slide edge or
    a scan boundary, not tissue. Thin: the shorter side of the blob's bounding box is at most `width_px` (level-0 px, `cell_px` = one
    cell's width and height) and the longer side is at least `aspect` times the shorter."""
    rows, cols = mask.shape
    n: int
    labels: np.ndarray
    stats: np.ndarray
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    left: np.ndarray = stats[:, cv2.CC_STAT_LEFT]
    top: np.ndarray = stats[:, cv2.CC_STAT_TOP]
    w: np.ndarray = stats[:, cv2.CC_STAT_WIDTH] * float(cell_px[0])
    h: np.ndarray = stats[:, cv2.CC_STAT_HEIGHT] * float(cell_px[1])
    touches: np.ndarray = (left == 0) | (top == 0) | (left + stats[:, cv2.CC_STAT_WIDTH] == cols) | (top + stats[:, cv2.CC_STAT_HEIGHT] == rows)
    short: np.ndarray = np.minimum(w, h)
    long: np.ndarray = np.maximum(w, h)
    thin: np.ndarray = (short <= width_px) & (long >= aspect * np.maximum(short, 1e-9))
    hit: np.ndarray = touches & thin
    hit[0] = False
    return hit[labels]


def blank_cells(thumb: np.ndarray, shape: Tuple[int, int], std_max: float) -> np.ndarray:
    """bool [rows, cols] on the `shape` grid: the cells whose grey thumbnail varies by less than `std_max` (standard deviation, 0..255)
    -- near-blank glass or a flat smear."""
    grey: np.ndarray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean: np.ndarray = _cell_share(grey, shape)
    mean_sq: np.ndarray = _cell_share(grey * grey, shape)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)) < std_max


# ── the refinement on a thumbnail ────────────────────────────────────────────

def _enlarge(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """The cell mask at the thumbnail's resolution, nearest cell."""
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def refine_guided(mask: np.ndarray, thumb: np.ndarray, cfg: MaskPostConfig) -> np.ndarray:
    """Guided filter (He et al.) of the enlarged mask, the grey thumbnail the guide, cut at 0.5."""
    r: int = int(cfg.refine_radius)
    k: Tuple[int, int] = (2 * r + 1, 2 * r + 1)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)

    guide: np.ndarray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p: np.ndarray = _enlarge(mask, guide.shape).astype(np.float32)
    mean_i: np.ndarray = mean(guide)
    mean_p: np.ndarray = mean(p)
    var_i: np.ndarray = mean(guide * guide) - mean_i * mean_i
    cov_ip: np.ndarray = mean(guide * p) - mean_i * mean_p
    a: np.ndarray = cov_ip / (var_i + float(cfg.refine_eps))
    b: np.ndarray = mean_p - a * mean_i
    return (mean(a) * guide + mean(b)) > 0.5


def refine_saturation(mask: np.ndarray, thumb: np.ndarray, cfg: MaskPostConfig) -> np.ndarray:
    """Inside a band of `refine_band` px around the enlarged mask's edge, tissue is where the HSV saturation reaches the threshold."""
    sat: np.ndarray = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)[..., 1]
    thr: float = float(cfg.refine_sat) if cfg.refine_sat is not None else otsu_threshold(sat)
    big: np.ndarray = _enlarge(mask, sat.shape)
    k: np.ndarray = np.ones((2 * int(cfg.refine_band) + 1,) * 2, np.uint8)
    u8: np.ndarray = big.astype(np.uint8)
    band: np.ndarray = (cv2.dilate(u8, k) != 0) & (cv2.erode(u8, k) == 0)
    return np.where(band, sat >= thr, big)


#: name -> `(cell mask, RGB thumbnail uint8, config) -> bool mask at the thumbnail's resolution`
REFINERS: Dict[str, Callable[[np.ndarray, np.ndarray, MaskPostConfig], np.ndarray]] = {
    'guided': refine_guided,
    'saturation': refine_saturation,
}


def read_thumb(wsi: Any, origin: Tuple[int, int], span: Tuple[int, int], ds: float) -> np.ndarray:
    """uint8 [h, w, 3]: the level-0 rectangle (origin, span) at the level nearest `ds`, one read -- what `refine` takes."""
    reader: SlideReader = SlideReader(wsi)
    level: int = nearest_level(reader.level_downsamples, ds)
    level_ds: float = float(reader.level_downsamples[level])
    w: int = max(1, int(span[0] / level_ds))
    h: int = max(1, int(span[1] / level_ds))
    img: Optional[np.ndarray] = reader.read(int(origin[0]), int(origin[1]), ReadSpec(w, h), level_ds, level=level)
    if img is None:
        raise RuntimeError(f'the thumbnail read {origin} {span} at level {level} runs off the slide')
    return img


def postprocess_slide(stored: SlideMask, cfg: MaskPostConfig, thumb: Optional[np.ndarray] = None) -> SlideMask:
    """A SlideMask with `components` (its PC1 first) in, the mask `cfg` makes of it out: on the same grid, or on the thumbnail's when
    `cfg.refine` is set (then `thumb` is required). `report` says how many cells the plain steps changed against the stored mask."""
    if stored.components is None:
        raise ValueError('the stored mask holds no components: it has no PC1 to threshold')
    pc1: np.ndarray = np.asarray(stored.components)[..., 0].astype(np.float32)
    cells: np.ndarray = postprocess_cells(pc1, cfg)
    report: Dict[str, Any] = dict(stored.report or {}, post_changed_cells=int(np.count_nonzero(cells != np.asarray(stored.mask))),
                                  post_cells=int(cells.size))
    if not cfg.refine:
        return SlideMask(mask=cells, origin=stored.origin, span=stored.span, mask_ds=stored.mask_ds, report=report)
    if thumb is None:
        raise ValueError(f'refine={cfg.refine!r} needs the thumbnail (read_thumb)')
    refined: np.ndarray = REFINERS[cfg.refine](cells, thumb, cfg)
    return SlideMask(mask=refined, origin=stored.origin, span=stored.span, mask_ds=float(stored.span[0]) / refined.shape[1],
                     report=report)
