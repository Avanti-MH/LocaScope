'''The teacher: HEST's mask and an anchored part of uni2_pca's, as one three-valued label per HEST cell (ds 4).

    labels: Labels = teacher_labels(base, extra, ANCHORS['cells'](cfg), cfg.band_px)     # two SlideMasks in, one Labels out
    refs -> labels files: build_labels(refs, cfg, labels_dir)                              # one process pool, a file a slide

LABELS (on `base`'s grid, ds 4). TISSUE (1): HEST's tissue, and the cells of the extra components the anchor accepts. BACKGROUND (0):
both say background. IGNORE (255): the cells nobody can vouch for -- the band of `band_px` cells around an accepted component (uni2 is
a 14 px block grid with a 7-cell morphology, so its edge is soft), the cells within `band_px` of a REJECTED component (an isolated
pale piece or a false one: not taught either way), and the strip right and below where uni2 never looked while HEST says background.
Where HEST says tissue the label is always tissue, except under the user's hand-painted ink (below).

THE EXTRA MASK is not read as stored: `slide_labels` makes it again from the stored PC1 with `cfg.post` (core/tiles/MaskPostprocess, the one
place for threshold, close, open, fill, small blobs and edge refinement; its defaults are today's uni2_pca), so the user tunes it and the labels follow.

THE ANCHOR is a strategy (`ANCHORS`, built from the config): it splits the extra mask into the cells of the accepted components and of
the rejected ones. `cells`: an 8-connected component is accepted when at least `min_anchor_cells` of its cells are covered at least
`anchor_frac` by base -- the two constants uni2_pca's own fit already uses (`hest_tissue_tiles`, `morph_kernel ** 2`). `near`: only the
cells within `cfg.fix.anchor_px` level-0 px of HEST tissue are accepted, never the whole component (a pen stroke that touches tissue
enters only as far as it is near).

THE FIXES (`cfg.fix`, `TeacherFixConfig`; each off by default, the rules live in core/tiles/MaskPostprocess): B `ink` -- extra cells HEST does
not hold that look like pen ink are BACKGROUND, taught as not tissue; C `edge` -- extra blobs that touch the plane's border and are thin
are BACKGROUND (slide edges, scan boundary); D `blank` -- accepted extra cells that are near-blank on the thumbnail are IGNORED. B and D
read a thumbnail of the slide over the mask's span (`fix.thumb_ds`). The report counts the cells each fix touched.

THE USER'S INK (`cfg.ink_edits`, InkEdits.py), applied last: a directory of one edit file a slide, painted by hand on scalescope. The cells
inside a slide's painted shapes are BACKGROUND, taught, over HEST's tissue, uni2_pca's and the fixes A-D alike (the user said it is pen);
counted as `ink_edit_cells`. A slide without an edit file is unchanged.

BIG PLANES. A Ki67 plane at ds 4 is some 850 Mpx, so no step builds an int index array over it or holds more than a few bool planes:
the grids are mapped in row strips and the dilations run on strips with `band_px` rows of halo, which gives what one pass over the
whole plane gives. An extra mask over `_CC_DECIMATE_ABOVE_PX` cells is refused, not decimated.
'''
from __future__ import annotations

import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Protocol, Tuple

import cv2
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from locascope.core.cache.Cache import atomic_file, wsi_stem_of
from locascope.core.config.ConfigIdentity import short_id
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.tiles.MaskPostprocess import blank_cells, edge_line_cells, ink_cells, postprocess_slide, read_thumb
from locascope.core.tiles.TissueMask import _CC_DECIMATE_ABOVE_PX, SlideMask, pack_mask, unpack_mask
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker, TissueMaskConfig
from locascope.training.HestFt.Config import HestFtConfig, TeacherFixConfig
from locascope.training.HestFt.InkEdits import InkShape, ink_edit_cells, ink_edit_digest, read_ink_edit
from locascope.training.HestFt.Slides import SlideRef

LABEL_BG: int = 0
LABEL_TISSUE: int = 1
LABEL_IGNORE: int = 255

#: The behaviour of the label builder, in a labels file's id: a change made to compare (another rule for the ignore band) bumps it;
#: a bug fix does not.
TEACHER_VERSION: int = 1

_STRIP_ROWS: int = 2048          # base rows a strip holds (plus the halo)
_EXTRA_STRIP_ROWS: int = 512     # extra rows a strip of `base_on_extra_grid` holds
_PLANES: Tuple[str, ...] = ('tissue', 'ignore', 'hest', 'added')
_HEST_COVER: float = 0.5         # an extra cell is one HEST does not hold when base covers less than this share of it (fixes B and C)


@dataclass
class Labels:
    """The labels of one slide on its HEST grid: four bool planes, packed on disk.

    `tissue`: HEST or an accepted extra cell (minus the user's ink). `ignore`: the cells not taught (never a HEST-tissue cell; the user's
    ink cells are taught, so never ignored). `hest`: HEST's own mask. `added`: the accepted extra cells HEST does not hold."""
    tissue: np.ndarray
    ignore: np.ndarray
    hest: np.ndarray
    added: np.ndarray
    origin: Tuple[int, int]
    span: Tuple[int, int]
    mask_ds: float
    report: Dict[str, Any]

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.tissue.shape)

    def lab_of(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """uint8 {0, 1, 255} of the window [y0:y1, x0:x1]."""
        lab: np.ndarray = self.tissue[y0:y1, x0:x1].astype(np.uint8)
        lab[self.ignore[y0:y1, x0:x1]] = LABEL_IGNORE
        return lab

    @property
    def lab(self) -> np.ndarray:
        """The whole plane as uint8 {0, 1, 255}: for small planes (tests); a crop reads `lab_of`."""
        return self.lab_of(0, self.shape[0], 0, self.shape[1])

    def fit_to(self, shape: Tuple[int, int]) -> 'Labels':
        """The labels on a plane of `shape` (`fit_plane`): the cells beyond the plane cropped, the cells it has beyond the labels IGNORE."""
        if tuple(self.shape) == tuple(shape):
            return self
        return Labels(tissue=fit_plane(self.tissue, shape, False), ignore=fit_plane(self.ignore, shape, True), hest=fit_plane(self.hest, shape, False),
                      added=fit_plane(self.added, shape, False), origin=self.origin, span=self.span, mask_ds=self.mask_ds, report=self.report)

    def coarsen(self, f: int) -> 'Labels':
        """The labels on the grid of `f` x `f` blocks (ds `f` times coarser; the rows and columns that do not fill a block are dropped, as a
        plane of the coarser ds is `floor(span / ds)` cells). Among a block's cells that are not ignored: tissue when at least half of them
        are tissue, else background; the block is IGNORE when fewer than half of its cells are not ignored. `hest` and `added` are the
        majority of their cells. f = 1 is the labels as they are (the same object: a Ki67 plane at ds 4 is some 850 Mpx, no copy)."""
        if f == 1:
            return self
        valid: np.ndarray = block_sum(~self.ignore, f)
        tissue_n: np.ndarray = block_sum(self.tissue & ~self.ignore, f)
        ignore: np.ndarray = 2 * valid < f * f
        tissue: np.ndarray = ~ignore & (2 * tissue_n >= valid)
        hest: np.ndarray = block_majority(self.hest, f)
        added: np.ndarray = block_majority(self.added, f) & ~hest
        return Labels(tissue=tissue, ignore=ignore, hest=hest, added=added, origin=self.origin, span=self.span,
                      mask_ds=self.mask_ds * f, report=self.report)


def fit_plane(plane: np.ndarray, shape: Tuple[int, int], fill: bool) -> np.ndarray:
    """`plane` on a grid of `shape`: the extra row / column cropped, a missing one filled with `fill`. A plane of a non-integer level ds is
    `int(span / level_ds)` cells, so pooled labels can be one cell off over the slide; more than one cell off on a side is an error."""
    if any(abs(a - b) > 1 for a, b in zip(plane.shape, shape)):
        raise ValueError(f'a plane of {tuple(plane.shape)} cells does not fit {tuple(shape)}: more than one cell off on a side')
    if tuple(plane.shape) == tuple(shape):
        return plane
    out: np.ndarray = np.full(shape, fill, bool)
    r, c = min(plane.shape[0], shape[0]), min(plane.shape[1], shape[1])
    out[:r, :c] = plane[:r, :c]
    return out


def block_sum(plane: np.ndarray, f: int) -> np.ndarray:
    """uint16 [rows // f, cols // f]: the number of True cells in each f x f block of the bool `plane`, in row strips (a big plane is never widened whole)."""
    rows, cols = plane.shape[0] // f, plane.shape[1] // f
    out: np.ndarray = np.empty((rows, cols), np.uint16)
    step: int = max(1, _STRIP_ROWS // f)
    for r0 in range(0, rows, step):
        r1: int = min(rows, r0 + step)
        part: np.ndarray = plane[r0 * f:r1 * f, :cols * f].reshape(r1 - r0, f, cols, f)
        out[r0:r1] = part.sum(axis=(1, 3), dtype=np.uint16)
    return out


def block_majority(plane: np.ndarray, f: int) -> np.ndarray:
    """bool [rows // f, cols // f]: a block is True when at least half of its f x f cells are. f = 1 is the plane."""
    return 2 * block_sum(plane, f) >= f * f


class AnchorStrategy(Protocol):
    def split(self, base: SlideMask, extra: SlideMask) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """`(keep, reject, report)`: bool planes on the EXTRA grid, the cells of the accepted components and of the rejected ones."""


# ── the two grids ────────────────────────────────────────────────────────────

def _strips(rows: int, band: int) -> Iterator[Tuple[int, int, int, int]]:
    """`(r0, r1, a, b)`: the rows [r0, r1) a strip keeps and [a, b) it works on, `band` rows of halo above and below (clipped)."""
    for r0 in range(0, rows, _STRIP_ROWS):
        r1: int = min(rows, r0 + _STRIP_ROWS)
        yield r0, r1, max(0, r0 - band), min(rows, r1 + band)


def _kernel(band: int) -> np.ndarray:
    return np.ones((2 * band + 1, 2 * band + 1), np.uint8)


def edge_band(mask: np.ndarray, band: int) -> np.ndarray:
    """bool plane: the cells within `band` of the edge of `mask` (dilation minus erosion), strip by strip."""
    out: np.ndarray = np.zeros(mask.shape, bool)
    k: np.ndarray = _kernel(band)
    for r0, r1, a, b in _strips(mask.shape[0], band):
        s: np.ndarray = np.ascontiguousarray(mask[a:b]).view(np.uint8)
        edge: np.ndarray = (cv2.dilate(s, k) != 0) & (cv2.erode(s, k) == 0)
        out[r0:r1] = edge[r0 - a:r0 - a + (r1 - r0)]
    return out


def base_on_extra_grid(base: SlideMask, extra: SlideMask) -> np.ndarray:
    """float32 [rows_e, cols_e]: the share of each extra cell that base covers. `extra` covers only the top-left part of `base` (it drops
    the partial tile at the right and bottom), so only that part is averaged. Row strips, each resized on its own: a strip edge may be
    off by under half a base row, which moves a share by a few percent at most on the strip's first and last extra row."""
    rows_b, cols_b = base.shape
    rows_e, cols_e = extra.shape
    ds_bx: float = base.span[0] / cols_b
    ds_by: float = base.span[1] / rows_b
    cb: int = min(cols_b, int(round(extra.span[0] / ds_bx)))
    rb: int = min(rows_b, int(round(extra.span[1] / ds_by)))
    src: np.ndarray = np.asarray(base.mask)
    ratio: float = rb / rows_e
    out: np.ndarray = np.empty((rows_e, cols_e), np.float32)
    for e0 in range(0, rows_e, _EXTRA_STRIP_ROWS):
        e1: int = min(rows_e, e0 + _EXTRA_STRIP_ROWS)
        b0: int = int(round(e0 * ratio))
        b1: int = rb if e1 == rows_e else int(round(e1 * ratio))
        if b1 <= b0:
            raise ValueError(f'extra rows {e0}:{e1} map to no base row ({b0}:{b1})')
        part: np.ndarray = np.ascontiguousarray(src[b0:b1, :cb]).astype(np.float32)
        out[e0:e1] = cv2.resize(part, (cols_e, e1 - e0), interpolation=cv2.INTER_AREA)
    return out


def _extra_axes(base: SlideMask, extra: SlideMask) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """`(n_rows, n_cols, row_e, col_e)`: each base row / column's extra index, and how many leading base rows / columns have one (a base
    cell whose centre lies beyond the extra span has none). The indices grow with the centre, so the cells that have one are a prefix."""
    ds_ex: float = extra.span[0] / extra.shape[1]
    ds_ey: float = extra.span[1] / extra.shape[0]
    ds_bx: float = base.span[0] / base.shape[1]
    ds_by: float = base.span[1] / base.shape[0]
    col_e: np.ndarray = np.floor((np.arange(base.shape[1]) + 0.5) * ds_bx / ds_ex).astype(np.int64)
    row_e: np.ndarray = np.floor((np.arange(base.shape[0]) + 0.5) * ds_by / ds_ey).astype(np.int64)
    return int(np.count_nonzero(row_e < extra.shape[0])), int(np.count_nonzero(col_e < extra.shape[1])), row_e, col_e


def extra_on_base_grid(keep_e: np.ndarray, base: SlideMask, extra: SlideMask) -> np.ndarray:
    """bool [rows_b, cols_b]: each base cell takes the value of the extra cell its centre falls in (nearest cell); False beyond the extra span."""
    nr, nc, row_e, col_e = _extra_axes(base, extra)
    out: np.ndarray = np.zeros(base.shape, bool)
    for r0 in range(0, nr, _STRIP_ROWS):
        r1: int = min(nr, r0 + _STRIP_ROWS)
        out[r0:r1, :nc] = keep_e[row_e[r0:r1]][:, col_e[:nc]]
    return out


# ── the anchor strategies ────────────────────────────────────────────────────

def _extra_plane(extra: SlideMask) -> np.ndarray:
    """The extra mask as a bool plane, refused above what one connected-components call takes."""
    mask_e: np.ndarray = np.asarray(extra.mask)
    if mask_e.size > _CC_DECIMATE_ABOVE_PX:
        raise ValueError(f'an extra mask of {mask_e.size} cells is above the {_CC_DECIMATE_ABOVE_PX} one connected-components call takes')
    return mask_e


class CellAnchor:
    """`cells`: accept an extra component when at least `min_anchor_cells` of its cells are covered by base at `anchor_frac` or more."""

    def __init__(self, cfg: HestFtConfig) -> None:
        self.frac: float = cfg.anchor_frac
        self.min_cells: int = cfg.min_anchor_cells

    def split(self, base: SlideMask, extra: SlideMask) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        mask_e: np.ndarray = _extra_plane(extra)
        cover: np.ndarray = base_on_extra_grid(base, extra) >= self.frac
        n: int
        comp: np.ndarray
        n, comp = cv2.connectedComponents(mask_e.astype(np.uint8), connectivity=8)
        hits: np.ndarray = np.bincount(comp[cover], minlength=n)             # cells with base a component holds (label 0 is background)
        ok: np.ndarray = hits >= self.min_cells
        ok[0] = False
        keep: np.ndarray = ok[comp]
        reject: np.ndarray = mask_e & ~keep
        return keep, reject, dict(anchor='cells', extra_components=int(n - 1), kept_components=int(ok.sum()),
                                  kept_cells=int(keep.sum()), rejected_cells=int(reject.sum()))


class NearAnchor:
    """`near`: accept the extra cells within `fix.anchor_px` level-0 px of HEST tissue (a square of that radius in extra cells), not the
    whole component. `near_dropped_cells` counts the cells of components HEST touches that this rule leaves out."""

    def __init__(self, cfg: HestFtConfig) -> None:
        self.px: int = cfg.fix.anchor_px

    def split(self, base: SlideMask, extra: SlideMask) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        mask_e: np.ndarray = _extra_plane(extra)
        cover: np.ndarray = base_on_extra_grid(base, extra) > 0.0
        cell_px: float = extra.span[0] / extra.shape[1]
        radius: int = int(math.ceil(self.px / cell_px))
        near: np.ndarray = cv2.dilate(cover.astype(np.uint8), _kernel(radius)) != 0
        keep: np.ndarray = mask_e & near
        reject: np.ndarray = mask_e & ~keep
        n: int
        comp: np.ndarray
        n, comp = cv2.connectedComponents(mask_e.astype(np.uint8), connectivity=8)
        touched: np.ndarray = np.bincount(comp[cover], minlength=n) > 0           # components HEST touches at all
        touched[0] = False
        kept_ids: np.ndarray = np.unique(comp[keep])
        dropped: int = int(np.count_nonzero(touched[comp] & ~keep))
        return keep, reject, dict(anchor='near', extra_components=int(n - 1), kept_components=int(np.count_nonzero(kept_ids)),
                                  kept_cells=int(keep.sum()), rejected_cells=int(reject.sum()), near_dropped_cells=dropped)


#: name -> a factory of the strategy, from the config (the name is `HestFtConfig.anchor`)
ANCHORS: Dict[str, Callable[[HestFtConfig], AnchorStrategy]] = {'cells': CellAnchor, 'near': NearAnchor}


# ── the labels ───────────────────────────────────────────────────────────────

def teacher_labels(base: SlideMask, extra: SlideMask, anchor: AnchorStrategy, band_px: int,
                   fix: TeacherFixConfig = TeacherFixConfig(), thumb: np.ndarray | None = None,
                   ink_edit: np.ndarray | None = None) -> Labels:
    """Two raw masks (same origin) in, the three-valued labels on base's grid out; see the module's header. `thumb` (RGB uint8 over the
    masks' span) is required when `fix.ink` or `fix.blank` is on. `ink_edit` (bool, base's shape: `InkEdits.ink_edit_cells`) are the cells
    the user painted as ink: BACKGROUND, taught, whatever HEST, uni2_pca and the fixes say; None = no edit."""
    if tuple(base.origin) != tuple(extra.origin):
        raise ValueError(f'base starts at {base.origin}, extra at {extra.origin}')
    if (fix.ink or fix.blank) and thumb is None:
        raise ValueError('fix.ink / fix.blank read the slide thumbnail: `thumb` is required')
    keep_e: np.ndarray
    reject_e: np.ndarray
    report: Dict[str, Any]
    keep_e, reject_e, report = anchor.split(base, extra)
    mask_e: np.ndarray = np.asarray(extra.mask)
    bg_e: np.ndarray = np.zeros(mask_e.shape, bool)                       # B and C: extra cells taught as background
    blank_e: np.ndarray = np.zeros(mask_e.shape, bool)                    # D: accepted extra cells not taught
    ink_n: int = 0
    edge_n: int = 0
    if fix.ink or fix.edge:
        free_e: np.ndarray = base_on_extra_grid(base, extra) < _HEST_COVER
        if fix.ink:
            ink_e: np.ndarray = ink_cells(thumb, mask_e.shape, fix.ink_frac, fix.ink_hue_lo, fix.ink_hue_hi, fix.ink_s_min, fix.ink_v_max,
                                          fix.ink_black_v) & mask_e & free_e
            bg_e |= ink_e
            ink_n = int(np.count_nonzero(ink_e))
        if fix.edge:
            cell_px: Tuple[float, float] = (extra.span[0] / extra.shape[1], extra.span[1] / extra.shape[0])
            edge_e: np.ndarray = edge_line_cells(mask_e, cell_px, fix.edge_aspect, fix.edge_width_px) & free_e
            edge_n = int(np.count_nonzero(edge_e & ~bg_e))
            bg_e |= edge_e
    keep_e = keep_e & ~bg_e
    reject_e = reject_e & ~bg_e
    if fix.blank:
        blank_e = blank_cells(thumb, mask_e.shape, fix.blank_std) & keep_e
        keep_e = keep_e & ~blank_e
    keep_b: np.ndarray = extra_on_base_grid(keep_e, base, extra)
    reject_b: np.ndarray = extra_on_base_grid(reject_e, base, extra)
    bg_b: np.ndarray = extra_on_base_grid(bg_e, base, extra)
    blank_b: np.ndarray = extra_on_base_grid(blank_e, base, extra)
    hest: np.ndarray = np.asarray(base.mask)
    rows, cols = hest.shape
    nr, nc, _, _ = _extra_axes(base, extra)
    if ink_edit is not None and ink_edit.shape != hest.shape:
        raise ValueError(f'ink_edit is {ink_edit.shape}, base is {hest.shape}')
    painted: np.ndarray = np.zeros((rows, cols), bool) if ink_edit is None else ink_edit
    k: np.ndarray = _kernel(band_px)
    tissue: np.ndarray = np.zeros((rows, cols), bool)
    ignore: np.ndarray = np.zeros((rows, cols), bool)
    for r0, r1, a, b in _strips(rows, band_px):
        ks: np.ndarray = keep_b[a:b].view(np.uint8)
        rs: np.ndarray = reject_b[a:b].view(np.uint8)
        sl: slice = slice(r0 - a, r0 - a + (r1 - r0))
        edge_add: np.ndarray = ((cv2.dilate(ks, k) != 0) & (cv2.erode(ks, k) == 0))[sl]      # the band around an accepted component
        reject_zone: np.ndarray = (cv2.dilate(rs, k) != 0)[sl]                              # a rejected component and its surroundings
        h: np.ndarray = hest[r0:r1]
        t: np.ndarray = h | keep_b[r0:r1]
        inside: np.ndarray = np.zeros((r1 - r0, cols), bool)                                # where uni2 looked
        inside[:max(0, min(nr, r1) - r0), :nc] = True
        p: np.ndarray = painted[r0:r1]                                                      # the user's ink: background, taught, applied last
        tissue[r0:r1] = t & ~p
        ignore[r0:r1] = (((edge_add & ~h) | (reject_zone & ~t) | (~inside & ~h) | (blank_b[r0:r1] & ~h)) & ~(bg_b[r0:r1] & ~h)) & ~p
    added: np.ndarray = keep_b & ~hest & ~painted
    size: int = max(1, rows * cols)
    report = dict(report, base_fraction=float(np.count_nonzero(hest) / size), extra_fraction=float(extra.fraction),
                  tissue_fraction=float(np.count_nonzero(tissue) / size), ignore_fraction=float(np.count_nonzero(ignore) / size),
                  added_cells=int(np.count_nonzero(added)), hest_cells=int(np.count_nonzero(hest)), rows=int(rows), cols=int(cols),
                  near_dropped_cells=int(report.get('near_dropped_cells', 0)), ink_cells=ink_n, edge_cells=edge_n,
                  blank_cells=int(np.count_nonzero(blank_e)), ink_edit_cells=int(np.count_nonzero(painted)))
    return Labels(tissue=tissue, ignore=ignore, hest=hest, added=added, origin=tuple(base.origin), span=tuple(base.span),
                  mask_ds=float(base.mask_ds), report=report)


def labels_of_masks(base: SlideMask, stored: SlideMask, wsi: Any, cfg: HestFtConfig) -> Labels:
    """The labels of one slide from its two stored masks (`stored` with its components): the extra mask is made again from the stored
    PC1 with `cfg.post`, the thumbnails are read from `wsi` when `cfg.post.refine` or a fix needs them. The one path both `slide_labels`
    and the demo's teacher layer take. `cfg.ink_edits` set: the slide's edit file (by the stem of `wsi`) is read and rasterised on base's grid."""
    post_thumb: np.ndarray | None = read_thumb(wsi, stored.origin, stored.span, cfg.post.refine_ds) if cfg.post.refine else None
    extra: SlideMask = postprocess_slide(stored, cfg.post, post_thumb)      # the extra mask as the user tuned it, from the stored PC1
    fix_thumb: np.ndarray | None = None
    if cfg.fix.ink or cfg.fix.blank:
        same: bool = post_thumb is not None and cfg.fix.thumb_ds == cfg.post.refine_ds
        fix_thumb = post_thumb if same else read_thumb(wsi, stored.origin, stored.span, cfg.fix.thumb_ds)
    shapes: List[InkShape] | None = read_ink_edit(cfg.ink_edits, wsi_stem_of(wsi)) if cfg.ink_edits else None
    ink_edit: np.ndarray | None = None if shapes is None else ink_edit_cells(shapes, base)
    return teacher_labels(base, extra, ANCHORS[cfg.anchor](cfg), cfg.band_px, cfg.fix, fix_thumb, ink_edit)


# ── a labels file ────────────────────────────────────────────────────────────

def labels_id(cfg: HestFtConfig, base_seg_id: str, extra_seg_id: str, ink_digest: str = 'none') -> str:
    """What a labels file was made from: the two masks (their seg ids), the anchor and its numbers, the band, the fixes (only the fields
    that differ from no fix), the builder's version. A file of another id is made again. `ink_digest` (InkEdits.ink_edit_digest of this
    slide) is in the id only when `cfg.ink_edits` is set, so an edit made in the demo is new labels and a recipe without edits keeps its id."""
    parts: List[str] = [f'base={base_seg_id}', f'extra={extra_seg_id}', f'anchor={cfg.anchor}', f'post={cfg.post.identity_id()}',
                        f'anchor_frac={cfg.anchor_frac}', f'min_anchor_cells={cfg.min_anchor_cells}', f'band_px={cfg.band_px}',
                        f'teacher_version={TEACHER_VERSION}']
    if cfg.ink_edits:
        parts.append(f'ink_edit={ink_digest}')
    return short_id(parts + [f'fix.{p}' for p in cfg.fix.identity_parts()])


def labels_path(labels_dir: str, ref: SlideRef) -> Path:
    return Path(labels_dir) / f'{ref.stem}.safetensors'


def save_labels(labels: Labels, path: Path, lid: str) -> None:
    """One safetensors file: the four planes packed (`pack_mask`), the geometry and the report in the metadata."""
    tensors: Dict[str, np.ndarray] = {}
    for name in _PLANES:
        blob: np.ndarray | None = pack_mask(np.ascontiguousarray(getattr(labels, name)).view(np.uint8))
        if blob is None:
            raise ValueError(f'plane {name} holds a value other than 0 and 1')
        tensors[name] = blob
    rows, cols = labels.shape
    metadata: Dict[str, str] = dict(labels_id=lid, rows=str(rows), cols=str(cols), origin_x=str(labels.origin[0]),
                                    origin_y=str(labels.origin[1]), span_w=str(labels.span[0]), span_h=str(labels.span[1]),
                                    mask_ds=str(labels.mask_ds), report_json=json.dumps(labels.report, sort_keys=True))
    with atomic_file(path) as tmp:
        save_file(tensors, str(tmp), metadata=metadata)


def stored_labels_id(path: Path) -> str:
    """The id a labels file was made with, '' when there is no file."""
    if not path.exists():
        return ''
    with safe_open(str(path), framework='numpy') as handle:
        return (handle.metadata() or {}).get('labels_id', '')


def load_labels(path: Path) -> Labels:
    with safe_open(str(path), framework='numpy') as handle:
        md: Dict[str, str] = handle.metadata() or {}
        rows: int = int(md['rows'])
        cols: int = int(md['cols'])
        planes: Dict[str, np.ndarray] = {n: unpack_mask(handle.get_tensor(n), rows, cols).view(bool) for n in _PLANES}
    return Labels(**planes, origin=(int(md['origin_x']), int(md['origin_y'])), span=(int(md['span_w']), int(md['span_h'])),
                  mask_ds=float(md['mask_ds']), report=json.loads(md.get('report_json') or '{}'))


def cached_mask(recipe: TissueMaskConfig, cache_job: str, wsi: Any, with_components: bool = False) -> SlideMask:
    """The raw mask of `recipe` for `wsi` from the cache, which must hold it: a miss is an error here, never a segmentation
    (the teacher reads masks that exist; making one is BuildMaskStore's job)."""
    maker: MaskMaker = MaskMaker(recipe, cache_job)
    state: str
    why: List[str]
    state, why = maker.entry(wsi_stem_of(wsi)).status(recipe.seg_id(), maker.record())
    if state != 'hit':
        raise FileNotFoundError(f'{wsi_stem_of(wsi)}: no usable {recipe.seg_id()} mask in result/cache/{cache_job} ({state}) {"; ".join(why)}')
    return maker.slide_mask(wsi, with_components=with_components)[0]


def slide_labels(ref: SlideRef, cfg: HestFtConfig, labels_dir: str) -> Dict[str, Any]:
    """The labels file of one slide, made when it is missing or of another id; the report either way (a plain dict: it travels back
    from a worker process)."""
    base_cfg: TissueMaskConfig = MASK_RECIPES[cfg.base_recipe]
    extra_cfg: TissueMaskConfig = MASK_RECIPES[cfg.extra_recipe]
    digest: str = ink_edit_digest(cfg.ink_edits, ref.stem) if cfg.ink_edits else 'none'
    lid: str = labels_id(cfg, base_cfg.seg_id(), extra_cfg.seg_id(), digest)
    path: Path = labels_path(labels_dir, ref)
    if stored_labels_id(path) != lid:
        with SafeSlide(ref.path) as wsi:
            base: SlideMask = cached_mask(base_cfg, cfg.teacher_cache, wsi)
            stored: SlideMask = cached_mask(extra_cfg, cfg.teacher_cache, wsi, with_components=True)
            labels: Labels = labels_of_masks(base, stored, wsi, cfg)
        save_labels(labels, path, lid)
        print(f'  [labels] {ref.stem}: made', flush=True)
    return dict(load_labels(path).report, slide=ref.stem, stain=ref.stain, name=ref.name)


def build_labels(refs: List[SlideRef], cfg: HestFtConfig, labels_dir: str) -> List[Dict[str, Any]]:
    """`slide_labels` of every slide, `cfg.workers` processes at a time (spawned: the parent holds torch and openslide)."""
    Path(labels_dir).mkdir(parents=True, exist_ok=True)
    workers: int = max(1, min(cfg.workers, len(refs)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(slide_labels, ref, cfg, labels_dir) for ref in refs]
        return [f.result() for f in futures]
