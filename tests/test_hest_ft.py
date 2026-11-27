#!/usr/bin/env python3
"""Tests for locascope/training/HestFt and core/tiles/MaskPostprocess. Synthetic data on the CPU: no slide, no weights, no GPU.

    python tests/test_hest_ft.py
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))

from locascope.core.backbones.TissueSeg import PlaneSegConfig, PlaneSegmenter, plane_geometry     # noqa: E402
from locascope.core.backbones.Uni2PcaSeg import Uni2PcaSegmenter                                   # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                                          # noqa: E402
from locascope.core.config.ConfigIdentity import short_id                                          # noqa: E402
from locascope.core.tiles.MaskPostprocess import (REFINERS, MaskPostConfig, blank_cells, edge_line_cells, fill_holes,   # noqa: E402
                                                  ink_cells, otsu_threshold, postprocess_cells, postprocess_slide,
                                                  remove_small_blobs)
from locascope.core.tiles.TissueMask import SlideMask                                              # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES                                     # noqa: E402
from locascope.training.HestFt.Augment import AUGMENTS                                             # noqa: E402
from locascope.training.HestFt.Config import RECIPES, HestFtConfig, TeacherFixConfig               # noqa: E402
from locascope.training.HestFt.Crops import crops_of_slide, label_factor, read_crop            # noqa: E402
from locascope.training.HestFt.Metrics import compare_masks, crop_stats, ratios                    # noqa: E402
from locascope.training.HestFt.Model import (freeze_for_training, save_checkpoint, set_training_mode,   # noqa: E402
                                             verify_checkpoint)
from locascope.training.HestFt.InkEdits import (ink_edit_cells, ink_edit_digest, ink_edit_path, parse_ink_features,   # noqa: E402
                                                read_ink_edit)
from locascope.training.HestFt.Teacher import (ANCHORS, Labels, block_majority, block_sum, extra_on_base_grid, labels_id,   # noqa: E402
                                               load_labels,
                                               save_labels, stored_labels_id, teacher_labels)
from test_tissue_mask import _textured_slide                                                       # noqa: E402

CFG: HestFtConfig = RECIPES['smoke']
_RESULTS: List[Tuple[str, Optional[Exception]]] = []


def check(name: str, fn: Callable[[], Any]) -> None:
    try:
        out = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                                  # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


def grid(rows: int, cols: int, ds: float, span: Optional[Tuple[int, int]] = None, cells: Tuple[Tuple[int, int, int, int], ...] = (),
         origin: Tuple[int, int] = (0, 0)) -> SlideMask:
    """A SlideMask of `rows` x `cols` cells of `ds` px with the boxes (r0, r1, c0, c1) set."""
    m: np.ndarray = np.zeros((rows, cols), bool)
    for r0, r1, c0, c1 in cells:
        m[r0:r1, c0:c1] = True
    return SlideMask(mask=m, origin=origin, span=span or (int(cols * ds), int(rows * ds)), mask_ds=ds)


def two_grids(base_boxes: tuple, extra_boxes: tuple) -> Tuple[SlideMask, SlideMask]:
    """base 96 x 96 cells at ds 4 and extra 24 x 24 at ds 16 over the same 384 px square: an extra cell is 4 x 4 base cells."""
    return grid(96, 96, 4.0, cells=base_boxes), grid(24, 24, 16.0, cells=extra_boxes)


# ── the teacher's labels ─────────────────────────────────────────────────────

def t_labels_contain_hest() -> str:
    rng = np.random.default_rng(0)
    base = SlideMask(mask=rng.random((96, 96)) < 0.2, origin=(0, 0), span=(384, 384), mask_ds=4.0)
    extra = SlideMask(mask=rng.random((24, 24)) < 0.5, origin=(0, 0), span=(384, 384), mask_ds=16.0)
    lab = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px).lab
    assert (lab[np.asarray(base.mask)] == 1).all(), 'a HEST cell is not tissue in the labels'
    return 'L == 1 on every HEST cell'


def t_labels_cells_anchor() -> str:
    # A: extra rows 1..8, cols 1..8 (64 cells); HEST covers its rows 1..8 x cols 1..6 = 48 cells -> rejected
    # B: extra rows 12..19, cols 1..8; HEST covers rows 12..18 x cols 1..7 = 49 cells -> accepted
    base, extra = two_grids(((4, 36, 4, 28), (48, 76, 4, 32)), ((1, 9, 1, 9), (12, 20, 1, 9)))
    keep, reject, report = ANCHORS['cells'](CFG).split(base, extra)
    assert keep[12:20, 1:9].all() and keep.sum() == 64, keep.sum()
    assert reject[1:9, 1:9].all() and reject.sum() == 64, reject.sum()
    lab = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px).lab
    assert lab[10, 32] == 255, 'a rejected component beside HEST must be ignored, not background'
    assert lab[10, 10] == 1
    assert report['kept_components'] == 1 and report['extra_components'] == 2
    return 'A (48 cells) rejected -> 255, B (49 cells) accepted'


def _band_labels() -> np.ndarray:
    base = grid(160, 160, 4.0, cells=((20, 48, 20, 48),))
    extra = grid(40, 40, 16.0, cells=((5, 15, 5, 15),))
    return teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px).lab


def t_labels_band() -> str:
    lab = _band_labels()
    assert lab[44, 25] == 1 and lab[54, 40] == 1, 'inside an accepted component, away from its edge, the label is tissue'
    assert lab[59, 40] == 255 and lab[62, 40] == 255, 'the edge of an accepted component, and 4 cells beyond it, are ignored'
    assert lab[64, 40] == 0 and lab[100, 100] == 0, 'far away is background'
    return 'inside 1, edge +- 4 is 255, far 0'


def t_labels_grids() -> str:
    # base 30 x 40 cells at ds 4 (160 x 120 px); extra 8 x 11 cells at ds 14 (154 x 112 px): one tile short at the right and bottom
    base = grid(30, 40, 4.0, cells=((28, 30, 38, 40),))
    extra = grid(8, 11, 14.0, span=(154, 112))
    keep_e = np.zeros((8, 11), bool)
    keep_e[2, 3] = True
    got = extra_on_base_grid(keep_e, base, extra)
    want = np.zeros((30, 40), bool)
    want[7:10, 10:14] = True                                  # centres (r + .5) * 4 / 14 in [2, 3) and (c + .5) * 4 / 14 in [3, 4)
    assert np.array_equal(got, want), np.argwhere(got ^ want)[:5]
    lab = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px).lab
    off = np.zeros((30, 40), bool)
    off[28:, :] = True
    off[:, 38:] = True                                        # beyond the extra span: rows >= 28, columns >= 38
    hest = np.asarray(base.mask)
    assert (lab[off & ~hest] == 255).all() and (lab[hest] == 1).all() and (lab[~off & ~hest] == 0).all()
    return 'nearest cell by hand; the strip beyond the extra span is 255 where HEST says background'


def t_labels_origin_mismatch_raises() -> None:
    base = grid(96, 96, 4.0)
    extra = grid(24, 24, 16.0, origin=(16, 0))
    try:
        teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px)
    except ValueError:
        return
    raise AssertionError('two masks with different origins were accepted')


def t_labels_file_and_id() -> str:
    base = grid(160, 160, 4.0, cells=((20, 48, 20, 48),))
    extra = grid(40, 40, 16.0, cells=((5, 15, 5, 15),))
    labels = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / 's.safetensors'
        save_labels(labels, path, 'abc')
        back = load_labels(path)
        assert stored_labels_id(path) == 'abc' and stored_labels_id(Path(root) / 'none') == ''
        for name in ('tissue', 'ignore', 'hest', 'added'):
            assert np.array_equal(getattr(back, name), getattr(labels, name)), name
        assert back.origin == labels.origin and back.span == labels.span and back.report == labels.report
    base_id = labels_id(CFG, 'b', 'e')
    other = dataclasses.replace(CFG, post=dataclasses.replace(CFG.post, close=5))
    assert labels_id(other, 'b', 'e') != base_id, 'a post-processing parameter must change the labels id'
    assert labels_id(dataclasses.replace(CFG, min_anchor_cells=40), 'b', 'e') != base_id
    assert labels_id(dataclasses.replace(CFG, workers=3), 'b', 'e') == base_id, 'workers is not identity'
    return 'planes round-trip; the id moves with post, anchor, not with workers'


# ── the teacher's fixes A-D ──────────────────────────────────────────────────

_TOUCH: HestFtConfig = dataclasses.replace(CFG, anchor_frac=1e-6, min_anchor_cells=1)       # a component HEST touches at all is accepted

#: the run ids the trained and the smoke recipes must keep (the user, 2026-11-23): v2 is the trained checkpoint
#: model_weights/hest_tissue_seg/hestft-v2-dcf7c6d2.pt (MASK_RECIPES['hest_ft']); a change that moves one is a bug here
_RUN_IDS: dict = {'v1': 'd2beecd6f2ebbc7c', 'v2': 'dcf7c6d2dc724020', 'smoke': '2785c633675004b6'}


def _white_thumb() -> np.ndarray:
    """RGB uint8 96 x 96 over the 384 px square of `two_grids`: 4 px a base cell, 4 x 4 px an extra cell."""
    return np.full((96, 96, 3), 255, np.uint8)


def t_fix_defaults_reproduce() -> str:
    rng = np.random.default_rng(1)
    base = SlideMask(mask=rng.random((96, 96)) < 0.2, origin=(0, 0), span=(384, 384), mask_ds=4.0)
    extra = SlideMask(mask=rng.random((24, 24)) < 0.5, origin=(0, 0), span=(384, 384), mask_ds=16.0)
    plain = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px)
    fixed = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px, TeacherFixConfig(), None)
    assert np.array_equal(plain.lab, fixed.lab)
    for name in ('near_dropped_cells', 'ink_cells', 'edge_cells', 'blank_cells'):
        assert plain.report[name] == 0, name
    assert CFG.fix.identity_parts() == [] and RECIPES['v1'].fix.identity_parts() == []
    old: str = short_id([f'base=b', f'extra=e', f'anchor={CFG.anchor}', f'post={CFG.post.identity_id()}', f'anchor_frac={CFG.anchor_frac}',
                         f'min_anchor_cells={CFG.min_anchor_cells}', f'band_px={CFG.band_px}', 'teacher_version=1'])
    assert labels_id(CFG, 'b', 'e') == old, 'the labels id of a recipe without fixes moved'
    ids: List[str] = [labels_id(dataclasses.replace(CFG, fix=TeacherFixConfig(**{k: v})), 'b', 'e') for k, v in
                      (('ink', True), ('edge', True), ('blank', True), ('anchor_px', 64))]
    assert len(set(ids)) == 4 and old not in ids, 'every fix must move the labels id'
    return 'labels, report counts 0, labels id as before; each fix moves the id'


def t_run_ids_pinned() -> str:
    got: dict = {name: RECIPES[name].identity_id() for name in _RUN_IDS}
    assert got == _RUN_IDS, f'a recipe run id moved: {got} (pinned {_RUN_IDS})'
    assert MASK_RECIPES['hest_ft'].seg.model.weights.endswith('hestft-v2-dcf7c6d2.pt')
    v2: HestFtConfig = RECIPES['v2']
    assert v2.scales == (4.0, 8.0, 16.0) and v2.ink_edits.endswith('/MaskEdits/ink') and (v2.iters, v2.eval_every, v2.warmup) == (9000, 900, 200)
    no_ink: HestFtConfig = dataclasses.replace(v2, ink_edits='')
    assert no_ink.identity_id() != _RUN_IDS['v2'], 'ink_edits set must move the run id'
    assert dataclasses.replace(v2, scales=(4.0, 8.0)).identity_id() != _RUN_IDS['v2'], 'scales must move the run id'
    assert RECIPES['smoke-ms'] == dataclasses.replace(RECIPES['smoke'], scales=(4.0, 8.0, 16.0)), 'smoke-ms = smoke at three scales'
    assert len({RECIPES[n].identity_id() for n in RECIPES}) == len(RECIPES), 'every recipe has its own run id'
    assert labels_id(v2, 'b', 'e', 'x') != labels_id(v2, 'b', 'e', 'y'), 'v2 has ink_edits: the labels id holds each slide\'s edit'
    assert labels_id(v2, 'b', 'e', 'x') != labels_id(no_ink, 'b', 'e'), 'v2 labels with edits differ from the labels without'
    for bad in ((), (4.0, 4.0), (0.0, 4.0)):
        try:
            dataclasses.replace(RECIPES['smoke'], scales=bad)
            raise AssertionError(f'scales {bad} was accepted')
        except ValueError:
            pass
    return 'v1 ' + _RUN_IDS['v1'] + ', v2 ' + _RUN_IDS['v2'] + ', smoke ' + _RUN_IDS['smoke']


def t_fix_a_near_anchor() -> str:
    # extra stroke rows 1..8 x cols 1..20; HEST covers extra cols 1..4 (base cols 4..19): `near` 32 px = 2 extra cells reaches col 6
    base, extra = two_grids(((4, 36, 4, 20),), ((1, 9, 1, 21),))
    cfg = dataclasses.replace(CFG, anchor='near', fix=TeacherFixConfig(anchor_px=32))
    keep, reject, report = ANCHORS['near'](cfg).split(base, extra)
    assert keep[1:9, 1:7].all() and keep.sum() == 8 * 6, keep.sum()
    assert reject[1:9, 7:21].all() and reject.sum() == 8 * 14
    assert report['near_dropped_cells'] == 8 * 14, report
    whole, _, _ = ANCHORS['cells'](_TOUCH).split(base, extra)
    assert whole.sum() == 8 * 20, 'the touch rule takes the whole stroke'
    lab = teacher_labels(base, extra, ANCHORS['near'](cfg), cfg.band_px).lab
    assert lab[20, 60] == 255 and lab[20, 12] == 1, (lab[20, 60], lab[20, 12])      # beyond near: rejected, ignored not taught
    return 'near keeps 6 of 20 columns of the stroke, the rest is rejected'


def t_fix_b_ink() -> str:
    base, extra = two_grids(((4, 36, 4, 20),), ((1, 9, 1, 9),))
    thumb = _white_thumb()
    thumb[4:36, 20:36] = (20, 20, 90)                                           # dark blue ink over extra cols 5..8
    assert ink_cells(thumb, (24, 24), 0.25, 35, 130, 80, 140, 50)[1:9, 5:9].all()
    assert not ink_cells(_white_thumb(), (24, 24), 0.25, 35, 130, 80, 140, 50).any()
    off = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, TeacherFixConfig(), None).lab
    fix = TeacherFixConfig(ink=True)
    on = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, fix, thumb)
    assert off[20, 28] == 1 and on.lab[20, 28] == 0, 'the ink cell must turn from tissue to BACKGROUND (0), not ignore'
    assert on.report['ink_cells'] == 8 * 4, on.report['ink_cells']
    assert (on.lab[np.asarray(base.mask)] == 1).all()
    try:
        teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, fix, None)
        raise AssertionError('ink without a thumbnail was accepted')
    except ValueError:
        pass
    return 'ink cells 1 -> 0, counted, HEST cells stay tissue'


def t_fix_c_edge() -> str:
    m = np.zeros((24, 24), bool)
    m[0:2, 3:21] = True              # thin and long, touches the top border
    m[10:20, 0:10] = True            # thick, touches the left border
    m[12:14, 14:22] = True           # thin and long but inside
    got = edge_line_cells(m, (16.0, 16.0), 5.0, 64.0)
    assert got[0:2, 3:21].all() and got.sum() == 2 * 18, got.sum()
    base, extra = two_grids(((0, 8, 12, 20),), ((0, 2, 3, 21),))
    off = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px).lab
    fix = TeacherFixConfig(edge=True, edge_width_px=64)
    on = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, fix)
    assert off[2, 60] == 1 and on.lab[2, 60] == 0, (off[2, 60], on.lab[2, 60])
    assert (on.lab[np.asarray(base.mask)] == 1).all() and on.report['edge_cells'] == 2 * 16, on.report['edge_cells']
    return 'thin border blob -> BACKGROUND, thick and interior blobs stay; counted'


def t_fix_d_blank() -> str:
    base, extra = two_grids(((4, 36, 4, 20),), ((1, 9, 1, 9),))
    thumb = _white_thumb()
    thumb[4:36, 4:20] = np.random.default_rng(0).integers(0, 256, (32, 16, 3)).astype(np.uint8)       # texture over extra cols 1..4
    flat = blank_cells(thumb, (24, 24), 4.0)
    assert flat[1:9, 5:9].all() and not flat[1:9, 1:5].any()
    off = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, TeacherFixConfig(), None).lab
    on = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, TeacherFixConfig(blank=True), thumb)
    assert off[20, 28] == 1 and on.lab[20, 28] == 255, (off[20, 28], on.lab[20, 28])
    assert on.report['blank_cells'] == 8 * 4 and (on.lab[np.asarray(base.mask)] == 1).all()
    assert not on.added[20, 28], 'a blank cell is not an added tissue cell'
    return 'blank added cells -> 255, textured ones stay'


# ── the teacher's ink: the user's hand-painted edits (applied last, over A-D) ─────────────────────


def _poly(x0: float, y0: float, x1: float, y1: float, op: str = 'add') -> dict:
    """A rectangle feature in level-0 px; the edges sit between cell centres (a base cell is 4 px)."""
    return {'type': 'Feature', 'properties': {'op': op}, 'geometry': {'type': 'Polygon', 'coordinates': [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}


def t_ink_edit_polygon_background() -> str:
    base, extra = two_grids(((20, 60, 20, 60),), ((5, 15, 5, 15),))            # HEST tissue base rows / cols 20..59 (extra 5..14 inside it)
    plain = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px)
    assert plain.lab[30, 30] == 1 and plain.lab[40, 40] == 1
    shapes = parse_ink_features([_poly(101.0, 101.0, 179.0, 179.0)])           # cell centres 25..44 in both axes
    cells = ink_edit_cells(shapes, base)
    assert cells.shape == base.shape and cells[27:43, 27:43].all(), 'the polygon interior'
    assert not cells[:22].any() and not cells[48:].any() and not cells[:, :22].any() and not cells[:, 48:].any(), 'nothing far outside'
    assert 18 * 18 <= int(cells.sum()) <= 22 * 22, int(cells.sum())
    edited = teacher_labels(base, extra, ANCHORS['cells'](_TOUCH), _TOUCH.band_px, ink_edit=cells)
    assert (edited.lab[cells] == 0).all(), 'every painted cell is BACKGROUND (0), not ignore, over HEST and uni2'
    assert np.array_equal(edited.lab[~cells], plain.lab[~cells]), 'every other cell is as before'
    assert edited.report['ink_edit_cells'] == int(cells.sum()) and plain.report['ink_edit_cells'] == 0
    assert not (edited.added & cells).any() and np.array_equal(edited.hest, plain.hest), 'hest stays HEST'
    # later wins: an erase polygon gives its cells back; a brush stroke paints the cells within its radius of the line
    erased = ink_edit_cells(parse_ink_features([_poly(101.0, 101.0, 179.0, 179.0), _poly(121.0, 121.0, 159.0, 159.0, 'erase')]), base)
    assert not erased[32:38, 32:38].any() and erased[26, 26] and erased[42, 42]
    stroke = {'type': 'Feature', 'properties': {'op': 'add', 'radius_px': 8.0},
              'geometry': {'type': 'LineString', 'coordinates': [[100.0, 140.0], [180.0, 140.0]]}}
    brushed = ink_edit_cells(parse_ink_features([stroke]), base)
    assert brushed[34, 30:40].all() and not brushed[30, 30] and not brushed[40, 30] and not brushed[34, 10], 'brush: radius 8 px = 2 cells'
    for bad in ([{'type': 'Feature', 'properties': {'op': 'paint'}, 'geometry': {'type': 'Polygon', 'coordinates': [[[0, 0], [1, 0], [1, 1]]]}}],
                [{'type': 'Feature', 'properties': {}, 'geometry': {'type': 'LineString', 'coordinates': [[0, 0], [1, 1]]}}], 'x'):
        try:
            parse_ink_features(bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad!r} was accepted')
    return 'polygon -> cells -> BACKGROUND over HEST and uni2; erase and brush; bad files refused'


def t_ink_edit_none_changes_nothing() -> str:
    rng = np.random.default_rng(2)
    base = SlideMask(mask=rng.random((96, 96)) < 0.3, origin=(0, 0), span=(384, 384), mask_ds=4.0)
    extra = SlideMask(mask=rng.random((24, 24)) < 0.5, origin=(0, 0), span=(384, 384), mask_ds=16.0)
    plain = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px)
    none = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px, ink_edit=None)
    empty = teacher_labels(base, extra, ANCHORS['cells'](CFG), CFG.band_px, ink_edit=np.zeros((96, 96), bool))
    assert np.array_equal(plain.lab, none.lab) and np.array_equal(plain.lab, empty.lab)
    with tempfile.TemporaryDirectory() as root:
        assert read_ink_edit(root, 'slide_a') is None and ink_edit_digest(root, 'slide_a') == 'none', 'no file, no edit'
        assert ink_edit_cells([], base).sum() == 0
        cfg = dataclasses.replace(CFG, ink_edits=root)
        assert labels_id(cfg, 'b', 'e', 'none') != labels_id(CFG, 'b', 'e'), 'ink_edits set moves the id'
        assert labels_id(CFG, 'b', 'e', 'abc') == labels_id(CFG, 'b', 'e'), 'a digest is not in the id without ink_edits'
        path = ink_edit_path(root, 'slide_a')
        assert path.name == 'slide=slide_a.json'
        path.write_text('{"slide": "slide_a", "edited": "t1", "features": []}')
        d0 = ink_edit_digest(root, 'slide_a')
        path.write_text('{"slide": "slide_a", "edited": "t2", "features": []}')
        assert ink_edit_digest(root, 'slide_a') == d0, 'the note fields are not the edit'
        path.write_text(json.dumps({'features': [_poly(101.0, 101.0, 179.0, 179.0)]}))
        d1 = ink_edit_digest(root, 'slide_a')
        assert d1 not in (d0, 'none') and labels_id(cfg, 'b', 'e', d1) != labels_id(cfg, 'b', 'e', d0), 'a changed edit is new labels'
    assert RECIPES['v1'].ink_edits == '' and labels_id(CFG, 'b', 'e') == labels_id(CFG, 'b', 'e', 'none')
    old: str = short_id([f'base=b', f'extra=e', f'anchor={CFG.anchor}', f'post={CFG.post.identity_id()}', f'anchor_frac={CFG.anchor_frac}',
                         f'min_anchor_cells={CFG.min_anchor_cells}', f'band_px={CFG.band_px}', 'teacher_version=1'])
    assert labels_id(CFG, 'b', 'e') == old, 'the labels id of a recipe without ink edits moved'
    assert 'ink_edit_cells' in plain.report and plain.report['ink_edit_cells'] == 0
    return 'no edit -> labels equal; no file -> none; the id moves with the edit only when ink_edits is set'


# ── the crop read ────────────────────────────────────────────────────────────

class _Capture(PlaneSegmenter):
    """PlaneSegmenter that keeps the image `_segment_plane` hands to the method."""
    img: np.ndarray

    def __call__(self, image: Any) -> np.ndarray:
        self.img = np.asarray(image)
        return np.zeros(self.img.shape[:2], np.uint8)


def t_bank_read_matches_plane() -> str:
    wsi = _textured_slide()
    seg = _Capture(PlaneSegConfig('hsv', ds=4.0, seg_chunk_px=None, read_chunk_px=None))
    seg.segment_slide(wsi)
    g = plane_geometry(wsi, 4.0, True)
    assert seg.img.shape[:2] == tuple(g.shape)
    reader = SlideReader(wsi)
    for y0, x0 in ((0, 0), (37, 101), (g.shape[0] - 64, g.shape[1] - 64)):
        got = read_crop(reader, g, y0, x0, 64)
        assert np.array_equal(got, seg.img[y0:y0 + 64, x0:x0 + 64]), (y0, x0)
    rows, cols = g.shape
    hest = np.zeros((rows, cols), bool)
    hest[100:300, 100:400] = True
    added = np.zeros((rows, cols), bool)
    added[300:350, 100:300] = True
    labels = Labels(tissue=hest | added, ignore=np.zeros((rows, cols), bool), hest=hest, added=added, origin=tuple(g.origin),
                    span=tuple(g.span), mask_ds=4.0, report={})
    cfg = dataclasses.replace(CFG, crop=64)
    assert cfg.scales == (4.0,), 'the smoke recipe is single-scale'
    images, labs, hests, scales, levels = crops_of_slide(wsi, labels, cfg, 10, 'fake')
    assert images.shape == (10, 64, 64, 3) and labs.shape == (10, 64, 64) and hests.shape == (10, 64, 64)
    assert scales.shape == (10,) and (scales == 4.0).all()
    assert hests.any() and (labs == 1).any()
    again = crops_of_slide(wsi, labels, cfg, 10, 'fake')
    assert all(np.array_equal(a, b) for a, b in zip((images, labs, hests, scales, levels), again)), 'the bank is fixed by the seed'
    assert labels.coarsen(1) is labels, 'scale 4 reads the labels as they are'
    two = dataclasses.replace(cfg, scales=(4.0, 8.0))                  # this slide has levels ds 1 and 4 only: asked for ds 8 it reads ds 4, as deployed
    im2, lab2, h2, sc2, lv2 = crops_of_slide(wsi, labels, two, 4, 'fake')
    assert im2.shape == (8, 64, 64, 3) and sc2.tolist() == [4.0] * 4 + [8.0] * 4 and lv2.tolist() == [4.0] * 8, (sc2, lv2)
    assert labs.shape[1:] == lab2.shape[1:] and (lab2[4:] == 1).any(), 'the ds 8 crops are the ds 4 plane with factor 1'
    return 'a crop is the window of the plane the segmenter reads'


def t_coarsen_blocks() -> str:
    rng = np.random.default_rng(5)
    tissue = rng.random((17, 19)) < 0.5
    ignore = rng.random((17, 19)) < 0.4
    labels = Labels(tissue=tissue, ignore=ignore, hest=rng.random((17, 19)) < 0.3, added=rng.random((17, 19)) < 0.2,
                    origin=(0, 0), span=(76, 68), mask_ds=4.0, report={})
    assert labels.coarsen(1) is labels and np.array_equal(labels.coarsen(1).lab, labels.lab), 'f = 1 must be the labels bit for bit'
    for f in (2, 4):
        got = labels.coarsen(f)
        assert got.shape == (17 // f, 19 // f) and got.mask_ds == 4.0 * f and got.origin == labels.origin
        want = np.zeros(got.shape, np.uint8)
        for r in range(got.shape[0]):
            for c in range(got.shape[1]):                     # by hand: the block's cells that are not ignored
                t = tissue[r * f:(r + 1) * f, c * f:(c + 1) * f]
                v = ~ignore[r * f:(r + 1) * f, c * f:(c + 1) * f]
                n_v, n_t = int(v.sum()), int((t & v).sum())
                want[r, c] = 255 if n_v < f * f / 2 else (1 if n_t >= n_v / 2 else 0)
        assert np.array_equal(got.lab, want), (f, int((got.lab != want).sum()))
    # 4 x 4 cells in four 2 x 2 blocks: [tissue, bg + 2 ignored] = tissue (a tie goes to tissue); only 1 of 4 taught = ignore; all bg = bg
    t = np.array([[1, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], bool)
    ig = np.array([[0, 0, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], bool)
    block = Labels(tissue=t, ignore=ig, hest=t, added=np.zeros((4, 4), bool), origin=(0, 0), span=(16, 16), mask_ds=4.0, report={})
    assert block.coarsen(2).lab.tolist() == [[1, 255], [0, 0]], block.coarsen(2).lab.tolist()
    assert block.coarsen(4).lab.tolist() == [[0]] and block.coarsen(4).hest.tolist() == [[False]]
    assert np.array_equal(block_majority(t, 1), t) and np.array_equal(block_sum(t, 2), np.array([[1, 2], [0, 0]])) and block_majority(t, 2).tolist() == [[False, True], [False, False]]
    co = labels.coarsen(2)                                    # 8 x 9 cells: a plane one cell shorter or longer on each axis (non-integer level ds)
    for shp in ((7, 9), (9, 9), (8, 8), (8, 10), (9, 8)):
        fit = co.fit_to(shp)
        r, c = min(8, shp[0]), min(9, shp[1])
        assert fit.shape == shp and np.array_equal(fit.lab[:r, :c], co.lab[:r, :c]), shp
        assert (fit.lab[r:] == 255).all() and (fit.lab[:, c:] == 255).all(), shp
    assert co.fit_to((8, 9)) is co
    for shp in ((6, 9), (8, 11), (10, 9)):
        try:
            co.fit_to(shp)
            raise AssertionError(f"a plane two cells off {shp} was accepted")
        except ValueError:
            pass
    assert label_factor(4.0, 4.0) == 1 and label_factor(8.0, 4.0) == 2 and label_factor(16.0, 4.0) == 4
    try:
        label_factor(6.0, 4.0)
        raise AssertionError('a scale that is not a whole multiple was accepted')
    except ValueError:
        pass
    return 'f = 1 identical; f = 2, 4 match a by-hand majority; ignore when under half the cells are taught'


# ── the model ────────────────────────────────────────────────────────────────

def _network() -> torch.nn.Module:
    import torchvision
    return torchvision.models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2)


def t_checkpoint_strict_roundtrip() -> str:
    model = _network()
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / 'student.pt'
        save_checkpoint(model, path)
        back = verify_checkpoint(path)
        for (n, a), (_, b) in zip(model.state_dict().items(), back.state_dict().items()):
            assert torch.equal(a, b), n
        hest = MASK_RECIPES['hest']
        tuned = dataclasses.replace(hest, seg=dataclasses.replace(hest.seg, model=dataclasses.replace(hest.seg.model, weights=str(path))))
        assert tuned.seg.weights_key() != '' and hest.seg.weights_key() == ''
        assert tuned.seg_id() != hest.seg_id()
    return 'strict load, equal parameters, a seg_id of its own'


def t_frozen_parts() -> str:
    from torch.nn.modules.batchnorm import _BatchNorm
    model = freeze_for_training(_network(), CFG.train_parts)
    bn_params = {id(p) for m in model.modules() if isinstance(m, _BatchNorm) for p in m.parameters()}
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all(any(n.startswith(part + '.') for part in CFG.train_parts) for n in trained), trained[:3]
    assert not any(id(p) in bn_params for p in model.parameters() if p.requires_grad), 'a BatchNorm parameter learns'
    set_training_mode(model)
    assert model.training and all(not m.training for m in model.modules() if isinstance(m, _BatchNorm))
    return f'{len(trained)} parameters learn, every BatchNorm eval'


def t_augment_follows_labels() -> str:
    rng = np.random.default_rng(1)
    y = torch.from_numpy(rng.choice([0, 1, 255], size=(6, 8, 8)).astype(np.uint8))
    x = torch.zeros((6, 8, 8, 3), dtype=torch.uint8)
    x[..., 0] = y
    gx, gy = AUGMENTS['geom'](x, y, np.random.default_rng(2))
    assert torch.equal(gx[..., 0], gy), 'the image and its labels were turned differently'
    cx, cy = AUGMENTS['geom+hed'](torch.randint(0, 255, (4, 16, 16, 3), dtype=torch.uint8), y[:4].repeat(1, 2, 2), np.random.default_rng(3))
    assert cx.dtype == torch.uint8 and cx.shape == (4, 16, 16, 3) and cy.shape == (4, 16, 16)
    return 'geometry moves image and labels together; colour keeps uint8'


# ── the metrics ──────────────────────────────────────────────────────────────

def t_metrics_on_toy() -> str:
    H = np.zeros((4, 4), bool)
    H[:2, :2] = True
    S = np.zeros((4, 4), bool)
    S[:2, :] = True
    U = np.zeros((4, 4), bool)
    U[:3, :] = True
    r = compare_masks(S, H, U)
    assert (r['n_S'], r['n_H'], r['n_U'], r['added_cells'], r['under_cells']) == (8, 4, 12, 4, 0), r
    assert r['S_over_H'] == 2.0 and abs(r['S_over_U'] - 8 / 12) < 1e-9 and abs(r['U_not_in_S'] - 4 / 12) < 1e-9 and r['iou_SH'] == 0.5
    lab = np.array([[1, 1], [0, 255]], np.uint8)
    hest = np.array([[1, 0], [0, 0]], bool)
    pred = np.array([[1, 0], [1, 1]], bool)
    c = ratios(crop_stats(pred, lab, hest))
    assert (c['added_recall'], c['hest_retention'], c['bg_false_pos']) == (0.0, 1.0, 1.0), c
    return 'S/H, S/U, over, under, iou and the crop ratios by hand'


# ── the mask post-processing ─────────────────────────────────────────────────

def _pc1(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = cv2.GaussianBlur(rng.normal(0.4, 0.5, (60, 80)).astype(np.float32), (5, 5), 0) + 0.3
    p[p == 0] = 0.01
    return p


def t_post_defaults_are_uni2_pca() -> str:
    p = _pc1()
    p[:10, :10] = 0.0                                         # tiles that were not encoded keep PC1 0
    thresholded = (p > 0.5)
    want = Uni2PcaSegmenter._clean(SimpleNamespace(cfg=SimpleNamespace(morph_kernel=7)), thresholded)
    got = postprocess_cells(p, MaskPostConfig())
    assert np.array_equal(got, want), int((got != want).sum())
    low = postprocess_cells(p, dataclasses.replace(MaskPostConfig(), threshold=-5.0, close=0, open=0))
    assert not low[:10, :10].any() and low[10:, 10:].all(), 'a cell nobody encoded is background whatever the threshold'
    return 'threshold 0.5 + close 7 + open 7 == Uni2PcaSegmenter._clean; PC1 == 0 is background'


def t_post_otsu_between_two_modes() -> str:
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(0.2, 0.03, 4000), rng.normal(0.8, 0.03, 2000)])
    t = otsu_threshold(v)
    assert 0.35 < t < 0.65, t
    p = np.where(np.arange(100)[:, None] < 60, 0.8, 0.2) + np.zeros((100, 20))
    out = postprocess_cells(p.astype(np.float32), dataclasses.replace(MaskPostConfig(), otsu=True, close=0, open=0))
    assert out[:60].all() and not out[60:].any()
    return f'Otsu {t:.2f} between the modes'


def t_post_fill_and_small_blobs() -> str:
    m = np.zeros((20, 20), bool)
    m[2:12, 2:12] = True
    m[5:8, 5:8] = False                                       # a hole inside
    m[15:18, 0:2] = True                                      # a blob touching the border, 6 cells
    m[18, 10] = True                                          # a speck
    f = fill_holes(m)
    assert f[5:8, 5:8].all() and not f[14, 5], 'the inner hole is filled, the outside is not'
    hole_at_border = np.ones((6, 6), bool)
    hole_at_border[0:2, 2:4] = False
    assert not fill_holes(hole_at_border)[0, 2], 'background that reaches the border is not a hole'
    k = remove_small_blobs(f, 7)
    assert k[2:12, 2:12].all() and not k[15:18, 0:2].any() and not k[18, 10]
    assert np.array_equal(remove_small_blobs(f, 0), f)
    return 'holes, border background, blobs under N'


def t_post_refiners() -> str:
    assert sorted(REFINERS) == ['guided', 'saturation']
    try:
        MaskPostConfig(refine='nope')
        raise AssertionError('an unknown refiner was accepted')
    except ValueError:
        pass
    cells = np.zeros((4, 4), bool)
    cells[1:3, 1:3] = True                                    # 10 px cells over a 40 x 40 thumbnail: the mask covers [10:30]
    thumb = np.full((40, 40, 3), 245, np.uint8)
    thumb[12:28, 12:28] = (180, 60, 140)                      # the tissue the image shows: a little smaller than the mask
    sat = dataclasses.replace(MaskPostConfig(), refine='saturation', refine_band=8, refine_sat=100.0)
    out = REFINERS['saturation'](cells, thumb, sat)
    assert out.shape == (40, 40) and out.dtype == bool
    assert out[13, 13] and out[20, 20] and not out[11, 20] and not out[29, 20], 'the band decides by saturation, the inside stays'
    gd = dataclasses.replace(MaskPostConfig(), refine='guided', refine_radius=3, refine_eps=1e-3)
    g = REFINERS['guided'](cells, thumb, gd)
    assert g.shape == (40, 40) and g[20, 20] and not g[2, 2]
    stored = SlideMask(mask=cells, origin=(0, 0), span=(40, 40), mask_ds=10.0)
    comps = np.zeros((4, 4, 1), np.float16)
    comps[1:3, 1:3, 0] = 0.9
    stored = dataclasses.replace(stored, components=comps)
    same = postprocess_slide(stored, dataclasses.replace(MaskPostConfig(), close=0, open=0))
    assert np.array_equal(same.mask, cells) and same.report['post_changed_cells'] == 0
    big = postprocess_slide(stored, dataclasses.replace(sat, close=0, open=0), thumb)
    assert big.shape == (40, 40) and big.mask_ds == 1.0
    try:
        postprocess_slide(stored, sat)
        raise AssertionError('a refinement without its thumbnail was accepted')
    except ValueError:
        pass
    return 'saturation band, guided filter, the SlideMask on the thumbnail grid'


def main() -> int:
    print('teacher labels')
    check('labels contain HEST', t_labels_contain_hest)
    check('cells anchor: 49 accepted, 48 rejected', t_labels_cells_anchor)
    check('band of 255 around an accepted component', t_labels_band)
    check('grids ds 4 / ds 14, extra span short', t_labels_grids)
    check('origin mismatch raises', t_labels_origin_mismatch_raises)
    check('labels file round trip, id', t_labels_file_and_id)
    print('teacher fixes')
    check('fix defaults reproduce the teacher', t_fix_defaults_reproduce)
    check('run ids of v1, v2, smoke pinned', t_run_ids_pinned)
    check('A near anchor', t_fix_a_near_anchor)
    check('B ink -> background', t_fix_b_ink)
    check('C border-touching thin blobs -> background', t_fix_c_edge)
    check('D blank added cells -> ignore', t_fix_d_blank)
    print('teacher ink edits')
    check('ink edit polygon -> background', t_ink_edit_polygon_background)
    check('no ink edit changes nothing', t_ink_edit_none_changes_nothing)
    print('crops, model, augmentation, metrics')
    check('crop read == plane read', t_bank_read_matches_plane)
    check('labels pooled to a coarser ds', t_coarsen_blocks)
    check('checkpoint strict round trip', t_checkpoint_strict_roundtrip)
    check('frozen parts, BatchNorm eval', t_frozen_parts)
    check('augmentation follows the labels', t_augment_follows_labels)
    check('metrics on a toy', t_metrics_on_toy)
    print('mask post-processing')
    check('defaults are uni2_pca', t_post_defaults_are_uni2_pca)
    check('Otsu between two modes', t_post_otsu_between_two_modes)
    check('fill holes, small blobs', t_post_fill_and_small_blobs)
    check('refiners, postprocess_slide', t_post_refiners)
    bad = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(bad)}/{len(_RESULTS)} passed')
    if bad:
        print('failed: ' + ', '.join(bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
