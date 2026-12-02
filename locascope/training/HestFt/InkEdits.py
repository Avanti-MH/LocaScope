'''The user's hand-painted ink: one edit file a slide, read here and rasterised here (the one place; the demo writes the files and
asks this module for everything else).

    path: Path = ink_edit_path(edits_dir, stem)               # <edits_dir>/slide=<stem>.json
    shapes: List[InkShape] | None = read_ink_edit(edits_dir, stem)    # None when the slide has no file
    cells: np.ndarray = ink_edit_cells(shapes, base)          # bool plane on `base`'s grid: the cells painted as ink
    digest: str = ink_edit_digest(edits_dir, stem)            # what the labels id sees of the edit; 'none' without a file

THE FILE is GeoJSON-like: `{"type": "FeatureCollection", "slide": <stem>, "edited": <iso time>, "features": [...]}`, the features in the
order they were painted, coordinates LEVEL-0 px (absolute: the same frame as SlideMask.origin). A feature is
`{"type": "Feature", "properties": {"op": "add" | "erase", "radius_px": r}, "geometry": {...}}` with a `Polygon` (one ring, no holes) or a
`LineString` (a brush stroke: the cells within `radius_px` level-0 px of the line; `radius_px` is required there). Later features win:
an `erase` feature clears what the earlier ones painted. Only `features` is the edit; `slide` and `edited` are notes, not in the digest.

THE RASTER: a base cell is in a shape when its CENTRE is (cv2 fills with the cell centres at integer coordinates, so a shape is moved by half
a cell first). Only the shapes' bounding box (clipped to the plane) is drawn, never the whole plane.
'''
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from locascope.core.config.ConfigIdentity import short_id
from locascope.core.tiles.TissueMask import SlideMask
from locascope.paths import RESULT_DIR

OPS: Tuple[str, ...] = ('add', 'erase')
_KINDS: Tuple[str, ...] = ('Polygon', 'LineString')
_SHIFT: int = 4                  # fixed-point bits of the coordinates cv2 is given


@dataclass(frozen=True)
class InkShape:
    """One painted shape: `kind` Polygon or LineString, `pts` float64 [n, 2] level-0 (x, y), `radius_px` the brush radius (LineString only, else 0)."""
    op: str
    kind: str
    pts: np.ndarray
    radius_px: float


def ink_edit_path(edits_dir: str, stem: str) -> Path:
    """The edit file of slide `stem` in `edits_dir`: a directory below the results root (`MaskEdits/ink`), so a recipe holds no mount; an absolute path is used as it is."""
    return Path(RESULT_DIR, edits_dir) / f'slide={stem}.json'


def parse_ink_features(features: Any) -> List[InkShape]:
    """The shapes of a file's `features` list; ValueError (one line, naming the feature) on anything the format does not allow."""
    if not isinstance(features, list):
        raise ValueError(f'features must be a list, got {type(features).__name__}')
    shapes: List[InkShape] = []
    for i, feature in enumerate(features):
        try:
            props: Dict[str, Any] = feature.get('properties') or {}
            geometry: Dict[str, Any] = feature['geometry']
            op: str = str(props.get('op', 'add'))
            kind: str = str(geometry['type'])
            coords: Any = geometry['coordinates']
            if op not in OPS or kind not in _KINDS:
                raise ValueError(f'op {op!r} must be one of {OPS}, geometry {kind!r} one of {_KINDS}')
            if kind == 'Polygon':
                if len(coords) != 1:
                    raise ValueError('a Polygon is one ring, no holes')
                coords = coords[0]
            pts: np.ndarray = np.asarray(coords, dtype=np.float64)
            need: int = 3 if kind == 'Polygon' else 1
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < need or not np.isfinite(pts).all():
                raise ValueError(f'{kind} needs at least {need} finite (x, y) points')
            radius: float = float(props.get('radius_px', 0.0)) if kind == 'LineString' else 0.0
            if kind == 'LineString' and not radius > 0.0:
                raise ValueError('a LineString needs radius_px > 0')
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f'feature {i}: malformed ({type(error).__name__}: {error})') from None
        except ValueError as error:
            raise ValueError(f'feature {i}: {error}') from None
        shapes.append(InkShape(op=op, kind=kind, pts=pts, radius_px=radius))
    return shapes


def _read_doc(edits_dir: str, stem: str) -> Optional[Dict[str, Any]]:
    path: Path = ink_edit_path(edits_dir, stem)
    if not path.is_file():
        return None
    doc: Any = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict) or 'features' not in doc:
        raise ValueError(f'{path}: not an ink edit file (no `features`)')
    return doc


def read_ink_edit(edits_dir: str, stem: str) -> Optional[List[InkShape]]:
    """The shapes of slide `stem`'s edit file, None when it has none."""
    doc: Optional[Dict[str, Any]] = _read_doc(edits_dir, stem)
    return None if doc is None else parse_ink_features(doc['features'])


def ink_edit_digest(edits_dir: str, stem: str) -> str:
    """16 hex of the file's `features` (not its notes), 'none' when the slide has no file: the edit's part of a labels id."""
    doc: Optional[Dict[str, Any]] = _read_doc(edits_dir, stem)
    if doc is None:
        return 'none'
    parse_ink_features(doc['features'])
    text: str = json.dumps(doc['features'], sort_keys=True, separators=(',', ':'))
    return short_id([text])


def ink_edit_cells(shapes: List[InkShape], base: SlideMask) -> np.ndarray:
    """bool plane on `base`'s grid: the cells whose centre the shapes cover, painted in order (`erase` clears)."""
    rows, cols = base.shape
    ds_x: float = base.span[0] / cols
    ds_y: float = base.span[1] / rows
    ds: float = 0.5 * (ds_x + ds_y)
    moved: List[Tuple[InkShape, np.ndarray, float]] = []
    lo: np.ndarray = np.full(2, np.inf)
    hi: np.ndarray = np.full(2, -np.inf)
    for shape in shapes:
        cell: np.ndarray = np.stack([(shape.pts[:, 0] - base.origin[0]) / ds_x - 0.5, (shape.pts[:, 1] - base.origin[1]) / ds_y - 0.5], axis=1)
        radius: float = shape.radius_px / ds
        moved.append((shape, cell, radius))
        lo = np.minimum(lo, cell.min(axis=0) - radius)
        hi = np.maximum(hi, cell.max(axis=0) + radius)
    out: np.ndarray = np.zeros((rows, cols), bool)
    if not moved:
        return out
    c0: int = max(0, int(np.floor(lo[0])))
    r0: int = max(0, int(np.floor(lo[1])))
    c1: int = min(cols, int(np.ceil(hi[0])) + 1)
    r1: int = min(rows, int(np.ceil(hi[1])) + 1)
    if c1 <= c0 or r1 <= r0:
        return out
    plane: np.ndarray = np.zeros((r1 - r0, c1 - c0), np.uint8)
    one: int = 1 << _SHIFT
    for shape, cell, radius in moved:
        value: int = 1 if shape.op == 'add' else 0
        fixed: np.ndarray = np.round((cell - np.array([c0, r0], np.float64)) * one).astype(np.int32)
        if shape.kind == 'Polygon':
            cv2.fillPoly(plane, [fixed], value, shift=_SHIFT)
            continue
        thick: int = max(1, int(round(2.0 * radius)))
        for a, b in zip(fixed[:-1], fixed[1:]):
            cv2.line(plane, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), value, thickness=thick, shift=_SHIFT)
        for p in fixed:
            cv2.circle(plane, (int(p[0]), int(p[1])), int(round(radius * one)), value, -1, shift=_SHIFT)
    out[r0:r1, c0:c1] = plane.astype(bool)
    return out
