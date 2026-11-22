"""Reading scan tiles: a slide opened, the native tile centred on a point, a strip of the lattice."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from locascope.core.slides.AccessDatasets import locate
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.slides.SlideReader import SlideReader
from locascope.training.Card.Contract import TILE


def grey_np(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def open_slide(name: str, dataset: str) -> SlideReader:
    """The reader of slide `name` of `dataset`."""
    return SlideReader(SafeSlide(str(locate(name, dataset=dataset).path)))


def tile_at(reader: SlideReader, level: int, ds: float, cy: float, cx: float) -> Optional[np.ndarray]:
    """The native TILE x TILE scan tile centred on (cy, cx) (px of `level`), None when it runs off the slide."""
    return reader.read(int(round((cx - (TILE - 1) / 2) * ds)), int(round((cy - (TILE - 1) / 2) * ds)), ReadSpec(TILE, TILE), ds, level=level)


def read_strip(reader: SlideReader, level: int, ds: float, x: int, y: int, width: int) -> Optional[np.ndarray]:
    """A strip TILE px high and `width` px wide whose top-left is (x, y) in px of `level`, None when it runs off the slide."""
    return reader.read(int(x * ds), int(y * ds), ReadSpec(width, TILE), ds, level=level)
