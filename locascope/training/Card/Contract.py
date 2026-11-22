"""The factor card's contract: what a place provider, a feature provider, a metric and a report writer are, and where a cell's places and scores
live in the cache (`Site`). Types only, no logic (`Gallery.nearest` apart).

A provider of places (`LocationProvider`) and a provider of features (`FeatureProvider`) are registered in the tables of this package and driven by
one runner; the repo never imports a scratch file, a scratch file imports `locascope.training.Card` and registers its own provider. What a place
set or a feature IS (its identity) is a config (`Files.PlacesSpec`, `Files.ScoreSpec`) and the versions of the code that makes it (`VERSION`s);
there is no contract number.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.core.cache.Cache import Address
from locascope.core.config.ConfigIdentity import IdentifiedConfig

if TYPE_CHECKING:
    from locascope.training.Card.CardConfig import CardRun
    from locascope.training.Card.Factors import CardValues

TILE: int = 256          # side of a query and of a candidate tile (px of the level)
STRIDE: int = 128        # distance between two gallery lattice positions (level px)


@dataclass(frozen=True)
class Place:
    key: Tuple[str, str, str]     # what names it: realphoto (slide, photo, 'y_x'); dense (slide, 'ds<r>.w<NNN>', 'a' | 'b')
    slide: str                    # the provider's slide name (dense: the cell, '<slide>|ds<r>')
    cy: float                     # the place's centre, level px
    cx: float
    window: str                   # what the places of one window share (factor 6)
    unit: str                     # what an interval resamples (realphoto: the photo; dense: the cell)


@dataclass
class Gallery:
    """The distractors of a group of places: the non-blank lattice tiles of a region or block, kept row-major."""
    key: str                      # one key = one gallery (the runner groups by identity; a provider holds one at a time)
    tiles: np.ndarray             # uint8 [G, TILE, TILE, 3]
    centres: np.ndarray           # float64 [G, 2]: (y, x), level px
    gsd: np.ndarray               # float32 [G]: grey sd of each tile
    weight: float                 # the true (tile, turn) distractors one kept (tile, turn) stands for
    y0: float                     # the centre of lattice position (0, 0)
    x0: float

    def nearest(self, cy: float, cx: float) -> Tuple[float, float]:
        """The centre of the lattice position nearest to (cy, cx)."""
        return (self.y0 + STRIDE * float(np.round((cy - self.y0) / STRIDE)), self.x0 + STRIDE * float(np.round((cx - self.x0) / STRIDE)))


Condition = Tuple[np.ndarray, float]       # (uint8 [TILE, TILE, 3] query tile at its right turn, its magnification)


@dataclass(frozen=True)
class Site:
    """Where one cell (a 'slide' of a provider) lives in the cache: the address of its `stage2` entry (the slide's own address, then `stage1=oracle`),
    the part its variants' names begin with (realphoto `photos`; dense `ds<rung>`) and the slide file (what a record names its `source` by)."""
    address: Address
    part: str
    path: str


class LocationProvider(Protocol):
    name: str
    conditions: Tuple[str, ...]            # the order of the columns: the C axis of a cell's places and scores
    unit_kind: str                         # 'photo' | 'cell' (the report's first line)
    spec: IdentifiedConfig                 # what the place set is (a `Files.PlacesSpec`): its id names the places' variants

    def slides(self) -> List[str]: ...
    def site(self, slide: str) -> Site: ...                                      # where the cell's places and scores are kept
    def upstream(self, slide: str) -> Dict[str, str]: ...                        # the ids of what the cell's places come from (the record's `upstream`)
    def shot(self, place: Place, row: int) -> int: ...                         # the number a row of this place carries in the stage tables: realphoto the photo's index in the RealTest entry, dense the row
    def skip(self, slide: str) -> None: ...                                      # the draws `places` makes, when the slide is not run
    def places(self, slide: str) -> List[Place]: ...                             # the places of one gallery next to each other
    def gallery(self, place: Place) -> Gallery: ...                              # THE SAME OBJECT for the places that share it
    def read(self, slide: str, cy: float, cx: float) -> Optional[np.ndarray]: ...    # uint8 [TILE, TILE, 3]
    def queries(self, place: Place) -> Dict[str, Condition]: ...


class FeatureProvider(Protocol):
    name: str                              # the feature spec, also the file name: 'fm:gigapath-cls', 'phase:lp', 'coae:<dir>@e<k>:<usage>'
    measures: Tuple[str, ...]
    info: Dict[str, Any]

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]: ...
    # cand uint8 [n, TILE, TILE, 3], queries uint8 [q, TILE, TILE, 3] -> measure -> float32 [q, n]; the same `cand` object comes again and again: memo by id


@dataclass(frozen=True)
class FeatureIdentity:
    """What a feature's scores depend on, known WITHOUT building the model: `content` (the encoder's config id, a checkpoint's file fingerprint, ''
    where the feature has none) and the versions of the code that scores (`versions`, into the record)."""
    content: str
    versions: Dict[str, int]


class FeatureFamily(Protocol):
    """A registered feature prefix (`Features.FEATURES`): a class that builds a provider (`__call__`) and says what the provider's scores depend on
    (`identity`) without building it, so that a cache hit loads no model."""

    def identity(self, arg: str) -> FeatureIdentity: ...
    def __call__(self, arg: str, device: torch.device) -> FeatureProvider: ...


class Metric(Protocol):
    name: str
    title: str

    def rows(self, values: 'CardValues') -> pd.DataFrame: ...
    def notes(self, values: 'CardValues') -> List[str]: ...


class ReportWriter(Protocol):
    name: str

    def write(self, values: 'CardValues', run: 'CardRun', out: Path) -> List[Path]: ...     # the files written
