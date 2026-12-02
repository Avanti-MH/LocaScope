"""What the modules of the evaluation framework share: the tile size, what a query condition is, and what a feature provider and a feature family are. Types and constants only,
no logic.

A feature provider is built by a registered family (`core.features.FEATURES`: fm, phase, coae, sig, img) and scores the same candidate array against many query
arrays; a family says what a provider's scores depend on (`identity`) without building it, so that a score file that is current loads no model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple

import numpy as np

if TYPE_CHECKING:
    import torch

ID_SOURCE: str = 'wsi:raw'      # the source of the unperturbed tile of the slide itself: what a score file measures a feature's self score on
TILE: int = 256          # side of a query and of a candidate tile (px of the level)

Condition = Tuple[np.ndarray, float]       # (uint8 [TILE, TILE, 3] query tile at its right turn, its magnification)


class FeatureProvider(Protocol):
    name: str                              # the feature spec, also the file name: 'fm:gigapath-cls', 'phase:cofig-lp', 'coae:<dir>@e<k>:<usage>'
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


@dataclass(frozen=True)
class ScoreKind:
    """What a feature's scores are, known WITHOUT building it: the score of a tile with itself, what the number means, and whether it can be ranked against a pool."""
    self_score: Optional[float]      # the score of a tile with itself; None = measured on the source `ID_SOURCE` of the same file
    meaning: str                     # 'cosine' | 'distance' | 'signed'
    pool: bool                       # can be ranked against a pool; False = scored for twins only


class FeatureFamily(Protocol):
    """A registered feature prefix (`core.features.FEATURES`): a class that builds a provider (`__call__`), says what the provider's scores depend on
    (`identity`) and what its scores are (`score_kind`) without building it, so that a cache hit loads no model."""

    def identity(self, arg: str) -> FeatureIdentity: ...
    def score_kind(self, arg: str) -> ScoreKind: ...
    def __call__(self, arg: str, device: torch.device) -> FeatureProvider: ...
