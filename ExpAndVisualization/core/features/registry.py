"""The feature providers' registry: the table `FEATURES` (prefix -> builder of `<prefix>:<arg>`), `build_feature`, `feature_identity`, `score_kind`, and the `Memo` the providers share
what they compute of one candidate set with."""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import torch

from ExpAndVisualization.core.contract import FeatureFamily, FeatureIdentity, FeatureProvider, ScoreKind

FEATURES: Dict[str, FeatureFamily] = {}      # prefix -> the family of `prefix:<arg>`: builds a provider, says what its scores depend on


class Memo:
    """One slot: the value of `fn` for the last input, found again by identity (the input is held, so its id cannot be reused). The providers of
    one place get the same candidate array and the same query array, so what they share is made once."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self.fn: Callable[[Any], Any] = fn
        self.key: Any = None
        self.value: Any = None

    def __call__(self, x: Any) -> Any:
        if x is not self.key:
            self.value = self.fn(x)
            self.key = x
        return self.value


def split_feature(spec: str) -> Tuple[str, str]:
    """`(prefix, arg)` of a registry spec `<prefix>:<arg>`; anything else is a ValueError that names the prefixes there are."""
    prefix: str
    arg: str
    prefix, _, arg = spec.partition(':')
    if prefix not in FEATURES or not arg:
        raise ValueError(f'feature {spec!r}: it is <prefix>:<arg>, prefix one of {", ".join(FEATURES)}')
    return prefix, arg


def build_feature(spec: str, device: torch.device) -> FeatureProvider:
    """The provider a registry spec `<prefix>:<arg>` names."""
    prefix: str
    arg: str
    prefix, arg = split_feature(spec)
    return FEATURES[prefix](arg, device)


def feature_identity(spec: str) -> FeatureIdentity:
    """What the scores of `spec` depend on (its family's `identity`), without building the provider: a cache hit loads no model."""
    prefix: str
    arg: str
    prefix, arg = split_feature(spec)
    return FEATURES[prefix].identity(arg)


def score_kind(spec: str) -> ScoreKind:
    """What the scores of `spec` are (its family's `score_kind`), without building the provider."""
    prefix: str
    arg: str
    prefix, arg = split_feature(spec)
    return FEATURES[prefix].score_kind(arg)
