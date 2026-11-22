"""The feature providers' registry: the table `FEATURES` (prefix -> builder of `<prefix>:<arg>`), `build_feature`, the `Memo` the providers share
what they compute of one candidate set with, and the short form `coae:<run>:@card` (every usage of a CoAE run the card reads)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch

from locascope.training.Card.Contract import FeatureFamily, FeatureIdentity, FeatureProvider

FEATURES: Dict[str, FeatureFamily] = {}      # prefix -> the family of `prefix:<arg>`: builds a provider, says what its scores depend on

#: the usages of a CoAE run on the card: 'coae:<run>:@card' stands for all of them
CARD_USAGES: Tuple[str, ...] = ('place', 'head', 'fm_head', 'cls', 'fm_cls', 'latent4', 'latent2', 'latent', 'fm_latent4_head', 'cofig_desc', 'fm_head_cofig_desc')
CARD_SHORT: str = '@card'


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


def expand_features(specs: Sequence[str]) -> List[str]:
    """'coae:<run>:@card' -> 'coae:<run>:<u>' for u in CARD_USAGES; anything else -> itself."""
    out: List[str] = []
    spec: str
    for spec in specs:
        head: str
        last: str
        head, _, last = spec.rpartition(':')
        if last == CARD_SHORT and head.startswith('coae:'):
            out += [f'{head}:{u}' for u in CARD_USAGES]
        else:
            out.append(spec)
    return out
