"""The FM feature provider: `fm:<encoder>-<pooling>[@<numerics>]`, the cosine of the tiles' FM features (the encoder's forward in `numerics`, fp16 without `@`; the features are
held in fp16 either way)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar, Dict, Tuple

import numpy as np
import torch

from locascope.core.backbones.TileEncoder import TileEncoderConfig, encoder_config
from locascope.core.config.ConfigIdentity import versions_of
from locascope.core.stage2_retrieval.Retriever import EncoderPool

from ExpAndVisualization.core.contract import FeatureIdentity, ScoreKind
from ExpAndVisualization.core.features.registry import FEATURES, Memo
from ExpAndVisualization.core.registry import register

FM_MEASURE: Dict[str, str] = {'gigapath-cls': 'FM cls cosine'}                      # the row name the offset decay has always given this feature
FM_BATCH: int = 512                                                                  # tiles an encoder step: not an identity (a ViT normalises per sample)


def fm_features(encoder: Any, rgb: np.ndarray) -> torch.Tensor:
    """Unit features [n, d] (fp16, on the encoder's device) of uint8 RGB tiles [n, 256, 256, 3]."""
    f: torch.Tensor = encoder.features(torch.from_numpy(np.ascontiguousarray(rgb))).float()
    return (f / f.norm(dim=1, keepdim=True).clamp(min=1e-9)).half()


FM_NUMERICS: str = 'bf16'          # the numerics of an FM spec without `@`


def parse_fm(arg: str) -> Tuple[str, str, str]:
    """`(encoder, pooling, numerics)` of `<encoder>-<pooling>[@<numerics>]`; no `@`: FM_NUMERICS."""
    head: str
    at: str
    name: str
    head, at, name = arg.partition('@')
    encoder: str
    pooling: str
    encoder, _, pooling = head.rpartition('-')
    return encoder, pooling, name if at else FM_NUMERICS


def fm_config(arg: str) -> TileEncoderConfig:
    """The encoder config of `<encoder>-<pooling>[@<numerics>]` (its batch size is `FM_BATCH`, not part of its identity)."""
    encoder: str
    pooling: str
    name: str
    encoder, pooling, name = parse_fm(arg)
    return encoder_config(encoder, pooling=pooling).with_model(dtype=name)


@register(FEATURES, 'fm')
class FmFeature:
    """`fm:<encoder>-<pooling>[@<numerics>]`: the cosine of the tiles' FM features (`fm_features`)."""
    VERSION: ClassVar[int] = 1

    @classmethod
    def identity(cls, arg: str) -> FeatureIdentity:
        """The encoder config's id and the versions of the code the scores went through; no model is built."""
        cfg: TileEncoderConfig = fm_config(arg)
        return FeatureIdentity(cfg.identity_id(), {**versions_of(cls), **versions_of(cfg)})

    @classmethod
    def score_kind(cls, arg: str) -> ScoreKind:
        return ScoreKind(1.0, 'cosine', True)

    def __init__(self, arg: str, device: torch.device) -> None:
        encoder: str
        pooling: str
        name: str
        encoder, pooling, name = parse_fm(arg)
        self.name: str = f'fm:{arg}'
        self.measures: Tuple[str, ...] = (FM_MEASURE.get(arg, f'FM {encoder} {pooling} cosine' if name == FM_NUMERICS else f'FM {encoder} {pooling} {name} cosine'),)
        self.info: Dict[str, Any] = {}
        self.encoder: Any = EncoderPool(device).get(replace(fm_config(arg), batch_size=FM_BATCH))
        self.cand: Memo = Memo(self._encode)

    def _encode(self, rgb: np.ndarray) -> torch.Tensor:
        return fm_features(self.encoder, rgb)

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        return {self.measures[0]: fm_features(self.encoder, queries).float() @ self.cand(cand).float().T}
