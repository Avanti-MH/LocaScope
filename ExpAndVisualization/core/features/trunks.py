"""The encoder pool the scorers of this process share: built with `share_trunks`, so encoders that read one trunk (an FM encoder and the CoAE networks of that FM in the
same numerics) run it once a batch (`locascope ... TileEncoder.trunk`, `FmTokens.share`). One pool a device: the tile scorer's CoAE runs and the whole-photo scorer's
encoders meet in it."""
from __future__ import annotations

from typing import Dict

import torch

from locascope.core.stage2_retrieval.Retriever import EncoderPool

POOLS: Dict[str, EncoderPool] = {}      # str(device) -> the pool


def shared_pool(device: torch.device) -> EncoderPool:
    key: str = str(device)
    if key not in POOLS:
        POOLS[key] = EncoderPool(device, share_trunks=True)
    return POOLS[key]
