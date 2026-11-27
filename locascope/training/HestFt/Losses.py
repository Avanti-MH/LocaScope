'''The loss of HestFt, apart from the model: a cross-entropy that skips the cells nobody can vouch for (the teacher's IGNORE).'''
from __future__ import annotations

import torch
import torch.nn.functional as F


class MaskedCE(torch.nn.Module):
    """Mean cross-entropy of `logits` [B, C, H, W] against `target` [B, H, W] (uint8 or long) over the cells whose label is not `ignore_index`."""

    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__()
        self.ignore_index: int = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), target.long(), ignore_index=self.ignore_index)
