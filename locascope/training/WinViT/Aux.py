'''The parts that are only there while WinViT trains (none of them is saved): the decoder that reads the window of the slide for the tiles of the
query that were masked, and the heads on its output and on the encoder's.

    CrossDecoder    the masked query's tokens (the masked tiles are a learned token) look at each other (RoPE), then at the tokens of a window of the
                    slide through cross-attention with NO position term: the window's grid is not the query's, so where a query tile lies on it has
                    to be found from the content; a position term would let the overlap target be met by position alone
    FeatureHead     a linear map from a decoder token to its tile's feature (`Completions.TwinFeature`)
    CatHead         the student of `cat`: the token that stands for a masked tile and the predictor of the decoder's token
    PairHead        an ordered pair of tokens to the 9 classes of `Pairs` (adjacent on one of 8 sides, or not)
'''
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from locascope.core.networks.WinViTNet import RoPE2D, WinViTCfg


class DecoderLayer(nn.Module):
    '''Pre-LN: self-attention among the query's tokens (RoPE), cross-attention to the window's tokens (no position), MLP.'''

    def __init__(self, cfg: WinViTCfg, rope: RoPE2D) -> None:
        super().__init__()
        self.heads: int = cfg.heads
        self.rope: RoPE2D = rope
        dim: int = cfg.dim
        self.norm_s: nn.LayerNorm = nn.LayerNorm(dim)
        self.qkv_s: nn.Linear = nn.Linear(dim, 3 * dim)
        self.proj_s: nn.Linear = nn.Linear(dim, dim)
        self.norm_q: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_m: nn.LayerNorm = nn.LayerNorm(dim)
        self.q_c: nn.Linear = nn.Linear(dim, dim)
        self.kv_c: nn.Linear = nn.Linear(dim, 2 * dim)
        self.proj_c: nn.Linear = nn.Linear(dim, dim)
        self.norm_f: nn.LayerNorm = nn.LayerNorm(dim)
        hidden: int = int(round(dim * cfg.mlp_ratio))
        self.mlp: nn.Sequential = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, coords: torch.Tensor, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        '''`x` `[G, n, dim]`, `coords` `[n, 2]`, `memory` `[G, m, dim]` -> `(x, attention [G, heads, n, m])`: G independent query / window pairs.'''
        g: int = int(x.shape[0])
        n: int = int(x.shape[1])
        m: int = int(memory.shape[1])
        qkv: torch.Tensor = self.qkv_s(self.norm_s(x)).reshape(g, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        ang: torch.Tensor = self.rope.angles(coords)
        own: torch.Tensor = F.scaled_dot_product_attention(self.rope.rotate(qkv[0], ang), self.rope.rotate(qkv[1], ang), qkv[2])
        x = x + self.proj_s(own.transpose(1, 2).reshape(g, n, -1))
        q: torch.Tensor = self.q_c(self.norm_q(x)).reshape(g, n, self.heads, -1).permute(0, 2, 1, 3)
        kv: torch.Tensor = self.kv_c(self.norm_m(memory)).reshape(g, m, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        attention: torch.Tensor = torch.softmax(q @ kv[0].transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        x = x + self.proj_c((attention @ kv[1]).transpose(1, 2).reshape(g, n, -1))
        return x + self.mlp(self.norm_f(x)), attention


class CrossDecoder(nn.Module):
    '''See the module docstring. `mask_token` stands for each masked tile.'''

    def __init__(self, cfg: WinViTCfg, depth: int = 2) -> None:
        super().__init__()
        self.rope: RoPE2D = RoPE2D(cfg.dim // cfg.heads, cfg.rope_min_period, cfg.rope_max_period)
        self.layers: nn.ModuleList = nn.ModuleList([DecoderLayer(cfg, self.rope) for _ in range(depth)])
        self.mask_token: nn.Parameter = nn.Parameter(torch.randn(cfg.dim) * 0.02)

    def forward(self, h_query: torch.Tensor, coords: torch.Tensor, masked: torch.Tensor, h_window: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''`h_query` `[G, n, dim]` the encoder's tokens of the query tiles (only the tiles that are not masked are read), `coords` `[n, 2]` every tile's,
        `masked` `[G, n]` bool, `h_window` `[G, m, dim]` the windows' tokens -> `(x [G, n, dim], attention [G, heads, n, m])`: the decoder's token of every
        tile and the last layer's cross-attention, a head at a time.'''
        x: torch.Tensor = torch.where(masked[..., None], self.mask_token.to(h_query.dtype), h_query)
        attention: torch.Tensor = x.new_zeros(int(x.shape[0]), 1, int(x.shape[1]), int(h_window.shape[1]))
        for layer in self.layers:
            x, attention = layer(x, coords, h_window)
        return x, attention


class FeatureHead(nn.Module):
    '''A decoder token to its tile's feature (`Completions.TwinFeature`): one linear map, `[k, dim]` -> `[k, in_dim]`.'''

    def __init__(self, dim: int, in_dim: int) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(dim, in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class CatHead(nn.Module):
    '''What the student of `cat` needs and the inference does not: the token that stands for a masked tile at the encoder's input (after `P`), and the
    predictor from the encoder's token of a masked tile to the decoder's: Linear(dim -> dim), GELU, Linear(dim -> dim).'''

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mask_token: nn.Parameter = nn.Parameter(torch.randn(dim) * 0.02)
        self.predictor: nn.Sequential = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        '''`[k, dim]` the encoder's tokens of the masked tiles -> `[k, dim]` the prediction of the decoder's.'''
        return self.predictor(h)


class PairHead(nn.Module):
    '''An ordered pair of tokens to the 9 classes of `Pairs` (training only): Linear(4 dim -> dim), GELU, Linear(dim -> 9) on [u, v, u - v, u * v].'''

    def __init__(self, dim: int, classes: int = 9) -> None:
        super().__init__()
        self.mlp: nn.Sequential = nn.Sequential(nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, classes))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        '''`[P, dim]`, `[P, dim]` -> `[P, classes]`.'''
        return self.mlp(torch.cat([u, v, u - v, u * v], dim=-1))
