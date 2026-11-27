'''WinViT: stage 2's window embedder with a small transformer inside a window (`.claude/changespec/coae/spec_winvit.md`, Part 3), a plain
`nn.Module` with a plain dataclass hyper-parameter like `WinEmbedNet`. The interface is the one of `WinEmbedder` and `WinProjector`
(`for_level`, `tiles`, `windows_from`, `windows`, `query`), so `RetrieverWinEmbed.WindowEmbeddings` does not know which embedder it holds.
Training it is `training/WinViT/`.

    tile feature t (F)  ->  P (t / |t| - tile_mean)      one linear map, a PCA at the start            [dim]
    tokens h0 of a window                               the window's tiles, row-major (a x b)
    blocks: pre-LN self-attention (axial 2D RoPE) + MLP, each branch scaled by a LayerScale that starts at 0
    pool: g x g anchors, each a softmax over the window's tokens: a Gaussian prior on the distance (tiles) from the anchor
          + beta x a content term (beta starts at 0)        z = [g * g, dim]
    G (a PCA of z at the start)  ->  out_dim  -> unit vector

At the start (gamma = 0, beta = 0) the network is `Wa`: the anchors' mean of the projected tiles, then the PCA `G`. Nothing looks past a
window's edge, so `windows(grid, shape)[r, c]` is `query(grid[r:r+a, c:c+b])`. One network serves every level and every window shape.
The 512-dimensional file of an arm is the same network with the first 512 rows of `G` (`truncated`).
'''
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

#: windows embedded at a time by `windows_from` (memory)
CHUNK: int = 16384


@dataclass(frozen=True)
class WinViTCfg:
    '''`in_dim` F, the tile feature's width; `dim` the token's; `depth` the self-attention blocks; `anchors` g of the g x g pool queries;
    `sigma` the pool prior's standard deviation (tiles); `out_dim` the vector's width; the RoPE periods are in tiles.'''
    in_dim: int
    dim: int = 256
    depth: int = 2
    heads: int = 4
    mlp_ratio: float = 2.0
    anchors: int = 5
    sigma: float = 0.3
    out_dim: int = 1024
    rope_min_period: float = 1.5
    rope_max_period: float = 32.0


class RoPE2D:
    '''Axial rotary position embedding, no parameter: the first half of a head's rotation pairs turn with x, the second half with y, both
    axes on the same frequencies 2 pi / period, the periods geometric from `min_period` to `max_period` (tiles).'''

    def __init__(self, head_dim: int, min_period: float, max_period: float) -> None:
        if head_dim % 4 != 0:
            raise ValueError(f'RoPE2D needs a head width divisible by 4, got {head_dim}')
        quarter: int = head_dim // 4
        steps: torch.Tensor = torch.arange(quarter, dtype=torch.float32) / float(max(quarter - 1, 1))
        periods: torch.Tensor = float(min_period) * (float(max_period) / float(min_period)) ** steps
        self.freqs: torch.Tensor = 2.0 * math.pi / periods

    def angles(self, coords: torch.Tensor) -> torch.Tensor:
        '''`coords` `[..., n, 2]` (x, y in tiles) -> `[..., n, head_dim / 2]`: the first half for x, the second for y.'''
        f: torch.Tensor = self.freqs.to(device=coords.device, dtype=coords.dtype)
        return torch.cat([coords[..., 0:1] * f, coords[..., 1:2] * f], dim=-1)

    def rotate(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        '''`x` `[..., n, head_dim]` (a q or a k), every pair (i, i + head_dim / 2) turned by `angles` `[..., n, head_dim / 2]`.'''
        a: torch.Tensor
        b: torch.Tensor
        a, b = x.chunk(2, dim=-1)
        cos: torch.Tensor = angles.cos()
        sin: torch.Tensor = angles.sin()
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


def sincos_2d(rows: int, cols: int, dim: int) -> torch.Tensor:
    '''The fixed 2D sin-cos position embedding of MAE, no parameter: `[rows * cols, dim]` row-major; the first half of the channels code the row, the second
    half the column, each as sin and cos on `dim / 4` frequencies, the periods geometric from 2 tiles to twice the longer side of the grid.'''
    if dim % 4 != 0:
        raise ValueError(f'sincos_2d needs a width divisible by 4, got {dim}')
    quarter: int = dim // 4
    longest: float = float(max(2 * max(rows, cols), 2))
    steps: torch.Tensor = torch.arange(quarter, dtype=torch.float32) / float(max(quarter - 1, 1))
    freqs: torch.Tensor = 2.0 * math.pi / (2.0 * (longest / 2.0) ** steps)
    r: torch.Tensor = torch.arange(rows, dtype=torch.float32)[:, None].expand(rows, cols).reshape(-1, 1) * freqs
    c: torch.Tensor = torch.arange(cols, dtype=torch.float32)[None, :].expand(rows, cols).reshape(-1, 1) * freqs
    return torch.cat([r.sin(), r.cos(), c.sin(), c.cos()], dim=-1)


class WinViTBlock(nn.Module):
    '''`x + gamma1 * Attn(LN(x), coords)`, then `x + gamma2 * MLP(LN(x))`; q and k are rotated by RoPE; gamma1, gamma2 `[dim]`, 0 at the start.'''

    def __init__(self, cfg: WinViTCfg, rope: RoPE2D) -> None:
        super().__init__()
        if cfg.dim % cfg.heads != 0:
            raise ValueError(f'dim {cfg.dim} is not divisible by heads {cfg.heads}')
        self.heads: int = cfg.heads
        self.rope: RoPE2D = rope
        self.norm1: nn.LayerNorm = nn.LayerNorm(cfg.dim)
        self.qkv: nn.Linear = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.proj: nn.Linear = nn.Linear(cfg.dim, cfg.dim)
        self.norm2: nn.LayerNorm = nn.LayerNorm(cfg.dim)
        hidden: int = int(round(cfg.dim * cfg.mlp_ratio))
        self.mlp: nn.Sequential = nn.Sequential(nn.Linear(cfg.dim, hidden), nn.GELU(), nn.Linear(hidden, cfg.dim))
        self.gamma1: nn.Parameter = nn.Parameter(torch.zeros(cfg.dim))
        self.gamma2: nn.Parameter = nn.Parameter(torch.zeros(cfg.dim))

    def forward(self, x: torch.Tensor, coords: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`x` `[N, n, dim]`, `coords` `[n, 2]` -> `[N, n, dim]`: each window's tokens see each other and nothing else. `keep` `[N, n]` bool (True: the
        token is there), when given, takes the others out as keys: a token that is not there is looked at by nobody (its own output is not to be read).'''
        n_win: int = int(x.shape[0])
        n_tok: int = int(x.shape[1])
        qkv: torch.Tensor = self.qkv(self.norm1(x)).reshape(n_win, n_tok, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q: torch.Tensor = qkv[0]
        k: torch.Tensor = qkv[1]
        v: torch.Tensor = qkv[2]
        ang: torch.Tensor = self.rope.angles(coords)
        mask: Optional[torch.Tensor] = None if keep is None else keep[:, None, None, :]
        out: torch.Tensor = F.scaled_dot_product_attention(self.rope.rotate(q, ang), self.rope.rotate(k, ang), v, attn_mask=mask)
        x = x + self.gamma1 * self.proj(out.transpose(1, 2).reshape(n_win, n_tok, -1))
        return x + self.gamma2 * self.mlp(self.norm2(x))

    def attention(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        '''`[N, heads, n, n]`: the block's attention weights of `x` `[N, n, dim]` (softmax of the RoPE-rotated q . k / sqrt(head_dim)), what `forward`
        attends with.'''
        n_win: int = int(x.shape[0])
        n_tok: int = int(x.shape[1])
        qkv: torch.Tensor = self.qkv(self.norm1(x)).reshape(n_win, n_tok, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        ang: torch.Tensor = self.rope.angles(coords)
        q: torch.Tensor = self.rope.rotate(qkv[0], ang)
        k: torch.Tensor = self.rope.rotate(qkv[1], ang)
        return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)


class AnchorPool(nn.Module):
    '''g x g anchors at (u, v) in {-0.8 .. 0.8}^2 times (b / 2, a / 2) tiles from the window's centre. For anchor k over token p:
    `logit = -|x_p - c_k|^2 / (2 sigma^2) + beta * (q_k . W h_p) / sqrt(dim)`, `z_k = sum_p softmax(logit)_p h_p`. `beta` is a scalar, 0 at the start.'''

    def __init__(self, cfg: WinViTCfg) -> None:
        super().__init__()
        g: int = cfg.anchors
        steps: torch.Tensor = (torch.arange(g, dtype=torch.float32) - (g - 1) / 2.0) * (1.6 / (g - 1) if g > 1 else 0.0)
        v: torch.Tensor
        u: torch.Tensor
        v, u = torch.meshgrid(steps, steps, indexing='ij')
        self.register_buffer('unit_anchors', torch.stack([u.reshape(-1), v.reshape(-1)], dim=1))        # [g * g, 2] (x, y)
        self.sigma: float = float(cfg.sigma)
        self.dim: int = cfg.dim
        self.query: nn.Parameter = nn.Parameter(torch.randn(g * g, cfg.dim) / math.sqrt(cfg.dim))
        self.key: nn.Linear = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.beta: nn.Parameter = nn.Parameter(torch.zeros(()))

    def weights(self, h: torch.Tensor, coords: torch.Tensor, shape: Tuple[int, int], keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`h` `[N, n, dim]`, `coords` `[n, 2]`, `shape` (a, b), `keep` `[N, n]` bool (the tokens that are there; None: all) -> `[N, g * g, n]`: each
        anchor's softmax over the tokens.'''
        a, b = shape
        centre: torch.Tensor = self.unit_anchors * torch.tensor([b / 2.0, a / 2.0], device=h.device, dtype=h.dtype)
        d2: torch.Tensor = ((coords[None, :, :] - centre[:, None, :]) ** 2).sum(-1)                  # [g * g, n]
        logit: torch.Tensor = (-d2 / (2.0 * self.sigma ** 2))[None]
        content: torch.Tensor = torch.einsum('kd,nmd->nkm', self.query, self.key(h)) / math.sqrt(self.dim)
        score: torch.Tensor = logit + self.beta * content
        if keep is not None:
            score = score.masked_fill(~keep[:, None, :], float('-inf'))
        return torch.softmax(score, dim=-1)

    def forward(self, h: torch.Tensor, coords: torch.Tensor, shape: Tuple[int, int], keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''-> `z` `[N, g * g, dim]`.'''
        return torch.einsum('nkm,nmd->nkd', self.weights(h, coords, shape, keep), h)


class WinViT(nn.Module):
    '''A window of tile features to a unit vector, for every window of a slide at once (see the module docstring).'''

    def __init__(self, cfg: WinViTCfg) -> None:
        super().__init__()
        self.cfg: WinViTCfg = cfg
        self.register_buffer('tile_mean', torch.zeros(cfg.in_dim))
        self.P: nn.Linear = nn.Linear(cfg.in_dim, cfg.dim, bias=False)
        self.rope: RoPE2D = RoPE2D(cfg.dim // cfg.heads, cfg.rope_min_period, cfg.rope_max_period)
        self.blocks: nn.ModuleList = nn.ModuleList([WinViTBlock(cfg, self.rope) for _ in range(cfg.depth)])
        self.pool: AnchorPool = AnchorPool(cfg)
        self.G: nn.Linear = nn.Linear(cfg.anchors * cfg.anchors * cfg.dim, cfg.out_dim)
        self._coords: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def for_level(self, level: int) -> 'WinViT':
        '''One network for every level (the interface `WinProjector` shares).'''
        return self

    def coords(self, shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
        '''`[a * b, 2]` (x, y) in tiles of the window's tokens, row-major: tile (r, c) is at (c - (b - 1) / 2, r - (a - 1) / 2).'''
        a, b = int(shape[0]), int(shape[1])
        key: Tuple[int, int, str] = (a, b, str(device))
        if key not in self._coords:
            rows: torch.Tensor = torch.arange(a, dtype=torch.float32, device=device) - (a - 1) / 2.0
            cols: torch.Tensor = torch.arange(b, dtype=torch.float32, device=device) - (b - 1) / 2.0
            self._coords[key] = torch.stack([cols[None, :].expand(a, b), rows[:, None].expand(a, b)], dim=-1).reshape(a * b, 2)
        return self._coords[key]

    def embed_tiles(self, raw: torch.Tensor) -> torch.Tensor:
        '''`[..., F]` tile features -> `[..., dim]`: `P (t / |t| - tile_mean)`.'''
        return self.P(F.normalize(raw, dim=-1) - self.tile_mean)

    def tiles(self, grid: torch.Tensor) -> torch.Tensor:
        '''`[R, C, F]` -> `[1, dim, R, C]`: every tile projected, once, for all the window shapes cut from it.'''
        return self.embed_tiles(grid).permute(2, 0, 1).unsqueeze(0)

    def tokens(self, h0: torch.Tensor, coords: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`[N, n, dim]` -> `[N, n, dim]`: the blocks, each window on its own; with `keep` `[N, n]` bool the tokens that are not there are not looked at.'''
        h: torch.Tensor = h0
        for blk in self.blocks:
            h = blk(h, coords, keep)
        return h

    def last_attention(self, h0: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        '''`[N, heads, n, n]`: the last block's attention on what the blocks before it made of `h0` `[N, n, dim]`.'''
        h: torch.Tensor = h0
        for blk in self.blocks[:-1]:
            h = blk(h, coords)
        return self.blocks[-1].attention(h, coords)

    def pooled(self, h: torch.Tensor, coords: torch.Tensor, shape: Tuple[int, int], keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`[N, n, dim]` -> `[N, g * g * dim]`: the anchors' pooled tokens, side by side (`keep` as `tokens`).'''
        return self.pool(h, coords, shape, keep).flatten(1)

    def vector(self, h: torch.Tensor, coords: torch.Tensor, shape: Tuple[int, int], keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`[N, n, dim]` tokens -> `[N, out_dim]` unit vectors.'''
        return F.normalize(self.G(self.pooled(h, coords, shape, keep))[:, :self.cfg.out_dim], dim=-1)

    def embed_windows(self, h0: torch.Tensor, shape: Tuple[int, int], keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''`[N, a * b, dim]` the windows' projected tiles (row-major) -> `[N, out_dim]` unit vectors; with `keep` `[N, a * b]` bool a window's vector is made of
        the tiles that are there only.'''
        coords: torch.Tensor = self.coords(shape, h0.device)
        return self.vector(self.tokens(h0, coords, keep), coords, shape, keep)

    def windows_from(self, x: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        '''`tiles(...)` -> `[R - a + 1, C - b + 1, out_dim]`, unit vectors: every `a x b` window (empty if the grid is smaller), `CHUNK`
        windows at a time.'''
        a, b = int(shape[0]), int(shape[1])
        n_rows: int = int(x.shape[2]) - a + 1
        n_cols: int = int(x.shape[3]) - b + 1
        if n_rows <= 0 or n_cols <= 0:
            return x.new_zeros(max(n_rows, 0), max(n_cols, 0), self.cfg.out_dim)
        per: int = max(1, CHUNK // n_cols)
        parts: List[torch.Tensor] = []
        for r0 in range(0, n_rows, per):
            r1: int = min(n_rows, r0 + per)
            cut: torch.Tensor = F.unfold(x[:, :, r0:r1 + a - 1, :], (a, b))                          # [1, dim * a * b, (r1 - r0) * n_cols]
            h0: torch.Tensor = cut.reshape(self.cfg.dim, a * b, -1).permute(2, 1, 0)                 # [windows, a * b, dim], row-major tiles
            parts.append(self.embed_windows(h0, (a, b)).reshape(r1 - r0, n_cols, -1))
        return torch.cat(parts, dim=0)

    def windows(self, grid: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        '''`[R, C, F]` -> `[R - a + 1, C - b + 1, out_dim]`, unit vectors: every `a x b` window of the grid (empty if it is smaller).'''
        return self.windows_from(self.tiles(grid), shape)

    def query(self, tiles: torch.Tensor) -> torch.Tensor:
        '''`[a, b, F]` -> `[out_dim]`: the vector of the one window the query is.'''
        return self.windows(tiles, (int(tiles.shape[0]), int(tiles.shape[1])))[0, 0]

    def truncated(self, out_dim: int) -> 'WinViT':
        '''The same network with the first `out_dim` rows of `G` (the 512-dimensional file of an arm), a copy.'''
        if not 1 <= out_dim <= self.cfg.out_dim:
            raise ValueError(f'out_dim {out_dim} is not in 1..{self.cfg.out_dim}')
        other: WinViT = WinViT(replace(self.cfg, out_dim=int(out_dim))).to(self.tile_mean.device)
        state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.state_dict().items()}
        state['G.weight'] = state['G.weight'][:out_dim].contiguous()
        state['G.bias'] = state['G.bias'][:out_dim].contiguous()
        other.load_state_dict(state)
        other.train(self.training)
        return other
