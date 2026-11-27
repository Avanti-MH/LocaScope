'''The network of stage 2's window embedder (`stage2_retrieval/spec.md`), a plain
`nn.Module` with a plain dataclass hyper-parameter like `Pooling` and
`PrototypeGenerators`. Training it is `training/WinEmbed/`; running it is
`stage2_retrieval/RetrieverWinEmbed.py` (a retriever).

    WinEmbedder        a window of tile features -> one unit vector, for all the
                       windows of a slide at once (a depthwise convolution)
    WinProjector       the same interface with nothing trained: a window's unit
                       tiles, concatenated, projected linearly (a PCA fitted on
                       the windows of slides, or a seeded random matrix); the
                       fit is `training/WinEmbed/fit_proj.py`

THE TILE ORDER. A window's tiles are row-major in the window's own frame -- the
frame of the slide, after the query has been turned to match it -- so tile `i`
of the query and tile `i` of the window are the pair the retriever compares, for
a window of either shape (`rows x cols` or `cols x rows`).
'''
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
#  a window as one vector
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class EmbedCfg:
    in_dim: int = 3072
    dim: int = 512
    shapes: Tuple[Tuple[int, int], ...] = ((4, 5), (5, 4))


class WinEmbedder(nn.Module):
    '''A window of tile features to a unit vector, for every window of a slide
    at once. Each tile is projected (`Linear` + `LayerNorm`) and the window is
    the sum of its tiles weighted by a learned weight per place and channel -- a
    depthwise convolution whose kernel is the window -- then a norm and a small
    MLP. One kernel per window shape.

    Nothing looks past a window's edge, so the embedding of a window of the
    slide and of a query laid out the same way are the same function of the same
    tiles: `windows(grid, shape)[r, c]` is `query(grid[r:r+a, c:c+b])`. (A
    convolution that mixed each tile with its neighbours would see the
    reference's surroundings and not the query's.)'''

    def __init__(self, cfg: EmbedCfg) -> None:
        super().__init__()
        self.cfg: EmbedCfg = cfg
        self.proj: nn.Sequential = nn.Sequential(nn.Linear(cfg.in_dim, cfg.dim), nn.LayerNorm(cfg.dim))
        self.kernels: nn.ParameterDict = nn.ParameterDict({
            f'{a}x{b}': nn.Parameter(torch.randn(cfg.dim, a, b) / math.sqrt(a * b)) for a, b in cfg.shapes})
        self.post: nn.Sequential = nn.Sequential(nn.LayerNorm(cfg.dim), nn.Linear(cfg.dim, cfg.dim),
                                                 nn.GELU(), nn.Linear(cfg.dim, cfg.dim))

    def for_level(self, level: int) -> 'WinEmbedder':
        '''The embedder to use on the features of slide level `level`: this one for every level (the
        interface `WinProjector` shares, one projection a level when it was fitted so).'''
        return self

    def tiles(self, grid: torch.Tensor) -> torch.Tensor:
        '''`[R, C, F]` -> `[1, dim, R, C]`: every tile projected, once, for all the
        window shapes that will be cut from it.'''
        return self.proj(grid).permute(2, 0, 1).unsqueeze(0)

    def windows_from(self, x: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        '''`tiles(...)` -> `[R - a + 1, C - b + 1, dim]`, unit vectors: the
        embedding of every `a x b` window (empty if the grid is smaller).'''
        a, b = shape
        y: torch.Tensor = F.conv2d(x, self.kernels[f'{a}x{b}'].unsqueeze(1), groups=self.cfg.dim)
        return F.normalize(self.post(y[0].permute(1, 2, 0)), dim=-1)

    def windows(self, grid: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        '''`[R, C, F]` -> `[R - a + 1, C - b + 1, dim]`, unit vectors: the
        embedding of every `a x b` window of the grid (empty if it is smaller).'''
        return self.windows_from(self.tiles(grid), shape)

    def queries(self, tiles: torch.Tensor) -> torch.Tensor:
        '''`[N, a, b, F]` -> `[N, dim]`, unit vectors: N windows of one shape, each the one window it is.'''
        a: int = int(tiles.shape[1])
        b: int = int(tiles.shape[2])
        x: torch.Tensor = self.proj(tiles).permute(0, 3, 1, 2)                                              # [N, dim, a, b]
        y: torch.Tensor = F.conv2d(x, self.kernels[f'{a}x{b}'].unsqueeze(1), groups=self.cfg.dim)           # [N, dim, 1, 1]
        return F.normalize(self.post(y[:, :, 0, 0]), dim=-1)

    def query(self, tiles: torch.Tensor) -> torch.Tensor:
        '''`[a, b, F]` -> `[dim]`: the embedding of the one window the query is.'''
        return self.queries(tiles[None])[0]


# ══════════════════════════════════════════════════════════════════════════════
#  a window as one vector, nothing trained
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ProjCfg:
    '''`in_dim` the tile feature's width F, `dim` the window vector's, `shapes` the window shapes a projection was
    made for, `basis` what it is (`pca` | `rand`; recorded, the forward pass does not read it). `levels`: the slide
    levels a projection was fitted for, one each; empty = one projection for every level.'''
    in_dim: int
    dim: int
    shapes: Tuple[Tuple[int, int], ...]
    basis: str
    levels: Tuple[int, ...] = ()


class ProjectorAtLevel:
    '''A `WinProjector` bound to one slide level: the interface of `WinEmbedder` (`tiles`, `windows_from`,
    `windows`, `query`), so what embeds a level's windows does not know which kind of embedder it holds.'''

    def __init__(self, projector: 'WinProjector', level: int) -> None:
        self.projector: WinProjector = projector
        self.level: int = int(level)

    def tiles(self, grid: torch.Tensor) -> torch.Tensor:
        return self.projector.tiles(grid)

    def windows_from(self, x: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        return self.projector.windows_from(x, shape, self.level)

    def windows(self, grid: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        return self.projector.windows(grid, shape, self.level)

    def query(self, tiles: torch.Tensor) -> torch.Tensor:
        return self.projector.query(tiles, self.level)


class WinProjector(nn.Module):
    '''A window of tile features to a vector by a fixed linear map, for every window of a slide at once (a
    convolution). Every tile is made a unit vector, the window's tiles are concatenated in row-major order and
    divided by `sqrt(a * b)`: `u`, a unit vector whose inner product with another window's is the sliding
    window's mean cosine. The vector is `v = P u + bias` -- `P` the first `dim` principal directions of `u` over
    fitted windows and `bias = -P mu` (`pca`), or a seeded Gaussian matrix and no bias (`rand`) -- and the score
    of two windows is `v_q . v_r`: not whitened, not normalised again.

    No trainable parameter: `kernel_*` and `bias_*` are buffers, one pair per window shape (and per level when
    the projection was fitted per level), filled by `set_basis`. Like `WinEmbedder`, nothing looks past a
    window's edge: `windows(grid, shape)[r, c]` is `query(grid[r:r+a, c:c+b])`.'''

    def __init__(self, cfg: ProjCfg) -> None:
        super().__init__()
        self.cfg: ProjCfg = cfg
        slots: List[str] = []
        for level in (cfg.levels or (None,)):
            for a, b in cfg.shapes:
                name: str = self.slot_name((a, b), level)
                self.register_buffer(f'kernel_{name}', torch.zeros(cfg.dim, cfg.in_dim, a, b))
                self.register_buffer(f'bias_{name}', torch.zeros(cfg.dim))
                slots.append(name)
        self.slots: Tuple[str, ...] = tuple(slots)

    def slot_name(self, shape: Tuple[int, int], level: Optional[int]) -> str:
        '''The name `kernel_*` and `bias_*` of a window shape (and level, when the projection is per level) carry.'''
        a, b = int(shape[0]), int(shape[1])
        if not self.cfg.levels:
            return f'{a}x{b}'
        if level is None:
            raise KeyError(f'this projection is per level (levels {list(self.cfg.levels)}): a level is needed')
        return f'L{int(level)}_{a}x{b}'

    def slot(self, shape: Tuple[int, int], level: Optional[int]) -> str:
        '''`slot_name`, refused (KeyError listing what was fitted) when no projection was fitted for it.'''
        name: str = self.slot_name(shape, level)
        if name not in self.slots:
            raise KeyError(f'no projection {name!r}; fitted: {list(self.slots)}')
        return name

    def for_level(self, level: int) -> ProjectorAtLevel:
        '''The embedder to use on the features of slide level `level` (the interface `WinEmbedder` shares).'''
        return ProjectorAtLevel(self, level)

    @torch.no_grad()
    def set_basis(self, shape: Tuple[int, int], rows: torch.Tensor, mean: Optional[torch.Tensor],
                  level: Optional[int] = None) -> None:
        '''`rows` `[dim, a * b * F]` (orthonormal rows, or Gaussian), `mean` `[a * b * F]` of `u` (None: no
        centring) -> the convolution kernel and bias of the window shape (at `level` when the projection is per level).'''
        a, b = int(shape[0]), int(shape[1])
        name: str = self.slot(shape, level)
        dim: int = self.cfg.dim
        f: int = self.cfg.in_dim
        if tuple(rows.shape) != (dim, a * b * f):
            raise ValueError(f'rows {tuple(rows.shape)}, wanted {(dim, a * b * f)}')
        kernel: torch.Tensor = rows.reshape(dim, a, b, f).permute(0, 3, 1, 2) / math.sqrt(a * b)
        getattr(self, f'kernel_{name}').copy_(kernel)
        bias: torch.Tensor = torch.zeros(dim) if mean is None else -(rows.double() @ mean.double()).float()
        getattr(self, f'bias_{name}').copy_(bias)

    def tiles(self, grid: torch.Tensor) -> torch.Tensor:
        '''`[R, C, F]` -> `[1, F, R, C]`: every tile a unit vector, once, for all the window shapes cut from it.'''
        return F.normalize(grid, dim=-1).permute(2, 0, 1).unsqueeze(0)

    def windows_from(self, x: torch.Tensor, shape: Tuple[int, int], level: Optional[int] = None) -> torch.Tensor:
        '''`tiles(...)` -> `[R - a + 1, C - b + 1, dim]`: the vector of every `a x b` window.'''
        name: str = self.slot(shape, level)
        y: torch.Tensor = F.conv2d(x, getattr(self, f'kernel_{name}'), getattr(self, f'bias_{name}'))
        return y[0].permute(1, 2, 0)

    def windows(self, grid: torch.Tensor, shape: Tuple[int, int], level: Optional[int] = None) -> torch.Tensor:
        '''`[R, C, F]` -> `[R - a + 1, C - b + 1, dim]`: the vector of every `a x b` window of the grid.'''
        return self.windows_from(self.tiles(grid), shape, level)

    def query(self, tiles: torch.Tensor, level: Optional[int] = None) -> torch.Tensor:
        '''`[a, b, F]` -> `[dim]`: the vector of the one window the query is.'''
        return self.windows(tiles, (int(tiles.shape[0]), int(tiles.shape[1])), level)[0, 0]
