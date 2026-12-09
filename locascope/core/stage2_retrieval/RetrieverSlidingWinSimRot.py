"""The sliding window: a first-phase retriever, and the cosine engine and the one search it runs on.

    cfg = SLIDEWIN_RECIPES['gigapath']
    r   = RetrieverSlidingWinSimRot(cfg, device).build(wsi, mask)
    out = r.retrieve(est_mpp_result, shot_img)          # stage 1's output in, RetrievalOutput out
    out.candidates.best, out.candidates.origin_l0(out.candidates.best)

The encoder gives CELLS (`TileEncoderConfig.cell_geometry`): a cell is `cell_px` px of the level, a query tile is `tile_cells` x `tile_cells` of them.
The query is turned to all 4 cardinal rotations (0, 90, 180, 270 deg). Each query tile is held against every cell of the level's sheets (its cosine,
`FeatureCosine`), may move +-`move_px` (the best within reach), is placed in the window by its offset, and the config's `score`
(`WINDOW_SCORES`) combines the window's tiles into one number. The score is read onto the slide's lattice windows (`LATTICE_READS`: cells not finer
than half a lattice step are read as they are; finer cells give each lattice window the best score within half a tile of its centre, and the shift
to it). The best `raw_topk` windows, a window dropped when a better one at its rotation lies within `min_sep_tiles`, are the list.

Where the cells come from is the encoder's geometry too (`CELL_SOURCES`): `tiles` (one vector for each lattice tile: an FM's pooling and a CoAE
checkpoint's vector usages; the level is encoded ONCE per slide, shared by the 4 rotations of every query) and `block-map` (cells made from the level
in blocks and stitched into one map: a CoAE checkpoint's `latent-map`; the local phase maps of `RetrieverPhaseTiles` come the same way). The search
(`SlideSearch`) is one for both.

What it offers downstream (`RetrievalOutput.extras`):

    level_features   a `GridSource` over the level's and the query's features (`Context.feature_key`); the `tiles` source only
    window_scores    the score of EVERY window, `{(rotation, region, lattice): [rows, cols]}`: the whole
                     ranking, which a bench ranks the truth in without the top-k in the way
    tile_sims        the per-tile cosines, `{rotation: [(main, offset) per region]}`, each [H, W, R_q, C_q]; the exact read only

    fc    = FeatureCosine('dot')                                  # the features are unit, a unit is one cell, no move
    maps  = fc.match(fc.block(cells, 1), fc.kernels(units))       # [n, H, W]
    per   = window_tiles(maps, grid_offsets(R, C), 0, (Ho, Wo))   # [Ho, Wo, R, C]
    score = window_score(per, 'mean')                             # [Ho, Wo]

The norm of `FeatureCosine` is a strategy (`UNIT_NORMS`): a new one is one class and a decorator.

`SlidingWindowSimilarity` (the per-window cosine kernel) lives here, so the benches import the kernel from the place the retriever runs it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.backbones.CoaeEncoder import CoaeEncoder
from locascope.core.backbones.CoaeUsages import COAE_CELL_MAPS, CoaeCellMap
from locascope.core.config.ConfigIdentity import register
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.tiles.PatchingLib import FeaturesMap
from locascope.core.backbones.TileEncoder import CellGeometry, TileEncoder, TileEncoderConfig, encoder_config
from locascope.core.stage1_estimation.StageInterface import EstMppResult
from locascope.core.stage2_retrieval.Context import (LATTICES, GridSource, LevelFeatures, QueryFeatures, SlideLevels, WindowSearch,
                                                     encode_queries, encode_query, feature_key, query_array, top_candidates)
from locascope.core.stage2_retrieval.Retriever import EncoderPool, Extra, RetrievalOutput, Retriever, RetrieverConfig
from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet


# ── the window score ─────────────────────────────────────────────────────────
#
# A window is a query-sized block of reference tiles, and `FeatureCosine` gives
# the cosine of every query tile with the reference tile under it. The SCORE is
# how those `R_q x C_q` cosines become one number per window. It is a config
# field of the retriever (`score`), so two scores are two retrievers: two ids,
# two stage-2 entries.

#: Cosines of L2-normalised features live in [-1, 1] and log is undefined at or
#: below zero. Raising this floor pulls geomean towards the arithmetic mean,
#: because it stops the worst tile from dominating -- it is a parameter, not a
#: guard.
GEOMEAN_FLOOR: float = 1e-3


def _score_mean(per_tile: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Arithmetic mean over the query's tiles: strong tiles carry a window even
    when the rest disagree -- an OR. Reduced in the maps' own dtype."""
    return per_tile.mean(dim=(-2, -1))


def _score_min(per_tile: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The worst tile of the window: one tile that does not match sinks it -- an AND, the sharpest."""
    return per_tile.float().amin(dim=(-2, -1))


def _score_geomean(per_tile: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """`exp(mean(log(x)))`, each cosine floored at `GEOMEAN_FLOOR`: one tile
    near zero drags the window down however good the others are -- an AND.
    "Use AND instead of OR" and "multiply instead of add" are the same change;
    a linear combiner cannot be an AND."""
    floored: torch.Tensor = per_tile.float().clamp_min(GEOMEAN_FLOOR)
    return torch.exp(torch.log(floored).mean(dim=(-2, -1)))


def tile_weights(mean_sims: torch.Tensor) -> torch.Tensor:
    """The weight of each query tile from its mean similarity `mean_sims` ([R_q, C_q]) to the cells it is searched in: `clamp(1 - m, 0)`,
    summing to 1 -- a tile that looks like every cell (a high mean) tells windows apart the least and counts the least. All weights 0 (every
    tile at or above 1): equal weights."""
    w: torch.Tensor = (1.0 - mean_sims.float()).clamp(min=0.0)
    total: torch.Tensor = w.sum()
    return torch.where(total > 0, w / total.clamp(min=1e-12), torch.full_like(w, 1.0 / w.numel()))


def grid_tile_weights(q_grid: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """`tile_weights` of the query tiles `q_grid` [R_q, C_q, D] against `cells` [..., D] (unit vectors: the cosine of a tile with a cell is their
    dot). `m_i` is the tile's mean similarity to EVERY cell of `cells` -- the sheet (a region's lattice) searched, not the windows of one
    block -- and for unit vectors that mean is `q_i . mean(cells)`: no cosine map is made, and no block of the search changes it. No cell:
    equal weights."""
    rows, cols, dim = (int(n) for n in q_grid.shape)
    if cells.numel() == 0:
        return tile_weights(torch.zeros(rows, cols, device=q_grid.device))
    mean_cell: torch.Tensor = cells.reshape(-1, dim).mean(0, dtype=torch.float32).to(q_grid.device)
    return tile_weights((q_grid.reshape(-1, dim).float() @ mean_cell).reshape(rows, cols))


def _score_dmean(per_tile: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Weighted mean over the query's tiles, `weights` [R_q, C_q] from `tile_weights` (the caller makes them once per sheet, so every window of
    the sheet is scored with the same ones): a tile that is like every cell counts less than one that is not. Equal weights are `mean`."""
    if weights is None:
        raise ValueError("the score 'dmean' needs the tiles' weights (`tile_weights`, `grid_tile_weights`)")
    return (per_tile.float() * weights.to(per_tile.device)).sum(dim=(-2, -1))


#: Named window scores: `[..., R_q, C_q]` per-tile cosines (and the tiles' weights, which only the `WEIGHTED_SCORES` read) -> `[...]`, one per
#: window. A new score is one entry here and nothing else.
WINDOW_SCORES: Dict[str, Callable[..., torch.Tensor]] = {
    'mean': _score_mean,
    'geomean': _score_geomean,
    'min': _score_min,
    'dmean': _score_dmean,
}

#: The scores that read the tiles' weights: whoever scores with one makes them (`grid_tile_weights`) and hands them to `window_score`.
WEIGHTED_SCORES: Tuple[str, ...] = ('dmean',)


def window_score(per_tile: torch.Tensor, kind: str = 'mean', weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The score `kind` of every window of `per_tile` (`[..., R_q, C_q]`); `weights` ([R_q, C_q]) is read by `WEIGHTED_SCORES` only."""
    try:
        fn: Callable[..., torch.Tensor] = WINDOW_SCORES[kind]
    except KeyError:
        raise ValueError(f'no window score {kind!r}; the scores are '
                         f'{", ".join(WINDOW_SCORES)}') from None
    return fn(per_tile, weights)


# ── the cosine engine ────────────────────────────────────────────────────────

#: bytes the [H, W, units * t * t] dot products of one einsum may take (memory only: not identity)
CHUNK_BYTES: int = 2 * 2 ** 30


def box_sum(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The sum of every h x w window of x [b, H, W] (valid positions): [b, H - h + 1, W - w + 1]."""
    c: torch.Tensor = TF.pad(x.cumsum(1).cumsum(2), (1, 0, 1, 0))
    return c[:, h:, w:] - c[:, :-h, w:] - c[:, h:, :-w] + c[:, :-h, :-w]


@dataclass(frozen=True)
class FeatureBlock:
    """What `FeatureCosine.match` needs of a map block [H, W, C] for units of t x t cells, and does not depend on the query."""
    cells: torch.Tensor                  # [H, W, C] contiguous, on the device
    t:     int                           # the unit side it was prepared for
    norm:  Optional[torch.Tensor]        # [1, H - t + 1, W - t + 1] float32: the L2 norm of every t x t window over all channels ('block-cosine'); None ('dot')
    valid: Optional[torch.Tensor]        # the same shape, bool: norm > 1e-6 (a window nothing covers scores 0: no evidence); None ('dot')

    def nbytes(self) -> int:
        n: int = int(self.cells.numel()) * int(self.cells.element_size())
        if self.norm is not None:
            n += int(self.norm.numel()) * int(self.norm.element_size())
        if self.valid is not None:
            n += int(self.valid.numel())
        return n


@dataclass(frozen=True)
class UnitKernels:
    """A rotation's n units of t x t cells, as the rows `match` contracts the cells with."""
    q: torch.Tensor                      # [n * t * t, C], rows in (unit, a, b) order
    n: int
    t: int

    def forget(self, but: Tuple[int, int]) -> None:
        """Nothing is kept a block shape (`BlockMapProvider.query` objects have this)."""


class UnitNorm(Protocol):
    """How a unit and a window are normalised: the part of a cosine that differs between the encoders."""

    def block(self, cells: torch.Tensor, t: int) -> FeatureBlock:
        """The query-free half: cells [H, W, C] -> what `finish` needs of every t x t window."""

    def kernels(self, units: torch.Tensor) -> UnitKernels:
        """units [n, t, t, C] -> the rows `match` contracts with."""

    def finish(self, corr: torch.Tensor, block: FeatureBlock) -> torch.Tensor:
        """The summed dot products [n, Ho, Wo] -> the scores [n, Ho, Wo]."""


#: `norm` -> its strategy; a name is a key of this, not a branch
UNIT_NORMS: Dict[str, UnitNorm] = {}


def register_norm(name: str) -> Callable[[type], type]:
    """Class decorator: `UNIT_NORMS[name]` = an instance of the class."""
    def add(cls: type) -> type:
        UNIT_NORMS[name] = cls()
        return cls
    return add


@register_norm('dot')
class DotNorm:
    """The plain dot product (the features are unit already: an FM's pooling). No arithmetic besides the einsum."""

    def block(self, cells: torch.Tensor, t: int) -> FeatureBlock:
        return FeatureBlock(cells, t, None, None)

    def kernels(self, units: torch.Tensor) -> UnitKernels:
        n, t, _, c = units.shape
        return UnitKernels(units.reshape(n * t * t, c), int(n), int(t))

    def finish(self, corr: torch.Tensor, block: FeatureBlock) -> torch.Tensor:
        return corr


@register_norm('block-cosine')
class BlockCosineNorm:
    """The cosine of a unit's t x t x C cells as ONE vector with the window's (a CoAE `latent-map`; was cosine_block /
    CosineKernels / cosine_of). A window whose norm is <= 1e-6 scores 0 (no evidence)."""

    def block(self, cells: torch.Tensor, t: int) -> FeatureBlock:
        x: torch.Tensor = cells.float().contiguous()                                    # [H, W, C]
        norm: torch.Tensor = box_sum((x * x).sum(-1)[None].double(), t, t).clamp(min=0).sqrt().float()
        return FeatureBlock(x, t, norm, norm > 1e-6)

    def kernels(self, units: torch.Tensor) -> UnitKernels:
        u: torch.Tensor = units.float()
        u = u / u.flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None, None]
        n, t, _, c = u.shape
        return UnitKernels(u.reshape(n * t * t, c).contiguous(), int(n), int(t))

    def finish(self, corr: torch.Tensor, block: FeatureBlock) -> torch.Tensor:
        assert block.norm is not None and block.valid is not None
        return torch.where(block.valid, corr / block.norm.clamp(min=1e-6), torch.zeros_like(corr))


class FeatureCosine:
    """A map of cells against units of t x t cells (see the module docstring). `chunk_bytes` bounds the memory of one einsum
    (units are done in batches): it is not identity."""

    def __init__(self, norm: str, chunk_bytes: int = CHUNK_BYTES) -> None:
        try:
            self.norm: UnitNorm = UNIT_NORMS[norm]
        except KeyError:
            raise ValueError(f'no unit norm {norm!r}; the norms are {", ".join(UNIT_NORMS)}') from None
        self.name: str = norm
        self.chunk_bytes: int = int(chunk_bytes)

    def block(self, cells: torch.Tensor, t: int) -> FeatureBlock:
        return self.norm.block(cells, t)

    def kernels(self, units: torch.Tensor) -> UnitKernels:
        return self.norm.kernels(units)

    def match(self, block: FeatureBlock, kern: UnitKernels) -> torch.Tensor:
        """[n, H - t + 1, W - t + 1]: unit j's score with the window whose top-left is each cell."""
        if block.cells.is_cuda and block.cells.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('torch.backends.cuda.matmul.allow_tf32 is on: the cosines would keep 10 mantissa bits')
        big_h, big_w, _ = block.cells.shape
        t: int = kern.t
        assert t == block.t, (t, block.t)
        ho, wo = big_h - t + 1, big_w - t + 1
        per_unit: int = big_h * big_w * t * t * int(block.cells.element_size())
        nc: int = max(1, self.chunk_bytes // per_unit)
        parts: List[torch.Tensor] = []
        for i in range(0, kern.n, nc):
            q: torch.Tensor = kern.q[i * t * t:(i + nc) * t * t]
            dots: torch.Tensor = torch.einsum('hwc,kc->hwk', block.cells, q).reshape(big_h, big_w, -1, t, t)
            acc: torch.Tensor = dots[0:ho, 0:wo, :, 0, 0].clone()                       # (0, 0) first, then a-major: a fixed order
            for a in range(t):
                for b in range(t):
                    if a or b:
                        acc += dots[a:a + ho, b:b + wo, :, a, b]
            parts.append(acc.permute(2, 0, 1))
        return self.norm.finish(torch.cat(parts), block)


# ── the units in a window ────────────────────────────────────────────────────

def grid_offsets(rows: int, cols: int) -> np.ndarray:
    """[rows, cols, 2] (y, x) = (r, c): units side by side, one cell apart (slidewin's query tiles)."""
    return np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij'), -1)


def move_max(maps: torch.Tensor, move: int) -> torch.Tensor:
    """[n, H, W] -> the best within +-move cells of each (same shape; two separable max_pool2d). move 0 returns `maps` itself (a 1 x 1 max
    is the value; skipping it keeps half-precision CPU maps working)."""
    if move <= 0:
        return maps
    m: torch.Tensor = TF.max_pool2d(maps[:, None], kernel_size=(1, 2 * move + 1), stride=1, padding=(0, move))
    return TF.max_pool2d(m, kernel_size=(2 * move + 1, 1), stride=1, padding=(move, 0))[:, 0]


def window_tiles(maps: torch.Tensor, offsets: np.ndarray, move: int, out_hw: Tuple[int, int]) -> torch.Tensor:
    """[Ho, Wo, R, C]: window (i, k)'s unit (r, c) = the best of unit r * C + c within +-move of cell (i + y, k + x), (y, x) = offsets[r, c].
    maps' units are in (r, c) row-major order."""
    rows, cols = int(offsets.shape[0]), int(offsets.shape[1])
    ho, wo = out_hw
    assert int(maps.shape[0]) == rows * cols, (tuple(maps.shape), tuple(offsets.shape))
    moved: torch.Tensor = move_max(maps, move)
    # the units' slices are views; ONE stack copies them (a copy kernel per unit was the producer's launch bill, one per unit per map)
    units: List[torch.Tensor] = [moved[r * cols + c, move + int(offsets[r, c, 0]):move + int(offsets[r, c, 0]) + ho,
                                       move + int(offsets[r, c, 1]):move + int(offsets[r, c, 1]) + wo]
                                 for r in range(rows) for c in range(cols)]
    return torch.stack(units, dim=-1).reshape(ho, wo, rows, cols)


# ── the window kernel ─────────────────────────────────────────────────────────

def _sim_tensors_unfold(q_grid: torch.Tensor, wsi_grid: torch.Tensor) -> torch.Tensor:
    '''The original implementation, kept as the reference the fast one is
    measured against. Not called in production -- see `_sim_tensors` for why.'''
    R_q, C_q, _ = q_grid.shape
    R_w, C_w, _ = wsi_grid.shape
    if R_w < R_q or C_w < C_q:
        return torch.empty(0)
    wsi     = wsi_grid.permute(2, 0, 1)
    windows = wsi.unfold(1, R_q, 1).unfold(2, C_q, 1)        # [D, H_out, W_out, R_q, C_q]
    q       = q_grid.permute(2, 0, 1)
    return (windows * q[:, None, None, :, :]).sum(dim=0)      # [H_out, W_out, R_q, C_q]


#: the engine of a feature grid: the features are unit, a tile is one cell
SLIDEWIN_COSINE: FeatureCosine = FeatureCosine('dot')


def _sim_tensors(q_grid: torch.Tensor, wsi_grid: torch.Tensor) -> torch.Tensor:
    '''
    Core unfold similarity: [R_q, C_q, D] x [R_w, C_w, D] -> [H_out, W_out, R_q, C_q].
    The computation is `FeatureCosine` (norm 'dot', one cell a tile, no move).
    Returns empty tensor when wsi is smaller than query.

    out[h, w, r, c] = the cosine between query tile (r, c) and WSI tile
    (h + r, w + c). Which is a dot product over D, and D is contracted FIRST
    here -- that is the whole difference from `_sim_tensors_unfold`.

    That version writes `windows * q` before summing. `unfold` is a view and
    costs nothing, but the multiply materialises [D, H, W, R_q, C_q]: each WSI
    tile appears in up to R_q*C_q windows, and every copy still carries all D
    channels. On BRACS_1228 L0 region 0, 145x147 windows against a 4x5 query
    kernel, that is 2.62 GB for an output of 1.71 MB -- 1536x, and 7680x for
    the concatenated multi-slot descriptors bench_stage2_retriever builds.

    Contracting D first gives every (WSI tile, query tile) dot product once,
    which is R_w*C_w*R_q*C_q numbers -- 1.79 MB for the same case. The windows
    are then pure indexing: no arithmetic, R_q*C_q slice copies.

    NOT bit-identical. einsum dispatches to a matmul, whose reduction order
    differs from an elementwise multiply-then-sum; fp32 puts the gap around
    1e-7. On CUDA it also depends on `torch.backends.cuda.matmul.allow_tf32`,
    which nothing in this project sets: TF32 keeps 10 mantissa bits, so with it
    enabled the gap is ~1e-3 instead.
    '''
    R_q, C_q, _ = q_grid.shape
    R_w, C_w, _ = wsi_grid.shape
    if R_w < R_q or C_w < C_q:
        return torch.empty(0)
    H_out, W_out = R_w - R_q + 1, C_w - C_q + 1

    # [R_q * C_q, R_w, C_w]: every query tile against every WSI tile, once.
    maps: torch.Tensor = SLIDEWIN_COSINE.match(SLIDEWIN_COSINE.block(wsi_grid, 1),
                                               SLIDEWIN_COSINE.kernels(q_grid.reshape(R_q * C_q, 1, 1, -1)))
    # Window (h, w) puts query tile (r, c) over WSI tile (h+r, w+c), so one
    # query tile's whole heat map is a shifted view of its map.
    return window_tiles(maps, grid_offsets(R_q, C_q), 0, (H_out, W_out))


def _grid_sims(q_grid: torch.Tensor, wsi_main: torch.Tensor,
               wsi_ov: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    '''(main_sim, overlap_sim) of one query kernel against one region's two
    lattices, every grid already on the device the work runs on. What
    `SlidingWindowSimilarity` computes once its grids are built.'''
    main_sim = _sim_tensors(q_grid, wsi_main)
    overlap_sim = (_sim_tensors(q_grid, wsi_ov) if wsi_ov.numel() > 0
                   else torch.empty(0))
    return main_sim, overlap_sim


def SlidingWindowSimilarity(
    qFeatureMap: FeaturesMap,
    WsiFeatureMap: FeaturesMap,
    device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    '''
    Slide qFeatureMap (kernel) over WsiFeatureMap (input), computing per-patch cosine similarity.

    Features must be L2-normalized. Uses combinations 1+3: both searches use the main query
    kernel so scores are directly comparable across grids.

    Returns (main_sim, overlap_sim):
      main_sim    shape [H_out,   W_out,   R_q, C_q]  WSI main grid,    origin (region.x, region.y)
      overlap_sim shape [H_out-1, W_out-1, R_q, C_q]  WSI overlap grid, origin (region.x + tile/2*ds, ...)
                        (empty tensor when WSI has no overlap patches)
      H_out = R_wsi - R_q + 1,  W_out = C_wsi - C_q + 1

    `device` moves the three grids before the similarity runs, so the einsum and
    the window slicing happen there. None leaves them where the FeaturesMap put
    them. The retriever does not come through here: it keeps each level's two
    WSI grids, arranged once (`LevelFeatures.tensors`), and runs `SlideSearch`.
    '''
    q_grid  = qFeatureMap.main_feature_grid()       # fixed: always main query kernel
    wsi_main = WsiFeatureMap.main_feature_grid()
    wsi_ov  = WsiFeatureMap.overlap_feature_grid()

    if device is not None:
        q_grid   = q_grid.to(device)
        wsi_main = wsi_main.to(device)
        wsi_ov   = wsi_ov.to(device)
    return _grid_sims(q_grid, wsi_main, wsi_ov)


# ── the window score maps (the scores themselves: `WINDOW_SCORES`) ───────────


def window_score_maps(sim_maps: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], kind: str,
                      weights: Optional[Dict[Tuple[int, int, str], torch.Tensor]] = None
                      ) -> Dict[Tuple[int, int, str], torch.Tensor]:
    """`{(rotation, region, lattice): [rows, cols]}` the score of every window of the per-tile maps, in the
    order the list is made in (rotation, then region, main before offset). A region smaller than the query
    has no window and no entry. `weights` (`{(rotation, region, lattice): [R_q, C_q]}`, `grid_tile_weights` of
    each map's sheet) is what a score of `WEIGHTED_SCORES` reads; the others ignore it."""
    out: Dict[Tuple[int, int, str], torch.Tensor] = {}
    for rot, per_region in sim_maps.items():
        for ri, (main_sim, offset_sim) in enumerate(per_region):
            for lattice, hm in (('main', main_sim), ('offset', offset_sim)):
                if hm.numel():
                    out[(rot, ri, lattice)] = window_score(hm, kind, None if weights is None else weights[(rot, ri, lattice)])
    return out


# ── where a window's score sits on the lattice ───────────────────────────────

def check_edge(edge_px: int, move_px: int, h: int, w: int) -> None:
    """Raise when a query of h x w px is longer than `edge_px` supports (a window centred in a region box would leave the map).
    `edge_px` is the growth of this photo's boxes (`SlideLevels.edge_px`); 0 (the boxes as they are) is not checked."""
    need: int = max(h, w) // 2 + move_px
    if 0 < edge_px < need:
        raise ValueError(f'query {w}x{h}: edge_px {edge_px} < {need} (half its long side + move_px); '
                         f'a window centred in a region box would leave the map')


def centre_cells(extent: int, cell: int) -> int:
    """Cells from a window's top-left to the cell its score is kept at, along one axis: half the turned query's side (`extent` px).
    THE one formula: `SlideSearch.scores` writes with it and `PooledRead.read` reads with it."""
    return int(round(extent / 2 / cell))


def lattice_cells(starts: Sequence[int], lo: int, extent: int, cell: int) -> np.ndarray:
    """The score-map cells, along one axis, of the lattice windows whose top-lefts are `starts + lo` px from the region's origin, for
    a turned query `extent` px long on that axis. `starts + lo` are multiples of `cell` (the config holds tile_size to 2 * cell)."""
    return (np.asarray(starts, dtype=np.int64) + int(lo)) // int(cell) + centre_cells(extent, cell)


def tile_grid(oy: np.ndarray, ox: np.ndarray) -> np.ndarray:
    """[R, C, 2] the tiles' cell offsets (y, x) on their grid (listed row by row). ValueError when they are not a grid."""
    rows: int = len(np.unique(oy))
    cols: int = len(np.unique(ox))
    if rows * cols != len(oy):
        raise ValueError(f'{len(oy)} tiles are not a grid of {rows} rows x {cols} columns')
    return np.stack([oy, ox], -1).reshape(rows, cols, 2)


def tent(side: int, step: int) -> torch.Tensor:
    """float32 [side]: 1 - |a - (side - 1) / 2| / step. ValueError when a weight is <= 0. (7, 4): .25 .5 .75 1 .75 .5 .25; two tiles a step
    apart sum to 1."""
    a: torch.Tensor = torch.arange(side, dtype=torch.float32)
    w: torch.Tensor = 1.0 - (a - (side - 1) / 2).abs() / step
    if bool((w <= 0).any()):
        raise ValueError(f'tent({side}, {step}): a weight is <= 0 (the side must be less than 2 * step + 1)')
    return w


#: how tiles that overlap are merged into one cell of a map
MERGES: Dict[str, Callable[[int, int], torch.Tensor]] = {'tent': tent}


def stitch(lat: torch.Tensor, gy: torch.Tensor, gx: torch.Tensor, profile: torch.Tensor, step: int, shape: Tuple[int, int]) -> torch.Tensor:
    """lat float32 [n, s, s, L] (row, column, channel) of the tiles at lattice (gy, gx) int64 -> [L, shape[0], shape[1]] float32:
    cell (step * gy + a, step * gx + b) is the weighted mean of the tiles that cover it, 0 where none does."""
    n, s, _, dim = lat.shape
    cells: torch.Tensor = lat.new_zeros(shape[0], shape[1], dim)
    wsum: torch.Tensor = lat.new_zeros(shape[0], shape[1])
    for a in range(s):
        for b in range(s):                                    # within one (a, b) no two tiles write one cell
            w: torch.Tensor = profile[a] * profile[b]
            cells.index_put_((step * gy + a, step * gx + b), w * lat[:, a, b], accumulate=True)
            wsum.index_put_((step * gy + a, step * gx + b), w.expand(n), accumulate=True)
    cells = torch.where(wsum[..., None] > 0, cells / wsum.clamp(min=1e-12)[..., None], torch.zeros_like(cells))
    return cells.permute(2, 0, 1).contiguous()


def _sibling(slide: SafeSlide) -> SafeSlide:
    """A read thread's own handle on the slide's file (`SafeSlide.sibling`: a failed read replaces its handle, which must not be one
    another thread is reading)."""
    return slide.sibling()


# ── the cells: one source per kind of geometry ───────────────────────────────

@dataclass(frozen=True)
class SearchLayout:
    """How the search lays the query and the regions on the cells: the search's own settings, not the encoder's."""
    query_stride: int       # px between the query's tiles, the grid centred on the photo; 0: the query's own tile grid (the tile itself a step)
    expand_edge: bool       # each region box grown by the photo's short side, rounded up to the lattice tile (Context.photo_edge); False: the box as it is
    read_px: int            # px of the block a region is read and made a map in (memory only)
    block_px: int           # px of the block a region's map is searched in; 0: the whole map at once, in blocks only when its memory would not fit the device
    cache_gb: float         # GPU memory the searched blocks may be kept in (memory only)


@dataclass
class QueryCells:
    """A turned query as the search reads it: the tiles' kernels (the source's `query`), their cell offsets [R, C, 2] (y, x),
    the turned query's (h, w) px."""
    kernels: Any
    offsets: np.ndarray
    hw: Tuple[int, int]


class CellSource(Protocol):
    """Where the cells of a level and of a query come from."""
    geometry: CellGeometry
    device: torch.device
    model: Optional[Any]                                          # what IdentifiedBuild.weights_id hashes (None: no network)
    level_encodes: Dict[int, Tuple[float, int]]                   # {level: (seconds, cells made)} since `build`
    levels: Optional[SlideLevels]
    memory_bytes: int                                             # device memory one searched block may take; 0: the source is never blocked

    def build(self, wsi: Any, mask: Any) -> None:
        """Bind a slide: make `levels`."""

    def prepare(self, level: int) -> None:
        """Make the level's sheets, once a slide."""

    def sheets(self, level: int) -> List[List[Optional[torch.Tensor]]]:
        """Per region, per sheet (the geometry's `sheets` order)."""

    def begin(self, query: Any) -> None:
        """A new query: the slide's frame fitted to it (`SlideLevels.fit_photo`); what was kept for a frame of another growth is dropped."""

    def encode_ahead(self, queries: Sequence[Any]) -> None:
        """Make the cells of `queries` together, before their searches ask for them one by one (a source that has nothing to share does nothing)."""

    def query(self, query: Any, rotation: int) -> QueryCells:
        """The query turned by `rotation`."""

    def block(self, sheet: torch.Tensor, by: int, bx: int, blk: int, key: Optional[Tuple[int, int, int]]) -> Any:
        """The query-free half of the block (by, bx) of `sheet`, `blk` cells a side."""

    def block_cost(self, sheet: torch.Tensor, blk: int) -> int:
        """Bytes of device memory the search of a block of `blk` cells a side takes."""

    def match(self, block: Any, kernels: Any) -> torch.Tensor:
        """[n, H - t + 1, W - t + 1] float32."""

    def shape(self, sheet: torch.Tensor) -> Tuple[int, int]:
        """(rows, cols) of a sheet in cells."""

    def tile_weights(self, sheet: torch.Tensor, qc: QueryCells) -> torch.Tensor:
        """[R_q, C_q] the weights of the query's tiles for a score of `WEIGHTED_SCORES`, from the whole sheet (`grid_tile_weights`)."""

    def offers(self) -> Dict[str, Extra]:
        """What the last searched query offers downstream."""

    def map_tensors(self) -> List[torch.Tensor]:
        """The maps kept for the slide, every level made (`Retriever.map_tensors`)."""

    def map_formula_bytes(self) -> int:
        """Their bytes from the regions' grids, the width of a cell and the bytes of a value (`Retriever.map_formula_bytes`)."""


class TileCells:
    """One vector a lattice tile: the level encoded by `WindowSearch` (`encode_level`, the feature store), the query by `encode_query` (all 4
    rotations: rerankers and WinEmbed read them). A sheet is a lattice's `[rows, cols, D]` as it is: main, then offset."""

    memory_bytes: int = 0                                         # a sheet is one block

    def __init__(self, encoder_cfg: TileEncoderConfig, tile_size: int, overlap: bool, device: torch.device, encoders: EncoderPool,
                 read_workers: int, feature_store: Optional[Any], expand_edge: bool = False) -> None:
        self.encoder_cfg: TileEncoderConfig = encoder_cfg
        self.tile_size: int = int(tile_size)
        self.overlap: bool = bool(overlap)
        self.device: torch.device = device
        self.encoders: EncoderPool = encoders
        self.geometry: CellGeometry = encoder_cfg.cell_geometry(tile_size, overlap)
        self.cosine: FeatureCosine = FeatureCosine(self.geometry.norm)
        self._encoder: Optional[TileEncoder] = None
        #: the slide, its levels, their features (`Context.WindowSearch`)
        self.search: WindowSearch = WindowSearch(lambda: self.encoder, tile_size, overlap, device, read_workers, feature_store,
                                                 expand_edge=expand_edge)
        self._level: Optional[LevelFeatures] = None
        self._qf: Optional[QueryFeatures] = None
        #: queries encoded ahead (`encode_ahead`), by `id` of the query object, with the query itself so the id stays its own
        self._ahead: Dict[int, Tuple[Any, QueryFeatures]] = {}
        #: every level made since `build`: `WindowSearch` keeps them all for the slide, and so does the map this reports
        self._held: Dict[int, LevelFeatures] = {}

    @property
    def encoder(self) -> TileEncoder:
        """The tile encoder, from the pool on first use (loaded once per trunk)."""
        if self._encoder is None:
            enc: TileEncoder = self.encoders.get(self.encoder_cfg)
            enc.check_tile(self.tile_size)
            self._encoder = enc
        return self._encoder

    @property
    def model(self) -> torch.nn.Module:
        return self.encoder.model

    @property
    def levels(self) -> Optional[SlideLevels]:
        return self.search.levels

    @property
    def level_encodes(self) -> Dict[int, Tuple[float, int]]:
        return self.search.level_encodes

    def build(self, wsi: Any, mask: Any) -> None:
        self.search.build(wsi, mask)
        self._level = None
        self._qf = None
        self._ahead = {}
        self._held = {}

    def prepare(self, level: int) -> None:
        self._level = self.search.level_features(level)
        self._held[int(level)] = self._level

    def map_tensors(self) -> List[torch.Tensor]:
        """The `[rows, cols, D]` main and offset feature grids of every level made."""
        return [t for lf in self._held.values() for pair in lf.tensors for t in pair]

    def map_formula_bytes(self) -> int:
        """Per level, per region: (main cells + offset cells) x D x bytes of a feature, the cells from the grid, D and the dtype from the features."""
        total: int = 0
        for lf in self._held.values():
            held: List[torch.Tensor] = [fm.features for fm in lf.features]
            if not held:
                continue
            cells: int = sum(int(g.grid_rows) * int(g.grid_cols) + int(g.overlap_rows) * int(g.overlap_cols) for g in lf.grids)
            total += cells * int(lf.features.feat_dim) * int(held[0].element_size())
        return total

    def sheets(self, level: int) -> List[List[Optional[torch.Tensor]]]:
        assert self._level is not None
        return [[main, offset][:len(self.geometry.sheets)] for main, offset in self._level.tensors]

    def begin(self, query: Any) -> None:
        if self.search.fit_photo(query):
            self._held = {}
            self._level = None
        self._qf = None                                           # `_ahead` stays: it is for the queries that come

    def encode_ahead(self, queries: Sequence[Any]) -> None:
        """Encode `queries` together (`encode_queries`); `query` takes each one's features when its search asks for it."""
        for q, qf in zip(queries, encode_queries(queries, self.encoder, self.tile_size, self.overlap)):
            self._ahead[id(q)] = (q, qf)

    def query(self, query: Any, rotation: int) -> QueryCells:
        if self._qf is None:
            ahead: Optional[Tuple[Any, QueryFeatures]] = self._ahead.pop(id(query), None)
            self._qf = ahead[1] if ahead is not None and ahead[0] is query else encode_query(query, self.encoder, self.tile_size, self.overlap)
        g: torch.Tensor = self._qf.features[rotation].main_feature_grid()
        rows, cols = int(g.shape[0]), int(g.shape[1])
        img: np.ndarray = self._qf.containers[rotation].img
        return QueryCells(self.cosine.kernels(g.reshape(rows * cols, 1, 1, -1)), grid_offsets(rows, cols), (int(img.shape[0]), int(img.shape[1])))

    def block(self, sheet: torch.Tensor, by: int, bx: int, blk: int, key: Optional[Tuple[int, int, int]]) -> FeatureBlock:
        return self.cosine.block(sheet, 1)                       # the whole sheet, no slice, no copy

    def block_cost(self, sheet: torch.Tensor, blk: int) -> int:
        return 0

    def match(self, block: FeatureBlock, kernels: UnitKernels) -> torch.Tensor:
        return self.cosine.match(block, kernels)

    def shape(self, sheet: torch.Tensor) -> Tuple[int, int]:
        return int(sheet.shape[0]), int(sheet.shape[1])          # 0 rows for an empty offset sheet

    def tile_weights(self, sheet: torch.Tensor, qc: QueryCells) -> torch.Tensor:
        if self.geometry.norm != 'dot':
            raise ValueError(f'tile weights are the unit vectors\' mean similarity: the norm is {self.geometry.norm!r}, not \'dot\'')
        rows, cols = int(qc.offsets.shape[0]), int(qc.offsets.shape[1])
        return grid_tile_weights(qc.kernels.q.reshape(rows, cols, -1), sheet)

    def offers(self) -> Dict[str, Extra]:
        assert self._level is not None and self._qf is not None and self.search.levels is not None
        key: Tuple[Any, ...] = feature_key(self.encoder.cfg, self.tile_size, self.overlap, int(self.search.levels.edge_px))
        return {'level_features': Extra('level_features', key, GridSource(self._level, self._qf, self.encoder.feature_pooling))}


class BlockMapProvider(Protocol):
    """What differs between the maps a `BlockMapCells` holds: how a block of pixels and a query tile become a map, and how a tile's map is held
    against a block of a region's. Everything else of the search is the source's and the search's."""
    margin_px: int            # level px read round a block's core before its map is made
    step_px: int              # a block's core is a multiple of this many px
    tile_cells: int           # the side of a query tile's map, in cells
    dtype: torch.dtype        # what a region's map is kept in on the host
    channels: int             # C of a region's map [C, Hc, Wc], from the provider's settings
    model: Optional[Any]      # what IdentifiedBuild.weights_id hashes (None: no network)

    def block_map(self, rgb: np.ndarray) -> torch.Tensor:
        """RGB [h, w, 3] -> [C, h // cell, w // cell] on the device."""

    def tile_maps(self, img: np.ndarray, tl: np.ndarray) -> torch.Tensor:
        """The turned query and its tiles' top-lefts (y, x) -> [n, C, t, t]."""

    def query(self, tiles: torch.Tensor) -> Any:
        """What `match` takes of a rotation's tiles; it has `forget(but)`."""

    def block(self, sub: torch.Tensor) -> Any:
        """The query-free half of a region block [C, H, W]; it has `nbytes()`."""

    def match(self, block: Any, query: Any) -> torch.Tensor:
        """[n, H - t + 1, W - t + 1] float32."""


class BlockMapCells:
    """A map made from the level's pixels in blocks: each tissue region's box (grown by the photo's short side when `layout.expand_edge`) read in blocks of `layout.read_px` and
    made a map by the provider (made once a level and kept on the host), the query's tiles every `layout.query_stride` px, the grid centred on the
    photo. One sheet a region. `block` keeps what the provider makes of a region block on the device while `layout.cache_gb` lasts."""

    def __init__(self, geometry: CellGeometry, layout: SearchLayout, make: Callable[[], BlockMapProvider], device: torch.device,
                 read_workers: int, tile_size: int, overlap: bool) -> None:
        self.geometry: CellGeometry = geometry
        self.layout: SearchLayout = layout
        self.device: torch.device = device
        self.read_workers: int = int(read_workers)
        self.tile_size: int = int(tile_size)
        self.overlap: bool = bool(overlap)
        self._make: Callable[[], BlockMapProvider] = make
        self._provider: Optional[BlockMapProvider] = None
        self.levels: Optional[SlideLevels] = None
        self.reader: Optional[SlideReader] = None
        self.maps: Dict[int, List[Optional[torch.Tensor]]] = {}                       # level -> per region its map [C, Hc, Wc] (cpu)
        self.spectra: Dict[Tuple[int, int, int, int, int], Any] = {}                   # (level, region, by, bx, blk) -> the provider's block, on self.device
        self.spectra_bytes: int = 0
        self.spectra_budget: int = int(layout.cache_gb * 2 ** 30)
        self.spectra_hits: int = 0                                                       # blocks taken from the cache
        self.spectra_skipped: int = 0                                                    # blocks made and not kept: the budget was full
        self.memory_bytes: int = 0
        self.level_encodes: Dict[int, Tuple[float, int]] = {}

    @property
    def provider(self) -> BlockMapProvider:
        """The map provider, built on first use: naming a stage loads nothing."""
        if self._provider is None:
            self._provider = self._make()
        return self._provider

    @property
    def model(self) -> Any:
        """What IdentifiedBuild.weights_id hashes: the provider's (the network's FM; None for a map of the pixels)."""
        return self.provider.model

    def build(self, wsi: Any, mask: Any) -> None:
        self.levels = SlideLevels(wsi, mask, self.tile_size, self.overlap, self.layout.expand_edge)
        self.reader = SlideReader(wsi)
        self.maps = {}
        self.spectra = {}
        self.spectra_bytes = 0
        self.spectra_hits = 0
        self.spectra_skipped = 0
        self.level_encodes = {}
        self.spectra_budget = int(self.layout.cache_gb * 2 ** 30)
        self.memory_bytes = 0
        dev: torch.device = torch.device(self.device)
        if dev.type == 'cuda':                                   # mem_get_info wants an index ('cuda' alone has none)
            index: int = torch.cuda.current_device() if dev.index is None else int(dev.index)
            free: int = int(torch.cuda.mem_get_info(index)[0])
            self.spectra_budget = min(self.spectra_budget, free // 2)
            self.memory_bytes = free // 2

    # ── the level's maps, made once ─────────────────────────────────────────
    def prepare(self, level: int) -> None:
        if level in self.maps:
            return
        assert self.levels is not None and self.reader is not None
        started: float = time.perf_counter()
        cell: int = self.geometry.cell_px
        ds: float = self.levels.ds(level)
        grids = self.levels.geometry(level)[1]
        provider: BlockMapProvider = self.provider
        margin: int = provider.margin_px                                                 # read round a block: the map's support
        step: int = (self.layout.read_px - 2 * margin) // provider.step_px * provider.step_px
        made: List[Optional[torch.Tensor]] = [None] * len(grids)
        sizes: List[Tuple[int, int]] = [(int(g.height) // cell, int(g.width) // cell) for g in grids]       # per region (hc, wc)
        jobs: List[Tuple[int, int, int, int, int, int, int]] = []                       # (ri, y0, x0, ry0, rx0, ry1, rx1), in the order made
        for ri in range(len(grids)):
            hc, wc = sizes[ri]
            if hc < 1 or wc < 1:
                continue
            for y0 in range(0, hc * cell, step):
                for x0 in range(0, wc * cell, step):
                    ry0, rx0 = max(0, y0 - margin), max(0, x0 - margin)
                    ry1, rx1 = min(hc * cell, y0 + step + margin), min(wc * cell, x0 + step + margin)
                    jobs.append((ri, y0, x0, ry0, rx0, ry1, rx1))

        local: threading.local = threading.local()
        siblings: List[SafeSlide] = []                                                   # list.append is thread-safe

        def read(job: Tuple[int, int, int, int, int, int, int]) -> Optional[np.ndarray]:
            if not hasattr(local, 'reader'):
                s: SafeSlide = _sibling(self.reader.slide)
                siblings.append(s)
                local.reader = SlideReader(s, resize=self.reader.resize)
            ri, _, _, ry0, rx0, ry1, rx1 = job
            return local.reader.read(*grids[ri].local_to_l0(rx0, ry0), ReadSpec(rx1 - rx0, ry1 - ry0), ds, level=level)

        workers: int = max(1, self.read_workers)
        ahead: int = 2 * workers                                                         # blocks read before the map takes them
        pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=workers)
        try:
            pending: deque[Future] = deque()
            nxt: int = 0
            for job in jobs:                                                             # the results are taken in the order of `jobs`
                while nxt < len(jobs) and len(pending) < ahead:
                    pending.append(pool.submit(read, jobs[nxt]))
                    nxt += 1
                rgb: Optional[np.ndarray] = pending.popleft().result()
                if rgb is None:
                    continue
                ri, y0, x0, ry0, rx0, _, _ = job
                hc, wc = sizes[ri]
                m: torch.Tensor = provider.block_map(rgb)
                full: Optional[torch.Tensor] = made[ri]
                if full is None:
                    full = torch.zeros(m.shape[0], hc, wc, dtype=provider.dtype)
                    made[ri] = full
                oy, ox = (y0 - ry0) // cell, (x0 - rx0) // cell
                ny, nx = min(step // cell, hc - y0 // cell, m.shape[1] - oy), min(step // cell, wc - x0 // cell, m.shape[2] - ox)
                full[:, y0 // cell:y0 // cell + ny, x0 // cell:x0 // cell + nx] = m[:, oy:oy + ny, ox:ox + nx].to(provider.dtype).cpu()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for s in siblings:
                self.reader.slide.reopens += s.reopens
                self.reader.slide.holes.extend(s.holes)
                s.close()
        self.maps[level] = made
        self.level_encodes[level] = (time.perf_counter() - started, sum(int(m.shape[1]) * int(m.shape[2]) for m in made if m is not None))

    def sheets(self, level: int) -> List[List[Optional[torch.Tensor]]]:
        return [[m] for m in self.maps[level]]

    def map_tensors(self) -> List[torch.Tensor]:
        """The region maps `[C, Hc, Wc]` of every level made (on the host; the blocks' spectra are a cache of the search, not the map)."""
        return [m for made in self.maps.values() for m in made if m is not None]

    def map_formula_bytes(self) -> int:
        """Per level, per region with at least one cell: C x (height // cell) x (width // cell) x bytes of the map's dtype."""
        cell: int = self.geometry.cell_px
        total: int = 0
        for level in self.maps:
            assert self.levels is not None
            for g in self.levels.geometry(level)[1]:
                hc, wc = int(g.height) // cell, int(g.width) // cell
                if hc >= 1 and wc >= 1:
                    total += self.provider.channels * hc * wc * torch.empty((), dtype=self.provider.dtype).element_size()
        return total

    def begin(self, query: Any) -> None:
        """The slide's frame fitted to the photo (`SlideLevels.fit_photo`): a frame of another growth drops the maps and the kept blocks. Nothing
        is kept of the query itself: its tiles are made for every rotation as asked."""
        assert self.levels is not None
        if self.levels.fit_photo(query):
            self.maps = {}
            self.spectra = {}
            self.spectra_bytes = 0

    def encode_ahead(self, queries: Sequence[Any]) -> None:
        """Nothing to share between queries."""

    # ── one query ────────────────────────────────────────────────────────────
    def query(self, query: Any, rotation: int) -> QueryCells:
        """The query turned by `rotation` (np.rot90, as every retriever turns it): its tiles' kernels (`BlockMapProvider.query` of their maps),
        their cell offsets and the turned query's (h, w)."""
        geo: CellGeometry = self.geometry
        qt: int = geo.tile_cells * geo.cell_px
        arr: np.ndarray = query_array(query)
        img: np.ndarray = arr if rotation == 0 else np.rot90(arr, k=rotation // 90)
        h, w = int(img.shape[0]), int(img.shape[1])
        ys: np.ndarray = np.arange(0, h - qt + 1, self.layout.query_stride)
        xs: np.ndarray = np.arange(0, w - qt + 1, self.layout.query_stride)
        ys, xs = ys + (h - qt - ys[-1]) // 2, xs + (w - qt - xs[-1]) // 2
        tl: np.ndarray = np.array([(int(y), int(x)) for y in ys for x in xs])
        maps: torch.Tensor = self.provider.tile_maps(img, tl)
        oy: np.ndarray = np.round(tl[:, 0] / geo.cell_px).astype(int)
        ox: np.ndarray = np.round(tl[:, 1] / geo.cell_px).astype(int)
        return QueryCells(self.provider.query(maps), tile_grid(oy, ox), (h, w))

    def block(self, sheet: torch.Tensor, by: int, bx: int, blk: int, key: Optional[Tuple[int, int, int]]) -> Any:
        """The provider's block (`BlockMapProvider.block`: the spectrum of a phase map, the cells and norms of a latent map) of block (by, bx) of
        a region map. `key` = (level, region index, sheet) keeps it for the slide's other queries while the budget lasts; None keeps nothing.
        A block that is the whole map is kept under one key whatever `blk` the query asked."""
        whole: bool = by == 0 and bx == 0 and blk >= max(int(sheet.shape[1]), int(sheet.shape[2]))
        full: Optional[Tuple[int, int, int, int, int]] = None if key is None else (key[0], key[1], by, bx, -1 if whole else blk)
        if full is not None and full in self.spectra:
            self.spectra_hits += 1
            return self.spectra[full]
        sub: torch.Tensor = sheet[:, by:by + blk, bx:bx + blk].to(self.device).float()
        rs: Any = self.provider.block(sub)
        if full is not None:
            if self.spectra_bytes + rs.nbytes() <= self.spectra_budget:
                self.spectra[full] = rs
                self.spectra_bytes += rs.nbytes()
            else:
                self.spectra_skipped += 1
        return rs

    def block_cost(self, sheet: torch.Tensor, blk: int) -> int:
        """What searching a block of `blk` cells a side takes of the device: the block as float32 and its prepared copy, the norms, and one einsum."""
        c: int = int(sheet.shape[0])
        side: int = min(blk, max(int(sheet.shape[1]), int(sheet.shape[2])))
        return 2 * c * side * side * 4 + 16 * side * side + CHUNK_BYTES

    def match(self, block: Any, kernels: Any) -> torch.Tensor:
        return self.provider.match(block, kernels)

    def shape(self, sheet: torch.Tensor) -> Tuple[int, int]:
        return int(sheet.shape[1]), int(sheet.shape[2])

    def tile_weights(self, sheet: torch.Tensor, qc: QueryCells) -> torch.Tensor:
        raise ValueError(f'no tile weights for a map of cells ({self.geometry.kind!r}): the scores of {WEIGHTED_SCORES} need one vector a tile')

    def offers(self) -> Dict[str, Extra]:
        return {}


class CoaeLatentMap:
    """The map of a CoAE checkpoint's latent: the cells of every tile of the region's `grid_stride` px grid, stitched (`stitch`) on `cell_px` px cells;
    a tile held against a region by the cosine of all its cells (`FeatureCosine`, the usage's norm)."""

    def __init__(self, encoder: CoaeEncoder, usage: CoaeCellMap, geometry: CellGeometry, device: torch.device) -> None:
        net: Any = encoder.net
        side: int = int(net.latent_side)
        if int(net.field_px) != side * geometry.cell_px:
            raise ValueError(f'the checkpoint\'s latent cell is {int(net.field_px) / side} px and the geometry says {geometry.cell_px}')
        if geometry.tile_cells != side:
            raise ValueError(f'the geometry\'s tile is {geometry.tile_cells} cells and the checkpoint\'s latent side is {side}')
        encoder.check_tile(geometry.tile_cells * geometry.cell_px)
        self.enc: CoaeEncoder = encoder                                                   # `cells`: the usage's part of the network
        self.device: torch.device = device
        self.dim: int = int(net.cfg.model.latent_dim)
        self.channels: int = self.dim
        self.step: int = usage.grid_stride // geometry.cell_px
        self.profile: torch.Tensor = MERGES[usage.merge](side, self.step).to(device)
        self.tile_cells: int = side
        self.cell: int = geometry.cell_px
        self.tile: int = geometry.tile_cells * geometry.cell_px
        self.margin_px: int = self.tile
        self.step_px: int = usage.grid_stride
        self.dtype: torch.dtype = torch.float32
        self.model: Optional[Any] = encoder.model
        self.cosine: FeatureCosine = FeatureCosine(usage.norm)                              # a tile is one vector of all its cells

    def block_map(self, rgb: np.ndarray) -> torch.Tensor:
        t: torch.Tensor = torch.as_tensor(np.ascontiguousarray(rgb), device=self.device)                # [h, w, 3] uint8
        h, w = int(t.shape[0]), int(t.shape[1])
        tile, stride = self.tile, self.step_px
        shape: Tuple[int, int] = (h // self.cell, w // self.cell)
        if h < tile or w < tile:                                                                        # no tile fits: nothing covers
            return torch.zeros(self.dim, shape[0], shape[1], device=self.device)
        tiles: torch.Tensor = t.unfold(0, tile, stride).unfold(1, tile, stride)                         # [ny, nx, 3, T, T]: the tile at (stride * gy, stride * gx)
        ny, nx = int(tiles.shape[0]), int(tiles.shape[1])
        lat: torch.Tensor = self.enc.cells(tiles.permute(0, 1, 3, 4, 2).reshape(ny * nx, tile, tile, 3))   # [ny * nx, s, s, L] float32
        gy, gx = (g.flatten() for g in torch.meshgrid(torch.arange(ny, device=self.device), torch.arange(nx, device=self.device), indexing='ij'))
        return stitch(lat, gy, gx, self.profile, self.step, shape)

    def tile_maps(self, img: np.ndarray, tl: np.ndarray) -> torch.Tensor:
        tile: int = self.tile
        return self.enc.cells(np.stack([img[y:y + tile, x:x + tile] for y, x in tl])).permute(0, 3, 1, 2).contiguous()     # [n, L, s, s]

    def query(self, tiles: torch.Tensor) -> UnitKernels:
        return self.cosine.kernels(tiles.permute(0, 2, 3, 1))                                         # [n, L, s, s] -> units [n, s, s, L]

    def block(self, sub: torch.Tensor) -> FeatureBlock:
        return self.cosine.block(sub.permute(1, 2, 0), self.tile_cells)                               # [L, H, W] -> cells [H, W, L]

    def match(self, block: FeatureBlock, query: UnitKernels) -> torch.Tensor:
        return self.cosine.match(block, query)


#: px of the block a latent map is read and made in, and the GPU memory its searched blocks may be kept in (memory only: not identity)
MAP_READ_PX: int = 8192
MAP_CACHE_GB: float = 64.0


def _tile_cells(cfg: 'RetrieverSlidingWinSimRotConfig', device: torch.device, encoders: EncoderPool, read_workers: int,
                feature_store: Optional[Any]) -> CellSource:
    return TileCells(cfg.encoder, cfg.tile_size, cfg.overlap, device, encoders, read_workers, feature_store, cfg.expand_edge)


def _latent_cells(cfg: 'RetrieverSlidingWinSimRotConfig', device: torch.device, encoders: EncoderPool, read_workers: int,
                  feature_store: Optional[Any]) -> CellSource:
    geo: CellGeometry = cfg.encoder.cell_geometry(cfg.tile_size, cfg.overlap)
    usage: CoaeCellMap = COAE_CELL_MAPS[cfg.encoder.pooling]
    # feature_store: not used (a map is not a lattice of vectors)
    return BlockMapCells(geo, cfg.layout(), lambda: CoaeLatentMap(encoders.get(cfg.encoder), usage, geo, device), device, read_workers,
                         cfg.tile_size, cfg.overlap)


#: `CellGeometry.kind` -> the source that makes the cells (a name is a key of this, not a branch). Only a CoAE usage gives `block-map` so far;
#: when another encoder does, `_latent_cells` asks the encoder for its provider and this table does not change.
CELL_SOURCES: Dict[str, Callable[..., CellSource]] = {'tiles': _tile_cells, 'block-map': _latent_cells}


# ── reading a window's score onto the slide's lattice ────────────────────────

@dataclass(frozen=True)
class PooledCandidate(Candidate):
    """A lattice window and the shift (dx, dy) level px that puts its origin on the top-left of the turned query where the tiles found it
    (within half a tile). The origin is the turned query's top-left, as every retriever's is."""
    shift: Tuple[int, int] = (0, 0)

    def shift_px(self) -> Tuple[int, int]:
        return (int(self.shift[0]), int(self.shift[1]))

    def extra(self) -> Dict[str, Any]:
        return dict(dx=int(self.shift[0]), dy=int(self.shift[1]))


class ExactRead:
    """The sheets ARE the lattices (the cell is the tile): sheet s is lattice `LATTICES[s]`, a window's score is its cell's, read as it is and kept
    on the device; a plain `Candidate`; the per-tile maps are kept (the `tile_sims` table).

    Why two reads and not one: where a score sits (the window's top-left cell, or its centre cell), whether the ranking runs on the GPU or the
    CPU (`torch.topk` picks another of two equal scores there) and the class of the candidate all differ, and one formula for both would move
    the answer of one of them."""

    tables: Tuple[str, ...] = ('tile_sims',)
    keep_finite: bool = False
    keep_tiles: bool = True

    def anchor(self, hw: Tuple[int, int], cell: int) -> Tuple[int, int]:
        """Cells from a window's top-left to the cell its score is written at: none."""
        return 0, 0

    def read(self, out_by_sheet: Dict[int, torch.Tensor], g: Any, rows_q: int, cols_q: int, hw: Tuple[int, int], geo: CellGeometry,
             tile_size: int, overlap: bool) -> Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]]:
        found: Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]] = {}
        for s, lattice in enumerate(LATTICES[:len(geo.sheets)]):
            if s not in out_by_sheet:
                continue
            n_r, n_c = g.lattice_dims(lattice)
            n_r, n_c = n_r - rows_q + 1, n_c - cols_q + 1
            if n_r < 1 or n_c < 1:
                continue
            found[lattice] = (out_by_sheet[s][:n_r, :n_c], None)
        return found

    def candidate(self, shifts: Dict[Tuple[int, int, str], np.ndarray], region: int, lattice: str, row: int, col: int, rotation: int,
                  score: float) -> Candidate:
        return Candidate(region, lattice, row, col, rotation, score)


class PooledRead:
    """The cells are finer than half a lattice step: every lattice window takes the best window score within half a tile of its centre and the
    shift to it; one sheet read by both lattices; on the CPU; `PooledCandidate`; windows that never fit (-inf) are not candidates. The dense
    +-half pooling runs on the GPU (on the CPU it is 73 % of stage 2: ExpProfilePhaseTiles)."""

    tables: Tuple[str, ...] = ()
    keep_finite: bool = True
    keep_tiles: bool = False

    def anchor(self, hw: Tuple[int, int], cell: int) -> Tuple[int, int]:
        """A window's score sits at the cell of its centre."""
        return centre_cells(hw[0], cell), centre_cells(hw[1], cell)

    def read(self, out_by_sheet: Dict[int, torch.Tensor], g: Any, rows_q: int, cols_q: int, hw: Tuple[int, int], geo: CellGeometry,
             tile_size: int, overlap: bool) -> Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]]:
        found: Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]] = {}
        if 0 not in out_by_sheet:
            return found
        score: torch.Tensor = out_by_sheet[0]                                              # on the device
        cell: int = geo.cell_px
        half: int = tile_size // 2 // cell                                                 # half a lattice step, in cells
        pooled, idx = TF.max_pool2d(score[None, None], kernel_size=2 * half + 1, stride=1, padding=half, return_indices=True)
        pooled, idx = pooled[0, 0], idx[0, 0]
        wc: int = score.shape[1]
        for lattice in (('main', 'offset') if overlap else ('main',)):
            n_r, n_c = g.lattice_dims(lattice)
            n_r, n_c = n_r - rows_q + 1, n_c - cols_q + 1
            if n_r < 1 or n_c < 1:
                continue
            lo: int = g._half(lattice)
            yi: np.ndarray = np.clip(lattice_cells(g._main_row_starts[:n_r], lo, hw[0], cell), 0, score.shape[0] - 1)
            xi: np.ndarray = np.clip(lattice_cells(g._main_col_starts[:n_c], lo, hw[1], cell), 0, score.shape[1] - 1)
            yt, xt = torch.as_tensor(yi, device=pooled.device), torch.as_tensor(xi, device=pooled.device)
            s: torch.Tensor = pooled[yt][:, xt].cpu()
            at: torch.Tensor = idx[yt][:, xt].cpu()
            dy = ((at // wc).numpy() - yi[:, None]) * cell
            dx = ((at % wc).numpy() - xi[None, :]) * cell
            found[lattice] = (s.float(), np.stack([dx, dy], -1))
        return found

    def candidate(self, shifts: Dict[Tuple[int, int, str], np.ndarray], region: int, lattice: str, row: int, col: int, rotation: int,
                  score: float) -> Candidate:
        dxy: np.ndarray = shifts[(int(rotation), region, lattice)][row, col]
        return PooledCandidate(region, lattice, row, col, rotation, score, shift=(int(dxy[0]), int(dxy[1])))


#: how a window's score is read onto the lattice: a key of this, chosen by the cell (`lattice_read`)
LATTICE_READS: Dict[str, Any] = {'exact': ExactRead(), 'pooled': PooledRead()}


def lattice_read(geo: CellGeometry, tile_size: int) -> str:
    """'exact' when a cell is not finer than half the lattice step (2 * cell_px > tile_size: the sheets are the lattices), else 'pooled'."""
    return 'exact' if 2 * geo.cell_px > tile_size else 'pooled'


# ── the search ───────────────────────────────────────────────────────────────

class SlideSearch:
    """THE search on cells (module docstring). Holds a `CellSource`; the move, the score and the list are its own."""

    def __init__(self, cells: CellSource, layout: SearchLayout, *, move_px: int, score: str, tile_size: int, overlap: bool, raw_topk: int,
                 min_sep_tiles: float) -> None:
        self.cells: CellSource = cells
        self.layout: SearchLayout = layout
        self.geo: CellGeometry = cells.geometry
        self.read: Any = LATTICE_READS[lattice_read(self.geo, tile_size)]
        self.move_px: int = int(move_px)
        self.score: str = score
        self.tile_size: int = int(tile_size)
        self.overlap: bool = bool(overlap)
        self.raw_topk: int = int(raw_topk)
        self.min_sep_tiles: float = float(min_sep_tiles)
        #: Seconds the last `run` spent building levels (0 when cached).
        self.last_level_seconds: float = 0.0
        #: Seconds the last `run` spent in each part of the search, as the host saw them: `query_cells` (the query's kernels per rotation), `scores` (issuing the
        #: window scores), `read` (the scores onto the lattices), `rank` (`top_candidates`: the top-k, the one device-to-host copy, where the GPU's own time lands, and
        #: the greedy pass). Observability only.
        self.last_parts: Dict[str, float] = {}
        if self.move_px % self.geo.cell_px:
            raise ValueError(f'move_px {self.move_px} is not a multiple of the cell ({self.geo.cell_px} px)')
        if self.read is LATTICE_READS['pooled'] and self.tile_size % (2 * self.geo.cell_px):
            raise ValueError(f'the cell ({self.geo.cell_px} px) must divide half of tile_size ({self.tile_size})')

    def _block(self, sheet: torch.Tensor, hc: int, wc: int, ext_h: int, ext_w: int) -> int:
        """The side, in cells, of the blocks a sheet is searched in: the layout's when it says one; else the whole sheet, unless the device
        would not hold it (`CellSource.memory_bytes`, `block_cost`): then the largest block that fits. Memory only: no score depends on it."""
        c_: int = self.geo.cell_px
        need: int = max(ext_h, ext_w) + 1
        if self.layout.block_px:
            return max(self.layout.block_px // c_, need)
        whole: int = max(hc, wc, ext_h, ext_w) + 1
        budget: int = int(self.cells.memory_bytes)
        if budget <= 0 or self.cells.block_cost(sheet, whole) <= budget:
            return whole
        lo, hi = need, whole
        while lo < hi:
            mid: int = (lo + hi + 1) // 2
            if self.cells.block_cost(sheet, mid) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def scores(self, sheet: torch.Tensor, qc: QueryCells, key: Optional[Tuple[int, int, int]], keep_tiles: bool
               ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The score of a window of the query's size, placed at its anchor cell (`read.anchor`), at every cell of `sheet`: [hc, wc] on the device
        (-inf where the window and its tiles' moves do not fit), and the per-tile maps of the one block when `keep_tiles` (None else, or when
        nothing fit). Searched in blocks (`_block`)."""
        geo: CellGeometry = self.geo
        c_: int = geo.cell_px
        hc, wc = self.cells.shape(sheet)
        h, w = qc.hw
        pr: int = self.move_px // c_
        grid: np.ndarray = qc.offsets
        oy: np.ndarray = grid[..., 0].ravel()
        ox: np.ndarray = grid[..., 1].ravel()
        th: int = geo.tile_cells
        ext_h, ext_w = int(oy.max()) + th + 2 * pr, int(ox.max()) + th + 2 * pr        # a window's cells with its tiles' moves
        blk: int = self._block(sheet, hc, wc, ext_h, ext_w)
        weights: Optional[torch.Tensor] = self.cells.tile_weights(sheet, qc) if self.score in WEIGHTED_SCORES else None   # of the whole sheet, not a block
        out: torch.Tensor = torch.full((hc, wc), float('-inf'), device=self.cells.device)   # on the GPU: the lattice pooling runs on it too
        kept: Optional[torch.Tensor] = None
        stride_y, stride_x = blk - ext_h + 1, blk - ext_w + 1
        qc.kernels.forget(but=(blk, blk))
        for by in range(0, max(hc - ext_h, 0) + 1, max(stride_y, 1)):
            for bx in range(0, max(wc - ext_w, 0) + 1, max(stride_x, 1)):
                sh, sw = min(blk, hc - by), min(blk, wc - bx)                          # the block's size
                if sh < ext_h or sw < ext_w:
                    continue
                m: torch.Tensor = self.cells.match(self.cells.block(sheet, by, bx, blk, key), qc.kernels)   # tile top-left at every cell
                hs: int = min(sh - ext_h + 1, m.shape[1] - pr - int(oy.max()))
                ws: int = min(sw - ext_w + 1, m.shape[2] - pr - int(ox.max()))
                if hs <= 0 or ws <= 0:
                    continue
                per: torch.Tensor = window_tiles(m, grid, pr, (hs, ws))               # each tile's best within +-pr, the tiles placed by their offsets
                sc: torch.Tensor = window_score(per, self.score, weights)
                # cell (i, k) of sc: the window's top-left at cell (by + pr + i, bx + pr + k); its anchor `read.anchor` further
                ay, ax = self.read.anchor((h, w), c_)
                cy0, cx0 = by + pr + ay, bx + pr + ax
                ny, nx = min(hs, hc - cy0), min(ws, wc - cx0)
                if ny <= 0 or nx <= 0:
                    continue
                cur: torch.Tensor = out[cy0:cy0 + ny, cx0:cx0 + nx]
                out[cy0:cy0 + ny, cx0:cx0 + nx] = torch.maximum(cur, sc[:ny, :nx])
                if keep_tiles:
                    kept = per
        return out, kept

    def run(self, upstream: EstMppResult, query: np.ndarray
            ) -> Tuple[CandidateSet, Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], Dict[Tuple[int, int, str], torch.Tensor]]:
        """`(list, per-tile maps, window scores)` of one query: the level stage 1 routed to (`SlideLevels.route`: or the nearest finer one that
        holds the query), every window of it at every rotation the level fits, the best `raw_topk`. The per-tile maps are the exact read's
        (`{rotation: [(main, offset) per region]}`, {} for a pooled one); the window scores are `{(rotation, region, lattice): [rows, cols]}`."""
        levels: Optional[SlideLevels] = self.cells.levels
        assert levels is not None
        self.cells.begin(query)                                                          # the frame first: the growth is the photo's
        q_shape: Tuple[int, ...] = tuple(query_array(query).shape)                       # the query is searched unscaled: one size at every level
        if self.layout.query_stride:                                                     # a map's windows are placed by their centres; a tile grid's are whole tiles
            check_edge(int(levels.edge_px), self.move_px, int(q_shape[0]), int(q_shape[1]))
        dims: Dict[int, Tuple[int, int]] = levels.query_dims(query)
        self.last_level_seconds = 0.0
        parts: Dict[str, float] = {'query_cells': 0.0, 'scores': 0.0, 'read': 0.0, 'rank': 0.0}
        self.last_parts = parts
        sims: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        scores: Dict[Tuple[int, int, str], torch.Tensor] = {}
        empty: torch.Tensor = torch.empty(0)

        def prepare(level: int) -> None:
            started: float = time.perf_counter()
            self.cells.prepare(level)
            self.last_level_seconds += time.perf_counter() - started

        def search(level: int) -> CandidateSet:
            frame: CandidateSet = levels.frame(level)
            maps: Dict[Tuple[int, int, str], torch.Tensor] = {}
            shifts: Dict[Tuple[int, int, str], np.ndarray] = {}
            sims.clear()
            for rot in levels.fitting_rotations(level, dims):
                t0: float = time.perf_counter()
                qc: QueryCells = self.cells.query(query, rot)
                parts['query_cells'] += time.perf_counter() - t0
                rows_q, cols_q = dims[rot]
                pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for ri, (g, sheets) in enumerate(zip(frame.grids, self.cells.sheets(level))):
                    out_by_sheet: Dict[int, torch.Tensor] = {}
                    per_by_sheet: Dict[int, torch.Tensor] = {}
                    for s, sheet in enumerate(sheets):
                        if sheet is None:
                            continue
                        t0 = time.perf_counter()
                        out_by_sheet[s], per = self.scores(sheet, qc, (int(level), ri, s), self.read.keep_tiles)
                        parts['scores'] += time.perf_counter() - t0
                        if per is not None:
                            per_by_sheet[s] = per
                    t0 = time.perf_counter()
                    read: Dict[str, Tuple[torch.Tensor, Optional[np.ndarray]]] = self.read.read(out_by_sheet, g, rows_q, cols_q, qc.hw, self.geo, self.tile_size,
                                                                                                self.overlap)
                    parts['read'] += time.perf_counter() - t0
                    for lattice, (s_map, sh) in read.items():
                        maps[(int(rot), ri, lattice)] = s_map
                        if sh is not None:
                            shifts[(int(rot), ri, lattice)] = sh
                    if self.read.keep_tiles:
                        pairs.append((per_by_sheet.get(0, empty), per_by_sheet.get(1, empty)))
                if self.read.keep_tiles:
                    sims[int(rot)] = pairs
            scores.clear()
            scores.update(maps)

            def make(region: int, lattice: str, row: int, col: int, rotation: int, score_: float) -> Candidate:
                return self.read.candidate(shifts, region, lattice, row, col, rotation, score_)

            t0 = time.perf_counter()
            cs: CandidateSet = top_candidates(maps, frame, self.raw_topk, self.min_sep_tiles, make, shifts=shifts)
            parts['rank'] += time.perf_counter() - t0
            if self.read.keep_finite:
                kept = tuple(c for c in cs.candidates if np.isfinite(c.score))           # windows that never fit are not candidates
                return CandidateSet(candidates=kept, level=cs.level, ds=cs.ds, grids=cs.grids, irretrievable_lvl=cs.irretrievable_lvl,
                                    alter_lvl=cs.alter_lvl)
            return cs

        cs: CandidateSet = levels.route(int(upstream.chosen_level), dims, prepare, search)
        return cs, dict(sims), dict(scores)


# ── the retriever ─────────────────────────────────────────────────────────────

@register('retriever_slidewin')
@dataclass(frozen=True)
class RetrieverSlidingWinSimRotConfig(RetrieverConfig):
    '''The encoder it scores with (a TileEncoderConfig, precision and pooling included: it gives the cells, `cell_geometry`), the tile it cuts,
    whether it also slides the half-tile offset lattice, how many windows it lists (`raw_topk`, also the
    number of windows each score map is first cut to), how far apart two of them at one rotation must be
    (`min_sep_tiles`, in tiles at the level searched; 0 keeps the raw ranking), and the window `score`.

    The search's own settings: how far a tile may move (`move_px`, a multiple of the cell), for an encoder whose cells are a map
    (`block-map`) the query's tile stride (`query_stride`, px: the tiles every that far, the grid centred on the photo; 0 for one vector a tile,
    which is the query's own tile grid) and whether each region's box is grown (`expand_edge`: on every side by the photo's short side, rounded up
    to whole tiles, `Context.photo_edge`; for every window centred in the box to be scored the growth must be at least half the query's long
    side plus `move_px`, checked per photo by `check_edge`).

    Every field is identity: `raw_topk` and `min_sep_tiles` change no score, but they change which windows
    the list holds, and the list is the output. The consumer's `topk` (a prefix) is not a field. The
    encoder's own NOT_IDENTITY (batch_size) still applies inside it.'''
    encoder:       TileEncoderConfig
    tile_size:     int   = 256
    overlap:       bool  = True
    raw_topk:      int   = 1000
    min_sep_tiles: float = 1.0
    score:         str   = 'mean'
    move_px:       int   = 0
    query_stride:  int   = 0
    expand_edge:   bool  = False

    BASELINE = {'tile_size': 256, 'overlap': True, 'raw_topk': 1000, 'min_sep_tiles': 1.0, 'score': 'mean',
                'move_px': 0, 'query_stride': 0, 'expand_edge': False}
    VERSION = 1

    def __post_init__(self) -> None:
        if self.score not in WINDOW_SCORES:
            raise ValueError(f'no window score {self.score!r}; the scores are '
                             f'{", ".join(WINDOW_SCORES)}')
        if self.raw_topk < 1:
            raise ValueError(f'raw_topk must be >= 1, got {self.raw_topk}')
        geo: CellGeometry = self.encoder.cell_geometry(self.tile_size, self.overlap)
        if geo.kind not in CELL_SOURCES:
            raise ValueError(f'no cell source {geo.kind!r}; the sources are {", ".join(CELL_SOURCES)}')
        if self.score in WEIGHTED_SCORES and geo.kind != 'tiles':
            raise ValueError(f'the score {self.score!r} weighs the tiles by their mean similarity to the cells: it needs one vector a tile '
                             f'(cell source \'tiles\'), not {geo.kind!r}')
        if geo.tile_cells * geo.cell_px != self.tile_size:
            raise ValueError(f'the encoder\'s tile is {geo.tile_cells} cells of {geo.cell_px} px and tile_size is {self.tile_size}')
        if self.move_px < 0 or self.move_px % geo.cell_px:
            raise ValueError(f'move_px must be a non-negative multiple of the cell ({geo.cell_px} px), got {self.move_px}')
        if lattice_read(geo, self.tile_size) == 'pooled' and self.tile_size % (2 * geo.cell_px):
            raise ValueError(f'the cell ({geo.cell_px} px) must divide half of tile_size ({self.tile_size})')
        if geo.kind == 'tiles':
            # a window is whole tiles of the (grown) grid: no `check_edge` (that is a map's, whose windows are placed by their centres)
            if self.query_stride:
                raise ValueError('an encoder with one vector a tile has the query\'s own tile grid: query_stride is 0 (expand_edge may grow the boxes)')
        elif self.query_stride < 1 or self.query_stride % geo.cell_px:
            raise ValueError(f'an encoder whose cells are a map needs query_stride, a multiple of the cell ({geo.cell_px} px), got {self.query_stride}')

    def layout(self) -> SearchLayout:
        """The search's layout of this config: the settings above, and the memory-only ones (`MAP_READ_PX`, `MAP_CACHE_GB`)."""
        return SearchLayout(query_stride=self.query_stride, expand_edge=self.expand_edge, read_px=MAP_READ_PX, block_px=0, cache_gb=MAP_CACHE_GB)


#: How many listed windows the `tile_sims` table holds the per-tile cosines of: the top of a list is what is
#: looked at (a list of 1000 would be 20,000 rows a FoV).
TILE_SIM_ROWS: int = 10


#: Named retrievers, every field written out (test_config_identity's recipe lint); `--stage2 slidewin:<name>`.
#: The encoder is the registry's own config at fp16.
SLIDEWIN_RECIPES: Dict[str, RetrieverSlidingWinSimRotConfig] = {
    'gigapath': RetrieverSlidingWinSimRotConfig(
        encoder=encoder_config('gigapath').with_model(dtype='fp16'),
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, score='mean', move_px=0, query_stride=0, expand_edge=False),
    'uni2': RetrieverSlidingWinSimRotConfig(
        encoder=encoder_config('uni2').with_model(dtype='fp16'),
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, score='mean', move_px=0, query_stride=0, expand_edge=False),
    # cls_avg: the CLS and the patch mean as two slots. The window bench's best pooling for uni2, and what
    # the rerankers read their features in.
    'uni2-avg': RetrieverSlidingWinSimRotConfig(
        encoder=encoder_config('uni2', pooling='cls_avg').with_model(dtype='fp16'),
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, score='mean', move_px=0, query_stride=0, expand_edge=False),
}


class RetrieverSlidingWinSimRot(Retriever):
    """See the module docstring. `build` binds a slide; `retrieve` takes stage 1's output, makes the cells of the level it routed to on first
    use (kept for the slide, and through `feature_store` when one is given and the cells are vectors), scores
    every window of the query at 4 rotations, and lists the best `raw_topk`.

    `read_workers` processes read grid blocks ahead of the encoder (the CPU budget is the caller's to
    decide); `feature_store` is anything with `load` / `save` of a level's features (`Context.encode_level`)."""

    UPSTREAM = (EstMppResult,)

    def __init__(self, cfg: RetrieverSlidingWinSimRotConfig, device: Optional[Any] = None, *,
                 encoders: Optional[EncoderPool] = None, multi_gpu: bool = False, read_workers: int = 0,
                 feature_store: Optional[Any] = None) -> None:
        super().__init__(cfg, device, encoders=encoders, multi_gpu=multi_gpu)
        self.cfg: RetrieverSlidingWinSimRotConfig = cfg
        geo: CellGeometry = cfg.encoder.cell_geometry(cfg.tile_size, cfg.overlap)
        self.cells: CellSource = CELL_SOURCES[geo.kind](cfg, self.device, self.encoders, read_workers, feature_store)
        self.slide: SlideSearch = SlideSearch(self.cells, cfg.layout(), move_px=cfg.move_px, score=cfg.score, tile_size=cfg.tile_size,
                                              overlap=cfg.overlap, raw_topk=cfg.raw_topk, min_sep_tiles=cfg.min_sep_tiles)

    @classmethod
    def tables_of(cls, cfg: RetrieverSlidingWinSimRotConfig) -> Tuple[str, ...]:
        """`tile_sims` for the exact read (the cells are the tiles), none for a pooled one."""
        return LATTICE_READS[lattice_read(cfg.encoder.cell_geometry(cfg.tile_size, cfg.overlap), cfg.tile_size)].tables

    @property
    def search(self) -> WindowSearch:
        """The slide, its levels and their features (`Context.WindowSearch`): the `tiles` source's alone (a block map has none)."""
        return self.cells.search                                  # type: ignore[attr-defined]

    @property
    def encoder(self) -> TileEncoder:
        """The tile encoder, from the pool on first use (loaded once per trunk): the `tiles` source's alone."""
        return self.cells.encoder                                 # type: ignore[attr-defined]

    @property
    def level_encodes(self) -> Dict[int, Tuple[float, int]]:
        """`{level: (seconds, cells)}` of every level made since `build`."""
        return self.cells.level_encodes

    @property
    def last_level_seconds(self) -> float:
        """Seconds the last `retrieve` spent making levels (0 when cached)."""
        return self.slide.last_level_seconds

    @property
    def search_parts(self) -> Dict[str, float]:
        """Seconds the last `retrieve` spent in each part of the search (`SlideSearch.last_parts`)."""
        return self.slide.last_parts

    @property
    def last_map_seconds(self) -> float:
        """Seconds the last `retrieve` spent making the level's cells: the one clock `last_level_seconds` keeps."""
        return self.slide.last_level_seconds

    def forget_last_map(self) -> None:
        super().forget_last_map()
        self.slide.last_level_seconds = 0.0

    @property
    def model(self) -> torch.nn.Module:
        '''What IdentifiedBuild.weights_id hashes: the encoder is this retriever's only trained part.'''
        return self.cells.model

    @model.setter
    def model(self, value: Any) -> None:
        """The base class sets `model` to None; the encoder is the model here."""

    @property
    def tile_size(self) -> int:
        return self.cfg.tile_size

    @property
    def overlap(self) -> bool:
        return self.cfg.overlap

    # ── one slide ────────────────────────────────────────────────────────────
    def build(self, wsi: Union[str, Any], mask: Any) -> 'RetrieverSlidingWinSimRot':
        """Bind a slide and its mask. Cheap: no level is made until one is asked for."""
        if isinstance(wsi, str):
            wsi = SafeSlide(wsi)          # so a hole in a MIRAX cannot kill the handle mid-run
        super().build(wsi, mask)
        self.cells.build(wsi, mask)
        return self

    def frame(self, level: int, query: Any) -> CandidateSet:
        """An empty CandidateSet in `level`'s frame for this photo (geometry only)."""
        self.cells.begin(query)
        assert self.cells.levels is not None
        return self.cells.levels.frame(level)

    # ── one query ────────────────────────────────────────────────────────────
    def encode_ahead(self, queries: Sequence[np.ndarray]) -> None:
        self.cells.encode_ahead(queries)

    def run(self, upstream: EstMppResult, query: np.ndarray) -> RetrievalOutput:
        cs, sims, scores = self.slide.run(upstream, query)
        if not len(cs):
            return RetrievalOutput(candidates=cs)
        assert self.cells.levels is not None
        key: Tuple[Any, ...] = feature_key(self.cfg.encoder, self.cfg.tile_size, self.cfg.overlap, int(self.cells.levels.edge_px))
        extras: Dict[str, Extra] = {**self.cells.offers(), 'window_scores': Extra('window_scores', key, scores)}
        if sims:
            extras['tile_sims'] = Extra('tile_sims', key, sims)
        return RetrievalOutput(candidates=cs, extras=extras)

    # ── what it keeps for the search ─────────────────────────────────────────
    def map_tensors(self) -> List[Any]:
        return self.cells.map_tensors()

    def map_formula_bytes(self) -> int:
        return self.cells.map_formula_bytes()

    # ── what it writes of what it offers ─────────────────────────────────────
    def tables(self, out: RetrievalOutput, qc: Any) -> Dict[str, List[Dict[str, Any]]]:
        """`tile_sims`: for the first `TILE_SIM_ROWS` listed windows, every query tile's cosine with the
        reference tile under it."""
        if 'tile_sims' not in out.extras:
            return {}
        return {'tile_sims': tile_sim_rows(out.extras['tile_sims'].value,
                                           out.candidates.candidates[:TILE_SIM_ROWS])}


def list_windows(level: LevelFeatures, query: QueryFeatures, frame: CandidateSet,
                 cfg: RetrieverSlidingWinSimRotConfig
                 ) -> Tuple[CandidateSet, Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
                            Dict[Tuple[int, int, str], torch.Tensor]]:
    """`(list, per-tile maps, window scores)` of one query against one level: the per-tile cosines of every
    window at every rotation, their `cfg.score`, and the best `cfg.raw_topk` windows in `frame`."""
    sims: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {
        rot: [_grid_sims(qfm.main_feature_grid(), main, offset) for main, offset in level.tensors]
        for rot, qfm in query.features.items()}
    weights: Optional[Dict[Tuple[int, int, str], torch.Tensor]] = None
    if cfg.score in WEIGHTED_SCORES:                                  # the weights of each map's sheet, as `SlideSearch.scores` makes them
        weights = {(rot, ri, lattice): grid_tile_weights(qfm.main_feature_grid(), sheet)
                   for rot, qfm in query.features.items()
                   for ri, (main, offset) in enumerate(level.tensors)
                   for lattice, sheet in (('main', main), ('offset', offset)) if sheet.numel()}
    scores: Dict[Tuple[int, int, str], torch.Tensor] = window_score_maps(sims, cfg.score, weights)
    return top_candidates(scores, frame, cfg.raw_topk, cfg.min_sep_tiles, Candidate), sims, scores


def window_tile_sims(sims: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], c: Candidate) -> torch.Tensor:
    """[rows, cols] cosine of every query tile against the reference tile under it in window `c` -- the
    numbers `c.score` is the retriever's `score` of."""
    main, offset = sims[c.rotation][c.region_index]
    return (main if c.lattice == 'main' else offset)[c.row, c.col]


def tile_sim_rows(sims: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], candidates: Sequence[Candidate]
                  ) -> List[Dict[str, Union[int, float]]]:
    """The per-tile cosines of `candidates` as table rows: for each, in order (`rank` is its place in
    `candidates`, 1 the first), every query tile (`q_row`, `q_col`, on the query turned to the candidate's
    rotation), the reference tile under it on the window's lattice (`ref_row`, `ref_col`) and their `cosine`."""
    out: List[Dict[str, Union[int, float]]] = []
    for rank, c in enumerate(candidates, 1):
        grid: np.ndarray = window_tile_sims(sims, c).float().cpu().numpy()
        for q_row in range(grid.shape[0]):
            for q_col in range(grid.shape[1]):
                out.append(dict(rank=rank, q_row=q_row, q_col=q_col, ref_row=c.row + q_row,
                                ref_col=c.col + q_col, cosine=float(grid[q_row, q_col])))
    return out


__all__ = ['BlockMapCells', 'BlockMapProvider', 'BlockCosineNorm', 'CELL_SOURCES', 'CHUNK_BYTES', 'CellSource', 'CoaeLatentMap', 'DotNorm',
           'ExactRead', 'FeatureBlock', 'FeatureCosine', 'GEOMEAN_FLOOR', 'LATTICE_READS', 'MAP_CACHE_GB', 'MAP_READ_PX', 'MERGES', 'PooledCandidate',
           'PooledRead', 'QueryCells', 'RetrieverSlidingWinSimRot', 'RetrieverSlidingWinSimRotConfig', 'SLIDEWIN_COSINE', 'SLIDEWIN_RECIPES',
           'SearchLayout', 'SlideSearch', 'SlidingWindowSimilarity', 'TILE_SIM_ROWS', 'TileCells', 'UNIT_NORMS', 'UnitKernels', 'UnitNorm',
           'WEIGHTED_SCORES', 'WINDOW_SCORES', 'box_sum', 'centre_cells', 'check_edge', 'grid_offsets', 'grid_tile_weights', 'lattice_cells',
           'lattice_read', 'list_windows', 'move_max', 'register_norm', 'stitch', 'tent', 'tile_grid', 'tile_sim_rows', 'tile_weights',
           'window_score', 'window_score_maps', 'window_tile_sims', 'window_tiles']
