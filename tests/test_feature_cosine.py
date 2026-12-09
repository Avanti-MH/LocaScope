#!/usr/bin/env python3
"""Unit test for `FeatureCosine` in `stage2_retrieval/RetrieverSlidingWinSimRot.py`: the one feature-cosine engine the sliding window runs on (an FM's tiles and a CoAE `latent-map`).

    python tests/test_feature_cosine.py

No slide, no model. Every test runs on the CPU and, when there is one, on the GPU too. `dot` (slidewin: one cell a tile, no move) is held
bitwise to the einsum and slicing it replaced; `block-cosine` (the latent: 8 x 8 cells a tile, each tile free to move) to the cosine by
hand; the moves to a brute-force search; the window scores to their definitions.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from locascope.core.backbones.TileEncoder import CellGeometry
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (GEOMEAN_FLOOR, UNIT_NORMS, WEIGHTED_SCORES, WINDOW_SCORES, FeatureBlock,
                                                                       FeatureCosine, QueryCells, SearchLayout, SlideSearch, UnitKernels, _sim_tensors,
                                                                       _sim_tensors_unfold, grid_offsets, grid_tile_weights, tile_weights,
                                                                       window_score, window_tiles)

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []

DEVICES: List[torch.device] = [torch.device('cpu')] + ([torch.device('cuda')] if torch.cuda.is_available() else [])


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


def rejects(fn: Callable[[], Any], needle: str = '') -> None:
    try:
        fn()
    except Exception as e:                                   # noqa: BLE001
        if needle and needle not in str(e):
            raise AssertionError(f'raised, but the message never mentions {needle!r}: {e}') from None
        return
    raise AssertionError('should have raised, returned normally')


def unit_grid(rows: int, cols: int, dim: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[rows, cols, dim] random unit vectors (what slidewin's features are)."""
    g: torch.Tensor = torch.randn(rows, cols, dim, device=device)
    return (g / g.norm(dim=-1, keepdim=True)).to(dtype)


# ── dot: slidewin ─────────────────────────────────────────────────────────────

def sims_by_einsum(q_grid: torch.Tensor, wsi_grid: torch.Tensor) -> torch.Tensor:
    """What `_sim_tensors` was before the engine: one einsum and the windows as slices of it."""
    R_q, C_q, _ = q_grid.shape
    R_w, C_w, _ = wsi_grid.shape
    H_out, W_out = R_w - R_q + 1, C_w - C_q + 1
    sims: torch.Tensor = torch.einsum('rcd,ijd->rcij', wsi_grid, q_grid)
    out: torch.Tensor = torch.empty(H_out, W_out, R_q, C_q, dtype=sims.dtype, device=sims.device)
    for r in range(R_q):
        for c in range(C_q):
            out[:, :, r, c] = sims[r:r + H_out, c:c + W_out, r, c]
    return out


def t_dot_is_the_einsum_it_replaced() -> str:
    torch.manual_seed(0)
    fc: FeatureCosine = FeatureCosine('dot')
    ran: List[str] = []
    for dev in DEVICES:
        for dtype in ([torch.float32, torch.float16] if dev.type == 'cuda' else [torch.float32]):
            for R_q, C_q, R_w, C_w, dim in ((4, 5, 30, 33, 64), (1, 1, 9, 7, 16), (3, 2, 12, 12, 1536)):
                q: torch.Tensor = unit_grid(R_q, C_q, dim, dev, dtype)
                w: torch.Tensor = unit_grid(R_w, C_w, dim, dev, dtype)
                maps: torch.Tensor = fc.match(fc.block(w, 1), fc.kernels(q.reshape(R_q * C_q, 1, 1, dim)))
                got: torch.Tensor = window_tiles(maps, grid_offsets(R_q, C_q), 0, (R_w - R_q + 1, C_w - C_q + 1))
                want: torch.Tensor = sims_by_einsum(q, w)
                assert got.dtype == want.dtype and torch.equal(got, want), (dev.type, dtype, R_q, C_q, R_w, C_w, dim)
                assert torch.equal(_sim_tensors(q, w), want), ('_sim_tensors', dev.type, dtype, R_q, C_q, R_w, C_w, dim)
            ran.append(f'{dev.type}/{str(dtype).split(".")[-1]}')
    return 'bitwise on ' + ', '.join(ran)


def t_sim_tensors_matches_the_unfold_reference() -> str:
    torch.manual_seed(0)
    worst: float = 0.0
    for dev in DEVICES:
        q: torch.Tensor = unit_grid(4, 5, 64, dev)
        w: torch.Tensor = unit_grid(30, 33, 64, dev)
        worst = max(worst, float((_sim_tensors(q, w) - _sim_tensors_unfold(q, w)).abs().max()))
    assert worst <= 1e-6, worst
    assert _sim_tensors(unit_grid(4, 5, 8, DEVICES[0]), unit_grid(3, 9, 8, DEVICES[0])).numel() == 0, 'a region smaller than the query has no window'
    return f'worst difference to the unfold reference {worst:.2e}'


# ── block-cosine: the latent ──────────────────────────────────────────────────

def cosine_by_hand(cells: torch.Tensor, unit: torch.Tensor, y: int, x: int) -> float:
    t: int = int(unit.shape[0])
    w: torch.Tensor = cells[y:y + t, x:x + t].double().flatten()
    q: torch.Tensor = unit.double().flatten()
    den: float = float(w.norm() * q.norm())
    return 0.0 if den < 1e-6 else float(w @ q) / den


def t_block_cosine_is_the_plain_cosine() -> str:
    torch.manual_seed(0)
    worst: float = 0.0
    fc: FeatureCosine = FeatureCosine('block-cosine')
    for dev in DEVICES:
        big_h, big_w, dim, t = 40, 50, 6, 7
        cells: torch.Tensor = torch.randn(big_h, big_w, dim, device=dev)
        cells[10:25, 20:35] = 0                                                         # a block of zeros: the valid = False path
        where: List[Tuple[int, int]] = [(3, 4), (30, 40), (0, 0), (33, 43), (26, 5)]
        units: torch.Tensor = torch.stack([cells[y:y + t, x:x + t] for y, x in where])  # [n, t, t, C]
        out: torch.Tensor = fc.match(fc.block(cells, t), fc.kernels(units))
        assert tuple(out.shape) == (len(where), big_h - t + 1, big_w - t + 1), tuple(out.shape)
        for j, (y, x) in enumerate(where):
            assert float(out[j, y, x]) >= 0.9999, (j, float(out[j, y, x]))
        for j in range(len(where)):
            for y in range(0, big_h - t + 1, 3):
                for x in range(0, big_w - t + 1, 3):
                    worst = max(worst, abs(float(out[j, y, x]) - cosine_by_hand(cells, units[j], y, x)))
        assert float(out[:, 12, 22].abs().max()) == 0.0, 'a window of zeros scores 0'
        assert float(out.max()) <= 1 + 1e-4, float(out.max())
    assert worst < 1e-5, worst
    return f'worst difference to the cosine by hand {worst:.2e}'


def t_batches_change_nothing() -> str:
    torch.manual_seed(0)
    worst: float = 0.0
    for norm in ('dot', 'block-cosine'):
        for dev in DEVICES:
            t: int = 1 if norm == 'dot' else 4
            cells: torch.Tensor = unit_grid(36, 41, 24, dev)
            units: torch.Tensor = unit_grid(7 * t * t, 1, 24, dev).reshape(7, t, t, 24)
            whole: FeatureCosine = FeatureCosine(norm)
            one: FeatureCosine = FeatureCosine(norm, chunk_bytes=1)                     # one unit a batch
            a: torch.Tensor = whole.match(whole.block(cells, t), whole.kernels(units))
            b: torch.Tensor = one.match(one.block(cells, t), one.kernels(units))
            assert tuple(a.shape) == tuple(b.shape) == (7, 36 - t + 1, 41 - t + 1), (norm, tuple(a.shape), tuple(b.shape))
            worst = max(worst, float((a - b).abs().max()))
            again: torch.Tensor = whole.match(whole.block(cells, t), whole.kernels(units))
            assert torch.equal(a, again), (norm, dev.type, 'the same settings twice')
    assert worst <= 1e-6, worst
    return f'worst difference between one batch and one unit a batch {worst:.2e}'


def t_unknown_norm_and_tf32() -> None:
    rejects(lambda: FeatureCosine('nope'), 'dot')
    assert set(UNIT_NORMS) == {'dot', 'block-cosine'}, set(UNIT_NORMS)
    if torch.cuda.is_available():
        cells: torch.Tensor = unit_grid(12, 12, 8, torch.device('cuda'))
        fc: FeatureCosine = FeatureCosine('dot')
        keep: bool = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            rejects(lambda: fc.match(fc.block(cells, 1), fc.kernels(cells[:2].reshape(2 * 12, 1, 1, 8)[:4])), 'allow_tf32')
        finally:
            torch.backends.cuda.matmul.allow_tf32 = keep


# ── the units in a window ─────────────────────────────────────────────────────

def t_window_tiles_is_the_best_within_the_move() -> str:
    torch.manual_seed(0)
    R, C, move, ho, wo = 3, 4, 3, 9, 11
    offsets: np.ndarray = np.array([[(12 * r + 1, 12 * c + 2) for c in range(C)] for r in range(R)])
    big_h, big_w = int(offsets[..., 0].max()) + ho + 2 * move + 3, int(offsets[..., 1].max()) + wo + 2 * move + 3
    for dev in DEVICES:
        maps: torch.Tensor = torch.randn(R * C, big_h, big_w, device=dev)
        got: torch.Tensor = window_tiles(maps, offsets, move, (ho, wo))
        assert tuple(got.shape) == (ho, wo, R, C), tuple(got.shape)
        for r in range(R):
            for c in range(C):
                y, x = int(offsets[r, c, 0]), int(offsets[r, c, 1])
                for i in range(ho):
                    for k in range(wo):
                        cy, cx = move + y + i, move + x + k                              # the cell the unit is placed at (`move` cells in: the maps' own frame)
                        lo_y, hi_y = max(cy - move, 0), min(cy + move + 1, big_h)
                        lo_x, hi_x = max(cx - move, 0), min(cx + move + 1, big_w)
                        want: torch.Tensor = maps[r * C + c, lo_y:hi_y, lo_x:hi_x].max()
                        assert torch.equal(got[i, k, r, c], want), (dev.type, r, c, i, k)
        assert torch.equal(window_tiles(maps, grid_offsets(R, C), 0, (5, 6))[..., 1, 2], maps[1 * C + 2, 1:6, 2:8]), 'move 0 is a shifted view'
    return f'{R * C} units, move {move}, {ho} x {wo} windows, on {len(DEVICES)} device(s)'


def t_window_scores_keep_their_definitions() -> None:
    assert list(WINDOW_SCORES) == ['mean', 'geomean', 'min', 'dmean'], list(WINDOW_SCORES)
    assert WEIGHTED_SCORES == ('dmean',), WEIGHTED_SCORES
    per: torch.Tensor = torch.tensor([[[[0.5, 0.25], [1.0, 0.0]]]])                      # [1, 1, 2, 2]
    assert float(window_score(per)) == 0.4375 and float(window_score(per, 'mean')) == 0.4375
    assert float(window_score(per, 'min')) == 0.0
    want: float = float(torch.exp(torch.log(torch.tensor([0.5, 0.25, 1.0, GEOMEAN_FLOOR])).mean()))
    assert abs(float(window_score(per, 'geomean')) - want) < 1e-6, (float(window_score(per, 'geomean')), want)
    rejects(lambda: window_score(per, 'nope'), 'mean')
    rejects(lambda: window_score(per, 'dmean'), 'weights')                               # dmean without its weights is an error, not a mean


def t_dmean_weighs_the_tiles_by_how_unlike_the_cells_they_are() -> str:
    gen: torch.Generator = torch.Generator().manual_seed(0)
    per: torch.Tensor = torch.rand(3, 4, 2, 3, generator=gen)                            # [3, 4] windows of a 2 x 3 query
    # every tile has the same mean similarity: equal weights, dmean is mean
    same: torch.Tensor = tile_weights(torch.full((2, 3), 0.2))
    assert torch.allclose(same, torch.full((2, 3), 1 / 6)), same
    assert torch.allclose(window_score(per, 'dmean', same), window_score(per, 'mean'), atol=1e-6)
    # a tile that is like every cell (mean similarity 1) has weight 0: its cosines do not move the score
    m: torch.Tensor = torch.full((2, 3), 0.5)
    m[1, 2] = 1.0
    w: torch.Tensor = tile_weights(m)
    assert float(w[1, 2]) == 0.0 and abs(float(w.sum()) - 1.0) < 1e-6, w
    flat: torch.Tensor = per.clone()
    flat[..., 1, 2] = 1.0
    assert torch.allclose(window_score(flat, 'dmean', w), window_score(per, 'dmean', w), atol=1e-6)
    # all tiles at 1 or above: equal weights; a rarer tile weighs more
    assert torch.allclose(tile_weights(torch.full((2, 3), 1.5)), torch.full((2, 3), 1 / 6))
    r: torch.Tensor = tile_weights(torch.tensor([[0.0, 0.5]]))
    assert float(r[0, 0]) > float(r[0, 1]) > 0.0, r
    # the weights from a grid: q_i . mean(cells) is the mean cosine of tile i with every cell
    q: torch.Tensor = unit_grid(2, 3, 16, torch.device('cpu'))
    cells: torch.Tensor = unit_grid(5, 7, 16, torch.device('cpu'))
    cos: torch.Tensor = torch.einsum('rcd,ijd->rcij', q, cells).mean(dim=(-2, -1))
    assert torch.allclose(grid_tile_weights(q, cells), tile_weights(cos), atol=1e-6)
    assert torch.allclose(grid_tile_weights(q, cells[:0]), torch.full((2, 3), 1 / 6))   # no cell: equal weights
    return 'equal -> mean, a tile like every cell weighs 0'


class SlicingTiles:
    """A `CellSource` of vectors a tile that really slices a sheet into the blocks the search asks for (`TileCells.block` hands the whole sheet over)."""

    def __init__(self) -> None:
        self.geometry: CellGeometry = CellGeometry(kind='tiles', cell_px=256, tile_cells=1, sheets=(0,), norm='dot')
        self.device: torch.device = torch.device('cpu')
        self.memory_bytes: int = 0
        self.cosine: FeatureCosine = FeatureCosine('dot')

    def shape(self, sheet: torch.Tensor) -> Tuple[int, int]:
        return int(sheet.shape[0]), int(sheet.shape[1])

    def block(self, sheet: torch.Tensor, by: int, bx: int, blk: int, key: Optional[Tuple[int, int, int]]) -> FeatureBlock:
        return self.cosine.block(sheet[by:by + blk, bx:bx + blk].contiguous(), 1)

    def match(self, block: FeatureBlock, kernels: UnitKernels) -> torch.Tensor:
        return self.cosine.match(block, kernels)

    def tile_weights(self, sheet: torch.Tensor, qc: QueryCells) -> torch.Tensor:
        rows, cols = int(qc.offsets.shape[0]), int(qc.offsets.shape[1])
        return grid_tile_weights(qc.kernels.q.reshape(rows, cols, -1), sheet)


def t_dmean_does_not_depend_on_the_blocks_of_the_search() -> str:
    torch.manual_seed(0)
    rows_q, cols_q = 3, 4
    q: torch.Tensor = unit_grid(rows_q, cols_q, 16, torch.device('cpu'))
    sheet: torch.Tensor = unit_grid(14, 17, 16, torch.device('cpu'))
    qc: QueryCells = QueryCells(UnitKernels(q.reshape(rows_q * cols_q, 16), rows_q * cols_q, 1), grid_offsets(rows_q, cols_q),
                                (rows_q * 256, cols_q * 256))
    cells: SlicingTiles = SlicingTiles()
    got: Dict[Tuple[str, int], torch.Tensor] = {}
    for score in ('mean', 'dmean'):
        for side in (6, 8, 11, 1000):                                                    # cells a block side; 1000: the whole sheet
            layout: SearchLayout = SearchLayout(query_stride=0, expand_edge=False, read_px=1, block_px=side * 256, cache_gb=0.0)
            search: SlideSearch = SlideSearch(cells, layout, move_px=0, score=score, tile_size=256, overlap=True, raw_topk=10, min_sep_tiles=1.0)
            got[(score, side)] = search.scores(sheet, qc, None, False)[0]
    for score in ('mean', 'dmean'):
        whole: torch.Tensor = got[(score, 1000)]
        assert int(torch.isfinite(whole).sum()) == (14 - rows_q + 1) * (17 - cols_q + 1), 'every window fits'
        for side in (6, 8, 11):
            assert torch.allclose(got[(score, side)], whole, atol=1e-5), (score, side, float((got[(score, side)] - whole).abs().max()))
    w: torch.Tensor = grid_tile_weights(q, sheet)
    direct: torch.Tensor = torch.tensor([[sum(float(w[r, c]) * float(q[r, c] @ sheet[i + r, k + c])
                                          for r in range(rows_q) for c in range(cols_q))
                                         for k in range(17 - cols_q + 1)] for i in range(14 - rows_q + 1)])
    assert torch.allclose(got[('dmean', 1000)][:14 - rows_q + 1, :17 - cols_q + 1], direct, atol=1e-5)
    assert not torch.allclose(got[('dmean', 1000)][:14 - rows_q + 1, :17 - cols_q + 1], got[('mean', 1000)][:14 - rows_q + 1, :17 - cols_q + 1],
                              atol=1e-6), 'the weights are not all equal'
    return 'blocks of 6, 8, 11 cells and the whole sheet give the same scores'


def main() -> int:
    print(f'feature cosine on {", ".join(d.type for d in DEVICES)}')
    check('dot is the einsum it replaced',         t_dot_is_the_einsum_it_replaced)
    check('_sim_tensors against the unfold',       t_sim_tensors_matches_the_unfold_reference)
    check('block-cosine is the plain cosine',      t_block_cosine_is_the_plain_cosine)
    check('batches change nothing',                t_batches_change_nothing)
    check('unknown norm, TF32',                    t_unknown_norm_and_tf32)
    check('window_tiles: the best within the move', t_window_tiles_is_the_best_within_the_move)
    check('window scores keep their definitions',  t_window_scores_keep_their_definitions)
    check('dmean weighs the tiles',                t_dmean_weighs_the_tiles_by_how_unlike_the_cells_they_are)
    check('dmean ignores the search blocks',       t_dmean_does_not_depend_on_the_blocks_of_the_search)

    bad: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(bad)}/{len(_RESULTS)} passed')
    if bad:
        print('failed: ' + ', '.join(bad))
    print('======== ALL PASS ========' if not bad else '======== FAILED (exit 1) ========')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
