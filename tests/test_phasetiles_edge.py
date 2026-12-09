#!/usr/bin/env python3
"""Unit test for the region boxes' growth by the photo (`SlideLevels.fit_photo`, `expand_edge`) and what rides on it (phasetiles).

    python tests/test_phasetiles_edge.py

Geometry: a fake slide (two levels) and a fake mask, no slide opened. The slide's canvas is 20000 x 20000 px at
level 0; level 1 is downsampled 4x. The spectra of `zncc_maps` and the scores built on them are held bitwise to the unsplit
computation, on random maps (the GPU when there is one, else the CPU).
"""

from __future__ import annotations

import dataclasses
import sys
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.stage2_retrieval.Context import SlideLevels, frame_mismatch
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import (PHASETILES_RECIPES, QuerySpectra, RetrieverPhaseTilesConfig, region_spectrum,
                                                                 monogenic_signals, phase_map, zncc_maps, zncc_of)
from locascope.core.backbones.TileEncoder import CellGeometry
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (MAP_CACHE_GB, MAP_READ_PX, BlockMapCells, FeatureBlock, FeatureCosine,
                                                                       PooledCandidate, QueryCells, SearchLayout, SlideSearch, UnitKernels, box_sum,
                                                                       centre_cells, check_edge, lattice_cells, stitch, tent)
from locascope.core.tiles.PatchingLib import PatchGrid, region_grids
from locascope.core.tiles.TissueMask import TissueRegion

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []

TILE: int = 256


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


# ── fixtures ──────────────────────────────────────────────────────────────────

class FakeWsi:
    level_downsamples: Tuple[float, ...] = (1.0, 4.0)
    level_dimensions: Tuple[Tuple[int, int], ...] = ((20000, 20000), (5000, 5000))


class FakeView:
    def __init__(self, tissue_regions: List[TissueRegion]) -> None:
        self.tissue_regions: List[TissueRegion] = tissue_regions


class FakeMask:
    def __init__(self, boxes: List[Tuple[int, int, int, int]]) -> None:
        self.boxes: List[Tuple[int, int, int, int]] = boxes

    def patchable(self, side: float) -> FakeView:
        return FakeView([TissueRegion(x=x, y=y, w=w, h=h, index=i) for i, (x, y, w, h) in enumerate(self.boxes)])


def levels(boxes: List[Tuple[int, int, int, int]], photo: Optional[Tuple[int, int]]) -> SlideLevels:
    """The slide's levels: the boxes as they are for photo None, else grown by the short side of a photo of that (h, w)."""
    lv: SlideLevels = SlideLevels(FakeWsi(), FakeMask(boxes), TILE, True, photo is not None)
    if photo is not None:
        lv.fit_photo(np.zeros((photo[0], photo[1], 3), np.uint8))
    return lv


def box_of(r: TissueRegion) -> Tuple[int, int, int, int]:
    return (r.x, r.y, r.w, r.h)


def grid_key(g: PatchGrid) -> Tuple[Any, ...]:
    return (g.origin_l0, g.width, g.height, g.grid_rows, g.grid_cols, g.overlap_rows, g.overlap_cols)


# ── tests ─────────────────────────────────────────────────────────────────────

def t_edge_zero_is_the_box() -> None:
    boxes: List[Tuple[int, int, int, int]] = [(5000, 6000, 3000, 2000), (100, 50, 3000, 2000), (17000, 18500, 2900, 1400)]
    for level, ds in ((0, 1.0), (1, 4.0)):
        regions, grids = levels(boxes, None).geometry(level)
        raw: List[TissueRegion] = FakeMask(boxes).patchable(TILE * ds).tissue_regions
        want: List[PatchGrid] = region_grids(raw, ds=ds, level=level, tile_size=TILE, overlap=True)
        assert len(regions) == len(raw)
        for r, q in zip(regions, raw):
            assert (r.x, r.y, r.w, r.h, r.index) == (q.x, q.y, q.w, q.h, q.index), (level, box_of(r), box_of(q))
        for g, h in zip(grids, want):
            assert grid_key(g) == grid_key(h), (level, grid_key(g), grid_key(h))


def t_edge_grows_every_side() -> None:
    regions, _ = levels([(5000, 6000, 3000, 2000)], (1024, 1440)).geometry(0)
    assert box_of(regions[0]) == (3976, 4976, 5048, 4048), box_of(regions[0])
    assert (5000 - 3976) % 256 == 0


def t_edge_stops_at_the_canvas() -> None:
    regions, _ = levels([(100, 50, 3000, 2000), (17000, 18500, 2900, 1400)], (1024, 1440)).geometry(0)
    assert box_of(regions[0]) == (0, 0, 3000 + 100 + 1024, 2000 + 50 + 1024), box_of(regions[0])
    x, y, w, h = box_of(regions[1])
    assert (x, y) == (17000 - 1024, 18500 - 1024), (x, y)
    assert x + w == 20000 and y + h == 20000, (x + w, y + h)
    assert w == 2900 + 1024 + 100 and h == 1400 + 1024 + 100, (w, h)


def t_edge_is_level_px() -> None:
    regions, _ = levels([(8000, 8000, 3000, 2000)], (1024, 1440)).geometry(1)
    assert box_of(regions[0]) == (8000 - 4096, 8000 - 4096, 3000 + 2 * 4096, 2000 + 2 * 4096), box_of(regions[0])


def t_small_region_holds_a_window() -> None:
    query: np.ndarray = np.zeros((1024, 1440, 3), dtype=np.uint8)
    for photo, want in ((None, ()), ((1024, 1440), (0, 90, 180, 270))):
        lv: SlideLevels = levels([(8000, 8000, 900, 900)], photo)
        got: Tuple[int, ...] = tuple(lv.fitting_rotations(0, lv.query_dims(query)))
        assert got == want, (photo, got, want)


def t_frame_mismatch() -> None:
    boxes: List[Tuple[int, int, int, int]] = [(5000, 6000, 3000, 2000), (100, 50, 3000, 2000)]
    a: List[PatchGrid] = levels(boxes, None).geometry(0)[1]
    b: List[PatchGrid] = levels(boxes, None).geometry(0)[1]
    c: List[PatchGrid] = levels(boxes, (1024, 1440)).geometry(0)[1]
    d: List[PatchGrid] = levels(boxes[:1], None).geometry(0)[1]
    assert frame_mismatch(a, b) is None
    assert isinstance(frame_mismatch(a, c), str)
    assert isinstance(frame_mismatch(a, d), str)


def t_config_expand() -> None:
    old: str = dataclasses.replace(PHASETILES_RECIPES['localphase'], expand_edge=False).identity_id()
    assert old == RetrieverPhaseTilesConfig().identity_id(), 'expand_edge = False must be the baseline id'
    assert PHASETILES_RECIPES['localphase'].identity_id() != old, 'expand_edge = True must be another id'


def t_query_too_long() -> None:
    check_edge(1024, 96, 1024, 1440)                                  # 720 + 96 = 816 <= 1024
    check_edge(1024, 96, 1856, 1000)                                  # 928 + 96 = 1024: the longest that is supported
    rejects(lambda: check_edge(1024, 96, 1000, 1858), 'edge_px')      # 929 + 96 = 1025
    rejects(lambda: check_edge(1024, 96, 2000, 500), 'edge_px')
    check_edge(0, 96, 5000, 5000)                                     # 0 = the boxes as they are: not checked


def t_lattice_cell_is_the_query_centre() -> None:
    assert centre_cells(1440, 8) == 90 and centre_cells(1024, 8) == 64
    assert lattice_cells([0, 256, 512], 0, 1440, 8).tolist() == [90, 122, 154]        # 720 px, not the tile grid's 640
    assert lattice_cells([0, 256, 512], 0, 1024, 8).tolist() == [64, 96, 128]
    assert lattice_cells([0, 256], 128, 1440, 8).tolist() == [106, 138]               # the offset lattice: half a tile in
    # run reads where window_scores writes: a window whose top-left is a lattice start has shift 0
    for extent in (1024, 1440, 1100):
        assert (lattice_cells([0, 256], 0, extent, 8) - centre_cells(extent, 8)).tolist() == [0, 32]


def t_shift_puts_the_origin_on_the_top_left() -> None:
    frame = levels([(5000, 6000, 6144, 5120)], None).frame(0)
    grid: PatchGrid = frame.grids[0]
    half: int = TILE // 2 // 8
    for h, w in ((1024, 1440), (1440, 1024), (1100, 1300)):                            # the turned query's size
        rows_q, cols_q = h // TILE, w // TILE
        for lattice in ('main', 'offset'):
            n_r, n_c = grid.lattice_dims(lattice)
            n_r, n_c = n_r - rows_q + 1, n_c - cols_q + 1
            lo: int = grid._half(lattice)
            yi: np.ndarray = lattice_cells(grid._main_row_starts[:n_r], lo, h, 8)
            xi: np.ndarray = lattice_cells(grid._main_col_starts[:n_c], lo, w, 8)
            for tx, ty in ((1000, 808), (1128, 936), (1256, 1064), (2048, 1024), (2176, 1152), (2296, 1272)):   # top-lefts, multiples of 8
                py, px = ty // 8 + centre_cells(h, 8), tx // 8 + centre_cells(w, 8)    # the cell window_scores keeps this window at
                row, col = int(np.abs(yi - py).argmin()), int(np.abs(xi - px).argmin())
                assert abs(int(yi[row]) - py) <= half and abs(int(xi[col]) - px) <= half, (h, w, lattice, tx, ty)
                c = PooledCandidate(0, lattice, row, col, 0, 1.0, shift=((px - int(xi[col])) * 8, (py - int(yi[row])) * 8))
                assert frame.origin_l0(c) == (5000 + tx, 6000 + ty), (h, w, lattice, tx, ty, frame.origin_l0(c))


def t_lattice_covers_every_top_left() -> None:
    for extent in (1024, 1440, 1100):
        q: int = extent // TILE
        starts: List[int] = list(range(0, 5120, TILE))                                 # a 5120 px side: 20 tiles
        cells: np.ndarray = lattice_cells(starts[:len(starts) - q + 1], 0, extent, 8)  # the main lattice alone
        for t in range(0, starts[len(starts) - q] + 1, 8):                             # every top-left up to the last lattice window's
            assert int(np.abs(cells - (t // 8 + centre_cells(extent, 8))).min()) <= TILE // 2 // 8, (extent, t)


def zncc_reference(region: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """`zncc_maps` as it was before the spectra were split (the backup's body), the reference the split is held to."""
    c_, big_h, big_w = region.shape
    _, _, h, w = queries.shape
    q: torch.Tensor = (queries - queries.mean(dim=(2, 3), keepdim=True)).double()
    qn: torch.Tensor = q.pow(2).sum(dim=(1, 2, 3)).sqrt().clamp(min=1e-12)
    r64: torch.Tensor = region.double()
    spec: torch.Tensor = torch.fft.rfft2(r64)
    corr: torch.Tensor = torch.fft.irfft2((spec[None] * torch.fft.rfft2(q, s=(big_h, big_w)).conj()).sum(1), s=(big_h, big_w))
    corr = corr[:, :big_h - h + 1, :big_w - w + 1]
    s1: torch.Tensor = box_sum(r64, h, w)
    s2: torch.Tensor = box_sum(r64 * r64, h, w)
    var: torch.Tensor = (s2 - s1.pow(2) / (h * w)).sum(0, keepdim=True)
    valid: torch.Tensor = var > 1e-12
    out: torch.Tensor = torch.where(valid, corr / (var.clamp(min=1e-12).sqrt() * qn[:, None, None]), torch.zeros_like(corr))
    return out.float()


DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def t_zncc_split_is_bitwise() -> None:
    torch.manual_seed(0)
    for C, H, W, n in ((6, 96, 120, 3), (6, 128, 128, 12), (3, 70, 64, 2)):
        region: torch.Tensor = torch.randn(C, H, W, device=DEVICE).half().float()
        region[:, :40, :40] = 0                                                        # a block of zeros: the valid = False path
        tiles: torch.Tensor = torch.randn(n, C, 32, 32, device=DEVICE)
        ref: torch.Tensor = zncc_reference(region, tiles)
        assert torch.equal(zncc_maps(region, tiles), ref), (C, H, W, n)
        qs: QuerySpectra = QuerySpectra(tiles)
        rs = region_spectrum(region, 32, 32)
        assert torch.equal(zncc_of(rs, qs), ref) and torch.equal(zncc_of(rs, qs), ref), (C, H, W, n)   # the second time: the kept spectra


def t_spec_cache_gb_is_not_identity() -> None:
    rec: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
    assert dataclasses.replace(rec, spec_cache_gb=0.0).identity_id() == rec.identity_id()
    rejects(lambda: RetrieverPhaseTilesConfig(spec_cache_gb=-1.0), 'spec_cache_gb')


def t_localphase_keeps_its_identity_parts() -> None:
    """The parts of `phasetiles:localphase`: a field at its baseline writes none (`source` is None), the class and `expand_edge` are all there
    is. Naming a map (`MAPS`) and a source must not move them."""
    assert PHASETILES_RECIPES['localphase'].identity_parts() == ['retriever="RetrieverPhaseTilesConfig"', 'expand_edge=true'], \
        PHASETILES_RECIPES['localphase'].identity_parts()
    assert PHASETILES_RECIPES['congruency'].identity_parts() == ['retriever="RetrieverPhaseTilesConfig"', 'expand_edge=true', 'rep="congruency"']


def t_grey_map_is_the_pooled_grey_image() -> None:
    """`phasetiles:grey` is one channel: the grey image averaged on `cell` px cells."""
    cfg: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['grey']
    assert cfg.rep == 'grey'
    torch.manual_seed(0)
    grey: torch.Tensor = torch.rand(512, 512) * 255.0
    got: torch.Tensor = phase_map(grey, cfg)
    assert got.shape == (1, 64, 64), got.shape
    assert torch.equal(got, TF.avg_pool2d(grey[None, None], 8)[0])


def t_phase_maps_keep_their_bits() -> None:
    """`localphase` and `congruency` maps equal `monogenic_signals` + `avg_pool2d` called directly (the registry changed nothing)."""
    torch.manual_seed(1)
    grey: torch.Tensor = torch.rand(512, 512) * 255.0
    for rep in ('localphase', 'congruency'):
        cfg: RetrieverPhaseTilesConfig = PHASETILES_RECIPES[rep]
        direct: torch.Tensor = monogenic_signals(grey[None], (rep,), cfg.freqs, cfg.pc_scales, cfg.lg_sigma, cfg.taper_px)[rep][0]
        want: torch.Tensor = TF.avg_pool2d(direct[None], cfg.cell)[0]
        assert torch.equal(phase_map(grey, cfg), want), rep


def t_stitch_gives_back_the_map_the_tiles_were_cut_from() -> str:
    torch.manual_seed(0)
    side, step, dim, ny, nx = 7, 4, 8, 5, 6
    shape: Tuple[int, int] = (step * (ny - 1) + side, step * (nx - 1) + side)
    truth: torch.Tensor = torch.randn(shape[0], shape[1], dim)
    keep: List[Tuple[int, int]] = [(y, x) for y in range(ny) for x in range(nx) if (y, x) not in ((0, 0), (2, 3))]
    lat: torch.Tensor = torch.stack([truth[step * y:step * y + side, step * x:step * x + side] for y, x in keep])
    gy: torch.Tensor = torch.tensor([y for y, _ in keep], dtype=torch.int64)
    gx: torch.Tensor = torch.tensor([x for _, x in keep], dtype=torch.int64)
    out: torch.Tensor = stitch(lat, gy, gx, tent(side, step), step, shape).permute(1, 2, 0)
    covered: torch.Tensor = torch.zeros(shape, dtype=torch.bool)
    for y, x in keep:
        covered[step * y:step * y + side, step * x:step * x + side] = True
    assert tuple(out.shape) == (shape[0], shape[1], dim) and bool((~covered).any())
    assert float((out[covered] - truth[covered]).abs().max()) < 1e-5, 'a covered cell is the map it was cut from'
    assert float(out[~covered].abs().max()) == 0.0, 'a cell no tile covers is 0'
    assert torch.allclose(tent(7, 4), torch.tensor([.25, .5, .75, 1., .75, .5, .25]))
    rejects(lambda: tent(9, 4), 'tent')
    return f'{len(keep)} tiles, {int((~covered).sum())} cells uncovered'


def cosine_by_hand(region: torch.Tensor, kernel: torch.Tensor, y: int, x: int) -> float:
    w: torch.Tensor = region[:, y:y + kernel.shape[1], x:x + kernel.shape[2]].double().flatten()
    q: torch.Tensor = kernel.double().flatten()
    den: float = float(w.norm() * q.norm())
    return 0.0 if den < 1e-6 else float(w @ q) / den


def t_block_cosine_is_the_plain_cosine() -> str:
    torch.manual_seed(0)
    chans, big_h, big_w, t = 6, 40, 50, 7
    region: torch.Tensor = torch.randn(chans, big_h, big_w, device=DEVICE)
    region[:, 10:25, 20:35] = 0                                                       # a block of zeros: the valid = False path
    where: List[Tuple[int, int]] = [(3, 4), (30, 40), (0, 0), (33, 43), (26, 5)]
    tiles: torch.Tensor = torch.stack([region[:, y:y + t, x:x + t] for y, x in where])
    cosine: FeatureCosine = FeatureCosine('block-cosine')
    out: torch.Tensor = cosine.match(cosine.block(region.permute(1, 2, 0), t), cosine.kernels(tiles.permute(0, 2, 3, 1)))
    assert tuple(out.shape) == (len(where), big_h - t + 1, big_w - t + 1), tuple(out.shape)
    for j, (y, x) in enumerate(where):
        assert float(out[j, y, x]) >= 0.9999, (j, float(out[j, y, x]))
    worst: float = 0.0
    for j in range(len(where)):
        for y in range(0, big_h - t + 1, 3):
            for x in range(0, big_w - t + 1, 3):
                worst = max(worst, abs(float(out[j, y, x]) - cosine_by_hand(region, tiles[j], y, x)))
    assert worst < 1e-5, worst
    assert float(out[:, 12, 22].abs().max()) == 0.0, 'a window of zeros scores 0'
    assert float(out.max()) <= 1 + 1e-4, float(out.max())
    return f'worst difference to the cosine by hand {worst:.2e}'


# ── the slidewin latent-map search on a synthetic slide ───────────────────────

LAT_CELL: int = 32                                                  # px of a latent cell (`latent-map-move96`: 8 x 8 cells a 256 px tile)
LAT_TILE_CELLS: int = 8
LAT_PR: int = 2                                                     # the tiles' move, in cells (move_px = 64; the search's reach)
LAT_STRIDE_PX: int = 384                                            # the query's tile stride: tiles 12 cells apart, a gap of 4 holds any two moves
LAT_QUERY_CELLS: Tuple[int, int] = (32, 36)                         # the query, 1024 x 1152 px: 3 x 3 tiles at cells (0, 12, 24) x (2, 14, 26)
LAT_SLIDE_CELLS: Tuple[int, int] = (64, 72)
LAT_TILE_AT_Y: Tuple[int, ...] = (0, 12, 24)
LAT_TILE_AT_X: Tuple[int, ...] = (2, 14, 26)
LAT_AT: Tuple[int, int] = (13, 21)                                  # the planted window's top-left cell: on no lattice (a multiple of 8) at all
LAT_MOVE_Y: Tuple[int, ...] = (-2, -1, 0, 2, 1, -2, 1, 0, 2)        # every tile its own move (row-major), both extremes +-pr taken on both axes
LAT_MOVE_X: Tuple[int, ...] = (2, -2, 1, 0, -1, 2, -2, 1, -1)


class StubLatentMap:
    """The `BlockMapProvider` of `CoaeLatentMap` without a network: a cell's vector is a fixed random projection of its mean colour; the query
    tile, the block and the match are the real ones (`FeatureCosine`, 'block-cosine')."""

    margin_px: int = 256
    step_px: int = 128
    tile_cells: int = LAT_TILE_CELLS
    dtype: torch.dtype = torch.float32
    channels: int = 16
    model: Optional[Any] = None

    def __init__(self) -> None:
        gen: torch.Generator = torch.Generator().manual_seed(0)
        self.proj: torch.Tensor = torch.randn(3, self.channels, generator=gen)
        self.cosine: FeatureCosine = FeatureCosine('block-cosine')

    def block_map(self, rgb: np.ndarray) -> torch.Tensor:
        x: torch.Tensor = torch.as_tensor(np.ascontiguousarray(rgb)).float() / 255 - 0.5
        hc, wc = int(x.shape[0]) // LAT_CELL, int(x.shape[1]) // LAT_CELL
        pooled: torch.Tensor = x[:hc * LAT_CELL, :wc * LAT_CELL].reshape(hc, LAT_CELL, wc, LAT_CELL, 3).mean(dim=(1, 3))
        return (pooled @ self.proj).permute(2, 0, 1).contiguous()                        # [C, hc, wc]

    def tile_maps(self, img: np.ndarray, tl: np.ndarray) -> torch.Tensor:
        tile: int = LAT_TILE_CELLS * LAT_CELL
        return torch.stack([self.block_map(img[y:y + tile, x:x + tile]) for y, x in tl])  # [n, C, t, t]

    def query(self, tiles: torch.Tensor) -> UnitKernels:
        return self.cosine.kernels(tiles.permute(0, 2, 3, 1))

    def block(self, sub: torch.Tensor) -> FeatureBlock:
        return self.cosine.block(sub.permute(1, 2, 0), self.tile_cells)

    def match(self, block: FeatureBlock, query: UnitKernels) -> torch.Tensor:
        return self.cosine.match(block, query)


def latent_search(provider: StubLatentMap) -> Tuple[BlockMapCells, SlideSearch]:
    """The slidewin latent-map search (`BlockMapCells` + `SlideSearch`, move 64 px) on the CPU, with `provider` for the network."""
    geo: CellGeometry = CellGeometry(kind='block-map', cell_px=LAT_CELL, tile_cells=LAT_TILE_CELLS, sheets=(0,), norm='block-cosine')
    layout: SearchLayout = SearchLayout(query_stride=LAT_STRIDE_PX, expand_edge=False, read_px=MAP_READ_PX, block_px=0, cache_gb=MAP_CACHE_GB)
    cells: BlockMapCells = BlockMapCells(geo, layout, lambda: provider, torch.device('cpu'), 0, TILE, True)
    search: SlideSearch = SlideSearch(cells, layout, move_px=LAT_PR * LAT_CELL, score='mean', tile_size=TILE, overlap=True, raw_topk=1000,
                                      min_sep_tiles=1.0)
    return cells, search


def cell_pixels(colours: torch.Tensor) -> np.ndarray:
    """[H, W, 3] uint8 colours -> the image whose every cell is one flat colour."""
    return colours.repeat_interleave(LAT_CELL, 0).repeat_interleave(LAT_CELL, 1).numpy()


def planted_slide(provider: StubLatentMap, move_y: Sequence[int], move_x: Sequence[int]) -> Tuple[np.ndarray, torch.Tensor]:
    """`(query, slide map [C, Hc, Wc])`: random cells, the query's nine tiles pasted in at `LAT_AT` plus each tile's own move."""
    gen: torch.Generator = torch.Generator().manual_seed(1)
    query: torch.Tensor = torch.randint(0, 256, (*LAT_QUERY_CELLS, 3), generator=gen, dtype=torch.uint8)
    slide: torch.Tensor = torch.randint(0, 256, (*LAT_SLIDE_CELLS, 3), generator=gen, dtype=torch.uint8)
    j: int = 0
    for oy in LAT_TILE_AT_Y:
        for ox in LAT_TILE_AT_X:
            y, x = LAT_AT[0] + oy + move_y[j], LAT_AT[1] + ox + move_x[j]
            slide[y:y + LAT_TILE_CELLS, x:x + LAT_TILE_CELLS] = query[oy:oy + LAT_TILE_CELLS, ox:ox + LAT_TILE_CELLS]
            j += 1
    return cell_pixels(query), provider.block_map(cell_pixels(slide))


def t_scores_cached_is_bitwise() -> str:
    provider: StubLatentMap = StubLatentMap()
    cells, search = latent_search(provider)
    query, sheet = planted_slide(provider, LAT_MOVE_Y, LAT_MOVE_X)
    key: Tuple[int, int, int] = (0, 0, 0)
    for rot in (0, 90):
        cells.spectra, cells.spectra_bytes = {}, 0
        qc: QueryCells = cells.query(query, rot)
        ref: torch.Tensor = search.scores(sheet, qc, None, False)[0]                    # no key: nothing kept, nothing read
        a: torch.Tensor = search.scores(sheet, qc, key, False)[0]                       # the first time: written to the cache
        assert len(cells.spectra) > 0, rot
        hits0: int = cells.spectra_hits
        b: torch.Tensor = search.scores(sheet, qc, key, False)[0]                       # the second time: read back
        assert cells.spectra_hits > hits0, rot
        assert torch.equal(a, ref) and torch.equal(b, ref), rot
    cells.spectra, cells.spectra_bytes, cells.spectra_budget = {}, 0, 0                # a full budget: made and not kept
    c: torch.Tensor = search.scores(sheet, qc, key, False)[0]
    assert torch.equal(c, ref) and len(cells.spectra) == 0 and cells.spectra_skipped > 0
    return f'{int(torch.isfinite(ref).sum())} finite cells equal'


def t_a_planted_window_is_found_by_the_latent_map_search() -> str:
    provider: StubLatentMap = StubLatentMap()
    cells, search = latent_search(provider)
    query, sheet = planted_slide(provider, LAT_MOVE_Y, LAT_MOVE_X)
    qc: QueryCells = cells.query(query, 0)
    scores: torch.Tensor = search.scores(sheet, qc, None, False)[0]
    ay, ax = centre_cells(int(query.shape[0]), LAT_CELL), centre_cells(int(query.shape[1]), LAT_CELL)      # a window's score sits at its centre
    best: Tuple[int, int] = divmod(int(scores.flatten().argmax()), int(scores.shape[1]))
    at: Tuple[int, int] = (LAT_AT[0] + ay, LAT_AT[1] + ax)
    err_px: int = max(abs(best[0] - at[0]), abs(best[1] - at[1])) * LAT_CELL
    assert float(scores.max()) >= 0.999, float(scores.max())
    assert float(scores[at]) >= 0.999, float(scores[at])
    assert err_px <= LAT_CELL, (best, at)
    far_y: List[int] = list(LAT_MOVE_Y)
    far_y[0] = LAT_PR + 1                                                                # one tile moved more than the search reaches
    far_query, far_sheet = planted_slide(provider, far_y, LAT_MOVE_X)
    far: torch.Tensor = search.scores(far_sheet, cells.query(far_query, 0), None, False)[0]
    assert float(far[at]) < 0.999, float(far[at])
    return f'planted at cell {LAT_AT}: best {best} (error {err_px} px), score {float(scores[at]):.6f}'


def main() -> int:
    print('phasetiles region growth')
    check('growth 0 is the box',               t_edge_zero_is_the_box)
    check('every side grows',                  t_edge_grows_every_side)
    check('growing stops at the canvas',       t_edge_stops_at_the_canvas)
    check('growth is level px',                t_edge_is_level_px)
    check('a small region holds a window',     t_small_region_holds_a_window)
    check('frame mismatch',                    t_frame_mismatch)
    check('config: expand_edge and identity',  t_config_expand)
    check('a query too long raises',           t_query_too_long)
    check('lattice cell is the query centre',  t_lattice_cell_is_the_query_centre)
    check('shift puts origin on the top-left', t_shift_puts_the_origin_on_the_top_left)
    check('lattice covers every top-left',     t_lattice_covers_every_top_left)
    check('zncc split is bitwise',             t_zncc_split_is_bitwise)
    check('spec_cache_gb is not identity',     t_spec_cache_gb_is_not_identity)
    check('localphase keeps its id parts',     t_localphase_keeps_its_identity_parts)
    check('grey map is the pooled grey image', t_grey_map_is_the_pooled_grey_image)
    check('phase maps keep their bits',        t_phase_maps_keep_their_bits)
    check('stitch gives the map back',        t_stitch_gives_back_the_map_the_tiles_were_cut_from)
    check('block-cosine is the plain cosine',  t_block_cosine_is_the_plain_cosine)
    check('latent-map cached scores are bitwise', t_scores_cached_is_bitwise)
    check('a planted window is found',         t_a_planted_window_is_found_by_the_latent_map_search)

    bad: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(bad)}/{len(_RESULTS)} passed')
    if bad:
        print('failed: ' + ', '.join(bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
