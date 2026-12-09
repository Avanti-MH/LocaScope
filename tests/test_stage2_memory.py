#!/usr/bin/env python3
"""Unit test for stage 2's memory record (`StageInterface.Stage2Memory`, `MapHolder`): the map a method keeps for its search, worked out two ways.

    python tests/test_stage2_memory.py

Small fake slide and mask, no slide opened and no encoder loaded: the maps are made by hand on the grids the real search uses. Held:

    map_bytes == map_formula_bytes   for the feature grids (slidewin), the phase maps (phasetiles), the window vectors (winembed), Full Scan's mask
    the record of a stage 2 entry has a `memory` object, and the output table and the entry's id are the same with or without it
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from locascope.baselines.FullScan import FULLSCAN_RECIPES, FullScan
from locascope.cli.bench.BenchCommon import Tables, status
from locascope.core.backbones.TileEncoder import encoder_config
from locascope.core.cache import Cache
from locascope.core.stage2_retrieval.Context import LevelFeatures, SlideLevels
from locascope.core.stage2_retrieval.Retriever import EncoderPool, Retriever
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import PHASETILES_RECIPES, PixelMap, RetrieverPhaseTilesConfig
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import BlockMapCells, TileCells
from locascope.core.stage2_retrieval.RetrieverWinEmbed import VECTOR_DTYPE, WindowEmbeddings
from locascope.core.stage2_retrieval.StageInterface import MapHolder, Stage2Memory
from locascope.core.tiles.PatchingLib import FeaturesMap, PatchGrid, WsiFeaturesMap, region_grids
from locascope.core.tiles.TissueMask import TissueRegion

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []

TILE: int = 256
KEYS: Tuple[str, ...] = ('map_bytes', 'map_shape', 'map_dtype', 'map_formula_bytes', 'gpu_peak_bytes', 'host_rss_delta_bytes', 'searched_px2')


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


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


BOXES: List[Tuple[int, int, int, int]] = [(5000, 6000, 3000, 2000), (100, 50, 2500, 1800)]


def slide_levels(photo: Optional[Tuple[int, int]]) -> SlideLevels:
    """The slide's levels: the boxes as they are for photo None, else grown by the short side of a photo of that (h, w)."""
    lv: SlideLevels = SlideLevels(FakeWsi(), FakeMask(BOXES), TILE, True, photo is not None)
    if photo is not None:
        lv.fit_photo(np.zeros((photo[0], photo[1], 3), np.uint8))
    return lv


def check_report(holder: MapHolder) -> Dict[str, Any]:
    """The `memory` object of `holder` after one measured call; its keys and its two sizes."""
    meter: Stage2Memory = Stage2Memory()
    meter.enter()
    meter.leave(None)
    mem: Dict[str, Any] = meter.report(holder)
    assert tuple(mem) == KEYS, tuple(mem)
    assert mem['map_bytes'] > 0, 'the fixture holds no map'
    assert mem['map_bytes'] == mem['map_formula_bytes'], (mem['map_bytes'], mem['map_formula_bytes'])
    return mem


# ── tests ─────────────────────────────────────────────────────────────────────

def t_slidewin_feature_grids() -> str:
    cells: TileCells = TileCells(encoder_config('uni2', pooling='cls_avg').with_model(dtype='fp16'), TILE, True, torch.device('cpu'),
                                 EncoderPool(torch.device('cpu')), 0, None)
    lv: SlideLevels = slide_levels(None)
    regions, grids = lv.geometry(1)
    maps: List[FeaturesMap] = [FeaturesMap(g, torch.randn(len(g), 24)) for g in grids]
    feats: WsiFeaturesMap = WsiFeaturesMap(regions, maps, ds=4.0, level=1, tile_size=TILE, overlap=True)
    tensors: List[Tuple[torch.Tensor, torch.Tensor]] = [(m.main_feature_grid(), m.overlap_feature_grid()) for m in feats]
    cells._held[1] = LevelFeatures(level=1, ds=4.0, regions=list(regions), grids=list(grids), features=feats, tensors=tensors)
    mem: Dict[str, Any] = check_report(cells)
    return f'{mem["map_bytes"]} bytes'


def t_phasetiles_maps() -> str:
    cfg: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
    cells: BlockMapCells = BlockMapCells(cfg.geometry(), cfg.layout(), lambda: PixelMap(cfg, torch.device('cpu')), torch.device('cpu'), 0,
                                         cfg.tile_size, cfg.overlap)
    cells.levels = slide_levels((1024, 1440) if cfg.expand_edge else None)
    channels: int = 3 * len(cfg.freqs)
    made: List[Optional[torch.Tensor]] = [torch.zeros(channels, int(g.height) // cfg.cell, int(g.width) // cfg.cell, dtype=torch.float16)
                                          for g in cells.levels.geometry(1)[1]]
    cells.maps[1] = made
    mem: Dict[str, Any] = check_report(cells)
    assert mem['map_dtype'] == ['torch.float16'], mem['map_dtype']
    return f'{mem["map_bytes"]} bytes'


def t_winembed_vectors() -> str:
    lv: SlideLevels = slide_levels(None)
    grids: List[PatchGrid] = lv.geometry(1)[1]
    emb: WindowEmbeddings = WindowEmbeddings('none', 256)
    shape: Tuple[int, int] = (1, 1)   # the fixture's lattices are smaller than 2 x 3: a 1 x 1 window holds a vector on every cell
    for region, g in enumerate(grids):
        for lattice, (rows, cols) in (('main', (g.grid_rows, g.grid_cols)), ('offset', (g.overlap_rows, g.overlap_cols))):
            emb.vectors[(region, lattice, shape)] = torch.zeros(max(rows - shape[0] + 1, 0), max(cols - shape[1] + 1, 0), 32, dtype=VECTOR_DTYPE)   # a lattice smaller than the window holds no window (the formula clamps the same)

    class Holder(Retriever):
        def map_tensors(self) -> List[Any]:
            return emb.map_tensors()

        def map_formula_bytes(self) -> int:
            return emb.map_formula_bytes(grids)

    mem: Dict[str, Any] = check_report(Holder.__new__(Holder))
    return f'{mem["map_bytes"]} bytes'


def t_fullscan_mask() -> str:
    class FakeSlideMask:
        mask: np.ndarray = np.ones((300, 200), dtype=np.uint8)

    gs: FullScan = FullScan(FULLSCAN_RECIPES['ds8'], None, None)       # type: ignore[arg-type]
    assert gs.map_tensors() == [] and gs.map_formula_bytes() == 0
    gs.slide_mask = FakeSlideMask()                                    # type: ignore[assignment]
    mem: Dict[str, Any] = check_report(gs)
    assert mem['map_bytes'] == 300 * 200, mem['map_bytes']
    return f'{mem["map_bytes"]} bytes'


def t_default_holder_is_empty() -> None:
    class Plain(Retriever):
        pass

    plain: Retriever = Plain.__new__(Plain)
    assert plain.map_tensors() == [] and plain.map_formula_bytes() == 0


def t_record_carries_memory_and_nothing_else_moves() -> None:
    rec: Dict[str, Any] = {'id': 'abc', 'parts': ['x=1'], 'upstream': {}, 'versions': {}, 'env': {}}
    memory: Dict[str, Any] = dict(map_bytes=1, map_shape=[[1]], map_dtype=['torch.float16'], map_formula_bytes=1, gpu_peak_bytes=0,
                                  host_rss_delta_bytes=0, searched_px2=1.0)
    old: str = Cache.RESULT_DIR
    with tempfile.TemporaryDirectory() as root:
        Cache.RESULT_DIR = root
        try:
            outputs: List[bytes] = []
            records: List[Dict[str, Any]] = []
            for with_memory in (False, True):
                entry: Any = Cache.Address(f'J{int(with_memory)}', slide='s', seg='g', region='r', photos='p', stage1='level0').entry('stage2')
                tab: Tables = Tables(entry, 'abc', rec, ('output',))
                tab.add('output', 0, [dict(rank=1, score=0.5)])
                if with_memory:
                    tab.memory = memory
                tab.write()
                outputs.append(entry.path('output', 'abc', '.csv').read_bytes())
                records.append(entry.stored('abc') or {})
                assert status(entry, 'abc', rec, ('output',)) == 'hit', 'a record with memory is not a hit'
            assert outputs[0] == outputs[1], 'the output table changed'
            assert 'memory' not in records[0] and records[1]['memory'] == memory, records
            assert records[0]['id'] == records[1]['id'] == 'abc'
            assert {k: v for k, v in records[1].items() if k != 'memory'} == records[0]
            with open(entry.path('output', 'abc', '.csv'), newline='') as f:
                assert list(csv.DictReader(f))[0]['rank'] == '1'
        finally:
            Cache.RESULT_DIR = old


def main() -> int:
    print('stage 2 memory record')
    check('slidewin: feature grids',          t_slidewin_feature_grids)
    check('phasetiles: phase maps',           t_phasetiles_maps)
    check('winembed: window vectors',         t_winembed_vectors)
    check('fullscan: the tissue mask',        t_fullscan_mask)
    check('default holder is empty',          t_default_holder_is_empty)
    check('record has memory, nothing else moves', t_record_carries_memory_and_nothing_else_moves)
    bad: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(bad)}/{len(_RESULTS)} passed')
    if bad:
        print('failed: ' + ', '.join(bad))
        print('FAILED (exit 1)')
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
