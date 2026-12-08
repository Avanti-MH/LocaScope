#!/usr/bin/env python3
"""Tests for WinViT (`core/networks/WinViTNet.py`, `training/WinViT/`): the network, its checkpoints, the geometry and the losses of its training.

    python tests/TestRetriever/test_winvit.py

No slide, no encoder, no GPU. The networks are tiny, with random weights (the LayerScales and the pool's content term made non-zero where the
test is about what they switch on): what is tested is what must be true of ANY weights -- a window of the slide and a query laid out the same way
embed alike, nothing looks past a window's edge, the network at its start is the anchors' mean of the projected tiles through `G`, the 512-dimensional
file is the first rows of the 1024-dimensional one, a checkpoint holds the network and nothing of the training's -- and the pieces of the training that
have a definition: the near-zone labels, the turn of the photo, the twin photo's geometry, the rank loss, the sub-tile jitter, the code of a run, the PCA of `G`.
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
import tempfile
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
import torch.nn.functional as F                                  # noqa: E402

from locascope.cli.bench.BenchCommon import query_grid_centre, turned_to_photo     # noqa: E402
from locascope.core.networks.Checkpoints import build_rerank_from_checkpoint, save_rerank_checkpoint   # noqa: E402
from locascope.core.networks.WinViTNet import RoPE2D, WinViT, WinViTCfg                 # noqa: E402
from locascope.core.query_sim.FovSupply import FOV_RECIPES, FovSupply                   # noqa: E402
from locascope.core.query_sim.camera import photo_rng                                   # noqa: E402
from locascope.core.query_sim.pipeline import simulate_pair, simulate_with_gt            # noqa: E402
from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings           # noqa: E402
from locascope.core.tiles.TileSampler import SAMPLER_RECIPES, SampleMeta, TileSampler   # noqa: E402
from locascope.training.WinEmbed.Embed import prepare_visit                             # noqa: E402
from locascope.training.WinEmbed.Labels import LABEL_ZONES, Boxes, LabelConfig, Labels, label_windows   # noqa: E402
from locascope.training.WinEmbed.Losses import pool_softmax_loss                        # noqa: E402
from locascope.training.WinEmbed.fit_proj import CovAccumulator, covariance, principal_rows   # noqa: E402
from locascope.training.WinEmbed.Visits import take_timers                              # noqa: E402
from locascope.training.WinViT.Geometry import PLACERS, SubTileJitter                    # noqa: E402
from locascope.training.WinViT.Losses import DEFAULT_WEIGHTS, LOSSES, MONITORS, FovBatch, FovOutputs, LossCfg, monitored, rank_loss, weighted   # noqa: E402
from locascope.training.WinViT.Diagnose import (MASK_COUNTS, PROBES, AttnDistanceProbe, FovView, GammaProbe, MaskProbe, QueryVariant, Row, ShuffleProbe,   # noqa: E402
                                                attention_stats, branch_shares, masked_query, shuffle_permutation, shuffled_query, short_names)
from locascope.training.WinEmbed.Embed import ROTATIONS                                   # noqa: E402
from locascope.training.WinViT.Negatives import NEGATIVES, Pool, RandomLevel, WinViTFov, WinViTVisit, label_pool, window_box, window_boxes   # noqa: E402
from locascope.training.WinViT.Mechanisms import MECHANISMS, check_code, embedder_name, is_embedder, mechanism_code   # noqa: E402
from locascope.training.WinViT import Resume                                              # noqa: E402
from locascope.training.WinViT.train import (FovDraw, Trainee, draw_step, forward_pools, loss_of_draws,   # noqa: E402
                                             make_optimizer, make_trainee, pooled_r1, query_vector, save_models)

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


SHAPES: Tuple[Tuple[int, int], ...] = ((4, 4), (4, 5), (5, 4), (5, 5))
F_DIM: int = 6


def small_cfg(**kw: Any) -> WinViTCfg:
    '''A network small enough for the CPU: 8-wide tokens, 2 heads of 4, out_dim 32.'''
    fields: Dict[str, Any] = dict(in_dim=F_DIM, dim=8, depth=2, heads=2, mlp_ratio=2.0, anchors=5, sigma=0.3, out_dim=32)
    fields.update(kw)
    return WinViTCfg(**fields)


def random_model(seed: int = 0, **kw: Any) -> WinViT:
    '''A network with every weight random, the LayerScales and the pool's content term not zero.'''
    torch.manual_seed(seed)
    model: WinViT = WinViT(small_cfg(**kw))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.4)
        model.tile_mean.copy_(torch.randn(F_DIM) * 0.1)
    return model.eval()


def start_model(seed: int = 0) -> WinViT:
    '''A network at its start: random `P`, `tile_mean`, `G` and pool queries, LayerScales and beta 0.'''
    model: WinViT = random_model(seed)
    with torch.no_grad():
        for blk in model.blocks:
            blk.gamma1.zero_()
            blk.gamma2.zero_()
        model.pool.beta.zero_()
    return model


def grid_of(rows: int, cols: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(rows, cols, F_DIM, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def t_a_window_of_the_slide_and_a_query_are_one_function() -> str:
    model: WinViT = random_model()
    grid: torch.Tensor = grid_of(9, 10)
    for shape in SHAPES:
        a, b = shape
        w: torch.Tensor = model.windows(grid, shape)
        assert tuple(w.shape) == (9 - a + 1, 10 - b + 1, 32), w.shape
        assert float((w.norm(dim=-1) - 1.0).abs().max()) < 1e-4, 'unit vectors'
        for r, c in ((0, 0), (3, 4), (9 - a, 10 - b)):
            q: torch.Tensor = model.query(grid[r:r + a, c:c + b])
            assert float((w[r, c] - q).abs().max()) < 1e-4, (shape, r, c)
    assert tuple(model.windows(grid_of(3, 3), (4, 4)).shape) == (0, 0, 32), 'a grid smaller than the window has none'
    return 'windows(grid)[r, c] == query(grid[r:r+a, c:c+b]) for 4 shapes'


@torch.no_grad()
def t_nothing_looks_past_the_windows_edge() -> str:
    model: WinViT = random_model(2)
    grid: torch.Tensor = grid_of(9, 10, seed=3)
    shape: Tuple[int, int] = (4, 5)
    before: torch.Tensor = model.windows(grid, shape)
    other: torch.Tensor = grid.clone()
    other[7, 2] += 5.0                                    # the window at (2, 1) covers rows 2..5, columns 1..5: row 7 is outside it
    after: torch.Tensor = model.windows(other, shape)
    assert float((before[2, 1] - after[2, 1]).abs().max()) < 1e-6, 'a tile outside the window changed its vector'
    assert float((before[4, 2] - after[4, 2]).abs().max()) > 1e-4, 'a window that holds the tile did not change'
    return 'a changed tile moves the windows that hold it and no other'


@torch.no_grad()
def t_the_network_at_its_start_is_the_anchors_mean_of_the_projected_tiles_through_G() -> str:
    model: WinViT = start_model(4)
    g: int = model.cfg.anchors
    sigma: float = model.cfg.sigma
    for shape in SHAPES:
        a, b = shape
        tiles: torch.Tensor = grid_of(a, b, seed=5 + a + b)
        h: torch.Tensor = (F.normalize(tiles, dim=-1) - model.tile_mean) @ model.P.weight.T            # [a, b, dim]
        z: List[torch.Tensor] = []
        for iy in range(g):
            for ix in range(g):
                u: float = -0.8 + 1.6 * ix / (g - 1)
                v: float = -0.8 + 1.6 * iy / (g - 1)
                cx: float = u * b / 2.0
                cy: float = v * a / 2.0
                logit: List[float] = []
                for r in range(a):
                    for c in range(b):
                        px: float = c - (b - 1) / 2.0
                        py: float = r - (a - 1) / 2.0
                        logit.append(-((px - cx) ** 2 + (py - cy) ** 2) / (2.0 * sigma ** 2))
                w: torch.Tensor = torch.softmax(torch.tensor(logit), dim=0)
                z.append((w[:, None] * h.reshape(a * b, -1)).sum(0))
        want: torch.Tensor = F.normalize(model.G(torch.cat(z)[None]), dim=-1)[0]
        got: torch.Tensor = model.query(tiles)
        assert float((want - got).abs().max()) < 1e-4, (shape, float((want - got).abs().max()))
    tokens: torch.Tensor = torch.randn(1, 25, model.cfg.dim)
    weights: torch.Tensor = model.pool.weights(tokens, model.coords((5, 5), torch.device('cpu')), (5, 5))[0]
    centre: int = (g * g) // 2
    assert float(weights[centre, centre]) > 0.95, float(weights[centre, centre])
    return f'normalize(G . concat(anchor weights x P(t - mu))); the centre anchor of a 5x5 window holds {float(weights[centre, centre]):.3f} on its own tile'


@torch.no_grad()
def t_rope_sees_only_relative_positions() -> str:
    model: WinViT = random_model(6)
    coords: torch.Tensor = model.coords((4, 5), torch.device('cpu'))
    h0: torch.Tensor = torch.randn(3, 20, model.cfg.dim, generator=torch.Generator().manual_seed(7))
    base: torch.Tensor = model.tokens(h0, coords)
    shifted: torch.Tensor = model.tokens(h0, coords + torch.tensor([3.7, -2.1]))
    assert float((base - shifted).abs().max()) < 1e-4, 'the same constant added to every coordinate changed the output'
    spread: torch.Tensor = model.tokens(h0, coords * 1.3)
    assert float((base - spread).abs().max()) > 1e-3, 'other relative positions gave the same output'
    rope: RoPE2D = RoPE2D(4, 1.5, 32.0)
    x: torch.Tensor = torch.randn(1, 2, 3, 4)
    turned: torch.Tensor = rope.rotate(x, rope.angles(torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, -1.0]])[None, None].expand(1, 2, 3, 2)))
    assert float((turned[..., 0, :] - x[..., 0, :]).abs().max()) < 1e-6, 'position 0 is not turned'
    assert abs(float(turned.norm()) - float(x.norm())) < 1e-4, 'a rotation keeps the length'
    return 'coordinates + c: same output; coordinates x 1.3: another'


@torch.no_grad()
def t_the_512_file_is_the_first_512_rows_of_the_1024_one() -> str:
    model: WinViT = random_model(8)
    small: WinViT = model.truncated(16)
    assert small.cfg.out_dim == 16 and tuple(small.G.weight.shape)[0] == 16
    grid: torch.Tensor = grid_of(8, 9, seed=9)
    for shape in ((4, 5), (5, 4)):
        full: torch.Tensor = model.windows(grid, shape)
        cut: torch.Tensor = small.windows(grid, shape)
        want: torch.Tensor = F.normalize(full[..., :16], dim=-1)
        assert float((want - cut).abs().max()) < 1e-4, float((want - cut).abs().max())
    try:
        model.truncated(64)
        raise AssertionError('a wider file than the network was made')
    except ValueError:
        pass
    return 'truncated(16) == normalize(v[:16])'


@torch.no_grad()
def t_a_checkpoint_holds_the_network_and_none_of_the_trainings_parts() -> str:
    model: WinViT = random_model(10)
    trainee: Trainee = make_trainee(model)
    assert list(trainee.state_dict()) == [f'net.{k}' for k in model.state_dict()], 'the trainee holds the network and nothing else'
    grid: torch.Tensor = grid_of(9, 10, seed=11)
    with tempfile.TemporaryDirectory() as d:
        path: str = save_rerank_checkpoint(os.path.join(d, 'v.pt'), model=model, arch='winvit', pooling='cls', encoder='Uni2CoAE+RPV2', epoch=3, val={},
                                           run_args={}, extra={'embedder': 'vit1024-RankInfoNCE+SubJitter'}).as_posix()
        back, ckpt = build_rerank_from_checkpoint(path, 'cpu')
        assert ckpt['arch'] == 'winvit' and isinstance(back, WinViT) and back.cfg == model.cfg, back.cfg
        for key in ckpt['state']:
            assert not key.startswith(('aux', 'decoder', 'recon', 'pair', 'place', 'cat', 'mask')) and 'mask_token' not in key, key
        for shape in ((4, 5), (5, 4)):
            assert torch.equal(model.windows(grid, shape), back.windows(grid, shape)), 'the rebuilt network embeds differently'
        loaded: torch.nn.Module = WindowEmbeddings(path, 7, 'vit1024-RankInfoNCE+SubJitter').loaded('cpu', 'cls')
        assert isinstance(loaded, WinViT)
        for wrong in ('', 'anc1024', 'pca1024'):
            try:
                WindowEmbeddings(path, 7, wrong).loaded('cpu', 'cls')
                raise AssertionError(f'a file of vit1024 was taken for {wrong!r}')
            except ValueError as e:
                assert 'holds the embedder' in str(e), e
    return 'arch winvit; the weights of the network only; the embedder is checked'


def t_turned_to_photo_is_the_table_query_grid_centre_used() -> str:
    class Camera:
        def output_to_level0(self, x0: int, y0: int, u: float, v: float, rot_deg: float = 0.0, scale: float = 1.0) -> Tuple[float, float]:
            return (u, v)

    shape: Tuple[int, int, int] = (1024, 1440, 3)                       # H, W: a 5 x 4 grid at 256 px (1440 = 5 x 256 + 160)
    expected: Dict[int, Tuple[float, float]] = {0: (640.0, 512.0), 1: (800.0, 512.0), 2: (800.0, 512.0), 3: (640.0, 512.0)}      # the table as it was written in query_grid_centre
    for k, want in expected.items():
        params: Dict[str, float] = {'rot_deg': float((-90 * k) % 360), 'angle_jitter': 0.0, 'scale': 1.0}
        got: Tuple[float, float] = query_grid_centre(Camera(), 0, 0, params, shape, 256)
        assert got == want, (k, got, want)
    for k in range(4):
        assert turned_to_photo(k, 10.0, 20.0, 1440, 1024) == {0: (10.0, 20.0), 1: (1440 - 20.0, 10.0), 2: (1440 - 10.0, 1024 - 20.0), 3: (20.0, 1024 - 10.0)}[k]
    return 'query_grid_centre unchanged for 4 turns'


def t_the_twin_of_a_pair_is_the_old_second_exposure_bit_for_bit() -> str:
    gap: Any = FOV_RECIPES['bench'].gap
    twin_gap: Any = type(gap)(**{**{f: getattr(gap, f) for f in gap.__dataclass_fields__}, 'photometric': False})
    assert twin_gap.photometric is False and gap.photometric is True
    raw_rng: np.random.Generator = np.random.default_rng(5)
    for i in range(6):
        raw: np.ndarray = raw_rng.integers(0, 256, size=(700, 700, 3), dtype=np.uint8)
        key: Tuple[Any, ...] = (i, 1000 + 7 * i, 2000 + 3 * i, '1', 0)
        out: np.ndarray
        twin: np.ndarray
        params: Dict[str, Any]
        out, twin, params = simulate_pair(raw, gap, rng=photo_rng(*key), output_wh=(360, 256), mpp=0.5)
        old_out, old_params = simulate_with_gt(raw, gap, rng=photo_rng(*key), output_wh=(360, 256), mpp=0.5)
        old_twin, old_twin_params = simulate_with_gt(raw, twin_gap, rng=photo_rng(*key), output_wh=(360, 256), mpp=0.5)
        assert np.array_equal(out, old_out) and params == old_params, 'the photo of a pair is the photo'
        assert np.array_equal(twin, old_twin), 'the twin of a pair is the second exposure of the old path'
        for name in ('rot_deg', 'angle_jitter', 'scale', 'stage_shift_dx', 'stage_shift_dy'):
            assert params[name] == old_twin_params[name], name
    return '6 pairs: photo == simulate_with_gt, twin == simulate_with_gt(photometric False), bit for bit'


def losses_fixture(n: int = 40, seed: int = 0) -> Tuple[List[FovBatch], List[FovOutputs], LossCfg]:
    g: torch.Generator = torch.Generator().manual_seed(seed)
    pos: torch.Tensor = torch.zeros(n, dtype=torch.bool)
    pos[3] = True
    near: torch.Tensor = torch.zeros(n, dtype=torch.bool)
    near[[5, 6]] = True
    target: torch.Tensor = torch.zeros(n)
    target[[5, 6]] = torch.tensor([0.3, 0.1])
    cfg: LossCfg = LossCfg()
    batch: FovBatch = FovBatch(pos=pos, near=near, target=target)
    scores: Dict[int, torch.Tensor] = {d: (torch.rand(n, generator=g) * 2 - 1).requires_grad_() for d in cfg.prefixes}
    return [batch], [FovOutputs(scores=scores)], cfg


def t_the_losses_mean_what_they_say() -> str:
    batch, outputs, cfg = losses_fixture()
    b: FovBatch = batch[0]
    # rank: the pool softmax, on each prefix, the mean
    direct: float = float(torch.stack([pool_softmax_loss(outputs[0].scores[d], b.pos, torch.ones_like(b.pos), cfg.temperature, b.near, b.target)
                                       for d in cfg.prefixes]).mean())
    assert abs(float(rank_loss(batch, outputs, cfg)) - direct) < 1e-6, (float(rank_loss(batch, outputs, cfg)), direct)
    total, parts = weighted(('rank',), DEFAULT_WEIGHTS, batch, outputs, cfg)
    assert abs(float(total) - direct) < 1e-6 and abs(parts['rank'] - direct) < 1e-6, (float(total), parts)
    assert set(LOSSES) == {'rank'} and set(DEFAULT_WEIGHTS) == {'rank'} and set(MONITORS) <= set(LOSSES), 'the registry holds the one loss that is trained'
    assert monitored(('rank',), batch, outputs, cfg) == {}, 'rank has no monitor'
    return 'rank == pool_softmax_loss on each prefix, averaged; the registry holds rank only'


def fake_visit(grid: torch.Tensor, tile_l0: float = 256.0) -> WinViTVisit:
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    xs: np.ndarray = np.arange(cols, dtype=np.float64) * tile_l0
    ys: np.ndarray = np.arange(rows, dtype=np.float64) * tile_l0
    return WinViTVisit(grids={(0, 'main'): grid}, origin={}, tile_l0=tile_l0, fovs=[], xy={(0, 'main'): (xs, ys)})


def fake_fov(model: WinViT, grid: torch.Tensor, qrow: int, qcol: int, shape: Tuple[int, int]) -> WinViTFov:
    queries: Dict[int, torch.Tensor] = {}
    for rot in (0, 90, 180, 270):
        a, b = shape if rot in (0, 180) else (shape[1], shape[0])
        queries[rot] = grid[qrow:qrow + a, qcol:qcol + b].clone()
    where: Boxes = Boxes(truth=np.zeros(4), fov=np.zeros(4), rotation=0, centre=((qcol + shape[1] / 2.0) * 256.0, (qrow + shape[0] / 2.0) * 256.0),
                         answers=(((0, 'main', qrow, qcol, 0), (qcol * 256, qrow * 256)),))
    return WinViTFov(queries=queries, where=where, slide='s', level=0, index=0)


@torch.no_grad()
def t_the_trainings_scores_are_the_inferences_vectors() -> str:
    model: WinViT = random_model(12)
    grid: torch.Tensor = grid_of(12, 14, seed=13)
    visit: WinViTVisit = fake_visit(grid)
    fov: WinViTFov = fake_fov(model, grid, 3, 4, (4, 5))
    keys: List[Tuple[int, str, int, int, int]] = [(0, 'main', 3, 4, 0), (0, 'main', 0, 0, 0), (0, 'main', 7, 9, 90), (0, 'main', 2, 2, 180), (0, 'main', 5, 3, 270)]
    none: torch.Tensor = torch.zeros(len(keys), dtype=torch.bool)
    draw: FovDraw = FovDraw(fov=fov, pool=Pool(keys=keys, pos=none, near=none, target=torch.zeros(len(keys))))
    scores: Dict[int, torch.Tensor] = forward_pools(model, visit, [draw], (16, 32), torch.device('cpu'))[0]
    for i, (_, _, row, col, rot) in enumerate(keys):
        a, b = fov.queries[rot].shape[:2]
        v_w: torch.Tensor = model.windows(grid, (a, b))[row, col]
        v_q: torch.Tensor = model.query(fov.queries[rot])
        assert abs(float(scores[32][i]) - float(v_w @ v_q)) < 1e-4, (i, float(scores[32][i]), float(v_w @ v_q))
        want16: float = float(F.normalize(v_w[:16], dim=0) @ F.normalize(v_q[:16], dim=0))
        assert abs(float(scores[16][i]) - want16) < 1e-4
    assert float(scores[32][0]) > 0.999, 'the window the query was cut from scores 1'
    return 'forward_pools scores == windows() . query() for 5 windows at 4 rotations (two window shapes), 2 prefixes'


def with_truth(fov: WinViTFov, qrow: int, qcol: int, shape: Tuple[int, int]) -> WinViTFov:
    '''`fov` (a `fake_fov` cut at `qrow`, `qcol`) with the truth box of the query's own window at rotation 0 (tiles of 256 px).'''
    a, b = shape
    fov.where = replace(fov.where, truth=np.array([qcol * 256.0, qrow * 256.0, (qcol + b) * 256.0, (qrow + a) * 256.0]))
    return fov


def t_the_near_zones_label_the_windows_around_the_truth_and_nothing_is_left_out() -> str:
    model: WinViT = random_model(60)
    grid: torch.Tensor = grid_of(30, 30, seed=61)
    visit: WinViTVisit = fake_visit(grid)
    fov: WinViTFov = with_truth(fake_fov(model, grid, 10, 10, (4, 5)), 10, 10, (4, 5))
    keys: List[Tuple[int, str, int, int, int]] = [(0, 'main', 10, 10 + dx, 0) for dx in range(6)] + [(0, 'main', 10, 10, 90), (0, 'main', 10, 12, 180)]
    boxes: np.ndarray = window_boxes(visit, fov, keys)
    rotation: np.ndarray = np.array([k[4] for k in keys])
    lab: Labels = label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(), 0.0)
    assert lab.pos.tolist() == [True] + [False] * 7, lab.pos
    assert not bool(lab.ignore.any()), 'the near zones ignore nothing'
    assert lab.near.tolist() == [False, True, True, False, False, False, False, False] and lab.neg.tolist() == [False, False, False, True, True, True, True, True], lab.near
    assert lab.soft[1] > 0.0 and lab.soft[2] > 0.0 and float(lab.soft[3:].sum()) == 0.0
    try:
        label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(zones='nope'), 0.0)
        raise AssertionError('an unknown zones name was accepted')
    except KeyError:
        pass
    assert set(LABEL_ZONES) == {'near'}, 'the registry holds the one rule a run uses'
    pool: Pool = label_pool(visit, fov, list(keys), LabelConfig())
    assert pool.keys == keys and pool.masked == 0, 'a pool holds every window it was given'
    return 'near 1 and 2 tiles from the answer with a soft target, 3 and beyond and the wrong rotations negative; nothing ignored; the pool keeps every window'


def t_a_window_in_two_pools_is_embedded_once_and_scores_as_alone() -> str:
    model: WinViT = random_model(64)
    cpu: torch.device = torch.device('cpu')
    grid: torch.Tensor = grid_of(12, 14, seed=65)
    visit: WinViTVisit = fake_visit(grid)
    fov_a: WinViTFov = fake_fov(model, grid, 3, 4, (4, 5))
    fov_b: WinViTFov = fake_fov(model, grid, 5, 2, (4, 5))
    shared: List[Tuple[int, str, int, int, int]] = [(0, 'main', 1, 1, 0), (0, 'main', 6, 7, 90), (0, 'main', 2, 8, 180), (0, 'main', 4, 4, 270)]
    keys_a: List[Tuple[int, str, int, int, int]] = [(0, 'main', 3, 4, 0)] + shared + [(0, 'main', 8, 9, 0)]
    keys_b: List[Tuple[int, str, int, int, int]] = [(0, 'main', 5, 2, 0)] + shared[::-1] + [(0, 'main', 0, 5, 180)]

    def draw_of(fov: WinViTFov, keys: List[Tuple[int, str, int, int, int]]) -> FovDraw:
        none: torch.Tensor = torch.zeros(len(keys), dtype=torch.bool)
        return FovDraw(fov=fov, pool=Pool(keys=keys, pos=none, near=none, target=torch.zeros(len(keys))))

    draws: List[FovDraw] = [draw_of(fov_a, keys_a), draw_of(fov_b, keys_b)]
    take_timers()
    together_scores: List[Dict[int, torch.Tensor]] = forward_pools(model, visit, draws, (16, 32), cpu)
    timers: Dict[str, float] = take_timers()
    assert timers['pool_windows'] < timers['pool_entries'] and timers['pool_entries'] == float(len(keys_a) + len(keys_b)), timers
    worst: float = 0.0
    for j, d in enumerate(draws):
        alone_scores: List[Dict[int, torch.Tensor]] = forward_pools(model, visit, [d], (16, 32), cpu)
        for dim in (16, 32):
            worst = max(worst, float((together_scores[j][dim] - alone_scores[0][dim]).abs().max()))
    assert worst < 1e-5, worst
    return f'{timers["pool_windows"]:.0f} windows embedded for {timers["pool_entries"]:.0f} entries; scores equal the alone ones to {worst:.1e}'


def t_the_pool_without_near_windows_is_the_plain_multi_positive_infonce() -> str:
    g: torch.Generator = torch.Generator().manual_seed(11)
    logit: torch.Tensor = torch.randn(30, generator=g, requires_grad=True)
    pos: torch.Tensor = torch.zeros(30, dtype=torch.bool)
    pos[[2, 9]] = True
    near: torch.Tensor = torch.zeros(30, dtype=torch.bool)
    loss: torch.Tensor = pool_softmax_loss(logit, pos, torch.ones_like(pos), 0.05, near, torch.zeros(30))
    loss.backward()
    z: torch.Tensor = logit.detach() / 0.05
    want: float = float(torch.logsumexp(z, 0) - torch.logsumexp(z[pos], 0))
    assert math.isfinite(float(loss)) and abs(float(loss) - want) < 1e-5, (float(loss), want)
    assert logit.grad is not None and bool(torch.isfinite(logit.grad).all()) and float(logit.grad.abs().max()) > 0.0
    return f'no near window: the loss is -log(sum over the answers / sum over the pool) = {want:.4f}, the gradient is finite'


def t_prepare_visit_knows_the_near_zones_only() -> str:
    visit: WinViTVisit = fake_visit(grid_of(12, 14, seed=70))
    try:
        prepare_visit(visit, LabelConfig(zones='overlap'))
        raise AssertionError('WinEmbed\'s broadcast labels took the overlap zones')
    except NotImplementedError:
        pass
    return 'Embed.prepare_visit refuses zones other than near'


def t_the_candidate_sources_draw_windows_that_exist() -> str:
    model: WinViT = random_model(14)
    grid: torch.Tensor = grid_of(12, 14, seed=15)
    visit: WinViTVisit = fake_visit(grid)
    fov: WinViTFov = fake_fov(model, grid, 3, 4, (4, 5))
    rng: np.random.Generator = np.random.default_rng(0)
    keys: List[Tuple[int, str, int, int, int]] = RandomLevel(300).draw(visit, fov, rng)
    assert len(keys) == 300
    for _, _, row, col, rot in keys:
        a, b = fov.queries[rot].shape[:2]
        assert 0 <= row <= 12 - a and 0 <= col <= 14 - b, (row, col, rot)
    assert len({k[4] for k in keys}) == 4, 'every rotation is drawn'
    assert set(NEGATIVES) == {'slidewin_top', 'random_level'}, 'the registry holds the two sources a run uses'
    return '300 random windows inside the grid at 4 rotations'


def t_the_pca_of_g_gives_uncorrelated_outputs_by_decreasing_variance() -> str:
    fd: int = 10                                         # the tile feature is wider than `dim`, as P is a PCA down to `dim`
    cfg: WinViTCfg = small_cfg(in_dim=fd, anchors=3, out_dim=12)
    torch.manual_seed(3)
    model: WinViT = WinViT(cfg).eval()
    a, b = 4, 4
    coords: torch.Tensor = model.coords((a, b), torch.device('cpu'))
    tiles: torch.Tensor = F.normalize(torch.randn(600, a * b, fd) + torch.randn(1, 1, fd) * 0.7, dim=-1)
    # P: the PCA of the unit tiles
    t_acc: CovAccumulator = CovAccumulator(fd, 'cpu', compute=torch.float64)
    t_acc.add(tiles.reshape(-1, fd).double())
    t_mean, t_cov = covariance(t_acc.total, t_acc.gram, float(t_acc.n))
    rows, _ = principal_rows(t_cov, cfg.dim)
    with torch.no_grad():
        model.tile_mean.copy_(t_mean.float())
        model.P.weight.copy_(rows.float())
        z: torch.Tensor = model.pooled(model.tokens(model.embed_tiles(tiles), coords), coords, (a, b))
    z_acc: CovAccumulator = CovAccumulator(int(z.shape[1]), 'cpu', compute=torch.float64)
    z_acc.add(z.double())
    z_mean, z_cov = covariance(z_acc.total, z_acc.gram, float(z_acc.n))
    g_rows, evals = principal_rows(z_cov, cfg.out_dim)
    with torch.no_grad():
        model.G.weight.copy_(g_rows.float())
        model.G.bias.copy_((-(g_rows @ z_mean)).float())
        out: torch.Tensor = model.G(z).double()
    cov: torch.Tensor = torch.cov(out.T, correction=0)
    off: float = float((cov - torch.diag(torch.diag(cov))).abs().max())
    assert off < 1e-3, off
    var: torch.Tensor = torch.diag(cov)
    assert bool((var[:-1] >= var[1:] - 1e-9).all()), 'the variance falls from the first output to the last'
    assert float(out.mean(dim=0).abs().max()) < 1e-3, 'G is centred: the bias is -G mean'
    assert abs(float(var[0]) - float(evals[0])) < 1e-4
    return f'off-diagonal covariance of G(z) {off:.1e}; variances descending'


def t_pooled_r1_weights_the_groups_by_their_number() -> str:
    figures: Dict[str, Dict[str, float]] = {'bench/vit1024': {'R@1': 0.5, 'n': 100}, 'bench-real/vit1024': {'R@1': 1.0, 'n': 300}, 'bench/anc1024': {'R@1': 0.1, 'n': 100}}
    r1, n = pooled_r1(figures, 'vit1024')
    assert abs(r1 - 0.875) < 1e-9 and n == 400, (r1, n)
    assert pooled_r1(figures, 'vit512')[1] == 0
    return 'R@1 of vit1024 over two sources: 0.875'


class FakeSupply:
    '''A supply whose `shifted(meta, dx, dy)` moves the meta when `rule(dx, dy)` and says None otherwise.'''

    def __init__(self, rule: Callable[[int, int], bool]) -> None:
        self.rule: Callable[[int, int], bool] = rule

    def shifted(self, meta: Any, dx: int, dy: int) -> Optional[Any]:
        return SimpleNamespace(x=meta.x + dx, y=meta.y + dy, ds=meta.ds) if self.rule(dx, dy) else None


def t_the_jitter_is_uniform_over_one_tile_and_falls_back_one_tile_at_a_time() -> str:
    meta: Any = SimpleNamespace(x=1000, y=2000, ds=2.0)
    t: int = 512                                                       # 256 px tile x ds 2
    rng: np.random.Generator = np.random.default_rng(0)
    jit: SubTileJitter = SubTileJitter(256)
    always: FakeSupply = FakeSupply(lambda dx, dy: True)
    xs: List[int] = []
    ys: List[int] = []
    for _ in range(10000):
        out: Any = jit(always, meta, rng)
        xs.append(out.x - 1000)
        ys.append(out.y - 2000)
    assert min(xs) >= 0 and max(xs) < t and min(ys) >= 0 and max(ys) < t, (min(xs), max(xs), min(ys), max(ys))
    for axis in (xs, ys):
        share: np.ndarray = np.histogram(axis, bins=10, range=(0, t))[0] / 10000.0
        assert bool(((share > 0.08) & (share < 0.12)).all()), share
    assert jit.moved == 10000 and jit.kept == 0
    only_back: FakeSupply = FakeSupply(lambda dx, dy: dx < 0 and dy >= 0)            # only the attempt one tile back on x fits
    jit2: SubTileJitter = SubTileJitter(256)
    out2: Any = jit2(only_back, meta, rng)
    assert -t <= out2.x - 1000 < 0 and 0 <= out2.y - 2000 < t and jit2.moved == 1 and jit2.kept == 0, (out2, jit2.moved, jit2.kept)
    jit3: SubTileJitter = SubTileJitter(256)
    assert jit3(FakeSupply(lambda dx, dy: False), meta, rng) is meta and jit3.kept == 1 and jit3.moved == 0, 'a FoV that cannot move stays'
    assert PLACERS['lattice'](256) is None and isinstance(PLACERS['subtile'](256), SubTileJitter)
    uni_jit: Any = PLACERS['subtile'](224)                                 # the tile is the retriever's: UNI reads 224 px
    u: int = 448                                                           # 224 px tile x ds 2
    uni_xs: List[int] = []
    for _ in range(2000):
        uni_xs.append(uni_jit(always, meta, rng).x - 1000)
    assert min(uni_xs) >= 0 and max(uni_xs) < u and max(uni_xs) > 384,(min(uni_xs), max(uni_xs))
    return 'dx, dy uniform on [0, tile) in 10 bins of 8..12 %; the fall-back goes one tile back; a FoV that cannot move stays and is counted'


def t_a_supply_moves_a_position_only_where_the_sampler_allows_one() -> str:
    class Sampler:
        def fits(self, x: int, y: int, plan: Any) -> bool:
            return 0 <= x < 5000 and 0 <= y < 5000

    supply: FovSupply = object.__new__(FovSupply)
    supply._plans = [SimpleNamespace(rung_ds=2.0, level=1, stack_kind='F')]
    supply._sampler = Sampler()
    meta: SampleMeta = SampleMeta(slide='s', ds=2.0, level=1, x=100, y=200, tile_size=256, read_size=512, footprint_l0=1000)
    moved: Optional[SampleMeta] = supply.shifted(meta, 30, -40)
    assert moved is not None and (moved.x, moved.y) == (130, 160) and moved.footprint_l0 == 1000 and (meta.x, meta.y) == (100, 200)
    assert supply.shifted(meta, 6000, 0) is None and supply.shifted(meta, 0, -300) is None
    try:
        supply.shifted(replace(meta, ds=4.0), 1, 1)
        raise AssertionError('a position of a rung the plan does not have was moved')
    except KeyError:
        pass

    class Wsi:
        def read_region_rgb(self, *args: Any) -> None:
            return None

    bare: TileSampler = TileSampler(Wsi(), None, SAMPLER_RECIPES['lattice'])
    try:
        bare.fits(0, 0, supply._plans[0])
        raise AssertionError('a sampler with no mask answered')
    except RuntimeError:
        pass
    return 'shifted: the moved meta where the sampler says yes, None where no, an error for an unknown rung; fits needs the mask'


@torch.no_grad()
def t_a_masked_query_vector_is_made_of_the_visible_tiles_only() -> str:
    model: WinViT = random_model(40)
    grid: torch.Tensor = grid_of(4, 5, seed=41)
    full: torch.Tensor = torch.ones(20, dtype=torch.bool)
    assert float((query_vector(model, grid, full) - model.query(grid)).abs().max()) < 1e-5, 'all tiles visible: the inference\'s vector'
    assert float((query_vector(model, grid, None) - model.query(grid)).abs().max()) < 1e-7
    part: torch.Tensor = full.clone()
    part[7] = False
    v: torch.Tensor = query_vector(model, grid, part)
    assert float((v - model.query(grid)).abs().max()) > 1e-4 and abs(float(v.norm()) - 1.0) < 1e-4
    other: torch.Tensor = grid.clone()
    other[1, 2] += 5.0                                                # tile 7 = (1, 2): not given to the network
    assert float((query_vector(model, other, part) - v).abs().max()) < 1e-6, 'a tile that is masked does not change the vector'
    return 'visible all: model.query; one tile hidden: another unit vector that does not read it'


def run_settings(**kw: Any) -> Dict[str, Any]:
    '''The settings a code is read from: the flags of `train.parse_own` at rank, lattice placement, `kw` changed.'''
    out: Dict[str, Any] = dict(losses=['rank'], negatives=['slidewin_top', 'random_level'], place='lattice')
    out.update(kw)
    return out


def t_the_code_of_a_run_is_the_abbreviations_of_its_mechanisms_in_the_tables_order() -> str:
    assert '+'.join(MECHANISMS) == 'RankInfoNCE+SubJitter', '+'.join(MECHANISMS)
    assert all(a.isascii() and a.isalpha() for a in MECHANISMS), 'an abbreviation is ASCII letters only: the arm grammar splits on - + : @'
    assert mechanism_code(run_settings()) == 'RankInfoNCE', 'rank, no jitter'
    assert mechanism_code(run_settings(place='subtile')) == 'RankInfoNCE+SubJitter', 'sub-tile placement'
    assert mechanism_code(run_settings(place='subtile', zones='overlap', shared=8, attn_heads=2, neg_nograd=True)) == 'RankInfoNCE+SubJitter', 'a key of a deleted mechanism is not read'
    # every loss and placer of the registries is accounted for: one switch, one abbreviation (a new one without a row fails here)
    for name in PLACERS:
        assert mechanism_code(run_settings(place=name)) == 'RankInfoNCE' + ('+SubJitter' if name == 'subtile' else ''), name
    assert set(LOSSES) == {'rank'}, 'a new loss needs a mechanism row'
    try:
        mechanism_code({'losses': ['rank']})
        raise AssertionError('settings that lack a key were read')
    except KeyError:
        pass
    return 'RankInfoNCE, SubJitter; the table is the registry'


def t_a_trained_embedder_is_vit_width_code_and_a_wrong_code_is_refused() -> str:
    code: str = 'RankInfoNCE+SubJitter'
    assert embedder_name(1024, code) == f'vit1024-{code}' and embedder_name(512, 'RankInfoNCE') == 'vit512-RankInfoNCE'
    for width, bad in ((1024, 'RankInfoNCE+Nope'), (1024, 'SubJitter+RankInfoNCE'), (1024, 'RankInfoNCE+RankInfoNCE'), (1024, ''), (256, code), (1024, 'infonce'),
                       (1024, 'RDCA'), (1024, 'RankInfoNCE+'), (1024, 'RankInfoNCE-SubJitter'), (1024, 'RankInfoNCE+SubJitterX')):
        try:
            embedder_name(width, bad)
            raise AssertionError(f'vit{width}-{bad!r} was accepted')
        except ValueError:
            pass
    # a retired mechanism's name is READ (weights on disk, the arm grammar) and never WRITTEN (the trainer's `embedder_name`, `check_code` without `reading`)
    olds: Tuple[str, ...] = ('vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlSoft+SubJitter', 'vit512-RankInfoNCE+SwDistill+CatInfoNCE+OA+CVC', 'vit1024-RankInfoNCE+OSA+CVCF+SubJitter+NegNoGrad',
                             'vit1024-RankInfoNCE+SwDistill+OSA+CVCF', 'vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlMask+SubJitter', 'vit512-RankInfoNCE+SelfNeg+SharedNeg+OvlGrade+SubJitter',
                             'vit1024-RankVCReg+SubJitter')
    for old in olds:
        assert is_embedder(old), old
        width_text: str
        old_code: str
        width_text, old_code = old[3:].split('-', 1)
        for refused in (lambda: embedder_name(int(width_text), old_code), lambda: check_code(old_code)):
            try:
                refused()
                raise AssertionError(f'training with the retired name {old} was accepted')
            except ValueError:
                pass
    for gone in ('RankNCEVCReg', 'CatCos', 'VCReg', 'OSAphs', 'TokCorr', 'TopoAlign', 'NRP', 'NearNeg', 'MQR'):
        try:
            is_embedder(f'vit1024-RankInfoNCE+{gone}+SubJitter')
            raise AssertionError(f'{gone}, deleted with no file naming it, was read')
        except ValueError:
            pass
    for bad in ('vit1024-RankInfoNCE+SubJitter+OvlSoft', 'vit1024-RankInfoNCE+OvlMask+OvlSoft+SubJitter', 'vit1024-RankInfoNCE+RankVCReg', 'vit1024-RankInfoNCE+OvlMask+OvlGrade+SubJitter'):
        try:
            is_embedder(bad)
            raise AssertionError(f'{bad} was accepted')
        except ValueError:
            pass
    assert is_embedder(f'vit1024-{code}') and not is_embedder('vit1024') and not is_embedder('pca512') and not is_embedder('anc1024')
    try:
        is_embedder('vit1024-SubJitter+RankInfoNCE')
        raise AssertionError('abbreviations out of order were accepted')
    except ValueError:
        pass
    return f'vit1024-{code}; {len(olds)} retired codes read and never written; the nine deleted names refused'


@torch.no_grad()
def t_a_saved_checkpoints_embedder_equals_its_files_embedder() -> str:
    model: WinViT = random_model(12, out_dim=1024)
    with tempfile.TemporaryDirectory() as d:
        args: SimpleNamespace = SimpleNamespace(out=d, train_datasets=['@pure-train'], tag='', encoder='Uni2CoAE+RPV2', pooling='cls', written='')
        own: SimpleNamespace = SimpleNamespace(losses=['rank'], negatives=['slidewin_top', 'random_level'], init='start.pt', place='subtile')
        for which in ('last', 'best'):
            save_models(args, own, model, which, 3, {})
        names: List[str] = sorted(os.listdir(os.path.join(d, 'weights', 'WinViT')))
        assert not any(n.endswith('.tmp') for n in names), names
        assert len(names) == 4, names
        for name in names:
            found = re.match(r'^pure-train--Uni2CoAE\+RPV2--cls--(vit\d+-[A-Za-z+.]+)--(best|last)\.pt$', name)
            assert found is not None, name
            path: str = os.path.join(d, 'weights', 'WinViT', name)
            _, ckpt = build_rerank_from_checkpoint(path, 'cpu')
            assert ckpt['extra']['embedder'] == found.group(1) == f'vit{ckpt["hparams"]["out_dim"]}-RankInfoNCE+SubJitter', (name, ckpt['extra']['embedder'])
            WindowEmbeddings(path, 7, found.group(1)).loaded('cpu', 'cls')
    return ', '.join(names)


def t_a_step_of_several_fovs_is_its_fovs_one_at_a_time() -> str:
    cpu: torch.device = torch.device('cpu')
    model: WinViT = random_model(90)
    grid: torch.Tensor = grid_of(12, 14, seed=91)
    visit: WinViTVisit = fake_visit(grid)
    trainee: Trainee = make_trainee(model)
    trainee.train()
    cfg: LossCfg = LossCfg(prefixes=(16, 32))
    names: Tuple[str, ...] = ('rank',)
    weights: Dict[str, float] = dict(DEFAULT_WEIGHTS)
    fovs: List[WinViTFov] = [with_truth(fake_fov(model, grid, 3, 4, (4, 5)), 3, 4, (4, 5)), with_truth(fake_fov(model, grid, 5, 2, (4, 5)), 5, 2, (4, 5)),
                             with_truth(fake_fov(model, grid, 2, 6, (5, 4)), 2, 6, (5, 4))]
    draws: List[FovDraw] = draw_step(visit, fovs, [RandomLevel(30)], LabelConfig(), np.random.default_rng(0))
    assert len(draws) == 3 and all(bool(d.pool.pos.any()) for d in draws), 'every FoV has its answer in the pool'
    keys: List[Tuple[int, str, int, int, int]] = list(draws[0].pool.keys)
    assert np.allclose(window_boxes(visit, draws[0].fov, keys), np.stack([window_box(visit, draws[0].fov, k) for k in keys])), 'the boxes are the one-by-one ones'

    def one_by_one() -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        trainee.zero_grad(set_to_none=True)
        losses: List[torch.Tensor] = [loss_of_draws(trainee, visit, [d], cfg, names, weights, cpu)[0] for d in draws]
        mean: torch.Tensor = torch.stack(losses).mean()
        mean.backward()
        return mean, {n: p.grad.clone() for n, p in trainee.named_parameters() if p.grad is not None}

    batched_loss: torch.Tensor
    batched_grad: Dict[str, torch.Tensor]
    batched_loss, _ = loss_of_draws(trainee, visit, draws, cfg, names, weights, cpu)
    trainee.zero_grad(set_to_none=True)
    batched_loss.backward()
    batched_grad = {n: p.grad.clone() for n, p in trainee.named_parameters() if p.grad is not None}
    single_loss, single_grad = one_by_one()
    assert abs(float(batched_loss) - float(single_loss)) < 1e-5, (float(batched_loss), float(single_loss))
    assert set(batched_grad) == set(single_grad) and len(batched_grad) > 0
    worst: float = max(float((batched_grad[n] - single_grad[n]).abs().max()) for n in batched_grad)
    assert worst < 1e-5, worst
    return f'3 FoVs (two grid shapes) batched == one by one: loss {float(batched_loss):.5f}, largest gradient difference {worst:.1e}'


def t_a_saved_state_restores_the_run() -> str:
    cpu: torch.device = torch.device('cpu')

    def build(seed: int) -> Tuple[Trainee, torch.optim.Optimizer, Any, np.random.Generator]:
        trainee: Trainee = make_trainee(random_model(seed))
        opt: torch.optim.Optimizer = make_optimizer(trainee, 1e-2, 0.1, 0.01, cpu)
        sched: Any = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4)
        return trainee, opt, sched, np.random.default_rng(5)

    trainee, opt, sched, rng = build(100)
    loss: torch.Tensor = sum((p ** 2).sum() for p in trainee.parameters())                      # type: ignore[assignment]
    loss.backward()
    opt.step()
    sched.step()
    rng.random(7)
    saved_args: Dict[str, Any] = {'epochs': 4, 'embed_lr': 1e-4, 'rank': 0, 'device': 'cpu'}
    with tempfile.TemporaryDirectory() as tmp:
        path: str = os.path.join(tmp, 'state', 'run--resume.pt')
        Resume.save(path, Resume.RunState(epoch_done=1, trainee=trainee.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                          rng=[Resume.rng_state(rng, cpu)], best=0.25, best_epoch=1, world=1,
                                          code='RankInfoNCE', args=saved_args, wandb_id='abc', how='fresh'))
        assert not os.path.exists(path + '.tmp'), 'moved over, not left'
        state: Resume.RunState = Resume.load(path)
    trainee2, opt2, sched2, rng2 = build(101)
    same: Resume.ResumeReport = Resume.compare_run(state, 1, 'RankInfoNCE', {**saved_args, 'rank': 3, 'device': 'cuda:3'}, {'trainee': state.trainee},
                                                   {'trainee': trainee2.state_dict()})
    assert same.kind == 'resume' and not same.warnings, same.warnings                                      # the flags that may differ do
    trainee2.load_state_dict(state.trainee)
    opt2.load_state_dict(state.optimizer)
    sched2.load_state_dict(state.scheduler)
    Resume.restore_rng(rng2, state.rng[0], cpu)
    assert all(torch.equal(p, q) for p, q in zip(trainee.parameters(), trainee2.parameters())), 'parameters'
    for p, q in zip(trainee.parameters(), trainee2.parameters()):
        assert torch.equal(opt.state[p]['exp_avg'], opt2.state[q]['exp_avg']) and torch.equal(opt.state[p]['exp_avg_sq'], opt2.state[q]['exp_avg_sq']), 'optimizer state'
    assert sched2.last_epoch == sched.last_epoch == 1 and abs(opt2.param_groups[0]['lr'] - opt.param_groups[0]['lr']) < 1e-12
    assert np.array_equal(rng2.random(5), rng.random(5)), 'the next draws'
    assert state.best == 0.25 and state.best_epoch == 1 and state.epoch_done == 1 and state.wandb_id == 'abc'
    changed: Resume.ResumeReport = Resume.compare_run(state, 2, 'RankInfoNCE', {**saved_args, 'embed_lr': 2e-4}, {'trainee': state.trainee},
                                                      {'trainee': trainee2.state_dict()})
    assert changed.kind == 'fine-tune' and any('embed_lr: 0.0001 -> 0.0002' in w for w in changed.warnings) and any('world' in w for w in changed.warnings), changed.warnings
    old: Resume.ResumeReport = Resume.compare_run(state, 1, 'RankInfoNCE', {k: v for k, v in saved_args.items()}, {'trainee': state.trainee}, {'trainee': trainee2.state_dict()})
    old_saved: Resume.RunState = replace(state, args={**saved_args, 'recon_cells': [1, 2, 4]})
    legacy: Resume.ResumeReport = Resume.compare_run(old_saved, 1, 'RankInfoNCE', saved_args, {'trainee': state.trainee}, {'trainee': trainee2.state_dict()})
    assert old.kind == 'resume' and legacy.kind == 'fine-tune' and any('recon_cells' in w for w in legacy.warnings), 'a saved flag this code no longer has is a warning'
    other_net: Trainee = make_trainee(random_model(102))
    other_shapes: Dict[str, torch.Tensor] = {k: v[:1] for k, v in other_net.state_dict().items() if v.ndim}
    try:
        Resume.compare_run(state, 1, 'RankInfoNCE', saved_args, {'trainee': state.trainee}, {'trainee': other_shapes})
        raise AssertionError('another architecture was accepted')
    except ValueError as e:
        assert 'architecture' in str(e) and '->' in str(e), str(e)
    return 'parameters, optimizer state, schedule, the next numpy draws and best are back; another flag or world, or a saved flag that is gone, is a warning old -> new; another architecture is refused'


def t_a_weights_name_is_looked_for_in_the_overlay_first_and_is_the_one_training_writes() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import WINEMBED_EMBEDDERS, embedder_family, weights_name   # noqa: PLC0415
    from locascope.core.weights import OVERLAY_ENV, candidates, find, resolve_weights                        # noqa: PLC0415
    from locascope.training.WinEmbed.train import logical_name, weights_path                                 # noqa: PLC0415
    name: str = 'WinViT/x--vit1024-A--best.pt'
    saved: Optional[str] = os.environ.pop(OVERLAY_ENV, None)
    try:
        with tempfile.TemporaryDirectory() as d:
            assert not any(p.startswith(d) for p in candidates(name)), 'unset'
            os.environ[OVERLAY_ENV] = d
            own: str = os.path.join(d, name)
            assert candidates(name)[0] == own and find(name) is None, 'set but the file is missing'
            os.makedirs(os.path.dirname(own))
            open(own, 'w').close()
            assert find(name) == own and resolve_weights(name) == own, 'set and the file is there'
    finally:
        os.environ.pop(OVERLAY_ENV, None)
        if saved is not None:
            os.environ[OVERLAY_ENV] = saved
    args: SimpleNamespace = SimpleNamespace(out='/o', train_datasets=['@pure-train'], tag='')
    arch: str
    for arch in (*WINEMBED_EMBEDDERS.values(), 'vit1024-RankInfoNCE'):
        written: str = weights_path(args, embedder_family(arch), 'Uni2CoAE+xP2', 'cls', arch, 'best')
        assert weights_name('Uni2CoAE+xP2', 'cls', arch) == logical_name(written), (arch, written)
    return 'overlay -> the file there; every arm reads the name training writes'


def t_the_written_list_holds_the_files_the_run_ends_with() -> str:
    from locascope.training.WinEmbed.train import WRITTEN_HEADER, write_written                             # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        best: str = os.path.join(d, 'weights', 'WinViT', 'old--best.pt')      # written by an earlier job of the run
        last: str = os.path.join(d, 'weights', 'WinViT', 'old--last.pt')      # not there
        os.makedirs(os.path.dirname(best))
        open(best, 'w').close()
        files: List[Tuple[str, str, str]] = [('best', 'vit1024-RankInfoNCE', best), ('last', 'vit1024-RankInfoNCE', last)]
        listed: str = os.path.join(d, 'weights_written.tsv')
        write_written(SimpleNamespace(written=listed), files)
        with open(listed) as handle:
            lines: List[str] = handle.read().splitlines()
        assert lines == ['\t'.join(WRITTEN_HEADER), '\t'.join(('best', 'vit1024-RankInfoNCE', 'WinViT/old--best.pt', best))], lines
        assert not os.path.exists(listed + '.tmp'), 'moved over, not left'
        before: List[str] = sorted(os.listdir(d))
        write_written(SimpleNamespace(written=''), files)
        assert sorted(os.listdir(d)) == before, 'an empty --written writes nothing'
    return 'the file that is there is listed; no --written, no file'


class FakeRetrieval:
    '''Stands for `Diagnose.Retrieval` where a probe's bookkeeping is tested, not the retrieval: every query of the four rotations is made by the variant the
    probe gives, and the rank is a constant.'''

    def __init__(self, nets: Dict[str, WinViT], grid: torch.Tensor) -> None:
        self.nets: Dict[str, WinViT] = nets
        self.grid: torch.Tensor = grid
        self.vectors: List[torch.Tensor] = []

    def rank(self, name: str, res: Any, variant: Optional[Callable[[WinViT, torch.Tensor], torch.Tensor]] = None) -> float:
        for _ in ROTATIONS:
            self.vectors.append(self.nets[name].query(self.grid) if variant is None else variant(self.nets[name], self.grid))
        return 1.0

    def base(self, name: str, res: Any) -> float:
        return 1.0


def diag_view(nets: Dict[str, WinViT], grid: torch.Tensor, retrieval: Optional[Any] = None) -> FovView:
    res: Any = SimpleNamespace(where=SimpleNamespace(rotation=0))
    return FovView(nets=nets, grid=grid, seed=7, res=res, retrieval=retrieval)


def rows_of(rows: List[Row]) -> Dict[Tuple[str, str], float]:
    return {(r.checkpoint, r.key): r.value for r in rows}


@torch.no_grad()
def t_the_gamma_probe_reports_no_contribution_of_a_net_with_gamma_zero() -> str:
    zero: WinViT = start_model(3)
    live: WinViT = random_model(4)
    grid: torch.Tensor = grid_of(4, 5, seed=5)
    assert branch_shares(zero, grid) == [(0.0, 0.0), (0.0, 0.0)], 'gamma 0: both branches add nothing'
    live_shares: List[Tuple[float, float]] = branch_shares(live, grid)
    assert len(live_shares) == 2 and all(a > 0.0 and m > 0.0 for a, m in live_shares), live_shares
    probe: GammaProbe = GammaProbe()
    probe.observe(diag_view({'zero': zero, 'live': live}, grid))
    got: Dict[Tuple[str, str], float] = rows_of(probe.rows())
    for i in range(2):
        assert got[('zero', f'b{i}_gamma1_abs')] == 0.0 and got[('zero', f'b{i}_attn_share')] == 0.0 and got[('zero', f'b{i}_mlp_share')] == 0.0
        assert got[('live', f'b{i}_gamma1_abs')] > 0.0 and got[('live', f'b{i}_attn_share')] > 0.0 and got[('live', f'b{i}_mlp_share')] > 0.0
    assert len(got) == 2 * 2 * 4, 'a checkpoint: 2 blocks x (gamma1, gamma2, attn share, mlp share)'
    assert not live.blocks[0].norm1._forward_pre_hooks and not live.blocks[0].mlp._forward_hooks, 'the hooks are taken off'
    return 'gamma 0 -> shares 0.0 exactly; random net -> every share > 0; 8 rows a checkpoint; hooks removed'


@torch.no_grad()
def t_the_shuffle_probe_with_an_identity_permutation_is_the_unpermuted_query() -> str:
    model: WinViT = random_model(11)
    grid: torch.Tensor = grid_of(4, 5, seed=12)
    identity: torch.Tensor = torch.arange(20)
    assert float((shuffled_query(model, grid, identity) - model.query(grid)).abs().max()) == 0.0, 'identity permutation = no permutation'
    perm: torch.Tensor = shuffle_permutation(7, 4, 5)
    assert sorted(perm.tolist()) == list(range(20)) and bool((perm == shuffle_permutation(7, 4, 5)).all()), 'a seeded permutation of the 20 positions'
    assert not bool((perm == shuffle_permutation(8, 4, 5)).all()), 'another seed, another permutation'
    moved: torch.Tensor = shuffled_query(model, grid, perm)
    assert float((moved - model.query(grid)).abs().max()) > 1e-4 and abs(float(moved.norm()) - 1.0) < 1e-4, 'a real permutation moves the unit vector'
    nets: Dict[str, WinViT] = {'a': model}
    fake: FakeRetrieval = FakeRetrieval(nets, grid)
    probe: ShuffleProbe = ShuffleProbe()
    probe.observe(diag_view(nets, grid, fake))
    got: Dict[Tuple[str, str], float] = rows_of(probe.rows())
    assert got[('a', 'drop_R@1')] == 0.0 and got[('a', 'drop_R@10')] == 0.0 and got[('a', 'R@1')] == 1.0 and got[('a', 'n')] == 1.0, got
    assert abs(got[('a', 'cos')] - float(F.cosine_similarity(moved, model.query(grid), dim=0))) < 1e-5, 'the cosine of the permuted and the unpermuted descriptor'
    return 'identity == query exactly; the seeded permutation is one and moves the vector; the probe reports R@1, R@10, the drop and the cosine'


@torch.no_grad()
def t_the_mask_probe_with_k_zero_is_the_unmasked_query() -> str:
    model: WinViT = random_model(21)
    grid: torch.Tensor = grid_of(4, 5, seed=22)
    assert float((masked_query(model, grid, 0, 3) - model.query(grid)).abs().max()) == 0.0, 'k = 0: the query as it is'
    seen: List[torch.Tensor] = []
    for k in MASK_COUNTS:
        v: torch.Tensor = masked_query(model, grid, k, 3)
        assert float((v - model.query(grid)).abs().max()) > 1e-4 and abs(float(v.norm()) - 1.0) < 1e-4, f'k = {k}'
        assert float((v - masked_query(model, grid, k, 3)).abs().max()) == 0.0, 'seeded: the same tiles are taken out'
        seen.append(v)
    assert float((masked_query(model, grid, 99, 3)).norm()) > 0.0, 'k is cut to leave one tile'
    nets: Dict[str, WinViT] = {'a': model}
    probe: MaskProbe = MaskProbe()
    probe.observe(diag_view(nets, grid, FakeRetrieval(nets, grid)))
    got: Dict[Tuple[str, str], float] = rows_of(probe.rows())
    assert got[('a', 'k0_R@1')] == 1.0 and all(got[('a', f'k{k}_drop_R@10')] == 0.0 for k in MASK_COUNTS), got
    assert len(got) == 2 + len(MASK_COUNTS) * 4 + 1, 'k0 (2) + each k (R@1, R@10, 2 drops) + n'
    return 'k=0 == query exactly; k in 1, 4, 9 unit vectors that differ and repeat by seed; rows k0, k<k>_R@<m>, k<k>_drop_R@<m>, n'


@torch.no_grad()
def t_the_attention_probe_reports_distance_and_entropy_against_the_uniform_reference() -> str:
    model: WinViT = random_model(31)
    grid: torch.Tensor = grid_of(4, 5, seed=32)
    stats: Dict[str, float] = attention_stats(model, grid)
    assert len(stats) == 2 + 2 * 2 * 2, 'uniform dist, entropy + 2 blocks x 2 heads x (dist, entropy)'
    assert abs(stats['uniform_entropy'] - math.log(20)) < 1e-6 and stats['uniform_dist'] > 0.0
    for key, value in stats.items():
        if key.endswith('_entropy'):
            assert 0.0 <= value <= math.log(20) + 1e-5, (key, value)
        if key.endswith('_dist'):
            assert 0.0 <= value <= 5.0, (key, value)                                   # a 4 x 5 grid's diagonal is 5 tiles
    flat: WinViT = start_model(33)
    with torch.no_grad():
        for blk in flat.blocks:
            blk.qkv.weight.zero_()
            blk.qkv.bias.zero_()                                                       # q = k = 0: the attention is uniform
    uniform: Dict[str, float] = attention_stats(flat, grid)
    assert all(abs(uniform[f'b{i}h{j}_entropy'] - math.log(20)) < 1e-5 and abs(uniform[f'b{i}h{j}_dist'] - uniform['uniform_dist']) < 1e-5
               for i in range(2) for j in range(2)), 'attention of equal scores reads the uniform values'
    probe: AttnDistanceProbe = AttnDistanceProbe()
    probe.observe(diag_view({'a': model}, grid))
    assert len(probe.rows()) == len(stats) and set(PROBES) == {'gamma', 'shuffle', 'mask', 'attn_distance'}
    return 'a row per block and head for the distance and the entropy; a net with equal scores gives the uniform reference'


@torch.no_grad()
def t_the_query_variant_is_the_network_unless_given_another_query_and_names_are_the_mechanism_codes() -> str:
    model: WinViT = random_model(41)
    grid: torch.Tensor = grid_of(6, 7, seed=42)
    proxy: QueryVariant = QueryVariant(model)
    assert float((proxy.query(grid[:4, :5]) - model.query(grid[:4, :5])).abs().max()) == 0.0 and proxy.for_level(0) is proxy
    assert float((proxy.windows(grid, (4, 5)) - model.windows(grid, (4, 5))).abs().max()) == 0.0, 'the windows of the slide are the network\'s own'
    proxy.variant = lambda net, tiles: torch.zeros(32)                                 # noqa: E731
    assert float(proxy.query(grid[:4, :5]).abs().max()) == 0.0
    names: List[str] = short_names(['/x/pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SubJitter--best.pt',
                                    '/x/pure-train--Uni2CoAE+xP2--cls--anc1024--best.pt',
                                    '/y/pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SubJitter--best.pt'])
    assert names == ['RankInfoNCE+SubJitter', 'Wa', 'RankInfoNCE+SubJitter#2'], names
    return 'variant None = the network; a variant makes the query only; names: the code, Wa for the start, #n for a repeat'


_TESTS = [t for n, t in sorted(globals().items(), key=lambda kv: kv[0]) if n.startswith('t_')]


def main() -> int:
    random.seed(0)
    for fn in _TESTS:
        check(fn.__name__[2:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
