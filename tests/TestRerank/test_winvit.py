#!/usr/bin/env python3
"""Tests for WinViT (`core/networks/WinViTNet.py`, `training/WinViT/`): the network, its checkpoints, the geometry and the losses of its training.

    python tests/TestRerank/test_winvit.py

No slide, no encoder, no GPU. The networks are tiny, with random weights (the LayerScales and the pool's content term made non-zero where the
test is about what they switch on): what is tested is what must be true of ANY weights -- a window of the slide and a query laid out the same way
embed alike, nothing looks past a window's edge, the network at its start is the anchors' mean of the projected tiles through `G`, the 512-dimensional
file is the first rows of the 1024-dimensional one, a checkpoint holds the network and nothing of the training's -- and the pieces of the training that
have a definition: the overlap target, the turn of the photo, the twin photo's geometry, the masks, the losses, the PCA of `G`.
"""

from __future__ import annotations

import copy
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
from locascope.core.networks.WinViTNet import RoPE2D, WinViT, WinViTCfg, sincos_2d                 # noqa: E402
from locascope.core.query_sim.FovSupply import FOV_RECIPES, FovSupply                   # noqa: E402
from locascope.core.query_sim.camera import photo_rng                                   # noqa: E402
from locascope.core.query_sim.pipeline import simulate_pair, simulate_with_gt            # noqa: E402
from locascope.core.stage2_retrieval.Context import separated                           # noqa: E402
from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings           # noqa: E402
from locascope.core.tiles.TileSampler import SAMPLER_RECIPES, SampleMeta, TileSampler   # noqa: E402
from locascope.training.WinEmbed.Embed import EmbedFov, prepare_visit                   # noqa: E402
from locascope.training.WinEmbed.Labels import Boxes, LabelConfig, Labels, label_windows   # noqa: E402
from locascope.training.WinEmbed.Visits import take_timers                              # noqa: E402
from locascope.training.WinEmbed.Losses import pool_softmax_loss                        # noqa: E402
from locascope.training.WinEmbed.fit_proj import CovAccumulator, covariance, principal_rows   # noqa: E402
from locascope.training.WinViT.Aux import CatHead, CrossDecoder, FeatureHead, PairHead     # noqa: E402
from locascope.training.WinViT.Completions import COMPLETIONS, CompletionContext, CompletionInput, FeatureTarget, TwinFeature   # noqa: E402
from locascope.training.WinViT.Geometry import (PLACERS, SCANS, Coverage, ScanGeometry, SubTileJitter, overlap_target,   # noqa: E402
                                                scan_canvases, turned_grey, turned_rgb)
from locascope.training.WinViT.Losses import (ATTENTION_LOSSES, CAT_FORMS, COMPLETION_LOSSES, DECODER_LOSSES, DEFAULT_WEIGHTS, GEOMETRY_LOSSES, LOSSES, MONITORS, PAIR_LOSSES,   # noqa: E402
                                              STUDENT_LOSSES, FovBatch, FovOutputs, LossCfg, PoolDescriptors, adjacent_loss, desc_align_loss, desc_vcreg_loss, rank_nograd_loss, attn_support_loss, cat_loss, vcreg_loss,
                                              distill_loss, match_loss, monitored, rank_loss, recon_feat_loss, topo_loss, weighted)
from locascope.training.WinViT.Diagnose import (MASK_COUNTS, PROBES, AttnDistanceProbe, FovView, GammaProbe, MaskProbe, QueryVariant, Row, ShuffleProbe,   # noqa: E402
                                                attention_stats, branch_shares, masked_query, shuffle_permutation, shuffled_query, short_names)
from locascope.training.WinEmbed.Embed import ROTATIONS                                   # noqa: E402
from locascope.training.WinViT.Masks import MASKS, draw_mask, legal                      # noqa: E402
from locascope.training.WinViT.Negatives import (MINED_SPARE, NEGATIVES, RING, NearRing, Pool, RandomLevel, SlidewinTop, WinViTFov, WinViTTop, WinViTVisit,   # noqa: E402
                                                 build_pool, label_pool, reference_window, share_pools, window_box, window_boxes)
from locascope.training.WinViT.Mechanisms import MECHANISMS, RANK_GROUP, check_code, embedder_name, is_embedder, mechanism_code   # noqa: E402
from locascope.training.WinViT.Pairs import MAX_COSINE, NOT_ADJACENT, SIDES, draw_pairs, side_label   # noqa: E402
from locascope.training.WinViT import Resume                                              # noqa: E402
from locascope.training.WinViT.train import (Aids, FovDraw, Trainee, check_options, draw_step, forward_auxes, forward_pools, loss_of_draws,   # noqa: E402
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
    trainee: Trainee = make_trainee(model, ('rank', 'attn_support', 'adjacent', 'cat'), {})
    assert 'decoder' in trainee.aux and 'pair' in trainee.aux and 'cat' in trainee.aux and 'recon_feat' not in trainee.aux, list(trainee.aux)
    assert 'decoder' not in model.state_dict(), 'the decoder is the trainee\'s, not the network\'s'
    grid: torch.Tensor = grid_of(9, 10, seed=11)
    with tempfile.TemporaryDirectory() as d:
        path: str = save_rerank_checkpoint(os.path.join(d, 'v.pt'), model=model, arch='winvit', pooling='cls', encoder='Uni2CoAE+RPV2', epoch=3, val={},
                                           run_args={}, extra={'embedder': 'vit1024-RankInfoNCE+SwDistill+OSA+CVCF'}).as_posix()
        back, ckpt = build_rerank_from_checkpoint(path, 'cpu')
        assert ckpt['arch'] == 'winvit' and isinstance(back, WinViT) and back.cfg == model.cfg, back.cfg
        for key in ckpt['state']:
            assert not key.startswith(('aux', 'decoder', 'recon', 'pair', 'place', 'cat', 'mask')) and 'mask_token' not in key, key
        for shape in ((4, 5), (5, 4)):
            assert torch.equal(model.windows(grid, shape), back.windows(grid, shape)), 'the rebuilt network embeds differently'
        loaded: torch.nn.Module = WindowEmbeddings(path, 7, 'vit1024-RankInfoNCE+SwDistill+OSA+CVCF').loaded('cpu', 'cls')
        assert isinstance(loaded, WinViT)
        for wrong in ('', 'anc1024', 'pca1024'):
            try:
                WindowEmbeddings(path, 7, wrong).loaded('cpu', 'cls')
                raise AssertionError(f'a file of vit1024 was taken for {wrong!r}')
            except ValueError as e:
                assert 'holds the embedder' in str(e), e
    return 'arch winvit; the weights of the network only; the embedder is checked'


def t_the_overlap_target_is_the_share_of_each_query_tile_on_the_windows_tiles() -> str:
    side: float = 100.0
    origin: torch.Tensor = torch.tensor([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=torch.float64)
    same: torch.Tensor = origin + side / 2.0
    share, valid = overlap_target(same, side, origin, side)
    assert torch.allclose(share, torch.eye(3, dtype=torch.float64)) and bool(valid.all()), share
    half: torch.Tensor = (origin + torch.tensor([side, side / 2.0], dtype=torch.float64))[:2]            # centred half a tile to the right and below
    moved: torch.Tensor = torch.tensor([[100.0, 50.0]], dtype=torch.float64)                            # the query tile spans x 50..150, y 0..100
    share, valid = overlap_target(moved, side, origin, side)
    assert abs(float(share[0, 0]) - 0.5) < 1e-9 and abs(float(share[0, 1]) - 0.5) < 1e-9 and float(share[0, 2]) == 0.0, share
    assert abs(float(share.sum()) - 1.0) < 1e-9, 'a row adds to 1'
    outside: torch.Tensor = torch.tensor([[1000.0, 1000.0], [100.0, 50.0]], dtype=torch.float64)
    share, valid = overlap_target(outside, side, origin, side)
    assert not bool(valid[0]) and bool(valid[1]), valid
    assert float(share[0].sum()) == 0.0, 'no overlap, no share'
    assert half.shape[0] == 2
    return 'identity for equal grids; half a tile over: 0.5 / 0.5; off the window: not valid'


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


def t_the_masks_are_legal_and_have_the_shape_they_say() -> str:
    rng: np.random.Generator = np.random.default_rng(0)
    for shape in SHAPES:
        a, b = shape
        for name in sorted(MASKS):
            for _ in range(60):
                m: np.ndarray = legal(MASKS[name](a, b, float(rng.uniform(0.3, 0.7)), rng), rng)
                assert m.shape == (a, b) and m.dtype == bool
                assert 1 <= int(m.sum()) <= a * b - 2, (name, shape, int(m.sum()))
                if name == 'run2':
                    for r in range(a):
                        for c in range(b - 2):
                            assert not (m[r, c] and m[r, c + 1] and m[r, c + 2]), 'three in a row'
                    for r in range(a - 2):
                        for c in range(b):
                            assert not (m[r, c] and m[r + 1, c] and m[r + 2, c]), 'three in a column'
                if name == 'checker':
                    raw: np.ndarray = MASKS[name](a, b, 0.5, rng)
                    assert all(raw[r, c] != raw[r, c + 1] for r in range(a) for c in range(b - 1)), 'neighbours of a checkerboard differ'
        drawn: List[str] = []
        for _ in range(200):
            name, m = draw_mask(a, b, rng)
            drawn.append(name)
            assert 1 <= int(m.sum()) <= a * b - 2
        assert set(drawn) == set(MASKS), 'every strategy is drawn'
    return 'ratio in bounds, >= 2 visible, >= 1 masked; run2 no three in a line; checker a checkerboard'


def losses_fixture(n: int = 40, seed: int = 0) -> Tuple[List[FovBatch], List[FovOutputs], LossCfg]:
    g: torch.Generator = torch.Generator().manual_seed(seed)
    pos: torch.Tensor = torch.zeros(n, dtype=torch.bool)
    pos[3] = True
    near: torch.Tensor = torch.zeros(n, dtype=torch.bool)
    near[[5, 6]] = True
    target: torch.Tensor = torch.zeros(n)
    target[[5, 6]] = torch.tensor([0.3, 0.1])
    cfg: LossCfg = LossCfg()
    batch: FovBatch = FovBatch(pos=pos, near=near, target=target, teacher=torch.rand(n, generator=g))
    scores: Dict[int, torch.Tensor] = {d: (torch.rand(n, generator=g) * 2 - 1).requires_grad_() for d in cfg.prefixes}
    return [batch], [FovOutputs(scores=scores)], cfg


def t_the_losses_mean_what_they_say() -> str:
    batch, outputs, cfg = losses_fixture()
    b: FovBatch = batch[0]
    # distill: zero when the student's logits are the teacher's, up to the temperatures
    rest: torch.Tensor = ~(b.pos | b.near)
    exact: Dict[int, torch.Tensor] = {d: (b.teacher * cfg.temperature / cfg.tau_teacher).clone().requires_grad_() for d in cfg.prefixes}
    assert float(distill_loss(batch, [FovOutputs(scores=exact)], cfg)) < 1e-6, 'a student that is the teacher is not distilled'
    assert float(distill_loss(batch, outputs, cfg)) > 1e-3
    changed: torch.Tensor = b.teacher.clone()
    changed[~rest] += 100.0                                           # the answer and the near windows are left out of the distillation
    assert abs(float(distill_loss([FovBatch(pos=b.pos, near=b.near, target=b.target, teacher=changed)], outputs, cfg)) - float(distill_loss(batch, outputs, cfg))) < 1e-5
    # rank: the pool softmax, on each prefix, the mean
    direct: float = float(torch.stack([pool_softmax_loss(outputs[0].scores[d], b.pos, torch.ones_like(b.pos), cfg.temperature, b.near, b.target)
                                       for d in cfg.prefixes]).mean())
    assert abs(float(rank_loss(batch, outputs, cfg)) - direct) < 1e-6, (float(rank_loss(batch, outputs, cfg)), direct)
    # the retrieval path is the same whatever else is summed: the rank value of runs A and B is one
    overlap: torch.Tensor = torch.softmax(torch.randn(6, 5, generator=torch.Generator().manual_seed(1)) * 3, dim=1)
    covered: torch.Tensor = torch.tensor([True, True, False, True, False, True])
    with_attn: FovBatch = FovBatch(pos=b.pos, near=b.near, target=b.target, teacher=b.teacher, overlap=overlap, covered=covered)
    right: FovOutputs = FovOutputs(scores=outputs[0].scores, attn=overlap.clone()[None])
    a_total, a_parts = weighted(('rank', 'distill'), {'rank': 1.0, 'distill': 0.5}, batch, outputs, cfg)
    b_total, b_parts = weighted(('rank', 'distill', 'attn_support', 'recon_feat'), {'rank': 1.0, 'distill': 0.5, 'attn_support': 0.5, 'recon_feat': 0.5}, [with_attn], [right], cfg)
    assert a_parts['rank'] == b_parts['rank'] and a_parts['distill'] == b_parts['distill'], (a_parts, b_parts)
    assert set(LOSSES) == {'rank', 'distill', 'recon_feat', 'attn_support', 'match', 'cat', 'vcreg', 'topo', 'adjacent', 'rank_nograd', 'desc_align', 'desc_vcreg'}
    assert float(a_total) > 0.0 and b_parts['recon_feat'] == 0.0, 'recon_feat without a completion is 0'
    return 'distill 0 when the student is the teacher; rank == pool_softmax_loss; A and B share the rank value'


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
    draw: FovDraw = FovDraw(fov=fov, pool=Pool(keys=keys, pos=none, near=none, target=torch.zeros(len(keys))), rank_masks=None, aux=None, pairs=None)
    got_scores, got_teacher, got_desc = forward_pools(model, visit, [draw], (16, 32), torch.device('cpu'), True)
    assert got_desc == [None], 'no descriptors unless asked for'
    _, _, with_desc = forward_pools(model, visit, [draw], (16, 32), torch.device('cpu'), False, True)
    pd: Optional[PoolDescriptors] = with_desc[0]
    assert pd is not None and tuple(pd.cand.shape) == (len(keys), 32) and tuple(pd.query.shape) == (4, 32) and pd.qrow.tolist() == [0, 0, 1, 2, 3]
    assert float((pd.cand[0] - model.windows(grid, (4, 5))[3, 4]).abs().max()) < 1e-4, 'a candidate descriptor is the window vector'
    assert float((pd.query[1] - model.query(fov.queries[90])).abs().max()) < 1e-4, 'a query descriptor is the query vector at its rotation'
    scores: Dict[int, torch.Tensor] = got_scores[0]
    teacher: torch.Tensor = got_teacher[0]
    for i, (_, _, row, col, rot) in enumerate(keys):
        a, b = fov.queries[rot].shape[:2]
        v_w: torch.Tensor = model.windows(grid, (a, b))[row, col]
        v_q: torch.Tensor = model.query(fov.queries[rot])
        assert abs(float(scores[32][i]) - float(v_w @ v_q)) < 1e-4, (i, float(scores[32][i]), float(v_w @ v_q))
        want16: float = float(F.normalize(v_w[:16], dim=0) @ F.normalize(v_q[:16], dim=0))
        assert abs(float(scores[16][i]) - want16) < 1e-4
        tw: torch.Tensor = F.normalize(grid[row:row + a, col:col + b], dim=-1)
        tq: torch.Tensor = F.normalize(fov.queries[rot], dim=-1)
        assert abs(float(teacher[i]) - float((tw * tq).sum(-1).mean())) < 1e-5, 'the teacher is the mean cosine of the tiles'
    assert float(scores[32][0]) > 0.999, 'the window the query was cut from scores 1'
    return 'forward_pools scores == windows() . query() for 5 windows at 4 rotations (two window shapes), 2 prefixes'


def with_truth(fov: WinViTFov, qrow: int, qcol: int, shape: Tuple[int, int]) -> WinViTFov:
    '''`fov` (a `fake_fov` cut at `qrow`, `qcol`) with the truth box of the query's own window at rotation 0 (tiles of 256 px).'''
    a, b = shape
    fov.where = replace(fov.where, truth=np.array([qcol * 256.0, qrow * 256.0, (qcol + b) * 256.0, (qrow + a) * 256.0]))
    return fov


def t_a_window_overlapping_the_truth_by_more_than_the_share_is_no_negative() -> str:
    model: WinViT = random_model(60)
    grid: torch.Tensor = grid_of(30, 30, seed=61)
    visit: WinViTVisit = fake_visit(grid)
    fov: WinViTFov = with_truth(fake_fov(model, grid, 10, 10, (4, 5)), 10, 10, (4, 5))
    keys: List[Tuple[int, str, int, int, int]] = [(0, 'main', 10, 10 + dx, 0) for dx in range(6)] + [(0, 'main', 10, 10, 90), (0, 'main', 10, 12, 180)]
    boxes: np.ndarray = window_boxes(visit, fov, keys)
    rotation: np.ndarray = np.array([k[4] for k in keys])
    lab: Labels = label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(zones='overlap', fn_overlap=0.30), 0.0)
    assert lab.pos.tolist() == [True] + [False] * 7, lab.pos
    assert lab.ignore.tolist() == [False, True, True, True, False, False, False, False], lab.ignore
    assert lab.neg.tolist() == [False, False, False, False, True, True, True, True], 'far windows and the wrong rotations are negatives'
    assert not bool(lab.near.any()) and not bool(lab.soft.any()), 'no near window, no soft target'
    assert np.allclose(lab.overlap[:6], [1.0 - dx / 5.0 for dx in range(6)]), lab.overlap
    old: Labels = label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(), 0.0)
    assert not bool(old.ignore.any()), 'the old zones ignore nothing'
    assert old.near.tolist() == [False, True, True, False, False, False, False, False] and old.neg.tolist() == [False, False, False, True, True, True, True, True], old.near
    assert old.soft[1] > 0.0 and old.soft[2] > 0.0 and float(old.soft[3:].sum()) == 0.0
    try:
        label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(zones='nope'), 0.0)
        raise AssertionError('an unknown zones name was accepted')
    except KeyError:
        pass
    return 'overlap 0.8 / 0.6 / 0.4 ignored, 0.2 / 0 and the wrong rotations negative, no soft target; the old zones: near 1, 2, negative 3'


def t_overlap_grade_gives_the_overlapping_windows_a_graded_soft_target_that_reaches_1_and_ignores_nothing() -> str:
    fov: WinViTFov = with_truth(fake_fov(random_model(63), grid_of(30, 30, seed=64), 10, 10, (4, 5)), 10, 10, (4, 5))
    truth: np.ndarray = fov.where.truth
    width: float = float(truth[2] - truth[0])
    keys: List[Tuple[int, str, int, int, int]] = [(0, 'main', 10, 10, 0), (0, 'main', 10, 11, 0), (0, 'main', 10, 12, 0), (0, 'main', 10, 13, 90), (0, 'main', 10, 14, 0)]
    # the answer; a window at overlap 0.5 and one at 0.2 (the truth's box moved over by half and by four fifths of its width); a wrong-rotation window at overlap 0.9;
    # a right-rotation non-answer window at overlap 1.0 (the truth's own box under another key)
    boxes: np.ndarray = np.stack([truth, truth + np.array([0.5 * width, 0.0, 0.5 * width, 0.0]), truth + np.array([0.8 * width, 0.0, 0.8 * width, 0.0]),
                                  truth + np.array([0.1 * width, 0.0, 0.1 * width, 0.0]), truth])
    rotation: np.ndarray = np.array([k[4] for k in keys])
    lab: Labels = label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(zones='overlap_grade', fn_overlap=0.30, soft_gamma=2.0), 0.0)
    assert np.allclose(lab.overlap, [1.0, 0.5, 0.2, 0.9, 1.0]), lab.overlap
    assert lab.pos.tolist() == [True, False, False, False, False], lab.pos
    assert lab.near.tolist() == [False, True, False, False, True], 'only the right-rotation windows above fn_overlap are graded'
    assert lab.neg.tolist() == [False, False, True, True, False], 'the 0.2 window and the wrong rotation are negatives'
    assert not bool(lab.ignore.any()), 'nothing is ignored'
    assert np.allclose(lab.soft, [0.0, (0.2 / 0.7) ** 2, 0.0, 0.0, 1.0]), lab.soft
    old: Labels = label_windows(boxes, rotation, keys, fov.where, 256.0, LabelConfig(zones='overlap', fn_overlap=0.30), 0.0)
    assert old.ignore.tolist() == [False, True, False, False, True] and not bool(old.soft.any()), 'OvlMask still ignores the same windows'
    return 'overlap 0.5 at the right rotation: soft (0.2/0.7)^2 = 0.0816; overlap 1.0: 1.0; 0.2 and the wrong rotation (0.9) negative; nothing ignored'


def t_the_pool_leaves_out_the_ignored_windows_whatever_drew_them() -> str:
    model: WinViT = random_model(62)
    cfg: LabelConfig = LabelConfig(zones='overlap', fn_overlap=0.30)
    visit, fov = pair_scene()
    fov = with_truth(fov, 10, 10, (4, 5))
    lent: Tuple[int, str, int, int, int] = (0, 'main', 10, 13, 0)                # 3 tiles over: overlap 0.4
    alone: Pool = label_pool(visit, fov, list(dict.fromkeys([k for k, _ in fov.where.answers] + [lent])), cfg)
    assert lent not in alone.keys and alone.masked == 1 and bool(alone.pos.any()), (alone.keys, alone.masked)
    rng: np.random.Generator = np.random.default_rng(3)

    def left_out(pool: Pool) -> None:
        assert lent not in pool.keys and pool.masked >= 1, pool.masked
        again: Labels = label_windows(window_boxes(visit, fov, pool.keys), np.array([k[4] for k in pool.keys]), pool.keys, fov.where, 256.0, cfg, 0.0)
        assert not bool(again.ignore.any()), 'no ignored window is in a pool'

    ring: List[Tuple[int, str, int, int, int]] = NearRing(100000).draw(visit, fov, rng)
    assert lent in ring
    left_out(build_pool(visit, fov, [NearRing(100000)], cfg, rng))
    every: List[Tuple[int, str, int, int, int]] = RandomLevel(100000).draw(visit, fov, rng)
    assert lent in every
    left_out(build_pool(visit, fov, [RandomLevel(100000)], cfg, rng))
    fov.top = [lent]
    left_out(build_pool(visit, fov, [SlidewinTop(1)], cfg, rng))
    other: WinViTFov = with_truth(fake_fov(model, visit.grids[(0, 'main')], 20, 20, (4, 5)), 20, 20, (4, 5))
    pool_other: Pool = label_pool(visit, other, list(dict.fromkeys([k for k, _ in other.where.answers] + [lent])), cfg)
    assert lent in pool_other.keys, 'the window is no problem for the FoV that has it far from its truth'
    own: Pool = label_pool(visit, fov, [k for k, _ in fov.where.answers], cfg)
    left_out(share_pools(visit, [fov, other], [own, pool_other], 1000, cfg, rng)[0])
    small_visit: WinViTVisit = fake_visit(grid_of(12, 14, seed=63))
    small: WinViTFov = with_truth(fake_fov(model, small_visit.grids[(0, 'main')], 3, 4, (4, 5)), 3, 4, (4, 5))
    small_visit.fovs = [small]
    mined_source: WinViTTop = WinViTTop(40)
    mined_source.prepare(small_visit, model, cfg)
    assert small.mined is not None and len(small.mined) > 0
    boxes: np.ndarray = window_boxes(small_visit, small, small.mined)
    got: Labels = label_windows(boxes, np.array([k[4] for k in small.mined]), small.mined, small.where, 256.0, cfg, 0.0)
    assert not bool(got.ignore.any()) and not bool(got.pos.any()) and bool(got.neg.all()), 'what is mined is negatives only'
    return 'the window 3 tiles over is out of the pool when NearRing, RandomLevel, SlidewinTop or a lent pool offers it; winvit_top mines none'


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
        return FovDraw(fov=fov, pool=Pool(keys=keys, pos=none, near=none, target=torch.zeros(len(keys))), rank_masks=None, aux=None, pairs=None)

    draws: List[FovDraw] = [draw_of(fov_a, keys_a), draw_of(fov_b, keys_b)]
    take_timers()
    together_scores, together_teacher, _ = forward_pools(model, visit, draws, (16, 32), cpu, True)
    timers: Dict[str, float] = take_timers()
    assert timers['pool_windows'] < timers['pool_entries'] and timers['pool_entries'] == float(len(keys_a) + len(keys_b)), timers
    worst: float = 0.0
    for j, d in enumerate(draws):
        alone_scores, alone_teacher, _ = forward_pools(model, visit, [d], (16, 32), cpu, True)
        for dim in (16, 32):
            worst = max(worst, float((together_scores[j][dim] - alone_scores[0][dim]).abs().max()))
        worst = max(worst, float((together_teacher[j] - alone_teacher[0]).abs().max()))
    assert worst < 1e-5, worst
    return f'{timers["pool_windows"]:.0f} windows embedded for {timers["pool_entries"]:.0f} entries; scores and teachers equal the alone ones to {worst:.1e}'


@torch.no_grad()
def t_winvit_top_is_the_networks_own_ranking_of_the_negatives() -> str:
    model: WinViT = random_model(66)
    cfg: LabelConfig = LabelConfig(zones='overlap', fn_overlap=0.30)
    grid: torch.Tensor = grid_of(12, 14, seed=67)
    visit: WinViTVisit = fake_visit(grid)
    fov: WinViTFov = with_truth(fake_fov(model, grid, 3, 4, (4, 5)), 3, 4, (4, 5))
    fov.top = [(0, 'main', 0, 0, 0)]
    visit.fovs = [fov]
    k: int = 12
    source: WinViTTop = WinViTTop(k)
    try:
        source.draw(visit, fov, np.random.default_rng(0))
        raise AssertionError('winvit_top drew before it was prepared')
    except RuntimeError:
        pass
    model.train()
    source.prepare(visit, model, cfg)
    assert model.training, 'the network is back in the mode it was in'
    model.eval()
    source.prepare(visit, model, cfg)
    assert not model.training
    entries: List[Tuple[float, Tuple[int, str, int, int, int]]] = []
    for rot in ROTATIONS:
        a, b = fov.queries[rot].shape[:2]
        vec: torch.Tensor = model.windows(grid, (a, b)).to(torch.float16).float()                       # the inference's vectors are held in fp16
        score: torch.Tensor = vec.reshape(-1, vec.shape[-1]) @ model.query(fov.queries[rot].float())
        n_cols: int = int(vec.shape[1])
        entries += [(float(s), (0, 'main', i // n_cols, i % n_cols, rot)) for i, s in enumerate(score.tolist())]
    entries.sort(key=lambda e: -e[0])
    ordered: List[Tuple[int, str, int, int, int]] = [e[1] for e in entries]
    origin: np.ndarray = np.array([[k_[3] * 256.0, k_[2] * 256.0] for k_ in ordered])
    kept: List[int] = separated(origin, np.array([k_[4] for k_ in ordered]), 256.0, k + MINED_SPARE)
    listed: List[Tuple[int, str, int, int, int]] = [ordered[i] for i in kept]
    lab: Labels = label_windows(window_boxes(visit, fov, listed), np.array([k_[4] for k_ in listed]), listed, fov.where, 256.0, cfg, 0.0)
    want: List[Tuple[int, str, int, int, int]] = [key for key, is_neg in zip(listed, lab.neg.tolist()) if is_neg][:k]
    assert fov.mined == want, (fov.mined, want)
    assert len(want) == k and (0, 'main', 3, 4, 0) not in want, 'the answer is no negative'
    for rot in ROTATIONS:
        at: np.ndarray = np.array([[m[3] * 256.0, m[2] * 256.0] for m in want if m[4] == rot]).reshape(-1, 2)
        for i in range(len(at)):
            for j in range(i):
                assert float(np.hypot(*(at[i] - at[j]))) >= 256.0 - 1e-6, 'the windows of one rotation are a tile apart'
    said: Dict[str, float] = source.report()
    assert set(said) == {'mined_n', 'mined_new'} and said['mined_n'] == float(k) and 0.0 <= said['mined_new'] <= 1.0, said
    assert source.draw(visit, fov, np.random.default_rng(0)) == want
    return f'the first {k} negatives of the brute-force ranking of 4 rotations; mined_new {said["mined_new"]:.2f}'


def t_shared_pools_add_the_others_windows_with_this_fovs_labels() -> str:
    model: WinViT = random_model(68)
    grid: torch.Tensor = grid_of(12, 14, seed=69)
    visit: WinViTVisit = fake_visit(grid)
    old: LabelConfig = LabelConfig()
    new: LabelConfig = LabelConfig(zones='overlap', fn_overlap=0.30)
    fov_a: WinViTFov = with_truth(fake_fov(model, grid, 3, 4, (4, 5)), 3, 4, (4, 5))
    fov_b: WinViTFov = with_truth(fake_fov(model, grid, 7, 2, (4, 5)), 7, 2, (4, 5))
    rng: np.random.Generator = np.random.default_rng(5)
    pools: List[Pool] = [build_pool(visit, f, [RandomLevel(40)], new, rng) for f in (fov_a, fov_b)]
    state: Dict[str, Any] = copy.deepcopy(rng.bit_generator.state)
    same: List[Pool] = share_pools(visit, [fov_a, fov_b], pools, 0, new, rng)
    assert [p.keys for p in same] == [p.keys for p in pools] and rng.bit_generator.state == state, 'count 0 adds nothing and draws nothing'
    got: List[Pool] = share_pools(visit, [fov_a, fov_b], pools, 6, new, rng)
    for i, other in ((0, 1), (1, 0)):
        n: int = len(pools[i].keys)
        assert got[i].keys[:n] == pools[i].keys, 'its own windows first, in their order'
        added: List[Tuple[int, str, int, int, int]] = got[i].keys[n:]
        assert 0 < len(added) <= 6 and len(set(added)) == len(added) and set(added) <= set(pools[other].keys) - set(pools[i].keys), added
    again: List[Pool] = share_pools(visit, [fov_a, fov_b], pools, 6, new, rng)
    assert set(again[0].keys) != set(got[0].keys), 'drawn anew each call'
    # B's answer one tile from A's truth: out of A's softmax with OvlMask, a near window with the old zones; at another rotation a negative either way
    near_key: Tuple[int, str, int, int, int] = (0, 'main', 3, 5, 0)
    turned: Tuple[int, str, int, int, int] = (0, 'main', 3, 5, 90)
    fov_c: WinViTFov = with_truth(fake_fov(model, grid, 3, 5, (4, 5)), 3, 5, (4, 5))
    pool_c: Pool = label_pool(visit, fov_c, [near_key, turned], new)
    assert near_key in pool_c.keys and turned in pool_c.keys, 'C has both'
    own_a: Pool = label_pool(visit, fov_a, [k for k, _ in fov_a.where.answers], new)
    for cfg, kept in ((new, False), (old, True)):
        out: Pool = share_pools(visit, [fov_a, fov_c], [label_pool(visit, fov_a, [k for k, _ in fov_a.where.answers], cfg), pool_c], 10000, cfg, rng)[0]
        assert (near_key in out.keys) == kept, (cfg.zones, out.keys)
        assert turned in out.keys, 'the wrong rotation is a negative under both rules'
        at: int = out.keys.index(turned)
        assert not bool(out.pos[at]) and not bool(out.near[at])
        if kept:
            nat: int = out.keys.index(near_key)
            assert bool(out.near[nat]) and float(out.target[nat]) > 0.0, 'a near window of A with the old zones'
        else:
            assert out.masked >= 1
    assert own_a.masked == 0
    # a FoV whose windows have another shape at every rotation borrows nothing and lends nothing
    fov_d: WinViTFov = with_truth(fake_fov(model, grid, 6, 6, (5, 4)), 6, 6, (5, 4))
    pool_d: Pool = build_pool(visit, fov_d, [RandomLevel(40)], new, rng)
    mixed: List[Pool] = share_pools(visit, [fov_a, fov_d], [pools[0], pool_d], 10000, new, rng)
    assert mixed[0].keys == pools[0].keys and mixed[1].keys == pool_d.keys
    return 'count 0 draws nothing; the others\' windows come after its own, without repeats; labelled as its own (ignored / near / negative); other shapes are not lent'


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
    for _ in range(50):
        _, _, row, col, rot = reference_window(visit, fov, rng)
        a, b = fov.queries[0].shape[:2]
        assert rot == 0 and abs((col + b / 2.0) - (4 + b / 2.0)) <= 1.0 + 1e-9 and abs((row + a / 2.0) - (3 + a / 2.0)) <= 1.0 + 1e-9, (row, col)
    return '300 random windows inside the grid at 4 rotations; the decoder\'s window is within a tile of the truth'


def t_the_scan_canvases_are_cut_around_each_tile() -> str:
    grey: np.ndarray = (np.arange(12 * 14).reshape(12, 14) % 251).astype(np.uint8)
    out: np.ndarray = scan_canvases(grey, 2, 3, 4, 8)
    assert out.shape == (6, 8, 8)
    assert np.array_equal(out[1 * 3 + 2][2:6, 2:6], grey[4:8, 8:12]), 'the middle of canvas (1, 2) is tile (1, 2)'
    assert np.array_equal(out[0][2:6, 2:6], grey[0:4, 0:4])
    assert np.array_equal(out[0][0, 2:6], grey[2, 0:4]), 'where the image ends the canvas is reflected (np.pad reflect: padded row 0 is image row 2)'
    rgb: np.ndarray = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    g: np.ndarray = turned_grey(rgb, 1)
    assert g.shape == (6, 4) and int(g[0, 0]) == 76, (g.shape, int(g[0, 0]))                 # 0.299 x 255, the photo turned by np.rot90
    return 'canvas (r, c) is centred on tile (r, c), reflected at the edge; grey and turn'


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


def t_the_decoder_reads_the_window_by_content_and_gives_a_distribution() -> str:
    torch.manual_seed(0)
    cfg: WinViTCfg = small_cfg()
    dec: CrossDecoder = CrossDecoder(cfg)
    model: WinViT = random_model(16)
    a, b = 4, 5
    coords: torch.Tensor = model.coords((a, b), torch.device('cpu'))
    masked: torch.Tensor = torch.zeros(1, a * b, dtype=torch.bool)
    masked[0, [2, 7, 11]] = True
    h_query: torch.Tensor = torch.randn(1, a * b, cfg.dim)
    h_window: torch.Tensor = torch.randn(1, a * b, cfg.dim)
    x, attention = dec(h_query, coords, masked, h_window)
    assert tuple(x.shape) == (1, a * b, cfg.dim) and tuple(attention.shape) == (1, cfg.heads, a * b, a * b)
    assert float((attention.sum(dim=-1) - 1.0).abs().max()) < 1e-5, 'each query tile has a distribution over the window\'s tiles, in each head'
    x2, attention2 = dec(h_query, coords + 5.0, masked, h_window)
    assert float((attention - attention2).abs().max()) < 1e-5, 'the cross-attention has no position term: the same content gives the same attention'
    other: torch.Tensor = h_query.clone()
    other[0, masked[0]] = 7.0
    assert float((dec(other, coords, masked, h_window)[0] - x).abs().max()) < 1e-6, 'what lies at a masked tile is not read'
    return 'x [20, 8], attention rows add to 1, no dependence on the coordinates'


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
    jit: SubTileJitter = SubTileJitter()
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
    jit2: SubTileJitter = SubTileJitter()
    out2: Any = jit2(only_back, meta, rng)
    assert -t <= out2.x - 1000 < 0 and 0 <= out2.y - 2000 < t and jit2.moved == 1 and jit2.kept == 0, (out2, jit2.moved, jit2.kept)
    jit3: SubTileJitter = SubTileJitter()
    assert jit3(FakeSupply(lambda dx, dy: False), meta, rng) is meta and jit3.kept == 1 and jit3.moved == 0, 'a FoV that cannot move stays'
    assert PLACERS['lattice']() is None and isinstance(PLACERS['subtile'](), SubTileJitter)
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


def t_the_coverage_histograms_count_phase_and_share() -> str:
    cov: Coverage = Coverage()
    q_centre: torch.Tensor = torch.tensor([[1000.0 + 25.0 + 50.0, 2000.0 + 75.0 + 50.0], [1200.0, 2200.0]], dtype=torch.float64)
    r_origin: torch.Tensor = torch.tensor([[1000.0, 2000.0], [1100.0, 2000.0]], dtype=torch.float64)
    overlap: torch.Tensor = torch.tensor([[0.95, 0.05], [0.5, 0.5]])
    cov.add(q_centre, 100.0, r_origin, 100.0, overlap, torch.tensor([True, False]))
    assert int(cov.phase_x[2]) == 1 and int(cov.phase_y[7]) == 1 and int(cov.top_share[9]) == 1 and int(cov.top_share.sum()) == 1 and cov.n == 1
    assert cov.line().startswith('coverage: phase-x [') and cov.line().endswith('n 1')
    cov.reset()
    assert cov.n == 0 and int(cov.phase_x.sum()) == 0
    return 'phase 0.25 -> bin 2, 0.75 -> bin 7; the largest share of a covered tile 0.95 -> bin 9; uncovered tiles are not counted'


def t_match_is_a_kl_to_the_overlap_mixed_with_the_decoders_attention() -> str:
    g: torch.Generator = torch.Generator().manual_seed(3)
    overlap: torch.Tensor = torch.softmax(torch.randn(6, 5, generator=g) * 2, dim=1)
    attn: torch.Tensor = torch.softmax(torch.randn(6, 5, generator=g), dim=1)
    covered: torch.Tensor = torch.tensor([True, True, False, True, False, True])
    batch, outputs, cfg = losses_fixture()
    b: FovBatch = replace(batch[0], overlap=overlap, covered=covered)
    scores: Dict[int, torch.Tensor] = outputs[0].scores
    only: LossCfg = LossCfg(match_tau=0.1, match_imitation=0.0)
    sim: torch.Tensor = 0.1 * overlap.clamp_min(1e-12).log()                      # softmax(sim / tau) is the overlap
    assert float(match_loss([b], [FovOutputs(scores=scores, match_sim=sim, attn=None)], only)) < 1e-5, 'imitation 0: the overlap alone, the attention is not read'
    mixed: LossCfg = LossCfg(match_tau=0.1, match_imitation=0.5)
    target: torch.Tensor = 0.5 * overlap + 0.5 * attn
    assert float(match_loss([b], [FovOutputs(scores=scores, match_sim=0.1 * target.log(), attn=attn[None])], mixed)) < 1e-5
    assert float(match_loss([b], [FovOutputs(scores=scores, match_sim=sim, attn=attn[None])], mixed)) > 1e-3
    leaf_attn: torch.Tensor = attn.clone()[None].requires_grad_()
    leaf_sim: torch.Tensor = torch.randn(6, 5, generator=g).requires_grad_()
    match_loss([b], [FovOutputs(scores=scores, match_sim=leaf_sim, attn=leaf_attn)], mixed).backward()
    assert leaf_attn.grad is None and leaf_sim.grad is not None, 'the decoder\'s attention is a target: no gradient into it'
    return 'KL 0 at the (mixed) target; imitation 0 does not read the attention; the attention is detached'


def t_last_attention_is_what_the_last_block_attends_with() -> str:
    model: WinViT = random_model(20)
    coords: torch.Tensor = model.coords((4, 5), torch.device('cpu'))
    h0: torch.Tensor = torch.randn(3, 20, model.cfg.dim, generator=torch.Generator().manual_seed(21))
    keys: List[str] = sorted(model.state_dict())
    with torch.no_grad():
        before: torch.Tensor = model.tokens(h0, coords)
        a: torch.Tensor = model.last_attention(h0, coords)
        after: torch.Tensor = model.tokens(h0, coords)
        assert tuple(a.shape) == (3, model.cfg.heads, 20, 20)
        assert float((a.sum(dim=-1) - 1.0).abs().max()) < 1e-5, 'each row is a distribution'
        h: torch.Tensor = model.blocks[0](h0, coords)
        blk: Any = model.blocks[-1]
        qkv: torch.Tensor = blk.qkv(blk.norm1(h)).reshape(3, 20, 3, model.cfg.heads, -1).permute(2, 0, 3, 1, 4)
        ang: torch.Tensor = model.rope.angles(coords)
        q: torch.Tensor = model.rope.rotate(qkv[0], ang)
        k: torch.Tensor = model.rope.rotate(qkv[1], ang)
        by_hand: torch.Tensor = torch.softmax(torch.einsum('nhid,nhjd->nhij', q, k) / math.sqrt(q.shape[-1]), dim=-1)
        assert float((a - by_hand).abs().max()) < 1e-5
        assert float((a @ qkv[2] - F.scaled_dot_product_attention(q, k, qkv[2])).abs().max()) < 1e-5, 'the block attends with these weights'
    assert torch.equal(before, after) and sorted(model.state_dict()) == keys and not any('attention' in key for key in keys)
    return 'rows add to 1; equal to the hand-made softmax(q k / sqrt(d)); a @ v is the block\'s own attention; forward and state_dict unchanged'


def t_topo_is_zero_for_a_permuted_window_and_leaves_the_windows_attention_alone() -> str:
    g: torch.Generator = torch.Generator().manual_seed(4)
    perm: torch.Tensor = torch.eye(6)[torch.randperm(6, generator=g)]
    attn_r: torch.Tensor = torch.softmax(torch.randn(2, 6, 6, generator=g), dim=-1).requires_grad_()
    attn_q: torch.Tensor = (perm @ attn_r.detach() @ perm.T).clone().requires_grad_()
    batch, outputs, cfg = losses_fixture()
    b: FovBatch = replace(batch[0], overlap=perm, covered=torch.ones(6, dtype=torch.bool))
    o: FovOutputs = FovOutputs(scores=outputs[0].scores, attn_q=attn_q, attn_r=attn_r)
    assert float(topo_loss([b], [o], cfg)) < 1e-6
    shuffled: FovOutputs = FovOutputs(scores=outputs[0].scores, attn_q=attn_q.detach().flip(-1).requires_grad_(), attn_r=attn_r)
    loss: torch.Tensor = topo_loss([b], [shuffled], cfg)
    assert float(loss) > 1e-3
    loss.backward()
    assert attn_r.grad is None and shuffled.attn_q is not None and shuffled.attn_q.grad is not None, 'only the query side learns'
    one: FovBatch = replace(b, covered=torch.tensor([True, False, False, False, False, False]))
    assert float(topo_loss([one], [o], cfg)) == 0.0, 'a FoV with one covered tile is left out'
    ent: Dict[str, float] = monitored(('topo',), [b], [o], cfg)
    assert 0.0 < ent['self_entropy_q'] <= math.log(6) + 1e-6 and 0.0 < ent['self_entropy_r'] <= math.log(6) + 1e-6
    return 'T a permutation, A_q = T A_r T^t: loss 0; A_r has no gradient; entropies are reported'


def pair_scene(rows: int = 30, cols: int = 30, qrow: int = 10, qcol: int = 10, shape: Tuple[int, int] = (4, 5)) -> Tuple[WinViTVisit, WinViTFov]:
    grid: torch.Tensor = grid_of(rows, cols, seed=31)
    return fake_visit(grid), fake_fov(random_model(30), grid, qrow, qcol, shape)


def t_the_pairs_are_labelled_by_the_slide_cells_of_their_tiles() -> str:
    visit, fov = pair_scene()
    a, b = 4, 5
    seen_far: int = 0
    first_in_shifted: int = 0
    for seed in range(40):
        ps = draw_pairs(visit, fov, 32, np.random.default_rng(seed))
        assert ps is not None
        assert tuple(ps.raw.shape[1:]) == (a, b, F_DIM) and int(ps.raw.shape[0]) in (2, 3)
        assert tuple(ps.origin[0].tolist()) == (10, 10) and tuple(ps.origin[1].tolist()) != (10, 10), 'the second window is shifted'
        for w in range(int(ps.raw.shape[0])):
            r0, c0 = (int(v) for v in ps.origin[w])
            assert 0 <= r0 <= 30 - a and 0 <= c0 <= 30 - b, 'windows lie on the grid'
        tokens: torch.Tensor = F.normalize(ps.raw.reshape(int(ps.raw.shape[0]), a * b, -1), dim=-1)
        for (wf, tf), (ws, ts), label, kind in zip(ps.first.tolist(), ps.second.tolist(), ps.label.tolist(), ps.kind.tolist()):
            cell_f: Tuple[int, int] = (int(ps.origin[wf, 0]) + tf // b, int(ps.origin[wf, 1]) + tf % b)
            cell_s: Tuple[int, int] = (int(ps.origin[ws, 0]) + ts // b, int(ps.origin[ws, 1]) + ts % b)
            d: Tuple[int, int] = (cell_s[0] - cell_f[0], cell_s[1] - cell_f[1])
            cheb: int = max(abs(d[0]), abs(d[1]))
            assert cheb >= 1, 'the same tile is not a pair'
            assert label == side_label(*d), (label, d)
            assert float(tokens[wf, tf] @ tokens[ws, ts]) <= MAX_COSINE + 1e-6
            if kind == 0:
                assert cheb == 1 and label == SIDES.index(d)
            elif kind == 1:
                assert 2 <= cheb <= 3 and label == NOT_ADJACENT
            else:
                assert label == NOT_ADJACENT and 2 in (wf, ws)
                far: Tuple[int, int] = (int(ps.origin[2, 0]) - 10, int(ps.origin[2, 1]) - 10)
                assert abs(far[0]) >= 2 * a or abs(far[1]) >= 2 * b
                seen_far += 1
            first_in_shifted += int(wf == 1)
        assert int((ps.kind == 0).sum()) >= 1
    assert seen_far > 0, 'the far pairs are drawn'
    assert 0 < first_in_shifted, 'the roles of the two windows are swapped for some pairs'
    small_visit, _ = pair_scene(rows=3, cols=3, qrow=0, qcol=0, shape=(2, 2))
    assert draw_pairs(small_visit, fov, 32, np.random.default_rng(0)) is None, 'a grid smaller than the window gives no pairs'
    return '40 draws: every label is the class of the two tiles\' slide cells; kinds 0 / 1 / 2 have their distances; the second window is shifted and on the grid'


def t_adjacent_cannot_be_answered_from_the_places_in_the_windows() -> str:
    visit, fov = pair_scene(shape=(4, 4))

    def features(ur: torch.Tensor, uc: torch.Tensor, vr: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
        u: torch.Tensor = torch.stack([ur, uc], dim=1).float() / 3.0
        v: torch.Tensor = torch.stack([vr, vc], dim=1).float() / 3.0
        return torch.cat([u, v, u - v, u * v], dim=1)

    def fit_and_score(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor) -> float:
        torch.manual_seed(0)
        head: nn.Sequential = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 9))
        opt: torch.optim.Optimizer = torch.optim.Adam(head.parameters(), lr=0.02)
        for _ in range(200):
            opt.zero_grad()
            F.cross_entropy(head(x_train), y_train).backward()
            opt.step()
        return float((head(x_test).argmax(dim=1) == y_test).float().mean())

    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    fov_of_pair: List[int] = []
    for i in range(150):
        ps = draw_pairs(visit, fov, 32, np.random.default_rng(100 + i))
        assert ps is not None
        m: torch.Tensor = ps.kind == 0
        f: torch.Tensor = ps.first[m]
        s: torch.Tensor = ps.second[m]
        xs.append(features(f[:, 1] // 4, f[:, 1] % 4, s[:, 1] // 4, s[:, 1] % 4))               # only the place in the window: no content, no window
        ys.append(ps.label[m])
        fov_of_pair += [i] * int(m.sum())
    x_all: torch.Tensor = torch.cat(xs)
    y_all: torch.Tensor = torch.cat(ys)
    train: torch.Tensor = torch.tensor([i < 100 for i in fov_of_pair])
    shifted_acc: float = fit_and_score(x_all[train], y_all[train], x_all[~train], y_all[~train])
    assert shifted_acc <= 1.0 / 8.0 + 0.10, f'two shifted windows leak the side through the places in the windows: {shifted_acc:.3f}'
    # the control: two tokens of ONE window, where the places in the window do give the side
    cells: List[Tuple[int, int]] = [(r, c) for r in range(4) for c in range(4)]
    same: List[Tuple[int, int, int]] = [(u, v, side_label(cells[v][0] - cells[u][0], cells[v][1] - cells[u][1])) for u in range(16) for v in range(16)
                                        if max(abs(cells[v][0] - cells[u][0]), abs(cells[v][1] - cells[u][1])) == 1]
    ux: torch.Tensor = torch.tensor([cells[u][0] for u, _, _ in same])
    uy: torch.Tensor = torch.tensor([cells[u][1] for u, _, _ in same])
    vx: torch.Tensor = torch.tensor([cells[v][0] for _, v, _ in same])
    vy: torch.Tensor = torch.tensor([cells[v][1] for _, v, _ in same])
    ly: torch.Tensor = torch.tensor([lab for _, _, lab in same])
    x_same: torch.Tensor = features(ux, uy, vx, vy)
    held: torch.Tensor = torch.arange(len(same)) % 4 == 0
    same_acc: float = fit_and_score(x_same[~held], ly[~held], x_same[held], ly[held])
    assert same_acc > 0.6, f'the test cannot tell a leak from none: tokens of one window give only {same_acc:.3f}'
    head_out: torch.Tensor = PairHead(8)(torch.randn(5, 8), torch.randn(5, 8))
    assert tuple(head_out.shape) == (5, 9)
    return f'places in two shifted windows: {shifted_acc:.3f} (chance 0.125); places in one window: {same_acc:.3f}'


def t_adjacent_loss_weighs_the_classes_alike_and_the_monitor_counts_hits() -> str:
    batch, outputs, cfg = losses_fixture()
    logits: torch.Tensor = torch.randn(5, 9, generator=torch.Generator().manual_seed(5))
    label: torch.Tensor = torch.tensor([0, 0, 0, 3, 8])
    kind: torch.Tensor = torch.tensor([0, 0, 0, 0, 2])
    b: FovBatch = replace(batch[0], pair_label=label, pair_kind=kind)
    o: FovOutputs = FovOutputs(scores=outputs[0].scores, pair_logit=logits)
    ce: torch.Tensor = F.cross_entropy(logits, label, reduction='none')
    want: float = float(torch.stack([ce[:3].mean(), ce[3], ce[4]]).mean())
    assert abs(float(adjacent_loss([b], [o], cfg)) - want) < 1e-6
    sure: torch.Tensor = F.one_hot(label, 9).float() * 20.0
    acc: Dict[str, float] = monitored(('adjacent',), [b], [FovOutputs(scores=outputs[0].scores, pair_logit=sure)], cfg)
    assert acc == {'adj_acc_side': 1.0, 'adj_acc_far': 1.0}, acc
    assert float(adjacent_loss([replace(b, pair_label=None)], [o], cfg)) == 0.0
    return 'cross-entropy averaged over the classes present, then the FoVs; accuracy by kind'


def t_near_ring_draws_windows_two_to_four_tiles_out_that_label_as_negatives() -> str:
    visit, fov = pair_scene()
    rng: np.random.Generator = np.random.default_rng(1)
    a, b = 4, 5
    cx, cy = fov.where.centre
    keys = NearRing(100000).draw(visit, fov, rng)
    assert len(keys) > 20 and len(set(keys)) == len(keys)
    for region, lattice, row, col, rot in keys:
        assert rot == 0 and 0 <= row <= 30 - a and 0 <= col <= 30 - b, (row, col, rot)
        xs, ys = visit.xy[(region, lattice)]
        d: float = float(np.hypot(xs[col] + b * 128.0 - cx, ys[row] + a * 128.0 - cy)) / 256.0
        assert RING[0] < d <= RING[1], d
    few = NearRing(7).draw(visit, fov, rng)
    assert len(few) == 7 and len(set(few)) == 7 and set(few) <= set(keys)
    pool = build_pool(visit, fov, [NearRing(100000)], LabelConfig(), rng)
    ring: List[int] = [i for i, k in enumerate(pool.keys) if k in set(keys)]
    assert len(ring) == len(keys) and not bool(pool.pos[ring].any()) and not bool(pool.near[ring].any()), 'the ring windows are negatives'
    return f'{len(keys)} windows with the centre {RING[0]} to {RING[1]} tiles from the truth, all negatives for label_windows; 7 of them without replacement'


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


def t_the_loss_sets_decide_what_a_run_builds() -> str:
    model: WinViT = random_model(50)
    cells: Tuple[int, ...] = (1, 2, 4)
    topo_only: Trainee = make_trainee(model, ('rank', 'topo'), {})
    assert 'decoder' not in topo_only.aux and 'pair' not in topo_only.aux and 'topo' in GEOMETRY_LOSSES and 'topo' not in DECODER_LOSSES
    pair_only: Trainee = make_trainee(model, ('rank', 'adjacent'), {})
    assert 'pair' in pair_only.aux and 'decoder' not in pair_only.aux and 'adjacent' in PAIR_LOSSES and 'adjacent' not in GEOMETRY_LOSSES
    dec: Trainee = make_trainee(model, ('rank', 'attn_support', 'match'), {})
    assert 'decoder' in dec.aux and 'recon_feat' not in dec.aux
    assert set(DECODER_LOSSES) == {'recon_feat', 'attn_support', 'match', 'cat'}
    assert set(GEOMETRY_LOSSES) == {'recon_feat', 'attn_support', 'match', 'cat', 'topo'}
    assert set(MONITORS) <= set(LOSSES)

    def opts(losses: List[str], negatives: List[str], attn_heads: int = 2, shared: int = 0, mined: int = 192, fn_overlap: float = 0.30) -> SimpleNamespace:
        return SimpleNamespace(losses=losses, negatives=negatives, attn_heads=attn_heads, shared=shared, mined=mined, fn_overlap=fn_overlap)

    check_options(opts(['rank', 'attn_support', 'match'], ['near_ring']), 2.0)
    check_options(opts(['rank'], ['slidewin_top', 'winvit_top'], shared=8192), 2.0)
    check_options(opts(['rank', 'desc_vcreg'], ['slidewin_top'], shared=8), 2.0)
    check_options(opts(['rank', 'recon_feat', 'attn_support', 'cat', 'match'], ['slidewin_top']), 2.0)
    check_options(opts(['rank', 'desc_vcreg'], ['slidewin_top']), 2.0)
    check_options(opts(['rank_nograd', 'desc_align', 'desc_vcreg'], ['slidewin_top']), 2.0)
    for bad_losses in (['desc_align', 'desc_vcreg'], ['rank', 'rank_nograd', 'desc_align', 'desc_vcreg'], ['rank', 'desc_align'], ['rank_nograd', 'desc_vcreg'],
                       ['rank_nograd', 'desc_align'], ['desc_vcreg']):
        try:
            check_options(opts(bad_losses, ['slidewin_top']), 2.0)
            raise AssertionError(f'{bad_losses} was accepted')
        except ValueError:
            pass
    for bad, near in ((opts(['rank', 'match'], ['slidewin_top']), 2.0), (opts(['attn_support'], ['slidewin_top']), 2.0), (opts(['rank'], ['near_ring']), 3.0),
                      (opts(['rank'], ['slidewin_top'], shared=-1), 2.0), (opts(['rank'], ['slidewin_top'], fn_overlap=0.0), 2.0),
                      (opts(['rank'], ['slidewin_top'], fn_overlap=1.0), 2.0), (opts(['rank'], ['slidewin_top', 'winvit_top'], mined=0), 2.0),
                      (opts(['rank', 'cat'], ['slidewin_top']), 2.0),
                      (opts(['rank', 'attn_support'], ['slidewin_top'], attn_heads=-1), 2.0)):
        try:
            check_options(bad, near)
            raise AssertionError(f'{bad} was accepted')
        except ValueError:
            pass
    return 'only topo: no decoder; only adjacent: the pair head and no geometry; match without attn_support, no rank, a ring inside the near windows, a negative --shared, --fn-overlap 0 or 1, winvit_top with --mined 0: refused'


def run_settings(**kw: Any) -> Dict[str, Any]:
    '''The settings a code is read from: the flags of `train.parse_own` at rank distill recon_feat attn_support (every head), lattice placement, `kw` changed.'''
    out: Dict[str, Any] = dict(losses=['rank', 'distill', 'recon_feat', 'attn_support'], negatives=['slidewin_top', 'random_level'], place='lattice',
                               rank_mask_share=0.0)
    out.update(kw)
    return out


def t_the_code_of_a_run_is_the_abbreviations_of_its_mechanisms_in_the_tables_order() -> str:
    assert '+'.join(MECHANISMS) == 'RankInfoNCE+RankNCEVCReg+RankVCReg+SwDistill+CatInfoNCE+CatCos+VCReg+OSAphs+OSA+CVCF+TokCorr+TopoAlign+NRP+NearNeg+SelfNeg+SharedNeg+OvlMask+OvlGrade+MQR+SubJitter', '+'.join(MECHANISMS)
    assert all(a.isascii() and a.isalpha() for a in MECHANISMS), 'an abbreviation is ASCII letters only: the arm grammar splits on - + : @'
    b_code: str = 'RankInfoNCE+SwDistill+OSA+CVCF'
    assert mechanism_code(run_settings()) == b_code, 'rank distill recon_feat attn_support on every head, no jitter'
    assert mechanism_code(run_settings(place='subtile')) == b_code + '+SubJitter', 'sub-tile placement'
    full: Dict[str, Any] = run_settings(losses=['rank', 'distill', 'recon_feat', 'attn_support', 'match', 'topo', 'adjacent'],
                                        negatives=['slidewin_top', 'winvit_top', 'random_level', 'near_ring'], place='subtile', rank_mask_share=0.5, shared=8, zones='overlap')
    assert mechanism_code(full) == 'RankInfoNCE+SwDistill+OSA+CVCF+TokCorr+TopoAlign+NRP+NearNeg+SelfNeg+SharedNeg+OvlMask+MQR+SubJitter', 'all but the variants'
    assert mechanism_code(run_settings(losses=['distill', 'attn_support', 'rank', 'recon_feat'])) == b_code, 'the order of the flags does not matter'
    assert mechanism_code(run_settings(losses=['rank', 'distill'])) == 'RankInfoNCE+SwDistill', 'A'
    # the self-mined negatives, the shared pool and the overlap rule; a setting written before `shared` and `zones` existed reads as off (zones: the old rule)
    new_run: str = mechanism_code(run_settings(losses=['rank'], place='subtile', negatives=['slidewin_top', 'winvit_top', 'random_level'], shared=8192, zones='overlap'))
    assert new_run == 'RankInfoNCE+SelfNeg+SharedNeg+OvlMask+SubJitter', new_run
    assert mechanism_code(run_settings(losses=['rank'], place='subtile')) == 'RankInfoNCE+SubJitter', 'no `shared`, no `zones`: both off'
    assert mechanism_code(run_settings(losses=['rank'], place='subtile', zones='overlap')) == 'RankInfoNCE+OvlMask+SubJitter'
    assert mechanism_code(run_settings(losses=['rank'], place='subtile', shared=8192, zones='overlap_grade',
                                       negatives=['slidewin_top', 'winvit_top', 'random_level'])) == 'RankInfoNCE+SelfNeg+SharedNeg+OvlGrade+SubJitter'
    try:
        check_code('RankInfoNCE+OvlMask+OvlGrade+SubJitter')
        raise AssertionError('OvlMask and OvlGrade together were accepted')
    except ValueError:
        pass
    assert mechanism_code(run_settings(losses=['rank'], place='subtile', neg_nograd=True)) == 'RankInfoNCE+SubJitter', 'a key of a deleted mechanism is not read'
    try:
        check_code('RankInfoNCE+SubJitter+NegNoGrad')
        raise AssertionError('the deleted mechanism NegNoGrad was accepted')
    except ValueError:
        pass
    # every loss, negative source and placer of the registries is accounted for: one switch, one abbreviation (a new one without a row fails here)
    loss_abbr: Dict[str, str] = {'distill': 'SwDistill', 'recon_feat': 'CVCF', 'attn_support': 'OSA', 'match': 'TokCorr',
                                 'cat': 'CatInfoNCE', 'vcreg': 'VCReg', 'topo': 'TopoAlign', 'adjacent': 'NRP'}
    for name in [n for n in LOSSES if n not in ('rank_nograd', 'desc_align', 'desc_vcreg')]:                 # the retrieval objectives are tested on their own
        got: str = mechanism_code(run_settings(losses=['rank', name] if name != 'rank' else ['rank']))
        assert got == ('RankInfoNCE' if name == 'rank' else f'RankInfoNCE+{loss_abbr[name]}'), (name, got)
    for name in NEGATIVES:
        assert mechanism_code(run_settings(negatives=[name])) == b_code + {'near_ring': '+NearNeg', 'winvit_top': '+SelfNeg'}.get(name, ''), name
    for name in PLACERS:
        assert mechanism_code(run_settings(place=name)) == b_code + ('+SubJitter' if name == 'subtile' else ''), name
    try:
        mechanism_code({'losses': ['rank']})
        raise AssertionError('settings that lack a key were read')
    except KeyError:
        pass
    # round 3: the old settings have no `attn_heads` and read as 0; the new run's code
    new: Dict[str, Any] = run_settings(losses=['rank', 'recon_feat', 'attn_support', 'cat'], place='subtile', attn_heads=2)
    assert mechanism_code(new) == 'RankInfoNCE+CatInfoNCE+OSAphs+CVCF+SubJitter', mechanism_code(new)
    assert mechanism_code({**new, 'attn_heads': 0}) == 'RankInfoNCE+CatInfoNCE+OSA+CVCF+SubJitter', 'attn_heads 0: every head, plain OSA'
    assert mechanism_code({**new, 'cat_form': 'cosine'}) == 'RankInfoNCE+CatCos+OSAphs+CVCF+SubJitter', 'the code word follows the form of cat'
    assert mechanism_code(run_settings(losses=['rank', 'attn_support'])) == 'RankInfoNCE+OSA', 'a setting written before attn_heads existed reads as 0'
    return f'B {b_code}, all {mechanism_code(full)}, round 3 {mechanism_code(new)}'


def t_a_trained_embedder_is_vit_width_code_and_a_wrong_code_is_refused() -> str:
    b_code: str = 'RankInfoNCE+SwDistill+OSA+CVCF'
    assert embedder_name(1024, b_code) == f'vit1024-{b_code}' and embedder_name(512, 'RankInfoNCE+SwDistill') == 'vit512-RankInfoNCE+SwDistill'
    for width, code in ((1024, 'RankInfoNCE+Nope'), (1024, 'SwDistill+RankInfoNCE'), (1024, 'RankInfoNCE+RankInfoNCE'), (1024, ''), (256, b_code), (1024, 'infonce'),
                        (1024, 'RDCA'), (1024, 'RankInfoNCE+'), (1024, 'RankInfoNCE-SwDistill'),
                        (1024, 'RankInfoNCE+CatInfoNCE+CatCos'), (1024, 'RankInfoNCE+OSAphs+OSA'), (1024, 'RankInfoNCE+OSAphsX')):
        try:
            embedder_name(width, code)
            raise AssertionError(f'vit{width}-{code!r} was accepted')
        except ValueError:
            pass
    # a retired mechanism's name is READ (weights on disk, the arm grammar) and never WRITTEN (the trainer's `embedder_name`, `check_code` without `reading`)
    for old in ('vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlSoft+SubJitter', 'vit512-RankInfoNCE+SwDistill+CatInfoNCE+OA+CVC', 'vit1024-RankInfoNCE+OSA+CVCF+SubJitter+NegNoGrad'):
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
    for bad in ('vit1024-RankInfoNCE+SubJitter+OvlSoft', 'vit1024-RankInfoNCE+OvlMask+OvlSoft+SubJitter'):
        try:
            is_embedder(bad)
            raise AssertionError(f'{bad} was accepted')
        except ValueError:
            pass
    assert is_embedder('vit1024-RankInfoNCE+CatInfoNCE+OSAphs+CVCF+SubJitter'), 'a new-run code is a valid embedder'
    assert is_embedder(f'vit1024-{b_code}') and not is_embedder('vit1024') and not is_embedder('pca512') and not is_embedder('anc1024')
    try:
        is_embedder('vit1024-SwDistill+RankInfoNCE')
        raise AssertionError('abbreviations out of order were accepted')
    except ValueError:
        pass
    return f'vit1024-{b_code}'


@torch.no_grad()
def t_a_saved_checkpoints_embedder_equals_its_files_embedder() -> str:
    model: WinViT = random_model(12, out_dim=1024)
    with tempfile.TemporaryDirectory() as d:
        args: SimpleNamespace = SimpleNamespace(out=d, train_datasets=['@pure-train'], tag='', encoder='Uni2CoAE+RPV2', pooling='cls')
        own: SimpleNamespace = SimpleNamespace(losses=['rank', 'distill', 'recon_feat', 'attn_support'], negatives=['slidewin_top', 'random_level'], init='start.pt',
                                               place='lattice', rank_mask_share=0.0, attn_heads=0, shared=0, zones='near', fn_overlap=0.30)
        for which in ('last', 'best'):
            save_models(args, own, model, which, 3, {})
        names: List[str] = sorted(os.listdir(os.path.join(d, 'weights')))
        assert not any(n.endswith('.tmp') for n in names), names
        assert len(names) == 4, names
        for name in names:
            found = re.match(r'^pure-train--Uni2CoAE\+RPV2--cls--(vit\d+-[A-Za-z+.]+)--(best|last)\.pt$', name)
            assert found is not None, name
            path: str = os.path.join(d, 'weights', name)
            _, ckpt = build_rerank_from_checkpoint(path, 'cpu')
            assert ckpt['extra']['embedder'] == found.group(1) == f'vit{ckpt["hparams"]["out_dim"]}-RankInfoNCE+SwDistill+OSA+CVCF', (name, ckpt['extra']['embedder'])
            WindowEmbeddings(path, 7, found.group(1)).loaded('cpu', 'cls')
    return ', '.join(names)


def t_match_reads_the_mean_over_the_heads() -> str:
    g: torch.Generator = torch.Generator().manual_seed(7)
    n, m = 6, 5
    attn: torch.Tensor = torch.softmax(torch.randn(4, n, m, generator=g), dim=-1)
    overlap: torch.Tensor = torch.softmax(torch.randn(n, m, generator=g) * 2, dim=1)
    covered: torch.Tensor = torch.tensor([True, True, False, True, False, True])
    batch, outputs, cfg = losses_fixture()
    b: FovBatch = replace(batch[0], overlap=overlap, covered=covered)
    p: torch.Tensor = overlap[covered]
    sim: torch.Tensor = torch.randn(n, m, generator=g)
    mixed: LossCfg = LossCfg(match_tau=0.1, match_imitation=0.5)
    target: torch.Tensor = 0.5 * p + 0.5 * attn.mean(dim=0)[covered]
    log_q: torch.Tensor = F.log_softmax(sim[covered] / 0.1, dim=1)
    want: torch.Tensor = (target * (target.clamp_min(1e-12).log() - log_q)).sum(dim=1).mean()
    have: torch.Tensor = match_loss([b], [FovOutputs(scores=outputs[0].scores, match_sim=sim, attn=attn)], mixed)
    assert abs(float(have) - float(want)) < 1e-6, (float(have), float(want))
    return 'match_loss on [4, n, m] attention equals the hand-made KL on its mean over the heads'


def fake_seen(rows: int, cols: int, pick: List[bool], extra: Dict[str, Any], tile_mean: Optional[torch.Tensor] = None) -> CompletionInput:
    '''A group of one FoV as a completion sees it: window and query features random, the overlap the identity.'''
    n: int = rows * cols
    g: torch.Generator = torch.Generator().manual_seed(11)
    fov: Any = SimpleNamespace(extra=extra, slide='s', level=0, index=0)
    return CompletionInput(fovs=[fov], shape=(rows, cols), pick=torch.tensor([pick]), pick_host=np.array([pick]), overlap=torch.eye(n)[None],
                           window_raw=torch.randn(1, n, F_DIM, generator=g), query_raw=torch.randn(1, n, F_DIM, generator=g),
                           tile_mean=torch.randn(F_DIM, generator=g) * 0.1 if tile_mean is None else tile_mean)


def t_turned_rgb_and_the_scan_keys_of_the_geometry() -> str:
    rng: np.random.Generator = np.random.default_rng(0)
    img: np.ndarray = rng.integers(0, 256, size=(6, 4, 3), dtype=np.uint8)
    for k in range(4):
        got: np.ndarray = turned_rgb(img, k)
        assert np.array_equal(got, np.rot90(img, k)) and got.flags['C_CONTIGUOUS'] and got.dtype == np.uint8
        grey: np.ndarray = np.clip(np.rint(got.astype(np.float32) @ np.array((0.299, 0.587, 0.114), dtype=np.float32)), 0, 255)
        assert int(np.abs(turned_grey(img, k).astype(np.int32) - grey.astype(np.int32)).max()) <= 1, 'the grey scan is the grey of the rgb scan'
    assert sorted(SCANS) == ['q_scan_grey', 'q_scan_rgb']

    class Cam:
        rect_w_l0: float = 768.0
        output_w: int = 768

        def output_to_level0(self, x0: int, y0: int, u: float, v: float, rot_deg: float = 0.0, scale: float = 1.0) -> Tuple[float, float]:
            return (u, v)

    class Supply:
        def camera_for(self, ds: float) -> Cam:
            return Cam()

    meta: Any = SimpleNamespace(ds=1.0, fov_rect=(0, 0), slide='t')
    params: Dict[str, Any] = {'rot_deg': 0.0, 'scale': 1.0}
    photo: np.ndarray = np.zeros((512, 768, 3), dtype=np.uint8)
    twin: np.ndarray = np.full((512, 768, 3), 7, dtype=np.uint8)
    truth: Any = SimpleNamespace(rot=0)
    none: ScanGeometry = ScanGeometry('t', ())
    out: Dict[str, Any] = none(Supply(), meta, params, photo, truth, None)
    assert not any(k.startswith('q_scan') for k in out) and tuple(out['q_centre_l0'].shape) == (2, 3, 2), 'no scan asked: no twin photo needed'
    both: ScanGeometry = ScanGeometry('t', ('q_scan_grey', 'q_scan_rgb'))
    out = both(Supply(), meta, params, photo, truth, twin)
    assert out['q_scan_rgb'].shape == (512, 768, 3) and out['q_scan_grey'].shape == (512, 768), 'one twin photo, both scans'
    default: ScanGeometry = ScanGeometry('t', ('q_scan_grey',))
    assert 'q_scan_rgb' not in default(Supply(), meta, params, photo, truth, twin)
    assert ScanGeometry('t').scans == ('q_scan_grey',), 'the default is what the first rounds used'
    try:
        ScanGeometry('t', ('q_scan_nope',))
        raise AssertionError('an unknown scan was accepted')
    except KeyError:
        pass
    return 'turned_rgb == np.rot90 (contiguous); grey of it == turned_grey (1 level); no scan: no twin photo; the default keeps the grey scan'


def fake_context() -> CompletionContext:
    return CompletionContext(dim=8, in_dim=F_DIM, device=torch.device('cpu'))


def tile_mean_colour(rgb: np.ndarray, retriever: Any) -> torch.Tensor:
    '''A fake encoder: the mean colour of each 256 px tile, padded to `F_DIM` with ones.'''
    rows, cols = rgb.shape[0] // 256, rgb.shape[1] // 256
    out: torch.Tensor = torch.ones(rows, cols, F_DIM)
    for r in range(rows):
        for c in range(cols):
            out[r, c, :3] = torch.from_numpy(rgb[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256].reshape(-1, 3).mean(axis=0).astype(np.float32))
    return out


def t_the_twin_feature_target_is_the_centred_unit_feature_of_the_twins_tile() -> str:
    comp: TwinFeature = TwinFeature(fake_context(), encode=tile_mean_colour)
    rng: np.random.Generator = np.random.default_rng(1)
    rgb: np.ndarray = rng.integers(1, 255, size=(512, 768, 3), dtype=np.uint8)
    res: Any = SimpleNamespace(extra={'q_scan_rgb': rgb}, slide='s', level=0, index=0, retriever=None)
    comp.prepare(res)
    assert 'q_twin_grid' in res.extra and 'q_scan_rgb' not in res.extra, 'the photo is dropped once encoded'
    pick: List[bool] = [False, True, False, True, True, False]
    seen: CompletionInput = fake_seen(2, 3, pick, res.extra)
    got: FeatureTarget = comp.targets(seen, torch.device('cpu'))
    grid: torch.Tensor = tile_mean_colour(rgb, None).reshape(6, F_DIM)
    for i, tile in enumerate([1, 3, 4]):
        want: torch.Tensor = F.normalize(grid[tile], dim=0) - seen.tile_mean
        assert float((got.y[i] - want).abs().max()) < 1e-6, (i, tile)
        own: torch.Tensor = F.normalize(seen.query_raw[0, tile], dim=0) - seen.tile_mean
        assert float((got.own[i] - own).abs().max()) < 1e-6
        copy: torch.Tensor = F.normalize(seen.window_raw[0, tile], dim=0) - seen.tile_mean
        assert float((got.copy[i] - copy).abs().max()) < 1e-6, 'with the identity as the overlap, the copy is the window\'s own tile'
    assert tuple(got.y.shape) == (3, F_DIM) and not got.y.requires_grad
    wrong: CompletionInput = fake_seen(3, 2, [False, True, False, True, True, False], res.extra)
    try:
        comp.targets(wrong, torch.device('cpu'))
        raise AssertionError('a twin of another grid was accepted')
    except ValueError:
        pass
    assert COMPLETIONS['recon_feat'] is TwinFeature and TwinFeature.scan == 'q_scan_rgb'
    return 'y[i] == normalize(twin tile) - tile_mean for the picked tiles in row-major order; copy and own likewise; a grid of another shape stops'


def feature_fixture(k: int = 3, seed: int = 0) -> Tuple[FovBatch, FovOutputs, FeatureTarget, LossCfg]:
    g: torch.Generator = torch.Generator().manual_seed(seed)
    batch, outputs, cfg = losses_fixture()
    tgt: FeatureTarget = FeatureTarget(y=torch.randn(k, F_DIM, generator=g), copy=torch.randn(k, F_DIM, generator=g), own=torch.randn(k, F_DIM, generator=g))
    return replace(batch[0], completion={'recon_feat': tgt}), outputs[0], tgt, cfg


def t_recon_feat_is_a_negative_cosine_and_its_monitors_say_what_beats_copying() -> str:
    b, o, tgt, cfg = feature_fixture()
    same: FovOutputs = FovOutputs(scores=o.scores, completion={'recon_feat': 2.5 * tgt.y})
    assert float(recon_feat_loss([b], [same], cfg)) < 1e-6, 'a positive multiple of the target costs nothing'
    opposite: FovOutputs = FovOutputs(scores=o.scores, completion={'recon_feat': -tgt.y})
    assert abs(float(recon_feat_loss([b], [opposite], cfg)) - 2.0) < 1e-6
    empty: FovBatch = replace(b, completion={})
    only: float = float(recon_feat_loss([b, empty], [opposite, FovOutputs(scores=o.scores)], cfg))
    assert abs(only - 2.0) < 1e-6, 'a FoV with no picked tile is not counted'
    mon: Dict[str, float] = monitored(('recon_feat',), [b], [same], cfg)
    assert sorted(mon) == ['cvcf_cos', 'cvcf_cos_copy', 'cvcf_cos_own'] and abs(mon['cvcf_cos'] - 1.0) < 1e-6, mon
    by_hand: float = float(F.cosine_similarity(tgt.copy, tgt.y, dim=-1).mean())
    assert abs(mon['cvcf_cos_copy'] - by_hand) < 1e-6
    return 'loss 0 at a multiple of the target, 2 at its opposite; FoVs without picked tiles are left out; cvcf_cos 1 at the target'


def support_fixture() -> Tuple[FovBatch, torch.Tensor, LossCfg]:
    '''3 covered query tiles over 4 window tiles; head 0 and head 1 of the attention, with the numbers worked out in the test.'''
    overlap: torch.Tensor = torch.tensor([[0.7, 0.3, 0.0, 0.0], [0.0, 0.6, 0.4, 0.0], [0.0, 0.0, 0.1, 0.9]])
    head0: torch.Tensor = torch.tensor([[0.5, 0.2, 0.3, 0.0], [0.0, 0.6, 0.4, 0.0], [0.0, 0.0, 0.0, 1.0]])
    head1: torch.Tensor = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.2, 0.8]])
    batch, outputs, cfg = losses_fixture()
    return replace(batch[0], overlap=overlap, covered=torch.ones(3, dtype=torch.bool)), torch.stack([head0, head1]), cfg


def t_attn_support_asks_for_the_support_and_leaves_the_share_inside_it_free() -> str:
    b, attn, cfg = support_fixture()
    scores: Dict[int, torch.Tensor] = losses_fixture()[1][0].scores
    one: LossCfg = replace(cfg, attn_heads=1)
    both: LossCfg = replace(cfg, attn_heads=0)
    leaf: torch.Tensor = attn.clone().requires_grad_()
    loss: torch.Tensor = attn_support_loss([b], [FovOutputs(scores=scores, attn=leaf)], one)
    assert abs(float(loss) - (-math.log(0.7) / 3.0)) < 1e-6, float(loss)
    loss.backward()
    assert leaf.grad is not None and float(leaf.grad[0].abs().max()) > 0.0 and float(leaf.grad[1:].abs().max()) == 0.0, 'only the first head has a term'
    other: torch.Tensor = attn.clone()
    other[1] = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3)
    assert float(attn_support_loss([b], [FovOutputs(scores=scores, attn=other)], one)) == float(loss.detach()), 'a free head does not change the loss'
    every: float = float(attn_support_loss([b], [FovOutputs(scores=scores, attn=attn)], both))
    want: float = (-math.log(0.7) - math.log(1e-12)) / 6.0           # head 0: 0.7, 1, 1 on the support; head 1: 1, 0 (clamped to 1e-12), 1
    assert abs(every - want) < 1e-3, (every, want)
    inside: torch.Tensor = torch.zeros(2, 3, 4)
    inside[:, 0, 1] = 1.0                                           # the SMALLEST overlap of the support: still all inside it
    inside[:, 1, 2] = 1.0
    inside[:, 2, 2] = 1.0
    assert float(attn_support_loss([b], [FovOutputs(scores=scores, attn=inside)], both)) < 1e-9
    half: torch.Tensor = torch.zeros(2, 3, 4)                      # half of each row on the support, half off it
    half[:, 0, 0] = 0.5
    half[:, 0, 2] = 0.5
    half[:, 1, 1] = 0.5
    half[:, 1, 0] = 0.5
    half[:, 2, 3] = 0.5
    half[:, 2, 0] = 0.5
    assert abs(float(attn_support_loss([b], [FovOutputs(scores=scores, attn=half)], both)) - math.log(2.0)) < 1e-6
    partial: FovBatch = replace(b, covered=torch.tensor([True, False, True]))
    assert abs(float(attn_support_loss([partial], [FovOutputs(scores=scores, attn=attn)], one)) - (-math.log(0.7) / 2.0)) < 1e-6, 'an uncovered tile is not counted'
    mon: Dict[str, float] = monitored(('attn_support',), [b], [FovOutputs(scores=scores, attn=attn)], one)
    assert abs(mon['attn_in_support'] - 0.9) < 1e-6 and abs(mon['attn_free_in_support'] - 2.0 / 3.0) < 1e-6, mon
    q: torch.Tensor = attn.mean(dim=0)
    kl: float = 0.7 * math.log(0.7 / q[0, 0]) + 0.3 * math.log(0.3 / q[0, 1]) + 0.6 * math.log(0.6 / q[1, 1]) + 0.4 * math.log(0.4 / q[1, 2])
    assert abs(mon['attn_kl'] - kl / 3.0) < 1e-5, (mon['attn_kl'], kl / 3.0)
    assert abs(mon['attn_peak'] - 0.65) < 1e-6 and abs(mon['overlap_peak'] - (0.7 + 0.6 + 0.9) / 3.0) < 1e-6 and 'attn_entropy' in mon, mon
    assert 'attn_free_in_support' not in monitored(('attn_support',), [b], [FovOutputs(scores=scores, attn=attn)], both), 'no free head when all are read'
    return 'support mass: -log of it per supervised head; free heads and uncovered tiles have no term; the monitors equal the hand-made numbers'


def t_cat_is_a_negative_cosine_with_the_teachers_token() -> str:
    g: torch.Generator = torch.Generator().manual_seed(9)
    batch, outputs, cfg = losses_fixture()
    cfg = replace(cfg, cat_form='cosine')
    target: torch.Tensor = torch.randn(4, 8, generator=g)
    b: FovBatch = replace(batch[0], cat_target=target)
    o: FovOutputs = FovOutputs(scores=outputs[0].scores, cat=target.clone())
    assert float(cat_loss([b], [o], cfg)) < 1e-6
    assert abs(float(cat_loss([b], [FovOutputs(scores=outputs[0].scores, cat=-target)], cfg)) - 2.0) < 1e-6
    mon: Dict[str, float] = monitored(('cat',), [b], [o], cfg)
    assert abs(mon['cat_cos'] - 1.0) < 1e-6 and mon['cat_target_std'] > 0.3, mon
    flat: FovBatch = replace(batch[0], cat_target=target[:1].expand(4, 8).clone())
    assert monitored(('cat',), [flat], [o], cfg)['cat_target_std'] < 1e-6, 'a teacher that is one token for every tile'
    return 'loss 0 at the target, 2 at its opposite; cat_target_std 0 for a collapsed teacher'


def t_the_student_sees_mask_tokens_and_cat_trains_the_encoder_but_not_the_teacher() -> str:
    model: WinViT = random_model(60)
    grid: torch.Tensor = grid_of(12, 14, seed=61)
    visit: WinViTVisit = fake_visit(grid)
    ctx: CompletionContext = fake_context()
    comp: TwinFeature = TwinFeature(ctx, encode=tile_mean_colour)
    trainee: Trainee = make_trainee(model, ('rank', 'recon_feat', 'attn_support', 'cat'), {'recon_feat': comp})
    assert sorted(trainee.aux) == ['cat', 'decoder', 'recon_feat'], list(trainee.aux)
    trainee.train()
    seen_inputs: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    original: Callable[..., torch.Tensor] = model.tokens

    def spy(h0: torch.Tensor, coords: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        seen_inputs.append((h0.detach().clone(), None if keep is None else keep.clone()))
        return original(h0, coords, keep)

    model.tokens = spy                                                           # type: ignore[method-assign]
    found: Optional[Any] = None
    for seed in range(20):
        fov: WinViTFov = fake_fov(model, grid, 3, 4, (4, 5))
        a, b = 4, 5
        fov.extra['q_centre_l0'] = np.stack(np.meshgrid((4 + np.arange(b) + 0.5) * 256.0, (3 + np.arange(a) + 0.5) * 256.0), axis=-1).astype(np.float64)
        fov.extra['q_side_l0'] = 256.0
        fov.extra['q_twin_grid'] = torch.randn(a, b, F_DIM, generator=torch.Generator().manual_seed(seed))
        aids: Aids = Aids(names=('rank', 'recon_feat', 'attn_support', 'cat'), completions={'recon_feat': comp}, coverage=Coverage(), pairs=0, rank_mask_share=0.0)
        seen_inputs.clear()
        draws: List[FovDraw] = draw_step(visit, [fov], [], LabelConfig(), np.random.default_rng(seed), aids, True)
        got = forward_auxes(trainee, visit, draws, aids, torch.device('cpu'))[0]
        if got.cat_target is not None:
            found = got
            break
    model.tokens = original                                                      # type: ignore[method-assign]
    assert found is not None, 'no draw had a masked, covered tile'
    assert not found.cat_target.requires_grad and found.cat is not None and found.cat.requires_grad
    assert tuple(found.attn.shape) == (model.cfg.heads, 20, 20), 'the decoder\'s attention is kept a head at a time'
    assert set(found.completion_pred) == {'recon_feat'} == set(found.completion_target)
    assert len(seen_inputs) == 1, 'one encoder pass for the window, the visible query and the student'
    all_h0: torch.Tensor = seen_inputs[0][0]
    all_keep: Optional[torch.Tensor] = seen_inputs[0][1]
    assert all_keep is not None and tuple(all_h0.shape[:2]) == (3, 20) and bool(all_keep[0].all()) and bool(all_keep[2].all())
    student: torch.Tensor = all_h0[2]                                            # the last sequence: the student's, every tile there
    n_visible: int = int(all_keep[1].sum())                                      # the one before: the decoder's visible tokens (the others are `keep` False)
    h_query: torch.Tensor = model.embed_tiles(fov.queries[0].float()).reshape(20, -1).detach()
    mask_token: torch.Tensor = trainee.aux['cat'].mask_token.detach()[None] + sincos_2d(4, 5, student.shape[-1])                  # the token + the fixed sincos of the tile
    is_mask: List[bool] = [bool(torch.allclose(student[i], mask_token[i].to(student.dtype), atol=1e-6)) for i in range(20)]
    is_query: List[bool] = [bool(torch.allclose(student[i], h_query[i], atol=1e-6)) for i in range(20)]
    assert all(m != q for m, q in zip(is_mask, is_query)) and sum(is_mask) == 20 - n_visible > 0, 'masked tiles: the mask token; the others: the tile'
    loss: torch.Tensor = cat_loss([FovBatch(pos=torch.zeros(1, dtype=torch.bool), near=torch.zeros(1, dtype=torch.bool), target=torch.zeros(1), teacher=torch.zeros(1),
                                            cat_target=found.cat_target)], [FovOutputs(scores={1024: torch.zeros(1)}, cat=found.cat)], LossCfg(cat_form='cosine'))
    trainee.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in trainee.aux['decoder'].parameters()), 'cat does not move the teacher'
    assert all(p.grad is None for p in trainee.aux['recon_feat'].parameters())
    assert trainee.aux['cat'].mask_token.grad is not None and float(trainee.aux['cat'].mask_token.grad.abs().sum()) > 0.0
    assert trainee.net.blocks[0].gamma1.grad is not None and float(trainee.net.blocks[0].gamma1.grad.abs().sum()) > 0.0, 'cat trains the encoder'
    return 'mask token at the masked tiles of the student, the tile elsewhere; cat_target has no graph; cat moves the encoder and CatHead only'


def t_student_mask_tokens_differ_by_position_at_init_and_a_run_without_cat_is_unaffected() -> str:
    model: WinViT = random_model(80)
    grid: torch.Tensor = grid_of(12, 14, seed=81)
    visit: WinViTVisit = fake_visit(grid)
    comp: TwinFeature = TwinFeature(fake_context(), encode=tile_mean_colour)
    fov: WinViTFov = fake_fov(model, grid, 3, 4, (4, 5))
    a, b = 4, 5
    fov.extra['q_centre_l0'] = np.stack(np.meshgrid((4 + np.arange(b) + 0.5) * 256.0, (3 + np.arange(a) + 0.5) * 256.0), axis=-1).astype(np.float64)
    fov.extra['q_side_l0'] = 256.0
    fov.extra['q_twin_grid'] = torch.randn(a, b, F_DIM, generator=torch.Generator().manual_seed(0))
    seen: List[torch.Tensor] = []
    original: Callable[..., torch.Tensor] = model.tokens

    def spy(h0: torch.Tensor, coords: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        seen.append(h0.detach().clone())
        return original(h0, coords, keep)

    model.tokens = spy                                                           # type: ignore[method-assign]
    names_cat: Tuple[str, ...] = ('rank', 'recon_feat', 'attn_support', 'cat')
    names_plain: Tuple[str, ...] = ('rank', 'recon_feat', 'attn_support')
    changed: List[int] = []
    for seed in range(20):
        seen.clear()
        for names in (names_cat, names_plain):
            trainee: Trainee = make_trainee(model, names, {'recon_feat': comp})
            trainee.train()
            aids: Aids = Aids(names=names, completions={'recon_feat': comp}, coverage=Coverage(), pairs=0, rank_mask_share=0.0)
            draws: List[FovDraw] = draw_step(visit, [fov], [], LabelConfig(), np.random.default_rng(seed), aids, True)
            forward_auxes(trainee, visit, draws, aids, torch.device('cpu'))
        if len(seen) == 2 and tuple(seen[0].shape[0:1]) == (3,):
            changed = [i for i in range(20) if not torch.allclose(seen[0][2][i], seen[0][1][i], atol=1e-6)]
            if len(changed) >= 2:
                break
    model.tokens = original                                                      # type: ignore[method-assign]
    assert len(changed) >= 2, 'no draw had two masked tiles'
    assert len(seen) == 2 and tuple(seen[0].shape[:2]) == (3, 20) and tuple(seen[1].shape[:2]) == (2, 20), 'cat adds one sequence, the student'
    student: torch.Tensor = seen[0][2]
    cos: torch.Tensor = F.cosine_similarity(student[changed[0]], student[changed[1]], dim=0)
    assert float(cos) < 1.0 - 1e-3, f'two masked positions share a student token (cos {float(cos):.6f})'
    assert torch.equal(seen[0][:2], seen[1]), 'without cat the window and visible sequences are the same as with it'
    return 'masked tiles differ by position at init (mask token + fixed sincos); a run without cat is unchanged'


def t_the_run_builds_what_its_losses_need_and_the_sets_agree() -> str:
    assert set(COMPLETION_LOSSES) == set(COMPLETIONS)
    assert set(ATTENTION_LOSSES) == {'attn_support'} and set(STUDENT_LOSSES) == {'cat'}
    model: WinViT = random_model(70)
    trainee: Trainee = make_trainee(model, ('rank', 'recon_feat', 'attn_support', 'cat'), {'recon_feat': TwinFeature(fake_context(), encode=tile_mean_colour)})
    assert sorted(trainee.aux) == ['cat', 'decoder', 'recon_feat'], 'no recon, no pair'
    assert isinstance(trainee.aux['recon_feat'], FeatureHead) and isinstance(trainee.aux['cat'], CatHead)
    assert tuple(trainee.aux['recon_feat'](torch.zeros(3, 8)).shape) == (3, F_DIM) and tuple(trainee.aux['cat'](torch.zeros(3, 8)).shape) == (3, 8)
    return 'recon_feat -> FeatureHead [k, F]; cat -> CatHead [k, dim]; decoder; nothing else'


def t_the_token_infonce_of_cat_matches_each_token_to_its_own_teacher_token() -> str:
    g: torch.Generator = torch.Generator().manual_seed(13)
    batch, outputs, cfg = losses_fixture()
    assert cfg.cat_form == 'infonce' and set(CAT_FORMS) == {'infonce', 'cosine'}, 'the default form is the token InfoNCE'
    teacher: torch.Tensor = torch.randn(6, 16, generator=g)
    b: FovBatch = replace(batch[0], cat_target=teacher)
    perfect: float = float(cat_loss([b], [FovOutputs(scores=outputs[0].scores, cat=teacher.clone())], cfg))
    assert perfect < 0.05, perfect
    shuffled: float = float(cat_loss([b], [FovOutputs(scores=outputs[0].scores, cat=teacher.flip(0).clone())], cfg))
    assert shuffled > perfect + 1.0, 'the same tokens at the wrong positions cost more'
    same: torch.Tensor = teacher[:1].expand(6, 16).clone()
    flat: float = float(cat_loss([replace(b, cat_target=same)], [FovOutputs(scores=outputs[0].scores, cat=same.clone())], cfg))
    assert abs(flat - math.log(6.0)) < 1e-5, (flat, math.log(6.0))
    other: FovBatch = replace(batch[0], cat_target=torch.randn(4, 16, generator=g))
    both: float = float(cat_loss([b, other], [FovOutputs(scores=outputs[0].scores, cat=teacher.clone()), FovOutputs(scores=outputs[0].scores, cat=other.cat_target.clone())], cfg))
    assert both < 0.1, 'the tokens of the other FoV are negatives too, and a perfect match still wins'
    return f'perfect {perfect:.4f}; wrong positions {shuffled:.2f}; all tokens equal {flat:.4f} == log 6'


def t_the_descriptor_losses_and_the_three_retrieval_objectives() -> str:
    batch, outputs, cfg = losses_fixture()
    scores: Dict[int, torch.Tensor] = outputs[0].scores
    n_cand: int = int(batch[0].pos.numel())
    # desc_vcreg: a collapsed set of descriptors is at the std hinge, a whitened one at 0
    flat: PoolDescriptors = PoolDescriptors(cand=torch.ones(n_cand, 8), query=torch.ones(4, 8), qrow=torch.zeros(n_cand, dtype=torch.long))
    hi: float = float(desc_vcreg_loss(batch, [FovOutputs(scores=scores, desc=flat)], cfg))
    assert hi > 0.9 * cfg.desc_vcreg_std, hi
    g: torch.Generator = torch.Generator().manual_seed(15)
    n, d = 4096, 8
    unit: torch.Tensor = F.normalize(torch.randn(n, d, generator=g), dim=-1)                                    # a spread over the unit sphere (the loss multiplies by sqrt(dim))
    white: PoolDescriptors = PoolDescriptors(cand=unit[:n - 4], query=unit[n - 4:], qrow=torch.zeros(n - 4, dtype=torch.long))
    big: PoolDescriptors = PoolDescriptors(cand=flat.cand * 100.0, query=flat.query * 100.0, qrow=flat.qrow)
    assert float(desc_vcreg_loss(batch, [FovOutputs(scores=scores, desc=big)], cfg)) > 0.9 * cfg.desc_vcreg_std, "growing the scale does not meet the target"
    lo: float = float(desc_vcreg_loss(batch, [FovOutputs(scores=scores, desc=white)], cfg))
    assert lo < 0.02, lo
    mon: Dict[str, float] = monitored(('desc_vcreg',), batch, [FovOutputs(scores=scores, desc=white)], cfg)
    assert abs(mon['desc_std'] - 1.0) < 0.03 and mon['desc_erank'] > d - 0.1 and mon['desc_offcov'] < 0.05, mon
    # desc_align: 0 when the query is the answer's descriptor; the best of several answers counts
    cand: torch.Tensor = torch.randn(n_cand, 8, generator=g)
    qrow: torch.Tensor = torch.arange(n_cand) % 4
    query: torch.Tensor = torch.randn(4, 8, generator=g)
    cand[3] = query[int(qrow[3])]
    same: PoolDescriptors = PoolDescriptors(cand=cand, query=query, qrow=qrow)
    assert float(desc_align_loss(batch, [FovOutputs(scores=scores, desc=same)], cfg)) < 1e-6
    # RankVCReg: rank is logged and carries no graph; the parameters learn from the descriptor losses only
    w: torch.Tensor = torch.randn(8, 8, generator=g).requires_grad_()
    live: PoolDescriptors = PoolDescriptors(cand=torch.randn(n_cand, 8, generator=g) @ w, query=torch.randn(4, 8, generator=g) @ w, qrow=qrow)
    out: List[FovOutputs] = [FovOutputs(scores=scores, desc=live)]
    assert rank_nograd_loss(batch, out, cfg).grad_fn is None and abs(float(rank_nograd_loss(batch, out, cfg)) - float(rank_loss(batch, out, cfg))) < 1e-6
    total, parts = weighted(('rank_nograd', 'desc_align', 'desc_vcreg'), DEFAULT_WEIGHTS, batch, out, cfg)
    assert parts['rank_nograd'] > 0.0 and set(parts) == {'rank_nograd', 'desc_align', 'desc_vcreg'}
    total.backward()
    assert w.grad is not None and float(w.grad.abs().sum()) > 0.0 and all(s.grad is None for s in scores.values()), 'rank gave no gradient'
    # the names
    assert RANK_GROUP == ('RankInfoNCE', 'RankNCEVCReg', 'RankVCReg')
    for losses, want in ((['rank'], 'RankInfoNCE'), (['rank', 'desc_vcreg'], 'RankNCEVCReg'), (['rank_nograd', 'desc_align', 'desc_vcreg'], 'RankVCReg')):
        assert mechanism_code(run_settings(losses=losses)) == want, (losses, mechanism_code(run_settings(losses=losses)))
    assert mechanism_code(run_settings(losses=['rank_nograd', 'desc_align', 'desc_vcreg'], place='subtile')) == 'RankVCReg+SubJitter'
    assert is_embedder('vit1024-RankVCReg+SubJitter') and not any(is_embedder_ok(c) for c in ('RankInfoNCE+RankVCReg', 'RankNCEVCReg+RankVCReg'))
    return f'desc_vcreg collapsed {hi:.3f}, whitened {lo:.1e}; desc_align 0 at the answer; RankVCReg: rank has no grad_fn, w gets gradient; three names, two refused'


def is_embedder_ok(code: str) -> bool:
    '''True when `vit1024-<code>` is a valid embedder (the code check raises ValueError otherwise).'''
    try:
        return is_embedder(f'vit1024-{code}')
    except ValueError:
        return False


def t_vcreg_penalizes_collapse_and_not_decorrelated_unit_variance() -> str:
    batch, outputs, cfg = losses_fixture()
    scores: Dict[int, torch.Tensor] = outputs[0].scores
    constant: torch.Tensor = torch.ones(32, 8)
    hi: float = float(vcreg_loss([batch[0]], [FovOutputs(scores=scores, student=constant)], cfg))
    assert hi > 0.9 * cfg.vcreg_std, hi
    g: torch.Generator = torch.Generator().manual_seed(14)
    n, d = 256, 8
    basis, _ = torch.linalg.qr(torch.cat([torch.ones(n, 1), torch.randn(n, d, generator=g)], dim=1))          # columns orthonormal, the 2nd.. orthogonal to the ones
    ortho: torch.Tensor = basis[:, 1:] * math.sqrt(n - 1)                                                       # mean 0, unbiased covariance = identity
    lo: float = float(vcreg_loss([batch[0]], [FovOutputs(scores=scores, student=ortho)], cfg))
    assert lo < 1e-3, lo
    correlated: torch.Tensor = ortho[:, :1].expand(n, d).clone()
    assert float(vcreg_loss([batch[0]], [FovOutputs(scores=scores, student=correlated)], cfg)) > 0.1, 'unit variance but one direction: the covariance term fires'
    none: float = float(vcreg_loss([batch[0]], [FovOutputs(scores=scores)], cfg))
    assert none == 0.0
    mon: Dict[str, float] = monitored(('cat',), [replace(batch[0], cat_target=ortho[:8])], [FovOutputs(scores=scores, cat=ortho[:8], student=ortho)], cfg)
    assert {'cat_tok_cos_mean', 'cat_tok_cos_var', 'cat_tok_std'} <= set(mon) and abs(mon['cat_tok_std'] - 1.0) < 1e-3, mon
    return f'constant tokens {hi:.3f}; decorrelated unit variance {lo:.1e}; the token-diversity monitors are written'


def twin_fov(model: WinViT, grid: torch.Tensor, qrow: int, qcol: int, turn: int, seed: int) -> WinViTFov:
    '''A `fake_fov` with what the auxiliary path reads of it (the scan geometry and the twin's feature grid), whose true rotation is `turn`.'''
    fov: WinViTFov = fake_fov(model, grid, qrow, qcol, (4, 5))
    fov.where = replace(fov.where, rotation=turn)
    a, b = int(fov.queries[turn].shape[0]), int(fov.queries[turn].shape[1])
    fov.extra['q_centre_l0'] = np.stack(np.meshgrid((qcol + np.arange(b) + 0.5) * 256.0, (qrow + np.arange(a) + 0.5) * 256.0), axis=-1).astype(np.float64)
    fov.extra['q_side_l0'] = 256.0
    fov.extra['q_twin_grid'] = torch.randn(a, b, F_DIM, generator=torch.Generator().manual_seed(seed))
    return fov


def t_a_step_of_several_fovs_is_its_fovs_one_at_a_time() -> str:
    cpu: torch.device = torch.device('cpu')
    model: WinViT = random_model(90)
    grid: torch.Tensor = grid_of(12, 14, seed=91)
    visit: WinViTVisit = fake_visit(grid)
    comp: TwinFeature = TwinFeature(fake_context(), encode=tile_mean_colour)
    names: Tuple[str, ...] = ('rank', 'attn_support', 'recon_feat')
    trainee: Trainee = make_trainee(model, names, {'recon_feat': comp})
    trainee.train()
    cfg: LossCfg = LossCfg(prefixes=(16, 32))
    weights: Dict[str, float] = dict(DEFAULT_WEIGHTS)
    aids: Aids = Aids(names=names, completions={'recon_feat': comp}, coverage=Coverage(), pairs=0, rank_mask_share=0.0)
    draws: List[FovDraw] = []
    for seed in range(10):                          # a draw in which each FoV has a masked, covered tile (a FoV without one is left out of a batched mean)
        fovs: List[WinViTFov] = [twin_fov(model, grid, 3, 4, 0, 1), twin_fov(model, grid, 5, 2, 0, 2), twin_fov(model, grid, 2, 6, 90, 3)]
        draws = draw_step(visit, fovs, [RandomLevel(30)], LabelConfig(), np.random.default_rng(seed), aids, True)
        if all(d.aux is not None and d.aux.masked is not None and bool((d.aux.masked & d.aux.covered).any()) for d in draws):
            break
    else:
        raise AssertionError('no draw gave every FoV a masked, covered tile')
    assert {d.aux.shape for d in draws if d.aux is not None} == {(4, 5), (5, 4)}, 'two grid shapes in one step'
    rng: np.random.Generator = np.random.default_rng(5)
    visible: Dict[int, np.ndarray] = {rot: ~draw_mask(int(draws[1].fov.queries[rot].shape[0]), int(draws[1].fov.queries[rot].shape[1]), rng)[1].reshape(-1)
                                      for rot in (0, 90, 180, 270)}
    draws[1] = replace(draws[1], rank_masks=visible)                                # one FoV's query vectors are made of the visible tiles of a mask
    keys: List[Tuple[int, str, int, int, int]] = list(draws[0].pool.keys)
    assert np.allclose(window_boxes(visit, draws[0].fov, keys), np.stack([window_box(visit, draws[0].fov, k) for k in keys])), 'the boxes are the one-by-one ones'

    def one_by_one() -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        trainee.zero_grad(set_to_none=True)
        losses: List[torch.Tensor] = [loss_of_draws(trainee, visit, [d], cfg, names, weights, aids, cpu)[0] for d in draws]
        mean: torch.Tensor = torch.stack(losses).mean()
        mean.backward()
        return mean, {n: p.grad.clone() for n, p in trainee.named_parameters() if p.grad is not None}

    batched_loss: torch.Tensor
    batched_grad: Dict[str, torch.Tensor]
    batched_loss, _ = loss_of_draws(trainee, visit, draws, cfg, names, weights, aids, cpu)
    trainee.zero_grad(set_to_none=True)
    batched_loss.backward()
    batched_grad = {n: p.grad.clone() for n, p in trainee.named_parameters() if p.grad is not None}
    single_loss, single_grad = one_by_one()
    assert abs(float(batched_loss) - float(single_loss)) < 1e-5, (float(batched_loss), float(single_loss))
    assert set(batched_grad) == set(single_grad) and len(batched_grad) > 0
    worst: float = max(float((batched_grad[n] - single_grad[n]).abs().max()) for n in batched_grad)
    assert worst < 1e-5, worst
    return f'3 FoVs (two grid shapes, one with a query mask) batched == one by one: loss {float(batched_loss):.5f}, largest gradient difference {worst:.1e}'


def t_a_saved_state_restores_the_run() -> str:
    cpu: torch.device = torch.device('cpu')

    def build(seed: int) -> Tuple[Trainee, torch.optim.Optimizer, Any, np.random.Generator]:
        trainee: Trainee = make_trainee(random_model(seed), ('rank', 'attn_support'), {})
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
                                          completions={}, rng=[Resume.rng_state(rng, cpu)], best=0.25, best_epoch=1, world=1,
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
    other_net: Trainee = make_trainee(random_model(102), ('rank',), {})
    other_shapes: Dict[str, torch.Tensor] = {k: v[:1] for k, v in other_net.state_dict().items() if v.ndim}
    try:
        Resume.compare_run(state, 1, 'RankInfoNCE', saved_args, {'trainee': state.trainee}, {'trainee': other_shapes})
        raise AssertionError('another architecture was accepted')
    except ValueError as e:
        assert 'architecture' in str(e) and '->' in str(e), str(e)
    return 'parameters, optimizer state, schedule, the next numpy draws and best are back; another flag or world, or a saved flag that is gone, is a warning old -> new; another architecture is refused'


def t_weights_from_names_a_dir_that_holds_the_file() -> str:
    from locascope.core.stage1_estimation.StageInterface import weights_path
    from locascope.paths import RESULT_DIR
    name: str = 'WinEmbed/weights/x--vit1024-A--best.pt'
    default: str = os.path.join(RESULT_DIR, name)
    saved: Optional[str] = os.environ.pop('LOCASCOPE_WEIGHTS_FROM', None)
    try:
        with tempfile.TemporaryDirectory() as d:
            assert weights_path(name) == default, 'unset'
            os.environ['LOCASCOPE_WEIGHTS_FROM'] = d
            assert weights_path(name) == default, 'set but the file is missing'
            own: str = os.path.join(d, 'x--vit1024-A--best.pt')
            open(own, 'w').close()
            assert weights_path(name) == own, 'set and the file is there'
    finally:
        os.environ.pop('LOCASCOPE_WEIGHTS_FROM', None)
        if saved is not None:
            os.environ['LOCASCOPE_WEIGHTS_FROM'] = saved
    return 'set -> the file there; set but missing and unset -> the results root'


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
    names: List[str] = short_names(['/x/pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SwDistill--best.pt',
                                    '/x/pure-train--Uni2CoAE+xP2--cls--anc1024--best.pt',
                                    '/y/pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SwDistill--best.pt'])
    assert names == ['RankInfoNCE+SwDistill', 'Wa', 'RankInfoNCE+SwDistill#2'], names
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
