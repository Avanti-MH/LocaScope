#!/usr/bin/env python3
"""Tests for the learned part of stage 2: the networks (`locascope/core/networks/WinEmbedNet.py`), their
checkpoints, the retriever that loads them (`RetrieverWinEmbed.WindowEmbeddings`), the tensors a network is given
(`RetrieverNeuralHead.py`), and the training code's pieces (`training/WinEmbed`: labels, losses,
metrics, steps, the embedding's loss).

    python tests/TestRetriever/test_neural.py

No slide, no encoder, no GPU. The networks are tiny and untrained, so what is
tested is what must be true of ANY weights -- shapes, that a checkpoint rebuilds
the network it saved, that the tensors a network is given are the window's tiles
in the order the retriever compared them, that a window of the slide and a query
laid out the same way embed alike -- and that the training can learn the one
thing a toy example offers: a planted window whose tiles equal the query's.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))



import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

from types import SimpleNamespace                                                    # noqa: E402

from tests.TestRetriever.test_context import cset, make_source, unit              # noqa: E402
from tests.TestRetriever.test_rerank import random_candidates                     # noqa: E402
from locascope.core.networks.Checkpoints import build_rerank_from_checkpoint, save_rerank_checkpoint   # noqa: E402
from locascope.core.networks.WinEmbedChoices import build_rerank                           # noqa: E402
from locascope.core.networks.WinEmbedNet import ProjCfg, WinProjector                       # noqa: E402
from locascope.training.WinEmbed.fit_proj import CovAccumulator, covariance, principal_rows, random_rows   # noqa: E402
from locascope.core.stage2_retrieval.Context import (GridSource, LevelFeatures, MemorySource, QueryFeatures,   # noqa: E402
                                      WindowBatch, top_candidates)
from locascope.core.stage2_retrieval.RetrieverNeuralHead import (N_GLOBAL, N_PAIR, N_SCALAR, NeuralInputs,   # noqa: E402
                                                  neural_inputs, pair_features)
from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings                           # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import Candidate, CandidateSet   # noqa: E402

from locascope.training.WinEmbed.Embed import EmbedFov, EmbedVisit, VisitPrep, embed_loss, prepare_visit, window_labels  # noqa: E402
from locascope.training.WinEmbed.Labels import (Boxes, LabelConfig, Labels, choose_subset,        # noqa: E402
                                        label_windows)
from locascope.training.WinEmbed.Losses import (bce_loss, listwise_loss, loc_loss, pool_softmax_loss,   # noqa: E402
                                        rerank_loss, rot_loss, topk_hinge_loss)
from locascope.training.WinEmbed.Metrics import first_hit_rank, recall_at                         # noqa: E402
from locascope.training.WinEmbed.train import prefetch                                        # noqa: E402
from locascope.training.WinEmbed.Runtime import broadcast_parameters, sync_gradients              # noqa: E402
from locascope.training.WinEmbed.Steps import grads_finite, idle_step, scaled_lr                  # noqa: E402
from locascope.training import Resume                                                             # noqa: E402
from locascope.training.WinEmbed.train import HeadRun, HeadsState, ensure_model                   # noqa: E402

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


DIM = 16
TILES = 20


def grid_source(src: MemorySource, ref: Dict[Tuple[int, str], torch.Tensor], n_regions: int = 2) -> GridSource:
    """`src`'s reference and query grids as a first phase offers them."""
    qmaps: Dict[int, object] = {
        rot: SimpleNamespace(main_feature_grid=lambda rot=rot: src.queries[(rot, 'main')],
                             overlap_feature_grid=lambda rot=rot: src.queries[(rot, 'offset')])
        for rot in (0, 90, 180, 270)}
    return GridSource(LevelFeatures(level=1, ds=2.0, regions=[], grids=[], features=None,
                                    tensors=[(ref[(r, 'main')], ref[(r, 'offset')]) for r in range(n_regions)]),
                      QueryFeatures(containers={}, features=qmaps), src.pooling)


def planted(dim: int = 16) -> Tuple[MemorySource, Dict[Tuple[int, str], torch.Tensor], GridSource]:
    """One region; the query (rotation 0) is a block of the main grid, so that window is a perfect match."""
    src, ref = make_source(dim=dim, n_regions=1)
    ref[(0, 'main')] = unit(40, 40, dim, seed=50)
    ref[(0, 'offset')] = unit(39, 39, dim, seed=52)
    src.queries[(0, 'main')] = ref[(0, 'main')][3:7, 4:9].clone()
    src.queries[(0, 'offset')] = unit(3, 4, dim, seed=51)
    src.reference = ref
    return src, ref, grid_source(src, ref, n_regions=1)


def inputs_of(src, cands: List[Candidate], pooling: str = 'cls') -> NeuralInputs:
    cs: CandidateSet = cset(cands, n_regions=1)
    batch: WindowBatch = WindowBatch.build(cs, src, pooling)
    return neural_inputs(batch, torch.tensor([c.score for c in cands]), torch.arange(1, len(cands) + 1),
                         [c.rotation for c in cands], [c.lattice for c in cands])


# ── the tensors a network is given ───────────────────────────────────────────

def t_neural_inputs_are_the_windows_tiles_in_order() -> str:
    src, ref = make_source(dim=DIM, n_regions=1)
    cands: List[Candidate] = random_candidates(ref, 24, seed=11, regions=1)
    ni: NeuralInputs = inputs_of(src, cands)
    assert ni.q.shape == (24, TILES, DIM) and ni.w.shape == ni.q.shape
    assert ni.pos.shape == (24, TILES, 2) and ni.scalars.shape == (24, TILES, N_SCALAR)
    assert ni.corr.shape == (24, TILES, TILES) and ni.glob.shape == (24, N_GLOBAL)
    for k, c in enumerate(cands):
        qg: torch.Tensor = src.queries[(c.rotation, 'main')]
        rows, cols = qg.shape[:2]
        g: torch.Tensor = ref[(c.region_index, c.lattice)]
        assert ni.shapes[k] == (rows, cols)
        for i in range(rows):
            for j in range(cols):
                t: int = i * cols + j
                assert torch.equal(ni.q[k, t], qg[i, j]) and torch.equal(ni.w[k, t], g[c.row + i, c.col + j])
                assert ni.pos[k, t].tolist() == [i, j]
        assert torch.allclose(ni.corr[k], ni.q[k] @ ni.w[k].T, atol=1e-6)
        assert torch.allclose(ni.scalars[k, :, 0], torch.diagonal(ni.corr[k]), atol=1e-6)
    assert torch.isfinite(ni.glob).all() and ni.glob[:, 3:7].sum(dim=1).eq(1).all(), 'rotation one-hot'
    return '24 windows, both shapes, tile i of query and window aligned'


def t_pair_features() -> str:
    centres: torch.Tensor = torch.tensor([[0.0, 0.0], [512.0, 0.0], [9000.0, 0.0]])
    rot: torch.Tensor = torch.tensor([0, 90, 0])
    p: torch.Tensor = pair_features(centres, rot, 512.0)
    assert p.shape == (3, 3, N_PAIR)
    assert p[0, 1, 0] == 1.0 / 8.0 and p[0, 1, 2] == 0.0 and p[0, 1, 3] == 1.0
    assert p[0, 2, 0] == 1.0 and p[0, 2, 2] == 1.0 and p[0, 2, 3] == 0.0, 'clipped, same rotation, far'
    return 'pairs'


# ── the network ──────────────────────────────────────────────────────────────

def t_a_model_in_training_passes_the_checks_a_saved_file_passes() -> str:
    # the faked checkpoint of the training's validation must carry `extra`, which WindowEmbeddings.loaded reads
    from locascope.training.WinEmbed.Embed import seeded_state                       # noqa: PLC0415
    emb = build_rerank('winembed', dict(in_dim=DIM, dim=24, shapes=((4, 5), (5, 4))))
    with tempfile.TemporaryDirectory() as d:
        p: str = save_rerank_checkpoint(os.path.join(d, 'e.pt'), model=emb, arch='winembed', pooling='cls',
                                        encoder='uni2', epoch=0, val={}, run_args={}, extra={}).as_posix()
        _, saved = build_rerank_from_checkpoint(p, 'cpu')
    state: Dict[str, Any] = seeded_state(emb, 'cls')
    faked: Dict[str, Any] = state['embeddings'].ckpt
    missing: List[str] = [k for k in ('pooling', 'extra') if k in saved and k not in faked]
    assert not missing, f'the faked checkpoint lacks {missing}'
    assert state['embeddings'].loaded('cpu', 'cls') is emb
    return 'seeded_state passes WindowEmbeddings.loaded; pooling and extra as a saved file has them'


def t_a_checkpoint_rebuilds_the_network() -> str:
    with tempfile.TemporaryDirectory() as d:
        emb = build_rerank('winembed', dict(in_dim=DIM, dim=24, shapes=((4, 5), (5, 4))))
        p2: str = save_rerank_checkpoint(os.path.join(d, 'e.pt'), model=emb, arch='winembed', pooling='cls',
                                         encoder='uni2', epoch=3, val={'R@30': 0.5}, run_args={'x': 1},
                                         extra={'note': 'a'}).as_posix()
        back_e, ckpt = build_rerank_from_checkpoint(p2, 'cpu')
        assert ckpt['arch'] == 'winembed' and ckpt['pooling'] == 'cls' and ckpt['extra'] == {'note': 'a'}
        grid: torch.Tensor = unit(9, 10, DIM, seed=1)
        assert torch.allclose(emb.eval().windows(grid, (4, 5)), back_e.windows(grid, (4, 5)), atol=1e-6)
    return 'winembed'


def t_a_window_of_the_slide_and_a_query_embed_alike() -> str:
    model = build_rerank('winembed', dict(in_dim=DIM, dim=24, shapes=((4, 5), (5, 4)))).eval()
    grid: torch.Tensor = unit(11, 13, DIM, seed=2)
    with torch.no_grad():
        for shape in ((4, 5), (5, 4)):
            w: torch.Tensor = model.windows(grid, shape)
            assert w.shape == (11 - shape[0] + 1, 13 - shape[1] + 1, 24)
            assert torch.allclose(w.norm(dim=-1), torch.ones(w.shape[:2]), atol=1e-5)
            for r, c in ((0, 0), (3, 4), (11 - shape[0], 13 - shape[1])):
                q: torch.Tensor = model.query(grid[r:r + shape[0], c:c + shape[1]])
                assert torch.allclose(w[r, c], q, atol=1e-5), (shape, r, c)
    return 'windows(grid)[r, c] == query(grid[r:r+a, c:c+b])'


# ── the window vectors nothing is trained for (WinProjector, fit_proj) ───────

PROJ_SHAPES: Tuple[Tuple[int, int], ...] = ((4, 4), (4, 5), (5, 4))


def u_of(tiles: torch.Tensor) -> torch.Tensor:
    """`[a, b, F]` tiles -> `u`: unit tiles concatenated row-major over sqrt(a * b), the definition written out."""
    a, b = int(tiles.shape[0]), int(tiles.shape[1])
    return torch.nn.functional.normalize(tiles, dim=-1).reshape(-1) / float(a * b) ** 0.5


def t_a_projected_window_and_a_query_are_one_function_per_level_and_pooled() -> str:
    f: int = 6
    levels: Tuple[int, ...] = (0, 2)
    torch.manual_seed(0)
    per_level: WinProjector = WinProjector(ProjCfg(f, 10, PROJ_SHAPES, 'pca', levels))
    pooled: WinProjector = WinProjector(ProjCfg(f, 10, PROJ_SHAPES, 'rand'))
    for shape in PROJ_SHAPES:
        width: int = shape[0] * shape[1] * f
        for level in levels:
            per_level.set_basis(shape, torch.randn(10, width), torch.randn(width), level)
        pooled.set_basis(shape, torch.randn(10, width), None)
    grid: torch.Tensor = unit(9, 10, f, seed=3)
    for model, at_levels in ((per_level, levels), (pooled, (0, 1, 7))):
        for level in at_levels:
            bound: Any = model.for_level(level)
            for shape in PROJ_SHAPES:
                w: torch.Tensor = bound.windows(grid, shape)
                assert w.shape == (9 - shape[0] + 1, 10 - shape[1] + 1, 10), (shape, w.shape)
                for r, c in ((0, 0), (3, 4), (9 - shape[0], 10 - shape[1])):
                    q: torch.Tensor = bound.query(grid[r:r + shape[0], c:c + shape[1]])
                    assert torch.allclose(w[r, c], q, atol=1e-4), (level, shape, r, c)
    assert not torch.allclose(per_level.for_level(0).windows(grid, (4, 4)), per_level.for_level(2).windows(grid, (4, 4))), \
        'two levels have two projections'
    for bad in (lambda: per_level.for_level(1).windows(grid, (4, 4)), lambda: per_level.for_level(0).windows(grid, (3, 3)),
                lambda: per_level.windows(grid, (4, 4))):
        try:
            bad()
            raise AssertionError('a projection that was not fitted was used')
        except KeyError:
            pass
    return 'windows(grid)[r, c] == query(...) for 3 shapes; a level or shape not fitted is a KeyError'


def t_the_pca_vector_is_the_centred_concatenation_of_the_unit_tiles() -> str:
    f: int = 6
    shape: Tuple[int, int] = (2, 2)
    width: int = 2 * 2 * f
    grid: torch.Tensor = unit(7, 8, f, seed=4)
    pick: List[Tuple[int, int]] = [(r, c) for r in range(0, 6) for c in range(0, 7)]
    u: torch.Tensor = torch.stack([u_of(grid[r:r + 2, c:c + 2]) for r, c in pick]).double()
    assert abs(float(u[0].norm()) - 1.0) < 1e-5, 'u is a unit vector when the tiles are'
    acc: CovAccumulator = CovAccumulator(width, 'cpu', compute=torch.float64)
    acc.add(u)
    mean: torch.Tensor
    cov: torch.Tensor
    mean, cov = covariance(acc.total, acc.gram, float(acc.n))
    rows: torch.Tensor
    evals: torch.Tensor
    rows, evals = principal_rows(cov, width)
    model: WinProjector = WinProjector(ProjCfg(f, width, (shape,), 'pca'))
    model.set_basis(shape, rows.float(), mean.float())
    for (r, c), (r2, c2) in (((0, 0), (3, 4)), ((1, 2), (5, 6)), ((2, 2), (2, 2))):
        v_q: torch.Tensor = model.query(grid[r:r + 2, c:c + 2])
        v_r: torch.Tensor = model.query(grid[r2:r2 + 2, c2:c2 + 2])
        want: float = float((u_of(grid[r:r + 2, c:c + 2]).double() - mean) @ (u_of(grid[r2:r2 + 2, c2:c2 + 2]).double() - mean))
        assert abs(float(v_q @ v_r) - want) < 1e-4, (float(v_q @ v_r), want)
    assert bool((evals[:-1] >= evals[1:]).all()), 'eigenvalues largest first'
    peaks: torch.Tensor = rows[torch.arange(width), rows.abs().argmax(dim=1)]
    assert bool((peaks > 0).all()), 'the largest element of each row is positive'
    return 'v_q . v_r == (u_q - mu) . (u_r - mu) with every direction kept'


def t_the_random_projection_is_seeded_not_centred_and_keeps_the_inner_product() -> str:
    f: int = 6
    shape: Tuple[int, int] = (2, 2)
    width: int = 2 * 2 * f
    again: bool = torch.equal(random_rows(64, width, 7, shape), random_rows(64, width, 7, shape))
    assert again, 'the same seed, shape and dim give the same matrix'
    assert not torch.equal(random_rows(64, width, 7, shape), random_rows(64, width, 8, shape))
    assert not torch.equal(random_rows(64, width, 7, shape), random_rows(64, width, 7, (2, 3))[:, :width])
    model: WinProjector = WinProjector(ProjCfg(f, 4096, (shape,), 'rand'))
    model.set_basis(shape, random_rows(4096, width, 7, shape), None)
    assert float(model.bias_2x2.abs().max()) == 0.0, 'no centring'
    grid: torch.Tensor = unit(7, 8, f, seed=5)
    for (r, c), (r2, c2) in (((0, 0), (3, 4)), ((1, 2), (5, 6)), ((2, 2), (2, 2))):
        v_q: torch.Tensor = model.query(grid[r:r + 2, c:c + 2])
        v_r: torch.Tensor = model.query(grid[r2:r2 + 2, c2:c2 + 2])
        want: float = float(u_of(grid[r:r + 2, c:c + 2]) @ u_of(grid[r2:r2 + 2, c2:c2 + 2]))
        assert abs(float(v_q @ v_r) - want) < 0.1, (float(v_q @ v_r), want)
    return 'seeded; bias 0; |v_q . v_r - u_q . u_r| < 0.1 at 4096 dims'


def t_the_covariance_accumulated_in_batches_is_the_population_covariance() -> str:
    x: np.ndarray = np.random.default_rng(1).normal(size=(500, 7)) * np.arange(1, 8)
    acc: CovAccumulator = CovAccumulator(7, 'cpu', compute=torch.float64, batch=64)
    for i in range(0, 500, 130):
        acc.add(torch.from_numpy(x[i:i + 130]))
    assert acc.n == 500
    mean: torch.Tensor
    cov: torch.Tensor
    mean, cov = covariance(acc.total, acc.gram, float(acc.n))
    assert float(np.abs(cov.numpy() - np.cov(x.T, bias=True)).max()) < 1e-8
    assert float(np.abs(mean.numpy() - x.mean(axis=0)).max()) < 1e-8
    other: CovAccumulator = CovAccumulator(7, 'cpu', compute=torch.float64)
    other.add(torch.from_numpy(x[:200]))
    rest: CovAccumulator = CovAccumulator(7, 'cpu', compute=torch.float64)
    rest.add(torch.from_numpy(x[200:]))
    other.absorb(rest)
    assert other.n == 500 and float((other.gram - acc.gram).abs().max()) < 1e-8, 'absorb is a sum'
    return 'batches == np.cov (population), absorb adds'


def t_a_smaller_pca_is_the_first_rows_of_a_larger_one() -> str:
    f: int = 6
    shape: Tuple[int, int] = (2, 2)
    width: int = 2 * 2 * f
    x: torch.Tensor = torch.randn(300, width, generator=torch.Generator().manual_seed(2)).double()
    acc: CovAccumulator = CovAccumulator(width, 'cpu', compute=torch.float64)
    acc.add(x)
    mean: torch.Tensor
    cov: torch.Tensor
    mean, cov = covariance(acc.total, acc.gram, float(acc.n))
    rows: torch.Tensor = principal_rows(cov, 16)[0]
    small: WinProjector = WinProjector(ProjCfg(f, 8, (shape,), 'pca'))
    large: WinProjector = WinProjector(ProjCfg(f, 16, (shape,), 'pca'))
    small.set_basis(shape, rows[:8].float(), mean.float())
    large.set_basis(shape, rows.float(), mean.float())
    assert torch.equal(small.kernel_2x2, large.kernel_2x2[:8]) and torch.allclose(small.bias_2x2, large.bias_2x2[:8], atol=1e-6)
    again: torch.Tensor = principal_rows(cov, 8)[0]
    assert torch.equal(again, rows[:8]), 'the fit of 8 directions is the first 8 of the fit of 16'
    assert float((rows @ rows.T - torch.eye(16, dtype=torch.float64)).abs().max()) < 1e-9, 'orthonormal rows'
    return 'prefix'


def t_a_projection_checkpoint_rebuilds_and_the_retriever_refuses_another_embedder_or_level() -> str:
    src, ref, source = planted(dim=DIM)
    shapes: Tuple[Tuple[int, int], ...] = ((4, 5), (5, 4))
    model: WinProjector = WinProjector(ProjCfg(DIM, 12, shapes, 'pca', (1,)))
    for shape in shapes:
        model.set_basis(shape, torch.randn(12, shape[0] * shape[1] * DIM), torch.randn(shape[0] * shape[1] * DIM), 1)
    with tempfile.TemporaryDirectory() as d:
        path: str = save_rerank_checkpoint(os.path.join(d, 'p.pt'), model=model, arch='winproj', pooling='cls', encoder='uni2',
                                           epoch=0, val={}, run_args={}, extra={'embedder': 'pca512'}).as_posix()
        back, ckpt = build_rerank_from_checkpoint(path, 'cpu')
        assert ckpt['arch'] == 'winproj' and ckpt['extra']['embedder'] == 'pca512'
        assert isinstance(back, WinProjector) and back.cfg == model.cfg, back.cfg
        grid: torch.Tensor = unit(9, 10, DIM, seed=1)
        assert torch.equal(model.for_level(1).windows(grid, (4, 5)), back.for_level(1).windows(grid, (4, 5)))
        loaded: torch.nn.Module = WindowEmbeddings(path, 7, 'pca512').loaded('cpu', 'cls')
        assert isinstance(loaded, WinProjector)
        for wrong in ('', 'pca1024', 'pca512all'):
            try:
                WindowEmbeddings(path, 7, wrong).loaded('cpu', 'cls')
                raise AssertionError(f'a file of pca512 was taken for {wrong!r}')
            except ValueError as e:
                assert 'holds the embedder' in str(e), e
        maps = WindowEmbeddings(path, 7, 'pca512').window_maps(source, 1, 1)
        assert maps, 'the level that was fitted is searched'
        try:
            WindowEmbeddings(path, 7, 'pca512').window_maps(source, 1, 2)
            raise AssertionError('a level that was not fitted was searched')
        except KeyError:
            pass
        trained: WindowEmbeddings = WindowEmbeddings(save_rerank_checkpoint(
            os.path.join(d, 'e.pt'), model=build_rerank('winembed', dict(in_dim=DIM, dim=24, shapes=shapes)), arch='winembed',
            pooling='cls', encoder='uni2', epoch=1, val={}, run_args={}, extra={'shapes': [list(s) for s in shapes]}).as_posix(), 7)
        assert trained.loaded('cpu', 'cls') is not None, 'a trained winembed file has no embedder and the default asks for none'
    return 'winproj round trip; embedder mismatch and an unfitted level are refused; a trained file still loads'


# ── the retriever that loads the network ─────────────────────────────────────

def t_the_embedding_scores_are_dot_products_and_banding_is_exact() -> str:
    src, ref, source = planted(dim=DIM)
    model = build_rerank('winembed', dict(in_dim=DIM, dim=24, shapes=((4, 5), (5, 4)))).eval()
    with tempfile.TemporaryDirectory() as d:
        path: str = save_rerank_checkpoint(os.path.join(d, 'e.pt'), model=model, arch='winembed', pooling='cls',
                                           encoder='uni2', epoch=1, val={}, run_args={}, extra={}).as_posix()
        banded: WindowEmbeddings = WindowEmbeddings(path, 7)
        maps = banded.window_maps(source, 1, 1)
    cs: CandidateSet = top_candidates(maps, cset([], n_regions=1), 6, 1.0, Candidate)
    assert len(cs) >= 1
    grid: torch.Tensor = ref[(0, 'main')]
    with torch.no_grad():
        full: torch.Tensor = model.windows(grid, (4, 5))
        assert torch.allclose(banded.embed(model, grid, (4, 5)).float(), full, atol=2e-3), 'bands == one pass'
        best: Candidate = cs.candidates[0]
        e_q: torch.Tensor = model.query(src.queries[(best.rotation, 'main')])
        e_w: torch.Tensor = model.windows(ref[(0, best.lattice)],
                                          tuple(src.queries[(best.rotation, 'main')].shape[:2]))[best.row, best.col]
    assert abs(best.score - float(e_w @ e_q)) < 5e-3, (best.score, float(e_w @ e_q))
    try:
        WindowEmbeddings(path, 7).window_maps(GridSource(source.level, source.query, 'cls_avg'), 1, 1)
        raise AssertionError('features of another pooling were embedded')
    except (ValueError, KeyError, FileNotFoundError):
        pass
    return 'score = embedding dot product (fp16 rounding); another pooling refused'


# ── the training's pieces ────────────────────────────────────────────────────

def t_labels_are_the_benchs_answers_near_windows_with_soft_targets_and_the_rest() -> str:
    tile_px: float = 512.0
    cfg: LabelConfig = LabelConfig(near_tiles=2.0, near_alpha=0.3, near_sigma=1.0, loc_min_iou=0.1, fov_margin=1.2)
    truth: np.ndarray = np.array([4000.0, 4000.0, 4000.0 + 5 * tile_px, 4000.0 + 4 * tile_px])
    fov: np.ndarray = np.array([3000.0, 3000.0, 8000.0, 8000.0])
    centre: Tuple[float, float] = (float(truth[0] + truth[2]) / 2, float(truth[1] + truth[3]) / 2)
    main_key, offset_key = (0, 'main', 3, 4, 0), (0, 'offset', 3, 4, 0)
    # the answers: the window on the truth, and one the offset lattice puts half a tile off it
    where: Boxes = Boxes(truth=truth, fov=fov, rotation=0, centre=centre,
                         answers=((main_key, (4000, 4000)), (offset_key, (4256, 4256))))

    def at(dx: float, dy: float, w: float = 5 * tile_px, h: float = 4 * tile_px) -> List[float]:
        return [truth[0] + dx, truth[1] + dy, truth[0] + dx + w, truth[1] + dy + h]

    boxes: np.ndarray = np.array([at(0, 0), at(256, 256), at(tile_px, 0), at(2 * tile_px, 0), at(3 * tile_px, 0),
                                  at(50000, 0), at(0, 0), at(0, 0, 4 * tile_px, 5 * tile_px), at(40, 0)])
    rot: np.ndarray = np.array([0, 0, 0, 0, 0, 0, 90, 90, 0])
    keys = [main_key, offset_key, (0, 'main', 3, 5, 0), (0, 'main', 3, 6, 0), (0, 'main', 3, 7, 0),
            (0, 'main', 99, 99, 0), (0, 'main', 3, 4, 90), (0, 'main', 3, 4, 90), (1, 'main', 0, 0, 0)]
    lab: Labels = label_windows(boxes, rot, keys, where, tile_px, cfg)
    assert lab.pos.tolist() == [True, True, False, False, False, False, False, False, False], lab.pos
    assert lab.near.tolist() == [False, False, True, True, False, False, False, False, True], lab.near
    assert lab.neg.tolist() == [False, False, False, False, True, True, True, True, False], lab.neg
    d: np.ndarray = np.array([1.0, 2.0, 40 / 512])           # tiles from the truth: 1 and 2 across, and a 40 px slip
    want: np.ndarray = cfg.near_alpha * np.exp(-np.square(d) / 2.0)
    assert np.allclose(lab.soft[[2, 3, 8]], want), lab.soft
    assert lab.soft[0] == 0.0 and lab.soft[4] == 0.0, 'only near windows have a target'
    assert lab.soft[2] > lab.soft[3], 'the nearer the window the more of the softmax it keeps'
    assert lab.covers.tolist() == [True, True, True, True, False, False, True, True, True], 'near at any rotation'
    assert lab.hit.tolist() == lab.pos.tolist()
    assert lab.rot_ok.tolist() == [True] * 6 + [False, False, True]
    # a window the suppression dropped for a neighbour of the answer's rotation: that one stands for it
    stood: Labels = label_windows(boxes[[8]], rot[[8]], [keys[8]], where, tile_px, cfg, tol_px=2 * tile_px)
    assert stood.pos.tolist() == [True] and not stood.near.any(), 'it starts nearer than the radius, same rotation'
    wrong: Labels = label_windows(boxes[[6]], rot[[6]], [keys[6]], where, tile_px, cfg, tol_px=2 * tile_px)
    assert wrong.pos.tolist() == [False], 'another rotation does not stand for it'
    return 'answers / near with soft targets / the rest; a suppressed answer is stood for at its rotation only'


def t_choose_subset_keeps_every_positive_the_nearest_near_windows_and_the_hardest_negatives() -> str:
    rng: np.random.Generator = np.random.default_rng(0)
    k: int = 400
    pos: np.ndarray = np.zeros(k, bool)
    pos[[7, 90]] = True
    near: np.ndarray = np.zeros(k, bool)
    near[[3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]] = True      # 20 of them
    neg: np.ndarray = ~(pos | near)
    soft: np.ndarray = np.where(near, 0.3 - 0.01 * np.arange(k), 0.0)                      # the earlier, the nearer
    lab: Labels = Labels(iou=np.zeros(k), pos=pos, near=near, neg=neg, rot_ok=np.ones(k, bool), loc=np.zeros((k, 2)),
                         loc_mask=neg, hit=pos, soft=soft, covers=pos | near, overlap=np.zeros(k), ignore=np.zeros(k, dtype=bool))
    sel: np.ndarray = choose_subset(lab, 64, 1.0, rng, n_loc=2)
    assert sel.tolist() == sorted(set(sel.tolist())) and len(sel) <= 64
    assert {7, 90} <= set(sel.tolist()), 'every positive'
    kept_near: List[int] = [i for i in sel.tolist() if near[i]]
    assert len(kept_near) == 16 and kept_near == [3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], \
        'a quarter of n_cand near windows, the nearest ones'
    hard: List[int] = [i for i in sel.tolist() if neg[i]]
    assert hard[:10] == [i for i in range(k) if neg[i]][:10], 'with hard_share 1 the negatives are the earliest ones'
    return f'{len(sel)} of {k}'


def t_losses_mean_what_they_say() -> str:
    logit: torch.Tensor = torch.tensor([2.0, 0.0, 1.0, -1.0, 5.0])
    pos: torch.Tensor = torch.tensor([True, False, False, False, False])
    neg: torch.Tensor = torch.tensor([False, True, True, True, False])      # index 4: ignored, however high
    want: float = -(2.0 - float(torch.logsumexp(torch.tensor([2.0, 0.0, 1.0, -1.0]), 0)))
    assert abs(float(listwise_loss(logit, pos, neg)) - want) < 1e-6
    assert float(listwise_loss(logit, torch.zeros(5, dtype=torch.bool), neg)) == 0.0, 'no positive: no loss'
    # the best negative is 1.0: 1 + 1 - 2 = 0 at margin 1, and 1 at margin 2
    assert abs(float(topk_hinge_loss(logit, pos, neg, k=1, margin=1.0))) < 1e-9
    assert abs(float(topk_hinge_loss(logit, pos, neg, k=1, margin=2.0)) - 1.0) < 1e-9
    # the third best (here the lowest) is -1.0: it takes a margin of 3 to reach the positive
    assert abs(float(topk_hinge_loss(logit, pos, neg, k=3, margin=4.0)) - 1.0) < 1e-9
    assert float(bce_loss(logit, pos, neg, pos_weight=2.0)) > 0
    assert float(rot_loss(torch.tensor([3.0, -3.0]), torch.tensor([True, True]), torch.tensor([True, False]))) < 0.1
    assert float(loc_loss(torch.zeros(2, 2), torch.ones(2, 2), torch.tensor([False, False]))) == 0.0
    flat_pos, flat_keep = pos, pos | neg
    assert abs(float(pool_softmax_loss(logit, flat_pos, flat_keep, 1.0)) - want) < 1e-6
    out = {'logit': logit.clone().requires_grad_(), 'rot': torch.zeros(5, requires_grad=True),
           'loc': torch.zeros(5, 2, requires_grad=True)}
    terms = rerank_loss(out, pos, neg, pos | neg, torch.ones(5, dtype=torch.bool), torch.zeros(5, 2),
                        torch.ones(5, dtype=torch.bool), dict(topk=0.5, bce=0.1, rot=0.5, loc=0.5), 1.0, 2, 1.0, 5.0)
    terms['total'].backward()
    assert out['logit'].grad is not None and out['logit'].grad[4] == 0.0, 'an ignored window gets no gradient'
    return 'listwise, hinge, bce, rot, loc, pool; ignored window: no gradient'


def t_near_windows_are_beaten_by_the_truth_in_the_ratio_of_their_soft_targets() -> str:
    logit: torch.Tensor = torch.tensor([2.0, 0.0, 1.0, 1.5, -1.0])
    pos: torch.Tensor = torch.tensor([True, False, False, False, False])
    neg: torch.Tensor = torch.tensor([False, True, False, False, True])
    near: torch.Tensor = torch.tensor([False, False, True, True, False])
    target: torch.Tensor = torch.tensor([0.0, 0.0, 0.3, 0.1, 0.0])
    log_all: float = float(torch.logsumexp(logit, 0))
    want: float = (-(2.0 - log_all) - 0.3 * (1.0 - log_all) - 0.1 * (1.5 - log_all)) / 1.4
    assert abs(float(listwise_loss(logit, pos, neg, 1.0, near, target)) - want) < 1e-6
    assert abs(float(listwise_loss(logit, pos, neg | near)) - float(listwise_loss(logit, pos, neg | near, 1.0, near.new_zeros(5), target))) < 1e-9, \
        'no near window: the plain loss'
    assert abs(float(pool_softmax_loss(logit, pos, pos | neg | near, 1.0, near, target)) - want) < 1e-6
    free: torch.Tensor = logit.clone().requires_grad_()
    opt = torch.optim.Adam([free], lr=0.1)
    for _ in range(400):
        opt.zero_grad()
        listwise_loss(free, pos, neg, 1.0, near, target).backward()
        opt.step()
    z: torch.Tensor = free.detach()
    assert abs(float(z[0] - z[2]) - float(np.log(1.0 / 0.3))) < 0.1, 'the truth leads the nearer window by ln(1/0.3)'
    assert abs(float(z[2] - z[3]) - float(np.log(0.3 / 0.1))) < 0.1, 'the nearer window leads the farther by ln(3)'
    assert float(z[3]) > float(z[1]) and float(z[3]) > float(z[4]), 'a near window stays above the negatives'
    return 'the loss is the soft-target form; its optimum puts the truth ln(1/0.3) above the nearest near window'


def sync_worker(rank: int, world: int, port: int, out_dir: str) -> None:
    """One of two processes (gloo, CPU) training a linear map together: three steps, the second with data on
    rank 0 only. Saves its parameters."""
    import torch.distributed as dist                                              # noqa: PLC0415
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(100 + rank)                       # each process starts from other weights
    model: torch.nn.Module = torch.nn.Linear(3, 1)
    broadcast_parameters(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x: torch.Tensor = torch.ones(1, 3) * (rank + 1)
    start: torch.Tensor = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    for step in range(3):
        if step == 1 and rank == 1:
            idle_step(model, opt, 1e9, lambda m: sync_gradients(m, False))
            continue
        opt.zero_grad()
        model(x).sum().backward()
        sync_gradients(model, True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        opt.step()
    torch.save(dict(start=start, end=torch.cat([p.detach().reshape(-1) for p in model.parameters()])),
               os.path.join(out_dir, f'rank{rank}.pt'))
    dist.destroy_process_group()


def t_processes_that_train_together_stay_one_model_and_an_idle_one_adds_nothing() -> str:
    import socket                                                                 # noqa: PLC0415
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port: int = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as out_dir:
        torch.multiprocessing.spawn(sync_worker, args=(2, port, out_dir), nprocs=2)
        got: List[Dict[str, torch.Tensor]] = [torch.load(os.path.join(out_dir, f'rank{r}.pt')) for r in (0, 1)]
    assert torch.equal(got[0]['start'], got[1]['start']), 'they start from rank 0\'s weights'
    assert torch.equal(got[0]['end'], got[1]['end']), 'they end as one model'
    # the gradient of sum(w.x + b) is x (weights) and 1 (bias): step 0 averages x = 1 and 2 -> 1.5; step 1 has only
    # rank 0's data -> 1.0, not 0.5; step 2 averages again -> 1.5
    start: torch.Tensor = got[0]['start']
    want: torch.Tensor = start - 0.1 * torch.tensor([1.5 + 1.0 + 1.5] * 3 + [3.0])
    assert torch.allclose(got[0]['end'], want, atol=1e-6), (got[0]['end'], want)
    return 'two processes: same weights at the start and the end; a step with data on one is that one\'s gradient'


class _FeatureMap:
    def __init__(self, features: torch.Tensor) -> None:
        self.features: torch.Tensor = features


class _LevelMap:
    """What `MemoryFeatureStore` reads of a `WsiFeaturesMap`: regions, ds, level, tile cut and the maps."""

    def __init__(self, regions: List[Any], level: int, features: List[torch.Tensor]) -> None:
        self.regions, self.ds, self.level, self.tile_size, self.overlap = regions, 4.0 ** level, level, 256, True
        self.maps: List[_FeatureMap] = [_FeatureMap(f) for f in features]

    def to(self, device: str, dtype: Optional[torch.dtype] = None) -> '_LevelMap':
        return _LevelMap(self.regions, self.level, [m.features.to(device, dtype=dtype) for m in self.maps])

    def n_patches(self) -> int:
        return sum(int(m.features.shape[0]) for m in self.maps)


def t_a_slides_levels_are_kept_on_the_host_and_found_again_only_when_they_are_the_same() -> str:
    from types import SimpleNamespace                                             # noqa: PLC0415
    from locascope.training.WinEmbed.Visits import MemoryFeatureStore                     # noqa: PLC0415
    store: MemoryFeatureStore = MemoryFeatureStore()
    regions = [SimpleNamespace(x=0, y=0, w=100, h=50, index=0), SimpleNamespace(x=200, y=0, w=80, h=80, index=1)]
    geo = dict(ds=4.0, level=1, tile_size=256, overlap=True)
    assert store.load(regions, **geo) is None and store.misses == 1, 'nothing kept yet'
    level = _LevelMap(regions, 1, [torch.ones(6, 8, dtype=torch.float16), torch.ones(3, 8, dtype=torch.float16)])
    store.save(level)
    got = store.load(regions, **geo)
    assert got is not None and store.hits == 1 and torch.equal(got.maps[0].features, level.maps[0].features)
    assert store.nbytes() == (6 + 3) * 8 * 2, 'fp16: two bytes a number'
    assert store.load(regions, **{**geo, 'level': 2, 'ds': 16.0}) is None, 'another level'
    assert store.load(regions, **{**geo, 'tile_size': 224}) is None, 'another tile cut'
    assert store.load(regions[:1], **geo) is None, 'other regions: another mask'
    return 'a level is kept and found again; another level, tile cut or regions is a miss'


def t_a_level_kept_in_fp16_is_scored_in_fp32_within_a_thousandth_and_a_non_finite_one_is_refused() -> str:
    from types import SimpleNamespace                                             # noqa: PLC0415
    from locascope.training.WinEmbed.Visits import MemoryFeatureStore                     # noqa: PLC0415
    torch.manual_seed(0)
    store: MemoryFeatureStore = MemoryFeatureStore(who='slide')
    regions = [SimpleNamespace(x=0, y=0, w=100, h=50, index=0), SimpleNamespace(x=200, y=0, w=80, h=80, index=1)]
    geo = dict(ds=4.0, level=1, tile_size=256, overlap=True)
    originals: List[torch.Tensor] = [0.5 + 1.5 * torch.rand(6, 16), 0.5 + 1.5 * torch.rand(3, 16)]   # fp32, away from zero
    store.save(_LevelMap(regions, 1, originals))
    assert store.nbytes() == (6 + 3) * 16 * 2, 'held in fp16 on the host'
    got = store.load(regions, **geo)
    assert got is not None and all(m.features.dtype == torch.float16 for m in got.maps), 'read back in fp16'
    scored = got.to('cpu', torch.float32)                       # what `Context.encode_level` does on the device
    for m, want in zip(scored.maps, originals):
        assert m.features.dtype == torch.float32, 'scored in fp32'
        rel: float = float(((m.features - want).abs() / want.abs()).max())
        assert rel < 1e-3, f'fp16 round trip: largest relative error {rel:.2e}'
    for bad in (float('nan'), float('inf'), 1e5):
        poisoned: torch.Tensor = originals[0].clone()
        poisoned[0, 0] = bad
        try:
            store.save(_LevelMap(regions, 1, [poisoned, originals[1]]))
            raise AssertionError(f'{bad} was kept')
        except FloatingPointError:
            pass
    return 'fp16 on the host, fp32 when scored, relative error < 1e-3; nan, inf and a value past fp16 are refused'


def t_prefetch_makes_the_items_ahead_in_order_raises_their_error_and_stops_when_asked() -> str:
    import time                                                                   # noqa: PLC0415
    made: List[int] = []

    def numbers(n: int):
        for i in range(n):
            made.append(i)
            yield i

    assert list(prefetch(numbers(5), 2, 'cpu')) == [0, 1, 2, 3, 4], 'in order, all of them'
    assert list(prefetch(numbers(3), 0, 'cpu')) == [0, 1, 2], 'depth 0: no thread, the same items'
    if torch.cuda.is_available():                         # a card named without an index, as a single process has it
        for named in ('cuda', 'cuda:0', torch.device('cuda')):
            assert list(prefetch(numbers(3), 2, named)) == [0, 1, 2], named
    made.clear()
    stream = prefetch(numbers(50), 2, 'cpu')
    assert next(stream) == 0
    time.sleep(0.5)
    assert 3 <= len(made) <= 5, f'the thread stays about `depth` ahead, not at the end: {len(made)} made'
    stream.close()
    time.sleep(2.0)
    stopped: int = len(made)
    time.sleep(1.0)
    assert len(made) == stopped < 50, 'closing the stream stops the thread'

    def breaks():
        yield 1
        raise ValueError('the thread failed')

    try:
        list(prefetch(breaks(), 2, 'cpu'))
        raise AssertionError('the error was lost')
    except ValueError as exc:
        assert 'the thread failed' in str(exc)
    return 'in order; about depth ahead; an error in the thread raises here; close stops it'


def t_the_trainer_reports_host_memory_and_a_process_that_fails_leaves_at_once() -> str:
    import subprocess                                                              # noqa: PLC0415
    from locascope.training.WinEmbed import train as rh_train                          # noqa: PLC0415
    text: str = rh_train.host_memory()
    assert 'host RSS' in text and '/dev/shm' in text, text
    # started by torchrun (it sets WORLD_SIZE, one process included) an error ends the process now, with the traceback and exit 1;
    # a plain python run (no WORLD_SIZE) raises it as it always did
    code: str = ('import sys, os\n'
                 f'sys.path[:0] = {[p for p in sys.path if p]!r}\n'
                 'from locascope.training.WinEmbed import train as t\n'
                 'def boom():\n    raise ValueError("planted")\n'
                 't.main = boom\n'
                 'try:\n    t.run()\nexcept ValueError:\n    print("RAISED")\n    sys.exit(0)\n')
    plain: Dict[str, str] = {k: v for k, v in os.environ.items() if k != 'WORLD_SIZE'}
    world: Optional[str]
    want_code: int
    want_text: str
    for world, want_code, want_text in (('2', 1, 'planted'), ('1', 1, 'planted'), (None, 0, 'RAISED')):
        env: Dict[str, str] = plain if world is None else {**plain, 'WORLD_SIZE': world}
        done: subprocess.CompletedProcess = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
        assert done.returncode == want_code and want_text in done.stdout + done.stderr, (world, done.returncode, done.stderr[-300:])
    return 'host RSS and /dev/shm in the log line; WORLD_SIZE 2 or 1: traceback and exit 1; no WORLD_SIZE: raised'


def t_metrics() -> str:
    assert first_hit_rank(np.array([0.1, 0.9, 0.5]), np.array([False, False, True])) == 2.0
    assert first_hit_rank(np.array([0.5, 0.5]), np.array([False, True])) == 1.0, 'a tie goes to the hit'
    assert first_hit_rank(np.array([0.5]), np.array([False])) == float('inf')
    r = recall_at([1.0, 3.0, 40.0, float('inf')], ks=(1, 5, 100))
    assert r['R@1'] == 0.25 and r['R@5'] == 0.5 and r['R@100'] == 0.75 and r['ceiling'] == 0.75 and r['n'] == 4
    return 'rank, ties, ceiling'


def t_the_embedding_loss_learns_the_planted_block() -> str:
    torch.manual_seed(1)
    f_dim, tile_l0 = DIM, 512.0
    main, off = unit(30, 30, f_dim, seed=70), unit(29, 29, f_dim, seed=71)
    block: torch.Tensor = main[3:7, 4:9].clone()                     # 4 x 5 tiles at (row 3, col 4)
    queries: Dict[int, torch.Tensor] = {0: block, 90: unit(5, 4, f_dim, seed=72), 180: unit(4, 5, f_dim, seed=73),
                                        270: unit(5, 4, f_dim, seed=74)}
    xs_m, ys_m = torch.arange(30, dtype=torch.float64) * tile_l0, torch.arange(30, dtype=torch.float64) * tile_l0
    xs_o, ys_o = xs_m[:29] + tile_l0 / 2, ys_m[:29] + tile_l0 / 2
    visit: EmbedVisit = EmbedVisit(grids={(0, 'main'): main, (0, 'offset'): off},
                                   origin={(0, 'main'): (xs_m, ys_m), (0, 'offset'): (xs_o, ys_o)},
                                   tile_l0=tile_l0, fovs=[])
    truth: np.ndarray = np.array([4 * tile_l0, 3 * tile_l0, 9 * tile_l0, 7 * tile_l0])
    cx, cy = (truth[0] + truth[2]) / 2, (truth[1] + truth[3]) / 2
    fov_box: np.ndarray = np.array([cx - 3000, cy - 3000, cx + 3000, cy + 3000])
    where: Boxes = Boxes(truth=truth, fov=fov_box, rotation=0, centre=(float(cx), float(cy)),
                         answers=(((0, 'main', 3, 4, 0), (int(truth[0]), int(truth[1]))),))
    fov: EmbedFov = EmbedFov(queries=queries, where=where, slide='s', level=0, index=0)
    cfg: LabelConfig = LabelConfig()
    model = build_rerank('winembed', dict(in_dim=f_dim, dim=24, shapes=((4, 5), (5, 4))))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    visit.fovs = [fov]
    prep: VisitPrep = prepare_visit(visit, cfg)
    first: float = float(embed_loss(model, prep, [0], 0.1)[0])
    for _ in range(80):
        opt.zero_grad()
        loss: torch.Tensor = embed_loss(model, prep, [0], 0.1)[0]
        loss.backward()
        opt.step()
    assert float(loss) < 0.5 * first, (first, float(loss))
    with torch.no_grad():
        w = model.eval().windows(main, (4, 5))
        top = (w @ model.query(block)).reshape(-1).argmax().item()
    row, col = divmod(top, int(w.shape[1]))
    assert (row, col) == (3, 4), (row, col)                         # the answer itself, not a window near it
    return f'loss {first:.2f} -> {float(loss):.3f}; the best window of the pool is the planted block'


def t_a_step_of_several_fovs_is_the_list_loss_of_each() -> str:
    torch.manual_seed(3)
    f_dim, tile_l0, temperature = DIM, 400.0, 0.1
    shapes_of_grids: Dict[Tuple[int, str], Tuple[int, int]] = {(0, 'main'): (12, 13), (0, 'offset'): (11, 12), (1, 'main'): (4, 9)}
    grids: Dict[Tuple[int, str], torch.Tensor] = {k: unit(r, c, f_dim, seed=90 + i) for i, (k, (r, c)) in enumerate(shapes_of_grids.items())}
    origin: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for k, (r, c) in shapes_of_grids.items():
        shift: float = tile_l0 / 2 if k[1] == 'offset' else 0.0
        origin[k] = (torch.arange(c, dtype=torch.float64) * tile_l0 + shift, torch.arange(r, dtype=torch.float64) * tile_l0 + shift)
    visit: EmbedVisit = EmbedVisit(grids=grids, origin=origin, tile_l0=tile_l0, fovs=[])
    cfg: LabelConfig = LabelConfig()
    fovs: List[EmbedFov] = []
    for i, (rot, row, col) in enumerate(((0, 3, 4), (90, 2, 5), (180, 40, 50))):            # the last one's answer is outside every grid: no positive
        shape_rot: Tuple[int, int] = (4, 5) if rot in (0, 180) else (5, 4)
        queries: Dict[int, torch.Tensor] = {r: unit(*((4, 5) if r in (0, 180) else (5, 4)), f_dim, seed=100 + 4 * i + j) for j, r in enumerate((0, 90, 180, 270))}
        centre: Tuple[float, float] = (float(col * tile_l0 + shape_rot[1] * tile_l0 / 2), float(row * tile_l0 + shape_rot[0] * tile_l0 / 2))
        box: np.ndarray = np.array([centre[0] - 900, centre[1] - 600, centre[0] + 900, centre[1] + 600])
        where: Boxes = Boxes(truth=box, fov=box, rotation=rot, centre=centre, answers=(((0, 'main', row, col, rot), (int(box[0]), int(box[1]))),))
        fovs.append(EmbedFov(queries=queries, where=where, slide='s', level=0, index=i))
    visit.fovs = fovs
    model = build_rerank('winembed', dict(in_dim=f_dim, dim=24, shapes=((4, 5), (5, 4))))
    # the reference: each FoV alone, from the parts that are tested on their own
    losses: List[torch.Tensor] = []
    for fov in fovs:
        logits: List[torch.Tensor] = []
        pos: List[torch.Tensor] = []
        near: List[torch.Tensor] = []
        target: List[torch.Tensor] = []
        for rot in (0, 90, 180, 270):
            q: torch.Tensor = fov.queries[rot]
            a, b = int(q.shape[0]), int(q.shape[1])
            e_q: torch.Tensor = model.query(q)
            for k, g in grids.items():
                if g.shape[0] < a or g.shape[1] < b:
                    continue
                w_emb: torch.Tensor = model.windows(g, (a, b))
                xs, ys = origin[k]
                p, n, t = window_labels(xs[:w_emb.shape[1]], ys[:w_emb.shape[0]], b * tile_l0, a * tile_l0, k, rot, fov.where, tile_l0, cfg)
                logits.append((w_emb @ e_q).reshape(-1))
                pos.append(p.reshape(-1))
                near.append(n.reshape(-1))
                target.append(t.reshape(-1).float())
        every: torch.Tensor = torch.ones(sum(len(x) for x in logits), dtype=torch.bool)
        losses.append(pool_softmax_loss(torch.cat(logits), torch.cat(pos), every, temperature, torch.cat(near), torch.cat(target)))
    want: torch.Tensor = torch.stack(losses).mean()
    prep: VisitPrep = prepare_visit(visit, cfg)
    assert prep.label_shape == [(4, 5), (5, 4), (4, 5)]
    got: torch.Tensor = embed_loss(model, prep, [0, 1, 2], temperature)[0]
    assert abs(float(got) - float(want)) < 1e-5, (float(got), float(want))
    g_got: List[torch.Tensor] = list(torch.autograd.grad(got, list(model.parameters()), allow_unused=True))
    g_want: List[torch.Tensor] = list(torch.autograd.grad(want, list(model.parameters()), allow_unused=True))
    for a_, b_ in zip(g_got, g_want):
        assert (a_ is None) == (b_ is None)
        if a_ is not None:
            assert float((a_ - b_).abs().max()) < 1e-5
    # the FoV with no positive is 0 with a zero gradient, alone
    alone: torch.Tensor = embed_loss(model, prep, [2], temperature)[0]
    assert float(alone) == 0.0 and float(losses[2]) == 0.0
    grads: List[Optional[torch.Tensor]] = list(torch.autograd.grad(alone, list(model.parameters()), allow_unused=True))
    assert all(g is None or float(g.abs().max()) == 0.0 for g in grads)
    stack: torch.Tensor = torch.stack([fovs[0].queries[0], fovs[1].queries[0]])
    for i in range(2):
        assert float((model.queries(stack)[i] - model.query(stack[i])).abs().max()) < 1e-6
    return 'a step of 3 FoVs (2 shapes, 3 grids, one with no positive) == the mean of the list losses, gradients to 1e-5; queries(stack)[i] == query(tile i)'


def t_grads_finite_reads_the_loss_and_every_gradient_at_once() -> str:
    lin: torch.nn.Linear = torch.nn.Linear(3, 2)
    loss: torch.Tensor = lin(torch.ones(1, 3)).sum()
    loss.backward()
    assert grads_finite(lin, loss)
    lin.weight.grad[0, 0] = float('nan')
    assert not grads_finite(lin, loss)
    lin.weight.grad[0, 0] = 0.0
    assert not grads_finite(lin, torch.tensor(float('inf')))
    assert abs(scaled_lr(1e-4, 'sqrt', 16, 8) - 4e-4) < 1e-12 and abs(scaled_lr(1e-4, 'sqrt', 16, 16) - 4e-4 * 2 ** 0.5) < 1e-12
    assert scaled_lr(1e-4, 'none', 16, 16) == 1e-4 and abs(scaled_lr(1e-4, 'linear', 2, 8) - 2e-4) < 1e-12
    return 'finite -> True; a NaN gradient or an inf loss -> False; the learning rate rule'


def t_a_saved_state_restores_the_heads_and_a_changed_setting_is_a_fine_tune() -> str:
    import tempfile                                                                                  # noqa: PLC0415
    args: SimpleNamespace = SimpleNamespace(world=1, embed_lr=1e-3, lr_scale='none', fovs_per_step=8, weight_decay=0.01, epochs=4, embed_dim=16)
    cpu: torch.device = torch.device('cpu')

    def build(dim: int, epochs: int = 4, lr: float = 1e-3) -> HeadRun:
        a: SimpleNamespace = SimpleNamespace(**{**vars(args), 'embed_dim': dim, 'epochs': epochs, 'embed_lr': lr})
        run: HeadRun = HeadRun(arch='winembed')
        ensure_model(run, a, 6, 20, ((4, 5), (5, 4)), cpu)           # type: ignore[arg-type]
        return run

    run: HeadRun = build(16)
    assert run.model is not None and run.opt is not None and run.sched is not None
    loss: torch.Tensor = sum((p ** 2).sum() for p in run.model.parameters())                         # type: ignore[assignment]
    loss.backward()
    run.opt.step()
    run.sched.step()
    rng: np.random.Generator = np.random.default_rng(5)
    rng.random(3)
    saved_args: Dict[str, Any] = {'epochs': 4, 'embed_lr': 1e-3, 'seed': 42, 'rank': 0, 'device': 'cpu'}
    with tempfile.TemporaryDirectory() as tmp:
        path: str = os.path.join(tmp, 'state', 'x--resume.pt')
        Resume.save(path, HeadsState(epoch_done=1, rng=[Resume.rng_state(rng, cpu)], world=1, code='winembed', args=saved_args, wandb_id=None, how='fresh',
                                     heads={'winembed': dict(spec=run.spec, model=run.model.state_dict(), optimizer=run.opt.state_dict(),
                                                             scheduler=run.sched.state_dict(), best=0.3, best_epoch=1)}))
        assert not os.path.exists(path + '.tmp')
        state: HeadsState = Resume.load(path, HeadsState)
    assert Resume.state_file('/o/weights/WinConv/n.pt') == '/o/state/WinConv/n.pt'
    # the same run: a pure resume, everything back
    again: HeadRun = build(16)
    assert again.model is not None and again.opt is not None and again.sched is not None
    report: Resume.ResumeReport = Resume.compare_run(state, 1, 'winembed', {**saved_args, 'rank': 3, 'device': 'cuda:3'},
                                                     {'winembed': state.heads['winembed']['model']}, {'winembed': again.model.state_dict()})
    assert report.kind == 'resume' and not report.warnings and report.keep_rng
    again.model.load_state_dict(state.heads['winembed']['model'])
    assert Resume.restore_optimizer(again.opt, again.sched, state.heads['winembed']['optimizer'], state.heads['winembed']['scheduler']) is None
    for p, q in zip(run.model.parameters(), again.model.parameters()):
        assert torch.equal(p, q) and torch.equal(run.opt.state[p]['exp_avg'], again.opt.state[q]['exp_avg'])
    assert again.sched.last_epoch == run.sched.last_epoch == 1 and abs(again.opt.param_groups[0]['lr'] - run.opt.param_groups[0]['lr']) < 1e-12
    rng2: np.random.Generator = np.random.default_rng(99)
    Resume.restore_rng(rng2, state.rng[0], cpu)
    assert np.array_equal(rng2.random(4), rng.random(4)) and state.heads['winembed']['best'] == 0.3 and state.how == 'fresh'
    # other settings: warnings with old -> new, the NEW learning rate and length, the saved moments and position
    other: HeadRun = build(16, epochs=8, lr=2e-3)
    assert other.model is not None and other.opt is not None and other.sched is not None
    report = Resume.compare_run(state, 2, 'winembed', {**saved_args, 'epochs': 8, 'embed_lr': 2e-3}, {'winembed': state.heads['winembed']['model']},
                                {'winembed': other.model.state_dict()})
    text: str = '\n'.join(report.lines('p', 1, 8))
    assert report.kind == 'fine-tune' and not report.keep_rng and 'FINE-TUNE' in text
    assert 'embed_lr: 0.001 -> 0.002' in text and 'epochs: 4 -> 8' in text and 'world (processes): 1 -> 2' in text, text
    assert Resume.restore_optimizer(other.opt, other.sched, state.heads['winembed']['optimizer'], state.heads['winembed']['scheduler']) is None
    assert other.sched.last_epoch == 1 and other.sched.T_max == 8 and other.opt.param_groups[0]['lr'] <= 2e-3 + 1e-12 and other.opt.param_groups[0]['weight_decay'] == 0.01
    assert abs(other.opt.param_groups[0]['lr'] - 2e-3 * (1 + math.cos(math.pi * 1 / 8)) / 2) < 1e-9, other.opt.param_groups[0]['lr']
    p0: torch.nn.Parameter = next(other.model.parameters())
    assert torch.equal(other.opt.state[p0]['exp_avg'], state.heads['winembed']['optimizer']['state'][0]['exp_avg'])
    # another architecture is the only refusal
    wide: HeadRun = build(24)
    assert wide.model is not None
    try:
        Resume.compare_run(state, 1, 'winembed', saved_args, {'winembed': state.heads['winembed']['model']}, {'winembed': wide.model.state_dict()})
        raise AssertionError('another architecture was accepted')
    except ValueError as exc:
        assert 'architecture' in str(exc) and '->' in str(exc), str(exc)
    return 'a pure resume restores parameters, moments, schedule, rng; changed settings are warnings (old -> new) with the new lr/length; another architecture is refused'


def t_the_embedding_pool_labels_are_the_list_labels_by_broadcasting() -> str:
    tile_l0: float = 300.0
    xs, ys = torch.arange(9, dtype=torch.float64) * tile_l0, torch.arange(8, dtype=torch.float64) * tile_l0
    rows_q, cols_q = 3, 4
    w, h = cols_q * tile_l0, rows_q * tile_l0
    truth: np.ndarray = np.array([2 * tile_l0 + 70, 3 * tile_l0 - 40, 2 * tile_l0 + 70 + w, 3 * tile_l0 - 40 + h])
    centre: Tuple[float, float] = (float(truth[0] + truth[2]) / 2, float(truth[1] + truth[3]) / 2)
    answers = (((0, 'main', 3, 2, 0), (int(2 * tile_l0), int(3 * tile_l0))),)
    cfg: LabelConfig = LabelConfig()
    for rotation in (0, 90):
        where: Boxes = Boxes(truth=truth, fov=truth, rotation=0, centre=centre, answers=answers)
        pos, near, target = window_labels(xs, ys, w, h, (0, 'main'), rotation, where, tile_l0, cfg)
        boxes: np.ndarray = np.array([[x, y, x + w, y + h] for y in ys.tolist() for x in xs.tolist()])
        keys = [(0, 'main', r, c, rotation) for r in range(8) for c in range(9)]
        lab: Labels = label_windows(boxes, np.full(len(boxes), rotation), keys, where, tile_l0, cfg)
        assert (pos.numpy().reshape(-1) == lab.pos).all() and (near.numpy().reshape(-1) == lab.near).all()
        assert np.allclose(target.numpy().reshape(-1), lab.soft)
        assert bool(pos.any()) == (rotation == 0) and bool(near.any()) == (rotation == 0), \
            'only the right rotation holds answers and near windows'
    return 'pos, near and the soft target by broadcasting == the list labels, at the right and at a wrong rotation'




def t_the_retrievers_name_the_extra_their_features_are_in_and_only_the_trainers_store_is_theirs_alone() -> str:
    from locascope.core.stage2_retrieval.Retriever import Retriever                         # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRot   # noqa: PLC0415
    from locascope.training.WinEmbed.Visits import MemoryFeatureStore                     # noqa: PLC0415
    assert MemoryFeatureStore.single_retriever is True
    assert Retriever.FEATURES == 'level_features' and RetrieverSlidingWinSimRot.FEATURES == 'level_features'
    return 'level_features'


def t_the_trainers_first_phase_is_the_arm_grammars_sliding_window() -> str:
    from locascope.core.backbones.TileEncoder import encoder_config                         # noqa: PLC0415
    from locascope.core.stage2_retrieval import retriever_class                             # noqa: PLC0415
    from locascope.core.stage2_retrieval.ArmSpec import phase_configs                       # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig   # noqa: PLC0415
    from locascope.training.WinEmbed.train import retriever_arm                           # noqa: PLC0415
    made: Any = phase_configs(retriever_arm('gigapath', 'cls_avg'), raw_topk=1000, min_sep_tiles=1.0)[0]
    by_hand: RetrieverSlidingWinSimRotConfig = RetrieverSlidingWinSimRotConfig(
        encoder=encoder_config('gigapath', pooling='cls_avg').with_model(dtype='fp16'),
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, score='mean')
    assert made == by_hand and made.identity_id() == by_hand.identity_id(), 'the grammar makes the config the trainer wrote by hand'
    coae: Any = phase_configs(retriever_arm('GigaCoAE+RN3', 'latent'), raw_topk=1000, min_sep_tiles=1.0)[0]
    assert type(coae).__name__ == 'RetrieverSlidingWinSimRotConfig' and coae.encoder.pooling == 'latent'
    assert retriever_class(coae).FEATURES == 'level_features', 'a CoAE encoder offers its tile features like any encoder'
    return 'gigapath cls_avg: the same config and id; GigaCoAE+RN3 latent: the same retriever, a CoAE encoder'


def t_real_photo_figures_are_observed_and_never_select() -> str:
    from locascope.training.WinEmbed import train as T                                    # noqa: PLC0415
    from locascope.training.WinEmbed.RealPhotos import OBSERVE                            # noqa: PLC0415

    def fig(r30: float) -> Dict[str, float]:
        return {'R@1': r30 / 2, 'R@30': r30, 'ceiling': 1.0, 'n': 10}

    sw: str = T.SLIDEWIN_ROW
    assert sw == 'slidewin' and 'first_phase' not in (sw, 'winembed')
    a: Dict[str, Dict[str, float]] = {sw: fig(0.5), 'winembed': fig(0.6)}
    b: Dict[str, Dict[str, float]] = {f'found/{sw}': fig(0.1), 'found/winembed': fig(0.2),
                                      f'missed/{sw}': fig(0.3), 'missed/winembed': fig(0.4)}
    b2: Dict[str, Dict[str, float]] = {name: fig(1.0 - f['R@30']) for name, f in b.items()}
    assert T.SELECTS == 'val'
    assert sw not in T.ARCHS, 'a head is chosen by its arch name in `selected(...)`: the slidewin row is never a head, so it is never read'
    assert all(k in a for k in ('winembed',)) and all(not k.startswith(('found/', 'missed/')) for k in T.selected({'val': a, 'real': b}))
    assert T.selected({'val': a, 'real': b}) is a and T.selected({'val': a, 'real': b2}) is a and T.selected({'val': a}) is a
    sets: Dict[str, Any] = {'val': T.ValSet('v', 'val', lambda: iter(()), lambda res: ''),
                            'real': T.ValSet('r', OBSERVE, lambda: iter(()), lambda res: 'found')}
    both: Dict[str, float] = T.figure_metrics(sets, {'val': a, 'real': b})
    both2: Dict[str, float] = T.figure_metrics(sets, {'val': a, 'real': b2})
    alone: Dict[str, float] = T.figure_metrics(sets, {'val': a})
    assert 'observe only' in OBSERVE
    real_keys: List[str] = [k for k in both if not k.startswith('val/')]
    assert real_keys and all(k.startswith(OBSERVE + '/') for k in real_keys), real_keys
    assert f'{OBSERVE}/missed/winembed/R@30' in both
    val_of: Callable[[Dict[str, float]], Dict[str, float]] = lambda m: {k: v for k, v in m.items() if k.startswith('val/')}                 # noqa: E731
    assert val_of(both) == val_of(both2) == alone and alone, 'the validation keys and values do not move with the real figures'
    from locascope.training.WinEmbed.real_val.make_list import real_val_of                # noqa: PLC0415
    default_encoder: str = T.parse_args([]).encoder
    assert T.parse_args([]).real_val == real_val_of(default_encoder), 'auto: the list of the encoder\'s FM'
    assert T.parse_args(['--real-val', '']).real_val == '', "'' is off"
    try:
        T.parse_args(['--real-val', 'nosuch'])
    except SystemExit:
        pass
    else:
        raise AssertionError('a list that is not there is refused')
    return 'selected() is the validation whatever the real figures; real keys under ' + OBSERVE


def t_a_real_photos_place_and_turn_come_from_its_homography() -> str:
    from locascope.training.WinEmbed.RealPhotos import RealPhoto, placed, upright         # noqa: PLC0415
    h_img, w_img = 1024, 1440
    idx: np.ndarray = np.stack(np.meshgrid(np.arange(w_img), np.arange(h_img)), axis=-1).astype(np.float64)   # idx[v, u] = (u, v)
    scale: float = 0.9
    theta: float = np.deg2rad(1.5)
    rot_m: np.ndarray = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    shift: np.ndarray = np.array([3000.0, 2000.0])
    crop: Tuple[float, float] = (1000.0, 800.0)
    for k in range(4):
        for ds in (1.0, 2.0):
            turned: np.ndarray = np.rot90(idx, k)          # turned[yr, xr] is the photo pixel now at (xr, yr)
            hr, wr = turned.shape[:2]
            probes: List[Tuple[int, int]] = [(0, 0), (wr - 1, 0), (0, hr - 1)]            # (xr, yr)
            src: np.ndarray = np.array([[*turned[yr, xr], 1.0] for xr, yr in probes])      # the photo pixels (u, v, 1)
            dst: np.ndarray = np.array([scale * (rot_m @ np.array(p, dtype=np.float64)) + shift for p in probes])   # on the crop
            m: np.ndarray = np.linalg.solve(src, dst)
            h: np.ndarray = np.vstack([m.T, [0.0, 0.0, 1.0]])
            p: RealPhoto = RealPhoto(slide='s', index=0, group='found', path='', level=0, ds=ds, h=tuple(float(v) for v in h.ravel()),
                          crop=crop, centre=(0.0, 0.0), size=(h_img, w_img))
            rot, s = upright(p)
            assert rot == 90 * k, (k, ds, rot)
            assert abs(s - scale) < 1e-6, (k, s)
            xr, yr = (wr // 256) * 256 / 2.0, (hr // 256) * 256 / 2.0
            c: np.ndarray = scale * (rot_m @ np.array([xr, yr])) + shift
            want: Tuple[float, float] = (crop[0] + float(c[0]) * ds, crop[1] + float(c[1]) * ds)
            got: Tuple[float, float] = placed(p).truth.centre(256)
            assert placed(p).truth.rot == 90 * k
            assert np.hypot(got[0] - want[0], got[1] - want[1]) <= 2 * ds, (k, ds, got, want)
    real: RealPhoto = RealPhoto(
        slide='S1104233,G7E,110207', index=3, group='found', path='', level=0, ds=1.0,
        h=(-0.011690511523794474, -0.8938407241661341, 1552.920634177613, 0.8921782047221545, -0.0123972972047118,
           561.3779910749671, -1.1778803300451807e-06, -1.4137828449040393e-06, 1.0),
        crop=(215052.0, 141936.0), centre=(216140.56811523438, 143135.2840576172), size=(1024, 1440))
    assert real.centre_error() < 0.1, real.centre_error()
    assert upright(real)[0] == 270, upright(real)
    return 'upright() and the grid centre follow np.rot90 at k = 0..3 (ds 1, 2); a real row: centre error < 0.1 px, rot 270'


_TESTS =[t for n, t in sorted(globals().items(), key=lambda kv: kv[0])
          if n.startswith('t_')]


def main() -> int:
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
