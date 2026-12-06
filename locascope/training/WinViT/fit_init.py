#!/usr/bin/env python3
'''Fit the start of WinViT: the PCAs of `P` and `G`, and write the weights nothing is trained for (the arms `+anc1024`, `+anc512`).

    torchrun --standalone --nproc_per_node=8 -m locascope.training.WinViT.fit_init \\
        --encoder Uni2CoAE+RPV2 --pooling cls --n-train-wsi 50 --shapes 4x4 4x5 5x4 --windows-per-level 1000 --seed 0

THE DATA is `fit_proj.py`'s: the slides of `--train-datasets` (`@pure-train`, the first `--n-train-wsi` of each dataset; `--stain` '' = every stain, Ki67 and
HE), each level `Visits.drawn_levels` gives, up to `--windows-per-level` windows drawn per (slide, level, shape) from the cached or newly encoded level
features (`fit_proj.encode_and_sample`: the same reads, the same cache); a window is `u`, its unit tiles concatenated over `sqrt(a * b)`. Every level and
every window shape is fitted together: the network is one.

THE FIT, two steps, each on the statistics summed over the processes:
    P   the PCA of the unit tiles of all the windows (`dim` directions, the mean `tile_mean` taken off): `WinViT.P`, `WinViT.tile_mean`
    G   the PCA of the pooled anchors' vector (`WinViT.pooled` of the projected tiles, g * g * dim wide) over all the windows: the first `out_dim` rows are `WinViT.G`,
        its bias `-G mean`; the 512-dimensional file is the same with the first 512 rows
The blocks start as the identity (LayerScale 0) and the pool's content term at 0, so what is written is the network at the start of its training. The explained
variance of both fits goes to `result/<job>/explained_init.tsv`.
'''
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Sequence, Tuple

import torch

from locascope.cli.bench.BenchCommon import require_gpu_if_allocated
from locascope.core.networks.Checkpoints import save_rerank_checkpoint
from locascope.core.networks.WinViTNet import WinViT, WinViTCfg
from locascope.core.query_sim.FovSupply import fov_from_args
from locascope.core.stage2_retrieval.ArmSpec import WINEMBED_EMBEDDERS, phase_configs
from locascope.core.weights import WINVIT
from locascope.host.cpu import CpuBudget
from locascope.paths import RESULT_DIR
from locascope.training import Resume
from locascope.training.Ranks import run_ranked
from locascope.training.WinEmbed import fit_proj, train
from locascope.training.WinEmbed.Runtime import dist_done, dist_init, gather_objects, plain_args
from locascope.training.WinEmbed.Visits import MemoryFeatureStore
from locascope.training.WinEmbed.fit_proj import (CovAccumulator, Sampled, all_max_tensor, all_sum_tensor, broadcast_from, covariance,
                                                  encode_and_sample, explained_at, fit_slides, parse_shapes, principal_rows)

#: the dimensions the explained variance of each step is reported at
TILE_DIMS: Tuple[int, ...] = (32, 64, 128, 256)
Z_DIMS: Tuple[int, ...] = (64, 128, 256, 512, 1024)
#: windows turned into anchors vectors at a time
WINDOW_BATCH: int = 4096


def parse_own(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    '''`(this tool's own flags, the rest)`; the rest is the training's (`train.parse_args`).'''
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shapes', nargs='+', default=['4x4', '4x5', '5x4'], help='the window shapes <rows>x<cols> fitted')
    ap.add_argument('--windows-per-level', type=int, default=1000, help='windows drawn per (slide, level, shape)')
    ap.add_argument('--seed', type=int, default=0, help='the draw of the windows')
    ap.add_argument('--stain', default='', help='the stain of the slides fitted on (\'\': every stain)')
    ap.add_argument('--min-windows-per-dim', type=float, default=10.0, help='fewer windows than this x the vector\'s width stop the run')
    return ap.parse_known_args(list(argv))


def counts_line(got: Sampled, world: int) -> Dict[Tuple[int, Tuple[int, int]], int]:
    '''The windows drawn per `(level, shape)` over all the processes.'''
    mine: Dict[Tuple[int, Tuple[int, int]], int] = {k: sum(int(x.shape[0]) for x in v) for k, v in got.windows.items()}
    parts: List[Dict[Tuple[int, Tuple[int, int]], int]] = gather_objects(mine, world) if world > 1 else [mine]
    total: Dict[Tuple[int, Tuple[int, int]], int] = {}
    for part in parts:
        for k, n in part.items():
            total[k] = total.get(k, 0) + n
    return total


def main() -> int:
    rank_env: int = int(os.environ.get('RANK', '0'))
    fit_proj.RANK = rank_env
    own: argparse.Namespace
    rest: List[str]
    own, rest = parse_own(sys.argv[1:])
    args: argparse.Namespace = train.parse_args(rest)
    shapes: Tuple[Tuple[int, int], ...] = parse_shapes(own.shapes)
    rank: int
    world: int
    local: int
    rank, world, local = dist_init()
    fit_proj.RANK = rank
    cuda: str = f'cuda:{local}' if world > 1 else 'cuda'
    device: torch.device = torch.device((cuda if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    require_gpu_if_allocated(device, args.device)
    args.device = str(device)
    budget: Any = CpuBudget.for_job(processes=int(os.environ.get('LOCAL_WORLD_SIZE', world))).apply()
    fov: Any = fov_from_args(args)
    fov = replace(fov, sampler=replace(fov.sampler, seed=args.fov_seed))
    retr_cfg: Any = phase_configs(train.retriever_arm(args.encoder, args.pooling), raw_topk=1000, min_sep_tiles=1.0)[0]
    slides: List[Tuple[str, str, str]] = sorted(fit_slides(args.train_datasets, args.n_train_wsi, own.stain), key=lambda s: s[1])
    if not slides:
        raise ValueError(f'no {own.stain!r} slide in {args.train_datasets}')
    mine: List[Tuple[str, str, str]] = slides[rank::world]
    out_dim: int = WinViTCfg(in_dim=1).out_dim
    for width in (out_dim, out_dim // 2):
        if f'anc{width}' not in WINEMBED_EMBEDDERS:
            raise ValueError(f'no arm `+anc{width}` (ArmSpec.WINEMBED_EMBEDDERS)')
    # before the fit: a run never writes over weights
    Resume.refuse_taken([train.weights_path(args, WINVIT, args.encoder, args.pooling, f'anc{width}', 'best') for width in (out_dim, out_dim // 2)])
    if rank == 0:
        fit_proj.say(f'fit WinViT {args.encoder} {args.pooling}: {len(slides)} slides of {" ".join(args.train_datasets)} over {world} process(es); shapes {list(shapes)}, '
                     f'{own.windows_per_level} windows per (slide, level, shape), seed {own.seed}; {budget.line()}')
    stores: Dict[str, MemoryFeatureStore] = {}
    slide_paths: Dict[str, str] = {name: path for _, name, path in slides}
    make_retriever: Any = train.retriever_maker(args, retr_cfg, device, budget.workers, slide_paths, stores)
    started: float = time.perf_counter()
    got: Sampled = encode_and_sample(mine, make_retriever, stores, fov, args.mask_cache_job, device, shapes, own.windows_per_level, own.seed, False)
    fit_proj.say(f'sampled {len(got.slides)} slides in {(time.perf_counter() - started) / 60:.1f} min')

    feat: torch.Tensor = torch.tensor([float(got.feat_dim)], dtype=torch.float64, device=device)
    all_max_tensor(feat, world)
    f_dim: int = int(feat[0])
    if f_dim < 1:
        raise ValueError('no level was read: the width of a tile feature is unknown')
    counts: Dict[Tuple[int, Tuple[int, int]], int] = counts_line(got, world)
    n_windows: int = sum(counts.values())
    if rank == 0:
        for (level, shape), n in sorted(counts.items()):
            fit_proj.say(f'  L{level} {shape[0]}x{shape[1]}: {n} windows')
        fit_proj.say(f'  all: {n_windows} windows of {len(counts)} (level, shape)')
    need: int = int(math.ceil(own.min_windows_per_dim * out_dim))
    if n_windows < need:
        raise ValueError(f'{n_windows} windows, fewer than {need} (= {own.min_windows_per_dim:g} x {out_dim}, the width of the vector)')

    # step 1: P, the PCA of the unit tiles of every window
    tile_acc: CovAccumulator = CovAccumulator(f_dim, device)
    for (level, shape), parts in got.windows.items():
        scale: float = math.sqrt(shape[0] * shape[1])
        for x in parts:
            tile_acc.add((x * scale).reshape(-1, f_dim))
    count_t: torch.Tensor = torch.tensor([float(tile_acc.n)], dtype=torch.float64, device=device)
    for t in (tile_acc.total, tile_acc.gram, count_t):
        all_sum_tensor(t, world)
    tile_mean: torch.Tensor
    tile_cov: torch.Tensor
    tile_mean, tile_cov = covariance(tile_acc.total, tile_acc.gram, float(count_t[0]))
    cfg: WinViTCfg = WinViTCfg(in_dim=f_dim)
    p_rows: torch.Tensor
    p_evals: torch.Tensor
    p_rows, p_evals = principal_rows(tile_cov, cfg.dim)
    p_rows_f: torch.Tensor = p_rows.float()
    tile_mean_f: torch.Tensor = tile_mean.float()
    broadcast_from(p_rows_f, 0, world)
    broadcast_from(tile_mean_f, 0, world)
    del tile_acc, tile_cov
    fit_proj.say(f'P fitted on {int(count_t[0])} tiles ({(time.perf_counter() - started) / 60:.1f} min)')

    # step 2: G, the PCA of the anchors' vector at the start (the blocks are the identity, the pool's content term 0)
    model: WinViT = WinViT(cfg).to(device).eval()
    with torch.no_grad():
        model.tile_mean.copy_(tile_mean_f)
        model.P.weight.copy_(p_rows_f)
    z_acc: CovAccumulator = CovAccumulator(cfg.anchors * cfg.anchors * cfg.dim, device)
    with torch.no_grad():
        for (level, shape), parts in got.windows.items():
            scale = math.sqrt(shape[0] * shape[1])
            coords: torch.Tensor = model.coords(shape, device)
            for x in parts:
                for chunk in x.split(WINDOW_BATCH):
                    tiles: torch.Tensor = (chunk.to(device) * scale).reshape(int(chunk.shape[0]), shape[0] * shape[1], f_dim)
                    z_acc.add(model.pooled(model.tokens(model.embed_tiles(tiles), coords), coords, shape))
    z_count: torch.Tensor = torch.tensor([float(z_acc.n)], dtype=torch.float64, device=device)
    for t in (z_acc.total, z_acc.gram, z_count):
        all_sum_tensor(t, world)
    got.windows.clear()
    z_mean: torch.Tensor
    z_cov: torch.Tensor
    z_mean, z_cov = covariance(z_acc.total, z_acc.gram, float(z_count[0]))
    del z_acc
    if rank == 0:
        g_rows: torch.Tensor
        g_evals: torch.Tensor
        g_rows, g_evals = principal_rows(z_cov, out_dim)
        with torch.no_grad():
            model.G.weight.copy_(g_rows.float())
            model.G.bias.copy_((-(g_rows @ z_mean)).float())
        explained_tile: List[float] = explained_at(p_evals, TILE_DIMS)
        explained_z: List[float] = explained_at(g_evals, Z_DIMS)
        job: str = os.environ.get('SLURM_JOB_NAME', 'WinViTInit')
        out_dir: str = os.path.join(RESULT_DIR, job)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'explained_init.tsv'), 'w') as f:
            f.write('fit\tdim\texplained\tn\n')
            for d, share in zip(TILE_DIMS, explained_tile):
                f.write(f'P\t{d}\t{share:.6f}\t{int(count_t[0])}\n')
            for d, share in zip(Z_DIMS, explained_z):
                f.write(f'G\t{d}\t{share:.6f}\t{int(z_count[0])}\n')
        fit_proj.say('explained variance of P (tiles): ' + '  '.join(f'{d}:{s:.3f}' for d, s in zip(TILE_DIMS, explained_tile)))
        fit_proj.say('explained variance of G (anchors): ' + '  '.join(f'{d}:{s:.3f}' for d, s in zip(Z_DIMS, explained_z)))
        base_extra: Dict[str, Any] = {'explained_tile': dict(zip(map(str, TILE_DIMS), explained_tile)), 'explained_z': dict(zip(map(str, Z_DIMS), explained_z)),
                                      'slides': [n for _, n, _ in slides], 'n_windows': {f'L{lv}/{s[0]}x{s[1]}': n for (lv, s), n in sorted(counts.items())},
                                      'seed': own.seed, 'stain': own.stain, 'windows_per_level': own.windows_per_level}
        for width in (out_dim, out_dim // 2):
            embedder: str = f'anc{width}'
            path: str = train.weights_path(args, WINVIT, args.encoder, args.pooling, embedder, 'best')
            save_rerank_checkpoint(path, model=model if width == out_dim else model.truncated(width), arch='winvit', pooling=args.pooling,
                                   encoder=args.encoder, epoch=0, val={}, run_args={**plain_args(args), **plain_args(own)},
                                   extra={'embedder': embedder, **base_extra})
            fit_proj.say(f'wrote {path}')
        train.write_written(args, [('best', f'anc{width}', train.weights_path(args, WINVIT, args.encoder, args.pooling, f'anc{width}', 'best'))
                                   for width in (out_dim, out_dim // 2)])
    dist_done()
    return 0


def run() -> int:
    '''`main` under `training/Ranks.run_ranked`.'''
    return run_ranked(main)


if __name__ == '__main__':
    sys.exit(run())
