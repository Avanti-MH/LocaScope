#!/usr/bin/env python3
'''Train WinViT (`core/networks/WinViTNet.py`) on synthetic FoVs, from the start `fit_init.py` wrote (`+anc1024`).

    torchrun ... -m locascope.training.WinViT.train --encoder Uni2CoAE+RPV2 --pooling cls --n-train-wsi 50 --epochs 8 --select-k 1 \\
        --init result/WinEmbed/weights/WinViT/pure-train--Uni2CoAE+RPV2--cls--anc1024--best.pt --losses rank --negatives slidewin_top random_level

THE DATA is `training/WinEmbed`'s: the slides `--train-datasets` (`@pure-train`, the first `--n-train-wsi` of each dataset, Ki67 and HE), a level of a
slide at a time (`Visits.fov_stream`), `--fov-per-visit` FoVs photographed and put through the retriever (the sliding window of `--encoder` read
through `--pooling`), each visit trained on `--steps-per-visit` steps of `--fovs-per-step` FoVs. Two FoV recipes (`--fovs`, `bench` and `bench-real`)
with the scale drawn from `--scale-range` for both: the process's slides go to the recipes alternately, the other way round each epoch.

THE STEP. A FoV's candidate windows are its answers and what `--negatives` draw (`Negatives.py`: the retriever's first `--hard`, `--random` windows of
the level); the vector of each (`WinViT.embed_windows`) and of the query at each rotation give their scores, and the losses of `--losses`
(`Losses.py`) are summed with their weights. What a candidate window that is not an answer is comes from `Labels.LABEL_ZONES` (the near rule: windows within
`--near-tiles` of the truth are soft targets). A window is embedded once a step however many pools hold it. The retrieval path is the inference's.
`--place subtile` moves each training FoV by a sub-tile amount before it is photographed (`Geometry.SubTileJitter`); validation and the real photos are not moved.
A step draws its FoVs on the host first (`draw_step`), then runs ONE forward for all of them: the windows and queries of each window shape together
(`forward_pools`).

RESUME. Every epoch's end writes the whole training state (`locascope.training.Resume`, `<out>/state/`); `--resume auto` continues from it, from the next epoch
(an epoch is not resumed in the middle), whenever the network's architecture is the same; any other difference (flags, losses, processes, seed, ...) is a WARNING
`old -> new` and the run goes on under the NEW settings as a fine-tune (the log and the next state say `resume` or `fine-tune`). The learning rate is `--embed-lr`
x `--lr-scale` of (processes x `--fovs-per-step` / `Steps.REF_FOVS_PER_STEP`).

VALIDATION every epoch: `@pure-half-val`, the slides split between the two recipes by their number (rows by source: `<recipe>/<row>`), and the real photos
of `--real-val`, observed only. Rows: `slidewin` (the retriever's order), `anc1024` (the start, frozen), `vit1024` and `vit512`. The checkpoint is the epoch
best at the simulated R@1 over both sources (weighted by n; `--select-k` is what `base` needs to be 1); each epoch prints the gate line, the simulated
and the real R@1 of `vit1024` minus `anc1024` (the rows' names are fixed; the files are named by the run's mechanisms). Weights:
`<out>/weights/WinViT/<data>--<encoder>--<pooling>--vit<dim>-<code>--<best|last>.pt`, `<code>` the letters of `Mechanisms.MECHANISMS` the run switched on
(`RankInfoNCE+SubJitter`: rank, sub-tile placement); the same text is the checkpoint's `extra['embedder']` and the arm's `+vit<dim>-<code>`. A run that is not
resumed refuses to start when one of the files it would write is there (`Resume.resume_or_refuse`).
'''
from __future__ import annotations

import argparse
import copy
import os
import resource
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from locascope.core.networks.Checkpoints import build_rerank_from_checkpoint, save_rerank_checkpoint
from locascope.core.networks.WinViTNet import WinViT
from locascope.core.query_sim.FovSupply import FOV_RECIPES, FovRecipe, fov_from_args
from locascope.core.slides.AccessDatasets import locate
from locascope.core.slides.SlideReader import SlideReader
from locascope.cli.bench.BenchCommon import require_gpu_if_allocated
from locascope.core.weights import WINVIT
from locascope.host.cpu import CpuBudget

from locascope.training.WinEmbed import train as base
from locascope.training.WinEmbed.Embed import ROTATIONS, EmbedFov, embed_rank, fov_of, seeded_state, visit_of
from locascope.training.WinEmbed.Labels import Key, LabelConfig
from locascope.training.WinEmbed.Metrics import KS, recall_at
from locascope.training.WinEmbed.RealPhotos import DATASET, OBSERVE, RealPhoto, list_path, read_list, real_stream
from locascope.training.WinEmbed.Runtime import (all_sum, broadcast_parameters, dist_done, dist_init, gather_objects, plain_args,
                                                 sync_gradients, wandb_finish, wandb_init, wandb_log)
from locascope.training.Ranks import run_ranked
from locascope.training.WinEmbed.Steps import first_phase_rank, grads_finite, idle_step, scaled_lr
from locascope.training.WinEmbed.Visits import (FovResult, MemoryFeatureStore, Placer, drawn_levels, fov_stream, precompute_levels, take_timers,
                                                 tick)
from locascope.training.WinEmbed.fit_proj import fit_slides
from locascope.training.WinEmbed.real_val.make_list import make_list
from locascope.training.WinViT.Geometry import PLACERS, SubTileJitter
from locascope.training.WinViT.Losses import DEFAULT_WEIGHTS, LOSSES, FovBatch, FovOutputs, LossCfg, monitored, weighted
from locascope.training.WinViT.Mechanisms import WIDTHS, embedder_name, mechanism_code
from locascope.training.WinViT.Negatives import NEGATIVES, NegativeSource, Pool, WinViTFov, WinViTVisit, build_pool, build_sources, shape_at, with_host_origins
from locascope.training.WinViT import Resume

#: the rows of the validation, besides `slidewin`
START_ROW: str = 'anc1024'
TRAINED_ROWS: Tuple[str, ...] = ('vit1024', 'vit512')

#: the FoV recipes the slides are shared between and the scale their photos are drawn at (the defaults of `--fovs`, `--scale-range`; `Diagnose.py` reads them too)
DEFAULT_FOVS: Tuple[str, ...] = ('bench', 'bench-real')
DEFAULT_SCALE_RANGE: Tuple[float, float] = (0.90, 1.15)


# ══════════════════════════════════════════════════════════════════════════════
#  arguments
# ══════════════════════════════════════════════════════════════════════════════

def parse_own(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    '''`(this trainer's own flags, the rest)`; the rest is `WinEmbed.train.parse_args`'s.'''
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                                          formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--losses', nargs='+', default=['rank'], choices=sorted(LOSSES), help='the losses summed (Losses.LOSSES)')
    ap.add_argument('--loss-weights', nargs='*', default=[], metavar='NAME=VALUE', help='weights other than Losses.DEFAULT_WEIGHTS')
    ap.add_argument('--negatives', nargs='+', default=['slidewin_top', 'random_level'], choices=sorted(NEGATIVES),
                    help='the sources of the candidate windows besides the answers (Negatives.NEGATIVES)')
    ap.add_argument('--hard', type=int, default=384, help='candidates taken from the retriever\'s list (slidewin_top); with --random the negatives are half slidewin, half random')
    ap.add_argument('--random', type=int, default=384, help='windows drawn over the level (random_level)')
    ap.add_argument('--place', default='subtile', choices=sorted(PLACERS), help='where the training FoVs are photographed (Geometry.PLACERS): subtile = '
                    'moved by a sub-tile amount, lattice = on the draw\'s lattice')
    ap.add_argument('--fovs', nargs='+', default=list(DEFAULT_FOVS), choices=sorted(FOV_RECIPES), help='the FoV recipes the slides are shared between')
    ap.add_argument('--scale-range', type=float, nargs=2, default=list(DEFAULT_SCALE_RANGE), help='the scale the photos of every recipe are drawn at')
    ap.add_argument('--init', default='', help='the checkpoint to start from: the +anc1024 file of `fit_init.py`')
    ap.add_argument('--lr-init-scale', type=float, default=0.1, help='the learning rate of P and G, as a share of the others\'')
    ap.add_argument('--stain', default='', help='the stain of the slides trained on (\'\': every stain)')
    ap.add_argument('--resume', default='off', choices=('off', 'auto'), help='auto: continue from the state the last finished epoch of the same run left '
                    '(Resume.state_path), when there is one; off: start from --init')
    return ap.parse_known_args(list(argv))


def loss_weights(pairs: Sequence[str]) -> Dict[str, float]:
    '''`DEFAULT_WEIGHTS` with the `name=value` pairs applied (a name `Losses.LOSSES` does not know is refused).'''
    out: Dict[str, float] = dict(DEFAULT_WEIGHTS)
    for pair in pairs:
        name, sep, value = pair.partition('=')
        if not sep or name not in LOSSES:
            raise ValueError(f'--loss-weights wants NAME=VALUE with NAME one of {sorted(LOSSES)}, got {pair!r}')
        out[name] = float(value)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  the FoVs: the recipes, the retriever and the validation (the trainer's and `Diagnose.py`'s one owner)
# ══════════════════════════════════════════════════════════════════════════════

def label_config_of(args: argparse.Namespace) -> LabelConfig:
    '''The labels' settings of the WinEmbed flags.'''
    return LabelConfig(near_tiles=args.near_tiles, near_alpha=args.near_alpha, near_sigma=args.near_sigma, loc_min_iou=args.loc_min_iou)


def retriever_config(args: argparse.Namespace) -> Any:
    '''The config of the retriever whose list is reranked: the sliding window of `--encoder` read through `--pooling`.'''
    return base.phase_configs(base.retriever_arm(args.encoder, args.pooling), raw_topk=1000, min_sep_tiles=1.0)[0]


def make_recipes(args: argparse.Namespace, fovs: Sequence[str], scale_range: Sequence[float]) -> Dict[str, FovRecipe]:
    '''`{name: recipe}` of the FoV recipes `fovs`, every recipe's photos at the design scale `scale_range`; the other flags (`--sampler-*`, `--camera-*`) apply
    to each as `fov_from_args` does.'''
    recipes: Dict[str, FovRecipe] = {}
    for name in fovs:
        ns: argparse.Namespace = argparse.Namespace(**vars(args))
        ns.fov = name
        fov: FovRecipe = fov_from_args(ns)
        recipes[name] = replace(fov, gap=replace(fov.gap, scale_range=tuple(scale_range), query_mpp_jitter=0.0))
    return recipes


@dataclass
class ValidationFovs:
    '''The validation's FoVs: `fov` the recipe of each source (the validation seed), `mine` this process's slides, `source_of` `{slide: its recipe}` and
    `stream()` this process's FoVs, a source at a time.'''
    fov: Dict[str, FovRecipe]
    mine: List[Tuple[str, str, str]]
    source_of: Dict[str, str]
    stream: Callable[[], Iterator[FovResult]]


def make_validation(args: argparse.Namespace, recipes: Mapping[str, FovRecipe], val_slides: Sequence[Tuple[str, str, str]], make_retriever: Callable[[str], Any],
                    device: torch.device, label_cfg: LabelConfig, workers: int, rank: int, world: int) -> ValidationFovs:
    '''The slides of `@pure-half-val` split between the recipes by their number (fixed), this process's share (`rank` of `world`) of each, photographed with
    `--val-fov-seed`, `--val-fov-per-visit` FoVs a level.'''
    order: List[Tuple[str, str, str]] = sorted(val_slides, key=lambda s: s[1])
    kinds: List[str] = list(recipes)
    source_of: Dict[str, str] = {s[1]: kinds[i % len(kinds)] for i, s in enumerate(order)}
    val_fov: Dict[str, FovRecipe] = {k: replace(f, sampler=replace(f.sampler, seed=args.val_fov_seed)) for k, f in recipes.items()}
    my_val: List[Tuple[str, str, str]] = order[rank::world]

    def val_stream() -> Iterator[FovResult]:
        for kind in kinds:
            part: List[Tuple[str, str, str]] = [s for s in my_val if source_of[s[1]] == kind]
            yield from fov_stream(part, make_retriever, val_fov[kind], args.mask_cache_job, device, label_cfg, args.val_fov_per_visit, args.val_fov_seed, 0,
                                  workers=workers, topk=args.k, say=lambda text: base.say('  val ' + text))
    return ValidationFovs(fov=val_fov, mine=my_val, source_of=source_of, stream=val_stream)


# ══════════════════════════════════════════════════════════════════════════════
#  the model and what trains with it
# ══════════════════════════════════════════════════════════════════════════════

class Trainee(nn.Module):
    '''What is optimised and averaged over the processes: the network (its parameters are `net.*` in the saved state of a run).'''

    def __init__(self, net: WinViT) -> None:
        super().__init__()
        self.net: WinViT = net


def make_trainee(net: WinViT) -> Trainee:
    '''The network as what is optimised, on the network's device.'''
    return Trainee(net).to(net.tile_mean.device)


def make_optimizer(trainee: Trainee, lr: float, init_scale: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
    '''AdamW (fused on a GPU) with two groups: `P` and `G` at `lr * init_scale` (they start at a fit), everything else at `lr`.'''
    slow: List[nn.Parameter] = list(trainee.net.P.parameters()) + list(trainee.net.G.parameters())
    slow_ids: set = {id(p) for p in slow}
    fast: List[nn.Parameter] = [p for p in trainee.parameters() if id(p) not in slow_ids]
    return torch.optim.AdamW([{'params': slow, 'lr': lr * init_scale}, {'params': fast, 'lr': lr}], weight_decay=weight_decay, fused=(device.type == 'cuda'))


# ══════════════════════════════════════════════════════════════════════════════
#  the forward of a step: the FoVs drawn on the host, then one forward for all of them
# ══════════════════════════════════════════════════════════════════════════════

def gather_tiles(grid: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
    '''`[R, C, F]` grid, the top-left `rows` / `cols` `[N]` of windows of `shape` -> `[N, a, b, F]`: their tiles.'''
    a, b = shape
    ar: torch.Tensor = torch.arange(a, device=grid.device)
    ac: torch.Tensor = torch.arange(b, device=grid.device)
    return grid[rows[:, None, None] + ar[None, :, None], cols[:, None, None] + ac[None, None, :]]


def query_vector(model: WinViT, grid: torch.Tensor, visible: Optional[torch.Tensor]) -> torch.Tensor:
    '''`[out_dim]`: the query's vector; with `visible` `[n]` bool only those tiles are given to the network (the others are not there: `keep`).'''
    if visible is None:
        return model.query(grid.float())
    a, b = int(grid.shape[0]), int(grid.shape[1])
    h0: torch.Tensor = model.embed_tiles(grid.float()).reshape(1, a * b, -1)
    return model.embed_windows(h0, (a, b), keep=visible[None])[0]


@dataclass
class FovDraw:
    '''Everything the host draws for one FoV of a step (no tensor of the GPU): the FoV and its candidate `pool`.'''
    fov: WinViTFov
    pool: Pool


def draw_step(visit: WinViTVisit, fovs: Sequence[WinViTFov], sources: Sequence[NegativeSource], label_cfg: LabelConfig, rng: np.random.Generator) -> List[FovDraw]:
    '''The draws of the FoVs of a step, a FoV at a time, on the host: the candidates and their labels. (The rng is used in the order of one FoV after the other.)'''
    return [FovDraw(fov=fov, pool=build_pool(visit, fov, sources, label_cfg, rng)) for fov in fovs]


def forward_pools(model: WinViT, visit: WinViTVisit, draws: Sequence[FovDraw], prefixes: Sequence[int], device: torch.device) -> List[Dict[int, torch.Tensor]]:
    '''The retrieval path of every FoV of a step, the inference's, one forward a window shape: `{d: [N] score of each candidate window on the first d
    dimensions}` a FoV. The score of a window is the inner product of its unit vector and the query's at the window's rotation (the prefix renormalised).
    A window is embedded once a step and shape, however many FoVs' pools hold it (their scores are read from the matrix of queries x windows).'''
    counts: List[int] = [len(d.pool.keys) for d in draws]
    fov_of: np.ndarray = np.repeat(np.arange(len(draws)), counts)
    flat: List[Key] = [k for d in draws for k in d.pool.keys]
    shape_of: List[Dict[int, Tuple[int, int]]] = [{rot: shape_at(d.fov, rot) for rot in ROTATIONS} for d in draws]
    shapes: List[Tuple[int, int]] = list(dict.fromkeys(s for per in shape_of for s in per.values()))
    grids: List[Tuple[int, str]] = list(dict.fromkeys((k[0], k[1]) for k in flat))
    sid: np.ndarray = np.array([shapes.index(shape_of[int(f)][k[4]]) for f, k in zip(fov_of, flat)], dtype=np.int64)
    gid: np.ndarray = np.array([grids.index((k[0], k[1])) for k in flat], dtype=np.int64)
    row_of: np.ndarray = np.array([k[2] for k in flat], dtype=np.int64)
    col_of: np.ndarray = np.array([k[3] for k in flat], dtype=np.int64)
    order: np.ndarray = np.argsort(sid, kind='stable')                                    # by shape; an entry keeps its place among equals
    inv: torch.Tensor = torch.from_numpy(np.argsort(order)).to(device)
    total_unique: int = 0
    scores_of: Dict[int, List[torch.Tensor]] = {d: [] for d in prefixes}
    used: int = 0
    for s, (a, b) in enumerate(shapes):
        at: np.ndarray = order[sid[order] == s]                                           # this shape's entries (FoV, key), in their order
        if not len(at):
            continue
        used += 1
        queries: List[Tuple[int, int]] = [(f, rot) for f in range(len(draws)) for rot in ROTATIONS if shape_of[f][rot] == (a, b)]
        where: Dict[Tuple[int, int], int] = {q: j for j, q in enumerate(queries)}
        # the distinct windows (grid, row, col) of the shape, sorted by that, and the place of each entry among them
        uniq: np.ndarray
        back: np.ndarray
        uniq, back = np.unique(np.stack([gid[at], row_of[at], col_of[at]], axis=1), axis=0, return_inverse=True)
        back = back.reshape(-1)
        m: int = len(uniq)
        total_unique += m
        qi: torch.Tensor = torch.from_numpy(np.array([where[(int(fov_of[i]), flat[i][4])] for i in at], dtype=np.int64)).to(device)       # each entry's query row
        ci: torch.Tensor = torch.from_numpy(back.astype(np.int64)).to(device)                                                             # each entry's window row
        parts: List[torch.Tensor] = []
        for g in np.unique(uniq[:, 0]).tolist():                                          # `uniq` is sorted by grid first: a grid is one run
            seg: np.ndarray = np.flatnonzero(uniq[:, 0] == g)
            parts.append(gather_tiles(visit.grids[grids[g]], torch.from_numpy(uniq[seg, 1]).to(device), torch.from_numpy(uniq[seg, 2]).to(device), (a, b)))
        cand_raw: torch.Tensor = torch.cat(parts).float()                                 # [m, a, b, F]
        q_raw: torch.Tensor = torch.stack([draws[f].fov.queries[rot] for f, rot in queries]).float()           # [Q, a, b, F]
        h0: torch.Tensor = model.embed_tiles(torch.cat([cand_raw, q_raw])).reshape(m + len(queries), a * b, -1)
        vec: torch.Tensor = model.embed_windows(h0, (a, b))
        vec_c: torch.Tensor = vec[:m]                                                     # [m, D] one row a distinct window
        vec_q: torch.Tensor = vec[m:]                                                     # [Q, D]
        for d in prefixes:
            scores_of[d].append((F.normalize(vec_q[:, :d], dim=-1) @ F.normalize(vec_c[:, :d], dim=-1).T)[qi, ci])           # [len(at)]
    tick('pool_groups', used)
    tick('pool_windows', float(total_unique))
    tick('pool_entries', float(len(flat)))
    scores: List[Dict[int, torch.Tensor]] = [{} for _ in draws]
    for d in prefixes:
        for j, part in enumerate(torch.cat(scores_of[d])[inv].split(counts)):
            scores[j][d] = part
    return scores


def loss_of_draws(trainee: Trainee, visit: WinViTVisit, draws: Sequence[FovDraw], cfg: LossCfg, names: Tuple[str, ...], weights: Dict[str, float],
                  device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
    '''`(the weighted loss of the step, each loss's value and what the losses' monitors say)` over the FoVs `draws`, the mean of the FoVs.'''
    scores: List[Dict[int, torch.Tensor]] = forward_pools(trainee.net, visit, draws, cfg.prefixes, device)
    sizes: List[int] = [len(d.pool.keys) for d in draws]
    pos: Tuple[torch.Tensor, ...] = torch.cat([d.pool.pos for d in draws]).to(device).split(sizes)
    near: Tuple[torch.Tensor, ...] = torch.cat([d.pool.near for d in draws]).to(device).split(sizes)
    target: Tuple[torch.Tensor, ...] = torch.cat([d.pool.target for d in draws]).to(device).split(sizes)
    batch: List[FovBatch] = [FovBatch(pos=pos[j], near=near[j], target=target[j]) for j in range(len(draws))]
    outputs: List[FovOutputs] = [FovOutputs(scores=scores[j]) for j in range(len(draws))]
    total: torch.Tensor
    parts: Dict[str, float]
    total, parts = weighted(names, weights, batch, outputs, cfg)
    parts.update(monitored(names, batch, outputs, cfg))
    parts['pool_n'] = float(np.mean([len(d.pool.keys) for d in draws]))        # the size of a FoV's softmax
    return total, parts


def step_loss(trainee: Trainee, visit: WinViTVisit, fovs: Sequence[WinViTFov], sources: Sequence[NegativeSource], label_cfg: LabelConfig,
              cfg: LossCfg, names: Tuple[str, ...], weights: Dict[str, float], rng: np.random.Generator, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
    '''`(the weighted loss of the step, each loss's value and what the losses' monitors say)` over `fovs`, the mean of the FoVs: the draws on the host, then
    the forward of all of them (the time of each is in the epoch's `steps rank` line).'''
    t0: float = time.perf_counter()
    draws: List[FovDraw] = draw_step(visit, fovs, sources, label_cfg, rng)
    tick('step_draw', time.perf_counter() - t0)
    t0 = time.perf_counter()
    out: Tuple[torch.Tensor, Dict[str, float]] = loss_of_draws(trainee, visit, draws, cfg, names, weights, device)
    tick('step_forward', time.perf_counter() - t0)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  the visits
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Visit:
    '''A level of one slide at one source (a FoV recipe), and its FoVs.'''
    key: Tuple[str, int, str]
    level: WinViTVisit

    def has_data(self) -> bool:
        return bool(self.level.fovs)


def make_visits(stream: Iterator[Tuple[str, FovResult]], pooling: str, top: int) -> Iterator[Visit]:
    '''The FoVs of `stream` (`(recipe, FovResult)`, a level of a slide at a time) as visits. A `FovResult` is only valid until the next is asked
    for, so each is turned into tensors at once; `top` is how many of the retriever's first candidates are kept (`WinViTFov.top`).'''
    current: Optional[Visit] = None
    for source, res in stream:
        key: Tuple[str, int, str] = (res.slide, res.level, source)
        if current is None or key != current.key:
            if current is not None and current.has_data():
                yield current
            current = Visit(key=key, level=with_host_origins(visit_of(res, pooling)))
        ef: EmbedFov = fov_of(res)
        current.level.fovs.append(WinViTFov(queries=ef.queries, where=ef.where, slide=ef.slide, level=ef.level, index=ef.index,
                                            top=[c.key() for c in res.cs.candidates[:top]]))
    if current is not None and current.has_data():
        yield current


# ══════════════════════════════════════════════════════════════════════════════
#  training and validation
# ══════════════════════════════════════════════════════════════════════════════

def train_visit(trainee: Trainee, opt: torch.optim.Optimizer, visit: Visit, args: argparse.Namespace, own: argparse.Namespace,
                sources: Sequence[NegativeSource], label_cfg: LabelConfig, cfg: LossCfg, names: Tuple[str, ...], weights: Dict[str, float],
                rng: np.random.Generator, device: torch.device, visit_no: int) -> Dict[str, float]:
    '''`--steps-per-visit` steps on one visit's FoVs.'''
    logs: Dict[str, List[float]] = defaultdict(list)
    fovs: List[WinViTFov] = visit.level.fovs
    sync: Optional[Callable[[nn.Module], None]] = (lambda m: sync_gradients(m, True)) if args.world > 1 else None
    t0: float = time.perf_counter()
    for source in sources:
        source.prepare(visit.level, trainee.net, label_cfg)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)                                         # the clock reads the work itself
    tick('mine', time.perf_counter() - t0)
    for step in range(args.steps_per_visit):
        pick: np.ndarray = rng.choice(len(fovs), size=min(args.fovs_per_step, len(fovs)), replace=False)
        trainee.train()
        opt.zero_grad(set_to_none=True)
        loss: torch.Tensor
        parts: Dict[str, float]
        loss, parts = step_loss(trainee, visit.level, [fovs[i] for i in pick], sources, label_cfg, cfg, names, weights, rng, device)
        where: str = f'rank {args.rank} {visit.key[0]} L{visit.key[1]} {visit.key[2]} visit {visit_no} step {step + 1} FoVs {[int(fovs[i].index) for i in pick]}'
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at {where}: {parts}')
        t0 = time.perf_counter()
        loss.backward()
        if not grads_finite(trainee):
            bad: List[str] = [name for name, p in trainee.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
            if bad:                                                            # before the sync: a bad gradient is not handed to the other processes
                raise FloatingPointError(f'non-finite grad of {", ".join(bad)} at {where}: {parts}')
        tick('step_backward', time.perf_counter() - t0)
        t0 = time.perf_counter()
        if sync is not None:
            sync(trainee)
        tick('step_sync', time.perf_counter() - t0)
        t0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(trainee.parameters(), args.clip)
        opt.step()
        tick('step_update', time.perf_counter() - t0)
        tick('steps_n', 1.0)
        logs['loss'].append(float(loss.detach()))
        for name, value in parts.items():
            logs[name].append(value)
    for source in sources:
        for name, value in source.report().items():
            logs[name].append(value)
    return {k: float(np.mean(v)) for k, v in logs.items()}


#: GPU utilisation (%) samples of the epoch so far, one at the end of each visit (`sample_utilisation`)
_UTILISATION: List[float] = []


def sample_utilisation(device: torch.device) -> None:
    '''One sample of the GPU's utilisation (`torch.cuda.utilization`, needs pynvml); nothing is kept when it cannot be read.'''
    if device.type != 'cuda':
        return
    try:
        _UTILISATION.append(float(torch.cuda.utilization(device)))
    except Exception:                                                          # noqa: BLE001
        pass


def resource_line(device: torch.device, what: str) -> str:
    '''`  resources <what>: GPU peak allocated .. / reserved .. of .. GB, utilisation .. % (n samples), process peak RSS .. GB`; the GPU's peaks and the samples start
    again. Logging only. (`WinEmbed/train.py` has its own epoch loop: not shared.)'''
    rss: float = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    util: str = f'{float(np.mean(_UTILISATION)):.0f} % (max {max(_UTILISATION):.0f}, {len(_UTILISATION)} samples)' if _UTILISATION else 'n/a'
    _UTILISATION.clear()
    if device.type != 'cuda':
        return f'  resources {what}: no GPU, process peak RSS {rss:.1f} GB'
    peak: float = torch.cuda.max_memory_allocated(device) / 1e9
    reserved: float = torch.cuda.max_memory_reserved(device) / 1e9
    total: float = torch.cuda.get_device_properties(device).total_memory / 1e9
    torch.cuda.reset_peak_memory_stats(device)
    return f'  resources {what}: GPU peak allocated {peak:.1f} / reserved {reserved:.1f} of {total:.0f} GB, utilisation {util}, process peak RSS {rss:.1f} GB'


def run_epoch(epoch: int, trainee: Trainee, opt: torch.optim.Optimizer, slides: List[Tuple[str, str, str]], args: argparse.Namespace,
              own: argparse.Namespace, recipes: Dict[str, FovRecipe], make_retriever: Any,
              sources: Sequence[NegativeSource], label_cfg: LabelConfig, cfg: LossCfg, names: Tuple[str, ...], weights: Dict[str, float],
              rng: np.random.Generator, device: torch.device, workers: int) -> Dict[str, float]:
    '''One pass over this process's slides, a visit at a time.'''
    kinds: List[str] = list(recipes)
    placers: Dict[str, Optional[Placer]] = {name: PLACERS[own.place](int(retriever_config(args).tile_size)) for name in kinds}              # one a recipe, counting this epoch's moves

    def stream() -> Iterator[Tuple[str, FovResult]]:
        for r, name in enumerate(kinds):
            mine: List[Tuple[str, str, str]] = [s for j, s in enumerate(slides) if (epoch + j) % len(kinds) == r]
            fov: FovRecipe = recipes[name]
            if args.new_fovs_each_epoch:
                fov = replace(fov, sampler=replace(fov.sampler, seed=args.fov_seed + epoch))
            for res in fov_stream(mine, make_retriever, fov, args.mask_cache_job, device, label_cfg, args.fov_per_visit, args.fov_seed, epoch,
                                  workers=workers, topk=args.k, say=lambda text: base.say('  ' + text), place=placers[name]):
                yield name, res

    visits: Iterator[Visit] = iter(base.prefetch(make_visits(stream(), args.pooling, own.hard),
                                     args.prefetch, device))
    sums: Dict[str, List[float]] = defaultdict(list)
    done: int = 0
    while True:
        t0: float = time.perf_counter()
        visit: Optional[Visit] = next(visits, None)
        tick('wait_for_a_visit', time.perf_counter() - t0)
        if visit is None:
            break
        t0 = time.perf_counter()
        if args.world > 1:
            all_sum(1.0, device)                       # this process has a visit: the rounds are counted by all of them
        tick('wait_for_the_others', time.perf_counter() - t0)
        t0 = time.perf_counter()
        logs: Dict[str, float] = train_visit(trainee, opt, visit, args, own, sources, label_cfg, cfg, names, weights, rng, device, done + 1)
        tick('train_steps', time.perf_counter() - t0)
        sample_utilisation(device)
        for k, v in logs.items():
            sums[k].append(v)
        done += 1
        base.say(f'  visit {done:4d}  {visit.key[0]} L{visit.key[1]} {visit.key[2]}  ' + '  '.join(f'{k} {v:.3f}' for k, v in logs.items())
                 + f'  ({time.perf_counter() - t0:.1f} s, {base.host_memory()})', flush=True)
        if args.max_visits and done >= args.max_visits:
            break
    for name, placer in placers.items():
        if isinstance(placer, SubTileJitter):
            base.say(f'  {name} {placer.line()}')
    while args.world > 1:
        # out of slides: take the others' steps, with no vote, until every process is
        t0 = time.perf_counter()
        if all_sum(0.0, device) == 0.0:
            break
        for _ in range(args.steps_per_visit):
            idle_step(trainee, opt, args.clip, lambda m: sync_gradients(m, False))
        tick('wait_for_the_others', time.perf_counter() - t0)
    return {k: float(np.mean(v)) for k, v in sums.items()}


@torch.no_grad()
def score(models: Mapping[str, nn.Module], vs: base.ValSet, args: argparse.Namespace, pooling: str,
          label_cfg: LabelConfig) -> Dict[str, Dict[str, float]]:
    '''`{row: recall figures}` of the retriever's own order (`base.SLIDEWIN_ROW`) and of each of `models` (a name each), on the FoVs of `vs`, a row a group
    (`<group>/<name>`): `base.score`, for models that are not `HeadRun`s.'''
    ranks: Dict[str, List[float]] = defaultdict(list)
    states: Dict[str, Dict[str, Any]] = {name: seeded_state(m, pooling) for name, m in models.items()}
    for res in vs.stream():
        g: str = vs.group(res)
        row: Callable[[str], str] = lambda name: f'{g}/{name}' if g else name            # noqa: E731
        ranks[row(base.SLIDEWIN_ROW)].append(first_phase_rank(res))
        for name, m in models.items():
            ranks[row(name)].append(embed_rank(m, res, pooling, label_cfg, states[name]))
    if args.world > 1:
        parts: List[Dict[str, List[float]]] = gather_objects(dict(ranks), args.world)
        ranks = defaultdict(list, {name: [r for part in parts for r in part.get(name, [])] for name in sorted({n for part in parts for n in part})})
    return {name: recall_at(r) for name, r in sorted(ranks.items()) if r}


def pooled_r1(figures: Mapping[str, Dict[str, float]], name: str) -> Tuple[float, int]:
    '''`(R@1 of the row `name` over every group of `figures` (rows `<group>/<name>` or `<name>`), weighted by n; n)`; nan and 0 when there is none.'''
    rows: List[Dict[str, float]] = [f for key, f in figures.items() if key == name or key.endswith('/' + name)]
    total: int = int(sum(f['n'] for f in rows))
    if not total:
        return float('nan'), 0
    return float(sum(f['R@1'] * f['n'] for f in rows) / total), total


def gate_line(sim: Mapping[str, Dict[str, float]], real: Optional[Mapping[str, Dict[str, float]]]) -> str:
    '''The line of each epoch: the simulated and the real R@1 of `vit1024` minus `anc1024`.'''
    s_new, _ = pooled_r1(sim, 'vit1024')
    s_old, _ = pooled_r1(sim, START_ROW)
    r_new, n_real = pooled_r1(real, 'vit1024') if real else (float('nan'), 0)
    r_old, _ = pooled_r1(real, START_ROW) if real else (float('nan'), 0)
    return f'gate: sim R@1 vit1024 - anc1024 = {s_new - s_old:+.3f} ; real R@1 vit1024 - anc1024 = {r_new - r_old:+.3f} (n = {n_real})'


def save_models(args: argparse.Namespace, own: argparse.Namespace, net: WinViT, which: str, epoch: int, figures: Dict[str, Dict[str, float]]) -> None:
    '''The network as it is (`out_dim` wide) and its first rows of G (`WIDTHS`) as `which` (`best` | `last`) files, `weights_path`; the embedder of each is
    `vit<width>-<code>` (`Mechanisms.embedder_name`). Written to a temporary name and moved over the file, so a reader never sees half of one.'''
    code: str = mechanism_code(vars(own))
    for width in WIDTHS:
        model: WinViT = net if width == net.cfg.out_dim else net.truncated(width)
        embedder: str = embedder_name(width, code)
        path: str = base.weights_path(args, WINVIT, args.encoder, args.pooling, embedder, which)
        save_rerank_checkpoint(path + '.tmp', model=model, arch='winvit', pooling=args.pooling,
                               encoder=args.encoder, epoch=epoch, val=figures, run_args={**plain_args(args), **plain_args(own)},
                               extra={'embedder': embedder, 'losses': list(own.losses), 'negatives': list(own.negatives), 'init': own.init, 'place': own.place})
        os.replace(path + '.tmp', path)


# ══════════════════════════════════════════════════════════════════════════════
#  the run
# ══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    base.RANK = int(os.environ.get('RANK', '0'))
    own: argparse.Namespace
    rest: List[str]
    own, rest = parse_own(sys.argv[1:])
    args: argparse.Namespace = base.parse_args(rest)
    names: Tuple[str, ...] = tuple(own.losses)
    weights: Dict[str, float] = loss_weights(own.loss_weights)
    code: str = mechanism_code(vars(own))
    rank: int
    world: int
    local: int
    rank, world, local = dist_init()
    args.rank, args.world = rank, world
    base.RANK = rank
    if world > 1:
        base.split_output(os.environ.get('SLURM_JOB_NAME', 'WinViT'), rank)
    label_cfg: LabelConfig = label_config_of(args)
    cfg: LossCfg = LossCfg(temperature=args.embed_temperature)
    retr_cfg: Any = retriever_config(args)
    train_slides: List[Tuple[str, str, str]] = fit_slides(args.train_datasets, args.n_train_wsi, own.stain)
    val_slides: List[Tuple[str, str, str]] = base.slides_of(args.val_datasets, args.n_val_wsi)
    recipes: Dict[str, FovRecipe] = make_recipes(args, own.fovs, own.scale_range)
    base.say(f'losses     : {" ".join(f"{n} x {weights[n]:g}" for n in names)}   negatives {" ".join(own.negatives)} (hard {own.hard}, random {own.random})', console=True)
    base.say(f'placing    : {own.place}', console=True)
    base.say(f'embedder   : {" ".join(embedder_name(w, code) for w in WIDTHS)}   (the mechanisms of the run: {code})', console=True)
    base.say(f'recipes    : {" ".join(recipes)}  scale {tuple(own.scale_range)}   init {own.init}', console=True)
    base.say(f'train      : {len(train_slides)} slides of {" ".join(args.train_datasets)}   {args.fov_per_visit} FoVs a visit, {args.steps_per_visit} steps of '
             f'{args.fovs_per_step}   {args.epochs} epochs', console=True)
    base.say(f'val        : {len(val_slides)} slides of {" ".join(args.val_datasets)}   real-val {args.real_val or "off"}', console=True)
    if args.dry_run:
        base.say('dry run: nothing opened, nothing written', console=True)
        dist_done()
        return 0
    if not own.init:
        raise ValueError('--init <the +anc1024 checkpoint> is needed')
    if args.real_val:
        if rank == 0 and not os.path.isfile(list_path(args.real_val)):
            base.say(f'real-val   : list is not there, making it: {list_path(args.real_val)}', console=True, flush=True)
            make_list(args.real_val)
        if world > 1:
            torch.distributed.barrier(device_ids=[local] if torch.cuda.is_available() else None)

    torch.manual_seed(args.seed)
    rng: np.random.Generator = np.random.default_rng(args.seed + 1000 * rank)
    cuda: str = f'cuda:{local}' if world > 1 else 'cuda'
    device: torch.device = torch.device((cuda if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    require_gpu_if_allocated(device, args.device)
    args.device = str(device)
    budget: Any = CpuBudget.for_job(processes=int(os.environ.get('LOCAL_WORLD_SIZE', world))).apply()
    base.say(f'device     : {device}   rank {rank} of {world}   {budget.line()}', console=True, flush=True)

    net: WinViT
    ckpt: Dict[str, Any]
    net, ckpt = build_rerank_from_checkpoint(own.init, device)
    if ckpt['arch'] != 'winvit' or ckpt['pooling'] != args.pooling or ckpt['encoder'] != args.encoder:
        raise ValueError(f'{own.init} is a {ckpt["arch"]} of {ckpt["encoder"]} {ckpt["pooling"]}; this run is winvit of {args.encoder} {args.pooling}')
    start: WinViT = copy.deepcopy(net).eval()                       # the frozen start: the `anc1024` row
    for p in start.parameters():
        p.requires_grad_(False)
    trainee: Trainee = make_trainee(net)
    if world > 1:
        broadcast_parameters(trainee)
    lr: float = scaled_lr(args.embed_lr, args.lr_scale, world, args.fovs_per_step)                  # the learning rate follows --lr-scale of the FoVs of a step
    opt: torch.optim.Optimizer = make_optimizer(trainee, lr, own.lr_init_scale, args.weight_decay, device)
    sched: Any = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    base.say(f'model      : {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters   lr {lr:.3g} (P, G x {own.lr_init_scale:g})   '
             f'fovs/step {args.fovs_per_step} x {world} processes', console=True)
    run_args: Dict[str, Any] = {**plain_args(args), **plain_args(own)}
    state_file: str = Resume.state_path(args, args.encoder, args.pooling, code)
    saved: Optional[Resume.RunState] = Resume.load(state_file) if own.resume == 'auto' and os.path.isfile(state_file) else None
    outputs: List[str] = [base.weights_path(args, WINVIT, args.encoder, args.pooling, embedder_name(w, code), which)
                          for w in WIDTHS for which in ('best', 'last')]
    if not Resume.resume_or_refuse(None if saved is None else saved.epoch_done, args.epochs, outputs):
        saved = None
    best: float = -1.0
    best_epoch: int = 0
    first_epoch: int = 0
    how: str = 'fresh'                                              # how this run began, written into the states it saves
    if saved is not None:
        # the network's architecture is the only thing that must be the same (an error); every other difference is a warning and the NEW settings are used
        report: Resume.ResumeReport = Resume.compare_run(saved, world, code, run_args, {'trainee': saved.trainee}, {'trainee': trainee.state_dict()})
        trainee.load_state_dict(saved.trainee)
        note: Optional[str] = Resume.restore_optimizer(opt, sched, saved.optimizer, saved.scheduler)
        if note is not None:
            report.warn(note)
        if report.keep_rng:
            Resume.restore_rng(rng, saved.rng[rank], device)
        best, best_epoch, first_epoch, how = saved.best, saved.best_epoch, saved.epoch_done, report.kind
        for line in report.lines(state_file, first_epoch, args.epochs):
            base.say(line, console=True)
        base.say(f'resume     : best so far {best:.3f} at epoch {best_epoch}; this state was written by a run that began as: {saved.how}', console=True)

    stores: Dict[str, MemoryFeatureStore] = {}
    slide_paths: Dict[str, str] = {name: path for _, name, path in train_slides + val_slides}
    make_retriever: Callable[[str], Any] = base.retriever_maker(args, retr_cfg, device, budget.workers, slide_paths, stores)
    my_slides: List[Tuple[str, str, str]] = sorted(train_slides, key=lambda s: s[1])[rank::world]
    sources: List[NegativeSource] = build_sources(own.negatives, {'slidewin_top': own.hard, 'random_level': own.random})

    # validation: the slides of @pure-half-val split between the recipes by their number (fixed), this process's share of each (`Diagnose.py` reads the same)
    validation: ValidationFovs = make_validation(args, recipes, val_slides, make_retriever, device, label_cfg, budget.workers, rank, world)
    source_of: Dict[str, str] = validation.source_of
    val_fov: Dict[str, FovRecipe] = validation.fov
    my_val: List[Tuple[str, str, str]] = validation.mine

    val_sets: Dict[str, base.ValSet] = {base.SELECTS: base.ValSet(
        f'validation: {base.STAGE2_TITLE} (the share of FoVs whose first hit is in the top k)', 'val', validation.stream, lambda res: source_of[res.slide])}
    real_photos: List[RealPhoto] = read_list(args.real_val) if args.real_val else []
    real_slides: List[str] = []
    my_real: List[RealPhoto] = []
    if real_photos:
        group_of: Dict[Tuple[str, int], str] = {(p.slide, p.index): p.group for p in real_photos}
        real_slides = sorted({p.slide for p in real_photos})[rank::world]
        my_real = [p for p in real_photos if p.slide in real_slides]
        slide_paths.update({s: str(locate(s, dataset=DATASET).path) for s in real_slides})
        val_sets['real'] = base.ValSet(
            f'{OBSERVE}: {base.STAGE2_TITLE}, list {args.real_val}, {len(real_photos)} photos; chosen by the results of the arm it is named after, never selected on', OBSERVE,
            lambda: real_stream(my_real, make_retriever, args.mask_cache_job, device, label_cfg, budget.workers, lambda text: base.say('  real ' + text), args.k),
            lambda res: group_of[(res.slide, res.index)])
        base.say('real-val   : ' + ', '.join(f'{g} {n}' for g, n in sorted(Counter(group_of.values()).items())) + f' photos of {len({p.slide for p in real_photos})} slides',
                 console=True)
    arm_name: str = (args.run_name or '-'.join([args.encoder, 'winvit', *names])) + ('-smoke' if args.max_visits else '')
    wb: Any = (wandb_init(args.wandb_project, args.wandb_mode, arm_name, config=run_args, run_id=None if saved is None else saved.wandb_id,
                          replace_previous=not args.max_visits and saved is None)
               if rank == 0 else None)

    started: float = time.perf_counter()
    base.say('\n======== precompute: every level of this process\'s slides, before epoch 1 ========', console=True, flush=True)
    levels_union: Callable[[str, SlideReader, Any], List[int]] = lambda name, reader, mask: sorted(                  # noqa: E731
        {lv for f in recipes.values() for lv in drawn_levels(reader, replace(f, sampler=replace(f.sampler, seed=args.fov_seed)), mask)})
    done: Tuple[int, int] = (0, 0)
    for title, part, levels_of in (
            ('train', my_slides, levels_union),
            ('val', my_val, lambda name, reader, mask: sorted({lv for f in val_fov.values() for lv in drawn_levels(reader, f, mask)})),
            ('real', [(DATASET, s, slide_paths[s]) for s in real_slides], lambda name, reader, mask: [p.level for p in my_real if p.slide == name])):
        base.say(f'-- precompute {title}: {len(part)} slides', flush=True)
        got: Tuple[int, int] = precompute_levels(part, make_retriever, args.mask_cache_job, device, levels_of, base.say)
        done = (done[0] + got[0], done[1] + got[1])
    base.say(f'precompute done in {(time.perf_counter() - started) / 60:.1f} min: {done[0]} levels read from the cache, {done[1]} newly encoded; '
             f'{base.host_memory()}', console=True, flush=True)

    for epoch in range(first_epoch, args.epochs):
        base.say(f'\n======== epoch {epoch + 1}/{args.epochs} ========', console=True, flush=True)
        epoch_started: float = time.perf_counter()
        mine: List[Tuple[str, str, str]] = [my_slides[i] for i in np.random.default_rng([args.seed, epoch, rank]).permutation(len(my_slides))]
        losses: Dict[str, float] = run_epoch(epoch, trainee, opt, mine, args, own, recipes, make_retriever, sources, label_cfg, cfg, names, weights, rng,
                                             device, budget.workers)
        timers: Dict[str, float] = take_timers()
        base.say(base.timing_line(f'rank {rank}, training', time.perf_counter() - epoch_started, timers), console=True)
        steps_n: int = max(int(timers.get('steps_n', 0.0)), 1)
        base.say(base.steps_line(f'rank {rank}', timers) + f' | pool shape groups {timers.get("pool_groups", 0.0) / steps_n:.2f}/step, '
                 f'pool windows {timers.get("pool_windows", 0.0) / steps_n:.0f} of {timers.get("pool_entries", 0.0) / steps_n:.0f} entries/step, '
                 f'mine {timers.get("mine", 0.0):.0f} s', console=True)
        if rank == 0:
            base.say(resource_line(device, f'training epoch {epoch + 1}'), console=True)
        sched.step()
        net.eval()
        models: Dict[str, nn.Module] = {START_ROW: start, 'vit1024': net, 'vit512': net.truncated(512)}
        figures_of: Dict[str, Dict[str, Dict[str, float]]] = {}
        for key, vs in val_sets.items():
            val_started: float = time.perf_counter()
            figures_of[key] = score(models, vs, args, args.pooling, label_cfg)
            base.say(base.timing_line(f'rank {rank}, {vs.prefix}', time.perf_counter() - val_started, take_timers()), console=True)
            sample_utilisation(device)
        if rank == 0:
            base.say(resource_line(device, f'validation epoch {epoch + 1}'), console=True)
        metrics: Dict[str, float] = {f'train/{k}': v for k, v in losses.items()}
        for key, vs in val_sets.items():
            base.say('  ' + vs.title, console=True)
            for name, f in figures_of[key].items():
                base.say(f'    {name:24s} ' + '  '.join(f'R@{k} {f[f"R@{k}"]:.3f}' for k in KS) + f'   ceiling {f["ceiling"]:.3f}  n {f["n"]}', console=True)
        metrics.update(base.figure_metrics(val_sets, figures_of))
        sim: Dict[str, Dict[str, float]] = base.selected(figures_of)
        base.say('  ' + gate_line(sim, figures_of.get('real')), console=True, flush=True)
        chosen: float = pooled_r1(sim, 'vit1024')[0]
        if rank == 0:
            save_models(args, own, net, 'last', epoch + 1, sim)
            if chosen > best:
                save_models(args, own, net, 'best', epoch + 1, sim)
        if chosen > best:
            best, best_epoch = chosen, epoch + 1
            base.say(f'    [vit] new best simulated R@1 {chosen:.3f} -> {base.weights_path(args, WINVIT, args.encoder, args.pooling, embedder_name(1024, code), "best")}', console=True, flush=True)
        wandb_log(wb, epoch + 1, metrics)
        mine_rng: Dict[str, Any] = Resume.rng_state(rng, device)
        rngs: List[Dict[str, Any]] = gather_objects(mine_rng, world) if world > 1 else [mine_rng]                    # every process calls it
        if rank == 0:
            Resume.save(state_file, Resume.RunState(epoch_done=epoch + 1, trainee=trainee.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                                    rng=rngs, best=best,
                                                    best_epoch=best_epoch, world=world, code=code, args=run_args, wandb_id=getattr(wb, 'id', None), how=how))
    wandb_finish(wb)
    base.say(f'\ndone in {(time.perf_counter() - started) / 60:.1f} min   vit1024 best simulated R@1 {best:.3f} (epoch {best_epoch})', console=True)
    if rank == 0:
        base.write_written(args, [(which, embedder_name(w, code), base.weights_path(args, WINVIT, args.encoder, args.pooling, embedder_name(w, code), which))
                                  for w in WIDTHS for which in ('best', 'last')])
    dist_done()
    return 0


def run() -> int:
    '''`main` under `training/Ranks.run_ranked` (`WinEmbed.train.run`'s rule).'''
    return run_ranked(main)


if __name__ == '__main__':
    sys.exit(run())
