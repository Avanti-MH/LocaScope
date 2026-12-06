#!/usr/bin/env python3
'''Fit the window vectors nothing is trained for: the PCA and the random projection of `WinProjector`.

    torchrun --standalone --nproc_per_node=8 -m locascope.training.WinEmbed.fit_proj \\
        --encoder Uni2CoAE+RPV2 --pooling cls --n-train-wsi 50 \\
        --dims 512 1024 --shapes 4x4 4x5 5x4 --windows-per-level 1000 --seed 0

A window of `a x b` tiles is `u`: its tiles as unit vectors, concatenated row-major and divided by `sqrt(a * b)`, so
that the inner product of two `u` is the sliding window's mean cosine. `pca` is the first `dim` eigenvectors of the
covariance of `u` over windows of slides (`WinProjector`: `v = P (u - mu)`), `rand` a seeded Gaussian matrix
(`v = G u`). This writes, for every dim, the weights of the arms

    <Fm>CoAE+<arm>:WinEmbed::cls+pca<dim>       one PCA per (slide level, window shape): the query is read with the
                                                projection of the level stage 1 chose
    <Fm>CoAE+<arm>:WinEmbed::cls+pca<dim>all    one PCA per window shape over the windows of every level: the control
    <Fm>CoAE+<arm>:WinEmbed::cls+rand<dim>      a seeded random matrix per window shape (the same for every level)

to `<out>/weights/<Family>/<data>--<encoder>--<pooling>--<arch>--best.pt` (`train.weights_path`, family WinConv), and the cumulative share of
the variance each fit explains to `result/<job>/explained.tsv`. A run refuses to start when one of its files is there (`Resume.refuse_taken`).

THE DATA. The slides are the `--stain` (Ki67) slides of `--train-datasets` (`@pure-train`), the first `--n-train-wsi`
of each dataset: the slides `training/WinEmbed` trains on, never a slide of the real photos. The levels of a slide are
the ones its FoV draw puts a FoV at (`Visits.drawn_levels`, the training's `--fov-*` flags), each fitted on its own.
At each (slide, level, window shape) up to `--windows-per-level` windows are drawn, uniformly and without
replacement, from every window of the level's feature grids; their statistics are summed over the slides.

THE WORK is shared like the precompute of the training: process `r` of `W` takes every `W`-th slide by name, reads
the levels from the disk cache or encodes them (`--feature-cache-job`, written when it is not there), and keeps only
its sampled windows. The statistics of one (level, shape) are summed over the processes onto one of them (`reduce`),
which takes the eigenvectors; the results go to process 0, which writes the files. Every other flag is the
training's (`train.parse_args`), so the defaults are in one place; a (level, shape) with fewer than
`--min-windows-per-dim` x max(dims) windows stops the run, after the table of counts is printed.
'''
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
import torch.distributed as dist                                      # noqa: E402
import torch.nn.functional as F                                       # noqa: E402

from locascope.paths import RESULT_DIR                                                    # noqa: E402
from locascope.core.slides.AccessDatasets import by_source, locate                          # noqa: E402
from locascope.core.slides.SafeSlide import SafeSlide                                       # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                                   # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker                   # noqa: E402
from locascope.core.query_sim.FovSupply import fov_from_args                                # noqa: E402
from locascope.core.networks.Checkpoints import save_rerank_checkpoint                       # noqa: E402
from locascope.core.networks.WinEmbedNet import ProjCfg, WinProjector                        # noqa: E402
from locascope.core.stage2_retrieval.ArmSpec import WINEMBED_EMBEDDERS, phase_configs        # noqa: E402
from locascope.core.weights import WINCONV                                                  # noqa: E402
from locascope.core.stage2_retrieval.Context import LevelNotPrepared, SlideLevels         # noqa: E402
from locascope.host.cpu import CpuBudget                                                    # noqa: E402
from locascope.cli.bench.BenchCommon import require_gpu_if_allocated                        # noqa: E402
from locascope.training import Resume                                                        # noqa: E402
from locascope.training.WinEmbed import train                                               # noqa: E402
from locascope.training.WinEmbed.RealPhotos import DATASET as REAL_PHOTO_DATASET             # noqa: E402
from locascope.training.WinEmbed.Runtime import dist_done, dist_init, gather_objects, plain_args   # noqa: E402
from locascope.training.Ranks import run_ranked                                           # noqa: E402
from locascope.training.WinEmbed.Visits import MemoryFeatureStore, drawn_levels              # noqa: E402

#: the dimensions the explained variance is reported at
EXPLAIN_DIMS: Tuple[int, ...] = (64, 128, 256, 512, 1024)

#: what a projection is fitted for: `(window shape, level)`, the level None for the one over every level
Key = Tuple[Tuple[int, int], Optional[int]]

#: this process's rank, the prefix of its lines
RANK: int = 0


def say(text: str) -> None:
    print(f'[r{RANK}] {text}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  the pieces of a fit (no slide, no GPU needed)
# ══════════════════════════════════════════════════════════════════════════════

class CovAccumulator:
    '''The count, the sum and the sum of outer products (`[D, D]`, float64) of the rows `add` is given, batch by
    batch; `covariance` is the population covariance of all of them. The products of a batch are made in `compute`
    (float32 by default) and added in float64.'''

    def __init__(self, dim: int, device: Any, compute: torch.dtype = torch.float32, batch: int = 2048) -> None:
        self.dim: int = int(dim)
        self.device: Any = device
        self.compute: torch.dtype = compute
        self.batch: int = int(batch)
        self.n: int = 0
        self.total: torch.Tensor = torch.zeros(self.dim, dtype=torch.float64, device=device)
        self.gram: torch.Tensor = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=device)

    def add(self, x: torch.Tensor) -> None:
        '''`x` `[n, D]`.'''
        x = x.to(self.device)
        for i in range(0, int(x.shape[0]), self.batch):
            xb: torch.Tensor = x[i:i + self.batch]
            self.total += xb.sum(dim=0, dtype=torch.float64)
            xc: torch.Tensor = xb.to(self.compute)
            self.gram += (xc.T @ xc).to(torch.float64)
        self.n += int(x.shape[0])

    def absorb(self, other: 'CovAccumulator') -> None:
        '''Add what `other` holds (the same width).'''
        self.n += other.n
        self.total += other.total
        self.gram += other.gram


def covariance(total: torch.Tensor, gram: torch.Tensor, n: float) -> Tuple[torch.Tensor, torch.Tensor]:
    '''`(mean [D], population covariance [D, D])` of `n` rows whose sum is `total` and whose outer products sum to `gram`.'''
    mean: torch.Tensor = total / n
    return mean, gram / n - torch.outer(mean, mean)


def principal_rows(cov: torch.Tensor, count: int) -> Tuple[torch.Tensor, torch.Tensor]:
    '''`(rows [count, D], eigenvalues [D])` of a symmetric `cov`: the eigenvectors of its `count` largest eigenvalues,
    largest first, each with the sign that makes its largest element positive (so a fit can be reproduced), and every
    eigenvalue, largest first, negative round-off set to zero.'''
    evals: torch.Tensor
    evecs: torch.Tensor
    evals, evecs = torch.linalg.eigh(cov)
    rows: torch.Tensor = evecs[:, -count:].flip(1).T.contiguous()
    del evecs
    peak: torch.Tensor = rows.abs().argmax(dim=1)
    sign: torch.Tensor = torch.sign(rows[torch.arange(rows.shape[0], device=rows.device), peak])
    sign[sign == 0] = 1.0
    return rows * sign[:, None], evals.flip(0).clamp_min(0.0)


def explained_at(evals: torch.Tensor, dims: Sequence[int]) -> List[float]:
    '''The share of the total variance the first `d` eigenvalues (largest first) hold, for each `d` in `dims` (at most their number).'''
    cum: torch.Tensor = evals.cumsum(0) / evals.sum().clamp_min(1e-300)
    return [float(cum[min(int(d), int(evals.shape[0])) - 1]) for d in dims]


def random_rows(dim: int, width: int, seed: int, shape: Tuple[int, int]) -> torch.Tensor:
    '''`[dim, width]` float32, N(0, 1/dim): the same for the same `(seed, shape, dim)` anywhere.'''
    state: int = int(np.random.SeedSequence([int(seed), int(shape[0]), int(shape[1]), int(dim)]).generate_state(1)[0])
    gen: torch.Generator = torch.Generator().manual_seed(state)
    return torch.randn(dim, width, generator=gen) / math.sqrt(dim)


def sample_windows(grids: Sequence[torch.Tensor], shape: Tuple[int, int], count: int,
                   rng: np.random.Generator) -> Tuple[torch.Tensor, int, int]:
    '''`(u [n, a * b * F] float32 on the grids' device, windows there are, windows dropped)`: `min(count, there are)` of
    the `a x b` windows of the `[R, C, F]` `grids` taken uniformly without replacement, each as `u` (unit tiles,
    row-major, over `sqrt(a * b)`). A window with a value that is not finite is dropped.'''
    a, b = shape
    sizes: List[Tuple[int, int]] = [(max(int(g.shape[0]) - a + 1, 0), max(int(g.shape[1]) - b + 1, 0)) for g in grids]
    counts: np.ndarray = np.array([ho * wo for ho, wo in sizes], dtype=np.int64)
    ends: np.ndarray = np.cumsum(counts)
    total: int = int(ends[-1]) if len(ends) else 0
    feat: int = int(grids[0].shape[-1]) if len(grids) else 0
    device: Any = grids[0].device if len(grids) else torch.device('cpu')
    if total == 0:
        return torch.zeros(0, a * b * feat, device=device), 0, 0
    pick: np.ndarray = np.sort(rng.choice(total, size=min(int(count), total), replace=False))
    which: np.ndarray = np.searchsorted(ends, pick, side='right')
    parts: List[torch.Tensor] = []
    for gi in np.unique(which):
        local: np.ndarray = pick[which == gi] - (int(ends[gi]) - int(counts[gi]))
        wo: int = sizes[int(gi)][1]
        r: torch.Tensor = torch.as_tensor(local // wo, device=device)
        c: torch.Tensor = torch.as_tensor(local % wo, device=device)
        rows: torch.Tensor = r[:, None, None] + torch.arange(a, device=device)[None, :, None]
        cols: torch.Tensor = c[:, None, None] + torch.arange(b, device=device)[None, None, :]
        tiles: torch.Tensor = F.normalize(grids[int(gi)][rows, cols].float(), dim=-1)          # [n, a, b, F]
        parts.append(tiles.reshape(int(tiles.shape[0]), -1) / math.sqrt(a * b))
    x: torch.Tensor = torch.cat(parts)
    finite: torch.Tensor = torch.isfinite(x).all(dim=1)
    return x[finite], total, int((~finite).sum())


def parse_shapes(texts: Sequence[str]) -> Tuple[Tuple[int, int], ...]:
    '''`('4x5', '5x4')` -> `((4, 5), (5, 4))`.'''
    out: List[Tuple[int, int]] = []
    for text in texts:
        rows, sep, cols = text.partition('x')
        if not sep or not rows.isdigit() or not cols.isdigit() or int(rows) < 1 or int(cols) < 1:
            raise ValueError(f'a window shape is <rows>x<cols> (4x5), got {text!r}')
        out.append((int(rows), int(cols)))
    return tuple(out)


def archs_of(dim: int) -> Dict[str, str]:
    '''`{kind: embedder}` the weights of one `dim` are written for (`ArmSpec.WINEMBED_EMBEDDERS`'s keys, which a dim it does not
    name is refused by).'''
    out: Dict[str, str] = {'pca': f'pca{dim}', 'pca-all': f'pca{dim}all', 'rand': f'rand{dim}'}
    for embedder in out.values():
        if embedder not in WINEMBED_EMBEDDERS:
            raise ValueError(f'--dims {dim}: no arm `+{embedder}` (the embedders: {", ".join(k for k in WINEMBED_EMBEDDERS if k)})')
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  the processes
# ══════════════════════════════════════════════════════════════════════════════

def reduce_to(t: torch.Tensor, dst: int, world: int) -> None:
    '''The sum of `t` over the processes, into `dst`'s `t` (the others' is left undefined).'''
    if world > 1:
        dist.reduce(t, dst=dst)


def all_sum_tensor(t: torch.Tensor, world: int) -> None:
    '''`t` replaced by its sum over the processes.'''
    if world > 1:
        dist.all_reduce(t)


def all_max_tensor(t: torch.Tensor, world: int) -> None:
    '''`t` replaced by its maximum over the processes.'''
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)


def broadcast_from(t: torch.Tensor, src: int, world: int) -> None:
    '''`t` replaced by process `src`'s.'''
    if world > 1:
        dist.broadcast(t, src=src)


# ══════════════════════════════════════════════════════════════════════════════
#  the windows
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Sampled:
    '''What one process drew: per `(level, shape)` the windows `u` (host, float32), how many windows its slides had, and in how
    many slides; the width of a tile feature; the slides it read.'''
    windows: Dict[Tuple[int, Tuple[int, int]], List[torch.Tensor]] = field(default_factory=dict)
    available: Dict[Tuple[int, Tuple[int, int]], int] = field(default_factory=dict)
    slides_with: Dict[Tuple[int, Tuple[int, int]], int] = field(default_factory=dict)
    feat_dim: int = 0
    slides: List[str] = field(default_factory=list)


def fit_slides(datasets: Sequence[str], n: int, stain: str) -> List[Tuple[str, str, str]]:
    '''`(dataset, name, path)` of the `stain` slides of each AccessDatasets id, the first `n` of each dataset (0 = all). A slide
    of the real photos' dataset stops the run: nothing real is fitted on.'''
    out: List[Tuple[str, str, str]] = []
    for dataset_id in datasets:
        for source, names in by_source(dataset_id, n or None, stain or None):
            if source == REAL_PHOTO_DATASET:
                raise ValueError(f'{dataset_id}: slides of {source} (the real photos) cannot be fitted on')
            out += [(source, name, str(locate(name, dataset=source).path)) for name in names]
    return out


def encode_and_sample(my_slides: Sequence[Tuple[str, str, str]], make_retriever: Any, stores: Dict[str, MemoryFeatureStore],
                      fov: Any, mask_job: str, device: Any, shapes: Sequence[Tuple[int, int]], per_level: int, seed: int,
                      first_level_only: bool) -> Sampled:
    '''Each slide of `my_slides`: its levels (`drawn_levels`) read from the disk cache or encoded, and from each level and shape
    `per_level` windows drawn. `first_level_only`: the slide's first level alone (it is for the width of a tile feature).
    The slide's features (its store in `stores`, the one `make_retriever` made) are let go of before the next slide.
    A level that cannot be prepared ends the run (`Context.LevelNotPrepared`); a level where no region holds a tile does not apply.'''
    masks: MaskMaker = MaskMaker(MASK_RECIPES['hest'], mask_job, device)
    got: Sampled = Sampled()
    for dataset, name, path in my_slides:
        started: float = time.perf_counter()
        wsi: SafeSlide = SafeSlide(path)
        mask: Any = masks.mask(wsi)[0]
        reader: SlideReader = SlideReader(wsi)
        try:
            levels: List[int] = drawn_levels(reader, fov, mask)
        except RuntimeError as exc:
            say(f'{dataset} {name}: no FoV position at any level -- skipped ({str(exc).splitlines()[0]})')
            continue
        retriever: Any = make_retriever(name)
        retriever.build(wsi, mask)
        store: MemoryFeatureStore = retriever.search.feature_store
        levels_geo: SlideLevels = retriever.search.levels               # the bound slide's levels (set by build)
        for level in levels[:1] if first_level_only else levels:
            disk0: int = store.from_disk
            t0: float = time.perf_counter()
            try:
                if not levels_geo.geometry(level)[1]:                   # no region holds a tile: does not apply, as in route
                    say(f'{dataset} {name} L{level}: no region holds a tile -- does not apply')
                    continue
                feats: Any = retriever.search.level_features(level)
            except FloatingPointError:
                raise
            except Exception as exc:                                    # noqa: BLE001  (re-raised as the run's end)
                say(f'{dataset} {name} L{level}: {type(exc).__name__}: {exc} -- the level cannot be prepared, the run ends')
                raise LevelNotPrepared(level, levels_geo.ds(level), exc) from exc
            seconds: float = time.perf_counter() - t0
            grids: List[torch.Tensor] = [g for main, offset in feats.tensors for g in (main, offset) if g.numel()]
            if not grids:
                say(f'{dataset} {name} L{level}: no tile -- skipped')
                continue
            got.feat_dim = int(grids[0].shape[-1])
            notes: List[str] = []
            for shape in shapes:
                rng: np.random.Generator = np.random.default_rng(
                    [int(seed), zlib.crc32(name.encode()), int(level), int(shape[0]), int(shape[1])])
                x: torch.Tensor
                there: int
                dropped: int
                x, there, dropped = sample_windows(grids, shape, per_level, rng)
                if int(x.shape[0]):
                    key: Tuple[int, Tuple[int, int]] = (int(level), shape)
                    got.windows.setdefault(key, []).append(x.cpu())
                    got.available[key] = got.available.get(key, 0) + there
                    got.slides_with[key] = got.slides_with.get(key, 0) + 1
                notes.append(f'{shape[0]}x{shape[1]} {int(x.shape[0])}/{there}' + (f' (dropped {dropped})' if dropped else ''))
            say(f'{dataset} {name} L{level}: {"read from the cache" if store.from_disk > disk0 else "newly encoded"}, '
                f'{sum(len(g) for g in feats.grids)} tiles, {seconds:.1f} s; windows drawn/there are: {", ".join(notes)}')
            del feats, grids
        got.slides.append(name)
        say(f'{dataset} {name}: done in {time.perf_counter() - started:.0f} s')
        del retriever, store
        stores.pop(name, None)
        torch.cuda.empty_cache()
    return got


# ══════════════════════════════════════════════════════════════════════════════
#  the fit
# ══════════════════════════════════════════════════════════════════════════════

def parse_own(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    '''`(this tool's own flags, the rest)`; the rest is the training's (`train.parse_args`).'''
    ap: argparse.ArgumentParser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dims', type=int, nargs='+', default=[512, 1024],
                    help='the dimensions of the window vector; the PCA of the largest holds the smaller ones as its first rows')
    ap.add_argument('--shapes', nargs='+', default=['4x4', '4x5', '5x4'], help='the window shapes <rows>x<cols> fitted')
    ap.add_argument('--windows-per-level', type=int, default=1000, help='windows drawn per (slide, level, shape)')
    ap.add_argument('--seed', type=int, default=0, help='the draw of windows and the random projections')
    ap.add_argument('--stain', default='Ki67', help='the stain of the slides fitted on (\'\': every stain)')
    ap.add_argument('--min-windows-per-dim', type=float, default=10.0,
                    help='a (level, shape) with fewer windows than this x max(dims) stops the run')
    ap.add_argument('--rand-only', action='store_true',
                    help='write only the random projections: reads the first level of the first slide for the tile feature\'s width, no fit')
    return ap.parse_known_args(list(argv))


def main() -> int:
    global RANK
    RANK = int(os.environ.get('RANK', '0'))
    own: argparse.Namespace
    rest: List[str]
    own, rest = parse_own(sys.argv[1:])
    args: argparse.Namespace = train.parse_args(rest)
    shapes: Tuple[Tuple[int, int], ...] = parse_shapes(own.shapes)
    dims: List[int] = sorted(set(int(d) for d in own.dims))
    for d in dims:
        archs_of(d)
    rank: int
    world: int
    local: int
    rank, world, local = dist_init()
    # before the fit: a run never writes over weights
    kinds: Tuple[str, ...] = ('rand',) if own.rand_only else ('pca', 'pca-all', 'rand')
    Resume.refuse_taken([train.weights_path(args, WINCONV, args.encoder, args.pooling, archs_of(d)[kind], 'best') for d in dims for kind in kinds])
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
    if own.rand_only:
        mine: List[Tuple[str, str, str]] = slides[:1] if rank == 0 else []
    else:
        mine = slides[rank::world]
    if rank == 0:
        say(f'fit {args.encoder} {args.pooling}: {len(slides)} {own.stain} slides of {" ".join(args.train_datasets)} over {world} process(es); '
            f'shapes {list(shapes)}, dims {dims}, {own.windows_per_level} windows per (slide, level, shape), seed {own.seed}; {budget.line()}')
    stores: Dict[str, MemoryFeatureStore] = {}
    slide_paths: Dict[str, str] = {name: path for _, name, path in slides}
    make_retriever: Any = train.retriever_maker(args, retr_cfg, device, budget.workers, slide_paths, stores)
    started: float = time.perf_counter()
    got: Sampled = encode_and_sample(mine, make_retriever, stores, fov, args.mask_cache_job, device, shapes,
                                     1 if own.rand_only else own.windows_per_level, own.seed, own.rand_only)
    say(f'sampled {len(got.slides)} slides in {(time.perf_counter() - started) / 60:.1f} min')

    feat: torch.Tensor = torch.tensor([float(got.feat_dim)], dtype=torch.float64, device=device)
    all_max_tensor(feat, world)
    f_dim: int = int(feat[0])
    if f_dim < 1:
        raise ValueError('no level was read: the width of a tile feature is unknown')
    width: Dict[Tuple[int, int], int] = {s: s[0] * s[1] * f_dim for s in shapes}
    job: str = os.environ.get('SLURM_JOB_NAME', 'WinProjFit')
    out_dir: str = os.path.join(RESULT_DIR, job)

    wrote: List[Tuple[str, str]] = []                 # (embedder, path) of each file written, for `--written`

    def write(model: WinProjector, embedder: str, extra: Dict[str, Any]) -> None:
        path: str = train.weights_path(args, WINCONV, args.encoder, args.pooling, embedder, 'best')
        save_rerank_checkpoint(path, model=model, arch='winproj', pooling=args.pooling, encoder=args.encoder, epoch=0, val={},
                               run_args={**plain_args(args), **plain_args(own)}, extra={'embedder': embedder, **extra})
        wrote.append((embedder, path))
        say(f'wrote {path}')

    if own.rand_only:
        if rank == 0:
            for dim in dims:
                model: WinProjector = WinProjector(ProjCfg(f_dim, dim, shapes, 'rand'))
                for shape in shapes:
                    model.set_basis(shape, random_rows(dim, width[shape], own.seed, shape), None)
                write(model, archs_of(dim)['rand'], {'shapes': [list(s) for s in shapes], 'seed': own.seed})
            train.write_written(args, [('best', e, p) for e, p in wrote])
        dist_done()
        return 0

    # which levels there are, and how many windows each (level, shape) has over all the processes
    mine_levels: List[int] = sorted({k[0] for k in got.windows})
    every_levels: List[List[int]] = gather_objects(mine_levels, world) if world > 1 else [mine_levels]
    levels: List[int] = sorted({lv for part in every_levels for lv in part})
    keys: List[Key] = [(shape, level) for shape in shapes for level in [*levels, None]]
    counted: List[Tuple[Tuple[int, int], int]] = [(shape, level) for shape in shapes for level in levels]
    table: torch.Tensor = torch.zeros(len(counted), 3, dtype=torch.float64, device=device)
    for i, (shape, level) in enumerate(counted):
        k: Tuple[int, Tuple[int, int]] = (level, shape)
        table[i, 0] = sum(int(x.shape[0]) for x in got.windows.get(k, []))
        table[i, 1] = got.available.get(k, 0)
        table[i, 2] = got.slides_with.get(k, 0)
    all_sum_tensor(table, world)
    need: int = int(math.ceil(own.min_windows_per_dim * max(dims)))
    n_of: Dict[Key, int] = {}
    short: List[str] = []
    for i, (shape, level) in enumerate(counted):
        n_of[(shape, level)] = int(table[i, 0])
        if rank == 0:
            say(f'  {shape[0]}x{shape[1]} L{level}: {int(table[i, 0])} windows drawn of {int(table[i, 1])}, from {int(table[i, 2])} slides')
        if int(table[i, 0]) < need:
            short.append(f'{shape[0]}x{shape[1]} L{level}: {int(table[i, 0])}')
    for shape in shapes:
        n_of[(shape, None)] = sum(n_of[(shape, lv)] for lv in levels)
        if n_of[(shape, None)] < need:
            short.append(f'{shape[0]}x{shape[1]} all levels: {n_of[(shape, None)]}')
    if short:
        raise ValueError(f'fewer than {need} windows (= {own.min_windows_per_dim:g} x max(dims)) in: {"; ".join(short)}')

    # the statistics of every key onto its owner (process index % world), the pooled one after the levels of its shape
    held: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    index: Dict[Key, int] = {key: i for i, key in enumerate(keys)}
    for shape in shapes:
        pooled: CovAccumulator = CovAccumulator(width[shape], device)
        for level in [*levels, None]:
            acc: CovAccumulator = pooled if level is None else CovAccumulator(width[shape], device)
            if level is not None:
                for x in got.windows.get((level, shape), []):
                    acc.add(x)
                pooled.absorb(acc)
            i: int = index[(shape, level)]
            reduce_to(acc.gram, i % world, world)
            all_sum_tensor(acc.total, world)
            if rank == i % world:
                held[i] = (acc.gram, acc.total)
            del acc
        del pooled
    got.windows.clear()
    say(f'statistics summed in {(time.perf_counter() - started) / 60:.1f} min; this process holds {len(held)} of {len(keys)} fits')

    # the eigenvectors, each owner its own, and the results to every process (only process 0 keeps them)
    top: int = max(dims)
    results: Dict[int, Tuple[torch.Tensor, torch.Tensor, List[float]]] = {}
    for i in sorted(held):
        gram: torch.Tensor
        total: torch.Tensor
        gram, total = held.pop(i)
        mean: torch.Tensor
        cov: torch.Tensor
        mean, cov = covariance(total, gram, float(n_of[keys[i]]))
        del gram
        rows: torch.Tensor
        evals: torch.Tensor
        rows, evals = principal_rows(cov, top)
        del cov
        results[i] = (rows.float(), mean.float(), explained_at(evals, EXPLAIN_DIMS))
        say(f'eigenvectors of {keys[i][0][0]}x{keys[i][0][1]} L{keys[i][1] if keys[i][1] is not None else "all"} done '
            f'({(time.perf_counter() - started) / 60:.1f} min)')
    final: Dict[int, Tuple[torch.Tensor, torch.Tensor, List[float]]] = {}
    for i, key in enumerate(keys):
        owner: int = i % world
        rows_t: torch.Tensor = torch.zeros(top, width[key[0]], device=device)
        mean_t: torch.Tensor = torch.zeros(width[key[0]], device=device)
        expl_t: torch.Tensor = torch.zeros(len(EXPLAIN_DIMS), dtype=torch.float64, device=device)
        if rank == owner:
            mine_rows: torch.Tensor
            mine_mean: torch.Tensor
            mine_expl: List[float]
            mine_rows, mine_mean, mine_expl = results.pop(i)
            rows_t.copy_(mine_rows)
            mean_t.copy_(mine_mean)
            expl_t.copy_(torch.tensor(mine_expl, dtype=torch.float64))
        broadcast_from(rows_t, owner, world)
        broadcast_from(mean_t, owner, world)
        broadcast_from(expl_t, owner, world)
        if rank == 0:
            final[i] = (rows_t.cpu(), mean_t.cpu(), [float(v) for v in expl_t])
        del rows_t, mean_t, expl_t

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'explained.tsv'), 'w') as f:
            f.write('shape\tlevel\tdim\texplained\tn_windows\n')
            for i, (shape, level) in enumerate(keys):
                for d, share in zip(EXPLAIN_DIMS, final[i][2]):
                    f.write(f'{shape[0]}x{shape[1]}\t{"all" if level is None else level}\t{d}\t{share:.6f}\t{n_of[(shape, level)]}\n')
        say(f'explained variance of the fits (shape, level: share at {", ".join(str(d) for d in EXPLAIN_DIMS)}) -> {os.path.join(out_dir, "explained.tsv")}')
        for i, (shape, level) in enumerate(keys):
            say(f'  {shape[0]}x{shape[1]} {"all" if level is None else "L" + str(level):>4}: '
                + '  '.join(f'{d}:{share:.3f}' for d, share in zip(EXPLAIN_DIMS, final[i][2])) + f'   n={n_of[(shape, level)]}')
        base: Dict[str, Any] = {'shapes': [list(s) for s in shapes], 'levels': levels, 'seed': own.seed, 'stain': own.stain,
                                'windows_per_level': own.windows_per_level, 'slides': [n for _, n, _ in slides],
                                'n_windows': {f'{s[0]}x{s[1]}/{"all" if lv is None else lv}': n_of[(s, lv)] for s, lv in keys}}
        for dim in dims:
            names: Dict[str, str] = archs_of(dim)
            per_level: WinProjector = WinProjector(ProjCfg(f_dim, dim, shapes, 'pca', tuple(levels)))
            pooled_model: WinProjector = WinProjector(ProjCfg(f_dim, dim, shapes, 'pca'))
            rand: WinProjector = WinProjector(ProjCfg(f_dim, dim, shapes, 'rand'))
            for shape in shapes:
                for level in [*levels, None]:
                    rows_f: torch.Tensor = final[index[(shape, level)]][0]
                    mean_f: torch.Tensor = final[index[(shape, level)]][1]
                    if level is None:
                        pooled_model.set_basis(shape, rows_f[:dim], mean_f)
                    else:
                        per_level.set_basis(shape, rows_f[:dim], mean_f, level)
                rand.set_basis(shape, random_rows(dim, width[shape], own.seed, shape), None)
            at: List[int] = [j for j, d in enumerate(EXPLAIN_DIMS) if d <= dim]

            def explained_of(pooled_fit: bool) -> Dict[str, Dict[str, float]]:
                '''The explained variance of the fits of a per-level model (`pooled_fit` False) or a pooled one (True), at the dims up to `dim`.'''
                return {f'{s[0]}x{s[1]}/{"all" if lv is None else lv}': {str(EXPLAIN_DIMS[j]): final[index[(s, lv)]][2][j] for j in at}
                        for s, lv in keys if (lv is None) == pooled_fit}

            write(per_level, names['pca'], {**base, 'explained': explained_of(False)})
            write(pooled_model, names['pca-all'], {**base, 'explained': explained_of(True)})
            write(rand, names['rand'], dict(base))
        train.write_written(args, [('best', e, p) for e, p in wrote])
    dist_done()
    return 0


def run() -> int:
    '''`main` under `training/Ranks.run_ranked`.'''
    return run_ranked(main)


if __name__ == '__main__':
    sys.exit(run())
