#!/usr/bin/env python3
'''Train the second phase's head on synthetic FoVs, made as they are used.

    python -m locascope.training.WinEmbed.train --heads winembed \\
        --encoder uni2 --pooling cls_avg --k 100 --epochs 30 --tag run1

Several heads could be trained in ONE process on the SAME data. Encoding a level of a
slide is the expensive step and nothing is kept on disk (the design,
`stage2_retrieval/spec.md`), so a head trained alone would pay for every level
again; trained together, a level is encoded once for all of them.

THE DATA (`Visits.py`): training slides are `--train-datasets` (`@pure-train`), which shares no slide
with the validation and test sets (`@pure-half-val`, `@pure-half-test`). A source dataset's own id
(`ki67_pure`, `bracs/train`) is the whole of it, validation and test slides included. For each slide the
retriever (the sliding window of `--encoder` read through `--pooling`, `ArmSpec.parse_arm`) is built, FoV positions are drawn over every level with a
seed of their own (`--fov-seed`), and a LEVEL AT A TIME `--fov-per-visit` of them
are photographed and put through the retriever. A visit's FoVs are trained on
`--steps-per-visit` times, `--fovs-per-step` at once, and dropped.

THE HEADS:
    winembed                      one learned vector per window, over every
                                  window of the level (Embed.py)

VALIDATION: the held-out slides' FoVs (`--val-datasets`: the set the benches use to
choose, `@pure-half-val`), every candidate scored, and the share of FoVs whose first hit is in
the top k (`Metrics.py`), for each head AND for the order the retriever gave, so
the gain is read off the same FoVs. The checkpoint is the epoch that scores best
at `--select-k`. Weights: `WinEmbed/weights/<data>--<encoder>--<pooling>--<arch>[--<tag>]--
<best|last>.pt` under the results root (`weights_path`).

REAL PHOTOS (`--real-val <list>`, default `auto` = the list of the encoder's FM, '' = off; `RealPhotos.py`): beside the validation, every epoch, a list of real
photos is scored the same way (the slidewin row and each head, R@k, per group of the list), printed and sent to wandb under
`real-photo (observe only)`. OBSERVED ONLY: the checkpoint is chosen on the simulated validation (`selected`), the
real figures are in no checkpoint and nothing stops or is tuned on them.

RESUME. Every epoch's end writes the whole training state (`locascope.training.Resume`, `<out>/state/`); `--resume auto` continues from it, from the next epoch
(an epoch is not resumed in the middle), whenever the model architecture is the same; any other difference (flags, processes, seed, ...) is a WARNING `old -> new`
and the run goes on under the NEW settings as a fine-tune (the log and the next state say `resume` or `fine-tune`). The learning rate is `--embed-lr` x
`--lr-scale` of (processes x `--fovs-per-step` / `Steps.REF_FOVS_PER_STEP`).
'''
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
from locascope.paths import LOG_DIR, RESULT_DIR   # noqa: E402

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402

from locascope.core.slides.AccessDatasets import by_source, locate                          # noqa: E402
from locascope.host.cpu import CpuBudget                                        # noqa: E402
from locascope.cli.bench.BenchCommon import require_gpu_if_allocated                      # noqa: E402
from locascope.core.query_sim.FovSupply import add_fov_args, fov_from_args                     # noqa: E402
from locascope.core.networks.WinEmbedChoices import build_rerank                                # noqa: E402
from locascope.core.networks.Checkpoints import data_tag, save_rerank_checkpoint, weights_name   # noqa: E402
from locascope.core.stage2_retrieval import retriever_class                              # noqa: E402
from locascope.core.stage2_retrieval.Retriever import EncoderPool                        # noqa: E402
from locascope.core.stage2_retrieval.ArmSpec import ArmSpec, ArmSyntaxError, family_of, parse_arm, phase_configs   # noqa: E402

from locascope.training.WinEmbed.Embed import EmbedVisit, VisitPrep, embed_loss, embed_rank, fov_of, pool_report, prepare_visit, visit_of   # noqa: E402
from locascope.training.WinEmbed.Labels import LabelConfig                    # noqa: E402
from locascope.training.WinEmbed.Metrics import KS, recall_at                 # noqa: E402
from locascope.training.WinEmbed.Runtime import (all_sum, broadcast_parameters, dist_done, dist_init,   # noqa: E402
                                          gather_objects, plain_args, sync_gradients, wandb_finish,
                                          wandb_init, wandb_log)
from locascope.training.WinEmbed.Usage import UsageMeter, advice, usage_lines   # noqa: E402
from locascope.training.WinEmbed.Steps import first_phase_rank, grads_finite, idle_step, scaled_lr   # noqa: E402
from locascope.training import Resume                                             # noqa: E402
from locascope.training.WinEmbed.Visits import (FovResult, LevelDiskCache, MemoryFeatureStore,   # noqa: E402
                                        drawn_levels, fov_stream, precompute_levels, take_timers, tick)
from locascope.training.WinEmbed.RealPhotos import (DATASET, OBSERVE, RealPhoto, list_path, read_list,   # noqa: E402
                                                      real_stream)
from locascope.training.WinEmbed.real_val.make_list import REAL_VAL_LISTS, make_list, real_val_of   # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES                             # noqa: E402

ARCHS: Tuple[str, ...] = ('winembed',)

#: this process's rank, and the console (Slurm's log) when its own output goes to a file
RANK: int = 0
CONSOLE: Optional[Any] = None


def say(*parts: Any, console: bool = False, **kwargs: Any) -> None:
    """`print` to this process's output; with several processes that is its own file (`split_output`), and a line
    meant for the Slurm log too (`console`) is copied there by rank 0 only."""
    print(*parts, **kwargs)
    if console and RANK == 0 and CONSOLE is not None:
        print(*parts, file=CONSOLE, **kwargs)


def host_memory() -> str:
    """This process's resident memory and the node's shared-memory filesystem (what DataLoader workers pass tiles
    through, and where a `bus error` comes from when it is full), for the log line of a visit."""
    try:
        with open('/proc/self/status') as f:
            rss: float = next(int(line.split()[1]) for line in f if line.startswith('VmRSS:')) / 1e6
        shm = os.statvfs('/dev/shm')
        used: float = (shm.f_blocks - shm.f_bfree) * shm.f_frsize / 1e9
        return f'host RSS {rss:.1f} GB, node /dev/shm {used:.1f} of {shm.f_blocks * shm.f_frsize / 1e9:.0f} GB'
    except (OSError, StopIteration, ValueError):
        return 'host memory unknown'


# ── NOT ACTIVE (comments only) -- the fixes to try once job 592907's retry says which memory it is ──────────────────
# Job 592907 died at its 17th visit when rank 0 could not allocate 34 MB (numpy, in a photo thread) and a DataLoader
# worker said `bus error ... shm`, with MaxRSS only ~360 GB of 1600 GB a node. Three candidates, what shows each, and
# the change for it. Take off the `# ` when the log (host RSS and /dev/shm on every visit line) points at one.
#
# (1) /dev/shm full -- Job 596314 showed it: bus errors / "No space left on device" in 7 of 16 processes, though the
#     visit line's /dev/shm (sampled once a visit) read 11-52 GB; the peaks are while a level is being read. /dev/shm
#     is a node's own, so the first change is fewer processes on a node (4 nodes of 4 GPUs, 11 workers each: 44
#     readers a node, not 88); `--read-workers N` is there for fewer workers, and the 10-minute resource lines now
#     give the peak. If it is not enough: `--prefetch 1`, and blocks that go through a pipe instead (numpy in
#     `SlideReader`'s blocks, not tensors: no /dev/shm).
#
# (2) the job step has less memory than the job -- RSS and /dev/shm both small when it dies. In WinEmbed.sh the
#     step is `srun --ntasks=$NODES ...`; give it the node's memory:
#         # srun --mem=0 --ntasks=$NODES ...
#
# (3) too many memory maps (vm.max_map_count): allocations fail with free RAM. Log the count in `host_memory`:
#         # with open('/proc/self/maps') as f:
#         #     maps = sum(1 for _ in f)
#         # with open('/proc/sys/vm/max_map_count') as f:
#         #     limit = int(f.read())
#         # ... f', maps {maps} of {limit}'
#     and, if it is that, fewer threads per process: `OMP_NUM_THREADS=1` is already set; MALLOC_ARENA_MAX=2 in
#     WinEmbed.sh (glibc makes one arena, with its own maps, per thread).
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────


def split_output(job: str, rank: int) -> None:
    """With several processes, each writes its own log, `<log>/<job>.r<rank>`, and rank 0 keeps Slurm's log for
    the lines that say `console` (the settings, an epoch, the validation, the best epoch): the pieces are read
    one by one, or put together after (`WinEmbed.sh`). Rank 0's errors stay on the console; the others' go to
    their files (torchrun also reports which process failed)."""
    global CONSOLE
    path: str = os.path.join(LOG_DIR, f'{job}.r{rank}')
    CONSOLE = os.fdopen(os.dup(1), 'w', buffering=1)
    own = open(path, 'w', buffering=1)
    os.dup2(own.fileno(), 1)
    if rank > 0:
        os.dup2(own.fileno(), 2)


# ══════════════════════════════════════════════════════════════════════════════
#  arguments
# ══════════════════════════════════════════════════════════════════════════════

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--heads', nargs='+', choices=ARCHS, default=['winembed'])
    ap.add_argument('--encoder', default='uni2',
                    help='the encoder of the sliding-window retriever whose list the heads rerank, and of the '
                         'features they read: uni2 | gigapath | a CoAE encoder (`GigaCoAE+<arm>`, read by the sliding window like any encoder, with --pooling a '
                         'usage of the network; the winembed head only). The arm grammar (`ArmSpec.py`) refuses a '
                         'name it does not know')
    ap.add_argument('--pooling', default='cls_avg',
                    help='the pooling the encoder is read through (the heads read the same)')
    ap.add_argument('--k', type=int, default=500,
                    help='the candidates a list is trained on: the first K of the retriever\'s list')
    ap.add_argument('--train-datasets', nargs='+', default=['@pure-train'])
    ap.add_argument('--val-datasets', nargs='+', default=['@pure-half-val'])
    ap.add_argument('--n-train-wsi', type=int, default=0, help='slides of each dataset a training id draws from; 0 = all')
    ap.add_argument('--n-val-wsi', type=int, default=10, help='slides of each dataset a validation id draws from')
    # --fov, --max-ds, --sampler-*, --camera-*
    add_fov_args(ap)
    ap.add_argument('--fov-seed', type=int, default=1000, help='the training draws; the benches use 0')
    ap.add_argument('--new-fovs-each-epoch', action=argparse.BooleanOptionalAction, default=True,
                    help='draw other FoV positions (and photograph them with other camera draws) every epoch: the '
                         'seed is --fov-seed plus the epoch. Off: the same ~30 thousand FoVs every epoch')
    ap.add_argument('--val-fov-seed', type=int, default=0)
    ap.add_argument('--real-val', default='auto',
                    help='a list of real photos (`RealPhotos.LISTS/<name>.tsv`) scored every epoch beside the validation; one that is '
                         'not there yet is made first, once, by rank 0, from its recipe (`real_val/make_list.REAL_VAL_LISTS`). '
                         '\'auto\' = the list of the --encoder\'s FM (`make_list.REAL_VAL_OF_FM`). '
                         'OBSERVED ONLY: no checkpoint is chosen on them, nothing stops or is tuned on them; \'\' = off')
    ap.add_argument('--real-val-build-only', action='store_true',
                    help='make the list of --real-val (when it is not there) and stop: no training')
    ap.add_argument('--mask-cache-job', default='Masks', help='where the hest masks are')
    # data per visit
    ap.add_argument('--fov-per-visit', type=int, default=64)
    ap.add_argument('--val-fov-per-visit', type=int, default=16)
    ap.add_argument('--steps-per-visit', type=int, default=8)
    ap.add_argument('--fovs-per-step', type=int, default=16,
                    help='FoVs one process takes a step on (at most --fov-per-visit); with several processes the step is this times '
                         'their number. Runs to be compared with the earlier ones (8 x 16) keep --fovs-per-step 8 --steps-per-visit 16')
    ap.add_argument('--keep-levels', action=argparse.BooleanOptionalAction, default=True,
                    help='keep each slide\'s encoded levels on the host in fp16 (a slide is the same process\'s every '
                         'epoch), all of them read or encoded BEFORE the first epoch (`Visits.precompute_levels`). '
                         'Off: encode them every epoch, which is most of the time')
    ap.add_argument('--feature-cache-job', default='WinEmbed',
                    help='the disk cache the levels are read from and written to, `result/cache/<job>/` (fp16, named by '
                         'the retriever\'s config and checkpoint content: `Visits.LevelDiskCache`)')
    ap.add_argument('--prefetch', type=int, default=2,
                    help='visits made ahead of the training by a thread (0: none); each holds its level\'s '
                         'window grids on the GPU')
    ap.add_argument('--read-workers', type=int, default=0,
                    help='DataLoader workers each process reads a level\'s tiles with (0: all the CPUs it has, minus '
                         'one). They hand their blocks of tiles to the process through /dev/shm, a node\'s own, and '
                         'in job 596314 (8 processes a node, 11 workers each) 7 of 16 processes ran it out (bus '
                         'error / No space left on device, a level\'s read lost). Fewer processes a node '
                         '(--gpus-per-node 4) or fewer workers: fewer blocks in flight on a node')
    # labels
    ap.add_argument('--near-tiles', type=float, default=2.0,
                    help='a window at the right rotation that is not an answer and whose centre is within this '
                         'many tiles of the truth\'s is a near window (Labels.py): not a negative, and the truth '
                         'has to beat it by its soft target')
    ap.add_argument('--near-alpha', type=float, default=0.3, help='the soft target of a near window at distance 0')
    ap.add_argument('--near-sigma', type=float, default=1.0,
                    help='tiles; the soft target falls as exp(-d^2 / 2 sigma^2)')
    ap.add_argument('--loc-min-iou', type=float, default=0.1)
    # model
    ap.add_argument('--embed-dim', type=int, default=512)
    # loss
    ap.add_argument('--embed-temperature', type=float, default=0.05)
    # optimisation
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--embed-lr', type=float, default=1e-4, help='the learning rate for ONE process (see --lr-scale)')
    ap.add_argument('--lr-scale', choices=('none', 'sqrt', 'linear'), default='sqrt',
                    help='the step averages over processes x --fovs-per-step FoVs: the learning rates are '
                         'multiplied by sqrt(processes x --fovs-per-step / 8) (the usual rule for Adam), by that number, '
                         'or left as given (`Steps.scaled_lr`)')
    ap.add_argument('--resume', choices=('off', 'auto'), default='off',
                    help='auto: continue from the state the last finished epoch of the run of this name left (`locascope.training.Resume`, '
                         '<out>/state/), when there is one, whenever the model architecture is the same; any other difference is a WARNING '
                         '`old -> new` and the run goes on under the NEW settings as a fine-tune. off: start from nothing')
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--select-k', type=int, default=30, help='the checkpoint is the epoch best at R@k')
    # run
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', help="'auto': the GPU, or stop if the job was given one that does not work")
    ap.add_argument('--tag', default='', help='added to the weights\' names')
    ap.add_argument('--out', default=None, help='default <results>/WinEmbed')
    ap.add_argument('--max-visits', type=int, default=0, help='stop an epoch after N visits (a smoke run)')
    ap.add_argument('--dry-run', action='store_true', help='print the plan; open and write nothing')
    ap.add_argument('--usage-interval', type=float, default=20.0,
                    help='seconds between the samples of the GPU / CPU / memory / /dev/shm use each node reports '
                         'every epoch (0: not measured)')
    ap.add_argument('--wandb-project', default='winembed')
    ap.add_argument('--wandb-mode', default=os.environ.get('WANDB_MODE', 'online'))
    ap.add_argument('--run-name', default='')
    args: argparse.Namespace = ap.parse_args(argv)
    if args.select_k not in KS:
        ap.error(f'--select-k must be one of {KS}')
    try:
        retriever_arm(args.encoder, args.pooling)
        if args.real_val == 'auto':
            args.real_val = real_val_of(args.encoder)
    except (ArmSyntaxError, ValueError) as exc:
        ap.error(f'--encoder {args.encoder} --pooling {args.pooling}: {exc}')
    if args.real_val and not os.path.isfile(list_path(args.real_val)) and args.real_val not in REAL_VAL_LISTS:
        ap.error(f'--real-val {args.real_val}: no list {list_path(args.real_val)} and no recipe for it; recipes: {", ".join(sorted(REAL_VAL_LISTS))}')
    if args.real_val_build_only and not args.real_val:
        ap.error('--real-val-build-only needs --real-val <list name>')
    if family_of(args.encoder) is not None and set(args.heads) != {'winembed'}:
        ap.error(f'--encoder {args.encoder}: a learned encoder offers no level_features; the only head that trains on it is winembed')
    return args


def retriever_arm(encoder: str, pooling: str) -> ArmSpec:
    """The arm of the retriever whose list is reranked: the sliding window on this encoder and pooling (its baseline settings).
    The arm grammar is what refuses an encoder or a pooling it does not know (a CoAE encoder with no such usage)."""
    return parse_arm(f'{encoder}:SlidingWindow::{pooling}+mean')


def slides_of(datasets: Sequence[str], n: int) -> List[Tuple[str, str, str]]:
    """`(dataset, name, path)` of the slides each AccessDatasets id holds, by the
    dataset each comes from, the first `n` of each (`by_source`; 0 = all)."""
    out: List[Tuple[str, str, str]] = []
    for dataset_id in datasets:
        for source, names in by_source(dataset_id, n or None):
            out += [(source, name, str(locate(name, dataset=source).path)) for name in names]
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  one head in training
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class HeadRun:
    arch: str
    model: Optional[torch.nn.Module] = None
    opt: Optional[torch.optim.Optimizer] = None
    sched: Optional[Any] = None
    best: float = -1.0
    best_epoch: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)
    #: `(in_dim, n_tiles, shapes)` the model was built from, so a process that has not yet seen a sample can build
    #: the same one (`agree_models`)
    spec: Optional[Tuple[int, int, Tuple[Tuple[int, int], ...]]] = None
    #: the parameters are rank 0's (several processes train one model)
    synced: bool = False


@dataclass
class HeadsState(Resume.RunCore):
    '''The state of this trainer (`locascope.training.Resume`): for each head (its arch) `spec` (`HeadRun.spec`), `model`, `optimizer`, `scheduler` (their
    `state_dict`s), `best`, `best_epoch`.'''
    heads: Dict[str, Dict[str, Any]]


def ensure_model(run: HeadRun, args: argparse.Namespace, in_dim: int, n_tiles: int,
                 shapes: Sequence[Tuple[int, int]], device: Any) -> None:
    """Build the head (and its optimiser) the first time a sample of the right
    width is seen: the width is the encoder's, known once a level is encoded."""
    if run.model is not None:
        return
    run.spec = (int(in_dim), int(n_tiles), tuple((int(a), int(b)) for a, b in shapes))
    run.model = build_rerank('winembed', dict(in_dim=in_dim, dim=args.embed_dim,
                                              shapes=tuple(tuple(s) for s in shapes))).to(device)
    run.extra['shapes'] = [list(s) for s in shapes]
    lr: float = scaled_lr(args.embed_lr, args.lr_scale, args.world, args.fovs_per_step)
    run.opt = torch.optim.AdamW(run.model.parameters(), lr=lr, weight_decay=args.weight_decay, fused=(torch.device(device).type == 'cuda'))
    run.sched = torch.optim.lr_scheduler.CosineAnnealingLR(run.opt, T_max=max(args.epochs, 1))
    n_params: int = sum(p.numel() for p in run.model.parameters())
    say(f'  [{run.arch}] {n_params / 1e6:.2f}M parameters  lr {lr:.3g}  fovs/step {args.fovs_per_step} x {args.world} processes', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  several processes, one model (Runtime.py)
# ══════════════════════════════════════════════════════════════════════════════

def agree_models(runs: List[HeadRun], args: argparse.Namespace, device: Any) -> None:
    """Every process has every head's model, and it is rank 0's. A process that has not seen a sample yet
    builds the model from a process that has (`HeadRun.spec`); then all take rank 0's parameters, once. All
    processes call it, at the same points."""
    specs: List[List[Optional[Tuple]]] = gather_objects([r.spec for r in runs], args.world)
    for i, run in enumerate(runs):
        if run.model is None:
            spec: Optional[Tuple] = next((s[i] for s in specs if s[i] is not None), None)
            if spec is not None:
                ensure_model(run, args, spec[0], spec[1], spec[2], device)
        if run.model is not None and not run.synced:
            broadcast_parameters(run.model)
            run.synced = True


def idle_round(runs: List[HeadRun], args: argparse.Namespace) -> None:
    """The steps of one visit for a process that has none: it adds nothing and takes the same steps."""
    for run in runs:
        if run.model is None or run.opt is None:
            continue
        for _ in range(args.steps_per_visit):
            idle_step(run.model, run.opt, args.clip, lambda m: sync_gradients(m, False))


# ══════════════════════════════════════════════════════════════════════════════
#  the visits, made ahead of the training
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Visit:
    """A level of one slide and what its FoVs are for the heads: the level's window grids and FoVs for the
    embedding, and the sizes a model is built from (`ensure_model`)."""
    key: Tuple[str, int]
    embed: Optional[EmbedVisit] = None
    embed_spec: Optional[Tuple[int, int, List[Tuple[int, int]]]] = None   # (in_dim, n_tiles, shapes)

    def has_data(self) -> bool:
        return self.embed is not None and bool(self.embed.fovs)


def make_visits(stream: Iterator[FovResult], pooling: str, need_embed: bool) -> Iterator[Visit]:
    """The FoVs of `stream` (a level of a slide at a time) as visits that hold something to train on. A
    `FovResult` is only valid until the next is asked for, so each is turned into tensors at once."""
    current: Optional[Visit] = None
    for res in stream:
        key: Tuple[str, int] = (res.slide, res.level)
        if current is None or key != current.key:
            if current is not None and current.has_data():
                yield current
            current = Visit(key=key, embed=visit_of(res, pooling) if need_embed else None)
        if need_embed:
            qg: torch.Tensor = res.queries[0]
            current.embed_spec = (int(qg.shape[-1]), int(qg.shape[0] * qg.shape[1]),
                                  [(int(qg.shape[0]), int(qg.shape[1])), (int(qg.shape[1]), int(qg.shape[0]))])
            assert current.embed is not None
            current.embed.fovs.append(fov_of(res))
    if current is not None and current.has_data():
        yield current


def prefetch(items: Iterator[Visit], depth: int, device: Any) -> Iterator[Visit]:
    """`items`, made by a thread that stays up to `depth` ahead of whoever iterates (depth 0: no thread). An
    exception in the thread is raised where the iterating is; stopping early stops the thread."""
    if depth <= 0:
        yield from items
        return
    channel: 'queue.Queue[Any]' = queue.Queue(maxsize=depth)
    stop: threading.Event = threading.Event()
    done: object = object()

    def put(item: Any) -> bool:
        while not stop.is_set():
            try:
                channel.put(item, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def work() -> None:
        try:
            target: torch.device = torch.device(device)
            if target.type == 'cuda':                  # a new thread starts on card 0: the process's card, indexed or not
                torch.cuda.set_device(target.index or 0)
            for item in items:
                if not put(item):
                    return
            put(done)
        except BaseException as exc:                                          # noqa: BLE001
            put(exc)

    thread: threading.Thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            item: Any = channel.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


# ══════════════════════════════════════════════════════════════════════════════
#  training and validation
# ══════════════════════════════════════════════════════════════════════════════

def train_visit(runs: List[HeadRun], embed: Optional[EmbedVisit],
                args: argparse.Namespace, rng: np.random.Generator,
                label_cfg: LabelConfig, visit_no: int) -> Dict[str, float]:
    """`--steps-per-visit` steps of every head on one visit's FoVs. The visit's labels are made once (`prepare_visit`); a step is one forward for all the FoVs it
    picks (`embed_loss`), one check that the loss and the gradients are finite, and no other synchronisation with the host; the visit's mean loss is read once."""
    logs: Dict[str, float] = {}
    sync: Optional[Callable[[torch.nn.Module], None]] = (
        (lambda m: sync_gradients(m, True)) if args.world > 1 else None)
    pool: int = len(embed.fovs) if embed is not None else 0
    prep: Optional[VisitPrep] = None
    if pool:
        assert embed is not None
        t0: float = time.perf_counter()
        prep = prepare_visit(embed, label_cfg)
        tick('step_prepare', time.perf_counter() - t0)
    for run in runs:
        assert run.model is not None and run.opt is not None
        if prep is None:
            # nothing for this head on this visit: with other processes it still takes its steps, with no vote
            for _ in range(args.steps_per_visit if args.world > 1 else 0):
                idle_step(run.model, run.opt, args.clip, lambda m: sync_gradients(m, False))
            continue
        assert embed is not None
        losses: List[torch.Tensor] = []
        for step in range(args.steps_per_visit):
            t0 = time.perf_counter()
            pick: np.ndarray = rng.choice(pool, size=min(args.fovs_per_step, pool), replace=False)
            picks: List[int] = [int(i) for i in pick]
            tick('step_draw', time.perf_counter() - t0)
            t0 = time.perf_counter()
            run.model.train()
            run.opt.zero_grad(set_to_none=True)
            # fp32 throughout (no autocast): the same arithmetic as the inference (`WindowEmbeddings.embed`)
            loss: torch.Tensor
            pools: StepPools
            loss, pools = embed_loss(run.model, prep, picks, args.embed_temperature)
            tick('step_forward', time.perf_counter() - t0)
            t0 = time.perf_counter()
            loss.float().backward()
            if not grads_finite(run.model, loss):                      # one synchronisation; before the sync of the gradients, so a bad one is not handed to the others
                where: str = (f'rank {args.rank} slide {embed.fovs[0].slide} L{embed.fovs[0].level} visit {visit_no} step {step + 1} '
                              f'FoVs {[int(embed.fovs[i].index) for i in picks]} of {pool}')
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'non-finite loss at {where}\n{pool_report(pools, args.embed_temperature)}')
                bad: List[str] = []
                largest: Tuple[float, str] = (0.0, '-')
                for pname, p in run.model.named_parameters():
                    if p.grad is None:
                        continue
                    if bool(torch.isfinite(p.grad).all()):
                        largest = max(largest, (float(p.grad.norm()), pname))
                    else:
                        bad.append(f'{pname} (nan {int(torch.isnan(p.grad).sum())}, inf {int(torch.isinf(p.grad).sum())})')
                if bad:
                    raise FloatingPointError(f'non-finite grad of {", ".join(bad)}; largest finite grad norm {largest[0]:.4g} of {largest[1]} '
                                             f'(loss {float(loss.detach()):.4g}) at {where}\n{pool_report(pools, args.embed_temperature)}')
            tick('step_backward', time.perf_counter() - t0)
            t0 = time.perf_counter()
            if sync is not None:
                sync(run.model)
            tick('step_sync', time.perf_counter() - t0)
            t0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(run.model.parameters(), args.clip)
            run.opt.step()
            tick('step_update', time.perf_counter() - t0)
            tick('steps_n', 1.0)
            losses.append(loss.detach())
        logs[f'{run.arch}/loss'] = float(torch.stack(losses).mean())      # one synchronisation a visit
    return logs


def run_epoch(epoch: int, runs: List[HeadRun], slides: List[Tuple[str, str, str]], args: argparse.Namespace,
              make_retriever: Any, fov: Any, label_cfg: LabelConfig, pooling: str, device: Any,
              rng: np.random.Generator, workers: int) -> Dict[str, float]:
    """One pass over the training slides, a visit at a time."""
    need_embed: bool = any(r.arch == 'winembed' for r in runs)
    sums: Dict[str, List[float]] = {}
    visits_done: int = 0
    # the visits are made by a thread that runs ahead of the training (encoding a level is minutes, a visit's
    # steps are seconds), so with several processes a step waits for the slowest one's SUM of encodings, not
    # for the slowest encoding of every visit
    stream = fov_stream(slides, make_retriever, fov, args.mask_cache_job, device, label_cfg,
                        args.fov_per_visit, args.fov_seed, epoch, workers=workers, topk=args.k,
                        say=lambda text: say('  ' + text))
    visits: Iterator[Visit] = iter(prefetch(make_visits(stream, pooling, need_embed), args.prefetch, device))
    while True:
        t0: float = time.perf_counter()
        visit: Optional[Visit] = next(visits, None)
        tick('wait_for_a_visit', time.perf_counter() - t0)
        if visit is None:
            break
        for run in runs:                         # the model is built from the first sample it sees
            if run.arch == 'winembed' and visit.embed_spec is not None:
                ensure_model(run, args, visit.embed_spec[0], visit.embed_spec[1], visit.embed_spec[2], device)
        t0 = time.perf_counter()
        if args.world > 1:
            agree_models(runs, args, device)
            all_sum(1.0, device)                 # this process has a visit: the rounds are counted by all of them
        tick('wait_for_the_others', time.perf_counter() - t0)
        t0 = time.perf_counter()
        logs: Dict[str, float] = train_visit(runs, visit.embed, args, rng, label_cfg, visits_done + 1)
        tick('train_steps', time.perf_counter() - t0)
        for k, v in logs.items():
            sums.setdefault(k, []).append(v)
        visits_done += 1
        say(f'  visit {visits_done:4d}  {visit.key[0]} L{visit.key[1]}'
              f'  {("  ".join(f"{k} {v:.3f}" for k, v in logs.items() if k.endswith("/loss")))}'
              f'  ({time.perf_counter() - t0:.1f} s'
              + (f', GPU peak so far {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB'
                 if torch.device(device).type == 'cuda' else '') + f', {host_memory()})', flush=True)
        if args.max_visits and visits_done >= args.max_visits:
            break
    while args.world > 1:
        # out of slides: take the others' steps, with no vote, until every process is
        t0 = time.perf_counter()
        agree_models(runs, args, device)
        if all_sum(0.0, device) == 0.0:
            break
        idle_round(runs, args)
        tick('wait_for_the_others', time.perf_counter() - t0)
    return {k: float(np.mean(v)) for k, v in sums.items()}


def timing_line(who: str, wall: float, timers: Dict[str, float]) -> str:
    """Where `wall` seconds went (this process), from the timers: what making the visits took (the thread that
    makes them runs beside the training), and what the training waited for."""
    t = lambda name: timers.get(name, 0.0)                                           # noqa: E731
    tiles: float = t('level_tiles')
    encode: str = (f'{t("level_encode"):.0f} s for {tiles / 1e6:.2f}M tiles ({tiles / max(t("level_encode"), 1e-9):.0f}/s)'
                   if tiles else 'none')
    return (f'  time {who}: {wall:.0f} s | making visits: levels encoded/read back {encode}; first photo waits '
            f'{t("photo_wait"):.0f} s; search {t("retrieve") - t("level_encode"):.0f} s (encode queries {t("search_encode_queries"):.0f}, '
            f'query cells {t("search_query_cells"):.0f}, scores {t("search_scores"):.0f}, read {t("search_read"):.0f}, rank {t("search_rank"):.0f}); slides opened+masks '
            f'{t("open_and_mask"):.0f} s; FoV draw {t("draw_positions"):.0f} s; twin scans {t("also"):.0f} thread-s | '
            f'training: waited for a visit {t("wait_for_a_visit"):.0f} s, for the others {t("wait_for_the_others"):.0f} s, '
            f'steps {t("train_steps"):.0f} s')


def steps_line(who: str, timers: Dict[str, float]) -> str:
    """Where the training steps' time went (this process), from the timers: `  steps <who>: <n> steps | prepare .. s, draw .. s, ...`, the parts the
    timers hold. It is the time to ISSUE the work: the GPU's own lands at the next synchronisation."""
    names: Tuple[Tuple[str, str], ...] = (('step_prepare', 'prepare'), ('step_draw', 'draw'), ('step_forward', 'forward'), ('step_backward', 'backward'),
                                          ('step_sync', 'sync'), ('step_update', 'update'))
    parts: str = ', '.join(f'{label} {timers[key]:.0f} s' for key, label in names if key in timers)
    return (f'  steps {who}: {int(timers.get("steps_n", 0.0))} steps | {parts} '
            f'(the time to issue the work: the GPU\'s own lands at the next synchronisation)')


SELECTS: str = 'val'                            # the ONE set a checkpoint is chosen on, and the only one written into it
SLIDEWIN_ROW: str = 'slidewin'                  # THE row name of the retriever's own order (the same feature's slidewin); a head's row is its arch
STAGE2_TITLE: str = 'stage 2, by method'        # THE heading of every table: each row is a stage 2 retriever, not a phase of one


def kept_stream(make: Callable[[], Iterator[FovResult]]) -> Callable[[], Iterator[FovResult]]:
    """`make` run once: the first pass hands its FoVs on as they come and keeps them; every later pass is the kept list.
    A pass that did not run to its end keeps nothing (the next one makes them again). A `FovResult` holds its own level
    features and query features, so it stays valid after the stream moved on."""
    held: List[FovResult] = []
    state: Dict[str, bool] = {'done': False}

    def stream() -> Iterator[FovResult]:
        if state['done']:
            yield from held
            return
        got: List[FovResult] = []
        for res in make():
            got.append(res)
            yield res
        held.extend(got)
        state['done'] = True
    return stream


@dataclass(frozen=True)
class ValSet:
    """A set of FoVs scored every epoch: the simulated validation, or a list of real photos (observed only). Its FoVs do
    not change from one epoch to the next (the seed is fixed, the encoder frozen): with `keep` they are made in the first
    epoch and every later epoch only scores them again."""
    title: str                                  # heads its rows in the log
    prefix: str                                 # wandb: '<prefix>/<name>/<key>'
    stream: Callable[[], Iterator[FovResult]]   # this process's share; made anew every epoch unless `keep`
    group: Callable[[FovResult], str]           # '' or a group's name: a row is '<group>/<name>'
    keep: bool = True                           # the FoVs of the first pass are kept (device memory: their level and query features)

    def __post_init__(self) -> None:
        if self.keep:
            object.__setattr__(self, 'stream', kept_stream(self.stream))


@torch.no_grad()
def score(runs: List[HeadRun], vs: ValSet, args: argparse.Namespace, pooling: str,
          label_cfg: LabelConfig) -> Dict[str, Dict[str, float]]:
    """`{row: recall figures}` for the retriever's own order (`SLIDEWIN_ROW`) and each head, on the FoVs of `vs`, a row
    per group the set has (`<group>/<name>`): `R@k` for every k, `ceiling`, `n`."""
    ranks: Dict[str, List[float]] = defaultdict(list)
    embed_state: Dict[str, Any] = {}
    for res in vs.stream():
        g: str = vs.group(res)
        row: Callable[[str], str] = lambda name: f'{g}/{name}' if g else name            # noqa: E731
        ranks[row(SLIDEWIN_ROW)].append(first_phase_rank(res))
        for run in runs:
            if run.model is None:
                continue
            ranks[row(run.arch)].append(embed_rank(run.model, res, pooling, label_cfg, embed_state))
    if args.world > 1:                                    # the slides were shared out: every FoV counts once
        parts: List[Dict[str, List[float]]] = gather_objects(dict(ranks), args.world)
        ranks = defaultdict(list, {name: [r for part in parts for r in part.get(name, [])]
                                   for name in sorted({n for part in parts for n in part})})
    return {name: recall_at(r) for name, r in sorted(ranks.items()) if r}


def selected(figures_of: Mapping[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """The figures a checkpoint is chosen on and that are written into it: the simulated validation's, whatever else was scored."""
    return figures_of[SELECTS]


def figure_metrics(val_sets: Mapping[str, ValSet], figures_of: Mapping[str, Dict[str, Dict[str, float]]]) -> Dict[str, float]:
    """The wandb metrics of every set scored: `<prefix>/<row>/<key>`."""
    return {f'{val_sets[key].prefix}/{name}/{k}': v
            for key, figs in figures_of.items() for name, f in figs.items() for k, v in f.items()}


def weights_path(args: argparse.Namespace, encoder: str, pooling: str, arch: str, which: str) -> str:
    """`<out>/weights/<data>--<encoder>--<pooling>--<arch>[--<tag>]--<best|last>.pt`
    (`Checkpoints.weights_name`), the data the training slides' ids (`data_tag`)."""
    out: str = args.out or os.path.join(RESULT_DIR, 'WinEmbed')
    return os.path.join(out, 'weights', weights_name(data_tag(args.train_datasets), encoder, pooling, arch,
                                                    *([args.tag] if args.tag else []), which))


def retriever_maker(args: argparse.Namespace, retr_cfg: Any, device: Any, workers: int, slide_paths: Dict[str, str],
                    stores: Dict[str, MemoryFeatureStore]) -> Callable[[str], Any]:
    """`make_retriever(slide)`: a fresh retriever of `retr_cfg` for the slide named `slide` (its path in `slide_paths`). With
    `--keep-levels` it reads and writes the slide's `MemoryFeatureStore` (made on first use and kept in `stores`, over the disk cache
    `--feature-cache-job`), so the levels are encoded once; `workers` is the CPU budget's, used when `--read-workers` is 0.
    Every retriever of the process reads through ONE `EncoderPool`: the encoder is built once, not once per slide."""
    encoders: EncoderPool = EncoderPool(device, False)

    def make_retriever(slide: str) -> Any:
        if args.keep_levels and slide not in stores:
            stores[slide] = MemoryFeatureStore(
                LevelDiskCache(args.feature_cache_job, slide_paths[slide], retr_cfg, MASK_RECIPES['hest']), slide)
        store: Optional[MemoryFeatureStore] = stores[slide] if args.keep_levels else None
        return retriever_class(retr_cfg)(retr_cfg, device, encoders=encoders, read_workers=args.read_workers or workers,
                                         feature_store=store)
    return make_retriever


def main() -> int:
    global RANK
    RANK = int(os.environ.get('RANK', '0'))        # torchrun's, known before the process group is joined
    args: argparse.Namespace = parse_args()
    rank, world, local = dist_init()
    args.rank, args.world = rank, world
    if world > 1:
        split_output(os.environ.get('SLURM_JOB_NAME', 'WinEmbed'), rank)
    fov = fov_from_args(args)
    fov = replace(fov, sampler=replace(fov.sampler, seed=args.fov_seed))
    val_fov = replace(fov, sampler=replace(fov.sampler, seed=args.val_fov_seed))
    label_cfg: LabelConfig = LabelConfig(near_tiles=args.near_tiles, near_alpha=args.near_alpha,
                                         near_sigma=args.near_sigma, loc_min_iou=args.loc_min_iou)
    encoder: str = args.encoder
    pooling: str = args.pooling
    # the retriever whose list is reranked: the sliding window's baseline settings on this encoder and pooling, as the arm
    # grammar makes them (no recipe to register for an encoder and pooling that is asked for)
    retr_cfg: Any = phase_configs(retriever_arm(encoder, pooling), raw_topk=1000, min_sep_tiles=1.0)[0]
    train_slides: List[Tuple[str, str, str]] = slides_of(args.train_datasets, args.n_train_wsi)
    val_slides: List[Tuple[str, str, str]] = slides_of(args.val_datasets, args.n_val_wsi)
    say(f'heads      : {" ".join(args.heads)}   retriever {encoder} (K={args.k}, pooling {pooling})', console=True)
    say(f'train      : {len(train_slides)} slides of {" ".join(args.train_datasets)}   '
        f'{args.fov_per_visit} FoVs a visit, {args.steps_per_visit} steps of {args.fovs_per_step}', console=True)
    say(f'val        : {len(val_slides)} slides of {" ".join(args.val_datasets)}   '
        f'{args.val_fov_per_visit} FoVs a visit', console=True)
    say(f'real-val   : {args.real_val or "off"}' + (f'   {list_path(args.real_val)}   ({OBSERVE})' if args.real_val else ''),
        console=True)
    if args.dry_run:
        say('dry run: nothing opened, nothing written', console=True)
        return 0
    if args.real_val:
        # the list is made once, by rank 0, before anything reads it; one that is already there is read as it is, never made again
        if rank == 0:
            if os.path.isfile(list_path(args.real_val)):
                say(f'real-val   : list exists, read as it is: {list_path(args.real_val)}', console=True)
            else:
                say(f'real-val   : list is not there, making it: {list_path(args.real_val)}', console=True, flush=True)
                make_list(args.real_val)
        if world > 1:
            torch.distributed.barrier(device_ids=[local] if torch.cuda.is_available() else None)
    if args.real_val_build_only:
        say('real-val   : build only, no training', console=True)
        dist_done()
        return 0

    torch.manual_seed(args.seed)                  # the same on every process: the same first weights
    rng: np.random.Generator = np.random.default_rng(args.seed + 1000 * rank)   # this process's choices
    cuda: str = f'cuda:{local}' if world > 1 else 'cuda'
    device: torch.device = torch.device((cuda if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    require_gpu_if_allocated(device, args.device)
    args.device = str(device)                     # the rest reads the resolved name
    # the CPUs are a node's: shared by the processes ON the node (torchrun's LOCAL_WORLD_SIZE)
    budget = CpuBudget.for_job(processes=int(os.environ.get('LOCAL_WORLD_SIZE', world))).apply()
    say(f'device     : {device}   rank {rank} of {world}   {budget.line()}', console=True, flush=True)
    # one meter per node (its first process): the counters of the node's GPUs, the CPUs of the job and its memory
    # and, every 10 minutes, the figures of those minutes in this process's log (a long first epoch, or a crash in
    # it, is seen without waiting for the epoch's end)
    def show_usage(s: Dict[str, Any]) -> None:
        say('  resource use, the last 10 min:')
        for line in usage_lines(s):
            say(line, flush=True)

    meter: Optional[UsageMeter] = (UsageMeter(args.usage_interval, 600.0, show_usage).start()
                                   if args.usage_interval > 0 and local == 0 else None)
    # A slide's levels are all read from the disk cache or encoded BEFORE the first epoch (`precompute_levels`, below) and
    # kept on the host in fp16 (`MemoryFeatureStore`), so every visit finds them: the slides are the same process's every
    # epoch, each process holding and writing only its own. `--no-keep-levels` encodes them again each time.
    stores: Dict[str, MemoryFeatureStore] = {}
    slide_paths: Dict[str, str] = {name: path for _, name, path in train_slides + val_slides}

    make_retriever: Callable[[str], Any] = retriever_maker(args, retr_cfg, device, budget.workers, slide_paths, stores)

    # the slides this process trains on, every epoch: every `world`-th of the list by name
    my_slides: List[Tuple[str, str, str]] = sorted(train_slides, key=lambda s: s[1])[rank::world]
    runs: List[HeadRun] = [HeadRun(arch=a) for a in args.heads]
    # the sets scored every epoch; the checkpoint is chosen on `SELECTS` alone (`selected`), the rest is observed
    val_sets: Dict[str, ValSet] = {SELECTS: ValSet(
        f'validation: {STAGE2_TITLE} (the share of FoVs whose first hit is in the top k)', 'val',
        lambda: fov_stream(val_slides[rank::world], make_retriever, val_fov, args.mask_cache_job, device, label_cfg,
                           args.val_fov_per_visit, args.val_fov_seed, 0, workers=budget.workers, topk=args.k,
                           say=lambda text: say('  val ' + text)),
        lambda res: '')}
    real_photos: List[RealPhoto] = read_list(args.real_val) if args.real_val else []
    real_slides: List[str] = []
    my_real: List[RealPhoto] = []
    if real_photos:                                 # the one condition; everything after walks `val_sets`
        group_of: Dict[Tuple[str, int], str] = {(p.slide, p.index): p.group for p in real_photos}
        real_slides = sorted({p.slide for p in real_photos})[rank::world]     # a slide is one process's
        my_real = [p for p in real_photos if p.slide in real_slides]
        slide_paths.update({s: str(locate(s, dataset=DATASET).path) for s in real_slides})
        val_sets['real'] = ValSet(
            f'{OBSERVE}: {STAGE2_TITLE}, list {args.real_val}, {len(real_photos)} photos; found = found by the gigapath winembed, '
            'missed = missed by it and found by another arm; chosen by those results, never selected on', OBSERVE,
            lambda: real_stream(my_real, make_retriever, args.mask_cache_job, device, label_cfg, budget.workers,
                                lambda text: say('  real ' + text), args.k),
            lambda res: group_of[(res.slide, res.index)])
        say('real-val   : ' + ', '.join(f'{g} {n}' for g, n in sorted(Counter(group_of.values()).items()))
            + f' photos of {len({p.slide for p in real_photos})} slides', console=True)
    # one wandb run per arm: a formal run first deletes the earlier runs of its name (not one still running); a smoke
    # run (stopped after a few visits) has a name of its own and deletes nothing
    # RESUME (`locascope.training.Resume`): the state the last finished epoch left. The model architecture must be the same (the only error); any other
    # difference is a warning `old -> new` and the run goes on under the NEW settings, as a fine-tune of the saved models
    code: str = '+'.join(args.heads)                                     # what this trainer's run is: the heads it trains
    state_path: str = Resume.state_file(weights_path(args, encoder, pooling, code, 'resume'))
    saved: Optional[HeadsState] = Resume.load(state_path, HeadsState) if args.resume == 'auto' and os.path.isfile(state_path) else None
    if saved is not None and saved.epoch_done >= args.epochs:
        say(f'resume     : {state_path} is a finished run ({saved.epoch_done} epochs); starting again (the file is overwritten at the next epoch)', console=True)
        saved = None
    first_epoch: int = 0
    how: str = 'fresh'                                                   # how this run began, written into the states it saves
    if saved is not None:
        for run in runs:                                                 # the model is built from the saved spec now (it is built at its first visit otherwise)
            if run.arch not in saved.heads:
                raise ValueError(f'the saved state has no head {run.arch}: it holds {sorted(saved.heads)} (a different model architecture)')
            spec: Tuple[Any, ...] = saved.heads[run.arch]['spec']
            ensure_model(run, args, spec[0], spec[1], spec[2], device)
        report: Resume.ResumeReport = Resume.compare_run(
            saved, world, code, plain_args(args), {a: h['model'] for a, h in saved.heads.items()},
            {run.arch: run.model.state_dict() for run in runs if run.model is not None})
        for run in runs:
            assert run.model is not None and run.opt is not None and run.sched is not None
            head: Dict[str, Any] = saved.heads[run.arch]
            run.model.load_state_dict(head['model'])
            note: Optional[str] = Resume.restore_optimizer(run.opt, run.sched, head['optimizer'], head['scheduler'])
            if note is not None:
                report.warn(f'[{run.arch}] {note}')
            run.best, run.best_epoch = head['best'], head['best_epoch']
        if report.keep_rng:
            Resume.restore_rng(rng, saved.rng[rank], device)
        first_epoch, how = saved.epoch_done, report.kind
        for line in report.lines(state_path, first_epoch, args.epochs):
            say(line, console=True)
        say(f'resume     : this state was written by a run that began as: {saved.how}', console=True)
    arm_name: str = (args.run_name or '-'.join([encoder, *args.heads] + ([args.tag] if args.tag else []))) \
        + ('-smoke' if args.max_visits else '')
    wb = (wandb_init(args.wandb_project, args.wandb_mode, arm_name, config=plain_args(args), run_id=None if saved is None else saved.wandb_id,
                     replace_previous=(not args.max_visits) and saved is None) if rank == 0 else None)
    started: float = time.perf_counter()
    if args.keep_levels:
        # Every level of this process's slides -- training, validation, real photos -- is read from the disk cache or
        # encoded and written to it, ONCE, before the first epoch; the visits only read the host store. The levels are
        # those the FoV draw of epoch 0 (and the validation's, and the real photos') puts a FoV at: a level another
        # epoch's draw adds is read or encoded at its visit and kept the same way.
        say('\n======== precompute: every level of this process\'s slides, before epoch 1 ========', console=True, flush=True)
        done: Tuple[int, int] = (0, 0)
        for title, part, levels_of in (
                ('train', my_slides, lambda name, reader, mask: drawn_levels(reader, fov, mask)),
                ('val', val_slides[rank::world], lambda name, reader, mask: drawn_levels(reader, val_fov, mask)),
                ('real', [(DATASET, s, slide_paths[s]) for s in real_slides],
                 lambda name, reader, mask: [p.level for p in my_real if p.slide == name])):
            say(f'-- precompute {title}: {len(part)} slides', flush=True)
            got: Tuple[int, int] = precompute_levels(part, make_retriever, args.mask_cache_job, device, levels_of, say)
            done = (done[0] + got[0], done[1] + got[1])
        mine_gb: List[float] = [sum(s.nbytes() for s in stores.values()) / 1e9,
                                sum(s.disk_bytes for s in stores.values()) / 1e9]
        say(f'precompute done in {(time.perf_counter() - started) / 60:.1f} min: {done[0]} levels read from the cache, '
            f'{done[1]} newly encoded; {mine_gb[0]:.1f} GB in memory, {mine_gb[1]:.1f} GB of cache files; '
            f'{host_memory()}', console=True, flush=True)
        if world > 1:
            every: List[List[float]] = gather_objects(mine_gb + [float(done[0]), float(done[1])], world)
            say(f'precompute, all {world} processes: {sum(e[0] for e in every):.1f} GB in memory, '
                f'{sum(e[1] for e in every):.1f} GB of cache files under {os.path.join(RESULT_DIR, "cache", args.feature_cache_job)}, '
                f'{sum(e[2] for e in every):.0f} levels read from the cache, {sum(e[3] for e in every):.0f} newly encoded',
                console=True, flush=True)
    for epoch in range(first_epoch, args.epochs):
        say(f'\n======== epoch {epoch + 1}/{args.epochs} ========', console=True, flush=True)
        epoch_started: float = time.perf_counter()
        # this process's slides, in a new order each epoch
        mine: List[Tuple[str, str, str]] = [my_slides[i] for i in
                                            np.random.default_rng([args.seed, epoch, rank]).permutation(len(my_slides))]
        # new FoV positions and photos every epoch (the draw's and the camera's seed move with it), so a long run
        # sees many more than the ~30 thousand one draw holds
        fov_epoch = replace(fov, sampler=replace(fov.sampler, seed=args.fov_seed + epoch)) if args.new_fovs_each_epoch else fov
        losses: Dict[str, float] = run_epoch(epoch, runs, mine, args, make_retriever,
                                             fov_epoch, label_cfg, pooling, device, rng, budget.workers)
        timers: Dict[str, float] = take_timers()
        say(timing_line(f'rank {rank}, training', time.perf_counter() - epoch_started, timers), console=True)
        say(steps_line(f'rank {rank}', timers), console=True)
        for run in runs:
            if run.sched is not None:
                run.sched.step()
        figures_of: Dict[str, Dict[str, Dict[str, float]]] = {}
        for key, vs in val_sets.items():
            val_started: float = time.perf_counter()
            figures_of[key] = score(runs, vs, args, pooling, label_cfg)
            say(timing_line(f'rank {rank}, {vs.prefix}', time.perf_counter() - val_started, take_timers()), console=True)
        say(f'  levels kept on the host: {sum(s.nbytes() for s in stores.values()) / 1e9:.1f} GB '
            f'({sum(s.hits for s in stores.values())} read back, {sum(s.misses for s in stores.values())} encoded)')
        metrics: Dict[str, float] = dict(losses)
        # what the GPUs, CPUs and memory of every node were used for since the last epoch's report
        usage: List[Optional[Dict[str, Any]]] = gather_objects(meter.summary() if meter is not None else None, world) \
            if world > 1 else [meter.summary() if meter is not None else None]
        say('  resource use this epoch (training + validation)', console=True)
        for node in (u for u in usage if u is not None):
            for line in usage_lines(node):
                say(line, console=True)
            for hint in advice(node):
                say(f'      -> {hint}', console=True)
            if node['gpus']:
                metrics[f'usage/{node["host"]}/gpu_busy'] = sum(v['util_mean'] for v in node['gpus'].values()) / len(node['gpus'])
            metrics[f'usage/{node["host"]}/cpu_busy'] = node['cpu_mean']
            metrics[f'usage/{node["host"]}/mem_peak_gb'] = node['mem_peak']
            metrics[f'usage/{node["host"]}/shm_peak_gb'] = node['shm_peak']
        for key, vs in val_sets.items():
            say('  ' + vs.title, console=True)
            for name, f in figures_of[key].items():
                say(f'    {name:18s} ' + '  '.join(f'R@{k} {f[f"R@{k}"]:.3f}' for k in KS)
                    + f'   ceiling {f["ceiling"]:.3f}  n {f["n"]}', console=True)
        metrics.update(figure_metrics(val_sets, figures_of))
        figures: Dict[str, Dict[str, float]] = selected(figures_of)        # from here to wandb_log nothing reads `figures_of`
        for run in runs:
            if run.arch not in figures or run.model is None:
                continue
            chosen: float = figures[run.arch][f'R@{args.select_k}']
            for which in (('last',) + (('best',) if chosen > run.best else ())) if rank == 0 else ():
                save_rerank_checkpoint(
                    weights_path(args, encoder, pooling, run.arch, which), model=run.model, arch=run.arch,
                    pooling=pooling, encoder=encoder, epoch=epoch + 1, val=figures[run.arch],
                    run_args=plain_args(args), extra=run.extra,
                    optimizer_state=run.opt.state_dict() if run.opt is not None else None)
            if chosen > run.best:
                run.best, run.best_epoch = chosen, epoch + 1
                say(f'    [{run.arch}] new best R@{args.select_k} {chosen:.3f} -> '
                    f'{weights_path(args, encoder, pooling, run.arch, "best")}', console=True, flush=True)
        wandb_log(wb, epoch + 1, metrics)
        mine_rng: Dict[str, Any] = Resume.rng_state(rng, device)
        rngs: List[Dict[str, Any]] = gather_objects(mine_rng, world) if world > 1 else [mine_rng]          # every process calls it
        if rank == 0:
            Resume.save(state_path, HeadsState(
                epoch_done=epoch + 1, rng=rngs, world=world, code=code, args=plain_args(args), wandb_id=getattr(wb, 'id', None), how=how,
                heads={run.arch: dict(spec=run.spec, model=run.model.state_dict(), optimizer=run.opt.state_dict() if run.opt is not None else None,
                                      scheduler=run.sched.state_dict() if run.sched is not None else None, best=run.best, best_epoch=run.best_epoch)
                       for run in runs if run.model is not None}))
    wandb_finish(wb)
    if meter is not None:
        meter.stop()
    say(f'\ndone in {(time.perf_counter() - started) / 60:.1f} min   '
        + '  '.join(f'{r.arch} best R@{args.select_k} {r.best:.3f} (epoch {r.best_epoch})' for r in runs),
        console=True)
    dist_done()
    return 0


def run() -> int:
    """`main`, and with several processes an error ends THIS process at once. A process that raises is not over
    until its interpreter has shut down, and that waits on the process group the others are inside of: the
    others, held up in a collective for the dead one, are found out by the NCCL watchdog ten minutes later
    (job 592907 lost the real error to a timeout that hid it). `os._exit` is what torchrun can see at once, and
    it then ends the others."""
    try:
        return main()
    except Exception:                                                          # noqa: BLE001
        if int(os.environ.get('WORLD_SIZE', '1')) <= 1:
            raise
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    sys.exit(run())
