#!/usr/bin/env python3
'''Is the encoder's attention used, and does the descriptor depend on the tiles' arrangement? Inference-only probes of trained WinViT checkpoints.

    python -m locascope.training.WinViT.Diagnose --encoder Uni2CoAE+xP2 --pooling cls --ckpts <a--best.pt> <b--best.pt> ... --out-dir result/<job>
    python -m locascope.training.WinViT.Diagnose --encoder Uni2CoAE+xP2 --pooling cls --ckpts <the same list> --out-dir result/<job> --merge --shard-count N

ONE tool, pluggable probes (`PROBES`, a `Probe` strategy each): the FoVs are the trainer's validation (`train.make_validation`: the same slides, recipes, seed and
`--val-fov-per-visit` as the epoch's validation), made once, and every probe reads every FoV with every checkpoint of the list. The perturbations are seeded by the
FoV (`fov_seed`), so every checkpoint sees the same ones. `--shard-index I --shard-count N` takes the checkpoints `I, I + N, ...` of the list (one process a GPU,
`deploy/slurm/WinViT/WinViTDiag.sh`); each shard writes `topodiag.part<I>.tsv`, and `--merge` puts the parts together into `topodiag.tsv` and prints a table a probe.

THE PROBES (rows `checkpoint, probe, key, value`; the checkpoint is named by its mechanism code, the start `anc1024` is `Wa`):
  gamma          per block: mean |gamma1|, |gamma2| (the LayerScales), and on the validation queries the share each branch adds to the residual stream,
                 mean over tokens of ||gamma * branch(LN(x))|| / ||x||.
  shuffle        the query's tile CONTENTS permuted over the grid positions (coordinates unchanged), retrieved against the unchanged windows of the slide:
                 R@1, R@10, the drop from the unpermuted query, and the cosine of the two descriptors.
  mask           k random query tiles taken out through `keep` (k in `MASK_COUNTS`): R@1, R@10 and the drop from k = 0.
  attn_distance  per block and head: the attention-weighted mean distance (tiles) between a token and the tokens it looks at, and the attention's entropy
                 (nats), with the uniform-attention values of the grid as the reference.
The retrieval is the training validation's (`Embed.embed_rank`): the first hit's rank among the windows the embedding proposes.
'''
from __future__ import annotations

import argparse
import os
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from locascope.cli.bench.BenchCommon import require_gpu_if_allocated
from locascope.core.networks.Checkpoints import build_rerank_from_checkpoint
from locascope.core.networks.WinViTNet import WinViT
from locascope.core.query_sim.FovSupply import FOV_RECIPES, FovRecipe
from locascope.host.cpu import CpuBudget
from locascope.paths import RESULT_DIR
from locascope.training.WinEmbed import train as base
from locascope.training.WinEmbed.Embed import ROTATIONS, embed_rank, seeded_state
from locascope.training.WinEmbed.Labels import LabelConfig
from locascope.training.WinEmbed.Metrics import recall_at
from locascope.training.WinEmbed.Visits import FovResult, MemoryFeatureStore
from locascope.training.WinViT.train import (DEFAULT_FOVS, DEFAULT_SCALE_RANGE, ValidationFovs, label_config_of, make_recipes, make_validation, query_vector,
                                             retriever_config)

#: the numbers of query tiles the `mask` probe takes out
MASK_COUNTS: Tuple[int, ...] = (1, 4, 9)

#: the recall figures the retrieval probes report
REPORT_KS: Tuple[int, ...] = (1, 10)

#: a perturbed query: `(the network, the query's tile grid [a, b, F]) -> its unit vector [out_dim]`
Variant = Callable[[WinViT, torch.Tensor], torch.Tensor]

PART_NAME: str = 'topodiag.part{index}.tsv'
TABLE_NAME: str = 'topodiag.tsv'


# ══════════════════════════════════════════════════════════════════════════════
#  rows and names
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Row:
    '''One number of the diagnosis.'''
    checkpoint: str
    probe: str
    key: str
    value: float


def short_name(path: str) -> str:
    '''The checkpoint's name in the tables: its mechanism code (`vit1024-<code>`), `Wa` for the start (`anc<width>`); both are in the file's name.'''
    parts: List[str] = os.path.basename(path).split('--')
    middle: str = parts[-2] if len(parts) >= 2 else ''                                    # `<data>--<encoder>--<pooling>--<embedder>--<best|last>.pt`
    if middle.startswith('anc'):
        return 'Wa'
    if middle.startswith('vit') and '-' in middle:
        return middle.split('-', 1)[1]
    raise ValueError(f'{path}: not a `...--vit<width>-<code>--<best|last>.pt` or `...--anc<width>--<best|last>.pt` file')


def short_names(paths: Sequence[str]) -> List[str]:
    '''`short_name` of each of `paths`; a name met again gets `#<n>`, so the list's names are unique.'''
    seen: Dict[str, int] = defaultdict(int)
    out: List[str] = []
    for path in paths:
        name: str = short_name(path)
        seen[name] += 1
        out.append(name if seen[name] == 1 else f'{name}#{seen[name]}')
    return out


def fov_seed(seed: int, res: FovResult) -> int:
    '''The seed of everything random about one FoV: a function of the FoV and `seed`, not of the checkpoint or the order.'''
    return int(zlib.crc32(f'{seed}/{res.slide}/{res.level}/{res.index}'.encode()))


# ══════════════════════════════════════════════════════════════════════════════
#  what a probe reads
# ══════════════════════════════════════════════════════════════════════════════

class QueryVariant(nn.Module):
    '''A network whose QUERY may be made by `variant` (the windows of the slide are the network's own): what `Embed.embed_rank` is given to retrieve with a
    perturbed query against the unchanged windows. `variant` None: the network's query.'''

    def __init__(self, net: WinViT) -> None:
        super().__init__()
        self.net: WinViT = net
        self.variant: Optional[Variant] = None

    def for_level(self, level: int) -> 'QueryVariant':
        return self

    def windows(self, grid: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        return self.net.windows(grid, shape)

    def query(self, tiles: torch.Tensor) -> torch.Tensor:
        if self.variant is None:
            return self.net.query(tiles)
        return self.variant(self.net, tiles)


class Retrieval:
    '''The rank of a FoV's first hit with each checkpoint, under a query `variant` (None: as it is). One `QueryVariant` and one state a checkpoint, so the windows
    of a level are embedded once for all the variants; the unperturbed rank of a FoV is made once for all the probes.'''

    def __init__(self, nets: Mapping[str, WinViT], pooling: str, label_cfg: LabelConfig) -> None:
        self.pooling: str = pooling
        self.label_cfg: LabelConfig = label_cfg
        self.proxies: Dict[str, QueryVariant] = {name: QueryVariant(net) for name, net in nets.items()}
        self.states: Dict[str, Dict[str, Any]] = {name: seeded_state(proxy, pooling) for name, proxy in self.proxies.items()}
        self.unperturbed: Dict[str, Tuple[Tuple[str, int, int], float]] = {}

    @torch.no_grad()
    def rank(self, name: str, res: FovResult, variant: Optional[Variant] = None) -> float:
        '''The rank of the first hit of `res` with the checkpoint `name` and the query made by `variant`.'''
        proxy: QueryVariant = self.proxies[name]
        proxy.variant = variant
        try:
            return embed_rank(proxy, res, self.pooling, self.label_cfg, self.states[name])
        finally:
            proxy.variant = None

    def base(self, name: str, res: FovResult) -> float:
        '''`rank` with no variant, made once a FoV.'''
        key: Tuple[str, int, int] = (res.slide, res.level, res.index)
        if name not in self.unperturbed or self.unperturbed[name][0] != key:
            self.unperturbed[name] = (key, self.rank(name, res))
        return self.unperturbed[name][1]


@dataclass
class FovView:
    '''One validation FoV as the probes see it: the checkpoints `nets` (by name), the query's tile `grid` `[a, b, F]` at the true rotation, the FoV's `seed`, and
    for the probes that retrieve the FoV `res` and the `retrieval` (None where a probe reads the grid only).'''
    nets: Mapping[str, WinViT]
    grid: torch.Tensor
    seed: int
    res: Optional[FovResult] = None
    retrieval: Optional[Retrieval] = None


# ══════════════════════════════════════════════════════════════════════════════
#  the perturbations and measurements (functions of a network and a grid)
# ══════════════════════════════════════════════════════════════════════════════

def shuffle_permutation(seed: int, rows: int, cols: int) -> torch.Tensor:
    '''`[rows * cols]` long: the permutation of the tile positions of a `rows x cols` grid, a function of `seed` and the shape.'''
    return torch.from_numpy(np.random.default_rng([seed, rows, cols]).permutation(rows * cols))


@torch.no_grad()
def shuffled_query(net: WinViT, tiles: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    '''`[out_dim]`: the query made of the tile contents of `tiles` `[a, b, F]` laid over the positions in the order `perm` (the coordinates stay).'''
    a, b, f = int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2])
    return net.query(tiles.reshape(a * b, f)[perm.to(tiles.device)].reshape(a, b, f))


@torch.no_grad()
def masked_query(net: WinViT, tiles: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    '''`[out_dim]`: the query of `tiles` `[a, b, F]` with `k` random tiles (a function of `seed`, the shape and `k`) taken out through `keep`; at least one tile
    stays. `k = 0` is the network's query.'''
    a, b = int(tiles.shape[0]), int(tiles.shape[1])
    n: int = a * b
    k = min(max(int(k), 0), n - 1)
    if k == 0:
        return net.query(tiles)
    drop: np.ndarray = np.random.default_rng([seed, a, b, k]).choice(n, size=k, replace=False)
    visible: torch.Tensor = torch.ones(n, dtype=torch.bool, device=tiles.device)
    visible[torch.from_numpy(drop).to(tiles.device)] = False
    return query_vector(net, tiles, visible)


def _norm_in(store: List[Optional[torch.Tensor]], i: int) -> Callable[[nn.Module, Tuple[torch.Tensor, ...]], None]:
    '''A forward pre-hook that keeps the norm of its module's input (`[N, n]`) in `store[i]`.'''
    def hook(module: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
        store[i] = args[0].norm(dim=-1)
    return hook


def _norm_out(store: List[Optional[torch.Tensor]], i: int, gamma: torch.Tensor) -> Callable[[nn.Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
    '''A forward hook that keeps the norm of `gamma` times its module's output (`[N, n]`) in `store[i]`.'''
    def hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        store[i] = (gamma * output).norm(dim=-1)
    return hook


@torch.no_grad()
def branch_shares(net: WinViT, grid: torch.Tensor) -> List[Tuple[float, float]]:
    '''`[(attention share, MLP share)]` a block: the mean over the tokens of `||gamma * branch(LN(x))|| / ||x||`, x the residual stream the branch is added to
    (the block's input for the attention, the stream after the attention for the MLP). The blocks' own modules are read through forward hooks, not copied.'''
    depth: int = len(net.blocks)
    x_attn: List[Optional[torch.Tensor]] = [None] * depth
    out_attn: List[Optional[torch.Tensor]] = [None] * depth
    x_mlp: List[Optional[torch.Tensor]] = [None] * depth
    out_mlp: List[Optional[torch.Tensor]] = [None] * depth
    handles: List[Any] = []
    try:
        for i, blk in enumerate(net.blocks):
            handles.append(blk.norm1.register_forward_pre_hook(_norm_in(x_attn, i)))
            handles.append(blk.proj.register_forward_hook(_norm_out(out_attn, i, blk.gamma1)))
            handles.append(blk.norm2.register_forward_pre_hook(_norm_in(x_mlp, i)))
            handles.append(blk.mlp.register_forward_hook(_norm_out(out_mlp, i, blk.gamma2)))
        net.query(grid)
    finally:
        for h in handles:
            h.remove()
    shares: List[Tuple[float, float]] = []
    for i in range(depth):
        xa, oa, xm, om = x_attn[i], out_attn[i], x_mlp[i], out_mlp[i]
        assert xa is not None and oa is not None and xm is not None and om is not None
        shares.append((float((oa / xa.clamp_min(1e-12)).mean()), float((om / xm.clamp_min(1e-12)).mean())))
    return shares


@torch.no_grad()
def attention_stats(net: WinViT, grid: torch.Tensor) -> Dict[str, float]:
    '''Per block `b` and head `h`: `b<b>h<h>_dist`, the attention-weighted mean distance (tiles) between a token and the tokens it attends to, and
    `b<b>h<h>_entropy` (nats), both averaged over the tokens; and the uniform attention's `uniform_dist`, `uniform_entropy` for this grid.'''
    a, b = int(grid.shape[0]), int(grid.shape[1])
    coords: torch.Tensor = net.coords((a, b), grid.device)
    dist: torch.Tensor = torch.cdist(coords, coords)                                       # [n, n] tiles
    h: torch.Tensor = net.embed_tiles(grid.float()).reshape(1, a * b, -1)
    out: Dict[str, float] = {'uniform_dist': float(dist.mean()), 'uniform_entropy': float(np.log(a * b))}
    for i, blk in enumerate(net.blocks):
        att: torch.Tensor = blk.attention(h, coords)[0]                                    # [heads, n, n]
        far: torch.Tensor = (att * dist).sum(-1).mean(-1)                                  # [heads]
        ent: torch.Tensor = (-(att * att.clamp_min(1e-12).log()).sum(-1)).mean(-1)         # [heads]
        for j in range(int(att.shape[0])):
            out[f'b{i}h{j}_dist'] = float(far[j])
            out[f'b{i}h{j}_entropy'] = float(ent[j])
        h = blk(h, coords)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  the probes
# ══════════════════════════════════════════════════════════════════════════════

class Probe:
    '''A strategy: `observe` reads one FoV with every checkpoint, `rows` is what it found over all the FoVs it saw. The default `rows` is the mean of each
    `(checkpoint, key)` the probe `add`ed.'''
    NAME: str = ''

    def __init__(self) -> None:
        self.values: Dict[Tuple[str, str], List[float]] = {}

    def add(self, checkpoint: str, key: str, value: float) -> None:
        self.values.setdefault((checkpoint, key), []).append(float(value))

    def observe(self, fov: FovView) -> None:
        raise NotImplementedError

    def rows(self) -> List[Row]:
        return [Row(c, self.NAME, k, float(np.mean(v))) for (c, k), v in self.values.items()]


class GammaProbe(Probe):
    '''Are the blocks' branches switched on: the LayerScales, and the share of the residual stream each branch adds on the validation queries.'''
    NAME: str = 'gamma'

    @torch.no_grad()
    def observe(self, fov: FovView) -> None:
        for name, net in fov.nets.items():
            if (name, 'b0_gamma1_abs') not in self.values:
                for i, blk in enumerate(net.blocks):
                    self.add(name, f'b{i}_gamma1_abs', float(blk.gamma1.abs().mean()))
                    self.add(name, f'b{i}_gamma2_abs', float(blk.gamma2.abs().mean()))
            for i, (attn, mlp) in enumerate(branch_shares(net, fov.grid)):
                self.add(name, f'b{i}_attn_share', attn)
                self.add(name, f'b{i}_mlp_share', mlp)


class AttnDistanceProbe(Probe):
    '''Where the attention looks: its mean distance and entropy per block and head, against the uniform attention of the grid.'''
    NAME: str = 'attn_distance'

    @torch.no_grad()
    def observe(self, fov: FovView) -> None:
        for name, net in fov.nets.items():
            for key, value in attention_stats(net, fov.grid).items():
                self.add(name, key, value)


class RetrievalProbe(Probe):
    '''A probe that retrieves: the ranks of each `(checkpoint, tag)` and the recall rows made of them.'''

    def __init__(self) -> None:
        super().__init__()
        self.ranks: Dict[Tuple[str, str], List[float]] = {}

    def add_rank(self, checkpoint: str, tag: str, rank: float) -> None:
        self.ranks.setdefault((checkpoint, tag), []).append(float(rank))

    def checkpoints(self) -> List[str]:
        return list(dict.fromkeys(c for c, _ in self.ranks))

    def recalls(self, checkpoint: str, tag: str) -> Dict[str, float]:
        '''`{'R@1': .., 'R@10': .., 'n': ..}` of the ranks of `(checkpoint, tag)`.'''
        got: Dict[str, float] = recall_at(self.ranks[(checkpoint, tag)])
        return {**{f'R@{k}': got[f'R@{k}'] for k in REPORT_KS}, 'n': got['n']}

    def retrieve(self, fov: FovView, name: str, variant: Variant) -> float:
        assert fov.res is not None and fov.retrieval is not None, 'a retrieval probe needs the FoV and the retrieval'
        return fov.retrieval.rank(name, fov.res, variant)

    def unperturbed(self, fov: FovView, name: str) -> float:
        assert fov.res is not None and fov.retrieval is not None, 'a retrieval probe needs the FoV and the retrieval'
        return fov.retrieval.base(name, fov.res)


class ShuffleProbe(RetrievalProbe):
    '''Does the descriptor depend on the arrangement of the tiles: the query's tile contents permuted over the grid positions.'''
    NAME: str = 'shuffle'

    @staticmethod
    def variant(seed: int, cosines: List[float]) -> Variant:
        '''The permuted query; the cosine of its vector with the unpermuted one is appended to `cosines` at each call.'''
        def made(net: WinViT, tiles: torch.Tensor) -> torch.Tensor:
            v: torch.Tensor = shuffled_query(net, tiles, shuffle_permutation(seed, int(tiles.shape[0]), int(tiles.shape[1])))
            cosines.append(float(F.cosine_similarity(v, net.query(tiles), dim=0)))
            return v
        return made

    @torch.no_grad()
    def observe(self, fov: FovView) -> None:
        assert fov.res is not None
        for name in fov.nets:
            cosines: List[float] = []
            self.add_rank(name, 'perm', self.retrieve(fov, name, self.variant(fov.seed, cosines)))
            self.add_rank(name, 'base', self.unperturbed(fov, name))
            assert len(cosines) == len(ROTATIONS), f'{len(cosines)} queries made, one a rotation expected'
            self.add(name, 'cos', cosines[ROTATIONS.index(int(fov.res.where.rotation))])

    def rows(self) -> List[Row]:
        out: List[Row] = []
        for name in self.checkpoints():
            perm: Dict[str, float] = self.recalls(name, 'perm')
            base_r: Dict[str, float] = self.recalls(name, 'base')
            for k in REPORT_KS:
                out += [Row(name, self.NAME, f'R@{k}', perm[f'R@{k}']), Row(name, self.NAME, f'base_R@{k}', base_r[f'R@{k}']),
                        Row(name, self.NAME, f'drop_R@{k}', base_r[f'R@{k}'] - perm[f'R@{k}'])]
            out += [Row(name, self.NAME, 'cos', float(np.mean(self.values[(name, 'cos')]))), Row(name, self.NAME, 'n', perm['n'])]
        return out


class MaskProbe(RetrievalProbe):
    '''Does the descriptor read every tile: `k` random query tiles taken out through `keep`.'''
    NAME: str = 'mask'

    @staticmethod
    def variant(seed: int, k: int) -> Variant:
        def made(net: WinViT, tiles: torch.Tensor) -> torch.Tensor:
            return masked_query(net, tiles, k, seed)
        return made

    @torch.no_grad()
    def observe(self, fov: FovView) -> None:
        for name in fov.nets:
            self.add_rank(name, 'k0', self.unperturbed(fov, name))
            for k in MASK_COUNTS:
                self.add_rank(name, f'k{k}', self.retrieve(fov, name, self.variant(fov.seed, k)))

    def rows(self) -> List[Row]:
        out: List[Row] = []
        for name in self.checkpoints():
            zero: Dict[str, float] = self.recalls(name, 'k0')
            out += [Row(name, self.NAME, f'k0_R@{k}', zero[f'R@{k}']) for k in REPORT_KS]
            for count in MASK_COUNTS:
                got: Dict[str, float] = self.recalls(name, f'k{count}')
                for k in REPORT_KS:
                    out += [Row(name, self.NAME, f'k{count}_R@{k}', got[f'R@{k}']), Row(name, self.NAME, f'k{count}_drop_R@{k}', zero[f'R@{k}'] - got[f'R@{k}'])]
            out.append(Row(name, self.NAME, 'n', zero['n']))
        return out


#: probe name -> its class; a new probe is a class and a row here
PROBES: Dict[str, Type[Probe]] = {
    GammaProbe.NAME: GammaProbe,
    ShuffleProbe.NAME: ShuffleProbe,
    MaskProbe.NAME: MaskProbe,
    AttnDistanceProbe.NAME: AttnDistanceProbe,
}


# ══════════════════════════════════════════════════════════════════════════════
#  the files and the tables
# ══════════════════════════════════════════════════════════════════════════════

def write_tsv(path: str, rows: Sequence[Row]) -> None:
    '''`checkpoint probe key value`, tab separated; written to a temporary name and moved over `path`.'''
    lines: List[str] = ['checkpoint\tprobe\tkey\tvalue'] + [f'{r.checkpoint}\t{r.probe}\t{r.key}\t{r.value:.6g}' for r in rows]
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    os.replace(path + '.tmp', path)


def read_tsv(path: str) -> List[Row]:
    '''The rows of a file `write_tsv` wrote.'''
    rows: List[Row] = []
    with open(path) as fh:
        for line in fh.read().splitlines()[1:]:
            checkpoint, probe, key, value = line.split('\t')
            rows.append(Row(checkpoint, probe, key, float(value)))
    return rows


def table(rows: Sequence[Row], probe: str, order: Sequence[str]) -> str:
    '''The text table of one probe: a row a checkpoint (in `order`), a column a key (in the order they were written).'''
    mine: List[Row] = [r for r in rows if r.probe == probe]
    keys: List[str] = list(dict.fromkeys(r.key for r in mine))
    cell: Dict[Tuple[str, str], float] = {(r.checkpoint, r.key): r.value for r in mine}
    names: List[str] = [n for n in order if any(r.checkpoint == n for r in mine)]
    width: int = max([len('checkpoint')] + [len(n) for n in names])
    head: str = f'{"checkpoint":{width}s}  ' + '  '.join(f'{k:>{max(len(k), 7)}s}' for k in keys)
    lines: List[str] = [f'== {probe} ==', head]
    for n in names:
        lines.append(f'{n:{width}s}  ' + '  '.join(f'{cell.get((n, k), float("nan")):>{max(len(k), 7)}.3f}' for k in keys))
    return '\n'.join(lines)


def default_out_dir() -> str:
    return os.path.join(RESULT_DIR, os.environ.get('SLURM_JOB_NAME', 'ExpWinViTDiag'))


# ══════════════════════════════════════════════════════════════════════════════
#  the run
# ══════════════════════════════════════════════════════════════════════════════

def parse_own(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    '''`(this tool's own flags, the rest)`; the rest is `WinEmbed.train.parse_args`'s (`--encoder`, `--pooling`, `--val-fov-per-visit`, ...).'''
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpts', nargs='+', required=True, help='the checkpoints (`...--vit<width>-<code>--<best|last>.pt`, the start `...--anc<width>--best.pt`)')
    ap.add_argument('--probes', nargs='+', default=list(PROBES), choices=sorted(PROBES), help='the probes run (PROBES)')
    ap.add_argument('--shard-index', type=int, default=0, help='this process takes the checkpoints shard-index, shard-index + shard-count, ... of the list')
    ap.add_argument('--shard-count', type=int, default=1)
    ap.add_argument('--out-dir', default=default_out_dir(), help='where topodiag.part<I>.tsv and topodiag.tsv are written')
    ap.add_argument('--merge', action='store_true', help='put the parts of every shard together into topodiag.tsv and print the tables; reads no checkpoint')
    ap.add_argument('--fovs', nargs='+', default=list(DEFAULT_FOVS), choices=sorted(FOV_RECIPES), help='the FoV recipes of the trainer\'s validation')
    ap.add_argument('--scale-range', type=float, nargs=2, default=list(DEFAULT_SCALE_RANGE), help='the scale of the validation photos')
    ap.add_argument('--diag-seed', type=int, default=0, help='the seed of the perturbations')
    return ap.parse_known_args(list(argv))


def merge(own: argparse.Namespace) -> int:
    '''Every shard's part into `topodiag.tsv` (probe, then checkpoint in the list's order) and the tables printed.'''
    names: List[str] = short_names(own.ckpts)
    rows: List[Row] = []
    for i in range(own.shard_count):
        rows += read_tsv(os.path.join(own.out_dir, PART_NAME.format(index=i)))
    place: Dict[Tuple[str, str, str], int] = {(r.checkpoint, r.probe, r.key): j for j, r in enumerate(rows)}
    ordered: List[Row] = sorted(rows, key=lambda r: (own.probes.index(r.probe), names.index(r.checkpoint), place[(r.checkpoint, r.probe, r.key)]))
    path: str = os.path.join(own.out_dir, TABLE_NAME)
    write_tsv(path, ordered)
    for probe in own.probes:
        print(table(ordered, probe, names) + '\n')
    print(f'{len(ordered)} rows -> {path}')
    return 0


def main() -> int:
    base.RANK = 0
    own: argparse.Namespace
    rest: List[str]
    own, rest = parse_own(sys.argv[1:])
    if own.merge:
        return merge(own)
    args: argparse.Namespace = base.parse_args(rest + ['--real-val', ''])          # the real photos are not read
    names: List[str] = short_names(own.ckpts)
    mine: List[int] = list(range(len(own.ckpts)))[own.shard_index::own.shard_count]
    part: str = os.path.join(own.out_dir, PART_NAME.format(index=own.shard_index))
    if not mine:
        write_tsv(part, [])
        return 0
    device: torch.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    require_gpu_if_allocated(device, args.device)
    args.device = str(device)
    budget: Any = CpuBudget.for_job(processes=int(os.environ.get('LOCAL_WORLD_SIZE', '1'))).apply()
    base.say(f'device     : {device}   shard {own.shard_index} of {own.shard_count}   {budget.line()}', console=True, flush=True)

    nets: Dict[str, WinViT] = {}
    for i in mine:
        net: WinViT
        ckpt: Dict[str, Any]
        net, ckpt = build_rerank_from_checkpoint(own.ckpts[i], device)
        if ckpt['arch'] != 'winvit' or ckpt['pooling'] != args.pooling or ckpt['encoder'] != args.encoder:
            raise ValueError(f'{own.ckpts[i]} is a {ckpt["arch"]} of {ckpt["encoder"]} {ckpt["pooling"]}; this run is winvit of {args.encoder} {args.pooling}')
        for p in net.parameters():
            p.requires_grad_(False)
        nets[names[i]] = net.eval()
    base.say(f'checkpoints: {" ".join(nets)}   probes {" ".join(own.probes)}', console=True, flush=True)

    label_cfg: LabelConfig = label_config_of(args)
    recipes: Dict[str, FovRecipe] = make_recipes(args, own.fovs, own.scale_range)
    val_slides: List[Tuple[str, str, str]] = base.slides_of(args.val_datasets, args.n_val_wsi)
    slide_paths: Dict[str, str] = {name: path for _, name, path in val_slides}
    stores: Dict[str, MemoryFeatureStore] = {}
    make_retriever: Callable[[str], Any] = base.retriever_maker(args, retriever_config(args), device, budget.workers, slide_paths, stores)
    validation: ValidationFovs = make_validation(args, recipes, val_slides, make_retriever, device, label_cfg, budget.workers, 0, 1)
    retrieval: Retrieval = Retrieval(nets, args.pooling, label_cfg)
    probes: List[Probe] = [PROBES[name]() for name in own.probes]

    seen: int = 0
    with torch.no_grad():
        for res in validation.stream():
            fov: FovView = FovView(nets=nets, grid=res.queries[int(res.where.rotation)].float(), seed=fov_seed(own.diag_seed, res), res=res, retrieval=retrieval)
            for probe in probes:
                probe.observe(fov)
            seen += 1
            if seen % 20 == 0:
                base.say(f'  {seen} FoVs read', console=True, flush=True)
    base.say(f'{seen} validation FoVs read', console=True, flush=True)
    rows: List[Row] = [r for probe in probes for r in probe.rows()]
    write_tsv(part, rows)
    base.say(f'{len(rows)} rows -> {part}', console=True, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
