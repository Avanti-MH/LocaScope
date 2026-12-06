"""What a retriever with a learned neural head and the training of that head (`training/WinEmbed`) share:
the tensors a candidate list is read through. `RetrieverWinEmbed` is the head there is; another head
like it takes its inputs from here.

`neural_inputs` is the ONE place a candidate list becomes a network's input, imported by the training
code as well: what a network was trained on and what it is run on cannot differ in how the tiles are
laid out.

The head's `weights` is a logical name `<Family>/<file>` (or an absolute path), resolved by
`locascope.core.weights.resolve_weights` under `model_weights/{deploy,ablation}/stage<N>/`, as the
stage-1 checkpoints are, and is NOT identity by name: its CONTENT is in the stage's id
(`BenchCommon.stage_hexid`), so a retrained file under the same name is another entry and a renamed
file with the same bytes the same one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch

from locascope.core.stage2_retrieval.Context import WindowBatch

#: The window-level scalars a network is given.
N_GLOBAL: int = 8
#: The per-tile scalars.
N_SCALAR: int = 1
#: What `pair_features` gives per pair of candidates.
N_PAIR: int = 4


@dataclass
class NeuralInputs:
    """A candidate list as the tensors a network takes, in candidate order. `shapes` is each candidate's
    (rows, cols)."""
    q: torch.Tensor            # [K, n, F]
    w: torch.Tensor            # [K, n, F]
    pos: torch.Tensor          # [K, n, 2] long
    scalars: torch.Tensor      # [K, n, N_SCALAR]
    corr: torch.Tensor         # [K, n, n]
    glob: torch.Tensor         # [K, N_GLOBAL]
    shapes: List[Tuple[int, int]]

    def __len__(self) -> int:
        return int(self.q.shape[0])


def _z(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-6)


def neural_inputs(batch: WindowBatch, first_score: torch.Tensor, first_rank: torch.Tensor,
                  rotation: List[int], lattice: List[str]) -> NeuralInputs:
    """The tensors of `batch`'s windows. `first_score`, `first_rank` `[K]` are what
    the first phase gave each; they enter as the list-relative scalars a network
    may use (a z-score within the query's candidates, a log rank)."""
    k: int = len(batch)
    n: int = batch.groups[0].shape[0] * batch.groups[0].shape[1]
    ref: torch.Tensor = batch.groups[0].q
    q: torch.Tensor = torch.zeros((k, n, ref.shape[-1]), device=ref.device, dtype=ref.dtype)
    w: torch.Tensor = torch.zeros_like(q)
    pos: torch.Tensor = torch.zeros((k, n, 2), dtype=torch.long, device=ref.device)
    shapes: List[Tuple[int, int]] = [(0, 0)] * k
    for grp in batch.groups:
        rows, cols = grp.shape
        if rows * cols != n:
            raise ValueError(f'windows of {rows * cols} tiles and of {n} in one list')
        idx: torch.Tensor = grp.index.to(ref.device)
        q[idx] = grp.q.reshape(len(idx), n, -1)
        w[idx] = grp.inner.reshape(len(idx), n, -1)
        rc: torch.Tensor = torch.stack(torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing='ij'),
                                       dim=-1).reshape(n, 2).to(ref.device)
        pos[idx] = rc.unsqueeze(0).expand(len(idx), -1, -1)
        for i in grp.index.tolist():
            shapes[i] = (rows, cols)
    qf, wf = q.float(), w.float()
    cos_ii: torch.Tensor = (qf * wf).sum(-1, keepdim=True)
    corr: torch.Tensor = torch.bmm(qf, wf.transpose(1, 2))
    rot_onehot: torch.Tensor = torch.tensor([[float(r == v) for v in (0, 90, 180, 270)] for r in rotation],
                                            device=ref.device)
    offset: torch.Tensor = torch.tensor([float(l == 'offset') for l in lattice], device=ref.device)
    glob: torch.Tensor = torch.cat([
        _z(first_score.to(ref.device))[:, None],
        (torch.log1p(first_rank.to(ref.device).float()) / 7.0)[:, None],
        offset[:, None], rot_onehot,
        _z(cos_ii.mean(dim=(1, 2)))[:, None]], dim=1)
    return NeuralInputs(q=q, w=w, pos=pos, scalars=cos_ii, corr=corr, glob=glob, shapes=shapes)


def pair_features(centres: torch.Tensor, rotation: torch.Tensor, tile_px: float) -> torch.Tensor:
    """`[K, K, N_PAIR]`: for every pair of candidates, the offset between their
    centres in tiles (clipped to +-8 and scaled to +-1), whether they share a
    rotation, and whether they are within two tiles."""
    delta: torch.Tensor = (centres[None, :, :] - centres[:, None, :]) / tile_px
    dist: torch.Tensor = delta.norm(dim=-1)
    return torch.stack([(delta[..., 0] / 8.0).clamp(-1, 1), (delta[..., 1] / 8.0).clamp(-1, 1),
                        (rotation[:, None] == rotation[None, :]).float(), (dist <= 2.0).float()], dim=-1)


__all__ = ['N_GLOBAL', 'N_PAIR', 'N_SCALAR', 'NeuralInputs', 'neural_inputs', 'pair_features']
