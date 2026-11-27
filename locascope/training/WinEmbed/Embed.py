'''Training and scoring `WinEmbedder`, the learned window vector.

Every window of a visit's level is a candidate for every one of its FoVs, at each
of the four rotations the query is tried at, and the loss is the retrieval itself:
a softmax over ALL of them, in which the answers (the bench's: the main and the offset window nearest the
photo's centre, at the right rotation) are the positives, the windows near them at the right rotation have
the soft targets `Labels.py` gives, and every other window -- far, or at a wrong rotation -- is a negative.

A visit's labels are made once (`prepare_visit`); a step projects the level's tiles once, cuts them into the windows of each shape, embeds the step's queries a
shape at a time, and every FoV's pool is a row of those products.
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from locascope.core.stage2_retrieval.StageInterface import CandidateSet

from locascope.training.WinEmbed.Labels import Boxes, LabelConfig, label_windows
from locascope.training.WinEmbed.Losses import pool_softmax_rows
from locascope.training.WinEmbed.Metrics import first_hit_rank
from locascope.training.WinEmbed.Visits import FovResult, shape_fn

ROTATIONS: Tuple[int, ...] = (0, 90, 180, 270)


@dataclass
class EmbedFov:
    """The part of a FoV the embedding's loss needs: its query's tile grids and
    where it was placed. Nothing of the retriever's per-query state."""
    queries: Dict[int, torch.Tensor]
    where: Boxes
    slide: str
    level: int
    index: int


@dataclass
class EmbedVisit:
    """A level of one slide, and the FoVs placed on it."""
    grids: Dict[Tuple[int, str], torch.Tensor]                 # (region, lattice) -> [R, C, F]
    origin: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]   # -> (x of each column, y of each row), level-0
    tile_l0: float                                             # a tile's side in level-0 px
    fovs: List[EmbedFov]


def require_finite(features: torch.Tensor, what: str) -> None:
    """Raise FloatingPointError when a `[..., F]` feature tensor holds a NaN or an inf: one such tile makes every window that holds it
    non-finite, and a single non-finite gradient (shared by `sync_gradients`) makes every process's model NaN for good."""
    ok: torch.Tensor = torch.isfinite(features)
    if bool(ok.all()):
        return
    n_nan: int = int(torch.isnan(features).any(dim=-1).sum())
    n_inf: int = int(torch.isinf(features).any(dim=-1).sum())
    n_bad: int = int((~ok.all(dim=-1)).sum())
    raise FloatingPointError(f'{what}: {n_bad} tiles with non-finite features ({n_nan} with a NaN, {n_inf} with an inf)')


def visit_of(res: FovResult, pooling: str) -> EmbedVisit:
    """A new visit from the first FoV of a level: the retriever's grids of this level
    (references; they stay valid after the retriever moves on) and the level-0 origin
    of every row and column of each."""
    grids: Dict[Tuple[int, str], torch.Tensor] = {}
    origin: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for region, pg in enumerate(res.cs.grids):
        for lattice in ('main', 'offset'):
            g: torch.Tensor = res.source.reference_grid(region, lattice, pooling)
            if not g.numel():
                continue
            require_finite(g, f'grid {res.slide} L{res.level} region {region} {lattice}')
            grids[(region, lattice)] = g
            xs_l0: Tuple[np.ndarray, np.ndarray] = pg.lattice_origins_l0(lattice)
            origin[(region, lattice)] = (torch.from_numpy(xs_l0[0][:int(g.shape[1])]).to(device=g.device, dtype=torch.float64),
                                         torch.from_numpy(xs_l0[1][:int(g.shape[0])]).to(device=g.device, dtype=torch.float64))
    return EmbedVisit(grids=grids, origin=origin,
                      tile_l0=float(res.cs.grids[0].tile_size) * float(res.cs.ds), fovs=[])


def fov_of(res: FovResult) -> EmbedFov:
    for rot, qg in res.queries.items():
        require_finite(qg, f'query {res.slide} L{res.level} FoV {res.index} rotation {rot}')
    return EmbedFov(queries=res.queries, where=res.where, slide=res.slide, level=res.level, index=res.index)


def window_labels(xs: torch.Tensor, ys: torch.Tensor, w: float, h: float, region_lattice: Tuple[int, str],
                  rotation: int, where: Boxes, tile_l0: float, cfg: LabelConfig
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For the windows of one region and lattice at one rotation, whose top-left corners are
    `(xs[None, :], ys[:, None])` and whose size is `w x h` level-0 px: `[Ho, Wo]` masks of the answers and of
    the near windows, and the near windows' soft targets (0 elsewhere). The same rules as `Labels.label_windows`,
    by broadcasting over the grid."""
    distance: torch.Tensor = torch.hypot(xs[None, :] + w / 2.0 - where.centre[0],
                                         ys[:, None] + h / 2.0 - where.centre[1]) / tile_l0
    pos: torch.Tensor = torch.zeros(distance.shape, dtype=torch.bool, device=distance.device)
    if rotation != where.rotation:
        return pos, pos.clone(), torch.zeros_like(distance)
    for (region, lattice, row, col, _), _ in where.answers:
        if (region, lattice) == region_lattice and row < pos.shape[0] and col < pos.shape[1]:
            pos[row, col] = True
    near: torch.Tensor = (distance <= cfg.near_tiles) & ~pos
    target: torch.Tensor = cfg.near_alpha * torch.exp(-distance.square() / (2.0 * cfg.near_sigma ** 2)) * near
    return pos, near, target


Shape = Tuple[int, int]


@dataclass
class ShapePool:
    """Every window of one shape on a level, flat: the windows of each grid that holds the shape, one grid after the other (the order of `EmbedVisit.grids`)."""
    shape: Shape
    slots: List[Tuple[Tuple[int, str], int, int, int]]      # (grid key, start in the pool, Ho, Wo)
    size: int                                               # M


@dataclass
class VisitPrep:
    """What every step of a visit reads and no step changes: the pools' layout and each FoV's labels (row i = `visit.fovs[i]`), as places in the pool of
    the shape its query has at its own rotation."""
    visit: EmbedVisit
    pools: Dict[Shape, ShapePool]
    label_shape: List[Optional[Shape]]       # None: no grid of the level holds that shape (the FoV has no label)
    pos_idx: torch.Tensor                    # [n, P] long
    pos_ok: torch.Tensor                     # [n, P] bool
    near_idx: torch.Tensor                   # [n, N] long
    near_target: torch.Tensor                # [n, N] float32


def shape_of_query(q: torch.Tensor) -> Shape:
    return int(q.shape[0]), int(q.shape[1])


def prepare_visit(visit: EmbedVisit, cfg: LabelConfig) -> VisitPrep:
    """The layout of the visit's pools and the labels of its FoVs, once (a FoV's labels do not depend on the step)."""
    if cfg.zones != "near":
        raise NotImplementedError("Embed.window_labels knows the zones `near` only (LabelConfig.zones): add the others there before training WinEmbed with them")
    shapes: List[Shape] = sorted({shape_of_query(q) for fov in visit.fovs for q in fov.queries.values()})
    pools: Dict[Shape, ShapePool] = {}
    for a, b in shapes:
        slots: List[Tuple[Tuple[int, str], int, int, int]] = []
        start: int = 0
        for key, g in visit.grids.items():
            if g.shape[0] < a or g.shape[1] < b:
                continue
            ho: int = int(g.shape[0]) - a + 1
            wo: int = int(g.shape[1]) - b + 1
            slots.append((key, start, ho, wo))
            start += ho * wo
        if slots:
            pools[(a, b)] = ShapePool((a, b), slots, start)
    device: torch.device = next(iter(visit.grids.values())).device
    label_shape: List[Optional[Shape]] = []
    pos_rows: List[torch.Tensor] = []
    near_rows: List[torch.Tensor] = []
    target_rows: List[torch.Tensor] = []
    empty_long: torch.Tensor = torch.zeros(0, dtype=torch.long, device=device)
    for fov in visit.fovs:                       # a FoV's labels are only at its own rotation (`window_labels`: every other rotation is all zero)
        rot: int = int(fov.where.rotation)
        a, b = shape_of_query(fov.queries[rot])
        if (a, b) not in pools:
            label_shape.append(None)
            pos_rows.append(empty_long)
            near_rows.append(empty_long)
            target_rows.append(torch.zeros(0, dtype=torch.float32, device=device))
            continue
        label_shape.append((a, b))
        pos: List[torch.Tensor] = []
        near: List[torch.Tensor] = []
        target: List[torch.Tensor] = []
        for key, start, ho, wo in pools[(a, b)].slots:
            xs, ys = visit.origin[key]
            p, n, t = window_labels(xs[:wo], ys[:ho], b * visit.tile_l0, a * visit.tile_l0, key, rot, fov.where, visit.tile_l0, cfg)
            near_at: torch.Tensor = n.reshape(-1).nonzero()[:, 0]
            pos.append(start + p.reshape(-1).nonzero()[:, 0])
            near.append(start + near_at)
            target.append(t.reshape(-1)[near_at].float())
        pos_rows.append(torch.cat(pos))
        near_rows.append(torch.cat(near))
        target_rows.append(torch.cat(target))
    width_p: int = max([1] + [len(r) for r in pos_rows])
    width_n: int = max([1] + [len(r) for r in near_rows])
    n_fov: int = len(visit.fovs)
    pos_idx: torch.Tensor = torch.zeros(n_fov, width_p, dtype=torch.long, device=device)
    pos_ok: torch.Tensor = torch.zeros(n_fov, width_p, dtype=torch.bool, device=device)
    near_idx: torch.Tensor = torch.zeros(n_fov, width_n, dtype=torch.long, device=device)
    near_target: torch.Tensor = torch.zeros(n_fov, width_n, dtype=torch.float32, device=device)
    for i in range(n_fov):
        pos_idx[i, :len(pos_rows[i])] = pos_rows[i]
        pos_ok[i, :len(pos_rows[i])] = True
        near_idx[i, :len(near_rows[i])] = near_rows[i]
        near_target[i, :len(target_rows[i])] = target_rows[i]
    return VisitPrep(visit=visit, pools=pools, label_shape=label_shape, pos_idx=pos_idx, pos_ok=pos_ok, near_idx=near_idx, near_target=near_target)


@dataclass
class StepPools:
    """What a step scored, kept for `pool_report` when the loss or a gradient turns out non-finite (references, nothing computed)."""
    prep: VisitPrep
    picks: List[int]
    z: Dict[Shape, torch.Tensor]                      # detached, [rows of the shape, M]
    rows: Dict[Shape, List[Tuple[int, int]]]          # (place in `picks`, rotation) of each row


def embed_loss(model: nn.Module, prep: VisitPrep, picks: Sequence[int], temperature: float) -> Tuple[torch.Tensor, StepPools]:
    """The mean over the picked FoVs of the pool softmax loss (see the module docstring), all of them at once: the level's tiles are projected once, the
    windows of each shape cut from them once, the picked FoVs' queries of each shape embedded together, and every FoV's pool is the rows of those products."""
    visit: EmbedVisit = prep.visit
    fovs: List[EmbedFov] = [visit.fovs[i] for i in picks]
    n_pick: int = len(fovs)
    device: torch.device = next(iter(visit.grids.values())).device
    tiles: Dict[Tuple[int, str], torch.Tensor] = {key: model.tiles(g.float()) for key, g in visit.grids.items()}
    z: Dict[Shape, torch.Tensor] = {}
    lse: Dict[Shape, torch.Tensor] = {}
    rows: Dict[Shape, List[Tuple[int, int]]] = {}
    for s, pool in prep.pools.items():
        rows[s] = [(j, rot) for j in range(n_pick) for rot in ROTATIONS if shape_of_query(fovs[j].queries[rot]) == s]
        if not rows[s]:
            continue
        w: torch.Tensor = torch.cat([model.windows_from(tiles[key], s).reshape(ho * wo, -1) for key, start, ho, wo in pool.slots])          # [M_s, dim]
        e: torch.Tensor = model.queries(torch.stack([fovs[j].queries[rot] for j, rot in rows[s]]).float())                                  # [n_s, dim]
        z[s] = (e @ w.T).float() / temperature                                                                                             # [n_s, M_s]
        lse[s] = torch.logsumexp(z[s], dim=1)
    # the whole pool of a FoV is its rows in every shape (a rotation whose shape no grid holds has none)
    order: List[Shape] = list(z)
    at: Dict[Shape, int] = {}
    count: int = 0
    for s in order:
        at[s] = count
        count += len(rows[s])
    index: List[List[int]] = [[] for _ in range(n_pick)]
    for s in order:
        for place, (j, rot) in enumerate(rows[s]):
            index[j].append(at[s] + place)
    for j, row in enumerate(index):
        if not row:
            raise ValueError(f'{fovs[j].slide} L{fovs[j].level} FoV {fovs[j].index}: no grid of the level holds a window of any shape its query has')
        row += [count] * (4 - len(row))                  # the places that are not there point at the -inf appended below
    flat: torch.Tensor = torch.cat([lse[s] for s in order] + [torch.full((1,), float('-inf'), device=device)])
    log_all: torch.Tensor = torch.logsumexp(flat[torch.tensor(index, dtype=torch.long, device=device)], dim=1)                            # [B]
    total: torch.Tensor = sum(z[s].sum() for s in order) * 0.0
    for s in order:
        members: List[int] = [j for j in range(n_pick) if prep.label_shape[picks[j]] == s]
        if not members:
            continue
        place_of: List[int] = [rows[s].index((j, int(fovs[j].where.rotation))) for j in members]
        sel: torch.Tensor = torch.tensor([picks[j] for j in members], dtype=torch.long, device=device)
        total = total + pool_softmax_rows(z[s][torch.tensor(place_of, dtype=torch.long, device=device)],
                                          log_all[torch.tensor(members, dtype=torch.long, device=device)],
                                          prep.pos_idx[sel], prep.pos_ok[sel], prep.near_idx[sel], prep.near_target[sel]).sum()
    return total / n_pick, StepPools(prep, [int(i) for i in picks], {s: v.detach() for s, v in z.items()}, rows)


def pool_report(pools: StepPools, temperature: float) -> str:
    """One line a FoV of the step: the logits' min / max and whether any is NaN or inf, the pool's size, its positives, the near windows' soft targets'
    min / max / sum, and the temperature. Only called when something is wrong: it may synchronise."""
    lines: List[str] = []
    prep: VisitPrep = pools.prep
    for j, pick in enumerate(pools.picks):
        parts: List[torch.Tensor] = [pools.z[s][i] for s in pools.z for i, (place, _) in enumerate(pools.rows[s]) if place == j]
        logit: torch.Tensor = torch.cat(parts) * temperature
        target: torch.Tensor = prep.near_target[pick][prep.near_target[pick] > 0]
        lines.append(f'    pool {j}: logits min {float(logit.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).min()):.4g} '
                     f'max {float(logit.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).max()):.4g} '
                     f'nan {int(torch.isnan(logit).sum())} inf {int(torch.isinf(logit).sum())}; size {len(logit)}; '
                     f'positives {int(prep.pos_ok[pick].sum())}; near {len(target)} targets min {float(target.min()) if len(target) else 0.0:.4g} '
                     f'max {float(target.max()) if len(target) else 0.0:.4g} sum {float(target.sum()):.4g}; temperature {temperature}')
    return '\n'.join(lines)



def seeded_state(model: nn.Module, pooling: str) -> Dict[str, Any]:
    '''The `state` of `embed_rank` for a model in hand (one being trained): its `WindowEmbeddings` hold the model and the
    checkpoint facts a saved file gives (`Checkpoints.build_rerank_from_checkpoint`: `pooling`, and `extra`, empty for a
    trained winembed: no `embedder`). The one place a checkpoint is faked: `WindowEmbeddings.loaded` checks both.'''
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings               # noqa: PLC0415
    embeddings: WindowEmbeddings = WindowEmbeddings('', 256)
    embeddings.model, embeddings.ckpt = model, {'pooling': pooling, 'extra': {}}
    return {'model': model, 'embeddings': embeddings, 'slide': None}


@torch.no_grad()
def embed_rank(model: nn.Module, res: FovResult, pooling: str, label_cfg: LabelConfig, state: Dict[str, Any],
               k: int = 100, min_sep_tiles: float = 1.0) -> float:
    """The first hit's rank when the embedding alone proposes the windows (its top
    `k`, the retriever's own separation rule), or `inf` when none of them is a hit.
    `state` is one dict per scoring pass: it keeps the embeddings (`RetrieverWinEmbed.WindowEmbeddings`), and
    so the embedding of the level's windows, across the FoVs of a visit."""
    from dataclasses import replace                                               # noqa: PLC0415
    from locascope.core.stage2_retrieval.Context import top_candidates, window_boxes             # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings               # noqa: PLC0415
    from locascope.core.stage2_retrieval.StageInterface import Candidate                         # noqa: PLC0415
    model.eval()
    if state.get('model') is not model:
        state.update(seeded_state(model, pooling))
    embeddings: WindowEmbeddings = state['embeddings']
    if state['slide'] != res.slide:
        embeddings.level, embeddings.vectors = None, {}   # a new slide: the windows of the last are not its
        state['slide'] = res.slide
    maps = embeddings.window_maps(res.source, len(res.cs.grids), res.level)
    cs: CandidateSet = top_candidates(maps, replace(res.cs, candidates=()), k, min_sep_tiles, Candidate)
    if not len(cs):
        return float('inf')
    boxes: np.ndarray = window_boxes(cs, shape_fn(res.source))
    tile_px: float = float(res.cs.grids[0].tile_size) * float(cs.ds)
    lab = label_windows(boxes, np.array([c.rotation for c in cs.candidates]), [c.key() for c in cs.candidates],
                        res.where, tile_px, label_cfg, tol_px=min_sep_tiles * tile_px)
    return first_hit_rank(-np.arange(len(cs), dtype=np.float64), lab.hit)
