'''The candidate windows of a FoV: what the rank loss is a softmax over. Each source of candidates is a strategy in a registry; a window is named
by its key `(region, lattice, row, col, rotation)` (`Labels.Key`, the retriever's `Candidate.key()`), and its labels (answer, near, soft target, ignore) come
from ONE function, `Labels.label_windows`, as everywhere in the second phase.

    NEGATIVES['slidewin_top']   the first `count` candidates of the retriever's list (slidewin's order; wrong rotations included)
    NEGATIVES['winvit_top']     (SelfNeg) the first `count` windows of the CURRENT network's own ranking of the level that are negatives of the FoV;
                                mined once a visit (`prepare`), by the inference's path
    NEGATIVES['random_level']   `count` windows drawn uniformly over the level, at a random rotation each
    NEGATIVES['near_ring']      at most `count` windows at the truth's rotation whose centre is 2 to 4 tiles from the truth's (`RING`)

The candidate set of a FoV is its answers plus what the chosen sources draw, each window once. A window the labels call `ignore` (`LabelConfig.zones`
'overlap' (OvlMask): it overlaps the truth by more than `fn_overlap` of its area) is left out of the pool whatever drew it: the pool is labelled in ONE place,
`label_pool`. A source may also work once a visit (`prepare`) and say what it did (`report`). `share_pools` (SharedNeg) adds windows of the step's other
FoVs' pools to each FoV's, labelled as its own. `reference_window` is the window the decoder reads (the answers and the windows within a tile of the truth).
'''
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from locascope.training.WinEmbed.Embed import ROTATIONS, EmbedFov, EmbedVisit
from locascope.training.WinEmbed.Labels import Key, LabelConfig, Labels, label_windows


@dataclass
class WinViTFov(EmbedFov):
    '''A FoV as WinViT's training needs it: the query grids and where it was placed (`EmbedFov`), the keys of the retriever's first candidates
    in its order (`top`), what `Visits.fov_stream`'s `also` made (`Geometry.ScanGeometry`) and the windows `WinViTTop.prepare` mined for the visit (`mined`;
    None before it).'''
    extra: Dict[str, Any] = field(default_factory=dict)
    top: List[Key] = field(default_factory=list)
    mined: Optional[List[Key]] = None


@dataclass
class WinViTVisit(EmbedVisit):
    '''A level of one slide (`EmbedVisit`) with the level-0 origins of its columns and rows on the host (`xy`).'''
    xy: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def with_host_origins(visit: EmbedVisit) -> WinViTVisit:
    '''`visit` as a `WinViTVisit`: its grids and origins are the same objects, the origins also on the host.'''
    xy: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {k: (xs.cpu().numpy(), ys.cpu().numpy()) for k, (xs, ys) in visit.origin.items()}
    return WinViTVisit(grids=visit.grids, origin=visit.origin, tile_l0=visit.tile_l0, fovs=[], xy=xy)


def shape_at(fov: EmbedFov, rotation: int) -> Tuple[int, int]:
    '''`(rows, cols)` of a window at `rotation`: the query's grid at that rotation.'''
    g: torch.Tensor = fov.queries[rotation]
    return int(g.shape[0]), int(g.shape[1])


def window_box(visit: WinViTVisit, fov: EmbedFov, key: Key) -> np.ndarray:
    '''`[4]` level-0 box `(x0, y0, x1, y1)` of the window `key`.'''
    region, lattice, row, col, rotation = key
    a, b = shape_at(fov, rotation)
    xs, ys = visit.xy[(region, lattice)]
    x0: float = float(xs[col])
    y0: float = float(ys[row])
    return np.array([x0, y0, x0 + b * visit.tile_l0, y0 + a * visit.tile_l0])


def window_boxes(visit: WinViTVisit, fov: EmbedFov, keys: Sequence[Key]) -> np.ndarray:
    '''`[N, 4]` level-0 boxes of the windows `keys`, each what `window_box` gives (one lookup per grid, not one call per window).'''
    side: Dict[int, Tuple[int, int]] = {rotation: shape_at(fov, rotation) for rotation in ROTATIONS}
    rows_of: np.ndarray = np.array([k[2] for k in keys], dtype=np.int64)
    cols_of: np.ndarray = np.array([k[3] for k in keys], dtype=np.int64)
    rotation: np.ndarray = np.array([k[4] for k in keys], dtype=np.int64)
    a_of: np.ndarray = np.array([side[int(r)][0] for r in ROTATIONS], dtype=np.float64)[rotation // 90]
    b_of: np.ndarray = np.array([side[int(r)][1] for r in ROTATIONS], dtype=np.float64)[rotation // 90]
    at: Dict[Tuple[int, str], List[int]] = {}
    for i, k in enumerate(keys):
        at.setdefault((k[0], k[1]), []).append(i)
    out: np.ndarray = np.empty((len(keys), 4), dtype=np.float64)
    for grid, idx in at.items():
        xs, ys = visit.xy[grid]
        sel: np.ndarray = np.array(idx, dtype=np.int64)
        out[sel, 0] = xs[cols_of[sel]]
        out[sel, 1] = ys[rows_of[sel]]
    out[:, 2] = out[:, 0] + b_of * visit.tile_l0
    out[:, 3] = out[:, 1] + a_of * visit.tile_l0
    return out


class NegativeSource:
    '''One source of candidate windows: `draw(visit, fov, rng)` -> keys; `prepare` once a visit, before its steps; `report` what the last `prepare` has to say.'''

    def __init__(self, count: int) -> None:
        self.count: int = int(count)

    def prepare(self, visit: WinViTVisit, model: nn.Module, cfg: LabelConfig) -> None:
        '''Once a visit, before its steps: what the source needs of the visit's level and of the network as it is now. Nothing by default.'''

    def report(self) -> Dict[str, float]:
        '''What the last `prepare` has to say (names -> values; the visit's log line). Nothing by default.'''
        return {}

    def draw(self, visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator) -> List[Key]:
        raise NotImplementedError


class SlidewinTop(NegativeSource):
    '''The retriever's first `count` candidates.'''

    def draw(self, visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator) -> List[Key]:
        return list(fov.top[:self.count])


class RandomLevel(NegativeSource):
    '''`count` windows drawn uniformly over every window of the level at the four rotations (a grid with more windows is drawn more often).'''

    def draw(self, visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator) -> List[Key]:
        slots: List[Tuple[Tuple[int, str], int, int, int]] = []        # (grid key, rotation, rows of windows, columns of windows)
        for gkey, g in visit.grids.items():
            for rotation in ROTATIONS:
                a, b = shape_at(fov, rotation)
                n_rows: int = int(g.shape[0]) - a + 1
                n_cols: int = int(g.shape[1]) - b + 1
                if n_rows > 0 and n_cols > 0:
                    slots.append((gkey, rotation, n_rows, n_cols))
        sizes: np.ndarray = np.array([r * c for _, _, r, c in slots], dtype=np.int64)
        if not len(slots) or int(sizes.sum()) == 0:
            return []
        ends: np.ndarray = np.cumsum(sizes)
        pick: np.ndarray = rng.integers(0, int(ends[-1]), size=self.count)
        which: np.ndarray = np.searchsorted(ends, pick, side='right')
        out: List[Key] = []
        for p, w in zip(pick.tolist(), which.tolist()):
            gkey, rotation, n_rows, n_cols = slots[w]
            local: int = p - (int(ends[w]) - int(sizes[w]))
            out.append((gkey[0], gkey[1], local // n_cols, local % n_cols, rotation))
        return out


#: the ring of `NearRing`, tiles from the truth's centre: past the near windows of the labels (`LabelConfig.near_tiles`, 2.0), still sharing most tiles
RING: Tuple[float, float] = (2.0, 4.0)


class NearRing(NegativeSource):
    '''At most `count` windows at the truth's rotation, on every grid, whose centre is farther than `RING[0]` and at most `RING[1]` tiles from the truth's
    (all of them when there are fewer; drawn without replacement otherwise). `reach` is the whole ring (known from the truth alone), `draw` takes `count` of it.'''

    def reach(self, visit: WinViTVisit, fov: WinViTFov) -> List[Key]:
        rotation: int = int(fov.where.rotation)
        a, b = shape_at(fov, rotation)
        cx: float
        cy: float
        cx, cy = fov.where.centre
        found: List[Key] = []
        for (region, lattice), g in visit.grids.items():
            xs, ys = visit.xy[(region, lattice)]
            n_rows: int = int(g.shape[0]) - a + 1
            n_cols: int = int(g.shape[1]) - b + 1
            if n_rows <= 0 or n_cols <= 0:
                continue
            centre_x: np.ndarray = xs[None, :n_cols] + b * visit.tile_l0 / 2.0
            centre_y: np.ndarray = ys[:n_rows, None] + a * visit.tile_l0 / 2.0
            dist: np.ndarray = np.hypot(centre_x - cx, centre_y - cy) / visit.tile_l0
            rows: np.ndarray
            cols: np.ndarray
            rows, cols = np.nonzero((dist > RING[0]) & (dist <= RING[1]))
            found += [(region, lattice, int(r), int(c), rotation) for r, c in zip(rows.tolist(), cols.tolist())]
        return found

    def draw(self, visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator) -> List[Key]:
        found: List[Key] = self.reach(visit, fov)
        if len(found) <= self.count:
            return found
        return [found[i] for i in rng.choice(len(found), size=self.count, replace=False).tolist()]


#: the separation of the mined list, tiles: the retriever's own (`RetrieverWinEmbedConfig.min_sep_tiles`, `train.retriever_config`)
MINED_MIN_SEP_TILES: float = 1.0
#: how many more than `count` windows the list is asked for, so that `count` are left once the answers and the windows that are no negatives are taken out
MINED_SPARE: int = 64
#: window rows embedded at a time (`RetrieverWinEmbedConfig.band`)
MINED_BAND: int = 256


class WinViTTop(NegativeSource):
    '''The first `count` windows of the CURRENT network's own ranking of the level that label as negatives of the FoV (`Labels.label_windows`): mined once a
    visit (`prepare`), by the inference's path (`WindowEmbeddings.embed`, `Context.separated`); every step of the visit draws that list.'''

    def __init__(self, count: int) -> None:
        super().__init__(count)
        self.said: Dict[str, float] = {}

    @torch.no_grad()
    def prepare(self, visit: WinViTVisit, model: nn.Module, cfg: LabelConfig) -> None:
        from locascope.core.stage2_retrieval.Context import separated                          # noqa: PLC0415
        from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings         # noqa: PLC0415
        was_training: bool = model.training
        model.eval()
        embeddings: WindowEmbeddings = WindowEmbeddings('', MINED_BAND)
        depth: int = self.count + MINED_SPARE
        fovs: List[WinViTFov] = visit.fovs                                                                       # a visit of WinViT's training holds `WinViTFov`s
        shapes: List[Tuple[int, int]] = list(dict.fromkeys(shape_at(fov, rot) for fov in fovs for rot in ROTATIONS))
        # per FoV the pieces of its ranking, all on the GPU until the end: (grid key, rotation, columns of windows, scores [k], flat window indices [k])
        parts: List[List[Tuple[Tuple[int, str], int, int, torch.Tensor, torch.Tensor]]] = [[] for _ in fovs]
        for (a, b) in shapes:
            qs: List[Tuple[int, int]] = [(i, rot) for i, fov in enumerate(fovs) for rot in ROTATIONS if shape_at(fov, rot) == (a, b)]
            e_q: torch.Tensor = torch.stack([model.query(fovs[i].queries[rot].float()) for i, rot in qs])        # [Q, E]
            for gkey, grid in visit.grids.items():
                n_rows: int = int(grid.shape[0]) - a + 1
                n_cols: int = int(grid.shape[1]) - b + 1
                if n_rows <= 0 or n_cols <= 0:
                    continue
                vec: torch.Tensor = embeddings.embed(model, grid, (a, b))                                         # [n_rows, n_cols, E] fp16
                score: torch.Tensor = vec.reshape(n_rows * n_cols, -1).float() @ e_q.T                            # [M, Q]
                vals: torch.Tensor
                idx: torch.Tensor
                vals, idx = torch.topk(score, min(depth, n_rows * n_cols), dim=0)                                 # [k, Q]
                for j, (i, rot) in enumerate(qs):
                    parts[i].append((gkey, rot, n_cols, vals[:, j], idx[:, j]))
                del vec, score                                                                                    # one grid's vectors of one shape are not kept
        new: List[float] = []
        kept_n: List[float] = []
        for i, fov in enumerate(fovs):
            if not parts[i]:
                fov.mined = []
                kept_n.append(0.0)
                new.append(0.0)
                continue
            vals_all: np.ndarray = torch.cat([p[3] for p in parts[i]]).cpu().numpy()                             # one transfer a FoV
            idx_all: np.ndarray = torch.cat([p[4] for p in parts[i]]).cpu().numpy().astype(np.int64)
            sizes: List[int] = [int(p[3].shape[0]) for p in parts[i]]
            grid_of: np.ndarray = np.repeat(np.arange(len(parts[i])), sizes)
            n_cols_of: np.ndarray = np.array([p[2] for p in parts[i]], dtype=np.int64)[grid_of]
            rot_of: np.ndarray = np.array([p[1] for p in parts[i]], dtype=np.int64)[grid_of]
            rows: np.ndarray = idx_all // n_cols_of
            cols: np.ndarray = idx_all % n_cols_of
            origin: np.ndarray = np.empty((len(idx_all), 2), dtype=np.float64)                                   # (xs[col], ys[row]) of each window
            for g, p in enumerate(parts[i]):
                xs, ys = visit.xy[p[0]]
                at: np.ndarray = np.flatnonzero(grid_of == g)
                origin[at, 0] = xs[cols[at]]
                origin[at, 1] = ys[rows[at]]
            order: np.ndarray = np.argsort(-vals_all, kind='stable')
            kept: List[int] = separated(origin[order], rot_of[order], MINED_MIN_SEP_TILES * visit.tile_l0, depth)
            picked: np.ndarray = order[np.array(kept, dtype=np.int64)]
            keys: List[Key] = [(parts[i][int(grid_of[t])][0][0], parts[i][int(grid_of[t])][0][1], int(rows[t]), int(cols[t]), int(rot_of[t])) for t in picked.tolist()]
            lab: Labels = label_windows(window_boxes(visit, fov, keys), np.array([k[4] for k in keys]), keys, fov.where, visit.tile_l0, cfg, 0.0)
            fov.mined = [k for k, is_neg in zip(keys, lab.neg.tolist()) if is_neg][:self.count]                  # the labels' rule says what a negative is
            top: set = set(fov.top)
            kept_n.append(float(len(fov.mined)))
            new.append(float(np.mean([k not in top for k in fov.mined])) if fov.mined else 0.0)
        self.said = {'mined_n': float(np.mean(kept_n)), 'mined_new': float(np.mean(new))}
        model.train(was_training)

    def report(self) -> Dict[str, float]:
        return dict(self.said)

    def draw(self, visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator) -> List[Key]:
        if fov.mined is None:
            raise RuntimeError(f'{fov.slide} L{fov.level} FoV {fov.index}: winvit_top drawn before prepare() mined the visit')
        return list(fov.mined[:self.count])


#: strategy name -> the class (made with its `count`)
NEGATIVES: Dict[str, Callable[[int], NegativeSource]] = {'slidewin_top': SlidewinTop, 'winvit_top': WinViTTop, 'random_level': RandomLevel, 'near_ring': NearRing}


def build_sources(names: Sequence[str], counts: Dict[str, int]) -> List[NegativeSource]:
    '''The sources `names` (keys of `NEGATIVES`), each with its count from `counts`.'''
    out: List[NegativeSource] = []
    for name in names:
        if name not in NEGATIVES:
            raise KeyError(f'no negative source {name!r}; they are {sorted(NEGATIVES)}')
        out.append(NEGATIVES[name](counts[name]))
    return out


@dataclass
class Pool:
    '''The candidate windows of one FoV and their labels (host tensors, `[N]`); `masked` is how many windows offered to the pool were left out as `ignore`
    (`LabelConfig.zones`).'''
    keys: List[Key]
    pos: torch.Tensor
    near: torch.Tensor
    target: torch.Tensor
    masked: int = 0


def label_pool(visit: WinViTVisit, fov: WinViTFov, keys: List[Key], cfg: LabelConfig) -> Pool:
    '''The windows `keys` as the pool of `fov`, with the labels `Labels.label_windows` gives (an answer is only the window itself: `tol_px` 0). The windows
    it calls `ignore` (no negatives: `LabelConfig.zones`) are not in the pool: not in the softmax, not embedded. THE one place a pool is labelled.'''
    boxes: np.ndarray = window_boxes(visit, fov, keys)
    rotation: np.ndarray = np.array([k[4] for k in keys])
    lab: Labels = label_windows(boxes, rotation, keys, fov.where, visit.tile_l0, cfg, 0.0)
    keep: np.ndarray = ~lab.ignore
    return Pool(keys=[k for k, ok in zip(keys, keep.tolist()) if ok], pos=torch.from_numpy(lab.pos[keep]), near=torch.from_numpy(lab.near[keep]),
                target=torch.from_numpy(lab.soft[keep].astype(np.float32)), masked=int(lab.ignore.sum()))


def build_pool(visit: WinViTVisit, fov: WinViTFov, sources: Sequence[NegativeSource], cfg: LabelConfig,
               rng: np.random.Generator) -> Pool:
    '''The answers of `fov` plus what each of `sources` draws, each window once, labelled by `label_pool`.'''
    answers: List[Key] = [k for k, _ in fov.where.answers]
    drawn: List[Key] = [k for s in sources for k in s.draw(visit, fov, rng)]
    return label_pool(visit, fov, list(dict.fromkeys(answers + drawn)), cfg)


def share_pools(visit: WinViTVisit, fovs: Sequence[WinViTFov], pools: Sequence[Pool], count: int, cfg: LabelConfig,
                rng: np.random.Generator) -> List[Pool]:
    '''Each FoV's pool with at most `count` windows of the step's OTHER FoVs' pools added (drawn without replacement, anew each call), labelled as its own
    (`label_pool`): another FoV's window that overlaps this FoV's truth too much is left out (or, with the old zones, is a near window here). A window is lent
    only where both FoVs' windows have the same shape at its rotation. `count` 0 adds nothing and draws nothing from `rng`.'''
    if count <= 0:
        return list(pools)
    shapes: List[Dict[int, Tuple[int, int]]] = [{rot: shape_at(f, rot) for rot in ROTATIONS} for f in fovs]
    out: List[Pool] = []
    for i, fov in enumerate(fovs):
        own: set = set(pools[i].keys)
        lent: List[Key] = list(dict.fromkeys(
            k for j in range(len(fovs)) if j != i
            for k in pools[j].keys
            if k not in own and shapes[i][k[4]] == shapes[j][k[4]]))
        take: int = min(count, len(lent))
        chosen: List[Key] = [lent[t] for t in rng.choice(len(lent), size=take, replace=False).tolist()] if take else []
        added: Pool = label_pool(visit, fov, list(pools[i].keys) + chosen, cfg)
        out.append(replace(added, masked=added.masked + pools[i].masked))            # what its own round left out counts too
    return out


def reference_window(visit: WinViTVisit, fov: WinViTFov, rng: np.random.Generator, within_tiles: float = 1.0) -> Key:
    '''One window uniformly from the answers and the windows at the truth's rotation whose centre is within `within_tiles` tiles of the truth's:
    the window of the slide the decoder reads. Its grid is not the query's (the offsets differ from one draw to the next).'''
    rotation: int = int(fov.where.rotation)
    a, b = shape_at(fov, rotation)
    cx: float
    cy: float
    cx, cy = fov.where.centre
    found: List[Key] = [k for k, _ in fov.where.answers]
    for (region, lattice), g in visit.grids.items():
        xs, ys = visit.xy[(region, lattice)]
        n_rows: int = int(g.shape[0]) - a + 1
        n_cols: int = int(g.shape[1]) - b + 1
        if n_rows <= 0 or n_cols <= 0:
            continue
        centre_x: np.ndarray = xs[None, :n_cols] + b * visit.tile_l0 / 2.0
        centre_y: np.ndarray = ys[:n_rows, None] + a * visit.tile_l0 / 2.0
        near: np.ndarray = np.hypot(centre_x - cx, centre_y - cy) / visit.tile_l0 <= within_tiles
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = np.nonzero(near)
        found += [(region, lattice, int(r), int(c), rotation) for r, c in zip(rows.tolist(), cols.tolist())]
    found = list(dict.fromkeys(found))
    return found[int(rng.integers(0, len(found)))]
