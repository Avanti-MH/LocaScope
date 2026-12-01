'''The candidate windows of a FoV: what the rank loss is a softmax over. Each source of candidates is a strategy in a registry; a window is named
by its key `(region, lattice, row, col, rotation)` (`Labels.Key`, the retriever's `Candidate.key()`), and its labels (answer, near, soft target, ignore) come
from ONE function, `Labels.label_windows`, as everywhere in the second phase.

    NEGATIVES['slidewin_top']   the first `count` candidates of the retriever's list (slidewin's order; wrong rotations included)
    NEGATIVES['random_level']   `count` windows drawn uniformly over the level, at a random rotation each

The candidate set of a FoV is its answers plus what the chosen sources draw, each window once. A window the labels call `ignore` (a zones rule of
`LabelConfig.zones` may leave one out; the `near` rule leaves none) is left out of the pool whatever drew it: the pool is labelled in ONE place,
`label_pool`. A source may also work once a visit (`prepare`) and say what it did (`report`).
'''
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from locascope.training.WinEmbed.Embed import ROTATIONS, EmbedFov, EmbedVisit
from locascope.training.WinEmbed.Labels import Key, LabelConfig, Labels, label_windows


@dataclass
class WinViTFov(EmbedFov):
    '''A FoV as WinViT's training needs it: the query grids and where it was placed (`EmbedFov`), the keys of the retriever's first candidates
    in its order (`top`).'''
    top: List[Key] = field(default_factory=list)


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


#: strategy name -> the class (made with its `count`)
NEGATIVES: Dict[str, Callable[[int], NegativeSource]] = {'slidewin_top': SlidewinTop, 'random_level': RandomLevel}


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
