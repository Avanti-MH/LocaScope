"""Merge: a second-phase method -- the neighbouring windows of the list merged into boxes. The list it hands on is of boxes, best seed first.

    r   = RetrieverMergeBoxes(MERGE_RECIPES['seed'], device).build(wsi, mask)
    out = r.retrieve(upstream_output, shot_img)           # a RetrievalOutput of `BoxCandidate`s

The first few hundred windows of a stage 2 list are mostly the same place guessed again (overlapping or next to each other), and each takes
one of stage 3's slots, which reads two tiles around a window anyway: most of the pixels it reads are the neighbour's. Here the windows
that touch are put in one box, so the same K slots cover more places. Only the geometry of the list is used -- nothing is learned and no
photo content is read -- so it serves any first phase and any encoder.

THE RULE (one algorithm, three recipes)
  Read the first `topk_in` windows, best first. A window's rectangle is its footprint (rotated, shift included), level px, from its region's
  own origin. "Next to" = same region and a gap of at most `gap_tiles` tiles on both axes (overlapping = 0). A window next to no box's
  reference rectangle is the SEED of a new box; one next to several goes to the best-ranked box. A box is never merged with a box. The box
  is the hull of its members, snapped outward to whole tiles of the main lattice and kept inside its region. Its rank is its seed's, and its
  `score`, `rotation`, `first_score`, `first_rank` are the seed's (the score is the best member's, not weighted by the members' number).
  Windows of different rotations, lattices (main / offset) and shifted ones merge; windows of different regions do not.

THE THREE RECIPES (they differ in `adjacent_to`, `grow`, `cap_sides` only)
  seed   the main one: a window joins the box whose SEED it is next to (not the box as it has grown), and the box grows. No chaining, so
         no size limit is needed: a box is at most the seed plus a gap and a window's long side on each side.
  nms    the control: same neighbours, but they are dropped; the box is the seed's one window. (Non-maximum suppression.)
  g1c4   the control: a window joins the box as it has grown (snowballing), as long as each side stays within `cap_sides` times the seed's
         tiles on that side; a window that would break the cap tries the next box, else starts one.

`members` of a box is the windows merged into it (the seed is 1; the neighbours `nms` dropped count too), `rotations` the rotations its
members had, by each one's best rank. Nothing reads `rotations` yet. A box is a `BoxCandidate`, which tells stage 3 how big it is
(`read_tiles`, `fallback_px`), so stage 3 reads a box as it reads a window.

Real photos only validate this: no number here was chosen on them.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from locascope.core.config.ConfigIdentity import register
from locascope.core.stage2_retrieval.Context import firsts, query_array
from locascope.core.stage2_retrieval.Retriever import Extra, RetrievalOutput, Retriever, RetrieverConfig
from locascope.core.stage2_retrieval.StageInterface import BoxCandidate, Candidate, CandidateSet
from locascope.core.tiles.PatchingLib import QueryPatchContainer

#: what `adjacent_to` may name: the rectangle a window is compared with -- the box's seed, or the box as it has grown
ADJACENT_TO: Tuple[str, ...] = ('seed', 'box')


@register('retriever_merge_boxes')
@dataclass(frozen=True)
class RetrieverMergeBoxesConfig(RetrieverConfig):
    """`topk_in` the windows read from the list before; `gap_tiles` how far apart two windows may be and still be neighbours (tiles, both
    axes); `adjacent_to` what a window is compared with (`ADJACENT_TO`); `grow` whether a neighbour joins the box (True) or is dropped
    (False); `cap_sides` the most a box may reach on each side, in times the seed's tiles on that side (0: no limit); `tile_size` the
    lattice's tile, which has to be the list's."""
    topk_in:     int   = 300
    gap_tiles:   float = 1.0
    adjacent_to: str   = 'seed'
    grow:        bool  = True
    cap_sides:   float = 0.0
    tile_size:   int   = 256

    BASELINE = {'topk_in': 300, 'gap_tiles': 1.0, 'adjacent_to': 'seed', 'grow': True, 'cap_sides': 0.0, 'tile_size': 256}
    VERSION = 0

    @property
    def arm_op(self) -> str:
        """The arm's operation: the recipe of `MERGE_RECIPES` this config is, whatever its `topk_in` (that is the arm's `@K`); what the arm
        writes after `+` and `Naming` files the entry under."""
        for name, recipe in MERGE_RECIPES.items():
            if dataclasses.replace(recipe, topk_in=self.topk_in) == self:
                return name
        raise ValueError(f'{self} is none of the recipes {tuple(MERGE_RECIPES)} (at any topk_in): it has no arm name')

    def __post_init__(self) -> None:
        if self.topk_in < 1:
            raise ValueError(f'topk_in must be >= 1, got {self.topk_in}')
        if self.gap_tiles < 0:
            raise ValueError(f'gap_tiles must be >= 0, got {self.gap_tiles}')
        if self.adjacent_to not in ADJACENT_TO:
            raise ValueError(f'adjacent_to must be one of {ADJACENT_TO}, got {self.adjacent_to!r}')
        if self.cap_sides != 0 and self.cap_sides < 1:
            raise ValueError(f'cap_sides must be 0 (no limit) or >= 1, got {self.cap_sides}')
        if self.tile_size < 1:
            raise ValueError(f'tile_size must be >= 1, got {self.tile_size}')


#: `--stage2 merge:<name>` and an arm's `Merge::raw+<name>`; every field written out (the recipe lint)
MERGE_RECIPES: Dict[str, RetrieverMergeBoxesConfig] = {
    'seed': RetrieverMergeBoxesConfig(topk_in=300, gap_tiles=1.0, adjacent_to='seed', grow=True,  cap_sides=0.0, tile_size=256),
    'nms':  RetrieverMergeBoxesConfig(topk_in=300, gap_tiles=1.0, adjacent_to='seed', grow=False, cap_sides=0.0, tile_size=256),
    'g1c4': RetrieverMergeBoxesConfig(topk_in=300, gap_tiles=1.0, adjacent_to='box',  grow=True,  cap_sides=4.0, tile_size=256),
}


# ══════════════════════════════════════════════════════════════════════════════
#  the merge: a pure function (no slide, no torch)
# ══════════════════════════════════════════════════════════════════════════════

#: x0, y0, x1, y1 in level px from the region's own origin; x1 and y1 are not part of the rectangle
Rect = Tuple[int, int, int, int]


@dataclass
class Box:
    """A box being made: its region, its seed's rectangle (never changes), its hull (grows when the recipe grows), the seed's place in the
    list that was read, how many windows it holds and their rotations in the order they came."""
    region: int
    seed: Rect
    hull: Rect
    best: int
    members: int
    rotations: List[int]


def union(a: Rect, b: Rect) -> Rect:
    """The smallest rectangle holding both."""
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def gap_of(a: Rect, b: Rect) -> int:
    """The gap between two rectangles: the larger of the two axes' gaps (0 when they overlap)."""
    return max(0, a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3])


def snapped(r: Rect, tile: int, bound: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """`(row0, col0, row1, col1)`: the rectangle snapped outward to the main lattice's tiles and kept inside the region's `(grid_rows,
    grid_cols)`; row1 and col1 are not part of it."""
    return (max(0, r[1] // tile), max(0, r[0] // tile), min(-(-r[3] // tile), bound[0]), min(-(-r[2] // tile), bound[1]))


def merge_boxes(regions: Sequence[int], rects: Sequence[Rect], rotations: Sequence[int], seed_tiles: Sequence[Tuple[int, int]],
                bounds: Sequence[Tuple[int, int]], tile: int, cfg: RetrieverMergeBoxesConfig) -> List[Box]:
    """The boxes of windows given best first: `regions[i]`, `rects[i]`, `rotations[i]` the i-th window's; `seed_tiles[i]` its (rows, cols)
    as it lies (rotated); `bounds[r]` region r's main-lattice (grid_rows, grid_cols). Every window is counted in exactly one box; the
    boxes come in the order of their seeds."""
    gap: int = int(round(cfg.gap_tiles * tile))
    boxes: List[Box] = []
    i: int
    for i in range(len(rects)):
        home: Optional[Box] = None
        b: Box
        for b in boxes:                                           # in the order the boxes were made = by seed rank
            if b.region != regions[i]:
                continue
            ref: Rect = b.seed if cfg.adjacent_to == 'seed' else b.hull
            if gap_of(rects[i], ref) > gap:
                continue
            if cfg.grow and cfg.cap_sides:
                grown: Tuple[int, int, int, int] = snapped(union(b.hull, rects[i]), tile, bounds[b.region])
                seed_rows: int = seed_tiles[b.best][0]
                seed_cols: int = seed_tiles[b.best][1]
                if grown[2] - grown[0] > math.ceil(cfg.cap_sides * seed_rows) or grown[3] - grown[1] > math.ceil(cfg.cap_sides * seed_cols):
                    continue                                      # joining would pass the cap: the next box
            home = b
            break
        if home is None:
            boxes.append(Box(regions[i], rects[i], rects[i], i, 1, [rotations[i]]))
            continue
        home.members += 1
        if rotations[i] not in home.rotations:
            home.rotations.append(rotations[i])
        if cfg.grow:
            home.hull = union(home.hull, rects[i])
    return boxes


# ══════════════════════════════════════════════════════════════════════════════
#  the retriever
# ══════════════════════════════════════════════════════════════════════════════

class RetrieverMergeBoxes(Retriever):
    """Stage 2 method `merge`: the windows of the list before it merged into boxes (the module's docstring: the rule, the three recipes, why
    the main one is centred on the seed). It reads no slide pixel and no feature."""

    UPSTREAM = (RetrievalOutput,)

    def __init__(self, cfg: RetrieverMergeBoxesConfig, device: Optional[Any] = None, **kwargs: Any) -> None:
        """`kwargs` are what the pipeline hands every phase (`encoders`, `multi_gpu`, `read_workers`, `feature_store`); the encoders and the
        slide's reader are of no use here."""
        super().__init__(cfg, device, encoders=kwargs.get('encoders'), multi_gpu=bool(kwargs.get('multi_gpu', False)))
        self.cfg: RetrieverMergeBoxesConfig = cfg

    def run_candidates(self, upstream: RetrievalOutput, query: np.ndarray) -> RetrievalOutput:
        boxes: CandidateSet
        merge_s: float
        boxes, merge_s = timed_merge(upstream.candidates, query, self.cfg)
        return RetrievalOutput(candidates=boxes, extras={'merge_s': Extra('merge_s', (), merge_s)}, parent=upstream)


def merged_candidates(cs: CandidateSet, query: np.ndarray, cfg: RetrieverMergeBoxesConfig) -> CandidateSet:
    """The boxes `cfg` makes of the first `cfg.topk_in` windows of `cs`, best seed first: a CandidateSet of `BoxCandidate`s in `cs`'s
    frame. `cs` itself when it is empty. Pure: no slide, no feature. The one owner of the merge: stage 2's `Merge` phase and stage 3's
    `cascade-list` both call it (through `timed_merge`)."""
    if not len(cs):
        return cs
    tile: int = int(cs.grids[0].tile_size)
    if tile != cfg.tile_size:
        raise ValueError(f'the list is of {tile} px tiles, the config merges {cfg.tile_size} px tiles')
    # the query's own tile grid: what `CandidateSet.window_tiles` reads a window's (rows, cols) from
    qc: QueryPatchContainer = QueryPatchContainer(query_array(query))
    qc.extract_all(tile_size=tile, overlap=True)
    take: Tuple[Candidate, ...] = cs.candidates[:int(cfg.topk_in)]
    regions: List[int] = []
    rects: List[Rect] = []
    rots: List[int] = []
    seed_tiles: List[Tuple[int, int]] = []
    c: Candidate
    for c in take:
        local: Tuple[int, int] = cs.window_local(c)                 # level px, shift included
        shape: Tuple[int, int] = cs.window_tiles(c, qc)
        regions.append(int(c.region_index))
        rots.append(int(c.rotation))
        seed_tiles.append((int(shape[0]), int(shape[1])))
        rects.append((int(local[0]), int(local[1]), int(local[0]) + int(shape[1]) * tile, int(local[1]) + int(shape[0]) * tile))
    bounds: List[Tuple[int, int]] = [(int(g.grid_rows), int(g.grid_cols)) for g in cs.grids]
    first_score: List[float]
    first_rank: List[int]
    first_score, first_rank = firsts(cs)
    out: List[BoxCandidate] = []
    b: Box
    for b in merge_boxes(regions, rects, rots, seed_tiles, bounds, tile, cfg):
        seed: Candidate = take[b.best]
        snap: Tuple[int, int, int, int] = snapped(b.hull, tile, bounds[b.region])
        if snap[2] <= snap[0] or snap[3] <= snap[1]:
            raise ValueError(f'the box of window {b.best} (region {b.region}) is empty after snapping to its region: '
                             f'rows [{snap[0]}, {snap[2]}), cols [{snap[1]}, {snap[3]})')
        out.append(BoxCandidate(b.region, 'main', snap[0], snap[1], int(seed.rotation), float(seed.score),
                                first_score=first_score[b.best], first_rank=first_rank[b.best],
                                span=(snap[2] - snap[0], snap[3] - snap[1]), members=b.members, rotations=tuple(b.rotations)))
    return dataclasses.replace(cs, candidates=tuple(out))


def timed_merge(cs: CandidateSet, query: np.ndarray, cfg: RetrieverMergeBoxesConfig) -> Tuple[CandidateSet, float]:
    """`merged_candidates` and the wall seconds it took (`merge_s`): the one place the merge is timed, for stage 2's `Merge` phase (the
    `merge_s` extra of its output) and stage 3's `cascade-list` (the `merge_s` column of each pass's rows)."""
    t0: float = time.perf_counter()
    boxes: CandidateSet = merged_candidates(cs, query, cfg)
    return boxes, time.perf_counter() - t0


__all__ = ['ADJACENT_TO', 'Box', 'MERGE_RECIPES', 'Rect', 'RetrieverMergeBoxes', 'RetrieverMergeBoxesConfig', 'gap_of', 'merge_boxes',
           'merged_candidates', 'snapped', 'timed_merge', 'union']
