'''Stage 2 (retrieval)'s candidates: what every retriever's list is made of, and
the frame it is expressed in. The retriever itself is `Retriever.py`; the
stage-1 counterpart is `stage1_estimation/StageInterface.py`; spec.md in this
directory is the design.

Each stage eats the previous stage's output:

    stage 1   est.estimate(query)                  -> EstMppResult
    stage 2   ret.retrieve(EstMppResult, query)    -> RetrievalOutput, its .candidates a CandidateSet
    stage 3   loc.localize(query, CandidateSet, topk) -> LocalizationResultSet
              (stage3_localization/StageInterface.py)

A `Candidate` holds only what retrieval found -- which window, at which
rotation, how strongly. Everything derivable (pixel position, window size,
rank) is left out and derived through the `CandidateSet` it came in, which
carries the frame those indices mean something in: the regions' grids, the
level and the ds. One formula each, so the bench, the figures, the pipeline
and stage 3 cannot disagree about where a candidate is.

POSITIONS ARE LEVEL-0, AND FRACTIONAL WHERE THEY ARE NOT A READ ORIGIN.
openslide samples level n at x / ds with the fraction interpolated (measured
in diag_read_exp.py's phase flow), so a level-n position written as
int(region.x / ds) is off by that fraction of a level pixel -- about 1 um at
BRACS level 1, 4 um at level 2. `origin_l0` is the level-0 integer a read of
the window starts at, `PatchGrid.tile_origin_l0`; nothing here truncates.
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Sequence, Tuple

if TYPE_CHECKING:       # annotations only: nothing here is imported at run time
    from locascope.core.tiles.PatchingLib import PatchGrid


#: The rotations a retriever tries, in degrees; the query is turned by these
#: before matching, so a 90/270 window has the query's rows and cols swapped.
ROTATIONS = (0, 90, 180, 270)


@dataclass(frozen=True)
class Candidate:
    '''One scored window. Identity is the first five fields: two methods
    found the same window exactly when those five are equal.

    `row`, `col` are the window's top-left tile on `lattice` of region
    `region_index`'s grid; `lattice` is 'main' or 'offset' (the main lattice
    shifted half a tile on both axes).'''
    region_index: int
    lattice: str
    row: int
    col: int
    rotation: int
    score: float

    def key(self) -> Tuple[int, str, int, int, int]:
        return (self.region_index, self.lattice, self.row, self.col, self.rotation)

    def shift_px(self) -> Tuple[int, int]:
        '''(dx, dy) in LEVEL px that a refining method moved the window off its
        lattice origin; (0, 0) for a window that sits on its lattice.
        `CandidateSet.origin_l0` adds it, so the one formula for a position
        stays one formula.'''
        return (0, 0)

    def span_tiles(self) -> Optional[Tuple[int, int]]:
        '''(rows, cols) this candidate's own size in tiles; None = the size is the
        query's tile grid (an ordinary window). `CandidateSet.window_tiles` asks it
        first, so a candidate bigger than a window (`BoxCandidate`) is sized in one
        place.'''
        return None

    def read_tiles(self, query_w: int, query_h: int, tile: int) -> Tuple[int, int]:
        '''(rows, cols) stage 3 reads of this candidate, padding not included. An
        ordinary window: the UNROTATED query rounded up to whole tiles.'''
        return -(-int(query_h) // tile), -(-int(query_w) // tile)

    def fallback_px(self, query_w: int, query_h: int, tile: int) -> Tuple[float, float]:
        '''(w, h) in level px: when a fit fails, the answer falls back to this
        candidate's origin plus half of this size. An ordinary window: the ROTATED
        query's size.'''
        if self.rotation in (90, 270):
            return float(query_h), float(query_w)
        return float(query_w), float(query_h)

    def extra(self) -> Dict[str, Any]:
        '''What this kind of candidate carries beyond the six fields, as table
        columns. A subclass adds fields for what only its method knows and
        names them here; the base class has none.'''
        return {}


@dataclass(frozen=True)
class RerankedCandidate(Candidate):
    '''A candidate a reranker handed back. `score` is the last phase's;
    `first_score` and `first_rank` are what the FIRST phase (the retriever,
    a union included) gave this window -- not an intermediate reranker's -- so
    a caller can tell a window the reranker pulled up from one the retriever
    already had on top. Defaults only so subclasses can add fields after them.'''
    first_score: float = 0.0
    first_rank: int = 0

    def extra(self) -> Dict[str, Any]:
        return dict(first_score=self.first_score, first_rank=self.first_rank)


@dataclass(frozen=True)
class ShiftedCandidate(RerankedCandidate):
    '''A window moved off its lattice by `shift` = (dx, dy) level px (a
    sub-tile refinement). Identity (`key`) stays the lattice window it came
    from: two shifts of one window are one hypothesis.'''
    shift: Tuple[int, int] = (0, 0)

    def shift_px(self) -> Tuple[int, int]:
        return (int(self.shift[0]), int(self.shift[1]))

    def extra(self) -> Dict[str, Any]:
        return dict(super().extra(), dx=int(self.shift[0]), dy=int(self.shift[1]))


@dataclass(frozen=True)
class BoxCandidate(RerankedCandidate):
    '''Neighbouring windows merged into one box (`RetrieverMergeBoxes`). `row`,
    `col` are the box's top-left tile on the main lattice; `span` is its (rows,
    cols) in tiles. `rotation`, `score`, `first_score`, `first_rank` are the
    seed's (the best member's); identity (`key`) stays the first five fields.
    `members` is how many windows were merged (the seed counts 1; a neighbour
    the `nms` recipe dropped counts too); `rotations` the rotations the members
    had, by each one's best rank (nothing reads it yet).'''
    span: Tuple[int, int] = (0, 0)
    members: int = 1
    rotations: Tuple[int, ...] = ()

    def span_tiles(self) -> Optional[Tuple[int, int]]:
        return (int(self.span[0]), int(self.span[1]))

    def read_tiles(self, query_w: int, query_h: int, tile: int) -> Tuple[int, int]:
        return (int(self.span[0]), int(self.span[1]))

    def fallback_px(self, query_w: int, query_h: int, tile: int) -> Tuple[float, float]:
        return (float(self.span[1] * tile), float(self.span[0] * tile))

    def extra(self) -> Dict[str, Any]:
        return dict(super().extra(), span_rows=int(self.span[0]), span_cols=int(self.span[1]),
                    members=int(self.members), rotations=' '.join(str(r) for r in self.rotations))


@dataclass(frozen=True)
class TokenMatchCandidate(RerankedCandidate):
    '''A window verified on patch tokens: how many of the token matches agree on
    one similarity transform, and their share of the tokens compared.'''
    n_inliers: int = 0
    inlier_ratio: float = 0.0

    def extra(self) -> Dict[str, Any]:
        return dict(super().extra(), n_inliers=self.n_inliers,
                    inlier_ratio=self.inlier_ratio)


@dataclass(frozen=True)
class VoteCandidate(Candidate):
    '''A window found by tile voting: the weight the tiles voted for it with.'''
    votes: float = 0.0

    def extra(self) -> Dict[str, Any]:
        return dict(votes=self.votes)


@dataclass(frozen=True)
class CandidateSet:
    '''Candidates by descending score -- position in `candidates` is the rank
    -- and the frame they are expressed in.

    `grids[i]` is region i's PatchGrid (made by `PatchGrid.for_region`, so it
    knows its level-0 origin). Nothing the next stage can get from its own
    input is here: the tile size is each grid's own, and a window's size is
    the query's tile grid, which travels beside the set as the query itself
    -- the methods that need it take the UNROTATED QueryPatchContainer.

    `level` and `ds` are the level the candidates were found at. It is the
    level stage 1 routed to unless that level could not hold the query: the
    retriever then goes finer, one level at a time. `irretrievable_lvl` are the
    levels it found unsearchable (the routed one included, and every coarser
    level that fit-monotonicity rules out with it) and `alter_lvl` the other
    levels it tried, in order; the last of them is `level`. Comparing `level`
    with stage 1's `chosen_level` tells whether it moved. A set with no
    candidates means no level could be searched.'''
    candidates: Tuple[Candidate, ...]
    level: int
    ds: float
    grids: Tuple[PatchGrid, ...]
    irretrievable_lvl: Tuple[int, ...]
    alter_lvl: Tuple[int, ...]

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, rank: int) -> Candidate:
        return self.candidates[rank]

    def __iter__(self):
        return iter(self.candidates)

    @property
    def best(self) -> Candidate:
        return self.candidates[0]

    # ── the one place a candidate becomes a position ─────────────────────────

    def window_tiles(self, c: Candidate, query) -> Tuple[int, int]:
        '''(rows, cols) of the window: `query`'s tile grid (the UNROTATED
        QueryPatchContainer), transposed at 90 and 270 degrees because the
        query was turned before matching.

        The grid is the query's own cut, so its tile size has to be the one
        the region grids were cut at -- otherwise the count is of other tiles
        and the window comes out the wrong size without any error.'''
        q, ts = query.grid, self.grids[c.region_index].tile_size
        if q.tile_size != ts:
            raise ValueError(f'query cut at {q.tile_size} px tiles, the '
                             f"candidates' grid at {ts}")
        span: Optional[Tuple[int, int]] = c.span_tiles()
        if span is not None:
            return span
        if c.rotation in (90, 270):
            return q.grid_cols, q.grid_rows
        return q.grid_rows, q.grid_cols

    def window_local(self, c: Candidate) -> Tuple[int, int]:
        '''Level px of the window's top-left from its region's own origin,
        shift included.'''
        grid = self.grids[c.region_index]
        x, y = grid.tile_origin(c.lattice, c.row, c.col)
        dx, dy = c.shift_px()
        return x - grid.x_offset + dx, y - grid.y_offset + dy

    def origin_l0(self, c: Candidate) -> Tuple[int, int]:
        '''Level-0 integer a read of the window starts at: its lattice tile's
        origin, plus the shift a refining method gave it (level px times ds,
        rounded; none for a window on its lattice).'''
        x, y = self.grids[c.region_index].tile_origin_l0(c.lattice, c.row, c.col)
        dx, dy = c.shift_px()
        if dx or dy:
            return x + int(round(dx * self.ds)), y + int(round(dy * self.ds))
        return x, y

    def window_l0(self, c: Candidate, query) -> Tuple[float, float]:
        '''(w, h) of the window in level-0 px.'''
        rows, cols = self.window_tiles(c, query)
        tile = self.grids[c.region_index].tile_size
        return cols * tile * self.ds, rows * tile * self.ds

    def centre_l0(self, c: Candidate, query) -> Tuple[float, float]:
        '''Centre of the window, level-0, fractional.'''
        (x, y), (w, h) = self.origin_l0(c), self.window_l0(c, query)
        return x + w / 2.0, y + h / 2.0

    def rows(self, query) -> list:
        '''The set as table rows, rank first (1 is the best): each window's
        identity, its score and its level-0 box. `query` is the UNROTATED
        QueryPatchContainer, as for `window_l0`.'''
        out = []
        for rank, c in enumerate(self.candidates, 1):
            (x, y), (w, h) = self.origin_l0(c), self.window_l0(c, query)
            out.append(dict(rank=rank, region=c.region_index, lattice=c.lattice,
                            row=c.row, col=c.col, rotation=c.rotation,
                            score=c.score, x0=x, y0=y, w0=w, h0=h, **c.extra()))
        return out


# ── what a stage 2 method keeps for its search, and the one place it is measured ──────────────────────────

class MapHolder(Protocol):
    '''What a stage 2 method says of the map it keeps for the whole search (a retriever, or the Full Scan baseline). Both answers are the
    method's own: the tensors it holds, and the same size worked out from its settings, so a reader sees the formula and not only the sum.'''

    def map_tensors(self) -> Sequence[Any]:
        '''The map tensors held for the search (torch tensors or numpy arrays); none by default.'''

    def map_formula_bytes(self) -> int:
        '''Cells x values a cell x bytes a value, from the grids and the config, not from the tensors above.'''


def nbytes_of(t: Any) -> int:
    '''Bytes of a torch tensor (`numel * element_size`) or a numpy array (`nbytes`).'''
    if hasattr(t, 'element_size'):
        return int(t.numel()) * int(t.element_size())
    return int(t.nbytes)


def map_bytes(obj: Any) -> int:
    '''In-memory bytes of every tensor / array `obj` keeps: a tensor or ndarray itself (`nbytes_of`), or the sum over the values of a dict and
    the items of a list, tuple or set, to any depth. Anything else (a number, a string, None) holds none. Measures only: a map is not stored.'''
    if hasattr(obj, 'element_size') or hasattr(obj, 'nbytes'):
        return nbytes_of(obj)
    if isinstance(obj, dict):
        return sum(map_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(map_bytes(v) for v in obj)
    return 0


def host_rss_bytes() -> int:
    '''This process's resident set, from /proc/self/status (VmRSS, kB)'''
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('/proc/self/status has no VmRSS')


class Stage2Memory:
    '''THE one measuring point of stage 2's memory, for every method and the Full Scan baseline: wrap each stage 2 call in `enter()` / `leave(cs)`,
    then `report(holder)` is the `memory` object of the stage 2 record. Only observes: no number of a list and no id depends on it.

    `gpu_peak_bytes` is the largest `torch.cuda.max_memory_allocated()` over the calls (the peak is reset at each `enter`, so what the map
    already holds counts); `host_rss_delta_bytes` is the process's RSS after the last call minus before the first; `searched_px2` is the area
    searched in level-0 px^2 (the regions' grids, grown boxes included), summed over the distinct levels searched, because `map_bytes` sums over
    the levels kept.'''

    def __init__(self) -> None:
        self._rss0: Optional[int] = None
        self._rss1: int = 0
        self._gpu_peak: int = 0
        self._area_by_level: Dict[int, float] = {}

    def enter(self) -> None:
        import torch                                                  # noqa: PLC0415
        if self._rss0 is None:
            self._rss0 = host_rss_bytes()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def leave(self, cs: Optional['CandidateSet']) -> None:
        '''End of a call; `cs` is the list it made (None: it made none).'''
        import torch                                                  # noqa: PLC0415
        self._rss1 = host_rss_bytes()
        if torch.cuda.is_available():
            self._gpu_peak = max(self._gpu_peak, int(torch.cuda.max_memory_allocated()))
        if cs is not None:
            self._area_by_level[int(cs.level)] = sum(float(g.width) * float(g.height) for g in cs.grids) * float(cs.ds) ** 2

    def report(self, holder: MapHolder) -> Dict[str, Any]:
        '''The `memory` object of the stage 2 record of `holder`'s phase.'''
        held: List[Any] = list(holder.map_tensors())
        return dict(map_bytes=sum(nbytes_of(t) for t in held),
                    map_shape=[list(t.shape) for t in held],
                    map_dtype=sorted({str(t.dtype) for t in held}),
                    map_formula_bytes=int(holder.map_formula_bytes()),
                    gpu_peak_bytes=self._gpu_peak,
                    host_rss_delta_bytes=self._rss1 - (self._rss0 if self._rss0 is not None else self._rss1),
                    searched_px2=sum(self._area_by_level.values()))
