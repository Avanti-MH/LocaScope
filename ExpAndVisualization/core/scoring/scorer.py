"""The one scorer: every feature's scores of a cell's queries, positives, soft positives and negatives, written as leaves of the score cache (`core/scorecache.py`); the card
(`card.py`) reads nothing else.

`TileScorer` (`SCORERS['tile']`) scores tiles with the feature providers (`features.FEATURES`: fm, phase, coae, ...). A cell's candidate array is ONE object
(the pool's tiles, then each query's positive, then each query's soft positives): a provider memoises its features of it (`features.Memo`), so each feature
reads and encodes the cell's negatives once and scores every query, source and quarter turn against them. Features exist in this process's memory only.

The leaves (what each holds, the tree, the record) are described in the docstring of `core/scorecache.py`. `fill` opens a cell once and scores only the leaves that are not hits;
RUN 'fresh' scores the leaves asked for this time again, every other leaf stays.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
import torch

from locascope.core.slides.SlideReader import SlideReader

from ExpAndVisualization.core.contract import ID_SOURCE, TILE, FeatureIdentity, FeatureProvider
from ExpAndVisualization.core.evalsets.sets import EvalSet, Pool, query_topleft
from ExpAndVisualization.core.features.registry import build_feature, feature_identity, release_memos, score_kind
from ExpAndVisualization.core.evalsets.context import READ_WORKERS, QueryContext, each_query, read_tiles
from ExpAndVisualization.core.evalsets.queries import tile_queries
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.scoring.prefetch import prefetched
from ExpAndVisualization.core.scoring.timing import (STAGE_BATCH, STAGE_FRAME, STAGE_QUERY, STAGE_READ, STAGE_SCATTER, STAGE_SCORE, STAGE_STATUS, STAGE_TWINS, STAGE_WAIT,
                                                     STAGE_WRITE, StageClock)
from ExpAndVisualization.core.scorecache import FRAME_ID, Need, ScoreEntry, frame_entry, frame_record, leaf_entry, leaf_record, leaf_status, write_leaf
from ExpAndVisualization.core.slides.reading import open_slide

CHUNK: int = 256                                       # query tiles a `score_many` call
TWIN_BATCH: int = 2048                                 # tiles of a twin batch (the candidates and the queries of one `score_many` call)
JOB: str = os.environ.get('SLURM_JOB_ID', '')

Row = Tuple[str, str]                                   # (source, 'scores' | 'turns')
Leaves = Dict[Row, Dict[str, np.ndarray]]               # the arrays of each leaf scored
TwinLeaves = Dict[Tuple[str, ...], Dict[str, np.ndarray]]


@dataclass
class Wanted:
    """What one cell lacks, per feature, in the order asked."""
    rows: Dict[str, List[Row]]                          # feature -> its missing (source, kind)
    twins: Dict[str, List[Tuple[str, ...]]]             # feature -> its missing twin groups

    def features(self) -> List[str]:
        return list(dict.fromkeys(list(self.rows) + list(self.twins)))

    def sources(self) -> List[str]:
        """Every source a query tile is needed of (first seen first)."""
        return list(dict.fromkeys([s for rs in self.rows.values() for s, _ in rs] + [s for gs in self.twins.values() for g in gs for s in g]))

    def turn_sources(self) -> List[str]:
        return list(dict.fromkeys(s for rs in self.rows.values() for s, kind in rs if kind == 'turns'))


@dataclass(frozen=True)
class FillOptions:
    """How a fill runs, never what it computes: no field changes a score. Built once by the entry point (`experiment.fill_options`)."""
    cells: Tuple[str, ...] = ()            # the cells scored; () = every cell of the set
    workers: int = READ_WORKERS            # threads that read slide tiles and make query tiles
    ahead: int = 1                         # cells loaded ahead of the one being scored (0 = none)


@dataclass
class CellJob:
    """One cell that lacks leaves: what `fill` plans before any cell is read."""
    cell: str
    missing: List[Need]
    wanted: Wanted
    clock: StageClock


def set_block(es: EvalSet) -> Dict[str, Any]:
    """The settings of the set a frame record keeps (what `ScoreCell.meta` hands the card)."""
    return {'radii': es.config['radii'], 'dirs': es.config['dirs'], 'stride': es.config['pool']['stride'], 'tile_px': es.config['tile_px'],
            'scope': es.config['pool']['scope'], 'exclude': es.config['exclude'], 'mode': es.config['mode']}


class CellScorer:
    """What `Experiment` needs of a scorer: `fill` writes the leaves that are not hits; a subclass loads a cell (ahead, off the scoring thread), opens it and scores one feature at a time."""

    def identity_of(self, feature: str) -> FeatureIdentity:
        """What the scores of `feature` depend on, without building it."""
        raise NotImplementedError

    @staticmethod
    def self_score(feature: str) -> Optional[float]:
        """The score of a tile with itself for `feature`; None = measured on the source `wsi:raw` of the same cell."""
        raise NotImplementedError

    @staticmethod
    def pool_rankable(feature: str) -> bool:
        """Whether the scores of `feature` can be ranked against a pool (False = twins only)."""
        raise NotImplementedError

    def info(self, feature: str) -> Dict[str, Any]:
        """What a leaf's record says of the feature beside its identity (fov: the lattice)."""
        raise NotImplementedError

    def load(self, es: EvalSet, cell: str, wanted: Wanted, clock: StageClock, options: FillOptions) -> Any:
        """What the cell needs that no scorer state is part of: the slide reads, the query images. May run on the prefetch thread, a cell ahead of the scoring: it builds and
        touches no provider, window scorer, encoder or memo. Its blocks are timed on `clock`."""
        raise NotImplementedError

    def open(self, loaded: Any, wanted: Wanted, clock: StageClock) -> Any:
        """The cell's context for `score` / `score_twins`, made of `loaded` on the scoring thread: everything that needs the scorer's state (the providers built, the models bound,
        the tiles encoded). The context keeps `clock`."""
        raise NotImplementedError

    def frame(self, ctx: Any) -> Dict[str, np.ndarray]:
        """The arrays no feature changes (`scorecache.FRAME_ARRAYS`)."""
        raise NotImplementedError

    def score(self, ctx: Any, feature: str, rows: List[Row]) -> Tuple[List[str], Leaves]:
        """(the measures, the leaves of exactly `rows`)."""
        raise NotImplementedError

    def score_twins(self, ctx: Any, feature: str, groups: List[Tuple[str, ...]]) -> Tuple[List[str], TwinLeaves]:
        raise NotImplementedError

    def fill(self, es: EvalSet, needs: Sequence[Need], made_by: str, run: str, options: FillOptions = FillOptions()) -> int:
        """Write the leaves of `needs` that are not hits (RUN 'fresh': every one asked): what each cell lacks is planned first, the cells are loaded ahead on one thread
        (`options.ahead`), opened and scored here, a leaf on disk as soon as it is scored, a cell let go when its leaves are written. Returns the number of leaves written."""
        set_key: str = es.root.name
        asked: List[Need] = list(dict.fromkeys(needs))
        identities: Dict[str, FeatureIdentity] = {f: self.identity_of(f) for f in dict.fromkeys(n.feature for n in asked)}      # each feature once
        records: Dict[Need, Dict[str, Any]] = {n: leaf_record(es.set_id, n, identities[n.feature].content, identities[n.feature].versions) for n in asked}
        unknown: List[str] = [c for c in options.cells if c not in es.cells()]
        if unknown:
            raise ValueError(f'no cell {unknown} in {set_key}; the cells are {es.cells()}')
        cells: List[str] = [c for c in es.cells() if not options.cells or c in options.cells]
        t_fill: float = time.time()
        written: int = 0
        job_clock: StageClock = StageClock()                # the whole call; each cell has its own clock, merged into it when the cell is done

        def entry_of(cell: str, n: Need) -> ScoreEntry:
            return leaf_entry(made_by, set_key, es.set_id, cell, n.feature, n.kind)

        # 1. the plan: what each cell lacks (the scoring thread; nothing is read of a slide)
        plan: List[CellJob] = []
        cell: str
        n: Need
        f: str
        for cell in cells:
            clock: StageClock = StageClock()
            missing: List[Need] = []
            with clock.time(STAGE_STATUS):
                for n in asked:
                    status: str
                    why: List[str]
                    status, why = leaf_status(entry_of(cell, n), n, records[n])
                    if status == 'stale':
                        print(f'cell {cell}: {n.feature} {n.kind} {n.name}: stale: {"; ".join(why)}', flush=True)
                    if run == 'fresh' or status != 'hit':
                        missing.append(n)
            if not missing:
                job_clock.merge(clock)
                continue
            # the self score of a feature that measures it is read on ID_SOURCE: that leaf must exist or be asked now
            for f in dict.fromkeys(m.feature for m in missing if m.kind == 'scores'):
                if self.self_score(f) is None:
                    own: Need = Need(f, 'scores', ID_SOURCE)
                    if own not in missing and leaf_status(entry_of(cell, own), own, leaf_record(es.set_id, own, identities[f].content, identities[f].versions))[0] != 'hit':
                        raise ValueError(f'{f}: the self score is measured on {ID_SOURCE}; add that source')
            wanted: Wanted = Wanted({}, {})
            for n in missing:
                if n.kind == 'twins':
                    wanted.twins.setdefault(n.feature, []).append(n.group)
                else:
                    wanted.rows.setdefault(n.feature, []).append((n.source, n.kind))
            plan.append(CellJob(cell, missing, wanted, clock))

        # 2. the cells, loaded ahead on one thread (`options.ahead`), opened and scored here; at most ahead + 1 cells are in memory
        def load(job: CellJob) -> Any:
            return self.load(es, job.cell, job.wanted, job.clock, options)

        loads: Iterator[Tuple[CellJob, Any]] = iter(prefetched(plan, load, options.ahead))
        while True:
            t_wait: float = perf_counter()
            step: Optional[Tuple[CellJob, Any]] = next(loads, None)
            if step is None:
                break
            job: CellJob = step[0]
            loaded: Any = step[1]
            del step
            cell, wanted, clock = job.cell, job.wanted, job.clock
            if options.ahead > 0:
                clock.add(STAGE_WAIT, '', perf_counter() - t_wait)
            t0: float = time.time()
            ctx: Any = self.open(loaded, wanted, clock)
            del loaded
            fe: ScoreEntry = frame_entry(made_by, set_key, es.set_id, cell)
            frec: Dict[str, Any] = frame_record(es.set_id)
            with clock.time(STAGE_FRAME):
                if fe.status(FRAME_ID, frec)[0] != 'hit':
                    write_leaf(fe, FRAME_ID, frec, self.frame(ctx), {'set': set_block(es), 'job': JOB})
            for f in wanted.rows:                                    # every feature's scores first: a twin batch is another candidate array, it would replace what the features of a family share of the cell's
                t1: float = time.time()
                measures: List[str]
                leaves: Leaves
                measures, leaves = self.score(ctx, f, wanted.rows[f])
                source: str
                kind: str
                arrays: Dict[str, np.ndarray]
                for (source, kind), arrays in leaves.items():
                    n = Need(f, kind, source)
                    with clock.time(STAGE_WRITE, f, 1):
                        write_leaf(entry_of(cell, n), n.variant, records[n], arrays,
                                   {'measures': measures, 'self_score': self.self_score(f), 'info': self.info(f), 'job': JOB, 'seconds': time.time() - t1})
                written += len(leaves)
                print(f'cell {cell}: {f}: {len(leaves)} leaves written, {time.time() - t1:.0f} s', flush=True)
            for f in wanted.twins:
                t1 = time.time()
                twin_leaves: TwinLeaves
                with clock.time(STAGE_TWINS, f):
                    measures, twin_leaves = self.score_twins(ctx, f, wanted.twins[f])
                group: Tuple[str, ...]
                for group, arrays in twin_leaves.items():
                    n = Need(f, 'twins', group=group)
                    with clock.time(STAGE_WRITE, f, 1):
                        write_leaf(entry_of(cell, n), n.variant, records[n], arrays,
                                   {'measures': measures, 'group': list(group), 'info': {'tile_px': es.config['tile_px']}, 'job': JOB, 'seconds': time.time() - t1})
                written += len(twin_leaves)
                print(f'cell {cell}: {f}: {len(twin_leaves)} twin leaves written, {time.time() - t1:.0f} s', flush=True)
            print(f'cell {cell}: {len(job.missing)} leaves of {len(wanted.features())} features, {time.time() - t0:.0f} s', flush=True)
            print(clock.line(f'cell {cell}'), flush=True)
            del ctx
            release_memos()          # the cell is done: its candidates and what was made of them are let go
            job_clock.merge(clock)
        print(f'timing summary ({len(plan)} cells, {written} leaves, wall {time.time() - t_fill:.0f} s, {options.ahead} cell(s) loaded ahead)', flush=True)
        print(job_clock.table(), flush=True)
        return written


SCORERS: Dict[str, Type[CellScorer]] = {}      # EvalSetConfig.mode -> the cell scorer (fov: `windows.py`, with the window scorers)


@dataclass
class TileCell:
    """One cell opened by the tile scorer: the candidate array (ONE object, so every provider's `Memo` hits) and the query tiles, made once."""
    es: EvalSet
    cell: str
    qs: pd.DataFrame
    pool: Pool
    pos_tl: np.ndarray                                   # float64 [Q, 2]
    pos_ix: np.ndarray                                   # int64 [Q]: each query's positive in `cand` (queries that share a top-left share the row)
    soft_ix: np.ndarray                                  # int64 [Q, R * D]: each query's soft positives in `cand`
    rep: np.ndarray                                      # int64 [Q]: the first query with the same positive top-left (itself when none): ID_SOURCE's query tile is scored once a place
    n_q: int
    n_pool: int
    n_r: int
    n_d: int
    cand: Optional[np.ndarray]                           # uint8 [N + P, TILE, TILE, 3] (P = the distinct top-lefts of the positives and soft positives); None when the cell has only twin leaves to score
    cand_ok: Optional[np.ndarray]
    tiles: Dict[Tuple[int, str], np.ndarray]             # (query number, source) -> its tile at the right turn; absent = the source has no tile of that query
    clock: StageClock                                    # the cell's clock (`fill`'s), for the blocks of `score` / `score_twins`


@register(SCORERS, 'tile')
class TileScorer(CellScorer):
    """The tile scorer: one provider per feature spec (built when a cell that needs it is opened, kept for the job)."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        self.providers: Dict[str, FeatureProvider] = {}

    def provider(self, spec: str) -> FeatureProvider:
        if spec not in self.providers:
            self.providers[spec] = build_feature(spec, self.device)
        return self.providers[spec]

    def identity_of(self, feature: str) -> FeatureIdentity:
        return feature_identity(feature)

    @staticmethod
    def self_score(feature: str) -> Optional[float]:
        return score_kind(feature).self_score

    @staticmethod
    def pool_rankable(feature: str) -> bool:
        return score_kind(feature).pool

    def info(self, feature: str) -> Dict[str, Any]:
        return {}

    def load(self, es: EvalSet, cell: str, wanted: Wanted, clock: StageClock, options: FillOptions) -> TileCell:
        rows: np.ndarray = es.rows_of(cell)
        qs: pd.DataFrame = es.queries.iloc[rows].reset_index(drop=True)
        soft: np.ndarray = es.soft[rows]
        pool: Pool = es.pool(cell)
        n_q: int = len(qs)
        n_pool: int = len(pool.centres)
        n_r: int = soft.shape[1]
        n_d: int = soft.shape[2]
        level: int = int(qs['level'].iloc[0])
        ds: float = float(qs['ds'].iloc[0])
        reader: SlideReader = open_slide(str(qs['slide'].iloc[0]), es.slide_dataset)
        # the candidate array: the pool, then the distinct top-lefts of the queries' positives and soft positives (level px). Queries of one place share their rows: the WSI side
        # of each position is read once and encoded once per feature (`Memo` keys on the array object).
        pos_tl: np.ndarray = query_topleft(qs)
        soft_tl: np.ndarray = (pos_tl[:, None, None, :] + soft.astype(np.float64)).reshape(-1, 2)
        places_tl: np.ndarray
        inverse: np.ndarray
        places_tl, inverse = np.unique(np.concatenate([pos_tl, soft_tl]), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1).astype(np.int64)
        all_tl: np.ndarray = np.concatenate([pool.centres.astype(np.float64), places_tl])
        pos_ix: np.ndarray = n_pool + inverse[:n_q]
        soft_ix: np.ndarray = (n_pool + inverse[n_q:]).reshape(n_q, n_r * n_d)
        first: np.ndarray
        pos_inverse: np.ndarray
        _, first, pos_inverse = np.unique(pos_tl, axis=0, return_index=True, return_inverse=True)
        rep: np.ndarray = first[pos_inverse.reshape(-1)].astype(np.int64)
        cand: Optional[np.ndarray] = None
        cand_ok: Optional[np.ndarray] = None
        if wanted.rows:
            cand = np.zeros((len(all_tl), TILE, TILE, 3), dtype=np.uint8)
            cand_ok = np.zeros(len(all_tl), dtype=bool)
            t0: float = time.time()
            start: int
            block: np.ndarray
            ok: np.ndarray
            with clock.time(STAGE_READ, n=len(all_tl)):      # the reads (the generator) and their copy into `cand`
                for start, block, ok in read_tiles(reader, all_tl, level, ds, TILE, workers=options.workers):
                    cand[start:start + len(block)] = block
                    cand_ok[start:start + len(block)] = ok
            print(f'cell {cell}: {len(all_tl)} candidate tiles read in {time.time() - t0:.0f} s', flush=True)
        # the query tiles: one per (query, source) at the right turn, made once; the wrong turns are rotations of them
        sources: List[str] = wanted.sources()
        tiles: Dict[Tuple[int, str], np.ndarray] = {}
        missing: Dict[str, int] = {s: 0 for s in sources}

        def make(qctx: QueryContext) -> Dict[str, Optional[Tuple[np.ndarray, float]]]:
            return tile_queries(qctx, sources)

        i: int
        got: Dict[str, Optional[Tuple[np.ndarray, float]]]
        with clock.time(STAGE_QUERY):
            for i, got in enumerate(each_query(qs, reader, make, options.workers, es.photos)):
                s: str
                for s in sources:
                    cond: Optional[Tuple[np.ndarray, float]] = got[s]
                    if cond is None:
                        missing[s] += 1
                    else:
                        tiles[(i, s)] = cond[0]
        clock.add(STAGE_QUERY, '', 0.0, len(tiles))          # n = the query tiles made (known after the loop)
        print(f'cell {cell}: {len(tiles)} query tiles of {n_q} queries x {len(sources)} sources; missing {missing}', flush=True)
        return TileCell(es, cell, qs, pool, pos_tl, pos_ix, soft_ix, rep, n_q, n_pool, n_r, n_d, cand, cand_ok, tiles, clock)

    def open(self, loaded: TileCell, wanted: Wanted, clock: StageClock) -> TileCell:
        f: str
        for f in wanted.features():      # every provider of the cell exists before the first tile is scored: the providers of one family share what they make of the candidates (a CoAE group's FM)
            self.provider(f)
        return loaded

    def frame(self, ctx: TileCell) -> Dict[str, np.ndarray]:
        # negatives that do not overlap the query
        exclude: float = float(ctx.es.config['exclude']) * TILE
        cheb: np.ndarray = np.abs(ctx.pos_tl[:, None, :] - ctx.pool.centres[None].astype(np.float64)).max(axis=2) if ctx.n_pool else np.zeros((ctx.n_q, 0))
        valid: np.ndarray = cheb >= exclude
        if ctx.es.config['pool']['scope'] == 'region':
            box_of: Dict[Tuple[int, ...], int] = {tuple(int(v) for v in b): k for k, b in enumerate(ctx.pool.region_boxes)}
            q_region: np.ndarray = np.array([box_of[tuple(int(v) for v in str(r).split(','))] for r in ctx.qs['region']])
            valid &= ctx.pool.region[None, :] == q_region[:, None]
        other_valid: np.ndarray = (np.abs(ctx.pos_tl[:, None, :] - ctx.pos_tl[None, :, :]).max(axis=2) >= exclude) & ~np.eye(ctx.n_q, dtype=bool)
        return {'qid': ctx.qs['qid'].to_numpy().astype(str), 'valid': valid, 'other_valid': other_valid, 'weight': np.array(ctx.pool.weight),
                'n_population': np.array(ctx.pool.n_population), 'n_drawn': np.array(ctx.pool.n_drawn)}

    def score(self, ctx: TileCell, feature: str, rows: List[Row]) -> Tuple[List[str], Leaves]:
        p: FeatureProvider = self.provider(feature)
        measures: List[str] = list(p.measures)
        m: int = len(measures)
        n_q: int = ctx.n_q
        n_pool: int = ctx.n_pool
        n_r: int = ctx.n_r
        n_d: int = ctx.n_d
        leaves: Leaves = {}
        source: str
        kind: str
        for source, kind in rows:
            if kind == 'scores':
                leaves[(source, kind)] = {'s_pos': np.full((m, n_q), np.nan, np.float32),
                                          's_soft': np.full((m, n_q, n_r, n_d), np.nan, np.float16),
                                          's_pool': np.full((m, n_q, n_pool), np.nan, np.float16),
                                          's_other_pos': np.full((m, n_q, n_q), np.nan, np.float16),
                                          's_other_soft': np.full((m, n_q, n_q, n_r * n_d), np.nan, np.float16)}
            else:   # 'turns'
                leaves[(source, kind)] = {'s_pos_wrong': np.full((m, n_q, 3), np.nan, np.float32),
                                          's_pool_wrong': np.full((m, n_q, 3, n_pool), np.nan, np.float16)}
        entries: List[Tuple[int, str, int]] = []           # (query, source, quarter turn); query-major as before
        i: int
        for i in range(n_q):
            for source, kind in rows:
                if (i, source) in ctx.tiles and not (source == ID_SOURCE and kind == 'scores' and ctx.rep[i] != i):
                    entries += [(i, source, 0)] if kind == 'scores' else [(i, source, k) for k in (1, 2, 3)]
        c0: int
        for c0 in range(0, len(entries), CHUNK):
            part: List[Tuple[int, str, int]] = entries[c0:c0 + CHUNK]
            with ctx.clock.time(STAGE_BATCH, feature, len(part)):         # the query batch on the CPU
                batch: np.ndarray = np.stack([ctx.tiles[(qi, s)] if turn == 0 else np.ascontiguousarray(np.rot90(ctx.tiles[(qi, s)], turn)) for qi, s, turn in part])
            with ctx.clock.time(STAGE_SCORE, feature, len(part)):         # the provider's scoring, then every measure on the host (the `.cpu()` synchronises the GPU)
                sc_all: Dict[str, torch.Tensor] = p.score_many(ctx.cand, batch)
                sc_host: Dict[str, np.ndarray] = {name: sc_all[name].float().cpu().numpy() for name in measures}
            with ctx.clock.time(STAGE_SCATTER, feature):
                mi: int
                measure: str
                for mi, measure in enumerate(measures):
                    sc: np.ndarray = sc_host[measure]
                    sc[:, ~ctx.cand_ok] = np.nan
                    e: int
                    for e, (qi, s, turn) in enumerate(part):
                        row: np.ndarray = sc[e]
                        pos_row: np.ndarray = row[ctx.pos_ix]
                        if turn == 0:
                            a: Dict[str, np.ndarray] = leaves[(s, 'scores')]
                            soft_row: np.ndarray = row[ctx.soft_ix]
                            a['s_pos'][mi, qi] = pos_row[qi]
                            a['s_soft'][mi, qi] = soft_row[qi].reshape(n_r, n_d)
                            a['s_pool'][mi, qi] = row[:n_pool]
                            a['s_other_pos'][mi, qi] = pos_row
                            a['s_other_soft'][mi, qi] = soft_row
                        else:
                            b: Dict[str, np.ndarray] = leaves[(s, 'turns')]
                            b['s_pos_wrong'][mi, qi, turn - 1] = pos_row[qi]
                            b['s_pool_wrong'][mi, qi, turn - 1] = row[:n_pool]
        if (ID_SOURCE, 'scores') in leaves:          # the query tile of ID_SOURCE is the same for every query of a place, and so are its candidates: copy the representative's scores
            ids: Dict[str, np.ndarray] = leaves[(ID_SOURCE, 'scores')]
            name: str
            for name in ids:
                for i in range(n_q):
                    if ctx.rep[i] != i:
                        ids[name][:, i] = ids[name][:, ctx.rep[i]]
        return measures, leaves

    def score_twins(self, ctx: TileCell, feature: str, groups: List[Tuple[str, ...]]) -> Tuple[List[str], TwinLeaves]:
        """(`fill` times the whole call as `twins`.) Per group g of sources (one geometry, compared with each other), the score of every source's tile as the query against every source's tile as the candidate, for each
        query of the cell: `qid` [Q] and `s_twin` [M, Q, S_g, S_g] float32 (NaN for a query one of whose sources has no tile)."""
        p: FeatureProvider = self.provider(feature)
        measures: List[str] = list(p.measures)
        n_q: int = ctx.n_q
        out: TwinLeaves = {}
        g: Tuple[str, ...]
        for g in groups:
            n_s: int = len(g)
            ready: np.ndarray = np.array([i for i in range(n_q) if all((i, s) in ctx.tiles for s in g)], dtype=np.int64)
            s_twin: np.ndarray = np.full((len(measures), n_q, n_s, n_s), np.nan, np.float32)
            step: int = max(1, TWIN_BATCH // n_s)                # queries a batch: step x n_s tiles are both the candidates and the queries
            q0: int
            for q0 in range(0, len(ready), step):
                idx: np.ndarray = ready[q0:q0 + step]
                x: np.ndarray = np.ascontiguousarray(np.stack([ctx.tiles[(int(i), s)] for i in idx for s in g]))      # [len(idx) * n_s, TILE, TILE, 3], query-major then source
                sc_all: Dict[str, torch.Tensor] = p.score_many(x, x)
                mi: int
                measure: str
                for mi, measure in enumerate(measures):
                    sc: np.ndarray = sc_all[measure].float().cpu().numpy().reshape(len(idx), n_s, len(idx), n_s)
                    b: np.ndarray = np.arange(len(idx))
                    s_twin[mi, idx] = sc[b, :, b, :]
            out[tuple(g)] = {'qid': ctx.qs['qid'].to_numpy().astype(str), 's_twin': s_twin}
        return measures, out
