"""The one scorer: every feature's scores of a cell's queries, positives, soft positives and negatives, written once as a score file (`ScoreFile`); the card
(`card.py`) reads nothing else.

`TileScorer` (`SCORERS['tile']`) scores tiles with the feature providers (`features.FEATURES`: fm, phase, coae, ...). A cell's candidate array is ONE object
(the pool's tiles, then each query's positive, then each query's soft positives): a provider memoises its features of it (`features.Memo`), so each feature
reads and encodes the cell's negatives once and scores every query, source and quarter turn against them. Features exist in this process's memory only.

A score file `results/scores/<set>/<feature tag>/<cell>.npz` (the arrays: M measures, Q queries, S sources, St turn sources, N pool tiles, R x D soft shifts):
    qid, sources, turn_sources, measures    str
    s_pos          [M, Q, S, 4]    the centre-aligned positive; [..., 0] the right quarter turn, 1-3 the wrong ones (NaN for a source that is not a turn source)
    s_soft         [M, Q, S, R, D] the query's own soft positives, right turn
    s_pool         [M, Q, S, N]    the pool, right turn
    s_pool_wrong   [M, Q, St, 3, N] the pool against the three wrong turns (turn sources only)
    s_other_pos    [M, Q, S, Q]    the other queries' positives; s_other_soft [M, Q, S, Q, R*D] their soft positives
    valid [Q, N], other_valid [Q, Q]   the negatives that do not overlap the query (and, scope 'region', lie in its region)
    weight, n_population, n_drawn      scalars, weight = n_population / n_drawn
    s_self         [M, Q]          the score of a tile with itself (`ScoreKind.self_score`, or measured on `wsi:raw`)
    meta           json            set_id, the feature's identity, the settings of the set, seconds, job id

A file keeps the sources of every experiment that wrote it: `score_cell` scores only the sources the file lacks (`plan`) and merges them in (`merge`); RUN 'fresh' rewrites
the file whole with the asking experiment's sources alone. A twin file `<cell>.twins.npz` (`score_twins`) holds, per group of sources, the scores of the sources against each other.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
import torch

from locascope.core.slides.SlideReader import SlideReader

from ExpAndVisualization.core.contract import ID_SOURCE, TILE, FeatureIdentity, FeatureProvider
from ExpAndVisualization.core.evalsets.sets import EvalSet, Pool
from ExpAndVisualization.core.features.registry import build_feature, feature_identity, score_kind
from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, load_geometry, read_tiles
from ExpAndVisualization.core.evalsets.queries import tile_queries
from ExpAndVisualization.core.paths import score_path, twins_path
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.slides.reading import open_slide

CHUNK: int = 256                                       # query tiles a `score_many` call
TWIN_BATCH: int = 2048                                 # tiles of a twin batch (the candidates and the queries of one `score_many` call)


@dataclass
class ScoreFile:
    """The arrays and the meta of one (feature, cell) score file."""
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    def save(self, path: Path) -> None:
        """Written to a temporary name and renamed: a file that is killed half-way leaves no readable score file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp: Path = path.with_name(path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez(fh, meta=np.array(json.dumps(self.meta, sort_keys=True)), **self.arrays)
        os.replace(tmp, path)

    @staticmethod
    def load(path: Path) -> 'ScoreFile':
        z: Any = np.load(path)
        arrays: Dict[str, np.ndarray] = {k: z[k] for k in z.files if k != 'meta'}
        return ScoreFile(arrays, json.loads(str(z['meta'])))

    @staticmethod
    def meta_of(path: Path) -> Dict[str, Any]:
        """The meta alone (the arrays are not read)."""
        return json.loads(str(np.load(path)['meta']))


def identity_json(identity: FeatureIdentity) -> str:
    return json.dumps({'content': identity.content, 'versions': identity.versions}, sort_keys=True)


def plan(path: Path, es: EvalSet, identity_text: str, sources: Sequence[str], turn_sources: Sequence[str], run: str) -> Tuple[List[str], List[str]]:
    """`(keep, todo)`: the sources of the file at `path` that stay, and the sources to score. RUN 'fresh', no file, or a file of another set or another feature identity:
    nothing stays and every source is scored. Otherwise a source is scored when the file lacks it, or when it is asked as a turn source and the file has it without the
    wrong turns; every other source of the file stays (those this experiment did not ask for too: files are shared between experiments)."""
    if run == 'fresh' or not path.is_file():
        return [], list(sources)
    meta: Dict[str, Any] = ScoreFile.meta_of(path)
    if meta.get('set_id') != es.set_id or meta.get('identity') != identity_text:
        return [], list(sources)
    have: List[str] = [str(s) for s in meta['sources']]
    have_turn: List[str] = [str(s) for s in meta['turn_sources']]
    todo: List[str] = [s for s in sources if s not in have or (s in turn_sources and s not in have_turn)]
    return [s for s in have if s not in todo], todo


#: the arrays whose source axis (axis 2) is the file's sources, and the one whose turn-source axis (axis 2) is its turn sources
SOURCE_AXIS: Tuple[str, ...] = ('s_pos', 's_soft', 's_pool', 's_other_pos', 's_other_soft')
TURN_AXIS: Tuple[str, ...] = ('s_pool_wrong',)
#: the arrays that do not depend on the sources: a merge needs them equal
SHARED: Tuple[str, ...] = ('qid', 'valid', 'other_valid', 'weight', 'n_population', 'n_drawn', 'measures')


def merge(old: ScoreFile, keep: Sequence[str], new: ScoreFile) -> ScoreFile:
    """`old`'s sources `keep` and `new`'s sources side by side (the order: keep, then new). The turn sources are old's that stay, then new's. The self score of a feature
    measured on `wsi:raw` is read again from the merged positives wherever `new` has none."""
    name: str
    for name in SHARED:
        if not np.array_equal(old.arrays[name], new.arrays[name]):
            raise ValueError(f'merge: {name} differs between the file and the new scores (one set id must give equal {name})')
    old_sources: List[str] = [str(s) for s in old.arrays['sources']]
    old_turn: List[str] = [str(s) for s in old.arrays['turn_sources']]
    keep_turn: List[str] = [s for s in old_turn if s in keep]
    pick: List[int] = [old_sources.index(s) for s in keep]
    pick_turn: List[int] = [old_turn.index(s) for s in keep_turn]
    arrays: Dict[str, np.ndarray] = dict(new.arrays)
    for name in SOURCE_AXIS:
        arrays[name] = np.concatenate([old.arrays[name][:, :, pick], new.arrays[name]], axis=2)
    for name in TURN_AXIS:
        arrays[name] = np.concatenate([old.arrays[name][:, :, pick_turn], new.arrays[name]], axis=2)
    sources: List[str] = list(keep) + [str(s) for s in new.arrays['sources']]
    arrays['sources'] = np.array(sources)
    arrays['turn_sources'] = np.array(keep_turn + [str(s) for s in new.arrays['turn_sources']], dtype=str)
    if ID_SOURCE in sources:
        own: np.ndarray = arrays['s_pos'][:, :, sources.index(ID_SOURCE), 0]
        arrays['s_self'] = np.where(np.isnan(new.arrays['s_self']), own, new.arrays['s_self']).astype(np.float32)
    meta: Dict[str, Any] = dict(new.meta)
    meta['sources'] = sources
    meta['turn_sources'] = [str(s) for s in arrays['turn_sources']]
    return ScoreFile(arrays, meta)


class CellScorer:
    """What `Experiment` needs of a scorer: the files of a cell for the features that lack them. A file keeps the sources of every experiment that wrote it: a source
    already in it is not scored again (`plan`) and what is scored is merged in (`merge`)."""

    def identity_of(self, feature: str) -> FeatureIdentity:
        """What the scores of `feature` depend on, without building it."""
        raise NotImplementedError

    def self_score(self, feature: str) -> Optional[float]:
        """The score of a tile with itself for `feature`; None = measured on the source `wsi:raw` of the same file."""
        raise NotImplementedError

    @staticmethod
    def pool_rankable(feature: str) -> bool:
        """Whether the scores of `feature` can be ranked against a pool (False = twins only)."""
        raise NotImplementedError

    def self_measured(self, feature: str) -> bool:
        """Whether the self score of `feature` is read on the source `wsi:raw` (else it is a constant)."""
        return self.self_score(feature) is None

    def score(self, es: EvalSet, cell: str, sources: List[str], turn_sources: List[str], features: List[str]) -> Dict[str, ScoreFile]:
        """The score files (not yet saved) of `features` for exactly these sources and turn sources."""
        raise NotImplementedError

    def score_twins(self, es: EvalSet, cell: str, groups: Sequence[Sequence[str]], features: Sequence[str], root: Path, run: str) -> List[Path]:
        raise NotImplementedError

    def score_cell(self, es: EvalSet, cell: str, sources: Sequence[str], turn_sources: Sequence[str], features: Sequence[str], root: Path, run: str) -> List[Path]:
        """Write the score file of every feature in `features` that lacks a source asked for (RUN 'fresh': every one, whole); the scores of the missing sources are merged
        into the file. Features that lack the same sources are scored together (a cell's tiles are read and encoded once for them). Returns the paths written."""
        paths: Dict[str, Path] = {f: score_path(root, es.root.name, f, cell) for f in features}
        keeps: Dict[str, List[str]] = {}
        by_todo: Dict[Tuple[str, ...], List[str]] = {}
        f: str
        for f in features:
            keep: List[str]
            todo: List[str]
            keep, todo = plan(paths[f], es, identity_json(self.identity_of(f)), sources, turn_sources, run)
            if todo:
                keeps[f] = keep
                by_todo.setdefault(tuple(todo), []).append(f)
        written: List[Path] = []
        todo_t: Tuple[str, ...]
        group: List[str]
        for todo_t, group in by_todo.items():
            t0: float = time.time()
            turn_todo: List[str] = [s for s in todo_t if s in turn_sources]
            for f in group:
                if self.self_measured(f) and not keeps[f] and ID_SOURCE not in todo_t:
                    raise ValueError(f'{f}: the self score is measured on {ID_SOURCE}; add that source')
            files: Dict[str, ScoreFile] = self.score(es, cell, list(todo_t), turn_todo, group)
            for f in group:
                out: ScoreFile = files[f]
                if keeps[f]:
                    out = merge(ScoreFile.load(paths[f]), keeps[f], out)
                    if self.self_measured(f) and ID_SOURCE not in [str(s) for s in out.arrays['sources']]:
                        raise ValueError(f'{f}: the self score is measured on {ID_SOURCE}; the file has no such source')
                out.meta['seconds'] = time.time() - t0
                out.save(paths[f])
                written.append(paths[f])
                print(f'cell {cell}: {f}: {len(todo_t)} sources scored, {len(keeps[f])} kept, {len(out.arrays["sources"])} in the file '
                      f'({len(out.arrays["turn_sources"])} turn sources)', flush=True)
            print(f'cell {cell}: {len(group)} features {group}, {len(todo_t)} sources, {time.time() - t0:.0f} s', flush=True)
        return written


SCORERS: Dict[str, Type[CellScorer]] = {}      # EvalSetConfig.mode -> the cell scorer (fov: `windows.py`, with the window scorers)


@register(SCORERS, 'tile')
class TileScorer(CellScorer):
    """The tile scorer: one provider per feature spec (built on first use, kept for the job)."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        self.providers: Dict[str, FeatureProvider] = {}

    def provider(self, spec: str) -> FeatureProvider:
        if spec not in self.providers:
            self.providers[spec] = build_feature(spec, self.device)
        return self.providers[spec]

    def identity_of(self, feature: str) -> FeatureIdentity:
        return feature_identity(feature)

    def self_score(self, feature: str) -> Optional[float]:
        return score_kind(feature).self_score

    @staticmethod
    def pool_rankable(feature: str) -> bool:
        return score_kind(feature).pool

    def score(self, es: EvalSet, cell: str, sources: List[str], turn_sources: List[str], features: List[str]) -> Dict[str, ScoreFile]:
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
        reader: SlideReader = open_slide(str(qs['slide'].iloc[0]), DATASET)
        # the candidate array: the pool, each query's positive, each query's soft positives (top-left, level px)
        pos_tl: np.ndarray = np.stack([qs['cy'].to_numpy() - (TILE - 1) / 2, qs['cx'].to_numpy() - (TILE - 1) / 2], axis=1)
        soft_tl: np.ndarray = (pos_tl[:, None, None, :] + soft.astype(np.float64)).reshape(-1, 2)
        all_tl: np.ndarray = np.concatenate([pool.centres.astype(np.float64), pos_tl, soft_tl])
        cand: np.ndarray = np.zeros((len(all_tl), TILE, TILE, 3), dtype=np.uint8)
        cand_ok: np.ndarray = np.zeros(len(all_tl), dtype=bool)
        t0: float = time.time()
        start: int
        tiles: np.ndarray
        ok: np.ndarray
        for start, tiles, ok in read_tiles(reader, all_tl, level, ds, TILE):
            cand[start:start + len(tiles)] = tiles
            cand_ok[start:start + len(tiles)] = ok
        print(f'cell {cell}: {len(all_tl)} candidate tiles read in {time.time() - t0:.0f} s', flush=True)
        # the query tiles: one per (query, source); a turn source adds the three wrong quarter turns
        entries: List[Tuple[int, int, int]] = []
        qtiles: List[np.ndarray] = []
        missing: Dict[str, int] = {s: 0 for s in sources}
        i: int
        for i in range(n_q):
            ctx: QueryContext = QueryContext(qs.iloc[i], reader, load_geometry(qs.iloc[i], reader))
            got: Dict[str, Optional[Tuple[np.ndarray, float]]] = tile_queries(ctx, sources)
            si: int
            s: str
            for si, s in enumerate(sources):
                cond: Optional[Tuple[np.ndarray, float]] = got[s]
                if cond is None:
                    missing[s] += 1
                    continue
                entries.append((i, si, 0))
                qtiles.append(cond[0])
                if s in turn_sources:
                    k: int
                    for k in (1, 2, 3):
                        entries.append((i, si, k))
                        qtiles.append(np.ascontiguousarray(np.rot90(cond[0], k)))
        print(f'cell {cell}: {len(entries)} query tiles of {n_q} queries x {len(sources)} sources; missing {missing}', flush=True)
        # negatives that do not overlap the query
        exclude: float = float(es.config['exclude']) * TILE
        cheb: np.ndarray = np.abs(pos_tl[:, None, :] - pool.centres[None].astype(np.float64)).max(axis=2) if n_pool else np.zeros((n_q, 0))
        valid: np.ndarray = cheb >= exclude
        if es.config['pool']['scope'] == 'region':
            box_of: Dict[Tuple[int, ...], int] = {tuple(int(v) for v in b): k for k, b in enumerate(pool.region_boxes)}
            q_region: np.ndarray = np.array([box_of[tuple(int(v) for v in str(r).split(','))] for r in qs['region']])
            valid &= pool.region[None, :] == q_region[:, None]
        other_valid: np.ndarray = (np.abs(pos_tl[:, None, :] - pos_tl[None, :, :]).max(axis=2) >= exclude) & ~np.eye(n_q, dtype=bool)
        # scores
        out: Dict[str, Dict[str, np.ndarray]] = {}
        measures: Dict[str, List[str]] = {}
        f: str
        for f in features:
            m: int = len(self.provider(f).measures)
            measures[f] = list(self.provider(f).measures)
            out[f] = {'s_pos': np.full((m, n_q, len(sources), 4), np.nan, np.float32),
                      's_soft': np.full((m, n_q, len(sources), n_r, n_d), np.nan, np.float16),
                      's_pool': np.full((m, n_q, len(sources), n_pool), np.nan, np.float16),
                      's_pool_wrong': np.full((m, n_q, len(turn_sources), 3, n_pool), np.nan, np.float16),
                      's_other_pos': np.full((m, n_q, len(sources), n_q), np.nan, np.float16),
                      's_other_soft': np.full((m, n_q, len(sources), n_q, n_r * n_d), np.nan, np.float16)}
        turn_index: Dict[int, int] = {sources.index(s): k for k, s in enumerate(turn_sources)}
        c0: int
        for c0 in range(0, len(entries), CHUNK):
            part: List[Tuple[int, int, int]] = entries[c0:c0 + CHUNK]
            batch: np.ndarray = np.stack(qtiles[c0:c0 + CHUNK])
            for f in features:
                sc_all: Dict[str, torch.Tensor] = self.provider(f).score_many(cand, batch)
                mi: int
                measure: str
                for mi, measure in enumerate(measures[f]):
                    sc: np.ndarray = sc_all[measure].float().cpu().numpy()
                    sc[:, ~cand_ok] = np.nan
                    a: Dict[str, np.ndarray] = out[f]
                    e: int
                    for e, (qi, si, turn) in enumerate(part):
                        row: np.ndarray = sc[e]
                        pos_row: np.ndarray = row[n_pool:n_pool + n_q]
                        a['s_pos'][mi, qi, si, turn] = pos_row[qi]
                        if turn == 0:
                            soft_row: np.ndarray = row[n_pool + n_q:].reshape(n_q, n_r * n_d)
                            a['s_soft'][mi, qi, si] = soft_row[qi].reshape(n_r, n_d)
                            a['s_pool'][mi, qi, si] = row[:n_pool]
                            a['s_other_pos'][mi, qi, si] = pos_row
                            a['s_other_soft'][mi, qi, si] = soft_row
                        else:
                            a['s_pool_wrong'][mi, qi, turn_index[si], turn - 1] = row[:n_pool]
        result: Dict[str, ScoreFile] = {}
        for f in features:
            own: Optional[float] = self.self_score(f)
            s_self: np.ndarray = np.full((len(measures[f]), n_q), own if own is not None else np.nan, np.float32)
            if own is None and ID_SOURCE in sources:        # without it the self score stays NaN: `score_cell` / `merge` take it from the file's wsi:raw
                s_self = out[f]['s_pos'][:, :, sources.index(ID_SOURCE), 0]
            identity: FeatureIdentity = feature_identity(f)
            meta: Dict[str, Any] = {'set_id': es.set_id, 'feature': f, 'identity': identity_json(identity), 'sources': sources, 'turn_sources': turn_sources,
                                    'measures': measures[f], 'radii': es.config['radii'], 'dirs': es.config['dirs'], 'stride': es.config['pool']['stride'],
                                    'tile_px': es.config['tile_px'], 'scope': es.config['pool']['scope'], 'exclude': es.config['exclude'],
                                    'mode': es.config['mode'], 'job': os.environ.get('SLURM_JOB_ID', ''), 'seconds': 0.0}
            arrays: Dict[str, np.ndarray] = {
                'qid': qs['qid'].to_numpy().astype(str), 'sources': np.array(sources), 'turn_sources': np.array(turn_sources, dtype=str),
                'measures': np.array(measures[f]), **out[f], 'valid': valid, 'other_valid': other_valid, 'weight': np.array(pool.weight),
                'n_population': np.array(pool.n_population), 'n_drawn': np.array(pool.n_drawn), 's_self': s_self}
            result[f] = ScoreFile(arrays, meta)
        return result


    # ------------------------------------------------------------------------------------------------------------------------------
    def score_twins(self, es: EvalSet, cell: str, groups: Sequence[Sequence[str]], features: Sequence[str], root: Path, run: str) -> List[Path]:
        """`results/scores/<set>/<feature tag>/<cell>.twins.npz` of every feature that lacks it: per group g of sources (one geometry, compared with each other), the score of
        every source's tile as the query against every source's tile as the candidate, for each query of the cell. A file whose set, feature identity and groups are the same
        stays (RUN 'resume'); any other is written whole again (only the experiment that declares the groups reads it). Arrays: qid [Q], measures [M]; per group
        `sources_g<g>` [S_g], `s_twin_g<g>` [M, Q, S_g, S_g] float32 (NaN for a query one of whose sources has no tile)."""
        group_lists: List[List[str]] = [list(g) for g in groups]
        paths: Dict[str, Path] = {f: twins_path(root, es.root.name, f, cell) for f in features}
        todo: List[str] = []
        f: str
        for f in features:
            current: bool = False
            if run != 'fresh' and paths[f].is_file():
                meta: Dict[str, Any] = ScoreFile.meta_of(paths[f])
                current = meta.get('set_id') == es.set_id and meta.get('identity') == identity_json(self.identity_of(f)) and meta.get('groups') == group_lists
            if not current:
                todo.append(f)
        if not todo:
            return []
        t0: float = time.time()
        rows: np.ndarray = es.rows_of(cell)
        qs: pd.DataFrame = es.queries.iloc[rows].reset_index(drop=True)
        n_q: int = len(qs)
        reader: SlideReader = open_slide(str(qs['slide'].iloc[0]), DATASET)
        # the tiles: tiles[g][q, s] of every group (a query's images are made once for all groups), present[g][q] = every source of the group has a tile
        tiles: List[np.ndarray] = [np.zeros((n_q, len(g), TILE, TILE, 3), dtype=np.uint8) for g in group_lists]
        present: List[np.ndarray] = [np.zeros(n_q, dtype=bool) for _ in group_lists]
        union: List[str] = list(dict.fromkeys(s for g in group_lists for s in g))
        i: int
        for i in range(n_q):
            ctx: QueryContext = QueryContext(qs.iloc[i], reader, load_geometry(qs.iloc[i], reader))
            got: Dict[str, Optional[Tuple[np.ndarray, float]]] = tile_queries(ctx, union)
            gi: int
            g: List[str]
            for gi, g in enumerate(group_lists):
                if all(got[s] is not None for s in g):
                    present[gi][i] = True
                    si: int
                    s: str
                    for si, s in enumerate(g):
                        tiles[gi][i, si] = got[s][0]            # type: ignore[index]
        print(f'cell {cell}: twin tiles of {n_q} queries made in {time.time() - t0:.0f} s; complete groups {[int(p.sum()) for p in present]}', flush=True)
        measures: Dict[str, List[str]] = {f: list(self.provider(f).measures) for f in todo}
        s_twin: Dict[str, List[np.ndarray]] = {f: [np.full((len(measures[f]), n_q, len(g), len(g)), np.nan, np.float32) for g in group_lists] for f in todo}
        for gi, g in enumerate(group_lists):
            n_s: int = len(g)
            step: int = max(1, TWIN_BATCH // n_s)                # queries a batch: step x n_s tiles are both the candidates and the queries
            ready: np.ndarray = np.nonzero(present[gi])[0]
            q0: int
            for q0 in range(0, len(ready), step):
                idx: np.ndarray = ready[q0:q0 + step]
                x: np.ndarray = np.ascontiguousarray(tiles[gi][idx].reshape(len(idx) * n_s, TILE, TILE, 3))      # ONE array: candidates and queries
                for f in todo:
                    sc_all: Dict[str, torch.Tensor] = self.provider(f).score_many(x, x)
                    mi: int
                    measure: str
                    for mi, measure in enumerate(measures[f]):
                        sc: np.ndarray = sc_all[measure].float().cpu().numpy().reshape(len(idx), n_s, len(idx), n_s)
                        b: np.ndarray = np.arange(len(idx))
                        s_twin[f][gi][mi, idx] = sc[b, :, b, :]
        written: List[Path] = []
        for f in todo:
            arrays: Dict[str, np.ndarray] = {'qid': qs['qid'].to_numpy().astype(str), 'measures': np.array(measures[f])}
            for gi, g in enumerate(group_lists):
                arrays[f'sources_g{gi}'] = np.array(g)
                arrays[f's_twin_g{gi}'] = s_twin[f][gi]
            meta_out: Dict[str, Any] = {'set_id': es.set_id, 'feature': f, 'identity': identity_json(self.identity_of(f)), 'groups': group_lists, 'measures': measures[f],
                                        'tile_px': es.config['tile_px'], 'job': os.environ.get('SLURM_JOB_ID', ''), 'seconds': time.time() - t0}
            ScoreFile(arrays, meta_out).save(paths[f])
            written.append(paths[f])
        print(f'cell {cell}: twin scores of {len(todo)} features {todo}, {len(group_lists)} groups, {time.time() - t0:.0f} s', flush=True)
        return written
