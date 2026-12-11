"""The scores of a feature in a cell, assembled from the leaves of the score cache (`fetch`) (`ScoreCell`, `TwinCell`), and the id of a row of the per-query and per-twin frames (`row_id`).
No torch (the cache classes of locascope import none)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

import numpy as np

from ExpAndVisualization.core.contract import ID_SOURCE
from ExpAndVisualization.core.scorecache import FRAME_ID, Need, ScoreEntry, frame_entry, identity_text, leaf_entry, leaf_path, read_leaf, stored_leaf


@dataclass(frozen=True)
class ScoreRead:
    """One score file this process read: where it is and what its meta says it is (the report writes these to `inputs.tsv`)."""
    file: str            # absolute path
    kind: str            # 'scores' | 'turns' | 'twins'
    set_id: str
    feature: str
    cell: str
    identity: str        # the meta's `identity`; '' where it has none
    job: str             # the meta's `job`; '' where it has none


READS: List[ScoreRead] = []      # the score files this process read (`experiment.report` clears it at its start and writes it out at its end)


def stored_names(entry: ScoreEntry) -> List[str]:
    """The names (sources; twins: 'a|b|c') of the leaves an entry holds, sorted."""
    return sorted(str(entry.stored(i)['parts'][2]) for i in entry.ids())


def note_read(entry: ScoreEntry, variant: str, stored: Dict[str, Any], set_id: str, feature: str, cell: str) -> None:
    READS.append(ScoreRead(str(leaf_path(entry, variant)), entry.kind, set_id, feature, cell, identity_text(stored), str(stored.get('job', ''))))


#: array of a `ScoreCell` -> its axes that run over the cell's queries (`other_*`: the query, and the other queries that are its negatives); an array not named has none
SCORE_QUERY_AXES: Dict[str, Tuple[int, ...]] = {
    'qid': (0,),                    # [Q]
    's_pos': (1,),                  # [M, Q, S, 4]
    's_soft': (1,),                 # [M, Q, S, R, D]
    's_pool': (1,),                 # [M, Q, S, N]
    's_pool_wrong': (1,),           # [M, Q, T, 3, N]
    's_other_pos': (1, 3),          # [M, Q, S, Q]
    's_other_soft': (1, 3),         # [M, Q, S, Q, R * D]
    's_self': (1,),                 # [M, Q]
    'valid': (0,),                  # [Q, N]
    'other_valid': (0, 1)}          # [Q, Q]


def take_queries(arrays: Mapping[str, np.ndarray], query_axes: Mapping[str, Tuple[int, ...]], keep: np.ndarray) -> Dict[str, np.ndarray]:
    """`arrays` with only the queries of `keep` (bool [Q]) along every query axis of `query_axes`."""
    out: Dict[str, np.ndarray] = dict(arrays)
    name: str
    axes: Tuple[int, ...]
    for name, axes in query_axes.items():
        axis: int
        for axis in axes:
            out[name] = np.compress(keep, out[name], axis=axis)
    return out


@dataclass
class ScoreCell:
    """The scores of a feature in a cell on its sources, assembled from the leaves of the score cache."""
    feature: str
    cell: str
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    neg: Dict[Any, 'NegTable'] = field(default_factory=dict)

    @staticmethod
    def fetch(made_by: str, set_key: str, set_id: str, cell: str, feature: str,
              sources: Optional[Sequence[str]], turn_sources: Optional[Sequence[str]]) -> Optional['ScoreCell']:
        """The scores of `feature` in `cell` on `sources` (None = every source the cache holds, sorted), with the wrong turns of those of `turn_sources` that the cache holds
        (None = every one it holds), as one cell in the layout the card reads. A source without a leaf is left out; None when the cell has no frame or none of the sources."""
        fe: ScoreEntry = frame_entry(made_by, set_key, set_id, cell)
        frame_stored: Optional[Dict[str, Any]] = fe.stored(FRAME_ID)
        if frame_stored is None:
            return None
        se: ScoreEntry = leaf_entry(made_by, set_key, set_id, cell, feature, 'scores')
        te: ScoreEntry = leaf_entry(made_by, set_key, set_id, cell, feature, 'turns')
        asked: List[str] = list(sources) if sources is not None else stored_names(se)
        recs: Dict[str, Dict[str, Any]] = {}
        s: str
        for s in asked:
            r: Optional[Dict[str, Any]] = stored_leaf(se, Need(feature, 'scores', s))
            if r is not None:
                recs[s] = r
        have: List[str] = [s for s in asked if s in recs]
        if not have:
            return None
        turn_recs: Dict[str, Dict[str, Any]] = {}
        for s in have:
            if turn_sources is None or s in turn_sources:
                tr: Optional[Dict[str, Any]] = stored_leaf(te, Need(feature, 'turns', s))
                if tr is not None:
                    turn_recs[s] = tr
        turn: List[str] = [s for s in have if s in turn_recs]
        first: Dict[str, Any] = recs[have[0]]
        measures: List[str] = [str(x) for x in first['measures']]
        for s in have:
            if [str(x) for x in recs[s]['measures']] != measures:
                raise ValueError(f'{feature}, cell {cell}: the leaves of {have[0]} and {s} have different measures')
        frame: Dict[str, np.ndarray] = read_leaf(fe, FRAME_ID)
        leaf: Dict[str, Dict[str, np.ndarray]] = {s: read_leaf(se, Need(feature, 'scores', s).variant) for s in have}
        wrong: Dict[str, Dict[str, np.ndarray]] = {s: read_leaf(te, Need(feature, 'turns', s).variant) for s in turn}
        m: int
        q: int
        m, q = leaf[have[0]]['s_pos'].shape
        n_pool: int = leaf[have[0]]['s_pool'].shape[-1]
        s_pos: np.ndarray = np.full((m, q, len(have), 4), np.nan, np.float32)
        i: int
        for i, s in enumerate(have):
            s_pos[:, :, i, 0] = leaf[s]['s_pos']
            if s in wrong:
                s_pos[:, :, i, 1:4] = wrong[s]['s_pos_wrong']
        arrays: Dict[str, np.ndarray] = {
            'qid': frame['qid'], 'sources': np.array(have), 'turn_sources': np.array(turn, dtype=str), 'measures': np.array(measures), 's_pos': s_pos,
            's_soft': np.stack([leaf[s]['s_soft'] for s in have], axis=2), 's_pool': np.stack([leaf[s]['s_pool'] for s in have], axis=2),
            's_pool_wrong': np.stack([wrong[s]['s_pool_wrong'] for s in turn], axis=2) if turn else np.full((m, q, 0, 3, n_pool), np.nan, np.float16),
            's_other_pos': np.stack([leaf[s]['s_other_pos'] for s in have], axis=2), 's_other_soft': np.stack([leaf[s]['s_other_soft'] for s in have], axis=2),
            'valid': frame['valid'], 'other_valid': frame['other_valid'], 'weight': frame['weight'], 'n_population': frame['n_population'], 'n_drawn': frame['n_drawn']}
        # the self score: the constant the record names, or the feature's own scores on ID_SOURCE (read for this alone when the caller did not ask for that source)
        own: Optional[float] = first['self_score']
        if own is not None:
            arrays['s_self'] = np.full((m, q), own, np.float32)
        elif ID_SOURCE in leaf:
            arrays['s_self'] = leaf[ID_SOURCE]['s_pos']
        else:
            id_need: Need = Need(feature, 'scores', ID_SOURCE)
            id_rec: Optional[Dict[str, Any]] = stored_leaf(se, id_need)
            if id_rec is None:
                arrays['s_self'] = np.full((m, q), np.nan, np.float32)
            else:
                arrays['s_self'] = read_leaf(se, id_need.variant)['s_pos']
                note_read(se, id_need.variant, id_rec, set_id, feature, cell)
        for s in have:
            note_read(se, Need(feature, 'scores', s).variant, recs[s], set_id, feature, cell)
        for s in turn:
            note_read(te, Need(feature, 'turns', s).variant, turn_recs[s], set_id, feature, cell)
        meta: Dict[str, Any] = {**frame_stored['set'], **first.get('info', {}), 'set_id': set_id, 'feature': feature, 'identity': identity_text(first),
                                'sources': have, 'turn_sources': turn, 'measures': measures}
        return ScoreCell(feature, cell, arrays, meta)

    def with_queries(self, keep: np.ndarray) -> 'ScoreCell':
        """The cell with only the queries of `keep` (bool [Q]); its negatives' tables are made anew."""
        return ScoreCell(self.feature, self.cell, take_queries(self.arrays, SCORE_QUERY_AXES, keep), self.meta)

    @property
    def sources(self) -> List[str]:
        return [str(s) for s in self.arrays['sources']]

    @property
    def measures(self) -> List[str]:
        return [str(s) for s in self.arrays['measures']]

    @property
    def turn_index(self) -> Dict[int, int]:
        """source number -> its number among the turn sources."""
        turn: List[str] = [str(s) for s in self.arrays['turn_sources']]
        return {self.sources.index(s): k for k, s in enumerate(turn)}


TWIN_KEYS: Tuple[str, ...] = ('row', 'feature', 'measure', 'source', 'qid')      # what identifies a line of a per-twin frame; `source` is the group's geometry label
TWIN_RECIPE: str = 'twins'                                                        # the `recipe` column of a per-twin frame (the twin tables use no negative recipe)


@dataclass
class TwinCell:
    """The twin scores of a feature in a cell, assembled from the leaves of the score cache: per group g, `sources_g<g>` [S_g] and `s_twin_g<g>` [M, Q, S_g, S_g] ([i, j]: source i as the query against source j
    as the candidate)."""
    feature: str
    cell: str
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    @staticmethod
    def fetch(made_by: str, set_key: str, set_id: str, cell: str, feature: str, groups: Optional[Sequence[Sequence[str]]]) -> Optional['TwinCell']:
        """The twin scores of `feature` in `cell` for `groups` (None = every group the cache holds, sorted by its sources); None when a group has no leaf (or none is held)."""
        te: ScoreEntry = leaf_entry(made_by, set_key, set_id, cell, feature, 'twins')
        asked: List[Tuple[str, ...]] = ([tuple(g) for g in groups] if groups is not None
                                        else sorted(tuple(str(s) for s in te.stored(i)['group']) for i in te.ids()))
        if not asked:
            return None
        recs: List[Dict[str, Any]] = []
        g: Tuple[str, ...]
        for g in asked:
            r: Optional[Dict[str, Any]] = stored_leaf(te, Need(feature, 'twins', group=g))
            if r is None:
                return None
            recs.append(r)
        measures: List[str] = [str(x) for x in recs[0]['measures']]
        r2: Dict[str, Any]
        for r2 in recs:
            if [str(x) for x in r2['measures']] != measures:
                raise ValueError(f'{feature}, cell {cell}: the twin leaves have different measures')
        arrays: Dict[str, np.ndarray] = {'measures': np.array(measures)}
        gi: int
        for gi, g in enumerate(asked):
            z: Dict[str, np.ndarray] = read_leaf(te, Need(feature, 'twins', group=g).variant)
            if gi == 0:
                arrays['qid'] = z['qid']
            elif not np.array_equal(z['qid'], arrays['qid']):
                raise ValueError(f'{feature}, cell {cell}: the twin leaves do not hold the same queries')
            arrays[f'sources_g{gi}'] = np.array(g)
            arrays[f's_twin_g{gi}'] = z['s_twin']
            note_read(te, Need(feature, 'twins', group=g).variant, recs[gi], set_id, feature, cell)
        meta: Dict[str, Any] = {'set_id': set_id, 'feature': feature, 'identity': identity_text(recs[0]), 'groups': [list(g) for g in asked], 'measures': measures,
                                **recs[0].get('info', {})}
        return TwinCell(feature, cell, arrays, meta)

    def with_queries(self, keep: np.ndarray) -> 'TwinCell':
        """The cell with only the queries of `keep` (bool [Q])."""
        query_axes: Dict[str, Tuple[int, ...]] = {'qid': (0,), **{f's_twin_g{g}': (1,) for g in range(self.n_groups)}}
        return TwinCell(self.feature, self.cell, take_queries(self.arrays, query_axes, keep), self.meta)

    @property
    def measures(self) -> List[str]:
        return [str(s) for s in self.arrays['measures']]

    @property
    def qids(self) -> List[str]:
        return [str(s) for s in self.arrays['qid']]

    @property
    def n_groups(self) -> int:
        return len(self.meta['groups'])

    def sources_of(self, g: int) -> List[str]:
        return [str(s) for s in self.arrays[f'sources_g{g}']]

    def twin(self, g: int) -> np.ndarray:
        return self.arrays[f's_twin_g{g}']


CellT = TypeVar('CellT', ScoreCell, TwinCell)


def keep_queries(cells: Sequence[CellT], qids: AbstractSet[str]) -> List[CellT]:
    """The cells with only their queries that are in `qids`, in order; a cell left without a query is not in the list."""
    out: List[CellT] = []
    c: CellT
    for c in cells:
        keep: np.ndarray = np.array([str(q) in qids for q in c.arrays['qid']], dtype=bool)
        if keep.all():
            out.append(c)
        elif keep.any():
            out.append(c.with_queries(keep))
    return out


def row_id(feature: str, measure: str, source: str) -> str:
    """The `feature|measure|source` id of a row of the per-query and per-twin frames."""
    return f'{feature}|{measure}|{source}'


def row_feature(rid: str) -> str:
    """The feature spec of a `feature|measure|source` row id (what precedes the first '|')."""
    return rid.partition('|')[0]


def row_parts(rid: str) -> Tuple[str, str, str]:
    """(feature, measure, source) of a `feature|measure|source` row id (the feature is before the first '|', the source after the last)."""
    feature: str = row_feature(rid)
    source: str = rid.rpartition('|')[2]
    measure: str = rid[len(feature) + 1:len(rid) - len(source) - 1]
    return feature, measure, source
