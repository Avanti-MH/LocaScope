"""Score files and twin score files read whole (`ScoreCell`, `TwinCell`), and the id of a row of the per-query and per-twin frames (`row_id`). Pure numpy (no torch, no locascope)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ScoreRead:
    """One score file this process read: where it is and what its meta says it is (the report writes these to `inputs.tsv`)."""
    file: str            # absolute path
    kind: str            # 'pool' | 'twins'
    set_id: str
    feature: str
    cell: str
    identity: str        # the meta's `identity`; '' where it has none
    job: str             # the meta's `job`; '' where it has none


READS: List[ScoreRead] = []      # the score files this process read (`experiment.report` clears it at its start and writes it out at its end)


def checked_meta(path: Path, kind: str, feature: str, cell: str, set_id: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    """The meta of a score file, after it is checked to be of the evaluation set `set_id` (a ValueError names the file otherwise); the file is recorded in `READS`."""
    if str(meta.get('set_id')) != set_id:
        raise ValueError(f'{path}: its set_id {meta.get("set_id")!r} is not the evaluation set\'s {set_id!r}: the scores are of another build of the set; score again (STEP=score RUN=resume)')
    READS.append(ScoreRead(str(path), kind, set_id, feature, cell, str(meta.get('identity', '')), str(meta.get('job', ''))))
    return meta


@dataclass
class ScoreCell:
    """One score file (a feature in a cell) read whole."""
    feature: str
    cell: str
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    neg: Dict[Any, 'NegTable'] = field(default_factory=dict)

    @staticmethod
    def load(path: Path, feature: str, cell: str, set_id: str) -> 'ScoreCell':
        z: Any = np.load(path)
        return ScoreCell(feature, cell, {k: z[k] for k in z.files if k != 'meta'}, checked_meta(path, 'pool', feature, cell, set_id, json.loads(str(z['meta']))))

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
    """One twin score file (a feature in a cell) read whole: per group g, `sources_g<g>` [S_g] and `s_twin_g<g>` [M, Q, S_g, S_g] ([i, j]: source i as the query against source j
    as the candidate)."""
    feature: str
    cell: str
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    @staticmethod
    def load(path: Path, feature: str, cell: str, set_id: str) -> 'TwinCell':
        z: Any = np.load(path)
        return TwinCell(feature, cell, {k: z[k] for k in z.files if k != 'meta'}, checked_meta(path, 'twins', feature, cell, set_id, json.loads(str(z['meta']))))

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
