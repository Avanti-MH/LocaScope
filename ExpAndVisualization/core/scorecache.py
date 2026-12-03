"""The score cache: one leaf a (evaluation set, cell, feature, source), each with its own record, in a tree like the pipeline's cache (`locascope.core.cache.Cache`, the
template: the path form, the record written last, hit / miss / stale, staged writing). `ScoreAddress` and `ScoreEntry` subclass the template's `Address` and `Entry` and override
only what it cannot express: the tree (`LEVELS`, `ENTRY_LEVEL`) and the root (`paths.SCORE_CACHE`).

    <SCORE_CACHE>/<made_by>/evalset=<set key>-<set_id>/cell=<cell>/
        frame/                      what no feature changes: qid, valid, other_valid, weight, n_population, n_drawn
        feature=<feature tag>/
            scores/   <source tag>  s_pos [M, Q], s_soft [M, Q, R, D], s_pool [M, Q, N], s_other_pos [M, Q, Q], s_other_soft [M, Q, Q, R * D]     (the right quarter turn)
            turns/    <source tag>  s_pos_wrong [M, Q, 3], s_pool_wrong [M, Q, 3, N]                                                            (the three wrong quarter turns)
            twins/    g<group id>   qid [Q], s_twin [M, Q, S_g, S_g]

A record is the template's: `id` (`short_id(parts)`), `parts` = [feature spec, kind, name, the feature identity's content], `versions`, `upstream` = {set_id}; `record_diff`
compares these. What only describes the leaf is written beside them and never compared: `measures`, `self_score`, `info`, `group`, `job`, `seconds`.
Unlike the template, a variant is named by its source (`feature_tag`), not by a hash: `Entry.ids()` lists the sources, and a changed identity is a stale leaf written over.
Imports no torch."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from locascope.core.cache.Cache import Address, CacheMismatch, Entry
from locascope.core.config.ConfigIdentity import short_id

from ExpAndVisualization.core.paths import SCORE_CACHE, feature_tag

MADE_BY: str = os.environ.get('EXPVIS_SCORE_CACHE') or 'scores'      # the one root every job fills and every report reads (a test names its own)
LEVELS: Tuple[str, ...] = ('evalset', 'cell', 'feature')              # the tree: one chain, the root first
ENTRY_LEVEL: Dict[str, str] = {'frame': 'cell', 'scores': 'feature', 'turns': 'feature', 'twins': 'feature'}      # entry kind -> the level it sits at
FRAME_ID: str = 'frame'
FRAME_ARRAYS: Tuple[str, ...] = ('qid', 'valid', 'other_valid', 'weight', 'n_population', 'n_drawn')
COMPONENT: re.Pattern = re.compile(r'[A-Za-z0-9][A-Za-z0-9._,-]*\Z')


class ScoreAddress(Address):
    """A point of the score tree under `<SCORE_CACHE>/<made_by>/`. A level value is given as the name itself (a feature spec, a cell) and held as its tag."""
    __slots__ = ()

    def __init__(self, made_by: Optional[str] = None, **levels: str) -> None:
        super().__init__(made_by)                                   # checks `made_by`; no level of the pipeline's tree
        chain: Tuple[str, ...] = LEVELS[:len(levels)]
        if set(levels) != set(chain):
            raise ValueError(f'levels {sorted(levels)} are not a chain of the score tree {list(LEVELS)} from its root')
        held: List[Tuple[str, str]] = []
        k: str
        for k in chain:
            value: str = feature_tag(str(levels[k]))
            if not COMPONENT.match(value):
                raise ValueError(f'{k} {levels[k]!r} is not one path component')
            held.append((k, value))
        self.levels = tuple(held)

    def at(self, **more: str) -> 'ScoreAddress':
        clash: List[str] = sorted(set(more) & {k for k, _ in self.levels})
        if clash:
            raise ValueError(f'{self!r} already has {clash}')
        return ScoreAddress(self.made_by, **dict(self.levels), **more)

    def on(self, made_by: str) -> 'ScoreAddress':
        return ScoreAddress(made_by, **dict(self.levels))

    @property
    def root(self) -> Path:
        if self.made_by is None:
            raise ValueError(f'{self!r} names no root')
        return SCORE_CACHE / self.made_by

    def entry(self, kind: str) -> 'ScoreEntry':
        return ScoreEntry(self, kind)

    def children(self, kind: str) -> List[str]:
        if kind not in LEVELS or LEVELS.index(kind) != len(self.levels):
            raise ValueError(f'{kind!r} does not nest under {self.leaf!r} in the score tree')
        if not self.dir.is_dir():
            return []
        prefix: str = f'{kind}='
        return sorted(p.name[len(prefix):] for p in self.dir.glob(f'{prefix}*') if p.is_dir())


class ScoreEntry(Entry):
    """An entry of the score tree: everything but where it may sit is the template's (`status`, `stored`, `ids`, `members`, `drop`, `writing`)."""

    def __init__(self, address: ScoreAddress, kind: str) -> None:
        if kind not in ENTRY_LEVEL:
            raise ValueError(f'no entry kind {kind!r}; the kinds are {sorted(ENTRY_LEVEL)}')
        if address.leaf != ENTRY_LEVEL[kind]:
            raise ValueError(f'a {kind!r} entry sits at {ENTRY_LEVEL[kind]!r}, and {address!r} ends at {address.leaf!r}')
        self.address: ScoreAddress = address
        self.kind: str = kind


@dataclass(frozen=True)
class Need:
    """One leaf a consumer asks for: the scores ('scores') or the wrong-turn scores ('turns') of `feature` on `source`, or its twin scores ('twins') of `group`."""
    feature: str
    kind: str                           # 'scores' | 'turns' | 'twins'
    source: str = ''                    # scores, turns
    group: Tuple[str, ...] = ()         # twins: the sources, in the order of the array's axes

    @property
    def name(self) -> str:
        return '|'.join(self.group) if self.kind == 'twins' else self.source

    @property
    def variant(self) -> str:
        return 'g' + short_id(list(self.group)) if self.kind == 'twins' else feature_tag(self.source)


def cell_address(made_by: str, set_key: str, set_id: str, cell: str) -> ScoreAddress:
    return ScoreAddress(made_by, evalset=f'{set_key}-{set_id}', cell=cell)


def frame_entry(made_by: str, set_key: str, set_id: str, cell: str) -> ScoreEntry:
    return cell_address(made_by, set_key, set_id, cell).entry('frame')


def leaf_entry(made_by: str, set_key: str, set_id: str, cell: str, feature: str, kind: str) -> ScoreEntry:
    return cell_address(made_by, set_key, set_id, cell).at(feature=feature).entry(kind)


def frame_record(set_id: str) -> Dict[str, Any]:
    return {'id': FRAME_ID, 'parts': [set_id], 'versions': {}, 'upstream': {'set_id': set_id}}


def leaf_record(set_id: str, need: Need, content: str, versions: Dict[str, int]) -> Dict[str, Any]:
    """The record a write of `need` carries: what `Entry.status` compares."""
    parts: List[str] = [need.feature, need.kind, need.name, content]
    return {'id': short_id(parts), 'parts': parts, 'versions': dict(sorted(versions.items())), 'upstream': {'set_id': set_id}}


def stored_leaf(entry: ScoreEntry, need: Need) -> Optional[Dict[str, Any]]:
    """The record of the leaf of `need`, None when there is none. Two names with one tag (`sig:lp-8+24`, `sig:lp-8.24`) are refused: neither may read or overwrite the other."""
    stored: Optional[Dict[str, Any]] = entry.stored(need.variant)
    if stored is not None and list(stored['parts'][:3]) != [need.feature, need.kind, need.name]:
        raise CacheMismatch(f'{entry.record_path(need.variant)} is the leaf of {stored["parts"][:3]}, not of {[need.feature, need.kind, need.name]}: two names share one tag')
    return stored


def leaf_status(entry: ScoreEntry, need: Need, record: Dict[str, Any]) -> Tuple[str, List[str]]:
    """`Entry.status` of the leaf of `need` against the record a write would carry, after `stored_leaf`'s check."""
    stored_leaf(entry, need)
    return entry.status(need.variant, record)


def leaf_path(entry: ScoreEntry, variant: str) -> Path:
    return entry.path(entry.kind, variant, '.npz')


def write_leaf(entry: ScoreEntry, variant: str, record: Dict[str, Any], arrays: Dict[str, np.ndarray], also: Dict[str, Any]) -> Path:
    """One leaf, staged and moved into place with its record last (`Entry.writing`). `also` is what is written beside the record and never compared."""
    put: Any
    with entry.writing(variant, {**record, **also}) as put:
        with open(put(entry.kind, '.npz'), 'wb') as fh:
            np.savez(fh, **arrays)
    return leaf_path(entry, variant)


def read_leaf(entry: ScoreEntry, variant: str) -> Dict[str, np.ndarray]:
    z: Any = np.load(leaf_path(entry, variant))
    return {k: z[k] for k in z.files}


def identity_text(stored: Dict[str, Any]) -> str:
    """The feature identity a leaf was scored with, as one text (what `experiment.mixed_identities` compares)."""
    return json.dumps({'content': stored['parts'][3], 'versions': stored['versions']}, sort_keys=True)
