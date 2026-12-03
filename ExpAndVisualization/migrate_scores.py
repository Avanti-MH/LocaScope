# DISPOSABLE (2026-12-04, spec_scorecache): cuts the score files of before the score cache (results/scores/**) into leaves, and compares reports made before and after.
# Delete this file, results/migration_check/ and results/scores/ once the user has verified the migration.
"""`python -u -m ExpAndVisualization.migrate_scores <mode> ...`

    migrate                      every old score file under `paths.SCORES` (the shared files, then each score space) -> leaves of the score cache (`scorecache.MADE_BY`). Reads the old files only:
                                 nothing of them is deleted, changed or moved. Repeatable: a leaf that is already there and equal is skipped.
    snapshot <label>             copy the per_query.tsv, per_query_common.tsv, per_twin.tsv and long.tsv under `paths.RESULTS/domaingap_analysis` to `paths.RESULTS/migration_check/<label>/`
    compare <label a> <label b>  the same files of two snapshots, a = before, b = after

The last line printed is `ALL PASS` or `FAILED (exit N)`."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from locascope.core.cache.Cache import CacheMismatch

import ExpAndVisualization.core.scoring                                              # noqa: F401  (fills SCORERS)
from ExpAndVisualization.core.contract import ID_SOURCE
from ExpAndVisualization.core.paths import RESULTS, SCORES
from ExpAndVisualization.core.scorecache import (FRAME_ARRAYS, FRAME_ID, MADE_BY, Need, ScoreEntry, frame_entry, frame_record, leaf_entry, leaf_record, read_leaf, stored_leaf,
                                                 write_leaf)
from ExpAndVisualization.core.scoring.scorer import SCORERS

CHECK_ROOT: Path = RESULTS / 'migration_check'
TABLE_NAMES: Tuple[str, ...] = ('per_query.tsv', 'per_query_common.tsv', 'per_twin.tsv', 'long.tsv')
MUST_BE_SAME: Tuple[str, ...] = ('per_query.tsv', 'per_query_common.tsv', 'per_twin.tsv')      # long.tsv: its differences are INFO (the order of the rows may change)
SET_KEYS: Tuple[str, ...] = ('radii', 'dirs', 'stride', 'tile_px', 'scope', 'exclude', 'mode')
TWINS_SUFFIX: str = '.twins.npz'


class Tally:
    """What `migrate` did: the counts and the lines for the user."""

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {'written': 0, 'same': 0, 'conflict': 0, 'skipped': 0}
        self.problems: List[str] = []

    def conflict(self, line: str) -> None:
        self.counts['conflict'] += 1
        self.problems.append(f'conflict: {line}')

    def skipped(self, line: str) -> None:
        self.counts['skipped'] += 1
        self.problems.append(f'skipped: {line}')


def put(entry: ScoreEntry, need: Need, record: Dict[str, Any], arrays: Dict[str, np.ndarray], also: Dict[str, Any], where: str, tally: Tally) -> None:
    """Write the leaf unless the cache holds it: the same record id and equal arrays = 'same'; anything else = a conflict (the leaf already there stays)."""
    stored: Optional[Dict[str, Any]]
    try:
        stored = stored_leaf(entry, need)
    except CacheMismatch as err:
        tally.conflict(f'{where}: {err}')
        return
    if stored is None:
        write_leaf(entry, need.variant, record, arrays, also)
        tally.counts['written'] += 1
        return
    held: Dict[str, np.ndarray] = read_leaf(entry, need.variant)
    equal: bool = (stored.get('id') == record['id'] and set(held) == set(arrays)
                   and all(np.array_equal(held[k], arrays[k], equal_nan=(held[k].dtype.kind == 'f')) for k in arrays))
    if equal:
        tally.counts['same'] += 1
    else:
        tally.conflict(f'{where} is not the leaf already at {entry.record_path(need.variant)} (from {stored.get("migrated_from")})')


def new_measures(feature: str, measures: List[str]) -> List[str]:
    """The measure keys of the score cache: `phase:<kind>` rows are `<kind>, <shift>` (spec_scorecache, decision 4); every other feature keeps its names."""
    if not feature.startswith('phase:'):
        return measures
    kind: str = feature[len('phase:'):]
    return [f'{kind}, {m.rpartition(", ")[2]}' for m in measures]


def old_files() -> Tuple[List[Path], List[Path]]:
    """(the pool score files, the twin score files) of the shared root, then of each score space; sorted."""
    roots: List[Path] = [SCORES] + sorted(p for p in (SCORES / 'spaces').glob('*') if p.is_dir())
    files: List[Path] = []
    root: Path
    for root in roots:
        set_dir: Path
        for set_dir in sorted(d for d in root.iterdir() if d.is_dir() and d.name != 'spaces'):
            files += sorted(set_dir.glob('*/*.npz'))
    return [f for f in files if not f.name.endswith(TWINS_SUFFIX)], [f for f in files if f.name.endswith(TWINS_SUFFIX)]


def load_all(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The arrays and the meta of an old score file."""
    z: Any = np.load(path)
    arrays: Dict[str, np.ndarray] = {k: z[k] for k in z.files if k != 'meta'}
    return arrays, json.loads(str(z['meta']))


def migrate_pool_file(path: Path, tally: Tally) -> None:
    set_key: str = path.parent.parent.name
    cell: str = path.name[:-len('.npz')]
    z: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    z, meta = load_all(path)
    feature: str = str(meta['feature'])
    set_id: str = str(meta['set_id'])
    ident: Dict[str, Any] = json.loads(meta['identity'])
    content: str = str(ident['content'])
    versions: Dict[str, int] = {str(k): int(v) for k, v in ident['versions'].items()}
    measures: List[str] = [str(m) for m in meta['measures']]
    if feature.startswith('phase:'):                          # decision 4: the label leaves the identity and the measure keys
        content = ''
        measures = new_measures(feature, measures)
    own: Optional[float]
    try:
        own = SCORERS[str(meta['mode'])].self_score(feature)
    except (ValueError, KeyError) as err:                      # a feature that is no longer registered
        tally.skipped(f'{path}: {err}')
        return
    sources: List[str] = [str(s) for s in z['sources']]
    turn_sources: List[str] = [str(s) for s in z['turn_sources']]
    # the self score of the file must be what the rule gives, else the leaves would not reproduce it
    s_self: np.ndarray = z['s_self']
    ok_self: bool = (np.array_equal(s_self, np.full(s_self.shape, own, np.float32)) if own is not None
                     else (ID_SOURCE not in sources or np.array_equal(s_self, z['s_pos'][:, :, sources.index(ID_SOURCE), 0], equal_nan=True)))
    if not ok_self:
        tally.skipped(f'{path}: its s_self is not what the self score rule gives')
        return
    # the frame: written once a cell, every later file must agree with it
    fe: ScoreEntry = frame_entry(MADE_BY, set_key, set_id, cell)
    frame: Dict[str, np.ndarray] = {k: z[k] for k in FRAME_ARRAYS}
    block: Dict[str, Any] = {k: meta[k] for k in SET_KEYS}
    stored_frame: Optional[Dict[str, Any]] = fe.stored(FRAME_ID)
    if stored_frame is None:
        write_leaf(fe, FRAME_ID, frame_record(set_id), frame, {'set': block, 'job': 'migrated', 'migrated_from': str(path)})
    else:
        held: Dict[str, np.ndarray] = read_leaf(fe, FRAME_ID)
        if not all(np.array_equal(held[k], frame[k]) for k in FRAME_ARRAYS) or stored_frame['set'] != block:
            tally.skipped(f'{path}: its frame arrays or set block differ from the frame of {set_key}/{cell}')
            return
    info: Dict[str, Any] = {'lattice': meta['lattice'], 'move_px': meta['move_px']} if 'lattice' in meta else {}
    also: Dict[str, Any] = {'measures': measures, 'self_score': own, 'info': info, 'job': str(meta.get('job', '')), 'seconds': float(meta.get('seconds', 0.0)),
                            'migrated_from': str(path)}
    si: int
    s: str
    for si, s in enumerate(sources):
        n: Need = Need(feature, 'scores', s)
        arrays: Dict[str, np.ndarray] = {'s_pos': z['s_pos'][:, :, si, 0], 's_soft': z['s_soft'][:, :, si], 's_pool': z['s_pool'][:, :, si],
                                         's_other_pos': z['s_other_pos'][:, :, si], 's_other_soft': z['s_other_soft'][:, :, si]}
        put(leaf_entry(MADE_BY, set_key, set_id, cell, feature, 'scores'), n, leaf_record(set_id, n, content, versions), arrays, also, f'{path} [{s}]', tally)
    ti: int
    for ti, s in enumerate(turn_sources):
        n = Need(feature, 'turns', s)
        si = sources.index(s)
        arrays = {'s_pos_wrong': z['s_pos'][:, :, si, 1:4], 's_pool_wrong': z['s_pool_wrong'][:, :, ti]}
        put(leaf_entry(MADE_BY, set_key, set_id, cell, feature, 'turns'), n, leaf_record(set_id, n, content, versions), arrays, also, f'{path} [{s} turns]', tally)


def migrate_twin_file(path: Path, tally: Tally) -> None:
    set_key: str = path.parent.parent.name
    cell: str = path.name[:-len(TWINS_SUFFIX)]
    z: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    z, meta = load_all(path)
    feature: str = str(meta['feature'])
    set_id: str = str(meta['set_id'])
    ident: Dict[str, Any] = json.loads(meta['identity'])
    content: str = str(ident['content'])
    versions: Dict[str, int] = {str(k): int(v) for k, v in ident['versions'].items()}
    measures: List[str] = [str(m) for m in meta['measures']]
    if feature.startswith('phase:'):
        content = ''
        measures = new_measures(feature, measures)
    g: int
    group: List[str]
    for g, group in enumerate(meta['groups']):
        if [str(s) for s in z[f'sources_g{g}']] != [str(s) for s in group]:
            tally.skipped(f'{path}: the sources of group {g} are not the meta\'s')
            continue
        n: Need = Need(feature, 'twins', group=tuple(str(s) for s in group))
        arrays: Dict[str, np.ndarray] = {'qid': z['qid'], 's_twin': z[f's_twin_g{g}']}
        also: Dict[str, Any] = {'measures': measures, 'group': list(n.group), 'info': {'tile_px': meta['tile_px']}, 'job': str(meta.get('job', '')),
                                'seconds': float(meta.get('seconds', 0.0)), 'migrated_from': str(path)}
        put(leaf_entry(MADE_BY, set_key, set_id, cell, feature, 'twins'), n, leaf_record(set_id, n, content, versions), arrays, also, f'{path} [twins {g}]', tally)


def migrate() -> int:
    if not SCORES.is_dir():
        print(f'no old score files: {SCORES} is not there', flush=True)
        return 1
    pool_files: List[Path]
    twin_files: List[Path]
    pool_files, twin_files = old_files()
    tally: Tally = Tally()
    p: Path
    for p in pool_files:
        migrate_pool_file(p, tally)
    for p in twin_files:
        migrate_twin_file(p, tally)
    print(f'migrate: read {len(pool_files)} score files and {len(twin_files)} twin score files; leaves {tally.counts}', flush=True)
    line: str
    for line in tally.problems:
        print(line, flush=True)
    return 0 if tally.counts['conflict'] == 0 and tally.counts['skipped'] == 0 else 1


def snapshot(label: str) -> int:
    src: Path = RESULTS / 'domaingap_analysis'
    dst: Path = CHECK_ROOT / label
    n: int = 0
    f: Path
    for f in sorted(src.rglob('*.tsv')):
        if f.name not in TABLE_NAMES:
            continue
        out: Path = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
        n += 1
    print(f'snapshot {label}: {n} files copied from {src} to {dst}', flush=True)
    return 0 if n else 1


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def rename_phase(a: pd.DataFrame) -> pd.DataFrame:
    """The measure of the `phase:` rows of the old table in the keys of the score cache (decision 4), and the row id made from it."""
    if not {'feature', 'measure'} <= set(a.columns):
        return a
    is_phase: pd.Series = a['feature'].str.startswith('phase:')
    new_measure: pd.Series = a['feature'].str[len('phase:'):] + ', ' + a['measure'].str.rpartition(', ')[2]
    a.loc[is_phase, 'measure'] = new_measure[is_phase]
    if 'row' in a.columns and 'source' in a.columns:
        a.loc[is_phase, 'row'] = a.loc[is_phase, 'feature'] + '|' + a.loc[is_phase, 'measure'] + '|' + a.loc[is_phase, 'source']
    return a


def max_differences(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """The largest absolute difference of each column both tables can read as numbers, the rows paired on (row, recipe, qid) where the tables have them."""
    keys: List[str] = [k for k in ('row', 'recipe', 'qid') if k in a.columns and k in b.columns]
    if not keys or a.duplicated(keys).any() or b.duplicated(keys).any():
        print('    (no unique (row, recipe, qid) to pair the rows on: no per-column differences)', flush=True)
        return
    both: pd.DataFrame = a.merge(b, on=keys, suffixes=('_a', '_b'))
    col: str
    for col in a.columns:
        if col in keys or col not in b.columns:
            continue
        x: pd.Series = pd.to_numeric(both[f'{col}_a'], errors='coerce')
        y: pd.Series = pd.to_numeric(both[f'{col}_b'], errors='coerce')
        if x.isna().all() or y.isna().all():
            continue
        d: float = float((x - y).abs().max())
        if d > 0.0 or bool((x.isna() != y.isna()).any()):
            print(f'    column {col}: max |a - b| = {d:.3e} over {len(both)} paired rows; NaN only in a: {int((x.isna() & ~y.isna()).sum())}, only in b: {int((y.isna() & ~x.isna()).sum())}', flush=True)


def compare_file(rel: Path, pa: Path, pb: Path) -> bool:
    """True when the table `rel` of the two snapshots is the same."""
    a: pd.DataFrame = rename_phase(read_table(pa))
    b: pd.DataFrame = read_table(pb)
    if list(a.columns) != list(b.columns):
        print(f'FAIL {rel}: the columns differ: a {list(a.columns)}, b {list(b.columns)}', flush=True)
        return False
    a = a.sort_values(list(a.columns)).reset_index(drop=True)
    b = b.sort_values(list(b.columns)).reset_index(drop=True)
    if a.equals(b):
        print(f'SAME {rel} ({len(a)} rows)', flush=True)
        return True
    diff: pd.DataFrame = a.merge(b, how='outer', indicator=True)
    only_a: pd.DataFrame = diff[diff['_merge'] == 'left_only'].drop(columns='_merge')
    only_b: pd.DataFrame = diff[diff['_merge'] == 'right_only'].drop(columns='_merge')
    print(f'DIFF {rel}: a has {len(a)} rows, b has {len(b)}; only in a {len(only_a)} rows, only in b {len(only_b)}', flush=True)
    print('  first rows only in a:\n' + only_a.head(5).to_string(), flush=True)
    print('  first rows only in b:\n' + only_b.head(5).to_string(), flush=True)
    max_differences(a, b)
    return False


def compare(label_a: str, label_b: str) -> int:
    da: Path = CHECK_ROOT / label_a
    db: Path = CHECK_ROOT / label_b
    names_a: List[Path] = sorted(f.relative_to(da) for f in da.rglob('*.tsv'))
    names_b: List[Path] = sorted(f.relative_to(db) for f in db.rglob('*.tsv'))
    failed: int = 0
    rel: Path
    for rel in sorted(set(names_a) | set(names_b)):
        if rel not in names_a:
            print(f'ONLY IN {label_b}: {rel}', flush=True)
        elif rel not in names_b:
            print(f'ONLY IN {label_a}: {rel}', flush=True)
        else:
            same: bool = compare_file(rel, da / rel, db / rel)
            if not same and rel.name in MUST_BE_SAME:
                failed += 1
            elif not same:
                print(f'INFO {rel}: differs (the order of the rows may change; not a failure)', flush=True)
    return 1 if failed else 0


def main() -> int:
    args: List[str] = sys.argv[1:]
    rc: int
    if args[:1] == ['migrate']:
        rc = migrate()
    elif args[:1] == ['snapshot'] and len(args) == 2:
        rc = snapshot(args[1])
    elif args[:1] == ['compare'] and len(args) == 3:
        rc = compare(args[1], args[2])
    else:
        print(__doc__, flush=True)
        rc = 2
    print('ALL PASS' if rc == 0 else f'FAILED (exit {rc})', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
