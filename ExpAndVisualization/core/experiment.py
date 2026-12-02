"""One evaluation harness: an `Experiment` is a setting (evalset, sources, features, recipes, tables, figures); `run` scores what is missing (`score`) or turns the score
files into tables and figures (`report`). The numbers of different experiments compare because they come from the same scorer and the same card.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import pandas as pd
import torch

from ExpAndVisualization.core.card.cells import READS, ScoreCell, ScoreRead, TwinCell
from ExpAndVisualization.core.card.negatives import NEGATIVES
from ExpAndVisualization.core.card.stats import per_query, per_twin
from ExpAndVisualization.core.card.tables import TABLES, TableSpec, long_table, write_tables
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.figures import FIGURES, FigureSpec
from ExpAndVisualization.core.paths import EVALSET_ROOT, SCORES, score_path, twins_path
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.scoring.scorer import SCORERS, CellScorer
from ExpAndVisualization.core.screening import GROUPS, master_counts


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    evalset: str                               # EVALSETS key
    sources: Tuple[str, ...]                   # the query sources scored against the pool (empty: the experiment reads twin scores only)
    turn_sources: Tuple[str, ...]              # the sources that also get the three wrong quarter turns: every source compared with another one in `realistic`
    features: Tuple[str, ...]                  # tile mode: Features.FEATURES specs
    recipes: Tuple[str, ...]                   # NEGATIVES keys; the first is the conclusions'
    tables: Tuple[TableSpec, ...]
    figures: Tuple[FigureSpec, ...]
    twin_groups: Tuple[Tuple[str, ...], ...] = ()      # groups of sources of one geometry that are scored against each other (twin scores)
    claim: str = ''                                    # the five items of the proof (claim, test, controls, not shown, what it becomes), printed at the head of the report
    verdict: Optional[Callable[[pd.DataFrame], str]] = None      # the long table -> 'holds' | 'does not hold' | 'undetermined' (+ detail), by the rules fixed before any number


#: the fixed head of every table.md
REPORT_HEADER: str = (
    '**How to read these tables.** (1) The card counts the turns as the pipeline does: every quarter turn of a window is its own candidate, so a position turned wrongly is a '
    'negative (`realistic`); but the pipeline drops, within one turn, windows closer than `min_sep`, the card does not (the pool is a weighted sample), so the card\'s rank is >= '
    'the pipeline\'s. (2) A real photo has no truth table in RealTest: its pipeline rank is that of the candidate stage 3 verified; whether a candidate at the right position '
    'with a wrong turn would be accepted by stage 3 is not verified. (3) `R@K` is the centre-aligned read (the position is known: a ceiling); `R@K_lattice` is the expectation '
    'over a uniform offset to the nearest lattice window: conclusions read that column; in a real search windows within +-256 px also count, so it is a lower bound. '
    '(4) `all` weighs each group by (population / photos in the set) and assumes the excluded photos are like the kept ones within a group; for the `fov` set this does not hold '
    '(the excluded are edge and outside-tissue photos), so hard and easy read apart are the main reading. The population is the photos inside the tissue (region class in / edge).')


def group_weights(es: EvalSet) -> Tuple[Tuple[str, float], ...]:
    """A query of group g weighs (the photos of g in the master list) / (the queries of g in the set): every group is scaled to the photos it stands for."""
    pop: Dict[str, int] = master_counts()                 # core.screening; the keys are GROUPS = ('hard', 'easy')
    n: Dict[str, int] = {g: int((es.queries['group'] == g).sum()) for g in pop}
    return tuple((g, pop[g] / n[g] if n[g] else 1.0) for g in pop)


def require_rankable(exp: Experiment, es: EvalSet) -> None:
    """An experiment with sources ranks its features against a pool: a feature whose scores are a signed difference or a distance (`ScoreKind.pool` False) is twins only."""
    if not exp.sources:
        return
    scorer: Type[CellScorer] = SCORERS[str(es.config['mode'])]
    bad: List[str] = [f for f in exp.features if not scorer.pool_rankable(f)]
    if bad:
        raise ValueError(f'{exp.name}: {", ".join(bad)} score twins only; they cannot be ranked against a pool (give them twin_groups, not sources)')


def score(exp: Experiment, run_kind: str) -> int:
    es: EvalSet = EvalSet.load(EVALSET_ROOT / exp.evalset)
    require_rankable(exp, es)
    scorer: CellScorer = SCORERS[str(es.config['mode'])](torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    cell: str
    for cell in es.cells():
        if exp.sources:
            scorer.score_cell(es, cell, exp.sources, exp.turn_sources, exp.features, SCORES, run_kind)
        if exp.twin_groups:
            scorer.score_twins(es, cell, exp.twin_groups, exp.features, SCORES, run_kind)
    return 0


def read_cells(exp: Experiment, es: EvalSet) -> Tuple[List[ScoreCell], List[TwinCell]]:
    """The experiment's score files (pool scores when it has sources, twin scores when it has twin groups); an absent file is a ValueError that names it."""
    cells: List[ScoreCell] = []
    twins: List[TwinCell] = []
    f: str
    cell: str
    for f in exp.features:
        for cell in es.cells():
            if exp.sources:
                path: Path = score_path(SCORES, exp.evalset, f, cell)
                if not path.is_file():
                    raise ValueError(f'missing score file {path}')
                cells.append(ScoreCell.load(path, f, cell, es.set_id))
            if exp.twin_groups:
                tpath: Path = twins_path(SCORES, exp.evalset, f, cell)
                if not tpath.is_file():
                    raise ValueError(f'missing twin score file {tpath}')
                twins.append(TwinCell.load(tpath, f, cell, es.set_id))
    return cells, twins


def mixed_identities(reads: Sequence[ScoreRead]) -> List[str]:
    """One line a (set, feature) whose score files read so far do not all have the same identity (they were scored by different code or checkpoints); none when all agree."""
    by_feature: Dict[Tuple[str, str], Dict[str, int]] = {}
    r: ScoreRead
    for r in reads:
        counts: Dict[str, int] = by_feature.setdefault((r.set_id, r.feature), {})
        counts[r.identity] = counts.get(r.identity, 0) + 1
    lines: List[str] = []
    key: Tuple[str, str]
    ids: Dict[str, int]
    for key, ids in by_feature.items():
        if len(ids) > 1:
            parts: List[str] = [f'{n} files of identity {i}' if k == 0 else f'{n} of {i}' for k, (i, n) in enumerate(sorted(ids.items()))]
            lines.append(f'{key[1]} (set {key[0]}): ' + ', '.join(parts))
    return lines


def write_inputs(reads: Sequence[ScoreRead], out: Path) -> None:
    """`inputs.tsv`: the score files the report read, one line a file (sorted, no time), with the identity and job their meta records."""
    files: Dict[str, ScoreRead] = {r.file: r for r in reads}
    rows: List[Dict[str, str]] = [{'file': os.path.relpath(f, SCORES), 'kind': r.kind, 'set_id': r.set_id, 'feature': r.feature, 'cell': r.cell, 'identity': r.identity, 'job': r.job}
                                  for f, r in sorted(files.items())]
    pd.DataFrame(rows, columns=['file', 'kind', 'set_id', 'feature', 'cell', 'identity', 'job']).to_csv(out / 'inputs.tsv', sep='\t', index=False)


def figure_input(fs: FigureSpec, frames: Dict[str, pd.DataFrame], gw: Tuple[Tuple[str, float], ...],
                 memo: Dict[Tuple[str, Tuple[str, ...], str], Tuple[pd.DataFrame, Tuple[Tuple[str, float], ...]]]) -> Tuple[pd.DataFrame, Tuple[Tuple[str, float], ...]]:
    """The frame a figure draws and the population weights of its queries: the experiment's own, or (`fs.evalset`) the per-query frame of the existing score files of
    `fs.features` in that evaluation set, under `fs.recipe` (read once a (set, features, recipe); nothing is scored)."""
    if not fs.evalset:
        return frames[fs.frame], gw
    key: Tuple[str, Tuple[str, ...], str] = (fs.evalset, fs.features, fs.recipe)
    if key not in memo:
        es: EvalSet = EvalSet.load(EVALSET_ROOT / fs.evalset)
        cells: List[ScoreCell] = []
        f: str
        cell: str
        for f in fs.features:
            for cell in es.cells():
                path: Path = score_path(SCORES, fs.evalset, f, cell)
                if not path.is_file():
                    raise ValueError(f'missing score file {path}')
                cells.append(ScoreCell.load(path, f, cell, es.set_id))
        memo[key] = (per_query(cells, fs.recipe, es.queries), group_weights(es))
    return memo[key]


def query_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell]) -> pd.DataFrame:
    """The per-query frame of the experiment's pool score files under each of its recipes."""
    pq: pd.DataFrame = pd.concat([per_query(cells, r, es.queries) for r in exp.recipes], ignore_index=True)
    return pq[pq['source'].isin(exp.sources)].reset_index(drop=True)      # a score file keeps the sources of every job that wrote it; the report covers the experiment's own


def twin_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell]) -> pd.DataFrame:
    """The per-twin frame of the experiment's twin score files."""
    return per_twin(twins, es.queries)


@dataclass(frozen=True)
class FrameSource:
    """A frame the tables and figures read: when the experiment wants it, how it is made from the score files, and the file it is written to."""
    wanted: Callable[[Experiment], bool]
    make: Callable[[Experiment, EvalSet, List[ScoreCell], List[TwinCell]], pd.DataFrame]
    file: str


def has_sources(exp: Experiment) -> bool:
    return bool(exp.sources)


def has_twins(exp: Experiment) -> bool:
    return bool(exp.twin_groups)


#: name (`TableSpec.frame` / `FigureSpec.frame`) -> its source; the registration order is the order the files are written in
FRAME_SOURCES: Dict[str, FrameSource] = {}
register(FRAME_SOURCES, 'query')(FrameSource(has_sources, query_frame, 'per_query.tsv'))
register(FRAME_SOURCES, 'twin')(FrameSource(has_twins, twin_frame, 'per_twin.tsv'))


def json_value(o: object) -> str:
    """What json.dumps cannot serialise in run.json: a function by its name, anything else as str."""
    return getattr(o, '__qualname__', None) or str(o)


def report(exp: Experiment, out_root: Path, labels: Mapping[str, str]) -> int:
    READS.clear()
    es: EvalSet = EvalSet.load(EVALSET_ROOT / exp.evalset)
    require_rankable(exp, es)
    try:
        cells, twins = read_cells(exp, es)
    except ValueError as e:
        print(str(e), flush=True)
        return 1
    mixed: List[str] = mixed_identities(READS)
    if mixed:
        print('\n'.join(mixed), flush=True)
        return 1
    out: Path = out_root / exp.name
    out.mkdir(parents=True, exist_ok=True)
    old: Path
    for old in out.glob('*.png'):           # the report's own figures only: a renamed figure must not sit next to the new ones
        old.unlink()
    gw: Tuple[Tuple[str, float], ...] = group_weights(es)
    frames: Dict[str, pd.DataFrame] = {}
    name: str
    src: FrameSource
    for name, src in FRAME_SOURCES.items():
        if src.wanted(exp):
            frames[name] = src.make(exp, es, cells, twins)
            frames[name].to_csv(out / src.file, sep='\t', index=False)      # wide: one row a (feature, measure, source, recipe, query), one column a statistic
    tables: List[Tuple[str, pd.DataFrame]] = []
    ts: TableSpec
    for ts in exp.tables:
        spec: TableSpec = replace(ts, group_weights=gw)
        tables.append((f'{ts.table} [{ts.recipe}]', TABLES[ts.table](frames[ts.frame], spec)))
    head: str = REPORT_HEADER
    if exp.claim:
        head += '\n\n' + exp.claim
    if exp.verdict is not None:
        head += f'\n\nverdict: {exp.verdict(long_table(tables))}'
    write_tables(tables, out, head)
    fs: FigureSpec
    memo: Dict[Tuple[str, Tuple[str, ...], str], Tuple[pd.DataFrame, Tuple[Tuple[str, float], ...]]] = {}
    for fs in exp.figures:
        frame: pd.DataFrame
        weights: Tuple[Tuple[str, float], ...]
        frame, weights = figure_input(fs, frames, gw, memo)
        FIGURES[fs.figure](frame, replace(fs, labels=tuple(labels.items()), group_weights=weights), out)
    write_inputs(READS, out)
    mixed = mixed_identities(READS)
    if mixed:
        print('\n'.join('MIXED IDENTITIES (the report is not valid): ' + m for m in mixed), flush=True)
        return 1
    (out / 'run.json').write_text(json.dumps({'experiment': asdict(exp), 'set_id': es.set_id, 'group_weights': gw,
                                              'n_group': {g: int((es.queries['group'] == g).sum()) for g in GROUPS}}, indent=1, default=json_value))
    return 0


def run(exp: Experiment, mode: str, run_kind: str, out_root: Path, labels: Mapping[str, str]) -> int:
    """`score`: the missing score files of the experiment; `report`: its tables and figures in `results/domaingap_analysis/<name>`."""
    for r in exp.recipes:
        if r not in NEGATIVES:
            raise ValueError(f'{exp.name}: recipe {r!r} is not one of {tuple(NEGATIVES)}')
    t0: float = time.time()
    rc: int = score(exp, run_kind) if mode == 'score' else report(exp, out_root, labels) if mode == 'report' else 2
    print(f'timing: {exp.name} {mode} {time.time() - t0:.0f} s', flush=True)
    return rc


