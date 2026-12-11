"""One evaluation harness: an `Experiment` is a setting (evalset, sources, features, recipes, tables, figures); `run` scores what is missing (`score`) or turns the leaves of the score cache
into tables and figures (`report`). The numbers of different experiments compare because they come from the same scorer and the same card.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Type

import cv2
import numpy as np
import pandas as pd
import torch

from locascope.core.FigureFile import figure_snapshot, remove_stale_figures
from locascope.core.slides.SlideReader import SlideReader
from locascope.host.cpu import cpus_available

from ExpAndVisualization.core.availability import (MIN_GROUPS, PARTIAL_RC, Availability, Groups, Lack, availability_of, enough, log_lines, narrow_figure, narrow_table,
                                                   note_lines, partial_head, resolve_groups, table_needs)
from ExpAndVisualization.core.card.cells import READS, ScoreCell, ScoreRead, TwinCell, keep_queries, row_parts
from ExpAndVisualization.core.card.confusion import CellPlaces, Content, confuser_band, confusers, pair_frame, score_dist
from ExpAndVisualization.core.card.offset import lattice_by_feature, offset_curve
from ExpAndVisualization.core.card.negatives import NEGATIVES
from ExpAndVisualization.core.card.stats import QUERY_COLUMNS, per_query, per_twin
from ExpAndVisualization.core.card.tables import TABLES, TableSpec, table_name, write_tables
from ExpAndVisualization.core.contract import TILE
from ExpAndVisualization.core.evalsets.context import read_tiles
from ExpAndVisualization.core.evalsets.sets import MIN_LEVEL_SCALE, EvalSet, query_topleft
from ExpAndVisualization.core.figures import FIGURES, FigureSpec
from ExpAndVisualization.core.paths import EVALSET_ROOT, SCORE_CACHE
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.scorecache import MADE_BY, Need, cell_address
from ExpAndVisualization.core.scoring.scorer import SCORERS, CellScorer, FillOptions
from ExpAndVisualization.core.slides.reading import open_slide


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    evalset: str                               # EVALSETS key
    sources: Tuple[str, ...]                   # the query sources scored against the pool (empty: the experiment reads twin scores only)
    turn_sources: Tuple[str, ...]              # the sources that also get the three wrong quarter turns: every source compared with another one in `realistic`
    features: Tuple[str, ...]                  # tile mode: Features.FEATURES specs
    recipes: Tuple[str, ...]                   # NEGATIVES keys; the first is the conclusions'
    tables: Tuple[TableSpec, ...]              # always made: what the experiment's question needs, and every table a figure of it reads
    figures: Tuple[FigureSpec, ...]
    twin_groups: Tuple[Tuple[str, ...], ...] = ()      # groups of sources of one geometry that are scored against each other (twin scores)
    claim: str = ''                                    # the five items of the proof (claim, test, controls, not shown, what it becomes), printed at the head of the report
    groups: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()      # (name, feature specs) of what the reader compares; a feature in no group is a group of its own (`availability.resolve_groups`)
    probes: Tuple[Callable[[str], Optional[str]], ...] = ()   # report only: feature spec -> what it lacks outside the score files (e.g. a pipeline cache entry), None = nothing
    more_tables: Tuple[Tuple[str, Tuple[TableSpec, ...]], ...] = ()     # (group name, tables) a report makes only when the group is asked (`TABLES_ENV`); `tables` are always made, and hold every table a figure reads


#: the fixed head of every table.md
REPORT_HEADER: str = (
    '**How to read these tables.** (1) The card counts the turns as the pipeline does: every quarter turn of a window is its own candidate, so a position turned wrongly is a '
    'negative (`realistic`); but the pipeline drops, within one turn, windows closer than `min_sep`, the card does not (the pool is a weighted sample), so the card\'s rank is >= '
    'the pipeline\'s. (2) A real photo has no truth table in RealTest: its pipeline rank is that of the candidate stage 3 verified; whether a candidate at the right position '
    'with a wrong turn would be accepted by stage 3 is not verified. (3) `R@K` is the centre-aligned read (the position is known: a ceiling); `R@K_lattice` is the expectation '
    'over a uniform offset to the nearest lattice window: conclusions read that column; in a real search windows within +-256 px also count, so it is a lower bound. '
    '(4) Every table and figure reads all queries of the set as one population, each query weighing its `qweight` (Ki67: 1; PLISM: 1 / the shots of its place); '
    '`<column>=<value>` rows split by the set\'s splits. The queries are the screening list\'s photos placed inside the tissue (region class in / edge); the photos left out are in '
    'the set\'s left_out.tsv.')


def require_rankable(exp: Experiment, es: EvalSet) -> None:
    """An experiment with sources ranks its features against a pool: a feature whose scores are a signed difference or a distance (`ScoreKind.pool` False) is twins only."""
    if not exp.sources:
        return
    scorer: Type[CellScorer] = SCORERS[str(es.config['mode'])]
    bad: List[str] = [f for f in exp.features if not scorer.pool_rankable(f)]
    if bad:
        raise ValueError(f'{exp.name}: {", ".join(bad)} score twins only; they cannot be ranked against a pool (give them twin_groups, not sources)')


def needs_of(exp: Experiment) -> List[Need]:
    """The leaves the experiment reads: every feature on every source, the wrong turns of its turn sources, its twin groups."""
    return ([Need(f, 'scores', s) for f in exp.features for s in exp.sources] + [Need(f, 'turns', s) for f in exp.features for s in exp.turn_sources]
            + [Need(f, 'twins', group=tuple(g)) for f in exp.features for g in exp.twin_groups])


#: query/read threads when EXPVIS_WORKERS is not set: more threads take the cpu from the scoring thread, and 4 keeps the query of a
#: large cell parallel.
DEFAULT_WORKERS: int = 4


def fill_options() -> FillOptions:
    """The run's options from the environment (the entry point reads it once): EXPVIS_CELLS=a,b (none = every cell), EXPVIS_WORKERS (none = DEFAULT_WORKERS, at most the
    cpus this process may use), EXPVIS_AHEAD (none = 1)."""
    cells: Tuple[str, ...] = tuple(c for c in os.environ.get('EXPVIS_CELLS', '').split(',') if c)
    workers: int = int(os.environ.get('EXPVIS_WORKERS') or min(DEFAULT_WORKERS, cpus_available()))
    ahead: int = int(os.environ.get('EXPVIS_AHEAD') or 1)
    return FillOptions(cells, max(1, workers), max(0, ahead))


TABLES_ENV: str = 'EXPVIS_TABLES'        # comma-separated group names of `Experiment.more_tables` a report also makes; ALL_TABLES = every group; unset = none
ALL_TABLES: str = 'all'


def table_groups() -> Tuple[str, ...]:
    """The table groups asked in the environment (`TABLES_ENV`; the entry point reads it once); empty when it is unset."""
    return tuple(g.strip() for g in os.environ.get(TABLES_ENV, '').split(',') if g.strip())


def tables_of(exp: Experiment, asked: Sequence[str]) -> Tuple[TableSpec, ...]:
    """The tables a report of `exp` makes: `exp.tables`, then the groups of `exp.more_tables` named in `asked`, in the experiment's order (ALL_TABLES = every group).
    A name of `asked` that is no group of this experiment is another experiment's (one command reports several experiments): it is printed, not an error."""
    groups: Dict[str, Tuple[TableSpec, ...]] = dict(exp.more_tables)
    on: List[str] = [g for g in groups if ALL_TABLES in asked or g in asked]
    other: List[str] = [g for g in asked if g != ALL_TABLES and g not in groups]
    print(f'{exp.name}: {len(exp.tables)} tables always made; groups made {on or "none"}; groups not made {[g for g in groups if g not in on] or "none"}; '
          f'asked and not a group of it {other or "none"} ({TABLES_ENV}=<group>,...|{ALL_TABLES})', flush=True)
    return exp.tables + tuple(t for g in on for t in groups[g])


def score(exps: Sequence[Experiment], run_kind: str) -> int:
    """The missing leaves of every experiment of `exps`: the experiments of one evaluation set are filled together, a cell opened once for all of them."""
    options: FillOptions = fill_options()
    print(f'fill options: {options}', flush=True)
    key: str
    for key in dict.fromkeys(e.evalset for e in exps):
        es: EvalSet = EvalSet.load(EVALSET_ROOT / key)
        mine: List[Experiment] = [e for e in exps if e.evalset == key]
        e: Experiment
        for e in mine:
            require_rankable(e, es)
        scorer: CellScorer = SCORERS[str(es.config['mode'])](torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        needs: List[Need] = [n for e in mine for n in needs_of(e)]
        written: int = scorer.fill(es, needs, MADE_BY, run_kind, options)
        print(f'{key}: {len(set(needs))} leaves asked by {[e.name for e in mine]}, {written} written', flush=True)
    return 0


def scan_cells(exp: Experiment, es: EvalSet, groups: Groups) -> Tuple[Availability, List[ScoreCell], List[TwinCell]]:
    """The experiment's leaves that exist (pool scores when it has sources, twin scores when it has twin groups), what each feature lacks (`Lack`: a leaf, a source its
    leaves miss that another feature's leaves all have, a probe), and the cells of the groups that lack nothing, in the order feature, cell. The leaves of a dropped group that do
    exist are read too (`READS`: they are listed like the others). What is lacking is judged on the files as they are; the cells returned hold only the queries of `es`, and a
    cell without one is not returned."""
    loaded: Dict[str, List[ScoreCell]] = {f: [] for f in exp.features}
    twinned: Dict[str, List[TwinCell]] = {f: [] for f in exp.features}
    lacks: List[Lack] = []
    f: str
    cell: str
    for f in exp.features:
        for cell in es.cells():
            if exp.sources:
                sc: Optional[ScoreCell] = ScoreCell.fetch(MADE_BY, es.root.name, es.set_id, cell, f, exp.sources, None)
                if sc is not None:
                    loaded[f].append(sc)
                else:
                    lacks.append(Lack(f, f'no scores of {f} in {cell_address(MADE_BY, es.root.name, es.set_id, cell).dir}', 'score file'))
            if exp.twin_groups:
                tc: Optional[TwinCell] = TwinCell.fetch(MADE_BY, es.root.name, es.set_id, cell, f, exp.twin_groups)
                if tc is not None:
                    twinned[f].append(tc)
                else:
                    lacks.append(Lack(f, f'no twin scores of {f} in {cell_address(MADE_BY, es.root.name, es.set_id, cell).dir}', 'twin score file'))
    if exp.sources:
        # a source no feature has is not one group's lack (the experiment was never scored with it): `require_rows` stops such a report
        has: Dict[str, Set[str]] = {f: set.intersection(*(set(c.sources) for c in cs)) for f, cs in loaded.items() if cs}
        turns: Dict[str, Set[str]] = {f: set.intersection(*({str(s) for s in c.arrays['turn_sources']} for c in cs)) for f, cs in loaded.items() if cs}
        any_has: Set[str] = set().union(*has.values())
        any_turn: Set[str] = set().union(*turns.values())
        s: str
        for f in has:
            lacks += [Lack(f, f'its score files have no source {s} (other features have it)', f'source {s}') for s in exp.sources if s in any_has - has[f]]
            lacks += [Lack(f, f'its score files have no wrong-turn scores of {s} (other features have them)', f'turn scores of {s}')
                      for s in exp.turn_sources if s in any_turn - turns[f]]
    probe: Callable[[str], Optional[str]]
    for probe in exp.probes:
        for f in exp.features:
            why: Optional[str] = probe(f)
            if why:
                lacks.append(Lack(f, why, why))
    av: Availability = availability_of(groups, lacks)
    cells: List[ScoreCell] = keep_queries([c for f in exp.features if f not in av.dropped_features for c in loaded[f]], es.qids)
    twins: List[TwinCell] = keep_queries([t for f in exp.features if f not in av.dropped_features for t in twinned[f]], es.qids)
    return av, cells, twins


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
    rows: List[Dict[str, str]] = [{'file': os.path.relpath(f, SCORE_CACHE), 'kind': r.kind, 'set_id': r.set_id, 'feature': r.feature, 'cell': r.cell, 'identity': r.identity, 'job': r.job}
                                  for f, r in sorted(files.items())]
    pd.DataFrame(rows, columns=['file', 'kind', 'set_id', 'feature', 'cell', 'identity', 'job']).to_csv(out / 'inputs.tsv', sep='\t', index=False)


#: (set, features, recipe) -> (per-query frame, the features not read)
FigureMemo = Dict[Tuple[str, Tuple[str, ...], str], Tuple[pd.DataFrame, Tuple[str, ...]]]


def figure_input(fs: FigureSpec, frames: Dict[str, pd.DataFrame], memo: FigureMemo, exp_groups: Groups) -> Tuple[pd.DataFrame, Tuple[str, ...]]:
    """The frame a figure draws and the features not read: the experiment's own frame, or (`fs.evalset`) the per-query frame of the
    existing score files of `fs.features` in that evaluation set, under `fs.recipe` (read once a (set, features, recipe); nothing is scored). A group (of `exp_groups`) with a
    file missing is left out whole; when fewer than MIN_GROUPS groups would be left, a ValueError names the missing files."""
    if not fs.evalset:
        return frames[fs.frame], ()
    key: Tuple[str, Tuple[str, ...], str] = (fs.evalset, fs.features, fs.recipe)
    if key not in memo:
        es: EvalSet = EvalSet.load(EVALSET_ROOT / fs.evalset).reported()
        groups: Groups = resolve_groups(fs.features, tuple((g, tuple(f for f in m if f in fs.features)) for g, m in exp_groups if any(f in fs.features for f in m)))
        lacks: List[Lack] = []
        f: str
        cell: str
        got: Dict[Tuple[str, str], Optional[ScoreCell]] = {}
        for f in fs.features:
            for cell in es.cells():
                got[(f, cell)] = ScoreCell.fetch(MADE_BY, es.root.name, es.set_id, cell, f, None, None)
                if got[(f, cell)] is None:
                    lacks.append(Lack(f, f'no scores of {f} in {cell_address(MADE_BY, es.root.name, es.set_id, cell).dir}', 'score file'))
        av: Availability = availability_of(groups, lacks)
        if not enough(av):
            raise ValueError('\n'.join(f'missing: {lack.what}' for lack in lacks))
        cells: List[ScoreCell] = []
        for f in fs.features:
            if f in av.dropped_features:
                continue
            for cell in es.cells():
                fetched: Optional[ScoreCell] = got[(f, cell)]
                if fetched is not None:
                    cells.append(fetched)
        memo[key] = (per_query(keep_queries(cells, es.qids), fs.recipe, es.queries, QUERY_COLUMNS + es.splits), tuple(f for f in fs.features if f in av.dropped_features))
    return memo[key]


def query_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The per-query frame of the experiment's pool score files under each of its recipes (`made` unused: made from the score files)."""
    pq: pd.DataFrame = pd.concat([per_query(cells, r, es.queries, QUERY_COLUMNS + es.splits) for r in exp.recipes], ignore_index=True)
    return pq[pq['source'].isin(exp.sources)].reset_index(drop=True)      # the cells hold the experiment's own sources; the filter is harmless


def twin_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The per-twin frame of the experiment's twin score files (`made` unused: made from the score files)."""
    return per_twin(twins, es.queries)


@dataclass(frozen=True)
class FrameSource:
    """A frame the tables and figures read: when the experiment wants it, how it is made from the score files (and the frames made before it), and the file it is written to."""
    wanted: Callable[[Experiment], bool]
    make: Callable[[Experiment, EvalSet, List[ScoreCell], List[TwinCell], Mapping[str, pd.DataFrame]], pd.DataFrame]
    file: str


def has_sources(exp: Experiment) -> bool:
    return bool(exp.sources)


def has_twins(exp: Experiment) -> bool:
    return bool(exp.twin_groups)


#: name (`TableSpec.frame` / `FigureSpec.frame`) -> its source; the registration order is the order the files are written in
FRAME_SOURCES: Dict[str, FrameSource] = {}
register(FRAME_SOURCES, 'query')(FrameSource(has_sources, query_frame, 'per_query.tsv'))
register(FRAME_SOURCES, 'twin')(FrameSource(has_twins, twin_frame, 'per_twin.tsv'))


def wants_common(exp: Experiment) -> bool:
    """An experiment wants the common frame when a table or a figure of it reads `frame='common'` (it has sources then)."""
    return has_sources(exp) and (any(t.frame == 'common' for t in exp.tables) or any(f.frame == 'common' for f in exp.figures))


def common_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The per-query frame (`made['query']`) on the queries that have a finite hit100_lattice in EVERY row of the experiment under its first recipe (the conclusions'):
    curves, paired and contrast tables all read the same queries. Prints how many queries are kept."""
    pq: pd.DataFrame = made['query']
    first: pd.DataFrame = pq[pq['recipe'] == exp.recipes[0]]
    keep: Optional[Set[str]] = None
    rid: str
    for rid in dict.fromkeys(first['row']):
        q: Set[str] = set(first.loc[(first['row'] == rid) & first['hit100_lattice'].notna(), 'qid'])
        keep = q if keep is None else keep & q
    kept: Set[str] = keep or set()
    print(f'{exp.name}: common frame {len(kept)} of {pq["qid"].nunique()} queries', flush=True)
    return pq[pq['qid'].isin(kept)].reset_index(drop=True)


register(FRAME_SOURCES, 'common')(FrameSource(wants_common, common_frame, 'per_query_common.tsv'))


def places_of(es: EvalSet, cells: Sequence[ScoreCell]) -> Dict[str, CellPlaces]:
    """The candidate places of every cell that has a score file (the pool file and the query rows of the set)."""
    out: Dict[str, CellPlaces] = {}
    name: str
    for name in dict.fromkeys(c.cell for c in cells):
        rows: np.ndarray = es.rows_of(name)
        qs: pd.DataFrame = es.queries.iloc[rows]
        out[name] = CellPlaces(name, qs['qid'].to_numpy().astype(str), qs['qweight'].to_numpy(np.float64), qs['mask_frac'].to_numpy(np.float64), query_topleft(qs),
                               es.pool(name).centres.astype(np.float64), es.soft[rows], float(es.config['same_place']) * TILE,
                               qs['slide'].to_numpy().astype(str), qs['index'].to_numpy(np.int64))
    return out


def content_of(es: EvalSet, places: Mapping[str, CellPlaces]) -> Content:
    """(cell, query row) -> the number of SIFT keypoints of the scan tile at the query's true place (`query_tl`, the query's own level), 0 when the tile does not read;
    a query is read once."""
    sift: cv2.SIFT = cv2.SIFT_create()
    seen: Dict[Tuple[str, int], int] = {}

    def content(cell: str, qi: int) -> int:
        if (cell, qi) not in seen:
            q: pd.Series = es.queries.iloc[es.rows_of(cell)[qi]]
            reader: SlideReader = open_slide(str(q['slide']), es.slide_dataset)
            tiles: np.ndarray
            ok: np.ndarray
            _, tiles, ok = next(read_tiles(reader, places[cell].query_tl[qi:qi + 1], int(q['level']), float(q['ds']), TILE))
            seen[(cell, qi)] = len(sift.detect(cv2.cvtColor(tiles[0], cv2.COLOR_RGB2GRAY), None)) if ok[0] else 0
        return seen[(cell, qi)]

    return content


def wants_frame(name: str) -> Callable[[Experiment], bool]:
    """An experiment wants the frame `name` when a figure of it reads `frame=name` (it has sources then)."""
    def wanted(exp: Experiment) -> bool:
        return has_sources(exp) and any(f.frame == name for f in exp.figures)
    return wanted


def figure_rows(exp: Experiment, name: str) -> List[Tuple[str, str]]:
    """(recipe, row id) of every figure of the experiment that reads frame `name`: per (recipe, source) of its `columns`, its rows of that source (first-seen order, no repeats)."""
    return list(dict.fromkeys((rec, rid) for fs in exp.figures if fs.frame == name for rec, src in fs.columns for rid in fs.rows if row_parts(rid)[2] == src))


def score_dist_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The score distributions the `score_dist` figures of the experiment draw (`card.confusion.score_dist`)."""
    return score_dist(cells, places_of(es, cells), figure_rows(exp, 'score_dist'))


def confusers_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The drawn examples and their confusers of the `confusers` figures (`card.confusion.confusers`); `evalset` names the set the figure reads the tiles of."""
    places: Dict[str, CellPlaces] = places_of(es, cells)
    have: Set[str] = {c.feature for c in cells}
    content: Content = content_of(es, places)
    parts: List[pd.DataFrame] = [confusers(cells, places, fs.recipe, tuple(r for r in fs.rows if row_parts(r)[0] in have), content, fs.select) for fs in exp.figures
                                 if fs.frame == 'confusers']
    out: pd.DataFrame = pd.concat(parts, ignore_index=True)
    out.insert(0, 'evalset', exp.evalset)
    return out


def pair_rows(fs: FigureSpec) -> Tuple[List[Tuple[str, str]], str]:
    """The rows of a `pairs` figure: the pairs of signals as consecutive (A, B) row ids, then ONE last row id, the row whose hit marks the dots (the P group). An even count is a ValueError."""
    if len(fs.rows) % 2 != 1:
        raise ValueError(f'{fs.figure}: rows = (A1, B1, ..., An, Bn, the row that marks the dots), an odd count; got {len(fs.rows)}')
    return [(fs.rows[i], fs.rows[i + 1]) for i in range(0, len(fs.rows) - 1, 2)], fs.rows[-1]


def pairs_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The per-query pair statistics of the `pairs` figures (`card.confusion.pair_frame`), each figure under its own recipe."""
    places: Dict[str, CellPlaces] = places_of(es, cells)
    parts: List[pd.DataFrame] = []
    fs: FigureSpec
    for fs in exp.figures:
        if fs.frame == 'pairs':
            pairs: List[Tuple[str, str]]
            found_by: str
            pairs, found_by = pair_rows(fs)
            parts.append(pair_frame(cells, places, fs.recipe, pairs, found_by))
    return pd.concat(parts, ignore_index=True)


register(FRAME_SOURCES, 'score_dist')(FrameSource(wants_frame('score_dist'), score_dist_frame, 'score_dist.tsv'))
register(FRAME_SOURCES, 'pairs')(FrameSource(wants_frame('pairs'), pairs_frame, 'pairs.tsv'))
register(FRAME_SOURCES, 'confusers')(FrameSource(wants_frame('confusers'), confusers_frame, 'confusers.tsv'))


def offset_frame(exp: Experiment, es: EvalSet, cells: List[ScoreCell], twins: List[TwinCell], made: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The offset curves of the `offset` figures (`card.offset.offset_curve`): from the per-query frame (`made['query']`, made before: 'query' is registered first), the
    confusers' band from `card.confusion.score_dist` of the same rows."""
    wanted: List[Tuple[str, str]] = figure_rows(exp, 'offset')
    band: pd.DataFrame = confuser_band(score_dist(cells, places_of(es, cells), wanted))
    return offset_curve(made['query'], band, wanted, lattice_by_feature(cells))


register(FRAME_SOURCES, 'offset')(FrameSource(wants_frame('offset'), offset_frame, 'offset.tsv'))


def json_value(o: object) -> str:
    """What json.dumps cannot serialise in run.json: a function by its name, anything else as str."""
    return getattr(o, '__qualname__', None) or str(o)


def draw_figures(exp: Experiment, frames: Dict[str, pd.DataFrame], groups: Groups, av: Availability, labels: Mapping[str, str], out: Path) -> None:
    """Every figure of the experiment, drawn into `out` from its frames; a partial report's notes go under each."""
    notes: List[str] = note_lines(av, dict(labels)) if av.partial else []
    fs: FigureSpec
    memo: FigureMemo = {}
    for fs in exp.figures:
        frame: pd.DataFrame
        lacking: Tuple[str, ...]
        frame, lacking = figure_input(fs, frames, memo, groups)
        shown: FigureSpec = narrow_figure(fs, av.dropped_features | frozenset(lacking))
        extra: List[str] = notes + ([f'PARTIAL DATA: no score files in {fs.evalset} for {", ".join(lacking)}; not drawn.'] if lacking else [])
        FIGURES[fs.figure](frame, replace(shown, labels=tuple(labels.items()), notes=tuple(extra)), out)


FIGURES_ONLY_ENV: str = 'EXPVIS_FIGURES_ONLY'    # '1': a report only redraws the figures, from the frames saved in its `out`
TEXT_COLUMNS: Tuple[str, ...] = ('chosen', 'select')    # text columns of a frame that may be empty strings from top to bottom


def saved_frame(path: Path) -> pd.DataFrame:
    """A frame as `report` wrote it: empty text cells come back as '' (read_csv gives NaN)."""
    frame: pd.DataFrame = pd.read_csv(path, sep='\t', low_memory=False, float_precision='round_trip')
    c: str
    for c in frame.columns:
        if c in TEXT_COLUMNS or frame[c].dtype == object:
            frame[c] = frame[c].fillna('')
    return frame


def report(exp: Experiment, out: Path, labels: Mapping[str, str]) -> int:
    """The tables and figures of the experiment from its score files, written to `out` (the caller says where). With a group lacking data (`scan_cells`) and at least MIN_GROUPS left, a partial report: the
    missing groups named in the log, at the head of table.md and in red under every figure, exit PARTIAL_RC. A figure's note goes under the PNG files it adds: a figure that
    rewrote an earlier figure's file name would be missed (no experiment does). With EXPVIS_FIGURES_ONLY=1 the figures are only redrawn, from the frames saved in `out`.
    Tables and figures read the set's reported queries (`EvalSet.reported`)."""
    READS.clear()
    exp = replace(exp, tables=tables_of(exp, table_groups()), more_tables=())
    whole: EvalSet = EvalSet.load(EVALSET_ROOT / exp.evalset)
    es: EvalSet = whole.reported()
    require_rankable(exp, es)
    groups: Groups = resolve_groups(exp.features, exp.groups)
    av: Availability
    cells: List[ScoreCell]
    twins: List[TwinCell]
    try:
        av, cells, twins = scan_cells(exp, es, groups)
    except ValueError as e:
        print(str(e), flush=True)
        return 1
    line: str
    for line in log_lines(exp.name, av):
        print(line, flush=True)
    if not enough(av):
        print(f'{exp.name}: only {len(av.kept)} of {len(av.groups)} groups have data, {MIN_GROUPS} are needed; nothing is written', flush=True)
        return 1
    mixed: List[str] = mixed_identities(READS)
    if mixed:
        print('\n'.join(mixed), flush=True)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    before: Dict[Path, float] = figure_snapshot(out)        # the report's own figures only (either format)
    if os.environ.get(FIGURES_ONLY_ENV) == '1':
        saved: Dict[str, pd.DataFrame] = {n: saved_frame(out / s.file) for n, s in FRAME_SOURCES.items() if s.wanted(exp)}
        draw_figures(exp, saved, groups, av, labels, out)
        print(f'{exp.name}: figures only, {len(remove_stale_figures(out, before))} stale figures removed', flush=True)
        return PARTIAL_RC if av.partial else 0
    left_out: str = (f'{len(whole.queries) - len(es.queries)} of {len(whole.queries)} queries left out (photo scale < {MIN_LEVEL_SCALE:g} of its level), '
                     f'{len(es.queries)} reported')
    print(f'{exp.name}: {left_out}', flush=True)
    frames: Dict[str, pd.DataFrame] = {}
    name: str
    src: FrameSource
    for name, src in FRAME_SOURCES.items():
        if src.wanted(exp):
            frames[name] = src.make(exp, es, cells, twins, frames)
            frames[name].to_csv(out / src.file, sep='\t', index=False)      # wide: one row a (feature, measure, source, recipe, query), one column a statistic
    tables: List[Tuple[str, pd.DataFrame]] = []
    skipped: List[Tuple[str, FrozenSet[str]]] = []
    ts: TableSpec
    for ts in exp.tables:
        title: str = table_name(ts.table, ts.recipe, ts.tag)
        narrowed: Optional[TableSpec] = narrow_table(ts, av)
        if narrowed is None:
            skipped.append((title, table_needs(ts)))
            print(f'MISSING {exp.name}: table {title} skipped: it needs {sorted(table_needs(ts) & av.dropped_features)}', flush=True)
            continue
        tables.append((title, TABLES[ts.table](frames[ts.frame], replace(narrowed, splits=es.splits))))
    head: str = f'{REPORT_HEADER}\n\n**Queries of the set:** {left_out}.'
    if av.partial:
        head = partial_head(av, skipped, dict(labels)) + '\n\n' + head
    if exp.claim:
        head += '\n\n' + exp.claim
    write_tables(tables, out, head)
    draw_figures(exp, frames, groups, av, labels, out)
    write_inputs(READS, out)
    mixed = mixed_identities(READS)
    if mixed:
        print('\n'.join('MIXED IDENTITIES (the report is not valid): ' + m for m in mixed), flush=True)
        return 1
    (out / 'run.json').write_text(json.dumps({'experiment': asdict(exp), 'set_id': es.set_id,
                                              'n_queries': int(len(es.queries))}, indent=1, default=json_value))
    stale: List[Path] = remove_stale_figures(out, before)   # a renamed figure must not sit next to the new ones; only now that every new figure exists
    print(f'{exp.name}: {len(stale)} stale figures removed', flush=True)
    if av.partial:
        print(f'PARTIAL REPORT {exp.name}: {len(av.kept)} of {len(av.groups)} groups; exit {PARTIAL_RC}', flush=True)
        return PARTIAL_RC
    return 0


def run(exp: Experiment, mode: str, run_kind: str, out: Path, labels: Mapping[str, str]) -> int:
    """`score`: the missing score files of the experiment; `report`: its tables and figures in `out`."""
    for r in exp.recipes:
        if r not in NEGATIVES:
            raise ValueError(f'{exp.name}: recipe {r!r} is not one of {tuple(NEGATIVES)}')
    t0: float = time.time()
    rc: int = score([exp], run_kind) if mode == 'score' else report(exp, out, labels) if mode == 'report' else 2
    print(f'timing: {exp.name} {mode} {time.time() - t0:.0f} s', flush=True)
    return rc


def run_score(exps: Sequence[Experiment], run_kind: str) -> int:
    """`score` for several experiments at once (one pass per cell for all of them)."""
    e: Experiment
    for e in exps:
        r: str
        for r in e.recipes:
            if r not in NEGATIVES:
                raise ValueError(f'{e.name}: recipe {r!r} is not one of {tuple(NEGATIVES)}')
    t0: float = time.time()
    rc: int = score(exps, run_kind)
    print(f'timing: {", ".join(e.name for e in exps)} score {time.time() - t0:.0f} s', flush=True)
    return rc


