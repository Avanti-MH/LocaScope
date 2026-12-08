"""The counting of a comparison table of RealTest runs: the arms YOU list, one table line each, with the found rate, its 95 % interval, R@K and the time of each
stage, from the cache. Reads and counts only; `core/screen_layouts.py` turns the long table into the tables (markdown and LaTeX).

Input: a table file (<experiment>/tables/<name>.tsv, tab separated, a header line):
    row      the row label        (e.g. the input feature: 'CoAE xP2 cls')
    col      the column label     (e.g. the method: 'slidewin', 'WinViT vit512', 'FullScan ds8')
    stage3   the stage 3 label    (e.g. 'cascade', 'sift300': one matrix a label)
    s2       the START of the stage 2 cache entry name (`stage2=<name>`), e.g. 'winembed-Uni2CoAE-xP2-cls-edge1024-vit512-RankInfoNCE-SubJitter-'
    s3       the START of the stage 3 entry name (`answer_<name>.csv`), e.g. 'cascade-list-nms-x4-seed-x2-sift-magsac-ncc-stop-'
    cache    (optional) pins the cache job (a key of CACHES; no search). Empty = the first cache of CACHE_ORDER that holds the line's entry (s1 / s2 / s3
             prefixes, under the line's seg); the one used is printed a line
    s1       (optional) the START of the stage 1 entry: default the prototype every screening run uses; FullScan: 'level0'
    parts    (optional) the components the ROW has, comma separated from PARTS ('R,P,V', 'P'; empty = none: an FM row); every line of a row
             gives the same parts; it goes to long.tsv and to the variants layout
    sample   (optional) how the line is counted, a key of SAMPLES: 'screen' | 'full'; empty = 'screen'. 'screen' counts a line exactly like a
             screening line (the hard photos + the listed easy draws; the other photos' answers of a full cache are not read into the count),
             so a full run has the same 1819 estimate and interval. 'full' needs a cache that ran every photo (CACHES[job] is True): none
             found = stop. The dataset must list the sample (DATASETS[dataset].samples)
    seg      (optional) the tissue-mask recipe the entry was run with, a key of MASK_RECIPES; default DEFAULT_SEG. The cache path holds the recipe's id
             (`seg_dir`), so a line reads only the entries of its own mask
    dataset  (optional) the photo set, a key of DATASETS; default DEFAULT_DATASET
    pending  (optional) what will fill the line (a job not run yet). A pending line whose entry is not in the cache is `missing`: no number, the layouts
             write TODO; any other line without an entry stops. A pending line whose s2 / s3 is not known yet writes MISSING_S there
    ranked   (optional) 'no' = the line has no stage 2 rank (Exhaustive Scan): the rank layouts write a dash; anything else = it has one
A prefix must match exactly ONE entry of its cache (else it stops and prints what it matched); a cell with no line stays empty.

Found = an answer `FOUND_RULES[rule]` keeps, the rule of the line's dataset (`DATASETS[dataset].found`). `ncc` (the default of the Ki67 set): the answer's
confidence (the stage 3 NCC) is >= FOUND_NCC (NaN is never found). `ncc+centre32` is the optional stricter rule (dataset `ki67-centre32`): also the photo has
a confirmed checklist place and the answer's centre lies within CHECKLIST_TOL_PX of it.
R@K (K in KS) = found with the answer's stage 2 rank <= K (stage 3 goes down the list and stops at the first confirmed window: the rank is where the pipeline
found it).
`rate_all` = the found rate over all photos (every photo of the dataset), counted directly: `full` lines only (`screen` has none: NaN). `rate_all_low` = the
found rate over all photos as a number every line has: a `full` line's `rate_all`; a `screen` line's rate(1819) x 1819 / (all photos), the photos outside the
master list counted not found (a lower bound); `R@K_all_low` the same for R@K. `rate_all_kind` says which one it is ('counted' | 'lower bound').

THE POPULATIONS. Ki67: every photo of the checklists: 2009 = the master list (result/RealTestLists/screen_v1.tsv) 1819 (region class in / edge:
hard 531 + easy 1288) + 190 others (96 found by some method outside the regions, 94 found by none). PLISM: the PLISM_PHOTOS photos of the stage 1 outputs of
its lines; no master list. Each line is counted by its SAMPLE (the `sample` column, default `screen`; registry `SAMPLES`):
    screen   the screening list (screen_v1_run.tsv): hard 531 all + easy three ~5 % draws (198). rate(1819) = (hard found + 1288 x easy found /
             198) / 1819; its 95 % interval carries the easy share's Wilson interval (the only sampled part); rate_all not known (the 190 others
             were not run), rate_all_low is its lower bound
    full     every photo was run (RealTest, FullScan): counted, no sampling: rate(1819) exact, rate_all exact, and the 190 others found
The COMMON comparison is rate(1819) (every method on the same photos); rate_all is a full run's own range (FullScan searches outside the regions).
Not in the intervals: the training seed (WinViT xP2 retrained three times: 480 / 477 / 475 hard: an sd of ~2.5 photos, ~0.14 % of 1819).
Two methods on the same photos are better compared paired (McNemar).

TIME (from the cache, on the dataset's timed photos, the screening list for Ki67, so the lines are timed on the same photos): stage 1 `t_s` (its output,
a photo), stage 2 `t_s` (the search a photo, its median; the first photo of a slide also builds the map: its excess is the map build, once a
slide), stage 3 `t_s` (the photo's whole stage 3 wall time: the cache writes it on EVERY checked window's row, so it is read once a photo, never
summed) and the windows checked, a photo; means over the photos. stage 3 1 worker = the photo's `check_s` summed over its checked rows, a
mean over the photos: the estimate of ONE worker that confirms the candidates one after the other, no parallelism (a FullScan's stage 3 is
its scan; an output without `check_s` gives nan). total = stage 1 + stage 2 search + stage 3 (a missing stage counts 0); total 1 worker uses
the 1-worker stage 3. The map build is not in them (stage 2 is the search with the map built).

Output: `measure(table)` = the long table (LONG_COLUMNS, one line per table line, every number; `ran` / `needed` = the photos the entry ran of those its
sample needs / needs, `NEEDS`) and the population of each dataset the file uses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from locascope.cli.metrics.LocalizationAccuracy import NCC_FOUND
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES

from ExpAndVisualization.core.paths import CHECKLISTS, REALTEST_LISTS
from ExpAndVisualization.core.slides.homographies import CHECKLIST_TOL_PX, answer_rows, confirmed_rows, stage3_entries

MASTER: Path = REALTEST_LISTS / 'screen_v1.tsv'                                    # 1819 photos: slide, index, class, n_arms_found, group, draw
RUN_LIST: Path = REALTEST_LISTS / 'screen_v1_run.tsv'                                # what a screening run reads: hard + the three easy draws
DEFAULT_S1: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-'
CACHE_ORDER: Tuple[str, ...] = ('ExpRealTest', 'RealTest')                   # searched for a Ki67 line without a pinned cache, in this order
#: cache job -> whether it ran every photo of its dataset (what a `full` line needs); a new job (another mask's run under a new name) is one more line
CACHES: Dict[str, bool] = {'ExpRealTest': False, 'RealTest': True, 'ExpPlismRealTest': True}
DEFAULT_SEG: str = 'hest'                                                    # the mask recipe (MASK_RECIPES key) of a line without `seg`
DEFAULT_DATASET: str = 'ki67'
DEFAULT_SAMPLE: str = 'screen'
PLISM_PHOTOS: int = 780                                                      # the PLISM photos: the population a plism line is counted on must have exactly these
MISSING_S: str = '(job not run)'                                             # an s1 / s2 / s3 of a pending line whose entry name is not known yet: matches nothing
FOUND_NCC: float = NCC_FOUND
KS: Tuple[int, ...] = (1, 10, 30, 100)
PARTS: Tuple[str, ...] = ('R', 'P', 'V')                                     # the components a row can have (the `parts` column)
DRAWS: Tuple[str, ...] = ('1', '2', '3')                                     # the three easy draws of the master list
Z95: float = 1.959964
GROUPS: Tuple[str, ...] = ('hard', 'easy')                                  # the groups of the master list, in the order a report names them

Key = Tuple[str, int]                                                        # (slide, photo index)

SEG_IDS: Dict[str, str] = {}


def seg_dir(key: str) -> str:
    """The `seg=` directory value of the mask recipe `key` (`MASK_RECIPES[key].seg_id()`, e.g. hest -> hest-caadecfe1e1afe67): the cache path holds the id, not the
    recipe name, and hest and hest_ft share the method `hest`."""
    if key not in SEG_IDS:
        SEG_IDS[key] = MASK_RECIPES[key].seg_id()
    return SEG_IDS[key]


@dataclass(frozen=True)
class Line:
    """One line of the table file: where it goes (row, col, stage3 label) and the cache entries it reads."""
    row: str
    col: str
    stage3: str
    s2: str
    s3: str
    cache: str                                 # the cache read: the pinned one, else the first of CACHE_ORDER that holds the entry ('' when missing and unpinned)
    s1: str
    parts: str                                 # the row's components, comma separated from PARTS ('' = none)
    sample: str                                # the counting strategy, a key of SAMPLES: the line's column, else DEFAULT_SAMPLE
    seg: str                                   # MASK_RECIPES key (the `seg` column, else DEFAULT_SEG)
    dataset: str                               # DATASETS key (the `dataset` column, else DEFAULT_DATASET)
    pending: str                               # the `pending` column: what will fill the line ('' = nothing pending)
    ranked: bool                               # the `ranked` column is not 'no': the line has a stage 2 rank (Exhaustive Scan has none)
    missing: bool                              # the cache holds no entry for the line (only allowed when `pending`): the line renders TODO


@dataclass(frozen=True)
class Population:
    """The photos: every one (2009), the master list's group and draw (1819), the screening list (729)."""
    every: Set[Key]
    group: Dict[Key, Tuple[str, str]]          # master list: (hard | easy, draw '' | '1' | '2' | '3')
    listed: Set[Key]                           # the screening list
    n_hard: int
    n_easy: int                                # easy photos of the master list (1288)
    listed_easy: int                           # easy photos of the screening list (198)
    n_draw: Dict[str, int]


@dataclass(frozen=True)
class Found:
    """What one (stage 2, stage 3) entry found, by photo: the found photos and their stage 2 rank."""
    rank: Dict[Key, float]                     # found photo -> its answer's stage 2 rank
    slides: int
    stage3_name: str
    stage3_dirs: List[Tuple[str, Path]]
    ran: Set[Key]                              # every photo the entry's answer tables have a row for (an error row included): what it ran


def wilson(k: int, n: int) -> Tuple[float, float]:
    """The 95 % Wilson interval of k successes in n."""
    p: float = k / n
    den: float = 1.0 + Z95 ** 2 / n
    mid: float = (p + Z95 ** 2 / (2 * n)) / den
    half: float = Z95 * ((p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) ** 0.5) / den
    return mid - half, mid + half


def wilson_or_nan(k: int, n: int) -> Tuple[float, float]:
    """`wilson`, (nan, nan) when n is 0 (a dataset with no master list has no hard photos)."""
    return (float('nan'), float('nan')) if n == 0 else wilson(k, n)


def share(k: int, n: int) -> float:
    """k / n, nan when n is 0."""
    return float('nan') if n == 0 else k / n


def group_counts(master: pd.DataFrame) -> Dict[str, int]:
    """The photos of each group of the master list (`GROUPS`)."""
    return {g: int((master['group'] == g).sum()) for g in GROUPS}


def master_counts() -> Dict[str, int]:
    return group_counts(pd.read_csv(MASTER, sep='\t'))      # the ONE source of 531 / 1288


def ki67_population() -> Population:
    master: pd.DataFrame = pd.read_csv(MASTER, sep='\t')
    group: Dict[Key, Tuple[str, str]] = {(str(r.slide), int(r.index)): (str(r.group), '' if pd.isna(r.draw) else str(int(r.draw)))
                                         for r in master.itertuples()}
    run: pd.DataFrame = pd.read_csv(RUN_LIST, sep='\t')
    listed: Set[Key] = {(str(r.slide), int(r.index)) for r in run.itertuples()}
    every: Set[Key] = set()
    f: Path
    for f in sorted(CHECKLISTS.glob('*_mrxs.csv')):
        slide: str = f.name[:-len('_mrxs.csv')].replace('_', ',')
        every |= {(slide, int(i)) for i in pd.read_csv(f, usecols=['index'])['index']}
    easy_run: pd.DataFrame = run[run['group'] == 'easy']
    counts: Dict[str, int] = group_counts(master)
    return Population(every, group, listed, counts['hard'], counts['easy'], len(easy_run),
                      easy_run.groupby(easy_run['draw'].astype(int).astype(str)).size().to_dict())


def plism_population(lines: List[Line]) -> Population:
    """Every PLISM photo: the photos of the stage 1 outputs (`<photos>/stage1/output_<s1>.csv`) under the entries of the plism lines that have one; exactly
    PLISM_PHOTOS, else stop. No master list: no groups, no screening list."""
    every: Set[Key] = set()
    files: Set[Tuple[str, Path]] = set()
    line: Line
    for line in lines:
        if line.dataset != 'plism' or line.missing:
            continue
        name: str
        dirs: List[Tuple[str, Path]]
        for name, dirs in entry_names(line.cache, line.s1, line.seg).items():
            slide: str
            stage3: Path
            for slide, stage3 in dirs:
                s1_dir: Path = stage3.parent.parent
                files.add((slide, s1_dir.parent / 'stage1' / f'output_{s1_dir.name.split("=", 1)[1]}.csv'))
    path: Path
    for slide, path in sorted(files):
        if path.is_file():
            every |= {(slide, int(i)) for i in pd.read_csv(path, usecols=['index'])['index']}
    if len(every) != PLISM_PHOTOS:
        raise SystemExit(f'plism population: {len(every)} photos in the stage 1 outputs, not {PLISM_PHOTOS}')
    return Population(every, {}, set(), 0, 0, 0, {})


def holds(job: str, s1: str, s2: str, s3: str, seg: str) -> bool:
    """Whether the cache of `job` has a stage 2 entry starting `s2` with a stage 3 entry starting `s3` under it, run with the mask recipe `seg`."""
    entries: Dict[str, List[Tuple[str, Path]]] = entry_names(job, s1, seg)
    name: str
    for name in entries:
        if name.startswith(s2) and any(next(stage3.glob(f'answer_{s3}*.csv'), None) is not None for _, stage3 in entries[name]):
            return True
    return False


def find_cache(pinned: str, s1: str, s2: str, s3: str, sample: str, seg: str, pending: str, what: str) -> Tuple[str, bool]:
    """(the cache a line reads, whether its entry is missing). `pinned`: that cache (it must be in CACHES; a `full` line needs CACHES[pinned]); else the first of
    CACHE_ORDER (only those with CACHES[job] for a `full` line) that holds the entry. No entry: a pending line is missing (it renders TODO), any other line stops."""
    if pinned:
        if pinned not in CACHES:
            raise SystemExit(f'{what}: cache {pinned!r} is not in {sorted(CACHES)}')
        if sample == 'full' and not CACHES[pinned]:
            raise SystemExit(f'{what}: sample full needs a cache that ran every photo, not {pinned!r}')
        order: List[str] = [pinned]
    else:
        order = [c for c in CACHE_ORDER if sample != 'full' or CACHES[c]]
    job: str
    for job in order:
        if holds(job, s1, s2, s3, seg):
            return job, False
    if pending:
        print(f'{what}: no entry yet in {order} (pending: {pending}): TODO', flush=True)
        return (pinned or ''), True
    raise SystemExit(f'{what}: no cache of {order} holds stage 2 {s2!r} with stage 3 {s3!r} under seg {seg!r}')


def read_lines(path: Path) -> List[Line]:
    t: pd.DataFrame = pd.read_csv(path, sep='\t', dtype=str).fillna('')
    need: List[str] = ['row', 'col', 'stage3', 's2', 's3']
    miss: List[str] = [c for c in need if c not in t.columns]
    if miss:
        raise SystemExit(f'{path}: the columns {miss} are missing (need {need}; optional cache, s1, parts, sample, seg, dataset, pending, ranked)')
    lines: List[Line] = []
    r: pd.Series
    for _, r in t.iterrows():
        what: str = f'{path}: line {r["row"]!r} | {r["col"]!r}'
        dataset: str = str(r.get('dataset', '')) or DEFAULT_DATASET
        if dataset not in DATASETS:
            raise SystemExit(f'{what}: dataset {dataset!r} is not in {sorted(DATASETS)}')
        seg: str = str(r.get('seg', '')) or DEFAULT_SEG
        if seg not in MASK_RECIPES:
            raise SystemExit(f'{what}: seg {seg!r} is not in {sorted(MASK_RECIPES)}')
        sample: str = str(r.get('sample', '')) or DEFAULT_SAMPLE
        if sample not in SAMPLES or sample not in DATASETS[dataset].samples:
            raise SystemExit(f'{what}: sample {sample!r} is not in {sorted(DATASETS[dataset].samples)} (dataset {dataset!r})')
        s1: str = str(r.get('s1', '')) or DEFAULT_S1
        pending: str = str(r.get('pending', ''))
        ranked: bool = str(r.get('ranked', '')) != 'no'
        cache: str
        missing: bool
        cache, missing = find_cache(str(r.get('cache', '')), s1, str(r['s2']), str(r['s3']), sample, seg, pending, what)
        lines.append(Line(str(r['row']), str(r['col']), str(r['stage3']), str(r['s2']), str(r['s3']), cache, s1, str(r.get('parts', '')), sample,
                          seg, dataset, pending, ranked, missing))
    row_parts: Dict[str, str] = {}
    line: Line
    for line in lines:
        unknown: List[str] = [p for p in line.parts.split(',') if p and p not in PARTS]
        if unknown:
            raise SystemExit(f'{path}: row {line.row!r}: parts {unknown} are not in {PARTS}')
        if row_parts.setdefault(line.row, line.parts) != line.parts:
            raise SystemExit(f'{path}: row {line.row!r} gives different parts on its lines ({row_parts[line.row]!r} and {line.parts!r})')
    return lines


FoundRule = Callable[[pd.DataFrame, str], pd.DataFrame]       # (the answer rows of one slide's stage 3 entry, slide) -> the rows that count as found

CONFIRMED: Dict[str, pd.DataFrame] = {}    # slide -> its confirmed checklist rows indexed by photo (read once)


def confirmed_at(slide: str) -> pd.DataFrame:
    """The checklist rows a person confirmed of `slide` (`confirmed_rows`), indexed by photo; a photo twice is an error."""
    if slide not in CONFIRMED:
        ck: pd.DataFrame = confirmed_rows(str(CHECKLISTS), slide).set_index('index')
        if not ck.index.is_unique:
            raise SystemExit(f'{slide}: the checklist confirms a photo twice: {sorted(ck.index[ck.index.duplicated()])}')
        CONFIRMED[slide] = ck
    return CONFIRMED[slide]


def ncc_found(a: pd.DataFrame, slide: str) -> pd.DataFrame:
    """`ncc`: confidence (the stage 3 NCC) >= FOUND_NCC; NaN is never found."""
    return a[a['confidence'].astype(float) >= FOUND_NCC]


def ncc_centre_found(a: pd.DataFrame, slide: str) -> pd.DataFrame:
    """`ncc+centre32`: `ncc_found`, and the photo has a confirmed checklist place and the answer's centre (x0, y0) lies within CHECKLIST_TOL_PX of it."""
    hit: pd.DataFrame = ncc_found(a, slide)
    ck: pd.DataFrame = confirmed_at(slide)
    hit = hit[hit['index'].isin(ck.index)]
    at: pd.DataFrame = ck.loc[hit['index']]
    near: np.ndarray = np.hypot(hit['x0'].to_numpy(dtype=float) - at['x0'].to_numpy(dtype=float),
                                hit['y0'].to_numpy(dtype=float) - at['y0'].to_numpy(dtype=float)) <= CHECKLIST_TOL_PX
    return hit[near]


FOUND_RULES: Dict[str, FoundRule] = {'ncc': ncc_found, 'ncc+centre32': ncc_centre_found}


ENTRIES: Dict[Tuple[str, str, str], Dict[str, List[Tuple[str, Path]]]] = {}


def entry_names(job: str, s1: str, seg: str = DEFAULT_SEG) -> Dict[str, List[Tuple[str, Path]]]:
    """stage 2 entry name -> [(slide, its stage3 dir)] of the cache of `job` with the stage 1 starting `s1`, run with the mask recipe `seg` (read once a (job, s1, seg))."""
    if (job, s1, seg) not in ENTRIES:
        out: Dict[str, List[Tuple[str, Path]]] = {}
        for addr, stage3 in stage3_entries(job, s1 + '*', '*'):
            lv: Dict[str, str] = dict(addr.levels)
            if lv['seg'] != seg_dir(seg):
                continue
            out.setdefault(lv['stage2'], []).append((lv['slide'], stage3))
        ENTRIES[(job, s1, seg)] = out
    return ENTRIES[(job, s1, seg)]


def one(prefix: str, names: List[str], what: str) -> str:
    """The one name starting with `prefix`; stops with the matches when there is not exactly one."""
    hit: List[str] = [n for n in names if n.startswith(prefix)]
    if len(hit) != 1:
        raise SystemExit(f'{what} prefix {prefix!r} matches {len(hit)} entries: {hit[:8]}')
    return hit[0]


def found_of(dirs: List[Tuple[str, Path]], s3_prefix: str, rule: str) -> Found:
    """The stage 3 entry starting with `s3_prefix` in every slide of a stage 2 entry: its found photos (by `FOUND_RULES[rule]`) and their rank."""
    rank: Dict[Key, float] = {}
    s3_name: str = ''
    used: List[Tuple[str, Path]] = []
    ran: Set[Key] = set()
    slide: str
    stage3: Path
    for slide, stage3 in dirs:
        hit: List[str] = [n for n in (p.stem[len('answer_'):] for p in stage3.glob('answer_*.csv')) if n.startswith(s3_prefix)]
        if not hit:
            continue
        if len(hit) > 1:
            raise SystemExit(f'stage 3 prefix {s3_prefix!r} matches {hit} in {stage3}')
        s3_name = hit[0]
        used.append((slide, stage3))
        raw: pd.DataFrame = pd.read_csv(stage3 / f'answer_{s3_name}.csv')
        ran |= {(slide, int(i)) for i in raw['index']}
        a: pd.DataFrame = answer_rows(raw)
        if len(a):
            a = FOUND_RULES[rule](a, slide)
            rank.update({(slide, int(i)): float(r) for i, r in zip(a['index'], a['rank'])})
    return Found(rank, len(used), s3_name, used, ran)


# ── the samples: how a cache's photos stand for the population ─────────────────────────────────────────────────────────────────────

def screen_rates(f: Found, pop: Population, k: Optional[int]) -> Dict[str, Any]:
    """`screen`: hard counted, easy from the three draws; rate(1819) and its interval; the rate over all photos is not known, its lower bound counts the photos
    outside the master list as not found. k: found at rank <= k (None: found)."""
    ok: Callable[[Key], bool] = (lambda key: key in f.rank) if k is None else (lambda key: f.rank.get(key, np.inf) <= k)
    hard: int = sum(ok(key) for key, g in pop.group.items() if g[0] == 'hard')
    easy: int = sum(ok(key) for key, g in pop.group.items() if g[0] == 'easy' and key in pop.listed)
    lo, hi = wilson(easy, pop.listed_easy)
    n: int = pop.n_hard + pop.n_easy
    easy_found: Dict[str, int] = {d: 0 for d in DRAWS}                           # easy photos found, by draw
    key: Key
    g: Tuple[str, str]
    for key, g in pop.group.items():
        if g[0] == 'easy' and key in pop.listed and ok(key):
            easy_found[g[1]] += 1
    miss: Dict[str, float] = {f'easy_miss_d{d}': (pop.n_draw[d] - easy_found[d]) / pop.n_draw[d] for d in DRAWS}
    hard_lo: float
    hard_hi: float
    hard_lo, hard_hi = wilson(hard, pop.n_hard)
    r1819: float = (hard + pop.n_easy * easy / pop.listed_easy) / n
    lo95: float = (hard + pop.n_easy * lo) / n
    hi95: float = (hard + pop.n_easy * hi) / n
    n_all: int = len(pop.every)
    return {'rate1819': r1819, 'lo95': lo95, 'hi95': hi95, 'rate_all': float('nan'),
            'rate_all_low': r1819 * n / n_all, 'lo_all_low': lo95 * n / n_all, 'hi_all_low': hi95 * n / n_all, 'rate_all_kind': 'lower bound',
            'hard': hard, 'hard_rate': hard / pop.n_hard, 'hard_lo': hard_lo, 'hard_hi': hard_hi, **miss}


def full_rates(f: Found, pop: Population, k: Optional[int]) -> Dict[str, Any]:
    """`full`: every photo run: rate(1819) and the rate over all photos counted (the interval is the point: no sampling). A dataset with no master list
    (PLISM) has no 1819 and no hard photos: those numbers are nan."""
    ok: Callable[[Key], bool] = (lambda key: key in f.rank) if k is None else (lambda key: f.rank.get(key, np.inf) <= k)
    in_master: int = sum(ok(key) for key in pop.group)
    every: int = sum(ok(key) for key in pop.every)
    r: float = share(in_master, pop.n_hard + pop.n_easy)
    hard: int = sum(ok(key) for key, g in pop.group.items() if g[0] == 'hard')
    hard_lo: float
    hard_hi: float
    hard_lo, hard_hi = wilson_or_nan(hard, pop.n_hard)
    r_all: float = every / len(pop.every)
    return {'rate1819': r, 'lo95': r, 'hi95': r, 'rate_all': r_all, 'rate_all_low': r_all, 'lo_all_low': r_all, 'hi_all_low': r_all, 'rate_all_kind': 'counted',
            'hard': hard, 'hard_rate': share(hard, pop.n_hard), 'hard_lo': hard_lo, 'hard_hi': hard_hi, 'others_found': every - in_master,
            **{f'easy_miss_d{d}': float('nan') for d in DRAWS}}                  # no draws: every easy photo was run


SAMPLES: Dict[str, Callable[[Found, Population, Optional[int]], Dict[str, Any]]] = {'screen': screen_rates, 'full': full_rates}

#: the photos a sample needs its entry to have run (a registry, the twin of SAMPLES): screen = the screening list (729), full = every photo (2009)
NEEDS: Dict[str, Callable[[Population], Set[Key]]] = {'screen': lambda pop: pop.listed, 'full': lambda pop: pop.every}
if set(NEEDS) != set(SAMPLES):
    raise ValueError(f'screening: NEEDS {sorted(NEEDS)} and SAMPLES {sorted(SAMPLES)} name different samples')


@dataclass(frozen=True)
class Dataset:
    """A photo set: how its population is built, the found rule, the samples it can be counted by, the photos it is timed on."""
    population: Callable[[List[Line]], Population]
    found: str                                         # FOUND_RULES key
    samples: Tuple[str, ...]                           # SAMPLES keys a line of this dataset may use
    timed: Callable[[Population], Set[Key]]            # the photos `time_of` averages over


DATASETS: Dict[str, Dataset] = {
    'ki67': Dataset(lambda lines: ki67_population(), 'ncc', ('screen', 'full'), lambda pop: pop.listed),
    'ki67-centre32': Dataset(lambda lines: ki67_population(), 'ncc+centre32', ('screen', 'full'), lambda pop: pop.listed),   # the stricter count: the centre must also be at the checklist's place
    'plism': Dataset(plism_population, 'ncc', ('full',), lambda pop: pop.every)}                                              # PLISM has no confirmed place: NCC only


def coverage(f: Found, pop: Population, sample: str) -> Tuple[int, int]:
    """(photos of what `sample` needs that the entry ran, photos it needs)."""
    need: Set[Key] = NEEDS[sample](pop)
    return len(need & f.ran), len(need)


# ── the time of each stage (from the cache) ─────────────────────────────────────────────────────────────────────────────────────────

def time_of(f: Found, s2: str, listed: Set[Key]) -> Dict[str, float]:
    """Means over the listed photos the entry holds: stage 1 t_s, stage 2 t_s (a photo), stage 3 summed t_s and windows checked (a photo)."""
    t1: List[float] = []
    t2: List[float] = []
    builds: List[float] = []                                                            # a slide: the map build (its first photo minus the median)
    t3: List[float] = []
    t3_serial: List[float] = []                                                         # a photo: its checked windows' check_s summed (one worker)
    n3: List[float] = []
    slide: str
    stage3: Path
    for slide, stage3 in f.stage3_dirs:
        s1_dir: Path = stage3.parent.parent                                             # .../stage1=<s1>   (stage3 = .../stage1=<s1>/stage2=<s2>/stage3)
        stage2_dir: Path = s1_dir / 'stage2'                                            # .../stage1=<s1>/stage2/output_<s2>.csv
        s1_name: str = s1_dir.name.split('=', 1)[1]
        s1_file: Path = s1_dir.parent / 'stage1' / f'output_{s1_name}.csv'             # .../photos=<p>/stage1/output_<s1>.csv
        keep: Callable[[pd.DataFrame], pd.DataFrame] = lambda d: d[[(slide, int(i)) in listed for i in d['index']]]
        if s1_file.is_file():
            d1: pd.DataFrame = keep(pd.read_csv(s1_file, usecols=['index', 't_s']))
            t1 += d1.groupby('index')['t_s'].first().tolist()
        whole2: pd.Series = pd.read_csv(stage2_dir / f'output_{s2}.csv', usecols=['index', 't_s']).groupby('index', sort=False)['t_s'].first()
        if len(whole2) > 1:                         # the slide's first photo also builds the map: its excess over the median is the map build
            builds.append(float(whole2.iloc[0] - whole2.iloc[1:].median()))
        first: Any = whole2.index[0]
        t2 += [float(v) for i, v in whole2.items() if i != first and (slide, int(i)) in listed]   # the search alone (the map built)
        out3: Path = stage3 / f'output_{f.stage3_name}.csv'
        has_check: bool = 'check_s' in pd.read_csv(out3, nrows=0).columns              # an output without check_s has no one-worker time
        cols3: List[str] = ['index', 't_s', 'check_s'] if has_check else ['index', 't_s']
        d3: pd.DataFrame = keep(pd.read_csv(out3, usecols=cols3))
        g3: Any = d3.groupby('index')['t_s']
        t3 += g3.first().tolist()                                                 # the photo's stage 3 wall time, repeated on every checked row
        n3 += g3.size().tolist()
        if has_check:
            t3_serial += d3.groupby('index')['check_s'].sum().tolist()            # the photo's checks one after the other
    mean: Callable[[List[float]], float] = lambda v: float(np.nanmean(v)) if v else float('nan')
    med: Callable[[List[float]], float] = lambda v: float(np.nanmedian(v)) if v else float('nan')
    t1_mean: float = mean(t1)
    t2_med: float = med(t2)
    t3_mean: float = mean(t3)
    t3_serial_mean: float = mean(t3_serial)
    head: float = (0.0 if np.isnan(t1_mean) else t1_mean) + (0.0 if np.isnan(t2_med) else t2_med)   # stages 1 + 2 (a missing stage counts 0)
    return {'t_stage1_s': t1_mean, 't_stage2_search_s': t2_med, 't_map_build_s': mean(builds), 't_stage3_s': t3_mean,
            't_stage3_serial_s': t3_serial_mean, 't_total_s': head + t3_mean, 't_total_serial_s': head + t3_serial_mean,
            'windows_checked': mean(n3), 'timed_photos': len(t3)}


def line_found(line: Line) -> Tuple[str, Found]:
    """The stage 2 entry name of one table line and what its stage 3 entry found by its dataset's rule (stops where the line has no stage 3 entry, or is missing)."""
    if line.missing:
        raise SystemExit(f'{line}: the line is missing (pending {line.pending!r}): it has nothing to count')
    entries: Dict[str, List[Tuple[str, Path]]] = entry_names(line.cache, line.s1, line.seg)
    s2: str = one(line.s2, sorted(entries), f'stage 2 ({line.cache})')
    f: Found = found_of(entries[s2], line.s3, DATASETS[line.dataset].found)
    if f.slides == 0:
        raise SystemExit(f'{line}: no stage 3 entry starting with {line.s3!r} under {s2}')
    return s2, f


def hard_keys(pop: Population) -> List[Key]:
    """The master list's hard photos, sorted: the 531 every screening line runs."""
    return sorted(key for key, g in pop.group.items() if g[0] == 'hard')


ID_COLUMNS: Tuple[str, ...] = ('row', 'col', 'stage3', 'parts', 'dataset', 'seg', 'cache', 'sample', 'pending', 'missing', 'ranked', 's2', 's3')
RATE_COLUMNS: Tuple[str, ...] = ('rate1819', 'lo95', 'hi95', 'rate_all', 'rate_all_low', 'lo_all_low', 'hi_all_low', 'rate_all_kind', 'hard', 'hard_rate',
                                 'hard_lo', 'hard_hi', 'others_found') + tuple(f'easy_miss_d{d}' for d in DRAWS)
RANK_COLUMNS: Tuple[str, ...] = tuple(c for k in KS for c in (f'R@{k}', f'R@{k}_lo95', f'R@{k}_hi95', f'hard_R@{k}', f'R@{k}_all_low'))
TIME_COLUMNS: Tuple[str, ...] = ('t_stage1_s', 't_stage2_search_s', 't_map_build_s', 't_stage3_s', 't_stage3_serial_s', 't_total_s', 't_total_serial_s',
                                 'windows_checked', 'timed_photos')
TAIL_COLUMNS: Tuple[str, ...] = ('slides', 'ran', 'needed', 'stage2_entry', 'stage3_entry')
#: the columns of long.tsv, in order: the one contract between the counting and the layouts
LONG_COLUMNS: Tuple[str, ...] = ID_COLUMNS + RATE_COLUMNS + RANK_COLUMNS + TIME_COLUMNS + TAIL_COLUMNS
#: the text columns of long.tsv: read back as str with '' for empty (`screen_layouts.read_long`)
TEXT_COLUMNS: Tuple[str, ...] = ('row', 'col', 'stage3', 'parts', 'dataset', 'seg', 'cache', 'sample', 'pending', 's2', 's3', 'rate_all_kind', 'stage2_entry',
                                 'stage3_entry')


def line_numbers(line: Line, pop: Population) -> Dict[str, object]:
    """Every number of one table line, as long.tsv holds it (a missing line: only its identifying columns)."""
    ids: Dict[str, object] = {'row': line.row, 'col': line.col, 'stage3': line.stage3, 'parts': line.parts, 'dataset': line.dataset, 'seg': line.seg,
                              'cache': line.cache, 'sample': line.sample, 'pending': line.pending, 'missing': line.missing, 'ranked': line.ranked,
                              's2': line.s2, 's3': line.s3}
    if line.missing:
        return ids                                   # every number column stays empty (LONG_COLUMNS reindex): the layouts write TODO
    s2: str
    f: Found
    s2, f = line_found(line)
    sample: str = line.sample
    rates: Dict[str, Any] = SAMPLES[sample](f, pop, None)
    r_at: Dict[str, float] = {}
    k: int
    for k in KS:
        rk: Dict[str, Any] = SAMPLES[sample](f, pop, k)
        r_at.update({f'R@{k}': rk['rate1819'], f'R@{k}_lo95': rk['lo95'], f'R@{k}_hi95': rk['hi95'], f'hard_R@{k}': rk['hard_rate'],
                     f'R@{k}_all_low': rk['rate_all_low']})
    ran: int
    needed: int
    ran, needed = coverage(f, pop, sample)
    return {**ids, **rates, **r_at, **time_of(f, s2, DATASETS[line.dataset].timed(pop)), 'slides': f.slides, 'ran': ran, 'needed': needed,
            'stage2_entry': s2, 'stage3_entry': f.stage3_name}


def measure(table: Path) -> Tuple[pd.DataFrame, Dict[str, Population]]:
    """Every line of the table file counted: the long table (LONG_COLUMNS, a line a row, in file order) and the population of each dataset the file uses."""
    lines: List[Line] = read_lines(table)
    pops: Dict[str, Population] = {d: DATASETS[d].population(lines) for d in dict.fromkeys(ln.dataset for ln in lines)}
    rows: List[Dict[str, object]] = []
    line: Line
    for line in lines:
        print(f'{line.row} | {line.col} | {line.stage3}: cache {line.cache or "-"}, seg {line.seg}, dataset {line.dataset}, sample {line.sample}'
              + (' (missing: TODO)' if line.missing else ''), flush=True)
        numbers: Dict[str, object] = line_numbers(line, pops[line.dataset])
        if not line.missing and numbers['ran'] < numbers['needed']:
            print(f'COVERAGE {line.row} | {line.col}: ran {numbers["ran"]} of the {numbers["needed"]} photos sample {line.sample} needs', flush=True)
        rows.append(numbers)
    return pd.DataFrame(rows).reindex(columns=list(LONG_COLUMNS)), pops
