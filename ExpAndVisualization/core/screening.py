"""A comparison table of RealTest runs: the arms YOU list, one table line each, with the found rate, its 95 % interval, R@K and the
time of each stage, from the cache.

Input: a table file (<experiment>/tables/<name>.tsv, tab separated, a header line):
    row      the row label        (e.g. the input feature: 'CoAE xP2 cls')
    col      the column label     (e.g. the method: 'slidewin', 'WinViT vit512', 'FullScan ds8')
    stage3   the stage 3 label    (e.g. 'cascade', 'sift300': one matrix a label)
    s2       the START of the stage 2 cache entry name (`stage2=<name>`), e.g. 'winembed-Uni2CoAE-xP2-cls-edge1024-vit512-RankInfoNCE-SubJitter-'
    s3       the START of the stage 3 entry name (`answer_<name>.csv`), e.g. 'cascade-list-nms-x4-seed-x2-sift-magsac-ncc-stop-'
    cache    (optional) pins the cache job ('ExpRealTest' or 'RealTest'; no search). Empty = the first cache of CACHE_ORDER that holds the
             line's entry (s1 / s2 / s3 prefixes); the one used is printed a line
    s1       (optional) the START of the stage 1 entry: default the prototype every screening run uses; FullScan: 'level0'
    parts    (optional) the components the ROW has, comma separated from PARTS ('R,P,V', 'P'; empty = none: an FM row); every line of a row
             gives the same parts; it goes to long.tsv and to the ablation layout
    sample   (optional) how the line is counted, a key of SAMPLES: 'screen' | 'full'; empty = 'screen'. 'screen' counts a line exactly like a
             screening line (the hard photos + the listed easy draws; the other photos' answers of a full cache are not read into the count),
             so a full run has the same 1819 estimate and interval. 'full' needs a cache that ran every photo (FULL_CACHES, RealTest): none
             found = stop
A prefix must match exactly ONE entry of its cache (else it stops and prints what it matched); a cell with no line stays empty.

Found = an answer `FOUND_RULES[rule]` keeps; the default `FOUND_RULE` is `ncc`: the answer's confidence (the stage 3 NCC) is >= FOUND_NCC (NaN is never
found). `ncc+centre32` is the optional stricter rule: also the photo has a confirmed checklist place and the answer's centre lies within CHECKLIST_TOL_PX of it.
R@K (K in KS) = found with the answer's stage 2 rank <= K (stage 3 goes down the list and stops at the first confirmed window: the rank is where the pipeline
found it).
`rate_all` = the found rate over all photos (every checklist photo), counted directly: `full` lines only (`screen` has none: NaN). `rate_all_low` = the found
rate over all photos as a number every line has: a `full` line's `rate_all`; a `screen` line's rate(1819) x 1819 / (all photos), the photos outside the master
list counted not found (a lower bound); `R@K_all_low` the same for R@K. `rate_all_kind` says which one it is ('counted' | 'lower bound').

THE POPULATIONS. Every photo of the checklists: 2009 = the master list (result/RealTestLists/screen_v1.tsv) 1819 (region class in / edge:
hard 531 + easy 1288) + 190 others (96 found by some method outside the regions, 94 found by none). Each line is counted by its SAMPLE (the
`sample` column, default `screen`; registry `SAMPLES`):
    screen   the screening list (screen_v1_run.tsv): hard 531 all + easy three ~5 % draws (198). rate(1819) = (hard found + 1288 x easy found /
             198) / 1819; its 95 % interval carries the easy share's Wilson interval (the only sampled part); rate_all not known (the 190 others
             were not run), rate_all_low is its lower bound
    full     every photo was run (RealTest, FullScan): counted, no sampling: rate(1819) exact, rate_all exact, and the 190 others found
The COMMON comparison is rate(1819) (every method on the same photos); rate_all is a full run's own range (FullScan searches outside the regions).
Not in the intervals: the training seed (WinViT xP2 retrained three times: 480 / 477 / 475 hard: an sd of ~2.5 photos, ~0.14 % of 1819).
Two methods on the same photos are better compared paired (McNemar).

TIME (from the cache, on the photos of the screening list for every line, so the lines are timed on the same photos): stage 1 `t_s` (its output,
a photo), stage 2 `t_s` (the search a photo, its median; the first photo of a slide also builds the map: its excess is the map build, once a
slide), stage 3 `t_s` (the photo's whole stage 3 wall time: the cache writes it on EVERY checked window's row, so it is read once a photo, never
summed) and the windows checked, a photo; means over the photos. stage 3 1 worker = the photo's `check_s` summed over its checked rows, a
mean over the photos: the estimate of ONE worker that confirms the candidates one after the other, no parallelism (a FullScan's stage 3 is
its scan; an output without `check_s` gives nan). total = stage 1 + stage 2 search + stage 3 (a missing stage counts 0); total 1 worker uses
the 1-worker stage 3. The map build is not in them (stage 2 is the search with the map built).

Output (OUT_DIR): long.tsv (one line per table line, every number; `ran` / `needed` = the photos the entry ran of those its sample needs / needs, `NEEDS`) and table.md (one long table a stage 3 label, one line per table line that
has data, in table-file order; for a table file with a `parts` column, then one ablation table a stage 3 label; then a time table).
A deploy table (found rate + seconds a photo, one line a table line) follows, also written as table_deploy.tex (booktabs; registry TEX_LAYOUTS).
The renderers are the registry LAYOUTS ('long', 'ablation', 'deploy').

Usage (a compute node; never the login node):  python -m ExpAndVisualization.core.screening <table.tsv> <out dir>
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from locascope.cli.metrics.LocalizationAccuracy import NCC_FOUND

from ExpAndVisualization.core.paths import CHECKLISTS, REALTEST_LISTS
from ExpAndVisualization.core.slides.homographies import CHECKLIST_TOL_PX, answer_rows, confirmed_rows, stage3_entries

MASTER: Path = REALTEST_LISTS / 'screen_v1.tsv'                                    # 1819 photos: slide, index, class, n_arms_found, group, draw
RUN_LIST: Path = REALTEST_LISTS / 'screen_v1_run.tsv'                                # what a screening run reads: hard + the three easy draws
DEFAULT_S1: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-'
CACHE_ORDER: Tuple[str, ...] = ('ExpRealTest', 'RealTest')                   # the caches searched for a line, in preference order
FULL_CACHES: Tuple[str, ...] = ('RealTest',)                                 # the caches that ran every photo (what a `full` line needs)
DEFAULT_SAMPLE: str = 'screen'
FOUND_NCC: float = NCC_FOUND
KS: Tuple[int, ...] = (1, 10, 30, 100)
PARTS: Tuple[str, ...] = ('R', 'P', 'V')                                     # the components a row can have (the `parts` column)
DRAWS: Tuple[str, ...] = ('1', '2', '3')                                     # the three easy draws of the master list
Z95: float = 1.959964
GROUPS: Tuple[str, ...] = ('hard', 'easy')                                  # the groups of the master list, in the order a report names them

Key = Tuple[str, int]                                                        # (slide, photo index)


@dataclass(frozen=True)
class Line:
    """One line of the table file: where it goes (row, col, stage3 label) and the cache entries it reads."""
    row: str
    col: str
    stage3: str
    s2: str
    s3: str
    cache: str                                 # the cache read: the pinned one, else the first of CACHE_ORDER that holds the entry
    s1: str
    parts: str                                 # the row's components, comma separated from PARTS ('' = none)
    sample: str                                # the counting strategy, a key of SAMPLES: the line's column, else DEFAULT_SAMPLE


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


def group_counts(master: pd.DataFrame) -> Dict[str, int]:
    """The photos of each group of the master list (`GROUPS`)."""
    return {g: int((master['group'] == g).sum()) for g in GROUPS}


def master_counts() -> Dict[str, int]:
    return group_counts(pd.read_csv(MASTER, sep='\t'))      # the ONE source of 531 / 1288


def population() -> Population:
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


def holds(job: str, s1: str, s2: str, s3: str) -> bool:
    """Whether the cache of `job` has a stage 2 entry starting `s2` with a stage 3 entry starting `s3` under it."""
    entries: Dict[str, List[Tuple[str, Path]]] = entry_names(job, s1)
    name: str
    for name in entries:
        if name.startswith(s2) and any(next(stage3.glob(f'answer_{s3}*.csv'), None) is not None for _, stage3 in entries[name]):
            return True
    return False


def find_cache(pinned: str, s1: str, s2: str, s3: str, sample: str, what: str) -> str:
    """The cache a line reads, the one place that decides: `pinned` if given (no search), else the first of CACHE_ORDER that holds the entry.
    A `full` line only takes a cache that ran every photo (FULL_CACHES); none found stops with the message."""
    if pinned:
        if pinned not in CACHE_ORDER:
            raise SystemExit(f'{what}: cache {pinned!r} is not in {CACHE_ORDER}')
        if sample == 'full' and pinned not in FULL_CACHES:
            raise SystemExit(f'{what}: sample full needs a cache that ran every photo {FULL_CACHES}, not {pinned!r}')
        return pinned
    order: List[str] = [c for c in CACHE_ORDER if sample != 'full' or c in FULL_CACHES]
    job: str
    for job in order:
        if holds(job, s1, s2, s3):
            return job
    raise SystemExit(f'{what}: no cache of {order} holds stage 2 {s2!r} with stage 3 {s3!r}'
                     + (f' (sample full needs a cache that ran every photo: {FULL_CACHES})' if sample == 'full' else ''))


def read_lines(path: Path) -> List[Line]:
    t: pd.DataFrame = pd.read_csv(path, sep='\t', dtype=str).fillna('')
    need: List[str] = ['row', 'col', 'stage3', 's2', 's3']
    miss: List[str] = [c for c in need if c not in t.columns]
    if miss:
        raise SystemExit(f'{path}: the columns {miss} are missing (need {need}; optional cache, s1, parts, sample)')
    lines: List[Line] = []
    r: pd.Series
    for _, r in t.iterrows():
        sample: str = str(r.get('sample', '')) or DEFAULT_SAMPLE
        if sample not in SAMPLES:
            raise SystemExit(f'{path}: sample {sample!r} is not in {sorted(SAMPLES)}')
        s1: str = str(r.get('s1', '')) or DEFAULT_S1
        cache: str = find_cache(str(r.get('cache', '')), s1, str(r['s2']), str(r['s3']), sample, f'{path}: line {r["row"]!r} | {r["col"]!r}')
        lines.append(Line(str(r['row']), str(r['col']), str(r['stage3']), str(r['s2']), str(r['s3']), cache, s1, str(r.get('parts', '')), sample))
    row_parts: Dict[str, str] = {}
    line: Line
    for line in lines:
        unknown: List[str] = [p for p in line.parts.split(',') if p and p not in PARTS]
        if unknown:
            raise SystemExit(f'{path}: row {line.row!r}: parts {unknown} are not in {PARTS}')
        if row_parts.setdefault(line.row, line.parts) != line.parts:
            raise SystemExit(f'{path}: row {line.row!r} gives different parts on its lines ({row_parts[line.row]!r} and {line.parts!r})')
    return lines


FOUND_RULE: str = 'ncc'                   # the found rule of every Ki67 count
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


ENTRIES: Dict[Tuple[str, str], Dict[str, List[Tuple[str, Path]]]] = {}


def entry_names(job: str, s1: str) -> Dict[str, List[Tuple[str, Path]]]:
    """stage 2 entry name -> [(slide, its stage3 dir)] of the cache of `job` with the stage 1 starting `s1` (read once a (job, s1))."""
    if (job, s1) not in ENTRIES:
        out: Dict[str, List[Tuple[str, Path]]] = {}
        for addr, stage3 in stage3_entries(job, s1 + '*', '*'):
            lv: Dict[str, str] = dict(addr.levels)
            out.setdefault(lv['stage2'], []).append((lv['slide'], stage3))
        ENTRIES[(job, s1)] = out
    return ENTRIES[(job, s1)]


def one(prefix: str, names: List[str], what: str) -> str:
    """The one name starting with `prefix`; stops with the matches when there is not exactly one."""
    hit: List[str] = [n for n in names if n.startswith(prefix)]
    if len(hit) != 1:
        raise SystemExit(f'{what} prefix {prefix!r} matches {len(hit)} entries: {hit[:8]}')
    return hit[0]


def found_of(dirs: List[Tuple[str, Path]], s3_prefix: str, rule: str = FOUND_RULE) -> Found:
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
    """`full`: every photo run: rate(1819) and the rate over all photos counted (the interval is the point: no sampling)."""
    ok: Callable[[Key], bool] = (lambda key: key in f.rank) if k is None else (lambda key: f.rank.get(key, np.inf) <= k)
    in_master: int = sum(ok(key) for key in pop.group)
    every: int = sum(ok(key) for key in pop.every)
    r: float = in_master / (pop.n_hard + pop.n_easy)
    hard: int = sum(ok(key) for key, g in pop.group.items() if g[0] == 'hard')
    hard_lo: float
    hard_hi: float
    hard_lo, hard_hi = wilson(hard, pop.n_hard)
    r_all: float = every / len(pop.every)
    return {'rate1819': r, 'lo95': r, 'hi95': r, 'rate_all': r_all, 'rate_all_low': r_all, 'lo_all_low': r_all, 'hi_all_low': r_all, 'rate_all_kind': 'counted',
            'hard': hard, 'hard_rate': hard / pop.n_hard, 'hard_lo': hard_lo, 'hard_hi': hard_hi, 'others_found': every - in_master,
            **{f'easy_miss_d{d}': float('nan') for d in DRAWS}}                  # no draws: every easy photo was run


SAMPLES: Dict[str, Callable[[Found, Population, Optional[int]], Dict[str, Any]]] = {'screen': screen_rates, 'full': full_rates}

#: the photos a sample needs its entry to have run (a registry, the twin of SAMPLES): screen = the screening list (729), full = every photo (2009)
NEEDS: Dict[str, Callable[[Population], Set[Key]]] = {'screen': lambda pop: pop.listed, 'full': lambda pop: pop.every}
if set(NEEDS) != set(SAMPLES):
    raise ValueError(f'screening: NEEDS {sorted(NEEDS)} and SAMPLES {sorted(SAMPLES)} name different samples')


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
    head: float = (0.0 if np.isnan(t1_mean) else t1_mean) + (0.0 if np.isnan(t2_med) else t2_med)   # stages 1 + 2 (a missing one counts 0)
    return {'t_stage1_s': t1_mean, 't_stage2_search_s': t2_med, 't_map_build_s': mean(builds), 't_stage3_s': t3_mean,
            't_stage3_serial_s': t3_serial_mean, 't_total_s': head + t3_mean, 't_total_serial_s': head + t3_serial_mean,
            'windows_checked': mean(n3), 'timed_photos': len(t3)}


def pct(v: float) -> str:
    """A fraction as a percent with one decimal (the one number format of every layout)."""
    return f'{100 * v:.1f}'


def long_lines(long: pd.DataFrame, pop: Population) -> List[str]:
    """The markdown lines (header, separator, one line a row of `long`, in its order) of one stage 3 label's long table."""
    head: List[str] = ['特徵', '搜尋', f'找到率({pop.n_hard + pop.n_easy}) [95%]', f'找到率({len(pop.every)})', f'hard /{pop.n_hard}',
                       'easy 漏找 (三組)'] + [f'R@{k}' for k in KS]
    md: List[str] = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    r: pd.Series
    for _, r in long.iterrows():
        miss: List[float] = [float(r[f'easy_miss_d{d}']) for d in DRAWS]
        cells: List[str] = [str(r['row']), str(r['col']), f"{pct(r['rate1819'])} [{pct(r['lo95'])}, {pct(r['hi95'])}]",
                            '—' if pd.isna(r['rate_all']) else pct(r['rate_all']), str(int(r['hard'])),
                            '—' if any(np.isnan(miss)) else ' / '.join(pct(v) for v in miss)] + [pct(r[f'R@{k}']) for k in KS]
        md.append('| ' + ' | '.join(cells) + ' |')
    return md


ABLATION_METRICS: Tuple[Tuple[str, str], ...] = (('找到率', 'rate1819'),) + tuple((f'R@{k}', f'R@{k}') for k in KS)   # (header, long.tsv column)


def ablation_lines(long: pd.DataFrame, pop: Population) -> List[str]:
    """The markdown lines of one stage 3 label's ablation table: a line a row (in the order of `long`), a check / cross a part of PARTS
    (a dash for a row with none: an FM), then per col (in the order of `long`) the found rate and R@K; the best of each metric column is
    bold with a star (every tie)."""
    rows: List[str] = list(dict.fromkeys(long['row']))
    cols: List[str] = list(dict.fromkeys(long['col']))
    cell: Dict[Tuple[str, str], pd.Series] = {(str(r['row']), str(r['col'])): r for _, r in long.iterrows()}
    head: List[str] = ['特徵'] + list(PARTS) + [f'{c} {name}' for c in cols for name, _ in ABLATION_METRICS]
    best: Dict[Tuple[str, str], float] = {}
    c: str
    key: str
    for c in cols:
        for _, key in ABLATION_METRICS:
            seen: List[float] = [round(100 * float(cell[(r, c)][key]), 1) for r in rows if (r, c) in cell]
            best[(c, key)] = max(seen) if seen else float('nan')
    md: List[str] = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    row: str
    for row in rows:
        raw: Any = long[long['row'] == row]['parts'].iloc[0]
        parts: List[str] = [] if pd.isna(raw) else str(raw).split(',')
        cells: List[str] = [row] + [('—' if not parts else '✓' if p in parts else '✗') for p in PARTS]
        for c in cols:
            for _, key in ABLATION_METRICS:
                if (row, c) not in cell:
                    cells.append('—')
                    continue
                v: float = round(100 * float(cell[(row, c)][key]), 1)
                cells.append(f'**{v:.1f}** ★' if v == best[(c, key)] else f'{v:.1f}')
        md.append('| ' + ' | '.join(cells) + ' |')
    return md


def deploy_cells(long: pd.DataFrame, pop: Population) -> Tuple[List[str], List[List[str]]]:
    """The deploy table as cells (the one source of its markdown and LaTeX): the header and a row of cells a line of `long`, in its order.
    Seconds a photo: with 1 GPU + 12 CPU (the stages' own wall time) and with one worker (stage 3's checks one after the other)."""
    head: List[str] = ['Method', 'Stage 3', f'Found ({pop.n_hard + pop.n_easy}) [95% CI]', 'R@1', 's/photo (1 GPU + 12 CPU)', 's/photo (1 worker)',
                       'Map build s/slide']
    rows: List[List[str]] = []
    r: pd.Series
    for _, r in long.iterrows():
        rows.append([str(r['col']), str(r['stage3']), f"{pct(r['rate1819'])} [{pct(r['lo95'])}, {pct(r['hi95'])}]", pct(r['R@1']),
                     f"{r['t_total_s']:.2f}", f"{r['t_total_serial_s']:.2f}", f"{r['t_map_build_s']:.2f}"])
    return head, rows


def deploy_lines(long: pd.DataFrame, pop: Population) -> List[str]:
    """The markdown lines of the deploy table: a line a table line, in the table file's order."""
    head: List[str]
    rows: List[List[str]]
    head, rows = deploy_cells(long, pop)
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(cells) + ' |' for cells in rows]


TEX_ESCAPES: Dict[str, str] = {'\\': r'\textbackslash{}', '_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#'}


def tex_escape(text: str) -> str:
    """`text` with the LaTeX special characters of table cells escaped."""
    return ''.join(TEX_ESCAPES.get(ch, ch) for ch in text)


def deploy_tex(long: pd.DataFrame, pop: Population) -> str:
    """The deploy table as a booktabs tabular (the same cells as the markdown): two text columns, then the numbers right aligned."""
    head: List[str]
    rows: List[List[str]]
    head, rows = deploy_cells(long, pop)
    body: List[str] = [' & '.join(tex_escape(c) for c in cells) + r' \\' for cells in rows]
    return '\n'.join([r'\begin{tabular}{llrrrrr}', r'\toprule', ' & '.join(tex_escape(c) for c in head) + r' \\', r'\midrule'] + body
                     + [r'\bottomrule', r'\end{tabular}']) + '\n'


#: the tables the report also writes as LaTeX (`table_<layout>.tex` in OUT_DIR): layout -> renderer of the whole `long`
TEX_LAYOUTS: Dict[str, Callable[[pd.DataFrame, Population], str]] = {'deploy': deploy_tex}

LAYOUTS: Dict[str, Callable[[pd.DataFrame, Population], List[str]]] = {'long': long_lines, 'ablation': ablation_lines, 'deploy': deploy_lines}


def line_found(line: Line) -> Tuple[str, Found]:
    """The stage 2 entry name of one table line and what its stage 3 entry found (stops where the line has no stage 3 entry)."""
    entries: Dict[str, List[Tuple[str, Path]]] = entry_names(line.cache, line.s1)
    s2: str = one(line.s2, sorted(entries), f'stage 2 ({line.cache})')
    f: Found = found_of(entries[s2], line.s3)
    if f.slides == 0:
        raise SystemExit(f'{line}: no stage 3 entry starting with {line.s3!r} under {s2}')
    return s2, f


def hard_keys(pop: Population) -> List[Key]:
    """The master list's hard photos, sorted: the 531 every screening line runs."""
    return sorted(key for key, g in pop.group.items() if g[0] == 'hard')


def line_numbers(line: Line, pop: Population) -> Dict[str, object]:
    """Every number of one table line, as long.tsv holds it."""
    s2: str
    f: Found
    s2, f = line_found(line)
    sample: str = line.sample
    rates: Dict[str, float] = SAMPLES[sample](f, pop, None)
    r_at: Dict[str, float] = {}
    k: int
    for k in KS:
        rk: Dict[str, float] = SAMPLES[sample](f, pop, k)
        r_at.update({f'R@{k}': rk['rate1819'], f'R@{k}_lo95': rk['lo95'], f'R@{k}_hi95': rk['hi95'], f'hard_R@{k}': rk['hard_rate'],
                     f'R@{k}_all_low': rk['rate_all_low']})
    ran: int
    needed: int
    ran, needed = coverage(f, pop, sample)
    return {'row': line.row, 'col': line.col, 'stage3': line.stage3, 'parts': line.parts, 'cache': line.cache, 'sample': sample,
            **rates, **r_at,
            **time_of(f, s2, pop.listed), 'slides': f.slides, 'ran': ran, 'needed': needed, 'stage2_entry': s2, 'stage3_entry': f.stage3_name}


def screen_report(table: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    pop: Population = population()
    rows: List[Dict[str, object]] = []
    line: Line
    for line in read_lines(table):
        print(f'{line.row} | {line.col} | {line.stage3}: cache {line.cache}, sample {line.sample}', flush=True)
        numbers: Dict[str, object] = line_numbers(line, pop)
        if numbers['ran'] < numbers['needed']:
            print(f'COVERAGE {line.row} | {line.col}: ran {numbers["ran"]} of the {numbers["needed"]} photos sample {line.sample} needs', flush=True)
        rows.append(numbers)
    long: pd.DataFrame = pd.DataFrame(rows)
    long.to_csv(out / 'long.tsv', sep='\t', index=False, float_format='%.4f')
    long = pd.read_csv(out / 'long.tsv', sep='\t')        # table.md renders the stored numbers: table.md and long.tsv never differ
    md: List[str] = [f'# {table.stem}', '',
                     f'Found = stage 3 NCC >= {FOUND_NCC}; all numbers in %. **找到率({pop.n_hard + pop.n_easy})**: every method on the same photos '
                     f'(region class in / edge); a screening line (sample screen) estimates it (hard {pop.n_hard} counted + easy {pop.n_easy} from '
                     f'{pop.listed_easy} listed; the [95 %] interval is that sampling), a full line (sample full) counts it. '
                     f'**找到率({len(pop.every)})**: every photo, full lines only. **hard**: hard photos found. **easy 漏找**: easy photos not found / '
                     f'photos, in easy draw 1 / 2 / 3 (screening lines only). **R@K**: found with the answer\'s stage 2 rank <= K. Training-seed '
                     'noise (not in the intervals): about +-2.5 photos.', '']
    s3l: str
    for s3l in dict.fromkeys(long['stage3']):
        md += [f'## stage 3: {s3l}', ''] + LAYOUTS['long'](long[long['stage3'] == s3l], pop) + ['']
    if 'parts' in pd.read_csv(table, sep='\t', nrows=0).columns:
        for s3l in dict.fromkeys(long['stage3']):
            md += [f'## ablation, stage 3: {s3l}', ''] + LAYOUTS['ablation'](long[long['stage3'] == s3l], pop) + ['']
    md += ['## deploy: found rate and seconds a photo', ''] + LAYOUTS['deploy'](long, pop) + ['']
    layout: str
    for layout in TEX_LAYOUTS:
        (out / f'table_{layout}.tex').write_text(TEX_LAYOUTS[layout](long, pop))
    r: pd.Series
    md += ['## time a photo (cache `t_s`, the screening-list photos)', '',
           'stage 2 search: the median a photo, the map built (a slide\'s first photo also builds the map: that excess over the median is the '
           'map build, once a slide). stage 3: the photo\'s whole stage 3 wall time (the cache repeats it on every checked window\'s row: '
           'read once a photo). stage 3 1 worker: the photo\'s `check_s` summed (the checks one after the other, no parallelism; a FullScan\'s '
           'stage 3 is its scan). total = stage 1 + stage 2 search + stage 3 (a missing stage counts 0).', '',
           '| row | col | stage 3 | stage 1 s | stage 2 search s | map build s / slide | stage 3 s | stage 3 1 worker s | total s | '
           'total 1 worker s | windows checked | photos timed |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    md += [f"| {r['row']} | {r['col']} | {r['stage3']} | {r['t_stage1_s']:.2f} | {r['t_stage2_search_s']:.2f} | {r['t_map_build_s']:.1f} | "
           f"{r['t_stage3_s']:.2f} | {r['t_stage3_serial_s']:.2f} | {r['t_total_s']:.2f} | {r['t_total_serial_s']:.2f} | "
           f"{r['windows_checked']:.1f} | {int(r['timed_photos'])} |" for _, r in long.iterrows()]
    (out / 'table.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)
    return 0


def main() -> int:
    return screen_report(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == '__main__':
    sys.exit(main())
