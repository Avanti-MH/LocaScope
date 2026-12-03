"""B_intervention -- with the pool target P first, does the direction of contrastive search training reverse? B2: at the SAME place, the whole pipeline on simulated photos it never saw and on the real photo (tables, `report`); B1: the card's arms_by_source and gain_by_domain (`card`).

The photos are the queries of the evaluation set `fov` (a photo with an H and a scan that covers it whole) that are on the screening list. The real photo's result is
not run here: it is read from the screening cache `ExpRealTest` (the same stage 1, the same arms, the same list; the stage-1 route only, a real photo has no oracle).
The simulated photos (`sim-<k>` / `sim-only-<factor>`: the scan warped onto the photo's pixel grid, through a simulator the pipeline never trained on) of one slide
are ONE photo set (`photos.tsv` under `core/paths.INPUTS`, not the report folder: shot, domain, slide, photo index, seed, simulator identity): one `run_slide_stages` call a (slide, arm) takes all its shots, so the
stage-2 map of the slide is built once, and its entries are one cache entry a (slide, arm). Each shot goes through the whole pipeline (stage 1, 2, 3) exactly as
`cli/bench/bench_locascope.py` runs its synthetic FoVs: same arguments, same `run_slide_stages`, the shot carries a `Truth`. Only where the shots come from differs:
there is no `FovSupply` here, so the cache address is a `plan / draw / render` of this file's own (`render=` names the simulators, `draw=` the slide's shots) and
the entries written are the pipeline's own three kinds, `stage1`, `stage2`, `stage3` (stage 3 with an `answer` table, as `locate_photo` writes it, so "found" is
the RealTest's: the answer's NCC >= 0.6). The report joins the cache rows (keyed by shot) to `photos.tsv` to split them back into domains.

    python -m ExpAndVisualization.domaingap_analysis.B_intervention photos [--domains sim-ad-chroma4,sim-only-blur,sim-only-colour]
        writes photos.tsv under `core/paths.INPUTS` / B_intervention (an input of the runs, not in the report folder; once, before the runs)
    python -m ExpAndVisualization.domaingap_analysis.B_intervention run --slide-index 3 \\
        --stage1 ... --stage2 ... --stage3 ... [--limit 4] [--save-photos]        one slide, one arm, all its simulated shots (`run.sh` queues them)
    python -m ExpAndVisualization.domaingap_analysis.B_intervention report [--cache-job ExpGapDemo]
        the found / R@K table of the arms of `tables/B_intervention.tsv` and the paired tables (simulation - photo; WinViT - slidewin of each feature), read from the cache
        and ExpRealTest (no model); and the screening-list table of each arm on the real photos, compared on the hard photos (screening.py's counts, report only), plus the
        paired hard table (winvit_xP2 against every arm; WinViT - slidewin of each feature); tables only, no figure
    python -m ExpAndVisualization.domaingap_analysis.B_intervention card <score|report> [resume|fresh]
        B1: the card's R@100 grid of every feature of `coae_factors.FEATURES` under slidewin and WinViT vit1024 on each query domain, and A_phenomenon's `gain_by_domain`
        (WinViT - slidewin of the same feature, paired per query), a row of panels a feature, a panel a stratum (its folder in common/layout.py). This figure form was chosen on
        2026-12-03, after B2's numbers had been seen; it is descriptive.

The selection bias to state with the numbers: only photos with an H can be simulated, so the hard photos no method ever found are not in this comparison.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pandas as pd

from locascope import paths as _paths                                                       # noqa: F401
from locascope.cli.bench.BenchCommon import (ORACLE, RunClock, Shot, Stage, Truth, add_run_args, fmt_time,   # noqa: E402
                                             parse_run_args, require_gpu_if_allocated, roles_of, run_from_args, run_slide_stages)
from locascope.cli.locate_photo import answer_row                                           # noqa: E402
from locascope.core.cache import Cache                                                      # noqa: E402
from locascope.core.config.ConfigIdentity import short_id                                   # noqa: E402
from locascope.core.slides.AccessDatasets import list_names, locate                         # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import CandidateSet                     # noqa: E402
from locascope.core.stage3_localization.StageInterface import LocalizationResultSet         # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MaskMaker                                 # noqa: E402
from locascope.host.cpu import CpuBudget                                                    # noqa: E402

from ExpAndVisualization.core import screening                                                          # noqa: E402
from ExpAndVisualization.core.availability import PARTIAL_RC                                          # noqa: E402
from ExpAndVisualization.core.card.boot import Boot, mcnemar, wmean                                   # noqa: E402
from ExpAndVisualization.core.card.negatives import KS                                                   # noqa: E402
from ExpAndVisualization.core.card.tables import TABLE_NOTES, TableSpec, aligned, strata, write_tables    # noqa: E402
from ExpAndVisualization.core.evalsets.context import DATASET, SEED, QueryContext, load_geometry          # noqa: E402
from ExpAndVisualization.core.evalsets.domains import domain_image, make_domain                          # noqa: E402
from ExpAndVisualization.core.evalsets.sets import EVALSETS, EvalSet                                     # noqa: E402
from ExpAndVisualization.core.experiment import Experiment, group_weights                             # noqa: E402
from ExpAndVisualization.core.figures import FigureSpec                                                  # noqa: E402
from ExpAndVisualization.core.paths import EVALSET_ROOT, INPUTS                                           # noqa: E402
from ExpAndVisualization.core.registry import register                                                      # noqa: E402
from ExpAndVisualization.core.screening import DEFAULT_S1, FOUND_NCC, RUN_LIST, entry_names, one          # noqa: E402
from ExpAndVisualization.core.slides.homographies import answer_rows                                      # noqa: E402
from ExpAndVisualization.core.slides.reading import open_slide                                            # noqa: E402
from ExpAndVisualization.domaingap_analysis.common import coae_factors                                    # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.arms import run as run_experiment                      # noqa: E402  (`run` here is this file's own command)
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir                               # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import GAIN_YLIM, gain_tables                  # noqa: E402

NAME: str = 'B_intervention'
OWN: str = 'ExpGapDemo'                                # the cache job of the runs (a smoke run is -J SmokeGapDemo: its own tree)
EVALSET: str = 'fov'
REAL_JOB: str = 'ExpRealTest'                          # where the real photo's result is read from (not run here)
SIM_DOMAINS: Tuple[str, ...] = ('sim-ad-chroma4', 'sim-only-blur', 'sim-only-colour')    # the minimal version: three simulators no arm trained on
ARMS_TABLE: Path = Path(__file__).parent / 'tables' / 'B_intervention.tsv'
PHOTOS_TSV: Path = INPUTS / NAME / 'photos.tsv'       # the photo set, an input of the runs (not in the report folder): one row a shot (shot, domain, slide, index, qid, seed, identity)
PHOTOS: Path = report_dir(NAME) / 'photos'            # the optional png dumps: an output
NEAR_PX: float = 256.0                                 # "found and the answer is within this many level px of the ground truth"
TRUTH_RANK: str = 'truth_rank_main_in_all'             # stage 2's truth table: the rank of the answer window among every window the first phase scored
SEARCHES: Tuple[str, ...] = ('slidewin', 'winvit')     # the search heads of an arm (`Arm.search`)
REAL_LIST: str = 'found on the screening list [real photos]'
REAL_LIST_NOTE: str = ('Report only. The arms are compared on the hard photos of the screening list: hard = found of the 531 (counted: every line runs them all), '
                       'hard_rate with its 95 % Wilson interval [hard_lo, hard_hi], hard_R@K = found with the answer\'s stage 2 rank <= K, of 531. '
                       'rate1819 is kept for reference only: its easy part is estimated from 198 listed easy photos and almost every arm misses none of them, '
                       'so it is (hard + 1288)/1819 and crowds near 1. rate2009 only on a full line (a RealTest entry that ran every photo: counted, no interval). '
                       'The training seed is not in the interval (WinViT xP2 retrained three times: an sd of about 2.5 hard photos, core/screening.py\'s docstring). '
                       'ran / needed = photos the entry ran / the photos its sample needs; a line that ran fewer has no rates (a photo not run would count as not found).')
register(TABLE_NOTES, REAL_LIST.partition(' [')[0])(REAL_LIST_NOTE)
HARD_PAIRED: str = 'paired on the hard photos [real photos]'
HARD_PAIRED_NOTE: str = ('Report only. Paired per photo on the 531 hard photos (every screening line runs them all); d = the difference of the found shares (A - B) with its 95 % '
                         'interval over slides; p = exact McNemar; the training-seed sd (about 2.5 photos) is not in it.')
register(TABLE_NOTES, HARD_PAIRED.partition(' [')[0])(HARD_PAIRED_NOTE)
HARD_REF: str = 'winvit_xP2'                           # the main arm: the first pairs of HARD_PAIRED are it against every other arm
HARD_PAIRED_COLUMNS: Tuple[str, ...] = ('row', 'col', 'n', 'slides', 'both', 'only_A', 'only_B', 'neither', 'p', 'd', 'd_lo', 'd_hi')
RATE_COLUMNS: Tuple[str, ...] = ('hard', 'hard_rate', 'hard_lo', 'hard_hi', 'hard_R@1', 'hard_R@30', 'hard_R@100', 'rate2009', 'rate1819', 'lo95', 'hi95',
                                 'easy_miss_d1', 'easy_miss_d2', 'easy_miss_d3')
REAL_COLUMNS: Tuple[str, ...] = ('row', 'col', 'feature', 'search', 'cache', 'sample', 'ran', 'needed') + RATE_COLUMNS


# ----------------------------------------------------------------------------------------------------------------------------------
# the cache address: where this file's entries live (a plan / draw / render of its own; the entries are the pipeline's)
# ----------------------------------------------------------------------------------------------------------------------------------

def render_id(photos: pd.DataFrame) -> str:
    """The `render=` level: the simulators of the photo set, each by its name and identity (the same simulators, the same level)."""
    return 'sims-' + short_id(sorted(f'{d}|{i}' for d, i in set(zip(photos['domain'], photos['identity']))))


def plan_id(set_id: str) -> str:
    """The `plan=` level: the evaluation set the twins were taken from."""
    return 'twins-' + set_id[:8]


def draw_id(slide_photos: pd.DataFrame) -> str:
    """The `draw=` level: the shots of the slide (shot number, domain, photo), in shot order."""
    return short_id([f"{s}|{d}|{q}" for s, d, q in zip(slide_photos['shot'], slide_photos['domain'], slide_photos['qid'])])


# ----------------------------------------------------------------------------------------------------------------------------------
# the photo set: which photos, in which domains (`photos.tsv`, one row a shot)
# ----------------------------------------------------------------------------------------------------------------------------------

def listed_queries(es: EvalSet) -> pd.DataFrame:
    """The queries of the set that are on the screening list (the photos `ExpRealTest` ran), indexed by qid."""
    run: pd.DataFrame = pd.read_csv(RUN_LIST, sep='\t')
    keys: List[str] = [f'{r.slide}|{int(r.index)}' for r in run.itertuples()]
    return es.queries[es.queries['qid'].isin(keys)].set_index('qid', drop=False)


def parse_domains(text: str) -> Tuple[str, ...]:
    """The simulated domains of a comma list, sorted (the order of the shots); `photo` is not one of them: it is read from `ExpRealTest`."""
    domains: Tuple[str, ...] = tuple(sorted(d for d in text.split(',') if d))
    if not domains or 'photo' in domains:
        raise SystemExit(f'--domains {text!r}: need simulated domains, and not photo (its result is read from {REAL_JOB})')
    return domains


def make_photos(qs: pd.DataFrame, domains: Tuple[str, ...]) -> pd.DataFrame:
    """One row a shot: slides in name order, photos in index order, domains in name order; `shot` counts them 0..N-1."""
    rows: List[Dict[str, Any]] = []
    identity: Dict[str, str] = {d: make_domain(d).identity() for d in domains}
    name: str
    for name in sorted(set(qs['slide'])):
        q: pd.Series
        for _, q in qs[qs['slide'] == name].sort_values('index').iterrows():
            d: str
            for d in domains:
                rows.append({'shot': len(rows), 'domain': d, 'slide': name, 'index': int(q['index']), 'qid': str(q['qid']), 'seed': SEED, 'identity': identity[d]})
    return pd.DataFrame(rows)


def read_photos() -> pd.DataFrame:
    """`photos.tsv` as `photos` wrote it (the one source of which shot is which photo in which domain); stops where a simulator's identity has changed since."""
    if not PHOTOS_TSV.is_file():
        raise SystemExit(f'{PHOTOS_TSV} is missing: run `photos` first')
    t: pd.DataFrame = pd.read_csv(PHOTOS_TSV, sep='\t', dtype=str).fillna('')
    t['shot'] = t['shot'].astype(int)
    t['index'] = t['index'].astype(int)
    d: str
    for d in sorted(set(t['domain'])):
        if make_domain(d).identity() != str(t[t['domain'] == d]['identity'].iloc[0]):
            raise SystemExit(f'{PHOTOS_TSV}: the simulator {d} has changed since the table was written: run `photos` again')
    return t


def photos_command(argv: List[str]) -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--domains', default=','.join(SIM_DOMAINS))
    ap.add_argument('--evalset', default=EVALSET)
    args: argparse.Namespace = ap.parse_args(argv)
    t: pd.DataFrame = make_photos(listed_queries(EvalSet.load(EVALSET_ROOT / args.evalset)), parse_domains(args.domains))
    PHOTOS_TSV.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(PHOTOS_TSV, sep='\t', index=False)
    print(f'{PHOTOS_TSV}: {len(t)} shots = {t["qid"].nunique()} photos x {t["domain"].nunique()} domains, {t["slide"].nunique()} slides', flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------------------------
# run: one slide, one arm, all the slide's simulated shots in one call
# ----------------------------------------------------------------------------------------------------------------------------------

def slide_shots(name: str, slide_photos: pd.DataFrame, qs: pd.DataFrame, save: bool) -> Iterator[Shot]:
    """The shots of a slide: the rows of `photos.tsv` of the slide in shot order, `Shot.index` = the row's `shot`. A photo whose scan does not cover it whole, or whose
    domain has no image, has no shot. The shot carries its `Truth` (the level and ds of the photo's place, the quarter turn that sets it upright, the level-0 centre
    of the photo's tile grid): the real photo has it too, so real and simulated runs both write stage 2's truth table."""
    reader: Any = open_slide(name, DATASET)
    skipped: List[str] = []
    ctx: Optional[QueryContext] = None
    ctx_qid: str = ''
    p: pd.Series
    for _, p in slide_photos.sort_values('shot').iterrows():
        if str(p['qid']) != ctx_qid:                   # the rows of one photo are next to each other: its context is made once
            row: pd.Series = qs.loc[str(p['qid'])]
            ctx = QueryContext(row, reader, load_geometry(row, reader))
            ctx_qid = str(p['qid'])
        assert ctx is not None
        img: Optional[np.ndarray] = domain_image(ctx, str(p['domain'])) if ctx.wsi_image() is not None else None
        if img is None:
            skipped.append(f"{p['domain']}|{p['qid']}")
            continue
        if save:
            out: Path = PHOTOS / str(p['domain']) / name
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{int(p['index'])}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        centre: Tuple[float, float] = (float(ctx.q['x0']), float(ctx.q['y0']))
        yield Shot(index=int(p['shot']), img=np.ascontiguousarray(img), label=f"{p['domain']}|{p['qid']}",
                   truth=Truth(level=int(ctx.q['level']), ds=float(ctx.q['ds']), rot=90 * int(ctx.q['k_raw']), centre=lambda t, c=centre: c))
    if skipped:
        print(f'  {name}: {len(skipped)} shots have no image (the scan does not cover the photo whole): {skipped}', flush=True)


def add_answer(shot: Shot, route: str, cs: Optional[CandidateSet], rs: Optional[LocalizationResultSet], tables: Any) -> None:
    """The photo's `answer` row beside stage 3's tables: `locate_photo`'s three cases."""
    if cs is None or not len(cs):
        tables.add('answer', shot.index, [dict(error='no candidates')])
    else:
        tables.add('answer', shot.index, [answer_row(rs)] if rs is not None else [dict(error='stage 3 failed')])


def run_slide(name: str, args: argparse.Namespace, es: EvalSet, qs: pd.DataFrame, photos: pd.DataFrame, stages: Tuple[Stage, Stage, Stage], routes: List[str],
              masks: MaskMaker, mask_cfg: Any, own: str, run_clock: RunClock) -> None:
    slide_photos: pd.DataFrame = photos[photos['slide'] == name]
    if not len(slide_photos):
        print(f'== {name}: no shot in {PHOTOS_TSV.name} -- skipped', flush=True)
        return
    path: str = str(locate(name, dataset=DATASET).path)
    base: Cache.Address = Cache.Address(own, slide=Cache.wsi_stem_of(path), seg=mask_cfg.seg_id(), region=mask_cfg.region_id(), plan=plan_id(es.set_id),
                                        draw=draw_id(slide_photos), render=render_id(photos))
    roles: Dict[int, Tuple[str, ...]] = roles_of(stages)
    roles = {**roles, 3: roles[3] + ('answer',)}
    print(f'== {name}   {len(slide_photos)} shots = {slide_photos["qid"].nunique()} photos x {slide_photos["domain"].nunique()} domains   {base.dir}', flush=True)
    t0: float = time.time()
    run_slide_stages(path, slide_shots(name, slide_photos, qs, args.save_photos), stages, routes, masks, base, roles, own,
                     limit=args.limit, after_stage3=add_answer, run_clock=run_clock)
    print(f'timing: {NAME} run {name} {time.time() - t0:.0f} s', flush=True)


def run(argv: List[str]) -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(allow_abbrev=False)
    add_run_args(ap)                                   # bench's: --stage1/2/3, --route (default both: stage 1's level = the conclusions, oracle = the ceiling), --seg, --limit, --slide-index
    ap.add_argument('--evalset', default=EVALSET, help='a key of datasets.EVALSETS whose queries are the photos')
    ap.add_argument('--save-photos', action='store_true', help='keep every made photo as a png under photos/<domain>/<slide>/ of the report folder of B_intervention (common/layout.py)')
    ap.add_argument('--batch-size', type=int, default=None, help="stage 2 encoder's batch (not identity)")
    ap.add_argument('--multi-gpu', action='store_true')
    ap.add_argument('--device', default='auto')
    args: argparse.Namespace = parse_run_args(ap, argv)

    import torch                                                                           # noqa: PLC0415
    device: torch.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    require_gpu_if_allocated(device, args.device)
    budget: Any = CpuBudget.for_job(processes=1).apply()
    print(f'device     : {device}   {budget.line()}', flush=True)
    stages: Tuple[Stage, Stage, Stage]
    routes: List[str]
    mask_cfg: Any
    stages, routes, mask_cfg = run_from_args(args, device, batch_size=args.batch_size, multi_gpu=args.multi_gpu, read_workers=budget.workers)
    s: Stage
    for s in stages:
        print(f'stage {s.n}    : {s.id}', flush=True)
    own: str = Cache.job_name(OWN)
    masks: MaskMaker = MaskMaker(mask_cfg, args.mask_cache_job, device)
    es: EvalSet = EvalSet.load(EVALSET_ROOT / args.evalset)
    qs: pd.DataFrame = listed_queries(es)
    photos: pd.DataFrame = read_photos()
    names: List[str] = list_names(dataset=DATASET)
    if args.slide_index is not None:
        if not 0 <= args.slide_index < len(names):
            print(f'[skip] --slide-index {args.slide_index} but {len(names)} slides')
            return 0
        names = [names[args.slide_index]]
    print(f'photo set  : {len(photos)} shots   domains {" ".join(sorted(set(photos["domain"])))}   render {render_id(photos)}   set {args.evalset} {es.set_id[:8]}   '
          f'routes {" ".join(routes)}   cache job {own}', flush=True)
    t0: float = time.time()
    run_clock: RunClock = RunClock()
    name: str
    for name in names:
        run_slide(name, args, es, qs, photos, stages, routes, masks, mask_cfg, own, run_clock)
    if run_clock.slides:
        print('\n' + run_clock.report(routes), flush=True)
    print(f'\nTotal wall time: {fmt_time(time.time() - t0)}', flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------------------------
# report: the paired found / R@K tables, read from the cache (no model)
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    """A row of `tables/B_intervention.tsv`: the label, the `--stage2` / `--stage3` the run used, the starts of the cache entry names they make, and the feature and the
    search head (`SEARCHES`) the arm is."""
    label: str
    stage2: str
    stage3: str
    s2: str
    s3: str
    feature: str
    search: str


def read_arms(path: Path) -> List[Arm]:
    t: pd.DataFrame = pd.read_csv(path, sep='\t', dtype=str).fillna('')
    return [Arm(str(r['label']), str(r['stage2']), str(r['stage3']), str(r['s2']), str(r['s3']), str(r['feature']), str(r['search'])) for _, r in t.iterrows()]


def arm_labels(arms: List[Arm]) -> Dict[Tuple[str, str], str]:
    """(feature, search) -> the label of its arm. An unknown search or two arms of one (feature, search) is an error."""
    label_of: Dict[Tuple[str, str], str] = {}
    arm: Arm
    for arm in arms:
        if arm.search not in SEARCHES:
            raise ValueError(f'{ARMS_TABLE.name}: arm {arm.label} has search {arm.search!r}; the searches are {SEARCHES}')
        key: Tuple[str, str] = (arm.feature, arm.search)
        if key in label_of:
            raise ValueError(f'{ARMS_TABLE.name}: arms {label_of[key]} and {arm.label} are both {key}')
        label_of[key] = arm.label
    return label_of


def only_child(parent: Cache.Address, kind: str) -> str:
    """The one `<kind>=` directory under `parent` (this job's tree has one mask recipe)."""
    kids: List[str] = parent.children(kind)
    if len(kids) != 1:
        raise SystemExit(f'{parent.dir}: {len(kids)} {kind}= directories {kids}, expected one')
    return kids[0]


def read_stage3(stage3: Path, s3_prefix: str) -> Optional[pd.DataFrame]:
    """The `answer_<s3...>.csv` of a stage 3 entry whose name starts with `s3_prefix`; None where there is none."""
    hit: List[Path] = [p for p in stage3.glob('answer_*.csv') if p.stem[len('answer_'):].startswith(s3_prefix)]
    if not hit:
        return None
    if len(hit) > 1:
        raise SystemExit(f'stage 3 prefix {s3_prefix!r} matches {[p.name for p in hit]} in {stage3}')
    return pd.read_csv(hit[0])


def answer_frame(name: str, route: str, ans: pd.DataFrame, truth: pd.Series, who: Dict[int, Tuple[str, str]], qs: pd.DataFrame) -> pd.DataFrame:
    """The photos of one stage 3 `answer` table: per answered index (`who` maps it to its domain and qid; an index not in `who` is not of this set), found, the answer's
    stage 2 rank, the answer's distance to the ground truth, stage 2's truth rank (`truth`, by index; empty where there is none)."""
    got: pd.DataFrame = answer_rows(ans).drop_duplicates('index').set_index('index')
    rows: List[Dict[str, Any]] = []
    i: int
    for i in sorted({int(i) for i in ans['index']}):
        if i not in who:
            continue
        domain: str
        qid: str
        domain, qid = who[i]
        q: pd.Series = qs.loc[qid]
        has: bool = i in got.index
        conf: float = float(got.loc[i, 'confidence']) if has else float('nan')
        found: bool = bool(has and conf >= FOUND_NCC)
        dist: float = float(np.hypot(float(got.loc[i, 'x0']) - float(q['x0']), float(got.loc[i, 'y0']) - float(q['y0']))) if has else float('nan')
        rows.append({'route': route, 'domain': domain, 'qid': qid, 'slide': name, 'group': str(q['group']),
                     'found': float(found), 'rank': float(got.loc[i, 'rank']) if found else float('nan'),
                     'found256': float(found and dist <= NEAR_PX * float(q['ds'])),
                     'truth_rank': float(truth.loc[i]) if i in truth.index else float('nan')})
    return pd.DataFrame(rows)


def sim_rows(own: str, es: EvalSet, qs: pd.DataFrame, photos: pd.DataFrame, name: str, arm: Arm) -> List[pd.DataFrame]:
    """Per route, the simulated photos of one slide under one arm, read from the (slide, arm) cache entry and split into domains by `photos.tsv`."""
    slide_photos: pd.DataFrame = photos[photos['slide'] == name]
    path: str = str(locate(name, dataset=DATASET).path)
    root: Cache.Address = Cache.Address(own, slide=Cache.wsi_stem_of(path))
    if not len(slide_photos) or not root.dir.is_dir():
        return []
    seg: str = only_child(root, 'seg')
    region: str = only_child(root.at(seg=seg), 'region')
    base: Cache.Address = root.at(seg=seg, region=region, plan=plan_id(es.set_id), draw=draw_id(slide_photos), render=render_id(photos))
    who: Dict[int, Tuple[str, str]] = {int(s): (str(d), str(q)) for s, d, q in zip(slide_photos['shot'], slide_photos['domain'], slide_photos['qid'])}
    out: List[pd.DataFrame] = []
    s1: str
    for s1 in base.children('stage1'):
        at1: Cache.Address = base.at(stage1=s1)
        names2: List[str] = [n for n in at1.children('stage2') if n.startswith(arm.s2)]
        if not names2:
            continue
        s2: str = one(arm.s2, names2, f'stage 2 of {name}')
        ans: Optional[pd.DataFrame] = read_stage3(at1.at(stage2=s2).dir / 'stage3', arm.s3)
        if ans is None:
            continue
        truth_file: Path = at1.dir / 'stage2' / f'truth_{s2}.csv'
        truth: pd.Series = pd.Series(dtype=float)
        if truth_file.is_file():
            t: pd.DataFrame = pd.read_csv(truth_file)
            if TRUTH_RANK in t.columns:
                truth = t.drop_duplicates('index').set_index('index')[TRUTH_RANK]
        out.append(answer_frame(name, 'oracle' if s1 == ORACLE else 'stage1', ans, truth, who, qs))
    return out


def real_rows(qs: pd.DataFrame, arm: Arm) -> List[pd.DataFrame]:
    """The real photos of the set under one arm, read from `ExpRealTest` (stage 1's route only: a real photo has no oracle, and no truth table). Prints the arm if
    `ExpRealTest` lacks it, and the slides of the set it has no answer for."""
    entries: Dict[str, List[Tuple[str, Path]]] = entry_names(REAL_JOB, DEFAULT_S1)
    names2: List[str] = [n for n in entries if n.startswith(arm.s2)]
    if not names2:
        print(f'MISSING in {REAL_JOB}: arm {arm.label} (stage 2 prefix {arm.s2}): no real-photo column for it', flush=True)
        return []
    wanted: List[str] = sorted(set(qs['slide']))
    out: List[pd.DataFrame] = []
    have: List[str] = []
    slide: str
    stage3: Path
    for slide, stage3 in entries[one(arm.s2, names2, f'stage 2 of {REAL_JOB}')]:
        if slide not in wanted:
            continue
        ans: Optional[pd.DataFrame] = read_stage3(stage3, arm.s3)
        if ans is None:
            continue
        have.append(slide)
        sq: pd.DataFrame = qs[qs['slide'] == slide]
        who: Dict[int, Tuple[str, str]] = {int(i): ('photo', str(q)) for q, i in zip(sq['qid'], sq['index'])}
        out.append(answer_frame(slide, 'stage1', ans, pd.Series(dtype=float), who, qs))
    lacking: List[str] = [s for s in wanted if s not in have]
    if lacking:
        print(f'MISSING in {REAL_JOB}: arm {arm.label} has no answer for {len(lacking)} of {len(wanted)} slides of the set: {lacking}', flush=True)
    return out


def real_list_table(arms: List[Arm]) -> Tuple[pd.DataFrame, List[str]]:
    """Per arm: a `screen` line from REAL_JOB, and a `full` line from each cache of screening.FULL_CACHES that holds the arm's entry; and the lacks (an arm REAL_JOB has no
    entry for, or whose screen entry ran fewer photos than the list; a cache whose stage 2 entries match the arm's prefix more than once): those screen lines have no rates,
    and an ambiguous full line is left out. A full line that ran fewer than every photo is left out (printed): 2009 is then not defined for that arm."""
    pop: screening.Population = screening.population()
    rows: List[Dict[str, Any]] = []
    lacks: List[str] = []
    arm: Arm
    for arm in arms:
        sources: List[Tuple[str, str]] = [(REAL_JOB, 'screen')] + [(job, 'full') for job in screening.FULL_CACHES]
        job: str
        sample: str
        for job, sample in sources:
            col: str = f'{job} ({sample})'
            why: str = ''                                  # why this cache gives no line for the arm
            if not screening.holds(job, DEFAULT_S1, arm.s2, arm.s3):
                if sample != 'screen':
                    continue
                why = f'{job} has no stage 2 {arm.s2!r} with stage 3 {arm.s3!r}'
            else:
                hits: List[str] = [name for name in entry_names(job, DEFAULT_S1) if name.startswith(arm.s2)]
                if len(hits) > 1:
                    why = f'{job} stage 2 prefix {arm.s2!r} matches {len(hits)} entries: {sorted(hits)}'
            if why:
                lacks.append(f'{REAL_LIST}: {arm.label}: {why}')
                if sample == 'screen':
                    rows.append({'row': arm.label, 'col': col, 'feature': arm.feature, 'search': arm.search, 'cache': job, 'sample': sample,
                                 'ran': 0, 'needed': len(screening.NEEDS[sample](pop)), **{c: float('nan') for c in RATE_COLUMNS}})
                continue
            line: screening.Line = screening.Line(arm.label, col, 'real photos', arm.s2, arm.s3, job, DEFAULT_S1, '', sample)
            n: Dict[str, object] = screening.line_numbers(line, pop)
            if n['ran'] < n['needed']:
                if sample != 'screen':
                    print(f'NOTE {REAL_LIST}: {arm.label}: {job} ran {n["ran"]} of {n["needed"]} photos: no 2009 line', flush=True)
                    continue
                lacks.append(f'{REAL_LIST}: {arm.label}: {job} ran {n["ran"]} of the {n["needed"]} photos of the screening list')
                n = {**n, **{c: float('nan') for c in RATE_COLUMNS}}
            rows.append({'feature': arm.feature, 'search': arm.search, **{c: n[c] for c in REAL_COLUMNS if c in n}})
    return pd.DataFrame(rows, columns=list(REAL_COLUMNS)), lacks


def hard_pairs(arms: List[Arm], have: Set[str]) -> List[Tuple[str, str]]:
    """The (A, B) arm labels HARD_PAIRED pairs, in order, each once: (a) HARD_REF against every other arm, in the order of `arms`; (b) per feature, its winvit arm against its
    slidewin arm (both must exist). A pair with an arm not in `have` is left out."""
    label_of: Dict[Tuple[str, str], str] = arm_labels(arms)
    wanted: List[Tuple[str, str]] = [(HARD_REF, a.label) for a in arms]
    feature: str
    for feature in dict.fromkeys(a.feature for a in arms):
        if (feature, 'winvit') in label_of and (feature, 'slidewin') in label_of:
            wanted.append((label_of[(feature, 'winvit')], label_of[(feature, 'slidewin')]))
    out: List[Tuple[str, str]] = []
    pair: Tuple[str, str]
    for pair in wanted:
        if pair[0] == pair[1] or pair in out or (pair[1], pair[0]) in out or pair[0] not in have or pair[1] not in have:
            continue
        out.append(pair)
    return out


def hard_paired_table(arms: List[Arm]) -> Tuple[pd.DataFrame, List[str]]:
    """The arms paired per photo on the hard photos (the 531 every screening line runs), from the REAL_JOB `screen` lines (`hard_pairs`): both found / only A / only B /
    neither, McNemar's p, and the difference of the found shares (A - B) with its interval over slides. An arm REAL_JOB lacks, or whose line did not run all the hard photos,
    has no pairs: it is a lack."""
    pop: screening.Population = screening.population()
    hard: List[screening.Key] = screening.hard_keys(pop)
    found: Dict[str, Set[screening.Key]] = {}
    lacks: List[str] = []
    arm: Arm
    for arm in arms:
        if not screening.holds(REAL_JOB, DEFAULT_S1, arm.s2, arm.s3):
            lacks.append(f'{HARD_PAIRED}: {arm.label}: {REAL_JOB} has no stage 2 {arm.s2!r} with stage 3 {arm.s3!r}')
            continue
        hits: List[str] = [name for name in entry_names(REAL_JOB, DEFAULT_S1) if name.startswith(arm.s2)]
        if len(hits) > 1:
            lacks.append(f'{HARD_PAIRED}: {arm.label}: {REAL_JOB} stage 2 prefix {arm.s2!r} matches {len(hits)} entries: {sorted(hits)}')
            continue
        line: screening.Line = screening.Line(arm.label, f'{REAL_JOB} (screen)', 'real photos', arm.s2, arm.s3, REAL_JOB, DEFAULT_S1, '', 'screen')
        f: screening.Found
        _, f = screening.line_found(line)
        short: List[screening.Key] = [key for key in hard if key not in f.ran]
        if short:
            lacks.append(f'{HARD_PAIRED}: {arm.label}: {REAL_JOB} ran {len(hard) - len(short)} of the {len(hard)} hard photos')
            continue
        found[arm.label] = {key for key in hard if key in f.rank}
    boot: Boot = Boot(np.array([key[0] for key in hard]))
    ones: np.ndarray = np.ones(len(hard), dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    a: str
    b: str
    for a, b in hard_pairs(arms, set(found)):
        sa: np.ndarray = np.array([key in found[a] for key in hard])
        sb: np.ndarray = np.array([key in found[b] for key in hard])
        only_a: int = int((sa & ~sb).sum())
        only_b: int = int((sb & ~sa).sum())
        d: np.ndarray = sa.astype(np.float64) - sb.astype(np.float64)
        d_lo: float
        d_hi: float
        d_lo, d_hi = boot.interval(d, ones)
        rows.append({'row': f'{a} - {b}', 'col': 'hard', 'n': len(hard), 'slides': len(boot.names), 'both': int((sa & sb).sum()), 'only_A': only_a, 'only_B': only_b,
                     'neither': int((~sa & ~sb).sum()), 'p': mcnemar(only_a, only_b), 'd': float(d.sum()) / len(hard), 'd_lo': d_lo, 'd_hi': d_hi})
    return pd.DataFrame(rows, columns=list(HARD_PAIRED_COLUMNS)), lacks


def per_photo(own: str, es: EvalSet, arms: List[Arm]) -> pd.DataFrame:
    """One row per (arm, route, domain, photo): the simulated domains from the cache of `own` (joined to `photos.tsv`), `photo` from `ExpRealTest`; `row` =
    `arm|route|domain`, the columns of a card's per-query frame the tables read."""
    frames: List[pd.DataFrame] = []
    qs: pd.DataFrame = listed_queries(es)
    photos: pd.DataFrame = read_photos()
    arm: Arm
    name: str
    for arm in arms:
        f: pd.DataFrame
        for f in real_rows(qs, arm) + [g for name in sorted(set(photos['slide'])) for g in sim_rows(own, es, qs, photos, name, arm)]:
            if len(f):
                f.insert(0, 'arm', arm.label)
                frames.append(f)
    if not frames:
        raise SystemExit(f'nothing in the cache of {own} for the set (the run has not written it, or another set / settings)')
    pp: pd.DataFrame = pd.concat(frames, ignore_index=True)
    pp['row'] = pp['arm'] + '|' + pp['route'] + '|' + pp['domain']
    k: int
    for k in KS:
        pp[f'hit{k}'] = ((pp['found'] > 0) & (pp['rank'] <= k)).astype(np.float64)
        pp[f'truth_hit{k}'] = np.where(pp['truth_rank'].notna(), (pp['truth_rank'] <= k).astype(np.float64), np.nan)
    return pp


def rank_table(pp: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Per row (arm, route, domain) and stratum: the found rate with its interval (resampled by slide), found within `NEAR_PX`, R@K (found with the answer's stage 2 rank
    <= K) and stage 2's truth R@K (the answer window's rank in the first phase's scores, without stage 3)."""
    out: List[Dict[str, Any]] = []
    st: str
    sub: pd.DataFrame
    w: np.ndarray
    for st, (sub, w) in strata(pp, spec).items():
        rid: str
        for rid in dict.fromkeys(sub['row']):
            m: np.ndarray = (sub['row'] == rid).to_numpy()
            f: pd.DataFrame = sub[m]
            boot: Boot = Boot(f['slide'].to_numpy())
            row: Dict[str, Any] = {'row': rid, 'col': st, 'n': float(len(f)), 'slides': float(len(boot.names)), 'eff_slides': boot.effective(),
                                   'found': wmean(f['found'].to_numpy(), w[m])}
            row['found_lo'], row['found_hi'] = boot.interval(f['found'].to_numpy(), w[m])
            row['found256'] = wmean(f['found256'].to_numpy(), w[m])
            k: int
            for k in KS:
                row[f'R@{k}'] = wmean(f[f'hit{k}'].to_numpy(), w[m])
                row[f'truth_R@{k}'] = wmean(f[f'truth_hit{k}'].to_numpy(), w[m])
            out.append(row)
    return pd.DataFrame(out)


def paired_line(sub: pd.DataFrame, w: np.ndarray, a_rid: str, b_rid: str, label: str, a_name: str, b_name: str, stratum: str) -> Optional[Dict[str, Any]]:
    """One line of a paired table: row `a_rid` against row `b_rid` on the photos both have, for found and "found within `NEAR_PX`": both / only A (`_only_<a_name>`) /
    only B (`_only_<b_name>`) / neither, McNemar's p, and the difference of the found rates (A - B) with its interval over slides. None where a row has no photo in `sub`."""
    if not ((sub['row'] == a_rid).any() and (sub['row'] == b_rid).any()):
        return None
    fa: pd.DataFrame
    fb: pd.DataFrame
    ww: np.ndarray
    fa, fb, ww = aligned(sub, a_rid, b_rid, w)
    boot: Boot = Boot(fa['slide'].to_numpy())
    row: Dict[str, Any] = {'row': label, 'col': stratum, 'n': float(len(fa)), 'slides': float(len(boot.names))}
    col: str
    for col in ('found', 'found256'):
        sa: np.ndarray = fa[col].to_numpy() > 0
        sb: np.ndarray = fb[col].to_numpy() > 0
        only_a: int = int((sa & ~sb).sum())
        only_b: int = int((sb & ~sa).sum())
        d: np.ndarray = sa.astype(np.float64) - sb.astype(np.float64)
        row.update({f'{col}_both': float((sa & sb).sum()), f'{col}_only_{a_name}': float(only_a), f'{col}_only_{b_name}': float(only_b),
                    f'{col}_neither': float((~sa & ~sb).sum()), f'{col}_p': mcnemar(only_a, only_b), f'{col}_d': wmean(d, ww)})
        row[f'{col}_d_lo'], row[f'{col}_d_hi'] = boot.interval(d, ww)
    return row


def paired_table(pp: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """The real photo against each simulation, on the photos both have: both found / only the simulation / only the photo / neither, McNemar's p, and the difference
    of the found rates (simulation - photo) with its interval; the same for "found within `NEAR_PX`". One line per (arm, route, simulated domain) and stratum."""
    out: List[Dict[str, Any]] = []
    keys: List[Tuple[str, str]] = sorted({(str(a), str(r)) for a, r in zip(pp['arm'], pp['route'])})
    st: str
    sub: pd.DataFrame
    w: np.ndarray
    for st, (sub, w) in strata(pp, spec).items():
        arm: str
        route: str
        for arm, route in keys:
            base: str = f'{arm}|{route}|photo'
            dom: str
            for dom in sorted({str(d) for d in pp['domain']} - {'photo'}):
                line: Optional[Dict[str, Any]] = paired_line(sub, w, f'{arm}|{route}|{dom}', base, f'{arm}|{route}: {dom} - photo', 'sim', 'photo', st)
                if line is not None:
                    out.append(line)
    return pd.DataFrame(out)


def paired_search_table(pp: pd.DataFrame, spec: TableSpec, arms: List[Arm]) -> pd.DataFrame:
    """WinViT against slidewin of the same feature, the whole pipeline on the photos both have (`paired_line`: A = winvit, B = slidewin). One line per (feature, route,
    domain, `photo` first) and stratum, where both arms have rows; a feature without both arms has none."""
    out: List[Dict[str, Any]] = []
    label_of: Dict[Tuple[str, str], str] = arm_labels(arms)
    routes: List[str] = sorted({str(r) for r in pp['route']})
    domains: List[str] = ['photo'] + sorted({str(d) for d in pp['domain']} - {'photo'})
    st: str
    sub: pd.DataFrame
    w: np.ndarray
    for st, (sub, w) in strata(pp, spec).items():
        feature: str
        for feature in dict.fromkeys(a.feature for a in arms):
            if (feature, 'winvit') not in label_of or (feature, 'slidewin') not in label_of:
                continue
            route: str
            for route in routes:
                dom: str
                for dom in domains:
                    line: Optional[Dict[str, Any]] = paired_line(sub, w, f'{label_of[(feature, "winvit")]}|{route}|{dom}', f'{label_of[(feature, "slidewin")]}|{route}|{dom}',
                                                                 f'{feature}|{route}|{dom}: winvit - slidewin', 'winvit', 'slidewin', st)
                    if line is not None:
                        out.append(line)
    return pd.DataFrame(out)


def missing_points(rank: pd.DataFrame, arms: List[Arm], domains: Sequence[str]) -> List[str]:
    """One line a (feature, stratum) with (search, domain) points that have no row in `rank` (the stage-1 route of `rank_table`): '<feature>, <stratum>: <search>: <domain>, ...'.
    Empty when every point has its row."""
    label_of: Dict[Tuple[str, str], str] = arm_labels(arms)
    out: List[str] = []
    stratum: str
    feature: str
    for stratum in screening.GROUPS:
        for feature in dict.fromkeys(a.feature for a in arms):
            missing: List[str] = []
            domain: str
            search: str
            for domain in domains:
                for search in SEARCHES:
                    label: Optional[str] = label_of.get((feature, search))
                    if label is None or not ((rank['row'] == f'{label}|stage1|{domain}') & (rank['col'] == stratum)).any():
                        missing.append(f'{search}: {domain}')
            if missing:
                out.append(f'{feature}, {stratum}: {", ".join(missing)}')
    return out


def report(argv: List[str]) -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--cache-job', default=OWN)
    ap.add_argument('--evalset', default=EVALSET)
    ap.add_argument('--arms', default='', help='labels of tables/B_intervention.tsv, comma separated; empty = all')
    args: argparse.Namespace = ap.parse_args(argv)
    es: EvalSet = EvalSet.load(EVALSET_ROOT / args.evalset)
    arms: List[Arm] = [a for a in read_arms(ARMS_TABLE) if not args.arms or a.label in args.arms.split(',')]
    t0: float = time.time()
    real_tab: pd.DataFrame
    real_lacks: List[str]
    real_tab, real_lacks = real_list_table(arms)          # before per_photo: needs no ExpGapDemo entry
    hard_tab: pd.DataFrame
    hard_lacks: List[str]
    hard_tab, hard_lacks = hard_paired_table(arms)
    pp: pd.DataFrame = per_photo(args.cache_job, es, arms)
    out: Path = report_dir(NAME)
    out.mkdir(parents=True, exist_ok=True)
    pp.to_csv(out / 'per_photo.tsv', sep='\t', index=False)
    spec: TableSpec = TableSpec('rank', 'pipeline', group_weights=group_weights(es))
    rank: pd.DataFrame = rank_table(pp, spec)
    frames: List[Tuple[str, pd.DataFrame]] = [('found and R@K [pipeline]', rank), ('paired: simulation - photo [pipeline]', paired_table(pp, spec)),
                                              ('paired: WinViT - slidewin [pipeline]', paired_search_table(pp, spec, arms)), (REAL_LIST, real_tab),
                                              (HARD_PAIRED, hard_tab)]
    lacks: List[str] = missing_points(rank, arms, ('photo',) + SIM_DOMAINS) + real_lacks + hard_lacks
    line: str
    for line in lacks:
        print(f'MISSING {NAME}: {line}', flush=True)
    head: str = '' if not lacks else '**PARTIAL REPORT.** Missing data (a missing point has no row in the tables; arms missing from the screening list have no rates):\n\n' + '\n'.join(f'- MISSING {line}' for line in lacks)
    write_tables(frames, out, head)
    print((out / 'table.md').read_text(), flush=True)
    print(f'selection bias: only photos with an H and a covering scan are here; the hard photos no method ever found are not.', flush=True)
    print(f'timing: {NAME} report {time.time() - t0:.0f} s', flush=True)
    return PARTIAL_RC if lacks else 0


# ----------------------------------------------------------------------------------------------------------------------------------
# B1: the card's arms grid of the factor table (moved from the former F_coae_transfer's `arms_by_source`)
# ----------------------------------------------------------------------------------------------------------------------------------

REAL: str = 'realistic'
X_ORDER: Tuple[str, ...] = ('wsi:invH', 'sim-ad-chroma4:invH', 'sim-ood-soft:invH', 'sim-ood-heavy:invH', 'photo:raw')     # the x axis of `arms_by_source`: a fixed list, not sorted


def card_experiment() -> Experiment:
    """B1: R@100_lattice of every feature of the fov factor table under slidewin (first row) and WinViT vit1024 (second row) on each query domain; the features with P are marked.
    `gain_by_domain` is A_phenomenon's figure (the same function, measure and y range) with a row of panels a feature, on the sources of `GAIN_SOURCES` this report scores."""
    feats: Tuple[coae_factors.Feature, ...] = tuple(coae_factors.FEATURES.values())
    sw: Tuple[str, ...] = tuple(f.sw for f in feats)
    wv: Tuple[str, ...] = tuple(f.wv for f in feats)
    grid: FigureSpec = FigureSpec('arms_by_source', REAL, x_order=X_ORDER, stat='hit100', cells=(sw, wv),
                                  marked=tuple(f.sw for f in coae_factors.WITH_P) + tuple(f.wv for f in coae_factors.WITH_P))
    gain: FigureSpec = FigureSpec('gain_by_domain', REAL, pairs=coae_factors.GAIN_PAIRS, ylim=GAIN_YLIM)
    tables: Tuple[TableSpec, ...] = (TableSpec('rank', REAL),) + gain_tables(REAL, coae_factors.GAIN_PAIRS, coae_factors.SOURCES)    # `paired`: the gain_by_domain figure's data
    return Experiment('B1_arms_by_source', 'Under which search head does a feature with P keep its R@100 from the simulations to the real photo?', coae_factors.EVALSET,
                      coae_factors.SOURCES, coae_factors.SOURCES, sw + wv, (REAL,), tables, (grid, gain),
                      groups=tuple((f.name, (f.sw, f.wv)) for f in feats))


CARD: Experiment = card_experiment()


def card(argv: List[str]) -> int:
    """`card <score|report> [resume|fresh]`: B1 through the one harness (`core.experiment.run`)."""
    mode: str = argv[0] if argv else 'report'
    run_kind: str = argv[1] if len(argv) > 1 else 'resume'
    return run_experiment(CARD, mode, run_kind)


COMMANDS: Dict[str, Callable[[List[str]], int]] = {'photos': photos_command, 'run': run, 'report': report, 'card': card}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'usage: B_intervention.py {"|".join(COMMANDS)} [options]')
    return COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == '__main__':
    sys.exit(main())
