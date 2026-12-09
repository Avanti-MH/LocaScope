#!/usr/bin/env python3
"""Merged end-to-end test for the 3 LocaScope stages -- replaces
`test_gigapath_knn_esti_mpp.py`, `test_gigapath_slide_win_sim.py` and
`test_sift_ransac.py`, which each cropped the same kind of query, loaded the
same kind of encoder, and re-wrote most of the same argparse flags.

    python tests/test_locascope_stages.py --stages 1
    python tests/test_locascope_stages.py --stages 1,2
    python tests/test_locascope_stages.py --stages 2,3
    python tests/test_locascope_stages.py --stages 1,2,3
    python tests/test_locascope_stages.py --only matcher
    python tests/test_locascope_stages.py --only stop
    python tests/test_locascope_stages.py --only fit
    python tests/test_locascope_stages.py --only ecc
    python tests/test_locascope_stages.py --only rot
    python tests/test_locascope_stages.py --only learned
    python tests/test_locascope_stages.py --only fullscan
    python tests/test_locascope_stages.py --only clock

`--only rot` is `unrotate_points` against `np.rot90` (CPU, no model); `--only learned`
is the learned matchers (`aliked-lightglue`, `loftr`) finding a known similarity on a
made-up texture (GPU and the weights; a line is printed and it passes without CUDA).
`--only matcher` is the stage 3 ratio matcher against OpenCV's on made-up
descriptors (what `test_sift_matcher.py` was, merged in): no slide, no model, a
few seconds, CPU or GPU. A run that includes stage 3 does it first (`[3b]`).
`--only stop` is stage 3's verification order (`verify_in_rank_order`) and its
answer (`LocalizationResultSet.best`) on made-up results; a run that includes
stage 3 does it too (`[3c]`); `[3d]` is the fit at coarsen 1 / 2 / 4 on the real candidate; `[3e]` is a `BoxCandidate`
around it read at coarsen 1 and 2.

`--stages` is a CONTIGUOUS run: `1`, `1,2`, `1,2,3`, `2,3` are the only legal
values -- never a bare `3` (stage 3 needs stage 2's retrieval result to
refine) and never `1,3` (skipping 2 leaves stage 3 nothing to read).

Starting above stage 1 does NOT re-derive what stage 1 would have produced --
it substitutes that stage's own required input directly, so a stage-2/3
failure can never be blamed on stage 1:

    stages start at 1   KnnEstMpp actually estimates the query's mpp
    stages start at 2   the drawn FoV's own mpp (the ground truth) is used AS
                        the estimate

WHAT THIS MERGE DROPPED, ON PURPOSE. `test_gigapath_slide_win_sim.py` carried
~250 lines of rotation-recovery and sim-tensor-kernel-equivalence checks
specific to `SlidingWinSimRot`'s internals, and both retrieval-facing
source files carried their own ~150-line multi-panel matplotlib figure.
Stage 2/3 are getting the same interface redesign stage 1 just got
(`StageInterface.py`), so polishing tests against the CURRENT interface is
effort spent against a target that is about to move. This file keeps the
load-bearing numeric checks -- does the estimate/retrieval/localisation land
near ground truth -- and drops the rest. Redo the finer-grained guards once
stage 2/3's real shape is settled; this is a placeholder, not a replacement
for that work.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from locascope.paths import job_result_dir

from locascope.core.tiles.PatchingLib import FeaturesMap, QueryPatchContainer             # noqa: E402
from locascope.core.cache.Store import FeatureMapCache                                   # noqa: E402
from locascope.host.cpu import CpuBudget                                     # noqa: E402
from locascope.core.query_sim.camera import render_spec                                      # noqa: E402
from locascope.core.slides.ReadGeometry import REAL_PHOTO_SENSOR                          # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                                 # noqa: E402
from locascope.core.backbones.TileEncoder import encoder_config, encoder_names             # noqa: E402
from locascope.core.tiles.TileSampler import SAMPLER_RECIPES, PlanSpec, TileSampler    # noqa: E402
from locascope.core.query_sim.FovSupply import FOV_RECIPES                                   # noqa: E402
from locascope.core.slides.AccessDatasets import list_names, locate                        # noqa: E402
from locascope.core.cache.Cache import job_name                                           # noqa: E402
from locascope.core.slides.SafeSlide import SafeSlide                                     # noqa: E402
from locascope.core.slides.ReadGeometry import ReadSpec, coarser_level                    # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MaskMaker, add_mask_args, mask_cfg_from_args  # noqa: E402
from locascope.core.stage1_estimation.KnnEstMpp import KnnEstMpp, KnnEstMppConfig      # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (            # noqa: E402
    RetrieverSlidingWinSimRot, RetrieverSlidingWinSimRotConfig, _sim_tensors)
from locascope.core.stage2_retrieval.Context import rotate_query                          # noqa: E402
from locascope.core.stage2_retrieval.RetrieverMergeBoxes import (MERGE_RECIPES, RetrieverMergeBoxes, merged_candidates,  # noqa: E402
                                                                snapped)
from locascope.core.stage2_retrieval.Retriever import RetrievalOutput                      # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import BoxCandidate, CandidateSet     # noqa: E402
from locascope.core import stage3_localization                                            # noqa: E402
from locascope.core.stage3_localization.PointFit import ESTIMATORS, WARPS, fit_homography  # noqa: E402
from locascope.core.stage3_localization.PointLocalizer import (SCHEDULES, PointLocalizer,  # noqa: E402
                                                               PointLocalizerConfig, verify_in_rank_order)
from locascope.core.stage3_localization.PointMatching import FINDERS, PhaseClock, phase_class, unrotate_points  # noqa: E402
from locascope.core.stage3_localization.PhaseOpenCV import knn_ratio_matches              # noqa: E402
from locascope.core.stage3_localization.PhaseRecipes import EXTRACTOR_RECIPES, JOINT_RECIPES  # noqa: E402
from locascope.core.stage3_localization.FitView import ecc_refine, grey_ncc          # noqa: E402
from locascope.core.stage3_localization.StageInterface import LocalizationResultSet  # noqa: E402
from locascope.core.stage3_localization.LocalizerCascadeList import (CASCADE_LIST_RECIPES, LocalizerCascadeList,  # noqa: E402
                                                                     LocalizerCascadeListConfig, CascadePass)


# ── --stages ─────────────────────────────────────────────────────────────────

_LEGAL_STAGES = ({1}, {1, 2}, {1, 2, 3}, {2, 3})


def parse_stages(text: str) -> Tuple[int, ...]:
    """`'1'` / `'1,2'` / `'1,2,3'` / `'2,3'` -- anything else is refused rather
    than silently run as whatever it happened to parse to. A bare `3` or a
    `1,3` both look like a typo for one of the four legal shapes, and running
    the wrong one would look like a stage-3 result with no stage 3 input."""
    try:
        stages = tuple(sorted({int(s) for s in text.split(',')}))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'--stages must be a comma list of ints, got {text!r}')
    if set(stages) not in _LEGAL_STAGES:
        raise argparse.ArgumentTypeError(
            f"--stages {text!r} is not one of the legal shapes: "
            f"'1', '1,2', '1,2,3', '2,3' (a contiguous run starting at 1 or "
            f"2 -- stage 3 always needs stage 2's own result)")
    return stages


# ── steps shared by every --stages combination ────────────────────────────────

def pick_fov(args, masks) -> None:
    """Set args.wsi / x / y / mpp: a slide of `--dataset` and one FoV at
    `--rung` out of Stage1MppBench's own draw: `FOV_RECIPES['bench']` with
    its draw, its camera and each slide's own levels, exactly as the bench
    places them, so the key is the bench's and the cached draw is read, not
    redrawn. If the two ever differ, the result is still right -- the test
    just draws a separate set. `x, y` is the FoV's own top-left. Only the
    positions follow the bench: the query itself stays a plain read
    (`crop_query`), since stage 3's error is exact only without rotation and
    lens. `--rung` names a level by its nominal ds, matched in log space, so
    4 finds BRACS's 4.00003."""
    names = list_names(dataset=args.dataset)
    name = args.slide or random.Random(args.pick_seed).choice(names)
    entry = locate(name, dataset=args.dataset)
    fov = FOV_RECIPES['bench']
    sampler = TileSampler.cached(
        entry.path, fov.sampler,
        PlanSpec('ladder',
                 fov.rungs_for(SafeSlide(entry.path).level_downsamples),
                 camera=render_spec(fov.gap, fov.sensor)),
        args.draw_cache_job or job_name('TestLocaScopeStages'), masks=masks)
    at_rung = [s.meta for s in sampler
               if abs(math.log(float(s.meta.ds) / args.rung)) < 0.01]
    if not at_rung:
        sys.exit(f'[FAIL] the draw holds no FoV of {name} at rung {args.rung:g}')
    meta = random.Random(args.pick_seed).choice(at_rung)
    args.wsi = str(entry.path)
    args.x, args.y = int(meta.fov_rect[0]), int(meta.fov_rect[1])
    args.mpp = SafeSlide(entry.path).base_mpp * float(meta.ds)


def crop_query(args):
    reader = SlideReader(args.wsi)
    query_np = reader.read(args.x, args.y,
                           ReadSpec(*args.sensor),
                           args.mpp / reader.base_mpp)
    if query_np is None:
        sys.exit('[FAIL] SlideReader.read returned None (off the slide)')
    qc = QueryPatchContainer(query_np)
    qc.extract_all(args.tile, overlap=args.overlap)
    if qc.grid.grid_rows == 0 or qc.grid.grid_cols == 0:
        sys.exit('[FAIL] query too small for even one patch -- use a larger '
                 '--sensor or a smaller --tile')
    print(f'  query {query_np.shape[1]}x{query_np.shape[0]}  '
         f'patches={qc.grid.grid_rows}x{qc.grid.grid_cols}')
    return reader.slide, query_np, qc


def stage2_encoder_cfg(args):
    over = {'head': args.head} if args.head else {}
    return encoder_config(args.encoder, batch_size=args.batch, **over)\
        .with_model(dtype=args.precision)


def run_stage1(wsi, mask, query_qc, args, device):
    """Returns the EstMppResult."""
    cfg = KnnEstMppConfig(
        encoder=args.encoder, mask_cfg=mask_cfg_from_args(args),
        sampler_cfg=replace(SAMPLER_RECIPES['reference-bank'],
                            n_per_rung=args.samples, seed=args.seed),
        k=args.k, tile_size=args.tile)
    est = KnnEstMpp(cfg, device=device).build(wsi, mask=mask)
    result = est.estimate(query_qc)
    err_pct = abs(result.estimated_mpp - args.mpp) / args.mpp * 100
    print(f'  mpp_gt={args.mpp:.4f}  mpp_est={result.estimated_mpp:.4f}  '
         f'error={err_pct:.1f}%  level {result.chosen_level}')
    return result


def stage2_retriever(wsi, mask, args, device, feature_store=None) -> RetrieverSlidingWinSimRot:
    """The sliding window on the test's encoder, tile and lattices, bound to the slide."""
    return RetrieverSlidingWinSimRot(
        RetrieverSlidingWinSimRotConfig(encoder=stage2_encoder_cfg(args), tile_size=args.tile,
                                        overlap=args.overlap, raw_topk=1000, min_sep_tiles=1.0, score='mean'),
        device, read_workers=CpuBudget.for_job(processes=1).apply().workers,
        feature_store=feature_store).build(wsi, mask)


def run_stage2(wsi, mask, query_np, estimate, args, device):
    """Stage 2 on stage 1's output (or its ground-truth substitute): `(retriever, its output)`. Builds its own
    encoder, as stage 1 does."""
    retriever = stage2_retriever(wsi, mask, args, device)
    # the routed level's features, timed alone; retrieve() reuses them
    t0 = time.perf_counter()
    level = retriever.search.level_features(int(estimate.chosen_level))
    built = time.perf_counter() - t0
    n_tiles = sum(len(fm.features) for fm in level.features)
    print(f'  features: {n_tiles:,} tiles in {built:.1f}s = '
          f'{n_tiles / max(built, 1e-9):.0f} tiles/s ({args.precision})', flush=True)
    out = retriever.retrieve(estimate, query_np)
    cs = out.candidates
    best = cs.best
    x0, y0 = cs.origin_l0(best)
    print(f'  best=({x0}, {y0})  score={best.score:.4f}  rotation={best.rotation}  '
         f'region={best.region_index} {best.lattice}  level {cs.level}')
    return retriever, out


# ── --check-sims: stage 2's maps against the path they replaced ──────────────

def _old_lattice_grid(fm: FeaturesMap, lattice: str) -> torch.Tensor:
    '''FROZEN: FeaturesMap.main/overlap_feature_grid, one copy per cell,, each through __getitem__ (test_patching_lib keeps the same
    copy for the grid alone).'''
    g = fm.grid
    if lattice == 'main':
        rows, cols, flat = g.grid_rows, g.grid_cols, g.flat_index_for_main
    else:
        rows, cols, flat = g.overlap_rows, g.overlap_cols, g.flat_index_for_overlap
    out = fm.features.new_empty(rows, cols, fm.feat_dim)
    for r in range(rows):
        for c in range(cols):
            out[r, c] = fm[flat(r, c)]
    return out


def _old_sim_maps(retriever, source) -> dict:
    '''FROZEN: the sliding window's similarity maps with features on the host,
    every grid arranged per call from them, moved to the device, then
    `_sim_tensors`. `source` is the retriever's `level_features` (a GridSource).'''
    device = retriever.device
    out = {}
    for rot, qfm in source.query.features.items():
        q = _old_lattice_grid(FeaturesMap(qfm.grid, qfm.features.cpu()), 'main').to(device)
        maps = []
        for fm in source.level.features:
            host = FeaturesMap(fm.grid, fm.features.cpu())
            main = _old_lattice_grid(host, 'main').to(device)
            ov = _old_lattice_grid(host, 'offset').to(device)
            maps.append((_sim_tensors(q, main),
                         _sim_tensors(q, ov) if ov.numel() > 0 else torch.empty(0)))
        out[rot] = maps
    return out


def _same_maps(a: dict, b: dict) -> Tuple[int, int]:
    '''(identical, compared) over every rotation x region x lattice.'''
    same = total = 0
    for rot in a:
        for (am, ao), (bm, bo) in zip(a[rot], b[rot]):
            for x, y in ((am, bm), (ao, bo)):
                total += 1
                same += (x.shape == y.shape and torch.equal(x.to(y.device), y))
    return same, total


def check_sims(retriever, out, wsi, mask, query_np, estimate, args, device) -> bool:
    """Stage 2's similarity maps (`out`'s `tile_sims`), every rotation x region x lattice, against
    (a) the frozen path that arranges the grids from host features per call, and (b) the same retriever with its features read back
    from a FeatureMapCache. Both must be bit-identical. The decoy: the maps at
    rotation 0 against those at 180, which have the same shape and must differ
    -- so an equality here is evidence the comparison compares."""
    new = {rot: list(maps) for rot, maps in out.extras['tile_sims'].value.items()}
    source = out.extras['level_features'].value
    level = source.level
    n_regions = len(level.features)

    old = _old_sim_maps(retriever, source)
    same_old, total = _same_maps(new, old)
    decoy = sum(torch.equal(n, o) for (n, _), (o, _) in zip(new[0], old[180])
                if n.shape == o.shape and n.numel())
    print(f'  frozen path : {same_old}/{total} maps identical '
          f'({n_regions} regions x 4 rotations x 2 lattices)   '
          f'decoy rot 0 vs 180: {decoy} identical')

    with tempfile.TemporaryDirectory(
            dir=job_result_dir('TestLocaScopeStages')) as root:
        # verbose: a miss says why (the record, a meta field, or the geometry);
        # the cache tree is pointed at the temp dir for the length of the check
        from locascope.core.cache import Cache                                              # noqa: PLC0415
        saved_root, Cache.RESULT_DIR = Cache.RESULT_DIR, root
        try:
            store = FeatureMapCache('TestLocaScopeStages',
                                    getattr(wsi, '_filename', ''),
                                    retriever.encoder, mask_cfg_from_args(args))
            store.save(level.features)
            hit = store.load(level.regions, ds=level.ds,
                             level=level.level, tile_size=retriever.tile_size,
                             overlap=retriever.overlap) is not None
            if not hit:
                # a rebuild would re-encode on the miss and compare an encode
                # with an encode, which says nothing about the read
                print('  cache read  : store MISS -- not compared\n'
                      '  check-sims  : FAIL')
                return False
            again = stage2_retriever(wsi, mask, args, device, feature_store=store)
            again.encoders = retriever.encoders                   # the loaded encoder, not a second one
            read = again.retrieve(estimate, query_np)
            cached = {rot: list(maps)
                      for rot, maps in read.extras['tile_sims'].value.items()}
        finally:
            Cache.RESULT_DIR = saved_root
    same_cache, total_c = _same_maps(new, cached)
    print(f'  cache read  : {same_cache}/{total_c} maps identical   (store hit)')
    ok = (same_old == total and same_cache == total_c and decoy == 0)
    print(f'  check-sims  : {"PASS" if ok else "FAIL"}')
    return ok


def stage3_cfg(spec: str, args: Any, **over: Any) -> PointLocalizerConfig:
    """The recipe of `spec` (stage3_localization.recipe) with this run's min_inliers and padding, and `over` (top-level fields of the config)."""
    cfg: PointLocalizerConfig = stage3_localization.recipe(spec)[2]
    return replace(cfg, fitter=replace(cfg.fitter, min_inliers=args.min_inliers), padding=args.padding, **over)


def run_stage3(wsi, query_qc, cs, args, device=None):
    """Stage 3 on stage 2's output, matched on `device` (a CUDA device matches
    on the GPU, None or a CPU with OpenCV)."""
    localizer = PointLocalizer(stage3_cfg('sift:ransac-ratio', args), device).build(wsi)
    result = localizer.localize_one(query_qc, cs)
    print(f'  success={result.success}  matches={result.match_count}  '
         f'inliers={result.inlier_count}')
    return result


RATIO: float = 0.75


def made_up_descriptors(seed: int, n_query: int = 600, n_crop: int = 4000
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """SIFT-shaped descriptors (128 floats, 0..255). Crop ones, and query ones that are a third noisy
    copies of crop ones (matches the ratio test keeps), a third near-copies of two crop descriptors at
    once (the ratio test's borderline) and a third unrelated."""
    rng: np.random.Generator = np.random.default_rng(seed)
    crop: np.ndarray = rng.uniform(0, 255, (n_crop, 128)).astype(np.float32)
    own: np.ndarray = crop[rng.integers(0, n_crop, n_query // 3)]
    near: np.ndarray = (own + rng.normal(0, 6, own.shape)).astype(np.float32)
    a: np.ndarray = crop[rng.integers(0, n_crop, n_query // 3)]
    b: np.ndarray = crop[rng.integers(0, n_crop, n_query // 3)]
    mix: np.ndarray = (rng.uniform(0.4, 0.6, (len(a), 1)) * a
                       + (1 - rng.uniform(0.4, 0.6, (len(a), 1))) * b).astype(np.float32)
    lone: np.ndarray = rng.uniform(0, 255, (n_query - len(near) - len(mix), 128)).astype(np.float32)
    return np.concatenate([near, mix, lone]), crop


def opencv_matches(query: np.ndarray, crop: np.ndarray) -> List[Tuple[int, int, float]]:
    """`BFMatcher.knnMatch` and Lowe's ratio test: the reference the GPU matcher must reproduce."""
    found = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query, crop, k=2)
    return [(m.queryIdx, m.trainIdx, m.distance) for m, n in found if m.distance < RATIO * n.distance]


def same_as_opencv(seed: int, chunk: int, device: str) -> None:
    query, crop = made_up_descriptors(seed)
    want: List[Tuple[int, int, float]] = opencv_matches(query, crop)
    got: List[Tuple[int, int, float]] = [
        (m.queryIdx, m.trainIdx, m.distance)
        for m in knn_ratio_matches(query, crop, RATIO, torch.device(device), chunk)]
    assert len(want) > 50, f'only {len(want)} matches: the data tests nothing'
    assert [w[:2] for w in want] == [g[:2] for g in got], (
        f'{len(want)} matches by OpenCV, {len(got)} here; '
        f'{len({w[:2] for w in want} ^ {g[:2] for g in got})} differ')
    worst: float = max(abs(w[2] - g[2]) for w, g in zip(want, got))
    assert worst < 1e-3, f'a distance differs by {worst}'


def matcher_checks() -> bool:
    """Stage 3's `knn_ratio_matches` against OpenCV's matcher on made-up descriptors: the same matches and
    distances. No slide and no model. The matcher runs on the CPU, and on CUDA when there is one."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    def keeps_nothing_when_nothing_is_close() -> None:
        rng = np.random.default_rng(9)
        q = rng.uniform(0, 255, (50, 128)).astype(np.float32)
        c = rng.uniform(0, 255, (200, 128)).astype(np.float32)
        assert len(knn_ratio_matches(q, c, 0.01, torch.device('cpu'))) == 0

    print('stage 3 ratio matcher')
    for seed in (0, 1, 2):
        check(f'cpu, seed {seed}: the matches and distances are OpenCV\'s',
              lambda seed=seed: same_as_opencv(seed, 2048, 'cpu'))
    check('cpu, a chunk smaller than the query: the same', lambda: same_as_opencv(3, 64, 'cpu'))
    if torch.cuda.is_available():
        for seed in (0, 1):
            check(f'cuda, seed {seed}: the same', lambda seed=seed: same_as_opencv(seed, 2048, 'cuda'))
    else:
        print('  (no cuda here: the GPU run is not tested)')
    check('a ratio nothing passes gives no matches', keeps_nothing_when_nothing_is_close)

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def stop_checks() -> bool:
    """Stage 3's order of verification (`verify_in_rank_order`) and its answer (`LocalizationResultSet.best`) on made-up
    results. No slide and no model."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    def slow_verify(k: int, dropped: Callable[[], bool]) -> int:
        time.sleep(random.uniform(0.0, 0.01))
        return k

    schedules: List[str] = list(SCHEDULES)

    def same_prefix_whatever_the_workers() -> None:
        want: List[int] = list(range(7))                             # r* = 6 : the first k >= 6
        for schedule in schedules:
            for workers in (1, 4, 12):
                got: List[int] = verify_in_rank_order(40, workers, slow_verify, lambda r: r >= 6, SCHEDULES[schedule])
                assert got == want, f'{schedule} workers {workers}: {got}'

    def no_stops_gives_all() -> None:
        for schedule in schedules:
            for workers in (1, 4, 12):
                assert verify_in_rank_order(20, workers, slow_verify, None, SCHEDULES[schedule]) == list(range(20)), (schedule, workers)

    def no_rank_passes_gives_all() -> None:
        for schedule in schedules:
            for workers in (1, 4, 12):
                assert verify_in_rank_order(20, workers, slow_verify, lambda r: False, SCHEDULES[schedule]) == list(range(20)), (schedule, workers)

    def rank_zero_gives_one() -> None:
        for schedule in schedules:
            for workers in (1, 4, 12):
                got: List[int] = verify_in_rank_order(20, workers, slow_verify, lambda r: True, SCHEDULES[schedule])
                assert got == [0], f'{schedule} workers {workers}: {got}'

    def ramp_runs_rank_zero_alone() -> None:
        lock: threading.Lock = threading.Lock()
        running: List[int] = [0]
        seen: dict = {}

        def verify(k: int, dropped: Callable[[], bool]) -> int:
            with lock:
                running[0] += 1
                seen[k] = running[0]
            time.sleep(0.02)
            with lock:
                running[0] -= 1
            return k

        verify_in_rank_order(12, 12, verify, None, SCHEDULES['ramp'])
        assert seen[0] == 1, f'rank 0 saw {seen[0]} running'
        assert all(seen[k] <= 3 for k in (1, 2, 3)), f'ranks 1..3 saw {[seen[k] for k in (1, 2, 3)]}'

    def returns_before_dropped_finish() -> None:
        started: List[threading.Event] = [threading.Event() for _ in range(4)]
        finished: List[threading.Event] = [threading.Event() for _ in range(4)]
        release: threading.Event = threading.Event()
        saw: dict = {}

        def verify(k: int, dropped: Callable[[], bool]) -> int:
            started[k].set()
            if k == 0:
                assert all(e.wait(5.0) for e in started[1:]), 'ranks 1..3 never started'     # r* is set only once they are running
                return 0
            for _ in range(5000):                                    # until the scheduler has marked this rank (a poll of a flag, not a race)
                if dropped():
                    break
                time.sleep(0.001)
            saw[k] = dropped()
            release.wait(5.0)                                        # held until the call has returned: it must not wait for this rank
            finished[k].set()
            return k

        t0: float = time.perf_counter()
        try:
            got: List[int] = verify_in_rank_order(4, 4, verify, lambda r: True, SCHEDULES['flat'])
            took: float = time.perf_counter() - t0
            assert got == [0], got
            assert took < 2.0, f'{took:.2f} s: it waited for the dropped ranks'
            assert not any(e.is_set() for e in finished[1:]), 'the dropped ranks were over before the call returned: nothing was tested'
        finally:
            release.set()
        assert all(e.wait(5.0) for e in finished[1:]), 'the dropped ranks did not give up'
        assert saw == {1: True, 2: True, 3: True}, saw

    def dropped_rank_error_is_ignored() -> None:
        def verify(k: int, dropped: Callable[[], bool]) -> int:
            if k == 2:
                time.sleep(0.05)
                raise RuntimeError('rank 2')
            return k
        for schedule in schedules:
            got: List[int] = verify_in_rank_order(6, 4, verify, lambda r: r == 0, SCHEDULES[schedule])
            assert got == [0], (schedule, got)

    def needed_rank_error_raises() -> None:
        def verify(k: int, dropped: Callable[[], bool]) -> int:
            if k == 1:
                raise RuntimeError('rank 1')
            return k
        for schedule in schedules:
            try:
                verify_in_rank_order(8, 4, verify, lambda r: r == 3, SCHEDULES[schedule])
            except RuntimeError as exc:
                assert str(exc) == 'rank 1', exc
            else:
                raise AssertionError(f'{schedule}: no error raised')

    def no_placeholder_returned() -> None:
        def verify(k: int, dropped: Callable[[], bool]) -> Optional[int]:
            time.sleep(random.uniform(0.0, 0.005))
            return None if dropped() else k
        for _ in range(200):
            got: List[Optional[int]] = verify_in_rank_order(10, 6, verify, lambda r: r is not None and r >= 3,
                                                            SCHEDULES[random.choice(schedules)])
            assert got == [0, 1, 2, 3], got

    def best_of(conf: List[float], localized: List[bool]) -> int:
        made: List[SimpleNamespace] = [SimpleNamespace(confidence=c, rank=i, localized=loc)
                                       for i, (c, loc) in enumerate(zip(conf, localized))]
        return LocalizationResultSet(results=tuple(made)).best.rank

    nan: float = float('nan')

    def best_cases() -> None:
        assert best_of([nan, -0.2, nan], [False, True, False]) == 1
        assert best_of([nan, nan], [False, False]) == 0
        assert best_of([nan, nan, nan], [False, True, True]) == 1
        assert best_of([0.0, 0.0], [False, False]) == 0
        assert best_of([0.3, 0.3], [True, True]) == 0

    print('stage 3 verification order and answer')
    check('workers 1 / 4 / 12 return the same prefix up to r*', same_prefix_whatever_the_workers)
    check('stops None: every rank', no_stops_gives_all)
    check('no rank passes: every rank', no_rank_passes_gives_all)
    check('r* = 0: one result', rank_zero_gives_one)
    check('ramp: rank 0 alone, ranks 1..3 at most three at once', ramp_runs_rank_zero_alone)
    check('returns before the dropped ranks finish; they see dropped()', returns_before_dropped_finish)
    check('a dropped rank\'s error is ignored', dropped_rank_error_is_ignored)
    check('a needed rank\'s error is raised', needed_rank_error_raises)
    check('no placeholder in what is returned (200 runs)', no_placeholder_returned)
    check('best: nan last, a localized nan before an unlocalized one, ties by rank', best_cases)

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def fit_checks() -> bool:
    """Stage 3's fits (`WARPS` x `ESTIMATORS`) on made-up pairs: 200 points through a known similarity (scale 0.7,
    33 degrees, a shift) with 0.3 px noise and 40% outliers. Every legal combination finds the map (a centre within
    1 px, at least 90% of the true inliers), and `fit_homography` with RANSAC is `cv2.findHomography` itself. No
    slide and no model."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    rng: np.random.Generator = np.random.default_rng(5)
    angle: float = math.radians(33.0)
    scale: float = 0.7
    A: np.ndarray = scale * np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    shift: np.ndarray = np.array([120.0, -45.0])
    n_total: int = 200
    n_true: int = int(n_total * 0.6)
    src64: np.ndarray = rng.uniform(0, 1000, (n_total, 2))
    dst64: np.ndarray = src64 @ A.T + shift + rng.normal(0.0, 0.3, (n_total, 2))
    dst64[n_true:] = rng.uniform(0, 1000, (n_total - n_true, 2))     # the outliers
    src: np.ndarray = src64.astype(np.float32)
    dst: np.ndarray = dst64.astype(np.float32)
    centre: np.ndarray = np.float32([[[500.0, 500.0]]])
    want: np.ndarray = np.array([500.0, 500.0]) @ A.T + shift

    def finds_the_map(warp: str, estimator: str) -> None:
        H, mask = WARPS[warp].fit(src, dst, ESTIMATORS[estimator].flag, 5.0)
        assert H is not None and mask is not None, 'no fit'
        got: np.ndarray = cv2.perspectiveTransform(centre, H).reshape(2)
        assert float(np.hypot(*(got - want))) < 1.0, f'the centre is {got}, expected {want}'
        n_in: int = int(mask.reshape(-1).astype(bool).sum())
        assert n_in >= 0.9 * n_true, f'{n_in} inliers of {n_true} true ones'

    def homography_is_opencvs() -> None:
        H0, mask0 = fit_homography(src, dst, cv2.RANSAC, 5.0)
        H1, mask1 = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), cv2.RANSAC, 5.0)
        assert np.array_equal(H0, H1) and np.array_equal(mask0, mask1), 'differs from cv2.findHomography'

    print('stage 3 fits')
    for warp, kind in WARPS.items():
        for estimator in kind.estimators:
            check(f'{estimator} x {warp}: the map is found', lambda w=warp, e=estimator: finds_the_map(w, e))
    check('fit_homography with RANSAC is cv2.findHomography', homography_is_opencvs)

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def ecc_checks() -> bool:
    """Stage 3's ECC refinement (`ecc_refine`) on a made-up texture: a photo sampled from a view through a known map;
    started 1.5 px and 0.5 degrees off, the photo's corners land within 0.2 px of the true ones and the grey
    correlation rises. A view with no relation to the photo is refused or refined, without an exception. No slide and
    no model."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    size: int = 200
    rng: np.random.Generator = np.random.default_rng(11)
    noise: np.ndarray = cv2.GaussianBlur(rng.normal(0.0, 1.0, (500, 500)).astype(np.float32), (0, 0), 3.0)
    grey: np.ndarray = np.clip(128.0 + 40.0 * noise / float(noise.std()), 0, 255).astype(np.uint8)
    view: np.ndarray = np.dstack([grey, grey, grey])
    angle: float = math.radians(2.0)
    M_true: np.ndarray = np.array([[math.cos(angle), -math.sin(angle), 60.0], [math.sin(angle), math.cos(angle), 50.0], [0.0, 0.0, 1.0]])
    photo: np.ndarray = cv2.warpPerspective(view, M_true, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    kick: float = math.radians(0.5)
    start: np.ndarray = np.array([[math.cos(kick), -math.sin(kick), 1.5], [math.sin(kick), math.cos(kick), 0.0], [0.0, 0.0, 1.0]]) @ M_true
    corners: np.ndarray = np.float32([[0, 0], [size, 0], [size, size], [0, size]]).reshape(-1, 1, 2)

    def ncc_of(M: np.ndarray) -> float:
        warped: np.ndarray = cv2.warpPerspective(photo, M, (view.shape[1], view.shape[0]))
        cover: np.ndarray = cv2.warpPerspective(np.full(photo.shape[:2], 255, np.uint8), M, (view.shape[1], view.shape[0])) > 0
        return grey_ncc(view, warped, cover)

    def refines_a_small_error() -> None:
        for motion in (cv2.MOTION_HOMOGRAPHY, cv2.MOTION_AFFINE):
            M_ref: Optional[np.ndarray] = ecc_refine(view, photo, start, motion)
            assert M_ref is not None, f'motion {motion}: no result'
            got: np.ndarray = cv2.perspectiveTransform(corners, M_ref).reshape(4, 2)
            true: np.ndarray = cv2.perspectiveTransform(corners, M_true).reshape(4, 2)
            err: float = float(np.hypot(*(got - true).T).max())
            assert err < 0.2, f'motion {motion}: a corner is {err:.3f} px off'
            assert ncc_of(M_ref) > ncc_of(start), f'motion {motion}: the ncc did not rise'

    def unrelated_view_does_not_raise() -> None:
        other: np.ndarray = rng.integers(0, 255, view.shape, dtype=np.uint8)
        for motion in (cv2.MOTION_HOMOGRAPHY, cv2.MOTION_AFFINE):
            M_ref: Optional[np.ndarray] = ecc_refine(other, photo, start, motion)
            assert M_ref is None or np.isfinite(M_ref).all()

    print('stage 3 ECC refinement')
    check('a 1.5 px / 0.5 degree error is refined away (homography and affine motion)', refines_a_small_error)
    check('a view with no relation does not raise', unrelated_view_does_not_raise)

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def rot_checks() -> bool:
    """`unrotate_points` against `np.rot90`: a pixel of a (h, w) photo (h != w), found again on
    `rotate_query(photo, 90 k)` by a unique marker, is brought back to itself by `unrotate_points`
    (error 0), k = 0..3. ALIKED and LoFTR both rely on it. CPU, no model."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    rng: np.random.Generator = np.random.default_rng(3)

    def comes_back(k: int) -> None:
        for _ in range(20):
            h: int = int(rng.integers(20, 60))
            w: int = int(rng.integers(20, 60))
            if h == w:
                w += 7
            y: int = int(rng.integers(0, h))
            x: int = int(rng.integers(0, w))
            marker: np.ndarray = np.zeros((h, w), np.uint8)
            marker[y, x] = 1
            where: np.ndarray = np.argwhere(rotate_query(marker, 90 * k) == 1)
            assert where.shape == (1, 2), f'the marker is {where.shape[0]} times on the turned image'
            turned_xy: np.ndarray = np.array([[where[0, 1], where[0, 0]]], np.float64)
            back: np.ndarray = unrotate_points(turned_xy, (h, w), 90 * k)
            err: float = float(np.abs(back[0] - np.array([x, y], np.float64)).max())
            assert err == 0.0, f'({h}, {w}) k={k}: ({x}, {y}) came back as {back[0].tolist()}'

    print('unrotate_points against np.rot90')
    for k in range(4):
        check(f'rotation {90 * k}: the points come back', lambda kk=k: comes_back(kk))

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def fullscan_checks() -> bool:
    """FullScan's window layouts (`FullScanWindows.layout`) on a made-up slide of three separate pieces of tissue (one under a window, one over, one under a
    tile): the ids (`tissue-bbox` is the id the cache already holds), `regions` puts a window on every region and none between them, `tissue-bbox` does
    put some between. No real slide and no model."""
    from locascope.baselines.FullScan import FULLSCAN_RECIPES, WINDOW_LAYOUTS, FullScanWindows, Windows   # noqa: PLC0415
    from locascope.core.tiles.TissueMask import SlideMask, TissueRegion                                    # noqa: PLC0415
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    seg_id: str = 'hest-caadecfe1e1afe67'
    region_id: str = '4f53cda18c2baa0c'
    slide_wh: Tuple[int, int] = (40960, 40960)
    mask_ds: int = 64
    pieces: List[Tuple[int, int, int, int]] = [(2048, 2048, 12288, 10240), (20480, 22528, 19520, 16472), (30000, 2048, 1000, 1000)]   # x, y, w, h level-0
    raster: np.ndarray = np.zeros((slide_wh[1] // mask_ds, slide_wh[0] // mask_ds), dtype=bool)
    for x, y, w, h in pieces:
        raster[y // mask_ds:-(-(y + h) // mask_ds), x // mask_ds:-(-(x + w) // mask_ds)] = True
    slide_mask: SlideMask = SlideMask(mask=raster, origin=(0, 0), span=slide_wh, mask_ds=float(mask_ds))
    regions: List[TissueRegion] = [TissueRegion(x, y, w, h, i) for i, (x, y, w, h) in enumerate(pieces)]
    tissue: Any = SimpleNamespace(patchable=lambda side: SimpleNamespace(tissue_regions=regions))

    def made(recipe: str, layout: str) -> Tuple[FullScanWindows, Windows]:
        cfg: FullScanWindows = replace(FULLSCAN_RECIPES[recipe], layout=layout)
        return cfg, cfg.windows(slide_mask, tissue, slide_wh, 0, float(cfg.shrink))

    def ids() -> None:
        assert replace(FULLSCAN_RECIPES['ds8'], layout='tissue-bbox').id(seg_id, region_id) == 'fullscan-16384px-ds8-085f2ba0f29a3172'
        assert replace(FULLSCAN_RECIPES['ds4'], layout='tissue-bbox').id(seg_id, region_id) == 'fullscan-8192px-ds4-917d058c485f7d00'
        for recipe in ('ds8', 'ds4'):
            new: str = FULLSCAN_RECIPES[recipe].id(seg_id, region_id)
            old: str = replace(FULLSCAN_RECIPES[recipe], layout='tissue-bbox').id(seg_id, region_id)
            assert new != old and new.startswith('fullscan-regions-'), (new, old)
        assert set(WINDOW_LAYOUTS) == {'tissue-bbox', 'regions'}

    def regions_cover() -> None:
        for recipe in ('ds8', 'ds4'):
            cfg, win = made(recipe, 'regions')
            assert win.n_regions == 3 and win.n_own_windows == 1, (win.n_regions, win.n_own_windows)
            small: Any = win.cs.grids[2]                                    # the region under one tile: one window, the region itself
            assert small.tile_size < cfg.tile_size and abs(small.width * cfg.shrink - 1000) < cfg.shrink, (small.tile_size, small.width)
            assert [(c.row, c.col) for c in win.cs.candidates if c.region_index == 2] == [(0, 0)]
            seen: set = {c.region_index for c in win.cs.candidates}
            assert seen == {0, 1, 2}, f'{recipe}: windows on regions {seen}'
            side: int = cfg.window_px
            for c in win.cs.candidates:
                ox, oy = win.cs.origin_l0(c)
                r: TissueRegion = regions[c.region_index]
                assert r.x <= ox < r.x + max(r.w, side) and r.y <= oy < r.y + max(r.h, side), (recipe, c.region_index, ox, oy)

    def flush_last_window() -> None:
        cfg, win = made('ds8', 'regions')
        cols: List[int] = sorted({c.col for c in win.cs.candidates if c.region_index == 1})
        grid: Any = win.cs.grids[1]
        assert cols == [0, grid.grid_cols - cfg.cell_tiles], (cols, grid.grid_cols)      # the last window ends on the last whole tile
        assert {c.col for c in win.cs.candidates if c.region_index == 0} == {0}          # a region under a window is one window

    def bbox_has_windows_between() -> None:
        cfg, win = made('ds8', 'tissue-bbox')
        assert win.n_regions == 1
        n_between: int = 0
        for c in win.cs.candidates:
            ox, oy = win.cs.origin_l0(c)
            if not any(r.x <= ox < r.x + r.w and r.y <= oy < r.y + r.h for r in regions):
                n_between += 1
        assert n_between > 0, 'every window of tissue-bbox is on a region: the made-up slide tests nothing'
        _, again = made('ds8', 'regions')
        assert len(win.cs) != len(again.cs)

    def overlap_ids() -> None:
        # the parts strings of the overlap-0 recipes as they were before `overlap` existed: the ids of the entries already written hang on them
        assert FULLSCAN_RECIPES['ds8'].parts() == ['condition="full-scan-windows"', 'window_px=16384', 'shrink=8', 'tile_size=256', 'overlap=false',
                                                   'raw_topk=1000', 'min_tissue_cells=1', 'layout="regions"']
        assert FULLSCAN_RECIPES['ds4'].parts() == ['condition="full-scan-windows"', 'window_px=8192', 'shrink=4', 'tile_size=256', 'overlap=false',
                                                   'raw_topk=1000', 'min_tissue_cells=1', 'layout="regions"']
        assert FULLSCAN_RECIPES['ds8'].name == 'fullscan-regions-16384px-ds8' and FULLSCAN_RECIPES['ds4'].name == 'fullscan-regions-8192px-ds4'
        for base, ov in (('ds8', 'ds8-ov50'), ('ds4', 'ds4-ov50')):
            assert FULLSCAN_RECIPES[ov] == replace(FULLSCAN_RECIPES[base], overlap=0.5)
            parts: List[str] = FULLSCAN_RECIPES[ov].parts()
            assert 'overlap=0.5' in parts and 'overlap=false' not in parts, parts
            assert FULLSCAN_RECIPES[ov].id(seg_id, region_id) != FULLSCAN_RECIPES[base].id(seg_id, region_id)
        assert FULLSCAN_RECIPES['ds8-ov50'].id(seg_id, region_id).startswith('fullscan-regions-ov50-16384px-ds8-')
        assert FULLSCAN_RECIPES['ds4-ov50'].name == 'fullscan-regions-ov50-8192px-ds4'

    def overlap_invalid() -> None:
        bad: List[Dict[str, Any]] = [dict(overlap=0.25), dict(overlap=1.0), dict(overlap=-0.5), dict(window_px=2048, shrink=8, overlap=0.5)]   # last: one tile, no half
        for kw in bad:
            try:
                replace(FULLSCAN_RECIPES['ds8'], **kw)
            except ValueError:
                continue
            raise AssertionError(f'{kw} did not raise')

    def overlap_windows() -> None:
        n: int = 3
        cfg: FullScanWindows = FULLSCAN_RECIPES['ds4-ov50']
        side: int = cfg.window_px
        half: int = side // 2
        x0: int = 4096
        box: Tuple[int, int, int, int] = (x0, x0, n * side, n * side)                  # x, y, w, h: a box of n x n windows
        small: np.ndarray = np.zeros((slide_wh[1] // mask_ds, slide_wh[0] // mask_ds), dtype=bool)
        small[box[1] // mask_ds:(box[1] + box[3]) // mask_ds, box[0] // mask_ds:(box[0] + box[2]) // mask_ds] = True
        sm: SlideMask = SlideMask(mask=small, origin=(0, 0), span=slide_wh, mask_ds=float(mask_ds))
        one: Any = SimpleNamespace(patchable=lambda s: SimpleNamespace(tissue_regions=[TissueRegion(*box, 0)]))
        win: Windows = cfg.windows(sm, one, slide_wh, 0, float(cfg.shrink))
        origins: List[Tuple[float, float]] = [win.cs.origin_l0(c) for c in win.cs.candidates]
        xs: List[float] = sorted({o[0] for o in origins})
        ys: List[float] = sorted({o[1] for o in origins})
        assert len(win.cs) == (2 * n - 1) ** 2, len(win.cs)
        assert xs == [x0 + k * half for k in range(2 * n - 1)] and ys == xs, (xs, ys)    # starts half a window apart along both axes
        assert len(set(origins)) == len(origins)
        edge: int = half                                                               # away from the box edge: a margin of one stride
        step: int = 1024
        for px in range(x0 + edge, x0 + n * side - edge, step):
            for py in range(x0 + edge, x0 + n * side - edge, step):
                k: int = sum(ox <= px < ox + side and oy <= py < oy + side for ox, oy in origins)
                assert k >= 2, (px, py, k)

    print('FullScan window layouts')
    check('ids: tissue-bbox keeps the cached ids, regions are new', ids)
    check('overlap 0: ids and parts as before; overlap 0.5: its own ids', overlap_ids)
    check('overlap: only 0 and 0.5, a whole-tile step', overlap_invalid)
    check('overlap 0.5: starts half a window apart, (2n-1)^2 windows, covered twice', overlap_windows)
    check('regions: a window on every region, none outside', regions_cover)
    check('regions: a region under a window is one; the last window is flush', flush_last_window)
    check('tissue-bbox: windows between the regions', bbox_has_windows_between)

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def learned_checks() -> bool:
    """The learned methods' matchers (`aliked-lightglue`, `loftr`, built by `stage3_localization.recipe`, which runs
    `check_installed`) on a made-up texture: a 1200 x 1200 smooth noise
    texture is the crop; the photo (600 x 450) is sampled from it by a known similarity (scale 1, angle
    90 k + 3 degrees, a shift) and given to the matcher at rotation 90 k. For k = 0 and 1 the photo's centre
    must land within 3 px of where it was sampled, with at least 10 inliers of `fit_homography` (RANSAC, 5 px).
    Needs CUDA and the weights; without CUDA a line is printed and it passes."""
    if not torch.cuda.is_available():
        print('learned matchers: no cuda, skipped')
        return True
    device: torch.device = torch.device('cuda')
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    rng: np.random.Generator = np.random.default_rng(11)
    noise: np.ndarray = cv2.GaussianBlur(rng.normal(0.0, 1.0, (1200, 1200)).astype(np.float32), (0, 0), 3.0)
    grey: np.ndarray = np.clip(128.0 + 40.0 * noise / float(noise.std()), 0, 255).astype(np.uint8)
    crop: np.ndarray = np.dstack([grey, grey, grey])
    photo_w: int = 600
    photo_h: int = 450
    target: np.ndarray = np.array([640.0, 570.0])        # where the photo's centre is sampled from, on the crop
    angle: float = math.radians(3.0)
    R: np.ndarray = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])

    def solve(finder: Any, img: np.ndarray, rotation: int, centre_px: np.ndarray, box: np.ndarray, where: np.ndarray) -> Tuple[int, int, float]:
        # (pairs, inliers, px the image's centre lands off `where`) for one finder call of `img` given at `rotation` against `box`
        qf: Any = finder.query_features(img, rotation)
        src: np.ndarray
        dst: np.ndarray
        src, dst, _cost = finder.match(qf, box)
        if len(src) < 4:
            return len(src), 0, float('inf')
        H: Optional[np.ndarray]
        mask: Optional[np.ndarray]
        H, mask = fit_homography(src, dst, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            return len(src), 0, float('inf')
        got: np.ndarray = cv2.perspectiveTransform(np.float32([[centre_px]]), H).reshape(2)
        return len(src), int(mask.reshape(-1).astype(bool).sum()), float(np.hypot(*(got - where)))

    def finds_the_place(head: str, k: int) -> None:
        # the turned photo (what the matcher sees, rotate_query(photo, 90 k)) is the upright view; the photo is its turn back. The case is built from the finder's declared
        # input (`same_size`, `side_multiple`): a finder that takes a pair of one size gets a square photo and a square box of the largest side near 560 that is a multiple
        # of `side_multiple`, the box cut around the target; every other head the 600 x 450 photo against the whole crop
        cfg: PointLocalizerConfig = stage3_localization.recipe(f'{head}:ransac-ncc-stop')[2]
        finder: Any = PointLocalizer(cfg, device).finder         # the constructor runs check_installed: pins and weights are checked too
        box: np.ndarray = crop
        where: np.ndarray = target
        pw: int = photo_w
        ph: int = photo_h
        if finder.same_size:
            pw = ph = finder.side_multiple * (560 // finder.side_multiple)
            ox: int = int(round(target[0] - pw / 2.0))
            oy: int = int(round(target[1] - ph / 2.0))
            box = np.ascontiguousarray(crop[oy:oy + ph, ox:ox + pw])
            where = np.array([target[0] - ox, target[1] - oy])
        view_w: int = pw if k % 2 == 0 else ph
        view_h: int = ph if k % 2 == 0 else pw
        centre: np.ndarray = np.array([(view_w - 1) / 2.0, (view_h - 1) / 2.0])
        M: np.ndarray = np.hstack([R, (where - R @ centre).reshape(2, 1)])     # view px -> box px
        view: np.ndarray = cv2.warpAffine(box, M, (view_w, view_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        photo: np.ndarray = np.ascontiguousarray(np.rot90(view, k=-k))
        assert photo.shape[:2] == (ph, pw), f'the photo is {photo.shape[:2]}'
        n_pairs: int
        n_in: int
        err: float
        n_pairs, n_in, err = solve(finder, photo, 90 * k, np.array([(pw - 1) / 2.0, (ph - 1) / 2.0], np.float32), box, where)
        path: str = ('the photo turned by the candidate rotation (rotates)' if finder.rotates
                     else 'the photo as given (the extractor orients)')
        # DIAGNOSTIC, not a recipe: the same finder on the upright view at rotation 0, i.e. no turn left for it to handle; if this is as
        # far off as the line above, the error is the method's precision on this texture, not the rotation wiring
        d_pairs: int
        d_in: int
        d_err: float
        d_pairs, d_in, d_err = solve(finder, view, 0, centre.astype(np.float32), box, where)
        print(f'    {head} rot {90 * k}: {path}: pairs {n_pairs}, inliers {n_in}, centre {err:.2f} px off | '
              f'upright view, rotation 0: pairs {d_pairs}, inliers {d_in}, centre {d_err:.2f} px off')
        assert n_pairs >= 4, f'{n_pairs} pairs'
        assert err < 3.0, f'the centre landed {err:.2f} px off'
        assert n_in >= 10, f'{n_in} inliers of {n_pairs} pairs'

    def dual_softmax_is_the_repos() -> None:
        # the pairs of `DualSoftmaxMatcher` are those of the DeDoDe repo's own code (the function of utils.py and the class of
        # matchers/dual_softmax_matcher.py, taken out of their files by ast: the files import packages this env does not have),
        # on random descriptors, with the demo's values
        import ast
        from locascope.core.stage3_localization.PhaseKornia import (DEDODE_DUAL_SOFTMAX_FILES, DualSoftmaxMatcher,
                                                                    DualSoftmaxMatcherConfig)
        from locascope.core.stage3_localization.PointMatching import Features
        utils_path: str = [p for p in DEDODE_DUAL_SOFTMAX_FILES if p.endswith('/utils.py')][0]
        matcher_path: str = [p for p in DEDODE_DUAL_SOFTMAX_FILES if p.endswith('dual_softmax_matcher.py')][0]
        wanted: List[Tuple[str, str]] = [(utils_path, 'dual_softmax_matcher'), (matcher_path, 'DualSoftMaxMatcher')]
        nodes: List[ast.stmt] = []
        path: str
        name: str
        for path, name in wanted:
            tree: ast.Module = ast.parse(open(path).read())
            nodes.append([n for n in tree.body if getattr(n, 'name', None) == name][0])
        ns: Dict[str, Any] = {'torch': torch, 'nn': torch.nn, 'to_pixel_coords': None, 'to_normalized_coords': None}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'DeDoDe-reference', 'exec'), ns)
        ref: Any = ns['DualSoftMaxMatcher']()
        gen: torch.Generator = torch.Generator().manual_seed(5)
        cfg: DualSoftmaxMatcherConfig = DualSoftmaxMatcherConfig()
        assert (cfg.inv_temperature, cfg.threshold, cfg.normalize) == (20.0, 0.01, True), cfg
        n_checked: int = 0
        for n_q, n_c in ((300, 900), (1000, 700)):
            dq: torch.Tensor = torch.randn(n_q, 64, generator=gen)
            dc: torch.Tensor = torch.cat([dq[:n_q // 2] + 0.2 * torch.randn(n_q // 2, 64, generator=gen),
                                          torch.randn(n_c - n_q // 2, 64, generator=gen)])
            kq: torch.Tensor = torch.arange(n_q, dtype=torch.float32)[None, :, None].repeat(1, 1, 2)
            kc: torch.Tensor = torch.arange(n_c, dtype=torch.float32)[None, :, None].repeat(1, 1, 2)
            match_q: torch.Tensor
            match_c: torch.Tensor
            match_q, match_c, _batch = ref.match(kq, dq[None], kc, dc[None], normalize=True, inv_temp=20, threshold=0.01)
            # the keypoints given are their own index, so the repo's matched keypoints are the index pairs
            ref_pairs: set = set(zip(match_q[:, 0].long().tolist(), match_c[:, 0].long().tolist()))
            idx: np.ndarray
            cost: np.ndarray
            idx, cost = DualSoftmaxMatcher(cfg).match(
                Features(points=np.zeros((n_q, 2), np.float32), desc=dq, size=(1, 1), px=1, extra={}),
                Features(points=np.zeros((n_c, 2), np.float32), desc=dc, size=(1, 1), px=1, extra={}))
            got: set = set(map(tuple, idx.tolist()))
            assert got == ref_pairs and len(got) > 50, (len(got), len(ref_pairs))
            assert ((cost >= 0.0) & (cost <= 1.0)).all()
            n_checked += len(got)
        print(f'    dual-softmax: {n_checked} pairs equal the repo\'s')

    check('dual-softmax pairs equal the DeDoDe repo\'s', dual_softmax_is_the_repos)

    def dedode_crops_never_pads() -> None:
        # DeDoDe's input is cropped (right / bottom) to a multiple of 14: its `px` is never more than the input, and every keypoint lies
        # inside the cropped image (origin top-left, so also inside the input)
        from locascope.core.stage3_localization.PhaseKornia import DEDODE_PATCH, DedodeExtractor, DedodeExtractorConfig
        extractor: DedodeExtractor = DedodeExtractor(DedodeExtractorConfig(descriptor='B-upright'), device)
        h: int
        w: int
        for h, w in ((450, 600), (449, 601), (448, 602)):
            img: np.ndarray = np.ascontiguousarray(crop[:h, :w])
            feats: Any = extractor.extract(img)
            h14: int = h // DEDODE_PATCH * DEDODE_PATCH
            w14: int = w // DEDODE_PATCH * DEDODE_PATCH
            assert feats.px == h14 * w14 <= h * w, (feats.px, h14, w14, h, w)
            assert feats.size == (h, w), feats.size
            assert len(feats.points) > 0
            x: np.ndarray = feats.points[:, 0]
            y: np.ndarray = feats.points[:, 1]
            assert bool((x >= -0.5).all() and (x <= w14 - 0.5).all() and (y >= -0.5).all() and (y <= h14 - 0.5).all()), \
                (float(x.min()), float(x.max()), float(y.min()), float(y.max()), w14, h14)

    check('dedode crops to a multiple of 14 (never larger than the input; keypoints inside the crop)', dedode_crops_never_pads)

    def keynet_features_carry_scores() -> None:
        # the detector's responses ride along in `extra['scores']`, one per keypoint, next to the LAFs (a tool that keeps the best n of several images needs them)
        from locascope.core.stage3_localization.PhaseKornia import KeynetAffnetHardnetExtractor, KeynetAffnetHardnetExtractorConfig
        extractor: KeynetAffnetHardnetExtractor = KeynetAffnetHardnetExtractor(KeynetAffnetHardnetExtractorConfig(), device)
        feats: Any = extractor.extract(np.ascontiguousarray(crop[:450, :600]))
        scores: np.ndarray = np.asarray(feats.extra['scores'])
        assert len(feats.points) > 0 and scores.shape == (len(feats.points),), (len(feats.points), scores.shape)
        assert feats.extra['lafs'].shape[1] == len(feats.points), (tuple(feats.extra['lafs'].shape), len(feats.points))

    check('keynet features carry one score per keypoint', keynet_features_carry_scores)

    def loftr_crops_never_resizes() -> None:
        # LoFTR gets the original size cropped (right / bottom) to a multiple of 8: px_q / px_c are w8 * h8, never more than the image
        cfg: PointLocalizerConfig = stage3_localization.recipe('loftr:ransac-ncc-stop')[2]
        finder: Any = PointLocalizer(cfg, device).finder
        wq: int
        hq: int
        wc: int
        hc: int
        for wq, hq, wc, hc in ((603, 451, 1005, 807), (600, 448, 1000, 800)):
            timing: Dict[str, float] = {}
            qf: Any = finder.query_features(np.ascontiguousarray(crop[:hq, :wq]), 0)
            finder.match(qf, np.ascontiguousarray(crop[:hc, :wc]), timing)
            want_q: int = (wq // 8 * 8) * (hq // 8 * 8)
            want_c: int = (wc // 8 * 8) * (hc // 8 * 8)
            assert timing['px_q'] == want_q <= wq * hq, (timing['px_q'], want_q, wq * hq)
            assert timing['px_c'] == want_c <= wc * hc, (timing['px_c'], want_c, wc * hc)

    check('loftr crops to a multiple of 8 (px == w8 * h8 <= w * h, no resize)', loftr_crops_never_resizes)

    def loftr_builtin_scales_to_840() -> None:
        # `loftr-builtin` is the original way (pseudo ground truth only): the crop's long side at most 840, the photo scaled with it, each side
        # rounded to a multiple of 8, the points back in the input's own px; `loftr` (side 0) stays the no-resize one with another id
        cfg: PointLocalizerConfig = stage3_localization.recipe('loftr-builtin:ransac-ncc-stop')[2]
        plain: PointLocalizerConfig = stage3_localization.recipe('loftr:ransac-ncc-stop')[2]
        assert cfg.finder.side == 840 and plain.finder.side == 0, (cfg.finder.side, plain.finder.side)
        assert cfg.identity_id() != plain.identity_id(), 'the recipes must have different ids'
        finder: Any = PointLocalizer(cfg, device).finder
        wq: int = 603
        hq: int = 451
        wc: int = 1005
        hc: int = 807
        f: float = min(1.0, 840 / max(wc, hc))
        timing: Dict[str, float] = {}
        qf: Any = finder.query_features(np.ascontiguousarray(crop[:hq, :wq]), 0)
        src: np.ndarray
        dst: np.ndarray
        src, dst, _cost = finder.match(qf, np.ascontiguousarray(crop[:hc, :wc]), timing)
        want_q: int = max(8, int(round(wq * f)) // 8 * 8) * max(8, int(round(hq * f)) // 8 * 8)
        want_c: int = max(8, int(round(wc * f)) // 8 * 8) * max(8, int(round(hc * f)) // 8 * 8)
        assert timing['px_q'] == want_q and timing['px_c'] == want_c <= 840 * 840, (timing['px_q'], want_q, timing['px_c'], want_c)
        assert len(src) > 0 and bool((src[:, 0] > -1).all() and (src[:, 0] < wq).all() and (dst[:, 0] < wc).all() and (dst[:, 1] < hc).all()), \
            'the points must be in the input\'s own px'

    check('loftr-builtin scales the crop to a long side of 840 (side 0 is loftr)', loftr_builtin_scales_to_840)

    def roma_native_size() -> None:
        # `roma`: the images at their own size, coarse only, the pair of ONE size (zero padding breaks the coarse match): a shifted view found at 560 (both
        # rotations) and at 1120; a pair of two sizes is refused (nothing is padded); a size that is no multiple of 14 is refused
        finder: Any = PointLocalizer(stage3_localization.recipe('roma:ransac-ncc-stop')[2], device).finder
        shift: Tuple[int, int] = (56, 42)

        def centre_off(src: np.ndarray, dst: np.ndarray, photo: np.ndarray, want: np.ndarray) -> Tuple[float, int]:
            H: Optional[np.ndarray]
            mask: Optional[np.ndarray]
            H, mask = fit_homography(src, dst, cv2.RANSAC, 5.0)
            assert H is not None and mask is not None, 'no fit'
            centre: np.ndarray = np.float32([[[(photo.shape[1] - 1) / 2.0, (photo.shape[0] - 1) / 2.0]]])
            got: np.ndarray = cv2.perspectiveTransform(centre, H).reshape(2)
            return float(np.hypot(*(got - want))), int(mask.reshape(-1).astype(bool).sum())

        side: int
        k: int
        ks: Tuple[int, ...]
        src: np.ndarray
        dst: np.ndarray
        for side, ks in ((560, (0, 1)), (1120, (0,))):
            box: np.ndarray = np.ascontiguousarray(crop[:side, :side])
            view: np.ndarray = np.ascontiguousarray(crop[shift[1]:shift[1] + side, shift[0]:shift[0] + side])
            for k in ks:
                photo: np.ndarray = np.ascontiguousarray(np.rot90(view, k=-k))
                timing: Dict[str, float] = {}
                src, dst, _cost = finder.match(finder.query_features(photo, 90 * k), box, timing)
                assert timing['px_q'] == timing['px_c'] == side * side and 'roma_pad_px' not in timing, timing
                err, inliers = centre_off(src, dst, photo, np.array([(side - 1) / 2.0 + shift[0], (side - 1) / 2.0 + shift[1]]))
                print(f'    roma native {side} x {side} rot {90 * k}: pairs {len(src)}, inliers {inliers}, centre {err:.2f} px off')
                assert err < 3.0 and inliers >= 10, (side, k, err, inliers)
        for photo_bad, box_bad in ((crop[:448, :560], crop[:1120, :1120]),            # two sizes, both multiples of 14: refused, not padded
                                   (crop[:450, :600], crop[:450, :600])):             # one size, no multiple of 14: refused
            refused: bool = False
            try:
                finder.match(finder.query_features(np.ascontiguousarray(photo_bad), 0), np.ascontiguousarray(box_bad))
            except ValueError:
                refused = True
            assert refused, f'{photo_bad.shape} against {box_bad.shape} must be refused'

    check('roma native: a pair of one size (560 both rotations, 1120), centre found; two sizes and non-14 sides refused', roma_native_size)

    def roma_builtin_resizes() -> None:
        # `roma-builtin`: RoMa's own way (PIL, coarse 560, upsample 864): px is the upsample square, the points are in the images' own px
        finder: Any = PointLocalizer(stage3_localization.recipe('roma-builtin:ransac-ncc-stop')[2], device).finder
        assert (finder.cfg.coarse_res, finder.cfg.upsample_res) == (560, 864), finder.cfg
        timing: Dict[str, float] = {}
        qf: Any = finder.query_features(np.ascontiguousarray(crop[:450, :600]), 0)
        src: np.ndarray
        dst: np.ndarray
        src, dst, _cost = finder.match(qf, np.ascontiguousarray(crop), timing)
        assert timing['px_q'] == timing['px_c'] == 864 * 864, timing
        assert len(src) > 0 and bool((src[:, 0] > -1).all() and (src[:, 0] < 600).all() and (src[:, 1] < 450).all()
                                     and (dst[:, 0] < 1200).all() and (dst[:, 1] < 1200).all()), 'the points must be in the images\' own px'

    check('roma-builtin resizes as RoMa does (px 864 x 864, points in the images\' own px)', roma_builtin_resizes)

    print('every head of the grammar on a known similarity')
    head: str
    for head in [*EXTRACTOR_RECIPES, *JOINT_RECIPES]:
        for k in (0, 1, 2, 3):
            check(f'{head}, rotation {90 * k}: the centre is found',
                  lambda h=head, kk=k: finds_the_place(h, kk))

    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def clock_checks() -> bool:
    """`PhaseClock`, the one owner of a phase's time: with `timing` None it never calls `torch.cuda.synchronize` (the production path pays for no
    clock); with a dict it syncs on entry and exit and adds the span's seconds; and the sift finder's `crop_sift` and `match` are both above 0.
    `synchronize` is counted by a stand-in, so the first two need no GPU."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append((name, True))
            print(f'  ok    {name}')
        except Exception as exc:                                     # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {exc}')

    calls: List[int] = []
    real_sync: Callable[..., Any] = torch.cuda.synchronize

    def counted(*a: Any, **k: Any) -> None:
        calls.append(1)

    def silent_without_timing() -> None:
        calls.clear()
        with PhaseClock(None, torch.device('cuda')).span('x'):
            pass
        assert not calls, f'{len(calls)} synchronize calls with timing None'

    def syncs_and_adds_with_timing() -> None:
        calls.clear()
        timing: Dict[str, float] = {}
        for _ in range(2):
            with PhaseClock(timing, torch.device('cuda')).span('x'):
                time.sleep(0.002)
        assert len(calls) == 4, f'{len(calls)} synchronize calls for two spans'
        assert timing['x'] >= 0.004, timing

    def finder_times_both_phases() -> None:
        scene: Dict[str, Any] = equal_scene()
        finder: Any = PointLocalizer(stage3_localization.recipe('sift:ransac-ratio')[2], None).finder
        qf: Any = finder.query_features(scene['photo'], 0)
        timing: Dict[str, float] = {}
        finder.match(qf, scene['crop'], timing)
        assert timing['crop_sift'] > 0 and timing['match'] > 0, timing

    torch.cuda.synchronize = counted
    try:
        print('PhaseClock')
        check('timing None: no synchronize', silent_without_timing)
        check('a timing dict: two synchronize per span, seconds added', syncs_and_adds_with_timing)
    finally:
        torch.cuda.synchronize = real_sync
    check('the sift finder times crop_sift and match', finder_times_both_phases)
    failed: List[str] = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
    return not failed


def equal_scene() -> Dict[str, Any]:
    """A made-up slide (smooth noise), the crop read from it at (100, 100), and a 600 x 450 photo sampled from it by a known similarity
    (scale 1, 3 degrees), with `M`: photo px -> crop px."""
    rng: np.random.Generator = np.random.default_rng(11)
    noise: np.ndarray = cv2.GaussianBlur(rng.normal(0.0, 1.0, (1200, 1200)).astype(np.float32), (0, 0), 3.0)
    grey: np.ndarray = np.clip(128.0 + 40.0 * noise / float(noise.std()), 0, 255).astype(np.uint8)
    slide: np.ndarray = np.ascontiguousarray(np.dstack([grey, grey, grey]))
    angle: float = math.radians(3.0)
    R: np.ndarray = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    centre: np.ndarray = np.array([299.5, 224.5])
    M: np.ndarray = np.hstack([R, (np.array([640.0, 570.0]) - R @ centre).reshape(2, 1)])        # photo px -> slide px
    photo: np.ndarray = cv2.warpAffine(slide, M, (600, 450), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    crop: np.ndarray = np.ascontiguousarray(slide[100:1100, 100:1100])
    return dict(slide=slide, photo=np.ascontiguousarray(photo), crop=crop, origin=(100, 100))


def check_stage3_matcher(wsi, query_qc, cs, args, device, gpu_result) -> bool:
    """The GPU matcher is OpenCV's matcher, on this very candidate and not only
    on made-up descriptors: the same query and crop matched both ways must give
    the same number of matches, the same inliers and the same place. Skipped on
    a machine with no CUDA. The made-up descriptors (`matcher_checks`, 7 cases
    with CUDA) are run first."""
    ok: bool = matcher_checks()
    if device.type != 'cuda':
        print('  (no cuda: the real candidate is matched with OpenCV only)')
        return ok
    cv_result = run_stage3(wsi, query_qc, cs, args, None)
    same: bool = (cv_result.match_count == gpu_result.match_count
                  and cv_result.inlier_count == gpu_result.inlier_count
                  and cv_result.success == gpu_result.success
                  and abs(cv_result.center_x0 - gpu_result.center_x0) < 1e-3
                  and abs(cv_result.center_y0 - gpu_result.center_y0) < 1e-3)
    print(f'  OpenCV  matches={cv_result.match_count}  inliers={cv_result.inlier_count}  '
          f'centre=({cv_result.center_x0:.2f}, {cv_result.center_y0:.2f})')
    print(f'  GPU     matches={gpu_result.match_count}  inliers={gpu_result.inlier_count}  '
          f'centre=({gpu_result.center_x0:.2f}, {gpu_result.center_y0:.2f})')
    print(f'  [{"ok" if same else "FAIL"}] the GPU matcher and OpenCV agree on this candidate')
    return ok and same


def check_stage3_coarsen(wsi, query_qc, cs, args, device, base_result) -> bool:
    """The fit made at `coarsen` 1, 2 and 4 times the candidate's ds (the photo not shrunk) on this very candidate: all three succeed, the centres of x2 and
    x4 are within 8 level-0 px of x1's, the result's ds is `cs.ds * coarsen`, the crop's level-0 box is the same size (to the rounding of a crop's pixel
    size), and coarsen 1 is the stage as it was: its row is `base_result`'s, column for column."""
    ok: bool = True
    results: dict = {}
    for c in (1, 2, 4):
        localizer = PointLocalizer(stage3_cfg('sift:ransac-ratio', args, coarsen=c), device).build(wsi)
        results[c] = localizer.localize_one(query_qc, cs)
        r = results[c]
        print(f'  x{c}  success={r.success}  matches={r.match_count}  inliers={r.inlier_count}  centre=({r.center_x0:.2f}, {r.center_y0:.2f})  '
              f'ds={r.ds:g}  crop={r.crop_l0[2]:.0f}x{r.crop_l0[3]:.0f}')
        good: bool = bool(r.success) and abs(float(r.ds) - float(cs.ds) * c) < 1e-9
        for k in (2, 4):
            if c == k:
                good = good and math.hypot(r.center_x0 - results[1].center_x0, r.center_y0 - results[1].center_y0) <= 8.0
        good = good and abs(r.crop_l0[2] - results[1].crop_l0[2]) <= c * float(cs.ds) and abs(r.crop_l0[3] - results[1].crop_l0[3]) <= c * float(cs.ds)
        print(f'  [{"ok" if good else "FAIL"}] coarsen {c}')
        ok &= good
    same: bool = repr(results[1].row()) == repr(base_result.row())
    print(f'  [{"ok" if same else "FAIL"}] coarsen 1 is the row the stage gave without it')
    return ok and same


def check_stage3_box(wsi, query_qc, cs: CandidateSet, args, device) -> bool:
    """A `BoxCandidate` holding the best window (a window's length on each side, as far as its region allows) read by stage 3 as a window is, at coarsen 1
    and 2 (`sift:magsac-ncc-stop`): both succeed, the centres are within 8 level-0 px of the window's own answer, and the crop's level-0 box is the box
    plus the padding on each side, clipped to the region."""
    best = cs.best
    grid = cs.grids[best.region_index]
    tile: int = int(grid.tile_size)
    rows, cols = cs.window_tiles(best, query_qc)
    lx, ly = cs.window_local(best)
    snap: Tuple[int, int, int, int] = snapped((lx - cols * tile, ly - rows * tile, lx + 2 * cols * tile, ly + 2 * rows * tile), tile,
                                              (int(grid.grid_rows), int(grid.grid_cols)))
    box: BoxCandidate = BoxCandidate(best.region_index, 'main', snap[0], snap[1], best.rotation, best.score,
                                     span=(snap[2] - snap[0], snap[3] - snap[1]), members=3, rotations=(best.rotation,))
    box_cs: CandidateSet = replace(cs, candidates=(box,))
    bx, by = box_cs.window_local(box)
    pad: int = int(args.padding) * tile
    want_w: float = (min(int(grid.width), bx + box.span[1] * tile + pad) - max(0, bx - pad)) * float(cs.ds)
    want_h: float = (min(int(grid.height), by + box.span[0] * tile + pad) - max(0, by - pad)) * float(cs.ds)
    print(f'  window {rows}x{cols} tiles, box {box.span[0]}x{box.span[1]} tiles, crop expected {want_w:.0f}x{want_h:.0f} level-0 px')
    ok: bool = box.span[0] >= rows and box.span[1] >= cols
    recipe = replace(stage3_localization.recipe('sift:magsac-ncc-stop')[2], padding=args.padding)
    window_result = PointLocalizer(recipe, device).build(wsi).localize_one(query_qc, replace(cs, candidates=(best,)))
    for c in (1, 2):
        r = PointLocalizer(replace(recipe, coarsen=c), device).build(wsi).localize_one(query_qc, box_cs)
        good: bool = (bool(r.success) and math.hypot(r.center_x0 - window_result.center_x0, r.center_y0 - window_result.center_y0) <= 8.0
                      and abs(r.crop_l0[2] - want_w) <= c * float(cs.ds) and abs(r.crop_l0[3] - want_h) <= c * float(cs.ds))
        print(f'  x{c}  success={r.success}  centre=({r.center_x0:.2f}, {r.center_y0:.2f})  crop={r.crop_l0[2]:.0f}x{r.crop_l0[3]:.0f}')
        print(f'  [{"ok" if good else "FAIL"}] a box read at coarsen {c}')
        ok &= good
    return ok


def check_stage3_cascade_list(wsi, query_qc, cs: CandidateSet, args, device) -> bool:
    """`cascade-list:nms-x4-seed-x2-sift-magsac-ncc-stop` (`LocalizerCascadeList`) against the single-pass arms it is made of. (a) `merged_candidates` is what
    `RetrieverMergeBoxes.run_candidates` makes, for the three Merge recipes. (b) The run is pass 1's checks (`PointLocalizer` at x4 on the `nms` list, 100
    boxes) and, only when pass 1 found nothing, pass 2's (x2, the `seed` list): same candidates, centres and confidences; `rank` runs from 0 without a gap,
    `pass_rank` restarts at 1 in pass 2. (c) With pass 1 forced not to find (`min_confidence=2.0`) both passes' rows are there. (d) Every row has `list_pass`,
    `list_name`, `pass_rank`, `merge_s`, `pass_s` and the box columns; `merge_s` is above 0 and within `pass_s`; `pair_rows` carry the run's rank."""
    ok: bool = True
    for k, mcfg in MERGE_RECIPES.items():
        by_function: CandidateSet = merged_candidates(cs, query_qc, mcfg)
        by_phase: CandidateSet = RetrieverMergeBoxes(mcfg, device).run_candidates(RetrievalOutput(candidates=cs), query_qc).candidates
        same: bool = by_function.candidates == by_phase.candidates and len(by_function) > 0
        print(f'  [{"ok" if same else "FAIL"}] merged_candidates == run_candidates ({k}: {len(by_function)} boxes of {len(cs)} windows)')
        ok &= same

    base: LocalizerCascadeListConfig = CASCADE_LIST_RECIPES['nms-x4-seed-x2-sift-magsac-ncc-stop']

    def tuned(p: CascadePass) -> CascadePass:
        return replace(p, localizer=replace(p.localizer, fitter=replace(p.localizer.fitter, min_inliers=args.min_inliers), padding=args.padding))

    def run(cfg: LocalizerCascadeListConfig) -> List[Any]:
        return list(LocalizerCascadeList(cfg, device).build(wsi).localize(query_qc, cs, cfg.topk))

    def single(p: CascadePass) -> List[Any]:
        boxes: CandidateSet = merged_candidates(cs, query_qc, p.merge)
        return list(PointLocalizer(p.localizer, device).build(wsi).localize(query_qc, boxes, int(p.localizer.topk)))

    def alike(r: Any, e: Any) -> bool:
        both_nan: bool = math.isnan(r.confidence) and math.isnan(e.confidence)
        return (r.candidate == e.candidate and r.center_x0 == e.center_x0 and r.center_y0 == e.center_y0
                and (both_nan or r.confidence == e.confidence))

    def matches(got: List[Any], expected: List[Any], first_pass: int) -> bool:
        return (len(got) == len(expected) and all(alike(g.inner, e) and g.list_pass == first_pass for g, e in zip(got, expected)))

    cfg: LocalizerCascadeListConfig = replace(base, first=tuned(base.first), second=tuned(base.second))
    got: List[Any] = run(cfg)
    exp1: List[Any] = single(cfg.first)
    n1: int = sum(1 for r in got if r.list_pass == 1)
    found1: bool = any(cfg.first.localizer.stops_at(r.localized, r.confidence) for r in exp1)
    ok_1: bool = matches(got[:n1], exp1, 1)
    ok_2: bool = True
    if found1:
        ok_2 = len(got) == n1
    else:
        exp2: List[Any] = single(cfg.second)
        ok_2 = matches(got[n1:], exp2, 2) and all(g.inner.rank + 1 == g.row()['pass_rank'] for g in got[n1:])
        ok_2 &= bool(got[n1:]) and got[n1].row()['pass_rank'] == 1
    ranks_ok: bool = [r.rank for r in got] == list(range(len(got)))
    print(f'  pass 1 {"found" if found1 else "did not find"}: {n1} checks of pass 1, {len(got) - n1} of pass 2')
    print(f'  [{"ok" if ok_1 and ok_2 else "FAIL"}] the rows are the single-pass arms\' rows')
    print(f'  [{"ok" if ranks_ok else "FAIL"}] rank runs from 0 without a gap')
    ok &= ok_1 and ok_2 and ranks_ok

    forced: LocalizerCascadeListConfig = replace(cfg, first=replace(cfg.first, localizer=replace(cfg.first.localizer, confirmer=replace(cfg.first.localizer.confirmer, min_confidence=2.0))))
    both: List[Any] = run(forced)
    m1: int = sum(1 for r in both if r.list_pass == 1)
    exp_a: List[Any] = single(forced.first)
    exp_b: List[Any] = single(forced.second)
    forced_ok: bool = (m1 == len(exp_a) and matches(both[:m1], exp_a, 1) and len(both) >= m1
                       and all(g.list_pass == 2 for g in both[m1:]) and len(both) - m1 == len(exp_b)
                       and all(alike(g.inner, e) for g, e in zip(both[m1:], exp_b)) and [r.rank for r in both] == list(range(len(both)))
                       and (not exp_b or both[m1].row()['pass_rank'] == 1))
    print(f'  forced: {m1} checks of pass 1, {len(both) - m1} of pass 2')
    print(f'  [{"ok" if forced_ok else "FAIL"}] with pass 1 forced not to find, pass 2 follows it and its rows are the single arm\'s')
    ok &= forced_ok

    want: Tuple[str, ...] = ('list_pass', 'list_name', 'pass_rank', 'merge_s', 'pass_s', 'span_rows', 'span_cols', 'members', 'rotations')
    cols_ok: bool = bool(both) and all(all(c in r.row() for c in want) for r in both)
    time_ok: bool = bool(both) and all(0.0 < r.merge_s <= r.pass_s for r in both)
    pairs_ok: bool = all(all(p['rank'] == r.rank + 1 for p in r.pair_rows()) for r in both)
    print(f'  [{"ok" if cols_ok else "FAIL"}] the row has the cascade-list and box columns')
    print(f'  [{"ok" if time_ok else "FAIL"}] merge_s is above 0 and within pass_s')
    print(f'  [{"ok" if pairs_ok else "FAIL"}] pair_rows carry the run\'s rank')
    return ok and cols_ok and time_ok and pairs_ok


def check_stage3_check_cost(wsi, query_qc, cs: CandidateSet, args, device) -> bool:
    """What each candidate's check cost (`CheckRecord`): the first 3 candidates, one worker, so the checks run one after the other. Every result carries
    the columns `BenchCommon.run_stage3` appends after `t_s` (check_s, read_px, match_px_q, match_px_c, coarsen, read_s, feat_s, match_s, fit_s, refine_s,
    conf_s), check_s is above 0, the pixel counts are above 0, coarsen is the recipe's, and the checks' check_s add up to no more than the wall time of the
    call (plus 50 ms of slack)."""
    want: List[str] = ['check_s', 'read_px', 'match_px_q', 'match_px_c', 'coarsen',
                       'read_s', 'feat_s', 'match_s', 'fit_s', 'refine_s', 'conf_s']
    recipe = stage3_cfg('sift:ransac-ratio', args, workers=1, coarsen=2)
    localizer = PointLocalizer(recipe, device).build(wsi)
    t0: float = time.perf_counter()
    results = localizer.localize(query_qc, cs, 3)
    wall: float = time.perf_counter() - t0
    rows: List[Dict[str, Any]] = [r.check_row() for r in results]
    total: float = sum(float(r['check_s']) for r in rows)
    has_columns: bool = bool(rows) and all(list(r) == want for r in rows)
    positive: bool = bool(rows) and all(r['check_s'] > 0 and r['read_px'] > 0 and r['match_px_q'] > 0 and r['match_px_c'] > 0 and r['coarsen'] == 2
                                        for r in rows)
    within: bool = total <= wall + 0.05
    print(f'  {len(rows)} checks  sum(check_s)={total:.3f}s  wall={wall:.3f}s  first row: {rows[0] if rows else None}')
    print(f'  [{"ok" if has_columns else "FAIL"}] the columns, in order, on every result')
    print(f'  [{"ok" if positive else "FAIL"}] check_s and the pixel counts are above 0, coarsen is 2')
    print(f'  [{"ok" if within else "FAIL"}] sum of check_s is at most the wall time')
    return has_columns and positive and within


def dist_um(x, y, args, base_mpp) -> float:
    return math.sqrt((x - args.x) ** 2 + (y - args.y) ** 2) * base_mpp


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stages', type=parse_stages, default=(1, 2, 3))
    ap.add_argument('--only', choices=['matcher', 'stop', 'fit', 'ecc', 'rot', 'learned', 'fullscan', 'clock'], default=None,
                    help='run one slide-free check and stop: `matcher`, stage 3\'s ratio matcher against '
                         'OpenCV\'s on made-up descriptors; `stop`, its verification order and its answer '
                         'on made-up results; `fit`, its estimator x warp fits on made-up pairs; '
                         '`ecc`, its ECC refinement on a made-up texture; '
                         '`rot`, unrotate_points against np.rot90; `learned`, the ALIKED + LightGlue and '
                         'LoFTR matchers on a known similarity (CUDA and weights); '
                         '`fullscan`, FullScan\'s window layouts on a made-up slide')
    # The slide comes from a virtual dataset whose masks are already cached, and
    # the query from a TileSampler draw on it -- the way Stage1MppBench picks
    # both -- so the test segments nothing and its ground truth is a placed FoV.
    ap.add_argument('--dataset', default=None,
                    help='an AccessDatasets id (registered or @<name>): needed by a --stages run. Its slides\' masks are read from '
                         '--mask-cache-job, segmented when missing')
    ap.add_argument('--slide', default=None,
                    help='a name in --dataset; default: one picked by --pick-seed')
    ap.add_argument('--rung', type=float, default=1.0,
                    help='the ds the FoV is drawn at. Its mpp is the ground '
                         'truth, and the STAGE-1 SUBSTITUTE when --stages '
                         'starts at 2 -- see this module\'s docstring')
    ap.add_argument('--pick-seed', type=int, default=0,
                    help='which slide (when --slide is not given) and which FoV')
    ap.add_argument('--mask-cache-job', default='Masks',
                    help='whose mask cache is read')
    ap.add_argument('--draw-cache-job', default='Stage1MppBench',
                    help="whose cache the FoV draw is read from; "
                         'Stage1MppBench\'s, which this test shares')
    ap.add_argument('--sensor', type=int, nargs=2,
                    default=list(REAL_PHOTO_SENSOR), metavar=('W', 'H'))
    ap.add_argument('--tile',    type=int,   default=256)
    ap.add_argument('--overlap', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--filter', action=argparse.BooleanOptionalAction, default=True,
                    help="the recipe's region prep (filtered + merged); "
                         '--no-filter hands the stages the raw components')
    add_mask_args(ap, default='hest')
    ap.add_argument('--batch',   type=int,   default=1024)
    ap.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16',
                    help='stage 2 encoder precision; fp16 is the production setting')
    ap.add_argument('--encoder', default='gigapath', choices=encoder_names())
    ap.add_argument('--head',    default='')
    ap.add_argument('--samples', type=int, default=40, help='stage 1: reference tiles per level')
    ap.add_argument('--k',       type=int, default=5,  help='stage 1: KNN neighbours')
    ap.add_argument('--seed',    type=int, default=42,
                    help="stage 1's reference bank, and the FoV draw (Stage1MppBench's --seed)")
    ap.add_argument('--padding', type=int, default=2,  help='stage 3: tiles of context around the match')
    ap.add_argument('--min-inliers', type=int, default=10)
    ap.add_argument('--check-sims', action='store_true',
                    help='stage 2: its maps against the frozen reference '
                         'path and against a feature-cache read (check_sims)')
    args = ap.parse_args()

    if args.only is not None:
        only_checks: dict = {'matcher': matcher_checks, 'stop': stop_checks, 'fit': fit_checks, 'ecc': ecc_checks,
                             'rot': rot_checks, 'learned': learned_checks, 'fullscan': fullscan_checks,
                             'clock': clock_checks}
        passed: bool = only_checks[args.only]()
        print('PASS' if passed else 'FAIL')
        return 0 if passed else 1
    if not args.dataset:
        ap.error('--dataset is needed for a --stages run')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    timings: dict = {}
    masks = MaskMaker(mask_cfg_from_args(args),
                      args.mask_cache_job, device)
    pick_fov(args, masks)
    print(f'WSI    : {args.wsi}')
    print(f'GT     : x={args.x}  y={args.y}  mpp={args.mpp:.4f}  (rung {args.rung:g})')
    print(f'Stages : {args.stages}')

    print('\n[crop] cropping query...')
    t0 = time.perf_counter()
    wsi, query_np, query_qc = crop_query(args)
    base_mpp = wsi.base_mpp
    timings['crop'] = time.perf_counter() - t0

    # Stage 1's output, or its ground-truth substitute when stage 1 is skipped:
    # the true mpp, routed by the rule KnnEstMpp routes by.
    estimate = SimpleNamespace(
        estimated_mpp=args.mpp,
        chosen_level=coarser_level(wsi.level_downsamples, args.mpp / base_mpp))
    ok = True

    # ONE mask, built once, whichever stages run -- stage 1's own reference
    # bank and stage 2's retriever have to agree on what counts as tissue,
    # the same reason `LocaScopePipeline.build()` builds it once and hands it
    # to both rather than letting each stage segment its own.
    print('\n[mask] reading the tissue mask...')
    t0 = time.perf_counter()
    mask, hit = masks.mask(wsi)
    masks.close()
    print(f'  {"cache hit" if hit else "segmented (cache miss)"}: '
          f'{args.mask_cache_job}')
    before = len(mask.raw())
    if not args.filter:
        mask = mask.raw()
    timings['mask'] = time.perf_counter() - t0
    print(f'  {before} regions'
         + (f' -> {len(mask.tissue_regions)} after the recipe\'s region prep'
            if args.filter else ' (filter disabled)'))

    if 1 in args.stages:
        print('\n[1] KnnEstMpp...')
        t0 = time.perf_counter()
        estimate = run_stage1(wsi, mask, query_qc, args, device)
        timings['1. estimate mpp'] = time.perf_counter() - t0
        ok &= abs(estimate.estimated_mpp - args.mpp) / args.mpp < 0.20
    else:
        print('\n[1] SKIPPED -- using ground-truth mpp as the stage-1 substitute')

    if 2 in args.stages:
        print('\n[2] RetrieverSlidingWinSimRot...')
        t0 = time.perf_counter()
        retriever, retrieval_out = run_stage2(
            wsi, mask, query_np, estimate, args, device)
        retrieval_result = retrieval_out.candidates
        timings['2. retrieval'] = time.perf_counter() - t0
        ret_err = dist_um(*retrieval_result.origin_l0(retrieval_result.best),
                          args, base_mpp)
        tol_um = args.tile * retrieval_result.ds * base_mpp
        print(f'  distance to GT: {ret_err:.1f} um  (tolerance {tol_um:.1f} um)')
        ok &= ret_err <= tol_um
        if args.check_sims:
            print('\n[2b] check-sims...')
            t0 = time.perf_counter()
            ok &= check_sims(retriever, retrieval_out, wsi, mask, query_np, estimate, args, device)
            timings['2b. check sims'] = time.perf_counter() - t0

    if 3 in args.stages:
        print('\n[3] SIFT + RANSAC...')
        t0 = time.perf_counter()
        sift_result = run_stage3(wsi, query_qc, retrieval_result, args, device)
        timings['3. sift ransac'] = time.perf_counter() - t0
        print('\n[3b] the GPU matcher against OpenCV...')
        t0 = time.perf_counter()
        ok &= check_stage3_matcher(wsi, query_qc, retrieval_result, args, device,
                                   sift_result)
        timings['3b. matcher check'] = time.perf_counter() - t0
        print('\n[3c] the verification order and the answer...')
        t0 = time.perf_counter()
        ok &= stop_checks()
        timings['3c. stop check'] = time.perf_counter() - t0
        print('\n[3d] the fit at coarsen 1 / 2 / 4...')
        t0 = time.perf_counter()
        ok &= check_stage3_coarsen(wsi, query_qc, retrieval_result, args, device, sift_result)
        timings['3d. coarsen check'] = time.perf_counter() - t0
        print('\n[3e] a box candidate read as a window...')
        t0 = time.perf_counter()
        ok &= check_stage3_box(wsi, query_qc, retrieval_result, args, device)
        timings['3e. box check'] = time.perf_counter() - t0
        print('\n[3f] what each candidate\'s check cost...')
        t0 = time.perf_counter()
        ok &= check_stage3_check_cost(wsi, query_qc, retrieval_result, args, device)
        timings['3f. check cost'] = time.perf_counter() - t0
        print('\n[3g] cascade-list: two lists, two passes...')
        t0 = time.perf_counter()
        ok &= check_stage3_cascade_list(wsi, query_qc, retrieval_result, args, device)
        timings['3g. cascade-list'] = time.perf_counter() - t0
        if sift_result.success:
            sift_err = dist_um(sift_result.x0, sift_result.y0, args, base_mpp)
            improvement = ret_err - sift_err
            print(f'  distance to GT: {sift_err:.1f} um  '
                 f'({"+" if improvement > 0 else ""}{improvement:.1f} um vs '
                 f'retrieval alone)')
            ok &= sift_err <= tol_um
        else:
            print('  [FAIL] SIFT+RANSAC did not converge')
            ok = False

    wsi.close()

    print('\n' + '-' * 42)
    total = sum(timings.values())
    for name, t in timings.items():
        print(f'  {name:<22}  {t:>6.1f}s')
    print(f'  {"total":<22}  {total:>6.1f}s')
    print('-' * 42)
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
