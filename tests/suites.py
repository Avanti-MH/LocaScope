#!/usr/bin/env python3
"""The test registry and the one runner behind `deploy/slurm/TestSuite.sh`.

Every test job script of the repo used to be its own job. Here each of them is a `Suite` in `SUITES`: the commands
it runs (python files and their arguments, the original scripts' ONLY / STAGES subsets included), the environment
variables its commands need, and a rough duration. One job runs any list of them:

    TESTS="rerank,config,stage2" sbatch deploy/slurm/TestSuite.sh
    TESTS="rerank:test_context,test_naming,config" sbatch deploy/slurm/TestSuite.sh
    TESTS=all sbatch -t 04:00:00 deploy/slurm/TestSuite.sh
    python tests/suites.py --list

`name:sub1,sub2` runs only those subsets of a suite (the old ONLY). A token after `name:` is a subset when the suite
knows it, else it starts the next suite; a subset that is also a suite's name (`superpathpoint:...,store`) therefore
stays a subset, so put such a suite first or write `store:` for it.

Knobs of the old scripts (DATASET, ENCODER, SLIDES, ...) are read from the environment. Two suites that share a knob name
(ENCODER, SLIDES, LEVELS, SEG, TILES: store, ainn, readpath, tissuemask) are told apart by the suite's prefix:
`STORE_ENCODER` beats `ENCODER` for the store suite. The knobs of one suite are listed in its plan function.

A suite never stops the next one: each prints its own `ALL PASS` / `FAILED (exit N)`, then a table (suite, result, seconds)
and the last line of the log, `ALL PASS` or `FAILED (exit N)`. A step that is identical to one already run in this job
(same command, same environment) is skipped, so `rerank,stage2` does not run the rerank files twice.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

REPO: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK: str = '/work/u26130998'
BRACS: str = f'{WORK}/datasets/histoimage.na.icar.cnr.it/BRACS_WSI/test'
KI67: str = f'{WORK}/datasets/Ki67_with_photo'


@dataclass(frozen=True)
class Step:
    """One command of a suite: `python -u <argv>` with `env` added to the job's environment."""
    label: str
    argv: Tuple[str, ...] = ()
    env: Dict[str, str] = field(default_factory=dict)
    mkdir: str = ''            # a directory to create first (a result directory the command writes into)
    error: str = ''            # not a command: a step that could not be built (counts as a failure, the suite goes on)


@dataclass(frozen=True)
class Suite:
    """One group of tests. `plan(env, subs)` returns its steps for the chosen subsets, in order."""
    name: str
    minutes: float                                           # estimate of the whole suite (measured where a log exists)
    subs: Tuple[str, ...]                                    # the subsets it knows (the old ONLY / STAGES names)
    default: Tuple[str, ...]                                 # the subsets run when none is named (empty = no restriction)
    plan: Callable[[Dict[str, str], Tuple[str, ...]], List[Step]]
    doc: str = ''
    composite: bool = False                                  # made of other suites' steps: left out of `all`


def knob(env: Dict[str, str], suite: str, name: str, default: str) -> str:
    """`<SUITE>_<NAME>` first, then `<NAME>`, else `default`: an unset knob only, an empty one is a value."""
    prefixed: str = f'{suite.upper()}_{name}'
    if prefixed in env:
        return env[prefixed]
    return env.get(name, default)


def job_result_dir(env: Dict[str, str]) -> str:
    """result/<job name>: where the old scripts wrote (the job name moves log and result together)."""
    return f'{WORK}/result/{env.get("SLURM_JOB_NAME", "TestSuite")}'


def locate_path(name: str) -> str:
    """The slide's path by name (AccessDatasets.locate raises KeyError listing every known name)."""
    from locascope.core.slides.AccessDatasets import locate
    path: str = str(locate(name).path)
    return path


def files_plan(root: str, names: Tuple[str, ...]) -> Callable[[Dict[str, str], Tuple[str, ...]], List[Step]]:
    """A suite that is a directory of test files, one subset per file: `python <root>/<name>.py`."""
    def plan(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
        return [Step(label=t, argv=(f'{root}/{t}.py',)) for t in subs]
    return plan


def single_plan(argv: Tuple[str, ...], env_add: Optional[Dict[str, str]] = None) -> Callable[[Dict[str, str], Tuple[str, ...]], List[Step]]:
    """A suite that is one command."""
    def plan(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
        return [Step(label=argv[0], argv=argv, env=dict(env_add or {}))]
    return plan


# ---------------------------------------------------------------- the suites' plans

OMP1: Dict[str, str] = {'OMP_NUM_THREADS': '1'}
CUDNN_QUIET: Dict[str, str] = {'PYTHONWARNINGS': 'ignore:Plan failed with a cudnnException:UserWarning'}   # cudnn's plan notices


def plan_card(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/TestCard: no slide, no FM (test_card), then 1 slide (test_card_slide). The sample list: CARD_SAMPLES (the driver reads it)."""
    table: Dict[str, str] = {'card': 'tests/TestCard/test_card.py', 'slide': 'tests/TestCard/test_card_slide.py'}
    return [Step(label=table[s], argv=(table[s],), env=dict(OMP1)) for s in subs]


def plan_coae(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/TestCoAE, no training. `simgpu` also writes sim_gpu.txt into result/<job name>/."""
    out: str = job_result_dir(env)
    steps: List[Step] = []
    for s in subs:
        if s == 'coae':
            steps.append(Step(label='1 test_coae', argv=('tests/TestCoAE/test_coae.py',), env={**OMP1, **CUDNN_QUIET}))
        elif s == 'simgpu':
            steps.append(Step(label='1b test_sim_gpu', argv=('tests/TestCoAE/test_sim_gpu.py',),
                              env={**OMP1, **CUDNN_QUIET, 'COAE_SIM_OUT': out}, mkdir=out))
        elif s == 'slide':
            steps.append(Step(label='2 test_coae_slide', argv=('tests/TestCoAE/test_coae_slide.py',), env={**OMP1, **CUDNN_QUIET}))
    return steps


def plan_simgpu(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The GPU simulation of CoAE's views against the CPU's; the number lines also go to result/<job name>/sim_gpu.txt."""
    out: str = job_result_dir(env)
    return [Step(label='test_sim_gpu', argv=('tests/TestCoAE/test_sim_gpu.py',), env={**OMP1, **CUDNN_QUIET, 'COAE_SIM_OUT': out}, mkdir=out)]


def plan_routing(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The two routing-head packages: episodes, kxk (kxk_report), ordinal (the two ordinal losses agree)."""
    table: Dict[str, Tuple[str, str]] = {
        'episodes': ('episodes  (PrototypicalRoutingHead/Episodes.py)', 'tests/TestRoutingHeads/test_episodes.py'),
        'kxk': ('kxk  (kxk_report)', 'tests/TestRoutingHeads/test_kxk_report.py'),
        'ordinal': ('ordinal  (the two loss implementations agree)', 'tests/TestRoutingHeads/test_ordinal_loss.py'),
    }
    return [Step(label=table[s][0], argv=(table[s][1],)) for s in subs]


def plan_ainn(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """locascope/core, the shared model code. Knobs: ENCODER (space separated: uni2 gigapath conch_vit; default all),
    NO_DUAL_LOAD=1 (skip the check that loads a second 4.5 GB copy), DTYPE (fp16 or fp32; default per encoder)."""
    encoder: str = knob(env, 'ainn', 'ENCODER', '')
    no_dual: str = knob(env, 'ainn', 'NO_DUAL_LOAD', '0')
    dtype: str = knob(env, 'ainn', 'DTYPE', '')
    enc_args: List[str] = []
    if encoder:
        enc_args += ['--encoder', encoder]
    if no_dual == '1':
        enc_args += ['--no-dual-load']
    if dtype:
        enc_args += ['--dtype', dtype]
    steps: List[Step] = []
    for s in subs:
        if s == 'tile_encoder':
            steps.append(Step(label='tile_encoder  (TileEncoder, fake models)', argv=('tests/TestAiNNModel/test_tile_encoder.py',)))
        elif s == 'resume':
            steps.append(Step(label='resume  (Resume.py, bit for bit)', argv=('tests/TestAiNNModel/test_resume.py',)))
        elif s == 'encoders':
            steps.append(Step(label='encoders  (the real weights) ' + ' '.join(enc_args),
                              argv=('tests/TestAiNNModel/test_encoders.py', *enc_args)))
    return steps


def plan_config(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/<name>.py, flat: the config identity, the config's arguments, phasetiles' edge_px."""
    return [Step(label=t, argv=(f'tests/{t}.py',)) for t in subs]


def plan_store(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_cache.py, then test_store.py. Knobs: WITH_MODEL=1, ONLY_MODEL=1, ENCODER (uni2), TILES (200), MASK_CACHE_JOB (Masks;
    empty = this job's own cache, segmenting what it does not find), SEG, SLIDES, LEVELS (space separated)."""
    args: List[str] = []
    if knob(env, 'store', 'WITH_MODEL', '0') == '1':
        args.append('--with-model')
    if knob(env, 'store', 'ONLY_MODEL', '0') == '1':
        args.append('--only-model')
    args += ['--encoder', knob(env, 'store', 'ENCODER', '') or 'uni2', '--tiles', knob(env, 'store', 'TILES', '') or '200']
    mask_cache_job: str = knob(env, 'store', 'MASK_CACHE_JOB', 'Masks')
    if mask_cache_job:
        args += ['--mask-cache-job', mask_cache_job]
    seg: str = knob(env, 'store', 'SEG', '')
    if seg:
        args += ['--seg', seg]
    slides: str = knob(env, 'store', 'SLIDES', '')
    if slides:
        args += ['--slides', *slides.split()]
    levels: str = knob(env, 'store', 'LEVELS', '')
    if levels:
        args += ['--levels', *levels.split()]
    steps: List[Step] = []
    for s in subs:
        if s == 'cache':
            steps.append(Step(label='test_cache.py', argv=('tests/test_cache.py',)))
        elif s == 'store':
            steps.append(Step(label='test_store.py ' + ' '.join(args), argv=('tests/test_store.py', *args)))
    return steps


def plan_patching(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_patching_lib.py, one command with `--only <sections>`; every section gets every argument. Figures: result/<job name>/."""
    size: str = '128'
    query: str = f'{KI67}/S1104360_G7E_110208_mrxs/S1104360_ki67/2.bmp'
    roi: str = f'{WORK}/datasets/histoimage.na.icar.cnr.it/BRACS_RoI/latest_version/test/0_N/BRACS_264_N_5.png'
    return [Step(label='test_patching_lib  sections: ' + ' '.join(subs),
                 argv=('tests/test_patching_lib.py', '--only', *subs, '--size', size, '--tile', size, '--rsize', '256',
                       '--query', query, '--roi', roi))]


def plan_readpath(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The slide reader, the camera, the FoV supply, on two slides. The subsets are test_camera's sections for the slide run
    (sensor reach map seed augment fingerprint codec; none = all). Knobs: SLIDES (space separated names), LEVELS (0 1),
    CAMERA_LEVEL (1), SEED (0), SHOTS (5), NO_SLIDES=1."""
    slides: str = knob(env, 'readpath', 'SLIDES', '') or 'BRACS_1003694 S1104233,G7E,110208'
    levels: str = knob(env, 'readpath', 'LEVELS', '') or '0 1'
    camera_level: str = knob(env, 'readpath', 'CAMERA_LEVEL', '') or '1'
    seed: str = knob(env, 'readpath', 'SEED', '') or '0'
    shots: str = knob(env, 'readpath', 'SHOTS', '') or '5'
    if knob(env, 'readpath', 'NO_SLIDES', '0') == '1':
        slides = ''
    camera_args: List[str] = ['--only', *subs] if subs else []
    steps: List[Step] = [
        Step(label='test_read_geometry.py', argv=('tests/test_read_geometry.py',)),
        Step(label='test_tile_sampler.py', argv=('tests/test_tile_sampler.py',)),
        Step(label='test_camera.py --only fingerprint codec', argv=('tests/test_camera.py', '--only', 'fingerprint', 'codec')),
    ]
    # SafeSlide against a slide with a known hole: not run -- no slide on nano4 has a scanner hole (2026-11-15);
    # run tests/test_safe_slide.py --wsi <path> --bad-x .. by hand when one turns up.
    for name in slides.split():
        try:
            path: str = locate_path(name)
        except KeyError as exc:
            steps.append(Step(label=name, error=f'could not resolve {name}: {exc}'))
            continue
        for lv in levels.split():
            steps.append(Step(label=f'{name}: test_slide_reader level {lv}',
                              argv=('tests/test_slide_reader.py', '--wsi', path, '--level', lv)))
        steps.append(Step(label=f'{name}: test_camera level {camera_level}',
                          argv=('tests/test_camera.py', '--wsi', path, '--level', camera_level, '--seed', seed, '--shots', shots, *camera_args)))
        steps.append(Step(label=f'{name}: test_fov_supply level {camera_level}',
                          argv=('tests/test_fov_supply.py', '--wsi', path, '--level', camera_level)))
    return steps


def plan_tissuemask(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_uni2_pca_seg without a slide, then test_tissue_mask on one slide: one figure per --seg recipe.
    Knobs: WSI_NAME (S1104233,G7E,110208; put it in the shell, not in --export: the commas), SEG (hsv hest uni2_pca),
    PCA_FIT_TILES (1000 = the production mask), OPS (--ops | --no-ops), OPS_PATCH_TILE, OPS_PATCH_DS, SWEEP (--sweep | --no-sweep),
    SWEEP_DS, TILING (--tiling | --no-tiling), TILING_DS, SEG_CHUNK_PX_SWEEP, TILING_OVERLAP, PER_ROW, DPI, FIGURE_SCALE, BBOX_LW,
    REGION_IDX (--no-region-index | --region-index)."""
    steps: List[Step] = []
    for s in subs:
        if s == 'pca_seg':
            steps.append(Step(label='test_uni2_pca_seg', argv=('tests/test_uni2_pca_seg.py',)))
        elif s == 'tissue_mask':
            wsi_name: str = knob(env, 'tissuemask', 'WSI_NAME', '') or 'S1104233,G7E,110208'
            try:
                wsi: str = locate_path(wsi_name)
            except KeyError as exc:
                steps.append(Step(label='test_tissue_mask', error=f'could not resolve {wsi_name}: {exc}'))
                continue

            def k(name: str, default: str) -> str:
                return knob(env, 'tissuemask', name, '') or default

            steps.append(Step(label='test_tissue_mask', argv=(
                'tests/test_tissue_mask.py', '--wsi', wsi,
                '--seg', *k('SEG', 'hsv hest uni2_pca').split(), '--pca-fit-tiles', k('PCA_FIT_TILES', '1000'),
                k('OPS', '--ops'), '--ops-patch-tile', k('OPS_PATCH_TILE', '256'), '--ops-patch-ds', k('OPS_PATCH_DS', '1.0'),
                k('SWEEP', '--sweep'), '--sweep-ds', k('SWEEP_DS', '4,16,32,64'),
                k('TILING', '--tiling'), '--tiling-ds', k('TILING_DS', '64'),
                '--seg-chunk-px-sweep', k('SEG_CHUNK_PX_SWEEP', '16M,4M,1M'), '--tiling-overlap', k('TILING_OVERLAP', '128'),
                '--per-row', k('PER_ROW', '4'), '--dpi', k('DPI', '600'), '--figure-scale', k('FIGURE_SCALE', '7,5'),
                k('REGION_IDX', '--no-region-index'), '--bbox-lw', k('BBOX_LW', '0.5'))))
    return steps


def plan_stages(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/test_locascope_stages.py. `run` = the --stages run (knob STAGES_RUN, 1,2,3); with FILTER_SWEEP=1 it is the
    four-way (overlap x filter) sweep at --stages 1,2 instead (that mode is what 200G+ of memory is for). The other subsets
    are the `--only` checks (matcher stop fit ecc rot learned fullscan clock: stage 3's and the learned matchers'). Knobs: DATASET (@legacy-val),
    RUNG (1), PICK_SEED (0), SAMPLES (100), K (11), BATCH (4096), PADDING (2), MIN_INLIERS (10), CHECK_SIMS=1, PRECISION (fp16)."""
    torch_home: Dict[str, str] = {'TORCH_HOME': f'{WORK}/model_weights/torch'}    # learned matchers load weights from $TORCH_HOME/hub/checkpoints
    base: List[str] = [
        '--dataset', knob(env, 'stages', 'DATASET', '') or '@legacy-val',
        '--rung', knob(env, 'stages', 'RUNG', '') or '1',
        '--pick-seed', knob(env, 'stages', 'PICK_SEED', '') or '0',
        '--sensor', '1440', '1024', '--tile', '256',
        '--samples', knob(env, 'stages', 'SAMPLES', '') or '100',
        '--k', knob(env, 'stages', 'K', '') or '11',
        '--batch', knob(env, 'stages', 'BATCH', '') or '4096',
        '--precision', knob(env, 'stages', 'PRECISION', '') or 'fp16',
        '--min-region-ratio', '0.10',
        '--padding', knob(env, 'stages', 'PADDING', '') or '2',
        '--min-inliers', knob(env, 'stages', 'MIN_INLIERS', '') or '10',
    ]
    if knob(env, 'stages', 'CHECK_SIMS', '0') == '1':
        base.append('--check-sims')
    script: str = 'tests/test_locascope_stages.py'
    steps: List[Step] = []
    for s in subs:
        if s != 'run':
            steps.append(Step(label=f'--only {s}', argv=(script, '--only', s), env=dict(torch_home)))
        elif knob(env, 'stages', 'FILTER_SWEEP', '0') == '1':
            for i, flags in enumerate((('--overlap', '--filter'), ('--overlap', '--no-filter'),
                                       ('--no-overlap', '--filter'), ('--no-overlap', '--no-filter')), start=1):
                steps.append(Step(label=f'[{i}/4] {" + ".join(f[2:] for f in flags)}',
                                  argv=(script, '--stages', '1,2', *base, *flags), env=dict(torch_home)))
        else:
            stages: str = env.get('STAGES_RUN', '') or '1,2,3'
            steps.append(Step(label=f'--stages {stages}', argv=(script, '--stages', stages, *base, '--overlap', '--filter'),
                              env=dict(torch_home)))
    return steps


def plan_superpathpoint(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The assertions in front of SuperPathPoint (spec.md 12 steps 1-4), one subset per old STAGES name. Every stage but
    backbone-model and seg is seconds. figures -> result/<job name>/homography_operations__*.png. The numbers worth reading:
    homography 'image warp matches point warp', seg 'tiling is invariant' and its foreground fraction (BRACS 23-38 %, Ki67 3.5-9)."""
    tests: str = 'tests/TestSuperPathPoint'
    wsi_4x: str = f'{BRACS}/Group_AT/Type_ADH/BRACS_1003694.svs'
    wsi_2x: str = f'{KI67}/S1104233_G7E_110208_mrxs/S1104233,G7E,110208.mrxs'
    demo_ds: str = '4'
    tile: str = '256'
    draws: str = '200'
    calibrate: str = '2000'
    seg_fit_tiles: str = '200'
    seg_plane_tiles: str = '4'
    demo_mod: Tuple[str, ...] = ('-m', 'locascope.training.SuperPathPoint.cli.demo_homography')
    steps: List[Step] = []

    def add(label: str, *argv: str, out: str = '') -> None:
        steps.append(Step(label=label, argv=tuple(argv), mkdir=out))

    for s in subs:
        if s == 'homography':
            add(f'homography  (geometry, both warp paths, {draws} draws)', f'{tests}/test_homography.py', '--draws', draws)
            add(f'homography  (--calibrate: is PRE_TILE_FACTOR 3 enough, {calibrate} draws)', *demo_mod,
                '--calibrate', calibrate, '--tile-size', tile)
        elif s == 'ladder':
            add('ladder  (level resolution, synthetic pyramids)', f'{tests}/test_ds_ladder.py')
        elif s == 'mask':
            add('mask  (derived ds, the span decoy, the 0.5 gate, the mask cache)', 'tests/test_tissue_mask.py')
        elif s == 'sampler':
            add('sampler  (the three axes, the units, and the random-arm decoy)', 'tests/test_tile_sampler.py')
        elif s == 'store':
            add('store  (features, map cache: address, codec)', 'tests/test_store.py')
            add('store  (corpus: the key and the draw\'s address)', f'{tests}/test_corpora.py')
            add('store  (label store: threshold/NMS/border/cap, padding, two rounds)', f'{tests}/test_keypoint_label_store.py')
        elif s == 'decoder':
            add('decoder  (depth-to-space placement and the dustbin)', f'{tests}/test_detector_decoder.py')
        elif s == 'ha':
            add('ha  (direction, the pre-tile masks, counts, identity)', f'{tests}/test_homographic_adaptation.py')
        elif s == 'student':
            add('student  (11-19: the cell round trip, the warp direction, one batch)', f'{tests}/test_superpathpoint.py')
        elif s == 'pretrained':
            add('pretrained  (the rename, repeat-and-divide, strict)', f'{tests}/test_pretrained_init.py')
        elif s == 'pretrained-weights':
            add('pretrained-weights  (sp_v6 into a student equals the teacher)', f'{tests}/test_pretrained_init.py',
                '--with-weights', '--only', 'fixture')
        elif s == 'reeval':
            add('reeval  (the budget binds, the decoy formula, the rebuild)', f'{tests}/test_reeval_density.py')
        elif s == 'backbone':
            add('backbone  (trunk stride, the refusals, the frozen parameters)', f'{tests}/test_encoder_backbone.py')
        elif s == 'backbone-model':
            add(f'backbone-model  gigapath at tile {tile}  (fixed input size, patch 16)', f'{tests}/test_encoder_backbone.py',
                '--with-model', '--encoder', 'gigapath', '--tile-size', tile)
            add('backbone-model  uni2 at tile 224  (patch 14, backbone only)', f'{tests}/test_encoder_backbone.py',
                '--with-model', '--encoder', 'uni2', '--tile-size', '224')
            add(f'backbone-model  conch_vit at tile {tile}', f'{tests}/test_encoder_backbone.py',
                '--with-model', '--encoder', 'conch_vit', '--tile-size', tile)
        elif s == 'ladder-wsi':
            add(f'ladder-wsi  4x pyramid  {os.path.basename(wsi_4x)}', f'{tests}/test_ds_ladder.py', '--wsi', wsi_4x, '--tile-size', tile)
            add(f'ladder-wsi  2x pyramid  {os.path.basename(wsi_2x)}', f'{tests}/test_ds_ladder.py', '--wsi', wsi_2x, '--tile-size', tile)
            add(f'ladder-wsi  corpus read  {os.path.basename(wsi_4x)}', f'{tests}/test_corpora.py', '--wsi', wsi_4x)
            add(f'ladder-wsi  corpus read  {os.path.basename(wsi_2x)}', f'{tests}/test_corpora.py', '--wsi', wsi_2x)
        elif s == 'demo':
            out: str = job_result_dir(env)
            add('demo  (synthetic pattern)', *demo_mod, '--tile-size', tile,
                '--out', f'{out}/homography_operations__synthetic.png', out=out)
            add(f'demo  (WSI tile, ds {demo_ds})', *demo_mod, '--wsi', wsi_4x, '--ds', demo_ds, '--tile-size', tile,
                '--out', f'{out}/homography_operations__bracs_ds{demo_ds}.png', out=out)
        elif s == 'seg':
            add('seg  (config + helpers, no weights)', 'tests/test_uni2_pca_seg.py')
            add(f'seg  (+model +slide, level 0, {os.path.basename(wsi_4x)})', 'tests/test_uni2_pca_seg.py',
                '--wsi', wsi_4x, '--fit-tiles', seg_fit_tiles, '--plane-tiles', seg_plane_tiles)
    return steps


def plan_stage2(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """Everything that stands on stage 2: all of tests/TestRerank (the retriever base, naming, arm specs and tables, the rerank
    heads), phasetiles' edge_px, the config tests, and the real-data stage 1+2 run of test_locascope_stages (--stages 1,2;
    stage 3's --only checks are not here). Steps already run by another suite of the job are skipped."""
    stage2_env: Dict[str, str] = {**env, 'STAGES_RUN': '1,2'}
    steps: List[Step] = []
    steps += SUITES['rerank'].plan(stage2_env, SUITES['rerank'].default)
    steps += SUITES['config'].plan(stage2_env, SUITES['config'].default)
    steps += SUITES['memory'].plan(stage2_env, SUITES['memory'].default)
    steps += SUITES['stages'].plan(stage2_env, ('run',))
    return steps


RERANK_TESTS: Tuple[str, ...] = ('test_context', 'test_rerank', 'test_neural', 'test_arm_spec', 'test_naming',
                                 'test_retriever_arms', 'test_arm_tables', 'test_winvit')
CONFIG_TESTS: Tuple[str, ...] = ('test_config_identity', 'test_config_args', 'test_phasetiles_edge', 'test_feature_cosine',
                               'test_photo_list')
SPP_STAGES: Tuple[str, ...] = ('homography', 'ladder', 'mask', 'sampler', 'store', 'decoder', 'ha', 'student', 'pretrained',
                               'pretrained-weights', 'reeval', 'backbone', 'backbone-model', 'ladder-wsi', 'demo', 'seg')
CAMERA_SECTIONS: Tuple[str, ...] = ('sensor', 'reach', 'map', 'seed', 'augment', 'fingerprint', 'codec')

SUITES: Dict[str, Suite] = {s.name: s for s in (
    Suite('card', 3, ('card', 'slide'), ('card', 'slide'), plan_card, 'the factor card (locascope/training/Card)'),
    Suite('coae', 40, ('coae', 'simgpu', 'slide'), ('coae', 'simgpu', 'slide'), plan_coae, 'CoAE, no training'),
    Suite('simgpu', 3, ('simgpu',), ('simgpu',), plan_simgpu, 'the GPU simulation of CoAE views vs the CPU\'s'),
    Suite('hestft', 1, ('test_hest_ft',), ('test_hest_ft',), single_plan(('tests/test_hest_ft.py',)), 'HEST fine-tuning, synthetic'),
    Suite('routing', 1, ('episodes', 'kxk', 'ordinal'), ('episodes', 'kxk', 'ordinal'), plan_routing, 'the routing-head packages'),
    Suite('rerank', 3, RERANK_TESTS, RERANK_TESTS, files_plan('tests/TestRerank', RERANK_TESTS), 'stage 2 re-rankers and their base modules'),
    Suite('superpathpoint', 30, SPP_STAGES, SPP_STAGES, plan_superpathpoint, 'SuperPathPoint stages (spec.md 12 steps 1-4)'),
    Suite('datasets', 2, ('test_access_datasets',), ('test_access_datasets',), single_plan(('tests/test_access_datasets.py',)), 'AccessDatasets'),
    Suite('ainn', 15, ('tile_encoder', 'resume', 'encoders'), ('tile_encoder', 'resume', 'encoders'), plan_ainn, 'locascope/core model code'),
    Suite('analyze', 1, ('test_analyze_locascope',), ('test_analyze_locascope',), single_plan(('tests/test_analyze_locascope.py',)), 'AnalyzeLocaScope'),
    Suite('config', 1, CONFIG_TESTS, CONFIG_TESTS, plan_config, 'config identity and arguments, phasetiles edge_px, slidewin window scores'),
    Suite('stages', 12, ('run', 'matcher', 'stop', 'fit', 'ecc', 'rot', 'learned', 'fullscan', 'clock'), ('run',), plan_stages, 'test_locascope_stages.py'),
    Suite('patching', 30, ('grid', 'coords', 'containers'), ('grid', 'coords', 'containers'), plan_patching, 'PatchingLib'),
    Suite('readpath', 30, CAMERA_SECTIONS, (), plan_readpath, 'slide reader, camera, FoV supply (subsets: camera sections)'),
    Suite('store', 15, ('cache', 'store'), ('cache', 'store'), plan_store, 'the feature / map caches and stores'),
    Suite('tissuemask', 30, ('pca_seg', 'tissue_mask'), ('pca_seg', 'tissue_mask'), plan_tissuemask, 'Uni2PcaSeg and TissueMask'),
    Suite('memory', 2, ('test_stage2_memory',), ('test_stage2_memory',), single_plan(('tests/test_stage2_memory.py',)), 'stage 2 memory record (map bytes = formula; ids unchanged)'),
    Suite('stage2', 19, (), (), plan_stage2, 'rerank + config + stage 1+2 real-data run', composite=True),
)}


# ---------------------------------------------------------------- the runner

def parse_tests(spec: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """'rerank,config:test_config_args,stage2' -> [(suite, subs), ...]; `all` = every non-composite suite."""
    out: List[Tuple[str, Tuple[str, ...]]] = []
    current: Optional[str] = None
    subs: List[str] = []

    def flush() -> None:
        if current is not None:
            unknown: List[str] = [s for s in subs if s not in SUITES[current].subs]
            if unknown:
                raise SystemExit(f'suite {current}: unknown subset {unknown}; known: {" ".join(SUITES[current].subs) or "(none)"}')
            out.append((current, tuple(subs)))

    for tok in [t.strip() for t in spec.split(',') if t.strip()]:
        if tok == 'all':
            flush()
            current = None
            subs = []
            out += [(n, ()) for n, s in SUITES.items() if not s.composite]
            continue
        head: str = tok
        first: str = ''
        if ':' in tok:
            head, first = tok.split(':', 1)
        elif current is not None and tok in SUITES[current].subs:
            subs.append(tok)
            continue
        if head not in SUITES:
            raise SystemExit(f'unknown suite or subset "{head}"; suites: {" ".join(SUITES)} (or all)')
        flush()
        current = head
        subs = [first] if first else []
    flush()
    return out


def job_limit_minutes() -> Optional[float]:
    """The job's time limit in minutes, from scontrol; None outside a Slurm job."""
    job_id: str = os.environ.get('SLURM_JOB_ID', '')
    if not job_id:
        return None
    text: str = subprocess.run(['scontrol', 'show', 'job', '-o', job_id], capture_output=True, text=True).stdout
    m: Optional[re.Match] = re.search(r'TimeLimit=(?:(\d+)-)?(\d+):(\d+):(\d+)', text)
    if m is None:
        return None
    days: int = int(m.group(1) or 0)
    return days * 1440 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 60.0


def run_step(step: Step) -> int:
    """Runs one step; returns its exit code (a step that could not be built is 1)."""
    if step.error:
        print(f'  {step.error}', flush=True)
        return 1
    if step.mkdir:
        os.makedirs(step.mkdir, exist_ok=True)
    cmd: List[str] = [sys.executable, '-u', *step.argv]
    print('  $ ' + ' '.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO, env={**os.environ, **step.env}).returncode


def verdict(rc: int) -> str:
    return 'ALL PASS' if rc == 0 else f'FAILED (exit {rc})'


def main() -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tests', default='', help='comma separated suites, name:sub1,sub2 for a subset, or all')
    ap.add_argument('--list', action='store_true', help='print the suites with their subsets and estimates')
    args: argparse.Namespace = ap.parse_args()
    if args.list or not args.tests:
        for s in SUITES.values():
            print(f'{s.name:15s} ~{s.minutes:4.0f} min  {" ".join(s.subs) or "-":s}  | {s.doc}')
        return 0
    chosen: List[Tuple[str, Tuple[str, ...]]] = parse_tests(args.tests)
    env: Dict[str, str] = dict(os.environ)
    total: float = sum(SUITES[n].minutes for n, _ in chosen)
    limit: Optional[float] = job_limit_minutes()
    print('======== TestSuite ========')
    print(f'  suites: {" ".join(n + (":" + ",".join(s) if s else "") for n, s in chosen)}')
    print(f'  estimated {total:.0f} min; job time limit {"?" if limit is None else f"{limit:.0f} min"}', flush=True)
    if limit is not None and total > limit:
        print(f'  the estimate is above the job time limit: nothing run. Submit with a longer -t (e.g. sbatch -t {int(total * 1.3) + 5}) or fewer suites.')
        print(f'======== FAILED (exit 2) ========')
        return 2
    done: Set[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = set()
    rows: List[Tuple[str, int, float]] = []
    for name, subs in chosen:
        suite: Suite = SUITES[name]
        use: Tuple[str, ...] = subs or suite.default
        print(f'\n======== suite {name}{(":" + ",".join(subs)) if subs else ""} ========', flush=True)
        t0: float = time.time()
        status: int = 0
        for step in suite.plan(env, use):
            key: Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]] = (step.argv, tuple(sorted(step.env.items())))
            print(f'\n======== {step.label} ========', flush=True)
            if step.argv and key in done:
                print('  (already run in this job: skipped)')
                continue
            rc: int = run_step(step)
            done.add(key)
            print(f'======== {step.label}: exit {rc} ========', flush=True)
            if rc != 0 and status == 0:
                status = rc
        print(f'======== {name}: {verdict(status)} ========', flush=True)
        rows.append((name, status, time.time() - t0))
    print('\n======== summary ========')
    print(f'  {"suite":15s} {"result":18s} {"seconds":>8s}')
    final: int = 0
    for name, rc, secs in rows:
        print(f'  {name:15s} {verdict(rc):18s} {secs:8.0f}')
        if rc != 0 and final == 0:
            final = rc
    print(f'\n======== {verdict(final)} ========')
    return final


if __name__ == '__main__':
    sys.exit(main())
