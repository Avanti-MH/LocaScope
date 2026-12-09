#!/usr/bin/env python3
"""The test registry and the one runner behind `deploy/slurm/TestSuite.sh`.

Every test job script of the repo is a `Suite` in `SUITES`: the commands
it runs (python files and their arguments, the original scripts' ONLY / STAGES subsets included), the environment
variables its commands need, and a rough duration. One job runs any list of them:

    TESTS="retriever,config,stage2" sbatch deploy/slurm/TestSuite.sh
    TESTS="retriever:test_context,test_naming,config" sbatch deploy/slurm/TestSuite.sh
    TESTS=all,weights sbatch -t 04:00:00 deploy/slurm/TestSuite.sh
    TEST_DATA=<file> TESTS=stages,readpath sbatch deploy/slurm/TestSuite.sh
    python tests/suites.py --tests all          # the base steps of every suite
    python tests/suites.py --tests stages --data <file>
    python tests/suites.py --list

`name:sub1,sub2` runs only those subsets of a suite. A token after `name:` is a subset when the suite
knows it, else it starts the next suite; a subset that is also a suite's name therefore
stays a subset, so put such a suite first or write `store:` for it.

Every step says what it needs, its tier (`TIERS`): base (nothing outside the repo), weights (model weights, no slide),
data (slides, photos, dataset roots). Base steps always run. Weights steps run when --tests holds `weights`. A data step runs
only on the data the user names: its knob in `DATA_KNOBS` (`<SUITE>_<NAME>`, an environment variable or a line of the file
`--data` / `TEST_DATA` gives; the repo holds no data name). `all` = every suite. A heavy step may have a `fallback`, the lighter
run of the same file: when the step cannot run, the fallback runs instead. What was left out is listed in the skipped table with
what to give. `--plan` prints the steps and runs nothing.

The other knobs (ENCODER, LEVELS, ...) are read from the environment. Two suites that share a knob name
(ENCODER, LEVELS, SEG, TILES: store, ainn, readpath, tissuemask) are told apart by the suite's prefix:
`STORE_ENCODER` beats `ENCODER` for the store suite. The knobs of one suite are listed in its plan function. A data knob has
its prefixed form alone.

A suite never stops the next one: each prints its own `ALL PASS` / `FAILED (exit N)`, then a table (suite, result, seconds)
and the last line of the log, `ALL PASS` or `FAILED (exit N)`. A suite none of whose steps ran is SKIPPED in the table. A step
that is identical to one already run in this job (same command, same environment) is skipped, so `retriever,stage2` does not
run the retriever files twice.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

REPO: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_paths() -> ModuleType:
    """`locascope/paths.py` loaded by its file (it imports os only): the one definition of the roots, for a script that is started by its
    path (`python tests/suites.py`: the repo root is not on sys.path then)."""
    spec: Optional[ModuleSpec] = importlib.util.spec_from_file_location('locascope_paths_of_suites', os.path.join(REPO, 'locascope', 'paths.py'))
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATHS: ModuleType = _load_paths()


TIERS: Dict[str, str] = {
    'base': 'needs nothing outside the repo: synthetic images, stand-in slides and encoders, temporary directories',
    'weights': 'needs model_weights/ (the foundation models, the learned matchers, the deployed checkpoints) or their first download; '
               'no slide. Runs when --tests holds `weights`',
    'data': 'needs slides, photos or dataset roots (and maybe weights). Runs only on the data the user names (DATA_KNOBS)',
}
#: the token of --tests that selects every non-composite suite
ALL_TOKEN: str = 'all'
#: the token of --tests that lets the weights tier run, for every suite of the run
WEIGHTS_TOKEN: str = 'weights'
#: the tiers that need no word from the user: base; and data, whose steps exist as commands only when their data was named
ALWAYS_TIERS: FrozenSet[str] = frozenset({'base', 'data'})


@dataclass(frozen=True)
class Step:
    """One command of a suite: `python -u <argv>` with `env` added to the job's environment. `tier` is what it needs (TIERS);
    `fallback` is the lighter step run instead when this one cannot run (its tier is not chosen, or `skip` is set): the same
    file, the parts that need less. A step with `skip` is never run."""
    label: str
    argv: Tuple[str, ...] = ()
    env: Dict[str, str] = field(default_factory=dict)
    mkdir: str = ''            # a directory to create first (a result directory the command writes into)
    error: str = ''            # not a command: a step that could not be built (counts as a failure, the suite goes on)
    skip: str = ''             # not a command: what this step needs was not named; the text says what to give. Never a failure:
                               # it is listed as skipped and its fallback runs
    tier: str = 'base'
    fallback: Optional[Step] = None

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f'step {self.label}: unknown tier {self.tier!r}; tiers: {" ".join(TIERS)}')


@dataclass(frozen=True)
class Suite:
    """One group of tests. `plan(env, subs)` returns its steps for the chosen subsets, in order."""
    name: str
    minutes: float                                           # estimate of the whole suite (measured where a log exists)
    base_minutes: float                                      # estimate of its base-tier steps alone (what `all` runs)
    subs: Tuple[str, ...]                                    # the subsets it knows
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


#: every knob that names data, with what its value is. Read by `data_knob` alone: prefixed, never defaulted.
DATA_KNOBS: Dict[str, str] = {
    'STAGES_DATASET': 'an AccessDatasets id (registered or @<name>): the --stages run draws its slide and FoV from it',
    'READPATH_SLIDES': 'slide names, space separated: the slide reader, camera and FoV supply on each',
    'STORE_SLIDES': 'slide names, space separated: test_store.py --with-model',
    'TISSUEMASK_WSI_NAME': 'one slide name: the figure of test_tissue_mask.py',
    'PATCHING_QUERY': 'the path of a photo: the real-query container check',
    'PATCHING_ROI': 'the path of an RoI image: the real-RoI container check',
    'SIMGPU_DATASET': 'an AccessDatasets id: the scan of its first slide gives the real canvases of test_sim_gpu.py',
    'COAE_REGISTERED_DATA': '1 = the registered datasets CoAE trains and probes on are on this machine (test_coae_slide.py)',
    'DATASETS_REGISTERED_DATA': '1 = the registered dataset roots are on this machine (test_access_datasets.py, every section)',
}


def data_knob(env: Dict[str, str], suite: str, name: str) -> str:
    """The data the user named for `suite`: `<SUITE>_<NAME>`, '' when not named. The prefixed name alone and no default:
    a job's own variable of the same short name (SLIDES, DATASET) is not test data, and the repo names none."""
    key: str = f'{suite.upper()}_{name}'
    if key not in DATA_KNOBS:
        raise KeyError(f'{key} is not a data knob; known: {" ".join(DATA_KNOBS)}')
    return env.get(key, '')


def not_named(suite: str, *names: str) -> str:
    """The `skip` text of a step whose data was not named: which knobs to give."""
    return 'no data named; give ' + ' or '.join(f'{suite.upper()}_{n}=<{DATA_KNOBS[f"{suite.upper()}_{n}"]}>' for n in names)


def load_data_file(path: str) -> Dict[str, str]:
    """A file of KEY=VALUE lines (blank lines and lines starting with # left out; the value is the rest of the line as it is, spaces
    and commas included). SystemExit on a missing file or a line without '='."""
    out: Dict[str, str] = {}
    if not os.path.isfile(path):
        raise SystemExit(f'--data {path}: no such file')
    with open(path) as handle:
        for number, line in enumerate(handle, start=1):
            text: str = line.strip()
            if not text or text.startswith('#'):
                continue
            if '=' not in text:
                raise SystemExit(f'{path}:{number}: not KEY=VALUE: {text}')
            key: str
            value: str
            key, value = text.split('=', 1)
            out[key.strip()] = value.strip()
    return out


def job_result_dir(env: Dict[str, str]) -> str:
    """result/<job name> (the job name moves log and result together)."""
    return os.path.join(PATHS.RESULT_DIR, env.get("SLURM_JOB_NAME", "TestSuite"))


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


def simgpu_step(env: Dict[str, str], label: str) -> Step:
    """test_sim_gpu: real scan canvases of the dataset the user names (SIMGPU_DATASET); without it, the synthetic canvases alone."""
    out: str = job_result_dir(env)
    run_env: Dict[str, str] = {**OMP1, **CUDNN_QUIET, 'COAE_SIM_OUT': out}
    dataset: str = data_knob(env, 'simgpu', 'DATASET')
    lite: Step = Step(label=f'{label}  (synthetic canvases)', argv=('tests/TestCoAE/test_sim_gpu.py',),
                      env={**run_env, 'COAE_SIM_DATASET': ''}, mkdir=out)
    if not dataset:
        return Step(label=label, skip=not_named('simgpu', 'DATASET'), tier='data', fallback=lite)
    return Step(label=f'{label}  (real canvases: {dataset})', argv=('tests/TestCoAE/test_sim_gpu.py',),
                env={**run_env, 'COAE_SIM_DATASET': dataset}, mkdir=out, tier='data', fallback=lite)


def plan_coae(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/TestCoAE, no training. `simgpu` also writes sim_gpu.txt into result/<job name>/."""
    steps: List[Step] = []
    for s in subs:
        if s == 'coae':
            steps.append(Step(label='1 test_coae', argv=('tests/TestCoAE/test_coae.py',), env={**OMP1, **CUDNN_QUIET}))
        elif s == 'simgpu':
            steps.append(simgpu_step(env, '1b test_sim_gpu'))
        elif s == 'slide':
            label: str = '2 test_coae_slide'
            if data_knob(env, 'coae', 'REGISTERED_DATA') != '1':
                steps.append(Step(label=label, skip=not_named('coae', 'REGISTERED_DATA'), tier='data'))
            else:
                steps.append(Step(label=label, argv=('tests/TestCoAE/test_coae_slide.py',), env={**OMP1, **CUDNN_QUIET}, tier='data'))
    return steps


def plan_simgpu(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The GPU simulation of CoAE's views against the CPU's; the number lines also go to result/<job name>/sim_gpu.txt."""
    return [simgpu_step(env, 'test_sim_gpu')]


def plan_routing(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The two routing-head packages: episodes, kxk (kxk_report), ordinal (the two ordinal losses agree)."""
    table: Dict[str, Tuple[str, str]] = {
        'episodes': ('episodes  (PrototypicalRoutingHead/Episodes.py)', 'tests/TestRoutingHeads/test_episodes.py'),
        'kxk': ('kxk  (kxk_report)', 'tests/TestRoutingHeads/test_kxk_report.py'),
        'ordinal': ('ordinal  (the two loss implementations agree)', 'tests/TestRoutingHeads/test_ordinal_loss.py'),
    }
    return [Step(label=table[s][0], argv=(table[s][1],)) for s in subs]


def plan_ainn(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """locascope/core, the shared model code. Knobs: ENCODER (space separated: uni uni2 gigapath conch_vit; default all),
    NO_DUAL_LOAD=1 (skip the check that loads a second 4.5 GB copy), DTYPE (fp16, fp32 or bf16; default: fp16 on a GPU, fp32 on the CPU)."""
    encoder: str = knob(env, 'ainn', 'ENCODER', '')
    no_dual: str = knob(env, 'ainn', 'NO_DUAL_LOAD', '0')
    dtype: str = knob(env, 'ainn', 'DTYPE', '')
    enc_args: List[str] = []
    if encoder:
        enc_args += ['--encoder', *encoder.split()]
    if no_dual == '1':
        enc_args += ['--no-dual-load']
    if dtype:
        enc_args += ['--dtype', dtype]
    steps: List[Step] = []
    for s in subs:
        if s == 'tile_encoder':
            script: str = 'tests/TestAiNNModel/test_tile_encoder.py'
            lite: Step = Step(label='tile_encoder  (TileEncoder, fake models; no vit_tiny)', argv=(script, '--no-weights'))
            steps.append(Step(label='tile_encoder  (TileEncoder, fake models + vit_tiny)', argv=(script,), tier='weights',
                              fallback=lite))
        elif s == 'resume':
            steps.append(Step(label='resume  (Resume.py, bit for bit)', argv=('tests/TestAiNNModel/test_resume.py',)))
        elif s == 'encoders':
            steps.append(Step(label='encoders  (the real weights) ' + ' '.join(enc_args),
                              argv=('tests/TestAiNNModel/test_encoders.py', *enc_args), tier='weights'))
    return steps


def plan_config(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/<name>.py, flat: the config identity, the config's arguments, phasetiles' edge_px, the weights registry; in the
    weights tier also the deployed weights files (model_weights/)."""
    return [Step(label=t, argv=(f'tests/{t}.py',)) for t in subs] + [
        Step(label='test_weights_deployed', argv=('tests/test_weights_deployed.py',), tier='weights')]


def plan_store(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_cache.py, then test_store.py. Knobs: WITH_MODEL=1, ONLY_MODEL=1, ENCODER (uni2), TILES (200), MASK_CACHE_JOB (Masks;
    empty = this job's own cache, segmenting what it does not find), SEG, LEVELS (space separated), STORE_SLIDES (data: needed by
    WITH_MODEL / ONLY_MODEL)."""
    model: bool = knob(env, 'store', 'WITH_MODEL', '0') == '1' or knob(env, 'store', 'ONLY_MODEL', '0') == '1'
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
    slides: str = data_knob(env, 'store', 'SLIDES')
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
            full: Step = Step(label='test_store.py ' + ' '.join(args), argv=('tests/test_store.py', *args))
            if model:                                                              # the model runs are data; their light run: the units
                unit: Optional[Step] = (None if knob(env, 'store', 'ONLY_MODEL', '0') == '1'
                                        else Step(label='test_store.py  (units)', argv=('tests/test_store.py',)))
                if not slides:
                    full = Step(label='test_store.py  (live against cached)', skip=not_named('store', 'SLIDES'), tier='data', fallback=unit)
                else:
                    full = replace(full, tier='data', fallback=unit)
            steps.append(full)
    return steps


def plan_patching(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_patching_lib.py, one command with `--only <sections>`; every section gets every argument. Figures: result/<job name>/."""
    size: str = '128'
    query: str = data_knob(env, 'patching', 'QUERY')
    roi: str = data_knob(env, 'patching', 'ROI')
    label: str = 'test_patching_lib  sections: ' + ' '.join(subs)
    common: Tuple[str, ...] = ('tests/test_patching_lib.py', '--only', *subs, '--size', size, '--tile', size, '--rsize', '256')
    lite: Step = Step(label=label + '  (synthetic)', argv=(*common, '--query', '', '--roi', ''))
    if not query and not roi:
        return [Step(label=label + '  (real query / RoI)', skip=not_named('patching', 'QUERY', 'ROI'), tier='data', fallback=lite)]
    return [Step(label=label, argv=(*common, '--query', query, '--roi', roi), tier='data', fallback=lite)]


def plan_readpath(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """The slide reader, the camera, the FoV supply, on the slides the user names. The subsets are test_camera's sections for the slide run
    (sensor reach map seed augment fingerprint codec; none = all). Knobs: READPATH_SLIDES (data, space separated names), LEVELS (0 1),
    CAMERA_LEVEL (1), SEED (0), SHOTS (5). The slide-free steps are base, every slide's step is data."""
    slides: str = data_knob(env, 'readpath', 'SLIDES')
    levels: str = knob(env, 'readpath', 'LEVELS', '') or '0 1'
    camera_level: str = knob(env, 'readpath', 'CAMERA_LEVEL', '') or '1'
    seed: str = knob(env, 'readpath', 'SEED', '') or '0'
    shots: str = knob(env, 'readpath', 'SHOTS', '') or '5'
    camera_args: List[str] = ['--only', *subs] if subs else []
    steps: List[Step] = [
        Step(label='test_read_geometry.py', argv=('tests/test_read_geometry.py',)),
        Step(label='test_tile_sampler.py', argv=('tests/test_tile_sampler.py',)),
        Step(label='test_camera.py --only fingerprint codec', argv=('tests/test_camera.py', '--only', 'fingerprint', 'codec')),
    ]
    # SafeSlide against a slide with a known hole: not run -- no slide on nano4 has a scanner hole;
    # run tests/test_safe_slide.py --wsi <path> --bad-x .. by hand when one turns up.
    if not slides:
        steps.append(Step(label='each slide: test_slide_reader, test_camera, test_fov_supply', skip=not_named('readpath', 'SLIDES'),
                          tier='data'))
    for name in slides.split():
        try:
            path: str = locate_path(name)
        except KeyError as exc:
            steps.append(Step(label=name, error=f'could not resolve {name}: {exc}', tier='data'))
            continue
        for lv in levels.split():
            steps.append(Step(label=f'{name}: test_slide_reader level {lv}',
                              argv=('tests/test_slide_reader.py', '--wsi', path, '--level', lv), tier='data'))
        steps.append(Step(label=f'{name}: test_camera level {camera_level}',
                          argv=('tests/test_camera.py', '--wsi', path, '--level', camera_level, '--seed', seed, '--shots', shots, *camera_args),
                          tier='data'))
        steps.append(Step(label=f'{name}: test_fov_supply level {camera_level}',
                          argv=('tests/test_fov_supply.py', '--wsi', path, '--level', camera_level), tier='data'))
    return steps


def plan_tissuemask(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_uni2_pca_seg without a slide, then test_tissue_mask on one slide: one figure per --seg recipe.
    Knobs: TISSUEMASK_WSI_NAME (data; a name with commas: give it in the shell or in the --data file, not in --export), SEG (hsv hest uni2_pca),
    PCA_FIT_TILES (1000 = the production mask), OPS (--ops | --no-ops), OPS_PATCH_TILE, OPS_PATCH_DS, SWEEP (--sweep | --no-sweep),
    SWEEP_DS, TILING (--tiling | --no-tiling), TILING_DS, SEG_CHUNK_PX_SWEEP, TILING_OVERLAP, PER_ROW, DPI, FIGURE_SCALE, BBOX_LW,
    REGION_IDX (--no-region-index | --region-index)."""
    steps: List[Step] = []
    for s in subs:
        if s == 'pca_seg':
            steps.append(Step(label='test_uni2_pca_seg', argv=('tests/test_uni2_pca_seg.py',)))
        elif s == 'tissue_mask':
            lite: Step = Step(label='test_tissue_mask  (synthetic)', argv=('tests/test_tissue_mask.py',))
            wsi_name: str = data_knob(env, 'tissuemask', 'WSI_NAME')
            if not wsi_name:
                steps.append(Step(label='test_tissue_mask', skip=not_named('tissuemask', 'WSI_NAME'), tier='data', fallback=lite))
                continue
            try:
                wsi: str = locate_path(wsi_name)
            except KeyError as exc:
                steps.append(Step(label='test_tissue_mask', error=f'could not resolve {wsi_name}: {exc}', tier='data', fallback=lite))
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
                k('REGION_IDX', '--no-region-index'), '--bbox-lw', k('BBOX_LW', '0.5')), tier='data', fallback=lite))
    return steps


ONLY_TIERS: Dict[str, str] = {'learned': 'weights'}          # test_locascope_stages' --only checks that are not base


def plan_stages(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """tests/test_locascope_stages.py. `run` = the --stages run (knob STAGES_RUN, 1,2,3); with FILTER_SWEEP=1 it is the
    four-way (overlap x filter) sweep at --stages 1,2 instead (that mode is what 200G+ of memory is for). The other subsets
    are the `--only` checks (matcher stop fit ecc rot learned fullscan clock: stage 3's and the learned matchers'). Knobs: STAGES_DATASET
    (data: the run needs it), RUNG (1), PICK_SEED (0), SAMPLES (100), K (11), BATCH (4096), PADDING (2), MIN_INLIERS (10), CHECK_SIMS=1, PRECISION (fp16)."""
    torch_home: Dict[str, str] = {'TORCH_HOME': PATHS.TORCH_HOME_DIR}    # learned matchers load weights from $TORCH_HOME/hub/checkpoints
    dataset: str = data_knob(env, 'stages', 'DATASET')
    base: List[str] = [
        '--dataset', dataset,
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
            steps.append(Step(label=f'--only {s}', argv=(script, '--only', s), env=dict(torch_home), tier=ONLY_TIERS.get(s, 'base')))
        elif not dataset:
            steps.append(Step(label='--stages run', skip=not_named('stages', 'DATASET'), tier='data'))
        elif knob(env, 'stages', 'FILTER_SWEEP', '0') == '1':
            for i, flags in enumerate((('--overlap', '--filter'), ('--overlap', '--no-filter'),
                                       ('--no-overlap', '--filter'), ('--no-overlap', '--no-filter')), start=1):
                steps.append(Step(label=f'[{i}/4] {" + ".join(f[2:] for f in flags)}',
                                  argv=(script, '--stages', '1,2', *base, *flags), env=dict(torch_home), tier='data'))
        else:
            stages: str = env.get('STAGES_RUN', '') or '1,2,3'
            steps.append(Step(label=f'--stages {stages}', argv=(script, '--stages', stages, *base, '--overlap', '--filter'),
                              env=dict(torch_home), tier='data'))
    return steps


DATASETS_SCRIPT: str = 'tests/test_access_datasets.py'


def plan_datasets(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """test_access_datasets.py: every section reads the dataset roots (data) but `pick` (made-up names), which is what runs without them."""
    lite: Step = Step(label='test_access_datasets --only pick', argv=(DATASETS_SCRIPT, '--only', 'pick'))
    if data_knob(env, 'datasets', 'REGISTERED_DATA') != '1':
        return [Step(label='test_access_datasets', skip=not_named('datasets', 'REGISTERED_DATA'), tier='data', fallback=lite)]
    return [Step(label='test_access_datasets', argv=(DATASETS_SCRIPT,), tier='data', fallback=lite)]


def plan_stage2(env: Dict[str, str], subs: Tuple[str, ...]) -> List[Step]:
    """Everything that stands on stage 2: all of tests/TestRetriever (the retriever base, naming, arm specs and tables, the rerank
    heads), phasetiles' edge_px, the config tests, and the real-data stage 1+2 run of test_locascope_stages (on STAGES_DATASET; --stages 1,2;
    stage 3's --only checks are not here). Steps already run by another suite of the job are skipped."""
    stage2_env: Dict[str, str] = {**env, 'STAGES_RUN': '1,2'}
    steps: List[Step] = []
    steps += SUITES['retriever'].plan(stage2_env, SUITES['retriever'].default)
    steps += SUITES['config'].plan(stage2_env, SUITES['config'].default)
    steps += SUITES['memory'].plan(stage2_env, SUITES['memory'].default)
    steps += SUITES['stages'].plan(stage2_env, ('run',))
    return steps


RETRIEVER_TESTS: Tuple[str, ...] = ('test_context', 'test_rerank', 'test_neural', 'test_arm_spec', 'test_naming',
                                    'test_retriever_arms', 'test_arm_tables', 'test_winvit', 'test_level_fault')
CONFIG_TESTS: Tuple[str, ...] = ('test_config_identity', 'test_config_args', 'test_phasetiles_edge', 'test_feature_cosine',
                               'test_photo_list', 'test_weights_registry')
CAMERA_SECTIONS: Tuple[str, ...] = ('sensor', 'reach', 'map', 'seed', 'augment', 'fingerprint', 'codec')

SUITES: Dict[str, Suite] = {s.name: s for s in (
    Suite('coae', 40, 10, ('coae', 'simgpu', 'slide'), ('coae', 'simgpu', 'slide'), plan_coae, 'CoAE, no training'),
    Suite('simgpu', 3, 2, ('simgpu',), ('simgpu',), plan_simgpu, 'the GPU simulation of CoAE views vs the CPU\'s'),
    Suite('hestft', 1, 1, ('test_hest_ft',), ('test_hest_ft',), single_plan(('tests/test_hest_ft.py',)), 'HEST fine-tuning, synthetic'),
    Suite('routing', 1, 1, ('episodes', 'kxk', 'ordinal'), ('episodes', 'kxk', 'ordinal'), plan_routing, 'the routing-head packages'),
    Suite('retriever', 5, 5, RETRIEVER_TESTS, RETRIEVER_TESTS, files_plan('tests/TestRetriever', RETRIEVER_TESTS),
          'the retriever base, arm grammar / naming / tables, retriever arms, the second-phase slot, WinViT, how a training process leaves'),
    Suite('ladder', 1, 1, ('test_ds_ladder',), ('test_ds_ladder',), single_plan(('tests/test_ds_ladder.py',)), 'DsLadder: level resolution, footprints, reach'),
    Suite('datasets', 2, 1, ('test_access_datasets',), ('test_access_datasets',), plan_datasets,
          'AccessDatasets (pick: base; the rest reads the roots: data)'),
    Suite('ainn', 15, 1, ('tile_encoder', 'resume', 'encoders'), ('tile_encoder', 'resume', 'encoders'), plan_ainn, 'locascope/core model code'),
    Suite('analyze', 1, 1, ('test_analyze_locascope',), ('test_analyze_locascope',), single_plan(('tests/test_analyze_locascope.py',)), 'AnalyzeLocaScope'),
    Suite('config', 1, 1, CONFIG_TESTS, CONFIG_TESTS, plan_config, 'config identity and arguments, phasetiles edge_px, slidewin window scores'),
    Suite('stages', 12, 3, ('run', 'matcher', 'stop', 'fit', 'ecc', 'rot', 'learned', 'fullscan', 'clock'), ('run',), plan_stages, 'test_locascope_stages.py'),
    Suite('patching', 30, 30, ('grid', 'coords', 'containers'), ('grid', 'coords', 'containers'), plan_patching, 'PatchingLib'),
    Suite('readpath', 30, 5, CAMERA_SECTIONS, (), plan_readpath, 'slide reader, camera, FoV supply (subsets: camera sections)'),
    Suite('store', 15, 10, ('cache', 'store'), ('cache', 'store'), plan_store, 'the feature / map caches and stores'),
    Suite('tissuemask', 30, 2, ('pca_seg', 'tissue_mask'), ('pca_seg', 'tissue_mask'), plan_tissuemask, 'Uni2PcaSeg and TissueMask'),
    Suite('memory', 2, 2, ('test_stage2_memory',), ('test_stage2_memory',), single_plan(('tests/test_stage2_memory.py',)), 'stage 2 memory record (map bytes = formula; ids unchanged)'),
    Suite('stage2', 19, 19, (), (), plan_stage2, 'retriever + config + stage 1+2 real-data run', composite=True),
)}


# ---------------------------------------------------------------- the runner

@dataclass(frozen=True)
class Chosen:
    """One suite of the run: its subsets (empty = the suite's default)."""
    name: str
    subs: Tuple[str, ...]
    by_all: bool                            # True: came from the `all` token, False: named


@dataclass(frozen=True)
class Planned:
    """One suite of the run with its steps: what runs, and what was left out."""
    chosen: Chosen
    steps: Tuple[Step, ...]                       # what runs, in order
    left: Tuple[Tuple[str, str], ...]             # (label, what to give) of what was left out


def tier_subs(suite: Suite) -> Tuple[str, ...]:
    """The subsets the `all` token runs: every subset the suite knows, so stages' slide-free --only checks are in `all`;
    a suite whose default is 'no restriction' (readpath) keeps that (its subsets narrow one command, they add none)."""
    return suite.subs if suite.default else ()


def parse_tests(spec: str) -> Tuple[List[Chosen], FrozenSet[str]]:
    """'retriever,config:test_config_args,stage2' -> ([Chosen, ...], the tiers of the run). `all` is ONE pass over every non-composite
    suite, placed where it first stood; `weights` lets the weights tier run, for every suite of the run."""
    out: List[Chosen] = []
    current: Optional[str] = None
    subs: List[str] = []
    weights: bool = False
    all_at: Optional[int] = None

    def flush() -> None:
        if current is not None:
            unknown: List[str] = [s for s in subs if s not in SUITES[current].subs]
            if unknown:
                raise SystemExit(f'suite {current}: unknown subset {unknown}; known: {" ".join(SUITES[current].subs) or "(none)"}')
            out.append(Chosen(current, tuple(subs), False))

    for tok in [t.strip() for t in spec.split(',') if t.strip()]:
        if tok == WEIGHTS_TOKEN:
            flush()
            current = None
            subs = []
            weights = True
            continue
        if tok == ALL_TOKEN:
            flush()
            current = None
            subs = []
            if all_at is None:
                all_at = len(out)
            continue
        head: str = tok
        first: str = ''
        if ':' in tok:
            head, first = tok.split(':', 1)
        elif current is not None and tok in SUITES[current].subs:
            subs.append(tok)
            continue
        if head not in SUITES:
            raise SystemExit(f'unknown suite or subset "{head}"; suites: {" ".join(SUITES)} (or {ALL_TOKEN}, {WEIGHTS_TOKEN})')
        flush()
        current = head
        subs = [first] if first else []
    flush()
    if all_at is not None:
        out[all_at:all_at] = [Chosen(n, tier_subs(s), True) for n, s in SUITES.items() if not s.composite]
    if not out:
        if weights:
            raise SystemExit(f'{WEIGHTS_TOKEN} names no suite: write {ALL_TOKEN},{WEIGHTS_TOKEN} or <suite>,{WEIGHTS_TOKEN}')
        raise SystemExit(f'no suite named in --tests {spec}')
    tiers: FrozenSet[str] = ALWAYS_TIERS | (frozenset({'weights'}) if weights else frozenset())
    return out, tiers


def pick_step(step: Step, tiers: FrozenSet[str]) -> Tuple[Optional[Step], List[Tuple[str, str]]]:
    """The step to run of `step` for the tiers of the run -- itself, else its fallback (and so on), else none -- and what was
    left out on the way: (label, what to give)."""
    left: List[Tuple[str, str]] = []
    cur: Optional[Step] = step
    while cur is not None:
        if cur.skip:
            left.append((cur.label, cur.skip))
        elif cur.tier in tiers:
            return cur, left
        else:
            left.append((cur.label, f'tier {cur.tier}: add `{cur.tier}` to --tests'))
        cur = cur.fallback
    return None, left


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
    ap.add_argument('--tests', default='', help='comma separated suites, name:sub1,sub2 for a subset, all (every suite), '
                                                'weights (lets the weights tier run)')
    ap.add_argument('--data', default=os.environ.get('TEST_DATA', ''),
                    help='a file of KEY=VALUE lines naming the data (DATA_KNOBS) and any other knob; the environment wins over it')
    ap.add_argument('--list', action='store_true', help='print the tiers, and the suites with their subsets and estimates')
    ap.add_argument('--plan', action='store_true', help='print the steps the tests would run (tier, label, command) and run nothing')
    args: argparse.Namespace = ap.parse_args()
    if args.list or not args.tests:
        for t, what in TIERS.items():
            print(f'tier {t:8s} {what}')
        for knob_name, what in DATA_KNOBS.items():
            print(f'data  {knob_name:26s} {what}')
        print('  --tests <suites> = their base steps; all = every suite; weights: also the weights tier; a data step runs when its '
              'knob is given (environment or --data FILE)')
        for s in SUITES.values():
            print(f'{s.name:15s} ~{s.base_minutes:4.0f}/{s.minutes:4.0f} min  {" ".join(s.subs) or "-":s}  | {s.doc}')
        return 0
    chosen: List[Chosen]
    tiers: FrozenSet[str]
    chosen, tiers = parse_tests(args.tests)
    env: Dict[str, str] = {**(load_data_file(args.data) if args.data else {}), **os.environ}

    plans: List[Planned] = []
    for c in chosen:
        suite: Suite = SUITES[c.name]
        use: Tuple[str, ...] = c.subs or suite.default
        steps: List[Step] = []
        left: List[Tuple[str, str]] = []
        for planned in suite.plan(env, use):
            picked: Optional[Step]
            out_: List[Tuple[str, str]]
            picked, out_ = pick_step(planned, tiers)
            if picked is not None:
                steps.append(picked)
            left += out_
        plans.append(Planned(c, tuple(steps), tuple(left)))

    def estimate(p: Planned) -> float:
        if not p.steps:
            return 0.0
        s: Suite = SUITES[p.chosen.name]
        return s.base_minutes if all(st.tier == 'base' for st in p.steps) else s.minutes

    def describe(c: Chosen) -> str:
        return c.name + (':' + ','.join(c.subs) if c.subs and not c.by_all else '')

    total: float = sum(estimate(p) for p in plans)
    limit: Optional[float] = job_limit_minutes()
    print('======== TestSuite ========')
    print(f'  suites: {" ".join(describe(c) for c in chosen)}')
    print(f'  tiers: {" ".join(sorted(tiers))}')
    print(f'  data file: {args.data or "-"}')
    print(f'  estimated {total:.0f} min; job time limit {"?" if limit is None else f"{limit:.0f} min"}', flush=True)
    if not args.plan and limit is not None and total > limit:
        print(f'  the estimate is above the job time limit: nothing run. Submit with a longer -t (e.g. sbatch -t {int(total * 1.3) + 5}) or fewer suites.')
        print(f'======== FAILED (exit 2) ========')
        return 2
    done: Set[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = set()
    rows: List[Tuple[str, Optional[int], float]] = []
    for p in plans:
        if args.plan:
            print(f'\n{describe(p.chosen)}')
            for st in p.steps:
                print(f'  {st.tier:7s} {st.label}' + (f'   ERROR {st.error}' if st.error else f'   $ python -u {" ".join(st.argv)}')
                      + (f'   env {st.env}' if st.env else ''))
            for label, give in p.left:
                print(f'  SKIPPED {label}   {give}')
            continue
        if not p.steps:
            rows.append((describe(p.chosen), None, 0.0))
            continue
        print(f'\n======== suite {describe(p.chosen)} ========', flush=True)
        t0: float = time.time()
        status: int = 0
        for step in p.steps:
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
        print(f'======== {p.chosen.name}: {verdict(status)} ========', flush=True)
        rows.append((describe(p.chosen), status, time.time() - t0))
    if args.plan:
        return 0
    print('\n======== summary ========')
    print(f'  {"suite":15s} {"result":18s} {"seconds":>8s}')
    final: int = 0
    for name, code, secs in rows:
        print(f'  {name:15s} {"SKIPPED" if code is None else verdict(code):18s} {secs:8.0f}')
        if code is not None and code != 0 and final == 0:
            final = code
    skipped: List[Tuple[str, str, str]] = [(describe(p.chosen), label, give) for p in plans for label, give in p.left]
    if skipped:
        print('\n======== skipped ========')
        for suite_name, label, give in skipped:
            print(f'  {suite_name:15s} {label}\n  {"":15s}   {give}')
    print(f'\n  {sum(len(p.steps) for p in plans)} steps run, {len(skipped)} skipped')
    print(f'\n======== {verdict(final)} ========')
    return final


if __name__ == '__main__':
    sys.exit(main())
