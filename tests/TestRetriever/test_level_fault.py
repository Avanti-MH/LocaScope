#!/usr/bin/env python3
"""Tests for a level that cannot be prepared in training: how a training process leaves (`training/Ranks.run_ranked`) and what
Visits.precompute_levels and fit_proj.encode_and_sample pass over and what ends the run.

    python tests/TestRetriever/test_level_fault.py

No slide, no encoder, no GPU. The several-process tests start this file under torchrun with two processes on gloo (`--child <mode>`): rank 1
leaves in the mode's way while rank 0 waits for it in a barrier, and the job must end long before the process group's timeout (a launch that
outlasts its own limit is a hang, and fails). `precompute_levels` and `encode_and_sample` run on a stand-in retriever.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from locascope.core.stage2_retrieval.Context import LevelNotPrepared     # noqa: E402
from locascope.training import Ranks                                     # noqa: E402
from locascope.training.WinEmbed import Runtime                          # noqa: E402  (the child's dist_init / dist_done)

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''), flush=True)
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}', flush=True)


# ---------------------------------------------------------------- the child: one rank of a two-process job

def child_main(mode: str) -> int:
    """What each rank does in `mode`; rank 1 leaves in the mode's way, rank 0 waits for it."""
    import torch.distributed as dist                             # noqa: PLC0415
    if mode == 'help':
        raise SystemExit(0)                                      # every rank, before dist_init
    rank: int
    world: int
    local: int
    rank, world, local = Runtime.dist_init()                     # gloo: CUDA_VISIBLE_DEVICES='' in the env
    if mode == 'clean':
        Runtime.dist_done()
        return 0
    if mode == 'error_every':
        raise RuntimeError('fake fault on every rank')
    if rank == 1:
        if mode == 'level':
            try:
                raise OSError('fake read of level 1')
            except OSError as e:
                raise LevelNotPrepared(1, 4.0, e) from e
        if mode == 'error':
            raise RuntimeError('fake fault')
        if mode == 'interrupt':
            raise KeyboardInterrupt()
        if mode == 'exit3':
            raise SystemExit(3)
        if mode == 'exit0_in_group':
            raise SystemExit(0)
        if mode == 'return_in_group':
            return 0
        if mode == 'return3_in_group':
            return 3
    dist.barrier()                                              # rank 0 waits here for rank 1, which never comes
    Runtime.dist_done()
    return 0


def child(mode: str) -> None:
    sys.exit(Ranks.run_ranked(lambda: child_main(mode)))


def launch(mode: str, nproc: int = 2, timeout_s: float = 150.0) -> Tuple[int, str, float]:
    """`(return code, output, seconds)` of torchrun with nproc processes running this file's child in `mode`."""
    env: Dict[str, str] = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'DIST_TIMEOUT_MIN': '10', 'OMP_NUM_THREADS': '1'}
    argv: List[str] = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={nproc}',
                       os.path.abspath(__file__), '--child', mode]
    t0: float = time.perf_counter()
    done: subprocess.CompletedProcess = subprocess.run(argv, env=env, capture_output=True, text=True,
                                                       timeout=timeout_s)        # TimeoutExpired = a hang = FAIL
    return done.returncode, done.stdout + done.stderr, time.perf_counter() - t0


def ends_both(mode: str, *wanted: str, nproc: int = 2) -> str:
    """The job of `mode` ends non-zero and its output holds every string of `wanted`. (torchrun's own code is 1 whatever
    the worker's was: the worker's is read off its `leaving with exit` line.)"""
    rc: int
    out: str
    seconds: float
    rc, out, seconds = launch(mode, nproc)
    assert rc != 0, f'return code {rc}\n{out[-4000:]}'
    text: str
    for text in wanted:
        assert text in out, f'{text!r} is not in the output\n{out[-4000:]}'
    return f'rc {rc}, {seconds:.0f} s'


def ends_clean(mode: str) -> str:
    """The job of `mode` exits 0 and no process left through `leave`."""
    rc: int
    out: str
    seconds: float
    rc, out, seconds = launch(mode)
    assert rc == 0, f'return code {rc}\n{out[-4000:]}'
    assert 'leaving with exit' not in out, out[-4000:]
    return f'rc {rc}, {seconds:.0f} s'


# ---------------------------------------------------------------- several processes

def t_level_fault_on_one_rank_ends_both_with_the_cause() -> str:
    return ends_both('level', 'rank 1: leaving with exit 1', 'cannot be prepared', 'OSError: fake read of level 1', 'direct cause')


def t_an_exception_on_one_rank_ends_both() -> str:
    return ends_both('error', 'rank 1: leaving with exit 1', 'RuntimeError: fake fault')


def t_keyboard_interrupt_on_one_rank_ends_both() -> str:
    return ends_both('interrupt', 'rank 1: leaving with exit 130')


def t_systemexit_n_keeps_its_code_and_ends_both() -> str:
    return ends_both('exit3', 'rank 1: leaving with exit 3')


def t_systemexit_0_inside_the_group_is_a_fault() -> str:
    return ends_both('exit0_in_group', 'rank 1: leaving with exit 1', 'still in the process group')


def t_return_inside_the_group_is_a_fault() -> str:
    return ends_both('return_in_group', 'rank 1: leaving with exit 1', 'main returned 0 while still in the process group')


def t_nonzero_return_inside_the_group_keeps_its_code() -> str:
    return ends_both('return3_in_group', 'rank 1: leaving with exit 3', 'main returned 3 while still in the process group')


def t_clean_end_on_every_rank_exits_0() -> str:
    return ends_clean('clean')


def t_systemexit_0_before_the_group_exits_0() -> str:
    return ends_clean('help')


def t_one_process_under_torchrun_leaves_too() -> str:
    return ends_both('error_every', 'rank 0: leaving with exit 1', 'RuntimeError: fake fault on every rank', nproc=1)


# ---------------------------------------------------------------- one process

def raised_by(fn: Callable[[], Any]) -> Optional[BaseException]:
    """What `fn()` raised, of any kind (`check` takes `Exception` only); None when it returned."""
    try:
        fn()
    except BaseException as exc:                                 # noqa: BLE001
        return exc
    return None


def raiser(exc: BaseException) -> Callable[[], int]:
    def main_() -> int:
        raise exc
    return main_


def t_a_run_torchrun_did_not_start_returns_and_raises_unchanged() -> None:
    world: Optional[str] = os.environ.pop('WORLD_SIZE', None)
    try:
        assert Ranks.run_ranked(lambda: 7) == 7
        sent: BaseException
        for sent in (LevelNotPrepared(1, 4.0, OSError('fake')), KeyboardInterrupt(), SystemExit(0)):
            got: Optional[BaseException] = raised_by(lambda: Ranks.run_ranked(raiser(sent)))
            assert got is sent, f'sent {type(sent).__name__}, got {got!r}'
    finally:
        if world is not None:
            os.environ['WORLD_SIZE'] = world


def t_exit_code_of_each_way_out() -> None:
    cases: Tuple[Tuple[BaseException, int], ...] = (
        (SystemExit(), 0), (SystemExit(None), 0), (SystemExit(3), 3), (SystemExit('msg'), 1), (KeyboardInterrupt(), 130),
        (LevelNotPrepared(0, 1.0, OSError()), 1), (ValueError(), 1))
    exc: BaseException
    want: int
    for exc, want in cases:
        assert Ranks.exit_code(exc) == want, f'{exc!r}: {Ranks.exit_code(exc)}, wanted {want}'


# ---------------------------------------------------------------- precompute_levels, on a stand-in retriever

class FakeStore:
    from_disk: int = 0
    disk_bytes: int = 0

    def nbytes(self) -> int:
        return 0


class FakeSearch:
    """`precompute` raises what `bad` holds for a level; the levels of `empty` have no grid."""

    def __init__(self, bad: Dict[int, BaseException], empty: Tuple[int, ...]) -> None:
        self.bad: Dict[int, BaseException] = bad
        self.feature_store: FakeStore = FakeStore()
        self.levels: SimpleNamespace = SimpleNamespace(geometry=lambda lv: ([], [] if lv in empty else ['grid']),
                                                       ds=lambda lv: (1.0, 4.0, 16.0)[lv])

    def precompute(self, level: int) -> Tuple[float, int]:
        if level in self.bad:
            raise self.bad[level]
        return 0.0, 3

    def level_features(self, level: int) -> Any:
        if level in self.bad:
            raise self.bad[level]
        raise AssertionError(f'level_features of L{level} was not to be called')


class FakeRetriever:
    def __init__(self, search: FakeSearch) -> None:
        self.search: FakeSearch = search

    def build(self, wsi: Any, mask: Any) -> None:
        pass


def run_precompute(levels_of: Callable[[str, Any, Any], Sequence[int]], said: List[str],
                   bad: Optional[Dict[int, BaseException]] = None, empty: Tuple[int, ...] = ()) -> Tuple[int, int]:
    """`Visits.precompute_levels` of one slide with the slide, the reader, the mask and the retriever stood in for; what it
    says goes into `said`. The module's names are put back whatever happens."""
    from locascope.training.WinEmbed import Visits               # noqa: PLC0415
    stand_ins: Dict[str, Any] = {'SafeSlide': lambda path: object(), 'SlideReader': lambda wsi: object(),
                                 'mask_keeper': lambda job, device: (lambda wsi: None)}
    kept: Dict[str, Any] = {name: getattr(Visits, name) for name in stand_ins}
    try:
        name: str
        for name, stand_in in stand_ins.items():
            setattr(Visits, name, stand_in)
        return Visits.precompute_levels([('ds', 'slideA', '/nowhere')], lambda slide: FakeRetriever(FakeSearch(bad or {}, empty)),
                                        'nojob', 'cpu', levels_of, said.append)
    finally:
        for name, original in kept.items():
            setattr(Visits, name, original)


def t_precompute_passes_over_what_does_not_apply() -> None:
    def no_position(name: str, reader: Any, mask: Any) -> Sequence[int]:
        raise RuntimeError('no position')

    said: List[str] = []
    got: Tuple[int, int] = run_precompute(no_position, said)
    assert got == (0, 0), got
    assert any('-- skipped' in line for line in said), said
    said = []
    got = run_precompute(lambda name, reader, mask: [0, 2], said, empty=(2,))
    assert got == (0, 1), got
    assert any('L2: no region holds a tile -- does not apply' in line for line in said), said


def t_precompute_level_fault_ends_the_run() -> None:
    said: List[str] = []
    got: Optional[BaseException] = raised_by(
        lambda: run_precompute(lambda name, reader, mask: [0, 1], said, bad={1: OSError('fake read')}))
    assert isinstance(got, LevelNotPrepared), repr(got)
    assert got.level == 1 and got.ds == 4.0, (got.level, got.ds)
    assert isinstance(got.cause, OSError) and got.__cause__ is got.cause, (got.cause, got.__cause__)
    assert any('slideA L1' in line and 'the run ends' in line for line in said), said


def t_precompute_non_finite_stays_floating_point_error() -> None:
    got: Optional[BaseException] = raised_by(
        lambda: run_precompute(lambda name, reader, mask: [0], [], bad={0: FloatingPointError('nan')}))
    assert type(got) is FloatingPointError, repr(got)


# ---------------------------------------------------------------- fit_proj.encode_and_sample, on a stand-in retriever

def run_fit_sampling(levels: Sequence[int], bad: Dict[int, BaseException], empty: Tuple[int, ...]) -> Tuple[Any, str]:
    """`(fit_proj.encode_and_sample of one slide, what it printed)` with the slide, the reader, the mask maker, the levels drawn and
    the retriever stood in for. The module's names are put back whatever happens."""
    from locascope.training.WinEmbed import fit_proj                   # noqa: PLC0415
    stand_ins: Dict[str, Any] = {'SafeSlide': lambda path: object(), 'SlideReader': lambda wsi: object(),
                                 'MaskMaker': lambda recipe, job, device: SimpleNamespace(mask=lambda wsi: (None,)),
                                 'drawn_levels': lambda reader, fov, mask: list(levels)}
    kept: Dict[str, Any] = {name: getattr(fit_proj, name) for name in stand_ins}
    printed: io.StringIO = io.StringIO()
    try:
        name: str
        for name, stand_in in stand_ins.items():
            setattr(fit_proj, name, stand_in)
        with contextlib.redirect_stdout(printed):
            got: Any = fit_proj.encode_and_sample([('ds', 'slideA', '/nowhere')], lambda slide: FakeRetriever(FakeSearch(bad, empty)),
                                                  {}, None, 'nojob', 'cpu', ((1, 1),), 1, 0, False)
        return got, printed.getvalue()
    finally:
        for name, original in kept.items():
            setattr(fit_proj, name, original)


def t_fit_sampling_level_fault_ends_the_run() -> None:
    got: Optional[BaseException] = raised_by(lambda: run_fit_sampling([1], {1: OSError('fake read')}, ()))
    assert isinstance(got, LevelNotPrepared), repr(got)
    assert got.level == 1 and got.ds == 4.0, (got.level, got.ds)
    assert isinstance(got.cause, OSError) and got.__cause__ is got.cause, (got.cause, got.__cause__)


def t_fit_sampling_passes_over_a_level_where_no_tile_fits() -> None:
    sampled: Any
    printed: str
    sampled, printed = run_fit_sampling([2], {}, (2,))
    assert sampled.slides == ['slideA'] and sampled.feat_dim == 0, (sampled.slides, sampled.feat_dim)
    assert 'slideA L2: no region holds a tile -- does not apply' in printed, printed


_TESTS: Tuple[Callable[[], Optional[str]], ...] = (
    t_a_run_torchrun_did_not_start_returns_and_raises_unchanged,
    t_exit_code_of_each_way_out,
    t_precompute_passes_over_what_does_not_apply,
    t_precompute_level_fault_ends_the_run,
    t_precompute_non_finite_stays_floating_point_error,
    t_fit_sampling_level_fault_ends_the_run,
    t_fit_sampling_passes_over_a_level_where_no_tile_fits,
    t_level_fault_on_one_rank_ends_both_with_the_cause,
    t_an_exception_on_one_rank_ends_both,
    t_keyboard_interrupt_on_one_rank_ends_both,
    t_systemexit_n_keeps_its_code_and_ends_both,
    t_systemexit_0_inside_the_group_is_a_fault,
    t_return_inside_the_group_is_a_fault,
    t_nonzero_return_inside_the_group_keeps_its_code,
    t_clean_end_on_every_rank_exits_0,
    t_systemexit_0_before_the_group_exits_0,
    t_one_process_under_torchrun_leaves_too,
)


def main() -> int:
    for fn in _TESTS:
        check(fn.__name__[2:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']:
        child(sys.argv[2])
    else:
        sys.exit(main())
