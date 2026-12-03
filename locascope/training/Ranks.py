'''How a process of a training job leaves -- the ONE rule for every trainer that may run under torchrun (WinEmbed, WinViT, the fits
of WinProjFit / WinViTInit, CoAE): a trainer's entry is `sys.exit(run_ranked(main))`. The one owner of it, as `training/Resume.py` is of
the state between epochs: a trainer imports it and copies none of it, and it imports no training package (the packages stay apart).

Why: a process that raises is not over until its interpreter has shut down, and that can wait on the process group the others are
inside of (or on a dead worker pool, CoAE's Supply). The others, held up in a collective for the dead one, would be found out only by
the group's timeout (job 592907 lost the real error to it). torchrun ends its other processes when one exits non-zero (and, with
several nodes, `srun --kill-on-bad-exit=1` the other nodes'), so a process torchrun started leaves by `os._exit` -- at once, its rank,
cause and traceback printed first. A run torchrun did not start (a plain `python`: the deploy scripts' one-GPU launch, a test, a
developer's run) is left to Python: what `main` raises is raised.'''
from __future__ import annotations

import os
import sys
import traceback
from typing import Any, Callable, NoReturn, Optional

#: the exit code of a process stopped by Ctrl-C (128 + SIGINT), as a shell reports it
INTERRUPTED_EXIT: int = 130


def launched() -> bool:
    '''Whether torchrun started this process: it sets `WORLD_SIZE` for every process it starts, one process included; a plain
    `python` run has none.'''
    return 'WORLD_SIZE' in os.environ


def launched_world() -> int:
    '''How many processes torchrun started for this run (`WORLD_SIZE`; 1 when torchrun did not start it).'''
    return int(os.environ.get('WORLD_SIZE', '1'))


def in_group() -> bool:
    '''Whether this process is inside a process group (joined, not yet destroyed).'''
    import torch.distributed as dist                                # noqa: PLC0415
    return bool(dist.is_available() and dist.is_initialized())


def exit_code(exc: BaseException) -> int:
    '''The exit code a process leaving by `exc` reports: `SystemExit`'s own (None -> 0, a message -> 1),
    `INTERRUPTED_EXIT` for `KeyboardInterrupt`, 1 for anything else.'''
    if isinstance(exc, SystemExit):
        code: Any = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    if isinstance(exc, KeyboardInterrupt):
        return INTERRUPTED_EXIT
    return 1


def leave(code: int, why: str, exc: Optional[BaseException]) -> NoReturn:
    '''End THIS process now with `code`: one line naming the rank and `why`, then `exc`'s traceback (its chained
    cause included) when there is one, both on stderr, flushed; then `os._exit`, which does not wait for the
    interpreter's shutdown (that waits on the process group). torchrun ends the other processes when one exits non-zero.'''
    sys.stdout.flush()
    rank: str = os.environ.get('RANK', '?')
    print(f'rank {rank}: leaving with exit {code}: {why}', file=sys.stderr, flush=True)
    if exc is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    sys.stderr.flush()
    os._exit(code)


def run_ranked(main: Callable[[], int]) -> int:
    '''`main()`, so that no process torchrun started can leave without ending the job at once, its cause printed (the module's
    docstring says why). Under torchrun, whatever the number of processes:
      - anything raised -- an Exception, `Context.LevelNotPrepared` (a BaseException on purpose), KeyboardInterrupt,
        SystemExit(n != 0) -- prints the rank, the cause and the traceback and leaves by `os._exit(exit_code)`;
      - a return, or an end with code 0 (SystemExit(0) / SystemExit(None)), is clean only OUTSIDE a process group (`main` left it,
        or never joined one, e.g. `--help`); inside one it is a fault and leaves at once with the returned code, 1 for a 0 (the
        others would wait for this one forever: torchrun does not end them for a 0).
    Not started by torchrun: `main()` as it is.'''
    if not launched():
        return main()
    try:
        code: int = main()
    except BaseException as exc:                                    # noqa: BLE001  (every way out; see above)
        out: int = exit_code(exc)
        if out == 0:
            if not in_group():
                raise                                               # a clean end on every process alike
            assert isinstance(exc, SystemExit)                      # only a SystemExit reports 0
            leave(1, f'{type(exc).__name__}({exc.code!r}) while still in the process group: '
                     'the others would wait for this process', exc)
        leave(out, f'{type(exc).__name__}: {exc}', exc)
    if in_group():
        leave(code or 1, f'main returned {code} while still in the process group (it must leave it first): '
                         'the others would wait for this process', None)
    return code
