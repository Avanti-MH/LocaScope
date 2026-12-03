"""Work made ahead on one thread: `prefetched(jobs, make, ahead)` yields (job, make(job)) in the order of `jobs`, with at most `ahead` + 1 results alive (made or being made, and
not yet given back by the consumer). The consumer gives a result back by asking for the next one. No queue of its own bounds memory: the permits do."""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Iterator, Sequence, Tuple, TypeVar

J = TypeVar('J')
R = TypeVar('R')
_DONE: object = object()


def prefetched(jobs: Sequence[J], make: Callable[[J], R], ahead: int) -> Iterator[Tuple[J, R]]:
    if ahead <= 0:
        job: J
        for job in jobs:
            yield job, make(job)
        return
    permits: threading.Semaphore = threading.Semaphore(ahead + 1)
    out: 'queue.Queue[Any]' = queue.Queue()
    stop: threading.Event = threading.Event()

    def run() -> None:
        try:
            j: J
            for j in jobs:
                permits.acquire()
                if stop.is_set():
                    return
                out.put((j, make(j), None))
        except BaseException as exc:               # handed to the consumer, which raises it
            out.put((None, None, exc))
        finally:
            out.put(_DONE)

    thread: threading.Thread = threading.Thread(target=run, name='prefetch', daemon=True)
    thread.start()
    try:
        while True:
            item: Any = out.get()
            if item is _DONE:
                break
            if item[2] is not None:
                raise item[2]
            yield item[0], item[1]
            del item                               # the consumer is done with it
            permits.release()
    finally:
        stop.set()
        permits.release()                          # a producer waiting for a permit wakes and stops
        thread.join()
