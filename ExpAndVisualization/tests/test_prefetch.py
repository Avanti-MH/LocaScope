"""Test: the release of the feature memos and the bounded work made ahead (`scoring.prefetch`). Pure Python: no GPU, no slide."""
from __future__ import annotations

import sys
import time
from typing import Dict, List, Tuple

from ExpAndVisualization.core.features.registry import Memo, release_memos
from ExpAndVisualization.core.scoring.prefetch import prefetched
from ExpAndVisualization.tests.harness import Checks


def main() -> int:
    ck: Checks = Checks('prefetch')
    # the memo
    calls: List[int] = []
    m: Memo = Memo(lambda x: (calls.append(1), len(x))[1])
    a: List[int] = [1, 2]
    b: List[int] = [1, 2]
    m(a)
    m(a)
    ck.ok(len(calls) == 1, 'the same object is made once')
    m(b)
    ck.ok(len(calls) == 2, 'an equal but other object is made again')
    release_memos()
    ck.ok(m.key is None and m.value is None, 'release_memos lets the input go')
    m(b)
    ck.ok(len(calls) == 3, 'after a release it is made again')

    # the work made ahead
    made: List[int] = []
    alive: Dict[str, int] = {'now': 0, 'peak': 0}

    def make(j: int) -> int:
        alive['now'] += 1
        alive['peak'] = max(alive['peak'], alive['now'])
        made.append(j)
        time.sleep(0.01)
        return j * 10

    got: List[Tuple[int, int]] = []
    j: int
    r: int
    for j, r in prefetched(list(range(6)), make, 1):
        got.append((j, r))
        time.sleep(0.03)
        alive['now'] -= 1
    ck.ok(got == [(k, k * 10) for k in range(6)], 'the jobs come in order with their results')
    ck.ok(alive['peak'] <= 2, 'at most ahead + 1 results are alive')
    ck.ok([x for _, x in prefetched([1, 2], lambda k: k, 0)] == [1, 2], 'ahead 0 makes each job when it is asked for')

    def bad(k: int) -> int:
        if k == 1:
            raise RuntimeError('boom')
        return k

    raised: bool = False
    try:
        list(prefetched([0, 1, 2], bad, 1))
    except RuntimeError:
        raised = True
    ck.ok(raised, 'an error of the producer is raised to the consumer')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
