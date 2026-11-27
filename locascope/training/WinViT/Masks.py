'''The masks of the reconstruction (`Aux.CrossDecoder`): which of a query's `a x b` tiles the decoder does not see. A strategy in a registry.

    MASKS[name](a, b, ratio, rng) -> [a, b] bool, True = masked

`draw_mask` picks a strategy uniformly and a ratio from U(0.3, 0.7) and makes the result legal: at least one tile masked, at least two visible.
`checker` ignores the ratio (a checkerboard of random phase).
'''
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

MaskFn = Callable[[int, int, float, np.random.Generator], np.ndarray]

#: the ratio of masked tiles is drawn from this range
RATIO_RANGE: Tuple[float, float] = (0.3, 0.7)
#: the fewest tiles that stay visible
MIN_VISIBLE: int = 2


def _target(a: int, b: int, ratio: float) -> int:
    '''How many tiles of `a x b` to mask for `ratio`: at least 1, at most all but `MIN_VISIBLE`.'''
    return int(min(max(int(round(ratio * a * b)), 1), a * b - MIN_VISIBLE))


def mask_random(a: int, b: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    '''Tiles chosen at random.'''
    m: np.ndarray = np.zeros(a * b, dtype=bool)
    m[rng.choice(a * b, size=_target(a, b, ratio), replace=False)] = True
    return m.reshape(a, b)


def mask_checker(a: int, b: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    '''A checkerboard whose phase is drawn (`ratio` is not used).'''
    phase: int = int(rng.integers(0, 2))
    rows: np.ndarray = np.arange(a)[:, None]
    cols: np.ndarray = np.arange(b)[None, :]
    return ((rows + cols + phase) % 2 == 0)


def _makes_three(m: np.ndarray, r: int, c: int) -> bool:
    '''Would masking tile (r, c) of `m` make three masked tiles in a row, in a line or in a column?'''
    a, b = m.shape
    for dr, dc in ((0, 1), (1, 0)):
        count: int = 1
        for sign in (-1, 1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < a and 0 <= cc < b and m[rr, cc]:
                count += 1
                rr, cc = rr + sign * dr, cc + sign * dc
        if count >= 3:
            return True
    return False


def mask_run2(a: int, b: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    '''Small runs of one or two neighbouring tiles (along a row or a column), never three in a line, until the ratio is reached.'''
    m: np.ndarray = np.zeros((a, b), dtype=bool)
    want: int = _target(a, b, ratio)
    for _ in range(50 * a * b):
        if int(m.sum()) >= want:
            break
        r: int = int(rng.integers(0, a))
        c: int = int(rng.integers(0, b))
        if m[r, c] or _makes_three(m, r, c):
            continue
        m[r, c] = True
        if rng.integers(0, 2) == 1 and int(m.sum()) < want:
            dr, dc = (0, 1) if rng.integers(0, 2) == 0 else (1, 0)
            if r + dr < a and c + dc < b and not m[r + dr, c + dc] and not _makes_three(m, r + dr, c + dc):
                m[r + dr, c + dc] = True
    return m


MASKS: Dict[str, MaskFn] = {'random': mask_random, 'checker': mask_checker, 'run2': mask_run2}


def legal(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    '''`m` with at least one masked tile and at least `MIN_VISIBLE` visible ones (tiles drawn at random are changed when it is not).'''
    flat: np.ndarray = m.reshape(-1).copy()
    n: int = int(flat.size)
    while int(flat.sum()) > n - MIN_VISIBLE:
        flat[rng.choice(np.flatnonzero(flat))] = False
    if int(flat.sum()) == 0:
        flat[int(rng.integers(0, n))] = True
    return flat.reshape(m.shape)


def draw_mask(a: int, b: int, rng: np.random.Generator) -> Tuple[str, np.ndarray]:
    '''`(strategy name, [a, b] bool)`: a strategy of `MASKS` uniformly, a ratio from `RATIO_RANGE`.'''
    name: str = sorted(MASKS)[int(rng.integers(0, len(MASKS)))]
    ratio: float = float(rng.uniform(*RATIO_RANGE))
    return name, legal(MASKS[name](a, b, ratio, rng), rng)
