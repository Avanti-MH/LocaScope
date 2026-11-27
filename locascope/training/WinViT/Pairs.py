'''The pairs of tiles the `adjacent` loss is taken on (`Losses.adjacent_loss`, `Aux.PairHead`): two tokens of two windows of the slide, and which side of
the first the second stands on, or that they are not adjacent. A strategy in a registry.

    PAIRS[name](visit, fov, count, rng) -> PairSet | None

`shifted_windows`: the two tokens of a pair come from two windows of the same grid, the second shifted from the first by a random whole number of tiles.
Inside one window the RoPE of the self-attention lets a token carry its own place in the window, and a head that subtracts two of them answers right with
no thought of the tissue; the shift is unknown to the head, so the place in the window says nothing of the relative place on the slide. Both windows are
true windows of the slide (the inference's input: nothing shuffled, nothing swapped). A third window far from the first gives the easy "not adjacent".
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from locascope.training.WinViT.Negatives import WinViTFov, WinViTVisit, shape_at

#: the eight sides, (d row, d col) of the second tile from the first; class 8 is NOT ADJACENT
SIDES: Tuple[Tuple[int, int], ...] = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
NOT_ADJACENT: int = 8
#: two tiles whose features are this alike (cosine) are not paired: blank or uniform tissue has no side to tell
MAX_COSINE: float = 0.98
#: draws of the shifted window and of the far one before the FoV gives no pairs (or no far pairs)
TRIES: int = 8
#: the Chebyshev distance (tiles) of the "not adjacent, near" pairs
NEAR_RANGE: Tuple[int, int] = (2, 3)


@dataclass
class PairSet:
    '''The windows the pairs are cut from and the pairs: `raw` `[W, a, b, F]` (W = 2 or 3: the first, the shifted one, the far one), `origin` `[W, 2]`
    int64 the (row, col) of each window on the grid, `first` / `second` `[P, 2]` int64 (window, token) of each ordered pair, `label` `[P]` int64
    (0..8), `kind` `[P]` int64 (0 adjacent, 1 not adjacent and near, 2 not adjacent and far).'''
    raw: torch.Tensor
    origin: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    label: torch.Tensor
    kind: torch.Tensor


def side_label(d_row: int, d_col: int) -> int:
    '''The class of a second tile `(d_row, d_col)` tiles from the first: its side, or `NOT_ADJACENT` (the same tile does not come here).'''
    if max(abs(d_row), abs(d_col)) == 1:
        return SIDES.index((d_row, d_col))
    return NOT_ADJACENT


def _cells(origin: Tuple[int, int], a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
    '''`(rows, cols)` `[a * b]` of the grid cells of a window\'s tokens, row-major.'''
    p: np.ndarray = np.arange(a * b)
    return origin[0] + p // b, origin[1] + p % b


def _cosine(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    '''`[n, F]`, `[m, F]` -> `[n, m]` cosines on the host.'''
    return (F.normalize(x.float(), dim=-1) @ F.normalize(y.float(), dim=-1).T).cpu().numpy()


def _take(cand: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    '''`count` rows of `cand` `[k, 2]` without replacement (all of them when there are fewer).'''
    if count <= 0 or not len(cand):
        return cand[:0]
    return cand[rng.choice(len(cand), size=min(count, len(cand)), replace=False)]


def draw_pairs(visit: WinViTVisit, fov: WinViTFov, count: int, rng: np.random.Generator) -> Optional[PairSet]:
    '''About `count` pairs of one FoV (see the module docstring): half adjacent (the 8 sides alike), a quarter not adjacent and near, a quarter not
    adjacent and far; half of the pairs with the two windows swapped. None when the grid is too small for a shifted window or no adjacent pair is there.'''
    region, lattice, row, col, rot = fov.where.answers[0][0]
    a, b = shape_at(fov, rot)
    grid: torch.Tensor = visit.grids[(region, lattice)]
    n_rows: int = int(grid.shape[0])
    n_cols: int = int(grid.shape[1])
    if n_rows < a or n_cols < b:
        return None
    shifted: Optional[Tuple[int, int]] = None
    for _ in range(TRIES):
        d_row: int = int(rng.integers(-(a - 1), a))
        d_col: int = int(rng.integers(-(b - 1), b))
        if (d_row, d_col) != (0, 0) and 0 <= row + d_row <= n_rows - a and 0 <= col + d_col <= n_cols - b:
            shifted = (row + d_row, col + d_col)
            break
    if shifted is None:
        return None
    far: Optional[Tuple[int, int]] = None
    for _ in range(TRIES):
        r3: int = int(rng.integers(0, n_rows - a + 1))
        c3: int = int(rng.integers(0, n_cols - b + 1))
        if abs(r3 - row) >= 2 * a or abs(c3 - col) >= 2 * b:
            far = (r3, c3)
            break
    origins: List[Tuple[int, int]] = [(int(row), int(col)), shifted] + ([far] if far is not None else [])
    raw: torch.Tensor = torch.stack([grid[r:r + a, c:c + b] for r, c in origins])                         # [W, a, b, F]
    tokens: torch.Tensor = raw.reshape(len(origins), a * b, -1)
    r1, c1 = _cells(origins[0], a, b)
    r2, c2 = _cells(origins[1], a, b)
    d_r: np.ndarray = r2[None, :] - r1[:, None]
    d_c: np.ndarray = c2[None, :] - c1[:, None]
    cheb: np.ndarray = np.maximum(np.abs(d_r), np.abs(d_c))
    ok: np.ndarray = _cosine(tokens[0], tokens[1]) <= MAX_COSINE
    picked: List[Tuple[int, int, int, int, int]] = []                                  # (window, token, window, token, kind)
    for s_r, s_c in SIDES:
        for u, v in _take(np.argwhere((d_r == s_r) & (d_c == s_c) & ok), count // 16, rng).tolist():
            picked.append((0, u, 1, v, 0))
    if not picked:
        return None
    near: np.ndarray = (cheb >= NEAR_RANGE[0]) & (cheb <= NEAR_RANGE[1]) & ok
    for u, v in _take(np.argwhere(near), count // 4, rng).tolist():
        picked.append((0, u, 1, v, 1))
    if far is not None:
        for u, v in _take(np.argwhere(_cosine(tokens[0], tokens[2]) <= MAX_COSINE), count // 4, rng).tolist():
            picked.append((0, u, 2, v, 2))
    first: List[Tuple[int, int]] = []
    second: List[Tuple[int, int]] = []
    label: List[int] = []
    kind: List[int] = []
    for w_f, t_f, w_s, t_s, k in picked:
        if int(rng.integers(0, 2)) == 1:                                               # the two windows' roles are symmetric
            w_f, t_f, w_s, t_s = w_s, t_s, w_f, t_f
        row_f, col_f = origins[w_f][0] + t_f // b, origins[w_f][1] + t_f % b
        row_s, col_s = origins[w_s][0] + t_s // b, origins[w_s][1] + t_s % b
        first.append((w_f, t_f))
        second.append((w_s, t_s))
        label.append(side_label(row_s - row_f, col_s - col_f))
        kind.append(k)
    return PairSet(raw=raw, origin=torch.tensor(origins, dtype=torch.int64), first=torch.tensor(first, dtype=torch.int64),
                   second=torch.tensor(second, dtype=torch.int64), label=torch.tensor(label, dtype=torch.int64), kind=torch.tensor(kind, dtype=torch.int64))


#: strategy name -> the function that draws the pairs of a FoV
PAIRS: Dict[str, Callable[[WinViTVisit, WinViTFov, int, np.random.Generator], Optional[PairSet]]] = {'shifted_windows': draw_pairs}
