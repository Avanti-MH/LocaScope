# DISPOSABLE (2026-12-04, spec_scorespeed): compares the leaves of two score cache roots; delete it with results/cache/speed_* once the speed-up steps are verified.
"""Compare the leaves (npz files) of two score cache roots array by array: `python -u -m ExpAndVisualization.compare_leaves <root a> <root b> [tol]`.

A root is a directory under `SCORE_CACHE` (`EXPVIS_SCORE_CACHE` names it for a run). An array is SAME when its bytes are equal; a float array that differs is a DIFF, and fails
unless every difference is within `tol` (no `tol`: any difference fails). Records are not read (they hold `job` and `seconds`, which differ by design). Nothing is written.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ExpAndVisualization.core.paths import SCORE_CACHE


def feature_of(rel: Path) -> str:
    """The `feature=<tag>` part of a leaf's relative path ('' when it has none)."""
    part: str
    for part in rel.parts:
        if part.startswith('feature='):
            return part
    return ''


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print('usage: python -u -m ExpAndVisualization.compare_leaves <root a> <root b> [tol]', flush=True)
        return 2
    a: Path = SCORE_CACHE / sys.argv[1]
    b: Path = SCORE_CACHE / sys.argv[2]
    tol: Optional[float] = float(sys.argv[3]) if len(sys.argv) == 4 else None
    files: List[Path] = sorted(p.relative_to(a) for p in a.rglob('*.npz'))
    failed: bool = False
    same: int = 0
    diff: int = 0
    n_same: Dict[str, int] = {}
    n_diff: Dict[str, int] = {}
    worst: Dict[str, float] = {}
    rel: Path
    for rel in files:
        tag: str = feature_of(rel)
        n_same.setdefault(tag, 0)
        n_diff.setdefault(tag, 0)
        worst.setdefault(tag, 0.0)
        if not (b / rel).exists():
            print(f'MISSING in b: {rel}', flush=True)
            failed = True
            continue
        za: np.lib.npyio.NpzFile = np.load(a / rel)
        zb: np.lib.npyio.NpzFile = np.load(b / rel)
        if set(za.files) != set(zb.files):
            print(f'KEYS differ: {rel}: a {sorted(za.files)} b {sorted(zb.files)}', flush=True)
            failed = True
            continue
        k: str
        for k in sorted(za.files):
            x: np.ndarray = za[k]
            y: np.ndarray = zb[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                print(f'SHAPE/DTYPE {rel} {k}: a {x.shape} {x.dtype} b {y.shape} {y.dtype}', flush=True)
                failed = True
                n_diff[tag] += 1
                diff += 1
                continue
            if x.tobytes() == y.tobytes():
                same += 1
                n_same[tag] += 1
                continue
            diff += 1
            n_diff[tag] += 1
            if x.dtype.kind in 'fc':
                nan_same: bool = bool(np.array_equal(np.isnan(x), np.isnan(y)))
                d: float = float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if nan_same else float('inf')
                n_el: int = int(np.sum(~((x == y) | (np.isnan(x) & np.isnan(y)))))
                print(f'DIFF {rel} {k}: {n_el} of {x.size} elements, max |a-b| {d:.3e}', flush=True)
                worst[tag] = max(worst[tag], d)
                if tol is None or d > tol:
                    failed = True
            else:
                print(f'DIFF (not float) {rel} {k}', flush=True)
                failed = True
    extra: List[Path] = sorted(p.relative_to(b) for p in b.rglob('*.npz') if not (a / p.relative_to(b)).exists())
    for rel in extra:
        print(f'EXTRA in b: {rel}', flush=True)
    tag_: str
    for tag_ in sorted(n_same):
        print(f'{tag_}: {n_same[tag_]} arrays SAME, {n_diff[tag_]} DIFF, max {worst[tag_]:.3e}', flush=True)
    print(f'compared {len(files)} files, {same} arrays SAME, {diff} arrays DIFF', flush=True)
    print('FAILED (exit 1)' if failed else 'ALL PASS', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
