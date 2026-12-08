"""Test 2: the evaluation set's invariants on one small slide (S1130809), built twice."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ExpAndVisualization.core.evalsets.sets import EVALSETS, ChecklistPlacer, EvalSet, EvalSetConfig, Pool, PoolConfig, build, identity_text
from ExpAndVisualization.core.paths import EVALSET_ROOT, TEST_OUT
from ExpAndVisualization.tests.harness import Checks

SLIDE: str = 'S1130809'
ROOT: Path = TEST_OUT / 'datasets'


def make(name: str) -> EvalSetConfig:
    """The `tile256` set on the list of that slide alone, a small pool."""
    base: EvalSetConfig = EVALSETS['tile256']
    ROOT.mkdir(parents=True, exist_ok=True)
    t: pd.DataFrame = pd.read_csv(base.photo_list, sep='\t')
    t = t[t['slide'].str.startswith(SLIDE)]
    t.to_csv(ROOT / 'photos.tsv', sep='\t', index=False)
    return dataclasses.replace(base, photo_list=ROOT / 'photos.tsv', slides=(SLIDE,), pool=PoolConfig(per_slide=400))


def ids_unchanged(ck: Checks) -> None:
    """The sets already built keep their ids: the settings of `tile256` and `fov` as `identity_text` writes them are the manifest's `config`, and their placer gives the manifest's `upstream`."""
    name: str
    for name in ('tile256', 'fov'):
        manifest: Dict[str, Any] = json.loads((EVALSET_ROOT / name / 'manifest.json').read_text())
        placer: ChecklistPlacer = ChecklistPlacer(EVALSETS[name])
        ck.ok(json.loads(identity_text(EVALSETS[name])) == manifest['config'], f'{name}: the settings are the manifest\'s config (the id does not move)')
        ck.ok(placer.upstream(sorted(placer.listed())) == manifest['upstream'], f'{name}: the placer\'s upstream is the manifest\'s upstream')


def main() -> int:
    ck: Checks = Checks('datasets')
    ids_unchanged(ck)
    cfg: EvalSetConfig = make('a')
    build(cfg, ROOT / 'a', 'fresh')
    build(cfg, ROOT / 'b', 'fresh')
    es: EvalSet = EvalSet.load(ROOT / 'a')
    q: pd.DataFrame = es.queries
    listed: int = len(pd.read_csv(cfg.photo_list, sep='\t'))
    left: pd.DataFrame = pd.read_csv(ROOT / 'a' / 'left_out.tsv', sep='\t')
    ck.ok(len(q) + len(left) == listed, f'queries {len(q)} + left out {len(left)} = listed {listed}')
    ck.ok(len(q) > 0, 'the slide has queries')
    ck.ok(bool((q['mask_frac'] > cfg.mask_min).all()), 'every positive tile has a mask share above mask_min')
    inside: List[bool] = []
    r: Any
    for r in q.itertuples():
        x: int
        y: int
        w: int
        h: int
        x, y, w, h = (int(v) for v in str(r.region).split(','))
        inside.append(x <= (r.cx - 128) * r.ds and (r.cx + 128) * r.ds <= x + w and y <= (r.cy - 128) * r.ds and (r.cy + 128) * r.ds <= y + h)
    ck.ok(all(inside), 'every positive tile lies inside its region')
    cell: str
    fractions: List[float] = []
    for cell in es.cells():
        pool: Pool = es.pool(cell)
        ck.ok(bool(np.all(pool.grey_sd >= cfg.blank_sd)), f'{cell}: no blank tile in the pool')
        fractions.append(pool.n_drawn / pool.n_population)
        ck.ok(abs(pool.n_drawn - es.manifest['f'] * pool.n_population) <= 1.0, f'{cell}: n_drawn is f x population within one tile')
        cq: pd.DataFrame = q[q['cell'] == cell]
        centres: np.ndarray = cq[['cy', 'cx']].to_numpy()
        dist: np.ndarray = np.abs(centres[:, None, :] - centres[None, :, :]).max(axis=2) + 1e9 * np.eye(len(cq))
        ck.ok(bool((dist >= cfg.same_place * cfg.tile_px).all()), f'{cell}: no two queries are the same place')
    other: EvalSet = EvalSet.load(ROOT / 'b')
    ck.ok(es.set_id == other.set_id and bool(es.queries.equals(other.queries)) and bool(np.array_equal(es.soft, other.soft)), 'the same seed rebuilds the same queries and soft shifts')
    same: bool = all(np.array_equal(es.pool(c).centres, other.pool(c).centres) and np.array_equal(es.pool(c).grey_sd, other.pool(c).grey_sd, equal_nan=True) for c in es.cells())
    ck.ok(same, 'the same seed rebuilds the same pools')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
