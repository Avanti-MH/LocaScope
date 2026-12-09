#!/usr/bin/env python3
"""The weights files that are in use, as they are on this machine (weights tier of the `config` suite).

    python tests/test_weights_deployed.py

No GPU, no model: names are resolved to files, nothing is loaded.

WHAT THIS DEFENDS
-----------------
    recipes     every checkpoint a prototype, classifier or winembed recipe names is in model_weights/
    CoAE        every training directory in use has its last epoch there, in one tier
    layout      every file under model_weights/{deploy,ablation}/stage<N>/ sits where its own name resolves to
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from locascope import paths
from locascope.cli.bench.BenchCommon import weights_of_config
from locascope.core.stage1_estimation.ClassifierEstMpp import CLASSIFIER_RECIPES
from locascope.core.stage1_estimation.PrototypeEstMpp import PROTOTYPE_RECIPES
from locascope.core.stage2_retrieval.RetrieverWinEmbed import WINEMBED_RECIPES
from locascope.core.weights import COAE, FAMILIES, TIERS, require, split_name

_RESULTS: List[Tuple[str, Optional[Exception]]] = []

#: the CoAE training directories in use (result/CoaeTrain/<dir>); each is read at its last epoch, 2
_BENCH_REAL: str = 'large-mix-vref-sims-bench+bench-real'
COAE_DIRS: Tuple[str, ...] = (
    f'{_BENCH_REAL}-uni2-wrecon0', f'{_BENCH_REAL}-uni2-vnce', f'{_BENCH_REAL}-uni2', 'large-mix-vref-uni2-nce',
    f'{_BENCH_REAL}-uni2-wpool0-vnce', f'{_BENCH_REAL}-uni2-vnceonly', 'large-mix-vref-nce',
    f'{_BENCH_REAL}-uni2-vnce-seed1', 'large-mix-vref', f'{_BENCH_REAL}-wrecon0')


def check(name: str, fn: Callable[[], str]) -> None:
    try:
        out: str = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}   {out}')
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


def say(found: Dict[str, str]) -> None:
    name: str
    for name in sorted(found):
        print(f'        {name} -> {found[name]}')


def t_every_recipe_has_its_checkpoints() -> str:
    names: List[str] = []
    table: Dict[str, Any]
    for table in (PROTOTYPE_RECIPES, CLASSIFIER_RECIPES, WINEMBED_RECIPES):
        cfg: Any
        for cfg in table.values():
            names.extend(weights_of_config(cfg))
    found: Dict[str, str] = require(sorted(set(names)))
    say(found)
    return f'{len(found)} files'


def t_every_coae_directory_in_use_has_its_last_epoch() -> str:
    found: Dict[str, str] = require([f'{COAE}/{d}/epoch2.pt' for d in COAE_DIRS])
    say(found)
    return f'{len(found)} files'


def t_every_file_in_model_weights_is_where_its_name_resolves() -> str:
    seen: Dict[str, str] = {}
    tier: str
    for tier in TIERS:
        stage: int
        for stage in sorted({f.stage for f in FAMILIES.values()}):
            top: str = os.path.join(paths.MODEL_WEIGHTS_DIR, tier, f'stage{stage}')
            folder: str
            files: List[str]
            for folder, _, files in os.walk(top):
                file: str
                for file in files:
                    path: str = os.path.join(folder, file)
                    name: str = os.path.relpath(path, top)
                    assert split_name(name)[0].stage == stage, f'{path}: its family is read from another stage folder'
                    assert name not in seen, f'{name} is in two tiers: {seen[name]}, {path}'
                    seen[name] = path
    assert seen, f'no weights under {paths.MODEL_WEIGHTS_DIR}'
    say(seen)
    return f'{len(seen)} files'


_TESTS: List[str] = [name for name in list(globals()) if name.startswith('t_')]


def main() -> int:
    name: str
    for name in _TESTS:
        check(name[2:].replace('_', ' '), globals()[name])
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        print('FAILED (exit 1)')
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
