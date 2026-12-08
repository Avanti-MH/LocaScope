"""The main table and the three ablation tables of the thesis, one table file each (tables/<name>.tsv, the columns core/screening.py documents), counted from the caches
(`screening.measure`), joined with the measured numbers (core/measurements.py) and written by the layouts of core/screen_layouts.py. A line whose run is not in the cache yet
is a TODO row; nothing waits for it.
    python -m ExpAndVisualization.main_table.report [main,stage1,stage3,vit_size|all]     -> results/main_table/<name>/{long.tsv,table.md,table_<layout>.tex}"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from ExpAndVisualization.core import measurements
from ExpAndVisualization.core.paths import report_root
from ExpAndVisualization.core.screen_layouts import render
from ExpAndVisualization.core.screening import Population, measure
from locascope.paths import MODEL_WEIGHTS_DIR

OUT: Path = report_root('main_table')
TABLE_DIR: Path = Path(__file__).parent / 'tables'
WINVIT_WEIGHTS: Path = Path(MODEL_WEIGHTS_DIR) / 'ablation' / 'stage2' / 'WinViT'
DEPLOY_WINVIT: Path = Path(MODEL_WEIGHTS_DIR) / 'deploy' / 'stage2' / 'WinViT'
#: the table file's s2 prefix -> the WinViT checkpoint whose parameters the size table counts
PARAM_FILES: Dict[str, Path] = {
    'winembed-Uni2CoAE-xP2-cls-edge1024-vit512-RankInfoNCE-SubJitter-': WINVIT_WEIGHTS / 'pure-train--Uni2CoAE+xP2--cls--vit512-RankInfoNCE+SubJitter--best.pt',
    'winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-': DEPLOY_WINVIT / 'pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SubJitter--best.pt'}
STATE_KEYS: Tuple[str, ...] = ('model', 'state_dict')       # the entries of a checkpoint object that hold the weights


def tensor_sizes(obj: Any) -> List[int]:
    """The element counts of every tensor in `obj` (a tensor, or dicts / lists / tuples of them, walked)."""
    import torch      # noqa: PLC0415  (only the size table needs torch)
    if isinstance(obj, torch.Tensor):
        return [int(obj.numel())]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in tensor_sizes(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in tensor_sizes(v)]
    return []


def params_of(path: Path) -> int:
    """The parameters of a checkpoint: every tensor of its state dict summed (the object's 'model' or 'state_dict' entry when it has one, else the object; nested dicts
    walked). No tensor found: ValueError (the file's layout is not the one expected)."""
    import torch      # noqa: PLC0415
    obj: Any = torch.load(path, map_location='cpu', weights_only=True)      # tensors and plain containers only; a file that needs more is reported, not loaded unsafely
    key: str
    for key in STATE_KEYS:
        if isinstance(obj, dict) and key in obj:
            obj = obj[key]
            break
    sizes: List[int] = tensor_sizes(obj)
    if not sizes:
        keys: List[str] = sorted(str(k) for k in obj) if isinstance(obj, dict) else [type(obj).__name__]
        raise ValueError(f'{path}: no tensor found in the checkpoint (top-level keys {keys})')
    return sum(sizes)


def add_params(long: pd.DataFrame) -> pd.DataFrame:
    """`long` with the column `params` (NaN where PARAM_FILES has no file for the line's s2)."""
    out: pd.DataFrame = long.copy()
    out['params'] = float('nan')
    counted: Dict[Path, int] = {}
    i: int
    for i in range(len(out)):
        s2: str = str(out.iloc[i]['s2'])
        prefix: str
        for prefix in PARAM_FILES:
            if s2.startswith(prefix):
                path: Path = PARAM_FILES[prefix]
                if path not in counted:
                    counted[path] = params_of(path)
                out.iloc[i, out.columns.get_loc('params')] = float(counted[path])
    return out


@dataclass(frozen=True)
class MainTable:
    file: str                                          # under TABLE_DIR
    layouts: Tuple[str, ...]                           # screen_layouts.LAYOUTS keys, the first is the thesis's
    measures: Tuple[str, ...] = ()                     # measurements.MEASURES keys attached before rendering
    extra: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None    # more columns the table's layout reads


TABLES: Dict[str, MainTable] = {
    'main': MainTable('main.tsv', ('main', 'long', 'time'), ('pc_timing',)),
    'stage1': MainTable('stage1.tsv', ('grid', 'long', 'time')),
    'stage3': MainTable('stage3.tsv', ('stage3', 'long', 'time')),
    'vit_size': MainTable('vit_size.tsv', ('size', 'long', 'time'), ('map_size',), add_params)}


def write(name: str) -> int:
    """Count, join and render the table `name` of TABLES into OUT / name."""
    t: MainTable = TABLES[name]
    long: pd.DataFrame
    pops: Dict[str, Population]
    long, pops = measure(TABLE_DIR / t.file)
    m: str
    for m in t.measures:
        long = measurements.attach(long, m)
    if t.extra is not None:
        long = t.extra(long)
    render(long, pops, t.layouts, OUT / name, name)
    return 0


def main() -> int:
    """argv: table names (comma separated) or 'all' (default)."""
    names: List[str] = list(TABLES) if len(sys.argv) < 2 or sys.argv[1] == 'all' else sys.argv[1].split(',')
    unknown: List[str] = [n for n in names if n not in TABLES]
    if unknown:
        raise SystemExit(f'tables {unknown} are not in {sorted(TABLES)}')
    rc: int = 0
    n: str
    for n in names:
        rc = max(rc, write(n))
    return rc


if __name__ == '__main__':
    sys.exit(main())
