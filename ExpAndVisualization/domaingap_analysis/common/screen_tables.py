"""The thesis table of a step letter that is counted from the RealTest caches: a table file (domaingap_analysis/tables/<name>.tsv, the columns core/screening.py documents)
turned into long.tsv, table.md and table_<layout>.tex in the report folder of `name` (common/layout.py). One function for A's motivating table and D's variants table."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from ExpAndVisualization.core import screen_layouts
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir

TABLE_STEP: str = 'table'          # the first command-line argument that asks a program for its table


def write_screen_table(name: str, table: Path, layouts: Tuple[str, ...]) -> int:
    """Count `table` and write its `layouts` into the report folder of `name`."""
    return screen_layouts.screen_report(table, report_dir(name), layouts, name)
