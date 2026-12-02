"""The decorator every registry table of the evaluation framework is filled with (`core.features.registry.FEATURES`, `core.evalsets.sets.TILE_PICKERS`, `core.evalsets.domains.DOMAINS`, `core.slides.homographies.H_SOURCES`, ...). A module run with `python -m` must not be imported by any other module: the same file would run twice and register twice, which is an error."""
from __future__ import annotations

from typing import Any, Callable, Dict


def register(table: Dict[str, Any], key: str) -> Callable[[Any], Any]:
    """The decorator of a registry: puts the class or factory under `key` in `table` (a key twice is an error)."""
    def put(item: Any) -> Any:
        if key in table:
            raise ValueError(f'{key!r} is registered twice')
        table[key] = item
        return item
    return put
