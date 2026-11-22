"""The decorator every registry table of the card package is filled with, and the table of the place providers (the other tables live with their
modules: `Features.FEATURES`, `Metrics.METRICS`, `FactorRows.ROWS`, `Report.REPORTS`)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict

import torch

if TYPE_CHECKING:
    from locascope.training.Card.CardConfig import CardRun
    from locascope.training.Card.Contract import LocationProvider

SOURCES: Dict[str, Callable[[torch.device, 'CardRun'], 'LocationProvider']] = {}      # key -> builder of the place provider of a run


def register(table: Dict[str, Any], key: str) -> Callable[[Any], Any]:
    """The decorator of a registry: puts the class or factory under `key` in `table` (a key twice is an error)."""
    def put(item: Any) -> Any:
        if key in table:
            raise ValueError(f'{key!r} is registered twice')
        table[key] = item
        return item
    return put
