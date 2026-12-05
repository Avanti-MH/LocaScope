"""How well CoAE's heads predict their own target descriptors on a set of views: `pairs` (where the views and their targets come from: the registries `PAIR_SOURCES`,
`PHOTO_LISTS`), `fidelity` (the statistics, pure torch / numpy), `measure` (the arms, one forward for all of them, the rows) and `sheet` (the sample sheet of the real-photo
pairs). Used by `domaingap_analysis/X_stain.py`."""
from __future__ import annotations

from ExpAndVisualization.core.heads import pairs      # noqa: F401
