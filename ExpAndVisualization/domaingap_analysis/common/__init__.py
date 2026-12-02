"""The shared parts of the domain-gap analyses (A-F, M1Real): importing this package imports the modules that register tables, statistics and figures (`figures`, `outside`: in this
order); it is the one list of what is registered. `arms` (the arm constants and `run`) and `pipeline_ranks` (a reader) register nothing and are imported where they are used."""
from __future__ import annotations

from ExpAndVisualization.domaingap_analysis.common import figures, outside         # noqa: F401  (register the figures, the `outside` statistic, tables and figure)
