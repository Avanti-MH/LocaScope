"""The shared parts of the domain-gap analyses (A_phenomenon, B_intervention, C_signals, D_coae, S_phasetiles, M1Real): importing this package imports the modules that register tables, statistics and figures (`figures`, `outside`, `tolerance`
(the tolerance curves of C2): in this order); it is the one list of what is registered. `arms` (the arm constants, `run`, `run_named`), `layout` (the report folders), `coae_factors`, `signals` and `pipeline_ranks` (a reader) register nothing and are imported where they are used; `offset` and `confusion_figures` register their figures when C_signals / D_coae import them."""
from __future__ import annotations

from ExpAndVisualization.domaingap_analysis.common import figures, outside, tolerance   # noqa: F401  (register the figures, the `outside` statistic, tables and figure, the `tolerance` figure)
