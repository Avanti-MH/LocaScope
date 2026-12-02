"""The cell scorers of the evaluation framework: `scorer.SCORERS` (evaluation-set mode -> the scorer that writes the score files). Importing this package imports the modules that
fill `SCORERS` (scorer, windows: in this order); it is the one list of what is registered."""
from __future__ import annotations

from ExpAndVisualization.core.scoring import scorer, windows         # noqa: F401  (fill SCORERS)
