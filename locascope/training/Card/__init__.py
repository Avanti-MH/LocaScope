"""The factor card: one tool that measures M-card (real photo tiles, `realphoto`, validation only), M-dense (`dense`, the probe's simulated queries,
the design probe). The contract (`Contract`) is defined here; a scratch file imports this package and
registers its own providers (`@Registry.register(SOURCES, 'mine')`, then `Runner.card_run`), the repo imports nothing of scratch.

The registry tables: SOURCES (place providers), FEATURES (feature providers), METRICS, REPORTS, ROWS (the row kinds of the factor card) and the settings
table CARD_RUNS. Importing this package imports the modules that fill them (the feature modules in the order fm, phase, coae: the order of the report's rows).
"""
from __future__ import annotations

from locascope.training.Card import (CardConfig, Contract, Factors, Files, PhotoGeometry, PhaseSignals, Read, RealPhotos, Regions, Registry,   # noqa: F401
                                     Schedule)
from locascope.training.Card import Features, FeatureFm, FeaturePhase, FeatureCoae                                         # noqa: F401  (fill FEATURES)
from locascope.training.Card import SourceRealPhoto, SourceDense                                                         # noqa: F401  (fill SOURCES)
from locascope.training.Card import Metrics, FactorRows, Agree, Report, Runner                                           # noqa: F401  (fill METRICS, ROWS, REPORTS)
from locascope.training.Card.CardConfig import CARD_RUNS                                                                   # noqa: F401
from locascope.training.Card.FactorRows import ROWS                                                                       # noqa: F401
from locascope.training.Card.Features import FEATURES                                                                     # noqa: F401
from locascope.training.Card.Metrics import METRICS                                                                       # noqa: F401
from locascope.training.Card.Registry import SOURCES                                                                      # noqa: F401
from locascope.training.Card.Report import REPORTS                                                                        # noqa: F401
