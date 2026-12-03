"""The feature providers of the evaluation framework: `FEATURES` (prefix -> family), `build_feature`, `feature_identity`, `score_kind`, `Memo`. Importing this package imports the modules that
fill `FEATURES` (fm, phase, coae, sig, img: in this order); it is the one list of what is registered."""
from __future__ import annotations

from ExpAndVisualization.core.features.registry import FEATURES, Memo, build_feature, feature_identity, release_memos, score_kind, split_feature    # noqa: F401
from ExpAndVisualization.core.features import fm, phase, coae, sig, img                                                    # noqa: F401  (fill FEATURES)
