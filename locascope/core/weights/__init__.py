"""The weights registry: `<Family>/<file>` names and where their files are (`Registry`). Imports no torch."""

from locascope.core.weights.Registry import (CLASSIFIER, COAE, FAMILIES, OVERLAY_ENV, PROTOTYPE, TIERS, WINCONV, WINVIT,
                                             AmbiguousWeights, MissingWeights, WeightFamily, candidates, check_name,
                                             find, require, resolve_weights, split_name)

__all__ = ['AmbiguousWeights', 'CLASSIFIER', 'COAE', 'FAMILIES', 'MissingWeights', 'OVERLAY_ENV', 'PROTOTYPE', 'TIERS',
           'WINCONV', 'WINVIT', 'WeightFamily', 'candidates', 'check_name', 'find', 'require', 'resolve_weights', 'split_name']
