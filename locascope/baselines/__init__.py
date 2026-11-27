'''Baselines -- methods a pipeline has to beat, each one module with its recipe table. A real package: import its modules fully qualified,
`from locascope.baselines.FullScan import FullScan`; a run names a method and a recipe, `--baseline <method>:<recipe>` (`recipe`).
'''

from typing import Any, Dict, Tuple

from locascope.core.config.ConfigIdentity import method_recipe

#: The baselines: method -> (module, its recipe table, the class that runs it). `--baseline fullscan:ds8`.
METHODS: Dict[str, Tuple[str, str, str]] = {
    'fullscan': ('locascope.baselines.FullScan', 'FULLSCAN_RECIPES', 'FullScan'),
}


def recipe(spec: str) -> Tuple[str, str, Any, type]:
    """`(method, recipe, config, class)` for `<method>:<recipe>`."""
    return method_recipe(spec, METHODS)
