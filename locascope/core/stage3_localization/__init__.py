'''Stage 3 -- localise inside a candidate. A real package: import its modules fully qualified,
`from locascope.core.stage3_localization.LocalizerSift import LocalizerSift`; a run names a method
and a recipe, `--stage3 <method>:<recipe>` (`recipe`).
'''

from typing import Any, Dict, Tuple

from locascope.core.config.ConfigIdentity import method_recipe

#: The stage-3 methods: method -> (module, its recipe table, the localizer). `--stage3 sift:default`.
METHODS: Dict[str, Tuple[str, str, str]] = {
    'sift':             ('locascope.core.stage3_localization.LocalizerSift', 'SIFT_RECIPES', 'LocalizerSift'),
    'loftr':            ('locascope.core.stage3_localization.LocalizerLoftr', 'LOFTR_RECIPES', 'LocalizerLoftr'),
    'aliked-lightglue': ('locascope.core.stage3_localization.LocalizerAlikedLightGlue', 'ALIKED_LIGHTGLUE_RECIPES',
                         'LocalizerAlikedLightGlue'),
}


def recipe(spec: str) -> Tuple[str, str, Any, type]:
    """`(method, recipe, config, localizer class)` for `<method>:<recipe>`."""
    return method_recipe(spec, METHODS)
