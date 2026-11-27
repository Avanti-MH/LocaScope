'''Stage 3 -- localise inside a candidate. A real package: import its modules fully qualified,
`from locascope.core.stage3_localization.LocalizerSift import LocalizerSift`; a run names a method
and a recipe, `--stage3 <method>:<recipe>` (`recipe`), optionally behind `x<N>:` (the fit is made at N times
the candidate set's ds: `x2:sift:ncc-stop-magsac`).
'''

import dataclasses
import importlib
import re
from typing import Any, Dict, Optional, Pattern, Tuple

from locascope.core.config.ConfigIdentity import method_recipe

#: The stage-3 methods: method -> (module, its recipe table, the localizer). `--stage3 sift:default`.
METHODS: Dict[str, Tuple[str, str, str]] = {
    'sift':             ('locascope.core.stage3_localization.LocalizerSift', 'SIFT_RECIPES', 'LocalizerSift'),
    'loftr':            ('locascope.core.stage3_localization.LocalizerLoftr', 'LOFTR_RECIPES', 'LocalizerLoftr'),
    'aliked-lightglue': ('locascope.core.stage3_localization.LocalizerAlikedLightGlue', 'ALIKED_LIGHTGLUE_RECIPES',
                         'LocalizerAlikedLightGlue'),
    'cascade-list':     ('locascope.core.stage3_localization.LocalizerCascadeList', 'CASCADE_LIST_RECIPES', 'LocalizerCascadeList'),
}

#: the optional `x<N>:` in front of a stage 3 text
COARSEN_PREFIX: Pattern[str] = re.compile(r'^x(\d+):')


def recipe(spec: str) -> Tuple[str, str, Any, type]:
    """`(method, recipe, config, localizer class)` for `[x<N>:]<method>:<recipe>`. `x<N>:` sets the config's `coarsen` to N (2, 4 or 8: the
    prefix is how a coarser read is asked for, so `x1:` is refused, the text without a prefix is x1); the returned method is then `x<N>-<method>`,
    which is what `Stage.id` (`<method>-<recipe>-<hex>`) files it under. Every point method's localizer is a `PointLocalizer`, which owns
    `coarsen`, so every point method takes the prefix."""
    text: str = str(spec)
    prefix: Optional['re.Match[str]'] = COARSEN_PREFIX.match(text)
    if prefix is None:
        return method_recipe(text, METHODS)
    n: int = int(prefix.group(1))
    if n == 1:
        raise ValueError(f'{spec!r}: x1 is the text without a prefix; write {text[len(prefix.group(0)):]!r}')
    method, name, cfg, cls = method_recipe(text[len(prefix.group(0)):], METHODS)
    if 'coarsen' not in {f.name for f in dataclasses.fields(cfg)}:
        raise ValueError(f'{spec!r}: {method} has no coarsen of its own (its recipe names each pass\'s); write it without x{n}:')
    return f'x{n}-{method}', name, dataclasses.replace(cfg, coarsen=n), cls


def localizer_class(cfg: Any) -> type:
    """The localizer a stage 3 config builds: the method of `METHODS` whose class's `CONFIG` is the config's class (stage 2's
    `retriever_class` for stage 3)."""
    for module_name, _, cls_name in METHODS.values():
        cls: type = getattr(importlib.import_module(module_name), cls_name)
        if cls.CONFIG is type(cfg):
            return cls
    raise KeyError(f'{type(cfg).__name__} is the config of no stage 3 method; they are {sorted(METHODS)}')
