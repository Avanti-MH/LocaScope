'''Stage 3 -- localise inside a candidate. A real package: import its modules fully qualified.

The point family is ONE localizer, `PointLocalizer`, made of phases (an extractor and a matcher, or one joint finder like
loftr; a fitter; a confirmer; ops). A run names them in one text, `--stage3 [x<N>:]<extractor>[-<matcher>]:<fitter>-<confirmer>[-<op>...]`
(`Grammar.parse`; the names are the tables of `PhaseRecipes`), optionally behind `x<N>:` (the fit is made at N times the candidate
set's ds: `x2:sift:magsac-ncc-stop`). What replaces the whole localizer is a list strategy in `METHODS` (`cascade-list`).
'''

import dataclasses
import importlib
import re
from typing import Any, Dict, Optional, Pattern, Tuple

from locascope.core.config.ConfigIdentity import method_recipe

#: The stage-3 methods that are not the point localizer: method -> (module, its recipe table, the localizer).
#: `--stage3 cascade-list:<recipe>`.
METHODS: Dict[str, Tuple[str, str, str]] = {
    'cascade-list': ('locascope.core.stage3_localization.LocalizerCascadeList', 'CASCADE_LIST_RECIPES', 'LocalizerCascadeList'),
}

#: the optional `x<N>:` in front of a stage 3 text
COARSEN_PREFIX: Pattern[str] = re.compile(r'^x(\d+):')


def _recipe(text: str) -> Tuple[str, str, Any, type]:
    '''`(method, name, config, localizer class)` of a text without the `x<N>:` prefix.'''
    head: str = text.partition(':')[0]
    if head in METHODS:
        return method_recipe(text, METHODS)
    from locascope.core.stage3_localization import Grammar                               # noqa: PLC0415
    from locascope.core.stage3_localization.PointLocalizer import PointLocalizer         # noqa: PLC0415
    method: str
    name: str
    cfg: Any
    method, name, cfg = Grammar.parse(text)
    return method, name, cfg, PointLocalizer


def recipe(spec: str) -> Tuple[str, str, Any, type]:
    """`(method, name, config, localizer class)` for `[x<N>:]<head>:<tail>` (`Grammar`). `x<N>:` sets the config's `coarsen` to N (2, 4 or 8: the
    prefix is how a coarser read is asked for, so `x1:` is refused, the text without a prefix is x1); the returned method is then `x<N>-<method>`,
    which is what `Stage.id` (`<method>-<name>-<hex>`) files it under. The point localizer owns `coarsen`, so every arm of it takes the prefix."""
    text: str = str(spec)
    prefix: Optional['re.Match[str]'] = COARSEN_PREFIX.match(text)
    if prefix is None:
        return _recipe(text)
    n: int = int(prefix.group(1))
    if n == 1:
        raise ValueError(f'{spec!r}: x1 is the text without a prefix; write {text[len(prefix.group(0)):]!r}')
    method, name, cfg, cls = _recipe(text[len(prefix.group(0)):])
    if 'coarsen' not in {f.name for f in dataclasses.fields(cfg)}:
        raise ValueError(f'{spec!r}: {method} has no coarsen of its own (its recipe names each pass\'s); write it without x{n}:')
    return f'x{n}-{method}', name, dataclasses.replace(cfg, coarsen=n), cls


def localizer_class(cfg: Any) -> type:
    """The localizer a stage 3 config builds: `PointLocalizer` for its config, else the method of `METHODS` whose class's `CONFIG` is the
    config's class (stage 2's `retriever_class` for stage 3)."""
    from locascope.core.stage3_localization.PointLocalizer import PointLocalizer, PointLocalizerConfig   # noqa: PLC0415
    if type(cfg) is PointLocalizerConfig:
        return PointLocalizer
    for module_name, _, cls_name in METHODS.values():
        cls: type = getattr(importlib.import_module(module_name), cls_name)
        if cls.CONFIG is type(cfg):
            return cls
    raise KeyError(f'{type(cfg).__name__} is the config of no stage 3 method; they are the point localizer and {sorted(METHODS)}')
