'''Stage 2 -- retrieve candidate windows. A real package: import
its modules fully qualified, `from stage2_retrieval.RetrieverSlidingWinSimRot
import ...`. The directory is not on sys.path; see locascope/paths.py.

Every method is a `Retriever` (`Retriever.py`). `METHODS` is what a
`--stage2 <method>:<recipe>` names; `RETRIEVERS` is the class each config builds
(what `MultiPhases` and the bench construct a phase from); `--stage2 arm:<arm>`
is an arm of the bench's grammar (`ArmSpec.py`), built by `ArmSpec.config_of_arm`.
'''

from typing import Any, Dict, Tuple

from locascope.core.config.ConfigIdentity import method_recipe

#: The stage-2 methods a recipe names: method -> (module, its recipe table, the retriever).
#: `--stage2 slidewin:gigapath`, `--stage2 winembed:uni2-avg`.
METHODS: Dict[str, Tuple[str, str, str]] = {
    'slidewin': ('locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot', 'SLIDEWIN_RECIPES', 'RetrieverSlidingWinSimRot'),
    'winembed': ('locascope.core.stage2_retrieval.RetrieverWinEmbed', 'WINEMBED_RECIPES', 'RetrieverWinEmbed'),
    'phasetiles': ('locascope.core.stage2_retrieval.RetrieverPhaseTiles', 'PHASETILES_RECIPES', 'RetrieverPhaseTiles'),
    'multiphases': ('locascope.core.stage2_retrieval.MultiPhases', 'MULTIPHASES_RECIPES', 'MultiPhases'),
    'merge': ('locascope.core.stage2_retrieval.RetrieverMergeBoxes', 'MERGE_RECIPES', 'RetrieverMergeBoxes'),
}

#: The retriever each config class builds: config class name -> (module, class).
RETRIEVERS: Dict[str, Tuple[str, str]] = {
    'RetrieverSlidingWinSimRotConfig': ('locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot', 'RetrieverSlidingWinSimRot'),
    'RetrieverWinEmbedConfig': ('locascope.core.stage2_retrieval.RetrieverWinEmbed', 'RetrieverWinEmbed'),
    'RetrieverPhaseTilesConfig': ('locascope.core.stage2_retrieval.RetrieverPhaseTiles', 'RetrieverPhaseTiles'),
    'MultiPhasesConfig': ('locascope.core.stage2_retrieval.MultiPhases', 'MultiPhases'),
    'RetrieverMergeBoxesConfig': ('locascope.core.stage2_retrieval.RetrieverMergeBoxes', 'RetrieverMergeBoxes'),
}

#: `--stage2 arm:<arm>`: the arm grammar instead of a recipe name.
ARM: str = 'arm'


def retriever_class(cfg: Any) -> type:
    """The retriever class `cfg` builds."""
    import importlib                                              # noqa: PLC0415
    name: str = type(cfg).__name__
    if name not in RETRIEVERS:
        raise KeyError(f'no stage-2 retriever builds {name}; the configs with one are {sorted(RETRIEVERS)}')
    module, cls = RETRIEVERS[name]
    return getattr(importlib.import_module(module), cls)


def retriever_tables(cfg: Any) -> Tuple[str, ...]:
    """The tables an entry of the retriever `cfg` builds holds besides the list (`Retriever.tables_of`)."""
    return retriever_class(cfg).tables_of(cfg)


def recipe(spec: str):
    """`(method, recipe, config, retriever class)` for `<method>:<recipe>`, or for `arm:<arm>` (the recipe is
    the arm's canonical text)."""
    method, sep, rest = str(spec).partition(':')
    if sep and method == ARM:
        from locascope.core.stage2_retrieval.ArmSpec import config_of_arm, parse_arm   # noqa: PLC0415
        arm = parse_arm(rest)
        cfg = config_of_arm(arm)
        return 'multiphases', arm.text(), cfg, retriever_class(cfg)
    return method_recipe(spec, METHODS)
