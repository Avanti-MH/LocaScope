"""The one place a weights file is found by its name.

A logical name is `<Family>/<relative path>`: the path of the file under a training output's `weights/`, and under
`model_weights/<tier>/stage<N>/` (CoAE: the training writes `result/CoaeTrain/<dir>/weights/epoch<k>.pt`, the name is
`CoAE/<dir>/epoch<k>.pt`). The tier is not part of the name. An absolute path is also a name: it is read as it is.

Order (`find`): an absolute path; the roots of `LOCASCOPE_WEIGHTS_OVERLAY` (`os.pathsep` list), the first that holds the
file; `model_weights/{deploy,ablation}/stage<N>/<name>`, exactly one. Nothing falls back to result/.

Imports no torch: the shell scripts ask `python -m locascope.core.weights where` for a path.
"""

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from locascope import paths

COAE: str = 'CoAE'
CLASSIFIER: str = 'Classifier'
PROTOTYPE: str = 'Prototype'
WINCONV: str = 'WinConv'
WINVIT: str = 'WinViT'
TIERS: Tuple[str, ...] = ('deploy', 'ablation')
OVERLAY_ENV: str = 'LOCASCOPE_WEIGHTS_OVERLAY'

#: what a written name may not hold beside whitespace: the arm grammar's separator and braces (`ArmSpec`)
_NOT_IN_A_NAME: Tuple[str, ...] = ('::', '{', '}')


@dataclass(frozen=True)
class WeightFamily:
    name: str          # first segment of a logical name; the folder under model_weights/<tier>/stage<N>/
    stage: int
    what: str          # who writes it and who reads it


FAMILIES: Dict[str, WeightFamily] = {f.name: f for f in (
    WeightFamily(PROTOTYPE, 1, 'training/PrototypicalRoutingHead; read by stage 1 prototype recipes'),
    WeightFamily(CLASSIFIER, 1, 'training/ClassifyingRoutingHead; read by stage 1 classifier recipes'),
    WeightFamily(COAE, 2, 'training/CoAE (result/CoaeTrain/<dir>/weights/epoch<k>.pt); read by <Fm>CoAE+<arm> encoders'),
    WeightFamily(WINVIT, 2, 'training/WinViT train.py, fit_init.py; read by the WinViT network (vit<N>-<code>, anc<N>)'),
    WeightFamily(WINCONV, 2, 'training/WinEmbed train.py, fit_proj.py; read by WinEmbedder / WinProjector (winembed, pca*, rand*)'))}


class MissingWeights(FileNotFoundError):
    """Weights that are not there: every missing name, with the paths tried for it."""

    def __init__(self, names: Tuple[str, ...], tried: Dict[str, List[str]]) -> None:
        self.names: Tuple[str, ...] = tuple(names)
        self.tried: Dict[str, List[str]] = dict(tried)
        lines: List[str] = [f'{len(self.names)} weights file(s) not found:']
        for name in self.names:
            lines.append(f'  {name}')
            lines.extend(f'    tried {path}' for path in self.tried.get(name, []))
        super().__init__('\n'.join(lines))


class AmbiguousWeights(RuntimeError):
    """One name in two tiers: which file is meant cannot be said."""


def split_name(name: str) -> Tuple[WeightFamily, str]:
    """`(family, relative path)` of `<Family>/<rel>`; ValueError for any other text (an absolute path too)."""
    family, sep, rel = str(name).partition('/')
    if os.path.isabs(name) or not sep or family not in FAMILIES or not rel or '..' in rel.split('/'):
        raise ValueError(f'{name!r} is not a weights name: <Family>/<file>, <Family> one of {", ".join(FAMILIES)}, '
                         f'with no ".." segment')
    return FAMILIES[family], rel


def check_name(name: str) -> None:
    """The check of a written name (an arm's `{<weights>}`): an absolute path or `<Family>/<rel>`. Existence is not
    checked here."""
    if any(c.isspace() for c in name) or any(token in name for token in _NOT_IN_A_NAME):
        raise ValueError(f'{name!r}: a weights name holds no whitespace and none of {", ".join(_NOT_IN_A_NAME)}')
    if not os.path.isabs(name):
        split_name(name)


def _overlay_paths(name: str) -> List[str]:
    return [os.path.join(root, name) for root in os.environ.get(OVERLAY_ENV, '').split(os.pathsep) if root]


def _tier_paths(name: str) -> List[str]:
    family: WeightFamily = split_name(name)[0]
    return [os.path.join(paths.MODEL_WEIGHTS_DIR, tier, f'stage{family.stage}', name) for tier in TIERS]


def candidates(name: str) -> List[str]:
    """The paths `name` is looked for at, in order."""
    if os.path.isabs(name):
        return [name]
    split_name(name)
    return _overlay_paths(name) + _tier_paths(name)


def find(name: str) -> Optional[str]:
    """The file of `name`, None when there is none; AmbiguousWeights when two tiers hold it (and no overlay root does)."""
    if os.path.isabs(name):
        return name if os.path.isfile(name) else None
    split_name(name)
    for path in _overlay_paths(name):
        if os.path.isfile(path):
            return path
    held: List[str] = [path for path in _tier_paths(name) if os.path.isfile(path)]
    if len(held) > 1:
        raise AmbiguousWeights(f'{name} is in more than one tier: {", ".join(held)}')
    return held[0] if held else None


_SAID: Set[str] = set()


def resolve_weights(name: str) -> str:
    """The file of `name`, MissingWeights when there is none. The first time a process resolves a name it says which file."""
    path: Optional[str] = find(name)
    if path is None:
        raise MissingWeights((name,), {name: candidates(name)})
    if name not in _SAID:
        _SAID.add(name)
        print(f'weights    : {name} -> {path}', flush=True)
    return path


def require(names: Iterable[str]) -> Dict[str, str]:
    """`{name: file}` of every name; ONE MissingWeights listing all that are not there."""
    found: Dict[str, str] = {}
    missing: List[str] = []
    for name in names:
        path: Optional[str] = find(name)
        if path is None:
            missing.append(name)
        else:
            found[name] = path
    if missing:
        raise MissingWeights(tuple(missing), {name: candidates(name) for name in missing})
    return found


__all__ = ['AmbiguousWeights', 'CLASSIFIER', 'COAE', 'FAMILIES', 'MissingWeights', 'OVERLAY_ENV', 'PROTOTYPE', 'TIERS',
           'WINCONV', 'WINVIT', 'WeightFamily', 'candidates', 'check_name', 'find', 'require', 'resolve_weights', 'split_name']
