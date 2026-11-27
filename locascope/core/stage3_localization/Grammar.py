'''Stage 3's arm grammar, in one place.

    spec := [ 'x' N ':' ] head ':' tail          (the `x<N>:` prefix is `__init__.recipe`'s)
    head := extractor [ '-' matcher ]  |  joint
    tail := fitter '-' confirmer { '-' op }

A name is looked up in its own table (`PhaseRecipes`), never cut at a '-' blindly: the
names themselves hold '-'. The label of an arm always names its matcher
(`sift-nn-ratio`), so a later change of `DEFAULT_MATCHER` cannot make one label mean two
things; a joint's label is its own name (`loftr`).'''

from typing import List, Tuple

from locascope.core.stage3_localization.PhaseRecipes import (CONFIRMER_RECIPES, DEFAULT_MATCHER, EXTRACTOR_RECIPES,
                                                             FITTER_RECIPES, JOINT_RECIPES, MATCHER_RECIPES,
                                                             OP_RECIPES)
from locascope.core.stage3_localization.PointFit import OpConfig
from locascope.core.stage3_localization.PointLocalizer import PointLocalizerConfig
from locascope.core.stage3_localization.PointMatching import ExtractMatchConfig, FinderConfig

GRAMMAR: str = '[x<N>:]<extractor>[-<matcher>]:<fitter>-<confirmer>[-<op>...]  or  [x<N>:]<joint>:<fitter>-<confirmer>[-<op>...]'


def _names() -> str:
    return (f'extractors {sorted(EXTRACTOR_RECIPES)}; joints {sorted(JOINT_RECIPES)}; matchers {sorted(MATCHER_RECIPES)}; '
            f'fitters {sorted(FITTER_RECIPES)}; confirmers {sorted(CONFIRMER_RECIPES)}; ops {sorted(OP_RECIPES)}')


def _head(head: str) -> Tuple[str, FinderConfig]:
    '''`(label of the finder, its config)`: a joint by its name, else the extractor and the matcher cut at a table's names.'''
    if head in JOINT_RECIPES:
        return head, JOINT_RECIPES[head]
    tokens: List[str] = head.split('-')
    cands: List[Tuple[str, str]] = []
    i: int
    for i in range(1, len(tokens) + 1):
        e: str = '-'.join(tokens[:i])
        m: str = '-'.join(tokens[i:])
        if e in EXTRACTOR_RECIPES and (m == '' or m in MATCHER_RECIPES):
            cands.append((e, m or DEFAULT_MATCHER[e]))
    if len(cands) != 1:
        raise KeyError(f'{head!r} is not an extractor[-matcher] or a joint ({"ambiguous: " + str(cands) if cands else "no match"}); '
                       f'the grammar is {GRAMMAR}; {_names()}')
    e, m = cands[0]
    return f'{e}-{m}', ExtractMatchConfig(extractor=EXTRACTOR_RECIPES[e], matcher=MATCHER_RECIPES[m])


def _tail(tail: str) -> Tuple[str, str, List[str]]:
    '''`(fitter, confirmer, ops)` of `<fitter>-<confirmer>[-<op>...]`, cut at the tables' names.'''
    tokens: List[str] = tail.split('-')
    found: List[Tuple[str, str, List[str]]] = []
    i: int
    j: int
    for i in range(1, len(tokens)):
        for j in range(i + 1, len(tokens) + 1):
            f: str = '-'.join(tokens[:i])
            c: str = '-'.join(tokens[i:j])
            ops: List[str] = tokens[j:]
            if (f in FITTER_RECIPES and c in CONFIRMER_RECIPES
                    and all(o in OP_RECIPES for o in ops) and len(set(ops)) == len(ops)):
                found.append((f, c, ops))
    if len(found) != 1:
        raise KeyError(f'{tail!r} is not <fitter>-<confirmer>[-<op>...] ({"ambiguous: " + str(found) if found else "no match"}); '
                       f'the grammar is {GRAMMAR}; {_names()}')
    return found[0]


def spell(finder: str, fitter: str, confirmer: str, ops: List[str]) -> str:
    '''The canonical text of the parts' names (what `parse` reads back to the same config).'''
    return f'{finder}:{"-".join([fitter, confirmer, *ops])}'


def parse(text: str) -> Tuple[str, str, PointLocalizerConfig]:
    '''`(method, name, config)` of a text without the `x<N>:` prefix: the method is the finder's label (`sift-nn-ratio`, `loftr`), the
    name the tail's (`magsac-ncc-stop`); `Stage.id` is `<method>-<name>-<hex>`. The search frame (padding 2, topk 100, coarsen 1,
    12 workers, the flat schedule) is written here and nowhere else.'''
    head: str
    sep: str
    tail: str
    head, sep, tail = str(text).partition(':')
    if not sep:
        raise KeyError(f'{text!r} has no ":"; the grammar is {GRAMMAR}; {_names()}')
    label: str
    finder: FinderConfig
    label, finder = _head(head)
    fitter: str
    confirmer: str
    ops: List[str]
    fitter, confirmer, ops = _tail(tail)
    op_cfgs: Tuple[OpConfig, ...] = tuple(OP_RECIPES[o] for o in ops)
    cfg: PointLocalizerConfig = PointLocalizerConfig(
        finder=finder, fitter=FITTER_RECIPES[fitter], confirmer=CONFIRMER_RECIPES[confirmer], ops=op_cfgs,
        padding=2, topk=100, coarsen=1, workers=12, schedule='flat')
    return label, '-'.join([fitter, confirmer, *ops]), cfg
