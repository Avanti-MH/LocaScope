#!/usr/bin/env python3
"""Unit test for the weights registry (locascope/core/weights) and what reads it: the id of a stage's entry, the
record comparison, the training outputs a fresh run refuses to write over.

    python tests/test_weights_registry.py

No GPU, no model, no slide. Fake weights files in a temp folder that stands in for model_weights/.

WHAT THIS DEFENDS
-----------------
    names       `<Family>/<file>` or an absolute path; every old `.../weights/...` form is refused
    order       overlay roots in their order, then exactly one tier of model_weights/
    identity    the content decides the entry and the record comparison, not where the file is
    missing     one MissingWeights naming every file that is not there
    fresh runs  never write over weights that are in their own output folder
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import sys
import tempfile
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from locascope import paths
from locascope.cli.bench.BenchCommon import checkpoints_of_config, phase_ids, stage_hexid
from locascope.core.config.ConfigIdentity import file_fingerprint, record_diff, short_id
from locascope.core.stage1_estimation.ClassifierEstMpp import CLASSIFIER_RECIPES
from locascope.core.stage1_estimation.PrototypeEstMpp import PROTOTYPE_RECIPES
from locascope.core.stage2_retrieval.ArmSpec import config_of_arm, parse_arm
from locascope.core.weights import (OVERLAY_ENV, AmbiguousWeights, MissingWeights, WeightFamily, check_name, find,
                                    require, resolve_weights, split_name)
from locascope.training import Resume

_RESULTS: List[Tuple[str, Optional[Exception]]] = []


def check(name: str, fn: Callable[[], str]) -> None:
    try:
        out: str = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}   {out}')
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


@contextlib.contextmanager
def model_weights() -> Iterator[str]:
    """A temp folder as `paths.MODEL_WEIGHTS_DIR` with no overlay; both are put back."""
    before: str = paths.MODEL_WEIGHTS_DIR
    overlay: Optional[str] = os.environ.pop(OVERLAY_ENV, None)
    with tempfile.TemporaryDirectory() as root:
        paths.MODEL_WEIGHTS_DIR = os.path.join(root, 'model_weights')
        try:
            yield root
        finally:
            paths.MODEL_WEIGHTS_DIR = before
            os.environ.pop(OVERLAY_ENV, None)
            if overlay is not None:
                os.environ[OVERLAY_ENV] = overlay


def put(path: str, data: bytes = b'one') -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as handle:
        handle.write(data)
    return path


def tier_file(tier: str, name: str, data: bytes = b'one') -> str:
    family: WeightFamily = split_name(name)[0]
    return put(os.path.join(paths.MODEL_WEIGHTS_DIR, tier, f'stage{family.stage}', name), data)


def raised(kind: type, fn: Callable[[], Any]) -> BaseException:
    """The `kind` that `fn` raises; AssertionError when it raises none."""
    try:
        fn()
    except kind as e:
        return e
    raise AssertionError(f'no {kind.__name__}')


def t_a_name_is_found_in_one_tier() -> str:
    with model_weights():
        deployed: str = tier_file('deploy', 'WinViT/a.pt')
        kept: str = tier_file('ablation', 'WinViT/b.pt')
        assert find('WinViT/a.pt') == deployed and resolve_weights('WinViT/b.pt') == kept
        tier_file('deploy', 'WinViT/c.pt')
        tier_file('ablation', 'WinViT/c.pt')
        raised(AmbiguousWeights, lambda: find('WinViT/c.pt'))
        gone: str = str(raised(MissingWeights, lambda: resolve_weights('WinViT/d.pt')))
        tier: str
        for tier in ('deploy', 'ablation'):
            assert os.path.join(paths.MODEL_WEIGHTS_DIR, tier, 'stage2', 'WinViT/d.pt') in gone, gone
    return 'deploy, ablation; both: ambiguous; neither: both paths named'


def t_what_is_not_a_name_is_refused() -> str:
    bad: Tuple[str, ...] = ('WinEmbed/weights/x.pt', 'CoaeTrain/d/weights/epoch2.pt',
                            'PrototypicalRoutingHead/weights/x.pt', 'x.pt', 'WinViT/../x.pt')
    name: str
    for name in bad:
        raised(ValueError, lambda: split_name(name))
    for name in bad + ('WinViT/a::b.pt', 'WinViT/a{b.pt', 'WinViT/a}.pt', 'WinViT/a b.pt', '/x/a b.pt'):
        raised(ValueError, lambda: check_name(name))
    check_name('/abs/x.pt')
    check_name('WinViT/x.pt')
    return f'{len(bad)} old or broken forms refused; an absolute path taken'


def t_the_overlay_roots_come_first_in_their_order() -> str:
    with model_weights() as root:
        first: str = os.path.join(root, 'first')
        second: str = os.path.join(root, 'second')
        os.environ[OVERLAY_ENV] = first + os.pathsep + second
        later: str = put(os.path.join(second, 'WinConv/a.pt'))
        assert find('WinConv/a.pt') == later
        tier_file('deploy', 'WinConv/b.pt')
        sooner: str = put(os.path.join(first, 'WinConv/b.pt'))
        assert find('WinConv/b.pt') == sooner
        deployed: str = tier_file('deploy', 'WinConv/c.pt')
        assert find('WinConv/c.pt') == deployed
    return 'second root; first root over deploy; none: deploy'


def t_an_absolute_path_is_read_as_it_is() -> str:
    with model_weights() as root:
        here: str = put(os.path.join(root, 'x.pt'))
        assert resolve_weights(here) == here
        raised(MissingWeights, lambda: resolve_weights(os.path.join(root, 'y.pt')))
    return 'there: itself; not there: MissingWeights'


def t_require_names_every_missing_file_at_once() -> str:
    with model_weights():
        tier_file('deploy', 'WinViT/a.pt')
        gone: Any = raised(MissingWeights, lambda: require(['WinViT/a.pt', 'WinViT/b.pt', 'WinConv/c.pt']))
        assert gone.names == ('WinViT/b.pt', 'WinConv/c.pt'), gone.names
    return 'one error, both names'


def t_a_record_compares_checkpoints_by_content() -> str:
    def rec(**upstream: str) -> Dict[str, Any]:
        return dict(id='i', parts=['p'], versions={}, env={}, upstream=upstream)

    old: Dict[str, Any] = rec(**{'weights[WinEmbed/weights/x.pt]': 'f1', 'seg': 's'})
    assert record_diff(old, rec(**{'weights[WinConv/x.pt]': 'f1', 'seg': 's'})) == []
    other: List[str] = record_diff(old, rec(**{'weights[WinConv/x.pt]': 'f2', 'seg': 's'}))
    assert len(other) == 1 and 'weights[*]' in other[0], other
    two: Dict[str, Any] = rec(**{'weights[WinViT/a.pt]': 'f1', 'weights[WinViT/b.pt]': 'f2'})
    assert record_diff(two, rec(**{'weights[WinViT/c.pt]': 'f2', 'weights[WinViT/d.pt]': 'f1'})) == []
    bare: List[str] = record_diff(rec(weights='k1'), rec(weights='k2'))
    assert len(bare) == 1 and bare[0].startswith('upstream.weights:'), bare
    seg: List[str] = record_diff(rec(seg='a'), rec(seg='b'))
    assert len(seg) == 1, seg
    return 'a renamed key: same; new bytes: one line; a bare `weights` and `seg` as before'


def t_an_entry_is_the_same_wherever_its_file_is() -> str:
    base: Any = config_of_arm(parse_arm('uni2:WinEmbed::cls_avg'))

    def reading(name: str) -> Any:
        return dataclasses.replace(base, phases=(dataclasses.replace(base.phases[0], weights=name),))

    with model_weights():
        tier_file('deploy', 'WinConv/a.pt')
        tier_file('ablation', 'WinConv/b.pt')
        assert phase_ids(reading('WinConv/a.pt'), ('s', 'r')) == phase_ids(reading('WinConv/b.pt'), ('s', 'r'))
        raised(MissingWeights, lambda: stage_hexid(reading('WinConv/c.pt').phases[0], ('s', 'r')))
    return 'deploy a and ablation b of the same bytes: one entry; no file: MissingWeights'


#: the two-checkpoint arms of a CoAE encoder: the arm, then the names its two files had when the cache records of today were
#: written (their sorted order is the order those ids were hashed in), by the role the config holds each under
_TWO_FILE_ARMS: Tuple[Tuple[str, Dict[str, str]], ...] = (
    ('Uni2CoAE+xP2:WinEmbed::cls+vit1024-RankInfoNCE+SubJitter',
     {'encoder.weights': 'CoaeTrain/large-mix-vref-sims-bench+bench-real-uni2-wrecon0/weights/epoch2.pt',
      'weights': 'WinEmbed/weights/pure-train--Uni2CoAE+xP2--cls--vit1024-RankInfoNCE+SubJitter--best.pt'}),
    ('Uni2CoAE+RP2:WinEmbed::cls',
     {'encoder.weights': 'CoaeTrain/large-mix-vref-sims-bench+bench-real-uni2/weights/epoch2.pt',
      'weights': 'WinEmbed/weights/pure-train--Uni2CoAE+RP2--cls--winembed--best.pt'}))


def t_role_order_keeps_old_ids() -> str:
    def cases(seg_file: str) -> List[Tuple[Any, Dict[str, str]]]:
        out: List[Tuple[Any, Dict[str, str]]] = [(config_of_arm(parse_arm(arm)).phases[0], old) for arm, old in _TWO_FILE_ARMS]
        proto: Any = PROTOTYPE_RECIPES['uni2-attn-set-transformer-attn-score-cross-on']
        seg: Any = proto.mask_cfg.seg
        tuned: Any = dataclasses.replace(seg, model=dataclasses.replace(seg.model, weights=seg_file))
        out.append((dataclasses.replace(proto, mask_cfg=dataclasses.replace(proto.mask_cfg, seg=tuned)),
                    {'mask_cfg.seg.model.weights': '/work/u26130998/model_weights/hest_tissue_seg/hestft-v2-dcf7c6d2.pt',
                     'weights': 'PrototypicalRoutingHead/weights/' + os.path.basename(proto.weights)}))
        single: Any = CLASSIFIER_RECIPES['uni2-mlp-ord-b']
        out.append((single, {'weights': 'ClassifyingRoutingHead/uni2/weights/' + os.path.basename(single.weights)}))
        return out

    n: int = 0
    data: Tuple[bytes, bytes]
    for data in ((b'a', b'bb'), (b'bb', b'a')):          # swapped: the order is not the fingerprints' either
        with model_weights() as root:
            os.environ[OVERLAY_ENV] = os.path.join(root, 'overlay')
            cfg: Any
            old: Dict[str, str]
            for cfg, old in cases(os.path.join(root, 'seg.pt')):
                roles: List[Tuple[str, str]] = checkpoints_of_config(cfg)
                by_old_name: List[str] = sorted(old, key=lambda role: old[role])
                assert [role for role, _ in roles] == by_old_name, (roles, by_old_name)
                files: Dict[str, str] = {}
                i: int
                role: str
                name: str
                for i, (role, name) in enumerate(roles):
                    files[role] = put(name if os.path.isabs(name) else os.path.join(root, 'overlay', name), data[i])
                prints: List[str] = [f'weights={file_fingerprint(files[role])}' for role in by_old_name]
                assert stage_hexid(cfg, ('s', 'r')) == short_id([cfg.identity_id(), 's', 'r', *prints]), roles
                n += 1
    return f'{n} ids equal to the by-old-name formula'


def t_written_path_is_not_identity() -> str:
    arm: str
    for arm, _ in _TWO_FILE_ARMS:
        with model_weights() as root:
            os.environ[OVERLAY_ENV] = os.path.join(root, 'overlay')
            named: Any = config_of_arm(parse_arm(arm))
            coae: str = named.phases[0].encoder.weights
            head: str = named.phases[0].weights
            put(os.path.join(root, 'overlay', coae), b'coae')
            put(os.path.join(root, 'overlay', head), b'head')
            copy: str = put(os.path.join(root, 'copy', os.path.basename(head)), b'head')
            by_path: Any = config_of_arm(parse_arm(arm + '{' + copy + '}'))
            assert by_path.phases[0].weights == copy, by_path.phases[0].weights
            assert phase_ids(by_path, ('s', 'r')) == phase_ids(named, ('s', 'r')), arm
    return f'{len(_TWO_FILE_ARMS)} two-file arms: {{<path>}} and the default name are one entry'


def t_the_state_sits_beside_the_weights_by_family() -> str:
    got: str = Resume.state_file('/o/weights/WinViT/n.pt')
    assert got == '/o/state/WinViT/n.pt', got
    return got


def t_a_fresh_run_never_writes_over_weights() -> str:
    with model_weights() as root:
        out: str = os.path.join(root, 'out', 'weights', 'WinViT', 'n.pt')
        tier_file('deploy', 'WinViT/n.pt')
        assert Resume.resume_or_refuse(1, 8, [out]) is True, 'unfinished: resume'
        assert Resume.resume_or_refuse(None, 8, [out]) is False, 'nothing there: fresh (model_weights is not looked at)'
        assert Resume.resume_or_refuse(8, 8, [out]) is False, 'finished, nothing there: fresh'
        put(out)
        assert Resume.resume_or_refuse(1, 8, [out]) is True, 'unfinished: resume over its own files'
        done: Optional[int]
        for done in (None, 8):
            taken: Any = raised(Resume.WeightsTaken, lambda: Resume.resume_or_refuse(done, 8, [out]))
            assert taken.code == 2 and taken.taken == (out,), (taken.code, taken.taken)
    return 'unfinished: resume; taken: exit 2; else fresh'


_TESTS: List[str] = [name for name in list(globals()) if name.startswith('t_')]


def main() -> int:
    name: str
    for name in _TESTS:
        check(name[2:].replace('_', ' '), globals()[name])
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        print('FAILED (exit 1)')
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
