#!/usr/bin/env python3
"""Unit test for locascope/core/config/ConfigIdentity, and for every config that uses it.

    python tests/test_config_identity.py

No GPU, no model download. The first sections are the machinery on fixtures.
The `every config` section imports every module that defines an
IdentifiedConfig and holds each class to ConfigIdentity's rules 1 and 2 -- a
class added later is covered without anyone writing a test for it. `lint`
holds the repo to rule 5.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
from locascope import paths as _paths                                               # noqa: E402


import torch                                                # noqa: E402

from locascope.core.config import ConfigIdentity as CI                                 # noqa: E402

_RESULTS = []


def check(name, fn):
    try:
        out = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


def rejects(fn, needle=''):
    try:
        fn()
    except Exception as e:                                   # noqa: BLE001
        if needle and needle not in str(e):
            raise AssertionError(
                f'raised, but the message never mentions {needle!r}: {e}') from None
        return
    raise AssertionError('should have raised, returned normally')


# ── fixtures ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Inner(CI.IdentifiedConfig):
    a: int = 1
    b: float = 0.5

    BASELINE = {'a': 1, 'b': 0.5}


@dataclass(frozen=True)
class OtherInner(CI.IdentifiedConfig):
    a: int = 1
    b: float = 0.5

    BASELINE = {'a': 1, 'b': 0.5}


@dataclass(frozen=True)
class Outer(CI.IdentifiedConfig):
    inner: Inner = dataclasses.field(default_factory=Inner)
    name: str = 'x'
    size: int = 8
    scratch: int = 0

    BASELINE = {'inner': 'Inner', 'name': 'x', 'size': 8}
    NOT_IDENTITY = ('scratch',)


# ── enc ───────────────────────────────────────────────────────────────────────

def t_enc_keeps_one_value_one_string():
    """Two spellings of one value are one part."""
    assert CI.enc(0.24255) == CI.enc(0.242550)
    assert CI.enc(4) == CI.enc(4.0), 'ds 4 and ds 4.0 read the same pixels'
    assert CI.enc((0.1, 0.2)) == CI.enc([0.1, 0.2])
    assert CI.enc(4.00003) != CI.enc(4.0), \
        'the 0.04% between a requested ds and a level own must survive'
    assert CI.enc(1 / 3) == CI.enc(float(f'{1 / 3:.12g}'))


def t_enc_is_injective():
    """The decoys: values that differ must never write the same part, or a
    record comparison passes over different output."""
    pairs = [(None, ''), (None, 0), ('', 0), (True, 1), (False, 0),
             (('a,b',), ('a', 'b')), (((1, 2), (3,)), ((1,), (2, 3))),
             ('1', 1), ('a|b', 'a'), ('x=1', 'x')]
    same = [(a, b) for a, b in pairs if CI.enc(a) == CI.enc(b)]
    assert not same, f'collide: {same}'


# ── parts_of ──────────────────────────────────────────────────────────────────

def t_baseline_values_are_omitted():
    assert Outer().identity_parts() == [], Outer().identity_parts()


def t_differences_appear_sorted():
    parts = Outer(name='y', size=9).identity_parts()
    assert parts == ['name="y"', 'size=9'], parts


def t_not_identity_is_skipped():
    assert Outer(scratch=99).identity_parts() == []
    assert Outer(scratch=99).provenance() == {'scratch': 99}


def t_field_absent_from_baseline_always_counts():
    """A field added without a baseline entry has nothing to equal, so it is in:
    a renamed id, never a kept id over changed output."""
    @dataclass(frozen=True)
    class Thin(CI.IdentifiedConfig):
        name: str = 'x'
        size: int = 8

        BASELINE = {'name': 'x'}

    assert Thin().identity_parts() == ['size=8'], Thin().identity_parts()


def t_nested_is_against_its_own_baseline():
    assert Outer(inner=Inner(a=2)).identity_parts() == ['inner.a=2']


def t_nested_class_is_part_of_the_identity():
    """Two nested configs at their own baselines have no parts each, so the
    class name is what keeps them apart."""
    a, b = Outer(), Outer(inner=OtherInner())
    assert a.identity_id() != b.identity_id(), (a.identity_parts(), b.identity_parts())
    assert b.identity_parts() == ['inner="OtherInner"'], b.identity_parts()


def t_a_baseline_holding_a_config_is_refused():
    """Rule 2: a config instance in a baseline moves with the defaults."""
    @dataclass(frozen=True)
    class Bad(CI.IdentifiedConfig):
        inner: Inner = dataclasses.field(default_factory=Inner)

        BASELINE = {'inner': Inner()}

    rejects(lambda: Bad().identity_parts(), 'literal')


def t_exclude_drops_by_name():
    assert CI.parts_of(Outer(inner=Inner(a=2), name='y'),
                       exclude=('inner',)) == ['name="y"']


# ── ids, versions, records ────────────────────────────────────────────────────

def t_short_id_tracks_the_parts():
    a = CI.short_id(['x=1'])
    assert a == CI.short_id(['x=1'])
    assert a != CI.short_id(['x=2'])
    assert a != CI.short_id(['x=1', 'y=1'])
    assert len(a) == CI.ID_HEX == 16, a
    assert CI.short_id(['a=1', 'b=2']) != CI.short_id(['b=2', 'a=1'])
    assert CI.short_id(['a=1|b=2']) != CI.short_id(['a=1', 'b=2']), \
        'the separator must not be forgeable'


def t_versions_follow_the_owner():
    """A bump in a base class reaches every subclass, under the base's name;
    a nested config's version is collected too; zero is not recorded."""
    @dataclass(frozen=True)
    class Base(CI.IdentifiedConfig):
        k: int = 0
        BASELINE = {'k': 0}
        VERSION = 2

    @dataclass(frozen=True)
    class Child(Base):
        BASELINE = {'k': 0}

    @dataclass(frozen=True)
    class Holder(CI.IdentifiedConfig):
        child: Child = dataclasses.field(default_factory=Child)
        BASELINE = {'child': 'Child'}

    assert CI.versions_of(Child()) == {Base.__qualname__: 2}
    assert CI.versions_of(Holder()) == {Base.__qualname__: 2}
    assert CI.versions_of(Outer()) == {}
    assert Child().identity_id() == Child().identity_id()


@contextlib.contextmanager
def env_check_set(value: Optional[str]) -> Iterator[None]:
    """`CI.ENV_CHECK_VAR` set to `value` (None: unset) inside, the caller's own put back after."""
    saved: Optional[str] = os.environ.pop(CI.ENV_CHECK_VAR, None)
    try:
        if value is not None:
            os.environ[CI.ENV_CHECK_VAR] = value
        yield
    finally:
        os.environ.pop(CI.ENV_CHECK_VAR, None)
        if saved is not None:
            os.environ[CI.ENV_CHECK_VAR] = saved


@env_check_set(None)
def t_record_names_what_differs():
    want = CI.record(Outer(), seg_id='hest-1')
    assert CI.record_diff(dict(want), want) == []
    assert CI.record_diff(None, want) == ['no identity record']
    other = CI.record(Outer(name='y'), seg_id='hest-1')
    diff = CI.record_diff(other, want)
    assert any(d.startswith('id:') for d in diff), diff
    assert 'part only in stored: name="y"' in diff, diff
    moved = dict(want, env=dict(want['env'], numpy='0.0.1'))
    assert any(d.startswith('env.numpy') for d in CI.record_diff(moved, want))
    up = CI.record(Outer(), seg_id='hest-2')
    assert CI.record_diff(up, want) == \
        ["upstream.seg_id: stored 'hest-2', now 'hest-1'"], CI.record_diff(up, want)
    # a key the caller adds is compared (a smoke run's limit is not a full
    # run's); a key only the stored record has is provenance and is not
    full = dict(want, limit=0, tables=['output', 'matches'])
    smoke = dict(full, limit=5)
    assert CI.record_diff(smoke, full) == ['limit: stored 5, now 0'], CI.record_diff(smoke, full)
    older = dict(full, tables=['output'])
    assert CI.record_diff(older, full) == \
        ["tables: stored ['output'], now ['output', 'matches']"]
    assert CI.record_diff(dict(full, members=['x'], source='a/b.svs'), full) == []


def t_env_check_modes():
    """`LOCASCOPE_CACHE_ENV`: strict (the default) reports an environment difference, relaxed accepts it and nothing
    else, any other value raises."""
    want: Dict[str, object] = CI.record(Outer(), seg_id='hest-1')
    moved: Dict[str, object] = dict(want, env=dict(want['env'], numpy='0.0.1'))
    for value in (None, '', 'strict'):
        with env_check_set(value):
            diff: List[str] = CI.record_diff(moved, want)
            assert len(diff) == 1 and diff[0].startswith('env.numpy'), (value, diff)
    with env_check_set('relaxed'):
        assert CI.record_diff(moved, want) == [], CI.record_diff(moved, want)
        up: Dict[str, object] = dict(moved, upstream={'seg_id': 'hest-2'})
        assert CI.record_diff(up, want) == \
            ["upstream.seg_id: stored 'hest-2', now 'hest-1'"], CI.record_diff(up, want)
        other: Dict[str, object] = dict(moved, id='0' * CI.ID_HEX)
        diff = CI.record_diff(other, want)
        assert len(diff) == 1 and diff[0].startswith('id:'), diff
        assert CI.record_diff(None, want) == ['no identity record']
    with env_check_set('loose'):
        try:
            CI.record_diff(dict(want), want)                     # nothing differs: the value is refused all the same
        except ValueError as e:
            assert CI.ENV_CHECK_VAR in str(e) and 'loose' in str(e), e
        else:
            raise AssertionError('record_diff took a value outside ENV_CHECKS')


def t_routing_data_record_moves_with_what_makes_the_tiles():
    """A checkpoint's data record (ClassifyingRoutingHead.Datasets.data_record): equal
    for the same data, and naming the field when the tile size or the
    package's DATA_VERSION moves."""
    import locascope.training.ClassifyingRoutingHead.Datasets as D
    a = D.data_record(256, 'hest')
    # what every routing-head checkpoint trained at 256 on hest carries (a prototype and a
    # classifier checkpoint were checked for it); a move of its configs into FOV_RECIPES must
    # not change it.
    assert a['id'] == 'd245d3e5e6b1e773', a['id']
    assert CI.record_diff(a, D.data_record(256, 'hest')) == []
    assert any(d.startswith('id:') for d in CI.record_diff(a, D.data_record(224, 'hest')))
    saved = D.DATA_VERSION
    try:
        D.DATA_VERSION = saved + 1
        diff = CI.record_diff(a, D.data_record(256, 'hest'))
    finally:
        D.DATA_VERSION = saved
    assert any('version=' in d for d in diff), diff
    return f'record {a["id"]}'


def t_environment_names_the_libraries():
    env = CI.environment()
    assert 'python' in env and 'numpy' in env and 'torch' in env, env
    return ', '.join(f'{k} {v}' for k, v in env.items())


# ── every config in the repo ──────────────────────────────────────────────────

#: Configs with a field that has no default, and the values to build one with.
def _factories():
    from locascope.core.backbones.GigaPath import GigaPathEncoderConfig
    from locascope.core.backbones.HestSeg import HestSegConfig
    from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import RetrieverWinEmbedConfig
    from locascope.core import stage3_localization as S3
    from locascope.core.stage3_localization import PhaseOpenCV as S3E
    return {
        'TissueMaskConfig': lambda c: c(seg=HestSegConfig()),
        'KnnEstMppConfig': lambda c: c(encoder='gigapath'),
        'ClassifierEstMppConfig': lambda c: c(
            encoder='gigapath', classifier='linear', reduction='cls',
            tile_size=256, weights='/nonexistent.pt'),
        'PrototypeEstMppConfig': lambda c: c(
            encoder='gigapath', pooling='cls', support_context='none',
            query_context='none', collapse='mean', routing_head='none',
            tile_size=256, weights='/nonexistent.pt'),
        # the stage-2 retrievers (Retriever.py): an encoder, and a checkpoint for the learned ones
        'RetrieverSlidingWinSimRotConfig': lambda c: c(encoder=GigaPathEncoderConfig()),
        'RetrieverWinEmbedConfig': lambda c: c(encoder=GigaPathEncoderConfig(), weights='/nonexistent.pt'),
        # a CoAE checkpoint as a tile encoder: the FM it reads and the run's last-epoch file (a name the run grammar knows; the file need not exist)
        'CoaeEncoderConfig': lambda c: c(fm='gigapath', weights='CoAE/large-mix-vref-nce/epoch2.pt', pooling='latent-map'),
        # one phase: a retriever eats stage 1's estimate and no retriever can follow another phase (no method reorders a list now)
        'MultiPhasesConfig': lambda c: c(phases=(RetrieverSlidingWinSimRotConfig(encoder=GigaPathEncoderConfig()),)),
        # stage 3: a finder, a fitter, a confirmer that stops (`min_confidence` is identity only then: the test starts from a config where every
        # identity field counts) and one op (the test then changes the fields inside it)
        'PointLocalizerConfig': lambda c: S3.recipe('sift:ransac-ncc-stop-ecc')[2],
        'ExtractMatchConfig': lambda c: c(extractor=S3E.SiftExtractorConfig(), matcher=S3E.NnRatioMatcherConfig()),
        # stop=True: `min_confidence` is identity only then
        'ConfirmerConfig': lambda c: c(stop=True),
    }


_MODULES = ('locascope.core.backbones.TileEncoder', 'locascope.core.backbones.GigaPath',
            'locascope.core.backbones.Uni2', 'locascope.core.backbones.ConchVit',
            'locascope.core.backbones.ConvNeXtV2', 'locascope.core.backbones.TissueSeg',
            'locascope.core.backbones.HestSeg', 'locascope.core.backbones.Uni2PcaSeg',
            'locascope.core.tiles.TissueMaskConfig', 'locascope.core.tiles.TileSampler',
            'locascope.core.query_sim.config',

            'locascope.core.stage1_estimation.KnnEstMpp', 'locascope.core.stage1_estimation.ClassifierEstMpp',
            'locascope.core.stage1_estimation.PrototypeEstMpp',
            'locascope.core.stage1_estimation.estimate_mpp_classic',
            'locascope.core.stage2_retrieval.Retriever', 'locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot',
            'locascope.core.stage2_retrieval.RetrieverWinEmbed',
            'locascope.core.backbones.CoaeEncoder',
            'locascope.core.stage2_retrieval.RerankerScorers', 'locascope.core.stage2_retrieval.MultiPhases',
            'locascope.core.stage2_retrieval.RetrieverMergeBoxes',
            'locascope.core.stage3_localization.PointMatching', 'locascope.core.stage3_localization.PointFit',
            'locascope.core.stage3_localization.PointLocalizer', 'locascope.core.stage3_localization.PhaseOpenCV',
            'locascope.core.stage3_localization.PhaseLightGlue', 'locascope.core.stage3_localization.PhaseKornia',
            'locascope.core.stage3_localization.PhaseRecipes', 'locascope.core.stage3_localization.Grammar')


def _project_configs():
    import importlib
    for name in _MODULES:
        importlib.import_module(name)
    seen, stack = [], list(CI.IdentifiedConfig.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if (cls not in seen and dataclasses.is_dataclass(cls)
                and cls.__module__ != __name__
                and not cls.__module__.startswith('test_')):
            seen.append(cls)
    return sorted(seen, key=lambda c: (c.__module__, c.__name__))


def _default(cls):
    make = _factories().get(cls.__name__)
    if make is not None:
        return make(cls)
    try:
        return cls()
    except TypeError:
        raise AssertionError(
            f'{cls.__name__} has a field with no default; add it to '
            f'_factories() so this test can build one') from None


def _identity_fields(cls):
    skip = set(getattr(cls, 'NOT_IDENTITY', ()))
    return [f for f in dataclasses.fields(cls) if f.name not in skip]


def _has_default(f) -> bool:
    return (f.default is not dataclasses.MISSING
            or f.default_factory is not dataclasses.MISSING)


def t_a_coae_name_builds_its_trunk_config() -> None:
    from locascope.core.backbones.TileEncoder import encoder_config
    from locascope.core.backbones.CoaeEncoder import CoaeEncoderConfig
    from locascope.core.backbones.CoaeUsages import coae_weights
    cfg: Any = encoder_config('Uni2CoAE+xP2')
    assert isinstance(cfg, CoaeEncoderConfig) and cfg.fm == 'uni2' and cfg.pooling == ''
    assert cfg.weights == coae_weights('xP2', 'uni2') and cfg.checkpoints() == (cfg.weights,)
    assert encoder_config('uni2').checkpoints() == ()
    assert cfg.own_tile == 256 and encoder_config('uni2').own_tile == 256 and encoder_config('uni2').for_tile(256) is encoder_config('uni2')
    from locascope.core.backbones.Uni2 import UNI_ARCH, _TIMM_KWARGS
    uni_cfg: Any = encoder_config('UniCoAE+xP2')
    assert isinstance(uni_cfg, CoaeEncoderConfig) and uni_cfg.fm == 'uni' and uni_cfg.pooling == '' and uni_cfg.own_tile == 224
    assert uni_cfg.weights == 'CoAE/large-mix-vref-sims-bench+bench-real-uni-wrecon0/epoch2.pt' == coae_weights('xP2', 'uni')
    uni: Any = encoder_config('uni')
    assert uni.REGISTERED_AS == 'uni' and uni.model.arch == UNI_ARCH and uni.recipe == dict(_TIMM_KWARGS[UNI_ARCH])
    assert (uni.transform.scale_size, uni.transform.crop_size) == (224, 224) and uni.own_tile == 224 and uni.for_tile(224) is uni
    assert uni.identity_id() != encoder_config('uni2').identity_id(), 'UNI and UNI2 are two encoders'
    bad: str
    for bad in ('Uni2CoAE+', 'nosuch'):          # a malformed CoAE name: ValueError; an unknown name: KeyError
        try:
            encoder_config(bad)
        except (KeyError, ValueError):
            continue
        raise AssertionError(f'{bad!r} was accepted')


def t_prototype_weights_files_are_the_encoders_checkpoints() -> None:
    from locascope.core.stage1_estimation.PrototypeEstMpp import PROTOTYPE_RECIPES
    from locascope.core.backbones.CoaeUsages import coae_weights
    base: Any = PROTOTYPE_RECIPES['uni2-attn-set-transformer-attn-score-cross-on']
    assert base.weights_files() == ()
    coae: Any = dataclasses.replace(base, encoder='Uni2CoAE+xP2', pooling='cls')
    assert coae.weights_files() == (coae_weights('xP2', 'uni2'),)


def t_every_config_owns_a_complete_literal_baseline():
    """Rule 2 per class: its OWN BASELINE, literals only, naming every identity
    field that has a default and nothing else."""
    bad = []
    classes = _project_configs()
    for cls in classes:
        if 'BASELINE' not in vars(cls):
            bad.append(f'{cls.__name__}: no BASELINE of its own')
            continue
        try:
            CI._check_baseline(cls)
        except TypeError as e:
            bad.append(str(e))
            continue
        names = {f.name for f in _identity_fields(cls)}
        keys = set(cls.BASELINE)
        stray = keys - names
        missing = {f.name for f in _identity_fields(cls) if _has_default(f)} - keys
        if stray:
            bad.append(f'{cls.__name__}: BASELINE names no identity field {sorted(stray)}')
        if missing:
            bad.append(f'{cls.__name__}: no BASELINE entry for {sorted(missing)}')
    assert not bad, '\n        '.join([''] + bad)
    return f'{len(classes)} classes'


#: Legal values for fields whose vocabulary `__post_init__` checks, so the
#: generic `_variants` (which can only guess) is not the only candidate.
_ALTERNATIVES = {
    'head': ('trunk', 'attn_pool'), 'pooling': ('grid2x2', 'tokens', 'cls_avg'),
    'scorer': ('entropy',), 'bucket_frame': ('at_inherit',),
    'floor_frame': ('taken',), 'stack_kind': ('R',), 'on_incomplete': ('keep',),
    'candidates': ('random',),
    # the second phase's vocabularies
    'mode': ('quad', 'rank'), 'backend': ('hnsw', 'ivf'),
    # the stage-2 retrievers' vocabularies: the window score
    'score': ('geomean', 'min'),
    # the merge's neighbour rule and size cap (a cap is 0 or >= 1)
    'adjacent_to': ('box',), 'cap_sides': (4.0,),
    # stage 3's confidence: the key of PointFit.CONFIDENCE
    'confidence_type': ('ncc',),
    # stage 3's estimator and warp: the keys of ESTIMATORS, WARPS; the confirmer's kind (CONFIDENCE)
    'estimator': ('magsac',), 'warp': ('affine',), 'kind': ('ncc',),
}


def _variants(value, name=''):
    """Values of the same kind as `value`, in order of preference."""
    yield from (a for a in _ALTERNATIVES.get(name, ()) if a != value)
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, int):
        yield value + 1
        if value > 0:
            yield value - 1
    elif isinstance(value, float):
        for c in (value + 0.01, value * 0.9 if value else 0.5, value - 0.01, 0.5):
            if c != value:
                yield c
    elif isinstance(value, str):
        yield value + '_x'
        if value:
            yield ''
    elif value is None:
        yield from (1.0, 1, 'x')
    elif isinstance(value, tuple):
        if value:
            for c in _variants(value[-1]):
                yield value[:-1] + (c,)
            for c in _variants(value[0]):
                yield (c,) + value[1:]
            if len(value) > 1:
                yield value[:-1]
        else:
            yield (0,)


def _perturbations(cfg, prefix=''):
    """(field path, changed config, whether the id must move): one per field
    for which some variant constructs and actually changes the stored value.
    A field none of `_variants` can change is reported as untested."""
    skip = set(getattr(cfg, 'NOT_IDENTITY', ()))
    for f in dataclasses.fields(cfg):
        value = getattr(cfg, f.name)
        path = f'{prefix}{f.name}'
        if CI._is_config(value):
            for sub, inner, moves in _perturbations(value, path + '.'):
                if inner is None:
                    yield sub, None, None
                    continue
                try:
                    yield sub, dataclasses.replace(cfg, **{f.name: inner}), moves
                except (TypeError, ValueError, KeyError):
                    yield sub, None, None
            continue
        if CI._is_config_seq(value):
            # a chain: change a field inside one element, keep the others; the
            # chain's own length is changed by dropping the last one
            for i, element in enumerate(value):
                for sub, inner, moves in _perturbations(element, f'{path}[{i}].'):
                    if inner is None:
                        yield sub, None, None
                        continue
                    try:
                        yield sub, dataclasses.replace(
                            cfg, **{f.name: tuple(value[:i]) + (inner,) + tuple(value[i + 1:])}), moves
                    except (TypeError, ValueError, KeyError):
                        yield sub, None, None
            if len(value) > 1:
                yield path, dataclasses.replace(cfg, **{f.name: tuple(value[:-1])}), f.name not in skip
            continue
        for candidate in _variants(value, f.name):
            try:
                changed = dataclasses.replace(cfg, **{f.name: candidate})
            except (TypeError, ValueError, KeyError):
                continue
            if CI._canon(getattr(changed, f.name)) != CI._canon(value):
                yield path, changed, f.name not in skip
                break
        else:
            yield path, None, None


def t_every_identity_field_moves_the_id():
    """Rule 1 per class: change any identity field and the id moves; change a
    NOT_IDENTITY field and it does not."""
    bad, untested, n = [], [], 0
    for cls in _project_configs():
        cfg = _default(cls)
        base = cfg.identity_id()
        for path, changed, moves in _perturbations(cfg):
            name = f'{cls.__name__}.{path}'
            if changed is None:
                untested.append(name)
                continue
            n += 1
            if (changed.identity_id() != base) != moves:
                bad.append(f'{name}: id {"did not move" if moves else "moved"}')
    assert not bad, '\n        '.join([''] + bad)
    note = f'{n} fields'
    if untested:
        note += f'; no variant constructs for {", ".join(untested)}'
    return note


# ── lint ──────────────────────────────────────────────────────────────────────

#: Rule 5's exceptions: identity hashing itself, the photo rng's seed (a seed,
#: not a name), and the frozen copy of that seed in its own test.
_HASHLIB_ALLOWED = {'locascope/core/config/ConfigIdentity.py',
                    'locascope/core/query_sim/camera.py',
                    'tests/test_fov_supply.py'}
_LINT_ROOTS = ('locascope',)


def t_nothing_else_hashes_for_identity():
    import re
    imports = re.compile(r'^\s*(import hashlib|from hashlib )', re.M)
    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                if not name.endswith('.py'):
                    continue
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if rel in _HASHLIB_ALLOWED:
                    continue
                if imports.search(path.read_text(errors='replace')):
                    found.append(rel)
    assert not found, (f'hashlib outside ConfigIdentity: {found}. An id is '
                       f'ConfigIdentity.short_id of parts (rule 5)')


#: Library modules that may touch sys.path: the one that defines the paths,
#: and the teacher and the RoMa finder (stage 3, pinned commit), which add an EXTERNAL checkout when they are built.
_SYS_PATH_ALLOWED = {'locascope/core/stage3_localization/PhaseRoma.py'}


def t_only_entry_points_set_sys_path():
    """No library module sets sys.path: everything imports by its full name (`locascope....`) from
    the repo root, and a module that inserts a path of its own makes what it can import depend
    on who imported it first."""
    import re
    main = re.compile(r'__name__\s*==\s*[\'"]__main__[\'"]')
    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                if not name.endswith('.py'):
                    continue
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if rel in _SYS_PATH_ALLOWED:
                    continue
                text = path.read_text(errors='replace')
                if 'sys.path.insert' in text and not main.search(text):
                    found.append(rel)
    assert not found, (f'library modules setting sys.path: {found}. Nothing sets '
                       f'it but an external checkout (_SYS_PATH_ALLOWED)')


# ── recipes ───────────────────────────────────────────────────────────────────

#: Every module that defines a recipe table (a module-level name ending in
#: RECIPES), by import name and file. The lint also scans the repo, so a table
#: added anywhere else fails until it is listed here.
_RECIPE_MODULES = {
    m: m.replace('.', '/') + '.py' for m in (
        'locascope.core.tiles.TissueMaskConfig',
        'locascope.core.tiles.TileSampler',
        'locascope.core.query_sim.FovSupply',
        'locascope.training.HestFt.Config',
        'locascope.core.stage1_estimation.KnnEstMpp',
        'locascope.core.stage1_estimation.ClassifierEstMpp',
        'locascope.core.stage1_estimation.PrototypeEstMpp',
        'locascope.core.stage1_estimation.estimate_mpp_classic',
        'locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot',
        'locascope.core.stage2_retrieval.RetrieverPhaseTiles',
        'locascope.core.stage2_retrieval.RetrieverWinEmbed',
        'locascope.core.stage2_retrieval.MultiPhases',
        'locascope.core.stage2_retrieval.RetrieverMergeBoxes',
        'locascope.core.stage3_localization.PhaseRecipes',
        'locascope.core.stage3_localization.LocalizerCascadeList',
        'locascope.baselines.FullScan',
    )
}


def _recipe_tables(tree):
    """`(name, value node)` of every module-level `<...>RECIPES = {...}`."""
    import ast
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id.endswith('RECIPES'):
                yield t.id, value


def _resolve(module, node):
    """The object a call's `func` names in `module`'s namespace."""
    import ast
    if isinstance(node, ast.Name):
        return getattr(module, node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_resolve(module, node.value), node.attr)
    raise TypeError(f'cannot resolve {ast.dump(node)}')


def _incomplete_calls(module, value) -> list:
    """Every config call under `value` that does not name each of its class's
    init fields by keyword, as `'<line>: <Class> <what is wrong>'`."""
    import ast
    out = []
    for call in ast.walk(value):
        if not isinstance(call, ast.Call):
            continue
        try:
            cls = _resolve(module, call.func)
        except TypeError:
            continue                    # a method of a call result, not a class
        if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
            continue
        fields = {f.name for f in dataclasses.fields(cls) if f.init}
        given = {k.arg for k in call.keywords if k.arg is not None}
        where = f'{call.lineno}: {cls.__name__}'
        if call.args:
            out.append(f'{where} takes {len(call.args)} positional argument(s)')
        if any(k.arg is None for k in call.keywords):
            out.append(f'{where} spreads **kwargs, which no reader can see')
        if fields - given:
            out.append(f'{where} leaves {sorted(fields - given)} to the class')
    return out


def t_every_recipe_writes_every_field():
    """A recipe is read as the config it builds, so each config call in a
    recipe table names every init field -- nested configs too -- and each
    entry of the table is a config call, not a dict a function fills in."""
    import ast
    import importlib
    import re
    table = re.compile(r'^\w*RECIPES\s*(:[^=]*)?=', re.M)
    defined = set()
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if (name.endswith('.py') and 'test_modules' not in rel
                        and table.search(path.read_text(errors='replace'))):
                    defined.add(rel)
    unlisted = sorted(defined - set(_RECIPE_MODULES.values()))
    assert not unlisted, (f'recipe tables in {unlisted} are not in '
                          f'_RECIPE_MODULES, so nothing checks them')
    problems, n = [], 0
    for mod_name, rel in _RECIPE_MODULES.items():
        module = importlib.import_module(mod_name)
        tree = ast.parse((_ROOT / rel).read_text())
        for table_name, value in _recipe_tables(tree):
            assert isinstance(value, ast.Dict), f'{rel} {table_name} is not a dict literal'
            for key, entry in zip(value.keys, value.values):
                n += 1
                label = f'{rel} {table_name}[{ast.literal_eval(key)!r}]'
                if not isinstance(entry, ast.Call):
                    problems.append(f'{label} is not a config call')
                    continue
                problems += [f'{label} line {p}' for p in _incomplete_calls(module, entry)]
    assert not problems, 'incomplete recipes:\n  ' + '\n  '.join(problems)
    return f'{n} recipes in {len(_RECIPE_MODULES)} modules'


def t_no_config_constant_outside_a_recipe_table():
    """A config written down at module level is a recipe under another name:
    one more place a value lives, read by nobody who looks for the recipes.
    So every module-level statement that builds a config -- a call to a config
    class, or a `replace` of one -- is a recipe table's entry or nothing."""
    import ast
    from locascope.core.query_sim.FovSupply import FovRecipe
    names = {c.__name__ for c in _project_configs()}
    names |= {'FovRecipe', 'ModelConfig', 'replace'}
    assert FovRecipe.__name__ in names

    def called(node) -> str:
        f = node.func
        return f.id if isinstance(f, ast.Name) else (
            f.attr if isinstance(f, ast.Attribute) else '')

    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if (not name.endswith('.py') or 'test_modules' in rel):
                    continue
                tree = ast.parse(path.read_text(errors='replace'))
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        targets, value = node.targets, node.value
                    elif isinstance(node, ast.AnnAssign) and node.value is not None:
                        targets, value = [node.target], node.value
                    else:
                        continue
                    target = ', '.join(t.id for t in targets if isinstance(t, ast.Name))
                    if target.endswith('RECIPES'):
                        continue
                    calls = sorted({called(c) for c in ast.walk(value)
                                    if isinstance(c, ast.Call) and called(c) in names})
                    if calls:
                        found.append(f'{rel}:{node.lineno} {target} = {"/".join(calls)}(...)')
    assert not found, ('module-level configs outside a recipe table:\n  '
                       + '\n  '.join(found))
    return f'{len(names) - 1} config classes checked'


def _recipe_bearing():
    """`{class: defining file}` of every config a recipe table names."""
    import inspect
    from locascope.core.query_sim.FovSupply import FovRecipe
    from locascope.core.backbones.HestSeg import HestSegConfig
    from locascope.core.tiles.TileSampler import (InheritConfig, OverlapConfig, RichnessConfig,
                             SamplerConfig)
    from locascope.core.tiles.TissueMaskConfig import TissueMaskConfig
    from locascope.core.backbones.TissueSeg import PlaneSegConfig, TissueSegConfig
    from locascope.core.backbones.Uni2PcaSeg import Uni2PcaSegConfig
    from locascope.core.query_sim.config import DomainGapConfig
    classes = (SamplerConfig, RichnessConfig, OverlapConfig, InheritConfig,
               DomainGapConfig, TissueMaskConfig, TissueSegConfig,
               PlaneSegConfig, HestSegConfig, Uni2PcaSegConfig, FovRecipe)
    return {c: Path(inspect.getsourcefile(c)).resolve().relative_to(_ROOT).as_posix()
            for c in classes}


def t_recipe_configs_are_built_only_in_a_recipe():
    """A config a recipe table names is built in three places only: the module
    that defines it, a recipe table, a test. Anywhere else it starts from a
    recipe and `replace`s what that caller's arguments set -- a call from
    scratch is a recipe nobody can find, and its unwritten fields are the
    class's default, whatever that becomes."""
    import ast
    owned = {c.__name__: rel for c, rel in _recipe_bearing().items()}

    def called(node) -> str:
        f = node.func
        return f.id if isinstance(f, ast.Name) else (
            f.attr if isinstance(f, ast.Attribute) else '')

    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if (not name.endswith('.py') or 'test_modules' in rel):
                    continue
                tree = ast.parse(path.read_text(errors='replace'))
                in_table = set()
                for _, value in _recipe_tables(tree):
                    in_table |= {id(n) for n in ast.walk(value)}
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Call) and called(node) in owned
                            and owned[called(node)] != rel
                            and id(node) not in in_table):
                        found.append(f'{rel}:{node.lineno} {called(node)}(...)')
    assert not found, ('recipe configs built from scratch:\n  '
                       + '\n  '.join(found))
    return f'{len(owned)} classes'


def t_config_flag_parsers_refuse_abbreviations():
    """A tool that adds config flags (ConfigArgs: add_config_args and the
    add_fov_args / add_encoder_args built on it) builds its parser with
    `allow_abbrev=False`, or `--fov` would be taken as a prefix of another
    flag. ConfigArgs refuses that parser when it runs; this finds it first."""
    import ast
    users = {'add_config_args', 'add_fov_args', 'add_encoder_args'}
    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if (not name.endswith('.py') or 'test_modules' in rel):
                    continue
                tree = ast.parse(path.read_text(errors='replace'))
                calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

                def name_of(n):
                    f = n.func
                    return f.id if isinstance(f, ast.Name) else (
                        f.attr if isinstance(f, ast.Attribute) else '')
                if not any(name_of(c) in users for c in calls):
                    continue
                for c in calls:
                    if name_of(c) != 'ArgumentParser':
                        continue
                    kw = {k.arg: k.value for k in c.keywords}
                    v = kw.get('allow_abbrev')
                    if not (isinstance(v, ast.Constant) and v.value is False):
                        found.append(f'{rel}:{c.lineno}')
    assert not found, ('parsers that add config flags without '
                       'allow_abbrev=False: ' + ', '.join(found))


#: The level kinds of `Cache.TREE`, as they begin a path component.
_TREE_KINDS = ('slide', 'seg', 'region', 'grid', 'plan', 'draw',
               'render', 'stage1', 'stage2')


def t_cache_paths_are_spelt_in_cache_only():
    """`Cache.py` is the one module that spells a `<kind>=` path: everything
    else asks an Address (`.dir`, `.entry`, `.children`). Found here: a string
    in code (not a docstring) that globs a level (`'ds=*'`) or holds one inside
    a path (`'/slide='`), and any call of the retired `cache_root`. Identity
    parts (`f'plan={...}'`) are not paths and are not looked at."""
    import ast
    import re
    kinds = '|'.join(_TREE_KINDS)
    pattern = re.compile(rf'(^(?:{kinds})=\*)|(/(?:{kinds})=)')
    found = []
    for top in _LINT_ROOTS:
        for dirpath, _, files in os.walk(_ROOT / top):
            for name in files:
                path = Path(dirpath) / name
                rel = path.relative_to(_ROOT).as_posix()
                if (not name.endswith('.py') or 'test_modules' in rel
                        or rel == 'locascope/core/cache/Cache.py'):
                    continue
                tree = ast.parse(path.read_text(errors='replace'))
                docs = {id(n.value) for n in ast.walk(tree)
                        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                            and id(node) not in docs and pattern.search(node.value)):
                        found.append(f'{rel}:{node.lineno} {node.value!r}')
                    if isinstance(node, ast.Call):
                        f = node.func
                        called = f.id if isinstance(f, ast.Name) else (
                            f.attr if isinstance(f, ast.Attribute) else '')
                        if called == 'cache_root':
                            found.append(f'{rel}:{node.lineno} cache_root(...)')
    assert not found, ('cache paths spelt outside Cache.py:\n  '
                       + '\n  '.join(found))


def t_recipes_equal_the_configs_they_replace():
    """Frozen copies of the expressions each moved recipe replaced: written out
    in full, a recipe must still be the same config -- the same ids, so every
    cache and checkpoint made under the old spelling stays valid. The exceptions are the
    two samplers changed on purpose (lattice, reference-bank), frozen here as
    they are."""
    from locascope.core.backbones.HestSeg import HestSegConfig
    from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, TissueMaskConfig
    from locascope.core.backbones.TissueSeg import PlaneSegConfig
    from locascope.core.backbones.Uni2PcaSeg import Uni2PcaSegConfig
    from locascope.core.tiles.TileSampler import (SAMPLER_RECIPES, InheritConfig, OverlapConfig,
                             RichnessConfig, SamplerConfig)
    from locascope.core.query_sim.FovSupply import FOV_RECIPES
    from locascope.core.query_sim.config import DomainGapConfig

    def same(name, new, old):
        assert new == old, f'{name}: {new} != {old}'
        assert new.identity_id() == old.identity_id(), name

    old_masks = {'none': TissueMaskConfig(seg=PlaneSegConfig('')),
                 'hsv': TissueMaskConfig(seg=PlaneSegConfig('hsv')),
                 'hest': TissueMaskConfig(seg=HestSegConfig()),
                 # moved off the class defaults on purpose (the one UNI2-PCA recipe: the fit sample half from HEST
                 # tissue, the canvas and the flat glass not encoded; batch 128): frozen here as it now is
                 'uni2_pca': TissueMaskConfig(seg=dataclasses.replace(Uni2PcaSegConfig(), fit_tissue_frac=0.5, unscanned_margin=0,
                                                                      skip_blank_sd=2.0, batch_tiles=128))}
    # HEST with the fine-tuned weights (training/HestFt v2); only model.weights differs from hest
    hest: TissueMaskConfig = old_masks['hest']
    old_masks['hest_ft'] = dataclasses.replace(hest, seg=dataclasses.replace(hest.seg, model=dataclasses.replace(
        hest.seg.model, weights=os.path.join(_paths.MODEL_WEIGHTS_DIR, 'hest_tissue_seg', 'hestft-v2-dcf7c6d2.pt'))))
    assert set(MASK_RECIPES) == set(old_masks)
    for k, old in old_masks.items():
        same(f'mask {k}', MASK_RECIPES[k], old)
        assert (MASK_RECIPES[k].seg_id(), MASK_RECIPES[k].region_id()) == (
            old.seg_id(), old.region_id()), k

    # the two draws the plain FoV recipe and the routing heads sample with, written out in
    # full. They differ from the class defaults on purpose (lattice caps
    # (0.50, 0.50, 0.50, 0.20), reference-bank floors 0.3 on the first three buckets,
    # max_tries_per_tile 10 for both); a checkpoint trained on the class defaults carries
    # another data record (see t_routing_data_record_moves_with_what_makes_the_tiles)
    overlap_disjoint = OverlapConfig(
        step=1.0, max_overlap_ratio=0.0, overlapping_share=0.0,
        jitter_offsets=((0.25, 1.0), (1.0, 0.25), (0.75, 1.0), (1.0, 0.75), (1.25, 1.25)),
        jitter_cap=0.0)
    inherit_off = InheritConfig(stack_kind='F', share=0.0, source_rung=None,
                                on_incomplete='drop')
    lattice = SamplerConfig(
        n_per_rung=100, seed=0,
        richness=RichnessConfig(
            scorer='background', edges=(0.15, 0.30, 0.50, 0.70, 0.85, 0.95),
            floors=(0.05, 0.15, 0.50, 0.0, 0.0, 0.0, 0.0),
            caps=(0.50, 0.50, 0.50, 0.20, 0.0, 0.0, 0.0),
            bucket_frame='per_rung', floor_frame='ask'),
        overlap=overlap_disjoint, inherit=inherit_off,
        candidates='lattice', max_tries_per_tile=10)
    reference_bank = SamplerConfig(
        n_per_rung=100, seed=0,
        richness=RichnessConfig(
            scorer='background', edges=(0.15, 0.30, 0.50, 0.70, 0.85, 0.95),
            floors=(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0),
            caps=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            bucket_frame='per_rung', floor_frame='ask'),
        overlap=overlap_disjoint, inherit=inherit_off,
        candidates='lattice', max_tries_per_tile=10)
    same('lattice', SAMPLER_RECIPES['lattice'], lattice)
    same('reference-bank', SAMPLER_RECIPES['reference-bank'], reference_bank)
    # the class defaults the diagnostics built from scratch: the gap
    same('plain gap', FOV_RECIPES['plain'].gap, DomainGapConfig())
    assert FOV_RECIPES['plain'].sampler == lattice

    camera_full = DomainGapConfig(
        rotation_choices=(0, 90, 180, 270), angle_jitter_deg=3.0,
        scale_range=(0.90, 1.15), query_mpp_jitter=0.0,
        brightness_range=(-0.08, 0.08), contrast_range=(-0.08, 0.08),
        saturation=1.0, color_temp_range=(-0.12, 0.12),
        vignette_range=(0.15, 0.45), vignette_p=0.5, distortion_p=0.5,
        distortion_k1_range=(-0.04, 0.04), distortion_k2=0.0,
        defocus_radius=2, chromatic_shift=2, noise_sigma=3.0, jpeg_quality=85, jpeg=True,
        photometric=True, geometric=True, stage_shift_max=0)
    camera_native = DomainGapConfig(
        rotation_choices=(0, 90, 180, 270), angle_jitter_deg=3.0,
        scale_range=(1.0, 1.0), query_mpp_jitter=0.0,
        brightness_range=(0.0, 0.0), contrast_range=(0.0, 0.0),
        saturation=1.0, color_temp_range=(0.0, 0.0),
        vignette_range=(0.0, 0.0), vignette_p=0.0, distortion_p=0.0,
        distortion_k1_range=(0.0, 0.0), distortion_k2=0.0,
        defocus_radius=0, chromatic_shift=0, noise_sigma=0.0, jpeg_quality=100, jpeg=True,
        photometric=False, geometric=True, stage_shift_max=0)
    for k, gap, sampler in (('routing-query', camera_full, lattice),
                            ('routing-support-native', camera_native, reference_bank)):
        r = FOV_RECIPES[k]
        same(f'{k} gap', r.gap, gap)
        same(f'{k} sampler', r.sampler, sampler)
        assert r.rungs == (1.0, 2.0, 4.0, 8.0, 16.0, 32.0) and r.sensor == (256, 256), k
    return (f'{len(old_masks)} masks, reference-bank, '
            f'2 routing recipes: same configs, same ids')


def t_gap_without_codec_is_a_new_id_and_moves_no_old_one():
    """`DomainGapConfig.jpeg` is in BASELINE as True: every config that keeps the codec has the parts (and the id) it had before
    the field existed; only `jpeg=False` adds a part, hence a new id."""
    from locascope.core.query_sim.FovSupply import FOV_RECIPES
    from locascope.core.query_sim.config import DomainGapConfig
    assert DomainGapConfig.BASELINE['jpeg'] is True and DomainGapConfig.BASELINE['jpeg_quality'] == 85
    assert DomainGapConfig().identity_parts() == []
    g = FOV_RECIPES['bench'].gap
    r = FOV_RECIPES['bench-real'].gap
    assert all(not p.startswith('jpeg=') for p in g.identity_parts() + r.identity_parts())
    n = dataclasses.replace(g, jpeg=False)
    assert n.identity_parts() == sorted(g.identity_parts() + ['jpeg=false']), n.identity_parts()
    assert n.identity_id() != g.identity_id()
    m = dataclasses.replace(r, jpeg=False)
    assert len({m.identity_id(), r.identity_id(), g.identity_id(), n.identity_id()}) == 4
    return 'jpeg=False: one new part, a new id; the codec on: the old parts'


# ── weights_id ────────────────────────────────────────────────────────────────

def t_weights_id_is_content():
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 3)
    a = CI.weights_id(m)
    assert len(a) == CI.ID_HEX, a
    assert a == CI.weights_id(m), 'not deterministic on the same module'

    same = torch.nn.Linear(4, 3)
    same.load_state_dict(m.state_dict())
    assert CI.weights_id(same) == a, 'same parameters gave a different id'

    with torch.no_grad():
        m.weight[0, 0] += 0.5
    assert CI.weights_id(m) != a, 'a changed parameter did not move the id'


def t_weights_id_ignores_device_and_layout():
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 3)
    a = CI.weights_id(m)
    if torch.cuda.is_available():
        assert CI.weights_id(m.cuda()) == a, \
            'moving to the GPU changed the id -- .cpu() is missing'
    # dtype is genuinely different numbers and MUST move it
    assert CI.weights_id(m.half()) != a


def t_weights_id_ignores_the_wrapper():
    """DataParallel and torch.compile prefix every key (`module.`, `_orig_mod.`);
    the weights are the same, so the id must be. The decoy is a changed weight
    under the same wrappers: the unwrapping must not unwrap the difference."""
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 3)
    a = CI.weights_id(m)
    dp = torch.nn.DataParallel(m)
    assert list(dp.state_dict())[0].startswith('module.'), 'the pit is not there'
    assert CI.weights_id(dp) == a, 'DataParallel moved the id'
    compiled = torch.compile(m)
    assert CI.weights_id(compiled) == a, 'torch.compile moved the id'
    assert CI.weights_id(torch.nn.DataParallel(compiled)) == a, \
        'compiled, then split across cards, moved the id'
    assert CI.unwrapped(torch.nn.DataParallel(compiled)) is m
    other = torch.nn.Linear(4, 3)
    other.load_state_dict(m.state_dict())
    with torch.no_grad():
        other.weight[0, 0] += 0.5
    assert CI.weights_id(torch.nn.DataParallel(other)) != a, \
        'a changed weight under the same wrapper kept the id'


def t_weights_id_reads_any_dtype_by_its_bytes() -> str:
    """The digest is over name, shape, dtype and raw bytes: pinned on a hand-written module in float32 (the ids stored before bfloat16
    could be read) and in bfloat16 (numpy has no such dtype, so the bytes are read through a uint8 view)."""
    m: torch.nn.Linear = torch.nn.Linear(2, 1)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0, 2.0]]))
        m.bias.copy_(torch.tensor([3.0]))
    assert CI.weights_id(m) == 'cdc8a87be59ffae7', CI.weights_id(m)
    m = m.to(torch.bfloat16)
    assert CI.weights_id(m) == '5ed9381d6ae8d87f', CI.weights_id(m)
    return 'float32 and bfloat16 digests as pinned'


# ── numerics ──────────────────────────────────────────────────────────────────

def t_numerics_table() -> str:
    from locascope.core.config.Numerics import NUMERICS, numerics
    want: Dict[str, Tuple[torch.dtype, Optional[torch.dtype], bool, torch.dtype]] = {
        'fp16': (torch.float32, torch.float16, False, torch.float16),
        'fp32': (torch.float32, None, False, torch.float32),
        'bf16': (torch.bfloat16, None, True, torch.bfloat16)}
    got: Dict[str, Tuple[torch.dtype, Optional[torch.dtype], bool, torch.dtype]] = {
        k: (n.weights, n.autocast, n.alone, n.computes) for k, n in NUMERICS.items()}
    assert got == want, got
    assert all(numerics(k) is NUMERICS[k] and NUMERICS[k].name == k for k in want)
    rejects(lambda: numerics('fp8'), "'bf16'")
    rejects(lambda: CI.ModelConfig(dtype='fp8').torch_dtype(), 'dtype must be one of')
    assert CI.ModelConfig(dtype='bf16').torch_dtype() is torch.bfloat16
    x: torch.Tensor = torch.zeros(2)
    assert NUMERICS['fp16'].inputs(x) is x and NUMERICS['fp32'].inputs(x) is x and NUMERICS['bf16'].inputs(x).dtype is torch.bfloat16
    return 'fp16 / fp32 / bf16'


def t_dtype_is_identity_only_when_not_default() -> str:
    from locascope.core.backbones.TileEncoder import encoder_config
    from locascope.core.stage2_retrieval.Retriever import trunk_id
    base: CI.IdentifiedConfig = encoder_config('uni2')
    fp16: CI.IdentifiedConfig = encoder_config('uni2').with_model(dtype='fp16')
    bf16: CI.IdentifiedConfig = encoder_config('uni2').with_model(dtype='bf16')
    assert base.identity_parts() == fp16.identity_parts()
    assert not any('dtype' in p for p in base.identity_parts()), base.identity_parts()
    assert bf16.identity_id() != base.identity_id()
    assert any('dtype' in p for p in bf16.identity_parts()), bf16.identity_parts()
    assert trunk_id(bf16) != trunk_id(base)
    return 'fp16: the old parts; bf16: its own id and trunk'


def t_weights_id_of_nothing():
    assert CI.weights_id(None) == '', \
        "no model means no weights to record; '' is the honest answer"


# ── registry ──────────────────────────────────────────────────────────────────

def t_registry_round_trip():
    @CI.register('t_demo')
    @dataclass(frozen=True)
    class Demo(CI.IdentifiedConfig):
        k: int = 3

    assert CI.config_from('t_demo') == Demo()
    assert CI.config_from('t_demo', k=9) == Demo(k=9)
    assert CI.config_from_json(CI.config_json(Demo(k=9))) == Demo(k=9)


#: MODULE LEVEL ON PURPOSE. This file has `from __future__ import annotations`
#: at the top, exactly as every module that defines a real config does, so
#: `_Outer.inner` is annotated with the STRING '_Inner'. A class defined inside
#: a test function would not reproduce that: `typing.get_type_hints` cannot see
#: a function's locals, which sends the resolution down its fallback path and
#: tests the branch that was already working.
@CI.register('t_inner')
@dataclass(frozen=True)
class _Inner(CI.IdentifiedConfig):
    a: int = 1


@CI.register('t_outer')
@dataclass(frozen=True)
class _Outer(CI.IdentifiedConfig):
    inner: _Inner = dataclasses.field(default_factory=_Inner)
    maybe: Optional[_Inner] = None
    k: int = 3


def t_json_round_trip_rebuilds_a_nested_config():
    """Under PEP 563 `f.type` is a string, so a nested config is only rebuilt
    if its annotation is resolved; otherwise it comes back as a plain DICT,
    the outer dataclass accepts it, and the failure surfaces far away."""
    text = CI.config_json(_Outer(inner=_Inner(a=7), k=9))
    back = CI.config_from_json(text)

    if not isinstance(back.inner, _Inner):
        raise AssertionError(
            f'inner came back as {type(back.inner).__name__}, not _Inner. A '
            f'dict here is accepted by the constructor and fails somewhere '
            f'else entirely')
    if back != _Outer(inner=_Inner(a=7), k=9):
        raise AssertionError(f'round trip changed the value: {back}')


def t_an_optional_nested_config_is_rebuilt_too():
    """`Optional[X]` is not a class, so a bare `issubclass` check misses it.
    `KeypointNetConfig.descriptor` is `Optional[DescriptorHeadConfig]`; both
    states have to survive the trip."""
    for value in (None, _Inner(a=5)):
        back = CI.config_from_json(CI.config_json(_Outer(maybe=value)))
        if back.maybe != value or (value is not None
                                   and not isinstance(back.maybe, _Inner)):
            raise AssertionError(
                f'Optional nested config came back as {back.maybe!r}, '
                f'expected {value!r}')


# ── a field that holds a chain of configs ─────────────────────────────────────
#
# `MultiPhasesConfig.phases` is a tuple of configs of DIFFERENT classes, in an
# order that matters. Module level for the reason above.

@CI.register('t_link_a')
@dataclass(frozen=True)
class _LinkA(CI.IdentifiedConfig):
    a: int = 1
    scratch: int = 0

    BASELINE = {'a': 1}
    NOT_IDENTITY = ('scratch',)


@CI.register('t_link_b')
@dataclass(frozen=True)
class _LinkB(CI.IdentifiedConfig):
    b: int = 2

    BASELINE = {'b': 2}
    VERSION = 3


@CI.register('t_chain')
@dataclass(frozen=True)
class _Chain(CI.IdentifiedConfig):
    links: Tuple[CI.IdentifiedConfig, ...] = ()
    k: int = 3

    BASELINE = {'links': (), 'k': 3}


def t_a_chain_of_configs_empty_is_the_baseline():
    assert _Chain().identity_parts() == [], _Chain().identity_parts()
    assert _Chain(links=()).identity_id() == _Chain().identity_id()


def t_a_chain_writes_its_classes_and_each_elements_parts():
    parts = _Chain(links=(_LinkA(a=2), _LinkB())).identity_parts()
    assert parts == ['links=["_LinkA","_LinkB"]', 'links[0].a=2'], parts


def t_a_chain_is_ordered_and_its_classes_count():
    ab, ba = _Chain(links=(_LinkA(), _LinkB())), _Chain(links=(_LinkB(), _LinkA()))
    assert ab.identity_id() != ba.identity_id(), 'the order of a chain is identity'
    ids = {_Chain().identity_id(), _Chain(links=(_LinkA(),)).identity_id(),
           _Chain(links=(_LinkB(),)).identity_id()}
    assert len(ids) == 3, 'a chain of baseline-valued links must still differ from none, and by class'
    assert (_Chain(links=(_LinkA(a=2),)).identity_id()
            != _Chain(links=(_LinkA(a=3),)).identity_id())


def t_a_chain_element_not_identity_is_skipped():
    assert (_Chain(links=(_LinkA(scratch=9),)).identity_id()
            == _Chain(links=(_LinkA(),)).identity_id())
    assert _Chain(links=(_LinkA(scratch=9),)).provenance() == {'links[0].scratch': 9}


def t_a_chain_collects_its_elements_versions():
    assert CI.versions_of(_Chain(links=(_LinkA(), _LinkB()))) == {_LinkB.__qualname__: 3}
    assert CI.versions_of(_Chain()) == {}


def t_json_round_trip_rebuilds_a_chain_of_different_classes():
    chain = _Chain(links=(_LinkB(b=7), _LinkA(a=4)), k=5)
    back = CI.config_from_json(CI.config_json(chain))
    assert back == chain, back
    assert [type(e).__name__ for e in back.links] == ['_LinkB', '_LinkA'], back.links
    assert isinstance(back.links, tuple)
    assert CI.config_from_json(CI.config_json(_Chain())) == _Chain()


def t_a_dict_that_is_not_a_config_is_refused_loudly():
    """The decoy for the two above: the failure must be an ERROR, not a value.
    A field annotated as a plain dict cannot be a serialised config --
    `_as_plain` only ever writes one for a nested config -- so the honest
    answer is to refuse."""
    @CI.register('t_notaconfig')
    @dataclass(frozen=True)
    class _NotAConfig(CI.IdentifiedConfig):
        k: int = 3

    text = json.dumps({'name': 't_notaconfig', 'fields': {'k': {'a': 1}}})
    try:
        CI.config_from_json(text)
    except TypeError:
        return
    raise AssertionError('a dict in a non-config field was accepted')


def t_registry_names_what_it_has():
    """An unknown name must list the known ones: the usual failure is a module
    nobody imported, not a typo."""
    rejects(lambda: CI.config_from('no_such_thing_here'), 'no_such_thing_here')
    try:
        CI.config_from('no_such_thing_here')
    except KeyError as e:
        assert 't_demo' in str(e), f'the error did not list what IS registered: {e}'


def t_registry_refuses_a_second_claim():
    @CI.register('t_dup')
    @dataclass(frozen=True)
    class A(CI.IdentifiedConfig):
        pass

    def again():
        @CI.register('t_dup')
        @dataclass(frozen=True)
        class B(CI.IdentifiedConfig):
            pass

    rejects(again, 't_dup')


#: head -> {'<config>=<VERSION>,...' (`versions_of(cfg.finder)`) -> short_id of the finder's pins and weights}: A.15 4.8, as check_fingerprint.
#: Filled from a run's printout (check_fingerprint); the weights are named below the output root (`Requirements.portable_parts`). A head with no entry does not fail the test, it is only listed as `NOT PINNED, fingerprint <hex>`.
_LEARNED_PINS: Dict[str, Dict[str, str]] = {
    'loftr': {'LoftrConfig=1': '4e6abf713eb6f9fc'},
    'aliked': {'AlikedExtractorConfig=1,LightGlueMatcherConfig=1': 'fd75112ccee17311'},
    'superpoint': {'LightGlueMatcherConfig=1,SuperPointExtractorConfig=1': 'ccabc43bb4bb20ed'},
    'disk': {'DiskExtractorConfig=1,LightGlueMatcherConfig=1': '681cb671103e4ad6'},
    'keynet-affnet-hardnet': {'AdalamMatcherConfig=1,KeynetAffnetHardnetExtractorConfig=1': '1f2c8e397b191467'},
    'lgsift': {'LgSiftExtractorConfig=1,LightGlueMatcherConfig=1': 'b114884bfd0ca219'},
    'dedode-b': {'DedodeExtractorConfig=1,DualSoftmaxMatcherConfig=1': 'fc8c27cf1c2e3a84'},
    'dedode-g': {'DedodeExtractorConfig=1,DualSoftmaxMatcherConfig=1': '7429e3ababf1ed39'},
    'loftr-builtin': {'LoftrConfig=1': '4e6abf713eb6f9fc'},
    'roma': {'RomaConfig=1': '3408a42d4df3dbd0'},
    'roma-builtin': {'RomaConfig=1': '3408a42d4df3dbd0'},
}

#: Stage.id pins of the arms whose stored results must keep their ids (`sift:ransac-ratio` ... ), copied from a run's printout. An arm with no
#: entry is only listed. The label always names the matcher.
_STAGE3_ID_PINS: Dict[str, str] = {
    'sift:ransac-ratio': 'sift-nn-ratio-ransac-ratio-4f53cda18c2baa0c',
    'sift:ransac-ncc-stop': 'sift-nn-ratio-ransac-ncc-stop-29dcb3e6dc06f6d5',
    'sift:magsac-ncc-stop': 'sift-nn-ratio-magsac-ncc-stop-b98e8f7c9605ab00',
    'sift:magsac-ncc-stop-ecc': 'sift-nn-ratio-magsac-ncc-stop-ecc-9947af205afeed3c',
    'aliked:ransac-ncc-stop': 'aliked-lightglue-ransac-ncc-stop-41369989ff9c549f',
    'loftr:ransac-ncc-stop': 'loftr-ransac-ncc-stop-548776e5ffa838fa',
}


def _heads() -> list:
    """Every head of the grammar: each extractor recipe (with its default matcher) and each joint."""
    from locascope.core.stage3_localization.PhaseRecipes import EXTRACTOR_RECIPES, JOINT_RECIPES
    return [*EXTRACTOR_RECIPES, *JOINT_RECIPES]


def t_stage3_grammar() -> str:
    """The grammar: the written examples, the default matcher spelled or not, every table combination spelled and parsed back, the
    vocabularies disjoint, the refusals."""
    from locascope.core import stage3_localization as S3
    from locascope.core.stage3_localization import Grammar
    from locascope.core.stage3_localization.PhaseRecipes import (CONFIRMER_RECIPES, DEFAULT_MATCHER, EXTRACTOR_RECIPES, FITTER_RECIPES,
                                                                 JOINT_RECIPES, MATCHER_RECIPES, OP_RECIPES)
    from locascope.core.stage3_localization.PointLocalizer import PointLocalizer, PointLocalizerConfig
    from locascope.cli.bench.BenchCommon import Stage
    for text, method, name in (('sift:magsac-ncc-stop', 'sift-nn-ratio', 'magsac-ncc-stop'),
                               ('x2:sift:magsac-ncc-stop-ecc', 'x2-sift-nn-ratio', 'magsac-ncc-stop-ecc'),
                               ('disk:magsac-ncc-stop', 'disk-lightglue', 'magsac-ncc-stop'),
                               ('disk-lightglue:magsac-ncc-stop', 'disk-lightglue', 'magsac-ncc-stop'),
                               ('loftr:ransac-ncc-stop', 'loftr', 'ransac-ncc-stop'),
                               ('sift:ransac-ratio', 'sift-nn-ratio', 'ransac-ratio'),
                               ('sift:magsac-affine-ncc-stop', 'sift-nn-ratio', 'magsac-affine-ncc-stop'),
                               ('sift:ransac-similarity-ncc-stop', 'sift-nn-ratio', 'ransac-similarity-ncc-stop')):
        m, n, cfg, cls = S3.recipe(text)
        assert (m, n) == (method, name), (text, m, n)
        assert cls is PointLocalizer and type(cfg) is PointLocalizerConfig, text
    # the default matcher spelled or not is one config and one Stage.id
    a, b = S3.recipe('sift:magsac-ncc-stop'), S3.recipe('sift-nn-ratio:magsac-ncc-stop')
    assert a[:3] == b[:3] and Stage(3, *a, {}).id == Stage(3, *b, {}).id
    assert Stage(3, *a, {}).id.startswith('sift-nn-ratio-magsac-ncc-stop-'), Stage(3, *a, {}).id
    # every head x fitter x confirmer x {no op, ecc}: spelled, then parsed back to the same config (no ambiguity)
    n_all = 0
    for head in _heads():
        for f in FITTER_RECIPES:
            for c in CONFIRMER_RECIPES:
                for ops in ([], ['ecc']):
                    label, name, cfg = Grammar.parse(f'{head}:{f}-{c}' + ''.join(f'-{o}' for o in ops))
                    again = Grammar.parse(Grammar.spell(label, f, c, ops))
                    assert again == (label, name, cfg), (head, f, c, ops)
                    n_all += 1
    # the vocabularies: no name in two places; each extractor has a default that builds; an op has no '-'
    assert not (set(EXTRACTOR_RECIPES) & set(JOINT_RECIPES)) and not ((set(EXTRACTOR_RECIPES) | set(JOINT_RECIPES)) & set(S3.METHODS))
    assert set(DEFAULT_MATCHER) == set(EXTRACTOR_RECIPES) and set(DEFAULT_MATCHER.values()) <= set(MATCHER_RECIPES)
    assert all('-' not in o for o in OP_RECIPES)
    for e in EXTRACTOR_RECIPES:
        S3.recipe(f'{e}:ransac-ncc-stop')
    # the refusals: a pair without weights, an unknown name (the message lists the table), the old spelling
    rejects(lambda: S3.recipe('akaze-lightglue:magsac-ncc-stop'), 'akaze')
    rejects(lambda: S3.recipe('sift-lightglue:magsac-ncc-stop'), 'sift')
    rejects(lambda: S3.recipe('nosuch:magsac-ncc-stop'), 'extractors')
    rejects(lambda: S3.recipe('sift:nosuch-ncc-stop'), 'fitters')
    rejects(lambda: S3.recipe('sift:magsac-nosuch'), 'confirmers')
    rejects(lambda: S3.recipe('sift:magsac-ncc-stop-nosuch'), 'ops')
    rejects(lambda: S3.recipe('sift:magsac-ncc-stop-ecc-ecc'), 'ops')
    rejects(lambda: S3.recipe('sift:ncc-stop-magsac'), 'fitters')
    rejects(lambda: S3.recipe('sift:default'), 'fitters')
    rejects(lambda: S3.recipe('aliked-lightglue:ncc-stop'), 'extractors')
    return f'{n_all} spellings'


def t_stage3_ids() -> str:
    """What is and is not identity: `stop=False` leaves `min_confidence` out of the id, `stop=True` does not; the finder is in the id (an
    extractor, a matcher, an op each move it); `workers` and `schedule` do not. The Stage.ids of the migrated arms are pinned once filled."""
    from locascope.core import stage3_localization as S3
    from locascope.cli.bench.BenchCommon import Stage
    cfg_of = lambda spec: S3.recipe(spec)[2]
    default = cfg_of('sift:ransac-ratio')
    for v in (0.0, 0.3, 0.6, 1.0):
        cfg = dataclasses.replace(default, confirmer=dataclasses.replace(default.confirmer, min_confidence=v))
        assert cfg.identity_id() == default.identity_id(), (v, cfg.identity_parts())
    stopping = cfg_of('sift:ransac-ncc-stop')
    assert dataclasses.replace(stopping, confirmer=dataclasses.replace(stopping.confirmer, min_confidence=0.5)).identity_id() != stopping.identity_id()
    ids = {dataclasses.replace(stopping, confirmer=dataclasses.replace(stopping.confirmer, stop=False, min_confidence=v)).identity_id()
           for v in (0.0, 0.5, 0.6)}
    assert len(ids) == 1, ids
    ecc = cfg_of('sift:ransac-ncc-stop-ecc')
    assert ecc.identity_id() != stopping.identity_id() and any(p.startswith('ops') for p in ecc.identity_parts()), ecc.identity_parts()
    assert len({cfg_of(f'{h}:ransac-ncc-stop').identity_id() for h in ('sift', 'aliked', 'loftr')}) == 3, 'the finder is in the id'
    assert cfg_of('sift:ransac-ncc-stop') != cfg_of('akaze:ransac-ncc-stop') and \
        cfg_of('sift:ransac-ncc-stop').identity_id() != cfg_of('akaze:ransac-ncc-stop').identity_id()
    assert dataclasses.replace(stopping, workers=1, schedule='ramp').identity_id() == stopping.identity_id()
    ids = {}
    for spec in ('sift:ransac-ratio', 'sift:ransac-ncc-stop', 'sift:magsac-ncc-stop', 'sift:magsac-ncc-stop-ecc',
                 'aliked:ransac-ncc-stop', 'loftr:ransac-ncc-stop'):
        ids[spec] = Stage(3, *S3.recipe(spec), {}).id
        if spec in _STAGE3_ID_PINS:
            assert ids[spec] == _STAGE3_ID_PINS[spec], (spec, ids[spec], _STAGE3_ID_PINS[spec])
    unpinned = sorted(s for s in ids if s not in _STAGE3_ID_PINS)
    return 'ok' + (f'; NOT PINNED YET (fill _STAGE3_ID_PINS): {ids}' if unpinned else '')


def t_stage3_coarsen_prefix() -> str:
    """`x<N>:` in front of a stage 3 text sets `coarsen` N (a new id, a label of its own), no prefix is x1; `schedule` is not identity;
    x1:, x3: and an unknown head are refused."""
    from locascope.core import stage3_localization as S3
    from locascope.cli.bench.BenchCommon import Stage
    base_method, base_name, base, _ = S3.recipe('sift:magsac-ncc-stop')
    assert base.coarsen == 1 and base_method == 'sift-nn-ratio', (base.coarsen, base_method)
    assert not any(p.startswith('coarsen') for p in base.identity_parts())
    ids = {}
    for n in (2, 4):                                       # x8 is above sift's limit (`t_stage3_coarsen_is_limited_by_the_finder`)
        method, name, cfg, cls = S3.recipe(f'x{n}:sift:magsac-ncc-stop')
        assert (method, name, cfg.coarsen) == (f'x{n}-sift-nn-ratio', 'magsac-ncc-stop', n), (method, name, cfg.coarsen)
        assert f'coarsen={n}' in cfg.identity_parts(), cfg.identity_parts()
        assert dataclasses.replace(cfg, coarsen=1) == base, 'the prefix changes nothing but coarsen'
        stage = Stage(3, method, name, cfg, cls, {})
        assert stage.id.startswith(f'x{n}-sift-nn-ratio-magsac-ncc-stop-'), stage.id
        ids[n] = cfg.identity_id()
    assert len(set(ids.values()) | {base.identity_id()}) == 3, (ids, base.identity_id())
    for h in ('sift', 'aliked'):                           # every head takes the prefix up to its own limit (loftr: x1 only)
        assert S3.recipe(f'x2:{h}:ransac-ncc-stop')[2].coarsen == 2
    assert dataclasses.replace(base, schedule='flat').identity_id() == base.identity_id()
    assert dataclasses.replace(base, schedule='flat').identity_parts() == base.identity_parts()
    rejects(lambda: S3.recipe('x1:sift:magsac-ncc-stop'), 'x1')
    rejects(lambda: S3.recipe('x3:sift:magsac-ncc-stop'), 'coarsen')
    rejects(lambda: S3.recipe('x2:nohead:ransac-ncc-stop'), 'nohead')
    rejects(lambda: dataclasses.replace(base, schedule='sprint'), 'schedule')
    return 'ok'


def t_stage3_coarsen_is_limited_by_the_finder() -> str:
    """`finder.max_coarsen` (sift 4, aliked 2, loftr 1) is checked when the config is built, so a run above it never starts; it is not a
    field, so no id moves."""
    from locascope.core import stage3_localization as S3
    limits = {'sift': 4, 'aliked': 2, 'loftr': 1}
    for h, limit in limits.items():
        finder = S3.recipe(f'{h}:ransac-ncc-stop')[2].finder
        assert finder.max_coarsen == limit, (h, finder.max_coarsen)
        for n in (1, 2, 4, 8):
            text = f'x{n}:{h}:ransac-ncc-stop' if n > 1 else f'{h}:ransac-ncc-stop'
            if n <= limit:
                assert S3.recipe(text)[2].coarsen == n, text
            else:
                rejects(lambda: S3.recipe(text), f'limit x{limit}')
    rejects(lambda: S3.recipe('x8:sift:magsac-ncc-stop'), 'ExtractMatchConfig')
    rejects(lambda: S3.recipe('x4:aliked:ransac-ncc-stop'), 'ExtractMatchConfig')
    rejects(lambda: S3.recipe('x2:loftr:ransac-ncc-stop'), 'LoftrConfig')
    return 'sift <= x4, aliked <= x2, loftr x1'


def t_stage3_cascade_list() -> str:
    """`cascade-list:<recipe>`: three recipes, three ids; each pass IS the arm's Merge recipe and the arm's stage 3 (`x<N>:sift:magsac-ncc-stop`); the
    prefix, a `topk` that is not the passes' `topk_in`, a pass that does not stop and a pass above its finder's limit are refused;
    `localizer_class` finds each config's localizer; an inner field is part of the id."""
    from locascope.core import stage3_localization as S3
    from locascope.core.stage2_retrieval.RetrieverMergeBoxes import MERGE_RECIPES
    from locascope.core.stage3_localization.PointLocalizer import PointLocalizer
    from locascope.core.stage3_localization.LocalizerCascadeList import CASCADE_LIST_RECIPES, LocalizerCascadeList, CascadePass
    assert len(CASCADE_LIST_RECIPES) == 3, list(CASCADE_LIST_RECIPES)
    ids = {k: v.identity_id() for k, v in CASCADE_LIST_RECIPES.items()}
    assert len(set(ids.values())) == 3, ids
    for k, v in CASCADE_LIST_RECIPES.items():
        assert S3.recipe(f'cascade-list:{k}') == ('cascade-list', k, v, LocalizerCascadeList), k
    cfg = CASCADE_LIST_RECIPES['nms-x4-seed-x2-sift-magsac-ncc-stop']
    assert cfg.first.localizer == S3.recipe('x4:sift:magsac-ncc-stop')[2]
    assert cfg.second.localizer == S3.recipe('x2:sift:magsac-ncc-stop')[2]
    assert cfg.first.merge == MERGE_RECIPES['nms'] and cfg.second.merge == MERGE_RECIPES['seed']
    rejects(lambda: S3.recipe('x2:cascade-list:nms-x4-seed-x2-sift-magsac-ncc-stop'), 'coarsen')
    rejects(lambda: dataclasses.replace(cfg, topk=100), 'STAGE3_TOPK')
    rejects(lambda: CascadePass(merge=MERGE_RECIPES['seed'], localizer=S3.recipe('sift:ransac-ratio')[2]), 'stop')
    rejects(lambda: S3.recipe('x8:sift:magsac-ncc-stop'), 'ExtractMatchConfig')
    assert S3.localizer_class(S3.recipe('sift:ransac-ratio')[2]) is PointLocalizer
    assert S3.localizer_class(S3.recipe('loftr:ransac-ncc-stop')[2]) is PointLocalizer
    assert S3.localizer_class(cfg) is LocalizerCascadeList
    rejects(lambda: S3.localizer_class(MERGE_RECIPES['seed']), 'no stage 3 method')
    inner = dataclasses.replace(cfg.first.localizer, fitter=dataclasses.replace(cfg.first.localizer.fitter, min_inliers=11))
    moved = dataclasses.replace(cfg, first=dataclasses.replace(cfg.first, localizer=inner))
    assert moved.identity_id() != cfg.identity_id()
    return str(ids)


def t_merge_recipes_are_three_different_entries() -> str:
    """`merge:<recipe>`: the three recipes of `MERGE_RECIPES` have three ids; the retriever is the one the registry says; the class is identity
    (`RetrieverConfig`), so no other method's id is this one's; a field that makes no sense is refused."""
    from locascope.core import stage2_retrieval as S2
    from locascope.core.stage2_retrieval.RetrieverMergeBoxes import MERGE_RECIPES, RetrieverMergeBoxes, RetrieverMergeBoxesConfig
    assert set(MERGE_RECIPES) == {'seed', 'nms', 'g1c4'}
    ids = {k: v.identity_id() for k, v in MERGE_RECIPES.items()}
    assert len(set(ids.values())) == 3, ids
    assert S2.retriever_class(MERGE_RECIPES['seed']) is RetrieverMergeBoxes
    for k in MERGE_RECIPES:
        method, name, cfg, cls = S2.recipe(f'merge:{k}')
        assert (method, name, cfg, cls) == ('merge', k, MERGE_RECIPES[k], RetrieverMergeBoxes), (method, name)
    assert RetrieverMergeBoxesConfig.VERSION == 0
    rejects(lambda: dataclasses.replace(MERGE_RECIPES['seed'], adjacent_to='all'), 'adjacent_to')
    rejects(lambda: dataclasses.replace(MERGE_RECIPES['g1c4'], cap_sides=0.5), 'cap_sides')
    rejects(lambda: dataclasses.replace(MERGE_RECIPES['seed'], topk_in=0), 'topk_in')
    rejects(lambda: dataclasses.replace(MERGE_RECIPES['seed'], gap_tiles=-1.0), 'gap_tiles')
    return str(ids)


def t_stage3_fit_vocabulary_is_checked() -> str:
    """Every legal estimator x warp builds and is a recipe of `FITTER_RECIPES`; magsac with similarity (OpenCV has none) and unknown names are
    refused; the registries hold what they should."""
    from locascope.core import stage3_localization as S3
    from locascope.core.stage3_localization.PhaseRecipes import FITTER_RECIPES
    from locascope.core.stage3_localization.PointFit import ESTIMATORS, OPS, WARPS, ConfirmerConfig, FitterConfig
    legal = set()
    for warp, kind in WARPS.items():
        for est in kind.estimators:
            legal.add(FitterConfig(estimator=est, warp=warp))
    assert legal == set(FITTER_RECIPES.values()), 'every legal estimator x warp has a name in FITTER_RECIPES, and no other'
    rejects(lambda: FitterConfig(estimator='magsac', warp='similarity'), 'similarity')
    rejects(lambda: FitterConfig(estimator='lmeds'), 'estimator')
    rejects(lambda: FitterConfig(warp='projective'), 'warp')
    rejects(lambda: ConfirmerConfig(kind='nope'), 'confidence')
    base = S3.recipe('sift:ransac-ncc-stop')[2]
    rejects(lambda: dataclasses.replace(base, ops=(S3.recipe('sift:ransac-ncc-stop-ecc')[2].ops[0],) * 2), 'once')
    assert set(S3.METHODS) == {'cascade-list'}
    assert set(ESTIMATORS) == {'ransac', 'magsac'} and set(OPS) == {'ecc'}
    return 'ok'


def t_stage3_learned_pins_follow_the_version() -> str:
    """A finder's pins / weights changed under the same VERSIONs fails (bump the provider's config VERSION: the old cache goes stale). Per head
    (each extractor recipe with its default matcher, each joint): no requirement -> every VERSION in the finder is 0; else the fingerprint
    of the requirements is the one pinned for the VERSIONs the finder carries. A weight without a digest fails."""
    from locascope.core import stage3_localization as S3
    from locascope.core.stage3_localization.PointMatching import FINDERS, phase_class
    out = []
    for head in _heads():
        finder = S3.recipe(f'{head}:ransac-ncc-stop')[2].finder
        F = phase_class(FINDERS, finder)
        req = F.requirements(finder)
        versions = CI.versions_of(finder)
        key = ','.join(f'{k}={v}' for k, v in versions.items())
        if not req.pins and not req.weights:
            assert not versions, f'{head}: nothing external, every VERSION stays 0: {versions}'
            continue
        assert versions, f'{head}: it depends on {sorted({**req.pins, **req.weights})} but no config VERSION is set'
        assert all(req.weights.values()), f'{head}: a weight has no sha256 in its provider'
        got = CI.short_id(req.portable_parts())
        want = _LEARNED_PINS.get(head, {}).get(key)
        if want is None:
            out.append(f'{head} {key}: NOT PINNED, fingerprint {got}')
        elif want != got:
            raise AssertionError(f'{head}: pins/weights changed under {key} ({want} -> {got}); bump the VERSION of the provider whose '
                                 f'pins or weights changed and pin {got!r} under the new versions')
        else:
            out.append(f'{head} {key} {got}')
    return '; '.join(out)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    argparse.ArgumentParser().parse_args()

    print('enc')
    check('one value, one string',            t_enc_keeps_one_value_one_string)
    check('injective',                        t_enc_is_injective)

    print('parts_of')
    check('baseline values are omitted',      t_baseline_values_are_omitted)
    check('differences appear sorted',        t_differences_appear_sorted)
    check('NOT_IDENTITY is skipped',          t_not_identity_is_skipped)
    check('a field the baseline lacks counts', t_field_absent_from_baseline_always_counts)
    check('nested against its own baseline',  t_nested_is_against_its_own_baseline)
    check('nested class is identity',         t_nested_class_is_part_of_the_identity)
    check('a config in a baseline is refused', t_a_baseline_holding_a_config_is_refused)
    check('exclude drops by name',            t_exclude_drops_by_name)

    print('ids, versions, records')
    check('short_id tracks the parts',        t_short_id_tracks_the_parts)
    check('versions follow the owner',        t_versions_follow_the_owner)
    check('record_diff names the field',      t_record_names_what_differs)
    check('env check: strict, relaxed, refused', t_env_check_modes)
    check('environment',                      t_environment_names_the_libraries)
    check('routing data record',              t_routing_data_record_moves_with_what_makes_the_tiles)

    print('encoders by name')
    check('a CoAE name -> its trunk config',   t_a_coae_name_builds_its_trunk_config)
    check("prototype: weights_files = the encoder's", t_prototype_weights_files_are_the_encoders_checkpoints)

    print('every config')
    check('own, complete, literal baseline',  t_every_config_owns_a_complete_literal_baseline)
    check('every identity field moves the id', t_every_identity_field_moves_the_id)

    print('lint')
    check('hashlib only in ConfigIdentity',   t_nothing_else_hashes_for_identity)
    check('only entry points set sys.path',   t_only_entry_points_set_sys_path)

    print('recipes')
    check('every recipe writes every field',  t_every_recipe_writes_every_field)
    check('no config constant outside one',   t_no_config_constant_outside_a_recipe_table)
    check('recipe configs built only in one', t_recipe_configs_are_built_only_in_a_recipe)
    check('config-flag parsers refuse abbrev', t_config_flag_parsers_refuse_abbreviations)
    check('moved recipes are the same configs', t_recipes_equal_the_configs_they_replace)
    check('stage 3 grammar: parse, spell, vocabularies, refusals', t_stage3_grammar)
    check('stage 3 ids: what is identity, Stage.id by finder', t_stage3_ids)
    check('stage 3 x<N>: prefix sets coarsen; no prefix keeps ids', t_stage3_coarsen_prefix)
    check('stage 3 coarsen is limited by the finder', t_stage3_coarsen_is_limited_by_the_finder)
    check('stage 3 cascade-list: recipes, passes, refusals', t_stage3_cascade_list)
    check('stage 2 merge: three recipes, three ids', t_merge_recipes_are_three_different_entries)
    check('stage 3 estimator / warp / confirmer / ops are checked', t_stage3_fit_vocabulary_is_checked)
    check('stage 3 learned pins follow VERSION', t_stage3_learned_pins_follow_the_version)
    check('no codec: a new id, no old one moves', t_gap_without_codec_is_a_new_id_and_moves_no_old_one)

    print('weights_id')
    check('hashes content, not names',        t_weights_id_is_content)
    check('ignores device, not dtype',        t_weights_id_ignores_device_and_layout)
    check('ignores the wrapper, not a weight', t_weights_id_ignores_the_wrapper)
    check('empty when there is no model',     t_weights_id_of_nothing)
    check('reads any dtype by its bytes',     t_weights_id_reads_any_dtype_by_its_bytes)

    print('numerics')
    check('the table, its refusals',          t_numerics_table)
    check('dtype is identity only off the default', t_dtype_is_identity_only_when_not_default)

    print('registry')
    check('name -> config -> json -> config', t_registry_round_trip)
    check('json rebuilds a NESTED config',    t_json_round_trip_rebuilds_a_nested_config)
    check('Optional nested too',              t_an_optional_nested_config_is_rebuilt_too)
    check('a non-config dict is refused',     t_a_dict_that_is_not_a_config_is_refused_loudly)
    check('a chain: empty is the baseline',   t_a_chain_of_configs_empty_is_the_baseline)
    check('a chain writes classes and parts', t_a_chain_writes_its_classes_and_each_elements_parts)
    check('a chain is ordered; classes count', t_a_chain_is_ordered_and_its_classes_count)
    check('a chain element\'s NOT_IDENTITY',   t_a_chain_element_not_identity_is_skipped)
    check('a chain collects versions',        t_a_chain_collects_its_elements_versions)
    check('json rebuilds a chain',            t_json_round_trip_rebuilds_a_chain_of_different_classes)
    check('an unknown name lists the known',  t_registry_names_what_it_has)
    check('one name, one claimant',           t_registry_refuses_a_second_claim)

    bad = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(bad)}/{len(_RESULTS)} passed')
    if bad:
        print('failed: ' + ', '.join(bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
