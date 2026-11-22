#!/usr/bin/env python3
"""Tests of the factor card's small modules that need no slide and no FM (`locascope/training/Card`): the quarter turns and the facing of a
photo -> scan map, the place's own candidates (`CardSchedule.points`) and the reduction of a query's scores (`CardSchedule.reduce`) against a
brute-force count, the cache's places and scores (a round trip bit for bit, ids), the card's quantities and the bootstrap, the registry.

    python tests/TestCard/test_card.py

CPU is enough. The slide parts: tests/TestCard/test_card_slide.py.
"""
from __future__ import annotations

import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.cli.bench.BenchCommon import ORACLE                                  # noqa: E402
from locascope.core.cache.Cache import Address, Entry                               # noqa: E402
from locascope.core.config.ConfigIdentity import parts_of, record                   # noqa: E402
from locascope.training.Card.CardConfig import CARD_RUNS, CardConfig, CardRun, DenseConfig, RealPhotoConfig   # noqa: E402
from locascope.training.Card.Contract import STRIDE, TILE, Gallery, Place, Site      # noqa: E402
from locascope.training.Card.Factors import Boot, card_parts                         # noqa: E402
from locascope.training.Card.Features import build_feature, feature_identity        # noqa: E402
from locascope.training.Card.Files import (N_SLOTS, PLACES_KEY, FeatureTable, Gathered, LocationTable, PlacesSpec, PlacesStore, ScoresStore,   # noqa: E402
                                           ScoreSpec, feature_tag, gather)
from locascope.training.Card.PhotoGeometry import check_quarter_turns, facing, quarter_turn, raw_turn   # noqa: E402
from locascope.training.Card.Registry import register                                # noqa: E402
from locascope.training.Card.Schedule import (CARD_CENTRE, CARD_N_NEAR, CARD_N_POINTS, CARD_NB0, CARD_RADII, CARD_RANKS, CARD_SLOT, CARD_STATS,   # noqa: E402
                                              CardPlace, CardSchedule)

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], str]) -> None:
    try:
        msg: str = fn()
        _RESULTS.append((name, None))
        print(f'PASS  {name}: {msg}', flush=True)
    except BaseException as exc:                                                     # noqa: BLE001
        _RESULTS.append((name, exc))
        print(f'FAIL  {name}: {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()


def _raises(fn: Callable[[], Any], kind: type) -> bool:
    try:
        fn()
    except kind:
        return True
    return False


def _rot(phi_deg: float, s: float) -> np.ndarray:
    """s R(phi) as a 3x3 matrix with a translation."""
    t: float = float(np.radians(phi_deg))
    return np.array([[s * np.cos(t), -s * np.sin(t), 5.0], [s * np.sin(t), s * np.cos(t), 7.0], [0.0, 0.0, 1.0]])


def t_a_quarter_turn() -> str:
    check_quarter_turns()
    k: int
    for k in range(4):
        m: np.ndarray = quarter_turn(k, 7, 5)
        assert np.allclose(m[:2, :2] @ m[:2, :2].T, np.eye(2)), k
    return 'quarter_turn agrees with np.rot90 at k = 0..3 (the pixel a pixel goes to), and its linear part is a rotation'


def t_b_facing() -> str:
    w, h = 640, 480
    k0: int
    for k0 in range(4):
        phi: float
        s: float
        for phi, s in ((1.5, 0.9), (-2.5, 0.89)):
            hb: np.ndarray = np.linalg.inv(quarter_turn(k0, w, h)) @ _rot(phi, s)
            k, ang, sc, m = facing(hb, w, h)
            assert k == k0, (k0, phi, k)
            assert abs(ang - phi) < 1e-6 and abs(sc - s) < 1e-9, (k0, phi, s, ang, sc)
            assert np.allclose(m, _rot(phi, s)), 'the matrix of the turned box'
            lin: np.ndarray = np.eye(3)
            lin[:2, :2] = _rot(phi, s)[:2, :2] @ quarter_turn(k0, TILE, TILE)[:2, :2]
            assert raw_turn(lin) == k0, ('raw_turn', k0, phi)
    return 'facing gives the quarter turn, the angle left and the scale of a known map (4 turns x 2 angles); raw_turn gives the quarter turn of a photo tile'


def _gallery(n: int, y0: float = 127.5, x0: float = 127.5, weight: float = 1.0) -> Gallery:
    return Gallery('k', np.zeros((n, TILE, TILE, 3), dtype=np.uint8), np.zeros((n, 2), dtype=np.float64), np.ones(n, dtype=np.float32), weight, y0, x0)


def t_c_points() -> str:
    cfg: CardConfig = CardConfig()
    sched: CardSchedule = CardSchedule(cfg)
    g: Gallery = _gallery(0)
    place: Place = Place(('s', 'p', '0_0'), 's', 500.0, 700.0, 'w', 'u')
    pts: np.ndarray = sched.points(place, g)
    assert pts.shape == (50, 2) and CARD_N_POINTS == 50 and CARD_NB0 == 25 and CARD_N_NEAR == 25, pts.shape
    assert tuple(pts[0]) == (500.0, 700.0), 'slot 0 is the place\'s centre'
    i: int
    r: int
    for i, r in enumerate(CARD_RADII):
        ring: np.ndarray = pts[1 + cfg.dirs * i:1 + cfg.dirs * (i + 1)]
        d: np.ndarray = np.hypot(ring[:, 0] - 500.0, ring[:, 1] - 700.0)
        assert np.allclose(d, r), (r, d)
    ny, nx = g.nearest(500.0, 700.0)
    assert (ny, nx) == (127.5 + STRIDE * 3, 127.5 + STRIDE * 4), (ny, nx)
    steps: List[int] = [s * STRIDE for s in range(-2, 3)]
    want: np.ndarray = np.array([(ny + dy, nx + dx) for dy in steps for dx in steps])
    assert np.array_equal(pts[CARD_NB0:], want), 'the neighbourhood: the lattice position nearest the place, +-2 steps on each axis, row-major'
    assert tuple(pts[sched.lat_slot]) == (ny, nx) and sched.lat_slot == 37 and CARD_CENTRE == 12
    assert _raises(lambda: CardSchedule(CardConfig(radii=(16, 32))), ValueError), 'another slot layout is refused'
    return 'slot 0 = the centre, the rings at 16 / 32 / 64 px, the 5 x 5 neighbourhood round the nearest lattice position, lat_slot 37'


def _cplace(g: Gallery, place: Place, sched: CardSchedule, cent: np.ndarray) -> CardPlace:
    n: int = len(g.tiles)
    pts: np.ndarray = sched.points(place, g)
    dy: np.ndarray = pts[CARD_NB0:, 0] - place.cy
    dx: np.ndarray = pts[CARD_NB0:, 1] - place.cx
    return CardPlace(place, pts, np.ones(CARD_N_POINTS, dtype=bool), n, {}, torch.arange(n), torch.ones(CARD_N_POINTS, dtype=torch.bool), dy, dx,
                     torch.as_tensor(dy), torch.as_tensor(dx), torch.ones(CARD_N_NEAR, dtype=torch.float64), torch.as_tensor(cent),
                     torch.ones(n, dtype=torch.float32))


def t_d_reduce() -> str:
    cfg: CardConfig = CardConfig()
    sched: CardSchedule = CardSchedule(cfg)
    n: int = 300
    cent: np.ndarray = np.stack([np.arange(n) * 128.0 + 10000.0, np.zeros(n)], axis=1)       # the gallery's tiles: all far from the place
    g: Gallery = _gallery(n)
    place: Place = Place(('s', 'p', '0_0'), 's', 500.0, 700.0, 'w', 'u')
    cp: CardPlace = _cplace(g, place, sched, cent)
    dy, dx = cp.nb_dy, cp.nb_dx
    ov: np.ndarray = np.clip(TILE - np.abs(dy), 0, None) * np.clip(TILE - np.abs(dx), 0, None) / (TILE * TILE)     # scale 1, by hand
    bad: int = 0
    seed: int
    for seed in range(30):
        rng: np.random.Generator = np.random.default_rng(seed)
        S: torch.Tensor = torch.as_tensor(rng.uniform(0.0, 0.5, (4, n + CARD_N_POINTS)), dtype=torch.float32)
        S[0, n + sched.lat_slot] = float(rng.uniform(0.3, 0.9))                              # the positive: the nearest lattice tile, right turn
        S[0, n] = float(rng.uniform(0.3, 0.9))                                               # the tile centred on the place
        out: np.ndarray = sched.reduce(S, g, cp, 1.0)
        assert out.shape == (sched.n_slots,), out.shape
        s: np.ndarray = S.double().numpy()
        nb: np.ndarray = s[:, n + CARD_NB0:]                                                 # [4, 25]
        lat: float = float(nb[0, CARD_CENTRE])
        keep: np.ndarray = np.ones((4, CARD_N_NEAR), dtype=bool)
        keep[0, CARD_CENTRE] = False
        dist: np.ndarray = np.concatenate([s[:, :n].flatten(), nb[keep]])
        assert out[CARD_SLOT['rank_lat']] == 1 + int((dist > lat).sum()), ('rank_lat', seed)
        assert abs(out[CARD_SLOT['lat']] - lat) < 1e-12
        best: float = float(nb[0][ov >= cfg.pos].max())
        keep_b: np.ndarray = np.ones((4, CARD_N_NEAR), dtype=bool)
        keep_b[0] = ov == 0
        dist_b: np.ndarray = np.concatenate([s[:, :n].flatten(), nb[keep_b]])
        assert abs(out[CARD_SLOT['best']] - best) < 1e-12, ('best', seed)
        assert out[CARD_SLOT['rank_best']] == 1 + int((dist_b > best).sum()), ('rank_best', seed)
        assert out[CARD_SLOT['rank_c0']] == 1 + int((dist_b > s[0, n]).sum()), ('rank_c0', seed)
        top: np.ndarray = np.sort(dist)[::-1]
        k: int
        for k in CARD_RANKS:
            assert abs(out[CARD_SLOT[f's{k}']] - top[k - 1]) < 1e-12, (f's{k}', seed)
        j: int
        for j in range(1, cfg.top + 1):
            assert abs(out[CARD_SLOT[f'top{j}_s']] - top[j - 1]) < 1e-12, (f'top{j}_s', seed)
        assert out[CARD_SLOT['n_far']] == 4 * n and out[CARD_SLOT['weight']] == 1.0
        s100: float = float(out[CARD_SLOT['s100']])
        bad += int((lat > s100) != (out[CARD_SLOT['rank_lat']] <= 100))
    assert bad == 0, f'{bad} of 30 queries break (lat > s100) == (rank_lat <= 100)'
    return 'rank_lat, rank_best, rank_c0, best, s<K> (K = 1 .. 1000) and top<j>_s equal a brute-force count in 30 random queries; (lat > s100) == (rank_lat <= 100) in all'


JOB: str = 'TestCard'                                                                   # the cache job the store tests write into (their own variants are dropped after)


class _Src:
    """A place provider that is only its cells, conditions, spec and where its cells live: what the stores read of it."""
    name: str = 'stub'
    unit_kind: str = 'photo'

    def __init__(self, cells: Tuple[str, ...], conditions: Tuple[str, ...]) -> None:
        self.cells: List[str] = list(cells)
        self.conditions: Tuple[str, ...] = conditions
        self.spec: PlacesSpec = PlacesSpec(source='test', samples='', card=CardConfig())

    def slides(self) -> List[str]:
        return list(self.cells)

    def site(self, slide: str) -> Site:
        return Site(Address(None, slide=slide, seg='s', region='r', photos='p', stage1=ORACLE), 'photos', f'/test/{slide}.mrxs')

    def upstream(self, slide: str) -> Dict[str, str]:
        return {'h_stage1': 'a'}

    def shot(self, place: Place, row: int) -> int:
        return int(place.key[1])


class _Provider:
    """The name, measures and info of a feature provider: what `ScoresStore.write` reads of it."""

    def __init__(self, name: str, measures: Tuple[str, ...]) -> None:
        self.name: str = name
        self.measures: Tuple[str, ...] = measures
        self.info: Dict[str, Any] = {'sims': ['a', 'b'], 'fingerprint': 'f'}


def _bits64(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
    """Random float64 of random bit patterns (subnormals and huge values among them), the non-finite ones made 0.25."""
    a: np.ndarray = rng.integers(0, np.iinfo(np.uint64).max, size=shape, dtype=np.uint64, endpoint=True).view(np.float64)
    return np.where(np.isfinite(a), a, 0.25)


def _table(src: _Src, slide: str, rng: np.random.Generator, n: int) -> LocationTable:
    """`n` places of random bits: a key with a comma and a quote in its slide, a window with a bar, NaN scales."""
    c: int = len(src.conditions)
    items: List[Tuple[Place, np.ndarray, np.ndarray, np.ndarray]] = []
    i: int
    for i in range(n):
        place: Place = Place(('sli,de"x', str(7 + i), '0_0'), slide, float(_bits64(rng, (1,))[0]), float(_bits64(rng, (1,))[0]), f'w|{i // 2}', f'u{i // 2}')
        scales: np.ndarray = _bits64(rng, (c,))
        scales[i % c] = np.nan
        items.append((place, _bits64(rng, (CARD_N_POINTS, 2)), rng.uniform(size=CARD_N_POINTS) > 0.3, scales))
    t: LocationTable = LocationTable(src.conditions)
    t.add_places(slide, items, [src.shot(it[0], r) for r, it in enumerate(items)])
    return t


def _same_floats(a: np.ndarray, b: np.ndarray) -> bool:
    """The same bits, except that a NaN is any NaN."""
    return a.shape == b.shape and bool(np.array_equal(np.isnan(a), np.isnan(b))) \
        and bool(np.array_equal(a[~np.isnan(a)].view(np.uint64), b[~np.isnan(b)].view(np.uint64)))


def _same_table(a: LocationTable, b: LocationTable) -> bool:
    ca: np.ndarray
    pa: np.ndarray
    ga: np.ndarray
    sa: np.ndarray
    cb: np.ndarray
    pb: np.ndarray
    gb: np.ndarray
    sb: np.ndarray
    _, ca, pa, ga, sa = a.arrays()
    _, cb, pb, gb, sb = b.arrays()
    return (a.keys == b.keys and a.shots == b.shots and a.windows == b.windows and a.units == b.units and a.conditions == b.conditions
            and a.place_slide == b.place_slide and np.array_equal(ga, gb) and _same_floats(ca, cb) and _same_floats(pa, pb) and _same_floats(sa, sb))


def t_e_store() -> str:
    src: _Src = _Src(('cardA', 'cardB'), ('scan', 'H'))
    feature: _Provider = _Provider('phase:lp', ('m0', 'm1'))
    rng: np.random.Generator = np.random.default_rng(0)
    p_ids: Dict[str, str] = {c: PlacesStore.vid(src, src.site(c)) for c in src.cells}
    s_ids: Dict[str, str] = {c: ScoresStore.vid(src, src.site(c), feature.name) for c in src.cells}
    made: List[Tuple[str, str]] = []                                                    # (cell, variant) this test wrote, for the cleanup
    try:
        a: LocationTable = _table(src, 'cardA', rng, 5)
        for c in src.cells:                                                              # a leftover of a failed run is not this test's
            for v in (p_ids[c], s_ids[c]):
                PlacesStore.entry(JOB, src.site(c)).drop(v)
        assert PlacesStore.status(JOB, src, 'cardA') == 'miss'
        PlacesStore.write(JOB, src, 'cardA', a, 1.5)
        made.append(('cardA', p_ids['cardA']))
        assert PlacesStore.status(JOB, src, 'cardA') == 'hit'
        back: LocationTable = PlacesStore.load(JOB, src, 'cardA')
        assert _same_table(a, back), 'the places read back are not the places written, bit for bit'
        assert back.content() == a.content() == PlacesStore.content_of(JOB, src, 'cardA')
        # the scores: random bits (subnormals, NaNs of any payload) and the special values, the array's own dtype
        vals: np.ndarray = rng.integers(0, 2 ** 32, size=(5, 2, 2, N_SLOTS), dtype=np.uint32).view(np.float32)
        vals.flat[:8] = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, np.finfo(np.float32).max, np.finfo(np.float32).tiny, 1.0], dtype=np.float32)
        ScoresStore.write(JOB, src, 'cardA', feature, vals, a.content(), 2.5)
        made.append(('cardA', s_ids['cardA']))
        assert ScoresStore.status(JOB, src, 'cardA', feature.name, a.content()) == 'hit'
        got: np.ndarray
        rec: Dict[str, Any]
        got, rec = ScoresStore.load(JOB, src, 'cardA', feature.name, back)
        assert got.dtype == np.float32 and got.shape == vals.shape and bool(np.array_equal(got.view(np.uint32), vals.view(np.uint32))), 'the scores are not bit for bit'
        assert rec['measures'] == ['m0', 'm1'] and rec['info'] == feature.info and rec['seconds'] == 2.5 and rec['name'] == feature.name
        assert 'PhaseFeature' in rec['versions'] and rec['upstream']['places'] == p_ids['cardA'] and rec['upstream']['places_content'] == a.content()
        # a record that is not the one asked for is stale, a record that is not there a miss
        assert ScoresStore.status(JOB, src, 'cardA', feature.name, 'another-digest') == 'stale'
        same_id: _Src = _Src(('cardA', 'cardB'), ('scan', 'raw'))
        assert PlacesStore.vid(same_id, same_id.site('cardA')) == p_ids['cardA'] and PlacesStore.status(JOB, same_id, 'cardA') == 'stale', 'the conditions are in the record'
        # a write that fails leaves nothing
        e: Entry = PlacesStore.entry(JOB, src.site('cardA'))
        try:
            with e.writing('photos-places-raised', {'id': 'x'}) as put:
                put('places', '.csv').write_text('index\n')
                raise RuntimeError('killed')
        except RuntimeError:
            pass
        assert e.status('photos-places-raised', {'id': 'x'})[0] == 'miss' and not [p for p in e.dir.iterdir() if 'raised' in p.name], 'a failed write left files'
        # scores of the wrong number of places
        ScoresStore.write(JOB, src, 'cardA', feature, vals[:-1], a.content(), 0.0)
        assert _raises(lambda: ScoresStore.load(JOB, src, 'cardA', feature.name, back), ValueError), 'scores of 4 places for a cell of 5'
        ScoresStore.write(JOB, src, 'cardA', feature, vals, a.content(), 2.5)
        # a places table whose rows were swapped
        path: Path = e.path('places', p_ids['cardA'], '.csv')
        text: str = path.read_text()
        lines: List[str] = text.splitlines(keepends=True)
        path.write_text(''.join([lines[0], lines[2], lines[1]] + lines[3:]))
        assert _raises(lambda: PlacesStore.load(JOB, src, 'cardA'), ValueError), 'two places swapped'
        path.write_text(text)
        assert _same_table(a, PlacesStore.load(JOB, src, 'cardA'))
        # a cell of no place: the three tables hold their header only, read back as 0 places
        PlacesStore.write(JOB, src, 'cardB', _table(src, 'cardB', rng, 0), 0.0)
        made.append(('cardB', p_ids['cardB']))
        empty: LocationTable = PlacesStore.load(JOB, src, 'cardB')
        assert empty.n_places == 0 and empty.content() == _table(src, 'cardB', rng, 0).content()
        # gather: two cells, one with places and scores; the other first with nothing, then with no place
        entry_b: Entry = PlacesStore.entry(JOB, src.site('cardB'))
        entry_b.drop(p_ids['cardB'])
        run: CardRun = replace(CARD_RUNS['realphoto'], features=('phase:lp',))
        g: Gathered = gather(run, src, JOB)
        assert g.missing[PLACES_KEY] == ['cardB'] and len(g.features) == 1 and not g.features[0].complete, 'a cell without places: the feature is not complete'
        g = gather(replace(run, slides=(0,)), src, JOB)
        f: FeatureTable = g.features[0]
        assert g.cells == ['cardA'] and g.n_cells == 2 and f.complete and f.slides == ['cardA'] and f.keys.shape == (5, 3), 'the one cell asked for is complete'
        assert bool(np.array_equal(f.values.view(np.uint32), vals.view(np.uint32))) and f.measures == ['m0', 'm1'] and f.sources == ['scan', 'H']
        assert f.info['seconds'] == 2.5 and g.table.n_places == 5 and g.places == {'cardA': p_ids['cardA']}
        PlacesStore.write(JOB, src, 'cardB', _table(src, 'cardB', rng, 0), 0.0)
        g = gather(run, src, JOB)
        assert g.features[0].complete and g.table.n_places == 5 and not g.missing[feature.name], 'a cell of no place needs no scores'
        size: int = os.path.getsize(e.path('scores', s_ids['cardA'], '.npy'))
    finally:
        c: str
        v: str
        for c, v in made:
            PlacesStore.entry(JOB, src.site(c)).drop(v)
        PlacesStore.entry(JOB, src.site('cardB')).drop(p_ids['cardB'])
        PlacesStore.entry(JOB, src.site('cardA')).drop('photos-places-raised')
    return (f'places and scores of two cells written and read back bit for bit (strings with a comma, a quote and a bar; subnormals, NaNs and infinities); stale, miss, '
            f'a failed write, swapped rows, a wrong number of rows and a cell of no place are what they should be; gather: complete only where every cell asked for has it '
            f'(a scores file of {size} bytes for 5 places, 2 conditions, 2 measures)')


def t_i_ids() -> str:
    assert parts_of(CardConfig()) == [] and parts_of(DenseConfig()) == [] and parts_of(RealPhotoConfig()) == [], 'a default config has no part'
    card: Dict[str, Any] = dict(radii=(16, 32), dirs=4, near=1, rows=2, cols=1, full=100, pos=0.4, ranks=(1, 10), top=2, nref=1000, scales=(1.05,), turns=(2,), blank_sd=2.0)
    dense: Dict[str, Any] = dict(side=32, windows=6, min=2, pair=(0.0, 160.0), apart=512.0, sims=('bench',), conclusion=('ood-soft',), grid_base='bench',
                                 probe_config='x', keep=('scan',))
    photos: Dict[str, Any] = dict(stage1='x', stage2='y', dataset='d', same_px=1.0, min_ncc=0.5, raw_max_deg=1.0, box_margin=1, hest_seg='h')
    base_real: PlacesSpec = PlacesSpec(source='realphoto', samples='s', card=CardConfig(), photos=RealPhotoConfig())
    base_dense: PlacesSpec = PlacesSpec(source='dense', samples='', card=CardConfig(), dense=DenseConfig())
    assert base_real.identity_id() != base_dense.identity_id()
    n: int = 0
    name: str
    value: Any
    for name, value in card.items():
        for base in (base_real, base_dense):
            assert replace(base, card=replace(base.card, **{name: value})).identity_id() != base.identity_id(), f'CardConfig.{name} does not move the id'
            n += 1
    for name, value in dense.items():
        assert replace(base_dense, dense=replace(base_dense.dense, **{name: value})).identity_id() != base_dense.identity_id(), f'DenseConfig.{name} does not move the id'
        n += 1
    for name, value in photos.items():
        assert replace(base_real, photos=replace(base_real.photos, **{name: value})).identity_id() != base_real.identity_id(), f'RealPhotoConfig.{name} does not move the id'
        n += 1
    for name, value in (('source', 'other'), ('samples', 't')):
        assert replace(base_real, **{name: value}).identity_id() != base_real.identity_id(), f'PlacesSpec.{name} does not move the id'
        n += 1
    for name, value in dict(q=64, boot=10, card_reference=Path('/x')).items():
        for base in (base_real, base_dense):
            assert replace(base, card=replace(base.card, **{name: value})).identity_id() == base.identity_id(), f'CardConfig.{name} moves the id'
    for name, value in dict(job='J', checklists='/c', samples=Path('/s'), mask_job='M').items():
        assert replace(base_real, photos=replace(base_real.photos, **{name: value})).identity_id() == base_real.identity_id(), f'RealPhotoConfig.{name} moves the id'
    score: ScoreSpec = ScoreSpec(feature='phase:lp', content='c', places='p', conditions=('scan', 'H'))
    for name, value in dict(feature='phase:pc', content='d', places='q', conditions=('scan',)).items():
        assert replace(score, **{name: value}).identity_id() != score.identity_id(), f'ScoreSpec.{name} does not move the id'
        n += 1
    assert 'CardConfig' in record(base_real, also=(PlacesStore,))['versions'] and record(base_real, also=(PlacesStore,))['versions']['PlacesStore'] == 1
    assert feature_tag('coae:large-mix-vref-uni2-nce@e5:head') == 'coae.large-mix-vref-uni2-nce.e5.head' and feature_tag('fm:gigapath-cls') == 'fm.gigapath-cls'
    return f'a default config has no part; each of {n} identity fields moves the id; q, boot, card_reference and the real-photo job, checklists, samples, mask_job do not; the versions are in the record'


def t_f_card_parts() -> str:
    n_slots: int = CARD_N_POINTS + len(CARD_STATS)
    x: np.ndarray = np.full((3, 2, 1, n_slots), np.nan, dtype=np.float64)
    x[..., CARD_SLOT['mu']] = 0.2
    x[..., CARD_SLOT['sd']] = 0.1
    x[..., CARD_SLOT['lat']] = 0.5
    x[..., CARD_SLOT['best']] = 0.6
    x[..., CARD_SLOT['weight']] = 1.0
    x[..., CARD_SLOT['n_far']] = 1000.0
    k: int
    for k in CARD_RANKS:
        x[..., CARD_SLOT[f's{k}']] = 0.2 + 0.1 * (1 + np.log10(1000.0 / k))
    x[..., 0] = 0.4
    x[..., 1:9] = 0.3                                                                       # the 16 px ring
    x[1, :, :, CARD_SLOT['sd']] = 0.0                                                       # a place whose gallery has no spread
    q: Dict[str, np.ndarray] = card_parts(x)
    assert abs(q['z_lat'][0, 0, 0] - 3.0) < 1e-12 and abs(q['z_c0'][0, 0, 0] - 2.0) < 1e-12 and abs(q['z_best'][0, 0, 0] - 4.0) < 1e-12
    assert abs(q['z_r16'][0, 0, 0] - 1.0) < 1e-12, 'a ring is the mean of its directions'
    t: float = (x[0, 0, 0, CARD_SLOT['s100']] - 0.2) / 0.1
    assert abs(q['t100'][0, 0, 0] - t) < 1e-12 and abs(q['t'][0, 0, 0] - t) < 1e-12
    assert abs(q['e_lat'][0, 0, 0] - (3.0 - t)) < 1e-12 and abs(q['e_c0'][0, 0, 0] - (2.0 - t)) < 1e-12
    assert abs(q['spread'][0, 0, 0] - 8.0) < 1e-12 and abs(q['consumed'][0, 0, 0] - 0.625) < 1e-12
    assert np.isnan(q['z_lat'][1]).all() and np.isnan(q['spread'][1]).all(), 'sd = 0: NaN, not a number from a division by zero'
    unit: np.ndarray = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
    b1: Boot = Boot(unit, 50)
    b2: Boot = Boot(unit, 50)
    assert len(b1.idx) == 50 and all(np.array_equal(p, r) for p, r in zip(b1.idx, b2.idx)), 'seed 0: the same resamples twice'
    assert all(set(unit[ix]).issubset({'a', 'b', 'c'}) for ix in b1.idx)
    lo, hi = b1.interval(np.arange(6, dtype=np.float64), lambda v: float(v.mean()))
    assert lo <= hi and 0.0 <= lo and hi <= 5.0
    return 'z, t, e, spread, consumed of known numbers; sd 0 gives NaN; Boot (seed 0) draws the same units twice and gives an ordered interval'


def t_f2_boot_order() -> str:
    unit: np.ndarray = np.array(['b', 'a', 'c', 'a', 'c', 'c', 'd', 'b'])
    val: np.ndarray = np.arange(8, dtype=np.float64) ** 2
    perm: np.ndarray = np.random.default_rng(1).permutation(8)
    lo1, hi1 = Boot(unit, 200).interval(val, lambda v: float(v.mean()))
    lo2, hi2 = Boot(unit[perm], 200).interval(val[perm], lambda v: float(v.mean()))
    assert (lo1, hi1) == (lo2, hi2), ('the interval depends on the storage order', (lo1, hi1), (lo2, hi2))
    return 'Boot gives the same interval for the same places in a shuffled order'


def t_g_registry() -> str:
    table: Dict[str, Any] = {}

    @register(table, 'a')
    class A:
        pass

    assert table['a'] is A
    try:
        register(table, 'a')(int)
    except ValueError as exc:
        assert "'a'" in str(exc)
    else:
        raise AssertionError('a key twice is not an error')
    try:
        build_feature('nope:x', torch.device('cpu'))
    except ValueError as exc:
        assert "'nope:x'" in str(exc) and 'fm' in str(exc), exc
    else:
        raise AssertionError('an unknown feature prefix is not an error')
    assert _raises(lambda: feature_identity('nope:x'), ValueError), 'feature_identity of an unknown prefix'
    return ('a key is registered once; twice is a ValueError; build_feature of an unknown prefix is a ValueError that names the prefixes there are; '
            'feature_identity of one is a ValueError')


_TESTS = [t for n, t in sorted(globals().items()) if n.startswith('t_')]


def main() -> int:
    fn: Callable[[], str]
    for fn in _TESTS:
        check(fn.__name__[4:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
