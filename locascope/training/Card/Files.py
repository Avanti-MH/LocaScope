"""The card's persistence: where a cell's places and scores live in the cache, what makes them the ones asked for, and the one reader / writer.

A CELL is one 'slide' of a place provider: a real-photo slide, or a dense (slide, rung). Each cell has, in the `stage2` entry at its address
(`Site.address`: the cell's own address in the cache tree, then `stage1=oracle`: the card measures with the level given), ONE variant of places and one
variant of scores a feature, all written through the shared stage-table API of `cli/bench/BenchCommon.py` (`Tables`, `read_rows`, `read_array`, `status`):

  <part>-places-<PlacesSpec id>           tables  places  (a row a place: key, window, unit, centre; `index` = the shot's number, `Provider.shot`)
                                                  slots   (a row a (place, slot): the place's own candidates' centres and whether each was read)
                                                  scales  (a row a (place, condition): the magnification of the condition's tile, NaN where none)
  <part>-<feature tag>-<ScoreSpec id>     array   scores  `.npy` float32 [place, condition, measure, slot], the slots being those of `Schedule`
                                                  (the places' own candidates' scores, then `CARD_STATS`); the rows are the places' rows of the cell's
                                                  places variant, in that order

`part` is `photos` (real photos) or `ds<rung>` (dense). A float is written as the shortest text that reads back as the same float64 (a score is first
made a float32, the value the array holds), a table is read without pandas (`float()` rounds correctly); what is read is what was written, bit for bit.
A cell is done when its variants' records are there and are the ones asked for (`status`): a feature is complete when every requested cell has it.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from locascope.cli.bench.BenchCommon import Tables, read_array, read_rows, status
from locascope.core.cache.Cache import Entry, check_source, source_key
from locascope.core.config.ConfigIdentity import IdentifiedConfig, digest, record
from locascope.core.slides.SlideReader import SlideReader
from locascope.training.Card.CardConfig import CardConfig, CardRun, DenseConfig, RealPhotoConfig
from locascope.training.Card.Contract import FeatureProvider, LocationProvider, Place, Site
from locascope.training.Card.Features import expand_features, feature_identity
from locascope.training.Card.Schedule import CARD_N_POINTS, CARD_STATS

PLACE_ROLES: Tuple[str, ...] = ('places', 'slots', 'scales')        # the tables of a places variant
SCORE_ARRAYS: Tuple[str, ...] = ('scores',)                         # the array role of a scores variant
PLACES_KEY: str = '<places>'                                        # the key `Gathered.missing` lists the cells without places under
N_SLOTS: int = CARD_N_POINTS + len(CARD_STATS)                      # the slots of a value row: 81


def f64(v: Any) -> float:
    """A float64 as a built-in float: `csv` writes its `repr`, which reads back as the same float64."""
    return float(v)


@dataclass(frozen=True)
class PlacesSpec(IdentifiedConfig):
    """What a place set is: the source, the card's numbers, the source's own settings and (real photos) the sample list's content. Its id names the
    places' variants. What is not here -- the workers, the device, the output, the slides asked for, the features -- does not change a place."""
    BASELINE: ClassVar[Dict[str, Any]] = {'card': 'CardConfig', 'dense': None, 'photos': None}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ()

    source: str                                                     # the key of the place provider ('realphoto' | 'dense')
    samples: str                                                    # real photos: the sample list's `file_fingerprint`; dense: ''
    card: CardConfig = field(default_factory=CardConfig)
    dense: Optional[DenseConfig] = None
    photos: Optional[RealPhotoConfig] = None


@dataclass(frozen=True)
class ScoreSpec(IdentifiedConfig):
    """What a feature's scores of a cell are: the feature (its full spec), what it depends on that the spec does not say (`FeatureIdentity.content`:
    an encoder's config id, a checkpoint's file fingerprint), the places it scored and the conditions. Its id names the scores' variant."""
    BASELINE: ClassVar[Dict[str, Any]] = {}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ()

    feature: str
    content: str
    places: str                                                     # the places' `PlacesSpec` id
    conditions: Tuple[str, ...]


def feature_tag(feature: str) -> str:
    """The feature spec as one cache name: every character a cache name does not hold becomes '.' (`fm:gigapath-cls` -> `fm.gigapath-cls`). Readable only: the id
    carries the identity."""
    return re.sub(r'[^A-Za-z0-9._,-]', '.', feature)


class LocationTable:
    """The places of one or more cells: for every place its key, centre, own candidates' points [n_slots, 2] and which of them were read, its window
    and unit, the magnification of each condition's tile [C] (NaN where the place has none) and its shot number. `place_slide` is the cell of each
    place; `conditions` the columns."""

    def __init__(self, conditions: Sequence[str], n_slots: int = CARD_N_POINTS) -> None:
        self.conditions: List[str] = list(conditions)
        self.n_slots: int = n_slots
        self.slides: List[str] = []
        self.place_slide: List[str] = []
        self.shots: List[int] = []
        self.keys: List[Tuple[str, ...]] = []
        self.centres: List[Tuple[float, float]] = []
        self.points: List[np.ndarray] = []
        self.got: List[np.ndarray] = []
        self.windows: List[str] = []
        self.units: List[str] = []
        self.scales: List[np.ndarray] = []

    @property
    def n_places(self) -> int:
        return len(self.keys)

    def add_places(self, slide: str, items: List[Tuple[Place, np.ndarray, np.ndarray, np.ndarray]], shots: List[int]) -> None:
        """A cell's places (kept ones): (place, its candidates' centres [n_slots, 2], which were read [n_slots], its conditions' scales [C]) and their shots."""
        place: Place
        pts: np.ndarray
        got: np.ndarray
        sc: np.ndarray
        for (place, pts, got, sc), shot in zip(items, shots):
            self.place_slide.append(slide)
            self.shots.append(shot)
            self.keys.append(place.key)
            self.centres.append((place.cy, place.cx))
            self.points.append(pts)
            self.got.append(got)
            self.windows.append(place.window)
            self.units.append(place.unit)
            self.scales.append(sc)
        self.slides.append(slide)

    def extend(self, other: 'LocationTable') -> None:
        """The places of `other` (another cell's) after these."""
        if other.conditions != self.conditions or other.n_slots != self.n_slots:
            raise ValueError(f'places of the conditions {other.conditions} ({other.n_slots} slots) cannot join those of {self.conditions} ({self.n_slots})')
        self.slides += other.slides
        self.place_slide += other.place_slide
        self.shots += other.shots
        self.keys += other.keys
        self.centres += other.centres
        self.points += other.points
        self.got += other.got
        self.windows += other.windows
        self.units += other.units
        self.scales += other.scales

    def check(self, slide: str, places: List[Place]) -> Dict[Tuple[str, ...], int]:
        """The slide's places of the table (key -> row) against the ones just made: a place of the table must be there, at the same centre."""
        saved: Dict[Tuple[str, ...], int] = {k: i for i, (k, s) in enumerate(zip(self.keys, self.place_slide)) if s == slide}
        now: Dict[Tuple[str, ...], Place] = {p.key: p for p in places}
        k: Tuple[str, ...]
        i: int
        for k, i in saved.items():
            p: Optional[Place] = now.get(k)
            if p is None or not np.allclose(self.centres[i], (p.cy, p.cx)):
                raise RuntimeError(f'{slide} place {k}: not the place the cache holds')
        return saved

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """`(keys str [P, 3], centres f64 [P, 2], points f64 [P, n_slots, 2], got bool [P, n_slots], scales f64 [P, C])`, the places as arrays."""
        return (np.array(self.keys, dtype=str).reshape(-1, 3), np.array(self.centres, dtype=np.float64).reshape(-1, 2),
                np.array(self.points, dtype=np.float64).reshape(-1, self.n_slots, 2), np.array(self.got, dtype=bool).reshape(-1, self.n_slots),
                np.array(self.scales, dtype=np.float64).reshape(-1, len(self.conditions)))

    def content(self) -> str:
        """The places' digest (keys, centres, points, which were read, scales; a NaN is the one NaN): what a scores variant records of the places it scored."""
        keys: np.ndarray
        centres: np.ndarray
        points: np.ndarray
        got: np.ndarray
        scales: np.ndarray
        keys, centres, points, got, scales = self.arrays()
        return digest(keys, centres, points, got, np.where(np.isnan(scales), np.nan, scales))


class FeatureTable:
    """One feature's scores over the cells that hold them: `values` [place, condition, measure, slot] float32 (NaN where a slot was not read), the places'
    `keys` [place, 3], `slides` the cells. `complete`: every requested cell has them (set by `gather`). `info`: the provider's own (a CoAE run: what it was
    trained on, the checkpoint), the seconds spent (the cells' sum) and when it was written."""

    def __init__(self, name: str, measures: Sequence[str], sources: Sequence[str]) -> None:
        self.name: str = name
        self.measures: List[str] = list(measures)
        self.sources: List[str] = list(sources)
        self.keys: np.ndarray = np.empty((0, 3), dtype=str)
        self.slides: List[str] = []
        self.values: np.ndarray = np.empty((0, len(sources), len(measures), 0), dtype=np.float32)
        self.complete: bool = False
        self.info: Dict[str, Any] = {}

    def extend(self, slide: str, keys: List[Tuple[str, ...]], values: np.ndarray) -> None:
        """Add a cell's places: `values` [places, condition, measure, slot]."""
        self.keys = np.concatenate([self.keys, np.array(keys, dtype=str).reshape(-1, 3)])
        self.values = values.astype(np.float32) if not self.slides else np.concatenate([self.values, values.astype(np.float32)])   # the first cell fixes the slots a place holds
        self.slides.append(slide)


def stamp() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


class PlacesStore:
    """A cell's places: the `places` variant of its `stage2` entry (the three tables of `PLACE_ROLES`). `VERSION`: the layout of the tables and the
    code that reads the slide, moved by a change made to be compared (not by a fix or a refactor)."""
    VERSION: ClassVar[int] = 1

    @staticmethod
    def entry(job: str, site: Site) -> Entry:
        return site.address.on(job).entry('stage2')

    @staticmethod
    def vid(src: LocationProvider, site: Site) -> str:
        return f'{site.part}-places-{src.spec.identity_id()}'

    @staticmethod
    def want(src: LocationProvider, slide: str) -> Dict[str, Any]:
        """The record the cell's places must carry to be the ones asked for."""
        rec: Dict[str, Any] = record(src.spec, also=(PlacesStore, SlideReader), **src.upstream(slide))
        rec['conditions'] = list(src.conditions)
        return rec

    @staticmethod
    def status(job: str, src: LocationProvider, slide: str) -> str:
        """`'hit'`, `'miss'` or `'stale'`."""
        site: Site = src.site(slide)
        return status(PlacesStore.entry(job, site), PlacesStore.vid(src, site), PlacesStore.want(src, slide), PLACE_ROLES)

    @staticmethod
    def content_of(job: str, src: LocationProvider, slide: str) -> str:
        """The places digest the cell's places variant recorded."""
        site: Site = src.site(slide)
        stored: Optional[Dict[str, Any]] = PlacesStore.entry(job, site).stored(PlacesStore.vid(src, site))
        if stored is None:
            raise RuntimeError(f'{slide}: no places variant to read the digest of')
        return str(stored['content'])

    @staticmethod
    def write(job: str, src: LocationProvider, slide: str, table: LocationTable, seconds: float) -> None:
        """The cell's places, the variant whole (its record last)."""
        site: Site = src.site(slide)
        e: Entry = PlacesStore.entry(job, site)
        vid: str = PlacesStore.vid(src, site)
        rec: Dict[str, Any] = {**PlacesStore.want(src, slide), 'source': source_key(site.path), 'content': table.content(), 'n_places': table.n_places,
                               'n_slots': table.n_slots, 'seconds': seconds, 'written': stamp()}
        t: Tables = Tables(e, vid, rec, PLACE_ROLES)
        p: int
        for p in range(table.n_places):
            i: int = table.shots[p]
            k0: str
            k1: str
            k2: str
            k0, k1, k2 = table.keys[p]
            t.add('places', i, [dict(place=p, slide=k0, group=k1, tag=k2, window=table.windows[p], unit=table.units[p],
                                     cy=f64(table.centres[p][0]), cx=f64(table.centres[p][1]))])
            t.add('slots', i, [dict(place=p, slot=s, cy=f64(table.points[p][s, 0]), cx=f64(table.points[p][s, 1]), got=int(bool(table.got[p][s])))
                               for s in range(table.n_slots)])
            t.add('scales', i, [dict(place=p, condition=c, scale=f64(table.scales[p][j])) for j, c in enumerate(table.conditions)])
        t.write()

    @staticmethod
    def load(job: str, src: LocationProvider, slide: str) -> LocationTable:
        """The cell's places (a hit; anything else is an error). The tables must be in the order they were written in, whole: a reordered or dropped row is
        a ValueError, nothing is renumbered."""
        site: Site = src.site(slide)
        e: Entry = PlacesStore.entry(job, site)
        vid: str = PlacesStore.vid(src, site)
        if PlacesStore.status(job, src, slide) != 'hit':
            raise RuntimeError(f'{slide}: no places in {e.dir} for {vid}')
        stored: Dict[str, Any] = e.stored(vid) or {}
        check_source(stored, site.path, e.record_path(vid))
        n_slots: int = int(stored['n_slots'])
        conditions: List[str] = list(stored['conditions'])
        pl: List[Dict[str, str]] = read_rows(e.path('places', vid, '.csv'))
        sl: List[Dict[str, str]] = read_rows(e.path('slots', vid, '.csv'))
        sc: List[Dict[str, str]] = read_rows(e.path('scales', vid, '.csv'))
        n: int = len(pl)
        if [int(r['place']) for r in pl] != list(range(n)):
            raise ValueError(f'{e.path("places", vid, ".csv")}: rows reordered or dropped')
        if [(int(r['place']), int(r['slot'])) for r in sl] != [(p, s) for p in range(n) for s in range(n_slots)]:
            raise ValueError(f'{e.path("slots", vid, ".csv")}: rows reordered or dropped')
        if [(int(r['place']), r['condition']) for r in sc] != [(p, c) for p in range(n) for c in conditions]:
            raise ValueError(f'{e.path("scales", vid, ".csv")}: rows reordered or dropped')
        t: LocationTable = LocationTable(conditions, n_slots)
        t.slides = [slide]
        t.place_slide = [slide] * n
        t.shots = [int(r['index']) for r in pl]
        t.keys = [(r['slide'], r['group'], r['tag']) for r in pl]
        t.centres = [(float(r['cy']), float(r['cx'])) for r in pl]
        t.points = list(np.array([[float(r['cy']), float(r['cx'])] for r in sl], dtype=np.float64).reshape(n, n_slots, 2))
        t.got = list(np.array([int(r['got']) != 0 for r in sl], dtype=bool).reshape(n, n_slots))
        t.scales = list(np.array([float(r['scale']) for r in sc], dtype=np.float64).reshape(n, len(conditions)))
        t.windows = [r['window'] for r in pl]
        t.units = [r['unit'] for r in pl]
        if t.content() != stored['content']:
            raise ValueError(f'{e.record_path(vid)}: the tables read back are not the places the record has the digest of')
        return t


class ScoresStore:
    """A feature's scores in a cell: the `scores` array variant of its `stage2` entry (`SCORE_ARRAYS`), one variant a feature, written next to the cell's
    places and only after them. `VERSION`: as `PlacesStore`'s."""
    VERSION: ClassVar[int] = 1

    @staticmethod
    def spec(src: LocationProvider, feature: str) -> ScoreSpec:
        return ScoreSpec(feature=feature, content=feature_identity(feature).content, places=src.spec.identity_id(), conditions=tuple(src.conditions))

    @staticmethod
    def vid(src: LocationProvider, site: Site, feature: str) -> str:
        return f'{site.part}-{feature_tag(feature)}-{ScoresStore.spec(src, feature).identity_id()}'

    @staticmethod
    def want(src: LocationProvider, site: Site, feature: str, places_content: str) -> Dict[str, Any]:
        """The record the cell's scores of `feature` must carry: the places they were made on (their variant and digest) and the feature's own versions."""
        rec: Dict[str, Any] = record(ScoresStore.spec(src, feature), also=(ScoresStore,), places=PlacesStore.vid(src, site), places_content=places_content)
        rec['versions'] = dict(sorted({**rec['versions'], **feature_identity(feature).versions}.items()))
        rec['conditions'] = list(src.conditions)
        return rec

    @staticmethod
    def status(job: str, src: LocationProvider, slide: str, feature: str, places_content: str) -> str:
        """`'hit'`, `'miss'` or `'stale'` of the cell's scores of `feature`, made on places of digest `places_content`."""
        site: Site = src.site(slide)
        return status(PlacesStore.entry(job, site), ScoresStore.vid(src, site, feature), ScoresStore.want(src, site, feature, places_content), (), SCORE_ARRAYS)

    @staticmethod
    def write(job: str, src: LocationProvider, slide: str, provider: FeatureProvider, values: np.ndarray, places_content: str, seconds: float) -> None:
        """The cell's scores of `provider`: `values` [place, condition, measure, slot] as float32, the variant whole (its record last)."""
        site: Site = src.site(slide)
        e: Entry = PlacesStore.entry(job, site)
        vid: str = ScoresStore.vid(src, site, provider.name)
        rec: Dict[str, Any] = {**ScoresStore.want(src, site, provider.name, places_content), 'name': provider.name, 'measures': list(provider.measures),
                               'info': dict(provider.info), 'seconds': seconds, 'written': stamp(), 'source': source_key(site.path)}
        t: Tables = Tables(e, vid, rec, (), SCORE_ARRAYS)
        t.set_array('scores', values.astype(np.float32))
        t.write()

    @staticmethod
    def load(job: str, src: LocationProvider, slide: str, feature: str, table: LocationTable) -> Tuple[np.ndarray, Dict[str, Any]]:
        """`(values float32 [place, condition, measure, slot], the variant's record)` of the cell's scores (a hit; anything else is an error), the rows
        those of `table` (the cell's places)."""
        site: Site = src.site(slide)
        e: Entry = PlacesStore.entry(job, site)
        vid: str = ScoresStore.vid(src, site, feature)
        stored: Dict[str, Any] = e.stored(vid) or {}
        check_source(stored, site.path, e.record_path(vid))
        values: np.ndarray = read_array(e.path('scores', vid, '.npy'))
        shape: Tuple[int, ...] = (table.n_places, len(table.conditions), len(stored['measures']), N_SLOTS)
        if values.dtype != np.float32 or values.shape != shape:
            raise ValueError(f'{e.path("scores", vid, ".npy")}: {values.dtype} {values.shape}, the cell\'s places want float32 {shape}')
        return values, stored


@dataclass
class Gathered:
    """What `gather` read: the requested cells and their places, every feature asked for as far as the cache has it, and what is missing.
    `places`: cell -> its places variant; `missing`: feature (or `PLACES_KEY`) -> the requested cells it is missing in."""
    job: str
    cells: List[str]
    n_cells: int
    places: Dict[str, str]
    table: LocationTable
    features: List[FeatureTable]
    missing: Dict[str, List[str]] = field(default_factory=dict)


def gather(run: CardRun, src: LocationProvider, job: str) -> Gathered:
    """The places and the features of `run` in the cache of `job`, for the cells `run.slides` asks for (None: every cell). A feature is `complete` when
    it is a hit in every requested cell that has a place and every requested cell has its places; one that is not is still returned (what it has)."""
    every: List[str] = list(src.slides())
    asked: List[int] = list(range(len(every))) if run.slides is None else sorted(run.slides)
    cells: List[str] = [every[i] for i in asked]
    table: LocationTable = LocationTable(src.conditions)
    loaded: Dict[str, LocationTable] = {}
    places: Dict[str, str] = {}
    missing: Dict[str, List[str]] = {PLACES_KEY: []}
    cell: str
    for cell in cells:
        if PlacesStore.status(job, src, cell) != 'hit':
            missing[PLACES_KEY].append(cell)
            continue
        t: LocationTable = PlacesStore.load(job, src, cell)
        loaded[cell] = t
        places[cell] = PlacesStore.vid(src, src.site(cell))
        table.extend(t)
    features: List[FeatureTable] = []
    name: str
    for name in expand_features(run.features):
        ft: Optional[FeatureTable] = None
        seconds: float = 0.0
        written: str = ''
        lost: List[str] = []
        for cell, t in loaded.items():
            if t.n_places == 0:
                continue
            if ScoresStore.status(job, src, cell, name, PlacesStore.content_of(job, src, cell)) != 'hit':
                lost.append(cell)
                continue
            values: np.ndarray
            rec: Dict[str, Any]
            values, rec = ScoresStore.load(job, src, cell, name, t)
            if ft is None:
                ft = FeatureTable(name, rec['measures'], src.conditions)
                ft.info = dict(rec['info'])
            elif ft.measures != list(rec['measures']):
                raise ValueError(f'{name}: the measures of {cell} are {rec["measures"]}, those of the cells before {ft.measures}')
            ft.extend(cell, t.keys, values)
            seconds += float(rec['seconds'])
            written = max(written, str(rec['written']))
        missing[name] = lost
        if ft is None:
            continue
        ft.info['seconds'] = seconds
        ft.info['written'] = written
        ft.complete = not lost and not missing[PLACES_KEY]
        features.append(ft)
    return Gathered(job, cells, len(every), places, table, features, missing)
