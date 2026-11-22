"""One card run: read the tiles of every place once, feed every feature asked for. Slide by slide the places and their galleries are made once,
every feature scores every condition of every place (`card_group`), and after each slide the cell's places and each feature's scores are written to the cache
(`Files`; a crashed run carries on at the cell it was in; a cell done before is made again only for what the cache lacks, and must give the same places)."""
from __future__ import annotations

import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from locascope.paths import job_name
from locascope.training.Card.CardConfig import CardRun
from locascope.training.Card.Contract import STRIDE, TILE, FeatureProvider, Gallery, LocationProvider, Place
from locascope.training.Card.FeatureCoae import COAE_GROUPS
from locascope.training.Card.Features import build_feature, expand_features
from locascope.training.Card.Files import LocationTable, PlacesStore, ScoresStore
from locascope.training.Card.Read import grey_np
from locascope.training.Card.Registry import SOURCES
from locascope.training.Card.Schedule import CARD_N_NEAR, CARD_N_POINTS, CARD_NB0, CARD_NEAR, CardPlace, CardSchedule

CardLaid = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]     # a place's candidates: centres [50, 2], read [50], tiles [50, 256, 256, 3], grey sd of the 25 lattice tiles


def card_lay_out(src: LocationProvider, sched: CardSchedule, slide: str, g: Gallery, place: Place) -> Optional[CardLaid]:
    """A place's own candidates read: their centres, which were read, the tiles (a zero tile where not read) and the grey sd of the lattice tiles.
    A lattice tile (slots CARD_NB0 on) that does not read or is blank (grey sd < `CardConfig.blank_sd`), and a ring tile that does not read, is not
    read. A place whose own tile (slot 0) or nearest lattice tile (slot `lat_slot`) is not read is left out (None)."""
    pts: np.ndarray = sched.points(place, g)
    tiles: np.ndarray = np.zeros((CARD_N_POINTS, TILE, TILE, 3), dtype=np.uint8)
    got: np.ndarray = np.zeros(CARD_N_POINTS, dtype=bool)
    sd: np.ndarray = np.full(CARD_N_NEAR, np.nan)
    i: int
    for i in range(CARD_N_POINTS):
        t: Optional[np.ndarray] = src.read(slide, float(pts[i, 0]), float(pts[i, 1]))
        if t is None:
            continue
        if i >= CARD_NB0:
            sd[i - CARD_NB0] = float(grey_np(t).std())
            if sd[i - CARD_NB0] < sched.cfg.blank_sd:
                continue
        tiles[i] = t
        got[i] = True
    if not (got[0] and got[sched.lat_slot]):
        return None
    return pts, got, tiles, sd


def card_place(src: LocationProvider, g: Gallery, place: Place, laid: CardLaid, e0: int, device: torch.device,
               shared: Tuple[torch.Tensor, torch.Tensor]) -> CardPlace:
    """The place as the scoring loop needs it: its conditions' query tiles (`queries`), the gallery tiles outside its neighbourhood (the 5 x 5
    lattice tiles round the nearest position are among its own candidates), and its constants on the device."""
    pts: np.ndarray
    got: np.ndarray
    sd: np.ndarray
    pts, got, _, sd = laid
    ny: float
    nx: float
    ny, nx = g.nearest(place.cy, place.cx)
    near: np.ndarray = (np.abs(g.centres[:, 0] - ny) <= CARD_NEAR * STRIDE + 0.5) & (np.abs(g.centres[:, 1] - nx) <= CARD_NEAR * STRIDE + 0.5)
    dy: np.ndarray = pts[CARD_NB0:, 0] - place.cy
    dx: np.ndarray = pts[CARD_NB0:, 1] - place.cx
    return CardPlace(place, pts, got, e0, src.queries(place), torch.as_tensor(np.nonzero(~near)[0], dtype=torch.int64, device=device),
                     torch.as_tensor(got, device=device), dy, dx, torch.as_tensor(dy, device=device), torch.as_tensor(dx, device=device),
                     torch.as_tensor(np.where(np.isnan(sd), 0.0, sd), device=device), shared[0], shared[1])


def card_group(src: LocationProvider, sched: CardSchedule, slide: str, g: Gallery, ps: List[Place], need: List[FeatureProvider],
               spent: Dict[str, float], device: torch.device) -> Tuple[List[CardPlace], Dict[str, np.ndarray]]:
    """The places of one gallery: their own candidates read, ONE candidate array (the gallery's tiles, then every place's 50), every provider asked for
    scores each chunk of `CardConfig.q` // 4 (place, condition) queries at their four turns (the same chunk object for every provider: the providers
    share what they compute of it), and each query is reduced to its slots. Returns the places kept (one whose own tile or nearest lattice tile does
    not read is left out, and said) and, a provider, its values [kept, condition, measure, slot] (NaN where the place has no such condition)."""
    shared: Tuple[torch.Tensor, torch.Tensor] = (torch.as_tensor(g.centres, device=device), torch.as_tensor(g.gsd, device=device))
    kept: List[CardPlace] = []
    extras: List[np.ndarray] = []
    p: Place
    for p in ps:
        laid: Optional[CardLaid] = card_lay_out(src, sched, slide, g, p)
        if laid is None:
            print(f'card {p.key}: its own tile or its nearest lattice tile does not read (or is blank), left out', flush=True)
            continue
        kept.append(card_place(src, g, p, laid, len(g.tiles) + CARD_N_POINTS * len(kept), device, shared))
        extras.append(laid[2])
    vals: Dict[str, np.ndarray] = {f.name: np.full((len(kept), len(src.conditions), len(f.measures), sched.n_slots), np.nan, dtype=np.float32) for f in need}
    if not kept:
        return kept, vals
    cand: np.ndarray = np.concatenate([g.tiles] + extras)
    del extras
    entries: List[Tuple[int, int]] = [(i, ci) for i, cp in enumerate(kept) for ci, cond in enumerate(src.conditions) if cond in cp.queries]
    per: int = sched.cfg.q // 4
    c0: int
    for c0 in range(0, len(entries), per):
        part: List[Tuple[int, int]] = entries[c0:c0 + per]
        chunk: np.ndarray = np.stack([np.rot90(kept[i].queries[src.conditions[ci]][0], k) for i, ci in part for k in range(4)])
        f: FeatureProvider
        for f in need:
            t1: float = time.time()
            sc: Dict[str, torch.Tensor] = f.score_many(cand, chunk)
            mi: int
            m: str
            for mi, m in enumerate(f.measures):
                j: int
                i: int
                ci: int
                for j, (i, ci) in enumerate(part):
                    vals[f.name][i, ci, mi] = sched.reduce(sc[m][4 * j:4 * j + 4], g, kept[i], kept[i].queries[src.conditions[ci]][1])
            spent[f.name] += time.time() - t1
    return kept, vals


def card_groups(src: LocationProvider, places: List[Place], saved: Optional[Dict[Tuple[str, ...], int]]) -> Iterator[Tuple[Gallery, List[Place]]]:
    """The places that share a gallery, group by group (the source holds one gallery at a time: a group is yielded when the next place has another
    one). `saved`: the places of a slide the location file already holds; a place not in it was left out the first time and is skipped."""
    cur: Optional[Gallery] = None
    batch: List[Place] = []
    p: Place
    for p in places:
        if saved is not None and p.key not in saved:
            continue
        g: Gallery = src.gallery(p)
        if cur is not None and g is not cur:
            yield cur, batch
            batch = []
        cur = g
        batch.append(p)
    if cur is not None:
        yield cur, batch


def card_run(run: CardRun, device: torch.device) -> Dict[str, float]:
    """Measure the features of `run.features` over the places of the run's source: slide by slide, the places and their galleries are made once,
    every feature scores every condition of every place (`card_group`), and after each slide the cell's places, then each feature's scores, are written
    to the cache of `run.cache_job` (this job's, when None), each a variant of its own. A cell whose places and a feature's scores are in the cache, and are
    the ones asked for (`status`), is not made again; a crashed run carries on at the cell it was in. The slides before the last one asked for (`--slides`)
    that are not asked for are skipped: their random draws are made, so a cell's places are the same whichever cells are asked for. Returns the seconds
    of each slide."""
    src: LocationProvider = SOURCES[run.source](device, run)
    job: str = run.cache_job or job_name('Card')
    sched: CardSchedule = CardSchedule(run.card)
    providers: List[FeatureProvider] = [build_feature(n, device) for n in expand_features(run.features)]
    spent: Dict[str, float] = {p.name: 0.0 for p in providers}
    scored: float = 0.0                                                   # the seconds of every provider's scoring, the CoAE forwards included
    every: List[str] = list(src.slides())
    asked: List[int] = list(range(len(every))) if run.slides is None else sorted(run.slides)
    bad: List[int] = [i for i in asked if not 0 <= i < len(every)]
    if bad or not asked:
        raise ValueError(f'--slides {list(run.slides or ())}: the source has {len(every)} slides (0 .. {len(every) - 1})')
    seconds: Dict[str, float] = {}
    i: int
    slide: str
    p: FeatureProvider
    for i, slide in enumerate(every[:asked[-1] + 1]):
        if i not in asked:
            src.skip(slide)
            continue
        t0: float = time.time()
        state: str = PlacesStore.status(job, src, slide)
        known: Optional[LocationTable] = PlacesStore.load(job, src, slide) if state == 'hit' else None
        pc: str = PlacesStore.content_of(job, src, slide) if known is not None else ''
        need: List[FeatureProvider] = [p for p in providers if known is None or ScoresStore.status(job, src, slide, p.name, pc) != 'hit']
        if known is not None and (not need or known.n_places == 0):
            src.skip(slide)
            continue
        places: List[Place] = src.places(slide)
        saved: Optional[Dict[Tuple[str, ...], int]] = known.check(slide, places) if known is not None else None
        items: List[Tuple[Place, np.ndarray, np.ndarray, np.ndarray]] = []
        acc: Dict[str, List[np.ndarray]] = {p.name: [] for p in need}
        g: Gallery
        ps: List[Place]
        for g, ps in card_groups(src, places, saved):
            kept: List[CardPlace]
            vals: Dict[str, np.ndarray]
            kept, vals = card_group(src, sched, slide, g, ps, need, spent, device)
            items += [(cp.place, cp.pts, cp.got, np.array([cp.queries[c][1] if c in cp.queries else np.nan for c in src.conditions])) for cp in kept]
            for p in need:
                acc[p.name].append(vals[p.name])
        if known is not None and len(items) != known.n_places:
            raise RuntimeError(f'{slide}: {len(items)} places made, the cache holds {known.n_places}')
        table: LocationTable = LocationTable(src.conditions, sched.n_points)
        table.add_places(slide, items, [src.shot(it[0], r) for r, it in enumerate(items)])
        if known is None:                                                 # the places first, then the scores made on them
            PlacesStore.write(job, src, slide, table, time.time() - t0)
            pc = table.content()
        for p in need:
            values: np.ndarray = np.concatenate(acc[p.name]) if acc[p.name] else np.empty((0, len(src.conditions), len(p.measures), sched.n_slots))
            if len(items):
                ScoresStore.write(job, src, slide, p, values, pc, spent[p.name])
            scored += spent[p.name]
            spent[p.name] = 0.0
        seconds[slide] = time.time() - t0
        print(f'{slide}: {len(items)} places, {seconds[slide]:.0f} s', flush=True)
    print(timing_line(sum(seconds.values()), scored), flush=True)
    return seconds


def timing_line(total: float, scored: float) -> str:
    """The job's seconds, for packing jobs: reading, galleries and queries (what no provider's scoring holds), the FM of each CoAE group, each CoAE
    run's own modules, the rest of the scoring (the other providers, the parts, the cosines), the total of the slides done in this process."""
    coae: float = sum(v for g in COAE_GROUPS.values() for v in g.seconds.values())
    cells: List[str] = [f'read and other {total - scored:.0f} s']
    for g in COAE_GROUPS.values():
        cells.append(f'fm ({g.label}) {g.seconds["fm"]:.0f} s')
        cells += [f'{d} {g.seconds[d]:.0f} s' for d in g.runs]
    cells += [f'score {scored - coae:.0f} s', f'total {total:.0f} s']
    return 'timing: ' + ' | '.join(cells)
