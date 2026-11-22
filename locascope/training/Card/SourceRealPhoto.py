"""The place provider `realphoto` (M-card, validation only): the places are the tiles of the confirmed real photos (the sample list); each has the
conditions scan; H (the photo on the scan grid by stage 3's homography); H scaled 1.05 / 1.07 / 1.12; H turned 2 / 5 deg more; the angle put right with
the photo's own scale (Hs); the scale put right with the photo's own angle (Ha); raw (the photo as it is, at its right quarter turn). The distractors
are the lattice tiles of the HEST region holding the photo, the whole region or one row in 4 and one column in 2 of it."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from locascope.cli.bench.BenchCommon import ORACLE
from locascope.core.cache.Cache import Address
from locascope.core.config.ConfigIdentity import file_fingerprint, short_id
from locascope.core.slides.AccessDatasets import locate
from locascope.training.Card.CardConfig import CardConfig, CardRun, RealPhotoConfig, need_path
from locascope.training.Card.Contract import STRIDE, TILE, Gallery, Place, Site
from locascope.training.Card.Files import PlacesSpec
from locascope.training.Card.Read import grey_np, read_strip, tile_at
from locascope.training.Card.RealPhotos import PhotoTile, SampleList, SlideTiles, chosen_checklist, slide_photo_tiles, stage3_entries
from locascope.training.Card.Regions import hest_regions, region_of
from locascope.training.Card.Registry import SOURCES, register


@register(SOURCES, 'realphoto')
class RealPhotoSource:
    """The places of the sample list (`SampleList`, `slide_photo_tiles`) with the conditions of the card, galleries by HEST region."""
    name: str = 'realphoto'
    unit_kind: str = 'photo'

    def __init__(self, device: torch.device, run: CardRun) -> None:
        cfg: RealPhotoConfig = run.photos
        self.cfg: RealPhotoConfig = cfg
        self.card_cfg: CardConfig = run.card
        self.conditions: Tuple[str, ...] = (('scan', 'H') + tuple(f'Hx{f:.2f}' for f in run.card.scales) + tuple(f'Hr{d:+d}' for d in run.card.turns)
                                            + ('Hs', 'Ha', 'raw'))             # Hs = the angle put right, Ha = the scale put right (the photo's own)
        entries: Dict[str, List[Tuple[Address, Path]]] = {}              # slide -> the RealTest stage 3 entries of the arm (one is expected)
        a: Address
        d: Path
        for a, d in stage3_entries(cfg.job, cfg.stage1, cfg.stage2):
            entries.setdefault(dict(a.levels)['slide'], []).append((a, d))
        many: Dict[str, List[Tuple[Address, Path]]] = {s: e for s, e in entries.items() if len(e) > 1}
        if many:
            raise ValueError('a slide has more than one RealTest stage 3 entry for the arm (which is the one the card reads?): '
                             + '; '.join(f'{s}: {[str(d) for _, d in e]}' for s, e in many.items()))
        self.address: Dict[str, Address] = {s: e[0][0] for s, e in entries.items()}      # slide -> its stage 3 entry's address (slide, seg, region, photos, stage1, stage2)
        self.stage3: Dict[str, Path] = {s: e[0][1] for s, e in entries.items()}
        file: Path = need_path(cfg.samples, 'the sample list')
        self.samples: SampleList = SampleList.load(file)
        self.spec: PlacesSpec = PlacesSpec(source='realphoto', samples=file_fingerprint(file), card=run.card, photos=cfg)
        self.lengths: Dict[str, int] = {}                                # slide -> its permutation length (read once)
        self.drawn: List[int] = []                                    # the permutation length each slide so far drew (`skip` or `places`), in the slides' order
        self.rng: np.random.Generator = np.random.default_rng(0)         # the photos and tiles of each slide (slide_photo_tiles)
        self.reader: Any = None
        self.level: int = 0
        self.ds: float = 1.0
        self.conds: Dict[Tuple[str, ...], Dict[str, Tuple[np.ndarray, float]]] = {}      # place key -> condition -> (tile, magnification)
        self.region_of_place: Dict[Tuple[str, ...], Any] = {}            # place key -> the HEST region holding the photo
        self.galleries: Dict[str, Gallery] = {}                          # the current region's gallery only

    def slides(self) -> List[str]:
        return list(self.stage3)

    def draw_length(self, slide: str) -> int:
        """The length of the permutation the slide's photos are drawn in: the photos of its checklist that its RealTest answer confirms."""
        if slide not in self.lengths:
            self.lengths[slide] = len(chosen_checklist(self.stage3[slide], slide, self.cfg.checklists, self.cfg.same_px))
        return self.lengths[slide]

    def before(self, slide: str) -> List[int]:
        """The permutation lengths of the slides before `slide`: what the random stream has drawn when `slide` is made."""
        every: List[str] = self.slides()
        return [self.draw_length(s) for s in every[:every.index(slide)]]

    def skip(self, slide: str) -> None:
        self.rng.permutation(self.draw_length(slide))
        self.drawn.append(self.draw_length(slide))

    def site(self, slide: str) -> Site:
        """The cell's address: the slide, seg, region and photos of its RealTest entry, then `stage1=oracle` (the card measures with the level given)."""
        levels: Dict[str, str] = dict(self.address[slide].levels)
        return Site(Address(None, slide=levels['slide'], seg=levels['seg'], region=levels['region'], photos=levels['photos'], stage1=ORACLE), 'photos',
                    str(locate(slide, dataset=self.cfg.dataset).path))

    def upstream(self, slide: str) -> Dict[str, str]:
        """What the cell's places come from beyond its address: which RealTest chain gave H (`h_stage1`, `h_stage2`), the checklist's content and the
        permutation lengths of the slides before it (the random stream the photos are drawn from)."""
        levels: Dict[str, str] = dict(self.address[slide].levels)
        ck: Path = Path(self.cfg.checklists) / f"{slide.replace(',', '_')}_mrxs.csv"
        return {'h_stage1': levels['stage1'], 'h_stage2': levels['stage2'], 'checklist': file_fingerprint(ck) if ck.is_file() else '',
                'draws': short_id([str(n) for n in self.before(slide)])}

    def shot(self, place: Place, row: int) -> int:
        return int(place.key[1])

    def places(self, slide: str) -> List[Place]:
        """The places of the card, each with its conditions, ordered region by region: the places of one gallery are next to each other. A
        photo's window and unit is the photo. A tile with no HEST region or no scan tile is left out (and said). The slides before this one must
        have been made or skipped, in order: the photos' random stream is one.
        """
        if self.drawn != self.before(slide):
            raise RuntimeError(f'{slide}: the slides before it drew {self.drawn} photos, the stream needs {self.before(slide)} (make or skip every one before it, in order)')
        self.drawn.append(self.draw_length(slide))
        st: SlideTiles = slide_photo_tiles(self.stage3[slide], slide, self.rng, self.samples.of(slide), self.cfg, self.card_cfg)
        name: str = st.name
        reader: Any = st.reader
        level: int = st.level
        ds: float = st.ds
        self.reader, self.level, self.ds = reader, level, ds
        self.conds, self.region_of_place, self.galleries = {}, {}, {}
        regions: List[Any] = hest_regions(reader, name, ds, self.cfg) if st.tiles else []
        by_tile: Dict[Tuple[int, str], Dict[str, PhotoTile]] = {}
        q: PhotoTile
        for q in st.tiles:
            by_tile.setdefault((q.photo, q.tile), {})[q.geom] = q
        out: List[Place] = []
        photo: int
        tile: str
        g: Dict[str, PhotoTile]
        for (photo, tile), g in by_tile.items():
            if 'H' not in g or 'raw' not in g:
                continue
            qr: PhotoTile = g['raw']
            assert qr.variants is not None, 'a raw tile carries its variants'
            s: float = float(qr.variants.s)                              # level px a photo px (about 0.89)
            rg: Any = region_of(regions, qr.x0, qr.y0)
            scan: Optional[np.ndarray] = tile_at(reader, level, ds, qr.cy, qr.cx)
            if rg is None or scan is None:
                print(f'card {name} photo {photo} tile {tile}: no HEST region or no scan tile, left out', flush=True)
                continue
            cond: Dict[str, Tuple[np.ndarray, float]] = {'scan': (scan, 1.0), 'H': (g['H'].rgb, 1.0),
                                                         'raw': (np.ascontiguousarray(np.rot90(qr.rgb, int(qr.turn))), 1.0 / s)}
            f: float
            for f in self.card_cfg.scales:
                t: Optional[np.ndarray] = qr.variants.sweep_rgb.get(f)
                if t is not None:
                    cond[f'Hx{f:.2f}'] = (t, f)
            d: int
            for d in self.card_cfg.turns:
                if f'Hr{d:+d}' in g:
                    cond[f'Hr{d:+d}'] = (g[f'Hr{d:+d}'].rgb, 1.0)
            key: str
            own: str
            scale: float
            for key, own, scale in (('angle', 'Hs', 1.0 / s), ('scale', 'Ha', 1.0)):
                if qr.variants.rgb[key] is not None:
                    cond[own] = (qr.variants.rgb[key], scale)
            place: Place = Place((name, str(photo), str(tile)), name, float(qr.cy), float(qr.cx), f'{name}|{photo}', f'{name}|{photo}')
            self.conds[place.key] = cond
            self.region_of_place[place.key] = rg
            out.append(place)
        out.sort(key=lambda p: self.region_key(p))
        return out

    @staticmethod
    def box_key(slide: str, rg: Any) -> str:
        return f'{slide}|{rg.x},{rg.y},{rg.w},{rg.h}'

    def region_key(self, place: Place) -> str:
        return self.box_key(place.slide, self.region_of_place[place.key])

    def read(self, slide: str, cy: float, cx: float) -> Optional[np.ndarray]:
        return tile_at(self.reader, self.level, self.ds, cy, cx)

    def queries(self, place: Place) -> Dict[str, Tuple[np.ndarray, float]]:
        return self.conds[place.key]

    def gallery(self, place: Place) -> Gallery:
        """The distractors of the place's HEST region, the lattice of `tile_confusion.candidate_features` (a tile every STRIDE px, the non-blank ones
        kept): the whole region when it holds at most `CardConfig.full` lattice positions, else one row in `rows` and in it one column in `cols`
        (the phase alternating with the row; weight rows x cols). Only the current region's gallery is held."""
        key: str = self.region_key(place)
        if key not in self.galleries:
            self.galleries = {key: self.build_gallery(key, self.region_of_place[place.key])}
        return self.galleries[key]

    def build_gallery(self, key: str, rg: Any) -> Gallery:
        card: CardConfig = self.card_cfg
        t0: float = time.time()
        ds: float = self.ds
        x_lo: int = int(np.ceil(rg.x / ds))
        y_lo: int = int(np.ceil(rg.y / ds))
        x_hi: int = int((rg.x + rg.w) / ds) - TILE
        y_hi: int = int((rg.y + rg.h) / ds) - TILE
        xs: np.ndarray = np.arange(x_lo, x_hi + 1, STRIDE)
        ys: np.ndarray = np.arange(y_lo, y_hi + 1, STRIDE)
        whole: bool = len(xs) * len(ys) <= card.full
        width: int = int(xs[-1] - xs[0]) + TILE if len(xs) else 0
        tiles: List[np.ndarray] = []
        centres: List[Tuple[float, float]] = []
        gsd: List[float] = []
        j: int
        y: int
        for j, y in enumerate(ys):
            if not whole and j % card.rows:
                continue
            strip: Optional[np.ndarray] = read_strip(self.reader, self.level, ds, int(xs[0]), int(y), width)
            if strip is None:
                continue
            grey: np.ndarray = grey_np(strip)
            phase: int = (j // card.rows) % card.cols
            i: int
            x: int
            for i, x in enumerate(xs):
                if not whole and i % card.cols != phase:
                    continue
                a: int = int(x - xs[0])
                sd: float = float(grey[:, a:a + TILE].std())
                if sd >= card.blank_sd:
                    tiles.append(np.ascontiguousarray(strip[:, a:a + TILE]))
                    centres.append((y + (TILE - 1) / 2, x + (TILE - 1) / 2))
                    gsd.append(sd)
        if not tiles:
            raise RuntimeError(f'card {key}: no non-blank lattice tile in the region')
        weight: float = 1.0 if whole else float(card.rows * card.cols)
        print(f'card {key}: {len(tiles)} of {len(xs) * len(ys)} lattice tiles kept, weight {weight:g}, {time.time() - t0:.0f} s', flush=True)
        return Gallery(key, np.stack(tiles), np.array(centres, dtype=np.float64), np.array(gsd, dtype=np.float32), weight,
                       float(ys[0] + (TILE - 1) / 2), float(xs[0] + (TILE - 1) / 2))
