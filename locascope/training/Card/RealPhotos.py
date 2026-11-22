"""The confirmed real photos that have a homography, and their tiles: the stage 3 entries of the real-photo job, the photos a person confirmed,
the sample list, and per slide the 256 px tiles of the photos in the geometries the card needs (H, H turned a little more, the photo as it is,
and the variants with a part of the map put right)."""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd

from locascope.core.slides.AccessDatasets import locate
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.cache.Cache import Address
from locascope.training.Card.CardConfig import CardConfig, RealPhotoConfig, need_path
from locascope.training.Card.Contract import TILE
from locascope.training.Card.PhotoGeometry import facing, geometry_variants, photo_grid, raw_turn, turn_variants
from locascope.training.Card.Read import grey_np, open_slide
from locascope.training.GloRet.RealPhotos import photo_paths


def stage3_entries(job: str, s1: str, s2: str) -> List[Tuple[Address, Path]]:
    """The stage 3 entries of the cache of `job` for the arm `s1 | s2` (globs of the `stage1=` and `stage2=` values): each one's address
    (`slide/seg/region/photos/stage1/stage2`) and its directory, in the order of the levels (slide, seg, region, photos, stage1, stage2, each
    sorted). The slide, seg, region and photos values of an address are what the card's cells are addressed by."""
    out: List[Tuple[Address, Path]] = []
    root: Address = Address(job)
    slide: str
    seg: str
    region: str
    photos: str
    one: str
    two: str
    for slide in root.children('slide'):
        a_slide: Address = root.at(slide=slide)
        for seg in a_slide.children('seg'):
            a_seg: Address = a_slide.at(seg=seg)
            for region in a_seg.children('region'):
                a_region: Address = a_seg.at(region=region)
                for photos in a_region.children('photos'):
                    a_photos: Address = a_region.at(photos=photos)
                    for one in a_photos.children('stage1'):
                        if not fnmatch.fnmatchcase(one, s1):
                            continue
                        a_one: Address = a_photos.at(stage1=one)
                        for two in a_one.children('stage2'):
                            if not fnmatch.fnmatchcase(two, s2):
                                continue
                            a_two: Address = a_one.at(stage2=two)
                            if a_two.entry('stage3').dir.is_dir():
                                out.append((a_two, a_two.entry('stage3').dir))
    return out


def chosen_checklist(stage3: Path, slide: str, ck_dir: str, tol: float) -> pd.DataFrame:
    """The photos of one slide whose answer a person confirmed (the checklist's `correct` rows), with the homography and crop of this
    stage 3 entry, where the entry's own answer is that place (within `tol` level-0 px of the checklist's position) and fitted a
    homography. No confidence or inlier bar: the confirmed place is the evidence, and the fit's quality is checked after, by the
    photo and its ref correlating (`min_ncc`)."""
    answer: pd.DataFrame = pd.read_csv(next(stage3.glob('answer_*.csv')))
    output: pd.DataFrame = pd.read_csv(next(stage3.glob('output_*.csv')))
    rows: pd.DataFrame = answer.merge(output, on=['index', 'rank'], how='inner', suffixes=('', '_o'))
    ck_path: Path = Path(ck_dir) / f"{slide.replace(',', '_')}_mrxs.csv"
    if not ck_path.is_file():
        return rows.iloc[0:0]
    ck: pd.DataFrame = pd.read_csv(ck_path)
    ck = ck[ck['correct'] == 1].set_index('index')
    rows = rows[(rows['retrieval_only'] == 0) & rows['h00'].notna() & rows['index'].isin(ck.index)].reset_index(drop=True)
    at: pd.DataFrame = ck.loc[rows['index']]
    near: np.ndarray = np.hypot(rows['x0'].to_numpy() - at['x0'].to_numpy(), rows['y0'].to_numpy() - at['y0'].to_numpy()) <= tol
    return rows[near].reset_index(drop=True)


class SampleList:
    """The sample list: slide -> photo (a window: one photo a place) -> its tiles ('y_x' in photo px; 1 or 2 a photo, an empty set when the
    photo gave no tile)."""

    def __init__(self, by_slide: Dict[str, Dict[int, Set[str]]]) -> None:
        self.by_slide: Dict[str, Dict[int, Set[str]]] = by_slide

    @staticmethod
    def load(path: Optional[Path]) -> 'SampleList':
        file: Path = need_path(path, 'the sample list')
        if not file.is_file():
            raise FileNotFoundError(f'no sample list {file}')
        d: pd.DataFrame = pd.read_csv(file, dtype={'tile': str}).fillna('')
        out: Dict[str, Dict[int, Set[str]]] = {}
        r: Any
        for r in d.itertuples():
            tiles: Set[str] = out.setdefault(str(r.slide), {}).setdefault(int(r.photo), set())
            if r.tile:
                tiles.add(str(r.tile))
        return SampleList(out)

    def of(self, slide: str) -> Dict[int, Set[str]]:
        """The slide's photos and tiles (empty when the slide has none)."""
        return self.by_slide.get(slide, {})


@dataclass
class Variants:
    """What a raw tile's photo area gives with a part of the photo -> scan map put right (`PhotoGeometry.geometry_variants`)."""
    s: float                                              # level px a photo px (about 0.89)
    phi: float                                            # degrees left after the nearest quarter turn
    rgb: Dict[str, Optional[np.ndarray]]                  # 'angle' | 'scale' -> uint8 [TILE, TILE, 3], None where the area runs off the photo
    sweep_rgb: Dict[float, Optional[np.ndarray]]          # f in `CardConfig.scales` -> the H tile magnified by f


@dataclass
class PhotoTile:
    slide: str
    photo: int
    tile: str                                             # 'y_x': the top-left in photo px
    geom: str                                             # 'H' | 'Hr+<d>' | 'raw'
    rgb: np.ndarray                                       # uint8 [TILE, TILE, 3]
    turn: int                                             # the quarter turns that bring the tile to the scan's orientation (raw only; 0 else)
    cy: float                                             # the place's centre, level px
    cx: float
    x0: float                                             # level-0 centre of the photo
    y0: float
    variants: Optional[Variants] = None                   # raw only


@dataclass
class SlideTiles:
    name: str
    reader: Any
    level: int
    ds: float
    tiles: List[PhotoTile]


def slide_photo_tiles(stage3: Path, name: str, rng: np.random.Generator, only: Optional[Dict[int, Optional[Set[str]]]], cfg: RealPhotoConfig,
                      card: CardConfig) -> SlideTiles:
    """The query tiles of one slide: its photos in a random order (`rng`: one permutation, skipped or not), each tile of the photo's grid that the
    sample list holds. `only`: photo -> the tiles to make (None: every tile of its grid); photos not in it are skipped."""
    entry: Any = locate(name, dataset=cfg.dataset)
    files: Dict[int, Path] = photo_paths(entry.related['photos'])
    pick: pd.DataFrame = chosen_checklist(stage3, name, cfg.checklists, cfg.same_px)
    reader: Any = open_slide(name, cfg.dataset)
    out: List[PhotoTile] = []
    level: int = 0
    ds: float = 1.0
    placed: List[Any] = []                                                              # the places (level px) of the tiles kept
    i: Any
    for i in rng.permutation(len(pick)):
        r: pd.Series = pick.iloc[int(i)]
        if only is not None and int(r['index']) not in only:
            continue                                                                    # not in the sample list
        if float(r['ds']) != float(pick['ds'].mode().iloc[0]):
            continue                                                                    # one level a slide: the photos share the candidates
        path: Optional[Path] = files.get(int(r['index']))
        if path is None:
            continue
        ds = float(r['ds'])
        level = int(r['level'])
        real: np.ndarray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h_img: int = real.shape[0]
        w_img: int = real.shape[1]
        H: np.ndarray = np.array([[r['h00'], r['h01'], r['h02']], [r['h10'], r['h11'], r['h12']], [r['h20'], r['h21'], r['h22']]])
        origin: np.ndarray = np.array([float(r['crop_x0']), float(r['crop_y0'])])
        corners: np.ndarray = np.array([[0, 0, 1], [w_img, 0, 1], [w_img, h_img, 1], [0, h_img, 1]], dtype=np.float64).T
        mapped: np.ndarray = H @ corners
        quad: np.ndarray = origin + (mapped[:2] / mapped[2]).T * ds
        cx: float = float(r['center_x0'])
        cy: float = float(r['center_y0'])
        half_x: float = float(np.abs(quad[:, 0] - cx).max()) + cfg.box_margin
        half_y: float = float(np.abs(quad[:, 1] - cy).max()) + cfg.box_margin
        ox: int = int(round(cx - half_x))
        oy: int = int(round(cy - half_y))
        bw: int = int(round(2 * half_x / ds))
        bh: int = int(round(2 * half_y / ds))
        box: Optional[np.ndarray] = reader.read(ox, oy, ReadSpec(bw, bh), ds, level=level)
        if box is None:
            continue
        hb: np.ndarray = np.array([[1.0, 0.0, (origin[0] - ox) / ds], [0.0, 1.0, (origin[1] - oy) / ds], [0.0, 0.0, 1.0]]) @ H
        if np.linalg.det(hb[:2, :2]) <= 0:
            continue
        phi: float = facing(hb, bw, bh)[1]
        inv: np.ndarray = np.linalg.inv(hb)
        ref: np.ndarray = cv2.warpPerspective(box, inv, (w_img, h_img), flags=cv2.INTER_LINEAR)
        cover: np.ndarray = cv2.warpPerspective(np.ones(box.shape[:2], np.uint8), inv, (w_img, h_img), flags=cv2.INTER_NEAREST)
        valid: np.ndarray = cv2.erode(cover, np.ones((15, 15), np.uint8)).astype(bool)
        if valid.mean() < 0.5:
            continue
        g1: np.ndarray = grey_np(real)[valid]
        g2: np.ndarray = grey_np(ref)[valid]
        if float(np.corrcoef(g1, g2)[0, 1]) < cfg.min_ncc or abs(phi) > cfg.raw_max_deg:
            continue
        real_in_box: np.ndarray = cv2.warpPerspective(real, hb, (bw, bh), flags=cv2.INTER_LINEAR)       # the photo on the scan's pixel grid
        real_cover: np.ndarray = cv2.erode(cv2.warpPerspective(np.ones((h_img, w_img), np.uint8), hb, (bw, bh), flags=cv2.INTER_NEAREST),
                                           np.ones((5, 5), np.uint8))
        k_raw: int = raw_turn(hb)
        got: int = 0
        y: int
        x: int
        for y, x in photo_grid(hb, h_img, w_img, valid):
            chosen: Optional[Set[str]] = only.get(int(r['index'])) if only is not None else None
            if chosen is not None and f'{y}_{x}' not in chosen:
                continue                                                                # a tile the sample list does not hold
            uvz: np.ndarray = hb @ np.array([x + (TILE - 1) / 2, y + (TILE - 1) / 2, 1.0])
            u: float = float(uvz[0] / uvz[2])
            v: float = float(uvz[1] / uvz[2])
            u0: int = int(round(u - (TILE - 1) / 2))
            v0: int = int(round(v - (TILE - 1) / 2))
            if u0 < 0 or v0 < 0 or u0 + TILE > bw or v0 + TILE > bh or not real_cover[v0:v0 + TILE, u0:u0 + TILE].all():
                continue
            pcy: float = oy / ds + v
            pcx: float = ox / ds + u
            if any(abs(pcy - a) < TILE and abs(pcx - b) < TILE for a, b, _ in placed):
                continue                       # its place overlaps a tile kept already (any photo): the same tissue twice is one sample
            placed.append((pcy, pcx, int(r['index'])))
            tile: str = f'{y}_{x}'
            index: int = int(r['index'])
            out.append(PhotoTile(name, index, tile, 'H', np.ascontiguousarray(real_in_box[v0:v0 + TILE, u0:u0 + TILE]), 0,
                                 oy / ds + v0 + (TILE - 1) / 2, ox / ds + u0 + (TILE - 1) / 2, cx, cy))
            s_: float
            phi_v: float
            kept: Dict[str, Optional[np.ndarray]]
            sweep: Dict[float, Optional[np.ndarray]]
            s_, phi_v, kept, sweep = geometry_variants(real, hb, x + (TILE - 1) / 2, y + (TILE - 1) / 2, card.scales)
            gname: str
            grgb: np.ndarray
            for gname, grgb in turn_variants(real, hb, x + (TILE - 1) / 2, y + (TILE - 1) / 2, card.turns).items():     # H turned a few degrees more
                out.append(PhotoTile(name, index, tile, gname, grgb, 0, oy / ds + v, ox / ds + u, cx, cy))
            out.append(PhotoTile(name, index, tile, 'raw', np.ascontiguousarray(real[y:y + TILE, x:x + TILE]), k_raw, oy / ds + v, ox / ds + u, cx, cy,
                                 Variants(s_, phi_v, kept, sweep)))
            got += 1
        if got:
            print(f'  photo {int(r["index"])}: {got} tiles, ds {ds:g}, turn left {phi:+.2f} deg, raw turn k {k_raw}', flush=True)
    return SlideTiles(name, reader, level, ds, out)
