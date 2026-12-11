"""The evaluation set: the screening list's photos made into query places (coordinates and metadata only: no pixel and no feature is stored), and the
negatives they are ranked against.

A query is one photo at one place of its slide: the tile of the photo (mode `tile`) or the whole photo (mode `fov`) whose place on the scan is inside a
tissue region and on the mask. Its positive is the scan tile (window) centred on that place; its soft positives are the scan tiles shifted from the
place by `radii` x `dirs` offsets. The negatives of a CELL (a slide at a level: a query is ranked against its own cell only) are a pool of lattice
positions of the cell's regions; a sampled pool stands for the whole population, each pool entry for `weight = n_population / n_drawn` real candidates.

    EvalSet.load(dir)  ->  queries (a DataFrame), soft, pool(cell), cells(), reported()
    build(cfg, dir)    ->  queries.tsv, soft.npy, pool_<cell>.npz, left_out.tsv, manifest.json

How the photos are put on their slide, the scope of the same-place dedupe and which picked queries a place keeps are decided by `PLACERS`, `dedupe_key` and `PLACE_RULES`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd

from locascope.cli.build_cache.make_dataset import PLISM_PHONES
from locascope.core.cache.Cache import Address
from locascope.core.config.ConfigIdentity import IdentifiedConfig, file_fingerprint, short_id
from locascope.core.slides.AccessDatasets import list_names, photos_of, vdataset_file
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SlideReader import SlideReader
from locascope.paths import RESULT_DIR
from locascope.core.tiles.TissueMask import SlideMask, TissueMask
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker, TissueMaskConfig

from ExpAndVisualization.core.contract import TILE
from ExpAndVisualization.core.slides.homographies import (H_SOURCES, HCandidate, HSource, HSourceConfig, confirmed_rows, found_rows, stage3_entries, stage3_h_l0,
                                                          stage3_rows)
from ExpAndVisualization.core.slides.photos import (BOX_MARGIN, SAME_PX, PhotoGeometry, PhotoTile, PlacedPhoto, centre_tile, photo_geometry, photo_grid, photo_window, region_holding,
                                        scan_read, tiles_at)
from ExpAndVisualization.core.evalsets.context import read_tiles
from ExpAndVisualization.core.slides.reading import grey_np, open_slide, tile_at
from ExpAndVisualization.core.paths import CHECKLISTS, EVALSET_ROOT, REALTEST_LISTS, report_root
from ExpAndVisualization.core.registry import register

QUERY_FILES: Tuple[str, ...] = ('queries.tsv', 'soft.npy', 'left_out.tsv', 'manifest.json')


# ----------------------------------------------------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PoolConfig(IdentifiedConfig):
    BASELINE: ClassVar[Dict[str, Any]] = {}

    kind: str = 'sample'            # POOLS key: 'sample' | 'lattice'
    per_slide: int = 10_000         # sample: the mean draw a slide with queries; the total is spread over the cells by population, one fraction for all
    stride: int = 128               # the lattice of the population (level px): the real search's candidate positions
    scope: str = 'slide'            # 'slide' (every region of the level) | 'region' (only the regions that hold a query: the query competes only with its own region)
    seed: int = 0


@dataclass(frozen=True)
class EvalSetConfig(IdentifiedConfig):
    BASELINE: ClassVar[Dict[str, Any]] = {'placer': 'checklist', 'slide_dataset': 'ki67_with_photo', 'photos': 'ki67_with_photo', 'groups': 'screening', 'dedupe_key': '', 'place_rule': '',
                                          'frame_job': '', 'frame_photos': '', 'frame_stage1': '*', 'frame_stage2': '', 'frame_min_conf': 0.6, 'frame_min_ncc': 0.6}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ('photo_list', 'checklists', 'gt_dir', 'mask_job', 'val_list')   # where files are; what they hold is in the manifest's upstream

    mode: str = 'tile'                                   # 'tile' | 'fov'
    tile_px: int = 256                                   # the tile cutting (`photos.tiles_at`, `reading.tile_at`) is 256 px
    photo_list: Path = REALTEST_LISTS / 'screen_v1_run.tsv'
    checklists: Path = CHECKLISTS
    gt_dir: Path = report_root('pseudogt')
    val_list: Path = Path(RESULT_DIR) / 'WinEmbed' / 'real_val' / 'uni2-slidewin-inregion_found50_missed50.tsv'   # the 96 real-val photos (a flag, never a choice)
    h_sources: Tuple[str, ...] = ('gt', 'stage3')        # homographies.H_SOURCES keys, in order
    mask: str = 'hest'                                   # MASK_RECIPES key
    mask_job: str = 'Masks'
    mask_min: float = 0.5                                # tissue share of the tile (fov: mean of the window's tiles) must be > this; 0 switches the test off
    blank_sd: float = 3.0                                # tile mode: a pool tile whose grey sd is below this is blank and dropped (0 = no check)
    same_place: float = 0.25                             # two queries whose centres are closer (Chebyshev) than this x tile (fov: the window's short side) are one place
    exclude: float = 1.5                                 # a negative overlaps Q when the Chebyshev distance of the centres is < this x tile (fov: the window's boxes grown by (this - 1) tiles meet)
    radii: Tuple[int, ...] = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96)     # soft positive shifts (level px)
    dirs: int = 4                                        # directions a radius
    picker: str = 'centre-first'                         # TILE_PICKERS key
    pool: PoolConfig = field(default_factory=PoolConfig)
    slides: Tuple[str, ...] = ()                         # only the slides whose name starts with one of these (empty = every slide of the list)
    seed: int = 0
    placer: str = 'checklist'                            # PLACERS key: how the listed photos are put on their slide
    slide_dataset: str = 'ki67_with_photo'               # the dataset the slides are opened from (`reading.open_slide`)
    photos: str = 'ki67_with_photo'                      # the dataset whose photos the queries are (`AccessDatasets.photos_of`)
    groups: str = 'screening'                            # GROUP_SOURCES key: the weight of a query and the queries.tsv columns a table also splits by (the key is part of the set's identity)
    dedupe_key: str = ''                                 # '' = same-place dedupe over the whole cell; else a key of `Placed.extra`: only among photos sharing its value
    place_rule: str = ''                                 # PLACE_RULES key: which picked queries a place keeps ('' = every one)
    frame_job: str = ''                                  # plism-at2: the RealTest cache job holding the AT2 images' stage 3 answers
    frame_photos: str = ''                               # plism-at2: the virtual dataset of the AT2 images
    frame_stage1: str = '*'                              # plism-at2: glob of the stage 1 value
    frame_stage2: str = ''                               # plism-at2: glob of the ONE stage 2 arm; empty is a ValueError for that placer
    frame_min_conf: float = 0.6                          # plism-at2: an AT2 answer counts when its confidence >= this (NaN never)
    frame_min_ncc: float = 0.6                           # plism-at2: NCC of the AT2 image against its scan under H (scanner against scanner; no phone photo is read)


EVALSETS: Dict[str, EvalSetConfig] = {
    'tile256': EvalSetConfig(picker='most-keypoints', mask='hest_ft'),
    'fov': EvalSetConfig(mode='fov', picker='whole-photo', mask='hest_ft', radii=(16, 32, 64, 96, 128, 256)),
    'plism256': EvalSetConfig(placer='plism-at2', slide_dataset='plism', photos='@plism-photo1560', groups='plism-phone', dedupe_key='device',
                              place_rule='all-devices', frame_job='ExpPlismAt2Frame', frame_photos='@plism-at2-260',
                              frame_stage2='slidewin-uni2-cls-avg-edge1024-mean-*'),
}


def identity_text(cfg: EvalSetConfig) -> str:
    """The settings that make a different set (everything but NOT_IDENTITY, and the fields equal to their BASELINE: ConfigIdentity rule 2, a field added later leaves the existing
    sets' ids as they were), as one text."""
    d: Dict[str, Any] = asdict(cfg)
    n: str
    for n in cfg.NOT_IDENTITY:
        d.pop(n)
    v: Any
    for n, v in cfg.BASELINE.items():
        if d[n] == v:
            d.pop(n)
    return json.dumps(d, sort_keys=True, default=str)


@dataclass(frozen=True)
class GroupSource:
    """How a set's queries weigh (`qweight`: every table and figure reads the set as one population, each query weighing this) and the queries.tsv columns a table also
    splits by (`<column>=<value>`, each query weight 1 there)."""
    weights: Callable[[pd.DataFrame], np.ndarray]           # queries -> float64 [Q]
    splits: Tuple[str, ...] = ()


def unit_weights(qs: pd.DataFrame) -> np.ndarray:
    return np.ones(len(qs), dtype=np.float64)


def per_place_weights(qs: pd.DataFrame) -> np.ndarray:
    """1 / (queries of the same `place`): a place weighs 1 whatever the number of its shots."""
    return 1.0 / qs.groupby('place')['qid'].transform('count').to_numpy(dtype=np.float64)


GROUP_SOURCES: Dict[str, GroupSource] = {
    'screening': GroupSource(unit_weights),
    'plism-phone': GroupSource(per_place_weights, splits=('device',))}


# ----------------------------------------------------------------------------------------------------------------------------------
# the photos of a slide at their places
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Placed:
    """One listed photo with its accepted homography, at its own level."""
    photo: PlacedPhoto
    slide: str
    level: int
    ds: float
    group: str
    draw: int
    extra: Dict[str, str] = field(default_factory=dict)      # extra queries.tsv columns of the photo (tile256: none)


def place_photo(slide: str, index: int, row: pd.Series, files: Dict[int, Path], chain: List[HSource], reader: SlideReader) -> Union[Tuple[PlacedPhoto, int, float], str]:
    """`(photo, level, ds)`: the photo's geometry on the level nearest its own magnification (`scan_read`), by the first homography of the chain that puts the photo's
    centre within `SAME_PX` of the confirmed place, whose box reads and that correlates with its scan (invH) by what its source requires. A reason string says why there
    is none."""
    path: Optional[Path] = files.get(index)
    if path is None:
        return 'no photo file'
    real: np.ndarray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h_img: int = real.shape[0]
    w_img: int = real.shape[1]
    why: str = 'no H'
    src: HSource
    for src in chain:
        c: HCandidate
        for c in src.candidates(slide, index, row, (h_img, w_img)):
            mid: np.ndarray = c.h_l0 @ np.array([w_img / 2.0, h_img / 2.0, 1.0])
            centre: Tuple[float, float] = (float(mid[0] / mid[2]), float(mid[1] / mid[2]))
            if math.hypot(centre[0] - float(row['x0']), centre[1] - float(row['y0'])) > SAME_PX:
                why = 'H off the confirmed place'
                continue
            level: int
            ds: float
            level, ds = scan_read(c.h_l0, w_img, h_img, reader)
            geo: Optional[PhotoGeometry] = photo_geometry(real, c.h_l0, centre, reader, level, ds, BOX_MARGIN)
            if geo is None:
                why = 'box does not read'
                continue
            if geo.ncc < c.min_ncc:
                why = 'low ncc'
                continue
            return PlacedPhoto(index, real, geo, c.origin, c.h_l0), level, ds
    return why


def load_mask(reader: SlideReader, slide: str, recipe_key: str, mask_job: str) -> TissueMask:
    """The regions of the mask `mask_job` stored for the slide (read only: none stored is an error, nothing is segmented)."""
    recipe: TissueMaskConfig = MASK_RECIPES[recipe_key]
    maker: MaskMaker = MaskMaker(recipe, made_by=mask_job)
    if maker.stored(slide) is None:
        raise RuntimeError(f'no stored {recipe.seg_id()} mask of slide {slide} in the cache of {mask_job} (nothing is segmented here)')
    return recipe.regions(reader.slide, SlideMask.load(maker.entry(slide).path('mask', recipe.seg_id(), '.safetensors')))


def mask_fractions(mask: TissueMask, xy_l0: np.ndarray, side_l0: float) -> np.ndarray:
    """The tissue share of the squares of side `side_l0` whose top-left is `xy_l0` float [n, 2] (x, y; level-0 px), from the mask alone."""
    if not len(xy_l0):
        return np.zeros(0, dtype=np.float32)
    return (1.0 - mask.white_fractions(xy_l0, 0, side_l0)).astype(np.float32)


def on_mask(frac: Any, mask_min: float) -> Any:
    """Where the tissue share passes: `frac > mask_min`, every one when `mask_min` is 0 (the test is off)."""
    return np.ones(np.shape(frac), dtype=bool) if mask_min <= 0.0 else np.asarray(frac) > mask_min


# ----------------------------------------------------------------------------------------------------------------------------------
# the query of a photo: the pickers
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Picked:
    """A photo's query: its place on the scan (centre in level px) and, in tile mode, the tile of the photo (top-left, photo px); in fov mode the window's tile grid."""
    placed: Placed
    tile_y: float
    tile_x: float
    cy: float
    cx: float
    region: Any
    mask_frac: float
    rows: int
    cols: int
    rows_h: int
    cols_h: int

    @property
    def qid(self) -> str:
        return f'{self.placed.slide}|{self.placed.photo.index}'

    @property
    def side(self) -> float:
        """The place's short side in tiles (1 for a tile)."""
        return float(min(self.rows, self.cols)) if self.rows else 1.0


Picker = Callable[[Placed, List[Any], TissueMask, SlideReader, EvalSetConfig], Union[Picked, str]]
TILE_PICKERS: Dict[str, Picker] = {}      # 'centre-first' (tile) | 'most-keypoints' (tile) | 'whole-photo' (fov)


def h_dims(geo: PhotoGeometry, hw: Tuple[int, int], tile: int) -> Tuple[int, int]:
    """The largest block `rows_h x cols_h` of tiles centred on the photo's centre on the scan's grid that the photo covers wholly; (0, 0) where there is none."""
    h_img: int
    w_img: int
    h_img, w_img = hw
    uvz: np.ndarray = geo.hb @ np.array([w_img / 2.0, h_img / 2.0, 1.0])
    u: float = float(uvz[0] / uvz[2])
    v: float = float(uvz[1] / uvz[2])
    integral: np.ndarray = cv2.integral((geo.real_cover > 0).astype(np.uint8))
    best: Tuple[int, int, int] = (0, 0, 0)
    rows: int
    cols: int
    for rows in range(1, geo.bh // tile + 1):
        for cols in range(1, geo.bw // tile + 1):
            v0: int = int(round(v - rows * tile / 2.0))
            u0: int = int(round(u - cols * tile / 2.0))
            if v0 < 0 or u0 < 0 or v0 + rows * tile > geo.bh or u0 + cols * tile > geo.bw:
                continue
            s: int = int(integral[v0 + rows * tile, u0 + cols * tile] - integral[v0, u0 + cols * tile] - integral[v0 + rows * tile, u0] + integral[v0, u0])
            if s == rows * cols * tile * tile and rows * cols > best[0]:
                best = (rows * cols, rows, cols)
    return best[1], best[2]


def keypoint_count(sift: cv2.SIFT, rgb: np.ndarray) -> int:
    """The number of SIFT keypoints of an RGB image."""
    return len(sift.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None))


def tile_order(photo: PlacedPhoto) -> List[Tuple[int, int]]:
    """The candidate tiles (top-left y, x; photo px) of a photo: the tile centred on it first, then the photo grid's tiles nearest the centre."""
    geo: PhotoGeometry = photo.geo
    h_img: int = photo.real.shape[0]
    w_img: int = photo.real.shape[1]
    cy0: int
    cx0: int
    cy0, cx0 = centre_tile(h_img, w_img)
    return [(cy0, cx0)] + sorted(photo_grid(geo.hb, h_img, w_img, geo.valid), key=lambda t: (t[0] - cy0) ** 2 + (t[1] - cx0) ** 2)


def first_passing_tile(p: Placed, order: List[Tuple[int, int]], regions: List[Any], mask: TissueMask, reader: SlideReader, cfg: EvalSetConfig) -> Union[Picked, str]:
    """The first tile of `order` that lies in the photo's valid area, whose H tile is covered, whose place lies wholly in one region, on the mask, with a scan tile
    there. The reason of the last tile tried is the photo's if none does."""
    photo: PlacedPhoto = p.photo
    geo: PhotoGeometry = photo.geo
    h_img: int = photo.real.shape[0]
    w_img: int = photo.real.shape[1]
    why: str = 'no valid tile'
    half: float = TILE / 2.0
    y: int
    x: int
    for y, x in order:
        if y < 0 or x < 0 or y + TILE > h_img or x + TILE > w_img or geo.valid[y:y + TILE, x:x + TILE].mean() <= 0.98:
            why = 'no valid tile'
            continue
        tiles: Optional[List[PhotoTile]] = tiles_at(geo, p.slide, photo.index, y, x)
        if tiles is None:
            why = 'H tile not covered'
            continue
        raw: PhotoTile = tiles[-1]
        rg: Optional[Any] = region_holding(regions, (raw.cx - half) * p.ds, (raw.cy - half) * p.ds, (raw.cx + half) * p.ds, (raw.cy + half) * p.ds)
        if rg is None:
            why = 'no tile in a region'
            continue
        top: np.ndarray = np.array([[round((raw.cx - (TILE - 1) / 2) * p.ds), round((raw.cy - (TILE - 1) / 2) * p.ds)]], dtype=np.float64)
        frac: float = float(mask_fractions(mask, top, TILE * p.ds)[0])
        if not bool(on_mask(frac, cfg.mask_min)):
            why = 'off the mask'
            continue
        if tile_at(reader, p.level, p.ds, raw.cy, raw.cx) is None:
            why = 'no scan tile'
            continue
        rows_h: int
        cols_h: int
        rows_h, cols_h = h_dims(geo, (h_img, w_img), TILE)
        return Picked(p, float(y), float(x), float(raw.cy), float(raw.cx), rg, frac, 0, 0, rows_h, cols_h)
    return why


@register(TILE_PICKERS, 'centre-first')
def pick_centre_first(p: Placed, regions: List[Any], mask: TissueMask, reader: SlideReader, cfg: EvalSetConfig) -> Union[Picked, str]:
    """The passing tile (`first_passing_tile`) tried from the photo's centre outwards."""
    return first_passing_tile(p, tile_order(p.photo), regions, mask, reader, cfg)


@register(TILE_PICKERS, 'most-keypoints')
def pick_most_keypoints(p: Placed, regions: List[Any], mask: TissueMask, reader: SlideReader, cfg: EvalSetConfig) -> Union[Picked, str]:
    """The passing tile (`first_passing_tile`) tried from the most SIFT keypoints on the photo to the fewest; tiles with as many stay centre first."""
    real: np.ndarray = p.photo.real
    h_img: int = real.shape[0]
    w_img: int = real.shape[1]
    sift: cv2.SIFT = cv2.SIFT_create()

    def count(t: Tuple[int, int]) -> int:
        """-1 for a tile that leaves the photo: it has no pixels to count and goes last."""
        y: int
        x: int
        y, x = t
        if y < 0 or x < 0 or y + TILE > h_img or x + TILE > w_img:
            return -1
        return keypoint_count(sift, real[y:y + TILE, x:x + TILE])

    order: List[Tuple[int, int]] = sorted(tile_order(p.photo), key=lambda t: -count(t))
    return first_passing_tile(p, order, regions, mask, reader, cfg)


@register(TILE_PICKERS, 'whole-photo')
def pick_whole_photo(p: Placed, regions: List[Any], mask: TissueMask, reader: SlideReader, cfg: EvalSetConfig) -> Union[Picked, str]:
    """The whole photo: its window is `rows x cols` tiles of the photo at its right quarter turn, centred where the photo's tile grid is (`photo_window`); it lies in
    one region, the mean tissue share of its tiles is on the mask and the scan reads there."""
    photo: PlacedPhoto = p.photo
    tile: int = cfg.tile_px
    k: int
    rows_cols: Tuple[int, int]
    centre: Tuple[float, float]
    k, _, rows_cols, centre = photo_window(photo, tile)
    rows: int
    cols: int
    rows, cols = rows_cols
    half_w: float = cols * tile * p.ds / 2.0
    half_h: float = rows * tile * p.ds / 2.0
    rg: Optional[Any] = region_holding(regions, centre[0] - half_w, centre[1] - half_h, centre[0] + half_w, centre[1] + half_h)
    if rg is None:
        return 'no window in a region'
    x0: int = int(round(centre[0] - half_w))
    y0: int = int(round(centre[1] - half_h))
    grid: np.ndarray = np.array([[x0 + b * tile * p.ds, y0 + a * tile * p.ds] for a in range(rows) for b in range(cols)], dtype=np.float64)
    frac: float = float(mask_fractions(mask, grid, tile * p.ds).mean())
    if not bool(on_mask(frac, cfg.mask_min)):
        return 'off the mask'
    if reader.read(x0, y0, ReadSpec(cols * tile, rows * tile), p.ds, level=p.level) is None:
        return 'no scan window'
    rows_h: int
    cols_h: int
    rows_h, cols_h = h_dims(photo.geo, photo.real.shape[:2], tile)
    return Picked(p, float('nan'), float('nan'), centre[1] / p.ds, centre[0] / p.ds, rg, frac, rows, cols, rows_h, cols_h)


def dedupe_scope(p: Picked, key: str) -> str:
    """The value two queries must share to be compared by the same-place dedupe: '' (every query of the cell) without a `key`, else the query's `Placed.extra[key]`."""
    return '' if not key else p.placed.extra[key]


def dedupe_same_place(picked: List[Picked], cfg: EvalSetConfig) -> Tuple[List[Picked], List[Picked]]:
    """`(kept, dropped)`: of two queries (of one `dedupe_scope`) whose centres are closer (Chebyshev) than `same_place x` the place's short side the first (in order) stays."""
    kept: List[Picked] = []
    dropped: List[Picked] = []
    a: Picked
    for a in picked:
        if any(dedupe_scope(a, cfg.dedupe_key) == dedupe_scope(b, cfg.dedupe_key) and max(abs(a.cy - b.cy), abs(a.cx - b.cx)) < cfg.same_place * cfg.tile_px * min(a.side, b.side)
               for b in kept):
            dropped.append(a)
        else:
            kept.append(a)
    return kept, dropped


PlaceRule = Callable[[List[Picked], EvalSetConfig], Tuple[List[Picked], List[Picked]]]     # (kept, dropped)
PLACE_RULES: Dict[str, PlaceRule] = {}


@register(PLACE_RULES, '')
def every_query(picked: List[Picked], cfg: EvalSetConfig) -> Tuple[List[Picked], List[Picked]]:
    """Every picked query stays."""
    return picked, []


@register(PLACE_RULES, 'all-devices')
def all_devices(picked: List[Picked], cfg: EvalSetConfig) -> Tuple[List[Picked], List[Picked]]:
    """A place (`extra['place']`) is kept only when every phone of PLISM_PHONES has exactly one query there and all of them stand on one centre (cy, cx): the phones share
    their places, so the WSI side of a place is one and the same for all of them."""
    by_place: Dict[str, List[Picked]] = {}
    p: Picked
    for p in picked:
        by_place.setdefault(p.placed.extra['place'], []).append(p)
    whole: set = {place for place, ps in by_place.items()
                  if sorted(q.placed.extra['device'] for q in ps) == sorted(PLISM_PHONES) and len({(q.cy, q.cx) for q in ps}) == 1}
    return [p for p in picked if p.placed.extra['place'] in whole], [p for p in picked if p.placed.extra['place'] not in whole]


def soft_offsets(qids: Sequence[str], cfg: EvalSetConfig) -> np.ndarray:
    """int16 [Q, R, D, 2]: the (dy, dx) shifts (level px, rounded) of each query's soft positives: one random phase a (query, radius), then `dirs` evenly spaced directions."""
    out: np.ndarray = np.zeros((len(qids), len(cfg.radii), cfg.dirs, 2), dtype=np.int16)
    i: int
    qid: str
    for i, qid in enumerate(qids):
        ri: int
        r: int
        for ri, r in enumerate(cfg.radii):
            rng: np.random.Generator = np.random.default_rng([cfg.seed, int(short_id([qid]), 16), r])
            angles: np.ndarray = float(rng.uniform(0.0, 2 * np.pi / cfg.dirs)) + np.arange(cfg.dirs) * 2 * np.pi / cfg.dirs
            out[i, ri, :, 0] = np.round(r * np.sin(angles)).astype(np.int16)
            out[i, ri, :, 1] = np.round(r * np.cos(angles)).astype(np.int16)
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# the population and the pools
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Population:
    """The candidate positions of a cell (the lattice of its regions): top-left (y, x, level px), the region of each, its tissue share."""
    centres: np.ndarray            # int32 [N, 2]
    region: np.ndarray             # int16 [N]
    mask_frac: np.ndarray          # float32 [N]
    boxes: np.ndarray              # int64 [R, 4]: the regions' (x, y, w, h), level-0
    shape: Tuple[int, int]         # the window's (rows, cols) in tiles: (1, 1) for a tile


def lattice_population(regions: List[Any], mask: TissueMask, cfg: EvalSetConfig, ds: float, shape: Tuple[int, int]) -> Population:
    """The lattice (every `stride` px from `ceil(region / ds)`: anchored at the region's first whole level pixel) of the regions, a window of `shape` tiles wholly in the region,
    its mean tissue share on the mask. Where the window is more than a tile the tile positions must sit on the lattice (`tile_px % stride == 0`)."""
    rows: int
    cols: int
    rows, cols = shape
    stride: int = cfg.pool.stride
    m: int = cfg.tile_px // stride
    if (rows > 1 or cols > 1) and cfg.tile_px % stride:
        raise ValueError(f'a window of {rows} x {cols} tiles needs a stride that divides the tile ({cfg.tile_px}), got {stride}')
    ys_all: List[np.ndarray] = []
    xs_all: List[np.ndarray] = []
    fr_all: List[np.ndarray] = []
    rg_all: List[np.ndarray] = []
    ri: int
    rg: Any
    for ri, rg in enumerate(regions):
        x_lo: int = int(np.ceil(rg.x / ds))
        y_lo: int = int(np.ceil(rg.y / ds))
        xs: np.ndarray = np.arange(x_lo, int((rg.x + rg.w) / ds) - cols * cfg.tile_px + 1, stride)
        ys: np.ndarray = np.arange(y_lo, int((rg.y + rg.h) / ds) - rows * cfg.tile_px + 1, stride)
        if not len(xs) or not len(ys):
            continue
        ext_x: np.ndarray = x_lo + stride * np.arange(len(xs) + (cols - 1) * m)
        ext_y: np.ndarray = y_lo + stride * np.arange(len(ys) + (rows - 1) * m)
        gx: np.ndarray
        gy: np.ndarray
        gx, gy = np.meshgrid(ext_x, ext_y)
        node: np.ndarray = mask_fractions(mask, np.stack([gx.ravel() * ds, gy.ravel() * ds], axis=1), cfg.tile_px * ds).reshape(gx.shape)
        frac: np.ndarray = np.zeros((len(ys), len(xs)), dtype=np.float32)
        a: int
        b: int
        for a in range(rows):
            for b in range(cols):
                frac += node[a * m:a * m + len(ys), b * m:b * m + len(xs)]
        frac /= rows * cols
        keep: np.ndarray = on_mask(frac, cfg.mask_min)
        jj: np.ndarray
        ii: np.ndarray
        jj, ii = np.nonzero(keep)
        ys_all.append(ys[jj])
        xs_all.append(xs[ii])
        fr_all.append(frac[jj, ii])
        rg_all.append(np.full(len(jj), ri, dtype=np.int16))
    boxes: np.ndarray = np.array([[r.x, r.y, r.w, r.h] for r in regions], dtype=np.int64).reshape(-1, 4)
    if not ys_all:
        return Population(np.zeros((0, 2), np.int32), np.zeros(0, np.int16), np.zeros(0, np.float32), boxes, shape)
    return Population(np.stack([np.concatenate(ys_all), np.concatenate(xs_all)], axis=1).astype(np.int32), np.concatenate(rg_all), np.concatenate(fr_all),
                      boxes, shape)


@dataclass
class Pool:
    """The negatives of a cell. `centres` are the top-left (y, x; level px) of the tiles (fov: of the windows); `weight` = candidates each stands for."""
    centres: np.ndarray            # int32 [N, 2]
    region: np.ndarray             # int16 [N]
    mask_frac: np.ndarray          # float32 [N]
    grey_sd: np.ndarray            # float32 [N] (fov: NaN)
    region_boxes: np.ndarray       # int64 [R, 4]
    shape: Tuple[int, int]
    n_population: int
    n_drawn: int

    @property
    def weight(self) -> float:
        return self.n_population / self.n_drawn if self.n_drawn else float('nan')

    def save(self, path: Path) -> None:
        np.savez(path, centres=self.centres, region=self.region, mask_frac=self.mask_frac, grey_sd=self.grey_sd, region_boxes=self.region_boxes,
                 shape=np.array(self.shape), n_population=np.array(self.n_population), n_drawn=np.array(self.n_drawn))

    @staticmethod
    def load(path: Path) -> 'Pool':
        z: Any = np.load(path)
        return Pool(z['centres'], z['region'], z['mask_frac'], z['grey_sd'], z['region_boxes'], (int(z['shape'][0]), int(z['shape'][1])), int(z['n_population']),
                    int(z['n_drawn']))


@dataclass
class PoolContext:
    cell: str
    reader: SlideReader
    level: int
    ds: float
    cfg: EvalSetConfig


PixelCheck = Callable[[Population, np.ndarray, PoolContext], Tuple[np.ndarray, np.ndarray]]


def tile_grey_sd(pop: Population, idx: np.ndarray, ctx: PoolContext) -> Tuple[np.ndarray, np.ndarray]:
    """The grey sd of each drawn tile (NaN where it does not read); a tile below `blank_sd` is blank and not kept (blank_sd 0: no read, all kept)."""
    sd: np.ndarray = np.full(len(idx), np.nan, dtype=np.float32)
    if ctx.cfg.blank_sd <= 0.0:
        return sd, np.ones(len(idx), dtype=bool)
    start: int
    tiles: np.ndarray
    ok: np.ndarray
    for start, tiles, ok in read_tiles(ctx.reader, pop.centres[idx].astype(np.float64), ctx.level, ctx.ds, ctx.cfg.tile_px):
        j: int
        for j in np.nonzero(ok)[0]:
            sd[start + j] = float(grey_np(tiles[j]).std())
    return sd, sd >= ctx.cfg.blank_sd


def no_pixels(pop: Population, idx: np.ndarray, ctx: PoolContext) -> Tuple[np.ndarray, np.ndarray]:
    """A window pool is the mask's alone: no pixel is read."""
    return np.full(len(idx), np.nan, dtype=np.float32), np.ones(len(idx), dtype=bool)


def tile_shape(p: Picked) -> Tuple[int, int]:
    return 1, 1


def window_shape(p: Picked) -> Tuple[int, int]:
    return p.rows, p.cols


@dataclass(frozen=True)
class SetMode:
    """What a mode does when the set is built: the pool's pixel check (`PixelCheck`: (grey sd float32 [n], keep bool [n]) of the drawn positions) and the tile grid
    (rows, cols) of a query's window."""
    pixel_check: PixelCheck
    shape: Callable[[Picked], Tuple[int, int]]


MODES: Dict[str, SetMode] = {'tile': SetMode(tile_grey_sd, tile_shape), 'fov': SetMode(no_pixels, window_shape)}      # EvalSetConfig.mode -> its build-time behaviour


def finish_pool(pop: Population, idx: np.ndarray, ctx: PoolContext) -> Pool:
    """The pool of the drawn positions `idx`: those that pass the mode's pixel check; `n_drawn` counts the draw before the check (blank ones drop in proportion)."""
    sd: np.ndarray
    keep: np.ndarray
    sd, keep = MODES[ctx.cfg.mode].pixel_check(pop, idx, ctx)
    k: np.ndarray = idx[keep]
    return Pool(pop.centres[k], pop.region[k], pop.mask_frac[k], sd[keep], pop.boxes, pop.shape, 0, len(idx))


PoolMaker = Callable[[Population, float, PoolContext], Pool]
POOLS: Dict[str, PoolMaker] = {}      # PoolConfig.kind -> the pool of a cell's population at the shared fraction f


@register(POOLS, 'sample')
def sample_pool(pop: Population, f: float, ctx: PoolContext) -> Pool:
    """`ceil(f x population)` positions drawn without replacement (no top-up, no shortfall error); each stands for population / drawn candidates."""
    n: int = len(pop.centres)
    drawn: int = min(n, int(math.ceil(f * n)))
    rng: np.random.Generator = np.random.default_rng([ctx.cfg.pool.seed, int(short_id([ctx.cell]), 16)])
    idx: np.ndarray = np.sort(rng.choice(n, size=drawn, replace=False)) if drawn else np.zeros(0, dtype=np.int64)
    pool: Pool = finish_pool(pop, idx, ctx)
    pool.n_population = n
    return pool


@register(POOLS, 'lattice')
def lattice_pool(pop: Population, f: float, ctx: PoolContext) -> Pool:
    """The whole population (weight 1)."""
    pool: Pool = finish_pool(pop, np.arange(len(pop.centres)), ctx)
    pool.n_population = len(pop.centres)
    return pool


# ----------------------------------------------------------------------------------------------------------------------------------
# building the set
# ----------------------------------------------------------------------------------------------------------------------------------

def cell_name(slide: str, level: int) -> str:
    return f"{slide.replace(',', '_')}__L{level}"


@dataclass
class Cell:
    """A cell while it is built: the slide, its level and ds, its queries and its population."""
    name: str
    slide: str
    level: int
    ds: float
    queries: List[Picked] = field(default_factory=list)
    pop: Optional[Population] = None


def query_row(p: Picked, cell: str, val: set) -> Dict[str, Any]:
    """The `queries.tsv` row of a picked photo."""
    pl: Placed = p.placed
    photo: PlacedPhoto = pl.photo
    geo: PhotoGeometry = photo.geo
    row: Dict[str, Any] = {'qid': p.qid, 'slide': pl.slide, 'index': photo.index, 'group': pl.group, 'draw': pl.draw, 'level': pl.level, 'ds': pl.ds, 'cell': cell,
                           'h_origin': photo.origin}
    row.update({f'h{i}{j}': float(photo.h_l0[i, j]) for i in range(3) for j in range(3)})
    row.update({'photo_h': photo.real.shape[0], 'photo_w': photo.real.shape[1], 'k_raw': geo.k_raw, 's': geo.s, 'phi': geo.phi, 'ncc': geo.ncc,
                'tile_y': p.tile_y, 'tile_x': p.tile_x, 'cy': p.cy, 'cx': p.cx, 'x0': p.cx * pl.ds, 'y0': p.cy * pl.ds,
                'region': f'{p.region.x},{p.region.y},{p.region.w},{p.region.h}', 'mask_frac': p.mask_frac, 'rows': p.rows, 'cols': p.cols,
                'rows_h': p.rows_h, 'cols_h': p.cols_h, 'in_val96': (pl.slide, photo.index) in val if val else ''})
    row.update(pl.extra)
    return row


def read_val(path: Path) -> set:
    """The (slide, index) of the 96-photo validation list; empty where there is no such file."""
    if not path.is_file():
        return set()
    t: pd.DataFrame = pd.read_csv(path, sep='\t')
    return {(str(s), int(i)) for s, i in zip(t['slide'], t['index'])}


class Placer(Protocol):
    """How the listed photos of a set are put on their slides."""

    def listed(self) -> Dict[str, List[int]]: ...           # slide -> its listed photo indices
    def place(self, slide: str, reader: SlideReader) -> Tuple[List[Placed], List[Tuple[str, int, str]]]: ...   # (placed, left out: slide, index, reason)
    def upstream(self, slides: Sequence[str]) -> Dict[str, str]: ...       # what the set's id depends on besides the config


PLACERS: Dict[str, Callable[[EvalSetConfig], Placer]] = {}


@register(PLACERS, 'checklist')
class ChecklistPlacer:
    """The screening list's photos, each on its slide by the first homography of the chain that the person-confirmed checklist accepts (`place_photo`)."""

    def __init__(self, cfg: EvalSetConfig) -> None:
        self.cfg: EvalSetConfig = cfg
        self.chain: List[HSource] = [H_SOURCES[k](HSourceConfig(gt_dir=cfg.gt_dir)) for k in cfg.h_sources]
        table: pd.DataFrame = pd.read_csv(cfg.photo_list, sep='\t')
        table['draw'] = table['draw'].fillna(0).astype(int)          # hard photos belong to no easy draw: draw 0
        self.info: Dict[Tuple[str, int], Tuple[str, int]] = {(str(r.slide), int(r.index)): (str(r.group), int(r.draw)) for r in table.itertuples()}

    def listed(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        key: Tuple[str, int]
        for key in self.info:
            if not self.cfg.slides or any(key[0].startswith(s) for s in self.cfg.slides):
                out.setdefault(key[0], []).append(key[1])
        return out

    def place(self, slide: str, reader: SlideReader) -> Tuple[List[Placed], List[Tuple[str, int, str]]]:
        ck: pd.DataFrame = confirmed_rows(str(self.cfg.checklists), slide).drop_duplicates('index').set_index('index', drop=False)
        files: Dict[int, Path] = dict(photos_of(slide, dataset=self.cfg.photos))
        placed: List[Placed] = []
        left: List[Tuple[str, int, str]] = []
        index: int
        for index in sorted(self.listed()[slide]):
            if index not in ck.index:
                left.append((slide, index, 'not confirmed'))
                continue
            row: pd.Series = ck.loc[index]
            got: Union[Tuple[PlacedPhoto, int, float], str] = place_photo(slide, index, row, files, self.chain, reader)
            if isinstance(got, str):
                left.append((slide, index, got))
            else:
                photo: PlacedPhoto
                level: int
                ds: float
                photo, level, ds = got
                placed.append(Placed(photo, slide, level, ds, self.info[(slide, index)][0], self.info[(slide, index)][1]))
        return placed, left

    def upstream(self, slides: Sequence[str]) -> Dict[str, str]:
        upstream: Dict[str, str] = {'photo_list': file_fingerprint(self.cfg.photo_list)}
        gt: Path = self.cfg.gt_dir / 'pseudo_gt.csv'
        if gt.is_file():
            upstream['pseudo_gt'] = file_fingerprint(gt)
        s: str
        for s in slides:
            ckf: Path = self.cfg.checklists / f"{s.replace(',', '_')}_mrxs.csv"
            upstream[f'checklist:{s}'] = file_fingerprint(ckf) if ckf.is_file() else ''
        return upstream


def answer_files(entry: Path) -> Optional[Tuple[Path, Path]]:
    """The stage 3 entry's `(answer_<id>.csv, output_<id>.csv)`; None where it has no answer, a ValueError where it has more than one (their rows would mix)."""
    answers: List[Path] = sorted(entry.glob('answer_*.csv'))
    if len(answers) > 1:
        raise ValueError(f'more than one stage 3 answer file in {entry}, their rows would mix: {[p.name for p in answers]}')
    return (answers[0], entry / f'output_{answers[0].stem[len("answer_"):]}.csv') if answers else None


def geometry_at_h(real: np.ndarray, h_l0: np.ndarray, reader: SlideReader, level: int, ds: float) -> Optional[PhotoGeometry]:
    """The geometry of the photo `real` (RGB) on the scan under `h_l0` at (level, ds), the box centred where the photo's centre lands (`photo_geometry`)."""
    mid: np.ndarray = h_l0 @ np.array([real.shape[1] / 2.0, real.shape[0] / 2.0, 1.0])
    return photo_geometry(real, h_l0, (float(mid[0] / mid[2]), float(mid[1] / mid[2])), reader, level, ds, BOX_MARGIN)


@register(PLACERS, 'plism-at2')
class PlismAt2Placer:
    """PLISM's phone photos on their slide (the AT2 scan of their condition). A phone image is registered onto the AT2 image of its place pixel for pixel, so the stage 3 H of the AT2
    image (found with confidence >= `frame_min_conf`, correlating with its scan by `frame_min_ncc`) is the H of every phone's photo of that place. No phone photo sets any H."""

    def __init__(self, cfg: EvalSetConfig) -> None:
        if not cfg.frame_stage2:
            raise ValueError('the plism-at2 placer needs one stage 2 arm (EvalSetConfig.frame_stage2)')
        self.cfg: EvalSetConfig = cfg
        found: Dict[str, List[Path]] = {}
        a: Address
        d: Path
        for a, d in stage3_entries(cfg.frame_job, cfg.frame_stage1, cfg.frame_stage2):
            found.setdefault(dict(a.levels)['slide'], []).append(d)
        slide: str
        dirs: List[Path]
        for slide, dirs in found.items():
            if len(dirs) > 1:
                raise ValueError(f'{slide}: more than one {cfg.frame_job} stage 3 entry for stage 1 {cfg.frame_stage1}, stage 2 {cfg.frame_stage2}: {[str(x) for x in dirs]}')
        self.entries: Dict[str, Path] = {s: paths[0] for s, paths in found.items()}

    def listed(self) -> Dict[str, List[int]]:
        names: List[str] = [n for n in list_names(dataset=self.cfg.photos) if not self.cfg.slides or any(n.startswith(s) for s in self.cfg.slides)]
        return {name: [i for i, _ in photos_of(name, dataset=self.cfg.photos)] for name in names}

    def place(self, slide: str, reader: SlideReader) -> Tuple[List[Placed], List[Tuple[str, int, str]]]:
        cfg: EvalSetConfig = self.cfg
        left: List[Tuple[str, int, str]] = []
        answers: pd.DataFrame = pd.DataFrame()
        files_of: Optional[Tuple[Path, Path]] = answer_files(self.entries[slide]) if slide in self.entries else None
        if files_of is not None:
            answers = stage3_rows(self.entries[slide], files_of[0].stem[len('answer_'):])
        at2: Dict[int, Tuple[np.ndarray, str, int, float]] = {}      # place k -> (H, its origin, level, ds) of the place's AT2 image
        j: int
        file: Path
        for j, file in photos_of(slide, dataset=cfg.frame_photos):       # k = j - 1
            hit: pd.DataFrame = found_rows(answers, j, cfg.frame_min_conf)
            if not len(hit):
                left.append((slide, j, 'AT2 not found'))
                continue
            h_l0: np.ndarray = stage3_h_l0(hit.iloc[0])
            at2_img: np.ndarray = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
            level: int
            ds: float
            level, ds = scan_read(h_l0, at2_img.shape[1], at2_img.shape[0], reader)
            geo: Optional[PhotoGeometry]
            geo = geometry_at_h(at2_img, h_l0, reader, level, ds)
            if geo is None:
                left.append((slide, j, 'AT2 box does not read'))
                continue
            if not geo.ncc >= cfg.frame_min_ncc:
                left.append((slide, j, 'AT2 low ncc'))
                continue
            at2[j - 1] = (h_l0, f'plism-at2:{self.entries[slide].parent.name}', level, ds)
        placed: List[Placed] = []
        i: int
        for i, file in photos_of(slide, dataset=cfg.photos):
            k: int = (i - 1) // len(PLISM_PHONES)                      # make_dataset: index = 1 + 6k + d
            device: str = PLISM_PHONES[(i - 1) % len(PLISM_PHONES)]
            if k not in at2:
                left.append((slide, i, 'no AT2 H'))
                continue
            h_l0, origin, level, ds = at2[k]                          # PLISM registered each phone image onto its place's AT2 image pixel for pixel
            real: np.ndarray
            real = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
            geo = geometry_at_h(real, h_l0, reader, level, ds)      # the phone's ncc is recorded in queries.tsv, never a gate
            if geo is None:
                left.append((slide, i, 'box does not read'))
                continue
            placed.append(Placed(PlacedPhoto(i, real, geo, origin, h_l0), slide, level, ds, 'phone', k, {'device': device, 'place': f'{slide}#{k}'}))
        return placed, left

    def upstream(self, slides: Sequence[str]) -> Dict[str, str]:
        cfg: EvalSetConfig = self.cfg
        upstream: Dict[str, str] = {'photos': file_fingerprint(vdataset_file(cfg.photos)), 'frame_photos': file_fingerprint(vdataset_file(cfg.frame_photos))}
        s: str
        for s in slides:
            files_of: Optional[Tuple[Path, Path]] = answer_files(self.entries[s]) if s in self.entries else None
            if files_of is not None:
                upstream[f'frame:{s}'] = short_id([file_fingerprint(files_of[0]), file_fingerprint(files_of[1])])
        return upstream


def build(cfg: EvalSetConfig, out: Path, run: str = 'fresh') -> None:
    """Make the set in `out`. `run` 'fresh' clears this module's own files in `out` first; 'resume' keeps the pools already made (the queries are made again, they are
    deterministic)."""
    if cfg.tile_px != TILE:
        raise ValueError(f'tile_px {cfg.tile_px}: the tiles are cut 256 px (photos.tiles_at, reading.tile_at)')
    if run not in ('fresh', 'resume'):
        raise ValueError(f'run must be fresh or resume, got {run!r}')
    out.mkdir(parents=True, exist_ok=True)
    if run == 'fresh':
        old: Path
        for old in list(out.glob('pool_*.npz')) + [out / n for n in QUERY_FILES]:
            if old.is_file():
                old.unlink()
    placer: Placer = PLACERS[cfg.placer](cfg)
    listed: Dict[str, List[int]] = placer.listed()
    val: set = read_val(cfg.val_list)
    left: List[Tuple[str, int, str]] = []
    cells: Dict[str, Cell] = {}
    t0: float = time.time()
    slide: str
    for slide in sorted(listed):
        reader: SlideReader = open_slide(slide, cfg.slide_dataset)
        placed: List[Placed]
        left_s: List[Tuple[str, int, str]]
        placed, left_s = placer.place(slide, reader)
        left += left_s
        mask: Optional[TissueMask] = load_mask(reader, slide, cfg.mask, cfg.mask_job) if placed else None
        levels: Dict[int, set] = {}
        pl: Placed
        for pl in placed:
            levels.setdefault(pl.level, set()).add(pl.ds)
        bad: Tuple[int, set]
        for bad in [(lv, d) for lv, d in levels.items() if len(d) > 1]:
            raise ValueError(f'{slide}: level {bad[0]} has more than one ds {sorted(bad[1])}: a cell is one level at one ds')
        level: int
        for level in sorted(levels):
            ds: float = float(next(iter(levels[level])))
            assert mask is not None
            regions: List[Any] = list(mask.patchable(cfg.tile_px * ds).tissue_regions)
            name: str = cell_name(slide, level)
            picked: List[Picked] = []
            for pl in [x for x in placed if x.level == level]:
                res: Union[Picked, str] = TILE_PICKERS[cfg.picker](pl, regions, mask, reader, cfg)
                if isinstance(res, str):
                    left.append((slide, pl.photo.index, res))
                else:
                    picked.append(res)
            kept: List[Picked]
            dropped: List[Picked]
            kept, dropped = dedupe_same_place(picked, cfg)
            left += [(slide, d.placed.photo.index, 'same place') for d in dropped]
            broken: List[Picked]
            kept, broken = PLACE_RULES[cfg.place_rule](kept, cfg)
            left += [(slide, b.placed.photo.index, 'place incomplete') for b in broken]
            if not kept:
                continue
            cell: Cell = Cell(name, slide, level, ds, kept)
            held: List[Any] = regions
            if cfg.pool.scope == 'region':
                boxes: set = {(p.region.x, p.region.y, p.region.w, p.region.h) for p in kept}
                held = [r for r in regions if (r.x, r.y, r.w, r.h) in boxes]
            shapes: Counter = Counter(MODES[cfg.mode].shape(p) for p in kept)
            cell.pop = lattice_population(held, mask, cfg, ds, shapes.most_common(1)[0][0])
            cells[name] = cell
            print(f'{name}: {len(kept)} queries of {len(placed)} placed photos, population {len(cell.pop.centres)} in {len(held)} regions, '
                  f'{time_since(t0):.0f} s', flush=True)
    total: int = sum(len(c.pop.centres) for c in cells.values() if c.pop is not None)
    n_slides: int = len({c.slide for c in cells.values()})
    f: float = min(1.0, cfg.pool.per_slide * n_slides / total) if total else 1.0
    order: List[Cell] = [cells[n] for n in sorted(cells)]
    rows: List[Dict[str, Any]] = []
    softs: List[np.ndarray] = []
    c: Cell
    for c in order:
        rows += [query_row(p, c.name, val) for p in c.queries]
        softs.append(soft_offsets([p.qid for p in c.queries], cfg))
    pd.DataFrame(rows).to_csv(out / 'queries.tsv', sep='\t', index=False, na_rep='nan')
    np.save(out / 'soft.npy', np.concatenate(softs) if softs else np.zeros((0, len(cfg.radii), cfg.dirs, 2), dtype=np.int16))
    pd.DataFrame(left, columns=['slide', 'index', 'reason']).to_csv(out / 'left_out.tsv', sep='\t', index=False)
    stats: Dict[str, Dict[str, Any]] = {}
    readers: Dict[str, SlideReader] = {}
    for c in order:
        path: Path = out / f'pool_{c.name}.npz'
        assert c.pop is not None
        if run == 'resume' and path.is_file():
            pool: Pool = Pool.load(path)
        else:
            if c.slide not in readers:
                readers = {c.slide: open_slide(c.slide, cfg.slide_dataset)}
            pool = POOLS[cfg.pool.kind](c.pop, f, PoolContext(c.name, readers[c.slide], c.level, c.ds, cfg))
            pool.save(path)
        stats[c.name] = {'Q': len(c.queries), 'N': len(pool.centres), 'n_population': pool.n_population, 'n_drawn': pool.n_drawn, 'weight': pool.weight}
        print(f'{c.name}: pool {len(pool.centres)} of {pool.n_drawn} drawn of {pool.n_population}, weight {pool.weight:.3f}, {time_since(t0):.0f} s', flush=True)
    upstream: Dict[str, str] = placer.upstream(sorted(listed))
    set_id: str = short_id([identity_text(cfg)] + [f'{k}={v}' for k, v in sorted(upstream.items())])
    manifest: Dict[str, Any] = {'set_id': set_id, 'config': json.loads(identity_text(cfg)), 'upstream': upstream, 'f': f, 'cells': stats,
                                'left_out': dict(Counter(r for _, _, r in left)), 'n_queries': len(rows), 'n_listed': sum(len(v) for v in listed.values())}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f'evalset {out.name}: {len(rows)} queries in {len(order)} cells of {sum(len(v) for v in listed.values())} listed photos, f {f:.4f}, '
          f'left out {manifest["left_out"]}, set_id {set_id}, timing: {time_since(t0):.0f} s', flush=True)


def time_since(t0: float) -> float:
    return time.time() - t0


# ----------------------------------------------------------------------------------------------------------------------------------
# reading it back
# ----------------------------------------------------------------------------------------------------------------------------------

def query_topleft(qs: pd.DataFrame) -> np.ndarray:
    """float64 [Q, 2]: the top-left (y, x; level px) of each query's positive tile, centred on (cy, cx): the one formula the scorer and the card read."""
    return np.stack([qs['cy'].to_numpy(dtype=np.float64) - (TILE - 1) / 2, qs['cx'].to_numpy(dtype=np.float64) - (TILE - 1) / 2], axis=1)


#: a query whose photo scale `s` (level px a photo px) is below this has a photo that is not at the magnification of the level it is recorded at: no report reads it
# TODO: remove this filter (`MIN_LEVEL_SCALE`, `reported()`) once `tile256` and `fov` are rebuilt and scored.
MIN_LEVEL_SCALE: float = 0.65


class EvalSet:
    """A built set: `queries` (the rows of queries.tsv), `soft` int16 [Q, R, D, 2], `pool(cell)`, `cells()`, the `manifest` (and in it the settings the cells were built with).
    Scoring reads the whole set; a report reads `reported()`."""

    def __init__(self, root: Path, manifest: Dict[str, Any], queries: pd.DataFrame, soft: np.ndarray) -> None:
        self.root: Path = root
        self.manifest: Dict[str, Any] = manifest
        self.set_id: str = str(manifest['set_id'])
        self.config: Dict[str, Any] = manifest['config']
        self.settings: Dict[str, Any] = {**EvalSetConfig.BASELINE, **manifest['config']}      # the one reading of the set's settings: a field the manifest lacks is its BASELINE
        self.queries: pd.DataFrame = queries
        self.soft: np.ndarray = soft

    @property
    def slide_dataset(self) -> str:
        return str(self.settings['slide_dataset'])

    @property
    def photos(self) -> str:
        return str(self.settings['photos'])

    @property
    def splits(self) -> Tuple[str, ...]:
        return GROUP_SOURCES[self.settings['groups']].splits

    @staticmethod
    def load(root: Path) -> 'EvalSet':
        manifest: Dict[str, Any] = json.loads((root / 'manifest.json').read_text())
        queries: pd.DataFrame = pd.read_csv(root / 'queries.tsv', sep='\t', keep_default_na=False, na_values=['nan'])
        es: EvalSet = EvalSet(root, manifest, queries, np.load(root / 'soft.npy'))
        queries['qweight'] = GROUP_SOURCES[es.settings['groups']].weights(queries)            # the weight of each query, set by the set's group source
        return es

    def reported(self) -> 'EvalSet':
        """The set as the reports read it: only the queries with `s` >= MIN_LEVEL_SCALE, `queries` (index reset, so `rows_of` holds; `qweight` set over the queries left) and
        `soft` filtered together. The cells and their pools are the set's."""
        keep: np.ndarray = self.queries['s'].to_numpy(dtype=np.float64) >= MIN_LEVEL_SCALE
        queries: pd.DataFrame = self.queries[keep].reset_index(drop=True)
        queries['qweight'] = GROUP_SOURCES[self.settings['groups']].weights(queries)
        return EvalSet(self.root, self.manifest, queries, self.soft[keep])

    @property
    def qids(self) -> FrozenSet[str]:
        return frozenset(self.queries['qid'].astype(str))

    def cells(self) -> List[str]:
        return list(self.manifest['cells'])

    def pool(self, cell: str) -> Pool:
        return Pool.load(self.root / f'pool_{cell}.npz')

    def rows_of(self, cell: str) -> np.ndarray:
        """The positions in `queries` (and in `soft`) of the cell's queries."""
        return np.nonzero((self.queries['cell'] == cell).to_numpy())[0]


def main() -> int:
    """`python -m ExpAndVisualization.core.evalsets.sets <set> <fresh|resume>`: build `EVALSETS[<set>]` into `results/evalset/<set>`."""
    name: str = sys.argv[1]
    run: str = sys.argv[2] if len(sys.argv) > 2 else 'fresh'
    build(EVALSETS[name], EVALSET_ROOT / name, run)
    return 0


if __name__ == '__main__':
    sys.exit(main())
