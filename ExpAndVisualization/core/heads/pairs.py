"""Where the views a head is measured on come from. Every source gives the training probe's own contract (`Supply.Probe`: the network's input tiles, each view's own place
descriptor and Co-figure; kind 0 'anchor' = what the target is read from) and a row a place (`PairSet.meta`: slide, stratum, place, weight), one `PairSet` a Co-figure
config of the arms, keyed by `repr(cfg.cofig)` (the tiles are the same object in all of them).

The registry `PAIR_SOURCES`:
    probe    the scan probe of the training (`Supply.probe_set`) over the `stain` slides of a dataset that are never trained on
    photo    real photos against their scan drawn on the photo's own pixel grid by H^-1; WHICH photos and H's is a strategy of `PHOTO_LISTS`:
             tile256 (the queries of the evaluation set, their accepted H) or stage3 (a virtual photo dataset, the stage 3 H of one arm of a cached RealTest job)
A list gives the H, never the level the scan is read at: that is `scan_read`'s, from the H's own scale, the same for every list.
Real photos only validate: nothing is trained on them, nothing is chosen from them."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from locascope.cli.build_cache.make_dataset import PLISM_PHONES
from locascope.core.cache.Cache import Address
from locascope.core.slides.AccessDatasets import catalog, list_names, photos_of
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SlideReader import SlideReader
from locascope.training.CoAE.CoFigure import field_maps, place_moments
from locascope.training.CoAE.Config import CoaeConfig, DataConfig
from locascope.training.CoAE.Sims import GREY_WEIGHTS, centre, grey_sd

from ExpAndVisualization.core.contract import TILE
from ExpAndVisualization.core.evalsets import context
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import EVALSET_ROOT
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.slides.homographies import stage3_entries, stage3_h_l0, stage3_rows
from ExpAndVisualization.core.slides.photos import BOX_MARGIN, PhotoGeometry, photo_geometry
from ExpAndVisualization.core.slides.reading import open_slide

if TYPE_CHECKING:
    from locascope.training.CoAE.Supply import Probe

SHEET_SEED: int = 0                    # the draw of the sample sheet's random half
S_QUANTILES: Tuple[float, ...] = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)      # of s (level px of the scan read a photo px), into run.json
TILE_TOLERANCE: int = 1                # grey levels two probes of one draw may differ by (the GPU's blur / resample need not take one cuDNN algorithm twice)


@dataclass
class PhotoKept:
    """What the sample sheet draws (kept in RAM for one job only)."""
    slide: str
    index: int
    place: str
    conf: float
    ncc: float
    s: float
    phi: float
    k_raw: int
    device: str
    photo: np.ndarray                  # uint8 [S, S, 3] canvas
    scan: np.ndarray                   # uint8 [S, S, 3] the scan through H^-1 on the same canvas


@dataclass
class PairSet:
    label: str                         # 'Ki67 scan' | 'H&E scan BRACS' | 'Ki67 photo' | 'H&E photo PLISM'
    stain: str                         # 'Ki67' | 'HE'
    probe: Probe                       # tiles uint8 [P, K, T, T, 3], kinds (kinds[0] == 'anchor'), cell int64 [P], cells, direct [P, K, M, c, c], maps half [P, K, N, t, t]
    meta: pd.DataFrame                 # a row a place (probe order): slide, stratum, place, weight (+ the source's columns)
    aligned: Tuple[str, ...]           # the kinds in the anchor's frame (the decoder's statistics only for these)
    signals: Tuple[str, ...]
    info: Dict[str, Any]               # for run.json
    log: Optional[pd.DataFrame] = None             # photo sources: a row a listed photo, kept or why not
    sheet: List[PhotoKept] = field(default_factory=list)


class PairSource(Protocol):
    def build(self, cfgs: Dict[str, CoaeConfig], field_px: int, device: torch.device) -> Dict[str, PairSet]: ...


PAIR_SOURCES: Dict[str, Callable[[Any], PairSource]] = {}


# ----------------------------------------------------------------------------------------------------------------------------------
# the scan probe
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ScanProbeConfig:
    dataset: str
    stain: str
    label: str
    mask: str = ''                     # '' = the arm's cfg.data.mask
    slides: int = 0                    # the first this many (0 = all)
    processes: int = 4
    workers: int = 8


def require_equal(base: CoaeConfig, cfgs: Dict[str, CoaeConfig]) -> None:
    """One set of views serves every Co-figure config: what shapes it is the same in all of them (ValueError naming the field)."""
    wanted: Dict[str, Callable[[CoaeConfig], Any]] = {
        'probe': lambda c: c.probe, 'cofig.tile': lambda c: c.cofig.tile, 'head.pool_cells': lambda c: c.head.pool_cells,
        'data.dilate_px': lambda c: c.data.dilate_px, 'data.photo_px': lambda c: c.data.photo_px, 'data.sims': lambda c: tuple(c.data.sims)}
    cfg: CoaeConfig
    for cfg in cfgs.values():
        name: str
        get: Callable[[CoaeConfig], Any]
        for name, get in wanted.items():
            if get(cfg) != get(base):
                raise ValueError(f'the arms differ in {name}: {get(cfg)!r} against {get(base)!r}, one set of views cannot serve both')


def tile_difference(a: torch.Tensor, b: torch.Tensor, chunk: int = 256) -> Tuple[int, float]:
    """Two tile stacks uint8 [..., T, T, 3] of one shape -> (the largest difference of a channel, grey levels; the share of pixels where a channel differs)."""
    x: torch.Tensor = a.reshape(-1, *a.shape[-3:])
    y: torch.Tensor = b.reshape(-1, *b.shape[-3:])
    worst: int = 0
    differing: int = 0
    s: int
    for s in range(0, len(x), chunk):
        d: torch.Tensor = (x[s:s + chunk].to(torch.int16) - y[s:s + chunk].to(torch.int16)).abs()
        worst = max(worst, int(d.max()))
        differing += int((d.amax(-1) > 0).sum())
    return worst, differing / (x.numel() // x.shape[-1])


@register(PAIR_SOURCES, 'probe')
class ScanProbeSource:
    """The training probe's views of slides never trained on, made as `train.py` makes them."""

    def __init__(self, cfg: ScanProbeConfig) -> None:
        self.cfg: ScanProbeConfig = cfg

    def build(self, cfgs: Dict[str, CoaeConfig], field_px: int, device: torch.device) -> Dict[str, PairSet]:
        from locascope.training.CoAE.Supply import Probe, Supply
        c: ScanProbeConfig = self.cfg
        base: CoaeConfig = next(iter(cfgs.values()))
        require_equal(base, cfgs)
        data: DataConfig = replace(base.data, dataset=c.dataset, stain=c.stain, slides=c.slides, mask=c.mask or base.data.mask, processes=c.processes)
        sup: Supply = Supply(replace(base, data=data), 0, 1, device, workers=c.workers, say=print, pool=False)
        probes: Dict[str, Probe] = {}
        first: Optional[Probe] = None
        differences: List[Dict[str, Any]] = []                     # of each later probe's tiles from the first's
        key: str
        cfg: CoaeConfig
        for key, cfg in cfgs.items():
            pr: Probe = sup.probe_set(cfg, field_px, device)
            if first is None:
                first = pr
            else:
                what: str = f'{c.dataset} {c.stain}: the probe of the signals {cfg.cofig.signals} is not the probe of the first Co-figure config'
                if not (pr.kinds == first.kinds and pr.cells == first.cells and torch.equal(pr.cell, first.cell) and pr.tiles.shape == first.tiles.shape):
                    raise RuntimeError(f'{what} (kinds, cells or the shape of the tiles differ)')
                worst: int
                share: float
                worst, share = tile_difference(pr.tiles, first.tiles)
                print(f'{c.label}: tiles of the signals {cfg.cofig.signals} against the first probe\'s: max |diff| {worst}, pixels that differ {share:.3g}', flush=True)
                if worst > TILE_TOLERANCE:
                    raise RuntimeError(f'{what} (a tile pixel differs by {worst} grey levels, over {TILE_TOLERANCE})')
                differences.append({'signals': list(cfg.cofig.signals), 'max': worst, 'share': share})
                pr = replace(pr, tiles=first.tiles)
            probes[key] = pr
        sup.close()
        assert first is not None
        rows: List[Dict[str, Any]] = []
        counts: Dict[int, int] = {}
        cell: int
        for cell in first.cell.tolist():
            name: str = first.cells[cell]
            slide: str
            rung: str
            slide, _, rung = name.rpartition('|')
            p: int = counts.get(cell, 0)
            counts[cell] = p + 1
            rows.append({'slide': slide, 'rung': float(rung[len('ds'):]), 'stratum': rung, 'place': f'{name}#{p}', 'weight': 1.0})
        meta: pd.DataFrame = pd.DataFrame(rows)
        used: List[str] = sorted(set(meta['slide']))
        mpp: Dict[str, Optional[float]] = {s.name: s.base_mpp for s in catalog() if s.name in set(used)}
        info: Dict[str, Any] = {'label': c.label, 'dataset': c.dataset, 'stain': c.stain, 'mask': data.mask, 'slides': used, 'base_mpp': mpp,
                                'places': len(first.cell), 'cells': list(first.cells), 'probe': asdict(base.probe), 'tile_differences': differences}
        aligned: Tuple[str, ...] = ('anchor',) + tuple(k for k in first.kinds if k.startswith('twin:'))
        return {k: PairSet(c.label, c.stain, pr, meta, aligned, tuple(cfgs[k].cofig.signals), info) for k, pr in probes.items()}


# ----------------------------------------------------------------------------------------------------------------------------------
# the real photos: which photos, with which H
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PhotoPairConfig:
    lister: str                        # PHOTO_LISTS key: 'tile256' | 'stage3'
    stain: str
    label: str
    canvas_px: int = 512               # BOTH photo sources: field 256 + 2 x 64 dilate + 2 x 32 taper = 448 <= 512 (PLISM photos are 512)
    job: str = ''                      # stage3: the RealTest cache job ('ExpPlismRealTest')
    photos: str = ''                   # stage3: the virtual photo dataset ('@plism-photo780')
    stage1: str = '*'                  # stage3: glob of the stage1= value
    stage2: str = ''                   # stage3: glob of the stage2= value: ONE arm; an empty glob is a ValueError
    min_conf: float = 0.6              # stage3: the found rule: confidence >= this, NaN never
    truth: str = ''                    # the label every row and table of this source carries: 'gt' (tile256) | 'pseudo, unconfirmed' (stage3)
    sheet: int = 0                     # pairs drawn a slide on the sample sheet (0 = none)


@dataclass
class PhotoRow:
    slide: str
    dataset: str
    index: int
    path: Path
    candidates: List[Tuple[np.ndarray, str, float]]        # (h_l0: photo px -> level-0 px, origin, confidence); the first is used
    place: str
    centre_yx: Optional[Tuple[float, float]]               # photo px; None = the photo's centre
    extra: Dict[str, Any]


PHOTO_LISTS: Dict[str, Callable[[PhotoPairConfig], List[PhotoRow]]] = {}


@register(PHOTO_LISTS, 'tile256')
def tile256_photos(c: PhotoPairConfig) -> List[PhotoRow]:
    """The queries of the evaluation set tile256: their photo, accepted H, and the place their tile is centred on."""
    es: EvalSet = EvalSet.load(EVALSET_ROOT / 'tile256')
    out: List[PhotoRow] = []
    q: pd.Series
    for _, q in es.queries.iterrows():
        slide: str = str(q['slide'])
        index: int = int(q['index'])
        centre_yx: Tuple[float, float] = (float(q['tile_y']) + (TILE - 1) / 2, float(q['tile_x']) + (TILE - 1) / 2)
        out.append(PhotoRow(slide, context.DATASET, index, context.photo_path(slide, index), [(context.h_of(q), str(q['h_origin']), float('nan'))],
                            str(q['qid']), centre_yx, {'h_origin': str(q['h_origin']), 'group': str(q['group'])}))
    return out


def found_rows(table: pd.DataFrame, index: int, min_conf: float) -> pd.DataFrame:
    """The answer rows of photo `index` that count as found, best rank first: a fit (not retrieval only, `h00`) with confidence >= `min_conf`; NaN is never found."""
    if not len(table) or 'h00' not in table.columns:
        return table.iloc[0:0]
    hit: pd.DataFrame = table[(table['index'] == index) & (table['retrieval_only'] == 0) & table['h00'].notna()
                              & table['confidence'].notna() & (table['confidence'] >= min_conf)]
    return hit.sort_values('rank')


@register(PHOTO_LISTS, 'stage3')
def stage3_photos(c: PhotoPairConfig) -> List[PhotoRow]:
    """Every photo of the virtual dataset `c.photos`, with the stage 3 H of the arm `c.stage1 | c.stage2` of `c.job` where it found the photo (no candidate where not)."""
    if not c.stage2:
        raise ValueError('the stage3 photo list needs one stage 2 arm (PhotoPairConfig.stage2)')
    found: Dict[str, List[Path]] = {}
    a: Address
    d: Path
    for a, d in stage3_entries(c.job, c.stage1, c.stage2):
        found.setdefault(dict(a.levels)['slide'], []).append(d)
    slide: str
    dirs: List[Path]
    for slide, dirs in found.items():
        if len(dirs) > 1:
            raise ValueError(f'{slide}: more than one {c.job} stage 3 entry for stage 1 {c.stage1}, stage 2 {c.stage2}: {[str(d) for d in dirs]}')
    out: List[PhotoRow] = []
    name: str
    for name in list_names(dataset=c.photos):
        d_: Optional[Path] = found[name][0] if name in found else None
        answers: List[Path] = [] if d_ is None else sorted(d_.glob('answer_*.csv'))
        if len(answers) > 1:
            raise ValueError(f'{name}: more than one stage 3 answer file in {d_}, their rows would mix: {[p.name for p in answers]}')
        table: pd.DataFrame = stage3_rows(d_, answers[0].stem[len('answer_'):]) if answers else pd.DataFrame()
        index: int
        file: Path
        for index, file in photos_of(name, dataset=c.photos):
            hit: pd.DataFrame = found_rows(table, index, c.min_conf)
            candidates: List[Tuple[np.ndarray, str, float]] = []
            if len(hit):
                r: pd.Series = hit.iloc[0]
                candidates = [(stage3_h_l0(r), f'stage3:{d_.parent.name}', float(r['confidence']))]
            k: int = (index - 1) // len(PLISM_PHONES)                  # make_dataset.py: index = 1 + place x 6 + phone
            out.append(PhotoRow(name, 'plism', index, Path(file), candidates, f'{name}#{k}', None,
                                {'device': PLISM_PHONES[(index - 1) % len(PLISM_PHONES)], 'condition': name.rsplit('_', 1)[0]}))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# the real photos against their scan on the photo's grid
# ----------------------------------------------------------------------------------------------------------------------------------

def photo_scale(h_l0: np.ndarray, w: int, h: int) -> float:
    """s0: level-0 px a photo px at the centre of a w x h photo, the square root of the area scale (the Jacobian of h_l0 there)."""
    pts: np.ndarray = h_l0 @ np.array([[w / 2.0, w / 2.0 + 1.0, w / 2.0], [h / 2.0, h / 2.0, h / 2.0 + 1.0], [1.0, 1.0, 1.0]])
    pts = pts[:2] / pts[2]
    return float(np.sqrt(abs(np.linalg.det(np.stack([pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]])))))


def scan_read(h_l0: np.ndarray, w: int, h: int, reader: SlideReader) -> Tuple[int, float]:
    """The pyramid level nearest the photo's own scale: s0 = level-0 px a photo px at the photo's centre (`photo_scale`), level = argmin_l |log(level_downsamples[l] / s0)|
    (the finer on a tie), read at that level's own ds (a native read)."""
    lds: List[float] = reader.level_downsamples
    level: int = int(np.argmin(np.abs(np.log(np.asarray(lds, dtype=np.float64) / photo_scale(h_l0, w, h)))))
    return level, float(lds[level])


class ReadRecord:
    """A reader that notes what `photo_geometry` asked it for, so that a photo it gives no geometry for is told apart by why."""

    def __init__(self, reader: SlideReader) -> None:
        self.reader: SlideReader = reader
        self.corner: Tuple[int, int] = (0, 0)              # (ox, oy) of the box asked for, level-0 px
        self.read_ok: bool = False

    def read(self, x: int, y: int, spec: ReadSpec, ds: float, *, level: Optional[int] = None) -> Optional[np.ndarray]:
        box: Optional[np.ndarray] = self.reader.read(x, y, spec, ds, level=level)
        self.corner = (x, y)
        self.read_ok = box is not None
        return box

    def why_none(self, h_l0: np.ndarray, ds: float) -> str:
        """Which of `photo_geometry`'s three refusals it was, in its own order: the box, the sign of det(hb), the valid area."""
        if not self.read_ok:
            return 'box does not read'
        hb: np.ndarray = np.array([[1.0 / ds, 0.0, -self.corner[0] / ds], [0.0, 1.0 / ds, -self.corner[1] / ds], [0.0, 0.0, 1.0]]) @ h_l0
        if np.linalg.det(hb[:2, :2]) <= 0:
            return 'mirrored H (det <= 0)'
        return 'under half of the photo valid in the box'


def canvas_targets(canv: torch.Tensor, cfg: CoaeConfig, field_px: int, device: torch.device, chunk: int = 64
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canvases uint8 [B, K, S, S, 3] -> (tiles uint8 [B, K, T, T, 3], direct float32 [B, K, M, c, c], maps half [B, K, N, t, t]): each canvas's centre tile, place
    descriptor and own Co-figure, as the probe makes them (`Supply.probe_set`)."""
    b: int = canv.shape[0]
    k: int = canv.shape[1]
    side: int = canv.shape[2]
    tile: int = cfg.cofig.tile
    a: int = side // 2 - tile // 2
    tiles: torch.Tensor = canv[:, :, a:a + tile, a:a + tile].contiguous()
    flat: torch.Tensor = canv.flatten(0, 1)
    weights: torch.Tensor = torch.tensor(GREY_WEIGHTS, dtype=torch.float32, device=device)
    direct: List[torch.Tensor] = []
    maps: List[torch.Tensor] = []
    s: int
    for s in range(0, len(flat), chunk):
        grey: torch.Tensor = flat[s:s + chunk].to(device).float() @ weights
        direct.append(place_moments(grey, cfg.cofig, field_px, cfg.head.pool_cells, cfg.data.dilate_px).cpu())
        maps.append(field_maps(grey, cfg.cofig, field_px).half().cpu())
    d: torch.Tensor = torch.cat(direct)
    m: torch.Tensor = torch.cat(maps)
    return tiles, d.view(b, k, *d.shape[1:]), m.view(b, k, *m.shape[1:])


def sheet_choice(meta: pd.DataFrame, pairs: int) -> List[int]:
    """The rows of `meta` drawn on the sample sheets: a slide, the ceil(pairs / 2) of lowest confidence and floor(pairs / 2) more at random among the rest."""
    rng: np.random.Generator = np.random.default_rng(SHEET_SEED)
    conf: np.ndarray = meta['conf'].to_numpy(dtype=np.float64)
    out: List[int] = []
    slide: str
    for slide in sorted(set(meta['slide'])):
        rows: np.ndarray = np.nonzero((meta['slide'] == slide).to_numpy())[0]
        rows = rows[np.argsort(conf[rows], kind='stable')]
        low: np.ndarray = rows[:math.ceil(pairs / 2)]
        rest: np.ndarray = rows[math.ceil(pairs / 2):]
        more: np.ndarray = rng.choice(rest, size=min(pairs // 2, len(rest)), replace=False)
        out += [int(i) for i in low] + [int(i) for i in more]
    return out


def listed_kept(log: pd.DataFrame, column: str) -> Dict[str, Dict[str, int]]:
    """A value of `column` -> how many photos were listed and how many kept (the selection's bias)."""
    out: Dict[str, Dict[str, int]] = {}
    value: Any
    rows: pd.DataFrame
    for value, rows in log.groupby(column):
        out[str(value)] = {'listed': int(len(rows)), 'kept': int(rows['kept'].sum())}
    return out


@register(PAIR_SOURCES, 'photo')
class PhotoPairSource:
    """Real photos: kind 'anchor' = the scan drawn on the photo's pixel grid by H^-1 (the target; as an input it is aligned by H: a ceiling), kind 'photo' = the photo as
    it is (its scale and turn unknown). H makes the target only."""

    def __init__(self, cfg: PhotoPairConfig) -> None:
        self.cfg: PhotoPairConfig = cfg

    def build(self, cfgs: Dict[str, CoaeConfig], field_px: int, device: torch.device) -> Dict[str, PairSet]:
        from locascope.training.CoAE.Supply import Probe
        c: PhotoPairConfig = self.cfg
        base: CoaeConfig = next(iter(cfgs.values()))
        require_equal(base, cfgs)
        size: int = c.canvas_px
        tile: int = base.cofig.tile
        listed: List[PhotoRow] = PHOTO_LISTS[c.lister](c)
        by_slide: Dict[str, List[PhotoRow]] = {}
        row: PhotoRow
        for row in listed:
            by_slide.setdefault(row.slide, []).append(row)
        log: List[Dict[str, Any]] = []
        kept: List[Dict[str, Any]] = []
        canvases: List[np.ndarray] = []
        slide: str
        rows: List[PhotoRow]
        for slide, rows in by_slide.items():
            reader: SlideReader = open_slide(slide, rows[0].dataset)
            r: PhotoRow
            for r in rows:
                reason: str
                got: Optional[Tuple[np.ndarray, Dict[str, Any]]]
                reason, got = self.pair_of(r, reader, base.data.blank_sd, tile)
                log.append({'slide': r.slide, 'index': r.index, 'place': r.place, 'device': str(r.extra.get('device', '')),
                            'condition': str(r.extra.get('condition', '')), 'kept': got is not None, 'reason': reason})
                if got is not None:
                    canvases.append(got[0])
                    kept.append(got[1])
            print(f'{c.label}: {slide}: {sum(1 for x in log if x["slide"] == slide and x["kept"])} of {len(rows)} photos kept', flush=True)
        if not kept:
            raise RuntimeError(f'{c.label}: no photo of {len(listed)} listed is kept')
        meta: pd.DataFrame = pd.DataFrame(kept)
        meta['stratum'] = 'photo'
        meta['weight'] = 1.0 / meta.groupby('place')['place'].transform('count')
        cells: List[str] = sorted(set(meta['slide']))
        code: Dict[str, int] = {s: i for i, s in enumerate(cells)}
        cell: torch.Tensor = torch.tensor([code[s] for s in meta['slide']], dtype=torch.int64)
        canv: torch.Tensor = torch.from_numpy(np.stack(canvases))                  # uint8 [P, 2, S, S, 3]
        table: pd.DataFrame = pd.DataFrame(log)
        sheet: List[PhotoKept] = []
        if c.sheet:
            i: int
            for i in sheet_choice(meta, c.sheet):
                m: pd.Series = meta.iloc[i]
                sheet.append(PhotoKept(str(m['slide']), int(m['index']), str(m['place']), float(m['conf']), float(m['ncc']), float(m['s']), float(m['phi']),
                                       int(m['k_raw']), str(m.get('device', '')), canvases[i][1], canvases[i][0]))
        used: set = set(meta['slide'])
        info: Dict[str, Any] = {
            'label': c.label, 'lister': c.lister, 'job': c.job, 'stage1': c.stage1, 'stage2': c.stage2, 'photos': c.photos, 'canvas_px': size, 'min_conf': c.min_conf,
            'truth': c.truth, 'listed': len(listed), 'kept': len(meta), 'places': int(meta['place'].nunique()),
            'reasons': {str(k): int(v) for k, v in table.loc[~table['kept'], 'reason'].value_counts().items()},
            'by_slide': listed_kept(table, 'slide'), 'by_device': listed_kept(table, 'device'), 'by_condition': listed_kept(table, 'condition'),
            'base_mpp': {s.name: s.base_mpp for s in catalog() if s.name in used},
            'photo_px': base.data.photo_px,
            'scan_read': {f'level {int(lv)}, ds {ds:g}': int(n) for (lv, ds), n in meta.groupby(['scan_level', 'scan_ds']).size().items()},
            's_quantiles': {f'{q:g}': float(v) for q, v in zip(S_QUANTILES, np.quantile(meta['s'].to_numpy(dtype=np.float64), S_QUANTILES))}}
        if 'h_origin' in meta:                                     # a list whose H's say where they come from (tile256)
            info['h_from_stage3'] = {'listed': sum(1 for x in listed if str(x.extra['h_origin']).startswith('stage3')),
                                     'kept': int(meta['h_origin'].str.startswith('stage3').sum())}
        out: Dict[str, PairSet] = {}
        tiles: Optional[torch.Tensor] = None
        key: str
        cfg: CoaeConfig
        for key, cfg in cfgs.items():
            t: torch.Tensor
            direct: torch.Tensor
            maps: torch.Tensor
            t, direct, maps = canvas_targets(canv, cfg, field_px, device)
            if tiles is None:
                tiles = t
            probe: Probe = Probe(tiles, ['anchor', 'photo'], cell, cells, direct, maps)
            out[key] = PairSet(c.label, c.stain, probe, meta, ('anchor', 'photo'), tuple(cfg.cofig.signals), info, table, sheet)
        return out

    def pair_of(self, r: PhotoRow, reader: SlideReader, blank_sd: float, tile: int) -> Tuple[str, Optional[Tuple[np.ndarray, Dict[str, Any]]]]:
        """One listed photo -> ('', (uint8 [2, S, S, 3]: the scan on the photo grid, the photo; its meta row)), or (why it is left out, None). The photo's NCC against its
        scan is recorded, not a gate: a stage 3 row is found by its confidence, a tile256 row was gated when the set was built."""
        c: PhotoPairConfig = self.cfg
        size: int = c.canvas_px
        if not r.candidates:
            return 'no H (not found)', None
        bgr: Optional[np.ndarray] = cv2.imread(str(r.path))
        if bgr is None:
            raise RuntimeError(f'{r.path}: the photo does not read')
        real: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h: int = real.shape[0]
        w: int = real.shape[1]
        if min(h, w) < size:
            return 'photo smaller than the canvas', None
        h_l0: np.ndarray
        origin: str
        conf: float
        h_l0, origin, conf = r.candidates[0]
        mid: np.ndarray = h_l0 @ np.array([w / 2.0, h / 2.0, 1.0])
        level: int
        ds: float
        level, ds = scan_read(h_l0, w, h, reader)
        record: ReadRecord = ReadRecord(reader)
        geo: Optional[PhotoGeometry] = photo_geometry(real, h_l0, (float(mid[0] / mid[2]), float(mid[1] / mid[2])), record, level, ds, BOX_MARGIN)
        if geo is None:
            return record.why_none(h_l0, ds), None
        scan: Optional[np.ndarray] = context.QueryContext(pd.Series({'qid': f'{r.slide}|{r.index}', 'level': level}), reader, geo).wsi_image()
        if scan is None:
            return 'scan cover', None
        cy: float
        cx: float
        cy, cx = r.centre_yx or (h / 2.0, w / 2.0)
        y0: int = int(np.clip(round(cy - size / 2), 0, h - size))
        x0: int = int(np.clip(round(cx - size / 2), 0, w - size))
        if not geo.valid[y0:y0 + size, x0:x0 + size].all():
            return 'canvas not covered', None
        pair: np.ndarray = np.stack([scan[y0:y0 + size, x0:x0 + size], real[y0:y0 + size, x0:x0 + size]])        # kind 0 'anchor' = the scan, kind 1 'photo'
        if any(grey_sd(centre(view, tile)) < blank_sd for view in pair):
            return 'blank', None
        meta: Dict[str, Any] = {'slide': r.slide, 'place': r.place, 'index': r.index, 'origin': origin, 'conf': conf, 'ncc': geo.ncc, 'phi': geo.phi,
                                'k_raw': geo.k_raw, 's': geo.s, 'scan_level': level, 'scan_ds': ds, 's0': photo_scale(h_l0, w, h), 'truth': c.truth, **r.extra}
        return '', (pair, meta)
