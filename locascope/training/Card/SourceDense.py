"""The place provider `dense` (M-dense, the design probe; CoAE.Q11): the places of the probe's (slide, rung) cells (`probe_cells`, no real photo),
`DenseConfig.windows` windows a cell (two places each, `pair` apart, a window's places sharing one geometry and one shot a source), and a block of
side x side lattice positions round the cell's median centre as the distractors (every non-blank tile; the cell is the unit). The conditions: the
scan itself; each of `sims` photometrically alone (`twin`) and with the window's drawn geometry (`both`); for `conclusion` the scale, the turn and the
lens of that geometry alone; the fixed scales `CardConfig.scales` and turns `CardConfig.turns` on the `grid_base` shot.

All the conditions are simulated for every place, then the `keep` ones are returned: the simulator's noise comes from a generator of the module, so
simulating a subset would shift the stream and the tiles would no longer be those of the whole set. The heavy CoAE modules are imported where used."""
from __future__ import annotations

import random
import time
import zlib
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from locascope.cli.bench.BenchCommon import ORACLE
from locascope.core.cache.Cache import Address, wsi_stem_of
from locascope.core.config.ConfigIdentity import enc, short_id
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.tiles.TileSampler import TileSampler
from locascope.training.Card.CardConfig import CardConfig, CardRun, DenseConfig
from locascope.training.Card.Contract import STRIDE, TILE, Gallery, Place, Site
from locascope.training.Card.Files import PlacesSpec
from locascope.training.Card.Read import grey_np, tile_at
from locascope.training.Card.Registry import SOURCES, register

HALF: int = STRIDE // 2


@dataclass
class ProbeCell:
    """A (slide, rung) cell of the probe: the slide, its rung, and the centres (px of that rung's level) of the cell's places in the probe's own
    order (the shuffle `Supply.probe_set` takes the first places of)."""
    slide: str
    path: str
    ds: float
    level: int
    centres: List[Tuple[float, float]]
    address: Address              # the cell's `stage2` entry's address (without a job): the probe's draw address, then the simulations, then `stage1=oracle`
    reader: Any = None


def probe_cells(device: torch.device, dense: DenseConfig) -> Tuple[Dict[str, ProbeCell], Any]:
    """The (slide, rung) cells of the CoAE probe (`Supply.probe_set`'s: slides never trained on, rungs ds 1 2 4 8), keyed `<slide>|ds<rung>`, and
    the config of the run directory `dense.probe_config` (the probe's seed, the sources, the photo canvas). A cell's address is the address of the probe
    place draw it is made from (`TileSampler.draw_address`, then the draw's sampler id), `render=` the id of the simulations the card puts on it (the
    probe's settings and `dense`'s sources; no `render` entry is written) and `stage1=oracle`."""
    from locascope.training.CoAE.Config import config_of_dir
    from locascope.training.CoAE.Supply import Supply
    cfg: Any = config_of_dir(dense.probe_config)
    pc: Any = cfg.probe
    val: Any = Supply(replace(cfg, data=replace(cfg.data, dataset=pc.dataset, slides=pc.slides)), 0, 1, device, workers=4, say=print, pool=False)
    render: str = short_id([enc(asdict(pc)), enc(asdict(cfg.data)), enc(asdict(cfg.cofig)), enc(list(dense.sims)), enc(list(dense.conclusion)), dense.grid_base])
    cells: Dict[str, ProbeCell] = {}
    si: int
    ds: float
    for (si, ds), members in zip(val.cell_keys, val.cells):
        if ds not in pc.rungs:
            continue
        name: str = val.names[si]
        idx: List[int] = list(members)
        random.Random(zlib.crc32(f'{pc.seed}|probe|{name}|{ds:g}'.encode())).shuffle(idx)
        address: Address = TileSampler.draw_address(cfg.data.draw_cache, wsi_stem_of(val.paths[si]),
                                                    val.draw_mask_cfg, val.draw_plan).at(draw=val.draw_sampler.identity_id(), render=render, stage1=ORACLE)
        cells[f'{name}|ds{ds:g}'] = ProbeCell(name, val.paths[si], float(ds), int(val.places[idx[0]].level),
                                              [(val.places[i].cy / ds, val.places[i].cx / ds) for i in idx], address)
    val.close()
    return cells, cfg


def all_conditions(cfg: DenseConfig, card: CardConfig) -> Tuple[str, ...]:
    """Every condition the source simulates, in order: scan, the twins, the boths, scale / turn / lens of the conclusion sources, the fixed scales and turns."""
    return (('scan',) + tuple(f'twin:{s}' for s in cfg.sims) + tuple(f'both:{s}' for s in cfg.sims)
            + tuple(f'{k}:{s}' for s in cfg.conclusion for k in ('scale', 'turn', 'lens'))
            + tuple(f'x{f:.2f}' for f in card.scales) + tuple(f'r{d:+d}' for d in card.turns))


@register(SOURCES, 'dense')
class DenseSource:
    """The card's simulated queries; a 'slide' here is a cell, `<slide>|ds<rung>`."""
    name: str = 'dense'
    unit_kind: str = 'cell'

    def __init__(self, device: torch.device, run: CardRun) -> None:
        from locascope.training.CoAE.Sims import probe_labs, read_px
        self.cfg: DenseConfig = run.dense
        self.card_cfg: CardConfig = run.card
        cells: Dict[str, ProbeCell]
        pcfg: Any
        cells, pcfg = probe_cells(device, run.dense)
        self.conditions: Tuple[str, ...] = all_conditions(run.dense, run.card) if run.dense.keep is None else run.dense.keep
        self.spec: PlacesSpec = PlacesSpec(source='dense', samples='', card=run.card, dense=run.dense)
        self.cells: Dict[str, ProbeCell] = cells
        self.device: torch.device = device
        self.labs: Dict[str, Any] = probe_labs(tuple(pcfg.probe.ood))
        self.photo_px: int = int(pcfg.data.photo_px)
        self.read_side: int = int(read_px(pcfg.data, self.photo_px))     # the reference square a place is read as (the training's)
        self.tile: int = int(pcfg.cofig.tile)
        self.seed: int = int(pcfg.probe.seed)
        self.plan: Dict[Tuple[str, ...], Tuple[Any, Dict[str, Any]]] = {}   # place key -> (the window's geometry, its shot a source)
        self.block: Optional[Gallery] = None                             # the current cell's gallery only
        self.index: Dict[Tuple[int, int], int] = {}                      # lattice position (row, column) of the block -> its row in the gallery
        self.checked: Set[str] = set()                                   # the cells whose scan tile was held against the slide

    def slides(self) -> List[str]:
        return list(self.cells)

    def skip(self, slide: str) -> None:
        return None                                                      # a cell's draws are seeded by the cell: nothing flows from one cell to the next

    def site(self, slide: str) -> Site:
        """The cell's address (the probe's draw, the simulations, `stage1=oracle`) and its part, `ds<rung>`."""
        cell: ProbeCell = self.cells[slide]
        return Site(cell.address, f'ds{cell.ds:g}', cell.path)

    def upstream(self, slide: str) -> Dict[str, str]:
        return {}                                                        # everything the cell's places come from is in its address

    def shot(self, place: Place, row: int) -> int:
        return row

    def reader_of(self, cell: ProbeCell) -> Any:
        if cell.reader is None:
            cell.reader = SlideReader(SafeSlide(cell.path))
        return cell.reader

    def read(self, slide: str, cy: float, cx: float) -> Optional[np.ndarray]:
        cell: ProbeCell = self.cells[slide]
        return tile_at(self.reader_of(cell), cell.level, cell.ds, cy, cx)

    def gallery(self, place: Place) -> Gallery:
        return self.gallery_of(place.slide)

    def gallery_of(self, cell_name: str) -> Gallery:
        """The block: side x side lattice positions (every STRIDE px) centred on the median of the cell's centres, every non-blank tile kept,
        row-major, weighted to `CardConfig.nref` distractors a query."""
        if self.block is not None and self.block.key == cell_name:
            return self.block
        side: int = self.cfg.side
        t0: float = time.time()
        cell: ProbeCell = self.cells[cell_name]
        reader: Any = self.reader_of(cell)
        top: int = int(round(float(np.median([c[0] for c in cell.centres])) - (TILE - 1) / 2)) - (side // 2) * STRIDE
        left: int = int(round(float(np.median([c[1] for c in cell.centres])) - (TILE - 1) / 2)) - (side // 2) * STRIDE
        width: int = (side - 1) * STRIDE + TILE
        tiles: List[np.ndarray] = []
        centres: List[Tuple[float, float]] = []
        gsd: List[float] = []
        index: Dict[Tuple[int, int], int] = {}
        j: int
        for j in range(side):
            y: int = top + j * STRIDE
            strip: Optional[np.ndarray] = reader.read(int(round(left * cell.ds)), int(round(y * cell.ds)), ReadSpec(width, TILE), cell.ds, level=cell.level)
            if strip is None:
                continue
            grey: np.ndarray = grey_np(strip)
            i: int
            for i in range(side):
                sd: float = float(grey[:, i * STRIDE:i * STRIDE + TILE].std())
                if sd >= self.card_cfg.blank_sd:
                    index[(j, i)] = len(tiles)
                    tiles.append(np.ascontiguousarray(strip[:, i * STRIDE:i * STRIDE + TILE]))
                    centres.append((y + (TILE - 1) / 2, left + i * STRIDE + (TILE - 1) / 2))
                    gsd.append(sd)
        if not tiles:
            raise RuntimeError(f'dense {cell_name}: no non-blank lattice tile in the block')
        weight: float = self.card_cfg.nref / (4.0 * len(tiles))
        print(f'dense {cell_name}: {len(tiles)} of {side * side} lattice tiles kept, weight {weight:.3g}, {time.time() - t0:.0f} s', flush=True)
        self.index = index
        self.block = Gallery(cell_name, np.stack(tiles), np.array(centres, dtype=np.float64), np.array(gsd, dtype=np.float32), weight,
                             top + (TILE - 1) / 2, left + (TILE - 1) / 2)
        return self.block

    def places(self, slide: str) -> List[Place]:
        """`windows` windows of the cell, each two places: the cell's centres in the probe's own shuffled order, each moved off the lattice by a
        seeded offset within +-HALF (the centre k + 0.5: `tile_at` reads a whole top-left), taken when its neighbourhood and its largest ring lie
        in the block, its nearest lattice tile is in the gallery, and it is `apart` from the windows taken. A window draws its geometry
        (`LEVELS['large']`), then a shot a source in `sims`' order. A cell with fewer than `min` windows is left out."""
        from locascope.training.CoAE.Config import LEVELS
        from locascope.training.CoAE.Sims import draw_geometry, draw_shot
        cfg: DenseConfig = self.cfg
        cell: ProbeCell = self.cells[slide]
        g: Gallery = self.gallery_of(slide)
        reach: int = self.card_cfg.radii[-1]
        near: int = self.card_cfg.near
        last: float = (cfg.side - 1) * STRIDE

        def fits(c: Tuple[float, float]) -> bool:
            j: int = int(round((c[0] - g.y0) / STRIDE))
            i: int = int(round((c[1] - g.x0) / STRIDE))
            inside: bool = near <= j <= cfg.side - 1 - near and near <= i <= cfg.side - 1 - near
            ring: bool = g.y0 <= c[0] - reach and c[0] + reach <= g.y0 + last and g.x0 <= c[1] - reach and c[1] + reach <= g.x0 + last
            return inside and ring and (j, i) in self.index

        out: List[Place] = []
        picked: List[Tuple[float, float]] = []
        j0: int
        cy: float
        cx: float
        for j0, (cy, cx) in enumerate(cell.centres):
            if len(picked) >= cfg.windows:
                break
            rng: random.Random = random.Random(zlib.crc32(f'{self.seed}|card|{cell.slide}|{cell.ds:g}|{j0}'.encode()) & 0x7fffffff)
            a: Tuple[float, float] = (float(np.floor(cy + rng.uniform(-HALF, HALF))) + 0.5, float(np.floor(cx + rng.uniform(-HALF, HALF))) + 0.5)
            b: Tuple[float, float] = (a[0] + cfg.pair[0], a[1] + cfg.pair[1])
            if not (fits(a) and fits(b)):
                continue
            if any(max(abs(a[0] - p[0]), abs(a[1] - p[1])) < cfg.apart for p in picked):
                continue
            geo: Any = draw_geometry(rng, LEVELS['large'])
            shots: Dict[str, Any] = {s: draw_shot(self.labs[s], rng) for s in cfg.sims}
            picked.append(a)
            w: int = len(picked) - 1
            tag: str
            c: Tuple[float, float]
            for tag, c in (('a', a), ('b', b)):
                place: Place = Place((cell.slide, f'ds{cell.ds:g}.w{w:03d}', tag), slide, c[0], c[1], f'{slide}|w{w:03d}', slide)
                self.plan[place.key] = (geo, shots)
                out.append(place)
        if len(picked) < cfg.min:
            print(f'dense {slide}: {len(picked)} of {cfg.windows} windows, left out', flush=True)
            return []
        return out

    def queries(self, place: Place) -> Dict[str, Tuple[np.ndarray, float]]:
        """The place's conditions: the reference square round it (the training's read), framed by each condition's geometry on the GPU and
        simulated with its shot (`GpuSims.frames`, `GpuSims.simulate`), the centre tile cut. The shift is always 0: the lattice phase belongs
        to the place. The tile is returned with its magnification (the geometry's scale). Every condition is simulated, the `keep` ones returned."""
        from locascope.training.CoAE import GpuSims
        from locascope.training.CoAE.Sims import Geometry
        cfg: DenseConfig = self.cfg
        geo: Any
        shots: Dict[str, Any]
        geo, shots = self.plan[place.key]
        base: Any = shots[cfg.grid_base]
        g0: Geometry = Geometry()
        spec: Dict[str, Tuple[Geometry, Optional[Any]]] = {'scan': (g0, None)}
        s: str
        for s in cfg.sims:
            spec[f'twin:{s}'] = (g0, shots[s])
            spec[f'both:{s}'] = (Geometry(scale=geo.scale, turn=geo.turn, k1=geo.k1), shots[s])
        for s in cfg.conclusion:
            spec[f'scale:{s}'] = (Geometry(scale=geo.scale), shots[s])
            spec[f'turn:{s}'] = (Geometry(turn=geo.turn), shots[s])
            spec[f'lens:{s}'] = (Geometry(k1=geo.k1), shots[s])
        f: float
        for f in self.card_cfg.scales:
            spec[f'x{f:.2f}'] = (Geometry(scale=f), base)
        d: int
        for d in self.card_cfg.turns:
            spec[f'r{d:+d}'] = (Geometry(turn=float(d)), base)
        cell: ProbeCell = self.cells[place.slide]
        off: int = (self.read_side - self.tile) // 2                      # the scan tile sits in the middle of the reference square
        ref: Optional[np.ndarray] = self.reader_of(cell).read(
            int(round((place.cx - (TILE - 1) / 2) * cell.ds)) - off * int(round(cell.ds)), int(round((place.cy - (TILE - 1) / 2) * cell.ds)) - off * int(round(cell.ds)),
            ReadSpec(self.read_side, self.read_side), cell.ds, level=cell.level)
        if ref is None:
            raise RuntimeError(f'dense {place.key}: the reference square does not read')
        names: List[str] = list(spec)
        canv: torch.Tensor = GpuSims.frames(torch.from_numpy(ref[None]).to(self.device), [0] * len(names), [spec[n][0] for n in names], self.photo_px)
        sim: List[int] = [i for i, n in enumerate(names) if spec[n][1] is not None]
        at: torch.Tensor = torch.tensor(sim, device=self.device)
        canv[at] = GpuSims.simulate(canv[at], [spec[names[i]][1] for i in sim])
        a0: int = self.photo_px // 2 - self.tile // 2
        cut: np.ndarray = canv[:, a0:a0 + self.tile, a0:a0 + self.tile].cpu().numpy()
        if place.slide not in self.checked:
            direct: Optional[np.ndarray] = tile_at(self.reader_of(cell), cell.level, cell.ds, place.cy, place.cx)
            if direct is None or not np.array_equal(direct, cut[0]):
                raise RuntimeError(f'dense {place.slide}: the scan condition is not the tile the slide gives at the place (the reference read is off)')
            self.checked.add(place.slide)
            print(f'dense {place.slide}: the scan condition is the slide tile at the place (coordinates checked)', flush=True)
        every: Dict[str, Tuple[np.ndarray, float]] = {n: (np.ascontiguousarray(cut[i]), float(spec[n][0].scale)) for i, n in enumerate(names)}
        return {n: every[n] for n in self.conditions}
