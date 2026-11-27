'''Where a synthetic photo stands on its slide, and the scan's own pixels there: what the masked reconstruction needs beyond the retriever's own.

`ScanGeometry` is the `also` of `Visits.fov_stream` (called on each FoV that is kept), and makes, for the photo turned upright (`np.rot90(photo, k)`,
the turn stage 2 finds; the tiles of its grid are cut from the top-left, whole):

    q_centre_l0   [rows, cols, 2]   the level-0 point each tile's centre stands for (`Render.output_to_level0`, the photo's full angle and scale)
    q_side_l0     float             a tile's side in level-0 px
    q_scan_grey   [H', W'] uint8    the SAME place and the SAME geometry with no photometric gap (`DomainGapConfig.photometric` False), grey, turned
    q_scan_rgb    [H', W', 3] uint8 the same twin photo in colour, turned
    source        str               the name of the FoV recipe

The twin of a photo is the photo's own read developed a second time with `photometric` False (`FovSupply.photo_pair`, `pipeline.simulate_pair`):
one read, one draw of the parameters, so the twin has the same angle, scale and stage shift by construction. `scan_canvases` cuts the canvas of each tile
(a tile and its `taper` round it, the reflect-padded edge where the photo ends) for `CoFigure.place_moments`; `overlap_target` is how much of
each query tile lies on each tile of a window of the slide.
'''
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from locascope.cli.bench.BenchCommon import turned_to_photo
from locascope.core.query_sim.FovSupply import FovSupply
from locascope.core.query_sim.camera import Render
from locascope.training.CoAE.Sims import GREY_WEIGHTS
from locascope.training.WinEmbed.Visits import Placer

#: the tile stage 2 cuts the photo into (px)
TILE: int = 256
#: a query tile must lie at least this share on the window of the slide for its row of the overlap target to count
MIN_COVER: float = 0.25


def turned_grey(img: np.ndarray, k: int) -> np.ndarray:
    '''`[H', W']` uint8: `img` (an RGB photo) as grey (`Sims.GREY_WEIGHTS`), turned by `np.rot90(., k)`.'''
    grey: np.ndarray = img.astype(np.float32) @ np.array(GREY_WEIGHTS, dtype=np.float32)
    return np.ascontiguousarray(np.rot90(np.clip(np.rint(grey), 0, 255).astype(np.uint8), k))


def turned_rgb(img: np.ndarray, k: int) -> np.ndarray:
    '''`[H', W', 3]` uint8: `img` (an RGB photo) turned by `np.rot90(., k)`, contiguous.'''
    return np.ascontiguousarray(np.rot90(img, k))


#: what a consumer may ask `ScanGeometry` to keep of the twin photo: key of `FovResult.extra` -> (the twin RGB photo, k) -> the array kept
SCANS: Dict[str, Callable[[np.ndarray, int], np.ndarray]] = {'q_scan_grey': turned_grey, 'q_scan_rgb': turned_rgb}


def scan_canvases(grey: np.ndarray, rows: int, cols: int, tile: int, canvas_px: int) -> np.ndarray:
    '''`[rows * cols, S, S]` uint8 (S = `canvas_px`), row-major: the canvas of tile (r, c) of the `grey` image, centred on the tile, the image
    reflect-padded by `(S - tile) / 2` where it ends.'''
    if (canvas_px - tile) % 2 != 0:
        raise ValueError(f'a {canvas_px} px canvas cannot be centred on a {tile} px tile')
    pad: int = (canvas_px - tile) // 2
    padded: np.ndarray = np.pad(grey, pad, mode='reflect')
    out: np.ndarray = np.empty((rows * cols, canvas_px, canvas_px), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            out[r * cols + c] = padded[r * tile:r * tile + canvas_px, c * tile:c * tile + canvas_px]
    return out


def overlap_target(q_centre: torch.Tensor, q_side: float, r_origin: torch.Tensor, r_side: float
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    '''`(share [n, m], valid [n])`. Query tile i is the square of side `q_side` centred on `q_centre[i]`, window tile j the square of side `r_side`
    whose top-left is `r_origin[j]` (level-0 px, axis-aligned: the angle jitter of 3 degrees, the lens and the stage shift are left out). `share[i]`
    is the area of the overlap of tile i with each window tile over their sum, so a row adds to 1; `valid[i]` says at least `MIN_COVER` of tile i lies on
    the window.'''
    half: float = q_side / 2.0
    qx0: torch.Tensor = (q_centre[:, 0] - half)[:, None]
    qy0: torch.Tensor = (q_centre[:, 1] - half)[:, None]
    rx0: torch.Tensor = r_origin[None, :, 0]
    ry0: torch.Tensor = r_origin[None, :, 1]
    ox: torch.Tensor = (torch.minimum(qx0 + q_side, rx0 + r_side) - torch.maximum(qx0, rx0)).clamp_min(0.0)
    oy: torch.Tensor = (torch.minimum(qy0 + q_side, ry0 + r_side) - torch.maximum(qy0, ry0)).clamp_min(0.0)
    area: torch.Tensor = ox * oy
    total: torch.Tensor = area.sum(dim=1)
    valid: torch.Tensor = total >= MIN_COVER * q_side * q_side
    return area / total.clamp_min(1e-12)[:, None], valid


class SubTileJitter:
    '''A `Visits.Placer`: the FoV moved by (dx, dy), each uniform over the level-0 px of ONE tile of the level it is searched at, so that the photo's
    tile grid stands at every sub-tile phase of the slide's lattices with equal chance. When the moved reserve does not fit it is tried one tile back
    on x, on y, on both (the same phase); when none fits the FoV stays where it was (counted in `kept`).'''

    def __init__(self, tile: int = TILE) -> None:
        self.tile: int = int(tile)
        self.moved: int = 0
        self.kept: int = 0

    def __call__(self, supply: FovSupply, meta: Any, rng: np.random.Generator) -> Any:
        t: int = int(round(self.tile * float(meta.ds)))                 # a tile's side in level-0 px
        dx: int = int(rng.integers(0, t))
        dy: int = int(rng.integers(0, t))
        for ox, oy in ((0, 0), (-t, 0), (0, -t), (-t, -t)):
            out: Optional[Any] = supply.shifted(meta, dx + ox, dy + oy)
            if out is not None:
                self.moved += 1
                return out
        self.kept += 1
        return meta

    def line(self) -> str:
        '''What the epoch did, for the log.'''
        return f'placed: moved {self.moved} kept {self.kept}'


#: placer name -> a factory of the `Visits.Placer` (None: the FoV stays on the lattice, as `WinEmbed` trains)
PLACERS: Dict[str, Callable[[], Optional[Placer]]] = {'lattice': lambda: None, 'subtile': SubTileJitter}


class Coverage:
    '''Histograms (`BINS` bins) over the FoVs of an epoch: the sub-tile phase on x and on y of the query grid against the window of the slide
    (frac((q_x0 - r_x0) / r_side) of tile (0, 0)), and the largest share of each covered query tile (`overlap.max(dim=1)`, bins on [0, 1]).'''
    BINS: int = 10

    def __init__(self) -> None:
        self.phase_x: np.ndarray = np.zeros(self.BINS, dtype=np.int64)
        self.phase_y: np.ndarray = np.zeros(self.BINS, dtype=np.int64)
        self.top_share: np.ndarray = np.zeros(self.BINS, dtype=np.int64)
        self.n: int = 0

    def _bin(self, value: np.ndarray) -> np.ndarray:
        return np.clip(np.floor(value * self.BINS).astype(np.int64), 0, self.BINS - 1)

    def add(self, q_centre: torch.Tensor, q_side: float, r_origin: torch.Tensor, r_side: float, overlap: torch.Tensor, covered: torch.Tensor) -> None:
        '''One FoV: `q_centre` `[n, 2]` and `r_origin` `[m, 2]` (level-0 px, tile (0, 0) first), `overlap` `[n, m]`, `covered` `[n]`.'''
        px: float = ((float(q_centre[0, 0]) - q_side / 2.0 - float(r_origin[0, 0])) / r_side) % 1.0
        py: float = ((float(q_centre[0, 1]) - q_side / 2.0 - float(r_origin[0, 1])) / r_side) % 1.0
        self.phase_x += np.bincount(self._bin(np.array([px])), minlength=self.BINS)
        self.phase_y += np.bincount(self._bin(np.array([py])), minlength=self.BINS)
        if bool(covered.any()):
            top: np.ndarray = overlap.max(dim=1).values[covered].detach().cpu().numpy().astype(np.float64)
            self.top_share += np.bincount(self._bin(top), minlength=self.BINS)
        self.n += 1

    def line(self) -> str:
        '''`coverage: phase-x [% x 10]  phase-y [% x 10]  top-share [% x 10]  n <FoVs>`.'''
        def pct(h: np.ndarray) -> str:
            total: int = max(int(h.sum()), 1)
            return '[' + ' '.join(f'{100.0 * float(v) / total:.0f}' for v in h) + ']'
        return f'coverage: phase-x {pct(self.phase_x)}  phase-y {pct(self.phase_y)}  top-share {pct(self.top_share)}  n {self.n}'

    def reset(self) -> None:
        self.phase_x[:] = 0
        self.phase_y[:] = 0
        self.top_share[:] = 0
        self.n = 0


class ScanGeometry:
    '''The `also` of `Visits.fov_stream` (see the module docstring), for the FoV recipe called `source`. It is called on a pool thread with the
    photo and its twin (`FovSupply.photo_pair`: the same read, the same drawn parameters, no photometric gap), and keeps nothing between calls.'''

    def __init__(self, source: str, scans: Sequence[str] = ('q_scan_grey',)) -> None:
        self.source: str = source
        self.scans: Tuple[str, ...] = tuple(scans)                      # keys of `SCANS`, each of them kept in the result
        for key in self.scans:
            if key not in SCANS:
                raise KeyError(f'scan {key!r}: not one of {sorted(SCANS)}')

    def __call__(self, supply: Any, meta: Any, params: Dict[str, Any], img: np.ndarray, truth: Any,
                 twin: Optional[np.ndarray]) -> Dict[str, Any]:
        k: int = int(truth.rot) // 90
        height: int = int(img.shape[0])
        width: int = int(img.shape[1])
        rows: int
        cols: int
        rows, cols = (height // TILE, width // TILE) if k % 2 == 0 else (width // TILE, height // TILE)
        cam: Render = supply.camera_for(meta.ds)
        x0: int = int(meta.fov_rect[0])
        y0: int = int(meta.fov_rect[1])
        angle: float = float(params['rot_deg']) + float(params.get('angle_jitter', 0.0))
        centre: np.ndarray = np.zeros((rows, cols, 2), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                u, v = turned_to_photo(k, c * TILE + TILE / 2.0, r * TILE + TILE / 2.0, width, height)
                centre[r, c] = cam.output_to_level0(x0, y0, u, v, rot_deg=angle, scale=float(params['scale']))
        side: float = TILE * (cam.rect_w_l0 / cam.output_w) / float(params['scale'])
        out: Dict[str, Any] = {'q_centre_l0': centre, 'q_side_l0': float(side), 'source': self.source}
        if self.scans:
            if twin is None:
                raise ValueError(f'{meta.slide}: ScanGeometry keeps scans of the twin photo and was given none')
            if twin.dtype != np.uint8 or twin.shape != img.shape:
                raise ValueError(f'{meta.slide}: the twin photo is {twin.dtype} {twin.shape}, the photo {img.dtype} {img.shape}')
            for key in self.scans:
                out[key] = SCANS[key](twin, k)
        return out
