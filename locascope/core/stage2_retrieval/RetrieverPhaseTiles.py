"""PhaseTiles: a first-phase retriever -- the photo's tiles matched to the level as LOCAL PHASE MAPS, each tile free to move. The map is a
`MAPS` provider (`localphase`, `congruency`, `grey`: closed form, no encoder, no weights; `grey` is the grey image itself, pooled on
cells: the control of the phase maps).

    r   = RetrieverPhaseTiles(PHASETILES_RECIPES['localphase'], device).build(wsi, mask)
    out = r.retrieve(est_mpp_result, shot_img)

The search itself (the level the stage routes to, the tiles' moves, the window score, the lattice read, the list) is
`RetrieverSlidingWinSimRot.SlideSearch`; what is here is the map (`PixelMap`, a `BlockMapProvider`). Every step is a fixed transform, every
number of it a field of the config:

  1. the level stage 1 routes to (`SlideLevels.route`: or the nearest finer one that holds the query);
  2. each tissue region of it, its box grown by the photo's short side, rounded up to whole tiles (`expand_edge`; so a window whose centre is in the box is whole inside the map),
     read and made a map by the `rep`'s provider. `phase_map` (the signals themselves: `monogenic_signals`, batched, also what the
     CoAE's Co-figure reads): grey, mean off, a Tukey taper, FFT, log-Gabor bands at `freqs`
     (cycles per 256 px) with their Riesz pair, back to space, each pixel's vector made unit (the contrast dropped, the phase kept:
     `localphase`), or the phase congruency of `pc_scales` (`congruency`); averaged on `cell` px cells. Made once a level and kept;
  3. the query, as it is (no scale is tried), at every rotation the level fits: tiles of `query_tile` px every `tile_stride` px, the
     grid centred on the photo, each made the same map by the provider;
  4. each tile against the region map, the provider's own correlation at every place (multi-channel ZNCC by FFT), then the best within
     +-`pool_px` px of each place: a tile may move that far from where a window puts it (what absorbs the scale and the turn the query has
     against the level);
  5. a window's score = the mean over the tiles of that best, the window placed by its centre (the photo's own size, unscaled);
  6. every window of the slide's lattices (`main`, `offset`: the windows every retriever lists, the query's tile grid) takes the best
     window score within half a tile of its centre, and the shift to it (`PooledCandidate.shift`: the window moved off its lattice by
     that many level px); the list is `top_candidates`' (the best `raw_topk`, `min_sep_tiles` apart a rotation).

The windows are the lattice windows every stage-2 method lists, so stage 3 reads them as any other; a window's shift places it where
the tiles found it. The analysis behind it: ExpA1Full, WinEmbedGapReport.md."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.config.ConfigIdentity import register
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.stage1_estimation.StageInterface import EstMppResult
from locascope.core.backbones.TileEncoder import CellGeometry
from locascope.core.stage2_retrieval.Retriever import RetrievalOutput, Retriever, RetrieverConfig
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import (BlockMapCells, BlockMapProvider, SearchLayout, SlideSearch, box_sum)
from locascope.core.stage2_retrieval.StageInterface import CandidateSet


# ══════════════════════════════════════════════════════════════════════════════
#  the maps a retriever can search: the registry
# ══════════════════════════════════════════════════════════════════════════════

#: `rep` -> the class that builds its provider; declared BEFORE the config class (which checks `rep` against it)
MAPS: Dict[str, Callable[['RetrieverPhaseTilesConfig', torch.device], BlockMapProvider]] = {}


def register_map(name: str) -> Callable[[type], type]:
    """Class decorator: `MAPS[name]` = the class."""
    def add(cls: type) -> type:
        MAPS[name] = cls                                  # type: ignore[assignment]
        return cls
    return add


@register('retriever_phasetiles')
@dataclass(frozen=True)
class RetrieverPhaseTilesConfig(RetrieverConfig):
    """The map (`rep`, a key of `MAPS`; its bands `freqs` or `pc_scales`, `lg_sigma`, the taper `taper_px`; `cell`), the query's tiles
    (`query_tile` every `tile_stride`), how far a tile may move (`pool_px`), whether each region's box is grown on every side by the photo's short side,
    rounded up to whole tiles, before the map and the search (`expand_edge`; for every window centred in the box to be scored that must be at
    least half the query's long side plus `pool_px`, checked per photo), the region blocks the maps are made and searched in (`block_px`, memory
    only: not identity), the GPU memory the blocks' spectra may be kept in (`spec_cache_gb`, memory only: not identity), the slide's lattices (`tile_size`, `overlap`) and the list (`raw_topk`, `min_sep_tiles`). Lists of values are
    tuples: `freqs=(8.0, 24.0)`."""
    rep:           str                 = 'localphase'
    freqs:         Tuple[float, ...]   = (8.0, 24.0)
    pc_scales:     Tuple[float, ...]   = (4.0, 8.0, 16.0, 32.0)
    lg_sigma:      float               = 0.55
    cell:          int                 = 8
    taper_px:      int                 = 32
    query_tile:    int                 = 256
    tile_stride:   int                 = 384
    pool_px:       int                 = 96
    expand_edge:   bool                = False
    tile_size:     int                 = 256
    overlap:       bool                = True
    raw_topk:      int                 = 1000
    min_sep_tiles: float               = 1.0
    block_px:      int                 = 4096
    spec_cache_gb: float               = 64.0

    BASELINE = {'rep': 'localphase', 'freqs': (8.0, 24.0), 'pc_scales': (4.0, 8.0, 16.0, 32.0), 'lg_sigma': 0.55, 'cell': 8,
                'taper_px': 32, 'query_tile': 256, 'tile_stride': 384, 'pool_px': 96, 'expand_edge': False, 'tile_size': 256, 'overlap': True,
                'raw_topk': 1000, 'min_sep_tiles': 1.0}
    NOT_IDENTITY = ('block_px', 'spec_cache_gb')
    VERSION = 1

    @property
    def arm_op(self) -> str:
        """The arm's operation: the `rep` (what the arm writes after `+`)."""
        return self.rep

    def __post_init__(self) -> None:
        if self.rep not in MAPS:
            raise ValueError(f'rep must be one of {tuple(MAPS)}, got {self.rep!r}')
        if self.cell < 1 or self.query_tile % self.cell or self.pool_px % self.cell or self.tile_size % (2 * self.cell):
            raise ValueError('cell must divide query_tile, pool_px and half of tile_size')
        if self.raw_topk < 1 or self.block_px < 4 * self.query_tile:
            raise ValueError('raw_topk >= 1 and block_px >= 4 query tiles')
        if self.spec_cache_gb < 0:
            raise ValueError('spec_cache_gb must be >= 0')

    def geometry(self) -> CellGeometry:
        """The map's cells as the search reads them: `cell` px, a query tile `query_tile // cell` of them, one sheet, the plain ZNCC (no unit norm)."""
        return CellGeometry('block-map', self.cell, self.query_tile // self.cell, (0,), 'zncc')

    def layout(self) -> SearchLayout:
        """How the search lays the query and the regions on the map: the config's own fields."""
        return SearchLayout(query_stride=self.tile_stride, expand_edge=self.expand_edge, read_px=self.block_px, block_px=self.block_px,
                            cache_gb=self.spec_cache_gb)



# ══════════════════════════════════════════════════════════════════════════════
#  the map
# ══════════════════════════════════════════════════════════════════════════════

def _taper(n: int, ramp: int, device: torch.device) -> torch.Tensor:
    m: int = min(int(ramp), n // 2)
    w: torch.Tensor = torch.ones(n, device=device)
    if m > 0:
        r: torch.Tensor = 0.5 * (1.0 - torch.cos(np.pi * (torch.arange(m, device=device) + 0.5) / m))
        w[:m] = r
        w[n - m:] = r.flip(0)
    return w


def _local_mean(x: torch.Tensor, size: int) -> torch.Tensor:
    """The mean of x [1, H, W] over the size x size px round each pixel (edges replicated)."""
    _, h, w = x.shape
    p: int = size // 2
    xp: torch.Tensor = TF.pad(x[None], (p, p, p, p), mode='replicate')[0].double()
    return (box_sum(xp, size, size)[:, :h, :w] / (size * size)).float()


def windowed_spectrum(grey: torch.Tensor, taper_px: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The spectrum of grey images [B, H, W] (float, 0-255), mean off and a Tukey taper of `taper_px`: (f [B, H, W] complex, fy and fx
    [H, W] the frequency of each bin in cycles per 256 px, r [H, W] their radius clamped at 1e-6). THE one place the images are
    prepared for the bands."""
    _, h, w = grey.shape
    dev: torch.device = grey.device
    d: torch.Tensor = (grey - grey.mean(dim=(1, 2), keepdim=True)) * _taper(h, taper_px, dev)[None, :, None] * _taper(w, taper_px, dev)[None, None, :]
    f: torch.Tensor = torch.fft.fft2(d)
    fy: torch.Tensor = (torch.fft.fftfreq(h, device=dev) * 256.0)[:, None].expand(h, w)
    fx: torch.Tensor = (torch.fft.fftfreq(w, device=dev) * 256.0)[None, :].expand(h, w)
    r: torch.Tensor = torch.hypot(fy, fx).clamp(min=1e-6)
    return f, fy, fx, r


def monogenic_signals(grey: torch.Tensor, signals: Sequence[str], freqs: Sequence[float], pc_scales: Sequence[float],
                      lg_sigma: float, taper_px: int) -> Dict[str, torch.Tensor]:
    """THE local-phase signals of grey images [B, H, W] (float, 0-255; the dtype is the caller's) at every pixel: {signal: [B, C, H, W]}
    for each of `signals` (`localphase`: [B, 3 * len(freqs), H, W], the unit monogenic vector [even, odd x, odd y] of each of `freqs`;
    `congruency`: [B, 3, H, W], [pc, pc cos 2t, pc sin 2t] over `pc_scales`). Frequencies are in cycles per 256 px; the bands are
    log-Gabor of width `lg_sigma`. A batch of one is the single image: `_local_mean` takes the first axis as channels, whatever its size."""
    f, fy, fx, r = windowed_spectrum(grey, taper_px)
    b, h, w = grey.shape
    dev: torch.device = grey.device

    def mono(f0: float) -> torch.Tensor:                                     # [B, 3, H, W]: even, odd x, odd y
        lg: torch.Tensor = torch.exp(-torch.log(r / f0) ** 2 / (2 * np.log(lg_sigma) ** 2))
        lg[0, 0] = 0.0
        fg: torch.Tensor = f * lg
        return torch.stack([torch.fft.ifft2(fg).real, torch.fft.ifft2(fg * (1j * fx / r)).real, torch.fft.ifft2(fg * (1j * fy / r)).real], 1)

    out: Dict[str, torch.Tensor] = {}
    if 'localphase' in signals:
        parts: List[torch.Tensor] = []
        for f0 in freqs:
            m: torch.Tensor = mono(float(f0))
            parts.append(m / m.norm(dim=1, keepdim=True).clamp(min=1e-6))
        out['localphase'] = torch.cat(parts, 1)
    if 'congruency' in signals:
        acc: torch.Tensor = torch.zeros(b, 3, h, w, device=dev)
        amp_sum: torch.Tensor = torch.zeros(b, h, w, device=dev)
        for f0 in pc_scales:
            m = mono(float(f0))
            acc += m
            amp_sum += m.norm(dim=1)
        energy: torch.Tensor = acc.norm(dim=1)
        pc: torch.Tensor = (energy - 0.05 * _local_mean(amp_sum, 256)).clamp(min=0) / (amp_sum + 1e-6)
        theta: torch.Tensor = torch.atan2(acc[:, 2], acc[:, 1])
        out['congruency'] = torch.stack([pc, pc * torch.cos(2 * theta), pc * torch.sin(2 * theta)], 1)
    return out


def _monogenic_of(grey: torch.Tensor, cfg: RetrieverPhaseTilesConfig) -> torch.Tensor:
    """The `cfg.rep` signal of `monogenic_signals` for a grey image [H, W]: [C, H, W]."""
    return monogenic_signals(grey[None], (cfg.rep,), cfg.freqs, cfg.pc_scales, cfg.lg_sigma, cfg.taper_px)[cfg.rep][0]


#: rep -> the map at pixel resolution [C, H, W] of a grey image [H, W] (float 0-255); `phase_map` pools it on `cell` px cells
PIXEL_SIGNALS: Dict[str, Callable[[torch.Tensor, RetrieverPhaseTilesConfig], torch.Tensor]] = {
    'localphase': _monogenic_of,
    'congruency': _monogenic_of,
    'grey': lambda grey, cfg: grey[None],
}


def phase_map(grey: torch.Tensor, cfg: RetrieverPhaseTilesConfig) -> torch.Tensor:
    """The map of a grey image [H, W] (float, 0-255): [C, H // cell, W // cell]; the pixel map is the `rep`'s entry of `PIXEL_SIGNALS`.
    Frequencies are in cycles per 256 px."""
    h, w = grey.shape
    out: torch.Tensor = PIXEL_SIGNALS[cfg.rep](grey, cfg)
    hc, wc = h // cfg.cell, w // cfg.cell
    return TF.avg_pool2d(out[None, :, :hc * cfg.cell, :wc * cfg.cell], cfg.cell)[0]


@dataclass(frozen=True)
class RegionSpectrum:
    """What `zncc_maps` needs of a region block [C, H, W] for query tiles of h x w cells, and does not depend on the query."""
    spec:  torch.Tensor          # [C, H, W // 2 + 1] complex128: rfft2 of the block in float64
    sd:    torch.Tensor          # [1, H - h + 1, W - w + 1] float64: sqrt of the window variance (all channels), clamped at 1e-12
    valid: torch.Tensor          # the same shape, bool: variance > 1e-12
    shape: Tuple[int, int]       # (H, W)

    def nbytes(self) -> int:
        return int(self.spec.numel()) * 16 + int(self.sd.numel()) * 8 + int(self.valid.numel())


def region_spectrum(region: torch.Tensor, h: int, w: int) -> RegionSpectrum:
    """The query-free part of `zncc_maps` for a region block [C, H, W] and query tiles of h x w cells."""
    _, big_h, big_w = region.shape
    r64: torch.Tensor = region.double()
    spec: torch.Tensor = torch.fft.rfft2(r64)
    s1: torch.Tensor = box_sum(r64, h, w)
    s2: torch.Tensor = box_sum(r64 * r64, h, w)
    var: torch.Tensor = (s2 - s1.pow(2) / (h * w)).sum(0, keepdim=True)
    return RegionSpectrum(spec=spec, sd=var.clamp(min=1e-12).sqrt(), valid=var > 1e-12, shape=(int(big_h), int(big_w)))


class QuerySpectra:
    """The tiles of one turned query [n, C, h, w]: mean off, float64, their norms, and their zero-padded spectrum at each block
    shape asked for (made once a shape)."""

    def __init__(self, queries: torch.Tensor) -> None:
        self.hw: Tuple[int, int] = (int(queries.shape[2]), int(queries.shape[3]))
        self.q: torch.Tensor = (queries - queries.mean(dim=(2, 3), keepdim=True)).double()
        self.qn: torch.Tensor = self.q.pow(2).sum(dim=(1, 2, 3)).sqrt().clamp(min=1e-12)
        self.kept: Dict[Tuple[int, int], torch.Tensor] = {}

    def at(self, big_h: int, big_w: int) -> torch.Tensor:
        """rfft2 of the tiles padded to (big_h, big_w): [n, C, big_h, big_w // 2 + 1]. NOT conjugated."""
        if (big_h, big_w) not in self.kept:
            self.kept[(big_h, big_w)] = torch.fft.rfft2(self.q, s=(big_h, big_w))
        return self.kept[(big_h, big_w)]

    def forget(self, but: Tuple[int, int]) -> None:
        """Drop every shape except `but` (a region's edge blocks have shapes no other region has)."""
        self.kept = {k: v for k, v in self.kept.items() if k == but}


def zncc_of(rs: RegionSpectrum, qs: QuerySpectra) -> torch.Tensor:
    """`zncc_maps` from its two halves: the region block's spectrum and the query's."""
    big_h, big_w = rs.shape
    h, w = qs.hw
    corr: torch.Tensor = torch.fft.irfft2((rs.spec[None] * qs.at(big_h, big_w).conj()).sum(1), s=(big_h, big_w))
    corr = corr[:, :big_h - h + 1, :big_w - w + 1]
    out: torch.Tensor = torch.where(rs.valid, corr / (rs.sd * qs.qn[:, None, None]), torch.zeros_like(corr))
    return out.float()


def zncc_maps(region: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """ZNCC of region [C, H, W] with queries [n, C, h, w], each channel's mean off on its own, all channels one vector: [n, H-h+1, W-w+1].

    The cross-correlation runs in float64: in an all-zero stretch of the map the float32 FFT rounding error, divided by a
    near-zero variance, becomes a fake score above 1 (see ExpPhaseAttractor). Windows with zero variance (no content at
    all, var <= 1e-12) score 0 (no evidence).
    """
    qs: QuerySpectra = QuerySpectra(queries)
    return zncc_of(region_spectrum(region, qs.hw[0], qs.hw[1]), qs)


#: a window = the mean over its tiles of each tile's best (step 5 of the docstring): a key of `WINDOW_SCORES`
PHASETILES_SCORE: str = 'mean'


def _grey(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    t: torch.Tensor = torch.as_tensor(np.ascontiguousarray(rgb), device=device).float()
    return t[..., 0] * 0.299 + t[..., 1] * 0.587 + t[..., 2] * 0.114


# ══════════════════════════════════════════════════════════════════════════════
#  the provider: a map of the pixels
# ══════════════════════════════════════════════════════════════════════════════

#: `rep` -> the channels C of its map [C, H, W], as `monogenic_signals` makes them: the unit monogenic vector of each of `freqs`, or the 3 of the congruency
PHASE_CHANNELS: Dict[str, Callable[[RetrieverPhaseTilesConfig], int]] = {
    'localphase': lambda cfg: 3 * len(cfg.freqs),
    'congruency': lambda cfg: 3,
    'grey': lambda cfg: 1,
}


@register_map('grey')                             # `phase_map` reads cfg.rep itself: one class, three names
@register_map('congruency')
@register_map('localphase')
class PixelMap:
    """The map of the pixels (`phase_map`), a tile held against a region by multi-channel ZNCC (`zncc_of`)."""

    def __init__(self, cfg: RetrieverPhaseTilesConfig, device: torch.device) -> None:
        self.cfg: RetrieverPhaseTilesConfig = cfg
        self.device: torch.device = device
        self.margin_px: int = 8 * cfg.cell                # the filters' support
        self.step_px: int = cfg.cell
        self.tile_cells: int = cfg.query_tile // cfg.cell
        self.dtype: torch.dtype = torch.float16
        self.channels: int = PHASE_CHANNELS[cfg.rep](cfg)
        self.model: Optional[Any] = None

    def block_map(self, rgb: np.ndarray) -> torch.Tensor:
        return phase_map(_grey(rgb, self.device), self.cfg)

    def tile_maps(self, img: np.ndarray, tl: np.ndarray) -> torch.Tensor:
        g: torch.Tensor = _grey(img, self.device)
        qt: int = self.cfg.query_tile
        return torch.stack([phase_map(g[y:y + qt, x:x + qt], self.cfg) for y, x in tl])

    def query(self, tiles: torch.Tensor) -> QuerySpectra:
        return QuerySpectra(tiles)

    def block(self, sub: torch.Tensor) -> RegionSpectrum:
        return region_spectrum(sub, self.tile_cells, self.tile_cells)

    def match(self, block: RegionSpectrum, query: QuerySpectra) -> torch.Tensor:
        return zncc_of(block, query)


#: Named retrievers, every field written out; `--stage2 phasetiles:<name>`. After the providers: a config checks its `rep` against `MAPS`.
PHASETILES_RECIPES: Dict[str, RetrieverPhaseTilesConfig] = {
    'localphase': RetrieverPhaseTilesConfig(rep='localphase', freqs=(8.0, 24.0), pc_scales=(4.0, 8.0, 16.0, 32.0), lg_sigma=0.55, cell=8,
                                            taper_px=32, query_tile=256, tile_stride=384, pool_px=96, expand_edge=True, tile_size=256, overlap=True,
                                            raw_topk=1000, min_sep_tiles=1.0, block_px=4096, spec_cache_gb=64.0),
    'congruency': RetrieverPhaseTilesConfig(rep='congruency', freqs=(8.0, 24.0), pc_scales=(4.0, 8.0, 16.0, 32.0), lg_sigma=0.55, cell=8,
                                            taper_px=32, query_tile=256, tile_stride=384, pool_px=96, expand_edge=True, tile_size=256, overlap=True,
                                            raw_topk=1000, min_sep_tiles=1.0, block_px=4096, spec_cache_gb=64.0),
    'grey': RetrieverPhaseTilesConfig(rep='grey', freqs=(8.0, 24.0), pc_scales=(4.0, 8.0, 16.0, 32.0), lg_sigma=0.55, cell=8,
                                      taper_px=32, query_tile=256, tile_stride=384, pool_px=96, expand_edge=True, tile_size=256, overlap=True,
                                      raw_topk=1000, min_sep_tiles=1.0, block_px=4096, spec_cache_gb=64.0),
}


# ══════════════════════════════════════════════════════════════════════════════
#  the retriever
# ══════════════════════════════════════════════════════════════════════════════

class RetrieverPhaseTiles(Retriever):
    """See the module docstring. The WSI interface only (it lists the slide's lattice windows itself): the search is `SlideSearch` on the
    `rep`'s map (`BlockMapCells`)."""

    UPSTREAM = (EstMppResult,)

    def __init__(self, cfg: RetrieverPhaseTilesConfig, device: Optional[Any] = None, *,
                 encoders: Optional[Any] = None, multi_gpu: bool = False, read_workers: int = 0,
                 feature_store: Optional[Any] = None) -> None:
        """`read_workers` and `feature_store` are what the pipeline hands every first phase (`MultiPhases`): this one reads its level's
        blocks with `read_workers` threads (each its own slide handle) and keeps no features, so it takes `feature_store` and does not
        use it."""
        super().__init__(cfg, device, encoders=encoders, multi_gpu=multi_gpu)
        self.cfg: RetrieverPhaseTilesConfig = cfg
        dev: torch.device = torch.device(self.device)
        cells: BlockMapCells = BlockMapCells(cfg.geometry(), cfg.layout(), lambda: MAPS[cfg.rep](cfg, dev), dev, int(read_workers),
                                             cfg.tile_size, cfg.overlap)
        self.search: SlideSearch = SlideSearch(cells, cfg.layout(), move_px=cfg.pool_px, score=PHASETILES_SCORE, tile_size=cfg.tile_size,
                                               overlap=cfg.overlap, raw_topk=cfg.raw_topk, min_sep_tiles=cfg.min_sep_tiles)

    @property
    def model(self) -> Any:
        """What IdentifiedBuild.weights_id hashes: the provider's (None: a map of the pixels has no network)."""
        return self.search.cells.model

    @model.setter
    def model(self, value: Any) -> None:
        """The base class sets `model` to None; the provider's is the model here."""

    @property
    def level_encodes(self) -> Dict[int, Tuple[float, int]]:
        """`{level: (seconds, cells)}` of every level made since `build`."""
        return self.search.cells.level_encodes

    @property
    def last_level_seconds(self) -> float:
        """Seconds the last `retrieve` spent making levels."""
        return self.search.last_level_seconds

    @property
    def last_map_seconds(self) -> float:
        """Seconds the last `retrieve` spent making the level's phase maps: the one clock `last_level_seconds` keeps."""
        return self.search.last_level_seconds

    def forget_last_map(self) -> None:
        super().forget_last_map()
        self.search.last_level_seconds = 0.0

    def build(self, wsi: Union[str, Any], mask: Any) -> 'RetrieverPhaseTiles':
        if isinstance(wsi, str):
            wsi = SafeSlide(wsi)
        super().build(wsi, mask)
        self.search.cells.build(wsi, mask)
        return self

    def map_tensors(self) -> List[Any]:
        return self.search.cells.map_tensors()

    def map_formula_bytes(self) -> int:
        return self.search.cells.map_formula_bytes()

    def frame(self, level: int, query: Any) -> CandidateSet:
        """An empty CandidateSet in `level`'s frame for this photo (geometry only)."""
        self.search.cells.begin(query)
        assert self.search.cells.levels is not None
        return self.search.cells.levels.frame(level)

    def run(self, upstream: EstMppResult, query: np.ndarray) -> RetrievalOutput:
        cs, _, _ = self.search.run(upstream, query)
        return RetrievalOutput(candidates=cs)


__all__ = ['MAPS', 'PHASETILES_RECIPES', 'PHASETILES_SCORE', 'PixelMap', 'RetrieverPhaseTiles', 'RetrieverPhaseTilesConfig', 'monogenic_signals',
           'phase_map', 'register_map', 'windowed_spectrum', 'zncc_maps']
