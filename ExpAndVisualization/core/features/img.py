"""The feature family `img:<kind>`: what a tile's pixels say with no model (luminance and colour, sharpness, noise, spectrum, blockiness, illumination). It exists to ask where a real
photo stands against simulated ones in plain image properties (the retired `C_outside_domains`; no analysis reads it now); it puts itself into `FEATURES` (`core/features/__init__.py` imports this file: that is what
makes `img` a feature prefix).

    img:scalars  one measure a statistic (`IMAGE_STATS`); the score of query tile q against candidate tile c is v(q) - v(c): a SIGNED DIFFERENCE, not a similarity
    img:hist     'W1 Y' (the 1-D Wasserstein distance of the 64-bin luminance histograms) and 'W1 rgb' (the three channels' W1 added): a DISTANCE

Neither is a similarity, so neither can be ranked against a pool: they are scored for twins (`TileScorer.score_twins`) only (`experiment.require_rankable` refuses them in an experiment with
sources). The self score of both is 0.

Y = 0.299 R + 0.587 G + 0.114 B; Cb = B - Y; Cr = R - Y; the pixels are in [0, 1]. A statistic is `fn(rgb float [n, 3, H, W]) -> [n]`.
"""
from __future__ import annotations

import math
from typing import Any, Callable, ClassVar, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.config.ConfigIdentity import versions_of
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import windowed_spectrum

from ExpAndVisualization.core.contract import FeatureIdentity, FeatureProvider, ScoreKind
from ExpAndVisualization.core.features.registry import FEATURES
from ExpAndVisualization.core.registry import register

CHUNK: int = 256                                     # tiles a statistic step
TAPER_PX: int = 32                                   # the Tukey ramp of the spectrum: the one taper of the bands (as `sig.TAPER_PX`)
BANDS: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))      # octave bands, cycles / 256 px (as D)
SLOPE_RINGS: Tuple[int, int] = (2, 100)              # the rings the spectral slope is fitted on
RING_BINS: int = 129                                 # ring numbers 0 .. 127 and one bin for everything beyond
HIST_BINS: int = 64
BLOCK: int = 8                                       # the codec block of the blockiness
ILLUM_GRID: int = 8                                  # the illumination plane is fitted to the mean of ILLUM_GRID x ILLUM_GRID blocks
EPS: float = 1e-12

IMAGE_STATS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}      # name -> fn(rgb float [n, 3, H, W] in [0, 1]) -> [n]


def luma(rgb: torch.Tensor) -> torch.Tensor:
    """Y [n, H, W]."""
    return 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]


@register(IMAGE_STATS, 'Y mean')
def y_mean(rgb: torch.Tensor) -> torch.Tensor:
    return luma(rgb).mean(dim=(1, 2))


@register(IMAGE_STATS, 'Y sd')
def y_sd(rgb: torch.Tensor) -> torch.Tensor:
    return luma(rgb).std(dim=(1, 2), unbiased=False)


@register(IMAGE_STATS, 'Cb mean')
def cb_mean(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb[:, 2] - luma(rgb)).mean(dim=(1, 2))


@register(IMAGE_STATS, 'Cr mean')
def cr_mean(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb[:, 0] - luma(rgb)).mean(dim=(1, 2))


@register(IMAGE_STATS, 'Cb sd')
def cb_sd(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb[:, 2] - luma(rgb)).std(dim=(1, 2), unbiased=False)


@register(IMAGE_STATS, 'Cr sd')
def cr_sd(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb[:, 0] - luma(rgb)).std(dim=(1, 2), unbiased=False)


@register(IMAGE_STATS, 'saturation mean')
def saturation_mean(rgb: torch.Tensor) -> torch.Tensor:
    hi: torch.Tensor = rgb.max(dim=1)[0]
    lo: torch.Tensor = rgb.min(dim=1)[0]
    return ((hi - lo) / (hi + 1e-6)).mean(dim=(1, 2))


def filtered(y: torch.Tensor, kernel: List[List[float]]) -> torch.Tensor:
    """The valid 3 x 3 filtering of Y [n, H, W] by `kernel`: [n, H - 2, W - 2]."""
    k: torch.Tensor = torch.tensor(kernel, dtype=y.dtype, device=y.device)[None, None]
    return TF.conv2d(y[:, None], k)[:, 0]


def laplacian_var(rgb: torch.Tensor) -> torch.Tensor:
    return filtered(luma(rgb), [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).var(dim=(1, 2), unbiased=False)


register(IMAGE_STATS, 'laplacian var')(laplacian_var)


@register(IMAGE_STATS, 'laplacian var / Y var')
def laplacian_var_ratio(rgb: torch.Tensor) -> torch.Tensor:
    return laplacian_var(rgb) / (luma(rgb).var(dim=(1, 2), unbiased=False) + EPS)


@register(IMAGE_STATS, 'noise sigma')
def noise_sigma(rgb: torch.Tensor) -> torch.Tensor:
    """Immerkaer (1996): sigma = sqrt(pi / 2) x sum |Y * N| / (6 (W - 2) (H - 2)), N = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]."""
    y: torch.Tensor = luma(rgb)
    r: torch.Tensor = filtered(y, [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    return math.sqrt(math.pi / 2.0) * r.abs().sum(dim=(1, 2)) / (6.0 * (y.shape[2] - 2) * (y.shape[1] - 2))


def ring_of(r: torch.Tensor) -> torch.Tensor:
    """The ring (round of the radius in cycles / 256 px) of every bin of a spectrum, long [H, W], beyond the last ring all RING_BINS - 1."""
    return torch.round(r).long().clamp(max=RING_BINS - 1)


def power_and_ring(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The power |F|^2 [n, H, W] of the windowed Y (0-255, mean off, a Tukey taper of TAPER_PX) and each bin's ring [H, W]."""
    f, _, _, r = windowed_spectrum(luma(rgb) * 255.0, TAPER_PX)
    return f.abs() ** 2, ring_of(r)


def band_share(lo: int, hi: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """The share of the power of rings 1..127 that lies in rings lo..hi (the DC is not counted)."""
    def fn(rgb: torch.Tensor) -> torch.Tensor:
        p, ring = power_and_ring(rgb)
        total: torch.Tensor = (p * ((ring >= 1) & (ring <= BANDS[-1][1])).to(p.dtype)).sum(dim=(1, 2))
        part: torch.Tensor = (p * ((ring >= lo) & (ring <= hi)).to(p.dtype)).sum(dim=(1, 2))
        return part / total.clamp(min=EPS)
    return fn


_lo: int
_hi: int
for _lo, _hi in BANDS:
    register(IMAGE_STATS, f'band share {_lo}-{_hi}')(band_share(_lo, _hi))


@register(IMAGE_STATS, 'spectral slope')
def spectral_slope(rgb: torch.Tensor) -> torch.Tensor:
    """The slope of log (mean power of a ring) against log (ring), rings SLOPE_RINGS."""
    p, ring = power_and_ring(rgb)
    n: int = p.shape[0]
    sums: torch.Tensor = torch.zeros(n, RING_BINS, dtype=p.dtype, device=p.device).index_add_(1, ring.flatten(), p.flatten(1))
    counts: torch.Tensor = torch.bincount(ring.flatten(), minlength=RING_BINS).to(p.dtype)
    lo, hi = SLOPE_RINGS
    logp: torch.Tensor = torch.log(sums[:, lo:hi + 1] / counts[lo:hi + 1] + EPS)
    logk: torch.Tensor = torch.log(torch.arange(lo, hi + 1, dtype=p.dtype, device=p.device))
    dk: torch.Tensor = logk - logk.mean()
    return ((logp - logp.mean(dim=1, keepdim=True)) * dk).sum(dim=1) / (dk ** 2).sum()


def boundary_and_other(step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The mean of the absolute steps [n, A, L] (the stepping axis last: step k is between pixel k and k + 1) at the block boundaries (k % BLOCK == BLOCK - 1) and elsewhere: [n] each."""
    on: torch.Tensor = (torch.arange(step.shape[2], device=step.device) % BLOCK) == BLOCK - 1
    return step[:, :, on].mean(dim=(1, 2)), step[:, :, ~on].mean(dim=(1, 2))


@register(IMAGE_STATS, 'blockiness 8')
def blockiness(rgb: torch.Tensor) -> torch.Tensor:
    """The mean absolute step across the 8 px block boundaries (horizontal + vertical) over the mean absolute step elsewhere."""
    y: torch.Tensor = luma(rgb)
    bx: torch.Tensor
    ox: torch.Tensor
    by: torch.Tensor
    oy: torch.Tensor
    bx, ox = boundary_and_other((y[:, :, 1:] - y[:, :, :-1]).abs())
    by, oy = boundary_and_other((y[:, 1:, :] - y[:, :-1, :]).abs().transpose(1, 2))
    return (bx + by) / (ox + oy + EPS)


@register(IMAGE_STATS, 'illumination slope')
def illumination_slope(rgb: torch.Tensor) -> torch.Tensor:
    """The gradient magnitude (Y per tile width) of the plane fitted to the mean Y of ILLUM_GRID x ILLUM_GRID blocks."""
    y: torch.Tensor = luma(rgb)
    m: torch.Tensor = TF.adaptive_avg_pool2d(y[:, None], ILLUM_GRID)[:, 0]
    c: torch.Tensor = (torch.arange(ILLUM_GRID, dtype=m.dtype, device=m.device) - (ILLUM_GRID - 1) / 2.0) / ILLUM_GRID
    centred: torch.Tensor = m - m.mean(dim=(1, 2), keepdim=True)
    gy: torch.Tensor = (centred * c[None, :, None]).sum(dim=(1, 2)) / (ILLUM_GRID * (c ** 2).sum())
    gx: torch.Tensor = (centred * c[None, None, :]).sum(dim=(1, 2)) / (ILLUM_GRID * (c ** 2).sum())
    return torch.hypot(gx, gy)


# ----------------------------------------------------------------------------------------------------------------------------------
# the providers
# ----------------------------------------------------------------------------------------------------------------------------------

def to_rgb(tiles: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 tiles [n, H, W, 3] -> float [n, 3, H, W] in [0, 1] on the device."""
    return torch.from_numpy(np.ascontiguousarray(tiles)).to(device).permute(0, 3, 1, 2).float() / 255.0


def stat_matrix(tiles: np.ndarray, names: Tuple[str, ...], device: torch.device) -> torch.Tensor:
    """The statistics `names` of every tile, float [n, len(names)], a chunk of tiles at a time."""
    rows: List[torch.Tensor] = []
    s: int
    for s in range(0, len(tiles), CHUNK):
        rgb: torch.Tensor = to_rgb(tiles[s:s + CHUNK], device)
        rows.append(torch.stack([IMAGE_STATS[n](rgb) for n in names], dim=1))
    return torch.cat(rows)


class ScalarsProvider:
    """`img:scalars`: a measure a statistic; score_many(cand, queries)[name][i, j] = v(queries[i]) - v(cand[j])."""

    def __init__(self, device: torch.device) -> None:
        self.name: str = 'img:scalars'
        self.names: Tuple[str, ...] = tuple(IMAGE_STATS)
        self.measures: Tuple[str, ...] = self.names
        self.info: Dict[str, Any] = {'stats': list(self.names)}
        self.device: torch.device = device

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        vq: torch.Tensor = stat_matrix(queries, self.names, self.device)
        vc: torch.Tensor = stat_matrix(cand, self.names, self.device)
        return {n: vq[:, j][:, None] - vc[:, j][None, :] for j, n in enumerate(self.names)}


class HistProvider:
    """`img:hist`: the 1-D Wasserstein distance of the 64-bin histograms of Y ('W1 Y') and the sum over the three channels ('W1 rgb'); distances in pixel units [0, 1]."""

    def __init__(self, device: torch.device) -> None:
        self.name: str = 'img:hist'
        self.measures: Tuple[str, ...] = ('W1 Y', 'W1 rgb')
        self.info: Dict[str, Any] = {'bins': HIST_BINS}
        self.device: torch.device = device

    @staticmethod
    def cdfs(x: torch.Tensor) -> torch.Tensor:
        """The cumulative histograms of the planes x [n, C, H, W] in [0, 1]: [n, C x HIST_BINS]."""
        n: int = x.shape[0]
        flat: torch.Tensor = x.flatten(2)
        bins: torch.Tensor = (flat * HIST_BINS).long().clamp(0, HIST_BINS - 1)
        hist: torch.Tensor = torch.zeros(n, x.shape[1], HIST_BINS, device=x.device).scatter_add_(2, bins, torch.ones_like(flat)) / flat.shape[2]
        return hist.cumsum(dim=2).flatten(1)

    def cdf_matrices(self, tiles: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """([n, HIST_BINS] the luminance cdf, [n, 3 x HIST_BINS] the channels' cdfs)."""
        ys: List[torch.Tensor] = []
        cs: List[torch.Tensor] = []
        s: int
        for s in range(0, len(tiles), CHUNK):
            rgb: torch.Tensor = to_rgb(tiles[s:s + CHUNK], self.device)
            ys.append(self.cdfs(luma(rgb)[:, None]))
            cs.append(self.cdfs(rgb))
        return torch.cat(ys), torch.cat(cs)

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        yq, cq = self.cdf_matrices(queries)
        yc, cc = self.cdf_matrices(cand)
        return {'W1 Y': torch.cdist(yq, yc, p=1.0) / HIST_BINS, 'W1 rgb': torch.cdist(cq, cc, p=1.0) / HIST_BINS}


PROVIDERS: Dict[str, Callable[[torch.device], Any]] = {'scalars': ScalarsProvider, 'hist': HistProvider}
IMG_KINDS: Dict[str, ScoreKind] = {'scalars': ScoreKind(0.0, 'signed', False), 'hist': ScoreKind(0.0, 'distance', False)}


class ImgFeature:
    """The family `img:<kind>`. The scores depend on nothing but the code."""
    VERSION: ClassVar[int] = 1

    def identity(self, arg: str) -> FeatureIdentity:
        if arg not in PROVIDERS:
            raise ValueError(f'img:{arg}: the kinds are {tuple(PROVIDERS)}')
        return FeatureIdentity('', versions_of(type(self)))

    def score_kind(self, arg: str) -> ScoreKind:
        self.identity(arg)
        return IMG_KINDS[arg]

    def __call__(self, arg: str, device: torch.device) -> FeatureProvider:
        self.identity(arg)
        return PROVIDERS[arg](device)


register(FEATURES, 'img')(ImgFeature())
