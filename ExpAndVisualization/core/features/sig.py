"""The signal family `sig:<signal>` (spec_evalset 7.2): a tile reduced to a signal image (local phase, band-pass, grey, gradient ...) that is pooled, centred and unit-normed, and
compared by the inner product (= ZNCC), at shift 0 and with the shift searched within +-64 px. ONE fair path for every signal (D uses it): the same 256 px tile, the same Tukey taper
(`TAPER_PX`), the same pooling (`pool`, default 8 px = phasetiles' `cell`), the same normalisation and the same matching; only the signal builder differs. `poc` (band-limited phase-only
correlation) is in the frequency domain and goes through `phase_signals.zero_shift` / `PocScorer.peak` instead of the map path.

Puts itself into `FEATURES` (`core/features/__init__.py` imports this file: that is what makes `sig:` a feature prefix).

Grammar of `<signal>`:  <kind>-<f0>[+<f0>...][@<sigma>][/p<pool>]   kind: lp (unit monogenic = local phase vector) | lpe (the even channel of it: cos phi) | mono (monogenic with its
                        amplitude) | bp (band-pass image, the even channel)
                        poc-<lo>-<hi>[/w]                           the rings lo..hi (cycles / 256 px); /w = weighted by |Fc||Fq|, else unit phasors
                        poc-<f0>[+<f0>...][@<sigma>]                unit phasors on the rings 1..127 under the log-Gabor envelope of the f0s (each band the same total weight):
                                                                    the poc of lp's band
                        grey | grad | ngf[/p<pool>]               8 px grey | Sobel gradient magnitude | normalised gradient field
                        cofig[/p<pool>]                           the signals of CoAE xP2's place target (`cofig_signals.P_TARGET`: lp 8 + 24, pc, bp1-8-wimg; 10 channels), each
                                                                  channel normalised on its own, the channels weighted equally
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.config.ConfigIdentity import versions_of
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import windowed_spectrum
from locascope.training.CoAE.CoFigure import signal_pixels

from ExpAndVisualization.core.contract import TILE, FeatureIdentity, FeatureProvider, ScoreKind
from ExpAndVisualization.core.features.cofig_signals import P_TARGET
from ExpAndVisualization.core.features.registry import FEATURES, Memo
from ExpAndVisualization.core.features.phase_signals import KIT_CHUNK, map_score, weigh, zero_shift
from ExpAndVisualization.core.slides.reading import grey_np
from ExpAndVisualization.core.registry import register

TAPER_PX: int = 32                  # the Tukey ramp at each edge of the tile (`RetrieverPhaseTiles.windowed_spectrum`): the one taper of every signal
SEARCH_PX: int = 64                 # the shift searched: +-64 px, as the `phase:` maps (`phase_signals.HALF`)
DEFAULT_POOL: int = 8               # px (phasetiles' `cell`)
DEFAULT_SIGMA: float = 0.55         # log-Gabor sigma / f0
Q_CHUNK: int = 32                   # queries a `map_score` step (its FFT product is [candidates, queries, 2h, 2w])
POC_RINGS: Tuple[int, int] = (1, 127)
OVERSAMPLE: int = 4                 # the poc surface grid is this many times finer than the band's Nyquist spacing
POC_ELEMS: int = 1 << 26           # complex elements of a poc correlation-surface batch ([pairs, M, M])
COFIG_CHUNK: int = 128             # tiles a `signal_pixels` call (`CoFigure.field_maps`' own chunk): congruency's scales are heavy


@dataclass(frozen=True)
class SignalSpec:
    builder: str                       # SIGNAL_BUILDERS key: 'monogenic' | 'bandpass' | 'grey' | 'gradient' | 'ngf' | 'poc' | 'cofig'
    f0s: Tuple[float, ...] = ()        # log-Gabor centres, cycles / 256 px
    sigma: float = DEFAULT_SIGMA       # log-Gabor sigma / f0
    unit: bool = True                  # monogenic: divide by the local amplitude (phase) or keep it
    channels: str = 'all'              # monogenic: 'all' (even, odd_x, odd_y) | 'even'
    pool: int = DEFAULT_POOL           # px of the pooling cell; the shift searched is +-(64 // pool) cells
    band: Tuple[int, int] = (0, 0)     # poc: the rings lo..hi
    weighted: bool = False             # poc: False = unit phasors (BLPOC); True = weighted by |Fc||Fq|
    norm: str = 'map'                  # NORMS key: 'map' the whole map unit-norm | 'channel' each channel unit-norm, then / sqrt(C)


SIGNAL_BUILDERS: Dict[str, Callable[[torch.Tensor, SignalSpec], torch.Tensor]] = {}     # grey [n, 256, 256] float (0-255) -> [n, C, 256, 256] (poc has none: see `PocScorer`)

#: the kind prefix of a signal name -> the fields of its spec
KINDS: Dict[str, Dict[str, Any]] = {
    'lp': {'builder': 'monogenic', 'unit': True, 'channels': 'all'},
    'lpe': {'builder': 'monogenic', 'unit': True, 'channels': 'even'},
    'mono': {'builder': 'monogenic', 'unit': False, 'channels': 'all'},
    'bp': {'builder': 'bandpass', 'unit': False, 'channels': 'even'},
    'grey': {'builder': 'grey'}, 'grad': {'builder': 'gradient'}, 'ngf': {'builder': 'ngf'}, 'poc': {'builder': 'poc'},
    'cofig': {'builder': 'cofig', 'norm': 'channel'}}


def parse_signal(arg: str) -> SignalSpec:
    """The spec a signal name stands for (the grammar in the module's docstring)."""
    body: str
    tail: str
    body, _, tail = arg.partition('/')
    kind: str
    rest: str
    kind, _, rest = body.partition('-')
    if kind not in KINDS:
        raise ValueError(f'sig:{arg}: the kinds are {tuple(KINDS)}')
    fields: Dict[str, Any] = dict(KINDS[kind])
    if tail == 'w' and kind == 'poc':
        fields['weighted'] = True
    elif tail:
        m: Optional['re.Match[str]'] = re.fullmatch(r'p(\d+)', tail)
        if m is None or kind == 'poc':
            raise ValueError(f'sig:{arg}: the suffix is /p<pool> (or /w for poc)')
        fields['pool'] = int(m.group(1))
    if kind == 'poc':
        if '-' in rest:                    # poc-<lo>-<hi>[/w]: the rings
            lo: str
            hi: str
            lo, _, hi = rest.partition('-')
            fields['band'] = (int(lo), int(hi))
        else:                              # poc-<f0>[+<f0>][@sigma]: the log-Gabor envelope
            if fields.get('weighted'):
                raise ValueError(f'sig:{arg}: /w is for poc-<lo>-<hi> only')
            centres: str
            width: str
            centres, _, width = rest.partition('@')
            fields['f0s'] = tuple(float(x) for x in centres.split('+'))
            fields['band'] = POC_RINGS
            if width:
                fields['sigma'] = float(width)
    elif fields['builder'] in ('monogenic', 'bandpass'):
        f: str
        sig: str
        f, _, sig = rest.partition('@')
        fields['f0s'] = tuple(float(x) for x in f.split('+'))
        if sig:
            fields['sigma'] = float(sig)
    elif rest:
        raise ValueError(f'sig:{arg}: {kind} takes no parameter')
    spec: SignalSpec = SignalSpec(**fields)
    if TILE % spec.pool:
        raise ValueError(f'sig:{arg}: the pool {spec.pool} must divide {TILE}')
    return spec


# ----------------------------------------------------------------------------------------------------------------------------------
# the builders: grey tiles -> signal images
# ----------------------------------------------------------------------------------------------------------------------------------

@register(SIGNAL_BUILDERS, 'monogenic')
def build_monogenic(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """The log-Gabor monogenic signal of each f0 of the windowed tile (the formulas of `RetrieverPhaseTiles.monogenic_signals`), divided by its own amplitude when `unit`;
    only the even channel when `channels` is 'even'."""
    f: torch.Tensor
    fy: torch.Tensor
    fx: torch.Tensor
    r: torch.Tensor
    f, fy, fx, r = windowed_spectrum(grey, TAPER_PX)
    parts: List[torch.Tensor] = []
    f0: float
    for f0 in spec.f0s:
        lg: torch.Tensor = torch.exp(-torch.log(r / f0) ** 2 / (2 * np.log(spec.sigma) ** 2))
        lg[0, 0] = 0.0
        fg: torch.Tensor = f * lg
        m: torch.Tensor = torch.stack([torch.fft.ifft2(fg).real, torch.fft.ifft2(fg * (1j * fx / r)).real, torch.fft.ifft2(fg * (1j * fy / r)).real], 1)
        if spec.unit:
            m = m / m.norm(dim=1, keepdim=True).clamp(min=1e-6)
        parts.append(m[:, :1] if spec.channels == 'even' else m)
    return torch.cat(parts, 1)


@register(SIGNAL_BUILDERS, 'bandpass')
def build_bandpass(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """The band-pass image (the even output of the log-Gabor band) with its amplitude kept."""
    return build_monogenic(grey, SignalSpec('monogenic', spec.f0s, spec.sigma, False, 'even', spec.pool))


@register(SIGNAL_BUILDERS, 'grey')
def build_grey(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """The windowed grey tile (mean off, the taper): `windowed_spectrum` is the one place the tiles are prepared, the image is read back from its spectrum."""
    return torch.fft.ifft2(windowed_spectrum(grey, TAPER_PX)[0]).real[:, None]


def smoothed_gradient(grey: torch.Tensor) -> torch.Tensor:
    """(g_x, g_y) [n, 2, H, W] of the windowed tile after a Gaussian of sigma 1 px, by the Sobel kernels (edges replicated)."""
    d: torch.Tensor = build_grey(grey, SignalSpec('grey'))
    ax: torch.Tensor = torch.arange(-3, 4, device=grey.device, dtype=d.dtype)
    g: torch.Tensor = torch.exp(-ax ** 2 / 2.0)
    g = g / g.sum()
    d = TF.conv2d(TF.pad(d, (3, 3, 0, 0), mode='replicate'), g.view(1, 1, 1, 7))
    d = TF.conv2d(TF.pad(d, (0, 0, 3, 3), mode='replicate'), g.view(1, 1, 7, 1))
    sx: torch.Tensor = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=grey.device, dtype=d.dtype)
    k: torch.Tensor = torch.stack([sx, sx.T])[:, None]
    return TF.conv2d(TF.pad(d, (1, 1, 1, 1), mode='replicate'), k)


@register(SIGNAL_BUILDERS, 'gradient')
def build_gradient(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """The Sobel gradient magnitude of the smoothed windowed tile."""
    return smoothed_gradient(grey).norm(dim=1, keepdim=True)


@register(SIGNAL_BUILDERS, 'ngf')
def build_ngf(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """The normalised gradient field (Haber & Modersitzki 2006): (g_x, g_y) / sqrt(|g|^2 + eps^2), eps the tile's mean |g|."""
    g: torch.Tensor = smoothed_gradient(grey)
    mag: torch.Tensor = g.norm(dim=1, keepdim=True)
    eps: torch.Tensor = mag.mean(dim=(2, 3), keepdim=True)
    return g / torch.sqrt(mag ** 2 + eps ** 2).clamp(min=1e-6)


@register(SIGNAL_BUILDERS, 'cofig')
def build_cofig(grey: torch.Tensor, spec: SignalSpec) -> torch.Tensor:
    """CoAE's own signals of xP2's place target (`CoFigure.signal_pixels` under `P_TARGET`, `layout` order: lp8 [3], lp24 [3], pc [3], bp1-8-wimg [1, z-scored over the tile's
    interior]) at every pixel: [n, 10, 256, 256]; COFIG_CHUNK tiles a call."""
    return torch.cat([signal_pixels(grey[s:s + COFIG_CHUNK], P_TARGET) for s in range(0, len(grey), COFIG_CHUNK)])


NORMS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}     # centred maps [n, C, h, w] -> the maps compared (a dot product is the score)


@register(NORMS, 'map')
def norm_map(m: torch.Tensor) -> torch.Tensor:
    """The whole map unit-norm: the channels weighted by their own spread (every kind but cofig)."""
    return m / m.flatten(1).norm(dim=1)[:, None, None, None].clamp(min=1e-6)


@register(NORMS, 'channel')
def norm_channel(m: torch.Tensor) -> torch.Tensor:
    """Each channel unit-norm, then / sqrt(C): the dot product is the mean over the C channels of each channel's correlation (each channel weighted 1 / C)."""
    return m / (m.flatten(2).norm(dim=2)[:, :, None, None].clamp(min=1e-6) * math.sqrt(m.shape[1]))


def to_map(x: torch.Tensor, pool: int, norm: str) -> torch.Tensor:
    """Signal images [n, C, 256, 256] -> the maps compared: averaged over pool x pool px, each channel minus its mean, normalised by `NORMS[norm]`, fp16 (a dot product is a
    correlation)."""
    m: torch.Tensor = TF.avg_pool2d(x, pool)
    m = m - m.mean(dim=(2, 3), keepdim=True)
    return NORMS[norm](m).half()


# ----------------------------------------------------------------------------------------------------------------------------------
# the tiles' grey, shared by every signal (made once for a candidate array)
# ----------------------------------------------------------------------------------------------------------------------------------

def grey_batch(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 [n, 256, 256] grey tiles (`reading.grey_np`, whose values are whole numbers) on the device."""
    return torch.from_numpy(np.stack([grey_np(t).astype(np.uint8) for t in rgb])).to(device)


def grey_all(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """The grey of a whole candidate array, in chunks (kept as uint8: 64 KB a tile)."""
    return torch.cat([grey_batch(rgb[s:s + KIT_CHUNK], device) for s in range(0, len(rgb), KIT_CHUNK)])


CAND_GREY: Dict[str, Memo] = {}


def cand_grey(device: torch.device) -> Memo:
    """The one memo of a device's candidate grey: every signal of a job reads the candidate array's grey once."""
    if str(device) not in CAND_GREY:
        CAND_GREY[str(device)] = Memo(lambda rgb, d=device: grey_all(rgb, d))
    return CAND_GREY[str(device)]


# ----------------------------------------------------------------------------------------------------------------------------------
# poc: the frequency-domain path
# ----------------------------------------------------------------------------------------------------------------------------------

def poc_fft_size(hi: int) -> int:
    """The side M of the correlation surface of the rings <= `hi`: the smallest 2-3-5-7-smooth size >= OVERSAMPLE * (2 * hi + 1) (2 * hi + 1 is the band's Nyquist size), or TILE when
    that is not smaller."""
    m: int = OVERSAMPLE * (2 * hi + 1)
    while m < TILE:
        r: int = m
        p: int
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1
    return TILE


class PocScorer:
    """Band-limited phase-only correlation on the rings lo..hi (unit phasors, weighted by |Fc||Fq|, or, for `poc-<f0>`, unit phasors under the fixed amplitude `loggabor`:
    a(f)^2 = sum over the f0 of LG_f0(f)^2 / sum over the bins of LG_f0^2): `phase_signals.zero_shift` at shift 0 and the peak of the correlation
    surface within +-64 px (`peak`). The spectra are made from the same windowed tile (`windowed_spectrum`) a chunk at a time and not kept (a tile's rings 1-127 are 50 000 bins).
    The cross-power spectrum is zero outside the ring <= hi, so the surface is band-limited: it is made by an M x M inverse FFT of the cropped centred spectrum (M = `poc_fft_size`)
    and sampled on a grid of 256 / M px. M is `OVERSAMPLE` (4) times the band's Nyquist size 2 * hi + 1, so the grid is 4x finer than the Nyquist spacing: the Nyquist samples alone
    determine the surface but a max over them underestimates the peak most for the narrow low bands (few samples), and the 4x finer grid keeps the sampled peak close to the
    peak at an integer-pixel shift. The peak is the maximum over the grid points within +-64 px (round(64 * M / 256) points each way); at M = 256 the grid is the pixel grid and
    the result is the full computation."""

    def __init__(self, spec: SignalSpec, device: torch.device) -> None:
        self.spec: SignalSpec = spec
        self.device: torch.device = device
        f: torch.Tensor = torch.fft.fftfreq(TILE, device=device) * TILE
        ring: torch.Tensor = torch.round(torch.hypot(f[:, None], f[None, :])).flatten()
        self.union: torch.Tensor = torch.nonzero((ring >= POC_RINGS[0]) & (ring <= POC_RINGS[1])).flatten()
        self.keep: torch.Tensor = (ring[self.union] >= spec.band[0]) & (ring[self.union] <= spec.band[1])
        self.ab: Dict[str, torch.Tensor] = {'ones': torch.ones(len(self.union), device=device)}
        if spec.f0s:
            r_u: torch.Tensor = torch.hypot(f[:, None], f[None, :]).flatten()[self.union].clamp(min=1e-6)      # the radius of each union bin, cycles / 256 px
            a2: torch.Tensor = torch.zeros(len(self.union), device=device)
            f0: float
            for f0 in spec.f0s:
                lg2: torch.Tensor = torch.exp(-torch.log(r_u / f0) ** 2 / (2 * np.log(spec.sigma) ** 2)) ** 2
                a2 += lg2 / lg2.sum()                                                                          # every band the same total weight
            self.ab['loggabor'] = a2.sqrt()
        self.amp: str = 'weighted' if spec.weighted else 'loggabor' if spec.f0s else 'ones'
        self.m: int = poc_fft_size(spec.band[1])
        fy: torch.Tensor = torch.round(f[:, None].expand(TILE, TILE).flatten()[self.union[self.keep]]).long()
        fx: torch.Tensor = torch.round(f[None, :].expand(TILE, TILE).flatten()[self.union[self.keep]]).long()
        self.cell: torch.Tensor = (fy % self.m) * self.m + (fx % self.m)      # the kept bins in the M x M fft layout

    def peak(self, cand_f: torch.Tensor, query_f: torch.Tensor) -> torch.Tensor:
        """The peak within +-64 px of the band's correlation surface (see the class), candidate spectra [c, u] against query spectra [q, u]: float [c, q]. 1.0 = the same phases at
        that shift. A fixed amplitude: sum a^2 cos(.) / sum a^2; weighted: sum |Fc||Fq| cos(.) / sum |Fc||Fq|."""
        m: int = self.m
        h: int = int(round(SEARCH_PX * m / TILE))                             # grid points within +-64 px
        c: torch.Tensor = weigh(cand_f, self.amp, self.ab)[:, self.keep]
        q: torch.Tensor = weigh(query_f, self.amp, self.ab)[:, self.keep]
        norm: torch.Tensor
        if self.amp == 'weighted':
            norm = (c.abs() @ q.abs().T).clamp(min=1e-9)                      # [c, q]
        else:
            norm = torch.full((c.shape[0], q.shape[0]), float((self.ab[self.amp][self.keep] ** 2).sum()), device=c.device)
        out: torch.Tensor = torch.zeros(c.shape[0], q.shape[0], device=c.device)
        step: int = max(1, POC_ELEMS // (c.shape[0] * m * m))                 # queries a batch
        t: int
        for t in range(0, q.shape[0], step):
            qt: torch.Tensor = q[t:t + step]
            cross: torch.Tensor = c[:, None, :] * qt[None, :, :].conj()
            full: torch.Tensor = torch.zeros(cross.shape[0], cross.shape[1], m * m, dtype=cross.dtype, device=cross.device)
            full[:, :, self.cell] = cross
            r: torch.Tensor = torch.fft.ifft2(full.view(cross.shape[0], cross.shape[1], m, m)).real * (m * m) / norm[:, t:t + step, None, None]
            r = torch.roll(r, shifts=(h, h), dims=(2, 3))[:, :, :2 * h + 1, :2 * h + 1]
            out[:, t:t + step] = r.flatten(2).max(2)[0]
        return out

    def spectra(self, grey: torch.Tensor) -> torch.Tensor:
        """complex [n, len(union)] of grey tiles [n, 256, 256] (float)."""
        return windowed_spectrum(grey, TAPER_PX)[0].flatten(1)[:, self.union]

    def score(self, cand_grey_u8: torch.Tensor, query_grey: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`(shift 0, shift searched)`, each float32 [q, n]."""
        qf: torch.Tensor = self.spectra(query_grey)
        n: int = len(cand_grey_u8)
        zero: torch.Tensor = torch.zeros(len(qf), n, device=self.device)
        peak: torch.Tensor = torch.zeros(len(qf), n, device=self.device)
        s: int
        for s in range(0, n, KIT_CHUNK):
            cf: torch.Tensor = self.spectra(cand_grey_u8[s:s + KIT_CHUNK].float())
            i: int
            for i in range(len(qf)):
                zero[i, s:s + len(cf)] = zero_shift(cf, qf[i:i + 1], self.keep, self.amp, self.ab).float()
            peak[:, s:s + len(cf)] = self.peak(cf, qf).T.float()
        return zero, peak


# ----------------------------------------------------------------------------------------------------------------------------------
# the provider and its family
# ----------------------------------------------------------------------------------------------------------------------------------

class SigProvider:
    """`sig:<signal>`: measures `<signal>, shift 0` and `<signal>, shift searched`. The candidates' maps are made once for a candidate array (`Memo`) and kept on the device."""

    def __init__(self, arg: str, device: torch.device) -> None:
        self.name: str = f'sig:{arg}'
        self.spec: SignalSpec = parse_signal(arg)
        self.measures: Tuple[str, ...] = (f'{arg}, shift 0', f'{arg}, shift searched')
        self.info: Dict[str, Any] = {'spec': asdict(self.spec), 'taper_px': TAPER_PX}
        self.device: torch.device = device
        self.cand_maps: Memo = Memo(self.maps_of_rgb)
        self.poc: Optional[PocScorer] = PocScorer(self.spec, device) if self.spec.builder == 'poc' else None

    def maps_of_grey(self, grey: torch.Tensor) -> torch.Tensor:
        """The maps [n, C, h, w] of grey tiles [n, 256, 256] (0-255, any dtype: a chunk at a time is made float), a chunk at a time."""
        return torch.cat([to_map(SIGNAL_BUILDERS[self.spec.builder](grey[s:s + KIT_CHUNK].float(), self.spec), self.spec.pool, self.spec.norm) for s in range(0, len(grey), KIT_CHUNK)])

    def maps_of_rgb(self, cand: np.ndarray) -> torch.Tensor:
        return self.maps_of_grey(cand_grey(self.device)(cand))

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        if self.poc is not None:
            zero, peak = self.poc.score(cand_grey(self.device)(cand), grey_batch(queries, self.device).float())
            return {self.measures[0]: zero, self.measures[1]: peak}
        cm: torch.Tensor = self.cand_maps(cand)
        qm: torch.Tensor = self.maps_of_grey(grey_batch(queries, self.device))
        out: Dict[str, torch.Tensor] = {m: torch.zeros(len(qm), len(cm), device=self.device) for m in self.measures}
        shifts: Tuple[int, int] = (0, SEARCH_PX // self.spec.pool)
        s: int
        t: int
        m: str
        shift: int
        for s in range(0, len(cm), KIT_CHUNK):
            for t in range(0, len(qm), Q_CHUNK):
                for m, shift in zip(self.measures, shifts):
                    out[m][t:t + Q_CHUNK, s:s + KIT_CHUNK] = map_score(cm[s:s + KIT_CHUNK], qm[t:t + Q_CHUNK], shift).T
        return out


class SigFeature:
    """The family `sig:<signal>`. The scores depend on nothing but the code (the signal is in the spec)."""
    VERSION: ClassVar[int] = 1

    def identity(self, arg: str) -> FeatureIdentity:
        parse_signal(arg)
        return FeatureIdentity('', versions_of(type(self)))

    def score_kind(self, arg: str) -> ScoreKind:
        return ScoreKind(1.0, 'cosine', True)

    def __call__(self, arg: str, device: torch.device) -> FeatureProvider:
        return SigProvider(arg, device)


register(FEATURES, 'sig')(SigFeature())
