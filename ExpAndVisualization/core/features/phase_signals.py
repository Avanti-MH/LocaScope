"""The phase signals of the `phase:` features ONLY: tile spectra kept on the rings 1-48 only (cycles per 256 px) after a Tukey taper, the unit phasors
under a fixed or the tiles' own amplitude and their correlation at shift 0 or the best shift within +-HALF px, and the local-phase and
phase-congruency maps of the same spectra pooled to 32 x 32 cells and their correlation.

This is NOT the repo's local phase: it differs on purpose from `RetrieverPhaseTiles.monogenic_signals` (what training and stage 2 use) and from
`CoFigure`: the spectrum is cut to the rings 1-48 and tapered (Tukey, alpha 0.125), so that the maps and the T scores read one and the same
band-limited spectrum and one can say which band carries the place. Do not take it for `localphase`.

Moved as it is from scratch/diag/phase_separation/phase_separation.py (lines 84-320), with the Tukey taper and the band amplitude of
a1_phase_localize.py / pca_groups_raw.py that it calls (`window`, `band_filter`), which the repo cannot import from scratch.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from ExpAndVisualization.core.contract import TILE

HALF: int = 64                                                              # the shift searched: +-64 px
BANDS: Dict[str, Tuple[int, int]] = {'1-4': (1, 4), '1-8': (1, 8), '5-16': (5, 16), '17-48': (17, 48), '5-48': (5, 48),
                                     '1-16': (1, 16), '1-48': (1, 48)}             # separate bands and mixed ones (the lowest rings with the middle)
KIT_CHUNK: int = 1024                                                       # candidates a PhaseKit step
Q_CHUNK: int = 32                                                           # queries a `MapMatcher.score` step (its FFT product is [candidates, queries, 2h, 2w])
TAPER: float = 0.125                                                        # Tukey alpha: the window tapers alpha * TILE / 2 = 16 px at each edge
SCAN_RING: np.ndarray = np.array([1, 2, 4, 8, 16, 32, 64, 127], dtype=np.float64)                  # the mean radial amplitude of the raw tiles
SCAN_AMP: np.ndarray = np.array([132753.3, 101511.7, 70370.5, 33952.7, 11328.8, 3563.9, 895.8, 235.3])
LP_SCALES: Tuple[float, ...] = (8.0, 24.0)                                  # log-Gabor centres (cycles per 256 px) of the local phase
PC_SCALES: Tuple[float, ...] = (4.0, 8.0, 16.0, 32.0)                       # ... of the phase congruency
LG_SIGMA: float = 0.55                                                      # log-Gabor sigma / f0 (about two octaves)
CELL: int = 8                                                               # the maps are averaged over CELL x CELL px: 256 px -> 32 x 32 cells
MAP_SHIFT: int = HALF // CELL                                               # the shift searched over the maps: +-64 px = +-8 cells
LG_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
WINDOWS: Dict[Tuple[int, str], torch.Tensor] = {}
FILTERS: Dict[Tuple[int, int, int, str], torch.Tensor] = {}


def taper_window(n: int, alpha: float) -> np.ndarray:
    """Tukey window [n, n]: 1 inside, a half cosine of alpha * n / 2 px at each edge (nearly 0 at the edge itself)."""
    m: int = int(round(alpha * n / 2))
    ramp: np.ndarray = 0.5 * (1.0 - np.cos(np.pi * (np.arange(m) + 0.5) / m))
    w: np.ndarray = np.ones(n)
    w[:m] = ramp
    w[n - m:] = ramp[::-1]
    return np.outer(w, w)


def window(n: int, device: torch.device) -> torch.Tensor:
    """The Tukey taper [n, n] of the tiles (alpha TAPER) on the device."""
    key: Tuple[int, str] = (n, str(device))
    if key not in WINDOWS:
        WINDOWS[key] = torch.as_tensor(taper_window(n, TAPER), dtype=torch.float32, device=device)
    return WINDOWS[key]


def band_filter(h: int, w: int, lo: int, hi: int, amp: str, device: torch.device) -> torch.Tensor:
    """The amplitude map [h, w] (fft layout): `amp` on the rings lo..hi (integer radius in cycles per 256 px), 0 elsewhere and at 0."""
    key: Tuple[int, int, int, str] = (h, w, lo * 1000 + hi, amp + str(device))
    if key not in FILTERS:
        fy: torch.Tensor = torch.fft.fftfreq(h, device=device)[:, None] * TILE
        fx: torch.Tensor = torch.fft.fftfreq(w, device=device)[None, :] * TILE
        radius: torch.Tensor = torch.hypot(fy, fx)
        ring: torch.Tensor = torch.round(radius)
        keep: torch.Tensor = ((ring >= lo) & (ring <= hi)).float()
        a: torch.Tensor
        if amp == 'ones':
            a = torch.ones_like(radius)
        elif amp == '1/f':
            a = 1.0 / radius.clamp(min=1.0)
        else:
            r: np.ndarray = radius.clamp(min=1.0).double().cpu().numpy()
            a = torch.as_tensor(np.exp(np.interp(np.log(r), np.log(SCAN_RING), np.log(SCAN_AMP))), dtype=torch.float32, device=device)
        FILTERS[key] = keep * a
    return FILTERS[key]


def ring_masks(device: torch.device) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """The flat indices of the 256 x 256 fft bins of the union of the bands, and per band a boolean over those indices."""
    f: torch.Tensor = torch.fft.fftfreq(TILE, device=device) * TILE
    ring: torch.Tensor = torch.round(torch.hypot(f[:, None], f[None, :])).flatten()
    lo: int = min(b[0] for b in BANDS.values())
    hi: int = max(b[1] for b in BANDS.values())
    union: torch.Tensor = torch.nonzero((ring >= lo) & (ring <= hi)).flatten()
    per: Dict[str, torch.Tensor] = {k: (ring[union] >= a) & (ring[union] <= b) for k, (a, b) in BANDS.items()}
    return union, per


def spectra(grey: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    """The fft of grey tiles [n, 256, 256] (mean off, taper) on the bins `union`: complex [n, len(union)] (amplitude and phase)."""
    d: torch.Tensor = (grey - grey.mean(dim=(1, 2), keepdim=True)) * window(TILE, grey.device)
    return torch.fft.fft2(d).flatten(1)[:, union]


def amp_bins(union: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    """The fixed amplitude of each bin of `union` for ones, 1/f and scan (A1's `band_filter`, the same rings)."""
    lo: int = min(b[0] for b in BANDS.values())
    hi: int = max(b[1] for b in BANDS.values())
    return {a: band_filter(TILE, TILE, lo, hi, a, device).flatten()[union] for a in ('ones', '1/f', 'scan')}


def weigh(f: torch.Tensor, amp: str, ab: Dict[str, torch.Tensor]) -> torch.Tensor:
    """What a spectrum [n, u] is correlated as: its own (weighted) or its unit phasors under a fixed amplitude."""
    if amp == 'weighted':
        return f
    return f / f.abs().clamp(min=1e-9) * ab[amp]


def correlate_amp(cand_f: torch.Tensor, query_f: torch.Tensor, union: torch.Tensor, keep: torch.Tensor, amp: str,
                  ab: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Band phase correlation of candidate spectra [c, u] with query spectra [q, u] under amplitude `amp`, the peak within +-HALF px and where:
    fixed a(f): sum a^2 cos(dphi + 2 pi f d) / sum a^2;  weighted: sum |Fc||Fq| cos(...) / sum |Fc||Fq| (the coherence of ExpPcaGroupsRaw).
    1.0 = the same phases at that shift, under every amplitude."""
    c: torch.Tensor = weigh(cand_f, amp, ab)[:, keep]
    q: torch.Tensor = weigh(query_f, amp, ab)[:, keep]
    norm: torch.Tensor
    if amp == 'weighted':
        norm = (c.abs() @ q.abs().T).clamp(min=1e-9)                                     # [c, q]
    else:
        norm = torch.full((c.shape[0], q.shape[0]), float((ab[amp][keep] ** 2).sum()), device=c.device)
    cross: torch.Tensor = c[:, None, :] * q[None, :, :].conj()
    full: torch.Tensor = torch.zeros(cross.shape[0], cross.shape[1], TILE * TILE, dtype=cross.dtype, device=cross.device)
    full[:, :, union[keep]] = cross
    r: torch.Tensor = torch.fft.ifft2(full.view(cross.shape[0], cross.shape[1], TILE, TILE)).real * (TILE * TILE) / norm[:, :, None, None]
    r = torch.roll(r, shifts=(HALF, HALF), dims=(2, 3))[:, :, :2 * HALF + 1, :2 * HALF + 1]
    best: torch.Tensor
    at: torch.Tensor
    best, at = r.flatten(2).max(2)
    return best, at // (2 * HALF + 1) - HALF, at % (2 * HALF + 1) - HALF


def weighed(f: torch.Tensor, keep: torch.Tensor, amp: str, ab: Dict[str, torch.Tensor]) -> torch.Tensor:
    """`weigh` on the bins kept: [n, k]."""
    return weigh(f, amp, ab)[:, keep]


def zero_shift_of(c: torch.Tensor, q: torch.Tensor, keep: torch.Tensor, amp: str, ab: Dict[str, torch.Tensor]) -> torch.Tensor:
    """`zero_shift` of spectra already `weighed`: c [n, k], q [1, k] -> [n]."""
    num: torch.Tensor = (c * q.conj()).real.sum(1)
    den: torch.Tensor = (c.abs() * q.abs()).sum(1) if amp == 'weighted' else (ab[amp][keep] ** 2).sum()
    return num / den


def zero_shift(cand_f: torch.Tensor, query_f: torch.Tensor, keep: torch.Tensor, amp: str, ab: Dict[str, torch.Tensor]) -> torch.Tensor:
    """The score of `correlate_amp` at shift 0 only (no shift searched): [c] for one query [1, u]."""
    return zero_shift_of(weighed(cand_f, keep, amp, ab), weighed(query_f, keep, amp, ab), keep, amp, ab)


def _grid(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    f: torch.Tensor = torch.fft.fftfreq(TILE, device=device) * TILE
    fy: torch.Tensor = f[:, None].expand(TILE, TILE)
    fx: torch.Tensor = f[None, :].expand(TILE, TILE)
    return fy, fx, torch.hypot(fy, fx)


def monogenic(full: torch.Tensor, f0: float) -> torch.Tensor:
    """The monogenic signal of tiles' spectra `full` [n, 256, 256] at log-Gabor centre f0: [n, 3, 256, 256] (even, odd_x, odd_y)."""
    key: str = f'{full.device}|{f0}'
    if key not in LG_CACHE:
        fy: torch.Tensor
        fx: torch.Tensor
        r: torch.Tensor
        fy, fx, r = _grid(full.device)
        rr: torch.Tensor = r.clamp(min=1e-6)
        gab: torch.Tensor = torch.exp(-torch.log(rr / f0) ** 2 / (2 * np.log(LG_SIGMA) ** 2))
        gab[0, 0] = 0.0
        LG_CACHE[key] = (gab.to(torch.complex64), (gab * (1j * fx / rr)).to(torch.complex64), (gab * (1j * fy / rr)).to(torch.complex64))
    g: torch.Tensor
    rx: torch.Tensor
    ry: torch.Tensor
    g, rx, ry = LG_CACHE[key]
    return torch.stack([torch.fft.ifft2(full * k).real for k in (g, rx, ry)], dim=1)


def full_spectra(f: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    full: torch.Tensor = torch.zeros(f.shape[0], TILE * TILE, dtype=f.dtype, device=f.device)
    full[:, union] = f
    return full.view(-1, TILE, TILE)


def pool_cells(m: torch.Tensor) -> torch.Tensor:
    return TF.avg_pool2d(m, CELL)


def rep_maps(f: torch.Tensor, union: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The local-phase and phase-congruency maps of tiles' spectra [n, u]: {'localphase': [n, 3 x len(LP_SCALES), 32, 32],
    'congruency': [n, 3, 32, 32]} (fp16), each map zero-mean and unit-norm (a dot product is a correlation)."""
    full: torch.Tensor = full_spectra(f, union)
    lp: List[torch.Tensor] = []
    f0: float
    for f0 in LP_SCALES:
        m: torch.Tensor = monogenic(full, f0)
        lp.append(m / m.norm(dim=1, keepdim=True).clamp(min=1e-6))                          # the local phase vector: contrast taken out
    acc: torch.Tensor = torch.zeros_like(lp[0])
    amp_sum: torch.Tensor = torch.zeros(full.shape[0], 1, TILE, TILE, device=full.device)
    for f0 in PC_SCALES:
        m = monogenic(full, f0)
        acc += m
        amp_sum += m.norm(dim=1, keepdim=True)
    energy: torch.Tensor = acc.norm(dim=1, keepdim=True)
    noise: torch.Tensor = 0.05 * amp_sum.mean(dim=(2, 3), keepdim=True)                    # a small floor: blank parts give no congruency
    pc: torch.Tensor = (energy - noise).clamp(min=0) / (amp_sum + 1e-6)
    theta: torch.Tensor = torch.atan2(acc[:, 2:3], acc[:, 1:2])
    cong: torch.Tensor = torch.cat([pc, pc * torch.cos(2 * theta), pc * torch.sin(2 * theta)], dim=1)
    out: Dict[str, torch.Tensor] = {}
    name: str
    for name, m in (('localphase', torch.cat(lp, dim=1)), ('congruency', cong)):
        m = pool_cells(m)
        m = m - m.mean(dim=(2, 3), keepdim=True)
        out[name] = (m / m.flatten(1).norm(dim=1)[:, None, None, None].clamp(min=1e-6)).half()
    return out


class MapMatcher:
    """One chunk of candidate maps [c, C, h, w] (unit-norm) against chunks of query maps: the candidates' padded spectrum is made once, on the first searched shift."""

    def __init__(self, cm: torch.Tensor) -> None:
        self.cm: torch.Tensor = cm
        self.fc: Optional[torch.Tensor] = None

    def score(self, qm: torch.Tensor, max_shift: int) -> torch.Tensor:
        """The correlation with query maps [q, C, h, w], the best over shifts within +-max_shift cells (zero-padded, not circular; 0: no shift): [c, q]."""
        if max_shift == 0:
            return self.cm.flatten(1).float() @ qm.flatten(1).float().T
        n: int = 2 * self.cm.shape[-1]
        if self.fc is None:
            self.fc = torch.fft.rfft2(self.cm.float(), s=(n, n))
        fq: torch.Tensor = torch.fft.rfft2(qm.float(), s=(n, n))
        cross: torch.Tensor = torch.einsum('achw,bchw->abhw', self.fc, fq.conj())
        r: torch.Tensor = torch.fft.irfft2(cross, s=(n, n))
        r = torch.roll(r, shifts=(max_shift, max_shift), dims=(2, 3))[:, :, :2 * max_shift + 1, :2 * max_shift + 1]
        return r.flatten(2).max(2).values


def map_score(cm: torch.Tensor, qm: torch.Tensor, max_shift: int) -> torch.Tensor:
    """`MapMatcher(cm).score(qm, max_shift)`: one chunk against one chunk."""
    return MapMatcher(cm).score(qm, max_shift)


def score_maps(cm: torch.Tensor, qm: torch.Tensor, shift: int, measures: Tuple[str, str]) -> Dict[str, torch.Tensor]:
    """Candidate maps [n, C, h, w] against query maps [q, C, h, w]: `measures[0]` at shift 0, `measures[1]` the best within +-`shift` cells; each float32 [q, n] on the maps'
    device. KIT_CHUNK candidates and Q_CHUNK queries a step."""
    out: Dict[str, torch.Tensor] = {m: torch.zeros(len(qm), len(cm), device=cm.device) for m in measures}
    s: int
    t: int
    m: str
    sh: int
    for s in range(0, len(cm), KIT_CHUNK):
        matcher: MapMatcher = MapMatcher(cm[s:s + KIT_CHUNK])
        for t in range(0, len(qm), Q_CHUNK):
            for m, sh in zip(measures, (0, shift)):
                out[m][t:t + Q_CHUNK, s:s + KIT_CHUNK] = matcher.score(qm[t:t + Q_CHUNK], sh).T
    return out
