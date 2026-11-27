'''The simulated photos' pixels, made on a torch device: THE one implementation of the sensor stage and the framing, for CoAE's views
(`training/CoAE/GpuSims.py`: square canvases, the lab's resolution loss and correlated noise) and for the FoV's photos
(`develop`: the rectangular sensor, the stage shift, the lens after the colour). Every step is switched by a `SimStages`
(`config.py`): a step that is off leaves the image as it was.

    x     = simulate(base, shots, stages, sensor=(w, h))            # uint8 [n, H, W, 3] -> uint8 [n, h, w, 3]
    out   = frame_chunk(refs, rows, specs, out_hw, stages)          # CoAE's framing of reference reads
    photo, twin = develop(raws, params, cfg, sensor, stages, dev)   # the FoV's photos from their oversized reads

What `simulate` does, in this order: saturation, brightness / contrast, colour temperature, lens (when `lens_after_colour`), defocus,
chromatic shift, the crop to the sensor (when `sensor` is given), vignette, resolution loss, noise. Every step is made on whole numbers
(float32 holding 0..255) and ends as the CPU's step ends: clipped and cut down to a whole number (`np.clip(...).astype(np.uint8)`), or
rounded where cv2 rounds a uint8 result. One view's output is decided by its own base and its own shot alone: no step reads another
view of the batch (a mean or an sd is each canvas's own), and the noise of a view is a `torch.Generator` seeded with its `noise_seed`
(the global torch random state is not touched). Everything runs in float32 and not under autocast.

`develop` has NO codec: there is no JPEG on the device, and no CPU fallback; the twin is the same call with the photometric stages off
(`config.twin_of`): the one read, the one warp, the crop to the sensor.

DIFFERENCES from the CPU's pipeline (`pipeline._apply_params`), taken as a little extra noise in the simulated photos: the noise is
`torch.randn` (the same distribution, other values than numpy's stream); the resampling (the scene stage, the lens, CoAE's framing) is
torch's (cv2 rounds the source coordinates to 1 / 32 px and works in fixed point, torch does not); and the scene stage's rotation by the
jitter angle, the scale and the stage shift are ONE bilinear resampling here (the CPU makes three, each rounded).

SATURATION follows cv2's 8-bit HSV round trip, which `apply_color` runs (`core/query_sim/augment/color.py`: cv2.cvtColor RGB2HSV and
HSV2RGB, not the _FULL pair, so H is 0..179; the middle: S x saturation clipped to 255, H and V as they are, cut to a whole number as
`.astype(np.uint8)`; installed OpenCV 4.10.0.84). `rgb2hsv` and `hsv2rgb` are the arithmetic of OpenCV 4.x's
`modules/imgproc/src/color_hsv.simd.hpp` as the main conversation read it from the 4.x branch (not necessarily the 4.10.0 release):
the integer division tables, the integer RGB -> HSV, and a float32 HSV -> RGB, every step one float32 operation in cv2's order. Not
confirmed by reading: `saturate_cast<int>(double)`'s rounding, the max / min definition, which code is FULL, whether cv2's SIMD
path uses FMA. `tests/TestCoAE/test_sim_gpu.py` t_d_saturation compares them against `cv2.cvtColor` on every colour.
'''
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from locascope.core.query_sim.config import DomainGapConfig, SimStages, twin_of
from locascope.core.query_sim.pipeline import lens_margin

#: the canvases `develop` works on at once (a float32 oversized read is 3 x 4 B a pixel)
DEVELOP_CHUNK: int = 8


def _u8(x: torch.Tensor) -> torch.Tensor:
    """What numpy's `np.clip(x, 0, 255).astype(np.uint8)` leaves: clipped, cut down to a whole number (still float32)."""
    return x.clamp_(0.0, 255.0).floor_()


def _col(shots: Sequence[Any], name: str, like: torch.Tensor) -> torch.Tensor:
    """A parameter of every shot, float64 [n, 1, 1, 1] on the device (float64: the gain is formed as numpy forms it, then cast)."""
    return torch.tensor([getattr(s, name) for s in shots], dtype=torch.float64, device=like.device).view(-1, 1, 1, 1)


# ── saturation: cv2's 8-bit HSV ──────────────────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def hsv_tables() -> Tuple[np.ndarray, np.ndarray]:
    """cv2's 8-bit RGB -> HSV division tables (color_hsv.simd.hpp, hsv_shift 12), int32 [256] each, entry 0 = 0:
    sdiv[i] = round((255 << 12) / i), hdiv[i] = round((180 << 12) / (6 i)). No quotient is a half (255 x 2^13 / i and
    15 x 2^14 / i are odd integers for no i <= 255), so any round-to-nearest gives these tables."""
    i: np.ndarray = np.arange(1, 256, dtype=np.float64)
    sdiv: np.ndarray = np.zeros(256, np.int32)
    hdiv: np.ndarray = np.zeros(256, np.int32)
    sdiv[1:] = np.rint((255 << 12) / i)
    hdiv[1:] = np.rint((180 << 12) / (6.0 * i))
    return sdiv, hdiv


def rgb2hsv(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """cv2.cvtColor(uint8 RGB, COLOR_RGB2HSV): (h 0..179, s 0..255, v 0..255), int [n, H, W], in whole-number arithmetic.
    `x`: float32 [n, 3, H, W] of whole numbers 0..255."""
    sdiv_np, hdiv_np = hsv_tables()
    sdiv: torch.Tensor = torch.as_tensor(sdiv_np, device=x.device)
    hdiv: torch.Tensor = torch.as_tensor(hdiv_np, device=x.device)
    r: torch.Tensor = x[:, 0].to(torch.int32)
    g: torch.Tensor = x[:, 1].to(torch.int32)
    b: torch.Tensor = x[:, 2].to(torch.int32)
    v: torch.Tensor = torch.maximum(torch.maximum(r, g), b)
    diff: torch.Tensor = v - torch.minimum(torch.minimum(r, g), b)
    s: torch.Tensor = (diff * sdiv[v.long()] + (1 << 11)) >> 12
    h: torch.Tensor = torch.where(v == r, g - b, torch.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * hdiv[diff.long()] + (1 << 11)) >> 12                       # >> of a signed int: arithmetic, as C's
    h = h + torch.where(h < 0, 180, 0)
    return h, s, v


#: HSV2RGB_native's sector table: (b, g, r) as indices into tab = (v, v (1 - s), v (1 - s h), v (1 - s (1 - h)))
_SECTOR: Tuple[Tuple[int, int, int], ...] = ((1, 3, 0), (1, 0, 2), (3, 0, 1), (0, 2, 1), (0, 1, 3), (2, 1, 0))


def hsv2rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """cv2.cvtColor(uint8 HSV, COLOR_HSV2RGB) of whole-number h (0..179), s, v (0..255) [n, H, W] -> float32 [n, 3, H, W] of
    whole numbers: every step one float32 operation, in cv2's order; the result x 255 cut toward zero (cv2's SIMD path; the
    few pixels of a row's scalar tail are rounded by cv2 instead: none at a width that is a multiple of 64)."""
    f32: torch.dtype = torch.float32
    one: torch.Tensor = torch.tensor(1.0, dtype=f32, device=h.device)
    k: torch.Tensor = one / 255.0                                       # the float32 constant 1.f / 255: s, v are MULTIPLIED by it
    hscale: torch.Tensor = torch.tensor(6.0, dtype=f32, device=h.device) / torch.tensor(180.0, dtype=f32, device=h.device)   # cv2's hscale = 6.f / hrange, a float32 division
    hf: torch.Tensor = h.to(f32) * hscale
    sf: torch.Tensor = s.to(f32) * k
    vf: torch.Tensor = v.to(f32) * k
    sector: torch.Tensor = torch.floor(hf)
    fr: torch.Tensor = hf - sector
    sec: torch.Tensor = sector.long() % 6                               # python's %: 0..5 for a negative too
    tab: torch.Tensor = torch.stack([vf, vf * (1 - sf), vf * (1 - sf * fr), vf * (1 - sf * (1 - fr))], dim=1)     # [n, 4, H, W]
    lut: torch.Tensor = torch.tensor(_SECTOR, device=h.device)          # [6, 3]: (b, g, r)
    idx: torch.Tensor = lut[sec]                                        # [n, H, W, 3]
    bgr: torch.Tensor = torch.gather(tab, 1, idx.permute(0, 3, 1, 2))   # [n, 3, H, W] = (b, g, r)
    bgr = torch.where((s == 0)[:, None], vf[:, None], bgr)              # s == 0: b = g = r = v
    return torch.trunc(bgr.flip(1) * 255.0).clamp_(0.0, 255.0)          # (r, g, b)


def saturate(x: torch.Tensor, sats: Sequence[float]) -> torch.Tensor:
    """`apply_color(img, brightness=0, contrast=1.0, saturation=)`: cv2's 8-bit RGB -> HSV, S x saturation in float32 (clipped
    to 255, cut down to a whole number as `.astype(np.uint8)` does), H and V as they are, cv2's 8-bit HSV -> RGB. The round
    trip is made at saturation 1 too, as the CPU makes it."""
    h, s, v = rgb2hsv(x)
    sat: torch.Tensor = torch.tensor(list(sats), dtype=torch.float32, device=x.device).view(-1, 1, 1)
    s2: torch.Tensor = torch.floor((s.to(torch.float32) * sat).clamp(0.0, 255.0)).to(torch.int32)
    return hsv2rgb(h, s2, v)


# ── the other sensor steps ───────────────────────────────────────────────────────────────────────────────────────────────

def brightness_contrast(x: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """`apply_brightness_contrast`: x (1 + b), then (x - mean) (1 + c) + mean about the mean of the whole canvas, all channels;
    b == c == 0 leaves the image (as the CPU returns it untouched)."""
    y: torch.Tensor = x * (1.0 + b).float()
    m: torch.Tensor = (y.sum(dim=(1, 2, 3), keepdim=True, dtype=torch.float64) / (y.shape[1] * y.shape[2] * y.shape[3])).float()
    y = _u8((y - m) * (1.0 + c).float() + m)
    return torch.where((b == 0.0) & (c == 0.0), x, y)


def colour_temp(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """`apply_color_temp`: R (1 + t), B (1 - t), G as it is."""
    g: torch.Tensor = torch.cat([1.0 + t, torch.ones_like(t), 1.0 - t], dim=1).float()      # [n, 3, 1, 1]
    return _u8(x * g)


@lru_cache(maxsize=8)
def disk(radius: int) -> np.ndarray:
    """`apply_defocus`'s kernel before its normalisation, by the same cv2 call (cv2's own rasterisation of the disk): uint8 0 / 1."""
    k: np.ndarray = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
    cv2.circle(k, (radius, radius), radius, 1, -1)
    return k


def defocus(x: torch.Tensor, radius: int) -> torch.Tensor:
    """`apply_defocus` (cv2.filter2D, its default border BORDER_REFLECT_101 = torch's 'reflect'): the disk's SUM first (whole numbers:
    exact in float32 whatever the convolution algorithm), then / its count, rounded as filter2D rounds a uint8 result."""
    k: np.ndarray = disk(radius)
    w: torch.Tensor = torch.as_tensor(k, dtype=torch.float32, device=x.device)[None, None].expand(3, 1, -1, -1).contiguous()
    s: torch.Tensor = F.conv2d(F.pad(x, (radius,) * 4, mode='reflect'), w, groups=3)
    return torch.round(s / float(k.sum())).clamp_(0.0, 255.0)


def chromatic(x: torch.Tensor, shift: int) -> torch.Tensor:
    """`apply_chromatic`: R moved `shift` px right, B left (whole px: no resampling), the edge mirrored WITH its border pixel
    (cv2.BORDER_REFLECT: index -k -> k - 1, W - 1 + k -> W - k)."""
    wd: int = x.shape[-1]
    out: torch.Tensor = x.clone()
    out[:, 0] = torch.cat([x[:, 0, :, :shift].flip(-1), x[:, 0, :, :wd - shift]], dim=-1)
    out[:, 2] = torch.cat([x[:, 2, :, shift:], x[:, 2, :, wd - shift:].flip(-1)], dim=-1)
    return out


_FALL: Dict[Tuple[int, int, str], torch.Tensor] = {}


def falloff(h: int, w: int, device: torch.device) -> torch.Tensor:
    """`augment.field._vignette_falloff` (its formula: the centre is (w / 2, h / 2), sigma 0.8 of the smaller half side), float64
    [h, w] on the device, kept a size and device."""
    key: Tuple[int, int, str] = (h, w, str(device))
    if key not in _FALL:
        xs: torch.Tensor = torch.arange(w, dtype=torch.float64, device=device) - w / 2.0
        ys: torch.Tensor = torch.arange(h, dtype=torch.float64, device=device) - h / 2.0
        sigma: float = min(w / 2.0, h / 2.0) * 0.8
        _FALL[key] = torch.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2 * sigma ** 2))
    return _FALL[key]


def vignette(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`apply_vignette`: x ((1 - v) + v falloff); v == 0 is the gain 1."""
    gain: torch.Tensor = ((1.0 - v) + v * falloff(x.shape[-2], x.shape[-1], x.device)).float()   # [n, 1, H, W]
    return _u8(x * gain)


@lru_cache(maxsize=64)
def area_matrix(n_src: int, n_dst: int) -> np.ndarray:
    """cv2.INTER_AREA along one axis when shrinking: float32 [n_dst, n_src], row d the share of each source pixel in
    [d r, (d + 1) r), r = n_src / n_dst (rows sum to 1)."""
    r: float = n_src / n_dst
    lo: np.ndarray = np.arange(n_dst, dtype=np.float64)[:, None] * r
    j: np.ndarray = np.arange(n_src, dtype=np.float64)[None, :]
    return (np.clip(np.minimum(lo + r, j + 1) - np.maximum(lo, j), 0.0, None) / r).astype(np.float32)


def resolution_loss(x: torch.Tensor, s: float) -> torch.Tensor:
    """The lab's resolution loss of one canvas [1, 3, H, W] (the CPU's: cv2.resize INTER_AREA down, INTER_CUBIC back; tests/TestCoAE/test_sim_gpu.py holds it): to (round(H / s), round(W / s)) by area average, back by bicubic
    (a = -0.75, half-pixel centres, the edge repeated: cv2.INTER_CUBIC = F.interpolate 'bicubic', align_corners False): the
    area average rounded half up (cv2's whole-number path at a ratio of exactly 2 is (sum + 2) >> 2; at any other ratio a half
    does not occur), the bicubic result rounded. s <= 1: as it is."""
    if s <= 1.0:
        return x
    h: int = x.shape[-2]
    w: int = x.shape[-1]
    a_h: torch.Tensor = torch.as_tensor(area_matrix(h, max(1, round(h / s))), device=x.device)
    a_w: torch.Tensor = torch.as_tensor(area_matrix(w, max(1, round(w / s))), device=x.device)
    small: torch.Tensor = torch.floor(torch.einsum('ih,nchw,jw->ncij', a_h, x, a_w) + 0.5).clamp_(0.0, 255.0)
    return torch.round(F.interpolate(small, size=(h, w), mode='bicubic', align_corners=False)).clamp_(0.0, 255.0)


@lru_cache(maxsize=8)
def gauss(sigma: float) -> np.ndarray:
    """cv2.GaussianBlur(float image, (0, 0), sigma)'s 1-D kernel: the size cv2 takes for a float image, round(8 sigma + 1) | 1,
    and cv2's own coefficients (cv2.getGaussianKernel)."""
    size: int = int(round(sigma * 8 + 1)) | 1
    return cv2.getGaussianKernel(size, sigma, cv2.CV_32F).ravel()


def blur(z: torch.Tensor, sigma: float) -> torch.Tensor:
    """cv2.GaussianBlur of a float [3, H, W] (separable, BORDER_REFLECT_101), tap by tap in a fixed order (no cuDNN: the same
    bits every run)."""
    k: np.ndarray = gauss(sigma)
    half: int = len(k) // 2
    h: int = z.shape[-2]
    w: int = z.shape[-1]
    p: torch.Tensor = F.pad(z[None], (half,) * 4, mode='reflect')[0]
    rows: torch.Tensor = sum(float(k[t]) * p[:, :, t:t + w] for t in range(len(k)))          # [3, H + 2 half, W]
    return sum(float(k[t]) * rows[:, t:t + h, :] for t in range(len(k)))


def add_noise(x: torch.Tensor, shots: Sequence[Any], gen: torch.Generator) -> torch.Tensor:
    """`apply_noise` / the lab's correlated noise: each canvas its own stream (`gen` seeded with the shot's `noise_seed`),
    unit normal [3, H, W]; with `noise_corr` blurred and brought back to unit sd (the canvas's own, population sd); times
    `noise_sigma`, added, `_u8`. Another stream than numpy's: the same distribution, other values."""
    for i, s in enumerate(shots):
        if s.noise_sigma <= 0:
            continue
        gen.manual_seed(s.noise_seed)
        z: torch.Tensor = torch.randn(x.shape[1:], generator=gen, device=x.device, dtype=torch.float32)
        if s.noise_corr > 0:
            z = blur(z, s.noise_corr)
            z = z / (z.std(unbiased=False) + 1e-9)
        x[i] = _u8(x[i] + s.noise_sigma * z)
    return x


def _each(x: torch.Tensor, values: Sequence[int], fn: Callable[[torch.Tensor, int], torch.Tensor]) -> torch.Tensor:
    """`fn(rows, v)` on the rows of each distinct value v > 0 (a few a batch: a lab's constant)."""
    for v in sorted({v for v in values if v > 0}):
        idx: torch.Tensor = torch.tensor([i for i, u in enumerate(values) if u == v], device=x.device)
        x[idx] = fn(x[idx], v)
    return x



# ── the lens, the crop, the resampling ───────────────────────────────────────────────────────────────────────────────────

def centre_crop(x: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    """`pipeline._centre_crop` of [n, 3, H, W] to (h, w): the frame as it is when it is not larger in either side."""
    h, w = hw
    big_h, big_w = x.shape[-2], x.shape[-1]
    if big_w <= w and big_h <= h:
        return x
    y0: int = max(0, (big_h - h) // 2)
    x0: int = max(0, (big_w - w) // 2)
    return x[..., y0:y0 + min(h, big_h), x0:x0 + min(w, big_w)]


def lens(x: torch.Tensor, k: torch.Tensor, sensor_hw: Tuple[int, int]) -> torch.Tensor:
    """`apply_distortion` of [n, 3, H, W]: the frame's centre, the coordinates normalised by the SENSOR's half sides (`sensor_hw` = (h, w);
    the frame is the sensor when it has no margin), bilinear resampling at the coordinates clipped to the frame, rounded. `k`: float32
    [n, 2] (k1, k2); a row with both 0 is left as it is."""
    sel: torch.Tensor = (k != 0).any(dim=1)
    if not bool(sel.any()):
        return x
    h, w = x.shape[-2], x.shape[-1]
    cx: float = (w - 1) / 2.0
    cy: float = (h - 1) / 2.0
    nx: float = (sensor_hw[1] - 1) / 2.0
    ny: float = (sensor_hw[0] - 1) / 2.0
    qx: torch.Tensor = torch.arange(w, dtype=torch.float32, device=x.device)
    qy: torch.Tensor = torch.arange(h, dtype=torch.float32, device=x.device)
    xn: torch.Tensor = ((qx - cx) / (nx + 1e-6))[None, None, :]
    yn: torch.Tensor = ((qy - cy) / (ny + 1e-6))[None, :, None]
    r2: torch.Tensor = xn ** 2 + yn ** 2                                                                       # [1, H, W]
    fac: torch.Tensor = 1.0 + k[sel, 0, None, None] * r2 + k[sel, 1, None, None] * r2 ** 2                     # [l, H, W]
    fac = torch.where(fac.abs() < 1e-6, torch.full_like(fac, 1e-6), fac)
    lx: torch.Tensor = (xn / fac * nx + cx).clamp(0.0, w - 1.0)
    ly: torch.Tensor = (yn / fac * ny + cy).clamp(0.0, h - 1.0)
    grid: torch.Tensor = torch.stack([(2.0 * lx + 1.0) / w - 1.0, (2.0 * ly + 1.0) / h - 1.0], dim=-1)
    out: torch.Tensor = x.clone()
    out[sel] = torch.round(F.grid_sample(x[sel], grid, mode='bilinear', padding_mode='border', align_corners=False)).clamp_(0.0, 255.0)
    return out


def resample(src: torch.Tensor, mats: torch.Tensor, out_hw: Tuple[int, int], mode: str) -> torch.Tensor:
    """`src` float32 [m, 3, H, W] sampled at `mats` [m, 2, 3] float64 (output pixel INDEX (x, y, 1) -> index into the source; the edge mirrored
    with its border pixel, as cv2.BORDER_REFLECT), `mode` 'bicubic' (a = -0.75, as cv2.INTER_CUBIC) or 'bilinear'; rounded: float32 [m, 3, h, w]."""
    height, width = src.shape[-2], src.shape[-1]
    out_h, out_w = out_hw
    p: torch.Tensor = torch.arange(out_w, dtype=torch.float64, device=src.device)
    q: torch.Tensor = torch.arange(out_h, dtype=torch.float64, device=src.device)
    ones: torch.Tensor = torch.ones((out_h, out_w), dtype=torch.float64, device=src.device)
    dst: torch.Tensor = torch.stack([p[None, :] * ones, q[:, None] * ones, ones], dim=-1)                       # [h, w, 3]: (x, y, 1)
    sxy: torch.Tensor = torch.einsum('mij,hwj->mhwi', mats, dst)                                                # source index (x, y)
    size: torch.Tensor = torch.tensor([float(width), float(height)], dtype=torch.float64, device=src.device)
    grid: torch.Tensor = ((2.0 * sxy + 1.0) / size - 1.0).float()                                               # align_corners False
    return torch.round(F.grid_sample(src, grid, mode=mode, padding_mode='reflection', align_corners=False)).clamp_(0.0, 255.0)


# ── the sensor stage ─────────────────────────────────────────────────────────────────────────────────────────────────────

_GEN: Dict[str, torch.Generator] = {}
_NOISE_LOCK: threading.Lock = threading.Lock()                          # one generator a device, reseeded for each canvas: one thread at a time


def simulate(base: torch.Tensor, shots: Sequence[Any], stages: SimStages, noise: bool = True,
             sensor: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """The simulated canvases: `base` uint8 [n, H, W, 3] on any device, a shot each -> uint8 [n, h, w, 3] there. A shot has `saturation`,
    `brightness`, `contrast`, `color_temp`, `defocus`, `chromatic`, `vignette`, `res_loss`, `noise_sigma`, `noise_corr`, `noise_seed` and,
    for a lens after the colour, `k1`, `k2`. `stages` says which steps are made (module docstring); `noise` False leaves the noise out
    (a test's comparison). `sensor` = (w, h): the frame is cut to it after the chromatic shift (`h, w` = H, W without it) and the lens
    is normalised by it. No gradient; not under autocast."""
    if len(shots) != base.shape[0]:
        raise ValueError(f'{len(shots)} shots for {base.shape[0]} canvases')
    with torch.no_grad():
        x: torch.Tensor = base.permute(0, 3, 1, 2).float()                 # [n, 3, H, W], whole numbers
        sensor_hw: Tuple[int, int] = (x.shape[-2], x.shape[-1]) if sensor is None else (int(sensor[1]), int(sensor[0]))
        if stages.saturation:
            x = saturate(x, [s.saturation for s in shots])
        if stages.brightness_contrast:
            x = brightness_contrast(x, _col(shots, 'brightness', x), _col(shots, 'contrast', x))
        if stages.colour_temp:
            x = colour_temp(x, _col(shots, 'color_temp', x))
        if stages.lens and stages.lens_after_colour:
            x = lens(x, torch.tensor([[s.k1, s.k2] for s in shots], dtype=torch.float32, device=x.device), sensor_hw)
        if stages.defocus:
            x = _each(x, [s.defocus for s in shots], defocus)
        if stages.chromatic:
            x = _each(x, [s.chromatic for s in shots], chromatic)
        if sensor is not None:
            x = centre_crop(x, sensor_hw)
        if stages.vignette:
            x = vignette(x, _col(shots, 'vignette', x))
        if stages.resolution_loss:
            for i, s in enumerate(shots):
                if s.res_loss > 1.0:
                    x[i:i + 1] = resolution_loss(x[i:i + 1], s.res_loss)
        if stages.noise and noise:
            key: str = str(base.device)
            with _NOISE_LOCK:
                if key not in _GEN:
                    _GEN[key] = torch.Generator(device=base.device)
                x = add_noise(x, shots, _GEN[key])
        return x.permute(0, 2, 3, 1).to(torch.uint8).contiguous()


# ── CoAE's framing: reference reads -> canvases ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FrameSpec:
    """One canvas's framing: `matrix` float64 [2, 3] (canvas pixel INDEX (x, y, 1) -> index into the reference read), `stage` (dx, dy) whole
    canvas px of stage jitter, `k1`, `k2` the lens distortion after the framing, `identity` True when the canvas is the centre crop of the read."""
    matrix: np.ndarray
    stage: Tuple[float, float]
    k1: float
    k2: float
    identity: bool


def frame_crop(refs: torch.Tensor, rows: Sequence[int], out_hw: Tuple[int, int]) -> torch.Tensor:
    """The centre crops (the scan's own pixels, no resampling) of the reads `rows` of `refs` uint8 [n, H, W, 3] to (h, w)."""
    out_h, out_w = out_hw
    y0: int = refs.shape[1] // 2 - out_h // 2
    x0: int = refs.shape[2] // 2 - out_w // 2
    return refs[torch.tensor(list(rows), device=refs.device), y0:y0 + out_h, x0:x0 + out_w]


def frame_chunk(refs: torch.Tensor, rows: Sequence[int], specs: Sequence[FrameSpec], out_hw: Tuple[int, int], stages: SimStages) -> torch.Tensor:
    """The framed canvases of `specs` (not identities), uint8 [m, h, w, 3]: the framing by bicubic resampling of the reads `rows`, rounded
    (with `stages.stage_shift`, the canvas moved by its whole-pixel `stage`); then, with `stages.lens` and not `lens_after_colour`, the lens
    distortion for the rows whose k1 or k2 is not 0 (the canvas is the sensor). Two resamplings, in the CPU's order. `stages.framing` False:
    the centre crops."""
    if not stages.framing:
        return frame_crop(refs, rows, out_hw)
    dev: torch.device = refs.device
    src: torch.Tensor = refs[torch.tensor(list(rows), device=dev)].permute(0, 3, 1, 2).float()                  # [m, 3, H, W]
    mats_np: np.ndarray = np.stack([s.matrix for s in specs]).copy()
    if stages.stage_shift:
        for i, s in enumerate(specs):
            mats_np[i, :, 2] -= mats_np[i, :, :2] @ np.array([s.stage[0], s.stage[1]], dtype=np.float64)
    img: torch.Tensor = resample(src, torch.tensor(mats_np, dtype=torch.float64, device=dev), out_hw, 'bicubic')
    if stages.lens and not stages.lens_after_colour:
        k: torch.Tensor = torch.tensor([[s.k1, s.k2] for s in specs], dtype=torch.float32, device=dev)
        img = lens(img, k, out_hw)
    return img.permute(0, 2, 3, 1).to(torch.uint8)


# ── the FoV's photos: oversized reads -> sensor photos and their twins ───────────────────────────────────────────────────

@dataclass(frozen=True)
class SensorShot:
    """What `simulate` needs of one FoV's drawn parameters (`pipeline._sample_params`)."""
    saturation: float
    brightness: float
    contrast: float
    color_temp: float
    defocus: int
    chromatic: int
    vignette: float
    res_loss: float
    noise_sigma: float
    noise_corr: float
    noise_seed: int
    k1: float
    k2: float


def shot_of(p: Dict[str, Any]) -> SensorShot:
    """The `SensorShot` of a FoV's parameters."""
    return SensorShot(float(p['saturation']), float(p['brightness']), float(p['contrast']), float(p['color_temp']), int(p['defocus_radius']),
                      int(p['chromatic_shift']), float(p['vignette_strength']), 1.0, float(p['noise_sigma']), 0.0, int(p['noise_seed']),
                      float(p['distortion_k1']), float(p['distortion_k2']))


def _translate(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def scene_matrix(p: Dict[str, Any], hw: Tuple[int, int], crop_wh: Tuple[int, int], framing: bool, shifting: bool) -> Tuple[np.ndarray, int]:
    """`(matrix, k)` of the scene stage of one FoV on a read of (H, W) = `hw` already turned by `k` quarter turns: float64 [2, 3] from the index
    of a pixel of the crop (`crop_wh` = (w, h), the sensor and its lens margin, centred: `_centre_crop`) to the index in the turned read, ONE
    map for what `_apply_params` does in three: the rest of the rotation (`rot_deg + angle_jitter`, about the centre), the scale (cv2.resize's
    coordinates, then the centre crop or the reflected pad back to the read's size) and the stage shift. `k` is the nearest quarter turn of
    the angle (a lossless turn on the CPU as well)."""
    height, width = hw
    crop_w, crop_h = crop_wh
    out: np.ndarray = _translate(float(max(0, (width - crop_w) // 2)), float(max(0, (height - crop_h) // 2)))      # crop pixel -> read pixel
    if shifting:
        out = _translate(-float(p['stage_shift_dx']), -float(p['stage_shift_dy'])) @ out
    resid: float = 0.0
    k: int = 0
    if framing:
        s: float = float(p['scale'])
        if s != 1.0:
            new_w: int = max(1, int(round(width * s)))
            new_h: int = max(1, int(round(height * s)))
            off_x: int = (new_w - width) // 2 if s > 1.0 else -((width - new_w) // 2)
            off_y: int = (new_h - height) // 2 if s > 1.0 else -((height - new_h) // 2)
            fx: float = new_w / width
            fy: float = new_h / height
            scale: np.ndarray = np.array([[1.0 / fx, 0.0, (off_x + 0.5) / fx - 0.5], [0.0, 1.0 / fy, (off_y + 0.5) / fy - 0.5], [0.0, 0.0, 1.0]])
            out = scale @ out
        angle: float = float(p['rot_deg']) + float(p['angle_jitter'])
        k = int(round(angle / 90.0)) % 4
        resid = angle - 90.0 * round(angle / 90.0)
        if abs(resid) < 1e-12:
            resid = 0.0
        if resid != 0.0:
            a: float = math.radians(resid)
            c: float = math.cos(a)
            sn: float = math.sin(a)
            ctr: Tuple[float, float] = ((width - 1) / 2.0, (height - 1) / 2.0)
            rot: np.ndarray = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
            out = _translate(ctr[0], ctr[1]) @ rot @ _translate(-ctr[0], -ctr[1]) @ out
    return out[:2], k


def develop(raws: Sequence[np.ndarray], params: Sequence[Dict[str, Any]], cfg: DomainGapConfig, sensor: Tuple[int, int],
            stages: SimStages, device: torch.device) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """`(photos, twins)`, uint8 [h, w, 3] arrays, of the oversized reads `raws` with their drawn `params` (`pipeline._sample_params`; every
    value in them is used as it was drawn, the JPEG quality is not: there is no codec): the scene stage (rotation, scale, stage shift:
    one resampling), the crop to the sensor and its lens margin, the sensor stage as `stages` says, on `device`, a chunk of reads at a time.
    `cfg` decides what the recipe's gap allows: `photometric` False leaves the photo as its twin, `geometric` False the framing, a
    `stage_shift_max` of 0 the stage shift. The twin is the same crop with the photometric stages off (`config.twin_of`)."""
    sensor_w, sensor_h = int(sensor[0]), int(sensor[1])
    margin_x, margin_y = lens_margin(cfg, (sensor_w, sensor_h))
    crop_wh: Tuple[int, int] = (sensor_w + 2 * margin_x, sensor_h + 2 * margin_y)
    photo_stages: SimStages = stages if cfg.photometric else twin_of(stages)
    twin_stages: SimStages = twin_of(stages)
    framing: bool = stages.framing and cfg.geometric
    shifting: bool = stages.stage_shift and cfg.stage_shift_max > 0
    photos: List[Optional[np.ndarray]] = [None] * len(raws)
    twins: List[Optional[np.ndarray]] = [None] * len(raws)
    by_shape: Dict[Tuple[int, ...], List[int]] = {}
    for i, raw in enumerate(raws):
        by_shape.setdefault(tuple(raw.shape), []).append(i)
    for shape, members in by_shape.items():
        for c in range(0, len(members), DEVELOP_CHUNK):
            idx: List[int] = members[c:c + DEVELOP_CHUNK]
            x: torch.Tensor = torch.from_numpy(np.stack([raws[i] for i in idx])).to(device).permute(0, 3, 1, 2).float()      # [n, 3, H, W]
            mats: List[np.ndarray] = []
            turns: List[int] = []
            for i in idx:
                m, k = scene_matrix(params[i], (shape[0], shape[1]), crop_wh, framing, shifting)
                if k % 2 == 1 and shape[0] != shape[1]:
                    raise ValueError(f'a quarter turn of a read that is not square {shape[:2]}: the read of a turning exposure is the bounding square')
                mats.append(m)
                turns.append(k)
            for k in sorted({k for k in turns if k}):
                rows: torch.Tensor = torch.tensor([j for j, t in enumerate(turns) if t == k], device=device)
                x[rows] = torch.rot90(x[rows], k, dims=(-2, -1))
            out_hw: Tuple[int, int] = (min(shape[0], crop_wh[1]), min(shape[1], crop_wh[0]))
            scene: torch.Tensor = resample(x, torch.tensor(np.stack(mats), dtype=torch.float64, device=device), out_hw, 'bilinear')
            base: torch.Tensor = scene.permute(0, 2, 3, 1).to(torch.uint8).contiguous()
            shots: List[SensorShot] = [shot_of(params[i]) for i in idx]
            photo: np.ndarray = simulate(base, shots, photo_stages, sensor=(sensor_w, sensor_h)).cpu().numpy()
            twin: np.ndarray = photo.copy() if photo_stages == twin_stages else simulate(base, shots, twin_stages, sensor=(sensor_w, sensor_h)).cpu().numpy()
            for j, i in enumerate(idx):
                photos[i] = photo[j]
                twins[i] = twin[j]
    return [p for p in photos if p is not None], [t for t in twins if t is not None]
