'''CoAE's view of the simulated photos' pixels on a torch device: the shared implementation is `core/query_sim/device.py` (every step switched by
a `SimStages`); this module is CoAE's use of it, with `COAE_STAGES` (what CoAE makes: no stage shift, the lens inside the framing, the lab's
resolution loss and correlated noise) and the lab's `Shot` / `Geometry`.

    shots = [draw_shot(lab, rng) ...]                          # Sims: the drawn parameters of each view (a worker's job)
    sim   = simulate(base, shots)                              # uint8 [n, H, W, 3] on any device -> uint8 [n, H, W, 3] there
    bases = frames(refs, rows, geos, photo_px)                 # uint8 [m, photo_px, photo_px, 3]: the framed canvases

What `simulate` does, in `Shot`'s order: saturation, brightness / contrast, colour temperature, defocus, chromatic shift, vignette,
resolution loss, noise (the details, the CPU's definitions and the two deliberate differences from them: `device.py`).
`tests/TestCoAE/test_sim_gpu.py` holds the steps against the CPU's.
'''
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from locascope.core.query_sim.config import COAE_STAGES
from locascope.core.query_sim.device import (_SECTOR, FrameSpec, add_noise, area_matrix, blur, brightness_contrast, chromatic,      # noqa: F401
                                             colour_temp, defocus, disk, falloff, frame_chunk, frame_crop, gauss, hsv2rgb, hsv_tables,
                                             resolution_loss, rgb2hsv, saturate, vignette)
from locascope.core.query_sim.device import simulate as simulate_stages
from locascope.training.CoAE.Sims import Geometry, Shot, frame_matrix

#: the reference reads framed at once by `frames` (32 reads as float: 32 x 3 x 1056^2 x 4 B = 0.43 GB)
FRAME_CHUNK: int = 32


def simulate(base: torch.Tensor, shots: Sequence[Shot], noise: bool = True) -> torch.Tensor:
    """The simulated canvases: `base` uint8 [n, H, W, 3] on any device, a shot each -> uint8 [n, H, W, 3] there. `noise` False
    leaves the noise out (the tests' comparison against the CPU). No gradient; not under autocast."""
    return simulate_stages(base, shots, COAE_STAGES, noise)


def frames(refs: torch.Tensor, rows: Sequence[int], geos: Sequence[Geometry], photo_px: int) -> torch.Tensor:
    """The photo canvases of geometries: uint8 [m, photo_px, photo_px, 3], canvas i = `Sims.frame(refs[rows[i]], geos[i],
    photo_px)` made on the device. `refs`: uint8 [n, L, L, 3], the reference reads. The identity is the centre crop (the
    scan's own pixels, no resampling: bit for bit the CPU's). Any other: the framing by bicubic resampling (a = -0.75, as
    cv2.INTER_CUBIC; the edge mirrored with its border pixel, as cv2.BORDER_REFLECT), rounded; then, when k1 or k2 is not 0, the
    lens distortion by bilinear resampling at `apply_distortion`'s coordinates (clipped to the canvas), rounded. Two resamplings
    in the CPU's order. NOT bit for bit cv2's (cv2 rounds the source coordinates to 1 / 32 px and interpolates in fixed point)."""
    big: int = refs.shape[1]
    dev: torch.device = refs.device
    out_hw: Tuple[int, int] = (photo_px, photo_px)
    out: torch.Tensor = torch.empty((len(rows), photo_px, photo_px, 3), dtype=torch.uint8, device=dev)
    ident: List[int] = [i for i, g in enumerate(geos) if g == Geometry()]
    moved: List[int] = [i for i, g in enumerate(geos) if g != Geometry()]
    if ident:
        out[torch.tensor(ident, device=dev)] = frame_crop(refs, [rows[i] for i in ident], out_hw)
    for c in range(0, len(moved), FRAME_CHUNK):
        part: List[int] = moved[c:c + FRAME_CHUNK]
        specs: List[FrameSpec] = [FrameSpec(frame_matrix(geos[i], big, photo_px), geos[i].stage, geos[i].k1, geos[i].k2, False) for i in part]
        out[torch.tensor(part, device=dev)] = frame_chunk(refs, [rows[i] for i in part], specs, out_hw, COAE_STAGES)
    return out
