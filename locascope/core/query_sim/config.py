"""The domain gap a microscope photo carries: what is done to the pixels.

Every knob is expressed as a `(lo, hi)` range so each photo (`Render`) can
sample per FOV. For a fixed / deterministic run, set `lo == hi`.

NOT the sensor and NOT the magnification. Both are the camera's
(`Render(reader, sensor, cfg, ds=...)`), given in whole pixels and as a
downsample, so the same gap can be put on any sensor at any objective.
"""

from dataclasses import dataclass, replace
from typing import Tuple

from locascope.core.config.ConfigIdentity import IdentifiedConfig, register


@register('domain-gap')
@dataclass(frozen=True)
class DomainGapConfig(IdentifiedConfig):
    # ── Geometry ──────────────────────────────────────────────────────────────
    rotation_choices: Tuple[int, ...] = (0, 90, 180, 270)
    angle_jitter_deg: float = 3.0
    scale_range:      Tuple[float, float] = (0.90, 1.15)

    # ── mpp calibration jitter ────────────────────────────────────────────────
    # >0 turns on mpp-jitter mode: per-shot scale is drawn from
    # (1-jitter, 1+jitter) INSTEAD OF scale_range, simulating a mis-calibrated
    # microscope. effective_mpp = the camera's mpp / scale is recorded per shot.
    # 0 = off, use scale_range normally.
    query_mpp_jitter: float = 0.0

    # ── Colour ────────────────────────────────────────────────────────────────
    brightness_range: Tuple[float, float] = (-0.08, 0.08)
    contrast_range:   Tuple[float, float] = (-0.08, 0.08)
    saturation:       float               = 1.0
    color_temp_range: Tuple[float, float] = (-0.12, 0.12)

    # ── Field ─────────────────────────────────────────────────────────────────
    vignette_range:  Tuple[float, float] = (0.15, 0.45)
    stage_shift_max: int                 = 3

    # ── Lens ──────────────────────────────────────────────────────────────────
    distortion_k1_range: Tuple[float, float] = (-0.04, 0.04)
    distortion_k2:       float               = 0.0

    # ── Per-shot presence of the two FRAME-REFERENCED optics ──────────────────
    # Probability that the vignette / the distortion is applied AT ALL. 1.0 is
    # "always"; `_sample_params` does not draw when the probability is 1.0, so
    # the default leaves the rng sequence of the other draws untouched.
    #
    # A probability rather than a wider range, because these two are not
    # continuous in the way brightness is. `apply_vignette`'s falloff and
    # `apply_distortion`'s k1 are normalised to the SENSOR's half-width
    # (`pipeline._apply_params` says so), so their meaning depends on what the
    # frame is. A caller rendering one tile rather than a whole field of view
    # is rendering something that may be a tile from the CENTRE of a frame --
    # where there is no vignette at all -- or from its edge. Drawing strength
    # from (0, 0.45) models only the second kind, ever more weakly; a
    # probability models both kinds.
    vignette_p:   float = 1.0
    distortion_p: float = 1.0
    defocus_radius:      int                 = 2
    chromatic_shift:     int                 = 2

    # ── Noise + JPEG ──────────────────────────────────────────────────────────
    noise_sigma:  float = 3.0
    jpeg_quality: int   = 85
    jpeg:         bool  = True    # False: no codec at all (the photo is stored lossless: bmp / png); jpeg_quality 100 is still a lossy encode

    # ── Mode toggles ──────────────────────────────────────────────────────────
    photometric: bool = True   # if False, skip color/vignette/lens/noise/jpeg
    geometric:   bool = True   # if False, skip rotation + scale

    BASELINE = {
        'rotation_choices': (0, 90, 180, 270), 'angle_jitter_deg': 3.0,
        'scale_range': (0.90, 1.15), 'query_mpp_jitter': 0.0,
        'brightness_range': (-0.08, 0.08), 'contrast_range': (-0.08, 0.08),
        'saturation': 1.0, 'color_temp_range': (-0.12, 0.12),
        'vignette_range': (0.15, 0.45), 'stage_shift_max': 3,
        'distortion_k1_range': (-0.04, 0.04), 'distortion_k2': 0.0,
        'vignette_p': 1.0, 'distortion_p': 1.0, 'defocus_radius': 2,
        'chromatic_shift': 2, 'noise_sigma': 3.0, 'jpeg_quality': 85,
        'jpeg': True,
        'photometric': True, 'geometric': True}

    def __post_init__(self):
        for name in (
            'scale_range', 'brightness_range', 'contrast_range',
            'color_temp_range', 'vignette_range', 'distortion_k1_range',
        ):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f'{name}={lo, hi}: lo must be <= hi')
        for name in ('vignette_p', 'distortion_p'):
            p = getattr(self, name)
            if not 0.0 <= p <= 1.0:
                raise ValueError(f'{name}={p}: must be a probability in [0, 1]')


@dataclass(frozen=True)
class SimStages:
    """Which steps of the simulated photo's development (`device.py`) are made: one bool for each. A stage that is off leaves the image
    as it was. The framing is the scene stage (rotation and scale), the stage shift is the whole-pixel jitter of the stage; the rest are
    the sensor stage, in `_apply_params`'s order. `lens_after_colour` says where the lens distortion goes: True, after the colour
    steps, as `pipeline._apply_params` does (the FoV's order); False, inside the framing, as CoAE's `frames` does.
    `resolution_loss` and the correlated noise are the lab's (CoAE) own; the FoV's recipe has them off."""
    framing:             bool = True
    stage_shift:         bool = True
    saturation:          bool = True
    brightness_contrast: bool = True
    colour_temp:         bool = True
    lens:                bool = True
    defocus:             bool = True
    chromatic:           bool = True
    vignette:            bool = True
    resolution_loss:     bool = False
    noise:               bool = True
    lens_after_colour:   bool = True


#: what CoAE makes today (`GpuSims.simulate` + `GpuSims.frames`): no stage shift (its simulators move no pixel), the lens inside the framing.
COAE_STAGES: SimStages = SimStages(stage_shift=False, resolution_loss=True, lens_after_colour=False)

#: what the FoV's recipes (`bench`, `bench-real`) use: every step of `_apply_params`, the lens after the colour, no resolution loss. There is
#: no codec stage on the device, so none to switch.
FOV_STAGES: SimStages = SimStages()


def twin_of(stages: SimStages) -> SimStages:
    """The twin's stages: the photometric steps off (colour, lens, defocus, chromatic shift, vignette, resolution loss, noise); the framing
    and the stage shift stay, so the twin stands where the photo stands."""
    return replace(stages, saturation=False, brightness_contrast=False, colour_temp=False, lens=False, defocus=False, chromatic=False,
                   vignette=False, resolution_loss=False, noise=False)
