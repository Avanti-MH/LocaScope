"""The domains of a query source `<domain>:<geometry>`: `DOMAINS` (prefix -> factory) and what each domain's image is.

    photo (the real photo) | wsi (the scan) | sim-<k>[#<j>] (the wsi image through simulator k, draw j) | swap-<X>a<Y>p | photo-rt | sim-only-<factor>[#<j>] | sim-imaging-x<k>
A domain is photo-side (`Domain.side` 'photo': photo, photo-rt) or WSI-side ('wsi': wsi, sim-*, swap-* with a WSI-side member). What `raw` is is the domain's `raw_kind`: 'grid' (the
photo-sized image turned upright), 'scan' (`wsi`: the scan tile), 'fov' (`sim-<k>`: its own FoV), 'none' (swap-*, sim-only-*, sim-imaging-*: no raw).
"""
from __future__ import annotations

import dataclasses
import random
from fractions import Fraction
import re
from typing import Callable, Dict, List, Optional, Protocol, Tuple, Type, cast

import cv2
import numpy as np
import pandas as pd
import torch

from locascope.cli.bench.BenchCommon import matching_rotation, query_grid_centre
from locascope.core.config.ConfigIdentity import short_id
from locascope.core.query_sim.camera import Exposure, Render, photo_rng
from locascope.core.query_sim.device import simulate as simulate_stages
from locascope.core.query_sim.FovSupply import FOV_RECIPES
from locascope.training.CoAE import GpuSims
from locascope.training.CoAE.Config import ProbeConfig
from locascope.core.query_sim.config import FOV_STAGES, DomainGapConfig, SimStages
from locascope.training.CoAE.Sims import LabGap, Shot, draw_shot, parse_variant, probe_labs, without_codec, without_lens

from ExpAndVisualization.core.contract import TILE
from ExpAndVisualization.core.evalsets.context import SEED, NativeFov, QueryContext
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.slides.photos import PhotoGeometry

#: the recipe (`FovSupply.FOV_RECIPES`) whose sensor, lens and stage shift every native FoV has: what WinViT's training FoVs are made with (the lab simulators take the lens and
#: the stage shift off, `Sims.without_lens`; `bench` and `bench-real` have the same ones)
NATIVE_RECIPE: str = 'bench-real'
#: the native FoV's development after the recipe's own: the lab's resolution loss and correlated noise (`ood-soft`), which the recipe's development does not have; every other step off
EXTRA_STAGES: SimStages = SimStages(framing=False, stage_shift=False, saturation=False, brightness_contrast=False, colour_temp=False, lens=False, defocus=False,
                                    chromatic=False, vignette=False, resolution_loss=True, noise=True, lens_after_colour=True)
DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------------------------------------------------------------
# domains
# ----------------------------------------------------------------------------------------------------------------------------------

class Domain(Protocol):
    name: str
    side: str                                                               # 'photo' | 'wsi': whether its photo-sized image is the photo's own or a WSI-side image warped by H^-1
    raw_kind: str                                                           # what `<domain>:raw` is: 'grid' | 'scan' | 'fov' | 'none' (module docstring)

    def identity(self) -> str: ...                                          # the simulator's id and seed; '' for photo / wsi
    def image(self, ctx: QueryContext) -> Optional[np.ndarray]: ...         # uint8 [photo_h, photo_w, 3] on the photo's pixel grid; None where the domain has none

    @staticmethod
    def colour_family(name: str) -> str: ...                                # the colour family a domain of this name has in a figure

    @staticmethod
    def label(name: str) -> str: ...                                        # the name a domain of this name shows in a figure or table


class NativeDomain(Domain, Protocol):
    """A domain whose `raw_kind` is 'fov': it makes its own FoV, not a photo-sized image of the photo's grid."""

    def native(self, ctx: QueryContext) -> Optional[NativeFov]: ...         # None where the FoV's read runs off the slide


DOMAINS: Dict[str, Type[Domain]] = {}      # prefix -> factory: 'photo' | 'wsi' | 'sim'


@register(DOMAINS, 'photo')
class PhotoDomain:
    """The real photo."""
    side: str = 'photo'
    raw_kind: str = 'grid'

    def __init__(self, name: str) -> None:
        self.name: str = name

    @staticmethod
    def colour_family(name: str) -> str:
        return name

    @staticmethod
    def label(name: str) -> str:
        return name

    def identity(self) -> str:
        return ''

    def image(self, ctx: QueryContext) -> Optional[np.ndarray]:
        return ctx.geo.real


@register(DOMAINS, 'wsi')
class WsiDomain:
    """The scan: its image is the scan warped onto the photo's pixel grid by H^-1 (`wsi:invH`: the same place and geometry, no photo); `wsi:raw` is the positive scan tile itself."""
    side: str = 'wsi'
    raw_kind: str = 'scan'

    def __init__(self, name: str) -> None:
        self.name: str = name

    @staticmethod
    def colour_family(name: str) -> str:
        return name

    @staticmethod
    def label(name: str) -> str:
        return 'WSI'

    def identity(self) -> str:
        return ''

    def image(self, ctx: QueryContext) -> Optional[np.ndarray]:
        return ctx.wsi_image()


#: simulator -> the plain name a figure or table shows (the single owner; stored keys, identities and caches keep the simulator's own name). A simulator missing here raises.
SIM_NAMES: Dict[str, str] = {
    'bench': 'generic', 'bench-real': 'lab', 'ad-chroma4': 'lab + mild', 'ood-heavy': 'lab + strong', 'ood-soft': 'lab + low-res',
    'only-blur': 'blur only', 'only-colour': 'colour only', 'only-noise': 'noise only', 'only-chroma': 'chroma only', 'only-soft': 'low-res only', 'only-level': 'level only'}


def sim_label(k: str, name: str) -> str:
    """`sim <plain name of simulator k>`, the draw suffix `#<j>` of `name` (if any) kept after it."""
    sep: str
    j: str
    _, sep, j = name.partition('#')
    return f'sim {SIM_NAMES[k]}{sep}{j}'


_LABS: Dict[str, LabGap] = {}


def sim_lab(k: str) -> LabGap:
    """The photometric simulator `k` of CoAE's probe (`bench`, `bench-real`, `ad-chroma4`, `ood-heavy`, `ood-soft`)."""
    if not _LABS:
        _LABS.update(probe_labs(ProbeConfig().ood))
    if k not in _LABS:
        raise ValueError(f'simulator {k!r}: the probe has {tuple(_LABS)}')
    return _LABS[k]


def seed_of(seed: int, qid: str, k: str, j: int) -> int:
    """The random stream of draw `j` of simulator `k` at query `qid`."""
    return int(short_id([str(seed), qid, k, str(j)]), 16)


def native_gap(lab: LabGap) -> DomainGapConfig:
    """The domain gap of a simulator's own FoV: the lab's gap (its photometric draw ranges, its scale, its rotation) with the geometric parts the lab takes off put back (the stage
    shift and the lens of `NATIVE_RECIPE`, which `bench` has too), so the FoV is drawn as the FoV recipe draws it, with the lab's own scale range (generic 0.95-1.05, lab and the labs built on it 1.08-1.16; WinViT training replaces it by its own range). A lab with its own resolution loss / correlated noise
    (`LabGap.extra`) has its noise left to `lab_extras`: the recipe's development has neither."""
    recipe: DomainGapConfig = FOV_RECIPES[NATIVE_RECIPE].gap
    gap: DomainGapConfig = dataclasses.replace(lab.base, geometric=True, photometric=True, stage_shift_max=recipe.stage_shift_max,
                                               distortion_k1_range=recipe.distortion_k1_range, distortion_k2=recipe.distortion_k2)
    return dataclasses.replace(gap, noise_sigma=0.0) if lab.extra else gap


def lab_extras(photo: np.ndarray, lab: LabGap, rng: random.Random) -> np.ndarray:
    """The lab's own steps of a developed FoV, in `draw_shot`'s order (the resolution loss, then the noise's seed) and `device.simulate`'s (resolution loss, then the noise, correlated
    by `noise_corr`): the one thing the recipe's development lacks; nothing else is touched (`EXTRA_STAGES`)."""
    res: float = rng.uniform(*lab.blur_factor)
    sigma: float = float(lab.base.noise_sigma)
    seed: int = rng.getrandbits(32) if sigma > 0 else 0
    shot: Shot = Shot(1.0, 0.0, 0.0, 0.0, 0, 0, 0.0, res, sigma, float(lab.noise_corr), seed)
    out: torch.Tensor = simulate_stages(torch.from_numpy(np.ascontiguousarray(photo))[None].to(DEVICE), [shot], EXTRA_STAGES)
    return out[0].cpu().numpy()


@register(DOMAINS, 'sim')
class SimDomain:
    """`sim-<k>[#<j>]`: the wsi image through simulator k (photometric only: no lens, no shift, no codec), draw j, on the photo-sized canvas, so the tiles are cut
    from the same simulated photo whichever way they are cut. Its `raw` is the simulator's own FoV (`native`), not this image."""
    side: str = 'wsi'
    raw_kind: str = 'fov'

    def __init__(self, name: str) -> None:
        self.name: str = name
        body: str = name[len('sim-'):]
        k: str
        j: str
        k, _, j = body.partition('#')
        self.k: str = k
        self.j: int = int(j) if j else 0
        self.lab: LabGap = sim_lab(k)

    @staticmethod
    def colour_family(name: str) -> str:
        return name

    @staticmethod
    def label(name: str) -> str:
        return sim_label(name[len('sim-'):].partition('#')[0], name)

    def identity(self) -> str:
        return short_id([self.k, repr(self.lab), str(SEED)])

    def image(self, ctx: QueryContext) -> Optional[np.ndarray]:
        base: Optional[np.ndarray] = ctx.wsi_image()
        if base is None:
            return None
        shot: Shot = draw_shot(self.lab, random.Random(seed_of(SEED, str(ctx.q['qid']), self.k, self.j)))
        out: torch.Tensor = GpuSims.simulate(torch.from_numpy(np.ascontiguousarray(base))[None].to(DEVICE), [shot])
        return out[0].cpu().numpy()

    def native(self, ctx: QueryContext) -> Optional[NativeFov]:
        """The simulator's own FoV of this query, draw j: the training FoV's path (`Render.expose` at a level-0 position, the gap drawn from `photo_rng`, `develop_many` on the device
        with `FOV_STAGES`), the sensor of `NATIVE_RECIPE`, the geometry the gap draws (rotation of 0 / 90 / 180 / 270 plus the angle jitter, scale, stage shift, lens), and the
        photometric of the family (`native_gap`, `lab_extras`). The rng is `photo_rng(SEED, qid, k, j)`: the same FoV in any order. Its position is the one that puts the centre of the
        whole-tile grid of the upright FoV (`BenchCommon.query_grid_centre`, the repo's truth of a synthetic FoV: the exact map of rotation and scale; the angle jitter's residual, the
        stage shift and the lens are not inverted, as in training) on the query's place; the params are drawn first by a read at the FoV-centred position (they do not depend on where it
        is read), the second read is the one made. None where a read runs off the slide."""
        q: pd.Series = ctx.q
        ds: float = float(q['ds'])
        sensor: Tuple[int, int] = FOV_RECIPES[NATIVE_RECIPE].sensor
        cam: Render = Render(ctx.reader, sensor, native_gap(self.lab), ds=ds)
        key: Tuple[object, ...] = (SEED, str(q['qid']), self.k, self.j)
        place_x: float = float(q['cx']) * ds
        place_y: float = float(q['cy']) * ds
        x0: int = int(round(place_x - cam.rect_w_l0 / 2.0))
        y0: int = int(round(place_y - cam.rect_h_l0 / 2.0))
        probe: Optional[Exposure] = cam.expose(x0, y0, rng=photo_rng(*key, 'native'))
        if probe is None:
            return None
        gx: float
        gy: float
        gx, gy = query_grid_centre(cam, 0, 0, probe.params, (sensor[1], sensor[0], 3), TILE)       # where the grid's centre is from the rect's top-left: a translation, the same for any position
        x1: int = int(round(place_x - gx))
        y1: int = int(round(place_y - gy))
        shot: Optional[Exposure] = probe if (x1, y1) == (x0, y0) else cam.expose(x1, y1, rng=photo_rng(*key, 'native'))
        if shot is None:
            return None
        photo: np.ndarray = cam.develop_many([shot], FOV_STAGES, DEVICE)[0][0]
        if self.lab.extra:
            photo = lab_extras(photo, self.lab, photo_rng(*key, 'extras'))
        k_up: int = matching_rotation(int(shot.params['rot_deg'])) // 90
        return NativeFov(np.ascontiguousarray(np.rot90(photo, k_up)), float(shot.params['scale']))


#: `sim-only-<factor>`: one factor of the simulator on a neutral base, at the strength of the existing simulator that has it at its extreme (never tuned to the real
#: photos). factor -> (the `Sims.parse_variant` fields, where the strength is taken from). `level` was seen in training (bench-real): a band profile for D only.
SIM_ONLY: Dict[str, Tuple[str, str]] = {
    'blur': ('defocus_radius=3', 'ood-heavy (CoAE/Config.py ProbeConfig.ood)'),
    'noise': ('noise_sigma=6.0', 'ood-heavy'),
    'colour': ('color_temp_range=-0.25..0.25', 'ood-heavy'),
    'chroma': ('chromatic_shift=5', 'ood-heavy'),
    'soft': ('blur_factor=1.5..2.5', 'ood-soft (CoAE/Config.py ProbeConfig.ood)'),
    'level': ('brightness_range=-0.38..-0.22|contrast_range=0.25..0.55', 'bench-real (FovSupply.py; seen in training)')}


def neutral_gap() -> DomainGapConfig:
    """The simulator with every photometric factor off: no brightness, contrast, colour-temperature range, saturation 1, no vignette, defocus, chromatic shift or noise;
    no lens, no stage shift, no codec (a CoAE simulator moves no pixel)."""
    return dataclasses.replace(DomainGapConfig(), geometric=False, photometric=True, brightness_range=(0.0, 0.0), contrast_range=(0.0, 0.0), saturation=1.0,
                               color_temp_range=(0.0, 0.0), vignette_range=(0.0, 0.0), defocus_radius=0, chromatic_shift=0, noise_sigma=0.0)


@register(DOMAINS, 'sim-only')
class SimOnlyDomain(SimDomain):
    """`sim-only-<factor>[#<j>]`: the wsi image through ONE factor of the simulator (`SIM_ONLY`), draw j, on the photo-sized canvas. Drawn and applied as `sim-<k>` is. It has no raw: one factor on a neutral base is
    not a simulator of a FoV."""
    raw_kind: str = 'none'

    def __init__(self, name: str) -> None:
        self.name: str = name
        factor: str
        j: str
        factor, _, j = name[len('sim-only-'):].partition('#')
        if factor not in SIM_ONLY:
            raise ValueError(f'domain {name!r}: the single factors are {tuple(SIM_ONLY)}')
        self.k: str = 'only-' + factor
        self.j: int = int(j) if j else 0
        self.fields: str = SIM_ONLY[factor][0]
        self.source: str = SIM_ONLY[factor][1]
        self.lab: LabGap = without_codec(without_lens(parse_variant(f'{self.k}|{self.fields}', neutral_gap())[1]))

    @staticmethod
    def label(name: str) -> str:
        return sim_label('only-' + name[len('sim-only-'):].partition('#')[0], name)

    def identity(self) -> str:
        return short_id([self.k, self.fields, self.source, repr(self.lab), str(SEED)])


#: `sim-imaging-x<k>`: blur, colour and noise TOGETHER on the neutral base at k thirds of the strength `SIM_ONLY` takes from ood-heavy (k = 3: defocus radius 3, noise sigma 6,
#: colour range +-0.25): C2 sim's imaging axis (domaingap_analysis/common/tolerance.py). Never tuned to the real photos. The levels share one random stream (the same draw scaled).
IMAGING_LEVELS: Tuple[int, ...] = (1, 2, 3, 5)


def imaging_fields(k: int) -> str:
    """The `Sims.parse_variant` fields of imaging level k."""
    return f'defocus_radius={k}|noise_sigma={2.0 * k:.1f}|color_temp_range={-k / 12.0:.4f}..{k / 12.0:.4f}'


@register(DOMAINS, 'sim-imaging')
class SimImagingDomain(SimDomain):
    """`sim-imaging-x<k>`: the wsi image through blur + colour + noise at level k (`IMAGING_LEVELS`), on the photo-sized canvas; drawn and applied as `sim-<k>` is. No raw."""
    raw_kind: str = 'none'

    def __init__(self, name: str) -> None:
        m: Optional['re.Match[str]'] = re.fullmatch(r'sim-imaging-x(\d+)', name)
        if m is None or int(m.group(1)) not in IMAGING_LEVELS:
            raise ValueError(f'domain {name!r}: it is sim-imaging-x<k>, k in {IMAGING_LEVELS}')
        self.name: str = name
        self.level: int = int(m.group(1))
        self.k: str = 'imaging'                                 # the seed stream of `seed_of`: the SAME for every level (common random numbers)
        self.j: int = 0
        self.fields: str = imaging_fields(self.level)
        self.lab: LabGap = without_codec(without_lens(parse_variant(f'imaging-x{self.level}|{self.fields}', neutral_gap())[1]))

    @staticmethod
    def colour_family(name: str) -> str:
        return 'sim-imaging'

    @staticmethod
    def label(name: str) -> str:
        m: Optional['re.Match[str]'] = re.fullmatch(r'sim-imaging-x(\d+)', name)
        if m is None:
            raise ValueError(f'domain {name!r}: it is sim-imaging-x<k>')
        strength: Fraction = Fraction(int(m.group(1)), 3)
        return f'sim imaging ×{strength.numerator}' if strength.denominator == 1 else f'sim imaging ×{strength.numerator}/{strength.denominator}'

    def identity(self) -> str:
        return short_id(['imaging', self.fields, repr(self.lab), str(SEED)])


@register(DOMAINS, 'photo-rt')
class PhotoRoundTripDomain:
    """The real photo projected onto the scan's grid and back (`warpPerspective(hb)`, then `inv(hb)`): what the interpolation alone costs, which the wsi / sim / swap
    images (made by one interpolation) have and the real photo has not. It ends in the photo's own geometry, untransformed by H^-1: photo-side, so `photo-rt:raw`."""
    side: str = 'photo'
    raw_kind: str = 'grid'

    def __init__(self, name: str) -> None:
        self.name: str = name

    @staticmethod
    def colour_family(name: str) -> str:
        return 'photo' if name == 'photo-rt' else name

    @staticmethod
    def label(name: str) -> str:
        return name

    def identity(self) -> str:
        return ''

    def image(self, ctx: QueryContext) -> Optional[np.ndarray]:
        g: PhotoGeometry = ctx.geo
        into: np.ndarray = cv2.warpPerspective(g.real, g.hb, (g.bw, g.bh), flags=cv2.INTER_LINEAR)
        return cv2.warpPerspective(into, np.linalg.inv(g.hb), (g.real.shape[1], g.real.shape[0]), flags=cv2.INTER_LINEAR)


#: the images a swap is made of: the letter of `swap-<X>a<Y>p` -> the domain it stands for (S: the simulator the minimal A also uses, the aligned reference)
SWAP_SOURCES: Dict[str, str] = {'P': 'photo', 'W': 'wsi', 'S': 'sim-ad-chroma4'}


def swap_amplitude_phase(amp_img: np.ndarray, phase_img: np.ndarray) -> np.ndarray:
    """The image with the Fourier amplitude of `amp_img` and the phase of `phase_img` (Oppenheim & Lim 1981), per channel, float32 [H, W, 3] before any clipping. The DC
    term follows the amplitude (the mean of each channel is the amplitude image's)."""
    a: torch.Tensor = torch.fft.fft2(torch.from_numpy(np.ascontiguousarray(amp_img)).to(DEVICE).permute(2, 0, 1).double())
    p: torch.Tensor = torch.fft.fft2(torch.from_numpy(np.ascontiguousarray(phase_img)).to(DEVICE).permute(2, 0, 1).double())
    mixed: torch.Tensor = a.abs() * torch.exp(1j * torch.angle(p))
    mixed[:, 0, 0] = a[:, 0, 0]
    return torch.fft.ifft2(mixed).real.permute(1, 2, 0).float().cpu().numpy()


@register(DOMAINS, 'swap')
class SwapDomain:
    """`swap-<X>a<Y>p`: the amplitude of image X with the phase of image Y (X, Y in `SWAP_SOURCES`): both are on the photo's grid, aligned pixel for pixel (W against S exactly;
    P against W up to H's error). Cut like every other photo. WSI-side (`swap-..:invH`) when either member is a WSI-side image (it carries the H^-1 warp), photo-side only for PaPp."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        m: Optional['re.Match[str]'] = re.fullmatch(r'swap-([PWS])a([PWS])p', name)
        if m is None:
            raise ValueError(f'domain {name!r}: it is swap-<X>a<Y>p with X, Y in {tuple(SWAP_SOURCES)}')
        self.amp: str = SWAP_SOURCES[m.group(1)]
        self.phase: str = SWAP_SOURCES[m.group(2)]
        self.side: str = 'photo' if make_domain(self.amp).side == 'photo' and make_domain(self.phase).side == 'photo' else 'wsi'
        self.raw_kind: str = 'grid' if self.side == 'photo' else 'none'

    @staticmethod
    def colour_family(name: str) -> str:
        m: Optional['re.Match[str]'] = re.fullmatch(r'swap-([PWS])a([PWS])p', name)
        if m is None:
            return name
        phase: str = SWAP_SOURCES[m.group(2)]
        return DOMAINS[cast(str, domain_key(phase))].colour_family(phase)

    @staticmethod
    def label(name: str) -> str:
        family: str
        rest: str
        family, _, rest = name.partition('-')
        return f'{family} {rest}'

    def identity(self) -> str:
        return short_id([self.amp, self.phase, make_domain(self.amp).identity(), make_domain(self.phase).identity()])

    def image(self, ctx: QueryContext) -> Optional[np.ndarray]:
        a: Optional[np.ndarray] = domain_image(ctx, self.amp)
        p: Optional[np.ndarray] = domain_image(ctx, self.phase)
        if a is None or p is None:
            return None
        return np.clip(np.rint(swap_amplitude_phase(a, p)), 0, 255).astype(np.uint8)


def domain_key(name: str) -> Optional[str]:
    """The registered prefix of a domain name: the one that is the name or begins it (`<prefix>-`), the longest; None where there is none."""
    keys: List[str] = [k for k in DOMAINS if name == k or name.startswith(k + '-')]
    return max(keys, key=len) if keys else None


def make_domain(name: str) -> Domain:
    """The domain a name asks for: the registered prefix that is the name or begins it (`<prefix>-`), the longest."""
    key: Optional[str] = domain_key(name)
    if key is None:
        raise ValueError(f'domain {name!r}: the prefixes are {tuple(DOMAINS)}')
    return DOMAINS[key](name)


def domain_image(ctx: QueryContext, domain: str) -> Optional[np.ndarray]:
    """The image of `domain` for this query (made once)."""
    if domain not in ctx.images:
        ctx.images[domain] = make_domain(domain).image(ctx)
    return ctx.images[domain]
