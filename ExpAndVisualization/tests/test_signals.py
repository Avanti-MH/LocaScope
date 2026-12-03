"""Test 8 (and the swap round trip of test 3): `sig:lp-8+24` is the repo's `phase:cofig-lp` map; `sig:poc-1-8/w` is `phase:T18` when the taper is the same; the amplitude / phase swap
swapped back gives the photo; the signal grammar; the P group `sig:cofig` is the CoAE engine's signals, channel by channel. Needs the set of test 2 (`results/tests/datasets/a`)."""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.core.slides.SlideReader import SlideReader

from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, load_geometry
from ExpAndVisualization.core.evalsets.domains import make_domain, swap_amplitude_phase
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.features import sig
from ExpAndVisualization.core.features.cofig_signals import P_TARGET, cofig_pooled
from ExpAndVisualization.core.features.phase import PHASES, phase_kit
from ExpAndVisualization.core.features.phase_signals import BANDS, correlate_amp
from ExpAndVisualization.core.features.sig import SigProvider, parse_signal
from ExpAndVisualization.core.figures import domain_label
from ExpAndVisualization.core.paths import TEST_OUT
from ExpAndVisualization.core.slides.reading import open_slide
from ExpAndVisualization.tests.harness import Checks


def main() -> int:
    ck: Checks = Checks('signals')
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    es: EvalSet = EvalSet.load(TEST_OUT / 'datasets' / 'a')
    tiles: List[np.ndarray] = []
    photo: Optional[np.ndarray] = None
    wsi: Optional[np.ndarray] = None
    i: int
    for i in range(min(4, len(es.queries))):
        q: pd.Series = es.queries.iloc[i]
        reader: SlideReader = open_slide(str(q['slide']), DATASET)
        ctx: QueryContext = QueryContext(q, reader, load_geometry(q, reader))
        tiles.append(ctx.scan_tile())
        if photo is None:
            photo = ctx.geo.real
            wsi = ctx.wsi_image()
    cand: np.ndarray = np.stack(tiles)
    # sig:lp-8+24 against the repo's Co-figure map (the phasetiles engine)
    mine: torch.Tensor = SigProvider('lp-8+24', device).maps_of_rgb(cand)
    theirs: torch.Tensor = phase_kit(device).cand_maps['cofig'](cand)['cofig-lp']
    ck.ok(mine.shape == theirs.shape, f'the maps have the same shape {tuple(mine.shape)}')
    ck.ok(float((mine.float() - theirs.float()).abs().max()) <= 1e-3, f'sig:lp-8+24 equals phase:cofig-lp elementwise ({float((mine.float() - theirs.float()).abs().max()):.2e})')
    # sig:poc-1-8/w against phase:T18 under the same taper (T18's Tukey alpha 0.125 = 16 px a side)
    sig.TAPER_PX = 16
    poc: Dict[str, torch.Tensor] = SigProvider('poc-1-8/w', device).score_many(cand, cand[:2])
    t18: Dict[str, torch.Tensor] = PHASES['T18'](device).score_many(cand, cand[:2])
    d0: float = float((poc['poc-1-8/w, shift 0'].cpu() - t18['T weighted 1-8, shift 0'].cpu()).abs().max())
    d1: float = float((poc['poc-1-8/w, shift searched'].cpu() - t18['T weighted 1-8, shift searched'].cpu()).abs().max())
    ck.ok(d0 <= 1e-3 and d1 <= 0.02, f'sig:poc-1-8/w equals phase:T18 under the same taper (shift 0 {d0:.2e} <= 1e-3, searched {d1:.2e} <= 0.02: the peak is on the oversampled grid)')
    sig.TAPER_PX = 32
    # the cropped correlation surface against the full 256 x 256 one (`PhaseSignals.correlate_amp`), every pair of the tiles, each band of BANDS and the top band 1-127.
    # Tolerance 0.02 (absolute, on a score <= 1): the cropped surface is sampled every 256 / M px (4x finer than the band's Nyquist spacing), so its max can miss the full
    # surface's max by the variation of the surface within half a grid step (and can exceed it when the grid point is off the pixel grid); the self pairs peak at 1.0 at
    # shift 0, which is a grid point, so only the cross pairs (low peaks) can deviate, and by less than 0.02 (a chosen bound, not yet measured). The top band has M = 256: the same operations on the same grid, equal within 1e-5 relative (not bit-identical: the weighted norm `c.abs() @ q.abs().T` is a matmul with all queries here and one query in correlate_amp, so its summation order, hence rounding, differs).
    grey: torch.Tensor = sig.grey_batch(cand, device).float()
    bands: List[Tuple[int, int]] = list(BANDS.values()) + [(1, 127)]
    lo: int
    hi: int
    weighted: bool
    for lo, hi in bands:
        for weighted in (False, True):
            sc: sig.PocScorer = sig.PocScorer(parse_signal(f'poc-{lo}-{hi}' + ('/w' if weighted else '')), device)
            gf: torch.Tensor = sc.spectra(grey)
            fast: torch.Tensor = sc.peak(gf, gf)
            full: torch.Tensor = torch.stack([correlate_amp(gf, gf[j:j + 1], sc.union, sc.keep, sc.amp, sc.ab)[0][:, 0] for j in range(len(gf))], dim=1)
            dev: float = float((fast - full).abs().max())
            if sc.m == sig.TILE:
                rel: float = dev / max(float(full.abs().max()), 1e-9)
                ck.ok(rel <= 1e-5, f'poc-{lo}-{hi}{"/w" if weighted else ""}: M = {sc.m}, the surface equals the full one within 1e-5 relative (max difference {dev:.2e}, relative {rel:.2e})')
            else:
                ck.ok(dev <= 0.02, f'poc-{lo}-{hi}{"/w" if weighted else ""}: M = {sc.m}, the cropped peak is within 0.02 of the full one ({dev:.2e})')
    # the swap: the amplitude of the photo with the wsi's phase, then the photo's phase put back, is the photo
    if photo is not None and wsi is not None:
        once: np.ndarray = swap_amplitude_phase(photo, wsi)
        back: np.ndarray = swap_amplitude_phase(once, photo)
        ck.ok(float(np.abs(back - photo.astype(np.float32)).max()) <= 1.0, 'swap-PaWp, then the photo\'s phase put back, is the photo (within one grey level)')
        ck.ok(bool(np.allclose(once.reshape(-1, 3).mean(0), photo.reshape(-1, 3).mean(0), atol=1e-2)), 'the mean of each channel follows the amplitude image')
    # the grammar
    ck.ok(parse_signal('lp-8+24').f0s == (8.0, 24.0) and parse_signal('lp-8+24').unit, 'lp-8+24 parses')
    ck.ok(parse_signal('lpe-8').channels == 'even' and parse_signal('mono-8').unit is False, 'lpe is the even channel, mono keeps the amplitude')
    ck.ok(parse_signal('lp-8/p4').pool == 4 and parse_signal('poc-9-16/w').weighted and parse_signal('poc-9-16').band == (9, 16), 'pool and poc suffixes parse')
    ck.ok(make_domain('sim-only-blur').identity() != make_domain('sim-only-noise').identity(), 'the single-factor simulators have their own identities')
    ck.ok(domain_label('sim-ood-heavy') == 'sim lab + strong' and domain_label('sim-imaging-x3') == 'sim imaging ×1', 'the simulators show their plain names (sim lab + strong, sim imaging ×1)')
    ck.ok(domain_label('wsi') == 'WSI' and domain_label('photo') == 'photo', 'wsi is shown WSI, photo photo')
    # the poc of lp's band (poc-<f0>) and the imaging levels (C2)
    ck.ok(parse_signal('poc-8+24').f0s == (8.0, 24.0) and parse_signal('poc-8+24').band == sig.POC_RINGS and parse_signal('poc-4-48').f0s == (), 'poc-<f0>+<f0> parses; poc-<lo>-<hi> is unchanged')
    lg: sig.PocScorer = sig.PocScorer(parse_signal('poc-8+24'), device)
    gf8: torch.Tensor = lg.spectra(grey)
    ck.ok(lg.amp == 'loggabor' and lg.m == sig.TILE, 'poc-8+24 uses the log-Gabor envelope on the full 256 surface')
    ck.ok(float((torch.diagonal(lg.peak(gf8, gf8)) - 1.0).abs().max()) <= 1e-4, 'poc-8+24: a tile against itself peaks at 1')
    full8: torch.Tensor = torch.stack([correlate_amp(gf8, gf8[j:j + 1], lg.union, lg.keep, lg.amp, lg.ab)[0][:, 0] for j in range(len(gf8))], dim=1)
    ck.ok(float((lg.peak(gf8, gf8) - full8).abs().max()) / max(float(full8.abs().max()), 1e-9) <= 1e-5, 'poc-8+24: the surface equals correlate_amp within 1e-5 relative')
    x3: Any = make_domain('sim-imaging-x3')
    ck.ok(x3.lab.base.defocus_radius == 3 and float(x3.lab.base.noise_sigma) == 6.0 and tuple(x3.lab.base.color_temp_range) == (-0.25, 0.25), 'sim-imaging-x3 = the ood-heavy strengths of SIM_ONLY')
    ck.ok(make_domain('sim-imaging-x1').identity() != x3.identity(), 'the imaging levels have their own identities')
    # the P group (`sig:cofig`): xP2's target's signals, each channel normalised on its own
    ck.ok(parse_signal('cofig').builder == 'cofig' and parse_signal('cofig').norm == 'channel', 'cofig parses: its own builder, each channel normalised on its own')
    ck.ok(parse_signal('lp-8+24').norm == 'map', 'lp-8+24 keeps the whole-map normalisation')
    pg: SigProvider = SigProvider('cofig', device)
    m: torch.Tensor = pg.maps_of_rgb(cand).float()
    ck.ok(tuple(m.shape) == (len(cand), 10, 32, 32), f'the P group maps are [n, 10, 32, 32] {tuple(m.shape)}')
    off_channel: float = float((m.flatten(2).norm(dim=2) - 1.0 / math.sqrt(10.0)).abs().max())
    off_map: float = float((m.flatten(1).norm(dim=1) - 1.0).abs().max())
    ck.ok(off_channel <= 2e-3 and off_map <= 2e-3, f'every channel has norm 1/sqrt(10) ({off_channel:.2e}), the whole map norm 1 ({off_map:.2e})')
    ref: torch.Tensor = cofig_pooled(grey, P_TARGET)
    ref = ref - ref.mean(dim=(2, 3), keepdim=True)
    unit: torch.Tensor = ref / ref.flatten(2).norm(dim=2)[:, :, None, None].clamp(min=1e-6)
    off_engine: float = float((m - unit / math.sqrt(10.0)).abs().max())
    ck.ok(off_engine <= 1e-3, f'sig:cofig equals the CoAE engine\'s signals elementwise ({off_engine:.2e})')
    s: torch.Tensor = pg.score_many(cand, cand)['cofig, shift 0']
    manual: torch.Tensor = torch.einsum('icp,jcp->ij', unit.flatten(2), unit.flatten(2)) / 10.0
    off_score: float = float((s - manual).abs().max())
    ck.ok(off_score <= 2e-3, f'the P group score is the mean of the 10 channels\' ZNCC ({off_score:.2e})')
    ck.ok(float(torch.diagonal(s).min()) >= 0.998, f'a tile against itself scores 1 ({float(torch.diagonal(s).min()):.4f})')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
