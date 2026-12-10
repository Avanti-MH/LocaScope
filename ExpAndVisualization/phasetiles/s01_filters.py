"""phasetiles, step 1: the filters of the local phase map, drawn from the repo's own definitions.

What phasetiles does to a grey image before any matching (LocaScope/locascope/core/stage2_retrieval/RetrieverPhaseTiles.py):
    windowed_spectrum (:146)   grey - mean, times a Tukey taper (`taper_px` a side), FFT; frequencies in cycles per 256 px
    monogenic_signals (:160)   per band f0: the log-Gabor radial filter lg(r) (DC set to 0), and its two Riesz partners
                               lg * i fx / r and lg * i fy / r; back to space: even, odd-x, odd-y; each pixel's 3-vector made unit
    phase_map (:197)           the unit vectors of every band, averaged over `cell` x `cell` px

This script draws, for the recipe phasetiles runs (PHASETILES_RECIPES['localphase']):
    1 the taper (1-D and 2-D)
    2 the log-Gabor radial response of each band, against frequency and wavelength
    3 the three filters of each band in the frequency plane
    4 their impulse responses in space (what one bright pixel turns into), with a profile through the centre
    5 the taper in the frequency domain: the windows' spectra, a cosine's leakage with and without it, and, for the real tile s02_maps draws
      its signal figure for (the `main` photo's tile nearest the photo's centre), its 2-D spectrum and the f0 = 24 band's amplitude with
      and without it
and checks that the filters drawn here are the repo's: a test image through these filters gives the same unit vectors as the repo's
`monogenic_signals` (max |difference| below CHECK_TOL), else it stops.

The log-Gabor formula is one line inside `monogenic_signals` (a nested function), so it is written again here (LOG_GABOR below) and the
check above is what ties it to the repo. Everything else is imported.

Figure 5 needs s00_pick's outputs (demo.picks): run s00_pick first.

Usage (a compute node; never the login node):  python -m ExpAndVisualization.phasetiles.s01_filters <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

from locascope.core.PlotStyle import picture_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
from locascope.core.FigureFile import save_figure  # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.stage2_retrieval.RetrieverPhaseTiles import (PHASETILES_RECIPES, RetrieverPhaseTilesConfig,   # noqa: E402
                                                                 _grey, _taper, monogenic_signals, windowed_spectrum)

from ExpAndVisualization.phasetiles import demo                                          # noqa: E402
from ExpAndVisualization.phasetiles.demo import Pick                                     # noqa: E402

CFG: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
SIDE: int = CFG.query_tile                       # 256: a query tile; the filters are the same for a region block (frequencies are per 256 px)
FREQ_SPAN: float = 4.0                           # figure 3 shows each band to +-FREQ_SPAN x f0 cycles / 256 px (its ring fills the panel)
SPACE_SPAN: float = 2.0                          # figure 4 shows each band to +-SPACE_SPAN wavelengths (256 / f0 px) round the centre
CHECK_TOL: float = 1e-5                          # the largest |difference| allowed between this script's unit vectors and the repo's
SEED: int = 0                                    # the test image of the check


def log_gabor(r: torch.Tensor, f0: float, sigma: float) -> torch.Tensor:
    """THE log-Gabor of `monogenic_signals.mono` (RetrieverPhaseTiles.py:171-172): exp(-ln(r / f0)^2 / (2 ln(sigma)^2)), the DC bin 0."""
    lg: torch.Tensor = torch.exp(-torch.log(r / f0) ** 2 / (2 * np.log(sigma) ** 2))
    lg[0, 0] = 0.0
    return lg


def band_filters(fy: torch.Tensor, fx: torch.Tensor, r: torch.Tensor, f0: float) -> Dict[str, torch.Tensor]:
    """The three frequency responses of band f0 (complex [H, W]): even = lg, odd-x = lg * i fx / r, odd-y = lg * i fy / r."""
    lg: torch.Tensor = log_gabor(r, f0, CFG.lg_sigma)                  # real, of r's precision (as the repo's `mono` multiplies it)
    return {'even': lg, 'odd x': lg * (1j * fx / r), 'odd y': lg * (1j * fy / r)}


def frequency_grid(side: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fy, fx, r of a side x side image, from the repo's own `windowed_spectrum` (cycles per 256 px)."""
    _, fy, fx, r = windowed_spectrum(torch.zeros(1, side, side), CFG.taper_px)
    return fy, fx, r


def check_against_repo() -> float:
    """The largest |difference| between the unit vectors of a random image through `band_filters` and through the repo's
    `monogenic_signals` (localphase). Stops when it is above CHECK_TOL."""
    g: torch.Generator = torch.Generator().manual_seed(SEED)
    img: torch.Tensor = torch.rand(1, SIDE, SIDE, generator=g) * 255.0   # the frequency grid is float32 whatever the image (fftfreq's default), so the check
                                                                          # repeats the repo's operations in the repo's order: the same rounding, a difference ~0
    repo: torch.Tensor = monogenic_signals(img, ('localphase',), CFG.freqs, CFG.pc_scales, CFG.lg_sigma, CFG.taper_px)['localphase'][0]
    f, fy, fx, r = windowed_spectrum(img, CFG.taper_px)
    mine: List[torch.Tensor] = []
    f0: float
    for f0 in CFG.freqs:
        fg: torch.Tensor = f[0] * log_gabor(r, float(f0), CFG.lg_sigma)       # the repo's order of operations: band first, then the Riesz factor
        m: torch.Tensor = torch.stack([torch.fft.ifft2(fg).real, torch.fft.ifft2(fg * (1j * fx / r)).real, torch.fft.ifft2(fg * (1j * fy / r)).real])
        mine.append(m / m.norm(dim=0, keepdim=True).clamp(min=1e-6))
    diff: float = float((torch.cat(mine) - repo).abs().max())
    if diff > CHECK_TOL:
        raise SystemExit(f'the filters drawn here are not the repo\'s: max |difference| {diff:.3g} > {CHECK_TOL:g}')
    return diff


def fig_taper(out: Path) -> Path:
    """1: the Tukey taper, a side (1-D) and the image (2-D outer product)."""
    w: np.ndarray = _taper(SIDE, CFG.taper_px, torch.device('cpu')).numpy()
    g: demo.PictureGrid = demo.picture_grid([[1, 1]], 4.0, 0.9, demo.YAXIS_IN, 'Tukey taper', [[f'one side of a {SIDE} px tile', 'the 2-D taper']],
                                            [demo.TICK_IN + demo.LABEL_IN], cbar_cells=[(0, 1)], title_size=11.0, sup_size=11.0)
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    ax[0].plot(np.arange(SIDE), w, color='#1f4e9c', lw=2)
    ax[0].axvspan(0, CFG.taper_px, color='#d9d9d9', alpha=0.6, label=f'ramp {CFG.taper_px} px')
    ax[0].axvspan(SIDE - CFG.taper_px, SIDE, color='#d9d9d9', alpha=0.6)
    ax[0].set(xlabel='px', ylabel='weight', xlim=(0, SIDE), ylim=(-0.05, 1.05))
    ax[0].legend(loc='center')
    im = ax[1].imshow(np.outer(w, w), cmap='gray', vmin=0, vmax=1)
    picture_axes(ax[1])
    ax[1].set(xlabel='x (px)', ylabel='y (px)')
    fig.colorbar(im, cax=g.cbars[(0, 1)], label='weight')
    path: Path = demo.save_checked(fig, out / '1_taper')
    plt.close(fig)
    return path


def fig_radial(out: Path) -> Path:
    """2: the radial response of each band, against frequency (cycles per 256 px) with the wavelength (px) on the top axis."""
    r: torch.Tensor = torch.logspace(np.log10(0.5), np.log10(128.0), 600)
    fig, ax = plt.subplots(figsize=(9, 5.6), layout='constrained')
    colours: List[str] = ['#1f4e9c', '#c0392b', '#2e8b57', '#8e44ad']
    i: int
    f0: float
    for i, f0 in enumerate(CFG.freqs):
        lg: np.ndarray = torch.exp(-torch.log(r / f0) ** 2 / (2 * np.log(CFG.lg_sigma) ** 2)).numpy()
        half: np.ndarray = r.numpy()[lg >= 0.5]
        ax.plot(r.numpy(), lg, color=colours[i], lw=2,
                label=f'f0 = {f0:g} cycles / 256 px (wavelength {256 / f0:.0f} px); half height {half.min():.1f} .. {half.max():.1f}')
        ax.axvline(f0, color=colours[i], ls=':', lw=1)
    ax.axhline(0.5, color='#7f7f7f', ls='--', lw=1)
    ax.set_xscale('log')
    ax.set(xlabel='frequency (cycles per 256 px)', ylabel='gain', ylim=(-0.02, 1.05))
    top = ax.secondary_xaxis('top', functions=(lambda f: 256.0 / np.maximum(f, 1e-9), lambda lam: 256.0 / np.maximum(lam, 1e-9)))
    top.set_xlabel('wavelength (px)')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', fontsize=8)      # below the plot: it covers no curve
    demo.suptitle(fig, f'log-Gabor radial response, sigma = {CFG.lg_sigma:g} (the DC bin is 0)')
    path: Path = demo.save_checked(fig, out / '2_radial')
    plt.close(fig)
    return path


def fig_frequency_plane(out: Path) -> Path:
    """3: each band's three filters in the frequency plane (DC at the centre): even = |lg|, odd x / odd y = the imaginary part."""
    fy, fx, r = frequency_grid(SIDE)
    lim: float = float(SIDE // 2) * 256.0 / SIDE
    ext: List[float] = [-lim, lim, -lim, lim]
    nb: int = len(CFG.freqs)
    panel_in: float = 2.8
    names: List[str] = ['even', 'odd x', 'odd y']
    g: demo.PictureGrid = demo.picture_grid(
        [[1, 1, 1]] * nb, panel_in, 0.55, demo.YAXIS_IN, 'the filters in the frequency plane: even = log-Gabor; odd = log-Gabor x i f / |f| (the Riesz transform)',
        [[f'f0={f0:g} {n}' + (' (Im)' if n != 'even' else '') for n in names] for f0 in CFG.freqs],
        [demo.TICK_IN] * (nb - 1) + [demo.TICK_IN + demo.LABEL_IN], cbar_cells=[(i, j) for i in range(nb) for j in range(3)], title_size=11.0)
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    span: float = min(FREQ_SPAN * float(max(CFG.freqs)), lim)                      # ONE range for every panel (the largest band's): the bands' ring sizes compare
    i: int
    f0: float
    for i, f0 in enumerate(CFG.freqs):
        j: int
        name: str
        h: torch.Tensor
        for j, (name, h) in enumerate(band_filters(fy, fx, r, float(f0)).items()):
            v: np.ndarray = np.fft.fftshift((h.real if name == 'even' else h.imag).numpy())
            m: float = float(np.abs(v).max())
            im = ax[i][j].imshow(v, cmap='RdBu_r' if name != 'even' else 'viridis', vmin=-m if name != 'even' else 0, vmax=m,
                                 extent=ext, origin='lower')
            picture_axes(ax[i][j])
            ax[i][j].set(xlim=(-span, span), ylim=(-span, span))
            if i == nb - 1:
                ax[i][j].set_xlabel('fx (cycles / 256 px)')
            if j == 0:
                ax[i][j].set_ylabel('fy (cycles / 256 px)')
            ax[i][j].set_aspect('equal')
            fig.colorbar(im, cax=g.cbars[(i, j)])
    path: Path = demo.save_checked(fig, out / '3_frequency_plane')
    plt.close(fig)
    return path


def fig_impulse(out: Path) -> Path:
    """4: the impulse response of each filter (a unit pixel at the centre through it), each band to +-SPACE_SPAN of its own wavelengths
    round the centre, and the profile through the centre row (even, odd x) and column (odd y) over the same range."""
    fy, fx, r = frequency_grid(SIDE)
    c: int = SIDE // 2
    ext: List[float] = [-c - 0.5, SIDE - c - 0.5, SIDE - c - 0.5, -c - 0.5]           # the whole tile, centred: each panel zooms to its band below
    nb: int = len(CFG.freqs)
    g: demo.PictureGrid = demo.picture_grid(
        [[1, 1, 1, 1]] * nb, 2.6, 0.8, demo.YAXIS_IN,
        'impulse responses, each band shown to +-' f'{SPACE_SPAN:g} of its wavelengths (256 / f0 px) round the centre: even = a ring detector (lines), '
        'odd x / odd y = edge detectors along x / y; their ratio at a pixel is the local phase',
        [[f'f0={f0:g} {n}' for n in ('even', 'odd x', 'odd y')] + [f'f0={f0:g} profile'] for f0 in CFG.freqs],
        [demo.TICK_IN + demo.LABEL_IN] * nb, cbar_cells=[(i, j) for i in range(nb) for j in range(3)], title_size=11.0)
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    i: int
    f0: float
    for i, f0 in enumerate(CFG.freqs):
        delta: torch.Tensor = torch.zeros(SIDE, SIDE)
        delta[c, c] = 1.0
        spec: torch.Tensor = torch.fft.fft2(delta)
        half: float = min(SPACE_SPAN * 256.0 / float(f0), float(c))                    # this band's own range: 2 wavelengths
        prof: Dict[str, np.ndarray] = {}
        j: int
        name: str
        h: torch.Tensor
        for j, (name, h) in enumerate(band_filters(fy, fx, r, float(f0)).items()):
            k: np.ndarray = torch.fft.ifft2(spec * h).real.numpy()
            m: float = float(np.abs(k).max())
            im = ax[i][j].imshow(k, cmap='RdBu_r', vmin=-m, vmax=m, extent=ext)
            picture_axes(ax[i][j])
            ax[i][j].set(xlim=(-half, half), ylim=(half, -half))
            ax[i][j].set_xlabel('x (px)')
            if j == 0:
                ax[i][j].set_ylabel('y (px)')
            fig.colorbar(im, cax=g.cbars[(i, j)])
            prof[name] = k[:, c] if name == 'odd y' else k[c, :]
        x: np.ndarray = np.arange(SIDE) - c
        keep: np.ndarray = np.abs(x) <= half
        style: Dict[str, Tuple[str, str]] = {'even': ('#2e8b57', '-'), 'odd x': ('#c0392b', '-'), 'odd y': ('#1f4e9c', '--')}
        for name, p in prof.items():
            ax[i][3].plot(x[keep], p[keep], color=style[name][0], ls=style[name][1], lw=1.8,
                          label=name + (' (column)' if name == 'odd y' else ' (row)'))
        ax[i][3].axhline(0, color='#7f7f7f', lw=0.8)
        ax[i][3].set(xlabel='px from the centre', ylabel='response')
        ax[i][3].legend(fontsize=8)
    path: Path = demo.save_checked(fig, out / '4_impulse')
    plt.close(fig)
    return path


def spectrum_db(x: np.ndarray) -> np.ndarray:
    """|FFT| in dB of a 1-D signal (zero-padded 16x for a smooth curve), its peak at 0 dB, DC at the centre."""
    n: int = len(x) * 16
    s: np.ndarray = np.abs(np.fft.fftshift(np.fft.fft(x, n)))
    return 20 * np.log10(np.maximum(s / s.max(), 1e-12))


def log_spectrum(img: np.ndarray) -> np.ndarray:
    """log10 |FFT| of a 2-D image, DC at the centre (the 2-D spectrum panels of fig 5 all use this)."""
    return np.log10(np.abs(np.fft.fftshift(np.fft.fft2(img))) + 1e-6)


def fig_window_spectrum(out: Path) -> Path:
    """5: the taper in the frequency domain, as a chain.
    cause    the FFT takes the tile as periodic: its right end is followed by its left end; where they differ, it sees a JUMP
    problem  a jump holds every frequency: the spectrum LEAKS (multiplying by the tile's sharp-edged rectangle = smearing the spectrum by a
             sinc with high side lobes) -> (a) the windows' spectra, (b) a cosine of 8.5 cycles / 256 px leaking, (c) a real tile's 2-D spectrum
    harm     (d) the f0 = 24 band's amplitude on that tile without and with the taper, and the border / inside amplitude ratio
    fix      the Tukey taper brings both ends smoothly to 0 (after the mean is taken off); its price, a slightly wider main lobe in (a) and (b)."""
    rect: np.ndarray = np.ones(SIDE)
    tuk: np.ndarray = _taper(SIDE, CFG.taper_px, torch.device('cpu')).numpy()
    f: np.ndarray = np.fft.fftshift(np.fft.fftfreq(SIDE * 16)) * SIDE                # cycles per 256 px (the tile is 256 px)
    x: np.ndarray = np.arange(SIDE)
    cosine: np.ndarray = np.cos(2 * np.pi * 8.5 * x / SIDE)
    tile_cos: np.ndarray = np.tile(cosine[None, :], (SIDE, 1))
    tile_imgs: List[Tuple[str, np.ndarray]] = [('no taper', tile_cos), ('Tukey taper', tile_cos * np.outer(tuk, tuk))]
    tile_specs: List[np.ndarray] = [log_spectrum(t) for _, t in tile_imgs]
    t_lo: float = float(min(np.percentile(sp, 5) for sp in tile_specs))                   # one colour scale for both spectra, as in (c)
    t_hi: float = float(max(sp.max() for sp in tile_specs))
    t_half: float = float(SIDE // 2)
    pick: Pick = next(q for q in demo.picks(demo.results_of(out)) if q.role == 'main')
    turned: np.ndarray = demo.turned(pick.photo, pick.rotation)
    tl: np.ndarray = demo.tile_origins(int(turned.shape[0]), int(turned.shape[1]))
    ti: int = demo.centre_tile(turned, tl)                                               # the tile s02_maps draws its signal figure for
    ty: int = int(tl[ti, 0])
    tx: int = int(tl[ti, 1])
    grey: torch.Tensor = _grey(turned[ty:ty + SIDE, tx:tx + SIDE], demo.DEVICE)
    img: np.ndarray = (grey - grey.mean()).numpy()                                       # what the repo feeds the FFT before the taper
    lim: float = float(SIDE // 2)
    j: int
    name: str
    w2: np.ndarray
    fy, fx, r = frequency_grid(SIDE)
    band: np.ndarray = log_gabor(r, float(CFG.freqs[-1]), CFG.lg_sigma).numpy()            # the f0 = 24 band: the one a jump disturbs most
    edge: int = 8                                                                          # px of the border the ridge is measured on
    inner: np.ndarray = np.zeros((SIDE, SIDE), bool)
    inner[CFG.taper_px:-CFG.taper_px, CFG.taper_px:-CFG.taper_px] = True                   # the middle the taper leaves at weight 1
    border: np.ndarray = np.ones((SIDE, SIDE), bool)
    border[edge:-edge, edge:-edge] = False
    amps: List[np.ndarray] = []
    spectra: List[np.ndarray] = []
    for j, (name, w2) in enumerate((('no taper', np.ones((SIDE, SIDE))), ('Tukey taper', np.outer(tuk, tuk)))):
        spec: np.ndarray = np.fft.fft2(img * w2)
        spectra.append(log_spectrum(img * w2))
        fg: np.ndarray = spec * band
        amp: np.ndarray = np.sqrt(np.fft.ifft2(fg).real ** 2 + np.fft.ifft2(fg * (1j * fx.numpy() / r.numpy())).real ** 2
                                  + np.fft.ifft2(fg * (1j * fy.numpy() / r.numpy())).real ** 2)   # the band's local amplitude: |(even, odd x, odd y)|
        amps.append(amp)
    s_lo: float = float(min(np.percentile(sp, 5) for sp in spectra))                     # one colour scale for both spectra: the levels compare
    s_hi: float = float(max(sp.max() for sp in spectra))
    s2: np.ndarray
    g_lo: float = float(img.min())                                                         # one grey scale for both source images
    g_hi: float = float(img.max())
    vmax: float = float(max(a.max() for a in amps))
    ratios: List[float] = [float(a[border].mean() / a[inner].mean()) for a in amps]
    names: List[str] = ['no taper', 'Tukey taper']
    panel_in: float = 2.8
    full: float = demo.TICK_IN + demo.LABEL_IN                                             # the band of tick labels and an x label under a panel
    real: List[List[str]] = [[f'(c) a real tile: {pick.role}, tile {ti} (grey, mean off), {n}', f'(c) log |spectrum|, {n}',
                              f'(d) the harm: the f0 = {CFG.freqs[-1]:g} band\'s amplitude, {n}; mean amplitude within {edge} px of the border / in the middle = '
                              f'{ratios[j]:.2f}'] for j, n in enumerate(names)]
    g: demo.PictureGrid = demo.picture_grid(
        [[2, 2], [2, 2], [1, 1, 1, 1], [1, 1, 1], [1, 1, 1]], panel_in, 0.8, demo.YAXIS_IN,
        'the taper: the FFT takes the tile as periodic, so its left and right ends are joined; the Tukey taper brings the ends to 0.\n'
        '(a, b) the windows and a cosine; (c) a real tile\'s spectrum; (d) the f0 band\'s amplitude on that tile, both without and with the taper.',
        [['(a) the windows\' spectra: what every frequency of the image is smeared by', '(a) the same windows in space: a profile across the 256 px tile'],
         ['(b) a cosine of 8.5 cycles / 256 px (the tile\'s ends do not meet)',
          f'(b) the same cosine in space: the left end {cosine[0]:.2f} jumps to the right end {cosine[-1]:.2f} without the taper'],
         [t for n in names for t in (f'(b) the cosine as a {SIDE} px tile, {n}', f'(b) log |spectrum| of the cosine tile, {n}')],
         real[0], real[1]],
        [full, full + 0.65, full, full, full], cbar_cells=[(2, 1), (2, 3), (3, 1), (3, 2), (4, 1), (4, 2)])
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    ax[0][0].plot(f, spectrum_db(rect), color='#7f7f7f', lw=1.5, label='no taper (a rectangle: sinc)')
    ax[0][0].plot(f, spectrum_db(tuk), color='#1f4e9c', lw=1.8, label=f'Tukey taper ({CFG.taper_px} px ramps)')
    ax[0][0].set(xlim=(-12, 12), ylim=(-80, 3), xlabel='frequency (cycles / 256 px)', ylabel='dB')
    ax[0][0].legend(fontsize=9)
    ax[0][1].plot(np.arange(SIDE), rect, color='#7f7f7f', lw=1.5, label='no taper (a rectangle)')
    ax[0][1].plot(np.arange(SIDE), tuk, color='#1f4e9c', lw=1.8, label=f'Tukey taper ({CFG.taper_px} px ramps)')
    ax[0][1].set(xlim=(0, SIDE), ylim=(-0.05, 1.1), xlabel='px across the tile', ylabel='weight')
    ax[0][1].legend(fontsize=9, loc='center')
    ax[1][0].plot(f, spectrum_db(cosine * rect), color='#7f7f7f', lw=1.5, label='no taper: leaks far from 8.5')
    ax[1][0].plot(f, spectrum_db(cosine * tuk), color='#1f4e9c', lw=1.8, label='Tukey: a narrow peak at 8.5, a little wider')
    ax[1][0].axvline(8.5, color='#c0392b', ls=':', lw=1)
    ax[1][0].set(xlim=(0, 40), ylim=(-80, 3), xlabel='frequency (cycles / 256 px)', ylabel='dB')
    ax[1][0].legend(fontsize=9)
    ax[1][1].plot(x, cosine * rect, color='#7f7f7f', lw=1.5, label='no taper')
    ax[1][1].plot(x, cosine * tuk, color='#1f4e9c', lw=1.8, label='Tukey taper')
    ax[1][1].plot([0, SIDE - 1], [cosine[0], cosine[-1]], 'o', color='#c0392b', ms=6, label='the tile\'s left and right ends (the FFT joins them)')
    ax[1][1].set(xlim=(0, SIDE - 1), ylim=(-1.15, 1.15), xlabel='px across the tile', ylabel='value')
    ax[1][1].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=1)    # below the plot: it covers no curve
    k: int
    for k in range(2):
        ax[2][2 * k].imshow(tile_imgs[k][1], cmap='gray', vmin=-1, vmax=1)
        picture_axes(ax[2][2 * k])
        ax[2][2 * k].set(xlabel='x (px)', ylabel='y (px)')
        ims = ax[2][2 * k + 1].imshow(tile_specs[k], cmap='magma', extent=[-t_half - 0.5, t_half - 0.5, -t_half - 0.5, t_half - 0.5], origin='lower',
                                      vmin=t_lo, vmax=t_hi)
        picture_axes(ax[2][2 * k + 1])
        ax[2][2 * k + 1].set(xlim=(-16, 16), ylim=(-16, 16), xlabel='fx (cycles / 256 px)', ylabel='fy (cycles / 256 px)')
        fig.colorbar(ims, cax=g.cbars[(2, 2 * k + 1)])
    for j, (name, s2) in enumerate(zip(names, spectra)):
        src: np.ndarray = img * (np.ones((SIDE, SIDE)) if j == 0 else np.outer(tuk, tuk))   # the tile as given to the FFT
        axi: Axes = ax[3 + j][0]
        axi.imshow(src, cmap='gray', vmin=g_lo, vmax=g_hi)
        picture_axes(axi)
        axi.set(xlabel='x (px)', ylabel='y (px)')
        axs: Axes = ax[3 + j][1]
        im = axs.imshow(s2, cmap='magma', extent=[-lim, lim, -lim, lim], origin='lower', vmin=s_lo, vmax=s_hi)
        picture_axes(axs)
        axs.set(xlim=(-64, 64), ylim=(-64, 64), xlabel='fx (cycles / 256 px)', ylabel='fy (cycles / 256 px)')
        fig.colorbar(im, cax=g.cbars[(3 + j, 1)])
        axd: Axes = ax[3 + j][2]
        im = axd.imshow(amps[j], cmap='viridis', vmin=0, vmax=vmax)
        picture_axes(axd)
        axd.set(xlabel='x (px)', ylabel='y (px)')
        fig.colorbar(im, cax=g.cbars[(3 + j, 2)])
        print(f'figure 5 (d): {name}: border / middle amplitude {ratios[j]:.2f}', flush=True)
    path: Path = demo.save_checked(fig, out / '5_window_spectrum')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    diff: float = check_against_repo()
    print(f'check: these filters give the repo\'s unit vectors (max |difference| {diff:.2g} <= {CHECK_TOL:g})', flush=True)
    print(f'recipe localphase: freqs {CFG.freqs}, lg_sigma {CFG.lg_sigma}, taper_px {CFG.taper_px}, cell {CFG.cell}', flush=True)
    written: List[Path] = [fig_taper(out),
                           fig_radial(out),
                           fig_frequency_plane(out),
                           fig_impulse(out),
                           fig_window_spectrum(out)]
    print(f'wrote {[p.name for p in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
