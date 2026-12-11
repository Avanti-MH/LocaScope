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

from locascope.core.PlotStyle import GRID, style_axes                                    # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.stage2_retrieval.RetrieverPhaseTiles import (PHASETILES_RECIPES, RetrieverPhaseTilesConfig,   # noqa: E402
                                                                 _grey, _taper, monogenic_signals, windowed_spectrum)

from ExpAndVisualization.core import figure_check, page                                  # noqa: E402
from ExpAndVisualization.core.figures import REFERENCE, marker_style                                   # noqa: E402
from ExpAndVisualization.core.picture_grid import LABEL_IN, TICK_IN, YAXIS_IN, PictureGrid, picture_grid   # noqa: E402
from ExpAndVisualization.phasetiles import demo                                          # noqa: E402
from ExpAndVisualization.phasetiles.demo import Pick                                     # noqa: E402

CFG: RetrieverPhaseTilesConfig = PHASETILES_RECIPES['localphase']
SIDE: int = CFG.query_tile                       # 256: a query tile; the filters are the same for a region block (frequencies are per 256 px)
FREQ_SPAN: float = 4.0                           # figure 3 shows each band to +-FREQ_SPAN x f0 cycles / 256 px (its ring fills the panel)
SPACE_SPAN: float = 2.0                          # figure 4 shows each band to +-SPACE_SPAN wavelengths (256 / f0 px) round the centre
CHECK_TOL: float = 1e-5                          # the largest |difference| allowed between this script's unit vectors and the repo's
SEED: int = 0                                    # the test image of the check
ROW_OFFSET_PT: float = 4.0                       # a row label's distance left of its panel, points (figures 4 and 5: the panel has no tick labels)
FY_LABEL_PAD_PT: float = -6.0                    # figure 3: the f_y label stands close to its ticks, clear of the row's name left of it
FREQ_ROW_OFFSET_PT: float = YAXIS_IN * 72.0      # the same in figure 3, where the lower left panel keeps its tick labels and its axis label
IMPULSE_GAP_IN: float = 0.4                      # figure 4: the room between its columns, for the profile's y tick labels
LEGEND_BAND_IN: float = 0.25                     # the band under a picture grid that holds a figure legend
PANEL_LEGEND_IN: float = 0.22                    # the room a panel's own legend takes under its axis label (figure 5)
SPECTRUM_ASPECT: float = 0.6                     # figure 5: the height over the width of the plot panels of rows (a, b) and (c, d)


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
    """1: the Tukey taper. How to read it: (a) the weight along one side of a SIDE px tile (the grey bands are the two ramps of `taper_px` px, the weight 1 between them);
    (b) the 2-D taper, the outer product of that profile with itself, the weight of every pixel (white = 1)."""
    w: np.ndarray = _taper(SIDE, CFG.taper_px, torch.device('cpu')).numpy()
    g: PictureGrid = picture_grid('full', [[1, 1]], [['(a) profile', '(b) 2-D taper']], [TICK_IN + LABEL_IN], label_in=YAXIS_IN, cbar_cells=[(0, 1)])
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    style_axes(ax[0])
    ax[0].plot(np.arange(SIDE), w, color=demo.C_TOP)
    ax[0].axvspan(0, CFG.taper_px, color=GRID, alpha=0.6)
    ax[0].axvspan(SIDE - CFG.taper_px, SIDE, color=GRID, alpha=0.6)
    centre: float
    for centre in (CFG.taper_px / 2.0, SIDE - CFG.taper_px / 2.0):
        ax[0].text(centre, 0.5, 'ramp', rotation=90, ha='center', va='center', fontsize=page.SMALL_PT)
    ax[0].set(xlabel='position (px)', ylabel='weight', xlim=(0, SIDE), ylim=(-0.05, 1.05))
    im = ax[1].imshow(np.outer(w, w), cmap='gray', vmin=0, vmax=1)
    page.picture(ax[1])
    page.scale_bar(ax[1], 1.0, 'px', length=64.0)
    page.colourbar(fig, im, g.cbars[(0, 1)], 'weight')
    page.log_values('1_taper', {'tile_px': SIDE, 'taper_px': CFG.taper_px})
    path: Path = figure_check.save_checked(fig, out / '1_taper')
    plt.close(fig)
    return path


def fig_radial(out: Path) -> Path:
    """2: the radial response of each band, against frequency (cycles per 256 px) with the wavelength (px) on the top axis. How to read it: one curve a band, the
    log-Gabor of width sigma (`lg_sigma`, the DC bin is 0); the dotted line is the band's centre f0, the dashed line the half height."""
    r: torch.Tensor = torch.logspace(np.log10(0.5), np.log10(128.0), 600)
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('half', page.plot_height(1, 1))
    ax: Axes = grid[0][0]
    colours: List[str] = list(demo.ROT_COLOURS.values())
    ranges: Dict[str, object] = {'lg_sigma': CFG.lg_sigma}
    i: int
    f0: float
    for i, f0 in enumerate(CFG.freqs):
        lg: np.ndarray = torch.exp(-torch.log(r / f0) ** 2 / (2 * np.log(CFG.lg_sigma) ** 2)).numpy()
        half: np.ndarray = r.numpy()[lg >= 0.5]
        ax.plot(r.numpy(), lg, color=colours[i % len(colours)], label=rf'$f_0 = {f0:g}$')
        ax.axvline(f0, color=colours[i % len(colours)], ls=':', lw=1)
        ranges[f'f0_{f0:g}'] = f'wavelength {256 / f0:.0f} px, half height {half.min():.1f} .. {half.max():.1f} cycles / 256 px'
    ax.axhline(0.5, color=REFERENCE, ls='--', lw=1)
    ax.set_xscale('log')
    ax.set(xlabel='frequency (cycles / 256 px)', ylabel='gain', ylim=(-0.02, 1.05))
    top = ax.secondary_xaxis('top', functions=(lambda f: 256.0 / np.maximum(f, 1e-9), lambda lam: 256.0 / np.maximum(lam, 1e-9)))
    top.set_xlabel('wavelength (px)')
    handles: List[Line2D] = ax.get_legend_handles_labels()[0]
    page.legend_below(fig, handles, ncol=min(4, len(handles)))
    page.log_values('2_radial', ranges)
    path: Path = figure_check.save_checked(fig, out / '2_radial')
    plt.close(fig)
    return path


def fig_frequency_plane(out: Path) -> Path:
    """3: each band's three filters in the frequency plane (DC at the centre). How to read it: a row a band, a column a filter; even = |lg|, odd x / odd y = the imaginary
    part (red positive, blue negative); every panel is drawn over the same frequency range (+-FREQ_SPAN x the largest f0, cycles / 256 px; $f_x$ across, $f_y$ up) and on its own
    colour scale (0 .. its maximum, or symmetric about 0); the ticks are those of the lower left panel."""
    fy, fx, r = frequency_grid(SIDE)
    lim: float = float(SIDE // 2) * 256.0 / SIDE
    ext: List[float] = [-lim, lim, -lim, lim]
    nb: int = len(CFG.freqs)
    headers: List[str] = ['even', r'odd $x$ (Im)', r'odd $y$ (Im)']
    g: PictureGrid = picture_grid('full', [[1, 1, 1]] * nb, [headers] + [['', '', '']] * (nb - 1), [0.0] * (nb - 1) + [TICK_IN + LABEL_IN],
                                  label_in=YAXIS_IN + LABEL_IN, title_loc='center')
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
            ax[i][j].imshow(v, cmap='RdBu_r' if name != 'even' else 'viridis', vmin=-m if name != 'even' else 0, vmax=m, extent=ext, origin='lower')
            ax[i][j].set(xlim=(-span, span), ylim=(-span, span))
            ax[i][j].set_aspect('equal')
            page.function_image(ax[i][j])
            if i == nb - 1 and j == 0:
                ax[i][j].set_xlabel(r'$f_x$')
                ax[i][j].set_ylabel(r'$f_y$', labelpad=FY_LABEL_PAD_PT)
            else:
                ax[i][j].tick_params(labelbottom=False, labelleft=False)
        ax[i][0].annotate(rf'$f_0 = {f0:g}$', xy=(0.0, 0.5), xycoords='axes fraction', xytext=(-FREQ_ROW_OFFSET_PT, 0.0), textcoords='offset points',
                          rotation=90, ha='right', va='center')
    page.log_values('3_frequency_plane', {'range_cycles_per_256px': f'+-{span:g}'})
    path: Path = figure_check.save_checked(fig, out / '3_frequency_plane')
    plt.close(fig)
    return path


def fig_impulse(out: Path) -> Path:
    """4: the impulse response of each filter (a unit pixel at the centre through it). How to read it: a row a band; the first three columns are the response in space (red
    positive, blue negative, each on its own symmetric colour scale), each band to +-SPACE_SPAN of its own wavelengths (256 / f0 px) round the centre, so the panel's width is
    4 wavelengths; the last column is the profile through the centre row (even, odd x) and column (odd y) over the same range, its x axis in wavelengths. Even = a ring detector
    (lines), odd x / odd y = edge detectors along x / y; their ratio at a pixel is the local phase."""
    fy, fx, r = frequency_grid(SIDE)
    c: int = SIDE // 2
    ext: List[float] = [-c - 0.5, SIDE - c - 0.5, SIDE - c - 0.5, -c - 0.5]           # the whole tile, centred: each panel zooms to its band below
    nb: int = len(CFG.freqs)
    headers: List[str] = ['even', r'odd $x$', r'odd $y$', 'profile']
    g: PictureGrid = picture_grid('full', [[1, 1, 1, 1]] * nb, [headers] + [['', '', '', '']] * (nb - 1), [TICK_IN] * (nb - 1) + [TICK_IN + LABEL_IN],
                                  gap_in=IMPULSE_GAP_IN, label_in=LABEL_IN, legend_in=LEGEND_BAND_IN, title_loc='center')
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    style: Dict[str, Tuple[str, str, str]] = {'even': (demo.C_FOUND, '-', 'even'), 'odd x': (demo.C_TRUE, '-', r'odd $x$'), 'odd y': (demo.C_TOP, '--', r'odd $y$')}
    ranges: Dict[str, object] = {}
    i: int
    f0: float
    for i, f0 in enumerate(CFG.freqs):
        delta: torch.Tensor = torch.zeros(SIDE, SIDE)
        delta[c, c] = 1.0
        spec: torch.Tensor = torch.fft.fft2(delta)
        lam: float = 256.0 / float(f0)                                                 # the band's wavelength, px
        half: float = min(SPACE_SPAN * lam, float(c))                                  # this band's own range: 2 wavelengths
        prof: Dict[str, np.ndarray] = {}
        j: int
        name: str
        h: torch.Tensor
        for j, (name, h) in enumerate(band_filters(fy, fx, r, float(f0)).items()):
            k: np.ndarray = torch.fft.ifft2(spec * h).real.numpy()
            m: float = float(np.abs(k).max())
            ax[i][j].imshow(k, cmap='RdBu_r', vmin=-m, vmax=m, extent=ext)
            ax[i][j].set(xlim=(-half, half), ylim=(half, -half))
            page.picture(ax[i][j])
            prof[name] = k[:, c] if name == 'odd y' else k[c, :]
        page.scale_bar(ax[i][0], 1.0, 'px', length=lam)
        x: np.ndarray = np.arange(SIDE) - c
        keep: np.ndarray = np.abs(x) <= half
        style_axes(ax[i][3])
        p: np.ndarray
        for name, p in prof.items():
            ax[i][3].plot(x[keep] / lam, p[keep], color=style[name][0], ls=style[name][1], label=style[name][2])
        ax[i][3].axhline(0, color=REFERENCE, lw=0.8)
        ax[i][3].set_xlim(-half / lam, half / lam)
        if i == nb - 1:
            ax[i][3].set_xlabel(r'position ($\lambda$)')
        ax[i][0].annotate(rf'$f_0 = {f0:g}$', xy=(0.0, 0.5), xycoords='axes fraction', xytext=(-ROW_OFFSET_PT, 0.0), textcoords='offset points',
                          rotation=90, ha='right', va='center')
        ranges[f'f0_{f0:g}'] = f'wavelength {lam:.1f} px, panel +-{half:.1f} px'
    handles: List[Line2D] = ax[nb - 1][3].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False)
    page.log_values('4_impulse', ranges)
    path: Path = figure_check.save_checked(fig, out / '4_impulse')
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


def legend_under(ax: Axes, drop_in: float) -> None:
    """The panel's own legend, one row, `drop_in` inches under the panel's bottom edge (below its tick labels and axis label): it covers no data."""
    height_in: float = ax.get_position().height * ax.figure.get_figheight()
    handles: List[Line2D] = ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -drop_in / height_in), ncol=len(handles), frameon=False, borderaxespad=0.0,
              handlelength=1.2, columnspacing=0.8)


def fig_window_spectrum(out: Path) -> Path:
    """5: the taper in the frequency domain, as a chain.
    cause    the FFT takes the tile as periodic: its right end is followed by its left end; where they differ, it sees a JUMP
    problem  a jump holds every frequency: the spectrum LEAKS (multiplying by the tile's sharp-edged rectangle = smearing the spectrum by a
             sinc with high side lobes) -> (a) the windows' spectra, (c) a cosine of 8.5 cycles / 256 px leaking, (i, j) a real tile's 2-D spectrum
    harm     (k) the f0 = 24 band's amplitude on that tile without and with the taper (the border / middle amplitude ratio is in the log)
    fix      the Tukey taper brings both ends smoothly to 0 (after the mean is taken off); its price, a slightly wider main lobe in (a) and (c).
    How to read it: (a, b) the rectangle and the Tukey taper, as spectra (dB, peak 0) and as profiles across the tile; (c, d) a cosine through each, the red dots in (d) are
    the tile's two ends, which the FFT joins; (e - h) the cosine as a tile and its 2-D spectrum (log10 |FFT|, the same scale for both), without and with the taper; (i - k) the
    real tile (grey, mean off, as the repo feeds the FFT), its log spectrum and the f0 = 24 band's local amplitude, one row without and one with the taper. The spectrum
    axes are $f_x$ across and $f_y$ up, in cycles / 256 px."""
    rect: np.ndarray = np.ones(SIDE)
    tuk: np.ndarray = _taper(SIDE, CFG.taper_px, torch.device('cpu')).numpy()
    f: np.ndarray = np.fft.fftshift(np.fft.fftfreq(SIDE * 16)) * SIDE                # cycles per 256 px (the tile is 256 px)
    x: np.ndarray = np.arange(SIDE)
    cosine: np.ndarray = np.cos(2 * np.pi * 8.5 * x / SIDE)
    tile_cos: np.ndarray = np.tile(cosine[None, :], (SIDE, 1))
    tile_imgs: List[np.ndarray] = [tile_cos, tile_cos * np.outer(tuk, tuk)]
    tile_specs: List[np.ndarray] = [log_spectrum(t) for t in tile_imgs]
    t_lo: float = float(min(np.percentile(sp, 5) for sp in tile_specs))                   # one colour scale for both spectra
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
    for j, (name, w2) in enumerate((('no taper', np.ones((SIDE, SIDE))), ('taper', np.outer(tuk, tuk)))):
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
    names: List[str] = ['no taper', 'taper']
    full: float = TICK_IN + LABEL_IN                                                       # the band of tick labels and an x label under a panel
    plot_foot: float = full + PANEL_LEGEND_IN
    g: PictureGrid = picture_grid(
        'full', [[2, 2], [2, 2], [1, 1, 1, 1], [1, 1, 1], [1, 1, 1]],
        [['(a) window spectra', '(b) window profiles'], ['(c) cosine spectra', '(d) cosine profiles'],
         ['(e) cosine tile', '(f) its spectrum', '(g) tapered tile', '(h) its spectrum'],
         ['(i) real tile', '(j) spectrum', '(k) band amplitude'], ['', '', '']],
        [plot_foot, plot_foot, full, full, full], label_in=YAXIS_IN, aspects=[[SPECTRUM_ASPECT] * 2, [SPECTRUM_ASPECT] * 2, [None] * 4, [None] * 3, [None] * 3],
        cbar_cells=[(2, 1), (2, 3), (3, 1), (3, 2), (4, 1), (4, 2)])
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    panel: Axes
    for panel in (ax[0][0], ax[0][1], ax[1][0], ax[1][1]):
        style_axes(panel)
    ax[0][0].plot(f, spectrum_db(rect), color=REFERENCE, label='no taper')
    ax[0][0].plot(f, spectrum_db(tuk), color=demo.C_TOP, label='taper')
    ax[0][0].set(xlim=(-12, 12), ylim=(-80, 3), xlabel='frequency (cycles / 256 px)', ylabel='dB')
    ax[0][1].plot(np.arange(SIDE), rect, color=REFERENCE, label='no taper')
    ax[0][1].plot(np.arange(SIDE), tuk, color=demo.C_TOP, label='taper')
    ax[0][1].set(xlim=(0, SIDE), ylim=(-0.05, 1.1), xlabel='position (px)', ylabel='weight')
    ax[1][0].plot(f, spectrum_db(cosine * rect), color=REFERENCE, label='no taper')
    ax[1][0].plot(f, spectrum_db(cosine * tuk), color=demo.C_TOP, label='taper')
    ax[1][0].axvline(8.5, color=demo.C_TRUE, ls=':', lw=1)
    ax[1][0].set(xlim=(0, 40), ylim=(-80, 3), xlabel='frequency (cycles / 256 px)', ylabel='dB')
    ax[1][1].plot(x, cosine * rect, color=REFERENCE, label='no taper')
    ax[1][1].plot(x, cosine * tuk, color=demo.C_TOP, label='taper')
    ax[1][1].plot([0, SIDE - 1], [cosine[0], cosine[-1]], 'o', ms=4, label='tile ends', **marker_style(demo.C_TRUE, True))
    ax[1][1].set(xlim=(0, SIDE - 1), ylim=(-1.15, 1.15), xlabel='position (px)', ylabel='value')
    for panel in (ax[0][0], ax[0][1], ax[1][0], ax[1][1]):
        legend_under(panel, full)
    k: int
    for k in range(2):
        ax[2][2 * k].imshow(tile_imgs[k], cmap='gray', vmin=-1, vmax=1)
        page.picture(ax[2][2 * k])
        ims = ax[2][2 * k + 1].imshow(tile_specs[k], cmap='magma', extent=[-t_half - 0.5, t_half - 0.5, -t_half - 0.5, t_half - 0.5], origin='lower',
                                      vmin=t_lo, vmax=t_hi)
        ax[2][2 * k + 1].set(xlim=(-16, 16), ylim=(-16, 16), xlabel=r'$f_x$')
        page.function_image(ax[2][2 * k + 1])
        ax[2][2 * k + 1].tick_params(labelleft=False)
        page.colourbar(fig, ims, g.cbars[(2, 2 * k + 1)], r'$\log_{10}|F|$')
    page.scale_bar(ax[2][0], 1.0, 'px', length=64.0)
    for j, (name, s2) in enumerate(zip(names, spectra)):
        src: np.ndarray = img * (np.ones((SIDE, SIDE)) if j == 0 else np.outer(tuk, tuk))   # the tile as given to the FFT
        axi: Axes = ax[3 + j][0]
        axi.imshow(src, cmap='gray', vmin=g_lo, vmax=g_hi)
        page.picture(axi)
        page.scale_bar(axi, 1.0, 'px', length=64.0)
        axi.annotate(name, xy=(0.0, 0.5), xycoords='axes fraction', xytext=(-ROW_OFFSET_PT, 0.0), textcoords='offset points', rotation=90, ha='right', va='center')
        axs: Axes = ax[3 + j][1]
        im = axs.imshow(s2, cmap='magma', extent=[-lim, lim, -lim, lim], origin='lower', vmin=s_lo, vmax=s_hi)
        axs.set(xlim=(-64, 64), ylim=(-64, 64), xlabel=r'$f_x$')
        page.function_image(axs)
        axs.tick_params(labelleft=False)
        page.colourbar(fig, im, g.cbars[(3 + j, 1)], r'$\log_{10}|F|$')
        axd: Axes = ax[3 + j][2]
        im = axd.imshow(amps[j], cmap='viridis', vmin=0, vmax=vmax)
        page.picture(axd)
        page.colourbar(fig, im, g.cbars[(3 + j, 2)], 'amplitude')
    page.log_values('5_window_spectrum', {'cosine_left_end': f'{cosine[0]:.2f}', 'cosine_right_end': f'{cosine[-1]:.2f}', 'tile': f'{pick.role} tile {ti}',
                                          f'border_over_middle_amplitude_{names[0]}': f'{ratios[0]:.2f}', f'border_over_middle_amplitude_{names[1]}': f'{ratios[1]:.2f}',
                                          'border_px': edge, 'band_f0': f'{CFG.freqs[-1]:g}'})
    path: Path = figure_check.save_checked(fig, out / '5_window_spectrum')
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
