"""phasetiles, step 2: a photo cut into tiles, and a tile made a local phase map (RetrieverPhaseTiles.py docstring, steps 2 and 3).

For the photo (demo.SELECTED) four figures:
    1_<role>_tiles            the photo turned by the rotation stage 3 answered with, every 256 px tile boxed and numbered (row-major, the repo's order)
    2_<role>_signal           the tile nearest the photo's centre, one row a step: RGB, grey, mean off x taper (drawn only); the unit vector of
                              every band (`monogenic_signals`); the same averaged on cells (`phase_map`: what is matched)
    3_<role>_photo_vs_scan    that tile beside the scan where stage 3 put it (the tile's four corners by stage 3's homography, a margin round
                              their box, read at the answer's level), and the maps of both. The scan is not aligned or scaled.
    4_<role>_local_phase      one structure-rich pixel of that tile: its (even, odd x, odd y) vector in each band, with the local phase and the orientation

It checks the tile grid drawn here against the repo's (`BlockMapCells.query`) and the maps made here against its tile kernels (max |difference|
below CHECK_TOL), else it stops. The tile top-lefts are the one piece written again (demo.tile_origins): the repo cuts them inside `query`.

Usage (a compute node; never the login node):  python -m ExpAndVisualization.phasetiles.s02_maps <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

from locascope.core.PlotStyle import style_axes                                      # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
import cv2                                                                           # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
from matplotlib.lines import Line2D                                                 # noqa: E402
from matplotlib.patches import Polygon, Rectangle                                    # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import _grey, _taper, monogenic_signals, phase_map   # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import BlockMapProvider, QueryCells, tile_grid  # noqa: E402

from ExpAndVisualization.core import figure_check, page                              # noqa: E402
from ExpAndVisualization.core.features.sig import SignalSpec, build_monogenic        # noqa: E402
from ExpAndVisualization.core.figures import REFERENCE, marker_style                              # noqa: E402
from ExpAndVisualization.core.picture_grid import LABEL_IN, TICK_IN, PictureGrid, picture_grid   # noqa: E402
from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, DEVICE, Pick                    # noqa: E402

CHECK_TOL: float = 1e-5                          # the largest |difference| allowed between this step's tile maps and the repo's
CHECK_TOL_UNIT: float = 1e-3                     # figure 4: the largest |difference| allowed between the raw vector over its length and the repo's unit vector
MARGIN_PX: int = 128                            # level px read round the box of a tile's corners
TILE_COLOURS: List[str] = ['#1f4e9c', '#c0392b', '#2e8b57', '#8e44ad', '#b9770e', '#117a8b', '#7b241c', '#4a235a']
ROW_OFFSET_PT: float = 4.0                       # a row label's distance left of its panel, points
LEGEND_BAND_IN: float = 0.25                     # the band under a picture grid that holds a figure legend
STRUCTURE_PX: int = 15                           # the side of the window whose grey variance picks the structure-rich pixel of figure 4
ZOOM_PX: int = 16                                # figure 4's zoom shows +-ZOOM_PX px round the pixel
PLANE_GAP_IN: float = 0.45                       # figure 4: the room between its columns, for the planes' y tick labels
ARC_E: float = 0.3                               # figure 4: the radius of the angle arcs, in units of the amplitude A
LABEL_E: float = 0.45                            # and of the angle labels
VECTOR_LIM: float = 1.15                         # figure 4: the planes show +-VECTOR_LIM x A


def check_against_repo(p: Pick, tl: np.ndarray) -> float:
    """The largest |difference| between the tile maps made here and the repo's `QuerySpectra.q`; stops when the tile grid differs from the repo's
    `offsets` or the maps differ by more than CHECK_TOL."""
    qc: QueryCells = demo.cells().query(p.photo, p.rotation)
    cell: int = CFG.cell
    grid: np.ndarray = tile_grid(np.round(tl[:, 0] / cell).astype(int), np.round(tl[:, 1] / cell).astype(int))
    if not np.array_equal(grid, qc.offsets):
        raise SystemExit(f'{p.role}: the tile grid drawn here is not the repo\'s (offsets differ)')
    g: torch.Tensor = _grey(demo.turned(p.photo, p.rotation), DEVICE)
    qt: int = CFG.query_tile
    y: int
    x: int
    mine: torch.Tensor = torch.stack([phase_map(g[y:y + qt, x:x + qt], CFG) for y, x in tl])
    mine = (mine - mine.mean(dim=(2, 3), keepdim=True)).double()
    diff: float = float((mine - qc.kernels.q).abs().max())
    if diff > CHECK_TOL:
        raise SystemExit(f'{p.role}: the tile maps made here are not the repo\'s: max |difference| {diff:.3g} > {CHECK_TOL:g}')
    return diff


def fig_tiles(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray) -> Path:
    """1: the turned photo with its tiles. How to read it: the photo as the retriever turns it, every query tile boxed and numbered in the repo's order (row-major); the
    scale bar is in photo px."""
    qt: int = CFG.query_tile
    h: int = int(img.shape[0])
    w: int = int(img.shape[1])
    rows: int = len(np.unique(tl[:, 0]))
    cols: int = len(np.unique(tl[:, 1]))
    g: PictureGrid = picture_grid('full', [[1]], [['']], [0.0], aspects=[[float(h) / float(w)]])
    fig: Figure = g.fig
    ax: Axes = g.axes[0][0]
    ax.imshow(img)
    page.picture(ax)
    page.scale_bar(ax, 1.0, 'px')
    tiles: Dict[str, object] = {'turned_deg': p.rotation, 'photo_px': f'{w} x {h}', 'tiles': f'{rows} x {cols} of {qt} px every {CFG.tile_stride} px'}
    i: int
    for i in range(len(tl)):
        colour: str = TILE_COLOURS[i % len(TILE_COLOURS)]
        y: int = int(tl[i, 0])
        x: int = int(tl[i, 1])
        ax.add_patch(Rectangle((x, y), qt, qt, fill=False, ec=colour, lw=1.5))
        ax.text(x + 8, y + 8, str(i), color=colour, va='top', bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
        tiles[f'tile_{i}'] = f'y {y}, x {x}'
    page.log_values(f'1_{p.role}_tiles', tiles)
    path: Path = figure_check.save_checked(fig, out / f'1_{p.role}_tiles')
    plt.close(fig)
    return path


def fig_signal(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray) -> Path:
    """2: the tile nearest the photo's centre, step by step into its map. How to read it: row 1, the tile (RGB), its grey (0.299 R + 0.587 G + 0.114 B) and the grey with the
    mean off times the Tukey taper (`taper_px` ramps; drawn only, `windowed_spectrum` does it inside the spectrum); row 2, the unit monogenic vector of each band, every pixel
    (even, odd x, odd y of each f0); row 3, the same averaged on `cell` x `cell` px cells (what a tile is matched by). Red positive, blue negative, one scale for rows 2 and 3."""
    qt: int = CFG.query_tile
    i: int = demo.centre_tile(img, tl)
    y: int = int(tl[i, 0])
    x: int = int(tl[i, 1])
    tile: np.ndarray = img[y:y + qt, x:x + qt]
    g: torch.Tensor = _grey(tile, DEVICE)
    taper: torch.Tensor = _taper(qt, CFG.taper_px, DEVICE)
    tapered: torch.Tensor = (g - g.mean()) * taper[:, None] * taper[None, :]       # drawn only: `windowed_spectrum` does it inside the spectrum
    units: torch.Tensor = monogenic_signals(g[None], ('localphase',), CFG.freqs, CFG.pc_scales, CFG.lg_sigma, CFG.taper_px)['localphase'][0]
    pooled: torch.Tensor = phase_map(g, CFG)
    n: int = int(units.shape[0])
    names: List[str] = [rf'$f_0 = {f0:g}$, {k}' for f0 in CFG.freqs for k in ('even', r'odd $x$', r'odd $y$')]
    gr: PictureGrid = picture_grid('full', [[1] * 3, [1] * n, [1] * n], [['RGB', 'grey', 'tapered'], names, [''] * n], [0.0, 0.0, 0.0], label_in=LABEL_IN, title_loc='center',
                                   cbar=True, cbar_rows=(1, 2))
    fig: Figure = gr.fig
    first: List[Axes] = gr.axes[0]
    first[0].imshow(tile)
    first[1].imshow(g.numpy(), cmap='gray', vmin=0, vmax=255)
    m: float = float(tapered.abs().max())
    first[2].imshow(tapered.numpy(), cmap='RdBu', vmin=-m, vmax=m)
    a: Axes
    for a in first:
        page.picture(a)
    page.scale_bar(first[0], 1.0, 'px')
    c: int
    for c in range(n):
        a1: Axes = gr.axes[1][c]
        a1.imshow(units[c].numpy(), cmap='RdBu', vmin=-1, vmax=1)
        page.picture(a1)
        a2: Axes = gr.axes[2][c]
        im = a2.imshow(pooled[c].numpy(), cmap='RdBu', vmin=-1, vmax=1)
        page.picture(a2)
    row: int
    label: str
    for row, label in ((1, 'unit vector'), (2, 'map')):
        gr.axes[row][0].annotate(label, xy=(0.0, 0.5), xycoords='axes fraction', xytext=(-ROW_OFFSET_PT, 0.0), textcoords='offset points', rotation=90,
                                 ha='right', va='center')
    assert gr.cbar is not None
    page.colourbar(fig, im, gr.cbar, 'value')
    page.log_values(f'2_{p.role}_signal', {'tile': i, 'tile_y_x': f'{y}, {x}', 'tile_px': qt, 'taper_px': CFG.taper_px, 'cell_px': CFG.cell,
                                           'map_cells': f'{pooled.shape[1]} x {pooled.shape[2]}'})
    path: Path = figure_check.save_checked(fig, out / f'2_{p.role}_signal')
    plt.close(fig)
    return path


def fig_photo_vs_scan(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray, reader: SlideReader) -> Path:
    """3: the centre tile beside the scan where stage 3 put it, and both maps. How to read it: row 1, the photo tile (turned by the photo's rotation) and its phase map per band
    (the three channels as RGB); row 2, the scan as read round the tile's four corners by stage 3's homography (the red quadrilateral) and its phase map per band. The scan is
    not aligned or scaled: its level and size are in the log."""
    qt: int = CFG.query_tile
    i: int = demo.centre_tile(img, tl)
    y: int = int(tl[i, 0])
    x: int = int(tl[i, 1])
    tile: np.ndarray = img[y:y + qt, x:x + qt]
    quad_l0: np.ndarray = demo.turned_to_l0(p, demo.box_corners(x, y, qt, qt))
    lo: np.ndarray = quad_l0.min(axis=0) - MARGIN_PX * p.ds
    hi: np.ndarray = quad_l0.max(axis=0) + MARGIN_PX * p.ds
    x0: int = int(np.floor(lo[0]))
    y0: int = int(np.floor(lo[1]))
    w_px: int = int(np.ceil((hi[0] - x0) / p.ds))
    h_px: int = int(np.ceil((hi[1] - y0) / p.ds))
    scan: np.ndarray = reader.read(x0, y0, ReadSpec(w_px, h_px), p.ds, level=p.level)
    if scan is None:
        raise SystemExit(f'{p.role}: the scan box x {x0}, y {y0}, {w_px} x {h_px} level-{p.level} px runs off the slide')
    quad: np.ndarray = demo.crop_px(quad_l0, x0, y0, p.ds)
    provider: BlockMapProvider = demo.cells().provider
    scan_map: torch.Tensor = provider.block_map(scan).cpu()
    tile_map: torch.Tensor = phase_map(_grey(tile, DEVICE), CFG)
    cell: int = CFG.cell
    n_cols: int = 1 + len(CFG.freqs)
    g: PictureGrid = picture_grid(
        'full', [[1] * n_cols] * 2, [['image'] + [rf'map, $f_0 = {f0:g}$' for f0 in CFG.freqs], [''] * n_cols], [0.0, 0.0], label_in=LABEL_IN, title_loc='center',
        aspects=[[1.0] * n_cols, [float(h_px) / float(w_px)] * n_cols], legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    ax[0][0].imshow(tile)
    ax[1][0].imshow(scan)
    ax[1][0].add_patch(Polygon(quad, closed=True, fill=False, ec=demo.C_TRUE, lw=1.5))
    b: int
    f0: float
    for b, f0 in enumerate(CFG.freqs):
        ax[0][1 + b].imshow(demo.phase_rgb(tile_map, b), extent=[0, qt, qt, 0])
        ax[1][1 + b].imshow(demo.phase_rgb(scan_map, b), extent=[0, scan_map.shape[2] * cell, scan_map.shape[1] * cell, 0])
        ax[1][1 + b].add_patch(Polygon(quad, closed=True, fill=False, ec=demo.C_TRUE, lw=1.5))
    a: Axes
    for a in [q for row in ax for q in row]:
        page.picture(a)
    page.scale_bar(ax[0][0], 1.0, 'px')
    page.scale_bar(ax[1][0], 1.0, 'level px')
    label: str
    row: int
    for row, label in ((0, 'photo tile'), (1, 'scan')):
        ax[row][0].annotate(label, xy=(0.0, 0.5), xycoords='axes fraction', xytext=(-ROW_OFFSET_PT, 0.0), textcoords='offset points', rotation=90,
                            ha='right', va='center')
    fig.legend(handles=[Line2D([], [], color=demo.C_TRUE, label='tile corners')], loc='lower center', bbox_to_anchor=(0.5, 0.0), frameon=False)
    page.log_values(f'3_{p.role}_photo_vs_scan', {'tile': i, 'turned_deg': p.rotation, 'tile_px': qt, 'level': p.level, 'scan_px': f'{w_px} x {h_px}'})
    path: Path = figure_check.save_checked(fig, out / f'3_{p.role}_photo_vs_scan')
    plt.close(fig)
    sides: List[float] = [float(np.linalg.norm(quad[(k + 1) % 4] - quad[k])) / qt for k in range(4)]
    c_tile: np.ndarray = np.array([[x + qt / 2.0, y + qt / 2.0], [img.shape[1] / 2.0, img.shape[0] / 2.0]])
    mapped: np.ndarray = demo.turned_to_l0(p, c_tile) / p.ds
    shift: np.ndarray = (mapped[0] - mapped[1]) - (c_tile[0] - c_tile[1])
    print(f'{p.role} tile {i}: quad sides / {qt} (level px): {[round(s, 3) for s in sides]}; tile centre relative to the photo centre, '
          f'by the homography minus as drawn: ({shift[0]:+.1f}, {shift[1]:+.1f}) level px, |{float(np.hypot(*shift)):.1f}|', flush=True)
    return path


def structure_pixel(grey: torch.Tensor) -> Tuple[int, int]:
    """(y, x) of the pixel of a grey tile [H, W] whose STRUCTURE_PX x STRUCTURE_PX neighbourhood has the largest grey variance, among the pixels the taper leaves alone (more
    than `taper_px` from every border): a place with an edge or a texture in it, where the phase is well defined. Only picks the place; the vector is the repo's."""
    a: np.ndarray = grey.numpy().astype(np.float32)
    size: Tuple[int, int] = (STRUCTURE_PX, STRUCTURE_PX)
    var: np.ndarray = cv2.blur(a * a, size) - cv2.blur(a, size) ** 2
    m: int = CFG.taper_px
    inner: np.ndarray = var[m:-m, m:-m]
    py: int
    px: int
    py, px = (int(v) for v in np.unravel_index(int(np.argmax(inner)), inner.shape))
    return py + m, px + m


def arc(radius: float, start: float, stop: float) -> Tuple[np.ndarray, np.ndarray]:
    """The points (x, y) of a circle arc of `radius` from angle `start` to `stop` (radians)."""
    t: np.ndarray = np.linspace(start, stop, 40)
    return radius * np.cos(t), radius * np.sin(t)


def fig_local_phase(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray) -> Path:
    """4: the local phase of one pixel. How to read it: (a) the tile nearest the photo's centre with the chosen pixel marked (+), (d) a zoom round it. For each band f0, the
    `build_monogenic` (unit=False) gives that pixel's vector (e, o_x, o_y): (even, odd x, odd y), with its amplitude kept; divided by its length it is the repo's
    `monogenic_signals` unit vector, which is checked (the figure stops when they differ). The phase panels draw it in the plane of e (across) and |o| = sqrt(o_x^2 + o_y^2) (up):
    the arrow is the vector, whose length is the amplitude $A$ and whose angle to the e axis is the local phase $\varphi$ = atan2(|o|, e) (0: a line, pi / 2: an edge, pi: a dark
    line); the circle of radius A is the reference. The direction panels draw o_x (across) and o_y (down, as the image's y) and the orientation $\theta$ = atan2(o_y, o_x) of the
    edge. The axes are in the raw units of the vector, so they differ between the two bands. The pixel is the one with the most grey variance round it (`structure_pixel`)."""
    qt: int = CFG.query_tile
    i: int = demo.centre_tile(img, tl)
    y: int = int(tl[i, 0])
    x: int = int(tl[i, 1])
    tile: np.ndarray = img[y:y + qt, x:x + qt]
    g: torch.Tensor = _grey(tile, DEVICE)
    units: torch.Tensor = monogenic_signals(g[None], ('localphase',), CFG.freqs, CFG.pc_scales, CFG.lg_sigma, CFG.taper_px)['localphase'][0]
    raw: torch.Tensor = build_monogenic(g[None], SignalSpec('monogenic', tuple(float(f0) for f0 in CFG.freqs), CFG.lg_sigma, unit=False, channels='all'))[0]
    py: int
    px: int
    py, px = structure_pixel(g)
    nb: int = len(CFG.freqs)
    if nb != 2:
        raise SystemExit(f'figure 4 has a tile and a zoom for the two bands of the recipe, which has {nb}')
    titles: List[List[str]] = []
    k: int = 0
    b: int
    for b in range(nb):
        row_titles: List[str] = []
        text: str
        for text in (f'tile {i}' if b == 0 else 'zoom', rf'$f_0 = {CFG.freqs[b]:g}$ phase', rf'$f_0 = {CFG.freqs[b]:g}$ direction'):
            row_titles.append(f'({chr(ord("a") + k)}) {text}')
            k += 1
        titles.append(row_titles)
    gr: PictureGrid = picture_grid('full', [[1, 1, 1]] * nb, titles, [TICK_IN + LABEL_IN] * nb, gap_in=PLANE_GAP_IN)
    fig: Figure = gr.fig
    ax: List[List[Axes]] = gr.axes
    ax[0][0].imshow(tile)
    page.picture(ax[0][0])
    page.scale_bar(ax[0][0], 1.0, 'px')
    ax[0][0].plot([px], [py], '+', ms=10, **marker_style(demo.C_TRUE, True))
    lo_y: int = max(py - ZOOM_PX, 0)
    lo_x: int = max(px - ZOOM_PX, 0)
    patch: np.ndarray = tile[lo_y:py + ZOOM_PX + 1, lo_x:px + ZOOM_PX + 1]
    ax[1][0].imshow(patch, interpolation='nearest', extent=[lo_x - 0.5, lo_x + patch.shape[1] - 0.5, lo_y + patch.shape[0] - 0.5, lo_y - 0.5])
    ax[1][0].plot([px], [py], '+', ms=10, **marker_style(demo.C_TRUE, True))
    page.picture(ax[1][0])
    page.scale_bar(ax[1][0], 1.0, 'px')
    values: Dict[str, object] = {'tile': i, 'pixel_y_x': f'{py}, {px} (in the tile)'}
    unit: np.ndarray = np.linspace(0.0, 2.0 * np.pi, 200)
    f0: float
    for b, f0 in enumerate(CFG.freqs):
        e: float
        ox: float
        oy: float
        e, ox, oy = (float(v) for v in raw[3 * b:3 * b + 3, py, px])
        o: float = float(np.hypot(ox, oy))
        amplitude: float = float(np.sqrt(e * e + ox * ox + oy * oy))
        phi: float = float(np.arctan2(o, e))
        theta: float = float(np.arctan2(oy, ox))
        gap: float = float(np.abs(np.array([e, ox, oy]) / amplitude - units[3 * b:3 * b + 3, py, px].numpy()).max())
        if gap > CHECK_TOL_UNIT:
            raise SystemExit(f'{p.role} f0 {f0:g}: the raw vector of `build_monogenic` divided by its length is not the repo\'s `monogenic_signals` unit vector at pixel '
                             f'({py}, {px}): max |difference| {gap:.3g} > {CHECK_TOL_UNIT:g}')
        values[f'f0_{f0:g}'] = (f'e {e:+.3f}, ox {ox:+.3f}, oy {oy:+.3f}; A {amplitude:.3f}; phi {np.degrees(phi):.1f} deg; theta {np.degrees(theta):.1f} deg; '
                                f'max |difference| of (e, ox, oy) / A and the repo\'s unit vector {gap:.2g}')
        lim: float = VECTOR_LIM * amplitude                                            # the planes are drawn in the raw units, the circle of radius A is the reference
        ph: Axes = ax[b][1]
        dr: Axes = ax[b][2]
        style_axes(ph)
        style_axes(dr)
        ph.plot(amplitude * np.cos(unit[:100]), amplitude * np.sin(unit[:100]), color=REFERENCE, lw=1.0)
        ph.plot([e, e], [0.0, o], color=REFERENCE, ls=':', lw=1.0)
        ph.plot([0.0, e], [o, o], color=REFERENCE, ls=':', lw=1.0)
        ph.annotate('', xy=(e, o), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle='->', color=demo.C_TOP, lw=1.2, shrinkA=0.0, shrinkB=0.0))
        ph.plot(*arc(ARC_E * amplitude, 0.0, phi), color=demo.C_FOUND)
        ph.text(LABEL_E * amplitude * np.cos(phi / 2.0), LABEL_E * amplitude * np.sin(phi / 2.0), r'$\varphi$', color=demo.C_FOUND, ha='center', va='center')
        ph.text(0.6 * e - 0.14 * amplitude * np.sin(phi), 0.6 * o + 0.14 * amplitude * np.cos(phi), r'$A$', color=demo.C_TOP, ha='center', va='center')
        ph.set(xlim=(-lim, lim), ylim=(-0.05 * amplitude, lim), xlabel=r'$e$', ylabel=r'$|o|$', xticks=[-amplitude, 0.0, amplitude], yticks=[0.0, amplitude])
        ph.set_aspect('equal')
        ph.set_anchor('N')
        dr.plot(amplitude * np.cos(unit), amplitude * np.sin(unit), color=REFERENCE, lw=1.0)
        dr.plot([ox, ox], [0.0, oy], color=REFERENCE, ls=':', lw=1.0)
        dr.plot([0.0, ox], [oy, oy], color=REFERENCE, ls=':', lw=1.0)
        dr.annotate('', xy=(ox, oy), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle='->', color=demo.C_TOP, lw=1.2, shrinkA=0.0, shrinkB=0.0))
        dr.plot(*arc(ARC_E * amplitude, 0.0, theta), color=demo.C_FOUND)
        dr.text(LABEL_E * amplitude * np.cos(theta / 2.0), LABEL_E * amplitude * np.sin(theta / 2.0), r'$\theta$', color=demo.C_FOUND, ha='center', va='center')
        dr.set(xlim=(-lim, lim), ylim=(lim, -lim), xlabel=r'$o_x$', ylabel=r'$o_y$', xticks=[-amplitude, 0.0, amplitude], yticks=[-amplitude, 0.0, amplitude])
        dr.set_aspect('equal')
        dr.set_anchor('N')
    page.log_values(f'4_{p.role}_local_phase', values)
    path: Path = figure_check.save_checked(fig, out / f'4_{p.role}_local_phase')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    print(f'recipe localphase: freqs {CFG.freqs}, cell {CFG.cell}, query_tile {CFG.query_tile}, tile_stride {CFG.tile_stride}', flush=True)
    written: List[Path] = []
    p: Pick
    for p in demo.picks(demo.results_of(out)):
        img: np.ndarray = demo.turned(p.photo, p.rotation)
        tl: np.ndarray = demo.tile_origins(int(img.shape[0]), int(img.shape[1]))
        diff: float = check_against_repo(p, tl)
        print(f'check: {p.role}: {len(tl)} tiles, the grid and the maps are the repo\'s (max |difference| {diff:.2g} <= {CHECK_TOL:g})', flush=True)
        reader: SlideReader = demo.open_reader(p)
        written += [fig_tiles(out, p, img, tl), fig_signal(out, p, img, tl), fig_photo_vs_scan(out, p, img, tl, reader), fig_local_phase(out, p, img, tl)]
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
