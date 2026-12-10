"""phasetiles, step 2: a photo cut into tiles, and a tile made a local phase map (RetrieverPhaseTiles.py docstring, steps 2 and 3).

For each of the two photos (demo.SELECTED) three figures:
    1_<role>_tiles            the photo turned by the rotation stage 3 answered with, every 256 px tile boxed and numbered (row-major, the repo's order)
    2_<role>_signal           the tile nearest the photo's centre, one row a step: RGB, grey, mean off x taper (drawn only); the unit vector of
                              every band (`monogenic_signals`); the same averaged on cells (`phase_map`: what is matched)
    3_<role>_photo_vs_scan    that tile beside the scan where stage 3 put it (the tile's four corners by stage 3's homography, a margin round
                              their box, read at the answer's level), and the maps of both. The scan is not aligned or scaled.

It checks the tile grid drawn here against the repo's (`BlockMapCells.query`) and the maps made here against its tile kernels (max |difference|
below CHECK_TOL), else it stops. The tile top-lefts are the one piece written again (demo.tile_origins): the repo cuts them inside `query`.

Usage (a compute node; never the login node):  python -m ExpAndVisualization.phasetiles.s02_maps <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List

from locascope.core.PlotStyle import picture_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
from locascope.core.FigureFile import save_figure  # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
from matplotlib.patches import Polygon, Rectangle                                    # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.RetrieverPhaseTiles import _grey, _taper, monogenic_signals, phase_map   # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import BlockMapProvider, QueryCells, tile_grid  # noqa: E402

from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, DEVICE, Pick                    # noqa: E402

CHECK_TOL: float = 1e-5                          # the largest |difference| allowed between this step's tile maps and the repo's
MARGIN_PX: int = 128                             # level px read round the box of a tile's corners
TILE_COLOURS: List[str] = ['#1f4e9c', '#c0392b', '#2e8b57', '#8e44ad', '#b9770e', '#117a8b', '#7b241c', '#4a235a']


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
    """1: the turned photo with its tiles."""
    qt: int = CFG.query_tile
    h: int = int(img.shape[0])
    w: int = int(img.shape[1])
    rows: int = len(np.unique(tl[:, 0]))
    cols: int = len(np.unique(tl[:, 1]))
    fig, ax = plt.subplots(figsize=(10.0 + 0.5, 10.0 * h / w + 1.2), layout='constrained')
    ax.imshow(img)
    picture_axes(ax)
    handles: List[Line2D] = []
    i: int
    for i in range(len(tl)):
        colour: str = TILE_COLOURS[i % len(TILE_COLOURS)]
        y: int = int(tl[i, 0])
        x: int = int(tl[i, 1])
        ax.add_patch(Rectangle((x, y), qt, qt, fill=False, ec=colour, lw=2))
        ax.text(x + 8, y + 8, str(i), color=colour, fontsize=11, va='top', fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
        handles.append(Line2D([], [], color=colour, lw=2, label=f'tile {i}: y {y}, x {x}'))
    fig.legend(handles=handles, fontsize=7, ncol=1 if len(tl) <= 16 else 2, loc='outside right upper')
    ax.set(xlabel='x (px)', ylabel='y (px)')
    demo.suptitle(fig, f'{p.role}: {p.slide} index {p.index}, turned by {p.rotation} deg: {w} x {h} px, {rows} x {cols} tiles of {qt} px '
                       f'every {CFG.tile_stride} px (query_tile / tile_stride), centred')
    path: Path = demo.save_checked(fig, out / f'1_{p.role}_tiles')
    plt.close(fig)
    return path


def fig_signal(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray) -> Path:
    """2: the tile nearest the photo's centre, step by step into its map."""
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
    names: List[str] = [f'f0={f0:g} {k}' for f0 in CFG.freqs for k in ('even', 'odd x', 'odd y')]
    panel_in: float = 2.2                                                          # one panel's side, inches
    lead: int = (2 * n - 6) // 2                                                   # row 1 has 3 panels of the 2 n columns: centred, none left blank
    fig = plt.figure(figsize=(panel_in * n + 1.4, 3 * (panel_in + 0.5) + 0.9), layout='constrained')
    gs = fig.add_gridspec(3, 2 * n)
    first = [fig.add_subplot(gs[0, lead + 2 * k:lead + 2 * k + 2]) for k in range(3)]
    first[0].imshow(tile)
    first[0].set_title('RGB', fontsize=10)
    first[1].imshow(g.numpy(), cmap='gray', vmin=0, vmax=255)
    first[1].set_title('grey', fontsize=10)
    m: float = float(tapered.abs().max())
    first[2].imshow(tapered.numpy(), cmap='RdBu', vmin=-m, vmax=m)
    first[2].set_title('mean off x taper', fontsize=10)
    first[0].set_ylabel(demo.wrap(f'tile {i} (y {y}, x {x}), {qt} px', panel_in, 9.0), fontsize=9)
    for a in first:
        picture_axes(a)
        demo.bare(a)
    rows12: List[Any] = []
    c: int
    for c in range(n):
        a1 = fig.add_subplot(gs[1, 2 * c:2 * c + 2])
        a1.imshow(units[c].numpy(), cmap='RdBu', vmin=-1, vmax=1)
        picture_axes(a1)
        demo.bare(a1)
        a1.set_title(names[c], fontsize=10)
        a2 = fig.add_subplot(gs[2, 2 * c:2 * c + 2])
        im = a2.imshow(pooled[c].numpy(), cmap='RdBu', vmin=-1, vmax=1)
        picture_axes(a2)
        demo.bare(a2)
        a2.set_title(names[c], fontsize=10)
        rows12 += [a1, a2]
        if c == 0:
            a1.set_ylabel(demo.wrap('unit vector, every pixel', panel_in, 9.0), fontsize=9)
            a2.set_ylabel(demo.wrap(f'map: {pooled.shape[1]} x {pooled.shape[2]} cells of {CFG.cell} px', panel_in, 9.0), fontsize=9)
    fig.colorbar(im, ax=rows12, location='right', shrink=0.8)
    demo.suptitle(fig, f'{p.role}: tile {i} to its map. Row 1: the tile, grey (0.299 R + 0.587 G + 0.114 B), grey with the mean off times the Tukey taper '
                       f'({CFG.taper_px} px ramps). Row 2: the unit monogenic vector of each band, every pixel. Row 3: the same averaged on {CFG.cell} x {CFG.cell} px '
                       f'cells (what a tile is matched by)')
    path: Path = demo.save_checked(fig, out / f'2_{p.role}_signal')
    plt.close(fig)
    return path


def fig_photo_vs_scan(out: Path, p: Pick, img: np.ndarray, tl: np.ndarray, reader: SlideReader) -> Path:
    """3: the centre tile beside the scan where stage 3 put it, and both maps."""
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
    panel_in: float = 4.2                                                          # a panel's width, inches; the scan row is as tall as the scan's aspect
    scan_h: float = panel_in * h_px / w_px
    fig, ax = plt.subplots(2, 3, figsize=(3 * panel_in + 0.8, panel_in + scan_h + 1.9), layout='constrained', gridspec_kw={'height_ratios': [panel_in, scan_h]})
    ax[0, 0].imshow(tile)
    ax[0, 0].set_title('photo tile')
    ax[1, 0].imshow(scan)
    ax[1, 0].add_patch(Polygon(quad, closed=True, fill=False, ec=demo.C_TRUE, lw=2))
    ax[1, 0].set_title('scan')
    b: int
    f0: float
    for b, f0 in enumerate(CFG.freqs):
        ax[0, 1 + b].imshow(demo.phase_rgb(tile_map, b), extent=[0, qt, qt, 0])
        ax[0, 1 + b].set_title(f'photo tile map, f0={f0:g}')
        ax[1, 1 + b].imshow(demo.phase_rgb(scan_map, b), extent=[0, scan_map.shape[2] * cell, scan_map.shape[1] * cell, 0])
        ax[1, 1 + b].add_patch(Polygon(quad, closed=True, fill=False, ec=demo.C_TRUE, lw=2))
        ax[1, 1 + b].set_title(f'scan map, f0={f0:g}')
    for a in ax.ravel():
        picture_axes(a)
    for a in ax[0, :]:
        a.set_xticks([])
    for a in ax[:, 1:].ravel():
        a.set_yticks([])
    ax[0, 0].set_ylabel('y (px)')
    ax[1, 0].set_ylabel('y (px)')
    for a in ax[1, :]:
        a.set_xlabel('x (px)')
    fig.legend(handles=[Line2D([], [], color=demo.C_TRUE, lw=2, label='the tile\'s four corners by stage 3\'s homography')], fontsize=8, loc='outside lower center')
    demo.suptitle(fig, f'{p.role}: photo tile {i} (turned {p.rotation} deg, {qt} x {qt} px) beside the scan, level {p.level}, {w_px} x {h_px} px, as read '
                       f'(not aligned, not scaled); maps: 3 channels as RGB')
    path: Path = demo.save_checked(fig, out / f'3_{p.role}_photo_vs_scan')
    plt.close(fig)
    sides: List[float] = [float(np.linalg.norm(quad[(k + 1) % 4] - quad[k])) / qt for k in range(4)]
    c_tile: np.ndarray = np.array([[x + qt / 2.0, y + qt / 2.0], [img.shape[1] / 2.0, img.shape[0] / 2.0]])
    mapped: np.ndarray = demo.turned_to_l0(p, c_tile) / p.ds
    shift: np.ndarray = (mapped[0] - mapped[1]) - (c_tile[0] - c_tile[1])
    print(f'{p.role} tile {i}: quad sides / {qt} (level px): {[round(s, 3) for s in sides]}; tile centre relative to the photo centre, '
          f'by the homography minus as drawn: ({shift[0]:+.1f}, {shift[1]:+.1f}) level px, |{float(np.hypot(*shift)):.1f}|', flush=True)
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
        written += [fig_tiles(out, p, img, tl), fig_signal(out, p, img, tl), fig_photo_vs_scan(out, p, img, tl, reader)]
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
