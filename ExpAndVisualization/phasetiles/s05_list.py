"""phasetiles, step 5: from the windows' scores to the list (RetrieverPhaseTiles.py docstring, steps 5 and 6). Reads s03_crop's walk files.

    1_<role>_score_map     the window score at every cell of the crop (the photo's rotation), the true place and the list's windows of that rotation numbered;
                           a zoom round the true place; the best score of each rotation
    2_<role>_score_hist    the finite scores of each rotation, with the true window's score and the list's rank 1 score marked
    3_<role>_lattice       the lattice windows round the true place: each takes the best score within half a tile (colour) and the shift to it (arrow)
    4_<role>_list          the list's first windows on the crop and their scores by rank, then the photo, the rank 1 window's scan and the true window's scan

Every rank here is a rank in the crop's list, not in the whole slide's.

Usage (CPU; never the login node):  python -m ExpAndVisualization.phasetiles.s05_list <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from locascope.core.PlotStyle import INK, style_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
import matplotlib.pyplot as plt                                                     # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
from matplotlib.patches import Rectangle                                             # noqa: E402
from matplotlib.transforms import Bbox                                               # noqa: E402
import numpy as np                                                                   # noqa: E402
import pandas as pd                                                                  # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import ROTATIONS                 # noqa: E402
from locascope.core.tiles.PatchingLib import PatchGrid                               # noqa: E402

from ExpAndVisualization.core.figures import marker_style                              # noqa: E402
from ExpAndVisualization.core import figure_check, page                              # noqa: E402
from ExpAndVisualization.core.figure_check import in_view                            # noqa: E402
from ExpAndVisualization.core.picture_grid import LABEL_IN, TICK_IN, YAXIS_IN, PictureGrid, picture_grid   # noqa: E402
from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

TOP_SHOW: int = 20                               # the list's windows drawn
VIEW_CELLS: int = 128                            # the zoom's side, in cells
LEGEND_BAND_IN: float = 0.25                     # the band under a picture grid that holds the figure legend
LIST_GAP_IN: float = 0.6                         # figure 4: the room between its columns, for the score plot's y tick labels and label


def dense_of(w: Dict[str, Any], rot: int) -> np.ndarray:
    """The window score map of a rotation, -inf as nan (drawn as the background)."""
    d: np.ndarray = w['dense'][rot].float().numpy().copy()
    d[~np.isfinite(d)] = np.nan
    return d


def true_xy(w: Dict[str, Any], p: Pick) -> np.ndarray:
    """The confirmed place in crop level px (x, y)."""
    x0, y0, _, _ = w['crop_l0']
    return demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0]


def list_xy(w: Dict[str, Any], p: Pick, rows: pd.DataFrame) -> np.ndarray:
    """The listed windows' centres in crop level px [n, 2] (x, y)."""
    x0, y0, _, _ = w['crop_l0']
    return demo.crop_px(rows[['centre_x', 'centre_y']].to_numpy(), x0, y0, p.ds)


def read_window(p: Pick, reader: SlideReader, centre_l0: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """The scan of a window (the photo's turned size, centred on `centre_l0`) at the answer's level."""
    x: int = int(round(centre_l0[0] - hw[1] * p.ds / 2))
    y: int = int(round(centre_l0[1] - hw[0] * p.ds / 2))
    img: Optional[np.ndarray] = reader.read(x, y, ReadSpec(int(hw[1]), int(hw[0])), p.ds, level=p.level)
    if img is None:
        raise SystemExit(f'{p.role}: the window x {x}, y {y}, {hw[1]} x {hw[0]} level-{p.level} px runs off the slide')
    return img


def fig_score_map(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame) -> Path:
    """1: the window score map of the photo's rotation, its zoom, and the best of every rotation. How to read it: (a) the window score at each window centre, at the photo's
    rotation (blank: the window does not fit), the confirmed place (star) and the list's first TOP_SHOW windows of that rotation (circles, numbered by rank in the crop); (b)
    a zoom of VIEW_CELLS cells round the confirmed place, on the same colour scale; (c) the best window score of each rotation."""
    cell: int = CFG.cell
    d: np.ndarray = dense_of(w, p.rotation)
    ext: List[float] = [0, d.shape[1] * cell, d.shape[0] * cell, 0]
    t: np.ndarray = true_xy(w, p)
    shown: pd.DataFrame = rows.head(TOP_SHOW)
    shown = shown[shown['rotation'] == p.rotation]
    xy: np.ndarray = list_xy(w, p, shown)
    half: float = VIEW_CELLS * cell / 2.0
    g: PictureGrid = picture_grid('full', [[1, 1, 1]], [['(a) score map', '(b) zoom', '(c) by rotation']], [TICK_IN + LABEL_IN], cbar_cells=[(0, 1)],
                                  aspects=[[float(d.shape[0]) / float(d.shape[1]), 1.0, None]], legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    box: Bbox = ax[2].get_position()
    room: float = YAXIS_IN / float(fig.get_size_inches()[0])                      # (c) has its own y axis: room for it right of (b)'s colourbar
    ax[2].set_position((box.x0 + room, box.y0, box.width - room, box.height))
    j: int
    for j in range(2):
        im = ax[j].imshow(d, cmap='viridis', extent=ext)
        ax[j].plot(t[0], t[1], '*', ms=9, label='confirmed place', **marker_style(demo.C_TRUE, True))
        ax[j].plot(xy[:, 0], xy[:, 1], 'o', ms=4, label=f'first {TOP_SHOW}', **marker_style(INK, False))
    ax[1].set(xlim=(t[0] - half, t[0] + half), ylim=(t[1] + half, t[1] - half))
    for j in range(2):
        k: int
        for k in range(len(shown)):
            if in_view(ax[j], float(xy[k, 0]), float(xy[k, 1])):                  # a number only where its window is on the panel
                ax[j].text(xy[k, 0] + 6, xy[k, 1] - 6, str(int(shown['rank'].iloc[k])), color=INK, fontsize=page.SMALL_PT,
                           bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
        page.picture(ax[j])
        page.scale_bar(ax[j], 1.0, 'level px')
    page.colourbar(fig, im, g.cbars[(0, 1)], 'window score')
    handles: List[Line2D] = ax[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    best: List[float] = [float(np.nanmax(dense_of(w, r))) if np.isfinite(dense_of(w, r)).any() else float('nan') for r in ROTATIONS]
    style_axes(ax[2])
    ax[2].bar([str(r) for r in ROTATIONS], best, color=[demo.ROT_COLOURS[r] for r in ROTATIONS])
    ax[2].set(xlabel='rotation (deg)', ylabel='window score')
    page.log_values(f'1_{p.role}_score_map', {'rotation': p.rotation, 'view_cells': VIEW_CELLS, 'shown_in_rotation': len(shown),
                                              'best_by_rotation': ', '.join(f'{r}: {b:.4f}' for r, b in zip(ROTATIONS, best))})
    path: Path = figure_check.save_checked(fig, out / f'1_{p.role}_score_map')
    plt.close(fig)
    return path


def fig_score_hist(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame) -> Path:
    """2: the distribution of the window scores of every rotation, the true window's score and the rank 1 score. How to read it: one outline a rotation (log counts of the
    cells' window scores), the red line the true window's score, the dashed line the list's rank 1 score."""
    vals: Dict[int, np.ndarray] = {r: dense_of(w, r)[np.isfinite(dense_of(w, r))] for r in ROTATIONS}
    lo: float = min(float(v.min()) for v in vals.values() if len(v))
    hi: float = max(float(v.max()) for v in vals.values() if len(v))
    bins: np.ndarray = np.linspace(lo, hi, 101)
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, 1))
    ax: Axes = grid[0][0]
    r: int
    for r in ROTATIONS:
        ax.hist(vals[r], bins=bins, histtype='step', color=demo.ROT_COLOURS[r], label=f'rotation {r}')
    cy, cx = w['true_cell']
    true_score: float = float(dense_of(w, p.rotation)[cy, cx])
    ax.axvline(true_score, color=demo.C_TRUE, label='true window')
    ax.axvline(float(rows['score'].iloc[0]), color=demo.C_RIGID, ls='--', label='rank 1')
    ax.set(yscale='log', xlabel='window score', ylabel='windows')
    handles: List[Line2D] = ax.get_legend_handles_labels()[0]
    page.legend_below(fig, handles, ncol=len(handles))
    values: Dict[str, object] = {f'windows_rotation_{rot}': len(vals[rot]) for rot in ROTATIONS}
    values['true_window_score'] = f'{true_score:.4f}'
    values['rank_1_score'] = f'{float(rows["score"].iloc[0]):.4f}'
    page.log_values(f'2_{p.role}_score_hist', values)
    path: Path = figure_check.save_checked(fig, out / f'2_{p.role}_score_hist')
    plt.close(fig)
    return path


def fig_lattice(out: Path, p: Pick, w: Dict[str, Any]) -> Path:
    """3: the lattice windows round the true place: their read score (colour) and shift (arrow), on the score map. How to read it: each marker is a lattice window's centre
    (circle: the main lattice, square: the offset lattice), coloured by the best score within half a tile; the arrow is the shift (dx, dy) to that best place, in level px; the
    star is the confirmed place and the red ring the lattice window nearest it."""
    cell: int = CFG.cell
    d: np.ndarray = dense_of(w, p.rotation)
    ext: List[float] = [0, d.shape[1] * cell, d.shape[0] * cell, 0]
    t: np.ndarray = true_xy(w, p)
    half: float = VIEW_CELLS * cell / 2.0
    ht, wt = w['photo_hw'][p.rotation]
    grid: PatchGrid = demo.crop_grid(p.level, p.ds, w['crop_l0'])
    x0, y0, _, _ = w['crop_l0']
    g: PictureGrid = picture_grid('full', [[1]], [['']], [0.0], cbar=True, aspects=[[1.0]], legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    ax: Axes = g.axes[0][0]
    ax.imshow(d, cmap='Greys', extent=ext, alpha=0.5)
    centres: List[np.ndarray] = []
    pts: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lattice: str
    for lattice, marker in (('main', 'o'), ('offset', 's')):
        s_map, shift = w['lattice'][(p.rotation, lattice)]
        xs, ys = grid.lattice_origins_l0(lattice)
        n_r, n_c = (int(v) for v in s_map.shape)
        gx, gy = np.meshgrid(xs[:n_c], ys[:n_r])
        c: np.ndarray = demo.crop_px(np.stack([gx.ravel() + wt * p.ds / 2.0, gy.ravel() + ht * p.ds / 2.0], axis=1), x0, y0, p.ds)
        sc: np.ndarray = s_map.numpy().ravel()
        sh: np.ndarray = np.asarray(shift, np.float64).reshape(-1, 2)
        keep: np.ndarray = np.isfinite(sc) & (np.abs(c[:, 0] - t[0]) <= half) & (np.abs(c[:, 1] - t[1]) <= half)
        pts[lattice] = (c[keep], sc[keep], sh[keep])
        centres.append(c[keep])
    allsc: np.ndarray = np.concatenate([v[1] for v in pts.values()])
    sc_im = None
    handles: List[Line2D] = []
    for lattice, marker in (('main', 'o'), ('offset', 's')):
        c, sc, sh = pts[lattice]
        sc_im = ax.scatter(c[:, 0], c[:, 1], c=sc, cmap='viridis', vmin=float(allsc.min()), vmax=float(allsc.max()), marker=marker, s=30, edgecolors=INK)
        ax.quiver(c[:, 0], c[:, 1], sh[:, 0], sh[:, 1], angles='xy', scale_units='xy', scale=1, color=INK, width=0.003)
        handles.append(Line2D([], [], marker=marker, ls='', label=lattice, **marker_style(INK, False)))
    allc: np.ndarray = np.concatenate(centres)
    near: np.ndarray = allc[int(np.argmin(np.hypot(allc[:, 0] - t[0], allc[:, 1] - t[1])))]
    ax.plot(t[0], t[1], '*', ms=10, **marker_style(demo.C_TRUE, True))
    ax.plot(near[0], near[1], 'o', ms=12, **marker_style(demo.C_TRUE, False))
    ax.set(xlim=(t[0] - half, t[0] + half), ylim=(t[1] + half, t[1] - half))
    page.picture(ax)
    page.scale_bar(ax, 1.0, 'level px')
    assert g.cbar is not None
    page.colourbar(fig, sc_im, g.cbar, 'read score')
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    page.log_values(f'3_{p.role}_lattice', {'rotation': p.rotation, 'view_cells': VIEW_CELLS, 'windows_shown': int(allc.shape[0])})
    path: Path = figure_check.save_checked(fig, out / f'3_{p.role}_lattice')
    plt.close(fig)
    return path


def fig_list(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame, reader: SlideReader) -> Path:
    """4: the list on the crop and by rank, then the photo beside the rank 1 window's scan and the true window's. How to read it: (a) the crop with the list's first TOP_SHOW
    windows boxed (one colour a rotation) and numbered by rank in the crop, the true window dashed red; (b) the window score by rank (log x), the red line the rank of the true
    place in the crop's list, the dashed red line the true window's score on the crop; (c) the photo turned by its own rotation, (d) the scan of the rank 1 window, (e) the scan
    of the true window (the photo's size, unscaled). Every rank is a rank in the crop's list."""
    thumb: np.ndarray = w['thumb']
    sf: float = thumb.shape[1] / float(w['crop_hw'][1])
    top: pd.DataFrame = rows.head(TOP_SHOW)
    xy: np.ndarray = list_xy(w, p, top) * sf
    t: np.ndarray = true_xy(w, p) * sf
    ht, wt = w['photo_hw'][p.rotation]
    r1: pd.Series = rows.iloc[0]
    rank1_hw: Tuple[int, int] = w['photo_hw'][int(r1['rotation'])]
    ta: float = float(thumb.shape[0]) / float(thumb.shape[1])                      # the thumbnail's height over its width
    g: PictureGrid = picture_grid(
        'full', [[2, 1], [1, 1, 1]],
        [[f'(a) first {TOP_SHOW} windows', '(b) score by rank'], ['(c) photo', '(d) rank 1 window', '(e) true window']],
        [TICK_IN + LABEL_IN, 0.0], gap_in=LIST_GAP_IN, aspects=[[ta, None], [float(ht) / float(wt), float(rank1_hw[0]) / float(rank1_hw[1]), float(ht) / float(wt)]],
        legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    a0: Axes = g.axes[0][0]
    a0.imshow(thumb)
    page.picture(a0)
    page.scale_bar(a0, 1.0 / sf, 'level px')
    k: int
    for k in range(len(top)):
        rot: int = int(top['rotation'].iloc[k])
        hh, ww = w['photo_hw'][rot]
        a0.add_patch(Rectangle((xy[k, 0] - ww * sf / 2, xy[k, 1] - hh * sf / 2), ww * sf, hh * sf, fill=False, ec=demo.ROT_COLOURS[rot], lw=1.2))
        a0.text(xy[k, 0], xy[k, 1], str(int(top['rank'].iloc[k])), color=demo.ROT_COLOURS[rot], fontsize=page.SMALL_PT, ha='center', va='center',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
    a0.add_patch(Rectangle((t[0] - wt * sf / 2, t[1] - ht * sf / 2), wt * sf, ht * sf, fill=False, ec=demo.C_TRUE, lw=1.5, ls='--'))
    handles: List[Line2D] = [Line2D([], [], color=demo.ROT_COLOURS[r], label=f'rotation {r}') for r in ROTATIONS]
    handles.append(Line2D([], [], color=demo.C_TRUE, ls='--', label='true window'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    a1: Axes = g.axes[0][1]
    style_axes(a1)
    a1.plot(np.arange(1, len(rows) + 1), rows['score'].to_numpy(), color=demo.C_TOP)
    crop_rank: Optional[int] = w['crop_rank']
    if crop_rank is not None:
        a1.axvline(crop_rank, color=demo.C_TRUE)
    true_score: float = float(dense_of(w, p.rotation)[w['true_cell']])
    a1.axhline(true_score, color=demo.C_TRUE, ls='--', lw=1.0)
    a1.set(xlabel='rank', ylabel='window score', xscale='log')
    a2: Axes = g.axes[1][0]
    a2.imshow(demo.turned(p.photo, p.rotation))
    page.picture(a2)
    page.scale_bar(a2, 1.0, 'px')
    a3: Axes = g.axes[1][1]
    a3.imshow(read_window(p, reader, np.array([r1['centre_x'], r1['centre_y']]), rank1_hw))
    page.picture(a3)
    page.scale_bar(a3, 1.0, 'level px')
    a4: Axes = g.axes[1][2]
    a4.imshow(read_window(p, reader, np.array(p.centre_l0), (ht, wt)))
    page.picture(a4)
    values: Dict[str, object] = {'photo_px': f'{wt} x {ht} (turned {p.rotation} deg)', 'true_place_crop_rank': crop_rank, 'true_window_score': f'{true_score:.4f}',
                                 'rank_1': f'rotation {int(r1["rotation"])}, score {float(r1["score"]):.4f}, {float(r1["d"]):.0f} level-0 px from the confirmed place'}
    for k in range(len(top)):
        values[f'rank_{int(top["rank"].iloc[k])}'] = (f'score {float(top["score"].iloc[k]):.4f}, rotation {int(top["rotation"].iloc[k])}, '
                                                       f'{float(top["d"].iloc[k]):.0f} level-0 px from the confirmed place')
    page.log_values(f'4_{p.role}_list', values)
    path: Path = figure_check.save_checked(fig, out / f'4_{p.role}_list')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    results: Path = demo.results_of(out)
    written: List[Path] = []
    p: Pick
    for p in demo.picks(results):
        w: Dict[str, Any] = demo.load_walk(results, p.role)
        rows: pd.DataFrame = demo.walk_list(w)
        r1: pd.Series = rows.iloc[0]
        crop_rank: Optional[int] = w['crop_rank']
        cr_score: str = 'none' if crop_rank is None else f'{float(rows["score"].iloc[crop_rank - 1]):.4f}'
        print(f'{p.role}: list {len(rows)} windows (ranks in the crop); the true place at crop rank {crop_rank}, score {cr_score}; rank 1: score '
              f'{float(r1["score"]):.4f}, rotation {int(r1["rotation"])}, {float(r1["d"]):.0f} level-0 px from the confirmed place; the photo\'s rank in the '
              f'whole slide\'s list (cache): {"not listed" if p.slide_rank is None else p.slide_rank}', flush=True)
        reader: SlideReader = demo.open_reader(p)
        written += [fig_score_map(out, p, w, rows), fig_score_hist(out, p, w, rows), fig_lattice(out, p, w), fig_list(out, p, w, rows, reader)]
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
