"""phasetiles, step 4: each tile against the crop's map, and how far it moves (RetrieverPhaseTiles.py docstring, step 4). Reads s03_crop's walk files.

For the true window (the photo's size, unscaled, centred on the confirmed place):
    1_<role>_tile_zncc    every tile's ZNCC map round its rigid position (where the tile is if the window is not scaled), one panel a tile in the photo's
                          layout: the rigid position, the +-pool_px box it may move in, the best place in the box, and where stage 3's homography puts the tile
    2_<role>_tile_moves   on the turned photo, two arrows a tile (found move, homography's move); and move against distance from the photo's centre
    3_<role>_tile_best    each tile's ZNCC at the rigid position, its best within +-pool_px (the number the window score averages), and the same tile in the
                          list's rank 1 window (when it is another window); the means as lines
The best place is found here on the saved patches only to draw it; it must give the saved best value (CHECK_TOL), else it stops.

Usage (CPU; never the login node):  python -m ExpAndVisualization.phasetiles.s04_tiles <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from locascope.core.PlotStyle import style_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.axes import Axes                                                     # noqa: E402
from matplotlib.figure import Figure                                                 # noqa: E402
from matplotlib.lines import Line2D                                                 # noqa: E402
from matplotlib.patches import Rectangle                                             # noqa: E402
import numpy as np                                                                   # noqa: E402

from ExpAndVisualization.core.figures import marker_style                              # noqa: E402
from ExpAndVisualization.core import figure_check, page                              # noqa: E402
from ExpAndVisualization.core.picture_grid import LABEL_IN, TICK_IN, PictureGrid, picture_grid   # noqa: E402
from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

CHECK_TOL: float = 1e-6                          # the largest gap allowed between the best found here and the saved best
LEGEND_BAND_IN: float = 0.25                     # the band under a picture grid that holds the figure legend
MOVE_GAP_IN: float = 0.6                         # figure 2: the room between its two panels, for the plot's y tick labels and label


class TileMoves:
    """What the true window's tiles did: for each tile its ZNCC patch, rigid and best values, the found move and the homography's move (level px, x and y)."""

    def __init__(self, p: Pick, w: Dict[str, Any]) -> None:
        cell: int = CFG.cell
        self.pr: int = CFG.pool_px // cell
        self.r: int = (int(w['tile_zncc']['true'].shape[1]) - 1) // 2                               # the patch's centre index: pool + padding
        r: int = self.r
        self.zncc: np.ndarray = w['tile_zncc']['true'].numpy()
        moved: np.ndarray = w['tile_moved']['true'].numpy()
        self.n: int = int(self.zncc.shape[0])
        img: np.ndarray = demo.turned(p.photo, p.rotation)
        self.centre: np.ndarray = (demo.tile_origins(int(img.shape[0]), int(img.shape[1]))[:, ::-1] + CFG.query_tile / 2.0).astype(np.float64)   # (x, y)
        offs: np.ndarray = w['offsets'][p.rotation].reshape(-1, 2)                                        # (y, x) cells
        _, wy, wx = w['tile_window']['true']
        x0, y0, _, _ = w['crop_l0']
        rigid_px: np.ndarray = np.stack([(wx + offs[:, 1]) * cell + CFG.query_tile / 2.0, (wy + offs[:, 0]) * cell + CFG.query_tile / 2.0], axis=1)
        true_px: np.ndarray = demo.crop_px(demo.turned_to_l0(p, self.centre), x0, y0, p.ds)
        self.true_move: np.ndarray = true_px - rigid_px                                                   # level px (x, y)
        self.found_move: np.ndarray = np.zeros((self.n, 2))
        self.rigid_v: np.ndarray = self.zncc[:, r, r]
        self.best_v: np.ndarray = np.zeros(self.n)
        i: int
        for i in range(self.n):
            box: np.ndarray = self.zncc[i, r - self.pr:r + self.pr + 1, r - self.pr:r + self.pr + 1]
            dy, dx = np.unravel_index(int(np.nanargmax(box)), box.shape)
            self.best_v[i] = float(np.nanmax(box))
            self.found_move[i] = ((int(dx) - self.pr) * cell, (int(dy) - self.pr) * cell)
            if abs(self.best_v[i] - float(moved[i, r, r])) > CHECK_TOL:
                raise SystemExit(f'{p.role} tile {i}: the best found here {self.best_v[i]:.7f} is not the saved {float(moved[i, r, r]):.7f}')
        self.distance: np.ndarray = np.hypot(*(self.centre - np.array([img.shape[1] / 2.0, img.shape[0] / 2.0])).T)


def fig_tile_zncc(out: Path, p: Pick, t: TileMoves, rows: int, cols: int) -> Path:
    """1: the tiles' ZNCC maps, one colour scale. How to read it: one panel a tile, in the photo's layout: the tile's ZNCC with the crop's map in the true window, +-`t.r` cells
    (`cell` px each) round the tile's rigid position (the tile where it is if the window is not scaled). Black plus = the rigid position, blue box = the +-pool_px box the tile may
    move in, green dot = the best place in the box, red triangle = where stage 3's homography puts the tile. Each tile's ZNCC at the rigid position and at the best place is in the log."""
    cell: int = CFG.cell
    lo: float = float(np.nanmin(t.zncc))
    hi: float = float(np.nanmax(t.zncc))
    g: PictureGrid = picture_grid('full', [[1] * min(cols, t.n - r * cols) for r in range(rows)],
                                  [[f'tile {i}' for i in range(r * cols, min((r + 1) * cols, t.n))] for r in range(rows)], [0.0] * rows, cbar=True, legend_in=LEGEND_BAND_IN, title_loc='center')
    fig: Figure = g.fig
    ax: List[List[Axes]] = g.axes
    im = None
    values: Dict[str, object] = {}
    i: int
    for i in range(t.n):
        a: Axes = ax[i // cols][i % cols]
        im = a.imshow(t.zncc[i], cmap='viridis', vmin=lo, vmax=hi)
        page.picture(a)
        a.plot(t.r, t.r, '+', ms=8, **marker_style(demo.C_RIGID, True))
        a.add_patch(Rectangle((t.r - t.pr - 0.5, t.r - t.pr - 0.5), 2 * t.pr + 1, 2 * t.pr + 1, fill=False, ec=demo.C_TOP, lw=1.2))
        a.plot(t.r + t.found_move[i, 0] / cell, t.r + t.found_move[i, 1] / cell, 'o', ms=4, **marker_style(demo.C_FOUND, True))
        a.plot(t.r + t.true_move[i, 0] / cell, t.r + t.true_move[i, 1] / cell, '^', ms=4, **marker_style(demo.C_TRUE, True))
        values[f'tile_{i}'] = f'rigid {t.rigid_v[i]:.2f}, best in the box {t.best_v[i]:.2f}'
    handles: List[Line2D] = [Line2D([], [], marker='+', ls='', label='rigid', **marker_style(demo.C_RIGID, True)),
                             Line2D([], [], color=demo.C_TOP, label='search box'),
                             Line2D([], [], marker='o', ls='', label='box maximum', **marker_style(demo.C_FOUND, True)),
                             Line2D([], [], marker='^', ls='', label='homography', **marker_style(demo.C_TRUE, True))]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    assert g.cbar is not None
    page.colourbar(fig, im, g.cbar, 'ZNCC')
    values['pool_px'] = CFG.pool_px
    page.log_values(f'1_{p.role}_tile_zncc', values)
    path: Path = figure_check.save_checked(fig, out / f'1_{p.role}_tile_zncc')
    plt.close(fig)
    return path


def fig_tile_moves(out: Path, p: Pick, t: TileMoves) -> Path:
    """2: the moves on the photo, and against the distance from its centre. How to read it: (a) the turned photo, every tile's move from its rigid place drawn at its own length
    (green arrow = the best place in the box, red arrow = the move by stage 3's homography, level px, black dot = the tile centre); (b) the length of each move against the distance
    of the tile's centre from the photo's centre, the dashed line the radius of the box a tile may move in (`pool_px`)."""
    img: np.ndarray = demo.turned(p.photo, p.rotation)
    aspect: float = float(img.shape[0]) / float(img.shape[1])                      # the photo panel's height over its width
    g: PictureGrid = picture_grid('full', [[1, 1]], [['(a) tile moves', '(b) move by distance']], [TICK_IN + LABEL_IN], gap_in=MOVE_GAP_IN, aspects=[[aspect, None]],
                                  legend_in=LEGEND_BAND_IN)
    fig: Figure = g.fig
    ax: List[Axes] = g.axes[0]
    ax[0].imshow(img)
    page.picture(ax[0])
    page.scale_bar(ax[0], 1.0, 'px')
    ax[0].quiver(t.centre[:, 0], t.centre[:, 1], t.found_move[:, 0], t.found_move[:, 1], angles='xy', scale_units='xy', scale=1, color=demo.C_FOUND, width=0.004)
    ax[0].quiver(t.centre[:, 0], t.centre[:, 1], t.true_move[:, 0], t.true_move[:, 1], angles='xy', scale_units='xy', scale=1, color=demo.C_TRUE, width=0.004)
    ax[0].plot(t.centre[:, 0], t.centre[:, 1], '.', ms=4, **marker_style(demo.C_RIGID, True))
    style_axes(ax[1])
    ax[1].plot(t.distance, np.hypot(*t.found_move.T), 'o', ms=4, **marker_style(demo.C_FOUND, True))
    ax[1].plot(t.distance, np.hypot(*t.true_move.T), '^', ms=4, **marker_style(demo.C_TRUE, True))
    ax[1].axhline(CFG.pool_px, color=demo.C_TOP, ls='--')
    ax[1].set(xlabel='distance from centre (px)', ylabel='move (px)')
    fig.legend(handles=[Line2D([], [], color=demo.C_FOUND, marker='o', ms=4, label='found', **marker_style(demo.C_FOUND, True)),
                        Line2D([], [], color=demo.C_TRUE, marker='^', ms=4, label='homography', **marker_style(demo.C_TRUE, True)),
                        Line2D([], [], marker='.', ls='', label='tile centre', **marker_style(demo.C_RIGID, True)),
                        Line2D([], [], color=demo.C_TOP, ls='--', label='pool radius')], loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), frameon=False)
    page.log_values(f'2_{p.role}_tile_moves', {'pool_px': CFG.pool_px, 'tiles': t.n})
    path: Path = figure_check.save_checked(fig, out / f'2_{p.role}_tile_moves')
    plt.close(fig)
    return path


def fig_tile_best(out: Path, p: Pick, t: TileMoves, w: Dict[str, Any]) -> Path:
    """3: each tile's rigid value, best value, and the same tile in the list's rank 1 window. How to read it: one group of bars a tile (row-major): the ZNCC at the rigid
    position, the best within +-pool_px in the true window (the number the window score averages) and, when the list's rank 1 is another window, the same tile's best in it;
    the dashed lines are the bars' means (their values are in the log)."""
    x: np.ndarray = np.arange(t.n)
    fig: Figure
    grid: List[List[Axes]]
    fig, grid = page.new_figure('full', page.plot_height(1, 1))
    ax: Axes = grid[0][0]
    bars: List[Tuple[str, np.ndarray, str]] = [('rigid', t.rigid_v, demo.C_RIGID), ('true window', t.best_v, demo.C_FOUND)]
    if tuple(w['tile_window']['top']) != tuple(w['tile_window']['true']):
        bars.append(('rank 1 window', w['tile_moved']['top'].numpy()[:, t.r, t.r], demo.C_TOP))
    width: float = 0.8 / len(bars)
    values: Dict[str, object] = {}
    k: int
    label: str
    v: np.ndarray
    colour: str
    for k, (label, v, colour) in enumerate(bars):
        ax.bar(x + (k - (len(bars) - 1) / 2) * width, v, width, color=colour, label=label)
        ax.axhline(float(np.nanmean(v)), color=colour, ls='--', lw=1.0)
        values[f'mean_{label}'] = f'{float(np.nanmean(v)):.3f}'
    if len(bars) > 2:
        values['rank_1_window_rotation'] = w['tile_window']['top'][0]
    ax.set(xticks=x, xlabel='tile', ylabel='ZNCC')
    ax.tick_params(axis='x', labelsize=page.SMALL_PT)
    page.legend_below(fig, ax.get_legend_handles_labels()[0], ncol=len(bars))
    page.log_values(f'3_{p.role}_tile_best', values)
    path: Path = figure_check.save_checked(fig, out / f'3_{p.role}_tile_best')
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
        t: TileMoves = TileMoves(p, w)
        rows, cols = (int(v) for v in w['offsets'][p.rotation].shape[:2])
        diff: np.ndarray = np.hypot(*(t.found_move - t.true_move).T)
        i: int
        for i in range(t.n):
            print(f'{p.role} tile {i}: found move ({t.found_move[i, 0]:+.0f}, {t.found_move[i, 1]:+.0f}), homography move ({t.true_move[i, 0]:+.1f}, '
                  f'{t.true_move[i, 1]:+.1f}), distance {diff[i]:.1f} level px; rigid {t.rigid_v[i]:.3f}, best {t.best_v[i]:.3f}', flush=True)
        top_scores: Tuple[float, float] = (float(t.best_v.mean()), float(w['tile_moved']['top'].numpy()[:, t.r, t.r].mean()))
        print(f'{p.role}: window score true {top_scores[0]:.4f}, rank 1 window {top_scores[1]:.4f}', flush=True)
        written += [fig_tile_zncc(out, p, t, rows, cols), fig_tile_moves(out, p, t), fig_tile_best(out, p, t, w)]
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
