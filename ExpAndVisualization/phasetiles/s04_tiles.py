"""phasetiles, step 4: each tile against the crop's map, and how far it moves (RetrieverPhaseTiles.py docstring, step 4). Reads s03_crop's walk files.

For the true window (the photo's size, unscaled, centred on the confirmed place):
    1_<role>_tile_zncc    every tile's ZNCC map round its rigid position (where the tile is if the window is not scaled), one panel a tile in the photo's
                          layout: the rigid position, the +-pool_px box it may move in, the best place in the box, and where stage 3's homography puts the tile
    2_<role>_tile_moves   on the turned photo, two arrows a tile (found move, homography's move); and move against distance from the photo's centre
    3_<role>_tile_best    each tile's ZNCC at the rigid position, its best within +-pool_px (the number the window score averages), and the same tile in the
                          list's rank 1 window and in the rival window (the cached window ranked above the true one, when there is one); the means as lines
The best place is found here on the saved patches only to draw it; it must give the saved best value (CHECK_TOL), else it stops.

Usage (CPU; never the login node):  python -m ExpAndVisualization.phasetiles.s04_tiles <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from locascope.core.PlotStyle import picture_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
from locascope.core.FigureFile import save_figure  # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
from matplotlib.patches import Rectangle                                             # noqa: E402
import numpy as np                                                                   # noqa: E402

from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

CHECK_TOL: float = 1e-6                          # the largest gap allowed between the best found here and the saved best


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
    """1: the tiles' ZNCC maps, one colour scale."""
    cell: int = CFG.cell
    lo: float = float(np.nanmin(t.zncc))
    hi: float = float(np.nanmax(t.zncc))
    panel_in: float = 2.7
    fig, ax = plt.subplots(rows, cols, figsize=(panel_in * cols + 1.4, (panel_in + 0.4) * rows + 1.4), squeeze=False, layout='constrained')
    im = None
    i: int
    for i in range(t.n):
        a = ax[i // cols, i % cols]
        im = a.imshow(t.zncc[i], cmap='viridis', vmin=lo, vmax=hi)
        picture_axes(a)
        demo.bare(a)
        a.plot(t.r, t.r, '+', color=demo.C_RIGID, ms=14, mew=2)
        a.add_patch(Rectangle((t.r - t.pr - 0.5, t.r - t.pr - 0.5), 2 * t.pr + 1, 2 * t.pr + 1, fill=False, ec=demo.C_TOP, lw=2))
        a.plot(t.r + t.found_move[i, 0] / cell, t.r + t.found_move[i, 1] / cell, 'o', color=demo.C_FOUND, ms=8, mec='white')
        a.plot(t.r + t.true_move[i, 0] / cell, t.r + t.true_move[i, 1] / cell, '^', color=demo.C_TRUE, ms=9, mec='white')
        a.set_title(f'tile {i}: {t.rigid_v[i]:.2f} / {t.best_v[i]:.2f}', fontsize=9)
    j: int
    for j in range(t.n, rows * cols):
        ax[j // cols, j % cols].set_visible(False)
    handles: List[Line2D] = [Line2D([], [], color=demo.C_RIGID, marker='+', ls='', ms=12, label='rigid position (window not scaled)'),
                             Line2D([], [], color=demo.C_TOP, lw=2, label=f'+-pool_px = {CFG.pool_px} px box'),
                             Line2D([], [], color=demo.C_FOUND, marker='o', ls='', label='best place in the box'),
                             Line2D([], [], color=demo.C_TRUE, marker='^', ls='', label='where stage 3\'s homography puts the tile')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4 if panel_in * cols >= 10.0 else 2, fontsize=9)
    fig.colorbar(im, ax=ax.ravel().tolist(), location='right', label='ZNCC')
    demo.suptitle(fig, f'{p.role}: every tile\'s ZNCC with the crop\'s map in the true window ({CFG.cell} px cells; each panel +-{t.r} cells round the rigid '
                       f'position); panel titles: tile, ZNCC at the rigid position / best in the box')
    path: Path = demo.save_checked(fig, out / f'1_{p.role}_tile_zncc')
    plt.close(fig)
    return path


def fig_tile_moves(out: Path, p: Pick, t: TileMoves) -> Path:
    """2: the moves on the photo, and against the distance from its centre."""
    img: np.ndarray = demo.turned(p.photo, p.rotation)
    side: float = 6.0                                                              # the photo panel's height, inches
    left: float = side * float(img.shape[1]) / float(img.shape[0])
    fig, ax = plt.subplots(1, 2, figsize=(left + 5.5 + 1.2, side + 2.0), layout='constrained', gridspec_kw={'width_ratios': [left, 5.0]})
    ax[0].imshow(img)
    picture_axes(ax[0])
    ax[0].quiver(t.centre[:, 0], t.centre[:, 1], t.found_move[:, 0], t.found_move[:, 1], angles='xy', scale_units='xy', scale=1, color=demo.C_FOUND, width=0.004)
    ax[0].quiver(t.centre[:, 0], t.centre[:, 1], t.true_move[:, 0], t.true_move[:, 1], angles='xy', scale_units='xy', scale=1, color=demo.C_TRUE, width=0.004)
    ax[0].plot(t.centre[:, 0], t.centre[:, 1], '.', color=demo.C_RIGID, ms=5)
    fig.legend(handles=[Line2D([], [], color=demo.C_FOUND, lw=3, label='found move (best place in the box, level px)'),
                        Line2D([], [], color=demo.C_TRUE, lw=3, label='move by stage 3\'s homography (level px)'),
                        Line2D([], [], color=demo.C_RIGID, marker='.', ls='', label='tile centre (rigid)')], fontsize=8, loc='outside lower center', ncol=3)
    ax[0].set(xlabel='x (px)', ylabel='y (px)')
    demo.panel_title(ax[0], 'each tile\'s move from its rigid place, drawn at its own length', left)
    ax[1].plot(t.distance, np.hypot(*t.found_move.T), 'o', color=demo.C_FOUND, label='found move')
    ax[1].plot(t.distance, np.hypot(*t.true_move.T), '^', color=demo.C_TRUE, label='homography\'s move')
    ax[1].axhline(CFG.pool_px, color=demo.C_TOP, ls='--', label=f'pool_px = {CFG.pool_px} px')
    ax[1].set(xlabel='distance from the photo\'s centre (px)', ylabel='|move| (level px)')
    demo.panel_title(ax[1], 'move against distance of the tile\'s centre from the photo\'s centre', 5.0)
    ax[1].legend(fontsize=8)
    demo.suptitle(fig, f'{p.role}: tile moves')
    path: Path = demo.save_checked(fig, out / f'2_{p.role}_tile_moves')
    plt.close(fig)
    return path


def fig_tile_best(out: Path, p: Pick, t: TileMoves, w: Dict[str, Any]) -> Path:
    """3: each tile's rigid value, best value, and the same tile in the list's rank 1 window."""
    x: np.ndarray = np.arange(t.n)
    fig, ax = plt.subplots(figsize=(max(9, 0.7 * t.n), 6.2), layout='constrained')
    bars: List[Tuple[str, np.ndarray, str]] = [('rigid position', t.rigid_v, demo.C_RIGID), ('best within +-pool_px (true window)', t.best_v, demo.C_FOUND)]
    kinds: Dict[str, Tuple[str, str]] = {'top': ('rank 1 window', demo.C_TOP), 'rival': ('rival window', demo.C_RIVAL)}
    name: str
    kind: str
    kind_colour: str
    for name, (kind, kind_colour) in kinds.items():
        if name in w['tile_moved'] and not (name == 'top' and tuple(w['tile_window']['top']) == tuple(w['tile_window']['true'])):
            bars.append((f'best within +-pool_px ({kind}, rotation {w["tile_window"][name][0]})', w['tile_moved'][name].numpy()[:, t.r, t.r], kind_colour))
    width: float = 0.8 / len(bars)
    k: int
    label: str
    v: np.ndarray
    colour: str
    for k, (label, v, colour) in enumerate(bars):
        ax.bar(x + (k - (len(bars) - 1) / 2) * width, v, width, color=colour, label=f'{label}; mean {float(np.nanmean(v)):.3f}')
        ax.axhline(float(np.nanmean(v)), color=colour, ls='--', lw=1.5)
    ax.set(xticks=x, xlabel='tile (row-major)', ylabel='ZNCC')
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, loc='outside lower center', ncol=1 if len(bars) > 2 else 2)
    demo.suptitle(fig, f'{p.role}: each tile\'s ZNCC; the dashed line is the mean (the window score for the best bars)')
    path: Path = demo.save_checked(fig, out / f'3_{p.role}_tile_best')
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
        if 'rival' in w['tile_moved']:
            print(f'{p.role}: window score rival window {float(w["tile_moved"]["rival"].numpy()[:, t.r, t.r].mean()):.4f}', flush=True)
        written += [fig_tile_zncc(out, p, t, rows, cols), fig_tile_moves(out, p, t), fig_tile_best(out, p, t, w)]
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
