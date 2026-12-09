"""The sample sheet of the real-photo pairs: what a person looks at to judge whether the H that made a target is right. Reads the canvases of `pairs.PhotoKept` only."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from locascope.core.FigureFile import save_figure
from ExpAndVisualization.core.figures import INK, style_axes      # sets the Agg backend

import matplotlib.pyplot as plt          # noqa: E402

from ExpAndVisualization.core.heads.pairs import PhotoKept      # noqa: E402

CHECKER_PX: int = 64
PANELS: Tuple[str, str, str] = ('photo', 'scan through H^-1', f'checkerboard ({CHECKER_PX} px squares)')


def checkerboard(a: np.ndarray, b: np.ndarray, square: int) -> np.ndarray:
    """a and b [S, S, 3] in alternating squares."""
    y: np.ndarray
    x: np.ndarray
    y, x = np.indices(a.shape[:2])
    return np.where((((y // square) + (x // square)) % 2 == 0)[..., None], a, b)


def pair_sheet(kept: List[PhotoKept], title: str, out: Path) -> Path:
    """One row a pair, lowest confidence first: the photo canvas, the scan through H^-1 on the same canvas, a checkerboard of the two. `out` is the path without its suffix; the returned path has it."""
    rows: List[PhotoKept] = sorted(kept, key=lambda k: k.conf)
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(rows), len(PANELS), figsize=(14.5, 5.0 * len(rows)), squeeze=False, facecolor='white')
    i: int
    k: PhotoKept
    for i, k in enumerate(rows):
        j: int
        image: np.ndarray
        for j, image in enumerate((k.photo, k.scan, checkerboard(k.photo, k.scan, CHECKER_PX))):
            ax: plt.Axes = axes[i][j]
            style_axes(ax)
            ax.grid(False)
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_xlabel(PANELS[j], fontsize=9)
                ax.xaxis.set_label_position('top')
        axes[i][0].set_title(f'{k.slide} #{k.index} {k.device}  conf {k.conf:.3f}  ncc {k.ncc:.3f}  s {k.s:.2f}  turn {k.k_raw * 90 + k.phi:.0f} deg',
                             loc='left', fontsize=9, color=INK, pad=18)
    fig.suptitle(f'{title} -- truth: pseudo, unconfirmed (stage 3 of slidewin uni2, conf >= 0.6); evaluation only', y=1.0, va='bottom', fontsize=11, color=INK)
    fig.tight_layout()
    path: Path = save_figure(fig, out)
    plt.close(fig)
    return path
