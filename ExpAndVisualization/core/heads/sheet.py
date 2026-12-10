"""The sample sheet of the real-photo pairs: what a person looks at to judge whether the H that made a target is right. Reads the canvases of `pairs.PhotoKept` only."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from ExpAndVisualization.core import figure_check, page                                                # sets the Agg backend

import matplotlib.pyplot as plt          # noqa: E402

from ExpAndVisualization.core.heads.pairs import PhotoKept                                              # noqa: E402
from ExpAndVisualization.core.picture_grid import EDGE_IN, GAP_IN, LINE_EM, ROW_GAP_IN, TITLE_PAD_IN, PictureGrid, picture_grid   # noqa: E402

CHECKER_PX: int = 64
PANELS: Tuple[str, str, str] = ('photo', 'warped scan', 'checkerboard')
COLUMNS: int = len(PANELS)


def checkerboard(a: np.ndarray, b: np.ndarray, square: int) -> np.ndarray:
    """a and b [S, S, 3] in alternating squares."""
    y: np.ndarray
    x: np.ndarray
    y, x = np.indices(a.shape[:2])
    return np.where((((y // square) + (x // square)) % 2 == 0)[..., None], a, b)


def pair_sheet(kept: List[PhotoKept], out: Path) -> Path:
    """How to read it: one row a pair, lowest confidence first: the photo canvas, the scan warped onto the photo by H^-1 on the same canvas, a checkerboard of the two
    (`CHECKER_PX` px squares); the number on the photo is the pair's index in its slide. The truth is pseudo and unconfirmed (stage 3 of slidewin uni2, conf >= 0.6): the sheet is
    for judging where the pairs are wrong, evaluation only. The device, conf, ncc, s and turn of each pair are printed in the log. When the rows do not fit one page of
    `page.MAX_HEIGHT_IN` the sheet goes to pages: the first keeps the name `out`, the others are `<out>_p2`, `<out>_p3` ... `out` is the path without its suffix; the returned
    path (the first page's) has it."""
    rows: List[PhotoKept] = sorted(kept, key=lambda k: k.conf)
    panel_in: float = (page.WIDTHS['full'] - 2.0 * EDGE_IN - (COLUMNS - 1) * GAP_IN) / COLUMNS
    fixed_in: float = 2.0 * EDGE_IN + TITLE_PAD_IN + page.FONT_PT * LINE_EM / 72.0
    slices: List[range] = page.page_slices(len(rows), panel_in + ROW_GAP_IN, fixed_in)
    stems: List[Path] = page.page_stems(out, len(slices))
    saved: List[Path] = []
    p: int
    rng: range
    for p, rng in enumerate(slices):
        chunk: List[PhotoKept] = [rows[i] for i in rng]
        grid: PictureGrid = picture_grid('full', [[1] * COLUMNS for _ in chunk], [list(PANELS)] + [[''] * COLUMNS for _ in chunk[1:]], [0.0] * len(chunk))
        i: int
        k: PhotoKept
        for i, k in enumerate(chunk):
            j: int
            image: np.ndarray
            for j, image in enumerate((k.photo, k.scan, checkerboard(k.photo, k.scan, CHECKER_PX))):
                grid.axes[i][j].imshow(image)
                page.picture(grid.axes[i][j])
            grid.axes[i][0].text(0.04, 0.96, f'#{k.index}', transform=grid.axes[i][0].transAxes, ha='left', va='top', fontsize=page.FONT_PT, color=page.INK,
                                 bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5})
            page.log_values(stems[p].name, {'slide': k.slide, 'index': k.index, 'device': k.device, 'conf': f'{k.conf:.3f}', 'ncc': f'{k.ncc:.3f}', 's': f'{k.s:.2f}',
                                            'turn_deg': f'{k.k_raw * 90 + k.phi:.0f}'})
        saved.append(figure_check.save_checked(grid.fig, stems[p]))
        plt.close(grid.fig)
    return saved[0]
