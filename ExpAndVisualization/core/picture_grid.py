"""The figure of panels on a fixed-inch grid: every panel's size and place is computed in inches (no constrained or tight layout), so panels of one column line up whatever
their tick labels. The width is a width class of `core.page`; the panel width follows from it. No title over the figure: a panel's title is one line.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ExpAndVisualization.core.page import CBAR_PAD_IN, CBAR_W_IN, FONT_PT, MAX_HEIGHT_IN, check_height, width_of

#: inches, for text of FONT_PT; one place to tune them
EDGE_IN: float = 0.02                            # the margin between the outermost panel or text and the figure's edge
ROW_GAP_IN: float = 0.10                         # the gap between a row's foot band and the next row's title band
TITLE_PAD_IN: float = 0.04                       # the space between a panel's title and the panel
LINE_EM: float = 1.25                            # the height of a text line in font sizes
TICK_IN: float = 0.20                            # the band tick labels take under a panel
LABEL_IN: float = 0.18                           # the band a one-line axis label takes
YAXIS_IN: float = 0.50                           # the band tick labels and a y label take left of a panel
CBAR_TICK_CHARS: int = 4                         # the characters of a colourbar's widest tick label (a minus sign, a digit, a point, a digit)
CBAR_CHAR_EM: float = 0.55                       # the width of a tick label character in font sizes
CBAR_TICK_PT: float = 7.0                        # a colourbar's tick length and the space between tick and tick label
CBAR_LABEL_PAD_PT: float = 4.0                   # the space between the tick labels and the colourbar's label
#: a colourbar's column, all inside the width class: pad, bar, tick labels, and the label (one rotated line of FONT_PT)
CBAR_IN: float = (CBAR_PAD_IN + CBAR_W_IN + (CBAR_TICK_CHARS * FONT_PT * CBAR_CHAR_EM + CBAR_TICK_PT) / 72.0 + (FONT_PT * LINE_EM + CBAR_LABEL_PAD_PT) / 72.0)
GAP_IN: float = 0.10                             # the gap between columns
TITLE_LOCS: Tuple[str, ...] = ('left', 'center')    # where a panel's title may stand over it
FIT_STEPS: int = 40                              # halvings of the search for the column width of a grid too tall for the page


@dataclass(frozen=True, eq=False)
class PictureGrid:
    """A figure of panels on a fixed-inch grid (`picture_grid`): the panels, the colourbar axes, and where a legend can go."""
    fig: Figure
    axes: List[List[Axes]]                       # [row][panel], the panels in the order of the grid's `rows`
    cbar: Optional[Axes]                         # the shared colourbar on the right (when asked for)
    cbars: Dict[Tuple[int, int], Axes]           # (row, panel) -> the colourbar right of that panel
    panel_in: float                              # the width of one column: derived from the figure's width, narrower where the height would pass MAX_HEIGHT_IN
    side_x: float                                # the left of the side band (figure fraction)
    top_y: float                                 # the top of the first row's title band (figure fraction)
    legend_y: float                              # the top of the legend band under the grid (figure fraction)


@dataclass(frozen=True)
class _Sizes:
    """The panels' sizes in inches at one column width."""
    widths: List[List[float]]                    # [row][panel]
    known: List[List[Optional[float]]]           # [row][panel] the height its aspect gives, None where it takes the row's
    row_h: List[float]


def _sizes(rows: Sequence[Sequence[int]], aspects: Optional[Sequence[Sequence[Optional[float]]]], panel_in: float, gap_in: float) -> _Sizes:
    n_rows: int = len(rows)
    widths: List[List[float]] = [[rows[r][k] * panel_in + (rows[r][k] - 1) * gap_in for k in range(len(rows[r]))] for r in range(n_rows)]
    known: List[List[Optional[float]]] = [[None if aspects is None or aspects[r][k] is None else float(aspects[r][k]) * widths[r][k]      # type: ignore[arg-type]
                                           for k in range(len(rows[r]))] for r in range(n_rows)]
    row_h: List[float] = [max([h for h in known[r] if h is not None], default=panel_in) for r in range(n_rows)]
    return _Sizes(widths=widths, known=known, row_h=row_h)


def picture_grid(width: str, rows: Sequence[Sequence[int]], titles: Sequence[Sequence[str]], foot_in: Sequence[float], gap_in: float = GAP_IN,
                 label_in: float = 0.0, aspects: Optional[Sequence[Sequence[Optional[float]]]] = None, cbar: bool = False,
                 cbar_rows: Optional[Tuple[int, int]] = None, cbar_cells: Sequence[Tuple[int, int]] = (), side_in: float = 0.0,
                 legend_in: float = 0.0, title_loc: str = 'left') -> PictureGrid:
    """A figure of the width class `width` with panels laid on a fixed grid in inches, each row left-aligned on the same columns. `rows[r]` lists the column spans of row r's
    panels (1 = one column; a panel of span s starts at its column and is s * panel_in + (s - 1) * gap_in wide, whatever colourbar columns lie under it); every column is
    `panel_in` wide, which follows from the width. A panel is as tall as its `aspects` entry (height / width) times its width; an entry None, or no entry, takes the row's
    height (the tallest aspect in the row, `panel_in` when none is given); panels sit at the top of the row.
    `label_in`: room left of column 0 for tick labels and a y label; `titles[r][k]`: the panel's one-line title ('' for none; the row reserves a line when any panel has one);
    `foot_in[r]`: room under row r for tick labels, an x label and anything hung below. `cbar`: one colourbar axes of fixed width right of the grid over the rows
    `cbar_rows` (all by default); `cbar_cells`: (row, panel) cells that get a colourbar right of the panel (their column gets CBAR_IN more).
    `side_in`: a band right of everything for a legend; `legend_in`: a band under everything. `title_loc`: where the panels' titles stand over them, one of TITLE_LOCS ('left' for
    panels that draw different things, 'center' for the column titles of a homogeneous grid). The figure's height is the sum of these; where it would pass MAX_HEIGHT_IN the
    columns are narrowed until it fits and the grid is centred, and it raises only when the bands alone are too tall."""
    if title_loc not in TITLE_LOCS:
        raise ValueError(f'picture grid {list(rows)}: title_loc {title_loc!r}, the places are {TITLE_LOCS}')
    n_rows: int = len(rows)
    if len(titles) != n_rows or len(foot_in) != n_rows or any(len(titles[r]) != len(rows[r]) for r in range(n_rows)):
        raise ValueError(f'picture grid {list(rows)}: titles and foot_in must match the rows')
    fig_w: float = width_of(width)
    first_col: List[List[int]] = [[sum(r[:k]) for k in range(len(r))] for r in rows]
    n_cols: int = max(sum(r) for r in rows)
    extra: List[float] = [0.0] * n_cols
    rr: int
    kk: int
    for rr, kk in cbar_cells:
        extra[first_col[rr][kk] + rows[rr][kk] - 1] = CBAR_IN
    panel_in: float = (fig_w - 2.0 * EDGE_IN - label_in - sum(extra) - (n_cols - 1) * gap_in - (CBAR_IN if cbar else 0.0) - side_in) / n_cols
    if panel_in <= 0.0:
        raise ValueError(f'picture grid {list(rows)}: no room for panels in {fig_w:.2f} in')
    x_left: List[float] = []
    x: float = EDGE_IN + label_in
    c: int
    for c in range(n_cols):
        x_left.append(x)
        x += panel_in + extra[c] + gap_in
    grid_right: float = x_left[-1] + panel_in + extra[-1]
    title_h: List[float] = [TITLE_PAD_IN + FONT_PT * LINE_EM / 72.0 if any(t.strip() for t in titles[r]) else 0.0 for r in range(n_rows)]
    bands: float = EDGE_IN + sum(title_h) + sum(foot_in) + ROW_GAP_IN * (n_rows - 1) + legend_in + EDGE_IN     # the height that does not scale with the panels
    sizes: _Sizes = _sizes(rows, aspects, panel_in, gap_in)
    if bands + sum(sizes.row_h) > MAX_HEIGHT_IN:
        # too tall at the width's panel size: the widest panels that fit (the rows' height grows with panel_in)
        low: float = 0.0
        high: float = panel_in
        for _ in range(FIT_STEPS):
            mid: float = (low + high) / 2.0
            if bands + sum(_sizes(rows, aspects, mid, gap_in).row_h) > MAX_HEIGHT_IN:
                high = mid
            else:
                low = mid
        if low > 0.0:
            # the narrower grid stands in the middle of the figure
            shift: float = n_cols * (panel_in - low) / 2.0
            x_left = [left + shift - c * (panel_in - low) for c, left in enumerate(x_left)]
            panel_in = low
            grid_right = x_left[-1] + panel_in + extra[-1]
            sizes = _sizes(rows, aspects, panel_in, gap_in)
    widths: List[List[float]] = sizes.widths
    known: List[List[Optional[float]]] = sizes.known
    row_h: List[float] = sizes.row_h
    height: float = bands + sum(row_h)
    check_height(height, f'picture grid {list(rows)}')      # raises only when the bands alone leave no room for panels
    fig: Figure = plt.figure(figsize=(fig_w, height))
    axes: List[List[Axes]] = []
    cbars: Dict[Tuple[int, int], Axes] = {}
    row_top: List[float] = []
    row_bottom: List[float] = []
    y: float = height - EDGE_IN                  # inches from the figure's bottom
    r: int
    k: int
    for r in range(n_rows):
        top: float = y - title_h[r]
        row_top.append(top)
        row_bottom.append(top - row_h[r])
        line: List[Axes] = []
        for k in range(len(rows[r])):
            h: float = known[r][k] if known[r][k] is not None else row_h[r]            # type: ignore[assignment]
            left: float = x_left[first_col[r][k]]
            ax: Axes = fig.add_axes((left / fig_w, (top - h) / height, widths[r][k] / fig_w, h / height))
            if titles[r][k].strip():
                ax.set_title(titles[r][k], loc=title_loc)
            line.append(ax)
            if (r, k) in cbar_cells:
                cbars[(r, k)] = fig.add_axes(((left + widths[r][k] + CBAR_PAD_IN) / fig_w, (top - h) / height, CBAR_W_IN / fig_w, h / height))
        axes.append(line)
        y = top - row_h[r] - foot_in[r] - ROW_GAP_IN
    shared: Optional[Axes] = None
    if cbar:
        r0: int
        r1: int
        r0, r1 = cbar_rows if cbar_rows is not None else (0, n_rows - 1)
        shared = fig.add_axes(((grid_right + CBAR_PAD_IN) / fig_w, row_bottom[r1] / height, CBAR_W_IN / fig_w, (row_top[r0] - row_bottom[r1]) / height))
    return PictureGrid(fig=fig, axes=axes, cbar=shared, cbars=cbars, panel_in=panel_in, side_x=(grid_right + (CBAR_IN if cbar else 0.0) + gap_in) / fig_w,
                       top_y=(height - EDGE_IN) / height, legend_y=(EDGE_IN + legend_in) / height)
