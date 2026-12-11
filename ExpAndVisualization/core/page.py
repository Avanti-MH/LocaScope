"""The page every ExpAndVisualization figure is drawn for: the text width of the thesis, the two font sizes, the rcParams, the figure of ordinary axes, the panel labels, the legend
under a figure, the colourbar, the picture panel and its scale bar. A figure is drawn at the size it is printed, so the file is never scaled in LaTeX; the rules live here and
nowhere else, `figure_check` checks them before a figure is saved.

Importing this module applies PAGE_RC (as `locascope.core.PlotStyle` applies its grid on import).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

from locascope.core.PlotStyle import INK, INK_SOFT, style_axes          # noqa: F401  (PlotStyle first: it picks the Agg backend)

import matplotlib.patheffects as patheffects                           # noqa: E402
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.artist import Artist                                    # noqa: E402
from matplotlib.axes import Axes                                        # noqa: E402
from matplotlib.cm import ScalarMappable                                # noqa: E402
from matplotlib.colorbar import Colorbar                                # noqa: E402
from matplotlib.figure import Figure                                    # noqa: E402
from matplotlib.legend import Legend                                    # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator                            # noqa: E402

#: the text width of the thesis in inches (the paper's is a little wider and takes the same file at 6.50 / 6.10 of its size)
TEXT_WIDTH_IN: float = 6.10
#: the two widths a figure has: the whole text width, or a little under half of it (two side by side)
WIDTHS: Dict[str, float] = {'full': TEXT_WIDTH_IN, 'half': 2.93}
MAX_HEIGHT_IN: float = 8.0                       # the text height less the room of a caption
FONT_PT: float = 8.0                             # axis labels, tick labels, panel titles, legends, colourbar labels
SMALL_PT: float = 7.0                            # crowded tick labels, notes inside a panel, scale bar labels
LEGEND_ROW_IN: float = 0.20                      # the height one row of the legend under a figure adds
LEGEND_SIDE_IN: float = 0.10                     # the room a legend leaves at the sides of the figure, in all
LEGEND_MARKER_PT: float = 5.0                   # the size of a marker in the legend under a figure
HALF_MARKER_PX: float = 9.0                      # a data marker's diameter on a half-width figure (output px of core.figures.MARK_DPI), its error bars' line width and cap length: points of a narrow plot crowd
HALF_ERROR_PX: float = 1.0
HALF_CAP_PT: float = 1.0
MARKER_EDGE_PT: float = 0.9                      # the coloured edge of every marker, filled or hollow: thin and the same, so the two look as big as each other
CBAR_W_IN: float = 0.10                        # a colourbar's width
CBAR_PAD_IN: float = 0.06                        # the space between a panel and its colourbar
SCALE_BAR_SHARE: float = 0.20                    # a scale bar is the round length nearest this share of the panel's width
PLOT_BASE_IN: float = 0.40                       # a plot's height: this + PLOT_ROW_IN per row of axes
PLOT_ROW_IN: float = 1.80
SCALE_BAR_LW: float = 2.0                        # the scale bar's line width, and the white edge around line and label
SCALE_BAR_EDGE_LW: float = 3.5
PICTURE_FRAME_LW: float = 0.5                    # the thin frame of a picture panel
CBAR_TICKS: int = 4                              # the most tick intervals of a colourbar
#: the lengths a scale bar may have: 1, 2, 5 times a power of ten, and the powers of two
SCALE_LENGTHS: Tuple[float, ...] = tuple(sorted({m * 10.0 ** k for k in range(-3, 8) for m in (1.0, 2.0, 5.0)} | {float(2 ** n) for n in range(0, 21)}))

PAGE_RC: Dict[str, Any] = {
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
    'font.size': FONT_PT, 'axes.labelsize': FONT_PT, 'axes.titlesize': FONT_PT, 'xtick.labelsize': FONT_PT, 'ytick.labelsize': FONT_PT,
    'legend.fontsize': FONT_PT, 'legend.title_fontsize': FONT_PT, 'legend.frameon': False,
    'axes.titlelocation': 'left', 'axes.titlepad': 3.0, 'axes.titleweight': 'normal', 'axes.linewidth': 0.6, 'lines.linewidth': 1.2}
plt.rcParams.update(PAGE_RC)

#: the panels declared as pictures ('picture': no ticks) or as images of a function ('function': ticks kept); `figure_check` reads it
PANELS: WeakKeyDictionary[Axes, str] = WeakKeyDictionary()


def plot_height(rows: int, legend_rows: int = 0) -> float:
    """The height in inches of a figure of `rows` rows of axes and a legend of `legend_rows` rows under it."""
    return PLOT_BASE_IN + PLOT_ROW_IN * rows + LEGEND_ROW_IN * legend_rows


def width_of(width: str) -> float:
    """The width in inches of the width class `width`."""
    if width not in WIDTHS:
        raise ValueError(f'width {width!r}: the widths are {sorted(WIDTHS)}')
    return WIDTHS[width]


def check_height(height_in: float, what: str) -> None:
    """Raises when a figure is taller than the page allows."""
    if height_in > MAX_HEIGHT_IN:
        raise ValueError(f'{what}: {height_in:.2f} in high, the most is {MAX_HEIGHT_IN:.2f} in')


def page_slices(n_rows: int, row_in: float, fixed_in: float) -> List[range]:
    """The rows `0 .. n_rows - 1` of a figure whose height follows its row count, cut into pages: a page holds as many rows of `row_in` inches as fit under MAX_HEIGHT_IN next to
    `fixed_in` inches of everything else (at least one); at least one page, empty when `n_rows` is 0."""
    per_page: int = max(1, int((MAX_HEIGHT_IN - fixed_in) // row_in))
    return [range(start, min(start + per_page, n_rows)) for start in range(0, n_rows, per_page)]


def page_stems(stem: Path, n_pages: int) -> List[Path]:
    """The file stems of a figure drawn on `n_pages` pages: `stem` itself for the first page, `<stem>_p2`, `<stem>_p3` ... for the others."""
    return [stem] + [stem.with_name(f'{stem.name}_p{p}') for p in range(2, n_pages + 1)]


def new_figure(width: str, height_in: float, nrows: int = 1, ncols: int = 1, **subplots_kw: Any) -> Tuple[Figure, List[List[Axes]]]:
    """A figure of the width class `width` and `height_in` inches, `nrows` x `ncols` axes in a constrained layout, in the repo's axes style."""
    w: float = width_of(width)
    check_height(height_in, f'figure of {nrows} x {ncols} axes')
    fig: Figure
    grid: Any
    fig, grid = plt.subplots(nrows, ncols, figsize=(w, height_in), layout='constrained', squeeze=False, **subplots_kw)
    axes: List[List[Axes]] = [list(row) for row in grid]
    row: List[Axes]
    ax: Axes
    for row in axes:
        for ax in row:
            style_axes(ax)
    return fig, axes


def panel_titles(axes: Sequence[Axes], texts: Sequence[str]) -> None:
    """The titles of panels that draw different things: '(a) text', '(b) text', ... in the order given."""
    if len(axes) != len(texts):
        raise ValueError(f'{len(axes)} panels, {len(texts)} titles')
    i: int
    for i in range(len(axes)):
        axes[i].set_title(f'({chr(ord("a") + i)}) {texts[i]}', loc='left', color=INK)


def grid_headers(axes: Sequence[Sequence[Axes]], columns: Sequence[str], rows: Sequence[str]) -> None:
    """The headers of a grid of panels that draw the same thing under different conditions: `columns` are the centred titles of the first row, `rows` the y labels of the
    first column; an empty sequence writes none."""
    c: int
    r: int
    for c in range(len(columns)):
        axes[0][c].set_title(columns[c], loc='center', color=INK)
    for r in range(len(rows)):
        axes[r][0].set_ylabel(rows[r])


def percent_axis(ax: Axes, which: str = 'y', decimals: Optional[int] = 0) -> None:
    """Shows the `which` axis ('x' | 'y') of `ax` in percent: the data stay fractions, the tick labels are 0, 20, ... without a percent sign (the axis label says `(%)`, or `(pp)` for
    a difference of two rates). `decimals`: the digits after the point; None lets the tick range choose (a log axis whose ticks run down to small shares)."""
    axis: Any = ax.yaxis if which == 'y' else ax.xaxis

    def label(value: float, _: int) -> str:
        percent: float = round(value * 100.0, decimals if decimals is not None else 10) + 0.0     # a tick that rounds to zero is 0, never -0
        shown: str = f'{percent:.{decimals}f}' if decimals is not None else f'{percent:.10f}'.rstrip('0').rstrip('.')
        return f'${shown}$'                                # mathtext: the minus sign is the true one
    axis.set_major_formatter(FuncFormatter(label))


def legend_below(fig: Figure, handles: Sequence[Artist], ncol: int, title: str = '') -> Legend:
    """The one legend of a figure, under it (the constrained layout leaves the room); its line markers are LEGEND_MARKER_PT, about the height of the text, whatever size they have in the
    plot. It has at most `ncol` columns: the legend is measured after a draw and the columns are cut one by one until it fits the figure's width, and the figure grows by LEGEND_ROW_IN
    for each row that adds (not past MAX_HEIGHT_IN)."""
    columns: int = ncol
    leg: Legend
    while True:
        leg = fig.legend(handles=list(handles), loc='outside lower center', ncol=columns, title=title if title else None, frameon=False)
        handle: Any
        for handle in leg.legend_handles:
            if isinstance(handle, Line2D):
                handle.set_markersize(LEGEND_MARKER_PT)
        fig.canvas.draw()
        if columns == 1 or leg.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi <= fig.get_figwidth() - LEGEND_SIDE_IN:
            break
        leg.remove()
        columns -= 1
    added: int = -(-len(handles) // columns) - (-(-len(handles) // ncol))
    if added > 0:
        check_height(fig.get_figheight() + LEGEND_ROW_IN * added, 'figure with its legend')
        fig.set_figheight(fig.get_figheight() + LEGEND_ROW_IN * added)
    return leg


def colourbar(fig: Figure, mappable: ScalarMappable, cax: Axes, label: str) -> Colorbar:
    """A colourbar in `cax` with a few ticks and the label on its long side."""
    cb: Colorbar = fig.colorbar(mappable, cax=cax)
    cb.set_label(label, color=INK)
    cb.locator = MaxNLocator(nbins=CBAR_TICKS)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=FONT_PT, colors=INK_SOFT)
    cb.outline.set_linewidth(PICTURE_FRAME_LW)
    return cb


def picture(ax: Axes) -> None:
    """A panel that shows pixels in space: no ticks, no labels, no grid, a thin frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.grid(False)
    spine: Any
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(PICTURE_FRAME_LW)
        spine.set_color(INK_SOFT)
    PANELS[ax] = 'picture'


def function_image(ax: Axes) -> None:
    """An image over a function's arguments (a frequency plane): it keeps its ticks, three on each axis."""
    ax.grid(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    PANELS[ax] = 'function'


def scale_bar_length(width: float) -> float:
    """The length of the scale bar of a panel `width` units wide: the length of SCALE_LENGTHS nearest SCALE_BAR_SHARE of it (the smaller of two equally near)."""
    target: float = SCALE_BAR_SHARE * width
    return min(SCALE_LENGTHS, key=lambda c: (abs(c - target), c))


def scale_bar(ax: Axes, unit_per_px: float, unit: str, length: Optional[float] = None) -> None:
    """A bar and its label in the bottom left of a picture panel; `unit_per_px` is how many `unit` one data unit of the panel is. The bar is `length` `unit` long when given (the
    label is that length, rounded to whole units), else the round length of `scale_bar_length`. The limits stay as they are."""
    x0: float
    x1: float
    b: float
    t: float
    x0, x1 = ax.get_xlim()
    b, t = ax.get_ylim()
    length = scale_bar_length(abs(x1 - x0) * unit_per_px) if length is None else length
    span: float = length / unit_per_px                     # in data units
    sign: float = 1.0 if x1 >= x0 else -1.0
    xa: float = x0 + sign * 0.05 * abs(x1 - x0)
    ya: float = b + 0.08 * (t - b)
    edge: List[Any] = [patheffects.withStroke(linewidth=SCALE_BAR_EDGE_LW, foreground='white')]
    ax.plot([xa, xa + sign * span], [ya, ya], color=INK, lw=SCALE_BAR_LW, solid_capstyle='butt', path_effects=edge, scalex=False, scaley=False)
    text: str = f'{length:.0f} {unit}' if length >= 1.0 else f'{length:g} {unit}'
    ax.text(xa, ya + 0.03 * (t - b), text, color=INK, fontsize=SMALL_PT, ha='left', va='bottom', path_effects=edge)
    ax.set_xlim(x0, x1)
    ax.set_ylim(b, t)


def log_values(stem: str, values: Mapping[str, object]) -> None:
    """Prints what a figure leaves out as numbers: one line `figure <stem>: key=value; key=value`."""
    print(f'figure {stem}: ' + '; '.join(f'{k}={v}' for k, v in values.items()), flush=True)
