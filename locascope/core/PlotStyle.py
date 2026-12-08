"""The one plot style of every figure: a visible grid on both axes of every axis, under the marks.

Every plotting module imports this module before it imports pyplot; the grid is set here and nowhere else.
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402

#: the ink of every text (never a series colour) and the recessive grey of the axes
INK: str = '#1a1a1a'
INK_SOFT: str = '#5c5c5c'
#: the grid: visible on white, still under the marks
GRID: str = '#bdbdbd'
GRID_LW: float = 0.8

plt.rcParams.update({'axes.grid': True, 'axes.grid.axis': 'both', 'axes.grid.which': 'major', 'axes.axisbelow': True,
                     'grid.color': GRID, 'grid.linewidth': GRID_LW, 'grid.alpha': 1.0})


def style_axes(ax: plt.Axes) -> None:
    """Recessive frame: a light grid under the marks, soft spines and ticks, the text in the neutral ink."""
    ax.grid(True, color=GRID, lw=GRID_LW)
    ax.set_axisbelow(True)
    spine: str
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def picture_axes(ax: plt.Axes) -> None:
    """A picture panel carries no grid."""
    ax.grid(False)
