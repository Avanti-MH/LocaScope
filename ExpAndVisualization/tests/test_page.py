"""Test: the page of every figure (`core/page.py`, `core/picture_grid.py`, `core/figure_check.py`): the width classes, the fixed-inch picture grid, every style check on a figure that
breaks exactly that rule, the scale bar and the values line. It reads no data; it also writes two sample figures (a full-width plot of 2 x 2 axes with a legend under it, a
half-width picture grid with a colourbar and a scale bar) to `<results>/tests/page/` to look at: the fonts, the minus signs, the mathtext and the widths.

    python -m ExpAndVisualization.tests.test_page             # the checks, then the samples
    python -m ExpAndVisualization.tests.test_page --samples   # the samples only
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set, Tuple

import matplotlib

matplotlib.use('Agg')
import numpy as np                                      # noqa: E402
from matplotlib.axes import Axes                        # noqa: E402
from matplotlib.figure import Figure                    # noqa: E402
from matplotlib.image import AxesImage                  # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.ticker import FuncFormatter             # noqa: E402

from ExpAndVisualization.core import figure_check, page                                          # noqa: E402
from ExpAndVisualization.core.figure_check import layout_report, style_report                   # noqa: E402
from ExpAndVisualization.core.paths import TEST_OUT                                              # noqa: E402
from ExpAndVisualization.core.picture_grid import PictureGrid, picture_grid                     # noqa: E402
from ExpAndVisualization.tests.harness import Checks                                             # noqa: E402

SAMPLES_FLAG: str = '--samples'
EDGE_TOL_IN: float = 1e-9                               # axes of one column start at the same inch, to float precision
SAMPLE_COLOURS: Tuple[str, ...] = ('#1f4e9c', '#c0392b', '#2e8b57')


def raises_value_error(fn: Callable[[], object]) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def line_handle(label: str, colour: str, marker: str = '') -> Line2D:
    return Line2D([], [], color=colour, marker=marker, label=label)


def base_figure() -> Tuple[Figure, Axes]:
    """A figure that keeps every rule: one plot, labelled axes, one legend under it."""
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('full', page.plot_height(1, 1))
    ax: Axes = axes[0][0]
    ax.plot([-1.0, 0.0, 1.0], [0.2, 0.5, 0.9], color=SAMPLE_COLOURS[0])
    ax.set_xlabel('shift (px)')
    ax.set_ylabel('R@100')
    page.legend_below(fig, [line_handle('raw', SAMPLE_COLOURS[0]), line_handle('aligned', SAMPLE_COLOURS[1])], 2)
    return fig, ax


def with_suptitle() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    fig.suptitle('a title', fontsize=page.FONT_PT)
    return fig


def with_big_font() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_xlabel('shift (px)', fontsize=10)
    return fig


def with_bold() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_ylabel('R@100', fontweight='bold')
    return fig


def with_long_title() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_title('(a) one two three four five')
    return fig


def with_decimal_title() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_title('(a) share 0.53')
    return fig


def with_long_legend_entry() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    fig.legends[0].remove()
    page.legend_below(fig, [line_handle('one two three four', SAMPLE_COLOURS[0])], 1)
    return fig


def with_legend_over_axes() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.legend(handles=[line_handle('raw', SAMPLE_COLOURS[0])], loc='upper right', frameon=False)
    return fig


def with_missing_glyph() -> Figure:
    """A character that the figure font (DejaVu Sans) has no glyph for: U+0710, a Syriac letter."""
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_xlabel('scale ܐ')
    return fig


def with_judging_word() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.set_xlabel('ceiling (px)')
    return fig


def with_undeclared_image() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.imshow(np.zeros((4, 4)))
    return fig


def with_ticked_picture() -> Figure:
    fig: Figure
    ax: Axes
    fig, ax = base_figure()
    ax.imshow(np.zeros((4, 4)))
    page.picture(ax)
    ax.set_xticks([0, 2])
    return fig


def with_letter_gap() -> Figure:
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('full', page.plot_height(1), 1, 2)
    axes[0][0].set_title('(a) one')
    axes[0][1].set_title('(c) two')
    return fig


#: check name -> builders of a figure that breaks that check's rule and no other
VIOLATIONS: List[Tuple[str, Callable[[], Figure]]] = [
    ('suptitle', with_suptitle), ('fonts', with_big_font), ('fonts', with_bold), ('titles', with_long_title), ('titles', with_decimal_title),
    ('legend', with_long_legend_entry), ('legend', with_legend_over_axes), ('glyphs', with_missing_glyph), ('words', with_judging_word),
    ('pictures', with_undeclared_image), ('pictures', with_ticked_picture), ('labels', with_letter_gap)]



def tick_row(count: int) -> Figure:
    """A figure of one axes with `count` ticks of 40-degree labels, anchored at their right end as every rotated tick label is."""
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('full', page.plot_height(1) + 0.4)
    ax: Axes = axes[0][0]
    ax.set_xlim(-0.5, count - 0.5)
    ax.set_xticks(list(range(count)))
    ax.set_xticklabels(['abcdefghij'] * count, rotation=40, ha='right', rotation_mode='anchor', fontsize=page.SMALL_PT)
    return fig


def rotation_checks(ck: Checks) -> None:
    """Turned labels are compared as turned rectangles: neighbours whose boxes meet but whose rectangles do not are no overlap; ones that touch are."""
    apart: Figure = tick_row(20)
    ck.ok(layout_report(apart) == [], f'layout_report: 40-degree labels whose rectangles do not touch have no problem ({layout_report(apart)})')
    crowded: Figure = tick_row(60)
    ck.ok(any('overlaps' in p for p in layout_report(crowded)), 'layout_report: 40-degree labels that touch are reported')


def named(problems: Sequence[str]) -> Set[str]:
    """The check names of `style_report` lines (`<check>: <problem>`)."""
    return {p.split(':')[0] for p in problems}


def width_checks(ck: Checks) -> None:
    ck.ok(page.WIDTHS == {'full': 6.10, 'half': 2.93}, f'WIDTHS: {page.WIDTHS}')
    ck.close(page.plot_height(1), 2.20, 1e-9, 'plot_height(1)')
    ck.close(page.plot_height(2, 1), 4.20, 1e-9, 'plot_height(2, 1)')
    name: str
    for name in page.WIDTHS:
        fig: Figure
        fig, _ = page.new_figure(name, 2.0)
        ck.close(fig.get_figwidth(), page.WIDTHS[name], 1e-9, f'new_figure: width of {name}')
        ck.close(fig.get_figheight(), 2.0, 1e-9, f'new_figure: height of {name}')
    ck.ok(raises_value_error(lambda: page.new_figure('wide', 2.0)), 'new_figure: an unknown width raises')
    ck.ok(raises_value_error(lambda: page.new_figure('full', page.MAX_HEIGHT_IN + 0.1)), 'new_figure: a figure over MAX_HEIGHT_IN raises')


def synthetic_grid(width: str, rows: Sequence[Sequence[int]], **kw: object) -> PictureGrid:
    """A picture grid with a title on every panel and an image in every panel and colourbar-cell."""
    titles: List[List[str]] = [[f'({chr(ord("a") + sum(len(rows[q]) for q in range(r)) + k)}) panel' for k in range(len(rows[r]))] for r in range(len(rows))]
    g: PictureGrid = picture_grid(width, rows, titles, [0.0] * len(rows), **kw)                   # type: ignore[arg-type]
    for line in g.axes:
        for ax in line:
            ax.imshow(np.zeros((8, 8)), cmap='gray', aspect='auto')           # equal aspect would shrink a wide panel to a square and centre it
            page.picture(ax)
    return g


def grid_checks(ck: Checks) -> None:
    configs: List[Tuple[str, str, List[List[int]], Dict[str, object]]] = [
        ('plain', 'full', [[1, 1, 1], [1, 1, 1]], {}),
        ('span and shared colourbar', 'full', [[2, 1], [1, 1, 1]], {'cbar': True, 'cbar_rows': (0, 1)}),
        ('cell colourbar and legend band', 'half', [[1, 1]], {'cbar_cells': [(0, 1)], 'legend_in': 0.3}),
        ('label band, side band and aspects', 'full', [[1, 1], [1, 1]], {'label_in': 0.4, 'side_in': 0.5, 'aspects': [[1.0, 0.5], [None, 1.0]]}),
    ]
    label: str
    width: str
    rows: List[List[int]]
    kw: Dict[str, object]
    for label, width, rows, kw in configs:
        g: PictureGrid = synthetic_grid(width, rows, **kw)
        ck.close(g.fig.get_figwidth(), page.WIDTHS[width], 1e-9, f'picture_grid ({label}): the figure is the width class wide')
        ck.ok(g.panel_in > 0.0, f'picture_grid ({label}): the panel width is {g.panel_in:.3f} in')
    plain: PictureGrid = synthetic_grid('full', [[1, 1, 1], [1, 1, 1]])
    ck.ok(all(abs(plain.axes[0][k].get_position().x0 - plain.axes[1][k].get_position().x0) <= EDGE_TOL_IN for k in range(3)), 'picture_grid: panels of one column share their left edge')
    spanned: PictureGrid = synthetic_grid('full', [[2, 1], [1, 1, 1]], cbar=True, cbar_rows=(0, 1))
    ck.ok(abs(spanned.axes[0][0].get_position().x0 - spanned.axes[1][0].get_position().x0) <= EDGE_TOL_IN, 'picture_grid: a spanning panel starts on its column')
    ck.ok(abs(spanned.axes[0][1].get_position().x0 - spanned.axes[1][2].get_position().x0) <= EDGE_TOL_IN, 'picture_grid: the panel after a span is on the third column')
    ck.ok(spanned.cbar is not None and spanned.legend_y > 0.0, 'picture_grid: the shared colourbar axes exists and the legend band has a top')
    tall: PictureGrid = picture_grid('half', [[1]] * 4, [['x']] * 4, [0.0] * 4)
    ck.ok(tall.fig.get_size_inches()[1] <= page.MAX_HEIGHT_IN + EDGE_TOL_IN, 'picture_grid: a grid too tall for the page is narrowed to fit')
    box = tall.axes[0][0].get_position()
    ck.ok(abs(box.x0 - (1.0 - box.x1)) * tall.fig.get_size_inches()[0] <= EDGE_TOL_IN, 'picture_grid: the narrowed grid is centred')
    ck.ok(raises_value_error(lambda: picture_grid('half', [[1]] * 4, [['x']] * 4, [3.0] * 4)), 'picture_grid: bands taller than the page raise')
    ck.ok(raises_value_error(lambda: picture_grid('half', [[1, 1]], [['x']], [0.0])), 'picture_grid: titles that do not match the rows raise')
    ck.ok(raises_value_error(lambda: picture_grid('nope', [[1]], [['x']], [0.0])), 'picture_grid: an unknown width raises')
    ck.ok(raises_value_error(lambda: picture_grid('half', [[1]], [['x']], [0.0], title_loc='right')), 'picture_grid: an unknown title_loc raises')
    centred: PictureGrid = picture_grid('half', [[1]], [['x']], [0.0], title_loc='center')
    ck.ok(centred.axes[0][0].get_title(loc='center') == 'x', 'picture_grid: title_loc center puts the title in the centre')
    ck.ok(layout_report(plain.fig) == [], f'layout_report: a synthetic grid has no problem ({layout_report(plain.fig)})')


def style_checks(ck: Checks) -> None:
    fig: Figure
    fig, _ = base_figure()
    ck.ok(style_report(fig) == [], f'style_report: a figure that keeps the rules has no problem ({style_report(fig)})')
    ck.ok(layout_report(fig) == [], f'layout_report: the same figure has no overlap ({layout_report(fig)})')
    check: str
    build: Callable[[], Figure]
    for check, build in VIOLATIONS:
        broken: Figure = build()
        got: Set[str] = named(style_report(broken))
        ck.ok(got == {check}, f'style_report: {build.__name__} is reported as {check} only (got {sorted(got)})')
    signed: Figure
    signed_ax: Axes
    signed, signed_ax = base_figure()
    signed_ax.plot([-1.0, 1.0], [-0.5, 0.5])
    page.percent_axis(signed_ax)
    ck.ok(style_report(signed) == [], f'percent_axis: negative ticks pass every check ({style_report(signed)})')
    minus: Figure
    minus_ax: Axes
    minus, minus_ax = base_figure()
    minus_ax.plot([-1.0, 1.0], [-0.5, 0.5])
    minus_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−')))
    ck.ok(style_report(minus) == [], f'style_report: a formatter that writes the true minus U+2212 (a glyph of DejaVu Sans) passes every check ({style_report(minus)})')
    lost: Figure
    lost_ax: Axes
    lost, lost_ax = base_figure()
    lost_ax.plot([-1.0, 1.0], [-0.5, 0.5])
    lost_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', 'ܐ')))
    ck.ok('glyphs' in named(style_report(lost)), 'style_report: a formatter that writes a character DejaVu Sans has no glyph for is reported as glyphs')
    zero: Figure
    zero_ax: Axes
    zero, zero_ax = base_figure()
    zero_ax.plot([-1.0, 1.0], [-0.001, 0.001])
    page.percent_axis(zero_ax, decimals=0)
    zero_ax.figure.canvas.draw()
    shown: List[str] = [t.get_text() for t in zero_ax.get_yticklabels()]
    ck.ok(all('-0$' not in t and '−0$' not in t for t in shown), f'percent_axis: a tick that rounds to zero reads 0, never -0 ({shown})')
    wide: Figure = page.new_figure('half', page.plot_height(1, 1))[0]
    page.legend_below(wide, [line_handle(f'entry number {k} of a long legend', SAMPLE_COLOURS[0]) for k in range(7)], 7)
    wide.canvas.draw()
    ck.ok(wide.legends[0].get_window_extent().width <= wide.get_figwidth() * wide.dpi, 'legend_below: a legend wider than the figure drops columns until it fits')
    two: Figure = page.new_figure('full', 3.0, 1, 2)[0]
    two.axes[0].set_title('(a) one')
    two.axes[1].set_title('two')
    ck.ok(named(style_report(two)) == {'labels'}, 'style_report: a lettered panel next to an unlettered one is reported as labels only')


def scale_checks(ck: Checks) -> None:
    ck.close(page.scale_bar_length(1000.0), 200.0, 1e-9, 'scale_bar_length: 1000 wide is 200 (2 x 10^2)')
    ck.close(page.scale_bar_length(700.0), 128.0, 1e-9, 'scale_bar_length: 700 wide is 128 (the power of two nearest 140)')
    ck.close(page.scale_bar_length(256.0), 50.0, 1e-9, 'scale_bar_length: 256 wide is 50')
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('half', 2.0)
    ax: Axes = axes[0][0]
    ax.imshow(np.zeros((10, 1000)))
    page.picture(ax)
    page.scale_bar(ax, 1.0, 'px')
    ck.ok(any(t.get_text() == '200 px' for t in ax.texts), f'scale_bar: the label reads 200 px ({[t.get_text() for t in ax.texts]})')
    ck.ok(ax.get_xlim() == (-0.5, 999.5), f'scale_bar: the limits stay ({ax.get_xlim()})')
    other: Axes = page.new_figure('half', 2.0)[1][0][0]
    other.imshow(np.zeros((10, 1000)))
    page.picture(other)
    page.scale_bar(other, 1.0, 'px', length=64.0)
    ck.ok(any(t.get_text() == '64 px' for t in other.texts), f'scale_bar: a given length is the label ({[t.get_text() for t in other.texts]})')


def log_checks(ck: Checks) -> None:
    buf: io.StringIO = io.StringIO()
    with contextlib.redirect_stdout(buf):
        page.log_values('stem_a', {'n': 3, 'median': 0.5})
    ck.ok(buf.getvalue() == 'figure stem_a: n=3; median=0.5\n', f'log_values: the line is {buf.getvalue()!r}')


def full_sample(out: Path) -> Path:
    """A full-width plot of 2 x 2 axes: negative ticks, a log axis, mathtext in labels and legend, one legend under the figure."""
    fig: Figure
    axes: List[List[Axes]]
    fig, axes = page.new_figure('full', page.plot_height(2, 1), 2, 2)
    x: np.ndarray = np.linspace(-2.0, 2.0, 41)
    flat: List[Axes] = [ax for row in axes for ax in row]
    k: int
    for k in range(len(flat)):
        ax: Axes = flat[k]
        if k == 1:
            ax.plot(x, np.exp(x), color=SAMPLE_COLOURS[0], label=r'$f_0 = 8$')
            ax.plot(x, np.exp(0.5 * x), color=SAMPLE_COLOURS[1], marker='^', ms=3.0, ls='', label='aligned')
            ax.set_yscale('log')
        else:
            ax.plot(x, np.sin(x + k) * (1.0 + k), color=SAMPLE_COLOURS[0], label=r'$f_0 = 8$')
            ax.plot(x, np.cos(x + k), color=SAMPLE_COLOURS[1], marker='^', ms=3.0, ls='', label='aligned')
    page.panel_titles(flat, ['shift', 'turn', 'scale', 'imaging'])
    axes[0][0].set_ylabel(r'$\Delta$R@100')
    axes[1][0].set_ylabel(r'$z$')
    axes[1][0].set_xlabel(r'error ($\times$)')
    axes[1][1].set_xlabel('shift (px)')
    handles: List[Line2D]
    labels: List[str]
    handles, labels = flat[0].get_legend_handles_labels()
    page.legend_below(fig, handles, len(handles))
    return figure_check.save_checked(fig, out / 'sample_full_2x2')


def half_sample(out: Path) -> Path:
    """A half-width picture grid: a photo and a map, a colourbar, a scale bar, a legend in the band under the grid."""
    g: PictureGrid = picture_grid('half', [[1, 1]], [['(a) photo', '(b) map']], [0.0], cbar=True, legend_in=0.25)
    n: int = 256
    ramp: np.ndarray = np.linspace(0.0, 1.0, n)
    photo: np.ndarray = np.add.outer(ramp, ramp) / 2.0
    pattern: np.ndarray = np.sin(8.0 * np.pi * np.multiply.outer(ramp, ramp))
    g.axes[0][0].imshow(photo, cmap='gray')
    im: AxesImage = g.axes[0][1].imshow(pattern, cmap='viridis')
    ax: Axes
    for ax in g.axes[0]:
        page.picture(ax)
    page.scale_bar(g.axes[0][0], 1.0, 'px')
    assert g.cbar is not None
    page.colourbar(g.fig, im, g.cbar, 'value')
    g.fig.legend(handles=[line_handle('window', SAMPLE_COLOURS[0]), line_handle('place', SAMPLE_COLOURS[1])], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    return figure_check.save_checked(g.fig, out / 'sample_half_grid')


def samples() -> List[Path]:
    """Writes the two sample figures to `<results>/tests/page/` (the repo's figure format; LOCASCOPE_FIGURE_FORMAT=vector for PDF)."""
    out: Path = TEST_OUT / 'page'
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = [full_sample(out), half_sample(out)]
    p: Path
    for p in written:
        print(f'sample: {p}', flush=True)
    return written


def main() -> int:
    if SAMPLES_FLAG in sys.argv[1:]:
        samples()
        return 0
    ck: Checks = Checks('page')
    width_checks(ck)
    grid_checks(ck)
    style_checks(ck)
    rotation_checks(ck)
    scale_checks(ck)
    log_checks(ck)
    samples()
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
