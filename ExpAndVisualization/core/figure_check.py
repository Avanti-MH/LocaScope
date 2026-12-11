"""The checks every ExpAndVisualization figure passes before it is saved, and the one place an ExpVis figure is saved.

A check takes the drawn `Figure` and lists its problems (an empty list: all is well). The checks are a registry (`CHECKS`): the rules of `core.page` as code, and the layout
check (no two texts or axes over each other). They print, they do not stop the save: a batch of figures is accepted when its log has no `figure-check: <name>: ` problem line.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from locascope.core.FigureFile import save_figure

from ExpAndVisualization.core.page import FONT_PT, MAX_HEIGHT_IN, PANELS, SMALL_PT, WIDTHS
from ExpAndVisualization.core.registry import register

Check = Callable[[Figure], List[str]]
#: check name -> the check; each lists the problems of one drawn figure
CHECKS: Dict[str, Check] = {}
#: words a figure never carries (whole words, any case): they judge instead of name a condition
FORBIDDEN_WORDS: Tuple[str, ...] = ('ceiling', 'conclusion', 'better', 'worse', 'harm', 'fooled', 'complementary', 'costs nothing', 'unconfirmed', 'report only',
                                    'evaluation only', 'chance')
TITLE_WORDS: int = 4                             # a panel title's words after its letter
TITLE_CHARS: int = 28                            # and its characters
LEGEND_WORDS: int = 3                            # a legend entry's words
LEGEND_CHARS: int = 24                           # and its characters
LEGEND_TITLE_WORDS: int = 2                      # a legend title's words
OVERLAP_PX: float = 1.0                          # two boxes overlap when they share more than this many pixels in both directions
MAX_PROBLEMS: int = 20                           # the problems printed for one figure
WIDTH_TOL_IN: float = 0.005                      # how far a figure's width may be from a width class
SIZE_TOL_PT: float = 1e-6                        # how far a font size may be from FONT_PT or SMALL_PT
OVERLAP_CHECK: str = 'overlap'                   # the layout check, run after the style checks
MATHTEXT: 're.Pattern[str]' = re.compile(r'\$[^$]*\$')
LETTERED: 're.Pattern[str]' = re.compile(r'^\(([a-z])\) ')
DECIMAL: 're.Pattern[str]' = re.compile(r'\d\.\d')
NORMAL_WEIGHTS: Tuple[Any, ...] = ('normal', 'regular', 400)


def in_view(ax: Axes, x: float, y: float) -> bool:
    """Whether the data point (x, y) lies inside the axes' current limits: a label outside them is not drawn."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    return bool(x0 <= x <= x1 and y0 <= y <= y1)


def _texts(fig: Figure) -> List[Tuple[str, Text]]:
    """Every visible, non-empty text artist of `fig` (titles, suptitle, axis labels, tick labels in view, legends, texts), named by kind and content."""
    fig.canvas.draw()                                  # formatter tick labels and legend places exist only after a draw
    found: List[Tuple[str, Text]] = []

    def add(kind: str, t: Text) -> None:
        if t.get_visible() and t.get_text().strip():
            found.append((f'{kind} "{t.get_text().strip()[:28]}"', t))

    t: Text
    for t in fig.texts:
        add('figure text', t)
    for leg in fig.legends:
        for t in leg.get_texts():
            add('legend text', t)
    axes: List[Axes] = [a for a in fig.axes if a.get_visible()]
    a: Axes
    for a in axes + [c for a in axes for c in a.child_axes]:
        add('title', a.title)
        add('x label', a.xaxis.label)
        add('y label', a.yaxis.label)
        for axis in (a.xaxis, a.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps: float = 1e-9 * max(1.0, abs(hi - lo))
            tick_labels: List[Text] = list(axis.get_majorticklabels())              # updates the labels from the formatter
            locs: Any = axis.get_majorticklocs()
            for loc, label in zip(locs, tick_labels):
                if lo - eps <= loc <= hi + eps:
                    add('tick label', label)
        if a.get_legend() is not None:
            for t in a.get_legend().get_texts():
                add('legend text', t)
        for t in a.texts:
            add('text', t)
    return found


def _overlap(a: Bbox, b: Bbox) -> bool:
    return bool(min(a.x1, b.x1) - max(a.x0, b.x0) > OVERLAP_PX and min(a.y1, b.y1) - max(a.y0, b.y0) > OVERLAP_PX)


def _corners(t: Text, renderer: Any) -> np.ndarray:
    """The four corners (display pixels) of the rectangle a text really covers: its unrotated box turned by its rotation about the centre of the box `get_window_extent` returns
    (that box is the axis-aligned box of the turned rectangle, so they share a centre)."""
    turned: Bbox = t.get_window_extent(renderer)
    angle: float = float(t.get_rotation())
    t.set_rotation(0.0)
    flat: Bbox = t.get_window_extent(renderer)
    t.set_rotation(angle)
    cx: float = 0.5 * (turned.x0 + turned.x1)
    cy: float = 0.5 * (turned.y0 + turned.y1)
    half: np.ndarray = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * np.array([0.5 * flat.width, 0.5 * flat.height])
    rad: float = math.radians(angle)
    rot: np.ndarray = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    return half @ rot.T + np.array([cx, cy])


def _polygons_overlap(p: np.ndarray, q: np.ndarray) -> bool:
    """Whether two convex quadrilaterals share more than OVERLAP_PX pixels along every edge normal of both (the separating-axis test; for two upright boxes it is `_overlap`)."""
    poly: np.ndarray
    for poly in (p, q):
        k: int
        for k in range(2):
            edge: np.ndarray = poly[k + 1] - poly[k]
            axis: np.ndarray = np.array([-edge[1], edge[0]]) / float(np.hypot(edge[0], edge[1]))
            a: np.ndarray = p @ axis
            b: np.ndarray = q @ axis
            if min(a.max(), b.max()) - max(a.min(), b.min()) <= OVERLAP_PX:
                return False
    return True


def _titles(fig: Figure) -> List[Tuple[int, str]]:
    """(index in fig.axes, title) of every visible axes title, left, centre or right, that is not empty."""
    found: List[Tuple[int, str]] = []
    i: int
    a: Axes
    for i, a in enumerate(fig.axes):
        if not a.get_visible():
            continue
        loc: str
        for loc in ('left', 'center', 'right'):
            text: str = a.get_title(loc=loc).strip()
            if text:
                found.append((i, text))
    return found


def _words(text: str) -> int:
    """The words of `text`: the whitespace-separated tokens that hold a letter or a digit."""
    return sum(1 for tok in text.split() if re.search(r'[A-Za-z0-9]', tok))


@register(CHECKS, OVERLAP_CHECK)
def layout_report(fig: Figure) -> List[str]:
    """Draws `fig` and lists what is wrong with its layout: two text artists whose boxes overlap, a text outside the figure, a text anchored in data
    coordinates outside its axes (and not clipped), and two axes that overlap (colorbars and child axes count as axes). An empty list: all is well."""
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    problems: List[str] = []
    named: List[Tuple[str, Text]] = _texts(fig)
    boxes: List[Bbox] = [t.get_window_extent(renderer) for _, t in named]
    fb: Bbox = fig.bbox
    corners: List[Optional[np.ndarray]] = [None] * len(named)       # the turned rectangle of a text, made when a pair of boxes meet
    i: int
    j: int
    for i in range(len(named)):
        b: Bbox = boxes[i]
        if b.x0 < fb.x0 - OVERLAP_PX or b.x1 > fb.x1 + OVERLAP_PX or b.y0 < fb.y0 - OVERLAP_PX or b.y1 > fb.y1 + OVERLAP_PX:
            problems.append(f'{named[i][0]} is outside the figure')
        for j in range(i + 1, len(named)):
            if not _overlap(b, boxes[j]):
                continue
            for k in (i, j):
                if corners[k] is None:
                    corners[k] = _corners(named[k][1], renderer)
            if _polygons_overlap(corners[i], corners[j]):               # type: ignore[arg-type]
                problems.append(f'{named[i][0]} overlaps {named[j][0]}')
    ax: Axes
    for ax in [a for a in fig.axes if a.get_visible()]:
        t: Text
        for t in ax.texts:
            if t.get_clip_on() or not t.get_visible() or not t.get_transform().contains_branch(ax.transData):
                continue
            pos: Tuple[float, float] = t.get_position()
            if not in_view(ax, float(pos[0]), float(pos[1])):
                problems.append(f'text "{t.get_text().strip()[:28]}" is anchored outside its axes')
    axes: List[Axes] = [a for a in fig.axes if a.get_visible()]
    ext: List[Bbox] = [a.get_window_extent(renderer) for a in axes]
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            if _overlap(ext[i], ext[j]):
                problems.append(f'axes {i} overlaps axes {j}')
    return problems


@register(CHECKS, 'page')
def page_report(fig: Figure) -> List[str]:
    """The figure's width is a width class of `core.page` and it is not taller than a page allows."""
    problems: List[str] = []
    if not any(abs(fig.get_figwidth() - w) <= WIDTH_TOL_IN for w in WIDTHS.values()):
        problems.append(f'width {fig.get_figwidth():.3f} in is none of {WIDTHS}')
    if fig.get_figheight() > MAX_HEIGHT_IN:
        problems.append(f'height {fig.get_figheight():.2f} in is over {MAX_HEIGHT_IN:.2f} in')
    return problems


@register(CHECKS, 'suptitle')
def suptitle_report(fig: Figure) -> List[str]:
    """A figure has no title over it."""
    return [f'suptitle "{fig.get_suptitle()[:28]}"'] if fig.get_suptitle() else []


@register(CHECKS, 'fonts')
def fonts_report(fig: Figure) -> List[str]:
    """Every visible text is FONT_PT or SMALL_PT and not bold."""
    problems: List[str] = []
    name: str
    t: Text
    for name, t in _texts(fig):
        size: float = float(t.get_fontsize())
        if abs(size - FONT_PT) > SIZE_TOL_PT and abs(size - SMALL_PT) > SIZE_TOL_PT:
            problems.append(f'{name} is {size:g} pt, not {FONT_PT:g} or {SMALL_PT:g}')
        if t.get_fontweight() not in NORMAL_WEIGHTS:
            problems.append(f'{name} is {t.get_fontweight()}, not normal')
    return problems


#: (font file, character) -> whether the font has a glyph for it
GLYPH_ASKED: Dict[Tuple[str, str], bool] = {}


def _has_glyph(path: str, ch: str) -> bool:
    """Whether the font file `path` has a glyph for `ch` (the char index text layout itself asks; 0 = no glyph), asked once per character."""
    key: Tuple[str, str] = (path, ch)
    if key not in GLYPH_ASKED:
        font: FT2Font = font_manager.get_font(path)
        GLYPH_ASKED[key] = font.get_char_index(ord(ch)) != 0
    return GLYPH_ASKED[key]


@register(CHECKS, 'glyphs')
def glyphs_report(fig: Figure) -> List[str]:
    """Outside `$...$` every visible character is a glyph of the text's own font (a missing one is drawn as a box or another mark)."""
    problems: List[str] = []
    name: str
    t: Text
    for name, t in _texts(fig):
        path: str = font_manager.findfont(t.get_fontproperties())
        lost: List[str] = sorted({ch for ch in MATHTEXT.sub('', t.get_text()) if not ch.isspace() and not _has_glyph(path, ch)})
        if lost:
            problems.append(f'{name} has no glyph for {"".join(lost)!r} in its font')
    return problems


@register(CHECKS, 'words')
def words_report(fig: Figure) -> List[str]:
    """No text holds a judging word of FORBIDDEN_WORDS."""
    problems: List[str] = []
    name: str
    t: Text
    for name, t in _texts(fig):
        low: str = t.get_text().lower()
        word: str
        for word in FORBIDDEN_WORDS:
            if re.search(rf'\b{re.escape(word)}\b', low):
                problems.append(f'{name} holds "{word}"')
    return problems


@register(CHECKS, 'titles')
def titles_report(fig: Figure) -> List[str]:
    """A panel title, after its letter, is one line of at most TITLE_WORDS words and TITLE_CHARS characters and holds no measured decimal."""
    problems: List[str] = []
    i: int
    text: str
    for i, text in _titles(fig):
        body: str = LETTERED.sub('', text)
        if '\n' in body:
            problems.append(f'title "{body[:28]}" has more than one line')
        if _words(body) > TITLE_WORDS or len(body) > TITLE_CHARS:
            problems.append(f'title "{body[:28]}" is over {TITLE_WORDS} words or {TITLE_CHARS} characters')
        if DECIMAL.search(body):
            problems.append(f'title "{body[:28]}" holds a decimal number')
    return problems


@register(CHECKS, 'labels')
def labels_report(fig: Figure) -> List[str]:
    """Panel letters run a, b, c ... in the order of the axes without a gap, and when one title has a letter every titled panel has one."""
    problems: List[str] = []
    titles: List[Tuple[int, str]] = _titles(fig)
    letters: List[str] = [m.group(1) for _, t in titles for m in [LETTERED.match(t)] if m is not None]
    if not letters:
        return problems
    if len(letters) != len(titles):
        problems.append(f'{len(titles) - len(letters)} of {len(titles)} titled panels have no letter')
    expected: List[str] = [chr(ord('a') + k) for k in range(len(letters))]
    if letters != expected:
        problems.append(f'letters {letters} are not {expected}')
    return problems


def _legends(fig: Figure) -> List[Tuple[str, Legend, Optional[Axes]]]:
    """Every legend of `fig` with a name and the axes it belongs to (None for the figure's)."""
    found: List[Tuple[str, Legend, Optional[Axes]]] = [('figure legend', leg, None) for leg in fig.legends]
    a: Axes
    for a in fig.axes:
        if a.get_legend() is not None:
            found.append(('axes legend', a.get_legend(), a))
    return found


@register(CHECKS, 'legend')
def legend_report(fig: Figure) -> List[str]:
    """A legend has no frame, entries of at most LEGEND_WORDS words and LEGEND_CHARS characters, a title of at most LEGEND_TITLE_WORDS words, and (an axes' legend) lies off its axes."""
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    problems: List[str] = []
    name: str
    leg: Legend
    ax: Optional[Axes]
    for name, leg, ax in _legends(fig):
        if leg.get_frame_on():
            problems.append(f'{name} has a frame')
        t: Text
        for t in leg.get_texts():
            text: str = t.get_text().strip()
            if _words(text) > LEGEND_WORDS or len(text) > LEGEND_CHARS:
                problems.append(f'{name} entry "{text[:28]}" is over {LEGEND_WORDS} words or {LEGEND_CHARS} characters')
        title: str = leg.get_title().get_text().strip()
        if _words(title) > LEGEND_TITLE_WORDS:
            problems.append(f'{name} title "{title[:28]}" is over {LEGEND_TITLE_WORDS} words')
        if ax is not None and _overlap(leg.get_window_extent(renderer), ax.get_window_extent(renderer)):
            problems.append(f'{name} lies over its axes')
        box: Bbox = leg.get_window_extent(renderer)
        if box.x0 < fig.bbox.x0 - OVERLAP_PX or box.x1 > fig.bbox.x1 + OVERLAP_PX or box.y0 < fig.bbox.y0 - OVERLAP_PX or box.y1 > fig.bbox.y1 + OVERLAP_PX:
            problems.append(f'{name} runs outside the figure')
    return problems


@register(CHECKS, 'pictures')
def pictures_report(fig: Figure) -> List[str]:
    """A panel that draws an image is declared a picture or a function image, and a picture has no ticks and no axis labels."""
    problems: List[str] = []
    i: int
    a: Axes
    for i, a in enumerate(fig.axes):
        if a.images and a not in PANELS:
            problems.append(f'axes {i} draws an image and is neither a picture nor a function image')
        if PANELS.get(a) == 'picture' and (len(a.get_xticks()) or len(a.get_yticks()) or a.get_xlabel() or a.get_ylabel()):
            problems.append(f'picture axes {i} has ticks or an axis label')
    return problems


def style_report(fig: Figure) -> List[str]:
    """The problems of every check but the layout check, each prefixed by its check's name."""
    fig.canvas.draw()
    problems: List[str] = []
    name: str
    check: Check
    for name, check in CHECKS.items():
        if name != OVERLAP_CHECK:
            problems.extend(f'{name}: {p}' for p in check(fig))
    return problems


def check_figure(fig: Figure, name: str) -> None:
    """Prints `figure-check: <name> ok (<w> x <h> in)` or one `figure-check: <name>: <check>: <problem>` line a problem (the first MAX_PROBLEMS)."""
    problems: List[str] = style_report(fig) + [f'{OVERLAP_CHECK}: {p}' for p in CHECKS[OVERLAP_CHECK](fig)]
    if not problems:
        print(f'figure-check: {name} ok ({fig.get_figwidth():.2f} x {fig.get_figheight():.2f} in)', flush=True)
    p: str
    for p in problems[:MAX_PROBLEMS]:
        print(f'figure-check: {name}: {p}', flush=True)
    if len(problems) > MAX_PROBLEMS:
        print(f'figure-check: {name}: ... and {len(problems) - MAX_PROBLEMS} more', flush=True)


def save_checked(fig: Figure, stem: Path, note: Sequence[str] = ()) -> Path:
    """`save_figure` in the page box, after the checks of the figure are printed."""
    check_figure(fig, stem.name)
    return save_figure(fig, stem, note, box='page')
