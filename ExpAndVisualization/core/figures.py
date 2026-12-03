"""The figures of an experiment: they draw per-query frames and the card's tables, they compute no statistic of their own (the means and intervals come from `core.card`)."""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.legend import Legend     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.transforms import Bbox   # noqa: E402

from ExpAndVisualization.core.evalsets.domains import DOMAINS, domain_key   # noqa: E402
from ExpAndVisualization.core.evalsets.geometries import GEOMETRIES, Geometry   # noqa: E402
from ExpAndVisualization.core.registry import register               # noqa: E402

LEGEND_FONT: int = 7
LEGEND_OUTSIDE: Tuple[float, float] = (1.02, 1.0)        # the legend sits right of the axes, anchored at its top-left corner


@dataclass(frozen=True)
class FigureSpec:
    figure: str                          # FIGURES key
    recipe: str                          # NEGATIVES key
    rows: Tuple[str, ...] = ()           # fnmatch patterns on `feature|measure|source`; empty = every row
    points: bool = False                 # scatter_e30: also the per-query points
    stat: str = 'e30'                    # shift: the y of the curve (`e30`: the population e30 at each shift, or `hit30` / `hit100`: the share of the soft positives within the top K)
    by_source: bool = False              # shift: one panel a source (a line a feature)
    x_order: Tuple[str, ...] = ()        # arms_by_source: the sources on the x axis, in this order
    labels: Tuple[Tuple[str, str], ...] = ()          # feature spec -> its short name (set by the experiment's report)
    group_weights: Tuple[Tuple[str, float], ...] = (('hard', 1.0), ('easy', 1.0))      # the population weight of a query of each group (set by the report)
    frame: str = 'query'                 # 'query' | 'twin': the per-query or the per-twin frame it draws
    cells: Tuple[Tuple[str, ...], ...] = ()      # arms_by_source: a grid, a row of the grid per tuple and a cell per feature spec in it (one figure a stratum); empty: one cell of every feature
    evalset: str = ''                    # draw the score files of this evaluation set (read by the report, with `features`) instead of the experiment's own frame; empty: the experiment's
    features: Tuple[str, ...] = ()       # with `evalset`: the feature specs whose score files are read
    tag: str = ''                        # added to the file name of scatter_e30 / shift / confusers, so two specs of one figure kind do not write one file
    select: str = ''                     # confusers: the SELECTIONS key (`core.card.confusion`) of the strata and the way the examples are chosen; '' = the grey-vs-lp rule
    marked: Tuple[str, ...] = ()         # the feature specs that share a property the figure names: arms_by_source grid draws their cell title in MARK_INK, z_plane their marker filled (the others hollow)
    pairs: Tuple[Tuple[str, str], ...] = ()      # gain_by_domain: a row of panels per (WinViT scorer spec, slidewin scorer spec) of one feature
    ylim: Tuple[float, ...] = ()         # gain_by_domain: the y range (low, high) of every panel, so two analyses can pin one range; empty: the data's own, shared by the panels
    panels: Tuple[str, ...] = ()         # tolerance: the panels left to right, each '<axis>@<domain>' (domaingap_analysis/common/tolerance.py AXES); empty for every other figure
    columns: Tuple[Tuple[str, str], ...] = ()     # score_dist: the panels' columns left to right; offset: the lines of every panel; each (recipe, source); `recipe` of the spec is the conclusions'


Figure = Callable[[pd.DataFrame, FigureSpec, Path], Path]
FIGURES: Dict[str, Figure] = {}


def figure(name: str) -> Callable[[Figure], Figure]:
    return register(FIGURES, name)


def feature_label(feature: str, labels: Dict[str, str]) -> str:
    """The short name of a feature spec: its entry of `labels`, else what follows the first colon."""
    return labels.get(feature, feature.partition(':')[2] or feature)


#   H maps the photo onto the WSI: H(photo) is the photo in the WSI's geometry, H⁻¹(x) is a WSI-side image x in the photo's geometry
#: the one extra the label rule has: the photo's raw is the photo turned to the WSI's quarter turn, nothing else (mathtext)
PHOTO_RAW_NOTE: str = r'$^{\mathrm{rot2wsi}}$'

#: the ink of every text (never a series colour), the recessive grey of the axes and the grid, the neutral grey of the e30 = 0 reference
INK: str = '#1a1a1a'
INK_SOFT: str = '#5c5c5c'
GRID: str = '#e3e3e3'
REFERENCE: str = '#8c8c8c'
MISSING_INK: str = '#c00000'          # the text that names what is not drawn
NOTE_FONT_PT: float = 8.0             # the red note under a figure drawn from partial data
NOTE_PAD_PX: int = 12                 # white space above and below the note, px

#: the marks are sized in output pixels (the figures are saved at DPI)
DPI: int = 150
PX: float = 72.0 / DPI                   # one output pixel in points
MARKER_PX: float = 16.0                  # marker diameter (>= 8 px)
RING_PX: float = 2.0                     # the white edge around a marker, so overlapping points stay apart
HOLLOW_EDGE_PT: float = 1.6              # the coloured edge of a hollow marker, points
CURVE_MARKER_PX: float = 12.0           # marker diameter on curves (shift, arms): many points share one line, so smaller than a scatter's population point
CURVE_RING_PX: float = 1.0               # its white edge
CURVE_DODGE_PX: float = 1.2              # level px between the rows of one shift step, so the error bars of overlapping curves stay apart
ERROR_PX: float = 1.5                    # error bar width
ERROR_ALPHA: float = 0.7
CLOUD_PX: float = 3.0                    # a per-query point
CLOUD_ALPHA: float = 0.15
LABELS_MAX: int = 4                      # direct labels on population points
TITLE_CHAR_EM: float = 0.6               # the width of a title's average character in font sizes (a little wide, so a wrapped line stays inside the figure)

#: domain family -> its hue, one table for every figure (validated palette, light surface); the family of a domain is `family_of`
#: (2026-12-04: ood-soft, only-blur, only-colour and imaging have fixed hues, so a figure's colours do not depend on which families appear first; only-blur and only-colour keep the
#: colours the B figures already showed)
FAMILY_HUES: Dict[str, str] = {'wsi': '#257de0', 'photo': '#f47230', 'sim-bench': '#00b894', 'sim-bench-real': '#6a4ce2', 'sim-ad-chroma4': '#008a17', 'sim-ood-heavy': '#ee7fac',
                               'sim-ood-soft': '#8c564b', 'sim-only-blur': '#f2a600', 'sim-only-colour': '#ec4647', 'sim-imaging': '#5a6b7a'}
#: the hues a further family takes, in order of first appearance; they running out raises (fold the figure into small multiples, no new hues)
HUE_RESERVE: Tuple[str, ...] = ('#bcbd22', '#17a2b8')
RAMP_DARKEN: float = 0.20                # the dark step: the hue mixed 20 % towards black
RAMP_LIGHTEN: float = 0.45               # the light step: the hue mixed 45 % towards white

#: the marker shapes a model takes, in order of first appearance (uni2 cls_avg is the first: circle; CoAE xP2 the second: triangle; the third: square)
MARKER_POOL: Tuple[str, ...] = ('o', '^', 's', 'D', 'v', 'P', 'X', '*', '<', '>')


class Assigner:
    """key -> one item of a fixed pool: the seeded keys keep their item, any other key takes the first unused item of the pool; the pool running out raises."""

    def __init__(self, what: str, pool: Tuple[str, ...], seed: Dict[str, str]) -> None:
        self.what: str = what
        self.pool: Tuple[str, ...] = pool
        self.table: Dict[str, str] = dict(seed)

    def of(self, key: str) -> str:
        if key not in self.table:
            unused: List[str] = [p for p in self.pool if p not in self.table.values()]
            if not unused:
                raise ValueError(f'{self.what}: {len(self.pool)} are all taken, none left for {key!r}; narrow FigureSpec.rows')
            self.table[key] = unused[0]
        return self.table[key]


MARKERS: Assigner = Assigner('marker shapes', MARKER_POOL, {})
HUES: Assigner = Assigner('family hues', HUE_RESERVE, FAMILY_HUES)


def family_of(domain: str) -> str:
    """The colour family of a domain: `photo-rt` is photo, `swap-<X>a<Y>p` is the family of its phase source Y, a draw `#<j>` is its simulator, any other domain is its own family."""
    base: str = domain.partition('#')[0]
    key: Optional[str] = domain_key(base)
    return base if key is None else DOMAINS[key].colour_family(base)


def mix(hue: str, target: int, amount: float) -> str:
    """`hue` (#rrggbb) moved `amount` of the way to the grey level `target` (0 black, 255 white), per channel."""
    rgb: List[int] = [int(hue[i:i + 2], 16) for i in (1, 3, 5)]
    out: List[int] = [round(c + (target - c) * amount) for c in rgb]
    return '#' + ''.join(f'{c:02x}' for c in out)


def ramp(hue: str) -> Tuple[str, str, str]:
    """The three lightness steps of a hue: dark, the hue itself, light."""
    return mix(hue, 0, RAMP_DARKEN), hue, mix(hue, 255, RAMP_LIGHTEN)


def step_of(geometry: str) -> int:
    """The ramp step of a geometry; a `*` perturbation is the step after its base (the lightest step is the last)."""
    head: str
    star: str
    head, star, _ = geometry.partition('*')
    g: Optional[Geometry] = GEOMETRIES.get(head)
    if g is None or g.step is None:
        raise ValueError(f'geometry {geometry!r}: the geometries with a colour step are {tuple(k for k, v in GEOMETRIES.items() if v.step is not None)}')
    return min(g.step + (1 if star else 0), 2)


def source_colour(source: str) -> str:
    """The colour of a source `<domain>:<geometry>`: the hue of the domain's family, the lightness of the geometry."""
    domain: str
    geometry: str
    domain, _, geometry = source.partition(':')
    return ramp(HUES.of(family_of(domain)))[step_of(geometry)]


def domain_label(domain: str) -> str:
    """The name of a domain in a label: the one its domain class gives (`Domain.label`: `wsi` is WSI, `sim-ad-chroma4` is `sim lab + mild`); a name no domain is registered for stays as it is."""
    key: Optional[str] = domain_key(domain)
    return domain if key is None else DOMAINS[key].label(domain)


def source_label(source: str) -> str:
    """The legend name of a source `<domain>:<geometry>` (`Geometry.label`): raw -> raw <domain> (the photo's with its rot2wsi superscript), invH -> H⁻¹(<domain>),
    H -> H(<domain>), invH-H -> H(H⁻¹(<domain>))."""
    domain: str
    geometry: str
    domain, _, geometry = source.partition(':')
    if not geometry:                      # a twin group is named by its geometry alone (`raw`, `H`)
        return source
    head: str
    star: str
    tail: str
    head, star, tail = geometry.partition('*')
    g: Optional[Geometry] = GEOMETRIES.get(head)
    label: str = (g.label if g is not None and g.label else f'{head}({{}})').format(domain_label(domain)) + star + tail
    return label + PHOTO_RAW_NOTE if domain == 'photo' and geometry == 'raw' else label


def feature_of(rid: str) -> str:
    return rid.partition('|')[0]


def source_of(rid: str) -> str:
    return rid.rpartition('|')[2]


def style_axes(ax: plt.Axes) -> None:
    """Recessive frame: a light grid under the marks, soft spines and ticks, the text in the neutral ink."""
    ax.grid(True, color=GRID, lw=0.6)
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


def wrapped_suptitle(fig: plt.Figure, text: str, fontsize: float) -> None:
    """The figure's title, wrapped to the figure's own width and standing on its top edge: further lines grow upwards (saved with `bbox_inches='tight'`), never down onto the
    panels' titles."""
    chars: int = int(fig.get_figwidth() * 72.0 / (fontsize * TITLE_CHAR_EM))
    fig.suptitle(textwrap.fill(text, chars, break_long_words=False, break_on_hyphens=False), y=1.0, va='bottom', fontsize=fontsize, color=INK)


def mark(ax: plt.Axes, x: float, y: float, marker: str, colour: str, xerr: Tuple[float, float] | None = None, yerr: Tuple[float, float] | None = None, capsize: float = 0.0,
         size: float = MARKER_PX, ring: float = RING_PX, filled: bool = True) -> None:
    """One population point: a marker with a white ring (overlapping points stay apart) over its error bars (`xerr` / `yerr` are the lower and upper distances), both in `colour`;
    `size` / `ring` in output px (curves use the smaller CURVE_MARKER_PX: many points on one line). Not `filled`: the hollow marker (`marker_style`)."""
    ax.errorbar([x], [y], xerr=None if xerr is None else [[xerr[0]], [xerr[1]]], yerr=None if yerr is None else [[yerr[0]], [yerr[1]]], fmt='none', ecolor=colour,
                elinewidth=ERROR_PX * PX, alpha=ERROR_ALPHA, capsize=capsize, zorder=2)
    ax.plot([x], [y], marker=marker, ls='', markersize=size * PX, zorder=3, **marker_style(colour, filled, ring))


def marker_style(colour: str, filled: bool, ring: float = RING_PX) -> Dict[str, Any]:
    """The face and edge of a marker, on the plot and in a legend: filled = `colour` with a white ring (`ring` output px), hollow = a white face with a `colour` edge."""
    if filled:
        return {'markerfacecolor': colour, 'markeredgecolor': 'white', 'markeredgewidth': ring * PX}
    return {'markerfacecolor': 'white', 'markeredgecolor': colour, 'markeredgewidth': HOLLOW_EDGE_PT}


def direct_labels(fig: plt.Figure, ax: plt.Axes, points: List[Tuple[float, float, str]]) -> None:
    """Names at most LABELS_MAX population points (the farthest from the x = y diagonal first), each only if its text hits no earlier label and no point of the figure."""
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    centres: np.ndarray = ax.transData.transform(np.array([(x, y) for x, y, _ in points]))
    pad: float = MARKER_PX / 2 * fig.dpi / DPI
    placed: List[Bbox] = []
    x: float
    y: float
    text: str
    for x, y, text in sorted(points, key=lambda p: abs(p[0] - p[1]), reverse=True)[:LABELS_MAX]:
        note: Any = ax.annotate(text, (x, y), xytext=(8, 6), textcoords='offset points', fontsize=LEGEND_FONT, color=INK_SOFT, zorder=4)
        box: Bbox = note.get_window_extent(renderer).padded(pad)
        if any(box.overlaps(b) for b in placed) or any(box.contains(cx, cy) for cx, cy in centres):
            note.remove()
        else:
            placed.append(box)


def flush_headers(leg: Legend, headers: List[str]) -> None:
    """Turns the legend entries whose label is in `headers` into group headers: bold ink, and the handle column collapsed (handle width and handle-text gap zero) so the text starts
    at the left edge where the member rows' markers start, which leaves the members visibly indented below it. A header is a handle-less entry, so by default its text would start
    after the handle column like every entry, further right than its members. The legend box is columns (VPacker) of entries; each entry is an HPacker of
    [handle DrawingArea, TextArea]."""
    rows: List[Any] = [entry for column in leg._legend_handle_box.get_children() for entry in column.get_children()]
    row: Any
    for row in rows:
        handle: Any
        text: Any
        handle, text = row.get_children()
        if text.get_text() in headers:
            handle.width = 0.0
            row.sep = 0.0
            text._text.set_fontweight('bold')
            text._text.set_color(INK)


def legends(ax: plt.Axes, features: List[str], sources: List[str], labels: Dict[str, str], reference: str = '') -> None:
    """Two legends right of the axes: the shapes (model) on top, the colours (query domain) below, the ramp steps grouped under their family; `reference` (when given) is the
    neutral dashed line of the figure (e30 = 0) and its meaning."""
    shapes: List[Line2D] = [Line2D([], [], marker=MARKERS.of(f), color=INK_SOFT, ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=feature_label(f, labels)) for f in features]
    families: Dict[str, List[str]] = {}
    s: str
    for s in sources:
        families.setdefault(family_of(s.partition(':')[0]), []).append(s)
    hues: List[Line2D] = []
    family: str
    members: List[str]
    for family, members in families.items():
        hues.append(Line2D([], [], ls='', label=domain_label(family)))
        for s in sorted(dict.fromkeys(members), key=lambda m: (step_of(m.partition(':')[2]), m)):
            hues.append(Line2D([], [], marker='o', color=source_colour(s), ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=source_label(s)))
    if reference:
        hues.append(Line2D([], [], color=REFERENCE, ls='--', lw=1.0, label=reference))
    first: Legend = ax.legend(handles=shapes, title='model (shape)', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0)
    ax.add_artist(first)
    second: Legend = ax.legend(handles=hues, title='query domain (colour: family = hue, geometry = lightness)', fontsize=LEGEND_FONT, title_fontsize=LEGEND_FONT, bbox_to_anchor=(LEGEND_OUTSIDE[0], 0.0),
                               loc='lower left', borderaxespad=0.0)
    leg: Legend
    for leg in (first, second):
        plt.setp(leg.get_texts(), color=INK)
        plt.setp(leg.get_title(), color=INK)
    flush_headers(second, [domain_label(fam) for fam in families])


def append_note(path: Path, lines: Sequence[str]) -> None:
    """Appends a white strip with `lines` in MISSING_INK under the saved PNG `path` (rewrites it). The image above the strip keeps every pixel (`figimage`, no resampling);
    nothing is done when `lines` is empty."""
    if not lines:
        return
    img: np.ndarray = np.round(plt.imread(path) * 255.0).astype(np.uint8)      # H x W x (3|4); bytes, so that figimage copies them as they are
    h: int = img.shape[0]
    w: int = img.shape[1]
    font_px: float = NOTE_FONT_PT * DPI / 72.0
    chars: int = max(20, int(w / (font_px * TITLE_CHAR_EM)))
    text: str = '\n'.join(textwrap.fill(line, chars, break_long_words=False, break_on_hyphens=False) for line in lines)
    n_lines: int = text.count('\n') + 1
    strip: int = int(round(n_lines * font_px * 1.35)) + 2 * NOTE_PAD_PX
    # + 0.5 px: the canvas truncates inches x DPI to whole pixels, which must not lose a column or a row to the float rounding
    fig: plt.Figure = plt.figure(figsize=((w + 0.5) / DPI, (h + strip + 0.5) / DPI), dpi=DPI, facecolor='white')
    fig.figimage(img, xo=0, yo=strip, origin='upper')                           # the old figure on top, unchanged
    fig.text(NOTE_PAD_PX / w, (strip - NOTE_PAD_PX) / (h + strip), text, ha='left', va='top', fontsize=NOTE_FONT_PT, color=MISSING_INK)
    fig.savefig(path, dpi=DPI)                                                  # no bbox_inches: the size is exactly w x (h + strip)
    plt.close(fig)
