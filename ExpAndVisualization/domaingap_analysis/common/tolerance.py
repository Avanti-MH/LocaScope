"""The tolerance curves of C2 (C2 sim on the simulations, C2 photo on the real photos): how fast each signal of one band (8 + 24) and uni2 lose the place as an error is added to the aligned
query. One module for both: the error axes (`AXES`), the panels, the query sources, the tables, the verdicts and the figure `tolerance` (registered here); the two experiments differ
only in their panels. The verdict rules were written 2026-12-03, before any C2 number, after the numbers of C3 and of the scratch run ExpPhaseSeparation. Their score files are in
a score space of their own (`SPACE`, `paths.score_root`): these sources never go into the shared files of the set."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.legend import Legend     # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from ExpAndVisualization.core.card.tables import TableSpec, contrast_label, lookup                              # noqa: E402
from ExpAndVisualization.core.evalsets.domains import IMAGING_LEVELS                                            # noqa: E402
from ExpAndVisualization.core.evalsets.queries import back_source, grid_source                                  # noqa: E402
from ExpAndVisualization.core.experiment import Experiment                                                      # noqa: E402
from ExpAndVisualization.core.figures import (CURVE_MARKER_PX, CURVE_RING_PX, DPI, INK, INK_SOFT, LEGEND_FONT, LEGEND_OUTSIDE, MARKER_PX, PX, REFERENCE, FigureSpec,   # noqa: E402
                                              domain_label, feature_label, figure, flush_headers, mark, style_axes, wrapped_suptitle)
from ExpAndVisualization.core.registry import register                                                          # noqa: E402
from ExpAndVisualization.core.slides.photos import SCALES, TURNS                                                # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir                                     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.figures import long_rows                                     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.outside import PHOTO_MARKER, PHOTO_PX, ink_of, red_lines     # noqa: E402
from ExpAndVisualization.domaingap_analysis.common.signals import KNOWN, P_GROUP, PHASE_SIGNALS, REAL, STRATA, row_of          # noqa: E402

SPACE: str = 'tolerance'                      # the score space (paths.score_root): these sources never go into the shared tile256 files
EVALSET: str = 'tile256'
LP: str = 'sig:lp-8+24'
SIGNALS: Tuple[str, ...] = ('sig:grey', 'sig:bp-8+24', 'sig:mono-8+24', 'sig:poc-8+24', LP, 'fm:uni2-cls_avg')   # drawn in this order, one colour each (ink_of)
OTHERS: Tuple[str, ...] = tuple(f for f in SIGNALS if f != LP)
REPORT_ONLY: Tuple[str, ...] = PHASE_SIGNALS + (P_GROUP,)                   # drawn and tabled, never in a verdict (OTHERS is the verdicts' set)
LINES: Tuple[str, ...] = SIGNALS[:-1] + REPORT_ONLY + SIGNALS[-1:]          # the lines in drawing order: the signals, pc, bp1-8-wimg, the P group, uni2 last (as C3's R100_ORDER)
SCALE_VALUES: Tuple[float, ...] = (0.80, 0.89, 0.95, 1.00, 1.05, 1.12, 1.25)
TURN_VALUES: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0)
IMAGING_VALUES: Tuple[float, ...] = (0.0,) + tuple(float(k) for k in IMAGING_LEVELS)
IMAGING_BASE: str = 'wsi'
SIM_NAME: str = 'C2_tolerance_sim'
PHOTO_NAME: str = 'C2_tolerance_photo'
SIM_PANELS: Tuple[str, ...] = ('scale@sim-ad-chroma4', 'turn@sim-ad-chroma4', 'imaging@wsi')
PHOTO_PANELS: Tuple[str, ...] = ('scale@photo', 'turn@photo')
DODGE: float = 0.008                          # x dodge between the lines, a share of the panel's x span

if not {v for v in SCALE_VALUES if v != 1.0} <= set(SCALES):
    raise ValueError(f'tolerance: the scale values {SCALE_VALUES} are not all in photos.SCALES {SCALES}')
if not {int(v) for v in TURN_VALUES if v} <= set(TURNS):
    raise ValueError(f'tolerance: the turn values {TURN_VALUES} are not all in photos.TURNS {TURNS}')


# ----------------------------------------------------------------------------------------------------------------------------------
# the error axes and the panels
# ----------------------------------------------------------------------------------------------------------------------------------

def scale_source(domain: str, f: float) -> str:
    """The aligned query of `domain` magnified by f."""
    return back_source(domain) if f == 1.0 else f'{back_source(domain)}*s{f:.2f}'


def turn_source(domain: str, d: float) -> str:
    """The aligned query of `domain` turned d degrees more."""
    return back_source(domain) if d == 0.0 else f'{back_source(domain)}*r{int(d)}'


def imaging_source(domain: str, k: float) -> str:
    """The WSI image at imaging level k (`sim-imaging-x<k>`), aligned; k = 0 is the WSI itself."""
    if domain != IMAGING_BASE:
        raise ValueError(f'the imaging axis is on {IMAGING_BASE!r} only, not {domain!r}')
    return back_source(domain) if k == 0.0 else back_source(f'sim-imaging-x{int(k)}')


@dataclass(frozen=True)
class Axis:
    key: str                                            # 'scale' | 'turn' | 'imaging'
    title: str                                          # the panel title head
    xlabel: str
    values: Tuple[float, ...]                           # the error values; `zero` is the aligned query
    zero: float
    x: Callable[[float], float]                         # value -> the x drawn
    source: Callable[[str, float], str]                 # (domain, value) -> the query source
    raw_x: Optional[Callable[[pd.DataFrame], float]]    # queries (s, phi) -> where grid_source(domain) sits on this axis; None = no raw point


AXES: Dict[str, Axis] = {}
register(AXES, 'scale')(Axis('scale', 'scale error', 'scale error (%): the aligned query magnified by f', SCALE_VALUES, 1.0, lambda f: 100.0 * (f - 1.0), scale_source,
                             lambda q: float(np.median(100.0 * (1.0 / q['s'].to_numpy() - 1.0)))))
register(AXES, 'turn')(Axis('turn', 'turn error', 'turn error (degrees)', TURN_VALUES, 0.0, lambda d: d, turn_source,
                            lambda q: float(np.median(np.abs(q['phi'].to_numpy())))))
register(AXES, 'imaging')(Axis('imaging', 'imaging strength (blur + colour + noise)', 'imaging strength (1 = lab + strong)', IMAGING_VALUES, 0.0, lambda k: k / 3.0,
                               imaging_source, None))


def parse_panel(panel: str) -> Tuple[Axis, str]:
    """'<axis>@<domain>' -> (the axis, the domain)."""
    key: str
    domain: str
    key, _, domain = panel.partition('@')
    if key not in AXES or not domain:
        raise ValueError(f'panel {panel!r}: it is <axis>@<domain>, the axes are {tuple(AXES)}')
    return AXES[key], domain


def panel_points(panel: str) -> List[Tuple[float, float, str]]:
    """(value, x, source) of every value of the panel's axis, in value order."""
    axis: Axis
    domain: str
    axis, domain = parse_panel(panel)
    return [(v, axis.x(v), axis.source(domain, v)) for v in axis.values]


def errored(panel: str) -> List[str]:
    """The sources of the panel's values other than zero."""
    zero: float = parse_panel(panel)[0].zero
    return [src for value, _, src in panel_points(panel) if value != zero]


def raw_source(panel: str) -> Optional[str]:
    """The source of the panel's raw point (the domain's own scale and turn), None where the axis has none."""
    axis: Axis
    domain: str
    axis, domain = parse_panel(panel)
    return None if axis.raw_x is None else grid_source(domain)


def experiment_sources(panels: Tuple[str, ...]) -> Tuple[str, ...]:
    """Every panel point's source, then each raw source, once each."""
    points: List[str] = [src for p in panels for _, _, src in panel_points(p)]
    raws: List[str] = [r for r in (raw_source(p) for p in panels) if r is not None]
    return tuple(dict.fromkeys(points + raws))


# ----------------------------------------------------------------------------------------------------------------------------------
# the tables
# ----------------------------------------------------------------------------------------------------------------------------------

def contrast_spec(panel: str, other: str) -> TableSpec:
    """lp-8+24 minus `other`, averaged over the panel's error values other than zero, per query (the panel's one test): signs +1/n on lp's rows, -1/n on the other's."""
    srcs: List[str] = errored(panel)
    n: int = len(srcs)
    return TableSpec('contrast', REAL, pair=tuple(row_of(LP, s) for s in srcs) + tuple(row_of(other, s) for s in srcs),
                     signs=(1.0 / n,) * n + (-1.0 / n,) * n, frame='common')


def tolerance_tables(panels: Tuple[str, ...]) -> Tuple[TableSpec, ...]:
    """The rank tables (both recipes), the paired table of lp against each other line at every source (report only) and the one contrast a (panel, other) (the verdict reads
    those of OTHERS; those of REPORT_ONLY are report only)."""
    sources: Tuple[str, ...] = experiment_sources(panels)
    rows: Tuple[str, ...] = tuple(row_of(f, s) for f in LINES for s in sources)
    return ((TableSpec('rank', REAL, rows=rows, frame='common'), TableSpec('rank', KNOWN, rows=rows, frame='common'))
            + tuple(TableSpec('paired', REAL, pair=(row_of(LP, s), row_of(o, s)), frame='common') for s in sources for o in OTHERS + REPORT_ONLY)
            + tuple(contrast_spec(p, o) for p in panels for o in OTHERS + REPORT_ONLY))


# ----------------------------------------------------------------------------------------------------------------------------------
# the verdicts (the rules written before any C2 number)
# ----------------------------------------------------------------------------------------------------------------------------------

def name_of(feature: str) -> str:
    """The signal's name in a verdict line: what follows the colon."""
    return feature.partition(':')[2]


def outcome(long: pd.DataFrame, spec: TableSpec, other: str, st: str) -> Optional[str]:
    """'lp ahead' | '<other> ahead' | 'no difference' of one contrast in one stratum; None where its row is missing."""
    r: Optional[pd.Series] = lookup(long, f'contrast [{REAL}]', contrast_label(spec.signs, spec.pair), st)
    if r is None:
        return None
    lo: float = float(r['contrast_hit100_lattice_lo'])
    hi: float = float(r['contrast_hit100_lattice_hi'])
    if lo > 0.0:
        return 'lp ahead'
    if hi < 0.0:
        return f'{name_of(other)} ahead'
    return 'no difference'


def outcomes(long: pd.DataFrame, panels: Tuple[str, ...]) -> Optional[Dict[Tuple[str, str], str]]:
    """(other, axis key) -> the outcome over the strata (one word when hard and easy agree, else both); None when a row is missing."""
    out: Dict[Tuple[str, str], str] = {}
    other: str
    panel: str
    for other in OTHERS:
        for panel in panels:
            words: List[str] = []
            st: str
            for st in STRATA:
                word: Optional[str] = outcome(long, contrast_spec(panel, other), other, st)
                if word is None:
                    return None
                words.append(word)
            out[(other, parse_panel(panel)[0].key)] = words[0] if words[0] == words[1] else f'{words[0]} (hard) / {words[1]} (easy)'
    return out


def favours_lp(outs: Dict[Tuple[str, str], str]) -> bool:
    """No outcome names another signal ahead, in any stratum."""
    return not any(f'{name_of(other)} ahead' in word for (other, _), word in outs.items())


def describe(outs: Dict[Tuple[str, str], str]) -> str:
    """'<other>: <axis> <outcome>, ...; ...'."""
    parts: List[str] = []
    other: str
    for other in dict.fromkeys(o for o, _ in outs):
        parts.append(f'{name_of(other)}: ' + ', '.join(f'{axis} {word}' for (o, axis), word in outs.items() if o == other))
    return '; '.join(parts)


def verdict_sim(long: pd.DataFrame) -> str:
    """The simulations favour lp when no contrast of any panel puts another signal ahead in any stratum."""
    outs: Optional[Dict[Tuple[str, str], str]] = outcomes(long, SIM_PANELS)
    if outs is None:
        return 'undetermined (rows missing)'
    head: str = 'the simulations favour sig:lp-8+24' if favours_lp(outs) else 'the simulations do NOT favour sig:lp-8+24'
    return f'{head} | {describe(outs)}'


def verdict_photo(long: pd.DataFrame) -> str:
    """(a) another signal beats lp on photo:raw -> the choice was wrong; (b) else the scale and turn outcomes equal C2 sim's -> agree (keep lp where C2 sim favours it); (c) else the
    simulations are not enough. C2 sim's outcomes are read from its report."""
    sim_path: Path = report_dir(SIM_NAME) / 'long.tsv'
    if not sim_path.is_file():
        return f'undetermined ({SIM_NAME} has no report: run C_signals report tol_sim first)'
    sim: pd.DataFrame = pd.read_csv(sim_path, sep='\t')
    wrong: List[str] = []
    other: str
    st: str
    for other in OTHERS:
        for st in STRATA:
            r: Optional[pd.Series] = lookup(long, f'paired [{REAL}]', f'{row_of(LP, "photo:raw")} - {row_of(other, "photo:raw")}', st)
            if r is None:
                return 'undetermined (rows missing)'
            if float(r['d_hit100_lattice_hi']) < 0.0:
                wrong.append(f'{other} ({st})')
    photo: Optional[Dict[Tuple[str, str], str]] = outcomes(long, PHOTO_PANELS)
    sim_all: Optional[Dict[Tuple[str, str], str]] = outcomes(sim, SIM_PANELS)
    if photo is None or sim_all is None:
        return 'undetermined (rows missing)'
    sim_sc: Dict[Tuple[str, str], str] = {k: v for k, v in sim_all.items() if k[1] in ('scale', 'turn')}
    lists: str = f'simulations: {describe(sim_sc)} | real photos: {describe(photo)}'
    if wrong:
        return f'the choice was wrong: on photo:raw (realistic) {", ".join(wrong)} beat sig:lp-8+24 (paired R@100_lattice) | {lists}'
    if photo == sim_sc and favours_lp(sim_all):
        return f'the simulations and the real photos agree: keep sig:lp-8+24 | {lists}'
    if photo == sim_sc:
        return f'the simulations and the real photos agree and do not favour sig:lp-8+24: the choice of lp is not supported | {lists}'
    return f'the simulations are not enough to choose the signal | {lists}'


# ----------------------------------------------------------------------------------------------------------------------------------
# the claims and the two experiments
# ----------------------------------------------------------------------------------------------------------------------------------

SHARED_CLAIM: str = (
    'THE SIGNALS (one band, 8 + 24): grey, bp, mono, poc, lp, and uni2 cls_avg; drawn and tabled only (never in a verdict, added 2026-12-04): phase congruency, bp1-8-wimg and the P group (xP2'"'"'s target). `sig:poc-8+24` is the poc of lp\'s band: unit phasors on the rings 1..127 under a fixed amplitude, the '
    'envelope of lp\'s two log-Gabor filters (f0 = 8, 24, sigma / f0 = 0.55), each band the same total weight; shift searched +-64 px. THE POINTS: every query is the aligned one '
    '(H geometry) with one error added, read under `realistic` (the four quarter turns are candidates), on the queries that have every point. A raw point (triangle) is the query at its '
    'own scale and turn; its x is the median |error| from the real photos\' s and phi (it only places the mark, nothing is chosen by it). An added error on an aligned query is a mechanism '
    'test (tolerance), not a deployment condition: which signal to use is read from `photo:raw`. THE PANEL TEST: for each other signal X, per query the mean of (lp - X) in hit100_lattice '
    'over the panel\'s error values other than zero, 95 % interval over slides: lower end above 0 = lp ahead, upper end below 0 = X ahead, else no difference; hard and easy apart. The '
    'paired tables at each value are report only. THE ZERO POINT of each axis is rendered differently from the errored points (scale and turn: the whole image warped by the '
    'perspective H, the errored points by a linear warp about the tile centre; imaging: no simulator pass at zero) and is not in the contrast. NOT SHOWN:other bands; other simulators (the geometry panels of C2 sim use sim-ad-chroma4 only); errors together; perspective and lens; '
    'anything but a single 256 px tile. THE RULES were written 2026-12-03, before any C2 number, but after the numbers of C3 and of the scratch run ExpPhaseSeparation; the '
    'photo:raw numbers of C2 photo\'s first step were already seen in C3 (grey 0.51, uni2 0.45, lp 0.44): that step is not a blind test. THE P GROUP (`sig:cofig`, report only, added '
    '2026-12-03 before any C2 number): the signals of CoAE xP2\'s place target (lp 8 + 24, pc over scales 4-32, the band-pass image on the rings 1-8 (bp1-8-wimg): not one band) as one matcher, each of '
    'the 10 channels normalised on its own and weighted 1 / 10, one shift for all; a stand-in for what the target holds, not the training loss. Its lines and its paired and '
    'contrast tables are report only: no verdict reads them.')

SIM_CLAIM: str = ('C2_tolerance_sim -- CONTEXT. C2 sim chooses the signal on the simulations (the real photo is not scored here); C2 photo asks whether the choice holds on the real photos.\n\n'
                 'TEST. The simulations favour sig:lp-8+24 when no panel (scale and turn on sim-ad-chroma4; imaging strength = blur + colour + noise on the WSI) puts another signal '
                 'ahead of it in hard or easy; else they do not, and the verdict names the signal and the panel.\n\n' + SHARED_CLAIM)

PHOTO_CLAIM: str = ('C2_tolerance_photo -- CONTEXT. C2 sim chooses the signal on the simulations; C2 photo asks whether it holds on the real photos: the scale and turn panels of C2 sim with the real photo as the '
                 'query, the same axes, lines and colours.\n\n'
                 'TEST, in this order. (a) On photo:raw (realistic) the paired difference lp - X in hit100_lattice has its upper end below 0 for some X, hard or easy: the choice was '
                 'wrong. (b) Else the outcomes of every (X, scale or turn) equal those of C2 sim: the simulations and the real photos agree; lp is kept when C2 sim favours it, else the choice of '
                 'lp is not supported. (c) Else the simulations are not enough to choose the signal, both listed. A missing row, or no report of C2_tolerance_sim: undetermined.\n\n' + SHARED_CLAIM)


def tolerance_experiment(name: str, question: str, panels: Tuple[str, ...], claim: str, verdict: Callable[[pd.DataFrame], str]) -> Experiment:
    """One experiment of the tolerance curves: every source is a turn source, the score files are in `SPACE`."""
    sources: Tuple[str, ...] = experiment_sources(panels)
    return Experiment(name, question, EVALSET, sources, sources, LINES, (REAL, KNOWN), tolerance_tables(panels),
                      (FigureSpec('tolerance', REAL, frame='common', panels=panels),), claim=claim, verdict=verdict, scores=SPACE)


def sim_experiment() -> Experiment:
    return tolerance_experiment(SIM_NAME, 'On the simulations: how fast does each signal (band 8 + 24) and uni2 lose the place as scale, turn and imaging errors grow?', SIM_PANELS,
                                SIM_CLAIM, verdict_sim)


def photo_experiment() -> Experiment:
    return tolerance_experiment(PHOTO_NAME, 'On the real photos aligned by H: the same scale and turn curves; does the order of C2 sim hold?', PHOTO_PANELS, PHOTO_CLAIM, verdict_photo)


# ----------------------------------------------------------------------------------------------------------------------------------
# the figure
# ----------------------------------------------------------------------------------------------------------------------------------

@figure('tolerance')
def tolerance_figure(pq: pd.DataFrame, spec: FigureSpec, out: Path) -> Path:
    """A column a panel of spec.panels, a row a stratum (hard, easy); x = the error (`Axis.x`), y = R@100_lattice of `rank [spec.recipe]` (long.tsv, the common frame) with its
    95 % interval over slides; a line a signal of LINES (`ink_of`), the points dodged by DODGE of the x span; the raw point (a triangle) of each signal at the median error of the
    stratum's photos (`Axis.raw_x` on the common queries) with a dotted line there. One y range (0, 1.02) for every panel. A missing row is named in red (`red_lines`), not drawn.
    Nothing is computed here but the raw x."""
    from ExpAndVisualization.core.evalsets.sets import EvalSet                      # noqa: PLC0415
    from ExpAndVisualization.core.paths import EVALSET_ROOT                         # noqa: PLC0415
    rank: pd.DataFrame = long_rows(out, 'rank', spec.recipe)
    labels: Dict[str, str] = dict(spec.labels)
    queries: pd.DataFrame = EvalSet.load(EVALSET_ROOT / EVALSET).queries
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(STRATA), len(spec.panels), figsize=(4.2 * len(spec.panels), 3.4 * len(STRATA)), squeeze=False, sharey=True)
    missing: List[str] = []
    r: int
    st: str
    for r, st in enumerate(STRATA):
        q_st: pd.DataFrame = queries[queries['qid'].isin(set(pq.loc[pq['group'] == st, 'qid']))]
        c: int
        panel: str
        for c, panel in enumerate(spec.panels):
            ax: plt.Axes = axes[r][c]
            axis: Axis
            domain: str
            axis, domain = parse_panel(panel)
            pts: List[Tuple[float, float, str]] = panel_points(panel)
            span: float = max(x for _, x, _ in pts) - min(x for _, x, _ in pts)
            raw: Optional[str] = raw_source(panel)
            xr: Optional[float] = axis.raw_x(q_st) if axis.raw_x is not None and len(q_st) else None
            i: int
            f: str
            for i, f in enumerate(LINES):
                dx: float = (i - (len(LINES) - 1) / 2) * DODGE * span
                xs: List[float] = []
                ys: List[float] = []
                x: float
                src: str
                for _, x, src in pts:
                    hit: pd.DataFrame = rank[(rank['col'] == st) & (rank['row'] == row_of(f, src))]
                    if not len(hit):
                        missing.append(f'{feature_label(f, labels)} {src} {st}')
                        continue
                    y: float = float(hit['R@100_lattice'].iloc[0])
                    err: Tuple[float, float] = (y - float(hit['R@100_lattice_lo'].iloc[0]), float(hit['R@100_lattice_hi'].iloc[0]) - y)
                    mark(ax, x + dx, y, 'o', ink_of(f), yerr=err, capsize=1.5, size=CURVE_MARKER_PX, ring=CURVE_RING_PX)
                    xs.append(x + dx)
                    ys.append(y)
                ax.plot(xs, ys, color=ink_of(f), lw=1.2, zorder=1)
                if xr is not None and raw is not None:
                    at_raw: pd.DataFrame = rank[(rank['col'] == st) & (rank['row'] == row_of(f, raw))]
                    if not len(at_raw):
                        missing.append(f'{feature_label(f, labels)} {raw} {st}')
                        continue
                    y_raw: float = float(at_raw['R@100_lattice'].iloc[0])
                    err_raw: Tuple[float, float] = (y_raw - float(at_raw['R@100_lattice_lo'].iloc[0]), float(at_raw['R@100_lattice_hi'].iloc[0]) - y_raw)
                    mark(ax, xr + dx, y_raw, PHOTO_MARKER, ink_of(f), yerr=err_raw, capsize=1.5, size=PHOTO_PX)
            if xr is not None:
                ax.axvline(xr, color=REFERENCE, ls=':', lw=0.8, zorder=0)
            ax.set_xticks([x for _, x, _ in pts])
            ax.set_xticklabels([f'{x:g}' for _, x, _ in pts])
            ax.set_ylim(0.0, 1.02)
            style_axes(ax)
            if r == 0:
                ax.set_title(f'{axis.title} ({domain_label(domain)})', fontsize=9)
            if r == len(STRATA) - 1:
                ax.set_xlabel(axis.xlabel, fontsize=8)
            if c == 0:
                ax.set_ylabel(f'R@100 (lattice), {st}', fontsize=8)
    head_colour: str = 'colour = signal'
    head_shape: str = 'shape = query'
    raws: List[str] = list(dict.fromkeys(s for s in (raw_source(p) for p in spec.panels) if s is not None))
    handles: List[Line2D] = [Line2D([], [], ls='', label=head_colour)]
    handles += [Line2D([], [], marker='o', color=ink_of(f), ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label=feature_label(f, labels)) for f in LINES]
    handles += [Line2D([], [], ls='', label=head_shape),
                Line2D([], [], marker='o', color=INK_SOFT, ls='', markersize=MARKER_PX * PX, markeredgecolor='white', label='aligned by H, then the error added'),
                Line2D([], [], marker=PHOTO_MARKER, color=INK_SOFT, ls='', markersize=MARKER_PX * PX, markeredgecolor='white',
                       label=f'{", ".join(raws)}: own scale and turn ({spec.recipe}), at the photos\' median error')]
    leg: Legend = axes[0][-1].legend(handles=handles, fontsize=LEGEND_FONT, bbox_to_anchor=LEGEND_OUTSIDE, loc='upper left', borderaxespad=0.0, labelspacing=1.0)
    leg._legend_box.align = 'left'
    plt.setp(leg.get_texts(), color=INK)
    flush_headers(leg, [head_colour, head_shape])
    if missing:
        red_lines(fig, ['NOT DRAWN (no rank row): ' + ', '.join(missing)])
    wrapped_suptitle(fig, f'Tolerance: R@100 of each signal (band 8 + 24), the P group (report only) and uni2 against an error added to the aligned query; {spec.recipe} (the four quarter turns are '
                          f'candidates); 95 % interval over slides; the {pq["qid"].nunique()} queries that have every point', 9)
    path: Path = out / f'tolerance_{spec.recipe}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return path
