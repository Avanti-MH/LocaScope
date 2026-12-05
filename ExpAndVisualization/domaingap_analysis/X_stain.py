"""X_stain -- how accurately the heads of the Ki67-trained CoAE predict their own target descriptors on H&E, beside Ki67, a signal at a time (lp8, lp24, pc, bp1-8-wimg,
grey). Not in the story.
X1 (`X1_head_scan`): the training's scan probe on held-out slides, Ki67 (`@pure-val`) and H&E (its BRACS slides).
X2 (`X2_head_photo`): real photos, Ki67 (tile256) and H&E (PLISM phones; the truth is stage 3 of slidewin uni2, unconfirmed: evaluation only), plus the sample sheets
`pairs_sheet_<slide>.png` a person reads first: where the pairs are wrong, X2's numbers are not to be read.
The measurement is `core/heads/`; this file holds the recipes, the files, the tables, the figures and the verdict rule (fixed before any number).

    python -m ExpAndVisualization.domaingap_analysis.X_stain <score|report|score,report> [names|all] [fresh|resume]
    score is always fresh: it clears the report's own files first.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.core.slides.AccessDatasets import list_names
from locascope.training.CoAE.CoFigure import part_names
from locascope.training.CoAE.Config import CoaeConfig

from ExpAndVisualization.core.card.boot import Boot
from ExpAndVisualization.core.features.coae import COAE_RUNS, CoaeRun, parse_coae
from ExpAndVisualization.core.figures import DPI, INK, INK_SOFT, MARKER_PX, PX, mark, style_axes      # sets the Agg backend
from ExpAndVisualization.core.heads.measure import ALL_KINDS, ArmOut, HeadArm, arm_rows, hit_rows, load_arms, place_rows, run_arms
from ExpAndVisualization.core.heads.pairs import PAIR_SOURCES, PairSet, PhotoPairConfig, ScanProbeConfig
from ExpAndVisualization.core.heads.sheet import pair_sheet
from ExpAndVisualization.domaingap_analysis.common.arms import COAE_RP2, COAE_RPV2, COAE_SIGGREY, COAE_XP2, COAE_XPV2, COAE_XV
from ExpAndVisualization.domaingap_analysis.common.layout import report_dir
from ExpAndVisualization.domaingap_analysis.common.outside import GAP_INK

import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402


def run_dir(spec: str) -> str:
    """The run directory of a `coae:<dir>:<usage>` spec of `common/arms.py`."""
    return parse_coae(spec[len('coae:'):])[0]


ARMS: Tuple[HeadArm, ...] = (HeadArm('xP2', run_dir(COAE_XP2)), HeadArm('RPV2', run_dir(COAE_RPV2)), HeadArm('RP2', run_dir(COAE_RP2)),
                             HeadArm('xPV2.weightV1', run_dir(COAE_XPV2)), HeadArm('siggrey', run_dir(COAE_SIGGREY)), HeadArm('xV2.weightV1', run_dir(COAE_XV)))
GREY_ARM: str = 'siggrey'              # the only arm that predicts grey: the grey column of every other arm's figure is its
SIGNALS: Tuple[str, ...] = ('lp8', 'lp24', 'pc', 'bp1-8-wimg', 'grey')
DECODER_SIGNALS: Tuple[str, ...] = SIGNALS[:-1]
SIGNAL_INK: Dict[str, str] = {'lp8': GAP_INK['sig:lp-8+24'], 'lp24': GAP_INK['sig:lp-8+24'], 'pc': GAP_INK['phase:cofig-pc'], 'bp1-8-wimg': GAP_INK['phase:cofig-tw1-8'],
                              'grey': GAP_INK['sig:grey']}


@dataclass(frozen=True)
class XConfig:
    name: str
    question: str
    sources: Tuple[Tuple[str, Any], ...]       # (PAIR_SOURCES key, its config); the FIRST is the Ki67 reference
    reproduce: str                             # '' = no V1 subset
    family: str                                # the verdict's family
    panels: Tuple[str, ...]                    # the families of the figures and pivots, left to right
    claim: str                                 # claim, test, controls, not shown, what it becomes


CLAIM_X1: str = (
    'CLAIM: the heads of CoAE, trained on Ki67 only, still read the signals of their target on H&E scan tissue. '
    'TEST: the linear head on cls\' against the place descriptor of the same image (family `same image`), a signal at a time, H&E (BRACS, `@pure-val`) beside Ki67 (`@pure-val`). '
    'CONTROLS: `mu` (the checkpoint\'s own mean as the prediction), the floor arm xV2.weightV1 (no descriptor loss), the view\'s own signal (`direct`, other views only). '
    'NOT SHOWN: stain alone -- tissue, scanner and MPP differ between the two sets too; the twin / sib / both views are the Ki67-calibrated simulators on H&E (described, '
    'not concluded); no cross-domain retrieval. WHAT IT BECOMES: which signals of the target carry over to H&E, a signal and an arm.')
CLAIM_X2: str = (
    'CLAIM: the same heads read the signals on real H&E phone photos, input as the photo is (scale and turn unknown). '
    'TEST: the prediction from the photo\'s centre tile against the descriptor of the scan drawn on the photo\'s own grid by H^-1 (family `real photo`), PLISM beside the Ki67 '
    'microscope photos of tile256. CONTROLS: `mu`, the floor arm, the photo\'s own signal (`direct`); the scan on the photo grid as the input is aligned by H: a CEILING. '
    'NOT SHOWN: the truth of the PLISM photos is stage 3 of slidewin uni2, unconfirmed; only the photos it found (they lean towards the easy ones: see the counts by slide, '
    'device and condition); the phone against the microscope camera is confounded with the stain. WHAT IT BECOMES: whether the scan-probe reading holds on real photos; '
    'nothing is trained or chosen from it.')

NAMED: Dict[str, XConfig] = {
    'X1_head_scan': XConfig(
        'X1_head_scan', 'Do the Ki67-trained CoAE heads predict their target signals on H&E scan tissue (BRACS) as well as on held-out Ki67 scan tissue?',
        (('probe', ScanProbeConfig('@pure-val', 'Ki67', 'Ki67 scan')), ('probe', ScanProbeConfig('@pure-val', 'HE', 'H&E scan BRACS'))),
        '@pure-half-val', 'same image', ('same image', 'twin seen', 'twin unseen', 'sib', 'both seen'), CLAIM_X1),
    'X2_head_photo': XConfig(
        'X2_head_photo', 'Do the Ki67-trained CoAE heads predict their target signals on real H&E phone photos (PLISM) as well as on real Ki67 photos?',
        (('photo', PhotoPairConfig('tile256', 'Ki67', 'Ki67 photo', truth='gt')),
         ('photo', PhotoPairConfig('stage3', 'HE', 'H&E photo PLISM', job='ExpPlismRealTest', photos='@plism-photo780',
                                   stage2='slidewin-uni2-cls-avg-edge1024-mean-*', truth='pseudo, unconfirmed', sheet=6))),
        '', 'real photo', ('scan on the photo grid (aligned by H: CEILING)', 'real photo'), CLAIM_X2)}

#: the verdict's rule, fixed before any number
CARRY_FRACTION: float = 0.5
CORR_FRACTION: float = 0.8
BOOT_N: int = 1000
BOOT_SEED: int = 0
V1_TOLERANCE: float = 0.01
RULE: str = (f'RULE (fixed before any number), an arm x a signal, H&E against Ki67 in the family of the verdict: `carries` if the lower bound of R2(H&E) > max(0, the upper '
             f'bound of R2 of mu on H&E) and R2(H&E) >= {CARRY_FRACTION:g} x R2(Ki67); else `structure, not offset` if r(H&E) >= {CORR_FRACTION:g} x r(Ki67); else '
             f'`does not carry`. `undetermined`: a row is missing or a value of the rule (r included) is nan; `-`: the arm does not predict the signal. 95 % intervals: bootstrap over slides, {BOOT_N} draws, seed '
             f'{BOOT_SEED}. The other families are described, not concluded.')
MU_NOTE: str = ('About `mu`: it is one vector for every place, so its point R2 is <= 0 by construction (-bias^2 / SST). The `max(0, ...)` of the rule is therefore in '
                'effect 0 and no separate hurdle: `carries` asks the lower bound of R2(H&E) to be above 0.')
OWN_FILES: Tuple[str, ...] = ('stats.tsv', 'hits.tsv', 'places_photo.tsv', 'photos.tsv', 'run.json', 'table.md')
R2_LIMITS: Tuple[float, float] = (-0.5, 1.02)            # X1 and X2 share the ranges
NRANK_LIMITS: Tuple[float, float] = (0.0, 0.6)
LIMITS: Dict[str, Tuple[float, float]] = {'R2': R2_LIMITS, 'nrank': NRANK_LIMITS}
CHANCE: Dict[str, float] = {'R2': 0.0, 'nrank': 0.5}
DODGE: float = 0.12
#: a point of the report: (arm, source, branch, family, group, predictor, measure) -> (value, lo, hi), pooled over the family's kinds, every stratum
Points = Dict[Tuple[str, str, str, str, str, str, str], Tuple[float, float, float]]


# ----------------------------------------------------------------------------------------------------------------------------------
# score
# ----------------------------------------------------------------------------------------------------------------------------------

def score(x: XConfig) -> None:
    out: Path = report_dir(x.name)
    out.mkdir(parents=True, exist_ok=True)
    f: Path
    for f in [out / n for n in OWN_FILES] + sorted(out.glob('*.png')):
        f.unlink(missing_ok=True)
    t0: float = time.time()
    device: torch.device = torch.device('cuda')
    runs: List[CoaeRun] = load_arms(ARMS, device)
    cfgs: Dict[str, CoaeConfig] = {}                       # repr(cfg.cofig) -> a config of it: one set of targets a Co-figure config
    run: CoaeRun
    for run in runs:
        cfgs.setdefault(repr(run.cfg.cofig), run.cfg)
    fields: Set[int] = {int(r.net.field_px) for r in runs}
    if len(fields) != 1:
        raise ValueError(f'the arms see fields of {sorted(fields)} px: one set of targets cannot serve them')
    field_px: int = fields.pop()
    stats: List[Dict[str, Any]] = []
    hits: List[Dict[str, Any]] = []
    places: List[pd.DataFrame] = []
    photos: List[pd.DataFrame] = []
    infos: List[Dict[str, Any]] = []
    i: int
    key: str
    source: Any
    for i, (key, source) in enumerate(x.sources):
        sets: Dict[str, PairSet] = PAIR_SOURCES[key](source).build(cfgs, field_px, device)
        first: PairSet = next(iter(sets.values()))
        photo: bool = first.log is not None                    # a real-photo source logs its photos; a scan probe does not
        if photo:
            photos.append(first.log.assign(source=first.label))
        slide: str
        for slide in sorted({k.slide for k in first.sheet}):
            pair_sheet([k for k in first.sheet if k.slide == slide], f'{x.name}: {slide}', out / f'pairs_sheet_{slide}.png')
        print(f'{x.name}: {first.label}: {len(first.meta)} places, views {first.probe.kinds}, {time.time() - t0:.0f} s', flush=True)
        outs: List[ArmOut] = run_arms(first.probe.tiles, runs, device)
        boot: Boot = Boot(first.meta['slide'].to_numpy(), BOOT_N, BOOT_SEED)
        arm: HeadArm
        o: ArmOut
        for arm, run, o in zip(ARMS, runs, outs):
            ps: PairSet = sets[repr(run.cfg.cofig)]
            stats += arm_rows(arm, run, o, ps, x.name, boot)
            if photo:
                places.append(place_rows(arm, run, o, ps))
            else:
                hits += hit_rows(arm, run, o, ps, x.name)
                if i == 0 and x.reproduce:
                    hits += hit_rows(arm, run, o, ps, x.name, slides=set(list_names(dataset=x.reproduce)), subset=x.reproduce)
            print(f'{x.name}: {first.label}: {arm.label} measured, {time.time() - t0:.0f} s', flush=True)
        infos.append(first.info)
        del sets, first, outs, o, ps
        torch.cuda.empty_cache()
    pd.DataFrame(stats).to_csv(out / 'stats.tsv', sep='\t', index=False, na_rep='nan')
    if hits:
        pd.DataFrame(hits).to_csv(out / 'hits.tsv', sep='\t', index=False, na_rep='nan')
    if places:
        pd.concat(places, ignore_index=True).to_csv(out / 'places_photo.tsv', sep='\t', index=False, na_rep='nan')
    if photos:
        pd.concat(photos, ignore_index=True).to_csv(out / 'photos.tsv', sep='\t', index=False, na_rep='nan')
    arms: List[Dict[str, Any]] = [{'label': a.label, 'dirname': a.dirname, 'fingerprint': r.fingerprint, 'sims': list(r.cfg.data.sims), 'w_pool': r.cfg.head.w_pool,
                                   'w_recon': r.cfg.head.w_recon, 'w_vnce': r.cfg.head.w_vnce, 'signals': list(r.cfg.cofig.signals), 'parts': part_names(r.cfg.cofig)}
                                  for a, r in zip(ARMS, runs)]
    record: Dict[str, Any] = {'name': x.name, 'question': x.question, 'family': x.family, 'reproduce': x.reproduce, 'field_px': field_px, 'arms': arms, 'sources': infos,
                              'boot': {'n': BOOT_N, 'seed': BOOT_SEED}, 'carry_fraction': CARRY_FRACTION, 'corr_fraction': CORR_FRACTION, 'seconds': time.time() - t0}
    (out / 'run.json').write_text(json.dumps(record, indent=1))
    print(f'{x.name}: scored into {out}, {time.time() - t0:.0f} s', flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------
# the verdict and the tables
# ----------------------------------------------------------------------------------------------------------------------------------

def points_of(stats: pd.DataFrame, stratum: str = 'all') -> Points:
    t: pd.DataFrame = stats[(stats['kind'] == ALL_KINDS) & (stats['stratum'] == stratum)]
    keys: List[str] = ['arm', 'source', 'branch', 'family', 'group', 'predictor', 'measure']
    return {tuple(str(v) for v in k): (float(a), float(b), float(c)) for *k, a, b, c in t[keys + ['value', 'lo', 'hi']].itertuples(index=False, name=None)}


def verdict(points: Points, x: XConfig, group: str, arm: Dict[str, Any]) -> str:
    """The rule `RULE` for one arm and signal: the second source against the first, in `x.family`."""
    if group not in arm['parts']:
        return '-'
    ki: str = x.sources[0][1].label
    he: str = x.sources[1][1].label
    got: List[Optional[Tuple[float, float, float]]] = [points.get((arm['label'], s, 'head', f, group, p, m)) for s, f, p, m in (
        (he, x.family, 'head', 'R2'), (ki, x.family, 'head', 'R2'), (he, 'any', 'mu', 'R2'), (he, x.family, 'head', 'r'), (ki, x.family, 'head', 'r'))]
    if any(g is None for g in got):
        return 'undetermined'
    r2_he: Tuple[float, float, float]
    r2_ki: Tuple[float, float, float]
    mu_he: Tuple[float, float, float]
    r_he: Tuple[float, float, float]
    r_ki: Tuple[float, float, float]
    r2_he, r2_ki, mu_he, r_he, r_ki = got
    if not np.all(np.isfinite([r2_he[0], r2_he[1], r2_ki[0], mu_he[2], r_he[0], r_ki[0]])):
        return 'undetermined'
    word: str
    if r2_he[1] > max(0.0, mu_he[2]) and r2_he[0] >= CARRY_FRACTION * r2_ki[0]:
        word = 'carries'
    elif r_he[0] >= CORR_FRACTION * r_ki[0]:
        word = 'structure, not offset'
    else:
        word = 'does not carry'
    return word + (' (pseudo truth)' if getattr(x.sources[1][1], 'truth', '').startswith('pseudo') else '')


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines: List[str] = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows]
    return '\n'.join(lines)


def cell_text(p: Optional[Tuple[float, float, float]]) -> str:
    return '-' if p is None else f'{p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}]'


def source_lines(info: Dict[str, Any]) -> List[str]:
    """The counts of one source as `run.json` records them."""
    out: List[str] = [f'### {info["label"]}', '']
    mpp: Dict[str, Any] = info['base_mpp']
    mpp_line: str = f'base_mpp of its {len(mpp)} slides: ' + ', '.join(sorted({str(v) for v in mpp.values()}))
    if 'lister' not in info:
        return out + [f'{info["dataset"]}, stain {info["stain"]}, mask {info["mask"]}: {len(info["slides"])} slides, {info["places"]} places in {len(info["cells"])} '
                      f'(slide, rung) cells (a cell with fewer than {info["probe"]["places"]} places is left out)', '', mpp_line, '']
    out += [f'list `{info["lister"]}`' + (f' ({info["job"]}, stage 2 `{info["stage2"]}`, found = confidence >= {info["min_conf"]:g})' if info['job'] else '')
            + f', truth: {info["truth"]}; listed {info["listed"]}, kept {info["kept"]} photos of {info["places"]} places; left out: {info["reasons"]}', '',
            mpp_line + '; the scan is read at the level nearest the photo\'s own scale: ' + ', '.join(f'{k} ({n} photos)' for k, n in info['scan_read'].items()), '',
            's (px of the read level a photo px), quantiles: ' + ', '.join(f'{q}: {v:.3f}' for q, v in info['s_quantiles'].items()), '']
    if 'h_from_stage3' in info:
        got: Dict[str, int] = info['h_from_stage3']
        out += [f'The label `{info["truth"]}` is the evaluation set\'s: {got["listed"]} of the {info["listed"]} listed rows have their H from stage 3 (`h_origin` stage3:*, '
                f'accepted with ncc >= 0.6 when the set was built); {got["kept"]} of them are among the kept.', '']
    if info['job']:
        by: str
        for by in ('by_slide', 'by_device', 'by_condition'):
            out += [md_table((by[3:], 'listed', 'kept'), [(k, v['listed'], v['kept']) for k, v in info[by].items()]), '']
    return out


def val_probe(dirname: str) -> Dict[str, Any]:
    """The last probe row of a run's val.tsv (`probe <epoch> <json>`)."""
    rows: List[List[str]] = [line.split('\t', 2) for line in (COAE_RUNS / dirname / 'val.tsv').read_text().splitlines() if line.startswith('probe\t')]
    return json.loads(max(rows, key=lambda r: int(r[1]))[2])


def reproduce_table(hits: pd.DataFrame, x: XConfig, arms: List[Dict[str, Any]]) -> Tuple[str, bool]:
    """V1: the head's hit and the decoder's anchor cos on the subset `x.reproduce` of the Ki67 probe against the training's val.tsv -> (the table, all within
    V1_TOLERANCE). A signal is matched by its place in the layout (older runs wrote `tw` for bp1-8-wimg)."""
    sub: pd.DataFrame = hits[hits['subset'] == x.reproduce]
    rows: List[Tuple[Any, ...]] = []
    ok: bool = True
    arm: Dict[str, Any]
    for arm in arms:
        val: Dict[str, Any] = val_probe(arm['dirname'])
        t: pd.DataFrame = sub[sub['arm'] == arm['label']]
        pairs: List[Tuple[str, float, float]] = []
        r: pd.Series
        for _, r in t[t['feature'] == 'head'].iterrows():
            pairs.append((f'head hit {r["kind"]}', float(r['hit']), float(val['features']['head'][r['kind']]['hit'])))
        anchor: List[float] = list(val['map']['anchor'].values())
        for _, r in t[t['feature'] == 'map'].iterrows():
            pairs.append((f'map cos anchor {r["part"]}', float(r['cos']), float(anchor[arm['parts'].index(r['part'])])))
        name: str
        ours: float
        theirs: float
        for name, ours, theirs in pairs:
            within: bool = abs(ours - theirs) <= V1_TOLERANCE
            ok = ok and within
            rows.append((arm['label'], name, f'{ours:.4f}', f'{theirs:.4f}', f'{ours - theirs:+.4f}', '' if within else 'OVER'))
    return md_table(('arm', 'measure', 'here', 'val.tsv', 'difference', ''), rows), ok and bool(rows)


# ----------------------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------------------

def clipped(ax: plt.Axes, at: float, p: Tuple[float, float, float], limits: Tuple[float, float], colour: str, filled: bool) -> None:
    """One point with its interval; a value outside `limits` is drawn on the limit, 'v' below it and '^' above it."""
    low: float
    high: float
    low, high = limits
    value: float
    lo: float
    hi: float
    value, lo, hi = p
    if not np.isfinite(value):
        return
    y: float = float(np.clip(value, low, high))
    marker: str = 'v' if value < low else '^' if value > high else 'o'
    err: Optional[Tuple[float, float]] = None
    if np.isfinite(lo) and np.isfinite(hi):
        err = (max(0.0, y - float(np.clip(lo, low, high))), max(0.0, float(np.clip(hi, low, high)) - y))
    mark(ax, at, y, marker, colour, yerr=err, capsize=2.0, size=11.0, filled=filled)


def draw_panel(ax: plt.Axes, points: Points, x: XConfig, branch: str, family: str, measure: str, columns: Sequence[Tuple[str, str]]) -> None:
    """`columns`: (signal, the arm that predicts it), left to right. A column: the first source hollow (left), the second filled (right); on the R2 rows the black tick is the
    view's own signal (`direct`), the grey one `mu`."""
    style_axes(ax)
    limits: Tuple[float, float] = LIMITS[measure]
    ax.axhline(CHANCE[measure], color=INK_SOFT, lw=0.8, ls='--', zorder=1)
    i: int
    signal: str
    arm: str
    for i, (signal, arm) in enumerate(columns):
        s: int
        source: Any
        for s, (_, source) in enumerate(x.sources):
            at: float = i + (-DODGE if s == 0 else DODGE)
            p: Optional[Tuple[float, float, float]] = points.get((arm, source.label, branch, family, signal, branch, measure))
            if p is not None:
                clipped(ax, at, p, limits, SIGNAL_INK[signal], s == 1)
            if measure != 'R2':
                continue
            predictor: str
            of: str
            colour: str
            for predictor, of, colour in (('direct', family, '#000000'), ('mu', 'any', '#9e9e9e')):
                line: Optional[Tuple[float, float, float]] = points.get((arm, source.label, branch, of, signal, predictor, measure))
                if line is not None and np.isfinite(line[0]):
                    y: float = float(np.clip(line[0], *limits))
                    ax.plot([at - 0.1, at + 0.1], [y, y], color=colour, lw=1.6, zorder=4)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(*limits)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([f'{s} ({GREY_ARM} arm)' if s == 'grey' else s for s, _ in columns], rotation=40, ha='right', rotation_mode='anchor', fontsize=8)


def legend_handles(x: XConfig) -> List[Line2D]:
    second: str = x.sources[1][1].label
    if getattr(x.sources[1][1], 'truth', '').startswith('pseudo'):
        second += ', pseudo truth'
    return [Line2D([], [], marker='o', ls='', markersize=MARKER_PX * PX, markerfacecolor='white', markeredgecolor=INK_SOFT, markeredgewidth=1.2, label=x.sources[0][1].label),
            Line2D([], [], marker='o', ls='', markersize=MARKER_PX * PX, color=INK_SOFT, label=second),
            Line2D([], [], color='#000000', lw=1.6, label='direct: the view\'s own signal (R2)'),
            Line2D([], [], color='#9e9e9e', lw=1.6, label='mu: the checkpoint\'s mean (R2)')]


def grid_figure(points: Points, x: XConfig, branch: str, panels: Sequence[Tuple[str, str, Sequence[Tuple[str, str]]]], measures: Sequence[str], title: str, path: Path) -> Path:
    """A row a measure, a column a panel (title, family, columns); every row on its own fixed range."""
    fig: plt.Figure
    axes: np.ndarray
    fig, axes = plt.subplots(len(measures), len(panels), figsize=(3.1 * len(panels) + 1.5, 3.2 * len(measures) + 1.0), squeeze=False, sharey='row', facecolor='white')
    m: int
    measure: str
    for m, measure in enumerate(measures):
        j: int
        head: str
        family: str
        columns: Sequence[Tuple[str, str]]
        for j, (head, family, columns) in enumerate(panels):
            draw_panel(axes[m][j], points, x, branch, family, measure, columns)
            if m == 0:
                axes[m][j].set_title(head, loc='left', fontsize=8)
        axes[m][0].set_ylabel('R2' if measure == 'R2' else 'nrank (chance 0.5, lower is better)', fontsize=8)
    axes[0][-1].legend(handles=legend_handles(x), fontsize=7, bbox_to_anchor=(1.02, 1.0), loc='upper left', borderaxespad=0.0)
    fig.suptitle(title, x=0.02, y=1.0, va='bottom', ha='left', fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def panel_title(family: str) -> str:
    return f'{family} (realistic)' if family == 'real photo' else family


def figures(points: Points, x: XConfig, arms: List[Dict[str, Any]], out: Path) -> List[Path]:
    paths: List[Path] = []
    arm: Dict[str, Any]
    for arm in arms:
        label: str = arm['label']
        if label == GREY_ARM:
            continue
        columns: List[Tuple[str, str]] = [(s, GREY_ARM if s == 'grey' else label) for s in SIGNALS]
        paths.append(grid_figure(points, x, 'head', [(panel_title(f), f, columns) for f in x.panels], ('R2', 'nrank'),
                                 f'{x.name}: linear head of {label} against the place descriptor, a signal; 95 % interval over slides', out / f'fidelity_{label}.png'))
    paths.append(grid_figure(points, x, 'head', [(a['label'], x.family, [(s, a['label']) for s in SIGNALS]) for a in arms], ('R2',),
                             f'{x.name}: linear head, family `{x.family}`, every arm', out / 'fidelity_arms.png'))
    for arm in arms:
        label = arm['label']
        have: Set[str] = {k[3] for k in points if k[0] == label and k[2] == 'decoder' and k[5] == 'decoder'}
        if not have:
            continue
        families: List[str] = [f for f in x.panels if f in have]
        columns = [(s, label) for s in DECODER_SIGNALS]
        paths.append(grid_figure(points, x, 'decoder', [(panel_title(f), f, columns) for f in families], ('R2', 'nrank'),
                                 f'{x.name}: decoder of {label} against the anchor\'s Co-figure (views in its frame), a signal', out / f'fidelity_decoder_{label}.png'))
    return paths


# ----------------------------------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------------------------------

def report(x: XConfig) -> int:
    """table.md and the figures from the files of `score`; returns 1 where the V1 reproduction fails (the numbers are then not to be read)."""
    out: Path = report_dir(x.name)
    record: Dict[str, Any] = json.loads((out / 'run.json').read_text())
    arms: List[Dict[str, Any]] = record['arms']
    stats: pd.DataFrame = pd.read_csv(out / 'stats.tsv', sep='\t')
    points: Points = points_of(stats)
    labels: List[str] = [a['label'] for a in arms]
    sources: List[str] = [s.label for _, s in x.sources]
    lines: List[str] = [f'# {x.name}', '', x.question, '', x.claim, '', RULE, '', MU_NOTE, '', '## What was measured', '']
    info: Dict[str, Any]
    for info in record['sources']:
        lines += source_lines(info)
    canvases: List[Tuple[int, int]] = sorted({(int(i['canvas_px']), int(i['photo_px'])) for i in record['sources'] if 'canvas_px' in i})
    canvas: int
    trained: int
    for canvas, trained in canvases:
        lines += [f'Canvas: the photo sources use {canvas} px, training and the scan probe (X1) {trained} px. The frequencies of lp, pc and bp are per 256 px whatever the '
                  'canvas, but the parts z-scored over the canvas\'s interior (bp1-8-wimg, grey) are scaled by a smaller interior here, which moves their bias and absolute '
                  'R2. Ki67 and PLISM share the canvas, so they compare; the absolute numbers of X2 do not compare with those of X1.', '']
    lines += [f'## Verdict: family `{x.family}`, {sources[1]} against {sources[0]}', '',
              md_table(['signal'] + labels, [[g] + [verdict(points, x, g, a) for a in arms] for g in SIGNALS]), '',
              'Floor arm (no descriptor loss, its linear head is untrained): ' + ', '.join(a['label'] for a in arms if a['w_pool'] == 0), '']
    beats: List[Tuple[Any, ...]] = [(k[1], k[3], k[4], k[0], cell_text(p)) for k, p in points.items()
                                    if k[2] == 'head' and k[5] == 'head-direct' and k[6] == 'R2' and k[4] in SIGNALS and p[1] > 0]
    lines += ['## The head beats the signal itself (R2 head - R2 direct, interval above 0)', '',
              md_table(('source', 'family', 'signal', 'arm', 'difference'), sorted(beats)) if beats else 'none', '']
    within: Points = points_of(stats, 'slide')             # a real-photo report only
    measure: str
    for measure in ('R2', 'nrank'):
        extra: bool = measure == 'R2' and bool(within)
        header: List[str] = ['signal', 'arm', 'predictor'] + [f'{s}: {f}' for s in sources for f in x.panels]
        if extra:
            header += [f'{s}: {f}, within slide' for s in sources for f in x.panels]
        rows: List[List[str]] = []
        group: str
        for group in SIGNALS:
            arm: Dict[str, Any]
            for arm in arms:
                if group not in arm['parts']:
                    continue
                predictor: str
                for predictor in ('head', 'direct', 'mu'):
                    at: List[Tuple[str, ...]] = [(arm['label'], s, 'head', 'any' if predictor == 'mu' else f, group, predictor, measure)
                                                 for s in sources for f in x.panels]
                    rows.append([group, arm['label'], predictor] + [cell_text(points.get(k)) for k in at]
                                + ([cell_text(within.get(k)) for k in at] if extra else []))
        lines += [f'## {measure}', '']
        if extra:
            lines += ['`within slide`: SST about each slide\'s own mean instead of the source\'s (the differences between the slides\' means, PLISM\'s staining conditions, '
                      'do not count as explained). Described only: the verdict does not read it.', '']
        lines += [md_table(header, rows), '']
    rc: int = 0
    if x.reproduce:
        hits: pd.DataFrame = pd.read_csv(out / 'hits.tsv', sep='\t')
        whole: pd.DataFrame = hits[(hits['subset'] == 'all') & (hits['feature'] != 'map')]
        got: Dict[Tuple[str, ...], float] = {(str(a), str(f), str(k), str(s)): float(h) for a, f, k, s, h in
                                             whole[['arm', 'feature', 'kind', 'source', 'hit']].itertuples(index=False, name=None)}
        keys: List[Tuple[str, ...]] = sorted({k[:3] for k in got}, key=lambda k: (k[1], labels.index(k[0]), k[2]))
        lines += ['## Probe hit (the training\'s own score, every slide)', '',
                  md_table(['arm', 'feature', 'kind'] + sources, [list(k) + [f'{got.get(k + (s,), float("nan")):.3f}' for s in sources] for k in keys]), '']
        table: str
        ok: bool
        table, ok = reproduce_table(hits, x, arms)
        lines += [f'## V1: the Ki67 subset {x.reproduce} against val.tsv (tolerance {V1_TOLERANCE:g})', '',
                  'V1 PASS' if ok else 'V1 FAILED: this measurement does not reproduce the training\'s probe; stop, do not read the numbers above.', '', table, '']
        rc = 0 if ok else 1
    paths: List[Path] = figures(points, x, arms, out)
    sheets: List[Path] = sorted(out.glob('pairs_sheet_*.png'))
    lines += ['## Figures', ''] + [f'- {p.name}' for p in sheets + paths]
    if sheets:
        lines += ['', 'Read the sample sheets first: where the pairs are wrong, the numbers of the PLISM photos are not to be read.']
    (out / 'table.md').write_text('\n'.join(lines) + '\n')
    print(f'{x.name}: report written to {out / "table.md"}' + ('' if rc == 0 else ' (V1 FAILED)'), flush=True)
    return rc


def main(argv: List[str]) -> int:
    """`<score|report|score,report> [names|all] [fresh|resume]`: the steps in order, each over every name; score is always fresh."""
    steps: List[str] = argv[1].split(',')
    unknown: List[str] = [s for s in steps if s not in ('score', 'report')]
    if unknown:
        raise ValueError(f'no step {unknown}: score, report')
    names: List[str] = list(NAMED) if len(argv) < 3 or argv[2] == 'all' else argv[2].split(',')
    rc: int = 0
    step: str
    for step in steps:
        name: str
        for name in names:
            if step == 'score':
                score(NAMED[name])
            else:
                rc = max(rc, report(NAMED[name]))
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv))
