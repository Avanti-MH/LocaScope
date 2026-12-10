"""phasetiles, step 5: from the windows' scores to the list (RetrieverPhaseTiles.py docstring, steps 5 and 6). Reads s03_crop's walk files.

    1_<role>_score_map     the window score at every cell of the crop (the photo's rotation), the true place and the list's windows of that rotation numbered;
                           a zoom round the true place; the best score of each rotation
    2_<role>_score_hist    the finite scores of each rotation, with the true window's score and the list's rank 1 score marked
    3_<role>_lattice       the lattice windows round the true place: each takes the best score within half a tile (colour) and the shift to it (arrow)
    4_<role>_list          the list's first windows on the crop and their scores by rank, then the photo, the rank 1 window's scan and the true window's scan
    5_<role>_rival         (when the whole slide's cached list ranks a window above the true one 2..4 FoV away) that window beside the true one: where, score maps, scans
Cached windows ranked above the true one are drawn in figures 1 and 4 where they lie wholly in the crop; their ranks are the whole slide's list's.

Every rank here is a rank in the crop's list, not in the whole slide's.

Usage (CPU; never the login node):  python -m ExpAndVisualization.phasetiles.s05_list <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from locascope.core.PlotStyle import picture_axes  # noqa: F401  (importing it also sets the shared plot style: grid on every axis)
from locascope.core.FigureFile import save_figure  # noqa: E402
import matplotlib.pyplot as plt                                                      # noqa: E402
from matplotlib.lines import Line2D                                                  # noqa: E402
from matplotlib.patches import Rectangle                                             # noqa: E402
import numpy as np                                                                   # noqa: E402
import pandas as pd                                                                  # noqa: E402

from locascope.core.slides.ReadGeometry import ReadSpec                              # noqa: E402
from locascope.core.slides.SlideReader import SlideReader                            # noqa: E402
from locascope.core.stage2_retrieval.StageInterface import ROTATIONS                 # noqa: E402
from locascope.core.tiles.PatchingLib import PatchGrid                               # noqa: E402

from ExpAndVisualization.phasetiles import demo                                      # noqa: E402
from ExpAndVisualization.phasetiles.demo import CFG, Pick                            # noqa: E402

TOP_SHOW: int = 20                               # the list's windows drawn
VIEW_CELLS: int = 128                            # the zoom's side, in cells


def dense_of(w: Dict[str, Any], rot: int) -> np.ndarray:
    """The window score map of a rotation, -inf as nan (drawn as the background)."""
    d: np.ndarray = w['dense'][rot].float().numpy().copy()
    d[~np.isfinite(d)] = np.nan
    return d


def true_xy(w: Dict[str, Any], p: Pick) -> np.ndarray:
    """The confirmed place in crop level px (x, y)."""
    x0, y0, _, _ = w['crop_l0']
    return demo.crop_px(np.array([p.centre_l0]), x0, y0, p.ds)[0]


def list_xy(w: Dict[str, Any], p: Pick, rows: pd.DataFrame) -> np.ndarray:
    """The listed windows' centres in crop level px [n, 2] (x, y)."""
    x0, y0, _, _ = w['crop_l0']
    return demo.crop_px(rows[['centre_x', 'centre_y']].to_numpy(), x0, y0, p.ds)


def cached_in_crop(w: Dict[str, Any], rot: Optional[int] = None) -> pd.DataFrame:
    """The windows the whole slide's cached list ranks above the true one that lie wholly in the crop (of rotation `rot` when given)."""
    a: pd.DataFrame = w['above']
    a = a[a['in_crop']]
    if rot is not None:
        a = a[a['rotation'] == rot]
    return a


def cached_xy(w: Dict[str, Any], p: Pick, a: pd.DataFrame) -> np.ndarray:
    """The centres of cached windows (their top-left plus half the photo turned by their rotation) in crop level px [n, 2] (x, y)."""
    x0, y0, _, _ = w['crop_l0']
    hw: List[Tuple[int, int]] = [w['photo_hw'][int(r)] for r in a['rotation']]
    pts: np.ndarray = np.array([[float(x) + h[1] * p.ds / 2.0, float(y) + h[0] * p.ds / 2.0] for x, y, h in zip(a['x0'], a['y0'], hw)]).reshape(-1, 2)
    return demo.crop_px(pts, x0, y0, p.ds)


def read_window(p: Pick, reader: SlideReader, centre_l0: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """The scan of a window (the photo's turned size, centred on `centre_l0`) at the answer's level."""
    x: int = int(round(centre_l0[0] - hw[1] * p.ds / 2))
    y: int = int(round(centre_l0[1] - hw[0] * p.ds / 2))
    img: Optional[np.ndarray] = reader.read(x, y, ReadSpec(int(hw[1]), int(hw[0])), p.ds, level=p.level)
    if img is None:
        raise SystemExit(f'{p.role}: the window x {x}, y {y}, {hw[1]} x {hw[0]} level-{p.level} px runs off the slide')
    return img


def fig_score_map(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame) -> Path:
    """1: the window score map of the photo's rotation, its zoom, and the best of every rotation."""
    cell: int = CFG.cell
    d: np.ndarray = dense_of(w, p.rotation)
    ext: List[float] = [0, d.shape[1] * cell, d.shape[0] * cell, 0]
    t: np.ndarray = true_xy(w, p)
    shown: pd.DataFrame = rows.head(TOP_SHOW)
    shown = shown[shown['rotation'] == p.rotation]
    xy: np.ndarray = list_xy(w, p, shown)
    half: float = VIEW_CELLS * cell / 2.0
    cached: pd.DataFrame = cached_in_crop(w, p.rotation)
    cxy: np.ndarray = cached_xy(w, p, cached)
    ratio: float = float(d.shape[1]) / float(d.shape[0])                          # the map's width over its height: the panels are as wide as their pictures
    side: float = min(5.4, 12.0 / (ratio + 1.0))                                  # the maps' height, inches
    widths: List[float] = [side * ratio, side, 3.2]
    fig, ax = plt.subplots(1, 3, figsize=(sum(widths) + 2.6, side + 2.3), layout='constrained', gridspec_kw={'width_ratios': widths})
    j: int
    for j in range(2):
        im = ax[j].imshow(d, cmap='viridis', extent=ext)
        picture_axes(ax[j])
        ax[j].plot(t[0], t[1], '*', color=demo.C_TRUE, ms=16, mec='white', label='confirmed place')
        ax[j].plot(xy[:, 0], xy[:, 1], 'o', color='#1a1a1a', ms=5, mfc='none', label=f'the list\'s first {TOP_SHOW}, rotation {p.rotation} (rank in the crop)')
        if len(cached):
            ax[j].plot(cxy[:, 0], cxy[:, 1], 'D', color=demo.C_RIVAL, ms=7, mec='white', label='ranked above the true window in the whole slide\'s list (rank there)')
    ax[1].set(xlim=(t[0] - half, t[0] + half), ylim=(t[1] + half, t[1] - half))
    for j in range(2):
        k: int
        for k in range(len(shown)):
            if demo.in_view(ax[j], float(xy[k, 0]), float(xy[k, 1])):             # a number only where its window is on the panel
                ax[j].text(xy[k, 0] + 6, xy[k, 1] - 6, str(int(shown['rank'].iloc[k])), color='#1a1a1a', fontsize=9, fontweight='bold',
                           bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
        for k in range(len(cached)):
            if demo.in_view(ax[j], float(cxy[k, 0]), float(cxy[k, 1])):
                bold: bool = int(cached['rank'].iloc[k]) == int(w['rival_rank'])
                ax[j].text(cxy[k, 0] + 6, cxy[k, 1] + 14, str(int(cached['rank'].iloc[k])), color=demo.C_RIVAL, fontsize=11 if bold else 9,
                           fontweight='bold' if bold else 'normal', bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
    fig.colorbar(im, ax=[ax[0], ax[1]], label='window score (mean of the tiles\' best)', shrink=0.85)
    ax[0].set(xlabel='x (level px)', ylabel='y (level px)')
    ax[0].set_title(f'rotation {p.rotation}', fontsize=10)
    ax[1].set(xlabel='x (level px)')
    ax[1].set_title(f'zoom: {VIEW_CELLS} cells', fontsize=10)
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=8, loc='outside lower center', ncol=2)
    best: List[float] = [float(np.nanmax(dense_of(w, r))) if np.isfinite(dense_of(w, r)).any() else float('nan') for r in ROTATIONS]
    ax[2].bar([str(r) for r in ROTATIONS], best, color=[demo.ROT_COLOURS[r] for r in ROTATIONS])
    ax[2].set(xlabel='rotation (deg)', ylabel='window score')
    ax[2].set_title('best by rotation', fontsize=10)
    n_above: int = len(w['above'])
    demo.suptitle(fig, f'{p.role}: window score at each window centre, rotation {p.rotation} (blank: the window does not fit); zoom: {VIEW_CELLS} cells round the '
                       f'confirmed place; right: the best window score of each rotation; the crop holds {len(cached_in_crop(w))} of the {n_above} windows the whole '
                       f'slide\'s list ranks above the true one (FoV {w["fov_l0"]:.0f} level-0 px)')
    path: Path = demo.save_checked(fig, out / f'1_{p.role}_score_map')
    plt.close(fig)
    return path


def fig_score_hist(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame) -> Path:
    """2: the distribution of the window scores of every rotation, the true window's score and the rank 1 score."""
    vals: Dict[int, np.ndarray] = {r: dense_of(w, r)[np.isfinite(dense_of(w, r))] for r in ROTATIONS}
    lo: float = min(float(v.min()) for v in vals.values() if len(v))
    hi: float = max(float(v.max()) for v in vals.values() if len(v))
    bins: np.ndarray = np.linspace(lo, hi, 101)
    fig, ax = plt.subplots(figsize=(10.0, 6.0), layout='constrained')
    r: int
    for r in ROTATIONS:
        ax.hist(vals[r], bins=bins, histtype='step', lw=2, color=demo.ROT_COLOURS[r], label=f'rotation {r}: {len(vals[r])} windows')
    cy, cx = w['true_cell']
    true_score: float = float(dense_of(w, p.rotation)[cy, cx])
    ax.axvline(true_score, color=demo.C_TRUE, lw=2, label=f'true window: {true_score:.4f}')
    ax.axvline(float(rows['score'].iloc[0]), color=demo.C_RIGID, lw=2, ls='--', label=f'rank 1 of the crop\'s list: {float(rows["score"].iloc[0]):.4f}')
    ax.set(yscale='log', xlabel='window score', ylabel='windows (cells)')
    fig.legend(*ax.get_legend_handles_labels(), fontsize=9, loc='outside right upper')
    demo.suptitle(fig, f'{p.role}: the crop\'s window scores by rotation')
    path: Path = demo.save_checked(fig, out / f'2_{p.role}_score_hist')
    plt.close(fig)
    return path


def fig_lattice(out: Path, p: Pick, w: Dict[str, Any]) -> Path:
    """3: the lattice windows round the true place: their read score (colour) and shift (arrow), on the score map."""
    cell: int = CFG.cell
    d: np.ndarray = dense_of(w, p.rotation)
    ext: List[float] = [0, d.shape[1] * cell, d.shape[0] * cell, 0]
    t: np.ndarray = true_xy(w, p)
    half: float = VIEW_CELLS * cell / 2.0
    ht, wt = w['photo_hw'][p.rotation]
    grid: PatchGrid = demo.crop_grid(p.level, p.ds, w['crop_l0'])
    x0, y0, _, _ = w['crop_l0']
    fig, ax = plt.subplots(figsize=(10.0, 10.8), layout='constrained')
    ax.imshow(d, cmap='Greys', extent=ext, alpha=0.5)
    picture_axes(ax)
    centres: List[np.ndarray] = []
    pts: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lattice: str
    for lattice, marker in (('main', 'o'), ('offset', 's')):
        s_map, shift = w['lattice'][(p.rotation, lattice)]
        xs, ys = grid.lattice_origins_l0(lattice)
        n_r, n_c = (int(v) for v in s_map.shape)
        gx, gy = np.meshgrid(xs[:n_c], ys[:n_r])
        c: np.ndarray = demo.crop_px(np.stack([gx.ravel() + wt * p.ds / 2.0, gy.ravel() + ht * p.ds / 2.0], axis=1), x0, y0, p.ds)
        sc: np.ndarray = s_map.numpy().ravel()
        sh: np.ndarray = np.asarray(shift, np.float64).reshape(-1, 2)
        keep: np.ndarray = np.isfinite(sc) & (np.abs(c[:, 0] - t[0]) <= half) & (np.abs(c[:, 1] - t[1]) <= half)
        pts[lattice] = (c[keep], sc[keep], sh[keep])
        centres.append(c[keep])
    allsc: np.ndarray = np.concatenate([v[1] for v in pts.values()])
    sc_im = None
    for lattice, marker in (('main', 'o'), ('offset', 's')):
        c, sc, sh = pts[lattice]
        sc_im = ax.scatter(c[:, 0], c[:, 1], c=sc, cmap='viridis', vmin=float(allsc.min()), vmax=float(allsc.max()), marker=marker, s=90, edgecolors='#1a1a1a',
                           label=f'{lattice} lattice window centre')
        ax.quiver(c[:, 0], c[:, 1], sh[:, 0], sh[:, 1], angles='xy', scale_units='xy', scale=1, color='#1a1a1a', width=0.003)
    allc: np.ndarray = np.concatenate(centres)
    near: np.ndarray = allc[int(np.argmin(np.hypot(allc[:, 0] - t[0], allc[:, 1] - t[1])))]
    ax.plot(t[0], t[1], '*', color=demo.C_TRUE, ms=18, mec='white', label='confirmed place')
    ax.plot(near[0], near[1], 'o', ms=22, mfc='none', mec=demo.C_TRUE, mew=2, label='lattice window nearest the confirmed place')
    ax.set(xlim=(t[0] - half, t[0] + half), ylim=(t[1] + half, t[1] - half), xlabel='x (level px)', ylabel='y (level px)')
    fig.colorbar(sc_im, ax=ax, label='the lattice window\'s read score')
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, loc='outside lower center', ncol=2)
    demo.suptitle(fig, f'{p.role}: rotation {p.rotation} lattice windows (colour: the best score within half a tile; arrow: the shift (dx, dy) to it, level px)')
    path: Path = demo.save_checked(fig, out / f'3_{p.role}_lattice')
    plt.close(fig)
    return path


def fig_list(out: Path, p: Pick, w: Dict[str, Any], rows: pd.DataFrame, reader: SlideReader) -> Path:
    """4: the list on the crop and by rank, then the photo beside the rank 1 window's scan and the true window's."""
    thumb: np.ndarray = w['thumb']
    sf: float = thumb.shape[1] / float(w['crop_hw'][1])
    top: pd.DataFrame = rows.head(TOP_SHOW)
    xy: np.ndarray = list_xy(w, p, top) * sf
    t: np.ndarray = true_xy(w, p) * sf
    ht, wt = w['photo_hw'][p.rotation]
    r1: pd.Series = rows.iloc[0]
    rank1_hw: Tuple[int, int] = w['photo_hw'][int(r1['rotation'])]
    pa: float = float(wt) / float(ht)                                              # the pictures' width over height: each column is as wide as its picture
    ra: float = float(rank1_hw[1]) / float(rank1_hw[0])
    ta: float = float(thumb.shape[1]) / float(thumb.shape[0])
    low: float = 3.6                                                               # the second row's picture height, inches
    widths: List[float] = [low * pa, low * ra, low * pa]
    up: float = min(7.0, (widths[0] + widths[1]) / ta)                             # the crop's thumbnail spans two columns
    fig = plt.figure(figsize=(sum(widths) + 0.8, up + low + 2.6), layout='constrained')
    gs = fig.add_gridspec(2, 3, width_ratios=widths, height_ratios=[up, low])
    a0 = fig.add_subplot(gs[0, 0:2])
    a0.imshow(thumb)
    picture_axes(a0)
    demo.bare(a0)
    k: int
    for k in range(len(top)):
        rot: int = int(top['rotation'].iloc[k])
        hh, ww = w['photo_hw'][rot]
        a0.add_patch(Rectangle((xy[k, 0] - ww * sf / 2, xy[k, 1] - hh * sf / 2), ww * sf, hh * sf, fill=False, ec=demo.ROT_COLOURS[rot], lw=1.8))
        a0.text(xy[k, 0], xy[k, 1], str(int(top['rank'].iloc[k])), color=demo.ROT_COLOURS[rot], fontsize=10, fontweight='bold', ha='center', va='center',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
    a0.add_patch(Rectangle((t[0] - wt * sf / 2, t[1] - ht * sf / 2), wt * sf, ht * sf, fill=False, ec=demo.C_TRUE, lw=2.5, ls='--'))
    cached: pd.DataFrame = cached_in_crop(w)
    cxy: np.ndarray = cached_xy(w, p, cached) * sf
    for k in range(len(cached)):
        hh, ww = w['photo_hw'][int(cached['rotation'].iloc[k])]
        a0.add_patch(Rectangle((cxy[k, 0] - ww * sf / 2, cxy[k, 1] - hh * sf / 2), ww * sf, hh * sf, fill=False, ec=demo.C_RIVAL, lw=2.2, ls=':'))
        a0.text(cxy[k, 0], cxy[k, 1], str(int(cached['rank'].iloc[k])), color=demo.C_RIVAL, fontsize=10, fontweight='bold', ha='center', va='center',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
    handles: List[Line2D] = [Line2D([], [], color=demo.ROT_COLOURS[r], lw=2, label=f'rotation {r}') for r in ROTATIONS]
    handles.append(Line2D([], [], color=demo.C_TRUE, lw=2.5, ls='--', label='the true window'))
    if len(cached):
        handles.append(Line2D([], [], color=demo.C_RIVAL, lw=2.2, ls=':', label='ranked above the true window in the whole slide\'s list (rank there)'))
    fig.legend(handles=handles, fontsize=8, loc='outside lower center', ncol=3)
    demo.panel_title(a0, f'the crop\'s list, first {TOP_SHOW} windows (rank in the crop)', widths[0] + widths[1])
    a1 = fig.add_subplot(gs[0, 2])
    a1.plot(np.arange(1, len(rows) + 1), rows['score'].to_numpy(), color=demo.C_TOP, lw=2, label='score by rank in the crop')
    crop_rank: Optional[int] = w['crop_rank']
    if crop_rank is not None:
        a1.axvline(crop_rank, color=demo.C_TRUE, lw=2, label=f'the true place: rank {crop_rank} in the crop')
    a1.axhline(float(w['true_score']), color=demo.C_TRUE, lw=1.5, ls='--', label=f'the true window\'s score on the crop: {float(w["true_score"]):.4f}')
    if int(w['rival_rank']) >= 1:
        rival_score: float = float(w['above'].set_index('rank').loc[int(w['rival_rank']), 're_score'])
        a1.axhline(rival_score, color=demo.C_RIVAL, lw=1.5, ls='--', label=f'the rival window\'s score on the crop: {rival_score:.4f}')
    a1.set(xlabel='rank in the crop\'s list', ylabel='window score', xscale='log')
    demo.panel_title(a1, 'the whole crop\'s list', widths[2])
    a1.legend(fontsize=8)
    a2 = fig.add_subplot(gs[1, 0])
    a2.imshow(demo.turned(p.photo, p.rotation))
    demo.panel_title(a2, f'the photo turned by {p.rotation} deg ({wt} x {ht} px)', widths[0])
    a3 = fig.add_subplot(gs[1, 1])
    a3.imshow(read_window(p, reader, np.array([r1['centre_x'], r1['centre_y']]), rank1_hw))
    demo.panel_title(a3, f'rank 1 in the crop: rotation {int(r1["rotation"])}, score {float(r1["score"]):.4f}', widths[1])
    a3.set_xlabel(demo.wrap(f'{float(r1["d"]):.0f} level-0 px from the confirmed place', widths[1], 10.0))
    a4 = fig.add_subplot(gs[1, 2])
    a4.imshow(read_window(p, reader, np.array(p.centre_l0), (ht, wt)))
    demo.panel_title(a4, 'the true window (the photo\'s size, unscaled)', widths[2])
    for a in (a2, a3, a4):
        picture_axes(a)
        demo.bare(a)
    demo.suptitle(fig, f'{p.role}: the list of the crop')
    path: Path = demo.save_checked(fig, out / f'4_{p.role}_list')
    plt.close(fig)
    return path


def fig_rival(out: Path, p: Pick, w: Dict[str, Any], reader: SlideReader) -> Path:
    """5: the cached window that ranks above the true one: where it lies, both windows' scores on the map, and both windows' scans beside the photo."""
    cell: int = CFG.cell
    a: pd.DataFrame = w['above']
    rv: pd.Series = a[a['rank'] == int(w['rival_rank'])].iloc[0]
    rot: int = int(rv['rotation'])
    rh, rw = w['photo_hw'][rot]
    ht, wt = w['photo_hw'][p.rotation]
    thumb: np.ndarray = w['thumb']
    sf: float = thumb.shape[1] / float(w['crop_hw'][1])
    t: np.ndarray = true_xy(w, p)
    rxy: np.ndarray = cached_xy(w, p, a[a['rank'] == int(w['rival_rank'])])[0]
    rc_l0: np.ndarray = np.array([float(rv['x0']) + rw * p.ds / 2.0, float(rv['y0']) + rh * p.ds / 2.0])
    d_rot: np.ndarray = dense_of(w, rot)
    d_true: np.ndarray = dense_of(w, p.rotation)
    lo: float = float(min(np.nanmin(d_rot), np.nanmin(d_true)))
    hi: float = float(max(np.nanmax(d_rot), np.nanmax(d_true)))
    ext: List[float] = [0, d_rot.shape[1] * cell, d_rot.shape[0] * cell, 0]
    half: float = VIEW_CELLS * cell / 2.0
    pa: float = float(wt) / float(ht)                                              # the pictures' width over height: each column is as wide as its picture
    ra: float = float(rw) / float(rh)
    low: float = 3.4                                                               # the second row's picture height, inches
    widths: List[float] = [low * ra, low * ra, low * pa, low * pa]
    ta: float = float(thumb.shape[1]) / float(thumb.shape[0])
    up: float = min(5.0, (widths[0] + widths[1]) / ta)                             # the crop's thumbnail spans two columns
    fig = plt.figure(figsize=(sum(widths) + 1.6, up + low + 2.8), layout='constrained')
    gs = fig.add_gridspec(2, 4, width_ratios=widths, height_ratios=[up, low])
    a0 = fig.add_subplot(gs[0, 0:2])
    a0.imshow(thumb)
    a0.add_patch(Rectangle((t[0] * sf - wt * sf / 2, t[1] * sf - ht * sf / 2), wt * sf, ht * sf, fill=False, ec=demo.C_TRUE, lw=2.5, ls='--'))
    a0.add_patch(Rectangle((rxy[0] * sf - rw * sf / 2, rxy[1] * sf - rh * sf / 2), rw * sf, rh * sf, fill=False, ec=demo.C_RIVAL, lw=2.5, ls='--'))
    a0.plot([t[0] * sf, rxy[0] * sf], [t[1] * sf, rxy[1] * sf], color=demo.C_RIGID, lw=1.5)
    a0.text((t[0] + rxy[0]) * sf / 2, (t[1] + rxy[1]) * sf / 2, f'{float(rv["d_px"]):.0f} px = {float(rv["d_fov"]):.2f} FoV', color=demo.C_RIGID, fontsize=9,
            ha='center', va='bottom', bbox=dict(fc='white', ec='none', alpha=0.7, pad=1), clip_on=True)
    picture_axes(a0)
    demo.bare(a0)
    demo.panel_title(a0, 'the crop: the true window and the rival window (distance between the centres, level-0 px)', widths[0] + widths[1])
    a1 = fig.add_subplot(gs[0, 2])
    a2 = fig.add_subplot(gs[0, 3])
    im = None
    ax_z: Any
    d_z: np.ndarray
    c_px: np.ndarray
    mark: str
    colour: str
    title: str
    for ax_z, d_z, c_px, mark, colour, title in ((a1, d_rot, rxy, 'D', demo.C_RIVAL, f'the rival\'s rotation {rot}'),
                                                 (a2, d_true, t, '*', demo.C_TRUE, f'the true window\'s rotation {p.rotation}')):
        im = ax_z.imshow(d_z, cmap='viridis', extent=ext, vmin=lo, vmax=hi)
        picture_axes(ax_z)
        ax_z.plot(c_px[0], c_px[1], mark, color=colour, ms=12, mec='white')
        ax_z.set(xlim=(c_px[0] - half, c_px[0] + half), ylim=(c_px[1] + half, c_px[1] - half), xlabel='x (level px)')
        demo.panel_title(ax_z, f'window score, {title}: {VIEW_CELLS} cells round the window', widths[2])
    a1.set_ylabel('y (level px)')
    fig.colorbar(im, ax=[a1, a2], label='window score', shrink=0.85)
    b0 = fig.add_subplot(gs[1, 0])
    b0.imshow(demo.turned(p.photo, rot))
    demo.panel_title(b0, f'the photo turned by {rot} deg', widths[0])
    b1 = fig.add_subplot(gs[1, 1])
    b1.imshow(read_window(p, reader, rc_l0, (rh, rw)))
    demo.panel_title(b1, 'the rival window\'s scan', widths[1])
    b2 = fig.add_subplot(gs[1, 2])
    b2.imshow(demo.turned(p.photo, p.rotation))
    demo.panel_title(b2, f'the photo turned by {p.rotation} deg', widths[2])
    b3 = fig.add_subplot(gs[1, 3])
    b3.imshow(read_window(p, reader, np.array(p.centre_l0), (ht, wt)))
    demo.panel_title(b3, 'the true window\'s scan', widths[3])
    b: Any
    for b in (b0, b1, b2, b3):
        picture_axes(b)
        demo.bare(b)
    fig.legend(handles=[Line2D([], [], color=demo.C_TRUE, lw=2.5, ls='--', label='the true window'),
                        Line2D([], [], color=demo.C_RIVAL, lw=2.5, ls='--', label='the rival window')], fontsize=8, loc='outside lower center', ncol=2)
    demo.suptitle(fig, f'{p.role}: the window ranked {int(rv["rank"])} in the whole slide\'s list (rotation {rot}), {float(rv["d_px"]):.0f} level-0 px = '
                       f'{float(rv["d_fov"]):.2f} FoV from the true place; score cached {float(rv["score"]):.4f}, on the crop {float(rv["re_score"]):.4f}; the true window '
                       f'(rank {int(w["true_cached"]["rank"])}): cached {float(w["true_cached"]["score"]):.4f}, on the crop {float(w["true_score"]):.4f}')
    path: Path = demo.save_checked(fig, out / f'5_{p.role}_rival')
    plt.close(fig)
    return path


def main() -> int:
    out: Path = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    results: Path = demo.results_of(out)
    written: List[Path] = []
    p: Pick
    ar: pd.Series
    for p in demo.picks(results):
        w: Dict[str, Any] = demo.load_walk(results, p.role)
        rows: pd.DataFrame = demo.walk_list(w)
        r1: pd.Series = rows.iloc[0]
        crop_rank: Optional[int] = w['crop_rank']
        cr_score: str = 'none' if crop_rank is None else f'{float(rows["score"].iloc[crop_rank - 1]):.4f}'
        print(f'{p.role}: list {len(rows)} windows (ranks in the crop); the true place at crop rank {crop_rank}, score {cr_score}; rank 1: score '
              f'{float(r1["score"]):.4f}, rotation {int(r1["rotation"])}, {float(r1["d"]):.0f} level-0 px from the confirmed place; the photo\'s rank in the '
              f'whole slide\'s list (cache): {p.slide_rank}', flush=True)
        reader: SlideReader = demo.open_reader(p)
        above: pd.DataFrame = w['above']
        print(f'{p.role}: {len(above)} windows rank above the true one in the whole slide\'s list (cache ranks), {len(cached_in_crop(w))} wholly in the crop; '
              f'true place on the crop: score {float(w["true_score"]):.4f} (cached {float(w["true_cached"]["score"]):.4f})', flush=True)
        if len(above):
            print(f'  {"rank":>6} {"rot":>4} {"d_fov":>6} {"in_crop":>8} {"cache":>8} {"crop":>8}', flush=True)
        for _, ar in above.iterrows():
            print(f'  {int(ar["rank"]):>6} {int(ar["rotation"]):>4} {float(ar["d_fov"]):>6.2f} {str(bool(ar["in_crop"])):>8} {float(ar["score"]):>8.4f} '
                  f'{float(ar["re_score"]):>8.4f}', flush=True)
        written += [fig_score_map(out, p, w, rows), fig_score_hist(out, p, w, rows), fig_lattice(out, p, w), fig_list(out, p, w, rows, reader)]
        if int(w['rival_rank']) >= 1:
            written.append(fig_rival(out, p, w, reader))
    print(f'wrote {[q.name for q in written]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
