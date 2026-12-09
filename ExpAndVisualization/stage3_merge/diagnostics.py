"""The diagnostics of the stage 3 lines (box sizes, how far the answer moves with the read scale, the stage 3 time against the outcome, the two lists of a Cascaded List):
one frame each, from the rows `rows.py` read. Pure pandas / numpy: nothing is drawn here, the counts of `core/screening.py` are the ones `long` holds."""
from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import mcnemar
from ExpAndVisualization.core.screening import FOUND_NCC, Key
from ExpAndVisualization.stage3_merge.rows import CASCADE_COLUMN, LineRows

NAN: float = float('nan')
BOX_GROUPS: Tuple[str, ...] = ('1 window', '2-5x', '>5x')
OUTCOMES: Dict[str, str] = {'first': 'found at the first candidate', 'later': 'found further down the list', 'missed': 'not found'}   # column suffix -> label
TIME_TOL: float = 1e-6                     # the parts of a photo's time add up to the counts' mean within this (relative)


def box_group(ratio: np.ndarray, edges: Tuple[float, float]) -> np.ndarray:
    """BOX_GROUPS[0] where ratio <= edges[0], BOX_GROUPS[1] where <= edges[1], else BOX_GROUPS[2]."""
    return np.where(ratio <= edges[0], BOX_GROUPS[0], np.where(ratio <= edges[1], BOX_GROUPS[1], BOX_GROUPS[2]))


def share(k: int, n: int) -> float:
    """k / n, NaN where n is 0."""
    return k / n if n else NAN


def box_size(rows: Dict[str, LineRows], unit_key: str, keys: Tuple[str, ...], edges: Tuple[float, float]) -> pd.DataFrame:
    """The checked candidates of each line of `keys` by box size, the size as crop area / the photo's single-window area (the smallest crop_w0 x crop_h0 of the photo's
    rows in line `unit_key`). Columns: line, row, col, group, n_checked, n_confirmed, share_confirmed, n_found, n_found_total, share_of_found, n_found_unmatched,
    photos_without_unit. A candidate is confirmed at NCC >= FOUND_NCC; n_found = the found photos whose answer is a candidate of the group."""
    unit_o: pd.DataFrame = rows[unit_key].outputs[rows[unit_key].outputs['rank'].notna()]
    unit: pd.DataFrame = (unit_o['crop_w0'] * unit_o['crop_h0']).groupby([unit_o['slide'], unit_o['index']]).min().rename('unit').reset_index()
    out: List[Dict[str, Any]] = []
    key: str
    for key in keys:
        r: LineRows = rows[key]
        o: pd.DataFrame = r.outputs[r.outputs['rank'].notna()]
        if o.duplicated(['slide', 'index', 'rank']).any():
            raise SystemExit(f'{key}: a candidate rank twice in one photo')
        o = o.merge(unit, on=['slide', 'index'], how='left')
        no_unit: int = o.loc[o['unit'].isna(), ['slide', 'index']].drop_duplicates().shape[0]
        o = o[o['unit'].notna()]
        group: np.ndarray = box_group((o['crop_w0'] * o['crop_h0'] / o['unit']).to_numpy(dtype=float), edges)
        confirmed: np.ndarray = o['confidence'].astype(float).to_numpy() >= FOUND_NCC        # NaN is never confirmed
        won: pd.DataFrame = r.answers[r.answers['found']][['slide', 'index', 'rank']]
        hit: pd.DataFrame = won.merge(o.assign(group=group)[['slide', 'index', 'rank', 'group']], on=['slide', 'index', 'rank'], how='left')
        n_found_total: int = len(hit)
        unmatched: int = int(hit['group'].isna().sum())
        g: str
        for g in BOX_GROUPS:
            n_c: int = int((group == g).sum())
            n_k: int = int(((group == g) & confirmed).sum())
            n_f: int = int((hit['group'] == g).sum())
            out.append({'line': key, 'row': r.line.row, 'col': r.line.col, 'group': g, 'n_checked': n_c, 'n_confirmed': n_k, 'share_confirmed': share(n_k, n_c),
                        'n_found': n_f, 'n_found_total': n_found_total, 'share_of_found': share(n_f, n_found_total), 'n_found_unmatched': unmatched,
                        'photos_without_unit': no_unit})
    return pd.DataFrame(out)


def answer_move(rows: Dict[str, LineRows], pairs: Tuple[Tuple[str, str], ...]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(per photo, summary) of each pair (first, second) of lines on the same photos.
    per photo (every photo both lines answered): pair, slide, index, found_first, found_second, ncc_first, ncc_second, dist (level-0 px between the two answers' (x0, y0);
    NaN unless both found).
    summary: pair, first, second, photos, n_both, n_only_first, n_only_second, n_neither, mcnemar_p, dist_median, dist_p90, dist_max, share_dist0,
    ncc_first_median, ncc_second_median, ncc_first_mean, ncc_second_mean (the NCCs and distances on the photos both found).
    The counts are on the photos of the sample (both lines must have the same `photos`, else SystemExit): n_neither = photos found by neither."""
    per_photo: List[pd.DataFrame] = []
    summary: List[Dict[str, Any]] = []
    a: str
    b: str
    for a, b in pairs:
        A: LineRows = rows[a]
        B: LineRows = rows[b]
        if A.photos != B.photos:
            raise SystemExit(f'{a} and {b} count different photos')
        label: str = f'{a} → {b}'
        m: pd.DataFrame = A.answers.merge(B.answers, on=['slide', 'index'], suffixes=('_1', '_2'))
        both: pd.Series = m['found_1'] & m['found_2']
        dist: np.ndarray = np.where(both, np.hypot(m['x0_1'] - m['x0_2'], m['y0_1'] - m['y0_2']), np.nan)
        per_photo.append(pd.DataFrame({'pair': label, 'slide': m['slide'], 'index': m['index'], 'found_first': m['found_1'], 'found_second': m['found_2'],
                                       'ncc_first': m['confidence_1'], 'ncc_second': m['confidence_2'], 'dist': dist}))
        fa: Set[Key] = A.found
        fb: Set[Key] = B.found
        only1: int = len(fa - fb)
        only2: int = len(fb - fa)
        d: np.ndarray = dist[np.isfinite(dist)]
        n1: np.ndarray = m.loc[both, 'confidence_1'].to_numpy(dtype=float)
        n2: np.ndarray = m.loc[both, 'confidence_2'].to_numpy(dtype=float)
        summary.append({'pair': label, 'first': a, 'second': b, 'photos': len(A.photos), 'n_both': len(fa & fb), 'n_only_first': only1, 'n_only_second': only2,
                        'n_neither': len(A.photos - fa - fb), 'mcnemar_p': mcnemar(only1, only2),
                        'dist_median': float(np.median(d)) if len(d) else NAN, 'dist_p90': float(np.quantile(d, 0.9)) if len(d) else NAN,
                        'dist_max': float(d.max()) if len(d) else NAN, 'share_dist0': float(np.mean(d == 0)) if len(d) else NAN,
                        'ncc_first_median': float(np.median(n1)) if len(n1) else NAN, 'ncc_second_median': float(np.median(n2)) if len(n2) else NAN,
                        'ncc_first_mean': float(n1.mean()) if len(n1) else NAN, 'ncc_second_mean': float(n2.mean()) if len(n2) else NAN})
    return pd.concat(per_photo, ignore_index=True), pd.DataFrame(summary)


def outcome_of(photo: Key, found: Set[Key], rank_of: Dict[Key, float]) -> str:
    """The key of OUTCOMES a photo falls under: found at the first candidate (stage 2 rank 1), found further down the list, or not found."""
    if photo not in found:
        return 'missed'
    return 'first' if rank_of[photo] == 1 else 'later'


def time_found(rows: Dict[str, LineRows], long: pd.DataFrame) -> pd.DataFrame:
    """A line a row (table-file order): the counts' numbers (found, needed, rate, lo95, hi95, t_stage3_s from `long`, one source with the count table) and the
    photo's stage 3 time split by its outcome. Columns: line, row, col, found, needed, rate, lo95, hi95, t_stage3_s, photos_timed, then for k in OUTCOMES: n_<k>, t_<k>_s
    (the sum of the times of the photos of outcome k / photos_timed: the parts add up to the mean)."""
    out: List[Dict[str, Any]] = []
    key: str
    r: LineRows
    for key, r in rows.items():
        t: pd.Series = r.outputs.groupby(['slide', 'index'])['t_s'].first()      # the photo's stage 3 wall time, written on every row of the photo
        rank_of: Dict[Key, float] = {(str(s), int(i)): float(k) for s, i, k in zip(r.answers['slide'], r.answers['index'], r.answers['rank'])}
        outcome: np.ndarray = np.array([outcome_of((str(s), int(i)), r.found, rank_of) for s, i in t.index])
        n: int = len(t)
        counts: pd.Series = long[long['stage3'] == key].iloc[0]
        parts: Dict[str, float] = {k: float(t.to_numpy(dtype=float)[outcome == k].sum()) / n for k in OUTCOMES}
        total: float = float(counts['t_stage3_s'])
        if abs(sum(parts.values()) - total) > TIME_TOL * max(1.0, total):
            raise SystemExit(f'{key}: the parts of the stage 3 time sum to {sum(parts.values())}, the counts say {total}')
        row: Dict[str, Any] = {'line': key, 'row': r.line.row, 'col': r.line.col, 'found': counts['found'], 'needed': counts['needed'], 'rate': counts['rate'],
                               'lo95': counts['lo95'], 'hi95': counts['hi95'], 't_stage3_s': total, 'photos_timed': n}
        k: str
        for k in OUTCOMES:
            row[f'n_{k}'] = int((outcome == k).sum())
            row[f't_{k}_s'] = parts[k]
        out.append(row)
    return pd.DataFrame(out)


def cascade_lists(rows: Dict[str, LineRows]) -> pd.DataFrame:
    """The lines whose output has CASCADE_COLUMN (a two-list stage 3; no name test): line, row, col, photos (with output rows), second_list_photos (a row with
    list_pass == 2: the first list did not find it), found, found_first_list, found_second_list, t_first_only_s (mean time of the photos the first list ended),
    t_second_s (mean time of the photos that reached the second list). Every found photo must have an output row (else SystemExit)."""
    out: List[Dict[str, Any]] = []
    key: str
    r: LineRows
    for key, r in rows.items():
        if CASCADE_COLUMN not in r.outputs.columns:
            continue
        g: Any = r.outputs.groupby(['slide', 'index'])
        reached: pd.Series = g[CASCADE_COLUMN].max() == 2
        t: pd.Series = g['t_s'].first()
        second: Set[Key] = {(str(s), int(i)) for (s, i), v in reached.items() if v}
        if not r.found <= {(str(s), int(i)) for s, i in reached.index}:
            raise SystemExit(f'{key}: a found photo has no output row')
        out.append({'line': key, 'row': r.line.row, 'col': r.line.col, 'photos': len(reached), 'second_list_photos': len(second), 'found': len(r.found),
                    'found_first_list': len(r.found - second), 'found_second_list': len(r.found & second),
                    't_first_only_s': float(t[~reached].mean()), 't_second_s': float(t[reached].mean())})
    return pd.DataFrame(out)


def with_cascade(long: pd.DataFrame, cascade: pd.DataFrame) -> pd.DataFrame:
    """`long` with the columns second_list_photos and found_second_list (NaN on the lines that are not two-list), joined on stage3 = line."""
    extra: pd.DataFrame = cascade[['line', 'second_list_photos', 'found_second_list']]
    return long.merge(extra, left_on='stage3', right_on='line', how='left').drop(columns='line')
