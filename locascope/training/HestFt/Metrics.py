'''What a HestFt run reports, with no threshold and no verdict: numbers for the user to read next to the masks in the demo.

    row = compare_masks(S, H, U, T)              # one slide: a mask S against HEST's H, uni2_pca's U and the teacher's T (bool planes, one grid)
    stats = crop_stats(pred, lab, hest)          # one batch of crops: how the prediction sits on the teacher's labels
    lines = summarise(rows)                      # text: totals and per-slide lists by ds, arm and stain

THE THREE THINGS TO READ (the user, 2026-11-22). Ki67: how much LESS tissue the new mask holds than uni2_pca (`S_over_U`, `U_not_in_S`) and how much MORE
than the old HEST (`S_over_H`, `added_over_H`). HE: whether the new mask is worse than the old HEST -- its agreement (`iou_SH`) and its area difference,
with the over-marked (`added_over_H`: S and not H) and under-marked (`under_of_H`: H and not S) cells of every slide listed.
'''
from __future__ import annotations

import csv
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float('nan')


def compare_masks(S: np.ndarray, H: np.ndarray, U: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Counts (cells) and ratios of mask `S` against HEST `H` and, when given, uni2_pca `U` and the teacher's tissue `T`. All planes bool, one grid."""
    n: int = S.size
    n_s: int = int(np.count_nonzero(S))
    n_h: int = int(np.count_nonzero(H))
    both: int = int(np.count_nonzero(S & H))
    added: int = int(np.count_nonzero(S & ~H))
    under: int = int(np.count_nonzero(H & ~S))
    row: Dict[str, Any] = dict(cells=n, n_S=n_s, n_H=n_h, frac_S=_div(n_s, n), frac_H=_div(n_h, n), S_over_H=_div(n_s, n_h),
                               added_cells=added, under_cells=under, added_over_H=_div(added, n_h), under_of_H=_div(under, n_h),
                               iou_SH=_div(both, n_s + n_h - both))
    if U is not None:
        n_u: int = int(np.count_nonzero(U))
        row.update(n_U=n_u, frac_U=_div(n_u, n), S_over_U=_div(n_s, n_u), U_not_in_S=_div(int(np.count_nonzero(U & ~S)), n_u))
    if T is not None:
        both_t: int = int(np.count_nonzero(S & T))
        n_t: int = int(np.count_nonzero(T))
        row.update(n_T=n_t, iou_ST=_div(both_t, n_s + n_t - both_t))
    return row


def crop_stats(pred: np.ndarray, lab: np.ndarray, hest: np.ndarray) -> Dict[str, float]:
    """Counts of a batch of crops: `pred` bool tissue, `lab` uint8 {0, 1, 255}, `hest` bool. Recall on the cells the teacher added (label 1, not HEST),
    the share of HEST's tissue kept, the share of background-labelled cells called tissue."""
    added: np.ndarray = (lab == 1) & ~hest
    bg: np.ndarray = lab == 0
    return dict(added_cells=float(added.sum()), added_hit=float((pred & added).sum()),
                hest_cells=float(hest.sum()), hest_kept=float((pred & hest).sum()),
                bg_cells=float(bg.sum()), bg_called=float((pred & bg).sum()))


def ratios(counts: Dict[str, float]) -> Dict[str, float]:
    """`added_recall`, `hest_retention`, `bg_false_pos` of summed `crop_stats` counts."""
    return dict(added_recall=_div(counts['added_hit'], counts['added_cells']), hest_retention=_div(counts['hest_kept'], counts['hest_cells']),
                bg_false_pos=_div(counts['bg_called'], counts['bg_cells']))


def write_rows(rows: Sequence[Dict[str, Any]], path: str) -> None:
    """Every row, the union of the columns (first-seen order), as a tab-separated file."""
    cols: List[str] = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=cols, delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def _pct(x: float) -> str:
    return 'nan' if x != x else f'{100 * x:.1f}%'


def summarise(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Text lines. For every arm and stain: the totals (summed cells) and each slide. Ki67 lines carry S/U and S/H; HE lines carry the agreement with
    HEST and the over- and under-marked share, every slide listed."""
    lines: List[str] = []
    for ds in dict.fromkeys(r['ds'] for r in rows):
        for arm in dict.fromkeys(r['arm'] for r in rows if r['ds'] == ds):
            for stain in dict.fromkeys(r['stain'] for r in rows if r['ds'] == ds and r['arm'] == arm):
                sel: List[Dict[str, Any]] = [r for r in rows if r['ds'] == ds and r['arm'] == arm and r['stain'] == stain]
                tot = {k: sum(r[k] for r in sel) for k in ('n_S', 'n_H', 'added_cells', 'under_cells') + (('n_U',) if 'n_U' in sel[0] else ())}
                head: str = f'== ds {ds:g}  {arm} on {stain}: {len(sel)} slides; tissue cells S/H = {_pct(_div(tot["n_S"], tot["n_H"]))}'
                if 'n_U' in tot:
                    head += f', S/U = {_pct(_div(tot["n_S"], tot["n_U"]))}'
                head += f'; over-marked (S not H) {_pct(_div(tot["added_cells"], tot["n_H"]))} of H, under-marked (H not S) {_pct(_div(tot["under_cells"], tot["n_H"]))} of H'
                lines.append(head)
                for r in sel:
                    item: str = (f'   {r["slide"]}: frac S {_pct(r["frac_S"])} H {_pct(r["frac_H"])}  S/H {_pct(r["S_over_H"])}  over {_pct(r["added_over_H"])}  '
                                 f'under {_pct(r["under_of_H"])}  iou(S,H) {_pct(r["iou_SH"])}')
                    if 'S_over_U' in r:
                        item += f'  S/U {_pct(r["S_over_U"])}  U not in S {_pct(r["U_not_in_S"])}'
                    lines.append(item)
    return lines
