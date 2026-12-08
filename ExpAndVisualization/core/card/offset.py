"""The offset curves of C5 and D2: per (row, recipe, stratum) the mean z and the share within the top OFFSET_K of the true place at the centre and at each soft
radius, the rank-OFFSET_K line, the confusers' band and the lattice weights; Σ p_r · share(r) is R@OFFSET_K_lattice of the rank table (one set of queries: finite
hit<K>_lattice). Reads the per-query frame (`stats.per_query`): z, z_r, hit, hit_r, t come from the card's STATS, nothing is recomputed. Pure numpy and pandas."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ExpAndVisualization.core.card.boot import Boot, wmean
from ExpAndVisualization.core.card.cells import ScoreCell, row_parts
from ExpAndVisualization.core.card.stats import lattice_of, lattice_weights

OFFSET_K: int = 100
OFFSET_COLUMNS: Tuple[str, ...] = ('row', 'recipe', 'stratum', 'feature', 'measure', 'source', 'offset', 'p', 'n', 'n_queries', 'n_rank',
                                   'z', 'z_lo', 'z_hi', 'share', 'share_lo', 'share_hi', 't', 't_lo', 't_hi', 'band_lo', 'band_mid', 'band_hi',
                                   'lattice_sum', 'R_lattice')
Lattice = Tuple[Tuple[int, ...], np.ndarray]          # (radii, p float [1 + R]) of a feature's score files


def lattice_by_feature(cells: Sequence[ScoreCell]) -> Dict[str, Lattice]:
    """feature -> its radii and lattice weights (`lattice_weights(radii, *lattice_of(c))`); every file of a feature must agree (a ValueError names the feature otherwise)."""
    out: Dict[str, Lattice] = {}
    c: ScoreCell
    for c in cells:
        radii: Tuple[int, ...] = tuple(int(r) for r in c.meta['radii'])
        p: np.ndarray = lattice_weights(list(radii), *lattice_of(c))
        if c.feature in out:
            if out[c.feature][0] != radii or not np.array_equal(out[c.feature][1], p):
                raise ValueError(f'{c.feature}: its score files differ in radii or lattice (cell {c.cell})')
            continue
        out[c.feature] = (radii, p)
    return out


def offset_curve(pq: pd.DataFrame, band: pd.DataFrame, wanted: Sequence[Tuple[str, str]], groups: Sequence[str], lattice: Mapping[str, Lattice]) -> pd.DataFrame:
    """One row per (recipe, row id) of `wanted`, stratum of `groups` and offset (0, then each radius): see OFFSET_COLUMNS. The queries are the stratum's with a finite
    hit<K>_lattice (each weighing its `qweight`, as the rank table's strata); z and share are the weighted means with the slide-bootstrap interval (`Boot`, as the rank table);
    `n` = queries with a finite value at that offset; `n_rank` = the stratum's queries with a finite centre hit (the rank table's R@K set); t = the mean of t<K>;
    band_* from `band` (`confuser_band`; NaN where absent); lattice_sum = Σ p · share over the offsets with p > 0 (= R_lattice, the mean of hit<K>_lattice)."""
    k: int = OFFSET_K
    rows: List[Dict[str, Any]] = []
    bands: Dict[Tuple[str, str, str], pd.Series] = {(str(b['row']), str(b['recipe']), str(b['stratum'])): b for _, b in band.iterrows()}
    recipe: str
    rid: str
    for recipe, rid in wanted:
        f_all: pd.DataFrame = pq[(pq['recipe'] == recipe) & (pq['row'] == rid)]
        if not len(f_all):
            continue                                              # the row is not in the score files read (a dropped feature, a source without this recipe)
        feature: str
        measure: str
        source: str
        feature, measure, source = row_parts(rid)
        radii: Tuple[int, ...]
        p: np.ndarray
        radii, p = lattice[feature]
        g: str
        for g in groups:
            in_g: pd.DataFrame = f_all[f_all['group'] == g]
            f: pd.DataFrame = in_g[np.isfinite(in_g[f'hit{k}_lattice'].to_numpy(np.float64))]
            if not len(f):
                continue
            w: np.ndarray = f['qweight'].to_numpy(np.float64)
            boot: Boot = Boot(f['slide'].to_numpy())
            t: np.ndarray = f[f't{k}'].to_numpy(np.float64)
            t_lo: float
            t_hi: float
            t_lo, t_hi = boot.interval(t, w)
            b: Optional[pd.Series] = bands.get((rid, recipe, g))
            head: Dict[str, Any] = {'row': rid, 'recipe': recipe, 'stratum': g, 'feature': feature, 'measure': measure, 'source': source,
                                    'n_queries': len(f), 'n_rank': int(np.isfinite(in_g[f'hit{k}'].to_numpy(np.float64)).sum()),
                                    't': wmean(t, w), 't_lo': t_lo, 't_hi': t_hi,
                                    'band_lo': float(b['band_lo']) if b is not None else float('nan'),
                                    'band_mid': float(b['band_mid']) if b is not None else float('nan'),
                                    'band_hi': float(b['band_hi']) if b is not None else float('nan'),
                                    'R_lattice': wmean(f[f'hit{k}_lattice'].to_numpy(np.float64), w)}
            steps: List[Tuple[int, str, str, float]] = [(0, 'z', f'hit{k}', float(p[0]))] + [(r, f'z_r{r}', f'hit{k}_r{r}', float(p[1 + i])) for i, r in enumerate(radii)]
            part: List[Dict[str, Any]] = []
            off: int
            zc: str
            hc: str
            pw: float
            for off, zc, hc, pw in steps:
                z: np.ndarray = f[zc].to_numpy(np.float64)
                h: np.ndarray = f[hc].to_numpy(np.float64)
                z_lo: float
                z_hi: float
                z_lo, z_hi = boot.interval(z, w)
                s_lo: float
                s_hi: float
                s_lo, s_hi = boot.interval(h, w)
                part.append({**head, 'offset': off, 'p': pw, 'n': int(np.isfinite(h).sum()), 'z': wmean(z, w), 'z_lo': z_lo, 'z_hi': z_hi,
                             'share': wmean(h, w), 'share_lo': s_lo, 'share_hi': s_hi})
            lattice_sum: float = float(sum(row['p'] * row['share'] for row in part if row['p'] > 0.0))
            row: Dict[str, Any]
            for row in part:
                row['lattice_sum'] = lattice_sum
            rows += part
    return pd.DataFrame(rows, columns=list(OFFSET_COLUMNS))
