"""The factor card's slots, and their one owner: a place's own candidates (`CardSchedule.points`), the statistics a query is reduced to
(`CardSchedule.reduce`) and where each of them sits in a value row (`CARD_SLOT`). The layout is the layout of the scores' `.npy` (`Files.ScoresStore`): a
`CardConfig` whose layout differs from the default is refused."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch

from locascope.training.Card.CardConfig import CardConfig
from locascope.training.Card.Contract import STRIDE, TILE, Gallery, Place

_LAYOUT: CardConfig = CardConfig()
CARD_RADII: Tuple[int, ...] = _LAYOUT.radii
CARD_DIRS: int = _LAYOUT.dirs
CARD_NEAR: int = _LAYOUT.near
CARD_RANKS: Tuple[int, ...] = _LAYOUT.ranks
CARD_TOP: int = _LAYOUT.top
CARD_N_NEAR: int = (2 * CARD_NEAR + 1) ** 2                              # the lattice tiles of a place's neighbourhood: 25
CARD_N_POINTS: int = 1 + CARD_DIRS * len(CARD_RADII) + CARD_N_NEAR       # a place's own candidates: its centre, the rings, the neighbourhood: 50
CARD_NB0: int = CARD_N_POINTS - CARD_N_NEAR                              # the first slot of the neighbourhood: 25
CARD_CENTRE: int = CARD_N_NEAR // 2                                      # the nearest lattice tile within the neighbourhood: 12
CARD_STATS: Tuple[str, ...] = (('lat', 'best', 'mu', 'sd', 'n_far', 'weight') + tuple(f's{k}' for k in CARD_RANKS)
                               + ('rank_lat', 'rank_best', 'rank_c0', 'wt_max')
                               + tuple(f'top{j}_{w}' for j in range(1, CARD_TOP + 1) for w in ('s', 'dy', 'dx', 'turn', 'gsd')))
CARD_SLOT: Dict[str, int] = {n: CARD_N_POINTS + i for i, n in enumerate(CARD_STATS)}                 # a statistic's slot in a card value row


def overlap(dy: np.ndarray, dx: np.ndarray, scale: Any) -> np.ndarray:
    """The overlap of a lattice tile whose centre is (dy, dx) from the query's centre with the query's footprint (a square of TILE / scale level
    px; the turn is left out): the intersection over TILE x (TILE / scale). 1 = the two squares are the same. `scale`: a float, or an array
    that broadcasts against dy and dx."""
    f: Any = TILE / scale                                                # a float, or an array when the scales are
    lim: Any = np.minimum(float(TILE), f)
    iy: np.ndarray = np.clip((TILE + f) / 2 - np.abs(dy), 0.0, lim)
    ix: np.ndarray = np.clip((TILE + f) / 2 - np.abs(dx), 0.0, lim)
    return iy * ix / (TILE * f)


def t_nanmax(x: torch.Tensor) -> torch.Tensor:
    """The largest non-NaN value of x (a scalar); NaN when there is none."""
    m: torch.Tensor = torch.where(torch.isnan(x), torch.full_like(x, float('-inf')), x).max()
    return torch.where(torch.isinf(m), torch.full_like(m, float('nan')), m)


@dataclass
class CardPlace:
    """A place of a group as `CardSchedule.reduce` and the scoring loop see it: where its own candidates sit in the group's candidate array, which
    of them were read, its conditions' query tiles and its far gallery tiles."""
    place: Place
    pts: np.ndarray               # float64 [50, 2]: the centres of its own candidates (`CardSchedule.points`)
    got: np.ndarray               # bool [50]: which of them were read (a lattice tile also not blank)
    e0: int                       # the first column of its own candidates in the group's candidate array (the gallery's tiles come first)
    queries: Dict[str, Tuple[np.ndarray, float]]
    far: torch.Tensor             # int64 [n_far]: the gallery tiles outside its 5 x 5 neighbourhood (on the device)
    got_t: torch.Tensor           # bool [50] on the device
    nb_dy: np.ndarray             # float64 [25]: its neighbourhood tiles' centres less the place's
    nb_dx: np.ndarray
    nb_dy_t: torch.Tensor         # the same on the device, and the neighbourhood tiles' grey sd
    nb_dx_t: torch.Tensor
    nb_gsd_t: torch.Tensor
    centres: torch.Tensor         # float64 [G, 2], the gallery's, on the device (shared by the group)
    gsd: torch.Tensor             # float32 [G]


class CardSchedule:
    """The factor card's slots: a place's own CARD_N_POINTS candidates (slot 0 = its centre; then CARD_DIRS points on each ring of CARD_RADII; then the
    (2 CARD_NEAR + 1)^2 lattice tiles round the lattice position nearest it, row-major, the middle one = the nearest), then CARD_STATS."""
    n_points: int = CARD_N_POINTS
    n_slots: int = CARD_N_POINTS + len(CARD_STATS)
    lat_slot: int = CARD_NB0 + CARD_CENTRE                                  # the nearest lattice tile (37)

    def __init__(self, cfg: CardConfig) -> None:
        if (cfg.radii, cfg.dirs, cfg.near, cfg.ranks, cfg.top) != (CARD_RADII, CARD_DIRS, CARD_NEAR, CARD_RANKS, CARD_TOP):
            raise ValueError('the slot layout (radii, dirs, near, ranks, top) is the scores\' layout: a CardConfig of another layout is not run')
        self.cfg: CardConfig = cfg

    def points(self, place: Place, g: Gallery) -> np.ndarray:
        """float64 [CARD_N_POINTS, 2]: the centres (y, x) of the place's own candidates."""
        out: np.ndarray = np.empty((CARD_N_POINTS, 2), dtype=np.float64)
        out[0] = (place.cy, place.cx)
        angles: np.ndarray = np.arange(CARD_DIRS) * 2 * np.pi / CARD_DIRS
        k: int = 1
        r: int
        a: float
        for r in CARD_RADII:
            for a in angles:
                out[k] = (place.cy + r * np.sin(a), place.cx + r * np.cos(a))
                k += 1
        ny: float
        nx: float
        ny, nx = g.nearest(place.cy, place.cx)
        steps: np.ndarray = np.arange(-CARD_NEAR, CARD_NEAR + 1) * STRIDE
        out[CARD_NB0:] = [(ny + dy, nx + dx) for dy in steps for dx in steps]
        return out

    def reduce(self, S: torch.Tensor, g: Gallery, cp: CardPlace, scale: float) -> np.ndarray:
        """One query of a place: S [4, n_all] = the scores of its four turns (row 0 = the right one) against the group's candidates (the gallery's G
        tiles, then every place's CARD_N_POINTS); the vector [n_slots] of the slots. The distractors: the gallery tiles outside the place's
        neighbourhood at every turn (weight g.weight a tile) and the neighbourhood's own tiles but the positive(s) (weight 1). `rank_lat`: the nearest
        lattice tile is the positive; `rank_best`: the best of the right-turn tiles overlapping the query by `cfg.pos` or more, every right-turn tile
        that overlaps at all taken out; `rank_c0`: the same distractors as `rank_best`, the tile centred on the place as the positive."""
        dev: torch.device = S.device
        nan0: torch.Tensor = torch.full((), float('nan'), dtype=torch.float64, device=dev)
        far: torch.Tensor = S[:, :len(g.tiles)].index_select(1, cp.far)                 # [4, n_far]
        ext: torch.Tensor = S[:, cp.e0:cp.e0 + CARD_N_POINTS]                            # [4, 50]
        first: torch.Tensor = torch.where(cp.got_t, ext[0], torch.full_like(ext[0], float('nan')))   # slots 0 - 49 (right turn); NaN where not read
        nb: torch.Tensor = torch.where(cp.got_t[CARD_NB0:][None, :], ext[:, CARD_NB0:], torch.full_like(ext[:, CARD_NB0:], float('nan')))   # [4, 25]
        ov: torch.Tensor = torch.as_tensor(overlap(cp.nb_dy, cp.nb_dx, scale), dtype=nb.dtype, device=dev)    # [25]
        valid: torch.Tensor = ~torch.isnan(nb)
        lat: torch.Tensor = nb[0, CARD_CENTRE]
        c0: torch.Tensor = first[0]
        best: torch.Tensor = t_nanmax(torch.where((ov >= self.cfg.pos) & valid[0], nb[0], torch.full_like(nb[0], float('nan'))))
        near_lat: torch.Tensor = valid.clone()                                           # the neighbourhood's distractors when the nearest tile is the positive
        near_lat[0, CARD_CENTRE] = False
        near_best: torch.Tensor = valid.clone()                                          # ... when every right-turn tile that overlaps the query is not one
        near_best[0] = valid[0] & (ov == 0)

        def rank(x: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
            above: torch.Tensor = ((nb > x) & near).sum().double() + (far > x).sum().double() * g.weight
            return torch.where(torch.isnan(x), nan0, 1.0 + above)

        fd: torch.Tensor = far.double()
        n_far: int = int(far.numel())
        stats: Dict[str, torch.Tensor] = {'lat': lat.double(), 'best': best.double(), 'mu': fd.mean(), 'sd': fd.std(),
                                          'n_far': torch.tensor(float(n_far), dtype=torch.float64, device=dev),
                                          'weight': torch.tensor(float(g.weight), dtype=torch.float64, device=dev),
                                          'rank_lat': rank(lat, near_lat), 'rank_best': rank(best, near_best), 'rank_c0': rank(c0, near_best),
                                          'wt_max': t_nanmax(nb[1:, CARD_CENTRE]).double()}
        # the tail, M-tile's convention: the scores of the neighbourhood's distractors (weight 1) and the top of the far ones (weight g.weight),
        # sorted downward with their cumulative weight; s<K> = the score of the first entry whose cumulative weight reaches K
        k_far: int = min(n_far, int(np.ceil(CARD_RANKS[-1] / g.weight)) + CARD_TOP)
        fv: torch.Tensor
        fi: torch.Tensor
        fv, fi = torch.topk(far.flatten(), k_far)
        nvals: torch.Tensor = torch.where(near_lat, nb, torch.full_like(nb, float('-inf'))).flatten()          # [100]
        vals: torch.Tensor = torch.cat([nvals, fv]).double()
        wts: torch.Tensor = torch.cat([torch.ones(nvals.numel(), dtype=torch.float64, device=dev),
                                       torch.full((k_far,), float(g.weight), dtype=torch.float64, device=dev)])
        order: torch.Tensor = torch.argsort(vals, descending=True)
        sv: torch.Tensor = vals[order]
        cw: torch.Tensor = torch.cumsum(wts[order], 0)
        reach: torch.Tensor = torch.searchsorted(cw, torch.tensor(CARD_RANKS, dtype=torch.float64, device=dev))
        picked: torch.Tensor = sv[reach.clamp(max=len(sv) - 1)]
        s_k: torch.Tensor = torch.where((reach < len(sv)) & torch.isfinite(picked), picked, torch.full_like(picked, float('nan')))
        i: int
        k: int
        for i, k in enumerate(CARD_RANKS):
            stats[f's{k}'] = s_k[i]
        # the top distractors by name: the entry's centre less the place's, its turn (0 = the right one) and its tile's grey sd
        e_near: torch.Tensor = torch.arange(nvals.numel(), device=dev)
        k_near: torch.Tensor = e_near % CARD_N_NEAR
        n_tiles: int = far.shape[1]
        gi: torch.Tensor = cp.far[fi % n_tiles] if n_tiles else cp.far[:0]
        dy_all: torch.Tensor = torch.cat([cp.nb_dy_t[k_near], cp.centres[gi, 0] - cp.place.cy])
        dx_all: torch.Tensor = torch.cat([cp.nb_dx_t[k_near], cp.centres[gi, 1] - cp.place.cx])
        turn_all: torch.Tensor = torch.cat([(e_near // CARD_N_NEAR).double(), (fi // max(n_tiles, 1)).double()])
        gsd_all: torch.Tensor = torch.cat([cp.nb_gsd_t[k_near], cp.gsd[gi].double()])
        found: torch.Tensor = torch.isfinite(sv[:CARD_TOP])
        w: str
        col: torch.Tensor
        j: int
        for w, col in (('s', sv),('dy', dy_all[order]), ('dx', dx_all[order]), ('turn', turn_all[order]), ('gsd', gsd_all[order])):
            for j in range(CARD_TOP):
                stats[f'top{j + 1}_{w}'] = torch.where(found[j], col[j], nan0)
        return torch.cat([first.double(), torch.stack([stats[n] for n in CARD_STATS])]).cpu().numpy()
