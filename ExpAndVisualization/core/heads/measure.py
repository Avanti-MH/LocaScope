"""The arms whose heads are measured, one forward of every view for all of them (`run_arms`: the arms share their FM's trunk), and the rows of the reports: the descriptor
of the linear head on cls' and the decoder's Co-figure against their targets (`arm_rows`), the probe's hit of the scan probe (`hit_rows`), the sums of each real photo
(`place_rows`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from locascope.training.CoAE.Config import CoaeConfig
from locascope.training.CoAE.Losses import agreement, cofig_point
from locascope.training.CoAE.Validate import probe_scores

from ExpAndVisualization.core.card.boot import Boot
from ExpAndVisualization.core.features.coae import COAE_BATCH, COAE_GROUPS, CoaeGroup, CoaeRun, coae_run
from ExpAndVisualization.core.features.trunks import shared_pool
from ExpAndVisualization.core.heads.fidelity import PlaceStats, Summary, descriptor_groups, map_groups, paired_diff, place_stats, summarize
from ExpAndVisualization.core.heads.pairs import PairSet

#: the views of a scan probe by family; `seen`: the simulators the arm trained on (its data.sims)
PHOTO_FAMILIES: Dict[str, List[str]] = {'scan on the photo grid (aligned by H: CEILING)': ['anchor'], 'real photo': ['photo']}
ALL_KINDS: str = '*'                   # the `kind` of a row pooled over its family's kinds
MEASURES: Tuple[str, ...] = ('R2', 'r', 'bias', 'nrank', 'id1')


@dataclass(frozen=True)
class HeadArm:
    label: str
    dirname: str


@dataclass
class ArmOut:
    pooled: torch.Tensor                       # float32 [P, K, M, c, c], CPU: the linear head's descriptor, raw units
    cls: torch.Tensor                          # float16 [P, K, d], CPU
    point: Optional[torch.Tensor]              # float16 [P, K, N, t, t], CPU: the decoder's Co-figure, where the arm has a reconstruction loss


def load_arms(arms: Sequence[HeadArm], device: torch.device) -> List[CoaeRun]:
    """Each arm's last checkpoint (`coae.coae_run`: the arms of one FM read one trunk)."""
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('allow_tf32 is on: the cosines would keep 10 mantissa bits')
    return [coae_run(a.dirname, None, device)[1] for a in arms]


@torch.no_grad()
def run_arms(tiles: torch.Tensor, runs: Sequence[CoaeRun], device: torch.device) -> List[ArmOut]:
    """tiles uint8 [P, K, T, T, 3] through every run (autocast bf16, `CoaeGroup.outs`), COAE_BATCH tiles a step: an `ArmOut` a run, in `runs`' order."""
    p: int = tiles.shape[0]
    k: int = tiles.shape[1]
    flat: torch.Tensor = tiles.flatten(0, 1)
    wanted: Set[str] = {r.dirname for r in runs}
    groups: List[CoaeGroup] = [g for g in COAE_GROUPS.values() if wanted & set(g.runs)]
    got: Dict[str, Dict[str, List[torch.Tensor]]] = {r.dirname: {'pooled': [], 'cls': [], 'point': []} for r in runs}
    s: int
    for s in range(0, len(flat), COAE_BATCH):
        x: torch.Tensor = flat[s:s + COAE_BATCH].to(device)
        g: CoaeGroup
        for g in groups:
            run: CoaeRun
            o: Any
            for run, o in g.outs(x):
                if run.dirname not in wanted:
                    continue
                cfg: CoaeConfig = run.cfg
                got[run.dirname]['pooled'].append(o.pooled.float().cpu())
                got[run.dirname]['cls'].append(o.cls.float().half().cpu())
                if cfg.head.w_recon > 0:
                    got[run.dirname]['point'].append(cofig_point(o.cofig.float(), cfg.cofig, run.scale, cfg.head.output).half().cpu())
        shared_pool(device).release_trunks()

    def whole(parts: List[torch.Tensor]) -> torch.Tensor:
        t: torch.Tensor = torch.cat(parts)
        parts.clear()
        return t.view(p, k, *t.shape[1:])

    return [ArmOut(whole(got[r.dirname]['pooled']), whole(got[r.dirname]['cls']), whole(got[r.dirname]['point']) if got[r.dirname]['point'] else None) for r in runs]


def kind_families(kinds: Sequence[str], sims: Sequence[str]) -> Dict[str, List[str]]:
    """The families of view kinds a report pools over; a family without a kind is left out."""
    if 'photo' in kinds:
        return dict(PHOTO_FAMILIES)
    seen: Set[str] = set(sims)
    out: Dict[str, List[str]] = {
        'same image': [k for k in kinds if k == 'anchor'],
        'twin seen': [k for k in kinds if k.startswith('twin:') and k[len('twin:'):] in seen],
        'twin unseen': [k for k in kinds if k.startswith('twin:') and k[len('twin:'):] not in seen],
        'sib': [k for k in kinds if k in ('sib:light', 'sib:large')],
        'sib:interp': [k for k in kinds if k == 'sib:interp'],
        'both seen': [k for k in kinds if k.startswith('both:') and k[len('both:'):] in seen],
        'both unseen': [k for k in kinds if k.startswith('both:') and k[len('both:'):] not in seen]}
    return {f: v for f, v in out.items() if v}


def descriptor_views(run: CoaeRun, out: ArmOut, ps: PairSet) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """On the network's device, in the checkpoint's own units (a channel over pool_sd), [P, K, M, c c]: (the views' own descriptors, the head's predictions, pool_mu
    [P, M, c c] broadcast: the prediction of a head that knows nothing)."""
    dev: torch.device = run.net.pool_sd.device
    sd: torch.Tensor = run.net.pool_sd.view(1, 1, -1, 1)
    direct: torch.Tensor = ps.probe.direct.to(dev).flatten(3) / sd
    head: torch.Tensor = out.pooled.to(dev).flatten(3) / sd
    mu: torch.Tensor = (run.net.pool_mu.view(1, -1, 1) / run.net.pool_sd.view(1, -1, 1)).expand(len(direct), direct.shape[2], direct.shape[3])
    return direct, head, mu


def _row(base: Dict[str, Any], branch: str, family: str, kind: str, group: str, predictor: str, stratum: str, measure: str, value: float, lo: float, hi: float,
         meta: pd.DataFrame, keep: np.ndarray) -> Dict[str, Any]:
    return {**base, 'branch': branch, 'family': family, 'kind': kind, 'group': group, 'predictor': predictor, 'stratum': stratum, 'measure': measure, 'value': value,
            'lo': lo, 'hi': hi, 'n_places': int(meta['place'][keep].nunique()), 'n_slides': int(meta['slide'][keep].nunique())}


def _units(families: Dict[str, List[str]]) -> List[Tuple[str, str, List[str]]]:
    """(family, kind, the kinds pooled): every kind alone, then its family together."""
    out: List[Tuple[str, str, List[str]]] = []
    family: str
    members: List[str]
    for family, members in families.items():
        out += [(family, k, [k]) for k in members]
        out.append((family, ALL_KINDS, members))
    return out


def _strata(meta: pd.DataFrame) -> List[Tuple[str, np.ndarray]]:
    """('all', every place) and, where the places have rungs (a scan probe), a stratum a rung."""
    strata: np.ndarray = meta['stratum'].to_numpy().astype(str)
    return [('all', np.ones(len(meta), dtype=bool))] + [(s, strata == s) for s in sorted(set(strata)) if s.startswith('ds')]


def _pooled(stats: Dict[str, PlaceStats], members: Sequence[str]) -> List[Tuple[PlaceStats, float]]:
    return [(stats[k], 1.0 / len(members)) for k in members]


def _compare(base: Dict[str, Any], branch: str, predictor: str, group: str, units: List[Tuple[str, str, List[str]]], strata: List[Tuple[str, np.ndarray]],
             stats: Dict[str, PlaceStats], direct: Dict[str, PlaceStats], meta: pd.DataFrame, boot: Boot) -> List[Dict[str, Any]]:
    """The rows of one group: the predictor, the view's own signal (`direct`, not for the anchor, whose signal is the target) and predictor less direct."""
    rows: List[Dict[str, Any]] = []
    family: str
    kind: str
    members: List[str]
    stratum: str
    keep: np.ndarray
    for family, kind, members in units:
        views: List[str] = [k for k in members if k in direct]
        for stratum, keep in strata:
            summaries: List[Tuple[str, Summary]] = [(predictor, summarize(_pooled(stats, members), meta, boot, keep))]
            if views:
                summaries.append(('direct', summarize(_pooled(direct, views), meta, boot, keep)))
            name: str
            s: Summary
            for name, s in summaries:
                rows += [_row(base, branch, family, kind, group, name, stratum, m, s.point[m], s.lo[m], s.hi[m], meta, keep) for m in MEASURES]
            if views:
                head: Summary = summarize(_pooled(stats, views), meta, boot, keep)
                diff: Tuple[float, float, float] = paired_diff(head, summaries[1][1])
                rows.append(_row(base, branch, family, kind, group, f'{predictor}-direct', stratum, 'R2', diff[0], diff[1], diff[2], meta, keep))
    return rows


def _within_slide(base: Dict[str, Any], group: str, units: List[Tuple[str, str, List[str]]], head: torch.Tensor, own: torch.Tensor, mu: torch.Tensor,
                  idx: torch.Tensor, meta: pd.DataFrame, cell: np.ndarray, kinds: Sequence[str], boot: Boot) -> List[Dict[str, Any]]:
    """The R2 rows of a real-photo source with SST about each slide's own mean (`stratum` slide): the differences between the slides' (PLISM: the staining conditions')
    mean descriptors are not counted as explained. Described only: no verdict reads them."""
    by_slide: pd.DataFrame = meta.assign(stratum=meta['slide'])
    ref: torch.Tensor = own[:, 0]
    stats: Dict[str, PlaceStats] = {k: place_stats(head[:, j], ref, idx, by_slide, cell) for j, k in enumerate(kinds)}
    direct: Dict[str, PlaceStats] = {k: place_stats(own[:, j], ref, idx, by_slide, cell) for j, k in enumerate(kinds) if k != 'anchor'}
    every: np.ndarray = np.ones(len(meta), dtype=bool)
    rows: List[Dict[str, Any]] = []
    family: str
    kind: str
    members: List[str]
    for family, kind, members in units:
        predictor: str
        got: Dict[str, PlaceStats]
        views: List[str]
        for predictor, got, views in (('head', stats, members), ('direct', direct, [k for k in members if k in direct])):
            if views:
                s: Summary = summarize(_pooled(got, views), by_slide, boot)
                rows.append(_row(base, 'head', family, kind, group, predictor, 'slide', 'R2', s.point['R2'], s.lo['R2'], s.hi['R2'], meta, every))
    floor: Summary = summarize([(place_stats(mu, ref, idx, by_slide, cell), 1.0)], by_slide, boot)
    rows.append(_row(base, 'head', 'any', ALL_KINDS, group, 'mu', 'slide', 'R2', floor.point['R2'], floor.lo['R2'], floor.hi['R2'], meta, every))
    return rows


@torch.no_grad()
def arm_rows(arm: HeadArm, run: CoaeRun, out: ArmOut, ps: PairSet, exp: str, boot: Boot) -> List[Dict[str, Any]]:
    """The long table of one arm on one source: the linear head (`branch` head: predictors head, direct, mu, head-direct) a descriptor group, and the decoder (`branch`
    decoder: decoder, direct, decoder-direct, and the training's `agreement` cos a part) where the arm has one, on the kinds in the anchor's frame. A real-photo source
    (`ps.log`) also gets the head's within-slide R2 (`_within_slide`)."""
    cfg: CoaeConfig = run.cfg
    meta: pd.DataFrame = ps.meta
    cell: np.ndarray = ps.probe.cell.numpy()
    kinds: List[str] = ps.probe.kinds
    families: Dict[str, List[str]] = kind_families(kinds, cfg.data.sims)
    strata: List[Tuple[str, np.ndarray]] = _strata(meta)
    base: Dict[str, Any] = {'exp': exp, 'arm': arm.label, 'role': 'head' if cfg.head.w_pool > 0 else 'floor', 'source': ps.label, 'stain': ps.stain,
                            'truth': str(meta['truth'].iloc[0]) if 'truth' in meta else 'scan'}
    rows: List[Dict[str, Any]] = []
    own: torch.Tensor
    head: torch.Tensor
    mu: torch.Tensor
    own, head, mu = descriptor_views(run, out, ps)
    ref: torch.Tensor = own[:, 0]
    group: str
    idx: torch.Tensor
    stratum: str
    keep: np.ndarray
    name: str
    maps: torch.Tensor
    for group, idx in descriptor_groups(cfg.cofig).items():
        stats: Dict[str, PlaceStats] = {k: place_stats(head[:, j], ref, idx, meta, cell) for j, k in enumerate(kinds)}
        direct: Dict[str, PlaceStats] = {k: place_stats(own[:, j], ref, idx, meta, cell) for j, k in enumerate(kinds) if k != 'anchor'}
        rows += _compare(base, 'head', 'head', group, _units(families), strata, stats, direct, meta, boot)
        floor: PlaceStats = place_stats(mu, ref, idx, meta, cell)
        for stratum, keep in strata:
            s: Summary = summarize([(floor, 1.0)], meta, boot, keep)
            rows += [_row(base, 'head', 'any', ALL_KINDS, group, 'mu', stratum, m, s.point[m], s.lo[m], s.hi[m], meta, keep) for m in MEASURES]
        if ps.log is not None:
            rows += _within_slide(base, group, _units(families), head, own, mu, idx, meta, cell, kinds, boot)
    if out.point is None:
        return rows
    dev: torch.device = run.net.pool_sd.device
    sd: torch.Tensor = run.scale.sd.view(1, -1, 1)
    aligned: List[str] = [k for k in kinds if k in ps.aligned]
    in_frame: Dict[str, List[str]] = {f: [k for k in v if k in aligned] for f, v in families.items()}
    in_frame = {f: v for f, v in in_frame.items() if v}

    def scaled(maps: torch.Tensor, j: int) -> torch.Tensor:
        return maps[:, j].float().to(dev).flatten(2) / sd                       # [P, N, t t]

    target: torch.Tensor = scaled(ps.probe.maps, 0)
    for group, idx in map_groups(cfg.cofig).items():
        stats = {k: place_stats(scaled(out.point, kinds.index(k)), target, idx, meta, cell) for k in aligned}
        direct = {k: place_stats(scaled(ps.probe.maps, kinds.index(k)), target, idx, meta, cell) for k in aligned if k != 'anchor'}
        rows += _compare(base, 'decoder', 'decoder', group, _units(in_frame), strata, stats, direct, meta, boot)
    kind: str
    for kind in aligned:
        j: int = kinds.index(kind)
        family: str = next(f for f, v in in_frame.items() if kind in v)
        predictors: List[Tuple[str, torch.Tensor]] = [('decoder', out.point)] + ([('direct', ps.probe.maps)] if kind != 'anchor' else [])
        for stratum, keep in strata:
            at: torch.Tensor = torch.from_numpy(np.nonzero(keep)[0])
            truth: torch.Tensor = ps.probe.maps[at, 0].float().to(dev)
            valid: torch.Tensor = torch.ones(len(at), truth.shape[-2], truth.shape[-1], dtype=torch.bool, device=dev)
            for name, maps in predictors:
                cos: Dict[str, Dict[str, float]] = agreement(maps[at, j].float().to(dev), truth, valid, run.scale, cfg.cofig)
                rows += [_row(base, 'decoder', family, kind, part, name, stratum, 'cos', v['cos'], float('nan'), float('nan'), meta, keep) for part, v in cos.items()]
    return rows


@torch.no_grad()
def hit_rows(arm: HeadArm, run: CoaeRun, out: ArmOut, ps: PairSet, exp: str, slides: Optional[Set[str]] = None, subset: str = 'all') -> List[Dict[str, Any]]:
    """The training probe's own scores (`Validate.probe_scores`: hit, consumed, z, spread a view kind) of the features `head` and `cls` on a scan probe, over the places of
    `slides` (None: all); where the arm has a decoder, also the anchor's `agreement` cos a part (val.tsv's `map.anchor`)."""
    cfg: CoaeConfig = run.cfg
    dev: torch.device = run.net.pool_sd.device
    keep: np.ndarray = np.ones(len(ps.meta), dtype=bool) if slides is None else ps.meta['slide'].isin(slides).to_numpy()
    if not keep.any():
        raise ValueError(f'{ps.label}: no place on a slide of the subset {subset!r}')
    at: torch.Tensor = torch.from_numpy(np.nonzero(keep)[0])
    mu: torch.Tensor = run.net.pool_mu.cpu().view(1, 1, -1, 1, 1)
    sd: torch.Tensor = run.net.pool_sd.cpu().view(1, 1, -1, 1, 1)
    head: torch.Tensor = ((out.pooled - mu) / sd).flatten(2).half()                 # Validate.tile_parts' `head`
    base: Dict[str, Any] = {'exp': exp, 'arm': arm.label, 'dirname': run.dirname, 'source': ps.label, 'stain': ps.stain, 'subset': subset}
    rows: List[Dict[str, Any]] = []
    feature: str
    part: torch.Tensor
    for feature, part in (('head', head), ('cls', out.cls)):
        scores: Dict[str, Dict[str, float]] = probe_scores([part[at].to(dev)], ps.probe.cell[at], ps.probe.kinds, False)
        rows += [{**base, 'feature': feature, 'part': '', 'kind': kind, **v} for kind, v in scores.items()]
    if out.point is not None:
        truth: torch.Tensor = ps.probe.maps[at, 0].float().to(dev)
        valid: torch.Tensor = torch.ones(len(at), truth.shape[-2], truth.shape[-1], dtype=torch.bool, device=dev)
        cos: Dict[str, Dict[str, float]] = agreement(out.point[at, 0].float().to(dev), truth, valid, run.scale, cfg.cofig)
        rows += [{**base, 'feature': 'map', 'part': name, 'kind': 'anchor', 'cos': v['cos'], 'n': float(len(at))} for name, v in cos.items()]
    return rows


@torch.no_grad()
def place_rows(arm: HeadArm, run: CoaeRun, out: ArmOut, ps: PairSet) -> pd.DataFrame:
    """A row a (real photo, descriptor group, predictor): the sums of the view kind 'photo', with the photo's own columns."""
    meta: pd.DataFrame = ps.meta
    cell: np.ndarray = ps.probe.cell.numpy()
    j: int = ps.probe.kinds.index('photo')
    own: torch.Tensor
    head: torch.Tensor
    own, head, _ = descriptor_views(run, out, ps)
    columns: pd.DataFrame = meta.reindex(columns=['place', 'slide', 'index', 'device', 'condition', 'phi', 'k_raw', 's', 'conf', 'ncc', 'group']
                                         ).rename(columns={'group': 'photo_group'})
    frames: List[pd.DataFrame] = []
    group: str
    idx: torch.Tensor
    predictor: str
    pred: torch.Tensor
    for group, idx in descriptor_groups(run.cfg.cofig).items():
        for predictor, pred in (('head', head), ('direct', own)):
            s: PlaceStats = place_stats(pred[:, j], own[:, 0], idx, meta, cell)
            frames.append(columns.assign(arm=arm.label, source=ps.label, group=group, predictor=predictor, sse=s.sse, sst=s.sst, spp=s.spp, spt=s.spt, nrank=s.nrank))
    return pd.concat(frames, ignore_index=True)
