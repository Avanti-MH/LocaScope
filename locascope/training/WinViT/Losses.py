'''The losses of WinViT, in a registry: the trainer takes a weighted sum of the ones `--losses` names and depends on nothing else of them.

    LOSSES[name](batch, outputs, cfg) -> scalar                the mean over the FoVs of a step
    MONITORS[name](batch, outputs, cfg) -> {key: float}        what to watch while a loss trains (no gradient)

`batch` holds what is known about each FoV (labels, the teacher's scores, the targets), `outputs` what the network made of it (scores, reconstruction,
attention, ...); both are lists, one entry a FoV (`train.forward_pool`, `train.forward_aux`, `train.forward_pairs`).

    rank      the pool softmax over the FoV's candidate windows (`WinEmbed.Losses.pool_softmax_loss`: answers, soft near windows, the rest negative), on
              the first d dimensions of the vector for d in `cfg.prefixes` (Matryoshka), the mean
    distill   KL( softmax(teacher / tau_t) || softmax(score / T) ) over the candidates that are neither answers nor near windows: the order of the
              negatives among themselves, the teacher being the untrained slidewin's (the mean cosine of the window's tiles with the query's)
    recon_feat  negative cosine of the decoder's feature of the masked, covered tiles with the twin photo's feature of the tile (`Completions.TwinFeature`,
              unit and centred by `tile_mean`) (`CVCF`)
    attn_support  -log( the cross-attention on the window's tiles that overlap the query tile ), of each covered tile, of each of the first `cfg.attn_heads`
              heads (0: all) on its own; how the attention is shared inside the support is free (`OSA`, `PHS`)
    vcreg     std hinge + off-diagonal covariance penalty on the student's tokens of the step (`VCReg`; needs `cat`; off by default)
    rank_nograd  `rank`'s value with no gradient (a monitor: the retrieval loss of a run that trains on the descriptor losses below; `RankVCReg`)
    desc_align  1 - the cosine of each FoV's query descriptor with its answer window's (the best of several answers), the full vit vector, the mean over
              the FoVs (`RankVCReg`)
    desc_vcreg  VICReg's variance and covariance terms on the descriptors of the step (queries, candidate windows of every FoV, pooled): the std hinge
              + the off-diagonal covariance penalty (`RankNCEVCReg`, `RankVCReg`)
    cat       token InfoNCE (default, `CAT_FORMS`; or negative cosine) of the student's prediction (the encoder with a mask token at the masked tiles, then `Aux.CatHead`'s predictor) with the decoder's
              token of the same tile, stop-gradient (`CAT`)
    match     KL( p || softmax(sim / tau) ) of each covered query tile: `sim` the cosines of the query's tokens (all tiles, self-attention only, as the
              inference has them) with the window's, p = (1 - imitation) * overlap + imitation * the decoder's cross-attention (stop-gradient)
    topo      KL( T . A_r || A_q . T ) over the covered tiles: the self-attention of the last block of the query, carried onto the window's tiles by the
              overlap T, against the window's own, mixed by T (the window's is stop-gradient)
    adjacent  cross-entropy of `Aux.PairHead` on the pairs of `Pairs` (9 classes), each class present weighted alike
'''
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from locascope.training.WinEmbed.Losses import pool_softmax_loss


@dataclass(frozen=True)
class LossCfg:
    '''`temperature` of the score softmax, `tau_teacher` of the teacher's, `prefixes` the widths of the vector the rank loss is taken on (the last is
    the vector's own); `match_tau` the temperature of the token similarities of `match`, `match_imitation` the share of the decoder's attention in its
    target.'''
    temperature: float = 0.05
    tau_teacher: float = 0.02
    prefixes: Tuple[int, ...] = (512, 1024)
    match_tau: float = 0.1
    match_imitation: float = 0.5
    attn_heads: int = 0                       # how many of the decoder's heads `attn_support` reads (the first ones); 0: every head
    cat_form: str = 'infonce'                 # the form of `cat` (`CAT_FORMS`)
    cat_tau: float = 0.1                      # the temperature of the token InfoNCE of `cat`
    vcreg_std: float = 1.0                    # the weight of the std hinge of `vcreg`
    vcreg_cov: float = 0.04                   # the weight of the off-diagonal covariance penalty of `vcreg`
    desc_vcreg_std: float = 1.0               # the weight of the std hinge of `desc_vcreg`
    desc_vcreg_cov: float = 0.04              # the weight of the off-diagonal covariance penalty of `desc_vcreg`


@dataclass
class FovBatch:
    '''What is known about one FoV: the candidates' labels `[N]` (answer, near, the near windows' soft target), the teacher's score of each `[N]`; for
    the reconstruction `completion` `{loss name: the target of the masked, covered tiles}` (`Completions`: `recon_feat` a `FeatureTarget`) and, for the attention, the overlap target `[n, m]` of the query's tiles over
    the window's and which of them are covered `[n]`; for `cat` the decoder's tokens of the picked tiles `[k, dim]`, detached; for the pairs the class
    `[P]` and kind `[P]` of each.'''
    pos: torch.Tensor
    near: torch.Tensor
    target: torch.Tensor
    teacher: torch.Tensor
    completion: Dict[str, Any] = field(default_factory=dict)
    overlap: Optional[torch.Tensor] = None
    covered: Optional[torch.Tensor] = None
    pair_label: Optional[torch.Tensor] = None
    pair_kind: Optional[torch.Tensor] = None
    cat_target: Optional[torch.Tensor] = None


@dataclass
class PoolDescriptors:
    '''The full vit vectors behind one FoV's scores: `cand` `[N, dim]` the candidate windows', `query` `[R, dim]` the query's at each of the `R` rotations (the order
    of `ROTATIONS`) and `qrow` `[N]` which row of `query` scores each candidate (the candidate's rotation).'''
    cand: torch.Tensor
    query: torch.Tensor
    qrow: torch.Tensor


@dataclass
class FovOutputs:
    '''What the network made of one FoV: the candidates' scores `[N]` by prefix width, and for the auxiliary path `completion` `{loss name: the head's
    prediction for the masked, covered tiles}` (`recon_feat` `[k, F]`), the decoder's cross-attention
    `[heads, n, m]`, the cosines of the query's tokens with the window's `[n, m]`, the last block's self-attention of the query `[heads, n, n]` and of the
    window `[heads, m, m]`, the pair head's logits `[P, 9]` and, for `cat`, the predictor's output on the student's tokens of the picked tiles `[k, dim]`.'''
    scores: Dict[int, torch.Tensor]
    completion: Dict[str, Any] = field(default_factory=dict)
    attn: Optional[torch.Tensor] = None
    match_sim: Optional[torch.Tensor] = None
    attn_q: Optional[torch.Tensor] = None
    attn_r: Optional[torch.Tensor] = None
    pair_logit: Optional[torch.Tensor] = None
    cat: Optional[torch.Tensor] = None
    student: Optional[torch.Tensor] = None                 # the student's tokens of the picked tiles `[k, dim]`, before the predictor (the `cat` monitors)
    desc: Optional[PoolDescriptors] = None                 # the descriptors of the retrieval path (`desc_align`, `desc_vcreg`)


Batch = List[FovBatch]
Outputs = List[FovOutputs]
LossFn = Callable[[Batch, Outputs, LossCfg], torch.Tensor]
MonitorFn = Callable[[Batch, Outputs, LossCfg], Dict[str, float]]


def _mean(terms: List[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    '''The mean of `terms`; a zero that keeps the graph's device when there is none.'''
    return torch.stack(terms).mean() if terms else like.sum() * 0.0


def _heads_mean(attn: torch.Tensor) -> torch.Tensor:
    '''`[heads, n, m]` -> `[n, m]`: the decoder's cross-attention, the mean over its heads.'''
    return attn.mean(dim=0)


def _kl(p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    '''`[..., k]` target and log-probabilities -> `[...]`: KL(p || q) of each row.'''
    return (p * (p.clamp_min(1e-12).log() - log_q)).sum(dim=-1)


def rank_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        every: torch.Tensor = torch.ones_like(b.pos)
        per: List[torch.Tensor] = [pool_softmax_loss(o.scores[d], b.pos, every, cfg.temperature, b.near, b.target) for d in cfg.prefixes]
        terms.append(torch.stack(per).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def distill_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring.'''
    terms: List[torch.Tensor] = []
    full: int = cfg.prefixes[-1]
    for b, o in zip(batch, outputs):
        rest: torch.Tensor = ~(b.pos | b.near)
        if int(rest.sum()) < 2:
            continue
        log_t: torch.Tensor = F.log_softmax(b.teacher[rest] / cfg.tau_teacher, dim=0)
        log_s: torch.Tensor = F.log_softmax(o.scores[full][rest] / cfg.temperature, dim=0)
        terms.append((log_t.exp() * (log_t - log_s)).sum())
    return _mean(terms, outputs[0].scores[full])


def recon_feat_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        pred: Optional[torch.Tensor] = o.completion.get('recon_feat')
        want: Optional[Any] = b.completion.get('recon_feat')
        if pred is None or want is None or not int(pred.shape[0]):
            continue
        terms.append((1.0 - F.cosine_similarity(pred, want.y, dim=-1)).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def _support_mass(attn: torch.Tensor, overlap: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
    '''`[heads, n, m]` attention, `[n, m]` overlap, `[n]` covered -> `[heads, nc]`: the attention of each head of each covered query tile that lies on the
    support (the window's tiles with an overlap > 0 with it).'''
    support: torch.Tensor = (overlap[covered] > 0).to(attn.dtype)                                    # [nc, m]
    return (attn[:, covered] * support[None]).sum(dim=-1)


def attn_support_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring. Each supervised head (the first `cfg.attn_heads`, 0: all) is taken on its own; the others have no term.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.attn is None or b.overlap is None or b.covered is None or not bool(b.covered.any()):
            continue
        k: int = cfg.attn_heads if cfg.attn_heads > 0 else int(o.attn.shape[0])
        mass: torch.Tensor = _support_mass(o.attn[:k], b.overlap, b.covered).clamp_min(1e-12)       # [k, nc]
        terms.append((-mass.log()).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def cat_cosine_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''`cat` as a negative cosine of each prediction with the teacher's token of its own tile, the mean over the FoVs.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.cat is None or b.cat_target is None or not int(o.cat.shape[0]):
            continue
        terms.append((1.0 - F.cosine_similarity(o.cat, b.cat_target, dim=-1)).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def cat_infonce_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''`cat` as a token-level InfoNCE: the student's prediction at a masked tile must be closer (cosine / `cfg.cat_tau`) to the teacher's token at the SAME tile
    than to the teacher's tokens at every other picked tile of the step (the other tiles of its FoV and those of the other FoVs).'''
    preds: List[torch.Tensor] = []
    wants: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.cat is None or b.cat_target is None or not int(o.cat.shape[0]):
            continue
        preds.append(o.cat)
        wants.append(b.cat_target)
    if not preds:
        return outputs[0].scores[cfg.prefixes[-1]].sum() * 0.0
    pred: torch.Tensor = F.normalize(torch.cat(preds), dim=-1)
    want: torch.Tensor = F.normalize(torch.cat(wants), dim=-1)
    logits: torch.Tensor = pred @ want.T / cfg.cat_tau
    return F.cross_entropy(logits, torch.arange(int(logits.shape[0]), device=logits.device))


#: `--cat-form` -> the `cat` loss (one strategy each); the teacher stays the live decoder (an EMA teacher would change `train.teacher_tokens`, not these)
CAT_FORMS: Dict[str, LossFn] = {'infonce': cat_infonce_loss, 'cosine': cat_cosine_loss}


def cat_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring: the form `cfg.cat_form` of `CAT_FORMS`.'''
    return CAT_FORMS[cfg.cat_form](batch, outputs, cfg)


def vcreg_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring. The student's tokens of the picked tiles of every FoV of the step, pooled: `cfg.vcreg_std` x mean over the dimensions of
    relu(1 - std) + `cfg.vcreg_cov` x the sum of the squared off-diagonal covariances / dim. Fewer than two tokens: 0.'''
    tokens: List[torch.Tensor] = [o.student for o in outputs if o.student is not None and int(o.student.shape[0])]
    like: torch.Tensor = outputs[0].scores[cfg.prefixes[-1]]
    if not tokens or sum(int(t.shape[0]) for t in tokens) < 2:
        return like.sum() * 0.0
    std: torch.Tensor
    cov: torch.Tensor
    std, cov = _covariance(torch.cat(tokens))
    return cfg.vcreg_std * F.relu(1.0 - std).mean() + cfg.vcreg_cov * _off_diagonal(cov)


def rank_nograd_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring: `rank_loss`'s value, computed without a graph.'''
    with torch.no_grad():
        return rank_loss(batch, outputs, cfg)


def desc_align_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring. A FoV without descriptors or without an answer is left out.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.desc is None or not bool(b.pos.any()):
            continue
        cos: torch.Tensor = F.cosine_similarity(o.desc.query[o.desc.qrow[b.pos]].float(), o.desc.cand[b.pos].float(), dim=-1)
        terms.append(1.0 - cos.max())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def _pooled_descriptors(outputs: Outputs) -> Optional[torch.Tensor]:
    '''`[n, dim]`: the descriptors of the step, pooled: every FoV's candidate windows and its queries, each L2-normalised and times sqrt(dim) (the retrieval
    reads the cosine, so the scale must not be able to meet the std target: a spread over the unit sphere has per-dimension std about 1); None when no FoV
    has them.'''
    rows: List[torch.Tensor] = []
    for o in outputs:
        if o.desc is not None:
            rows += [F.normalize(o.desc.cand.float(), dim=-1), F.normalize(o.desc.query.float(), dim=-1)]
    if not rows:
        return None
    z: torch.Tensor = torch.cat(rows)
    return z * float(z.shape[-1]) ** 0.5


def _covariance(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    '''`[n, dim]` (n >= 2) -> `(std [dim], covariance [dim, dim])`: the unbiased ones, the std with VICReg's 1e-4 inside the root.'''
    n: int = int(z.shape[0])
    zc: torch.Tensor = z - z.mean(dim=0, keepdim=True)
    std: torch.Tensor = torch.sqrt(zc.pow(2).sum(dim=0) / (n - 1) + 1e-4)
    return std, zc.T @ zc / (n - 1)


def _off_diagonal(cov: torch.Tensor) -> torch.Tensor:
    '''The sum of the squared off-diagonal entries of `cov` / dim.'''
    off: torch.Tensor = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / int(cov.shape[0])


def desc_vcreg_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring: `cfg.desc_vcreg_std` x mean over the dimensions of relu(1 - std) + `cfg.desc_vcreg_cov` x the off-diagonal covariance penalty.
    Fewer than two descriptors: 0.'''
    z: Optional[torch.Tensor] = _pooled_descriptors(outputs)
    if z is None or int(z.shape[0]) < 2:
        return outputs[0].scores[cfg.prefixes[-1]].sum() * 0.0
    std: torch.Tensor
    cov: torch.Tensor
    std, cov = _covariance(z)
    return cfg.desc_vcreg_std * F.relu(1.0 - std).mean() + cfg.desc_vcreg_cov * _off_diagonal(cov)


def match_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring. With `cfg.match_imitation` 0 the decoder's attention is not read.'''
    terms: List[torch.Tensor] = []
    lam: float = float(cfg.match_imitation)
    for b, o in zip(batch, outputs):
        if o.match_sim is None or b.overlap is None or b.covered is None or not bool(b.covered.any()):
            continue
        p: torch.Tensor = (1.0 - lam) * b.overlap[b.covered]
        if lam > 0.0:
            assert o.attn is not None, 'match with an imitation share needs the decoder\'s attention'
            p = p + lam * _heads_mean(o.attn)[b.covered].detach()
        log_q: torch.Tensor = F.log_softmax(o.match_sim[b.covered] / cfg.match_tau, dim=1)
        terms.append(_kl(p, log_q).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def topo_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring. A FoV with fewer than two covered tiles is left out.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.attn_q is None or o.attn_r is None or b.overlap is None or b.covered is None or int(b.covered.sum()) < 2:
            continue
        t: torch.Tensor = b.overlap[b.covered]                                                      # [nc, m]
        a: torch.Tensor = o.attn_q[:, b.covered][:, :, b.covered]                                   # [H, nc, nc]
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        left: torch.Tensor = a @ t                                                                  # the query's attention on the window's tiles
        right: torch.Tensor = t @ o.attn_r.detach()                                                 # the window's, mixed by the overlap
        terms.append(_kl(right, left.clamp_min(1e-12).log()).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


def adjacent_loss(batch: Batch, outputs: Outputs, cfg: LossCfg) -> torch.Tensor:
    '''See the module docstring.'''
    terms: List[torch.Tensor] = []
    for b, o in zip(batch, outputs):
        if o.pair_logit is None or b.pair_label is None or not int(b.pair_label.numel()):
            continue
        ce: torch.Tensor = F.cross_entropy(o.pair_logit, b.pair_label, reduction='none')
        terms.append(torch.stack([ce[b.pair_label == c].mean() for c in torch.unique(b.pair_label).tolist()]).mean())
    return _mean(terms, outputs[0].scores[cfg.prefixes[-1]])


LOSSES: Dict[str, LossFn] = {'rank': rank_loss, 'distill': distill_loss, 'recon_feat': recon_feat_loss,
                             'attn_support': attn_support_loss, 'match': match_loss, 'cat': cat_loss, 'vcreg': vcreg_loss, 'topo': topo_loss, 'adjacent': adjacent_loss,
                             'rank_nograd': rank_nograd_loss, 'desc_align': desc_align_loss, 'desc_vcreg': desc_vcreg_loss}

#: the losses fed by a completion (`Completions.COMPLETIONS`: the same keys)
COMPLETION_LOSSES: Tuple[str, ...] = ('recon_feat',)
#: the losses that supervise the decoder's cross-attention
ATTENTION_LOSSES: Tuple[str, ...] = ('attn_support',)
#: the losses that need the student's masked forward and `Aux.CatHead`
STUDENT_LOSSES: Tuple[str, ...] = ('cat',)
#: the losses that read the retrieval path's descriptors (`FovOutputs.desc`): `train.forward_pools` makes them for these only
DESCRIPTOR_LOSSES: Tuple[str, ...] = ('desc_align', 'desc_vcreg')
#: the losses that read the decoder's outputs: a run that names none of them builds no decoder
DECODER_LOSSES: Tuple[str, ...] = COMPLETION_LOSSES + ATTENTION_LOSSES + ('match',) + STUDENT_LOSSES
#: the losses that need the scan's geometry (`ScanGeometry`, the `also`), a window of the slide and the overlap target: they go through `train.forward_aux`
GEOMETRY_LOSSES: Tuple[str, ...] = DECODER_LOSSES + ('topo',)
#: the losses that need the pair head: they go through `train.forward_pairs`
PAIR_LOSSES: Tuple[str, ...] = ('adjacent',)

#: the weights of the losses when `--loss-weights` does not say
DEFAULT_WEIGHTS: Dict[str, float] = {'rank': 1.0, 'distill': 0.5, 'recon_feat': 0.5, 'attn_support': 0.5, 'match': 0.5, 'cat': 0.5, 'vcreg': 0.5,
                                     'topo': 0.25, 'adjacent': 0.25, 'rank_nograd': 0.0, 'desc_align': 1.0, 'desc_vcreg': 1.0}


def weighted(names: Tuple[str, ...], weights: Dict[str, float], batch: Batch, outputs: Outputs,
             cfg: LossCfg) -> Tuple[torch.Tensor, Dict[str, float]]:
    '''`(sum of weight * loss over names, {name: its value})`.'''
    total: Optional[torch.Tensor] = None
    parts: Dict[str, float] = {}
    for name in names:
        value: torch.Tensor = LOSSES[name](batch, outputs, cfg)
        parts[name] = float(value.detach())
        total = weights[name] * value if total is None else total + weights[name] * value
    assert total is not None
    return total, parts


# ══════════════════════════════════════════════════════════════════════════════
#  monitors: what to watch while a loss trains
# ══════════════════════════════════════════════════════════════════════════════

def _entropy(p: torch.Tensor) -> torch.Tensor:
    '''`[..., k]` distributions -> `[...]` entropies (nats).'''
    return -(p * p.clamp_min(1e-12).log()).sum(dim=-1)


def _mean_of(values: List[float]) -> float:
    return float(sum(values) / len(values))


@torch.no_grad()
def monitor_recon_feat(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`cvcf_cos`: the cosine of the decoder's feature with the twin's, the mean; `cvcf_cos_copy`: the cosine of the window's features copied by the known
    overlap with the twin's (what no learning gets); `cvcf_cos_own`: the cosine of the photo's own tile with the twin's (the photometric gap on cls').'''
    got: Dict[str, List[float]] = {'cvcf_cos': [], 'cvcf_cos_copy': [], 'cvcf_cos_own': []}
    for b, o in zip(batch, outputs):
        pred: Optional[torch.Tensor] = o.completion.get('recon_feat')
        want: Optional[Any] = b.completion.get('recon_feat')
        if pred is None or want is None or not int(pred.shape[0]):
            continue
        got['cvcf_cos'].append(float(F.cosine_similarity(pred.detach(), want.y, dim=-1).mean()))
        got['cvcf_cos_copy'].append(float(F.cosine_similarity(want.copy, want.y, dim=-1).mean()))
        got['cvcf_cos_own'].append(float(F.cosine_similarity(want.own, want.y, dim=-1).mean()))
    return {k: _mean_of(v) for k, v in got.items() if v}


@torch.no_grad()
def monitor_attn(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`attn_entropy`: the entropy of each covered query tile's cross-attention row (the mean over the heads), the mean.'''
    values: List[float] = []
    for b, o in zip(batch, outputs):
        if o.attn is None or b.covered is None or not bool(b.covered.any()):
            continue
        values.append(float(_entropy(_heads_mean(o.attn.detach())[b.covered]).mean()))
    return {'attn_entropy': _mean_of(values)} if values else {}


@torch.no_grad()
def monitor_attn_support(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`attn_in_support`: the share of the supervised heads' attention that lies on the support (1: all of it); `attn_free_in_support`: the same for the
    other heads (not written when every head is supervised); `attn_kl`: KL(overlap || the heads' mean); `attn_peak`: the
    heads' mean on the window tile with the largest overlap; `overlap_peak`: that overlap (`attn_peak` above it: more on the best tile than the overlap
    says); `attn_entropy` as `monitor_attn`.'''
    got: Dict[str, List[float]] = {'attn_in_support': [], 'attn_free_in_support': [], 'attn_kl': [], 'attn_peak': [], 'overlap_peak': []}
    for b, o in zip(batch, outputs):
        if o.attn is None or b.overlap is None or b.covered is None or not bool(b.covered.any()):
            continue
        attn: torch.Tensor = o.attn.detach()
        k: int = cfg.attn_heads if cfg.attn_heads > 0 else int(attn.shape[0])
        mass: torch.Tensor = _support_mass(attn, b.overlap, b.covered)                       # [heads, nc]
        got['attn_in_support'].append(float(mass[:k].mean()))
        if k < int(attn.shape[0]):
            got['attn_free_in_support'].append(float(mass[k:].mean()))
        p: torch.Tensor = b.overlap[b.covered]
        q: torch.Tensor = _heads_mean(attn)[b.covered]
        got['attn_kl'].append(float(_kl(p, q.clamp_min(1e-12).log()).mean()))
        best: torch.Tensor = p.argmax(dim=1, keepdim=True)
        got['attn_peak'].append(float(q.gather(1, best).mean()))
        got['overlap_peak'].append(float(p.max(dim=1).values.mean()))
    out: Dict[str, float] = {key: _mean_of(v) for key, v in got.items() if v}
    entropy: Dict[str, float] = monitor_attn(batch, outputs, cfg)
    out.update(entropy)
    return out


@torch.no_grad()
def monitor_cat(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`cat_cos`: the cosine of the student's prediction with the teacher's token, the mean; `cat_target_std`: the std over the tiles of the unit teacher
    tokens, the mean over the dimensions, times sqrt(dim) (about 1: the teacher's token differs from tile to tile; towards 0: it collapsed to a constant).'''
    cos: List[float] = []
    spread: List[float] = []
    for b, o in zip(batch, outputs):
        if o.cat is None or b.cat_target is None or not int(o.cat.shape[0]):
            continue
        cos.append(float(F.cosine_similarity(o.cat.detach(), b.cat_target, dim=-1).mean()))
        if int(b.cat_target.shape[0]) >= 2:
            spread.append(float(F.normalize(b.cat_target, dim=-1).std(dim=0).mean()) * float(b.cat_target.shape[-1]) ** 0.5)
    pair_mean: List[float] = []
    pair_var: List[float] = []
    dim_std: List[float] = []
    for o in outputs:
        if o.student is None or int(o.student.shape[0]) < 2:
            continue
        s: torch.Tensor = o.student.detach()
        unit: torch.Tensor = F.normalize(s, dim=-1)
        sim: torch.Tensor = unit @ unit.T
        k: int = int(sim.shape[0])
        off: torch.Tensor = sim[~torch.eye(k, dtype=torch.bool, device=sim.device)]
        pair_mean.append(float(off.mean()))
        pair_var.append(float(off.var()) if int(off.numel()) > 1 else 0.0)
        dim_std.append(float(s.std(dim=0).mean()))
    out: Dict[str, float] = {}
    if cos:
        out['cat_cos'] = _mean_of(cos)
    if spread:
        out['cat_target_std'] = _mean_of(spread)
    if pair_mean:
        out['cat_tok_cos_mean'] = _mean_of(pair_mean)       # student's tokens of a FoV: the pairwise cosine, its mean (towards 1: they collapse)
        out['cat_tok_cos_var'] = _mean_of(pair_var)         # and its variance
        out['cat_tok_std'] = _mean_of(dim_std)              # the std of each dimension across the tokens, the mean over the dimensions (towards 0: collapse)
    return out


@torch.no_grad()
def monitor_topo(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`self_entropy_q`, `self_entropy_r`: the entropy of each row of the last block's self-attention of the query and of the window, the mean (log n
    is attention that looks at everything, 0 at one tile; a collapse towards a value that only the position gives is what to watch for).'''
    q: List[float] = [float(_entropy(o.attn_q.detach()).mean()) for o in outputs if o.attn_q is not None]
    r: List[float] = [float(_entropy(o.attn_r.detach()).mean()) for o in outputs if o.attn_r is not None]
    out: Dict[str, float] = {}
    if q:
        out['self_entropy_q'] = _mean_of(q)
    if r:
        out['self_entropy_r'] = _mean_of(r)
    return out


@torch.no_grad()
def monitor_adjacent(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`adj_acc_side`, `adj_acc_near`, `adj_acc_far`: the accuracy on the pairs of kind 0 / 1 / 2 (`Pairs.PairSet.kind`), over the pairs of the step.'''
    hits: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    for b, o in zip(batch, outputs):
        if o.pair_logit is None or b.pair_label is None or b.pair_kind is None:
            continue
        right: torch.Tensor = (o.pair_logit.detach().argmax(dim=1) == b.pair_label).float()
        for k in hits:
            hits[k] += right[b.pair_kind == k].tolist()
    names: Dict[int, str] = {0: 'adj_acc_side', 1: 'adj_acc_near', 2: 'adj_acc_far'}
    return {names[k]: _mean_of(v) for k, v in hits.items() if v}


@torch.no_grad()
def monitor_desc_align(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`desc_cos`: the cosine of each FoV's query descriptor with its best answer window's, the mean.'''
    values: List[float] = []
    for b, o in zip(batch, outputs):
        if o.desc is None or not bool(b.pos.any()):
            continue
        cos: torch.Tensor = F.cosine_similarity(o.desc.query[o.desc.qrow[b.pos]].float(), o.desc.cand[b.pos].float(), dim=-1)
        values.append(float(cos.max()))
    return {'desc_cos': _mean_of(values)} if values else {}


@torch.no_grad()
def monitor_desc_vcreg(batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''`desc_std`: the std of each dimension over the step's descriptors, the mean over the dimensions (towards 0: collapse); `desc_erank`: the effective rank of
    the descriptors (exp of the entropy of the covariance's normalised eigenvalues; dim = every direction used alike, 1 = one direction); `desc_offcov`: the
    off-diagonal covariance penalty's raw value.'''
    z: Optional[torch.Tensor] = _pooled_descriptors(outputs)
    if z is None or int(z.shape[0]) < 2:
        return {}
    std: torch.Tensor
    cov: torch.Tensor
    std, cov = _covariance(z.detach())
    eig: torch.Tensor = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    p: torch.Tensor = eig / eig.sum().clamp_min(1e-12)
    erank: torch.Tensor = torch.exp(-(p * p.clamp_min(1e-12).log()).sum())
    return {'desc_std': float(std.mean()), 'desc_erank': float(erank), 'desc_offcov': float(_off_diagonal(cov))}


#: loss name -> what to watch while it trains (the losses with no entry have nothing beyond their own value)
MONITORS: Dict[str, MonitorFn] = {'recon_feat': monitor_recon_feat, 'attn_support': monitor_attn_support,
                                  'cat': monitor_cat, 'topo': monitor_topo, 'adjacent': monitor_adjacent, 'desc_align': monitor_desc_align,
                                  'desc_vcreg': monitor_desc_vcreg}


def monitored(names: Tuple[str, ...], batch: Batch, outputs: Outputs, cfg: LossCfg) -> Dict[str, float]:
    '''The monitors of the losses in `names`, each once, merged.'''
    out: Dict[str, float] = {}
    for name in names:
        if name in MONITORS:
            out.update(MONITORS[name](batch, outputs, cfg))
    return out
