'''The checkpoint format one `Head` (plus, for a fine-tuned run, its trunk)
is saved to and rebuilt from. Generic: nothing here knows what the classes a
`Head` predicts MEAN (rungs, or anything else) -- a caller that wants that
recorded passes it through `extra`.
'''
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch                                                       # noqa: E402

from locascope.core.networks.Head import Head                                               # noqa: E402
from locascope.core.networks.Heads import HeadConfig, classifier_class, classifier_name     # noqa: E402


#: Between the segments of a weights file's name. A segment keeps its own `_` and `-`
#: (`mlp_deep`, `pure-train`), so the boundaries stay readable; none holds `--`.
NAME_SEP = '--'


def data_tag(datasets: Sequence[str], stain: Optional[str] = None) -> str:
    '''The training data as a weights-name segment: the AccessDatasets ids without
    their `@`, `/` as `_`, joined by `+`, and `_<stain>` when training drew one
    stain of them only -- `['@pure-train']`, `Ki67` -> `pure-train_Ki67`;
    `['bracs/train', 'ki67_pure']` -> `bracs_train+ki67_pure`.'''
    tag: str = '+'.join(d.lstrip('@').replace('/', '_') for d in datasets)
    return f'{tag}_{stain}' if stain else tag


def weights_name(*segments: str) -> str:
    '''`<segment>--<segment>--...pt`: every weights file's name, the training
    data first. An empty segment, or one holding `--`, is refused -- either
    would move every boundary after it.'''
    for segment in segments:
        if not segment or NAME_SEP in segment:
            raise ValueError(f'weights-name segment {segment!r}: empty or holds {NAME_SEP!r} '
                             f'(segments {segments})')
    return NAME_SEP.join(segments) + '.pt'


def weight_filename(encoder_name: str, frozen: bool, head_name: str,
                    tag: str, *, data: str, loss: str = 'bal', read_tag: str = '') -> str:
    '''`<data>--<encoder>--<frozen|finetuned>--<head>--<loss>[--<read_tag>]--
    <last|best|best_unweighted>.pt` (`weights_name`), `data` from `data_tag`:
    `pure-train_Ki67--gigapath--frozen--mix_attn_linear--ord_a--best_unweighted.pt`.

    The tissue-mask recipe is NOT in the name. It is recorded in
    `ckpt['args']['seg']` and evaluation refuses a mismatch, but two runs that
    differ only in it overwrite each other: at this stage the recipe is not an
    axis being compared, and a name segment would say it was.

    `loss` is always a segment, `bal` too, so every classifier file has the
    same segments and `ls *--ord_a--*` finds a loss; `ord_a`/`ord_b` runs get a
    distinct filename in the SAME shared weights/ directory. `loss` is a
    training-time hyperparameter, not an architectural choice
    `build_from_checkpoint` needs to rebuild the model, and it is recorded in `ckpt['args']['loss']` either way.

    THE DATA FIRST: the name says what a file was trained on before what it is,
    so two trainings of one arm on two datasets never overwrite each other.
    Then the ENCODER, because `_paths.encoder_tag(encoder, head)` already spells
    an encoder-plus-head name that way and the result paths follow it
    (`conch_vit_attn_pool`); a second ordering for the same pair of facts is a
    second convention. `encoder` is the REGISTRY name (`convnext_v2`, not
    `ConvNeXt`), same rule.

    `frozen|finetuned` is the field that answers "what weights are in here":
    a frozen run trains the head alone, so the file holds `head_state` and
    `trunk_state=None` -- the trunk is the published checkpoint, reachable by
    name. A finetuned run holds BOTH, in one file rather than two, because
    the trunk and the head were trained together and a mismatched pair of
    files is a failure mode worth making impossible. It also keeps two runs
    of the same encoder apart if one is ever used both frozen and fine-tuned.

    `best_unweighted`: `best` is picked on the N-WEIGHTED val accuracy
    across both eval datasets -- each dataset's own number is the plain mean
    of its six rungs' own accuracies (not pooled over its tiles, which would
    be dominated by whichever rungs have the most val tiles), and the two
    datasets' numbers are then combined weighted by each one's own total n,
    so a dataset with more val positions gets proportionally more say.
    `best_unweighted` is picked on the UNWEIGHTED MEAN of each dataset's own
    accuracy instead, so both datasets get equal say regardless of how many
    positions each happened to contribute. Two separate files, not one flag,
    because they can diverge (the epoch that wins n-weighted is not always
    the epoch that wins balanced), and a caller wanting either one names it
    directly instead of re-deriving which epoch would have won under the
    other's weighting. (This function itself does not compute either number
    -- it only names the file. The formula lives in whichever training
    package's own `val_report` calls it, currently `ClassifyingRoutingHead/
    cli/train.py`'s.)

    `read_tag` is the training read mode
    (`ClassifyingRoutingHead.Datasets.RenderConfig.read_tag`), one more segment after
    the loss, and absent at its default `''`.
    '''
    if tag not in ('last', 'best', 'best_unweighted'):
        raise ValueError(
            f"tag must be 'last', 'best' or 'best_unweighted', got {tag!r}")
    kind = 'frozen' if frozen else 'finetuned'
    return weights_name(data, encoder_name, kind, head_name, loss,
                        *([read_tag] if read_tag else []), tag)


def save_checkpoint(path, *, head: Head, encoder, encoder_name: str,
                    frozen: bool, head_name: str, head_cfg: HeadConfig,
                    epoch: int, val: Dict, run_args: Dict,
                    extra: Optional[Dict[str, Any]] = None,
                    optimizer_state: Optional[Dict[str, Any]] = None) -> Path:
    '''Everything needed to rebuild this model. `build_from_checkpoint`
    rebuilds it; `optimizer_state`/`epoch` ride along for a caller that wants
    to fine-tune further from it. Resuming an interrupted RUN is a different
    file with more in it (RNG, scheduler, every model of the run) --
    `Resume.py`.

    `reduction`/`classifier` are read OFF THE LIVE `head` OBJECT
    (`head.reduction`, `classifier_name(type(head.classify))`), not looked up
    from a registry by `head_name` -- the object already knows what it is,
    and a second lookup that could in principle disagree with what was
    actually built is a failure mode this avoids by construction. `classifier`
    is stored as its REGISTERED NAME (`'arcface'`), not `type(...).__name__`
    (`'ArcFaceHead'`) -- see `Heads.classifier_name`'s own docstring for why.

    `extra` is nested under its own key, not spread into the top level: a
    caller's field could otherwise collide with one of this format's own
    (`epoch`, `val`, ...), silently overwriting it. Whatever a specific task
    needs recorded -- which label space the classes mean, what a render was
    configured with -- goes here rather than being a field this generic
    format has an opinion about.

    `optimizer_state` is `None` when the caller has no optimizer to save
    (or chooses not to).
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        head_state=head.state_dict(),
        trunk_state=None if frozen else encoder.model.state_dict(),
        encoder=encoder_name,
        frozen=frozen,
        head_name=head_name,
        reduction=head.reduction,
        classifier=classifier_name(type(head.classify)),
        head_cfg=asdict(head_cfg),
        epoch=epoch,
        val=val,
        args=run_args,
        extra=extra or {},
        optimizer_state=optimizer_state,
    ), path)
    return path


def build_from_checkpoint(path, device):
    '''`(head, encoder, ckpt)` -- the model this checkpoint describes, on
    `device`, in `eval()` mode.

    The encoder is built from its REGISTRY NAME and then, for a fine-tuned
    run, has its trained weights loaded over the published ones. A frozen run
    loads nothing into the trunk, which is the point of it being frozen: the
    published checkpoint IS the trunk, and storing a copy per head would have
    been several GB saying nothing.

    THE DTYPE THE ENCODER IS BUILT AT MATTERS, and building it at the
    registry's own default before `load_state_dict` is how a fine-tuned trunk
    would silently lose precision: `nn.Module.load_state_dict` casts via
    `Tensor.copy_` with NO error and NO warning on a dtype mismatch, so
    building at whatever a registry defaults to and then loading a
    DIFFERENTLY-typed `trunk_state` on top would downcast (or upcast) every
    trained weight on load, silently. Forced to `'fp32'` unconditionally for
    a fine-tuned checkpoint (a fine-tuned trunk here is always trained fp32,
    full stop -- see `Heads.HeadConfig`'s docstring for why). A frozen
    checkpoint is built at the exact dtype its own `args` recorded, for
    exactness, though the measured effect of getting this one wrong is small
    (a frozen encoder's own inference exits always cast their OUTPUT back to
    fp32 regardless of internal compute dtype; only the internal autocast
    path would differ).
    '''
    from dataclasses import replace                                 # noqa: PLC0415
    from locascope.core.backbones.TileEncoder import encoder_config                      # noqa: PLC0415
    ckpt = torch.load(path, map_location='cpu')
    base_cfg = encoder_config(ckpt['encoder'])
    dtype = 'fp32' if not ckpt['frozen'] else ckpt['args'].get('dtype',
                                                               base_cfg.model.dtype)
    cfg = replace(base_cfg, model=replace(base_cfg.model, dtype=dtype))
    encoder = cfg.build(device)
    if not ckpt['frozen']:
        encoder.model.load_state_dict(ckpt['trunk_state'])
    encoder.eval()

    head_cfg = HeadConfig(**ckpt['head_cfg'])
    head = Head(head_cfg, ckpt['reduction'], classifier_class(ckpt['classifier']))
    head.load_state_dict(ckpt['head_state'])
    head = head.to(device).eval()
    return head, encoder, ckpt


# ══════════════════════════════════════════════════════════════════════════
#  Prototype-routing checkpoints (training/PrototypicalRoutingHead) -- NEW
#  functions, the two above UNCHANGED. save_checkpoint/build_from_checkpoint
#  are shaped around ONE encoder + ONE Head (single input, single classify
#  pass) and have real callers today (ClassifyingRoutingHead, ClassifierEstMpp) this
#  must not disturb. A prototype-routing model has FIVE trained modules
#  (pooling, support_context, query_context, collapse, head) instead of
#  one Head -- Stage 2's three sub-stages and Stage 3 (the routing head)
#  are genuinely separate, independently-swappable pieces here
#  (PrototypicalRoutingHead/spec.md's own "which arm is the main line"
#  axis), not one (reduction, classifier) pair -- so it needs its own
#  save/load shape, not a forced fit into the existing one. See that
#  spec.md's "Open design decisions", 1.
#
#  `support_context`/`query_context` (G/F, `locascope/core/networks/
#  ContextEncoders.py`) have their OWN top-level state/cfg fields, like
#  `pooling`/`collapse`/`head`: they train real weights (`bilstm`/
#  `attnlstm`). `extra` is for facts genuinely outside this format's own
#  opinion (`cross_domain_dataset`), not for a trained module.
# ══════════════════════════════════════════════════════════════════════════

def encoder_prints(cfg: Any) -> Dict[str, str]:
    """`{logical name: file_fingerprint}` of the checkpoints an encoder config reads beyond its FM (`TileEncoderConfig.checkpoints()`:
    a CoAE encoder's run file; {} for an FM). Recorded in a prototype checkpoint's `extra` at training, compared at load."""
    from locascope.core.config.ConfigIdentity import file_fingerprint     # noqa: PLC0415
    from locascope.core.weights import resolve_weights                     # noqa: PLC0415
    name: str
    return {name: file_fingerprint(resolve_weights(name)) for name in cfg.checkpoints()}


def save_prototype_checkpoint(path, *, pooling, support_context=None,
                              query_context=None, collapse=None, head,
                              encoder, encoder_name: str, frozen: bool,
                              pooling_cfg, support_context_cfg=None,
                              query_context_cfg=None, collapse_cfg=None,
                              support_context_name: Optional[str] = None,
                              query_context_name: Optional[str] = None,
                              collapse_name: Optional[str] = None,
                              routing_head_name: str,
                              epoch: int, val: Dict, run_args: Dict,
                              extra: Optional[Dict[str, Any]] = None,
                              optimizer_state: Optional[Dict[str, Any]] = None
                              ) -> Path:
    '''`pooling`/`support_context`/`query_context`/`collapse`/`head`: the
    trained `nn.Module`s Stage 1-2-3 actually built (Pooling, e.g.
    BiLstmSupportContext, e.g. AttnLstmQueryContext, e.g.
    SetTransformerPrototype, e.g. CosineTauHead). `pooling_cfg`/`support_
    context_cfg`/`query_context_cfg`/`collapse_cfg`: their own dataclass
    configs (`asdict`'d the same way `save_checkpoint` already does for
    `head_cfg`) -- `head` (`CosineTauHead` or a later Stage 3 arm) carries
    no separate cfg object of its own so far; if one ever does, add a
    `head_cfg` key the same way rather than overloading these two.

    `support_context`/`query_context`/`collapse` and their `_cfg` siblings
    are all OPTIONAL, for a training arm with no episode and so no support
    set for a Stage-2 sub-stage to act on.

    `support_context_name`/`query_context_name`/`collapse_name`/
    `routing_head_name`: which registry entry (`PrototypeChoices.
    SUPPORT_CONTEXT_CHOICES`/`QUERY_CONTEXT_CHOICES`/`COLLAPSE_CHOICES`/
    `ROUTING_HEAD_CHOICES` key) built each module -- REQUIRED to even USE the
    matching `_state`: a state dict alone cannot say which class it came
    from, and for the zero-parameter entries (`identity`/`mean`/`off`) it
    provably CANNOT be inferred from the state dict's own content either
    (all three produce an identical empty `state_dict()`). Top-level fields,
    like `save_checkpoint`'s own `head_name`/`reduction`/`classifier`.
    `extra` holds only facts genuinely outside what is needed to rebuild the
    model (`cross_domain_dataset`, `tile_size`/`rungs`).
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        pooling_state=pooling.state_dict(),
        support_context_state=(support_context.state_dict()
                               if support_context is not None else None),
        query_context_state=(query_context.state_dict()
                             if query_context is not None else None),
        collapse_state=collapse.state_dict() if collapse is not None else None,
        head_state=head.state_dict(),
        trunk_state=None if frozen else encoder.model.state_dict(),
        encoder=encoder_name,
        frozen=frozen,
        support_context_name=support_context_name,
        query_context_name=query_context_name,
        collapse_name=collapse_name,
        routing_head_name=routing_head_name,
        pooling_cfg=asdict(pooling_cfg),
        support_context_cfg=(asdict(support_context_cfg)
                             if support_context_cfg is not None else None),
        query_context_cfg=(asdict(query_context_cfg)
                           if query_context_cfg is not None else None),
        collapse_cfg=asdict(collapse_cfg) if collapse_cfg is not None else None,
        epoch=epoch,
        val=val,
        args=run_args,
        extra=extra or {},
        optimizer_state=optimizer_state,
    ), path)
    return path


def build_prototype_from_checkpoint(path, device):
    '''`(pooling, support_context, query_context, collapse, head, encoder,
    ckpt)` -- the prototype-routing analogue of `build_from_checkpoint`.
    Same dtype-safety reasoning: a fine-tuned trunk is forced to fp32
    unconditionally, a frozen one is built at the exact dtype its own
    `args` recorded.

    REGISTRY-AWARE: the WEIGHTS (`support_context_state`/
    `query_context_state`/`collapse_state`/...) are top-level fields
    (`save_prototype_checkpoint`'s own docstring), and so is WHICH REGISTRY
    NAME built each one (`support_context_name`/`query_context_name`/
    `collapse_name`/`routing_head_name`). Looked up in `PrototypeChoices`,
    the same four registries `cli/train.py` itself builds from, which lives in
    `locascope/core/networks/` so the generic checkpoint layer never imports a
    training package.
    '''
    from dataclasses import replace                                 # noqa: PLC0415
    from locascope.core.backbones.TileEncoder import encoder_config                      # noqa: PLC0415
    from locascope.core.networks.Pooling import Pooling, PoolingConfig                       # noqa: PLC0415
    from locascope.core.networks.PrototypeChoices import (SUPPORT_CONTEXT_CHOICES,            # noqa: PLC0415
                                  QUERY_CONTEXT_CHOICES, COLLAPSE_CHOICES,
                                  ROUTING_HEAD_CHOICES)

    ckpt = torch.load(path, map_location='cpu')
    base_cfg = encoder_config(ckpt['encoder'])
    dtype = 'fp32' if not ckpt['frozen'] else ckpt['args'].get('dtype',
                                                               base_cfg.model.dtype)
    cfg = replace(base_cfg, model=replace(base_cfg.model, dtype=dtype))
    recorded: Dict[str, str] = dict(ckpt['extra'].get('encoder_checkpoints', {}))     # an FM's checkpoint records none: {}
    now: Dict[str, str] = encoder_prints(cfg)
    if recorded != now:
        raise ValueError(f'{path} was trained on the encoder checkpoints {recorded}; under those names there is now {now}. '
                         f'Retrain, or put the file it was trained on back')
    encoder = cfg.build(device)
    if not ckpt['frozen']:
        encoder.model.load_state_dict(ckpt['trunk_state'])
    encoder.eval()
    in_dim = int(encoder.model_spec.dim)

    pooling = Pooling(PoolingConfig(**ckpt['pooling_cfg'])).to(device)
    pooling.load_state_dict(ckpt['pooling_state'])
    pooling.eval()

    support_context, _ = SUPPORT_CONTEXT_CHOICES[
        ckpt['support_context_name']](in_dim, device)
    if ckpt.get('support_context_state') is not None:
        support_context.load_state_dict(ckpt['support_context_state'])
    support_context.eval()

    query_context, _ = QUERY_CONTEXT_CHOICES[
        ckpt['query_context_name']](in_dim, device)
    if ckpt.get('query_context_state') is not None:
        query_context.load_state_dict(ckpt['query_context_state'])
    query_context.eval()

    collapse, _ = COLLAPSE_CHOICES[ckpt['collapse_name']](in_dim, device)
    if ckpt['collapse_state'] is not None:
        collapse.load_state_dict(ckpt['collapse_state'])
    collapse.eval()

    head = ROUTING_HEAD_CHOICES[ckpt['routing_head_name']](in_dim, device)
    head.load_state_dict(ckpt['head_state'])
    head.eval()

    return pooling, support_context, query_context, collapse, head, encoder, ckpt


def save_rerank_checkpoint(path, *, model, arch: str, pooling: str, encoder: str,
                           epoch: int, val: Dict, run_args: Dict,
                           extra: Optional[Dict[str, Any]] = None,
                           optimizer_state: Optional[Dict[str, Any]] = None) -> Path:
    '''One second-phase network (`WinEmbedNet`): its weights, which registry
    name built it (`WinEmbedChoices.RERANK_CHOICES`) and with which
    hyper-parameters, and what features it reads (`pooling` of `encoder`).
    `extra` holds what a user of the file needs besides the network: the
    columns a stacker was trained on, the window shapes an embedder was cut for.
    The encoder is frozen throughout, so there is no trunk to save.'''
    from locascope.core.networks.WinEmbedChoices import hparams_of                            # noqa: PLC0415
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(arch=arch, hparams=hparams_of(model), state=model.state_dict(),
                    pooling=pooling, encoder=encoder, epoch=epoch, val=val,
                    args=run_args, extra=extra or {},
                    optimizer_state=optimizer_state), path)
    return path


def build_rerank_from_checkpoint(path, device):
    '''`(model, ckpt)`: the network `save_rerank_checkpoint` saved, rebuilt from
    its registry name and hyper-parameters, loaded and in eval mode on `device`.'''
    from locascope.core.networks.WinEmbedChoices import build_rerank                          # noqa: PLC0415
    ckpt = torch.load(path, map_location='cpu')
    model = build_rerank(ckpt['arch'], ckpt['hparams']).to(device)
    model.load_state_dict(ckpt['state'])
    model.eval()
    return model, ckpt
