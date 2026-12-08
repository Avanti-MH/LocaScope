"""What every tile encoder in this project has to be, and what it may also be.

    encoder = SomeEncoderConfig().build(device)
    feats   = encoder(tiles)                 # [N, D] -- always
    toks    = encoder.tokens(tiles)          # [N, T, D] -- only some models

A tile encoder turns a list of 256 px images into one vector each. That much is
universal. Everything past it is not, and pretending otherwise is how a base
class stops being usable by the second implementation:

    kind        model output          who
    'vector'    [N, D]                a CNN with num_classes=0
    'tokens'    [N, T, D]             a ViT with global_pool=''
    'spatial'   [N, C, H, W]          a U-Net, or a CNN before its pooling

So `features()` is required and `tokens()` / `spatial()` / `pooled()` are
capabilities. A model that lacks one says so with a sentence naming what it IS,
rather than an AttributeError about embed_dim from four frames down.

What features() returns is the config's to say
----------------------------------------------
    tile -> transform -> trunk -> [head] -> pooling -> normalise -> [N, D]

`self.model` is ALWAYS the trunk. cfg.head names what is attached after it and
cfg.pooling names how what comes out is reduced, so `encoder(patches)` -- the
bare EncodeFn call PatchingLib makes, with nowhere to put an argument -- honours
both. That is why they are fields: before them, a multi-slot pooling could reach
retrieval only by a caller assembling its own FeaturesMap, and nothing recorded
which reduction a store held.

Each config maps '' to its own answer in POOLINGS ('cls' for a ViT, 'gap' for a
feature map, 'identity' where a head already produced the vector). That mapping
is the one thing a base class cannot supply: choose the wrong reduction and
nothing raises, the score is merely worse, and that reads as a property of the
model rather than a mistake.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


import numpy as np                                          # noqa: E402
import torch                                                # noqa: E402
import torch.nn.functional as F                             # noqa: E402
from PIL import Image                                       # noqa: E402
from torchvision import transforms                          # noqa: E402

from locascope.core.config.ConfigIdentity import (IdentifiedBuild, IdentifiedConfig,  # noqa: E402
                            config_from,
                            ModelConfig)
from locascope.core.backbones.EncoderTiles import DEFAULT_TILE, own_tile            # noqa: E402,F401


_INTERPOLATION = {
    'bicubic': transforms.InterpolationMode.BICUBIC,
    'bilinear': transforms.InterpolationMode.BILINEAR,
    'nearest': transforms.InterpolationMode.NEAREST,
}

KINDS = ('vector', 'tokens', 'spatial')


def _to_pil(img) -> Image.Image:
    return img if isinstance(img, Image.Image) else Image.fromarray(img)


def _as_uint8_rgb(img) -> np.ndarray:
    """One tile as `[H, W, 3]` uint8, whatever it arrived as: an array already
    in that shape is used as it is, anything else goes through PIL to RGB."""
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    if (isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.ndim == 3
            and img.shape[2] == 3):
        return img
    return np.asarray(_to_pil(img).convert('RGB'))


# ── what a model produces ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelOutputSpec:
    """The shape of what a model hands back, read off the model, never assumed.

    `feat_hw` is the spatial extent of the output: the patch grid for 'tokens',
    the feature-map size for 'spatial', None for 'vector'. It is NOT called
    `grid` and not called `token_grid`, for two separate reasons.

    `grid` is already taken. In this project it means the lattice of TILES
    across a slide -- PatchGrid, grid_rc, region_grids -- and that lattice sits
    one scale outside this one. StoreMeta would otherwise carry `grid` and
    `grid_rc` side by side meaning opposite things.

    Not `token_grid`: a CNN's output is a feature map and has no tokens, and
    even for a ViT the grid is something the MODEL imposes, not a property of
    the tile. `feat_hw` says what the value is: the H and W of the features. It pairs with
    `dim`, which is their channel axis.

    `num_prefix` is the slice point before the patch tokens -- 1 for a CLS, 5
    for the DINOv2 _reg4 variants, and getting it wrong averages four register
    tokens in as if they were image content, silently, showing up only as a
    slightly worse score. It is 0 for every model with no prefix at all, which
    is what tells pooling_kinds that slot 0 has to be a pooled summary rather than
    tokens[:, 0].
    """
    kind: str
    dim: int
    feat_hw: Optional[Tuple[int, int]] = None
    num_prefix: int = 0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f'kind must be one of {KINDS}, got {self.kind!r}')
        if self.kind == 'tokens' and self.feat_hw is None:
            raise ValueError("kind='tokens' needs a patch grid")
        if self.kind == 'vector' and self.feat_hw is not None:
            raise ValueError("kind='vector' has no feat_hw")

    def __getitem__(self, key: str):
        """Field access by name, so one protocol serves both suppliers.

        pooling_kinds is fed from two places: a live encoder (this class) and a
        StoreMeta read back off disk. Before the rename those two spelled the
        same value differently, so every consumer built a three-key dict to
        bridge them -- four such bridges for one architecture, and one more per
        architecture after that. With the names unified, subscripting is all
        either side needs, and the bridges are gone rather than moved.

        It is a method and not a dict base class: inheriting dict would give
        this frozen dataclass a __eq__ and __hash__ that disagree with dict's,
        so it would look like a mapping and not compare like one.
        """
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def n_tokens(self) -> int:
        if self.kind != 'tokens':
            raise ValueError(f'{self.kind} output has no token count')
        return self.num_prefix + self.feat_hw[0] * self.feat_hw[1]


@dataclass(frozen=True)
class EncoderOutputSpec:
    """What ONE of an encoder's exits hands back, as ModelOutputSpec says what
    the model hands back.

    One instance describes one exit. features(), tokens() and pooled(mode) are
    three exits and a config normally has exactly one that matters -- more than
    one appears together only in an ablation, which is why this is a shape that
    any exit can be described BY rather than a record that has to cover all of
    them at once.

    `shape` is a ModelOutputSpec and not four re-declared fields. The question
    is the same one -- how to read the axes -- and it does not become a
    different KIND of question because a reduction happened in between. Reusing
    it also reuses its __post_init__, which already refuses kind='tokens'
    without a grid and kind='vector' with one; a second copy of those rules
    would be a second place for them to drift.

    When there IS a slot axis, `shape` describes ONE slot and `slots` describes
    the axis -- the same split StoreMeta uses, where `dim` sits beside `slots`
    and means the width of one of them. Describing the whole tensor instead
    would need a feat_hw for a slot axis that frequently has no grid behind it.
    An unreduced exit has no slot axis, so there `shape` is the model's own spec
    and `slots` is empty.

    The other three name what a tensor cannot say. `pooling` is the reduction's
    name, `slots` names each entry of the slot axis, `slot_layout` says how
    those entries permute under a 90-degree rotation. All three go into
    StoreMeta under the same names (FeatureStore:198-201), so writing a store is
    a copy and not an assembly -- assembly at the call site is what let
    FeatureMapCache write pooling='cls' for a CNN.

    What is measured and what is declared is not a style choice:

        dim, slot count   measured -- they are axes of a tensor
        pooling, names,   declared -- nothing in a tensor says what a vector
        slot_layout                  means, or where slot 3 sat

    ModelOutputSpec.dim and this one's dim are equal for every reduction that
    selects or averages along one axis (CLS, GAP, rings, grids all keep the
    channel width) and come apart the moment a reduction has weights: CONCH's
    attentional pooler maps 768 to 512. Reading model_spec.dim for the width of
    a feature is right today and wrong then, which is the whole reason this
    class exists.
    """
    shape:       ModelOutputSpec
    pooling:     str
    slots:       Tuple[str, ...] = ()
    slot_layout: str = 'none'

    @property
    def dim(self) -> int:
        """The channel width of one slot. Delegated so callers never have to
        decide between fs.dim and fs.shape.dim -- there is one number."""
        return self.shape.dim


# ── reading a spec off a model, and pooling what it describes ─────────────────
#
# Everything in this section reads a spec and a tensor and nothing else, so it
# serves every token model, and no implementation module has to import another
# for it. Reading a spec off a model is `TileEncoder._vit_model_spec`: feat_hw
# needs crop_size, which is on the config the encoder holds.


def _ring_bins(gh: int, gw: int, n_rings: int,
               device: torch.device = None) -> torch.Tensor:
    '''Ring id per patch cell, split so every ring holds the same COUNT.

    Equal count rather than equal radius: with equal radii the outer ring covers
    most of the grid and the inner one a handful of cells, so the slots would
    average over wildly different support and their norms would not be
    comparable. Rotation-invariance is the point of rings, and equal-count keeps
    it while making the slots comparable to each other.

    `device` exists because the result is used as an index into the tokens, and
    a CPU mask cannot index a CUDA tensor. Built on CPU either way -- gh*gw is
    196 and argsort of 196 floats on a GPU is slower than the transfer -- then
    moved once. pooling_kinds passes tokens.device, so ring pooling follows the
    tokens wherever they are.
    '''
    yy, xx = torch.meshgrid(torch.arange(gh, dtype=torch.float32),
                            torch.arange(gw, dtype=torch.float32),
                            indexing='ij')
    r = torch.hypot(yy - (gh - 1) / 2.0, xx - (gw - 1) / 2.0).flatten()
    order = torch.argsort(r)
    bins = torch.empty(gh * gw, dtype=torch.long)
    n = gh * gw
    for k in range(n_rings):
        lo, hi = round(n * k / n_rings), round(n * (k + 1) / n_rings)
        bins[order[lo:hi]] = k
    return bins if device is None else bins.to(device)


#: What slot 0 is called, keyed on whether the model has a prefix token.
#: Every mode below puts the tile's single summary vector there, but which
#: vector that is -- and so what to call it -- is the model's property, not the
#: mode's. FeatureStore knows both names: they are the ones that do not count
#: towards a slot_layout's cell count.
SUMMARY_SLOT = {True: 'cls', False: 'gap'}


def pool_slots(mode: str, spec):
    '''(slots, slot_layout) for a pooling mode. NAMES ONLY -- no tensor.

    `slots` names each of the n entries `pooling_kinds` will produce, and
    `slot_layout` says how they permute under a 90-degree rotation. Both go into
    the store's metadata: without slot_layout, a reader matching rotated queries
    against a grid pooling would compare slot (0,1) with slot (1,0) and see only
    a lower score.

    Separate from the reduction because it is a function of the MODE and the
    SPEC and of nothing else -- no tensor is consulted, and none is needed. Two
    things follow. A caller that wants to describe an output it already has does
    not re-run a reduction to learn what to call the parts, which is what the
    *_spec methods do. And pooling_kinds calls this rather than assembling names
    beside its arithmetic, so the two cannot disagree about how many there are.

    `spec` is anything subscriptable by 'dim' / 'feat_hw' / 'num_prefix': a
    ModelOutputSpec off a live encoder, or a StoreMeta off disk.
    '''
    # The two modes a model with no token axis can be asked for. Answered
    # before feat_hw is read, because a 'vector' model has none -- and this is
    # the reason to answer them here rather than in each encoder: one place
    # knows every mode's name, so *_spec never has to branch on kind.
    if mode in ('identity', 'gap'):
        return (mode,), 'none'

    p = int(spec['num_prefix'])
    gh, gw = (int(v) for v in spec['feat_hw'])

    # The NAME of slot 0 follows the model, not the mode. Every mode puts the
    # tile's single summary vector there, but a ViT's is its CLS token and a
    # CNN's is the global average of its feature map -- labelling the second
    # 'cls' would put a word for a token that does not exist into
    # StoreMeta.slots, where it is the only record of what slot 0 holds.
    summary = SUMMARY_SLOT[bool(p)]

    if mode == 'cls':
        return (summary,), 'none'
    if mode == 'cls_avg':
        return (summary, 'avg'), 'none'
    if mode == 'cls_std':
        return (summary, 'std'), 'none'
    if mode.startswith('rings'):
        n_rings = int(mode[5:] or 3)
        return (summary,) + tuple(f'r{k}' for k in range(n_rings)), \
               f'ring:{n_rings}'
    if mode.startswith('grid'):
        bh, bw = (int(v) for v in mode[4:].split('x'))
        return ((summary,) + tuple(f'g{i}{j}' for i in range(bh)
                                   for j in range(bw)), f'grid:{bh}x{bw}')
    if mode == 'tokens':
        return ((summary,) + tuple(f'p{k:03d}' for k in range(gh * gw)),
                f'grid:{gh}x{gw}')
    raise ValueError(f'unknown pooling mode {mode!r}')


def pooling_kinds(tokens: torch.Tensor, mode: str, spec) -> torch.Tensor:
    '''PERFORMS one of the pooling kinds: [N, T, D] tokens -> [N, n, D] slots.

    The name is a category, not a query -- this runs the reduction and hands
    back the tensor. What the n entries are CALLED comes from pool_slots, which
    needs no tensor to answer.

    Every slot is L2-normalized on its own rather than the flattened [n*D]
    vector. Flattening would fix the weight between slots here, at the point
    where nothing records that it happened; a caller that wants one vector
    flattens afterwards and, if it is an encoder, records the choice in its
    config so the id carries it.

    `spec` is anything subscriptable by 'dim' / 'feat_hw' / 'num_prefix': a
    ModelOutputSpec off a live encoder, or a StoreMeta off disk. Those two are
    the only suppliers and they spell the fields the same, so neither side
    builds a dict to get here.
    '''
    p = int(spec['num_prefix'])
    gh, gw = (int(v) for v in spec['feat_hw'])
    n_patch = gh * gw

    if tokens.ndim != 3:
        raise ValueError(f'tokens must be [N, T, D], got {tuple(tokens.shape)}')
    if tokens.shape[1] != p + n_patch:
        raise ValueError(
            f'spec says {p} prefix + {gh}x{gw} patches = {p + n_patch} tokens, '
            f'but tokens have T={tokens.shape[1]}. spec and model disagree.')

    patches = tokens[:, p:]                      # [N, gh*gw, D]

    # Slot 0 is "this model's single vector for the whole tile", and which
    # tensor that is depends on whether the model HAS one. A ViT does: the CLS,
    # at index 0, with any registers between it and the patches. A CNN or a
    # U-Net does not -- its num_prefix is 0, and its summary is the global
    # average, which is also exactly what its features() returns.
    #
    # Reading tokens[:, 0] unconditionally would, for num_prefix == 0, put the
    # TOP-LEFT CELL in slot 0 and label it 'cls'. Nothing downstream would
    # raise: the count check above passes (0 + gh*gw == T), the store validates,
    # the vectors look like vectors. It would surface only as a pooling that
    # scores worse than it should, which reads as a finding.
    cls = tokens[:, 0] if p else patches.mean(1)

    if mode == 'cls':
        parts = [cls]

    elif mode == 'cls_avg':
        # Refused rather than silently duplicated: with no prefix the summary IS
        # patches.mean(1), so the two slots would be the same vector -- and
        # after per-slot normalisation, bit-identical. Every similarity would be
        # exactly doubled and carry no more information than 'cls', which reads
        # as "cls_avg performs like cls" rather than as a broken configuration.
        if not p:
            raise ValueError(
                "'cls_avg' needs a prefix token to be different from 'cls': "
                f'this model has num_prefix=0, so its summary is already '
                f"patches.mean(1) and both slots would be identical. Use 'cls'.")
        parts = [cls, patches.mean(1)]

    elif mode == 'cls_std':
        # Heterogeneity inside the tile: uniform stroma and a tissue boundary
        # have similar means and very different spreads. Rotation-invariant,
        # since it is a statistic over the token set and not over its layout.
        # Safe without a prefix: std is not mean, so the two slots differ.
        parts = [cls, patches.std(1)]

    elif mode.startswith('rings'):
        n_rings = int(mode[5:] or 3)
        bins = _ring_bins(gh, gw, n_rings, tokens.device)
        parts = [cls] + [patches[:, bins == k].mean(1) for k in range(n_rings)]

    elif mode.startswith('grid'):
        bh, bw = (int(v) for v in mode[4:].split('x'))
        if gh % bh or gw % bw:
            raise ValueError(
                f'{gh}x{gw} patch grid does not divide into {bh}x{bw} blocks')
        g = patches.reshape(patches.shape[0], gh, gw, -1)
        parts = [cls]
        for i in range(bh):
            for j in range(bw):
                blk = g[:, i * (gh // bh):(i + 1) * (gh // bh),
                        j * (gw // bw):(j + 1) * (gw // bw), :]
                parts.append(blk.mean(dim=(1, 2)))

    elif mode == 'tokens':
        parts = [cls] + [patches[:, k] for k in range(n_patch)]

    else:
        raise ValueError(f'unknown pooling mode {mode!r}')

    feats = torch.stack(parts, dim=1)            # [N, n, D]

    # Declared against measured, and free: pool_slots named n entries without
    # looking at a tensor, the arithmetic above produced some number of them.
    # They are written by different code, so agreement is evidence -- and the
    # names are what a store keeps, so a mode that grew a part and not a name
    # would put every later slot under the wrong label.
    n_named = len(pool_slots(mode, spec)[0])
    if n_named != feats.shape[1]:
        raise ValueError(
            f'{mode!r}: pool_slots names {n_named} slots, the reduction '
            f'produced {feats.shape[1]}')
    return F.normalize(feats, dim=-1)


# ── configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TransformConfig(IdentifiedConfig):
    """The tile -> tensor pipeline, as parameters rather than as code.

    scale_size and crop_size are two numbers rather than timm's single crop_pct,
    because crop_pct is a ratio you have to divide to recover them and the
    division is where the mistakes live. crop_pct() reports it for comparison
    with other people's configs; nothing here consumes it.

    The numbers belong to whichever model was validated with them: each
    encoder config's default_factory sets its own, and its parts list how they
    differ from the ImageNet ViT values below.
    """
    scale_size:    int = 256
    crop_size:     int = 224
    interpolation: str = 'bicubic'
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225)

    #: 'none' keeps RGB as given. 'grey' is luminance replicated to three
    #: channels, because a patch embedding takes three; colour leaves the
    #: problem entirely, and both sides of a comparison have to use it or the
    #: two are not describing the same thing.
    preprocess: str = 'none'

    BASELINE = {'scale_size': 256, 'crop_size': 224, 'interpolation': 'bicubic',
                'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225),
                'preprocess': 'none'}

    def crop_pct(self) -> float:
        return self.crop_size / self.scale_size

    def build(self) -> transforms.Compose:
        if self.preprocess not in ('none', 'grey'):
            raise ValueError(
                f"preprocess must be 'none' or 'grey', got {self.preprocess!r}")
        if self.interpolation not in _INTERPOLATION:
            raise ValueError(
                f'interpolation must be one of {sorted(_INTERPOLATION)}, '
                f'got {self.interpolation!r}')
        steps = [
            transforms.Resize(self.scale_size,
                              interpolation=_INTERPOLATION[self.interpolation]),
            transforms.CenterCrop(self.crop_size),
        ]
        if self.preprocess == 'grey':
            steps.append(transforms.Grayscale(num_output_channels=3))
        steps += [
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ]
        return transforms.Compose(steps)

    def build_tensor(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """The same pipeline for a uint8 BATCH `[N, H, W, 3]`, run wherever the
        batch is -- on the card, in one call, instead of PIL tile by tile. This
        is the one `TileEncoder._run` uses; `build()` stays as the reference it
        is tested against (`test_tile_encoder`).

        Step for step what `build()` does to a PIL image:

            Resize      skipped when the short side already IS scale_size --
                        PIL returns a copy then, so both are exact. Otherwise
                        float resize with antialias, rounded back to the 0..255
                        grid PIL's uint8 output sits on. NOT bit-equal to PIL
                        there; the test measures by how much.
            CenterCrop  the same torchvision function, so the same offsets
            Grayscale   PIL's own integer luminance, (19595 R + 38470 G +
                        7471 B + 2^15) >> 16, replicated to three channels
            ToTensor    / 255 on the uint8 values, as ToTensor does
            Normalize   the same torchvision function

        Every encoder here reads 256 px tiles with scale_size 256 (gigapath,
        uni2, convnext), so the resize is the skipped one and the result is
        what `build()` gives. CONCH resizes 256 -> 448, which is the case the
        rounding note is about."""
        from torchvision.transforms import functional as TF       # noqa: PLC0415
        self.build()                     # the same refusals, raised the same way
        interp = _INTERPOLATION[self.interpolation]
        scale, crop, grey = self.scale_size, self.crop_size, self.preprocess == 'grey'
        mean, std = list(self.mean), list(self.std)

        def apply(batch: torch.Tensor) -> torch.Tensor:
            if batch.dtype != torch.uint8 or batch.ndim != 4 or batch.shape[-1] != 3:
                raise ValueError(f'expected uint8 [N, H, W, 3], got {batch.dtype} '
                                 f'{tuple(batch.shape)}')
            x = batch.permute(0, 3, 1, 2)
            if min(x.shape[-2:]) != scale:
                x = TF.resize(x.float(), scale, interpolation=interp, antialias=True)
                x = x.round_().clamp_(0, 255).to(torch.uint8)
            x = TF.center_crop(x, [crop, crop])
            if grey:
                r, g, b = x.int().unbind(1)
                lum = ((r * 19595 + g * 38470 + b * 7471 + 32768) >> 16).to(torch.uint8)
                x = lum.unsqueeze(1).expand(-1, 3, -1, -1)
            # .contiguous() as ToTensor does. The VALUES are the same either
            # way, but the permute above leaves a channels-last layout, and
            # under fp16 cuDNN picks another convolution algorithm for it:
            # GigaPath's tokens move by 5e-2 without it.
            x = x.contiguous().float().div_(255.0)
            return TF.normalize(x, mean=mean, std=std)
        return apply


#: The patch size (px) of the ViT encoders that may read a tile at its own size (`TileEncoderConfig.transform_for_tile`), by registered name.
#: An encoder not listed here reads its own tile only (`EncoderTiles`).
TILE_PATCH_PX: Dict[str, int] = {'uni2': 14, 'gigapath': 16, 'uni': 16}


@dataclass(frozen=True)
class CellGeometry:
    """How an encoder's cells lie on a level (made from a config, never stored: not identity). What the ENCODER says of its cells; how a search
    lays the query and the regions on them (query stride, edge, move) is the search's own."""
    kind: str                     # which source makes the cells: a key of slidewin's `CELL_SOURCES` ('tiles' | 'block-map')
    cell_px: int                  # px of one cell at the level
    tile_cells: int               # a tile is tile_cells x tile_cells cells
    sheets: Tuple[int, ...]       # px offsets (both axes) of the map's sheets: 'tiles' (0, tile / 2) with the offset lattice, else (0,); 'block-map' (0,)
    norm: str                     # how a tile and a window are normalised: a key of slidewin's `UNIT_NORMS`


@dataclass(frozen=True)
class TileEncoderConfig(IdentifiedConfig):
    """Base for every encoder config. Implementations add their own fields.

    batch_size is excluded from identity and that is not a convenience: a ViT
    normalises per sample -- LayerNorm, no cross-sample coupling -- so batching
    cannot change a single vector. It is also the most-tuned knob in the repo,
    and hashing it would throw away every cached result on a throughput
    experiment.

    `head` names which of the model's outputs is the feature. '' is the one its
    authors decided on, and for a bare ViT that is the only one there is. CONCH
    is why the field exists: its image tower is a ViT under an attentional
    pooler, and those are two vectors in two spaces, 768-d and 512-d.

    It is NOT in NOT_IDENTITY (two heads are two different vectors, usually of
    two different widths) and not in TileEncoder._VARIABLE (it decides what gets
    built, not how it is run).

    `pooling` names the reduction applied after the head. '' is again the
    model's own answer -- 'cls' for a ViT, 'gap' for a CNN. It is a FIELD and
    not an argument to features(), and that is the whole point: what an encoder
    produces has to be a property of the encoder, or `encoder(patches)` cannot
    honour it: anything that changes the vectors is a field, because a mutation
    performed after construction leaves nothing for an id to record.
    """
    model:     ModelConfig     = field(default_factory=ModelConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    batch_size: int = 128
    head: str = ''
    pooling: str = ''

    BASELINE = {'model': 'ModelConfig', 'transform': 'TransformConfig',
                'head': '', 'pooling': ''}
    NOT_IDENTITY = ('batch_size',)

    #: Accepted spellings of `head` -> the value this config stores. A model
    #: with one output still lists the aliases that name it, so a sweep over
    #: head='trunk' reaches every encoder for which that is true instead of
    #: raising on the ones that never needed the word.
    #:
    #: No type annotation, and that is load-bearing rather than an omission: an
    #: annotated name with a default in a dataclass body is a FIELD. It would
    #: reach the identity parts, and it would be settable per instance, which
    #: would let a caller widen the value domain from the outside. BASELINE and
    #: NOT_IDENTITY above are unannotated for the same two reasons.
    HEADS = {'': ''}

    #: The same table for `pooling`, and closed for the same reason. It looked
    #: at first as though it could not be, because 'rings{n}' and 'grid{H}x{W}'
    #: are parameterised families with no finite spelling -- but the grid family
    #: has to DIVIDE the patch grid (pooling_kinds raises 'does not divide'), so
    #: which grids are legal was always a property of the model. Enumerating
    #: them per class writes that down instead of discovering it on the first
    #: forward, after a gigabyte of weights has loaded.
    POOLINGS = {'': ''}

    def __post_init__(self):
        """Reject an unknown head or pooling; collapse the synonyms of a known one.

        Collapsing is the point, not tidiness. If 'trunk' and '' name the same
        computation on this model and both survived into the config, they would
        produce two encoder_ids over one set of vectors -- two byte-identical
        stores nobody can tell apart afterwards, which is what ConfigIdentity
        exists to prevent. The alias is accepted at the door and does not get
        past it. 'cls' and '' are the same pair for GigaPath.

        Rejecting matters too: head='trunk' handed to a config with no trunk
        head would otherwise be ignored, do nothing, and still be recorded in
        the id as though it had.

        self.HEADS resolves on the instance's actual class, so this one method
        serves every subclass -- the same shape as identity_parts reading
        self.NOT_IDENTITY.
        """
        for name, table in (('head', self.HEADS), ('pooling', self.POOLINGS)):
            value = getattr(self, name)
            try:
                canonical = table[value]
            except KeyError:
                raise ValueError(
                    f'{type(self).__name__} has no {name} {value!r}. Accepts: '
                    f'{", ".join(repr(k) for k in table)}   '
                    f"('' is the model's own answer)") from None
            object.__setattr__(self, name, canonical)  # frozen; the only way in

    def with_model(self, **over) -> 'TileEncoderConfig':
        """A copy with some ModelConfig fields changed.

        `dtype` lives on the nested ModelConfig, so changing it would otherwise
        mean respelling `arch` at every call site -- and a caller who has to
        retype the architecture to switch precision will eventually retype it
        wrong. One source of truth for what the model is, one short way to vary
        the parts that are not the model.

            GigaPathEncoderConfig(batch_size=1024).with_model(dtype='fp32')
        """
        import dataclasses as _dc
        return _dc.replace(self, model=_dc.replace(self.model, **over))

    def transform_for_tile(self, tile_size: int) -> TransformConfig:
        """The transform this encoder reads a tile of `tile_size` px with. The default tile: its own, unchanged. Another size: the tile at its
        own size, not resized, its side cut at the centre to a whole number of patches (uni2, patch 14: 1024 -> 1022; gigapath, patch 16: 1024).
        The transform is part of the encoder's identity, so a feature store of one tile size is never read as another's."""
        if int(tile_size) == self.own_tile:
            return self.transform
        name: str = self.arm_name
        if name not in TILE_PATCH_PX:
            raise ValueError(f'{name or type(self).__name__} reads {self.own_tile} px tiles only; the encoders that read a tile at its own size '
                             f'are {", ".join(sorted(TILE_PATCH_PX))}')
        patch: int = TILE_PATCH_PX[name]
        crop: int = int(tile_size) // patch * patch
        if crop < patch:
            raise ValueError(f'a tile of {tile_size} px is smaller than one {patch} px patch')
        import dataclasses as _dc
        return _dc.replace(self.transform, scale_size=int(tile_size), crop_size=crop)

    @property
    def own_tile(self) -> int:
        """The tile this encoder reads by default (EncoderTiles.own_tile of its registered name)."""
        return own_tile(self.arm_name)

    def for_tile(self, tile_size: int) -> 'TileEncoderConfig':
        """This config reading tiles of `tile_size` px: its transform from `transform_for_tile`, and its batch cut by the tokens a tile now has
        (`batch_size * (own_tile / tile_size)^2`, at least 1) so a big tile does not run the card out of memory. The own tile: this config itself."""
        if int(tile_size) == self.own_tile:
            return self
        import dataclasses as _dc
        batch: int = max(1, self.batch_size * self.own_tile * self.own_tile // (int(tile_size) * int(tile_size)))
        return _dc.replace(self, transform=self.transform_for_tile(tile_size), batch_size=batch)

    def build(self, device: torch.device, **kw) -> 'TileEncoder':
        raise NotImplementedError(
            f'{type(self).__name__} must implement build()')

    def cell_geometry(self, tile_size: int, overlap: bool) -> CellGeometry:
        """How this encoder's cells lie on a level: one vector a lattice tile, so the cell is the tile, two sheets (the main lattice and the one
        offset by half a tile) with `overlap`, normalised by the plain dot product (the features are unit)."""
        return CellGeometry('tiles', int(tile_size), 1, (0, int(tile_size) // 2) if overlap else (0,), 'dot')

    @property
    def arm_name(self) -> str:
        """The encoder's name in an arm and in a stage's label: the name it is registered as (a learned encoder says its own)."""
        return str(getattr(self, 'REGISTERED_AS', ''))

    def checkpoints(self) -> Tuple[str, ...]:
        """The files whose content is the encoder's beyond `model` (none for an FM). They are part of the trunk's key (`Retriever.trunk_id`)."""
        return ()


# ── the trunk stage: what one forward hands to every reader ───────────────────

ViewKey = Tuple[int, Tuple[int, ...], Tuple[int, ...], torch.dtype, torch.device, int]


def view_key(t: torch.Tensor) -> ViewKey:
    """What memory a tensor views and in which state: where it starts, its shape and strides, its dtype and device, the version of its storage (an in-place write moves it).
    Two tensors with one key hold the same values as long as one of them is alive (its storage cannot be given to another tensor)."""
    return (int(t.data_ptr()), tuple(t.shape), tuple(t.stride()), t.dtype, t.device, int(t._version))


@dataclass(frozen=True)
class TrunkOut:
    """One batch through a trunk, in the dtype it computes in: `layers` block index (0-based) -> that block's patch tokens as a grid [B, g, g, D], BEFORE the final norm
    (the blocks `TrunkMemory.blocks` names); `tokens` [B, T, D] after the final norm, prefix tokens first (what the model's own forward returns)."""
    layers: Dict[int, torch.Tensor]
    tokens: torch.Tensor


class TrunkMemory:
    """What the readers of ONE loaded trunk share: the blocks they want kept (`want`) and, when `on`, the last batch's `TrunkOut`, found again by the memory the batch views
    (`view_key`) and the reader's tag (its numerics, its transform, and the caller's autocast when the numerics lets it in: `TileEncoder.trunk`). One object per loaded
    model (`_set_model`): every view of the encoder (`pooling_view`, `variant`) holds the same one. Off by default: a pipeline or a training run never keeps a batch."""

    def __init__(self) -> None:
        self.on: bool = False
        self.blocks: Tuple[int, ...] = ()
        self.key: Optional[Tuple[Any, ...]] = None
        self.held: Optional[torch.Tensor] = None        # the batch itself: while it is held its memory cannot be reused
        self.out: Optional[TrunkOut] = None
        self.calls: int = 0
        self.hits: int = 0

    def want(self, blocks: Tuple[int, ...]) -> None:
        """Keep these blocks too (the union of what every reader asked for); what is held is let go."""
        self.blocks = tuple(sorted(set(self.blocks) | set(int(b) for b in blocks)))
        self.clear()

    @staticmethod
    def key_of(tiles: torch.Tensor, tag: Tuple[Any, ...]) -> Tuple[Any, ...]:
        return (view_key(tiles), tag)

    def find(self, tiles: torch.Tensor, tag: Tuple[Any, ...]) -> Optional[TrunkOut]:
        self.calls += 1
        if self.on and self.key is not None and self.key == self.key_of(tiles, tag):
            self.hits += 1
            return self.out
        return None

    def keep(self, tiles: torch.Tensor, tag: Tuple[Any, ...], out: TrunkOut) -> None:
        if self.on:
            self.key, self.held, self.out = self.key_of(tiles, tag), tiles, out

    def clear(self) -> None:
        self.key, self.held, self.out = None, None, None


# ── the encoder ───────────────────────────────────────────────────────────────

class TileEncoder(IdentifiedBuild):
    """Base for a tile encoder. Subclasses set cfg, device, model, and override
    _compute_model_spec.

    Provides the batch loop, the identity surface, `variant`, and features() for
    the two kinds whose reduction is arithmetic. A token model must say which
    token, because nothing here can know.
    """

    #: Fields a variant may change. Everything else decides what gets BUILT, so
    #: changing one has to go through a real construction or the object would
    #: describe a model it does not have.
    _VARIABLE = ('dtype', 'batch_size', 'transform')

    cfg: TileEncoderConfig

    def check_tile(self, tile_size: int) -> None:
        """Raise when this encoder cannot read tiles of `tile_size` px. An FM reads whatever its transform makes of a tile; a learned
        encoder trained on one tile size says it here (`CoaeEncoder`)."""

    # ── the network, and how a batch runs through it ─────────────────────────

    def _set_model(self, model: torch.nn.Module, *, multi_gpu: bool = False,
                   compile: bool = False) -> None:
        """THE place a built network becomes this encoder's. Every subclass
        builds its trunk and hands it here; none wraps it itself.

        Two attributes, because they are two things:

            self.model    the network itself, always: what identity hashes
                          (`weights_id`), what the spec is read off, what
                          forward_intermediates and the depth are asked of,
                          what train()/eval() switch. Never a wrapper.
            self.runner   how a batch is pushed through it: compiled
                          (`compile`, a config field) and/or split across the
                          visible cards (`multi_gpu`, which is not -- how many
                          cards ran it does not change a single weight). Only
                          the forwards that call the model itself use it.

        Keeping the wrapper off `self.model` is what keeps `weights_id` (and
        so the feature cache) the same on one card and on four.
        forward_intermediates is not forward, and DataParallel replicates only
        forward, so a ViT's spatial and layer exits run on self.model -- one
        card -- whatever `runner` is.

        The dtype the weights are held in comes from `cfg.model.numerics()`, so
        `self.cfg` is set before this is called."""
        model = model.to(self.device).eval()
        model = self.cfg.model.numerics().cast(model)       # bf16: the weights themselves are cast (the forward then runs with autocast off); fp16 / fp32: untouched
        self.model = model
        self.trunk_memory: TrunkMemory = TrunkMemory()      # shared by every view of this encoder (`pooling_view` / `variant` copy the reference)
        runner = torch.compile(model, mode='reduce-overhead') if compile else model
        self._compiled: bool = bool(compile)       # CUDA graphs: `_run` feeds the runner full batches and copies its outputs out
        if multi_gpu and torch.cuda.device_count() > 1:
            runner = torch.nn.DataParallel(runner)
        self.runner = runner

    # ── what this model's output looks like ──────────────────────────────────

    @property
    def model_spec(self) -> ModelOutputSpec:
        """Computed on every read, not stored, and that is the point.

        `transform` is in _VARIABLE and `variant` clones by copying __dict__, so
        an attribute set in __init__ survives a transform change while the
        config that produced it does not. feat_hw is derived from crop_size,
        so a stored value would make the clone report the grid of a transform
        it no longer has, and every pooling would fold the token axis on those
        numbers.

        Recomputing costs a handful of attribute reads. `_pool` asks once per
        BATCH, not once per tile, so at batch 1024 a 200k-tile slide reads this
        about 200 times.

        Not cached. functools.cached_property would put the staleness straight
        back, keyed on an object that variant() deliberately reuses.
        """
        return self._compute_model_spec()

    def _compute_model_spec(self) -> ModelOutputSpec:
        """What kind, how wide, how many prefix tokens, what grid.

        The base refuses rather than guessing, for the reason every other
        refusal in this file exists: a default that happens to fit the first
        implementation is wrong for the second one and says nothing when it is.
        A timm ViT gets this from _vit_model_spec below; anything else -- a CNN
        with a feature map, a tower behind an attentional pooler -- answers
        differently and must say so here.
        """
        raise NotImplementedError(
            f'{type(self).__name__} must implement _compute_model_spec(). '
            f'A timm ViT can return self._vit_model_spec().')

    def _vit_model_spec(self) -> ModelOutputSpec:
        '''The four numbers for a timm VisionTransformer, none of them assumed.

        Read off `self.model`, which is never a wrapper (`_set_model`):
        nn.DataParallel defines no __getattr__ of its own, so `embed_dim`,
        `num_prefix_tokens` and `patch_embed` would all raise through one.

        num_prefix has no default, deliberately. `getattr(m, 'num_prefix_tokens',
        1)` is right for GigaPath and wrong for every model carrying registers --
        5 for the DINOv2 _reg4 variants, 9 for UNI2-h, where eight register
        tokens would be averaged in as if they were patches, silently, showing
        up only as a slightly worse score. Crashing is the better failure.

        feat_hw comes from crop_size and patch_size, NOT from
        patch_embed.grid_size. grid_size is the grid the module was CONSTRUCTED
        for -- timm calls it `prev_grid_size` when it resamples position
        embeddings -- so under dynamic_img_size it describes an input this
        encoder may never see. patch_size is the stable half: it changes only
        through an explicit set_input_size().

        The two halves also come from two different places on purpose, which is
        what makes tokens_spec's count check evidence rather than a tautology:
        this says how many tokens there should be, the forward pass says how
        many there are. Derive it from the output instead and they can never
        disagree -- which is exactly how Token Merging went unnoticed.
        '''
        m = self.model
        if not isinstance(m.head, torch.nn.Identity):
            raise ValueError(
                f'pooling needs a feature extractor, but model.head is '
                f'{type(m.head).__name__}. Build the model with num_classes=0.')
        ph, pw = (int(v) for v in m.patch_embed.patch_size)
        crop = int(self.cfg.transform.crop_size)
        if crop % ph or crop % pw:
            raise ValueError(
                f'crop_size {crop} is not a multiple of patch_size ({ph}, {pw}); '
                f'the patch grid would not divide the input. Either set '
                f'dynamic_img_pad on the model or pick a crop that divides.')
        return ModelOutputSpec(kind='tokens', dim=int(m.embed_dim),
                               feat_hw=(crop // ph, crop // pw),
                               num_prefix=int(m.num_prefix_tokens))

    # ── capability gates ─────────────────────────────────────────────────────

    def _require_grid(self, what: str) -> None:
        """Anything with a feature grid, whether or not it has tokens.

        Kept apart from _require because the relation is one-way. 'tokens' with
        a feat_hw can always be laid out as a map; 'spatial' can never be laid
        out as tokens, because the prefix a token model carries does not exist.
        Asking _require for 'spatial' would have refused every ViT here, all
        three of which are 'tokens'.
        """
        spec = self.model_spec
        if spec.kind == 'vector' or spec.feat_hw is None:
            raise TypeError(
                f'{what} needs a model with a feature grid and this one is '
                f'{spec.kind!r} with feat_hw {spec.feat_hw}. features() works '
                f'for every kind.')

    def _require(self, kind: str, what: str) -> None:
        if self.model_spec.kind != kind:
            raise TypeError(
                f'{what} needs a {kind!r} model and this one is '
                f'{self.model_spec.kind!r} (dim {self.model_spec.dim}'
                + (f', feat_hw {self.model_spec.feat_hw}'
                   if self.model_spec.feat_hw else '')
                + f'). features() works for every kind.')

    # ── encoding ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run(self, images, reduce: Optional[Callable],
             forward: Optional[Callable] = None) -> torch.Tensor:
        """One batch loop. Every exit's result stays on the encoder's device.

        `forward` is how the model is asked, defaulting to `self.runner` (the
        network, compiled and/or split across cards; `_set_model`). Only
        spatial() passes something else: a ViT's feature map comes out of
        forward_intermediates, which is a different method rather than a
        different argument. Everything the loop is for -- the transform, the
        batching, the autocast context, the .float() before reduce -- is the
        same whichever exit is being read, and having two copies of it was how
        one of them would eventually get the dtype order wrong.

        Order is fixed here and not left to the callback: .float() runs BEFORE
        reduce. Under autocast the output arrives fp16, and a reduction means
        .mean() or .std() over a couple of hundred vectors -- in fp16 that
        quietly degrades the averaged parts while leaving a single selected
        token exactly right. The symptom is "averaging poolings do not help",
        which reads as a result rather than an error.

        NOTHING HERE MOVES A RESULT TO THE HOST. Whether it goes there is the
        caller's decision: a cache write or numpy moves it, a similarity on the
        GPU does not. The size is the caller's too:
        [N, 197, 1536] fp32 is 1.21 MB per tile, so 68k tiles at once would be
        82 GB on the device -- a caller that encodes that many either chunks its
        calls or passes `reduce` (applied per batch, so `lambda t: t.cpu()` moves
        each batch as it is made).

        `images` is a list (PIL images or `[H, W, 3]` arrays) or a uint8 batch
        `[N, H, W, 3]` -- one interface, one preprocessing. Either is moved to
        the device as uint8 and transformed there (`TransformConfig.
        build_tensor`), so the transform does not take the CPU the DataLoader
        workers need.

        The numerics (the autocast context, the dtype the input is handed to
        the model in) come from `cfg.model.numerics()`.
        """
        forward = forward or self.runner
        numerics = self.cfg.model.numerics()
        ctx = numerics.context(self.device.type)
        prep = self._tensor_transform()
        # A compiled runner replays one CUDA graph per input shape: every batch it sees is a full one (the last is padded with copies of its
        # own last tile, the padded rows dropped after), and its outputs live in the graph's static buffers, so they are copied out before
        # the next call overwrites them.
        graphed = self._compiled and forward is self.runner
        size = self.cfg.batch_size
        out = []
        for start in range(0, len(images), size):
            batch = numerics.inputs(prep(self._uint8_batch(images[start:start + size])))
            n = len(batch)
            if graphed and n < size:
                batch = torch.cat([batch, batch[-1:].expand(size - n, *batch.shape[1:])])
            with ctx:
                raw = forward(batch)
            raw = raw[:n].clone().float() if graphed else raw.float()
            out.append(raw if reduce is None else reduce(raw))
        return torch.cat(out, dim=0)

    def _uint8_batch(self, chunk) -> torch.Tensor:
        """`[B, H, W, 3]` uint8 on the device, from a uint8 tensor slice or a
        list of tiles. Tiles of different sizes cannot share a batch; that is
        refused rather than padded."""
        if isinstance(chunk, torch.Tensor):
            batch = chunk
        else:
            arrays = [_as_uint8_rgb(img) for img in chunk]
            shapes = {a.shape for a in arrays}
            if len(shapes) > 1:
                raise ValueError(f'tiles of different shapes in one batch: '
                                 f'{sorted(shapes)}')
            batch = torch.from_numpy(np.stack(arrays))
        return batch.to(self.device, non_blocking=True)

    def _tensor_transform(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """`cfg.transform.build_tensor()`, built once per transform. Keyed on
        the transform itself because `variant` copies this object's __dict__:
        a clone with a new transform must not reuse the old one's function."""
        held = self.__dict__.get('_tensor_tf')
        if held is None or held[0] != self.cfg.transform:
            held = (self.cfg.transform, self.cfg.transform.build_tensor())
            self.__dict__['_tensor_tf'] = held
        return held[1]

    @property
    def feature_pooling(self) -> str:
        """What features() reduced by: 'cls', 'gap', 'rings3', 'identity', ...

        It does not read model_spec.kind: the MODEL's shape cannot describe a
        reduction that may have happened after a head. POOLINGS resolves '' --
        at construction, in a table, per config -- so by the time anything asks, cfg.pooling names
        a concrete mode and there is nothing left to infer.

        A store of features() output is labelled with this rather than with a
        literal, because the caller writing the label takes any encoder while
        the label is only ever true of one: 'cls' is true of GigaPath and false
        of every CNN, whose features() is a global average.

        It is also what vector_from reduces BY, which is the point: the label
        and the arithmetic read the same attribute, so a store cannot say one
        thing while holding another.
        """
        if not self.cfg.pooling:
            raise NotImplementedError(
                f"{type(self.cfg).__name__} has not said what '' means for it. "
                f"Map '' to a concrete mode in its POOLINGS -- 'cls' for a ViT "
                f"whose answer is the CLS, 'gap' for a feature map, 'identity' "
                f"where a head already produced the vector. Guessing here would "
                f"answer a question only the model's authors can.")
        return self.cfg.pooling

    # ── head and pooling ─────────────────────────────────────────────────────

    def apply_head(self, raw: torch.Tensor) -> torch.Tensor:
        """cfg.head, applied to the trunk's output. Base: there is no head.

        self.model is ALWAYS the trunk, never the trunk with something bolted
        on, so that tokens() and spatial() can hand back what the model itself
        produced. Anything after it lives here, and runs on the device: _run
        hands this a device tensor and only the result of the reduce crosses to
        the host.
        """
        return raw

    def pool(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """[B, ...] -> [B, n, D] slots, each L2-normalised. Runs on the device.

        A step, not an exit. pooled() is the exit and calls this inside the
        batch loop; vector_from calls it in the same place. The distinction
        matters because vector_from is handed a TENSOR and has no images to
        start a second batch loop with.

        It branches on the RANK of what it was handed, and not on
        model_spec.kind. That is the whole difference between this version and
        the one before it. model_spec describes the MODEL's output; by the time
        this runs, apply_head may have replaced it with something else --
        CONCH's attentional pooler turns [B, 785, 768] into [B, 512], so a
        'tokens' kind would send a two-dimensional tensor into pooling_kinds and
        get told it is not [N, T, D]. Reading the tensor cannot go stale that
        way, and it is the same rule the rest of this module now follows:
        measure what is in hand, do not consult a claim about something else.

        Rank settles it completely:

            2   already one vector per tile -- a head reduced it, or the model
                never had an axis to reduce. Nothing left to pool.
            3   [B, T, D] channel-last, which is what pooling_kinds reads.
            4   [B, C, H, W] channel-first -- a feature map. Permuted rather
                than refused, which hands rings and grids to a CNN, where they
                mean exactly what they mean for a ViT.

        `spec` is still model_spec, and that is the part this does not fix: a
        head that RESHAPES without collapsing -- [B, T, D] -> [B, T', D'] --
        would leave num_prefix and feat_hw describing the wrong grid, and
        pooling_kinds' token-count check is what would catch it. No such head
        exists here yet. When one does, it has to hand out its own spec, and
        this is the line that will need it.

        Override to add a pooling this encoder alone has.
        """
        if x.ndim == 2:
            if mode not in ('identity', 'gap'):
                raise ValueError(
                    f'{type(self).__name__} was handed one vector per tile '
                    f'({tuple(x.shape)}), so there is nothing for {mode!r} to '
                    f"reduce. Legal here: 'identity'.")
            return F.normalize(x, dim=-1).unsqueeze(1)
        if x.ndim == 4:
            if mode == 'gap':
                return F.normalize(x.mean(dim=(-2, -1)), dim=-1).unsqueeze(1)
            # [B, C, H, W] -> [B, H*W, C]. num_prefix is 0 for a feature map, so
            # slot 0 comes out as the global average and is named 'gap' rather
            # than 'cls' -- pooling_kinds and SUMMARY_SLOT already do that,
            # without a branch here.
            x = x.flatten(2).transpose(1, 2)
        return pooling_kinds(x, mode, self.model_spec)

    def vector_from(self, raw: torch.Tensor) -> torch.Tensor:
        """One [B, ...] batch of model output -> [B, D], L2-normalised.

        head, then pooling, then one vector. Not a branch in sight: which head
        and which pooling are both cfg, and every encoder in the project goes
        through this same line, so none can ignore cfg.pooling.

        What each config still has to say is what '' means for it -- 'cls' for
        a ViT whose answer is the CLS, 'gap' for a feature map, 'identity' where
        a head already produced the vector. That is one entry in POOLINGS, and
        it is a NAME rather than arithmetic, which is the only part a base class
        genuinely cannot know: pick the wrong token out of 197 and nothing
        fails, the retrieval score is merely worse, and that reads as a property
        of the model.

        The flatten is where n slots become one vector, and it fixes their
        relative weight at equal. That is concat_slots' recipe, so the cosine
        of the result is the mean of the per-slot cosines. Weighting them
        differently is a third axis and nothing in the repo opens it; when
        something does, it is a config field, because it changes the vectors and
        the id has to carry it.
        """
        return F.normalize(
            self.pool(self.apply_head(raw), self.feature_pooling).flatten(1),
            dim=-1)

    # ── model mode ───────────────────────────────────────────────────────────

    def train(self, mode: bool = True) -> 'TileEncoder':
        """Put the trunk in training or eval mode. Returns self, as
        `nn.Module.train` does, so it chains.

        A passthrough and not an override: this class is NOT an `nn.Module`.
        It exists because the reflex every training loop has -- `model.train()`
        before the loop, `model.eval()` after -- CANNOT REACH THE TRUNK from
        outside without it. A caller fine-tuning through `features_with_grad`
        holds two objects: the head, which is an `nn.Module` they built and
        put in the optimizer, so `head.train()` is written without thinking;
        and this encoder, which is not one, so `enc.train()` would have been
        an AttributeError and `self.model` is a level in.

        Two things then line up to make the omission invisible. Every encoder
        here constructs with `.eval()`, so the trunk's default is the opposite
        of a fresh `nn.Module`'s. And a FROZEN-encoder loop is correct with no
        trunk `.train()` in it at all -- so the fine-tuning loop that gets
        written by copying that one inherits a gap that was right to be there
        before.

        Nothing registered today notices the difference: the three ViTs and
        ConvNeXt V2 carry no BatchNorm and leave drop_path at 0. A trunk that
        does carry them would fine-tune against frozen running statistics with
        stochastic depth switched off, and neither of those raises.

        Mode is NOT hashed. It decides how the model runs, not what was built,
        and `variant()`'s `_VARIABLE` is the list of things a second view over
        one set of weights may differ in -- mode is not on it because a mode
        is not a second view, it is a state of the one model both views share.
        """
        self.model.train(mode)      # `runner` wraps these same modules
        return self

    def eval(self) -> 'TileEncoder':
        return self.train(False)

    # ── exits: five ways out, each handing back ONE tensor ───────────────────
    #
    # One tensor and not (tensor, spec) so that __call__ keeps satisfying
    # EncodeFn -- a bare Callable[[List], Any] that PatchingLib, the mpp
    # estimator and several plain functions in the tests all speak. The
    # description is available from the *_spec method beside each exit, which
    # reads the tensor the caller already has and needs no second forward.

    def features(self, images) -> torch.Tensor:
        """[N, D] L2-normalised, reduced the way cfg says. Every encoder has it.
        On the encoder's device -- see `_run`: whether it goes to the host is
        the caller's decision.
        """
        return self._run(images, self.vector_from)

    def tokens(self, images, reduce: Optional[Callable] = None) -> torch.Tensor:
        """[N, T, D] fp32, not L2-normalised, NO head. Token models only.

        It does carry the model's FINAL NORM: forward_features ends with
        self.norm(x) (see _vit_spatial_forward). "Normalised" alone named two
        operations here, the final LayerNorm and an L2 unit length, and this
        exit has the first and not the second.

        The trunk's own output: self.model is always the trunk, so nothing here
        has been through cfg.head or cfg.pooling. That is what this exit is for.

        Normalising is left to whoever pools: mean-then-normalise and
        normalise-then-mean are different vectors, and only the first is what a
        pooled descriptor means.
        """
        self._require('tokens', 'tokens()')
        return self._run(images, reduce)

    def spatial(self, images, reduce: Optional[Callable] = None) -> torch.Tensor:
        """[N, C, H, W] fp32, NO head. The model's own feature map.

        Open to a token model as well as a 'spatial' one, and the asymmetry is
        real: a token model that has a grid IS a spatial model with prefix
        tokens in front, so the map is its patch tokens dropped into their
        cells. A spatial model is not a token model -- a CNN has no CLS to
        return -- which is why tokens() stays closed.

        This is the exit dense prediction wants. Pooling reduces the grid away;
        a segmentation head needs it intact, and reshaping tokens by hand means
        knowing where the prefix ends and what the grid is, which is two facts
        this class already holds and a caller would have to be told.
        """
        self._require_grid('spatial()')
        return self._run(images, reduce, forward=self._spatial_forward)

    @property
    def depth(self) -> int:
        """How many transformer blocks the trunk has: what a fraction in
        `Heads.resolve_encoder_layers` is a fraction of. Token models only."""
        self._require('tokens', 'depth')
        m = self.model
        blocks = getattr(m, 'blocks', None)
        if blocks is None:
            raise TypeError(f'{type(self).__name__}: the trunk has no `blocks`, '
                            f'so it has no block index to name')
        return len(blocks)

    def layer_tokens(self, images, indices,
                     reduce: Optional[Callable] = None) -> torch.Tensor:
        """[N, K, T, D] fp32: the LAYER TOKENS of each block in `indices`
        (absolute, 0-based), in that order -- the block's output with the
        model's final norm applied, prefix tokens first, the same layout and the
        same norm tokens() has. So the last block here IS tokens().

        One forward pass for all K: forward_intermediates collects the blocks
        it is asked for and no others (indices=None would keep every block,
        40 copies on a ViT-g). The host holds K times what tokens() holds, which
        is why encode_raw chunks it. `reduce` as in tokens(): `lambda t: t`
        keeps the result on the device."""
        self._require('tokens', 'layer_tokens()')
        indices = [int(i) for i in indices]

        def forward(batch):
            m = self.model
            got = m.forward_intermediates(batch, indices=indices, norm=True,
                                          output_fmt='NLC',
                                          return_prefix_tokens=True,
                                          intermediates_only=True)
            return torch.stack([torch.cat([prefix, patches], dim=1)
                                for patches, prefix in got], dim=1)
        return self._run(images, reduce, forward=forward)

    def features_with_grad(self, batch: torch.Tensor,
                           exit_name: str = 'spatial') -> torch.Tensor:
        """`spatial()`'s or `tokens()`' computation WITHOUT the inference
        wrapper: a BATCH in, fp32 out, on the device it arrived on and with
        GRADIENTS INTACT. The exit a training loop needs.

            exit_name='spatial'   [N, C, H/stride, W/stride]  prefix dropped,
                                  patches laid into their cells
            exit_name='tokens'    [N, T, D]                   prefix KEPT, so
                                  this is the one that can reach a CLS

        Both are offered because `spatial` cannot substitute for `tokens`: it
        drops the prefix, so a trunk being fine-tuned with a head on its CLS
        has no way to see that token through the spatial exit. `features()`
        needs no twin here -- pooling and L2-normalising a map or a token
        sequence is differentiable tensor arithmetic the caller can do itself.

        WHY THE PUBLIC EXITS CANNOT BE USED FOR THIS. Two things `_run` does
        are each independently disqualifying:

            @torch.no_grad()            no gradient reaches the trunk
            the inference transform     Resize(scale) then CenterCrop(crop),
                                        so a 256 px tile silently becomes a
                                        224 px centre crop

        None of that is wrong for inference; all of it is wrong for a trunk
        being fine-tuned. What IS shared is the forward itself, so that is the
        only thing this calls -- the normalisation, the batching and the
        device are the caller's, which is what lets a DataLoader's tensor go
        straight in.

        `.float()` after the autocast block, matching `_run`'s order and
        reason: whatever reads this is being trained, and fp16 features would
        put its gradients in half precision for no saving, since the trunk's
        own activations are the memory.

        TRAIN/EVAL MODE IS THE CALLER'S, and `train()`/`eval()` above are how
        it is set -- this method does not touch it. Every encoder here
        constructs with `.eval()`, which is right for the inference exits and
        wrong for a trunk being fine-tuned, so a fine-tuning caller says
        `enc.train()` the way it says `head.train()`. No registered encoder
        notices today (no BatchNorm, drop_path 0, so both modes compute the
        same thing); a trunk that carries either would fine-tune against
        frozen running statistics with stochastic depth off, silently.

        Lives here rather than in a subclass: this method needs only
        `self.cfg` and the forwards this class already declares.
        Declared public here, every encoder gets it.
        """
        if exit_name == 'spatial':
            self._require_grid("features_with_grad(exit_name='spatial')")
            forward = self._spatial_forward
        elif exit_name == 'tokens':
            self._require('tokens', "features_with_grad(exit_name='tokens')")
            # The trunk's own forward, which is what tokens() runs too:
            # `_run`'s `forward or self.runner`. No head, not normalised. A compiled runner replays CUDA graphs
            # (inference only, static buffers): training reads the eager network.
            forward = self.model if self._compiled else self.runner
        else:
            raise ValueError(
                f"exit_name must be 'spatial' or 'tokens', got {exit_name!r}. "
                f"features() has no twin here on purpose -- reducing a map or "
                f"a token sequence to one vector is differentiable arithmetic "
                f"the caller can do itself")

        numerics = self.cfg.model.numerics()
        with numerics.context(batch.device.type):
            out = forward(numerics.inputs(batch))
        return out.float()

    # ── the two stages: the trunk, and what is read off it ───────────────────

    def _trunk_forward(self, x: torch.Tensor, blocks: Tuple[int, ...]) -> TrunkOut:
        """One prepared batch [B, 3, S, S] through the trunk. The base cannot know how; a timm ViT returns `self._vit_trunk(x, blocks)`."""
        raise NotImplementedError(f'{type(self).__name__} has no trunk stage')

    def _vit_trunk(self, x: torch.Tensor, blocks: Tuple[int, ...]) -> TrunkOut:
        """A timm VisionTransformer block by block: what its own forward computes (patch_embed, _pos_embed, patch_drop, norm_pre, the blocks, norm), with the patch
        tokens of `blocks` kept on the way. The same operations in the same order as `training/CoAE/Model.FmTokens._run` (test_encoders holds the two equal bit for bit)."""
        v: Any = self.model
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        p: int = int(v.num_prefix_tokens)
        layers: Dict[int, torch.Tensor] = {}
        i: int
        blk: Any
        for i, blk in enumerate(v.blocks):
            x = blk(x)
            if i in blocks:
                q: torch.Tensor = x[:, p:]
                g: int = int(round(math.sqrt(q.shape[1])))
                layers[i] = q.reshape(q.shape[0], g, g, q.shape[2])
        return TrunkOut(layers, v.norm(x))

    @torch.no_grad()
    def trunk(self, tiles: torch.Tensor) -> TrunkOut:
        """ONE batch, uint8 [B, H, W, 3], through the trunk (no batching here: the caller hands a batch). With the memory on, the same batch (the same memory, read with
        the same numerics and transform, under the same caller's autocast where the numerics lets it in) is run once however many readers ask. A numerics that is
        `alone` switches the caller's autocast off, so a reader inside one and a reader outside find the same output. Runs on `self.model` (never the compiled runner)."""
        numerics: Any = self.cfg.model.numerics()
        memory: TrunkMemory = self.trunk_memory
        tiles = tiles.to(self.device)
        cast: Optional[torch.dtype] = None if numerics.alone or not torch.is_autocast_enabled() else torch.get_autocast_gpu_dtype()
        tag: Tuple[Any, ...] = (self.cfg.model.dtype, self.cfg.transform, cast)
        found: Optional[TrunkOut] = memory.find(tiles, tag)
        if found is not None:
            return found
        with numerics.prepares(self.device.type):
            x: torch.Tensor = numerics.inputs(self._tensor_transform()(tiles))
        with numerics.context(self.device.type):
            out: TrunkOut = self._trunk_forward(x, memory.blocks)
        memory.keep(tiles, tag, out)
        return out

    def features_of(self, out: TrunkOut) -> torch.Tensor:
        """[B, D] unit vectors read off a trunk's output: what `features` returns for that batch (`vector_from` of the tokens, float32 first as in `_run`)."""
        return self.vector_from(out.tokens.float())

    def batch_features(self, tiles: torch.Tensor) -> torch.Tensor:
        """`features` of ONE batch already on the device, through the trunk stage when this encoder has one (so readers of one trunk share it), else `features` itself.
        A compiled encoder keeps its runner (the eager trunk is equal to it only to float rounding)."""
        if type(self)._trunk_forward is TileEncoder._trunk_forward or self._compiled:
            return self.features(tiles)
        return self.features_of(self.trunk(tiles))

    def share_trunk(self, pool: Any) -> None:
        """Called by an `EncoderPool` that shares trunks, once, when it builds this encoder: its trunk remembers the last batch."""
        self.trunk_memory.on = True

    def release_trunk(self) -> None:
        """Let the held batch and its output go (every reader has read it)."""
        self.trunk_memory.clear()

    def trunk_line(self) -> str:
        """How often the trunk was asked and how often the held batch answered ('' when never asked)."""
        m: TrunkMemory = self.trunk_memory
        return (f'trunk {self.cfg.arm_name} {self.cfg.model.dtype} (blocks kept {len(m.blocks)}): {m.calls} asked, {m.hits} reused') if m.calls else ''

    def _spatial_forward(self, batch: torch.Tensor) -> torch.Tensor:
        """One batch to [N, C, H, W]. The base cannot know how.

        A CNN returns a map already; a ViT has to be asked for one. Refusing
        here rather than guessing is the same rule as _compute_model_spec.
        """
        raise NotImplementedError(
            f'{type(self).__name__} must implement _spatial_forward() to offer '
            f'spatial(). A timm ViT can return self._vit_spatial_forward(batch).')

    def _vit_spatial_forward(self, batch: torch.Tensor) -> torch.Tensor:
        """The last block's patch tokens as [N, D, H, W], prefix already gone.

        forward_intermediates does three things by hand-rolling reshape would
        get wrong. It strips num_prefix_tokens itself; it derives H and W from
        the INPUT via patch_embed.dynamic_feat_size rather than from grid_size,
        the same correction _vit_model_spec makes; and it hands back NCHW.

        norm=True is not a detail. forward_features ends with self.norm(x), and
        that is what tokens() therefore carries. forward_intermediates applies
        it only when asked, so norm=False would make the two exits of one model
        return differently normalised features -- silently, and only visible as
        a segmentation head trained on a distribution the retrieval side never
        sees. prov-gigapath's own PCA notebook takes the default and gets the
        un-normed version.

        indices=1 is the last block alone. The default collects every block,
        which for a 40-layer ViT-g at batch 1024 is 40 copies of the map held at
        once to use one of them.

        On `self.model`, so this runs on a single card even when `runner` is
        split across several: forward_intermediates is not forward, and
        DataParallel replicates only the latter. The free-function token dump (GigaPathFunc_old, removed) made the same trade.
        """
        m = self.model
        return m.forward_intermediates(batch, indices=1, norm=True,
                                       output_fmt='NCHW',
                                       intermediates_only=True)[-1]

    def pooled(self, images, mode: str) -> torch.Tensor:
        """[N, n, D] slots for one reduction, chosen HERE rather than by cfg.

        The sweep tool. One config is one arm of an experiment and gets one
        encoder_id, which is what production wants; a bench comparing five
        poolings would otherwise load the weights five times to vary a string.

        What the n entries are called comes from pool_slots(mode, model_spec) --
        no tensor needed, so a caller writing a store does not run the reduction
        twice to learn the names.
        """
        return self._run(images, lambda t: self.pool(self.apply_head(t), mode))

    def __call__(self, images) -> torch.Tensor:
        """features(), under the name EncodeFn expects.

        PatchingLib's FeaturesMap.from_patch_container, KnnEstMpp and
        several plain functions in the tests all speak `Callable[[List], Any]`,
        which has nowhere to put a mode and nothing to receive a second return
        value. That is exactly why pooling is a CONFIG field: this call honours
        it without the protocol having to know it exists.
        """
        return self.features(images)

    # ── describing what an exit handed back ──────────────────────────────────

    def _slot_spec(self, t: torch.Tensor, pooling: str,
                   slots, layout: str) -> EncoderOutputSpec:
        """Shared tail: check the slot count, then describe.

        `shape` describes ONE slot, which is how StoreMeta reads its own dim
        beside its own slots (FeatureStore:198-201). The alternative -- shape
        describing the whole tensor -- would need a feat_hw for a slot axis that
        often has no grid behind it at all.
        """
        n = 1 if t.ndim == 2 else t.shape[1]
        if len(slots) != n:
            raise ValueError(
                f'{type(self).__name__}: {pooling!r} names {len(slots)} slots '
                f'{slots} but the tensor carries {n} ({tuple(t.shape)})')
        # The last axis IS one slot's width, in both layouts, which is why there
        # is no arithmetic here. pooled() hands back [N, n, D] with the slot
        # axis intact; features() hands back [N, n*D] but names ONE slot, so n
        # is 1 and the flattened width is that slot. A `// n` looks right for
        # the second and is wrong for the first -- it shipped for one revision
        # and turned pooled()'s D=6 into 1.
        return EncoderOutputSpec(
            shape=ModelOutputSpec('vector', int(t.shape[-1])),
            pooling=pooling, slots=tuple(slots), slot_layout=layout)

    def feature_spec(self, features: torch.Tensor) -> EncoderOutputSpec:
        """Describe what features() returned. One slot, whatever cfg.pooling was.

        ONE slot even for a multi-slot pooling, because vector_from flattened
        them: the file holds one vector per tile and `pooling` is the only
        record of what went into it. pool_slots(pooling, model_spec) recovers
        the internal structure for anyone who wants it.

        Takes the tensor rather than deriving the width from cfg. Deriving it
        would mean n_slots * model_spec.dim, which holds only while the
        reduction keeps the channel axis -- true of every selection and average,
        false the moment a head has weights.
        """
        name = self.feature_pooling
        return self._slot_spec(features, name, (name,), 'none')

    def pooled_spec(self, pooled: torch.Tensor, mode: str) -> EncoderOutputSpec:
        """Describe what pooled(images, mode) returned."""
        slots, layout = pool_slots(mode, self.model_spec)
        return self._slot_spec(pooled, mode, slots, layout)

    def tokens_spec(self, tokens: torch.Tensor) -> EncoderOutputSpec:
        """Describe what tokens() returned: the model's own output, unreduced.

        `slots` is empty and that is not an omission. A slot name says what one
        entry of a REDUCTION holds, and nothing has been reduced -- naming these
        entries is the reducer's job, done differently per mode and not always
        in the model's order (pooling_kinds' 'tokens' mode drops UNI2's eight
        registers). model_spec already says kind, dim, feat_hw and num_prefix,
        which is everything there is to say about an output nobody has touched.
        """
        self._require('tokens', 'tokens_spec()')
        if tokens.shape[1] != self.model_spec.n_tokens():
            raise ValueError(
                f'{type(self).__name__}: model_spec says T='
                f'{self.model_spec.n_tokens()}, tokens() produced '
                f'{tokens.shape[1]}')
        return EncoderOutputSpec(shape=self.model_spec, pooling='tokens')

    def spatial_spec(self, spatial: torch.Tensor) -> EncoderOutputSpec:
        """Describe what spatial() returned: the model's own feature map.

        The shape check is the cross-source one again: feat_hw comes from
        crop_size // patch_size and these two numbers come from the tensor the
        forward produced. They are computed by different code from different
        inputs, so agreement is evidence.
        """
        self._require_grid('spatial_spec()')
        want = self.model_spec.feat_hw
        if want is not None and tuple(spatial.shape[2:]) != tuple(want):
            raise ValueError(
                f'{type(self).__name__}: model_spec says feat_hw {tuple(want)}, '
                f'spatial() produced {tuple(spatial.shape[2:])}')
        return EncoderOutputSpec(shape=self.model_spec, pooling='spatial')

    # ── variants ─────────────────────────────────────────────────────────────

    def variant(self, **over) -> 'TileEncoder':
        """A second encoder over the SAME loaded model, configured differently.

        Sweeps are what this is for: batch size x precision, or two
        preprocessing arms. Building a second config would reload the weights to
        change a number, which in a throughput benchmark is most of what is
        being measured.

        Only _VARIABLE may change; anything else raises rather than handing back
        an encoder whose config disagrees with its weights. `dtype` lives on the
        nested ModelConfig, so it is rewritten there.
        """
        import dataclasses as _dc
        bad = set(over) - set(self._VARIABLE)
        if bad:
            raise ValueError(
                f'variant() cannot change {sorted(bad)} -- those decide what is '
                f'built. Construct a config instead. Changeable: '
                f'{list(self._VARIABLE)}')

        cfg = self.cfg
        if 'dtype' in over:
            from locascope.core.config.Numerics import numerics as _numerics   # noqa: PLC0415
            if _numerics(over['dtype']).weights is not cfg.model.numerics().weights:
                raise ValueError(f"variant() cannot change dtype {cfg.model.dtype!r} to {over['dtype']!r}: the weights are held in another dtype. "
                                 f'Construct a config instead (`cfg.with_model(dtype=...)`).')
            cfg = _dc.replace(cfg, model=_dc.replace(cfg.model,
                                                     dtype=over.pop('dtype')))
        cfg = _dc.replace(cfg, **over) if over else cfg

        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.cfg = cfg
        if 'transform' in over:
            clone._transform = cfg.transform.build()
        return clone


# ── choosing an implementation by name ────────────────────────────────────────

#: Registered name -> the module whose import registers it. ConfigIdentity's
#: registry fills by import side effect, so config_from('uni2') on its own says
#: "not registered" for a module nobody imported -- the failure its docstring
#: names. This table is what turns a --encoder flag into the right import.
#:
#: A module is imported when its encoder is asked for, so a run loads only
#: the timm/transformers code it uses. Importing several is safe: every
#: implementation sets HF_HOME to the same `_paths.MODEL_WEIGHTS_DIR`, and
#: deploy/slurm/_env.sh exports it before python starts.
_IMPLEMENTATIONS = {
    'gigapath':    'locascope.core.backbones.GigaPath',
    'uni2':        'locascope.core.backbones.Uni2',
    'uni':         'locascope.core.backbones.Uni',
    'conch_vit':   'locascope.core.backbones.ConchVit',
    'convnext_v2': 'locascope.core.backbones.ConvNeXtV2',
}


def encoder_names() -> list:
    """The names --encoder accepts. For argparse `choices`."""
    return sorted(_IMPLEMENTATIONS)


#: Encoder names that are a PATTERN, not a key of `_IMPLEMENTATIONS`: the module of each family, asked in this order. Each has
#: `config_of_name(name: str, **over) -> Optional[TileEncoderConfig]` (None: not a name of that family). Imported only when a
#: name is not an FM's, so an FM run loads none of them.
_NAME_FAMILIES: Tuple[str, ...] = ('locascope.core.backbones.CoaeEncoder',)     # <Fm>CoAE+<arm>


def encoder_config(name: str, **over) -> 'TileEncoderConfig':
    """The config registered as `name` (an FM, its module imported first), or the one a name family builds (`_NAME_FAMILIES`:
    a CoAE checkpoint `<Fm>CoAE+<arm>`, its trunk). KeyError on an unknown name, the known ones listed."""
    import importlib
    module: Optional[str] = _IMPLEMENTATIONS.get(name)
    if module is not None:
        importlib.import_module(module)
        return config_from(name, **over)
    family: str
    for family in _NAME_FAMILIES:
        cfg: Optional[TileEncoderConfig] = importlib.import_module(family).config_of_name(name, **over)
        if cfg is not None:
            return cfg
    raise KeyError(f'no encoder called {name!r}. Known: {", ".join(encoder_names())}, or a name of a family '
                   f'({", ".join(_NAME_FAMILIES)}; e.g. Uni2CoAE+xP2)')



def add_encoder_args(ap, base: 'TileEncoderConfig') -> None:
    """One `--encoder-*` flag per field of an encoder's config, nested ones
    included: `--encoder-batch-size`, `--encoder-model-dtype`,
    `--encoder-transform-...`. A flag not given leaves the field at what `base`
    holds (see `ConfigArgs`)."""
    from locascope.core.config.ConfigArgs import add_config_args                         # noqa: PLC0415
    add_config_args(ap, base, 'encoder')


def encoder_cfg_from_args(args, base: 'TileEncoderConfig') -> 'TileEncoderConfig':
    """`base` with every `--encoder-*` flag that was given applied."""
    from locascope.core.config.ConfigArgs import config_from_args                        # noqa: PLC0415
    return config_from_args(args, base, 'encoder')

def admissible_poolings(cfg, wanted) -> tuple:
    """(kept, dropped) out of `wanted`, by what this config admits.

    A sweep names the arms it wants compared; which of them a given model can
    actually do is the MODEL's property. GigaPath's 14x14 patch grid divides by
    7 and UNI2's 16x16 does not, so 'grid7x7' is an arm for one and not the
    other -- and pooling_kinds only says so after the weights have loaded.

    Returns the dropped ones rather than filtering silently, because a table
    with four arms where five were asked for still reads as a complete
    comparison unless something says otherwise.
    """
    keep = [m for m in wanted if m in cfg.POOLINGS]
    drop = [m for m in wanted if m not in cfg.POOLINGS]
    return keep, drop
