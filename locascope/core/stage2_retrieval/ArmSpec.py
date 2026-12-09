"""The name of an arm of the stage 2 bench, and what it means.

    uni2:SlidingWindow::cls_avg+mean@100
    └──── retriever ───────────────┘

An arm is a RETRIEVER and then any number of RERANKERS, joined by `::` (no method reranks a list now, so an
arm is a retriever alone). Each one is

    [encoder:]Method::pooling[+operation][{weights}][@K]

    encoder     which encoder reads the tiles; left out, the retriever's own (a reranker may name
                another: it encodes what it needs itself). `uni2@t1024`: the retriever's FM encoder
                reads tiles of 1024 px at their own size (no resize; without `@t`, the encoder's own tile: `EncoderTiles`)
    Method      what finds (a retriever) or reorders (a reranker) the windows
    pooling     how a tile's tokens are reduced to one vector (`cls`, `cls_avg`, `rings3`, ...);
                `raw` for a method that does not take one (the patch tokens as they are)
    +operation  a choice INSIDE the method: how the tiles of one field of view are put together
                (`mean`, `geomean`, `dmean` the window's tiles' cosines combined), which way a score is
                computed, which of its outputs the list is ordered by. A method with no such choice
                has no `+`
    {weights}   the checkpoint of a method that reads one the arm can name (`MethodInfo.weighted`: `WinEmbed`), after the
                operation: `+<op>{<weights>}`, a logical name (`<Family>/<file>`, `core/weights`) or an absolute path; left
                out, the method's default name. Identity is the file's content, so the path never changes an entry
    @K          keep the first K windows of the list this segment leaves. A retriever without it
                hands over its whole production list (`--k`); a reranker without it keeps all it
                was given. A list shorter than K is kept whole

The text of an arm is canonical: the retriever's encoder is always written, a reranker's only when it
is not the retriever's. `parse_arm(text, default_encoder).text()` is that text, so one arm has one name.

A CoAE checkpoint is a tile ENCODER (`core/backbones/CoaeEncoder.py`) of the sliding window and of the window embedder, like gigapath and uni2;
its pooling is the usage of the network (`COAE_PARTS`, `COAE_CELL_MAPS`):

    <Fm>CoAE+<arm>:SlidingWindow::fm_head+mean
    <Fm>CoAE+<arm>:SlidingWindow::latent-map-move96+mean
    <Fm>CoAE+<arm>:WinEmbed::latent
    <Fm>CoAE+<arm>:WinEmbed::cls+pca512

(`WinEmbed`'s `+operation` is its embedder, and optional: none = the trained one; `pca512` / `pca1024` a PCA fitted per slide level, `pca512all`
/ `pca1024all` one PCA for every level, `rand512` / `rand1024` a seeded random projection, none of them trained; `anc512` / `anc1024` the
untrained start of WinViT: `WINEMBED_EMBEDDERS`; `vit512-<code>` / `vit1024-<code>` the trained WinViT, `<code>` the letters of the mechanisms its run
switched on (`training/WinViT/Mechanisms.py`, `vit1024-RankInfoNCE+SubJitter`);
`latent-map`: the latent cells of the checkpoint stitched into a map of 32 px cells, each query tile moving +-96 px; the window embedder reads the
vector usages: its weights are a `winembed` checkpoint trained on them). A pooling is `<usage>[-move<px>][-M]`: `-move<px>` is how far each tile of
the query may move (a method with `MethodInfo.moves`: the sliding window; the px a multiple of the encoder's cell), `-M` searches the main lattice
only (`split_pooling`); `-expedge` (after `-move`, before `-M`) grows each tissue region's box by the photo's short side, rounded up to whole tiles
(`Context.photo_edge`; `SlidingWindow` and `WinEmbed` on one vector a tile: `uni2:WinEmbed::cls_avg-expedge+vit1024-<code>@300`). Which usages a method reads from a CoAE encoder is `COAE_READS`'s.
`<Fm>CoAE+<arm>` (`<Fm>`: `Giga` | `Uni2` | `Uni`, `COAE_FMS`) names the checkpoint `CoAE/<dir>/epoch<k>.pt` (`coae_weights`; the run's last epoch, `CoaeConfig.last_checkpoint`), `<arm>` being the training arm's code
(`CoaeConfig.arm`: `RP3`, `RN3`, `RP3.pool512.epochs12`, ...; it does not say the FM, the prefix does) and `<dir>` the directory of that run (`CoaeConfig.dir_name`:
`large-mix-vref`, `large-mix-vref-nce`, `large-mix-vref-uni2-nce`, ...; it does say the FM), got by building the config the code and the FM name and asking it. It is the first part of an arm only: a part after it names its own
encoder (`::gigapath:<Method>::<pooling>`). A learned encoder is an ENCODER FAMILY (`ENCODER_FAMILIES`): it parses its own names and says
what it can be read by, so this grammar does not know CoAE by name.

This file knows the NAMES and what each takes -- not how a method works. `RetrieverArms.py` (bench)
builds the retrievers and rerankers a spec names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

# the names of a CoAE checkpoint and its usages: no torch (`core/backbones/CoaeUsages.py`); re-exported here
from locascope.core.backbones.EncoderTiles import DEFAULT_TILE, own_tile
from locascope.core.backbones.CoaeUsages import (COAE_ARM, COAE_CELL_MAPS, COAE_DIR, COAE_FMS, COAE_MAP_BATCH, COAE_PARTS, COAE_TAG, COAE_TRAIN,
                                                 ArmSyntaxError, coae_encoder, coae_encoder_name, coae_weights)   # noqa: F401
# the families a weights name may be of, and the check of a written one: no torch (`core/weights/Registry.py`)
from locascope.core.weights.Registry import WINCONV, WINVIT, check_name
# the code of a trained WinViT (`+vit<width>-<code>`): its letter table is the training's, no torch
from locascope.training.WinViT.Mechanisms import is_embedder

#: the pooling of a method that takes none: the patch tokens, as they are
RAW: str = 'raw'

SEP: str = '::'

#: `{<weights>}` after a segment's operation: the checkpoint the arm names (`MethodInfo.weighted`).
WEIGHTS_OPEN: str = '{'
WEIGHTS_CLOSE: str = '}'

#: A pooling written with this suffix searches the main lattice only (`cls_avg-M`).
MAIN_ONLY: str = '-M'

#: A pooling written with this suffix (and a whole number of px after it) lets each tile of the query move that far (`latent-map-move96`).
MOVE_TAG: str = '-move'

#: A pooling written with this suffix grows each tissue region's box by the photo's short side, rounded up to whole tiles, before the windows are
#: laid (`cls_avg-expedge`), for a method that reads one vector a tile (`MethodInfo.grows`). A map read (`MAP_SEARCH`) grows its boxes itself and refuses it.
EXPEDGE_TAG: str = '-expedge'

#: An encoder written with this suffix (and a whole number of px after it) reads tiles of that size, at their own size (`uni2@t1024`).
#: Without it the tile is the encoder's own (`core/backbones/EncoderTiles`, no torch, so an arm's name needs none) and the text of the arm has
#: no tag; the tag is written only when the tile is not the encoder's own.
TILE_TAG: str = '@t'


def split_tile(text: str) -> Tuple[str, Optional[int]]:
    """`(encoder, tile px)` of a written encoder `<encoder>[@t<px>]`; the tile is None when `@t` is absent (the encoder's own, `encoder_tile`).
    ArmSyntaxError when `@t` is not followed by a whole number from 1."""
    name, at, digits = text.rpartition(TILE_TAG)
    if not at:
        return text, None
    if not digits.isdigit() or int(digits) < 1:
        raise ArmSyntaxError(f'{text!r}: {TILE_TAG} needs a whole number of px (e.g. uni2{TILE_TAG}1024), got {digits!r}')
    return name, int(digits)


@dataclass(frozen=True)
class MethodInfo:
    """What a method takes. `ops` are the operations after `+` (empty: it takes none), `raw` that its
    pooling must be `raw`. `retriever`: it may be the first part of an arm (it searches the slide's whole grid
    of windows, or is handed all of them); `reranker`: it may follow another part (it scores the list it is
    handed). `moves`: its tiles may move (`-move<px>` after the pooling). `op_optional`: it may be written with no `+operation`
    (the method's own default). A method may be both retriever and reranker (`Retriever.takes_wsi`,
    `Retriever.takes_candidates` say how). `encodes`: it reads tiles with an encoder; one that does not (`Merge`, only the geometry of
    the list) takes no encoder of its own and follows a learned-encoder retriever too."""
    ops: Tuple[str, ...] = ()
    raw: bool = False
    retriever: bool = True
    reranker: bool = False
    moves: bool = False
    op_optional: bool = False
    encodes: bool = True
    #: an operation that is not in `ops` but of a shape the method also takes: True when `op` is of that shape and right, False when it is not of the
    #: shape, ValueError (the message says what is wrong) when it is of the shape and wrong. `op_form` is how it is written, for the refusal's text.
    op_check: Optional[Callable[[str], bool]] = None
    op_form: str = ''
    #: its windows are whole tiles of a grid its config can grow (`-expedge` after the pooling)
    grows: bool = False
    #: its config reads a checkpoint named by the arm (`{<weights>}` after the operation)
    weighted: bool = False


def split_pooling(text: str) -> Tuple[str, int, bool, bool]:
    """`(pooling, move_px, main_only, expand_edge)` of a written pooling `<pooling>[-move<px>][-expedge][-M]`: the `-M` is taken off first, then
    `-expedge`, then `-move<digits>` (0 when absent). ArmSyntaxError when `-move` is not followed by a whole number, when `-expedge` is not
    where the grammar puts it, and for a growth written in px."""
    rest: str = text
    main_only: bool = rest.endswith(MAIN_ONLY)
    if main_only:
        rest = rest[:-len(MAIN_ONLY)]
    grows: bool = False
    at: int = rest.rfind(EXPEDGE_TAG)
    if at >= 0:
        if rest[at + len(EXPEDGE_TAG):]:
            raise ArmSyntaxError(f'{text!r}: {EXPEDGE_TAG} comes after {MOVE_TAG}<px> and before {MAIN_ONLY}')
        grows = True
        rest = rest[:at]
    if '-edge' in rest:
        raise ArmSyntaxError(f'{text!r}: a pooling takes no -edge<px>; the boxes grow by the photo\'s short side with {EXPEDGE_TAG}')
    at = rest.rfind(MOVE_TAG)
    if at < 0:
        return rest, 0, main_only, grows
    digits: str = rest[at + len(MOVE_TAG):]
    if not digits.isdigit():
        raise ArmSyntaxError(f'{text!r}: {MOVE_TAG} needs a whole number of px (e.g. latent-map{MOVE_TAG}96), got {digits!r}')
    return rest[:at], int(digits), main_only, grows


#: What a CoAE encoder is read by, per method: the usages (poolings) it can read. The method takes what `METHODS` says it takes.
COAE_READS: Dict[str, Tuple[str, ...]] = {'SlidingWindow': tuple(COAE_PARTS) + tuple(COAE_CELL_MAPS), 'WinEmbed': tuple(COAE_PARTS)}

#: The search settings an arm's usage brings when its encoder's cells are a map (`latent-map`): the query's tile stride (px) and whether each
#: region's box grows by the photo's short side (`RetrieverSlidingWinSimRotConfig.query_stride`, `expand_edge`). What the encoder's cells ARE is
#: `COAE_CELL_MAPS`'s; how the search lays the query and the regions on them is the sliding window's, and the usage's name fixes it (the move is
#: the arm's, `-move<px>`).
MAP_SEARCH: Dict[str, Tuple[int, bool]] = {'latent-map': (384, True)}


# ── encoder families: a learned encoder is read by its own rules ──────────────

class EncoderFamily(Protocol):
    """A family of learned encoders an arm may name (CoAE: `<Fm>CoAE+<arm>`); the plain FM encoders are the fallback
    (`TileEncoder`'s own registry). The grammar below asks the family, and knows none by name."""

    def parse(self, name: str) -> Optional[Any]:
        """The family's spec of an encoder name, None when the name is not of this family; ArmSyntaxError for a name of its shape that is wrong."""

    def check(self, spec: Any, method: str, pooling: str, first: bool) -> None:
        """ArmSyntaxError when the family's encoder cannot be read that way (by this method, as this part, with this pooling)."""

    def encoder_config(self, spec: Any, pooling: str) -> Any:
        """The encoder's config reading the usage `pooling` (the segment's, `-move` and `-M` taken off)."""

    def tile(self, spec: Any) -> int:
        """The tile the family's encoder reads (its checkpoint's)."""


#: filled by `register_family(name)(cls)`: one instance a family, asked in the order they were registered
ENCODER_FAMILIES: Dict[str, EncoderFamily] = {}


def register_family(name: str) -> Callable[[type], type]:
    """Class decorator: `ENCODER_FAMILIES[name]` = an instance of the class."""
    def add(cls: type) -> type:
        ENCODER_FAMILIES[name] = cls()
        return cls
    return add


def family_of(name: str) -> Optional[Tuple[EncoderFamily, Any]]:
    """(the family, its spec) of an encoder name: the first registered family whose `parse` is not None; None for a plain FM encoder."""
    for family in ENCODER_FAMILIES.values():
        spec: Optional[Any] = family.parse(name)
        if spec is not None:
            return family, spec
    return None


def encoder_tile(name: str) -> int:
    """The tile the encoder `name` reads unless an arm says another: its family's, else the FM's own (DEFAULT_TILE for '')."""
    found: Optional[Tuple[EncoderFamily, Any]] = family_of(name) if name else None
    return found[0].tile(found[1]) if found is not None else own_tile(name) if name else DEFAULT_TILE


@register_family('CoAE')
class CoaeFamily:
    """`<Fm>CoAE+<arm>`: a CoAE checkpoint as the encoder (`core/backbones/CoaeEncoder.py`) of the sliding window or of the window embedder
    (`COAE_READS`), its pooling a usage (`COAE_PARTS`; for the sliding window also `COAE_CELL_MAPS`)."""

    def parse(self, name: str) -> Optional[Tuple[str, str]]:
        return coae_encoder(name)

    def check(self, spec: Tuple[str, str], method: str, pooling: str, first: bool) -> None:
        if method not in COAE_READS or not first:
            raise ArmSyntaxError('a CoAE encoder is read by the sliding window or the window embedder, as an arm\'s first part: '
                                 f'`<Fm>CoAE+<arm>:SlidingWindow::<usage>[{MOVE_TAG}<px>]+<score>`, `<Fm>CoAE+<arm>:WinEmbed::<usage>` '
                                 f'(the methods: {", ".join(COAE_READS)})')
        usage: str = split_pooling(pooling)[0]
        if usage not in COAE_READS[method]:
            raise ArmSyntaxError(f'a CoAE encoder read by {method} has no usage {usage!r}; it has {", ".join(COAE_READS[method])}')

    def encoder_config(self, spec: Tuple[str, str], pooling: str) -> Any:
        from locascope.core.backbones.CoaeEncoder import CoaeEncoderConfig                 # noqa: PLC0415
        from locascope.core.backbones.TileEncoder import encoder_config                    # noqa: PLC0415
        fm, arm = spec
        # the batch the checkpoint's old retrievers ran with: a map is made COAE_MAP_BATCH tiles a forward, a vector usage as the FM's recipe
        batch: int = COAE_MAP_BATCH if pooling in COAE_CELL_MAPS else encoder_config(fm).batch_size
        return CoaeEncoderConfig(fm=fm, weights=coae_weights(arm, fm), pooling=pooling, batch_size=batch)

    def tile(self, spec: Tuple[str, str]) -> int:
        return own_tile(spec[0])                    # the checkpoint's `cofig.tile` is its FM's own tile (`CoaeConfig`)


#: The embedders of `WinEmbed` (its `+operation`, written or left out): operation -> the `<arch>` segment of the weights' name. '' is the trained
#: `winembed`. `pca<N>`: a PCA to N dimensions fitted per slide level; `pca<N>all`: one fitted over every level; `rand<N>`: a seeded random
#: projection. Not trained: `training/WinEmbed/fit_proj.py` writes the weights. `anc<N>`: the start of WinViT (`WinViTNet.py`) to N dimensions (a PCA of the
#: pooled tiles and of the anchors' vector, nothing trained: `training/WinViT/fit_init.py`). The trained WinViT is not in this table: its operation is
#: `vit<N>-<code>` (a pattern, `winembed_arch`; the code is the run's mechanisms, `training/WinViT/Mechanisms.py`), written by `training/WinViT/train.py`.
WINEMBED_EMBEDDERS: Dict[str, str] = {'': 'winembed', 'pca512': 'pca512', 'pca1024': 'pca1024', 'pca512all': 'pca512all',
                                      'pca1024all': 'pca1024all', 'rand512': 'rand512', 'rand1024': 'rand1024',
                                      'anc512': 'anc512', 'anc1024': 'anc1024'}


def winembed_arch(op: str) -> str:
    """The `<arch>` segment of the weights' name of the `WinEmbed` operation `op`: the table's, or `op` itself for a trained WinViT's `vit<N>-<code>`.
    ValueError for any other text."""
    if op in WINEMBED_EMBEDDERS:
        return WINEMBED_EMBEDDERS[op]
    if not is_embedder(op):
        raise ValueError(f'WinEmbed has no operation {op!r}')
    return op


#: The family of each table embedder's weights: the folder of WHO READS THEM. winembed, pca*, rand*: only WinEmbed arms, through
#: WinEmbedder / WinProjector (core/networks/WinEmbedNet.py) -> WINCONV. anc*: WinViT's start, read by WinViT training (--init),
#: WinViTDiag (Wa) and the `+anc<N>` arm, all as the WinViT network -> WINVIT. A trained `vit<N>-<code>` -> WINVIT (`embedder_family`).
EMBEDDER_FAMILIES: Dict[str, str] = {'winembed': WINCONV, 'pca512': WINCONV, 'pca1024': WINCONV, 'pca512all': WINCONV,
                                     'pca1024all': WINCONV, 'rand512': WINCONV, 'rand1024': WINCONV,
                                     'anc512': WINVIT, 'anc1024': WINVIT}


def embedder_family(arch: str) -> str:
    """The family of the weights of the `<arch>` segment `arch`: the table's; WINVIT for a trained `vit<N>-<code>` (`is_embedder`);
    ValueError otherwise."""
    if arch in EMBEDDER_FAMILIES:
        return EMBEDDER_FAMILIES[arch]
    if not is_embedder(arch):
        raise ValueError(f'no weights family for the embedder {arch!r}')
    return WINVIT


#: Every method an arm may name. The operations of a retriever are the same choice the stage makes
#: (`SlidingWindow` is `SlidingWinSimRot`'s window score; `min` is the bench's alone). A method that reorders a
#: list (`MethodInfo.reranker`) would take either an algorithm or the output column the list is ordered by as its
#: operation; none is registered now.
METHODS: Dict[str, MethodInfo] = {
    # first phase: they make the candidate list
    'SlidingWindow': MethodInfo(ops=('mean', 'geomean', 'min', 'dmean'), moves=True, grows=True),
    'WinEmbed':      MethodInfo(ops=tuple(k for k in WINEMBED_EMBEDDERS if k), op_optional=True, op_check=is_embedder, op_form='vit<width>-<code>',
                                grows=True, weighted=True),
    'PhaseTiles':  MethodInfo(ops=('localphase', 'congruency', 'grey'), raw=True),
    # second phase: it merges the windows of the list before it into boxes; `ops` are `MERGE_RECIPES`' keys (a test holds the two equal:
    # RetrieverMergeBoxes imports torch, which this file does not)
    'Merge':       MethodInfo(ops=('seed', 'nms', 'g1c4'), raw=True, retriever=False, reranker=True, encodes=False),
}


@dataclass(frozen=True)
class Segment:
    method: str
    pooling: str
    op: str = ''
    encoder: str = ''
    cut: int = 0                       # @K; 0: none
    tile: int = DEFAULT_TILE           # the tile the encoder reads: `@t<px>` after the encoder (the retriever's alone), else its own (`encoder_tile`)
    weights: str = ''                  # {<weights>}: a logical name or an absolute path; '' = the method's default name

    def text(self, show_encoder: bool = True) -> str:
        tag: str = f'{TILE_TAG}{self.tile}' if self.tile != encoder_tile(self.encoder) else ''
        head: str = f'{self.encoder}{tag}:' if self.encoder and show_encoder else ''
        spec: str = (self.pooling + (f'+{self.op}' if self.op else '')
                     + (f'{WEIGHTS_OPEN}{self.weights}{WEIGHTS_CLOSE}' if self.weights else '')
                     + (f'@{self.cut}' if self.cut else ''))
        return f'{head}{self.method}{SEP}{spec}'


@dataclass(frozen=True)
class ArmSpec:
    """A retriever and the rerankers after it, in order."""
    segments: Tuple[Segment, ...]

    @property
    def retriever(self) -> Segment:
        return self.segments[0]

    @property
    def rerankers(self) -> Tuple[Segment, ...]:
        return self.segments[1:]

    def prefix(self, n: int) -> 'ArmSpec':
        """The arm made of the first `n` segments: what the list was after them."""
        return ArmSpec(self.segments[:n])

    def text(self) -> str:
        """The canonical text: the retriever's encoder always, a reranker's when it differs."""
        enc: str = self.segments[0].encoder
        parts: List[str] = [self.segments[0].text()]
        for seg in self.segments[1:]:
            parts.append(seg.text(show_encoder=bool(seg.encoder) and seg.encoder != enc))
        return SEP.join(parts)


def _segment(method_token: str, spec_token: str, default_encoder: str, first: bool) -> Segment:
    encoder, colon, method = method_token.rpartition(':')
    if not colon:
        encoder = ''
    if method not in METHODS:
        raise ArmSyntaxError(f'{method!r} is not a method; they are {", ".join(METHODS)}')
    info: MethodInfo = METHODS[method]
    if first and not info.retriever:
        raise ArmSyntaxError(f'{method} reorders a list and cannot be an arm\'s first part; '
                             f'a retriever is {", ".join(m for m, i in METHODS.items() if i.retriever)}')
    if not first and not info.reranker:
        raise ArmSyntaxError(f'{method} finds windows and cannot follow another part of an arm; a part that can '
                             f'is {", ".join(m for m, i in METHODS.items() if i.reranker) or "none (no method reorders a list)"}')
    enc_name, written = split_tile(encoder or default_encoder)
    if written is not None and not first:
        raise ArmSyntaxError(f'{encoder!r}: {TILE_TAG}<px> is the retriever\'s alone; a part after it reads its encoder\'s own tile')
    if encoder and not info.encodes:
        raise ArmSyntaxError(f'{method} reads no tiles, so it takes no encoder: write `{method}{SEP}...`, not `{encoder}:{method}{SEP}...`')
    encoder = split_tile(encoder)[0]
    own: int = encoder_tile(enc_name)
    tile: int = written if written is not None else own
    found: Optional[Tuple[EncoderFamily, Any]] = family_of(enc_name) if enc_name and info.encodes else None
    if found is not None and tile != own:
        raise ArmSyntaxError(f'{enc_name}{TILE_TAG}{tile}: a learned encoder reads its own {own} px tiles (it was trained on them); '
                             f'{TILE_TAG}<px> is for an FM encoder (uni2, gigapath, uni)')
    rest: str = spec_token
    weights: str = ''
    if WEIGHTS_OPEN in spec_token or WEIGHTS_CLOSE in spec_token:
        # taken out first: a path may hold '@' and '+'. The error messages keep the text as it was written.
        before, _, tail = spec_token.partition(WEIGHTS_OPEN)
        weights, closed, after = tail.partition(WEIGHTS_CLOSE)
        stray: bool = (WEIGHTS_CLOSE in before or WEIGHTS_OPEN in weights or WEIGHTS_OPEN in after or WEIGHTS_CLOSE in after)
        if not closed or not weights or stray or '@' in before or (after and not after.startswith('@')):
            raise ArmSyntaxError(f'{spec_token!r}: a segment names its weights once, `+<op>{WEIGHTS_OPEN}<weights>{WEIGHTS_CLOSE}[@K]`')
        if not info.weighted:
            raise ArmSyntaxError(f'{method} reads no checkpoint the arm can name; `{WEIGHTS_OPEN}<weights>{WEIGHTS_CLOSE}` is for '
                                 f'{", ".join(m for m, i in METHODS.items() if i.weighted)}')
        try:
            check_name(weights)
        except ValueError as e:
            raise ArmSyntaxError(f'{spec_token!r}: {e}') from e
        rest = before + after
    cut: int = 0
    if '@' in rest:
        rest, _, cut_text = rest.rpartition('@')
        if not cut_text.isdigit() or int(cut_text) < 1:
            raise ArmSyntaxError(f'{spec_token!r}: @K needs a whole number from 1, got {cut_text!r}')
        cut = int(cut_text)
    pooling, plus, op = rest.partition('+')
    if not pooling:
        raise ArmSyntaxError(f'{method}{SEP}{spec_token}: a pooling is needed (`raw` for none)')
    if found is not None:
        found[0].check(found[1], method, pooling, first)
    move: int = split_pooling(pooling)[1]
    if move and not info.moves:
        raise ArmSyntaxError(f'{method} has no tiles to move: write `{method}{SEP}{split_pooling(pooling)[0]}`, not {pooling!r}')
    grows: bool = split_pooling(pooling)[3]
    if grows and not info.grows:
        raise ArmSyntaxError(f'{method} has no boxes to grow: write `{method}{SEP}{split_pooling(pooling)[0]}`, not {pooling!r}')
    if grows and split_pooling(pooling)[0] in MAP_SEARCH:
        raise ArmSyntaxError(f'{pooling!r}: a map read ({", ".join(MAP_SEARCH)}) grows its boxes itself (`MAP_SEARCH`), it takes no {EXPEDGE_TAG}')
    if info.raw and pooling != RAW:
        raise ArmSyntaxError(f'{method} takes no pooling: write `{method}{SEP}{RAW}`, not {pooling!r}')
    if plus and not info.ops:
        raise ArmSyntaxError(f'{method} has no operation to choose; write `{method}{SEP}{pooling}`, not +{op}')
    if plus and op not in info.ops:
        shaped: bool = False
        if info.op_check is not None:
            try:
                shaped = info.op_check(op)
            except ValueError as e:
                raise ArmSyntaxError(f'{method} operation {op!r}: {e}') from e
        if not shaped:
            raise ArmSyntaxError(f'{method} has no operation {op!r}; it has {", ".join(info.ops + ((info.op_form,) if info.op_form else ()))}')
    if info.ops and not plus and not info.op_optional:
        raise ArmSyntaxError(f'{method} needs one of its operations: {method}{SEP}{pooling}+{"|".join(info.ops)}')
    return Segment(method=method, pooling=pooling, op=op, encoder=encoder or (enc_name if first else ''),
                   cut=cut, tile=tile if first else encoder_tile(encoder or enc_name), weights=weights)


def _no_coae_after(seg: Segment) -> None:
    """A part after the retriever reads tiles with an encoder of its own: a learned encoder (a family's) is the first part's alone. A part
    that reads no tiles (`MethodInfo.encodes`) has none to name."""
    if METHODS[seg.method].encodes and seg.encoder and family_of(seg.encoder) is not None:
        raise ArmSyntaxError('a part after a retriever with a learned encoder must name its own encoder (e.g. gigapath:<Method>::<pooling>)')


def parse_arm(text: str, default_encoder: str = '') -> ArmSpec:
    """`ArmSpec` of `text`. `default_encoder` is the retriever's when the text names none; a reranker with
    no encoder of its own is given the retriever's. `+<op>{<weights>}` names the checkpoint of a weighted
    method (`MethodInfo.weighted`): a logical name (`<Family>/<file>`) or an absolute path; identity is the
    file's content, so the path never changes an entry."""
    tokens: List[str] = [t.strip() for t in text.strip().split(SEP)]
    if len(tokens) < 2 or len(tokens) % 2:
        raise ArmSyntaxError(f'{text!r}: an arm is `[encoder:]Method::pooling[+op]` repeated, joined by `::` '
                             f'(got {len(tokens)} piece(s))')
    segments: List[Segment] = []
    for i in range(0, len(tokens), 2):
        segments.append(_segment(tokens[i], tokens[i + 1], default_encoder, first=i == 0))
    head: Segment = segments[0]
    if not head.encoder:
        raise ArmSyntaxError(f'{text!r}: the retriever has no encoder; write `uni2:{head.method}{SEP}...`')
    fixed: List[Segment] = [head] + [s if s.encoder else Segment(s.method, s.pooling, s.op, head.encoder, s.cut)
                                     for s in segments[1:]]
    for s in fixed[1:]:
        _no_coae_after(s)
    return ArmSpec(tuple(fixed))


def is_arm_text(text: str) -> bool:
    """True when `text` is in this grammar (has a `::`), False for the bench's older bare tokens."""
    return SEP in text


def expand(retrievers: List[ArmSpec], rerankers: List[Segment]) -> List[ArmSpec]:
    """Every retriever followed by every reranker: the k x h arms. A reranker with no encoder takes the
    retriever's."""
    out: List[ArmSpec] = []
    for r in retrievers:
        for seg in rerankers:
            fixed: Segment = seg if seg.encoder else Segment(seg.method, seg.pooling, seg.op, r.retriever.encoder, seg.cut)
            _no_coae_after(fixed)
            out.append(ArmSpec(r.segments + (fixed,)))
    return out


# ── an arm as the config of the chain it names ────────────────────────────────

#: The `<data>` segment of the weights `training/WinEmbed` writes at its default training
#: data (`--train-datasets @pure-train`; `Checkpoints.data_tag`).
RERANK_DATA: str = 'pure-train'


def weights_name(encoder: str, pooling: str, arch: str, data: str = RERANK_DATA) -> str:
    """`<Family>/<data>--<encoder>--<pooling>--<arch>--best.pt`, the logical name of what training writes
    (`embedder_family`; the file name is `Checkpoints.weights_name`'s, spelt here so an arm's config does not import torch)."""
    return f'{embedder_family(arch)}/' + '--'.join((data, encoder, pooling, arch, 'best')) + '.pt'


def _encoder(seg: Segment, pooling: str) -> Any:
    """The tile encoder the segment names reading the usage `pooling`: a learned encoder's own config (its family), else the FM's from the registry."""
    found: Optional[Tuple[EncoderFamily, Any]] = family_of(seg.encoder)
    if found is not None:
        return found[0].encoder_config(found[1], pooling)
    from locascope.core.backbones.TileEncoder import encoder_config                     # noqa: PLC0415
    return encoder_config(seg.encoder, pooling=pooling).with_model(dtype='fp16').for_tile(seg.tile)


def _offered(cfg: Any) -> Optional[Tuple[Any, ...]]:
    """The key of the level features a phase of this config offers downstream, None for one that reads none. The growth of the boxes is the photo's
    (known when a query is searched, `SlideLevels.fit_photo`), so it is not in this static key."""
    from locascope.core.stage2_retrieval.Context import feature_key               # noqa: PLC0415
    enc: Optional[Any] = getattr(cfg, 'encoder', None)
    if enc is None or not hasattr(cfg, 'overlap'):
        return None
    return feature_key(enc, int(cfg.tile_size), bool(cfg.overlap))


def _merge_config(seg: Segment, topk_in: int) -> Any:
    """The `Merge` recipe `seg.op` reading `topk_in` windows of the list before it."""
    from dataclasses import replace                                                     # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverMergeBoxes import MERGE_RECIPES       # noqa: PLC0415
    return replace(MERGE_RECIPES[seg.op], topk_in=topk_in)


#: The config of each method that follows another part and reads no pooling: method -> (segment, `topk_in`) -> config.
#: Looked up before the pooling is looked at, since such a method's pooling is `raw`.
RERANKER_CONFIGS: Dict[str, Callable[[Segment, int], Any]] = {'Merge': _merge_config}


def segment_config(seg: Segment, *, first: bool, topk_in: int, raw_topk: int, min_sep_tiles: float,
                   offered: Sequence[Tuple[Any, ...]]) -> Any:
    """The config of the retriever `seg` names. A first phase lists `raw_topk` windows separated by
    `min_sep_tiles`; a reranker reads `topk_in` of the list before it, and reuses the level features of a
    phase before it (`offered`) when they are the very features it would make (the same encoder, pooling,
    tile and lattices). The other settings are each method's own defaults, the ones the bench has run with.
    A method in `RERANKER_CONFIGS` is made there."""
    if not first and seg.method in RERANKER_CONFIGS:
        return RERANKER_CONFIGS[seg.method](seg, topk_in)
    pooling, move, main_only, written_expand = split_pooling(seg.pooling)
    overlap: bool = not main_only
    if pooling == RAW:
        raise NotImplementedError(f'{seg.text()}: the stage has no `raw` reading for {seg.method} yet')
    if pooling == 'attnpool':
        raise NotImplementedError(f'{seg.text()}: TilePool attnpool reads the patch tokens of every tile, which the '
                                  f'level features the stage keeps are not (they are pooled by the encoder)')
    if first:
        enc: Any = _encoder(seg, pooling)
        common: Dict[str, Any] = dict(encoder=enc, tile_size=seg.tile, overlap=overlap, raw_topk=raw_topk,
                                      min_sep_tiles=min_sep_tiles)
        if seg.method == 'SlidingWindow':
            from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig   # noqa: PLC0415
            stride, grows = MAP_SEARCH.get(pooling, (0, written_expand))
            return RetrieverSlidingWinSimRotConfig(**common, score=seg.op, move_px=move, query_stride=stride, expand_edge=grows)
        if seg.method == 'WinEmbed':
            from locascope.core.stage2_retrieval.RetrieverWinEmbed import RetrieverWinEmbedConfig   # noqa: PLC0415
            return RetrieverWinEmbedConfig(**common, weights=seg.weights or weights_name(seg.encoder, pooling, winembed_arch(seg.op)),
                                           embedder=seg.op, band=256, expand_edge=written_expand)
        raise ValueError(f'{seg.method} is not a first-phase retriever')
    raise ValueError(f'{seg.method} is not a reranker')


def phase_configs(spec: ArmSpec, *, raw_topk: int = 1000, min_sep_tiles: float = 1.0) -> List[Any]:
    """The config of every phase of the arm, in order. A segment's `@K` is what its consumer reads: the next
    phase's `topk_in` (the last segment's `@K` is the report's or stage 3's to use, `arm_topk`)."""
    out: List[Any] = []
    offered: List[Tuple[Any, ...]] = []
    length: int = raw_topk
    for i, seg in enumerate(spec.segments):
        topk_in: int = length
        if i and spec.segments[i - 1].cut:
            topk_in = min(length, spec.segments[i - 1].cut)
        cfg: Any = segment_config(seg, first=i == 0, topk_in=topk_in, raw_topk=raw_topk,
                                  min_sep_tiles=min_sep_tiles, offered=offered)
        out.append(cfg)
        key: Optional[Tuple[Any, ...]] = _offered(cfg)
        if key is not None and key not in offered:
            offered.append(key)
        length = int(getattr(cfg, 'raw_topk', getattr(cfg, 'topk_in', length)))
    return out


def config_of_arm(spec: ArmSpec, *, raw_topk: int = 1000, min_sep_tiles: float = 1.0) -> Any:
    """The `MultiPhasesConfig` of the chain `spec` names (one phase for an arm of one segment): what
    `--stage2 arm:<text>` runs and what the bench files the arm under."""
    from locascope.core.stage2_retrieval.MultiPhases import MultiPhasesConfig     # noqa: PLC0415
    return MultiPhasesConfig(phases=tuple(phase_configs(spec, raw_topk=raw_topk, min_sep_tiles=min_sep_tiles)))


def arm_topk(spec: ArmSpec) -> Optional[int]:
    """The consumer's `topk` of the arm's last list (its `@K`), None for the whole list."""
    return spec.segments[-1].cut or None


def parse_segment(text: str) -> Segment:
    """One reranker on its own (`[encoder:]Method::pooling[+op][@K]`), for a list of them."""
    tokens: List[str] = [t.strip() for t in text.strip().split(SEP)]
    if len(tokens) != 2:
        raise ArmSyntaxError(f'{text!r}: a reranker is `[encoder:]Method::pooling[+op]`')
    seg: Segment = _segment(tokens[0], tokens[1], '', first=False)
    return seg

