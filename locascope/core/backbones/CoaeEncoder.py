"""A CoAE checkpoint (`training/CoAE`) as a tile encoder: the same level as gigapath and uni2, from the same `EncoderPool`.

    cfg     = CoaeEncoderConfig(fm='uni2', weights=coae_weights('RN3', 'uni2'), pooling='fm_head')
    encoder = cfg.build(device)
    feats   = encoder(tiles)                     # [N, D] float32 unit vectors, the usage `fm_head`

The checkpoint's network reads a 256 px tile and its usage (the config's `pooling`) says what comes out: one unit vector (a key of
`CoaeUsages.COAE_PARTS`: the sliding window and the window embedder read these as they read an FM's pooling), or the tile's latent cells (a key
of `COAE_CELL_MAPS`: `encoder.cells(tiles)` [N, s, s, L], which the sliding window stitches into a map; `cell_geometry` says how they lie).

The key of the encoder in a pool is its trunk (`Retriever.trunk_id`): the config without its pooling and the checkpoint it reads
(`checkpoints()`), so two checkpoints are two encoders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from locascope.core.backbones.CoaeUsages import COAE_CELL_MAPS, COAE_FMS, COAE_PARTS, CoaeCellMap, coae_encoder_name
from locascope.core.backbones.TileEncoder import CellGeometry, TileEncoder, TileEncoderConfig
from locascope.core.config.ConfigIdentity import register
from locascope.core.stage1_estimation.StageInterface import weights_path


@register('coae')
@dataclass(frozen=True)
class CoaeEncoderConfig(TileEncoderConfig):
    """A CoAE checkpoint as a tile encoder: `fm` the FM it reads (by its registered name; the network loads that FM itself, so `model` and
    `transform` stay at their baseline and are not read), `weights` the checkpoint (by name, which is not identity; its content is, through the
    stage's id: `weights_of_config` finds it by the field's name), `pooling` the usage (a key of `COAE_PARTS`: one unit vector a tile; or of
    `COAE_CELL_MAPS`: a map of cells). '' is the trunk (`Retriever.trunk_of`), not a usage anyone reads."""
    fm: str = ''
    weights: str = ''
    #: torch.compile (mode reduce-overhead) of the network, once when it is loaded: a speed setting, the outputs equal the eager ones to
    #: float rounding (min cosine 0.9993), so it is not identity
    compile: bool = False

    BASELINE = {**TileEncoderConfig.BASELINE, 'fm': ''}                      # 'fm' is always written (it is non-empty), so it is a part; 'weights' and 'compile' are NOT_IDENTITY
    NOT_IDENTITY = ('batch_size', 'weights', 'compile')
    VERSION = 1
    POOLINGS = {'': '', **{k: k for k in COAE_PARTS}, **{k: k for k in COAE_CELL_MAPS}}

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.fm not in COAE_FMS.values():
            raise ValueError(f'a CoAE checkpoint reads one of {", ".join(COAE_FMS.values())}, got fm {self.fm!r}')
        if not self.weights:
            raise ValueError('a CoAE encoder needs its checkpoint (`weights`)')
        coae_encoder_name(self.fm, self.weights)                                  # ValueError: not a run's last epoch, or another FM's

    @property
    def arm_name(self) -> str:
        return coae_encoder_name(self.fm, self.weights)

    def checkpoints(self) -> Tuple[str, ...]:
        return (self.weights,)

    def cell_geometry(self, tile_size: int, overlap: bool) -> CellGeometry:
        usage: Optional[CoaeCellMap] = COAE_CELL_MAPS.get(self.pooling)
        if usage is None:
            return super().cell_geometry(tile_size, overlap)                      # a vector usage: one vector a tile, as an FM
        return CellGeometry('block-map', usage.cell_px, int(tile_size) // usage.cell_px, (0,), usage.norm)

    def build(self, device: torch.device, **kw: Any) -> 'CoaeEncoder':
        return CoaeEncoder(self, device)                                          # `multi_gpu` (in kw) is not used: the network runs on one card


class CoaeEncoder(TileEncoder):
    """The network of a CoAE checkpoint, read through `cfg.pooling`. TF32 is refused (the cosines of a usage would keep 10 mantissa bits, too few
    for the places' differences: float32 is the contract); the checkpoint is refused when it reads another FM than `cfg.fm` (`check_tile`: or
    tiles of another size).

    `pooling_view` (Retriever.py) clones the encoder with another `cfg.pooling`: the usage is read at call time (`_usage`), the network and the
    usages made so far are shared. The token and spatial API of `TileEncoder` is not supported: a CoAE usage is a vector or a map of cells."""

    def __init__(self, cfg: CoaeEncoderConfig, device: torch.device) -> None:
        # imported here: core does not import training when it is imported
        from locascope.training.CoAE.Validate import coae_of_checkpoint   # noqa: PLC0415
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('torch.backends.cuda.matmul.allow_tf32 is on: the cosines of a CoAE feature would keep 10 mantissa bits, '
                               'too few for the places\' differences (float32 is the contract)')
        self.cfg: CoaeEncoderConfig = cfg
        self.device: torch.device = torch.device(device)
        net, ccfg, scale = coae_of_checkpoint(weights_path(cfg.weights), self.device)
        print(f'{cfg.weights}: FM weights {ccfg.fm.weights_dtype}', flush=True)
        if ccfg.fm.encoder != cfg.fm:
            raise ValueError(f'{cfg.weights} reads {ccfg.fm.encoder!r} tiles and the config names {cfg.fm!r}')
        #: the network the usages run: compiled ONCE here (the pool holds the encoder, so once a process and checkpoint); `model` below stays the bare FM
        self.net: Any = torch.compile(net, mode='reduce-overhead') if cfg.compile else net
        self.scale: Any = scale
        self.tile_px: int = int(ccfg.cofig.tile)
        #: what IdentifiedBuild.weights_id hashes: the FM the network loaded; the checkpoint's content is in the stage's id (`stage_hexid`)
        self.model: torch.nn.Module = net.fm.vit
        self._usages: Dict[str, Any] = {}

    def check_tile(self, tile_size: int) -> None:
        if self.tile_px != int(tile_size):
            raise ValueError(f'{self.cfg.weights} reads tiles of {self.tile_px} px and the search cuts {tile_size} px')

    def share_trunk(self, pool: Any) -> None:
        """The network's FM reads the pool's FM encoder's trunk (`FmTokens.share`): one forward a batch for every CoAE network of that FM and for the FM encoder itself.
        A compiled network keeps its own FM (its graph was traced with it)."""
        if not self.cfg.compile and self.net.fm.share(pool):
            self.model = self.net.fm.vit                    # the same weights (checked equal): `weights_id` is what it was; the own copy is let go

    def release_trunk(self) -> None:
        """Nothing is held here: the trunk is the FM encoder's."""

    def trunk_line(self) -> str:
        return ''

    def _usage(self, op: str) -> Any:
        """The `Validate.CoaeTileEncoder` of the usage `op` (a key of `COAE_PARTS`), made on first use."""
        if op not in self._usages:
            from locascope.training.CoAE.Validate import CoaeTileEncoder   # noqa: PLC0415
            self._usages[op] = CoaeTileEncoder(self.net, self.scale, self.device, op, batch=int(self.cfg.batch_size),
                                                 fixed_batch=bool(self.cfg.compile))
        return self._usages[op]

    @property
    def feature_pooling(self) -> str:
        """The arm's word for the usage (`latent`, `fm_head`), not `CoaeTileEncoder.feature_pooling` ('coae-latent'): it is the name training
        passes around, writes into the checkpoint (`ckpt['pooling']`) and `WindowEmbeddings.loaded` checks."""
        return self.cfg.pooling

    def __call__(self, tiles: Any) -> torch.Tensor:
        """[N, D] unit vectors of the usage (a key of `COAE_PARTS`; a map usage has cells, not a vector)."""
        return self._usage(self.cfg.pooling)(tiles)

    features = __call__

    def cells(self, tiles: Any) -> torch.Tensor:
        """[N, s, s, L] float32: the latent cells as the network gives them (a map usage's `part`; NOT made unit)."""
        usage: CoaeCellMap = COAE_CELL_MAPS[self.cfg.pooling]
        return self._usage(usage.part).cells(tiles)

    def tokens(self, images: Any, reduce: Optional[Callable] = None) -> torch.Tensor:
        raise NotImplementedError('a CoAE encoder has no tokens: its usage is a vector or a map of cells')

    def spatial(self, images: Any, reduce: Optional[Callable] = None) -> torch.Tensor:
        raise NotImplementedError('a CoAE encoder has no spatial output: its usage is a vector or a map of cells')

    def pooled(self, images: Any, mode: str) -> torch.Tensor:
        raise NotImplementedError('a CoAE encoder has one pooling, the usage of its config')


__all__ = ['CoaeEncoder', 'CoaeEncoderConfig']
