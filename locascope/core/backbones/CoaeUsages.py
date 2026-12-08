"""The names of a CoAE checkpoint and the usages a tile encoder reads it by. No torch: an arm's name is parsed without loading anything.

A CoAE checkpoint (`training/CoAE`) is a tile encoder (`CoaeEncoder.py`), like gigapath and uni2. `<Fm>CoAE+<arm>` names it:

    <Fm>      `Giga` | `Uni2` | `Uni` (`COAE_FMS`): the FM the checkpoint reads
    <arm>     the training arm's code (`CoaeConfig.arm`: `RP3`, `RN3`, `RP3.pool512.epochs12`, ...)

and the checkpoint is `CoAE/<dir>/epoch<k>.pt` (`coae_weights`; the run's last epoch, `CoaeConfig.last_checkpoint`), `<dir>` being the run's
directory (`CoaeConfig.dir_name`; it does say the FM). A usage is the encoder's pooling: a key of `COAE_PARTS` (one unit vector a tile) or of
`COAE_CELL_MAPS` (the tile's cells, which the sliding window stitches into a map).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from locascope.core.weights.Registry import COAE
from locascope.training.CoAE.Config import CoaeConfig, config_of_arm as coae_config_of_arm, config_of_dir as coae_config_of_dir      # the names of a CoAE run: pure dataclasses, no torch


class ArmSyntaxError(ValueError):
    """The text is not an arm; the message says where."""


#: A CoAE tile feature = parts, each made unit, joined, made unit again (`training/CoAE/Validate.unit_feature`); the cosine is
#: the plain one, no mean taken off. The parts (`Validate.tile_parts`): cls_fm (the FM's own CLS), cls (cls'), place (cls' through its
#: linear head, a channel scaled by the network's running sd), latent (the s x s x L cells flat), latent_avg (their mean cell),
#: latent_dev (the cells minus that mean, flat: the arrangement alone), latent2 / latent4 (the cells averaged down to 2 x 2 /
#: 4 x 4, flat), cofig (the decoder's Co-figure, a channel scaled by the targets' running sd). The key is the arm's pooling (the feature the sliding window scores).
COAE_PARTS: Dict[str, Tuple[str, ...]] = {
    'fm': ('cls_fm',),                                                  # the reference: the FM's CLS alone, through the same path
    # singles
    'cls': ('cls',), 'place': ('place',), 'latent': ('latent',), 'latent_avg': ('latent_avg',), 'latent_dev': ('latent_dev',),
    'latent2': ('latent2',), 'latent4': ('latent4',), 'cofig': ('cofig',),
    'head': ('head',),                                                  # place less its common vector pool_mu / pool_sd
    # combinations
    'fm_cls': ('cls_fm', 'cls'), 'cls_latent': ('cls', 'latent'), 'cls_latent_avg': ('cls', 'latent_avg'),
    'fm_cls_latent': ('cls_fm', 'cls', 'latent'), 'fm_cls_latent_avg': ('cls_fm', 'cls', 'latent_avg'),
    'fm_head': ('cls_fm', 'head'),
    'latent4_head': ('latent4', 'head'), 'fm_latent4_head': ('cls_fm', 'latent4', 'head')}

#: `<Fm>CoAE+<arm>`: the FM a CoAE checkpoint reads, by the prefix of its encoder name (the arm's code does not say it)
COAE_FMS: Dict[str, str] = {'Giga': 'gigapath', 'Uni2': 'uni2', 'Uni': 'uni'}
#: latent-map tiles a forward when a map is made (RealTest's --batch-size; TileEncoderConfig.batch_size is not identity)
COAE_MAP_BATCH: int = 1024
COAE_TAG: str = 'CoAE'
COAE_TRAIN: str = 'CoaeTrain'                         # result/<this>/<dir>/weights/epoch<k>.pt: where the training writes a run
COAE_ARM: str = r'[A-Za-z0-9._+-]+'                   # what an arm's code (CoaeConfig.arm) is made of
COAE_DIR: str = r'[A-Za-z0-9._+-]+'                   # what a run's directory name (CoaeConfig.dir_name) is made of


@dataclass(frozen=True)
class CoaeCellMap:
    """A usage of a CoAE checkpoint that is a MAP of cells: the network's output whose cells are stitched, and how the encoder makes and normalises the map.
    What the encoder says of its cells is here; how the search lays the query and the region on them (query stride, edge, move) is the sliding window's.
    Identity through the usage's name and `CoaeEncoderConfig.VERSION`: a test pins this table (change an entry -> rename the usage or bump VERSION)."""
    part: str                  # the network's output whose cells are stitched ('latent')
    cell_px: int               # px of a cell at the level (the checkpoint's field_px / latent_side; checked at load)
    grid_stride: int           # px between the tiles of a region that are read to make the map
    merge: str                 # how tiles that overlap are merged into one cell: a key of slidewin's `MERGES`
    norm: str                  # how a tile and a window are normalised: a key of slidewin's `UNIT_NORMS`


#: usage -> its cells. The key is the arm's pooling (`<Fm>CoAE+<arm>:SlidingWindow::latent-map-move96+mean`).
COAE_CELL_MAPS: Dict[str, CoaeCellMap] = {
    'latent-map': CoaeCellMap(part='latent', cell_px=32, grid_stride=128, merge='tent', norm='block-cosine')}

#: The usage a CoAE TRUNK (pooling '') hands out as its one vector a tile (`CoaeEncoder.__call__`, `features`): cls', the
#: network's summary of the tile, read the way the sliding window and the window embedder read the usage of this name.
COAE_TRUNK_USAGE: str = 'cls'


def coae_encoder(name: str) -> Optional[Tuple[str, str]]:
    """(the FM, the training arm) of a CoAE encoder name `<Fm>CoAE+<arm>`, None for any other encoder name.
    A name of that shape with an unknown `<Fm>`, with no `+<arm>`, or an arm with a character outside [A-Za-z0-9._+-] raises
    ArmSyntaxError. The names reach the arm's directory `CoAE/<dir>/epoch<k>.pt`, its last epoch, and no other FM."""
    head, plus, arm = name.partition('+')
    if not head.endswith(COAE_TAG):
        return None
    fm: str = head[:-len(COAE_TAG)]
    if fm not in COAE_FMS:
        raise ArmSyntaxError(f'{name!r}: no CoAE checkpoints of the FM {fm!r}; they are {", ".join(COAE_FMS)}')
    if not plus or not re.fullmatch(COAE_ARM, arm):               # no '+', or '+' with nothing after it, too
        raise ArmSyntaxError(f'{name!r}: a CoAE encoder is `{head}+<arm>` (e.g. {head}+RP3), the arm made of [A-Za-z0-9._+-], got {arm!r}')
    try:
        coae_config_of_arm(arm, COAE_FMS[fm])
    except ValueError as exc:
        raise ArmSyntaxError(f'{name!r}: {arm!r} is not the code of a CoAE arm: {exc}') from exc
    return COAE_FMS[fm], arm


def coae_checkpoint_name(dirname: str, checkpoint: str) -> str:
    """`CoAE/<dir>/<checkpoint>`: the logical name of a CoAE run's checkpoint (`locascope.core.weights`), whatever folder holds it."""
    return f'{COAE}/{dirname}/{checkpoint}'


def coae_weights(arm: str, fm: str) -> str:
    """`CoAE/<dir>/epoch<k>.pt`: the last epoch of the run of the arm `arm` (a code, `CoaeConfig.arm`) on the FM `fm` (`gigapath`,
    `uni2`: the value of `COAE_FMS`); `<dir>` is the run's directory name (`CoaeConfig.dir_name`) and `epoch<k>.pt` its `last_checkpoint`, of the
    config the code and the FM name (`config_of_arm`): one table makes both names and reads both."""
    cfg: CoaeConfig = coae_config_of_arm(arm, fm)
    return coae_checkpoint_name(cfg.dir_name, cfg.last_checkpoint)


def coae_encoder_name(fm: str, weights: str) -> str:
    """The encoder name `<Fm>CoAE+<arm>` of a checkpoint `coae_weights` names (its inverse: the FM's prefix and the directory's config's code);
    ValueError for any other path, or a run of another FM than `fm`."""
    tags: List[str] = [tag for tag, name in COAE_FMS.items() if name == fm]
    if not tags:
        raise ValueError(f'no CoAE encoder name for the FM {fm!r}; they are {", ".join(COAE_FMS.values())}')
    found: Optional[re.Match[str]] = re.fullmatch(re.escape(COAE) + r'/(' + COAE_DIR + r')/(epoch\d+\.pt)', weights)
    if found is None:
        raise ValueError(f'{weights!r} is not a checkpoint `coae_weights` names ({COAE}/<dir>/epoch<k>.pt)')
    cfg: CoaeConfig = coae_config_of_dir(found.group(1))
    if cfg.fm.encoder != fm:
        raise ValueError(f'{weights!r} is a run of another FM ({cfg.fm.encoder}), not {fm}')
    if found.group(2) != cfg.last_checkpoint:
        raise ValueError(f'{weights!r} is not the last epoch of its run ({cfg.last_checkpoint})')
    return f'{tags[0]}{COAE_TAG}+{cfg.arm}'


__all__ = ['ArmSyntaxError', 'COAE_ARM', 'COAE_CELL_MAPS', 'COAE_DIR', 'COAE_FMS', 'COAE_MAP_BATCH', 'COAE_PARTS', 'COAE_TAG', 'COAE_TRAIN', 'COAE_TRUNK_USAGE',
           'CoaeCellMap', 'coae_checkpoint_name', 'coae_encoder', 'coae_encoder_name', 'coae_weights']
