"""One name for a stage 2 entry, whoever writes it: the pipeline, the bench, the demo.

    {kind}_{method}-{encoder}-{pooling}[-{operation}][-k{K}]-{own hash}[_after-{upstream hash}].{csv|json}

`kind` is the table (`output`, `record`, `tile_sims`, `truth`, `truth_sim`, `rerank_scores`). `method` is the
word the method is filed under (`METHOD_SLUGS`: the pipeline's `slidewin`, and the lower-cased name of every
other method), then the encoder that reads the tiles (left out for a method that reads none), the pooling (`raw` for none, a `-M` after it for a method that uses the main lattice only), the
operation (the config field `CONFIG_NAMES` names), and `-k{K}` when the list the phase makes or reads is not
the default 1000 long. The text is for people; the hash is the identity (everything the text does not show:
the other settings of the method, the checkpoint it reads, the mask, ...).

The name is made from the CONFIG (`config_label`), so a phase of `--stage2 <method>:<recipe>`, of
`--stage2 arm:<arm>` and of the bench's arm of the same config is one name and one file. A config that
names its encoder (`TileEncoderConfig.arm_name`: a CoAE checkpoint's is `<Fm>CoAE+<arm>`) and its pooling (the usage) by them, and a config with
a `move_px` writes it after the pooling (`-move96`): a CoAE retriever is `slidewin-GigaCoAE-<arm>-<usage>[-move<px>]-<score>`
(`GigaCoAE+RN3:SlidingWindow::fm_head+mean` is `slidewin-GigaCoAE-RN3-fm-head-mean`;
`Uni2CoAE+RN3:SlidingWindow::latent-map-move96+mean` is `slidewin-Uni2CoAE-RN3-latent-map-move96-mean`).

A reranker is an entry of its own. It reads a list a retriever (or another reranker) made, and its name
says whose with `_after-` and the upstream's hash, which is also one of its own hash's parts: the same
reranker after another list is another entry, and the retriever's files are never written by it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from locascope.core.stage2_retrieval.ArmSpec import (ArmSpec, DEFAULT_TILE, EDGE_TAG, MAIN_ONLY, MAP_SEARCH, METHODS, MOVE_TAG, RAW, Segment,
                                                      TILE_TAG, encoder_tile)

#: The word each method is filed under.
METHOD_SLUGS: Dict[str, str] = {
    'SlidingWindow': 'slidewin', 'WinEmbed': 'winembed', 'PhaseTiles': 'phasetiles', 'Merge': 'merge'}

#: Each config class: the method it is, and the field that holds its operation ('' for none).
CONFIG_NAMES: Dict[str, Tuple[str, str]] = {
    'RetrieverSlidingWinSimRotConfig': ('SlidingWindow', 'score'),
    'RetrieverWinEmbedConfig': ('WinEmbed', 'embedder'),
    'RetrieverPhaseTilesConfig': ('PhaseTiles', 'arm_op'),
    'RetrieverMergeBoxesConfig': ('Merge', 'arm_op'),
}

#: The methods that take no pooling: their name says `raw`.
RAW_METHODS: Tuple[str, ...] = ('PhaseTiles', 'Merge')

#: The length of a list nothing is said about.
DEFAULT_LENGTH: int = 1000

#: What follows the own hash when the entry reads another entry's list.
AFTER: str = '_after-'


def slug(text: str) -> str:
    """`cls_avg` -> `cls-avg`: letters and digits, one dash between runs of anything else, case kept
    (`raw-M` keeps its capital)."""
    return re.sub(r'[^A-Za-z0-9]+', '-', text).strip('-')


def label(method: str, encoder: str, pooling: str, operation: str = '', cut: int = 0,
          main_only: bool = False, tile: int = DEFAULT_TILE, edge: int = 0) -> str:
    """`{method}[-{encoder}[-t{tile}]]-{pooling}[-edge{edge}][-{operation}][-k{cut}]`, without a hash. No encoder for a method that
    reads none; the tile after the encoder only when it is not the encoder's own (`uni2@t1024` is `uni2-t1024`); the growth of the
    regions' boxes only when it is not 0 (`cls-edge1024`, where the grammar writes it: after the pooling, before the `-M`)."""
    parts: list[str] = [METHOD_SLUGS[method]]
    if encoder:
        parts.append(slug(encoder + (f'{TILE_TAG}{tile}' if tile != encoder_tile(encoder) else '')))
    parts.append(slug(pooling) + (f'{EDGE_TAG}{edge}' if edge else '') + (MAIN_ONLY if main_only else ''))
    if operation:
        parts.append(slug(operation))
    if cut:
        parts.append(f'k{cut}')
    return '-'.join(parts)


def config_label(cfg: Any) -> str:
    """The label of a phase's config: what it spells, so the same config is the same file whoever made it.
    A `MultiPhasesConfig` is named by its last phase (each phase is its own entry)."""
    if type(cfg).__name__ == 'MultiPhasesConfig':
        return config_label(cfg.phases[-1])
    name: str = type(cfg).__name__
    if name not in CONFIG_NAMES:
        raise KeyError(f'{name} is not a stage-2 method this names; they are {sorted(CONFIG_NAMES)}')
    method, op_field = CONFIG_NAMES[name]
    enc: Optional[Any] = getattr(cfg, 'encoder', None)
    encoder: str = str(enc.arm_name if enc is not None else '')
    pooling: str = RAW if method in RAW_METHODS else (enc.pooling or 'default')
    move: int = int(getattr(cfg, 'move_px', 0) or 0)
    pooling += f'{MOVE_TAG}{move}' if move else ''
    length: int = int(getattr(cfg, 'raw_topk', getattr(cfg, 'topk_in', DEFAULT_LENGTH)))
    # the growth is part of the name for a method that reads one vector a tile; a map read's (`MAP_SEARCH`) and PhaseTiles' are theirs, fixed
    edge: int = int(getattr(cfg, 'edge_px', 0)) if METHODS[method].grows and enc is not None and enc.pooling not in MAP_SEARCH else 0
    return label(method, encoder, pooling,
                 str(getattr(cfg, op_field)) if op_field else '',
                 0 if length == DEFAULT_LENGTH else length, not bool(getattr(cfg, 'overlap', True)),
                 int(getattr(cfg, 'tile_size', DEFAULT_TILE)), edge)


def arm_label(spec: ArmSpec, raw_topk: int = DEFAULT_LENGTH, min_sep_tiles: float = 1.0) -> str:
    """The label of the LAST phase of the arm: the entry of an arm is its own, never its chain's."""
    from locascope.core.stage2_retrieval.ArmSpec import phase_configs             # noqa: PLC0415
    return config_label(phase_configs(spec, raw_topk=raw_topk, min_sep_tiles=min_sep_tiles)[-1])


def entry_name(label_text: str, own: str, upstream: str = '') -> str:
    """`{label}-{own}` and, for an entry that reads another's list, `_after-{upstream}`."""
    return f'{label_text}-{own}' + (f'{AFTER}{upstream}' if upstream else '')


def hash_of(name: str) -> str:
    """The own hash of an entry name made by `entry_name` (or by `Stage.id`)."""
    return name.split(AFTER, 1)[0].rsplit('-', 1)[1]


def stage_name(method: str, cfg: Any, fallback: str) -> str:
    """The `{name}` of `Stage.id` for a stage-2 config: its label without the method's word (the stage's
    method comes first in `Stage.id`). A config this does not name keeps the recipe's name (`fallback`)."""
    try:
        text: str = config_label(cfg)
    except (KeyError, AttributeError):
        return fallback
    return text.split('-', 1)[1]


__all__ = ['AFTER', 'CONFIG_NAMES', 'DEFAULT_LENGTH', 'METHOD_SLUGS', 'RAW_METHODS', 'arm_label', 'config_label',
           'entry_name', 'hash_of', 'label', 'slug', 'stage_name']
