#!/usr/bin/env python3
"""Tests for `stage2_retrieval/Naming.py`: one name for a stage 2 entry, whoever writes it.

    python tests/TestRetriever/test_naming.py

No slide, no model, no GPU.

WHAT THIS DEFENDS
-----------------
    label      `{method}-{encoder}-{pooling}[-{operation}][-k{K}]`, made from the CONFIG: the encoder always
               written (none for a method that reads none), a pooling's underscore a dash, `-M` for the main
               lattice only, `-k{K}` only when the list is not 1000 long; every method has its word
    arm        an arm is named by its last phase; a reranker that names no encoder reads with the retriever's;
               the `@K` of a segment is its consumer's, so it is in the NEXT phase's name and in nobody's
               when it is the last one's
    entry      the own hash after the label, `_after-` and the upstream's hash for an entry that reads another
               list; the own hash comes back out of the name
    stage      a recipe of the pipeline and the bench's arm of the same config are one config, so one name and
               one id
"""

from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any, Callable, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))



from locascope.core.backbones.TileEncoder import encoder_config                       # noqa: E402
from locascope.core.stage2_retrieval import METHODS as STAGE_METHODS, recipe    # noqa: E402
from locascope.core.stage2_retrieval.ArmSpec import METHODS, config_of_arm, parse_arm   # noqa: E402
from locascope.core.stage2_retrieval.Naming import (METHOD_SLUGS, arm_label, config_label, entry_name, hash_of,   # noqa: E402
                                     label, slug, stage_name)
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import WINDOW_SCORES                       # noqa: E402
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig   # noqa: E402

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


def t_a_every_method_has_its_word_and_the_labels_read_as_written() -> str:
    assert set(METHODS) <= set(METHOD_SLUGS), set(METHODS) - set(METHOD_SLUGS)
    assert slug('cls_avg') == 'cls-avg' and slug('raw-M') == 'raw-M' and slug('nbr_support') == 'nbr-support'
    got = [arm_label(parse_arm(t)) for t in (
        'gigapath:SlidingWindow::cls_avg+geomean',
        'gigapath:WinEmbed::rings3',
        'uni2:SlidingWindow::cls_avg+mean@100',
        'uni2:SlidingWindow::cls_avg-M+min')]
    assert got == ['slidewin-gigapath-cls-avg-geomean', 'winembed-gigapath-rings3',
                   'slidewin-uni2-cls-avg-mean', 'slidewin-uni2-cls-avg-M-min'], got
    assert arm_label(parse_arm('GigaCoAE+RP3:SlidingWindow::fm_head+mean')) == 'slidewin-GigaCoAE-RP3-fm-head-mean'
    assert arm_label(parse_arm('GigaCoAE+RP3.pool512.epochs12:SlidingWindow::fm_head+mean')) == 'slidewin-GigaCoAE-RP3-pool512-epochs12-fm-head-mean'
    assert arm_label(parse_arm('gigapath:SlidingWindow::cls+mean')) == 'slidewin-gigapath-cls-mean'
    return ', '.join(got[:3])


def t_c_an_entry_name_carries_its_own_hash_and_the_upstreams() -> str:
    own, up = 'a' * 16, 'b' * 16
    plain = entry_name('slidewin-gigapath-cls-mean', own)
    chained = entry_name('winembed-gigapath-cls-avg', own, up)
    assert plain == f'slidewin-gigapath-cls-mean-{own}', plain
    assert chained == f'winembed-gigapath-cls-avg-{own}_after-{up}', chained
    assert hash_of(plain) == own and hash_of(chained) == own
    return chained


def t_d_a_sliding_window_config_is_named_by_what_it_spells() -> str:
    enc = encoder_config('gigapath', pooling='cls_avg').with_model(dtype='fp16')
    base = RetrieverSlidingWinSimRotConfig(encoder=enc, tile_size=256, overlap=True, raw_topk=1000,
                                           min_sep_tiles=1.0, score='geomean')
    assert stage_name('slidewin', base, 'x') == 'gigapath-cls-avg-geomean'
    main_only = dataclasses.replace(base, overlap=False, score='min')
    assert stage_name('slidewin', main_only, 'x') == 'gigapath-cls-avg-M-min', stage_name('slidewin', main_only, 'x')
    assert config_label(dataclasses.replace(base, raw_topk=500)) == 'slidewin-gigapath-cls-avg-geomean-k500'
    assert 'min' in WINDOW_SCORES, 'a pipeline run can be set to `min`'
    assert stage_name('knn', object(), 'gigapath') == 'gigapath', 'another stage keeps its recipe name'
    return 'gigapath-cls-avg-geomean / gigapath-cls-avg-M-min / -k500 when not 1000'


def t_e_the_label_of_a_main_lattice_window_keeps_the_marker() -> str:
    assert label('SlidingWindow', 'gigapath', 'raw', 'mean', 0, True) == 'slidewin-gigapath-raw-M-mean'
    assert label('SlidingWindow', 'uni2', 'cls_avg', 'min', 0, True) == 'slidewin-uni2-cls-avg-M-min'
    assert label('PhaseTiles', '', 'raw', 'localphase') == 'phasetiles-raw-localphase'
    return 'slidewin-gigapath-raw-M-mean'


def t_f_a_recipe_and_the_arm_of_its_config_are_one_config() -> str:
    pairs = (('slidewin:uni2-avg', 'uni2:SlidingWindow::cls_avg+mean'),
             ('winembed:uni2-avg', 'uni2:WinEmbed::cls_avg'))
    got: List[str] = []
    for name, arm in pairs:
        assert name.split(':')[0] in STAGE_METHODS
        _, _, cfg, _ = recipe(name)
        mine = config_of_arm(parse_arm(arm))
        phases = cfg.phases if hasattr(cfg, 'phases') else (cfg,)
        assert [p.identity_id() for p in phases] == [p.identity_id() for p in mine.phases], (name, arm)
        assert config_label(cfg) == arm_label(parse_arm(arm)), (name, config_label(cfg))
        got.append(config_label(cfg))
    via_arm = recipe('arm:uni2:SlidingWindow::cls_avg+mean')
    assert via_arm[0] == 'multiphases' and via_arm[1] == 'uni2:SlidingWindow::cls_avg+mean'
    return ', '.join(got)


def t_g_a_window_embedder_on_a_coae_encoder_is_named_by_the_checkpoint_and_its_usage() -> str:
    arm: str = 'GigaCoAE+RN3:WinEmbed::latent'
    assert arm_label(parse_arm(arm)) == 'winembed-GigaCoAE-RN3-latent', arm_label(parse_arm(arm))
    assert arm_label(parse_arm('gigapath:WinEmbed::cls_avg')) == 'winembed-gigapath-cls-avg'
    cfg: Any = config_of_arm(parse_arm(arm)).phases[0]
    assert (cfg.encoder.arm_name, cfg.encoder.pooling) == ('GigaCoAE+RN3', 'latent'), (cfg.encoder.arm_name, cfg.encoder.pooling)
    assert stage_name('winembed', cfg, 'x') == 'GigaCoAE-RN3-latent', stage_name('winembed', cfg, 'x')
    return arm_label(parse_arm(arm))


def t_g2_a_window_embedder_that_is_not_trained_is_named_by_its_embedder_and_the_trained_ones_keep_their_names() -> str:
    for op in ('pca512', 'pca1024', 'pca512all', 'rand512', 'anc512', 'anc1024', 'vit512-RankInfoNCE+SubJitter', 'vit1024-RankInfoNCE', 'vit1024-RankInfoNCE+SubJitter'):
        text: str = f'Uni2CoAE+RPV2:WinEmbed::cls+{op}'
        assert arm_label(parse_arm(text)) == f'winembed-Uni2CoAE-RPV2-cls-{op.replace("+", "-")}', arm_label(parse_arm(text))
    assert arm_label(parse_arm('gigapath:WinEmbed::cls_avg')) == 'winembed-gigapath-cls-avg'
    assert arm_label(parse_arm('GigaCoAE+RN3:WinEmbed::latent')) == 'winembed-GigaCoAE-RN3-latent'
    cfg: Any = config_of_arm(parse_arm('Uni2CoAE+RPV2:WinEmbed::cls+pca512')).phases[0]
    assert stage_name('winembed', cfg, 'x') == 'Uni2CoAE-RPV2-cls-pca512', stage_name('winembed', cfg, 'x')
    return arm_label(parse_arm('Uni2CoAE+RPV2:WinEmbed::cls+pca512'))


def t_h_the_latent_map_is_named_by_the_checkpoint_the_usage_and_the_move_and_a_pixel_map_by_raw_and_its_op() -> str:
    from locascope.core.stage2_retrieval.RetrieverPhaseTiles import PHASETILES_RECIPES                # noqa: PLC0415
    arm: str = 'Uni2CoAE+RN3:SlidingWindow::latent-map-move96+mean'
    assert arm_label(parse_arm(arm)) == 'slidewin-Uni2CoAE-RN3-latent-map-move96-mean', arm_label(parse_arm(arm))
    still: str = 'Uni2CoAE+RN3:SlidingWindow::latent-map+mean'
    assert arm_label(parse_arm(still)) == 'slidewin-Uni2CoAE-RN3-latent-map-mean', arm_label(parse_arm(still))
    cfg: Any = config_of_arm(parse_arm(arm)).phases[0]
    assert stage_name('multiphases', cfg, 'x') == 'Uni2CoAE-RN3-latent-map-move96-mean', stage_name('multiphases', cfg, 'x')
    assert (cfg.encoder.arm_name, cfg.encoder.pooling, cfg.move_px) == ('Uni2CoAE+RN3', 'latent-map', 96)
    assert config_label(PHASETILES_RECIPES['localphase']) == 'phasetiles-raw-localphase'
    assert config_label(PHASETILES_RECIPES['congruency']) == 'phasetiles-raw-congruency'
    return arm_label(parse_arm(arm))


def t_i_a_grown_search_says_its_edge_in_the_label_and_in_the_level_file_and_edge_zero_names_are_what_they_were() -> str:
    from locascope.training.WinEmbed.Visits import LevelDiskCache                                       # noqa: PLC0415
    op: str = 'vit1024-RankInfoNCE+SubJitter'
    plain: str = f'Uni2CoAE+xP2:WinEmbed::cls+{op}@300'
    grown: str = f'Uni2CoAE+xP2:WinEmbed::cls-edge1024+{op}@300'
    assert arm_label(parse_arm(plain)) == 'winembed-Uni2CoAE-xP2-cls-vit1024-RankInfoNCE-SubJitter', arm_label(parse_arm(plain))
    assert arm_label(parse_arm(grown)) == 'winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter', arm_label(parse_arm(grown))
    assert arm_label(parse_arm('uni2:SlidingWindow::cls_avg-edge1024+mean')) == 'slidewin-uni2-cls-avg-edge1024-mean'
    assert arm_label(parse_arm('uni2:SlidingWindow::cls_avg-edge1024-M+mean')) == 'slidewin-uni2-cls-avg-edge1024-M-mean'
    assert arm_label(parse_arm('uni2:SlidingWindow::cls_avg+mean')) == 'slidewin-uni2-cls-avg-mean'
    # UNI reads its own 224 px tile: no `@t` in the text, no `-t` in the label
    assert arm_label(parse_arm('uni:SlidingWindow::cls_avg-edge1120+mean@300')) == 'slidewin-uni-cls-avg-edge1120-mean'
    assert arm_label(parse_arm('UniCoAE+xP2:WinEmbed::cls-edge1120+vit1024-RankInfoNCE+SubJitter@300')) \
        == 'winembed-UniCoAE-xP2-cls-edge1120-vit1024-RankInfoNCE-SubJitter'
    assert arm_label(parse_arm('uni@t256:SlidingWindow::cls_avg-edge1024+mean')) == 'slidewin-uni-t256-cls-avg-edge1024-mean', 'a tile that is not its own is named'
    assert arm_label(parse_arm('GigaCoAE+RPV2:SlidingWindow::latent-map-move96+mean')) == 'slidewin-GigaCoAE-RPV2-latent-map-move96-mean', 'a map read keeps its label'
    from locascope.core.stage2_retrieval.RetrieverPhaseTiles import PHASETILES_RECIPES                  # noqa: PLC0415
    assert PHASETILES_RECIPES['localphase'].edge_px == 1024
    assert config_label(PHASETILES_RECIPES['localphase']) == 'phasetiles-raw-localphase', 'PhaseTiles\' own growth is not in its name'
    # the level file: edge 0 is the name it always had, a grown level is another name
    cache: Any = LevelDiskCache.__new__(LevelDiskCache)
    cache._tag, cache._stage, cache._edge = 'Uni2CoAE_xP2', 'abc123', 0
    assert cache.fid(1.0, 'cls') == 'ds1-cls-Uni2CoAE_xP2-abc123', cache.fid(1.0, 'cls')
    cache._edge = 1024
    assert cache.fid(1.0, 'cls') == 'ds1-cls-Uni2CoAE_xP2-edge1024-abc123', cache.fid(1.0, 'cls')
    return arm_label(parse_arm(grown))


_TESTS = [t for n, t in sorted(globals().items(), key=lambda kv: kv[0])
          if n.startswith('t_')]


def main() -> int:
    for fn in _TESTS:
        check(fn.__name__[4:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
