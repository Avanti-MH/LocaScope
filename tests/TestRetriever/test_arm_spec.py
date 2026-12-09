#!/usr/bin/env python3
"""Tests for the name of an arm: `stage2_retrieval/ArmSpec.py`.

    python tests/TestRetriever/test_arm_spec.py

Pure text: no slide, no model, no GPU.

WHAT THIS DEFENDS
-----------------
    grammar    `[encoder:]Method::pooling[+op][@K]` repeated, joined by `::`: what is read is what is meant
    rules      a method with no operation has no `+`; one that takes no pooling writes `raw`; a method may be
               first when its `retriever` flag says so and may follow when its `reranker` flag says so (one
               may have both); today a retriever is first and only first, a reranker after it
    canonical  one arm has one text: the retriever's encoder is always written, a reranker's only when
               it is another one; parsing the text of an arm gives the arm
    product    k retrievers x h rerankers are k x h arms, a reranker with no encoder takes its retriever's
    config     an arm is the `MultiPhasesConfig` of its chain: a segment's `@K` is the next phase's
               `topk_in`, a reranker reuses the features of a phase before it exactly when they are the ones
               it would make, a `-M` pooling is the main lattice only, a chain that reads more than it is
               handed is refused
    chain      `MultiPhases` runs its phases in order, each on the output before it; a phase the cache has
               is not run and its list goes on with no extras
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from typing import Callable, Dict, Iterator, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))



from locascope.core.stage2_retrieval.ArmSpec import (ArmSpec, ArmSyntaxError, MethodInfo, Segment, expand,  # noqa: E402
                                      is_arm_text, parse_arm, parse_segment)
from locascope.core.weights import OVERLAY_ENV                                                       # noqa: E402

_RESULTS: List[Tuple[str, Optional[BaseException]]] = []


@contextlib.contextmanager
def a_reordering_method() -> Iterator[None]:
    """`Reorder`, a method that may only follow another part of an arm. No registered method reorders a list now, so the
    grammar's rules for one are tested with this one, taken out again after."""
    methods: Dict[str, MethodInfo] = sys.modules['locascope.core.stage2_retrieval.ArmSpec'].METHODS
    methods['Reorder'] = MethodInfo(retriever=False, reranker=True)
    try:
        yield
    finally:
        del methods['Reorder']


def check(name: str, fn: Callable[[], Optional[str]]) -> None:
    try:
        out: Optional[str] = fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}' + (f'   {out}' if out else ''))
    except Exception as e:                                       # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n          {type(e).__name__}: {e}')


def refused(text: str, default: str = 'uni2') -> str:
    try:
        parse_arm(text, default)
    except ArmSyntaxError as e:
        return str(e)
    raise AssertionError(f'{text!r} should have been refused')


def t_a_retriever_with_its_encoder_and_cut() -> str:
    spec: ArmSpec = parse_arm('uni2:SlidingWindow::cls_avg+mean@100')
    assert spec.retriever == Segment('SlidingWindow', 'cls_avg', 'mean', 'uni2', 100)
    assert spec.rerankers == ()
    assert spec.text() == 'uni2:SlidingWindow::cls_avg+mean@100'
    return spec.text()


def t_the_default_encoder_is_the_retrievers_and_the_text_says_it() -> str:
    spec: ArmSpec = parse_arm('SlidingWindow::cls+mean', 'uni2')
    assert spec.retriever.encoder == 'uni2'
    assert spec.text() == 'uni2:SlidingWindow::cls+mean', 'the retriever\'s encoder is always written'
    with a_reordering_method():
        same: ArmSpec = parse_arm('SlidingWindow::cls+mean::Reorder::cls_avg', 'uni2')
        assert same.rerankers[0].encoder == 'uni2'
        assert same.text() == 'uni2:SlidingWindow::cls+mean::Reorder::cls_avg', 'a reranker of the same encoder is not marked'
        other: ArmSpec = parse_arm('uni2:SlidingWindow::cls+mean::gigapath:Reorder::cls')
        assert other.text().endswith('::gigapath:Reorder::cls'), 'another encoder is'
        assert parse_arm(other.text()) == other and parse_arm(same.text()) == same
    return 'one arm, one text'


def t_a_method_without_operations_has_no_plus() -> str:
    assert parse_arm('uni2:WinEmbed::cls_avg').retriever.op == ''
    assert 'no operation' in refused('uni2:WinEmbed::cls_avg+x')
    assert 'has no operation' in refused('uni2:SlidingWindow::cls_avg+gap')
    assert 'needs one of its operations' in refused('uni2:SlidingWindow::cls_avg')
    assert parse_arm('uni2:SlidingWindow::cls_avg+geomean').retriever.op == 'geomean'
    assert parse_arm('uni2:SlidingWindow::cls+dmean').retriever.op == 'dmean'
    return 'ops are checked against the method'


def t_a_method_with_no_pooling_writes_raw() -> str:
    spec: ArmSpec = parse_arm('uni2:PhaseTiles::raw+localphase')
    assert spec.retriever.pooling == 'raw' and spec.retriever.op == 'localphase'
    assert 'takes no pooling' in refused('uni2:PhaseTiles::cls_avg+localphase')
    return 'raw for PhaseTiles'


def t_a_retriever_is_first_and_a_reranker_is_after_it() -> str:
    with a_reordering_method():
        assert 'cannot be an arm' in refused('uni2:Reorder::cls')
        assert parse_arm('uni2:SlidingWindow::cls+mean::Reorder::cls').rerankers[0].method == 'Reorder'
    assert 'cannot follow' in refused('uni2:SlidingWindow::cls+mean::WinEmbed::cls_avg')
    assert 'not a method' in refused('uni2:Nope::cls+mean')
    return 'order is enforced'


def t_the_deleted_methods_are_refused_as_not_a_method() -> str:
    for name in ('BagOfTiles', 'TileVote', 'ClusterBow', 'Dual', 'CSLS', 'Corr', 'CandGraph', 'Shift', 'TokenMatch',
                 'TileGT', 'CorrNet', 'XEnc', 'GloRet-SelfAttn-AttnPool', 'LogLoRet-GNN-MaskedMean'):
        assert 'not a method' in refused(f'uni2:{name}::cls_avg'), name
        assert 'not a method' in refused(f'uni2:SlidingWindow::cls+mean::{name}::cls_avg'), name
    return 'the retired methods name no arm'


def t_where_a_method_may_stand_is_its_two_flags_and_a_method_may_have_both() -> str:
    from dataclasses import replace                                  # noqa: PLC0415
    methods = sys.modules['locascope.core.stage2_retrieval.ArmSpec'].METHODS
    assert all(i.retriever or i.reranker for i in methods.values()), 'a method that can stand nowhere'
    both = sorted(m for m, i in methods.items() if i.retriever and i.reranker)
    assert not both, f'no registered method both finds and reorders: {both}'
    kept = methods['SlidingWindow']
    try:
        methods['SlidingWindow'] = replace(kept, reranker=True)     # both: first, and after another part
        assert parse_arm('uni2:SlidingWindow::cls_avg+mean').retriever.method == 'SlidingWindow'
        two = parse_arm('uni2:SlidingWindow::cls_avg+mean::SlidingWindow::cls+mean')
        assert [s.method for s in two.segments] == ['SlidingWindow', 'SlidingWindow']
    finally:
        methods['SlidingWindow'] = kept
    assert 'cannot follow' in refused('uni2:SlidingWindow::cls_avg+mean::SlidingWindow::cls+mean'), \
        'the flag is what lets it follow'
    return 'retriever: may be first; reranker: may follow; a method with both does either'


def t_a_chain_starts_with_a_method_that_takes_the_wsi_or_a_list_and_continues_only_with_a_list() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import config_of_arm                                  # noqa: PLC0415
    from locascope.core.stage2_retrieval.MultiPhases import MultiPhasesConfig                          # noqa: PLC0415
    sliding = config_of_arm(parse_arm('uni2:SlidingWindow::cls_avg+mean')).phases[0]
    MultiPhasesConfig(phases=(sliding,))
    try:
        MultiPhasesConfig(phases=(sliding, sliding))
        raise AssertionError('a phase that takes the WSI followed another')
    except ValueError as exc:
        assert 'cannot stand after another phase' in str(exc), exc
    return 'WSI first; after a phase only a list-eating one'


def t_attnpool_is_not_built() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import phase_configs                                  # noqa: PLC0415
    try:
        phase_configs(parse_arm('uni2:SlidingWindow::attnpool+mean'))
        raise AssertionError('attnpool was built')
    except NotImplementedError as exc:
        assert 'patch tokens' in str(exc)
    return 'attnpool reads the patch tokens, which the level features are not'


def t_the_cut_is_a_whole_number_after_the_pooling_and_op() -> str:
    seg: Segment = parse_arm('uni2:SlidingWindow::cls+mean@500').retriever
    assert seg.cut == 500 and seg.text() == 'uni2:SlidingWindow::cls+mean@500'
    with a_reordering_method():
        assert parse_arm('uni2:SlidingWindow::cls+mean::Reorder::cls_avg@30').rerankers[0].cut == 30
    assert '@K needs a whole number' in refused('uni2:SlidingWindow::cls+mean@x')
    assert '@K needs a whole number' in refused('uni2:SlidingWindow::cls+mean@0')
    return '@500 and @30'


def t_a_text_without_pairs_or_an_encoder_is_refused() -> str:
    assert 'repeated' in refused('uni2:SlidingWindow')
    assert 'repeated' in refused('uni2:SlidingWindow::cls+mean::WinEmbed')
    assert 'no encoder' in refused('SlidingWindow::cls+mean', '')
    assert is_arm_text('uni2:SlidingWindow::cls+mean') and not is_arm_text('cls_avg+geomean')
    return 'the older bare tokens are told apart'


def t_k_retrievers_times_h_rerankers() -> str:
    with a_reordering_method():
        retrievers: List[ArmSpec] = [parse_arm('uni2:SlidingWindow::cls+mean'), parse_arm('uni2:WinEmbed::cls_avg')]
        rerankers: List[Segment] = [parse_segment('Reorder::cls_avg'), parse_segment('gigapath:Reorder::grid2x2@50')]
        arms: List[ArmSpec] = expand(retrievers, rerankers)
        assert len(arms) == 4
        assert arms[0].text() == 'uni2:SlidingWindow::cls+mean::Reorder::cls_avg'
        assert arms[1].text() == 'uni2:SlidingWindow::cls+mean::gigapath:Reorder::grid2x2@50'
        assert arms[2].rerankers[0].encoder == 'uni2', 'a reranker with no encoder takes its retriever\'s'
        assert len({a.text() for a in arms}) == 4
    return '2 x 2 = 4 arms'


def t_a_prefix_is_the_list_after_those_segments() -> str:
    with a_reordering_method():
        spec: ArmSpec = parse_arm('uni2:SlidingWindow::cls+mean::Reorder::cls_avg::Reorder::grid2x2@20')
        assert spec.prefix(1).text() == 'uni2:SlidingWindow::cls+mean'
        assert spec.prefix(2).text() == 'uni2:SlidingWindow::cls+mean::Reorder::cls_avg'
        assert spec.prefix(3) == spec
    return 'prefixes are the arms a chain passes through'


def t_an_arm_is_the_config_of_its_chain() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import config_of_arm, arm_topk   # noqa: PLC0415
    cfg = config_of_arm(parse_arm('uni2:SlidingWindow::cls_avg+mean@100'), raw_topk=1000)
    kinds = [type(p).__name__ for p in cfg.phases]
    assert kinds == ['RetrieverSlidingWinSimRotConfig'], kinds
    assert cfg.phases[0].raw_topk == 1000 and cfg.phases[0].overlap
    assert arm_topk(parse_arm('uni2:SlidingWindow::cls_avg+mean@7')) == 7
    assert arm_topk(parse_arm('uni2:SlidingWindow::cls_avg+mean')) is None
    main = config_of_arm(parse_arm('uni2:SlidingWindow::cls-M+mean'))
    assert not main.phases[0].overlap, 'the main lattice only is another key'
    try:
        config_of_arm(parse_arm('uni2:SlidingWindow::raw+mean'))
        raise AssertionError('a raw sliding window was made')
    except NotImplementedError:
        pass
    return 'the arm is one phase, its @K is the report\'s, raw refused'


def t_the_window_embedder_reads_a_coae_encoder_as_the_first_part_and_its_config_names_both_checkpoints() -> str:
    from locascope.cli.bench.BenchCommon import weights_of_config                                    # noqa: PLC0415
    from locascope.core.stage2_retrieval.ArmSpec import coae_weights, phase_configs                  # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import (WINEMBED_RECIPES,                 # noqa: PLC0415
                                                                   RetrieverWinEmbedConfig)
    text: str = 'GigaCoAE+RN3:WinEmbed::latent'
    assert parse_arm(text).text() == text
    refused(f'{text}+mean')                                                      # WinEmbed has no operation
    refused('GigaCoAE+RN3:WinEmbed::nosuch')                                     # the network has no such usage
    refused('GigaCoAE+RN3:WinEmbed::latent-map')                                 # a map of cells is the sliding window's usage
    refused('uni2:SlidingWindow::cls+mean::GigaCoAE+RN3:WinEmbed::latent')       # not the first part
    refused('GigaCoAE+RN3:PhaseTiles::raw+localphase')                           # no other method reads a CoAE encoder
    cfg: RetrieverWinEmbedConfig = phase_configs(parse_arm(text))[0]
    assert isinstance(cfg, RetrieverWinEmbedConfig), type(cfg).__name__
    assert cfg.weights == 'WinConv/pure-train--GigaCoAE+RN3--latent--winembed--best.pt', cfg.weights
    assert type(cfg.encoder).__name__ == 'CoaeEncoderConfig', type(cfg.encoder).__name__
    assert cfg.encoder.weights == coae_weights('RN3', 'gigapath') and cfg.encoder.pooling == 'latent' and cfg.encoder.fm == 'gigapath'
    assert weights_of_config(cfg) == sorted([cfg.weights, coae_weights('RN3', 'gigapath')]), weights_of_config(cfg)
    assert 'fm="gigapath"' in ' '.join(cfg.encoder.identity_parts()), 'the FM the checkpoint reads is identity'
    plain: RetrieverWinEmbedConfig = phase_configs(parse_arm('gigapath:WinEmbed::cls_avg'))[0]
    assert type(plain.encoder).__name__ != 'CoaeEncoderConfig'
    assert plain.identity_id() == WINEMBED_RECIPES['gigapath-avg'].identity_id()
    return text


def t_the_window_embedder_takes_an_optional_embedder_as_its_operation_and_the_old_arms_keep_their_ids() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import WINEMBED_EMBEDDERS, embedder_family, phase_configs   # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import RetrieverWinEmbedConfig          # noqa: PLC0415
    base: str = 'Uni2CoAE+RPV2:WinEmbed::cls'
    for op in (k for k in WINEMBED_EMBEDDERS if k):
        arm: ArmSpec = parse_arm(f'{base}+{op}')
        assert arm.retriever.op == op and arm.text() == f'{base}+{op}', arm.text()
        cfg: RetrieverWinEmbedConfig = phase_configs(arm)[0]
        assert cfg.embedder == op, cfg.embedder
        assert cfg.weights == f'{embedder_family(op)}/pure-train--Uni2CoAE+RPV2--cls--{op}--best.pt', cfg.weights
    assert phase_configs(parse_arm(f'{base}+pca512'))[0].weights == 'WinConv/pure-train--Uni2CoAE+RPV2--cls--pca512--best.pt'
    assert phase_configs(parse_arm(f'{base}+pca512all'))[0].weights.endswith('--cls--pca512all--best.pt'), 'pooled over the levels'
    for op in ('anc512', 'anc1024'):
        assert op in WINEMBED_EMBEDDERS, op
        assert phase_configs(parse_arm(f'{base}+{op}'))[0].weights == f'WinViT/pure-train--Uni2CoAE+RPV2--cls--{op}--best.pt'
    # a trained WinViT: the operation is `vit<width>-<code>`, a pattern checked against the abbreviation table (no list of the combinations)
    for op in ('vit1024-RankInfoNCE', 'vit1024-RankInfoNCE+SubJitter', 'vit512-RankInfoNCE+SubJitter'):
        assert op not in WINEMBED_EMBEDDERS, op
        arm_v: ArmSpec = parse_arm(f'{base}+{op}')
        assert arm_v.text() == f'{base}+{op}', arm_v.text()
        cfg_v: RetrieverWinEmbedConfig = phase_configs(arm_v)[0]
        assert cfg_v.embedder == op and cfg_v.weights == f'WinViT/pure-train--Uni2CoAE+RPV2--cls--{op}--best.pt', cfg_v.weights
    assert 'not a mechanism' in refused(f'{base}+vit1024-RankInfoNCE+Nope'), 'an unknown abbreviation'
    for old_op in ('vit1024-RankInfoNCE+SubJitter+NegNoGrad', 'vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlSoft+SubJitter', 'vit1024-RankInfoNCE+SwDistill+CatInfoNCE+OA+CVC',
                   'vit1024-RankInfoNCE+SwDistill+OSA+CVCF', 'vit512-RankInfoNCE+SelfNeg+SharedNeg+OvlMask+SubJitter', 'vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlGrade+SubJitter',
                   'vit1024-RankVCReg+SubJitter'):
        old_arm: ArmSpec = parse_arm(f'{base}+{old_op}')       # a retired mechanism (Mechanisms.RETIRED) is read: the old weights stay evaluable, with their old ids
        assert old_arm.text() == f'{base}+{old_op}' and phase_configs(old_arm)[0].weights == f'WinViT/pure-train--Uni2CoAE+RPV2--cls--{old_op}--best.pt', old_arm.text()
    assert 'not a mechanism' in refused(f'{base}+vit1024-RankInfoNCE+SubJitter+Nope'), 'an abbreviation that is neither current nor retired'
    for deleted in ('RankNCEVCReg', 'CatCos', 'VCReg', 'OSAphs', 'TokCorr', 'TopoAlign', 'NRP', 'NearNeg', 'MQR'):
        assert 'not a mechanism' in refused(f'{base}+vit1024-RankInfoNCE+{deleted}+SubJitter'), f'{deleted}: deleted with no weight, result or cache naming it'
    assert 'out of order' in refused(f'{base}+vit1024-SwDistill+RankInfoNCE'), 'abbreviations out of order'
    assert 'out of order' in refused(f'{base}+vit1024-RankInfoNCE+RankInfoNCE'), 'an abbreviation twice'
    assert 'not a mechanism' in refused(f'{base}+vit1024-RDCA'), 'the old letter codes are gone: one contract, no alias'
    assert 'empty' in refused(f'{base}+vit1024-')
    assert 'no operation' in refused(f'{base}+vit1024'), 'the bare key is gone: one contract, no alias'
    assert 'no operation' in refused(f'{base}+vit512')
    assert 'width' in refused(f'{base}+vit256-RankInfoNCE+SwDistill')
    assert 'no operation' in refused(f'{base}+vit256')
    assert 'no operation' in refused(f'{base}+pca256')                                  # only the embedders the registry names
    assert 'no operation' in refused(f'{base}+mean')
    plain: ArmSpec = parse_arm('uni2:WinEmbed::cls_avg')
    assert plain.retriever.op == '' and plain.text() == 'uni2:WinEmbed::cls_avg', 'no operation is the trained winembed'
    plain_cfg: RetrieverWinEmbedConfig = phase_configs(plain)[0]
    assert plain_cfg.embedder == '' and plain_cfg.weights == 'WinConv/pure-train--uni2--cls_avg--winembed--best.pt'
    assert not any(p.startswith('embedder') for p in plain_cfg.identity_parts()), 'an unwritten embedder is not identity: every old id stays'
    pca: RetrieverWinEmbedConfig = phase_configs(parse_arm(f'{base}+pca512'))[0]
    other: RetrieverWinEmbedConfig = phase_configs(parse_arm(base))[0]
    assert any(p.startswith('embedder') for p in pca.identity_parts()) and pca.identity_id() != other.identity_id()
    assert pca.identity_id() != phase_configs(parse_arm(f'{base}+pca512all'))[0].identity_id() != phase_configs(parse_arm(f'{base}+rand512'))[0].identity_id()
    return f'{base}+pca512, +pca512all, +rand512 ...; none = the trained one'


def t_a_weighted_segment_may_name_its_checkpoint() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import phase_configs                                # noqa: PLC0415
    text: str = 'uni2:WinEmbed::cls_avg{/abs/x.pt}@300'
    arm: ArmSpec = parse_arm(text)
    assert arm.retriever.weights == '/abs/x.pt' and arm.retriever.cut == 300, arm.retriever
    assert arm.text() == text and parse_arm(arm.text()) == arm, arm.text()
    assert phase_configs(arm)[0].weights == '/abs/x.pt'
    named: ArmSpec = parse_arm('uni2:WinEmbed::cls_avg{WinViT/x.pt}')
    assert named.retriever.weights == 'WinViT/x.pt' and named.text() == 'uni2:WinEmbed::cls_avg{WinViT/x.pt}', named.text()
    spec: str
    for spec in ('{}', '{a}{b}', '{a', '{a}x', '{WinEmbed/weights/x.pt}'):
        refused(f'uni2:WinEmbed::cls_avg{spec}')
    assert 'no checkpoint' in refused('uni2:SlidingWindow::cls_avg+mean{/abs/x.pt}'), 'not a weighted method'
    return text


def t_the_latent_map_is_a_usage_of_the_sliding_window_and_the_move_is_the_arms() -> str:
    from locascope.cli.bench.BenchCommon import stage_hexid                                          # noqa: PLC0415
    from locascope.core.stage2_retrieval.ArmSpec import MAP_SEARCH, coae_weights, phase_configs, split_pooling   # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverPhaseTiles import PHASETILES_RECIPES, RetrieverPhaseTilesConfig   # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig   # noqa: PLC0415
    assert split_pooling('latent-map-move96-M') == ('latent-map', 96, True, False)
    assert split_pooling('cls_avg') == ('cls_avg', 0, False, False)
    assert split_pooling('cls_avg-move96-expedge-M') == ('cls_avg', 96, True, True)
    refused('uni2:SlidingWindow::cls_avg-moveX+mean')                            # -move needs a whole number
    for arm in ('RPV2', 'xP2', 'RP2'):
        text: str = f'GigaCoAE+{arm}:SlidingWindow::latent-map-move96+mean'
        assert parse_arm(text).text() == text, text
    text = 'GigaCoAE+RPV2:SlidingWindow::latent-map-move96+mean'
    assert parse_arm('GigaCoAE+RPV2:SlidingWindow::latent-map-move96-M+mean').text() == 'GigaCoAE+RPV2:SlidingWindow::latent-map-move96-M+mean'
    assert phase_configs(parse_arm('GigaCoAE+RPV2:SlidingWindow::latent-map-move96-M+mean'))[0].overlap is False
    refused('GigaCoAE+RPV2:PhaseTiles::latent')                                  # PhaseTiles is no CoAE usage any more
    refused('GigaCoAE+RPV2:PhaseTiles::raw+localphase')                          # the pixel map is not read by an encoder
    refused('GigaCoAE+RPV2:SlidingWindow::latent2-map+mean')                     # only a usage that is a map of cells
    refused('GigaCoAE+RPV2:WinEmbed::latent-map')
    refused('uni2:PhaseTiles::latent')
    refused('uni2:WinEmbed::cls_avg-move96')                                     # a method with no tiles to move takes no -move
    assert parse_arm('uni2:PhaseTiles::raw+localphase').text() == 'uni2:PhaseTiles::raw+localphase'
    cfg: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm(text))[0]
    assert isinstance(cfg, RetrieverSlidingWinSimRotConfig), type(cfg).__name__
    assert cfg.encoder.pooling == 'latent-map' and cfg.move_px == 96
    assert (cfg.query_stride, cfg.expand_edge) == MAP_SEARCH['latent-map'] == (384, True)
    geo = cfg.encoder.cell_geometry(cfg.tile_size, cfg.overlap)
    assert (geo.kind, geo.cell_px, geo.norm) == ('block-map', 32, 'block-cosine'), geo
    assert cfg.encoder.weights == coae_weights('RPV2', 'gigapath') == 'CoAE/large-mix-vref-sims-bench+bench-real-vnce/epoch2.pt'
    assert any(p.startswith('move_px') for p in cfg.identity_parts()), 'the move is identity'
    still: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm('GigaCoAE+RPV2:SlidingWindow::latent-map+mean'))[0]
    assert still.move_px == 0 and still.identity_id() != cfg.identity_id()
    other: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm('GigaCoAE+xP2:SlidingWindow::latent-map-move96+mean'))[0]
    assert cfg.identity_id() == other.identity_id(), 'the weights\' name is not identity'
    overlay: Optional[str] = os.environ.get(OVERLAY_ENV)
    with tempfile.TemporaryDirectory() as root:
        os.environ[OVERLAY_ENV] = root                           # stand-in checkpoints: neither need be on disk
        try:
            name: str
            for name in (cfg.encoder.weights, other.encoder.weights):
                os.makedirs(os.path.join(root, os.path.dirname(name)), exist_ok=True)
                with open(os.path.join(root, name), 'w') as handle:
                    handle.write(name)
            assert stage_hexid(cfg) != stage_hexid(other), 'the weights\' content is'
        finally:
            if overlay is None:
                del os.environ[OVERLAY_ENV]
            else:
                os.environ[OVERLAY_ENV] = overlay
    fm: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm('uni2:SlidingWindow::cls_avg+mean'))[0]
    assert (fm.move_px, fm.query_stride, fm.expand_edge) == (0, 0, False), 'an FM keeps today\'s search settings and id'
    for name, recipe in PHASETILES_RECIPES.items():
        assert not any(p.startswith('source') for p in recipe.identity_parts()), f'{name}: a pixel map keeps its id'
    assert PHASETILES_RECIPES['localphase'].identity_parts() == ['retriever="RetrieverPhaseTilesConfig"', 'expand_edge=true'], \
        'phasetiles:localphase has these parts'
    refused_config(lambda: RetrieverPhaseTilesConfig(rep='nosuch'))
    return text


def t_the_tile_is_written_after_the_encoder_and_the_encoder_reads_it_at_its_own_size() -> str:
    from locascope.core.backbones.TileEncoder import DEFAULT_TILE as ENCODER_TILE, encoder_config   # noqa: PLC0415
    from locascope.core.stage2_retrieval.ArmSpec import DEFAULT_TILE, phase_configs                 # noqa: PLC0415
    from locascope.core.stage2_retrieval.Naming import arm_label                                    # noqa: PLC0415
    assert DEFAULT_TILE == ENCODER_TILE == 256
    text: str = 'uni2@t1024:SlidingWindow::cls_avg+mean'
    spec: ArmSpec = parse_arm(text)
    assert spec.text() == text and spec.retriever.encoder == 'uni2' and spec.retriever.tile == 1024
    assert phase_configs(spec)[0].tile_size == 1024
    assert parse_arm('uni2@t256:SlidingWindow::cls_avg+mean').text() == 'uni2:SlidingWindow::cls_avg+mean'   # one name for one arm
    plain: ArmSpec = parse_arm('uni2:SlidingWindow::cls_avg+mean')
    assert plain.retriever.tile == 256 and phase_configs(plain)[0].tile_size == 256
    assert arm_label(plain) == 'slidewin-uni2-cls-avg-mean', 'an arm without @t keeps its label'
    assert arm_label(spec) == 'slidewin-uni2-t1024-cls-avg-mean', arm_label(spec)
    with a_reordering_method():
        assert parse_arm('uni2@t1024:SlidingWindow::cls_avg+mean::gigapath:Reorder::grid2x2@100').rerankers[0].tile == 256
        refused('uni2:SlidingWindow::cls_avg+mean::gigapath@t1024:Reorder::grid2x2')     # the tile is the retriever's alone
    refused('uni2@tX:SlidingWindow::cls_avg+mean')
    refused('GigaCoAE+RPV2@t1024:SlidingWindow::fm_head+mean')                           # a learned encoder reads its own tile only
    # UNI: its own tile is 224 px, written or not
    uni: ArmSpec = parse_arm('uni:SlidingWindow::cls_avg+mean')
    assert uni.retriever.tile == 224 and phase_configs(uni)[0].tile_size == 224 and '@t' not in uni.text()
    assert parse_arm('uni@t224:SlidingWindow::cls_avg+mean').text() == 'uni:SlidingWindow::cls_avg+mean'
    refused('uni:SlidingWindow::cls_avg-edge1024+mean')                                  # a growth written in px is no syntax
    assert parse_arm('uni:SlidingWindow::cls_avg-expedge+mean').retriever.tile == 224
    assert parse_arm('UniCoAE+xP2:SlidingWindow::cls-expedge+mean').retriever.tile == 224
    refused('UniCoAE+xP2@t256:SlidingWindow::cls+mean')                                  # a learned encoder reads its own tile only
    assert phase_configs(parse_arm('UniCoAE+xP2:WinEmbed::cls-expedge+anc1024'))[0].tile_size == 224
    for name, patch in (('uni2', 14), ('gigapath', 16), ('uni', 16)):
        cfg = encoder_config(name)
        assert cfg.transform_for_tile(cfg.own_tile) is cfg.transform and cfg.for_tile(cfg.own_tile) is cfg, 'the own tile is bit for bit today\'s'
        tf = cfg.transform_for_tile(1024)
        assert tf.scale_size == 1024 and tf.crop_size == 1024 // patch * patch, (name, tf)
        big = cfg.for_tile(1024)
        assert big.batch_size == max(1, cfg.batch_size * cfg.own_tile ** 2 // 1024 ** 2) and big.identity_id() != cfg.identity_id(), name
    assert encoder_config('uni2').transform_for_tile(1024).crop_size == 1022
    refused_config(lambda: encoder_config('conch_vit').transform_for_tile(1024))
    return text


def t_merge_follows_a_list_takes_a_recipe_and_reads_no_tile() -> str:
    from locascope.core.stage2_retrieval.ArmSpec import METHODS as ARM_METHODS, arm_topk, phase_configs    # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverMergeBoxes import MERGE_RECIPES, RetrieverMergeBoxesConfig   # noqa: PLC0415
    assert ARM_METHODS['Merge'].ops == tuple(MERGE_RECIPES), 'the grammar\'s operations are the recipe table\'s keys'
    for recipe in MERGE_RECIPES:
        text: str = f'Uni2CoAE+RPV2:SlidingWindow::fm_cls+mean@300::Merge::raw+{recipe}@30'
        spec: ArmSpec = parse_arm(text)
        assert spec.text() == text and parse_arm(spec.text()) == spec, spec.text()
        assert [s.method for s in spec.segments] == ['SlidingWindow', 'Merge'] and arm_topk(spec) == 30
        cfg: RetrieverMergeBoxesConfig = phase_configs(spec)[1]
        assert isinstance(cfg, RetrieverMergeBoxesConfig) and cfg.topk_in == 300, cfg
        assert cfg == MERGE_RECIPES[recipe], 'the arm\'s @300 is the recipe\'s own topk_in'
    plain: ArmSpec = parse_arm('uni2:SlidingWindow::cls_avg+mean@300::Merge::raw+seed')
    assert plain.text() == 'uni2:SlidingWindow::cls_avg+mean@300::Merge::raw+seed' and arm_topk(plain) is None
    assert 'cannot be an arm' in refused('Merge::raw+seed')
    assert 'has no operation' in refused('uni2:SlidingWindow::cls+mean@300::Merge::raw+nope')
    assert 'needs one of its operations' in refused('uni2:SlidingWindow::cls+mean@300::Merge::raw')
    assert 'takes no pooling' in refused('uni2:SlidingWindow::cls+mean@300::Merge::cls+seed')
    assert 'takes no encoder' in refused('uni2:SlidingWindow::cls+mean@300::gigapath:Merge::raw+seed')
    return 'Uni2CoAE+RPV2:SlidingWindow::fm_cls+mean@300::Merge::raw+<seed|nms|g1c4>@30'


def t_expedge_grows_each_box_by_the_photos_short_side_rounded_up_to_the_tile() -> str:
    import numpy as np                                                                                            # noqa: PLC0415
    from locascope.core.stage2_retrieval.ArmSpec import MAP_SEARCH, arm_topk, phase_configs, split_pooling      # noqa: PLC0415
    from locascope.core.stage2_retrieval.Context import SlideLevels, feature_key, photo_edge                      # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import RetrieverSlidingWinSimRotConfig         # noqa: PLC0415
    from locascope.core.stage2_retrieval.RetrieverWinEmbed import RetrieverWinEmbedConfig                         # noqa: PLC0415
    from locascope.core.tiles.TissueMask import TissueRegion                                                      # noqa: PLC0415
    # (a) the one rule: the photo's short side, rounded up to whole tiles
    assert photo_edge((1024, 1440), 256) == 1024 and photo_edge((512, 512), 256) == 512 and photo_edge((1024, 1440), 224) == 1120
    assert photo_edge((1000, 1500), 256) == 1024 and photo_edge((1025, 2000), 256) == 1280 and photo_edge((1440, 1024), 256) == 1024
    op: str = 'vit1024-RankInfoNCE+SubJitter'
    plain_text: str = f'uni2:WinEmbed::cls_avg+{op}@300'
    grown_text: str = f'uni2:WinEmbed::cls_avg-expedge+{op}@300'
    # (b) not grown is the baseline: the field is no identity part, so every id of a run that is not grown stays
    plain: RetrieverWinEmbedConfig = phase_configs(parse_arm(plain_text))[0]
    grown: RetrieverWinEmbedConfig = phase_configs(parse_arm(grown_text))[0]
    assert plain.expand_edge is False and grown.expand_edge is True
    assert not any(p.startswith('expand_edge') for p in plain.identity_parts()), 'not grown is not identity'
    assert any(p.startswith('expand_edge') for p in grown.identity_parts()) and grown.identity_id() != plain.identity_id()
    tiles0: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm('uni2:SlidingWindow::cls_avg+mean'))[0]
    tiles1: RetrieverSlidingWinSimRotConfig = phase_configs(parse_arm('uni2:SlidingWindow::cls_avg-expedge+mean'))[0]
    assert (tiles0.expand_edge, tiles1.expand_edge) == (False, True) and tiles0.identity_id() != tiles1.identity_id()
    assert not any(p.startswith('expand_edge') for p in tiles0.identity_parts())
    # (c) the text round-trips (-expedge after -move, before -M), and a cut after it is the arm's
    for text in (grown_text, 'uni2:SlidingWindow::cls_avg-expedge+mean', 'uni2:SlidingWindow::cls_avg-move96-expedge-M+mean@100'):
        assert parse_arm(text).text() == text, text
    assert arm_topk(parse_arm(grown_text)) == 300 and split_pooling(parse_arm(grown_text).retriever.pooling)[3] is True
    # a map read grows its boxes itself; the grammar refuses a written -expedge rather than mix the two
    assert 'grows its boxes itself' in refused('GigaCoAE+RPV2:SlidingWindow::latent-map-expedge+mean')
    assert MAP_SEARCH['latent-map'][1] is True
    assert 'no boxes to grow' in refused('uni2:SlidingWindow::cls+mean@300::Merge::raw-expedge+seed')
    assert '-expedge' in refused('uni2:WinEmbed::cls_avg-edge1024')
    refused('uni2:SlidingWindow::cls_avg-expedge-move96+mean')                          # -expedge comes after -move
    # the level features of a grown run are never those of a run that is not grown
    assert feature_key(plain.encoder, 256, True, 1024) != feature_key(plain.encoder, 256, True)
    assert feature_key(plain.encoder, 256, True) == feature_key(plain.encoder, 256, True, 0)

    # (d) the boxes follow the photo: 4 more tiles on each side for a 1024 px short side, 2 for 512, none when not grown
    class _Wsi:
        level_downsamples: Tuple[float, ...] = (1.0,)
        level_dimensions: Tuple[Tuple[int, int], ...] = ((20000, 20000),)

    class _View:
        tissue_regions: List[TissueRegion] = [TissueRegion(x=5000, y=6000, w=3000, h=2000, index=0)]

    class _Mask:
        def patchable(self, side: float) -> _View:
            return _View()

    base: SlideLevels = SlideLevels(_Wsi(), _Mask(), grown.tile_size, grown.overlap, plain.expand_edge)
    wide: SlideLevels = SlideLevels(_Wsi(), _Mask(), grown.tile_size, grown.overlap, grown.expand_edge)
    try:
        wide.geometry(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError('a box that grows with the photo has no geometry before a photo')
    assert wide.fit_photo(np.zeros((1024, 1440, 3), np.uint8)) is True and wide.edge_px == 1024
    g0, g1 = base.geometry(0)[1][0], wide.geometry(0)[1][0]
    assert (g1.grid_rows - g0.grid_rows, g1.grid_cols - g0.grid_cols) == (8, 8), (g0.grid_rows, g1.grid_rows, g0.grid_cols, g1.grid_cols)
    assert wide.fit_photo(np.zeros((1024, 1440, 3), np.uint8)) is False, 'the same size is the same frame'
    assert wide.fit_photo(np.zeros((512, 512, 3), np.uint8)) is True and wide.edge_px == 512
    g2 = wide.geometry(0)[1][0]
    assert (g2.grid_rows - g0.grid_rows, g2.grid_cols - g0.grid_cols) == (4, 4), (g0.grid_rows, g2.grid_rows, g0.grid_cols, g2.grid_cols)
    assert base.fit_photo(np.zeros((1024, 1440, 3), np.uint8)) is False and base.edge_px == 0
    return grown_text


def refused_config(make: Callable[[], object]) -> None:
    """`make()` must raise ValueError (a config that is refused)."""
    try:
        make()
    except ValueError:
        return
    raise AssertionError('the config should have been refused')


_TESTS = [t for n, t in sorted(globals().items(), key=lambda kv: kv[0]) if n.startswith('t_')]


def main() -> int:
    for fn in _TESTS:
        check(fn.__name__[2:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
