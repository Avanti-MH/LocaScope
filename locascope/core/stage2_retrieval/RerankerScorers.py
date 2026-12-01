"""What every method that reorders a candidate list does around its scoring: `ColumnRanker`, a `Retriever` whose
upstream is a list. No method uses it now (the reranker methods were deleted); `tests/TestRetriever` keeps it as
the one place the `rerank_scores` table and the `columns` extra of a reordering phase are made.

`ColumnRanker` reads the first `topk_in` of the list, makes the table of what came in, gets the features
(`Context.RerankFeatures`: the upstream's when the config reuses them, else its own), lets the method write its
columns, and orders the list by the column the config names (`order_by`, or the one the method's mode makes).
The columns go downstream as the `columns` extra and into the entry's `rerank_scores` table.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from locascope.core.backbones.TileEncoder import TileEncoder
from locascope.core.stage2_retrieval.Context import RerankFeatures, ScoringInput, incoming_table, reranked_output, score_rows
from locascope.core.stage2_retrieval.Retriever import EncoderPool, Extra, RetrievalOutput, Retriever, RetrieverConfig, Uses


class ColumnRanker(Retriever):
    """A retriever whose upstream is a list: it scores the first `topk_in` candidates and orders them by one
    column. Subclasses implement `score(inp) -> {column: [K]}` and `column`; `READS_FEATURES` says whether
    the method reads window features (then the config has `encoder`, `tile_size`, `overlap` and `reuse`),
    `READS_TILES` whether it reads and encodes tiles now (a moved window, raw tokens)."""

    UPSTREAM = (RetrievalOutput,)
    TABLES = ('rerank_scores',)
    READS_FEATURES: bool = True
    READS_TILES: bool = False

    def __init__(self, cfg: RetrieverConfig, device: Optional[Any] = None, *,
                 encoders: Optional[EncoderPool] = None, multi_gpu: bool = False,
                 feature_store: Optional[Any] = None, **_: Any) -> None:
        super().__init__(cfg, device, encoders=encoders, multi_gpu=multi_gpu)
        self._encoder: Optional[TileEncoder] = None
        self.features: Optional[RerankFeatures] = None
        if self.READS_FEATURES or self.READS_TILES:
            self.features = RerankFeatures(lambda: self.encoder, cfg.encoder, int(cfg.tile_size),
                                           bool(getattr(cfg, 'overlap', True)), self.device,
                                           bool(getattr(cfg, 'reuse', ())), feature_store)

    @property
    def encoder(self) -> TileEncoder:
        if self._encoder is None:
            self._encoder = self.encoders.get(self.cfg.encoder)
        return self._encoder

    @property
    def column(self) -> str:
        """The column the list is ordered by."""
        return str(self.cfg.order_by)

    def uses(self) -> Tuple[Uses, ...]:
        return self.features.uses() if self.features is not None and self.READS_FEATURES else ()

    def build(self, wsi: Any, mask: Any) -> 'ColumnRanker':
        super().build(wsi, mask)
        if self.features is not None:
            self.features.build(wsi, mask)
        return self

    def score(self, inp: ScoringInput) -> Dict[str, torch.Tensor]:
        raise NotImplementedError(f'{type(self).__name__}.score')

    def run(self, upstream: RetrievalOutput, query: np.ndarray) -> RetrievalOutput:
        cs: Any = replace(upstream.candidates, candidates=upstream.candidates.candidates[:int(self.cfg.topk_in)])
        if not len(cs):
            return RetrievalOutput(candidates=cs, parent=upstream)
        table = incoming_table(cs)
        own: Dict[str, Extra] = {}
        source: Optional[Any] = None
        if self.READS_FEATURES:
            assert self.features is not None
            source, made = self.features.source(upstream, query)
            if made:
                own['level_features'] = Extra('level_features', self.features.key, source)
        tiles: Optional[Any] = self.features.tiles(cs) if self.READS_TILES and self.features is not None else None
        tile_size: int = int(getattr(self.cfg, 'tile_size', cs.grids[0].tile_size if cs.grids else 256))
        inp: ScoringInput = ScoringInput(query, cs, table, source, tile_size, tiles)
        for name, values in self.score(inp).items():
            table.put(name, values.to(table['in'].device))
        return reranked_output(upstream, cs, table, self.column, own)

    def tables(self, out: RetrievalOutput, qc: Any) -> Dict[str, List[Dict[str, Any]]]:
        """`rerank_scores`: every candidate read, by its window, and every column written."""
        rows: List[Dict[str, Any]] = score_rows(out, qc)
        return {'rerank_scores': rows} if rows else {}


__all__ = ['ColumnRanker']
