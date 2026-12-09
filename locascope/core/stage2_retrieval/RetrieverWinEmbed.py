"""F3 -- a window as one learned vector: a first-phase retriever.

    r   = RetrieverWinEmbed(WINEMBED_RECIPES['uni2-avg'], device).build(wsi, mask)
    out = r.retrieve(est_mpp_result, shot_img)

`WinEmbedNet.WinEmbedder` maps the tile features of an `a x b` window to a unit vector; the query goes
through the same function. Every window of the level is embedded once (a depthwise convolution over the
feature grid: no gather per window), and a query is one matrix-vector product per rotation and grid. What
the sliding window does with 20 cosines per window and a scan of the level, this does with one dot product
-- and the vector is trained for the task (the full-softmax loss of `training/WinEmbed`), not read off a
general encoder.

The index is exact. The vectors are what an approximate index could be built over, if a slide were too large
to multiply.

The embedder is the trained `WinEmbedder` (`embedder=''`), or one nothing was trained for (`embedder` `pca512`,
`pca512all`, `rand512`, ...: `WinProjector`, fitted by `training/WinEmbed/fit_proj.py`; `pca<N>` has one projection per
slide level, `pca<N>all` one for every level, `rand<N>` is a seeded random matrix). The checkpoint says which it holds
(`extra['embedder']`) and a mismatch with the config is refused.

It encodes its own level and query (`Context.WindowSearch`) and offers them as `level_features`, with the
score of every window as `window_scores`. The checkpoint must have been trained on features of the pooling
the config's encoder names.

The tile features it reads come from the encoder of the config, whatever it is: an FM's pooling, or a usage of a CoAE
checkpoint (`CoaeEncoderConfig`: `GigaCoAE+<arm>:WinEmbed::<usage>`). The encoder's key (`Retriever.trunk_id`) holds its checkpoint,
so a reranker reuses the level features only of the very encoder that made them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import time

import numpy as np
import torch

from locascope.core.config.ConfigIdentity import register
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.backbones.TileEncoder import TileEncoder, TileEncoderConfig, encoder_config
from locascope.core.stage1_estimation.StageInterface import EstMppResult
from locascope.core.stage2_retrieval.Context import (LATTICES, GridSource, LevelFeatures, QueryFeatures, WindowSearch,
                                      first_phase_output, top_candidates)
from locascope.core.stage2_retrieval.Retriever import EncoderPool, RetrievalOutput, Retriever, RetrieverConfig
from locascope.core.stage2_retrieval.StageInterface import ROTATIONS, Candidate, CandidateSet
from locascope.core.tiles.PatchingLib import PatchGrid
from locascope.core.weights import resolve_weights


@register('retriever_winembed')
@dataclass(frozen=True)
class RetrieverWinEmbedConfig(RetrieverConfig):
    """The encoder (pooling included: an FM's, or a CoAE checkpoint's usage) and tile cut, a `winembed` checkpoint (`weights`: by name,
    which is not identity; its content is, through the stage's id), the offset lattice, the list's length (`raw_topk`) and
    separation (`min_sep_tiles`). `band` is how many window rows are embedded at a time (memory). `embedder`: '' = the
    trained `winembed`; else the untrained embedder the weights hold (`ArmSpec.WINEMBED_EMBEDDERS`'s key: `pca512`, ...). `expand_edge`: each
    tissue region's box grown by the photo's short side rounded up to whole tiles (`Context.photo_edge`; the windows are whole tiles of the grown
    grid); False is the boxes as they are."""
    encoder:       TileEncoderConfig
    weights:       str
    tile_size:     int   = 256
    overlap:       bool  = True
    raw_topk:      int   = 1000
    min_sep_tiles: float = 1.0
    band:          int   = 256
    embedder:      str   = ''
    expand_edge:   bool  = False

    BASELINE = {'tile_size': 256, 'overlap': True, 'raw_topk': 1000, 'min_sep_tiles': 1.0, 'embedder': '', 'expand_edge': False}
    NOT_IDENTITY = ('weights', 'band')
    VERSION = 1

    def __post_init__(self) -> None:
        if self.band < 1 or self.raw_topk < 1:
            raise ValueError('band and raw_topk must be >= 1')


#: Named retrievers, every field written out; `--stage2 winembed:<name>`. The weights are what
#: `training/WinEmbed` writes for this encoder and pooling.
WINEMBED_RECIPES: Dict[str, RetrieverWinEmbedConfig] = {
    'uni2-avg': RetrieverWinEmbedConfig(
        encoder=encoder_config('uni2', pooling='cls_avg').with_model(dtype='fp16'),
        weights='WinConv/pure-train--uni2--cls_avg--winembed--best.pt',               # trained with the gigapath-avg weights' arguments
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, band=256, embedder='', expand_edge=False),
    # gigapath `cls_avg`, `--stage2 winembed:gigapath-avg`. The weights' content is identity (through the stage's id).
    'gigapath-avg': RetrieverWinEmbedConfig(
        encoder=encoder_config('gigapath', pooling='cls_avg').with_model(dtype='fp16'),
        weights='WinConv/pure-train--gigapath--cls_avg--winembed--best.pt',
        tile_size=256, overlap=True, raw_topk=1000, min_sep_tiles=1.0, band=256, embedder='', expand_edge=False),
}


#: what a window's vector is held in (the slide's whole index lives in it)
VECTOR_DTYPE: torch.dtype = torch.float16


class WindowEmbeddings:
    """A loaded `winembed` checkpoint and the embedding of every window of the level it last embedded."""

    def __init__(self, weights: str, band: int, embedder: str = '') -> None:
        self.weights: str = weights
        self.band: int = int(band)
        self.embedder: str = embedder
        self.model: Optional[torch.nn.Module] = None
        self.ckpt: Optional[Dict[str, Any]] = None
        self.level: Optional[int] = None
        self.vectors: Dict[Tuple[int, str, Tuple[int, int]], torch.Tensor] = {}
        #: Seconds the last `window_maps` spent embedding windows into `vectors` (0 when they were there).
        self.last_embed_seconds: float = 0.0

    def loaded(self, device: Any, pooling: str) -> torch.nn.Module:
        if self.model is None:
            from locascope.core.networks.Checkpoints import build_rerank_from_checkpoint       # noqa: PLC0415
            self.model, self.ckpt = build_rerank_from_checkpoint(resolve_weights(self.weights), device)
        assert self.ckpt is not None
        if self.ckpt['pooling'] != pooling:
            raise ValueError(f'{self.weights} reads {self.ckpt["pooling"]!r} features and the encoder gives '
                             f'{pooling!r}')
        made: str = str(self.ckpt['extra'].get('embedder', ''))       # a trained winembed's file has none: ''
        if made != self.embedder:
            raise ValueError(f'{self.weights} holds the embedder {made!r} and the config asks for {self.embedder!r}')
        return self.model

    @torch.no_grad()
    def embed(self, model: torch.nn.Module, grid: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        """`[Ho, Wo, E]` fp16: the embedding of every window of the grid, a band of
        window rows at a time (a window looks at nothing past its own tiles, so a
        band is exactly the rows `r0 .. r0 + band + a - 1` of the grid)."""
        a, _ = shape
        ho: int = int(grid.shape[0]) - a + 1
        parts: List[torch.Tensor] = []
        for r0 in range(0, ho, self.band):
            parts.append(model.windows(grid[r0:r0 + self.band + a - 1].float(), shape).to(VECTOR_DTYPE))
        return torch.cat(parts, dim=0)

    def map_tensors(self) -> List[torch.Tensor]:
        """The window vectors `[Ho, Wo, E]` of the level last embedded, one per `(region, lattice, window shape)`."""
        return list(self.vectors.values())

    def map_formula_bytes(self, grids: Sequence[PatchGrid]) -> int:
        """Per vectors slot: (grid rows - a + 1) x (grid cols - b + 1) of its lattice x E x bytes of VECTOR_DTYPE, the windows from the region's
        `grids` (the level last embedded), E from the vectors."""
        size: int = torch.empty((), dtype=VECTOR_DTYPE).element_size()
        total: int = 0
        for (region, lattice, (a, b)), vec in self.vectors.items():
            g: PatchGrid = grids[region]
            rows, cols = (g.grid_rows, g.grid_cols) if lattice == 'main' else (g.overlap_rows, g.overlap_cols)
            total += max(int(rows) - a + 1, 0) * max(int(cols) - b + 1, 0) * int(vec.shape[-1]) * size
        return total

    def window_maps(self, source: GridSource, n_regions: int, level: int
                    ) -> Dict[Tuple[int, int, str], torch.Tensor]:
        """The score of every window of the level, per `(rotation, region, lattice)`: the whole ranking."""
        model: Any = self.loaded(source.query_grid(0, source.pooling).device, source.pooling).for_level(level)
        if self.level != level:
            self.level, self.vectors = level, {}
        maps: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self.last_embed_seconds = 0.0
        for rot in ROTATIONS:
            qg: torch.Tensor = source.query_grid(rot, source.pooling)
            shape: Tuple[int, int] = (int(qg.shape[0]), int(qg.shape[1]))
            with torch.no_grad():
                e_q: torch.Tensor = model.query(qg.float())
            for region in range(n_regions):
                for lattice in LATTICES:
                    grid: torch.Tensor = source.reference_grid(region, lattice, source.pooling)
                    if grid.numel() == 0 or grid.shape[0] < shape[0] or grid.shape[1] < shape[1]:
                        continue
                    slot: Tuple[int, str, Tuple[int, int]] = (region, lattice, shape)
                    if slot not in self.vectors:
                        started: float = time.perf_counter()
                        self.vectors[slot] = self.embed(model, grid, shape)
                        if grid.is_cuda:
                            torch.cuda.synchronize(grid.device)                # the clock reads the work, not its launch
                        self.last_embed_seconds += time.perf_counter() - started
                    maps[(rot, region, lattice)] = self.vectors[slot].float() @ e_q
        return maps


class PoolTiles:
    """The tile features of the config's encoder (`cfg.encoder`), taken from the pool: an FM's pooling or a CoAE checkpoint's usage."""

    def __init__(self, cfg: RetrieverWinEmbedConfig, encoders: EncoderPool, feature_store: Optional[Any]) -> None:
        self.cfg: RetrieverWinEmbedConfig = cfg
        self.encoders: EncoderPool = encoders
        #: what the retriever's `WindowSearch` keeps the level's features in: the one given
        self.store: Optional[Any] = feature_store
        self._encoder: Optional[TileEncoder] = None

    def encoder(self) -> TileEncoder:
        """The tile encoder, taken from the pool on first use (refused when it reads tiles of another size)."""
        if self._encoder is None:
            enc: TileEncoder = self.encoders.get(self.cfg.encoder)
            enc.check_tile(self.cfg.tile_size)
            self._encoder = enc
        return self._encoder

    def model(self) -> torch.nn.Module:
        """What `IdentifiedBuild.weights_id` hashes: the encoder's model."""
        return self.encoder().model

    def pooling(self) -> str:
        """The name of the features a level and a query are held in (`GridSource`): the encoder's own."""
        return self.encoder().feature_pooling

    def output(self, cs: CandidateSet, level: Optional[LevelFeatures], qf: Optional[QueryFeatures],
               scores: Dict[Tuple[int, int, str], torch.Tensor], edge_px: int) -> RetrievalOutput:
        """The list and, as extras, the features it was made from (`level_features`) and the score of every window. `edge_px` is the growth
        of this photo's region boxes (`SlideLevels.edge_px`)."""
        return first_phase_output(cs, level, qf, self.encoder(), self.cfg.tile_size, self.cfg.overlap, scores, edge_px)


class RetrieverWinEmbed(Retriever):
    """See the module docstring."""

    UPSTREAM = (EstMppResult,)

    def __init__(self, cfg: RetrieverWinEmbedConfig, device: Optional[Any] = None, *,
                 encoders: Optional[EncoderPool] = None, multi_gpu: bool = False, read_workers: int = 0,
                 feature_store: Optional[Any] = None) -> None:
        super().__init__(cfg, device, encoders=encoders, multi_gpu=multi_gpu)
        self.cfg: RetrieverWinEmbedConfig = cfg
        self.tiles: PoolTiles = PoolTiles(cfg, self.encoders, feature_store)
        self.search: WindowSearch = WindowSearch(self.tiles.encoder, cfg.tile_size, cfg.overlap, self.device,
                                                 read_workers, self.tiles.store, expand_edge=cfg.expand_edge)
        self.embeddings: WindowEmbeddings = WindowEmbeddings(cfg.weights, cfg.band, cfg.embedder)

    @property
    def model(self) -> torch.nn.Module:
        return self.tiles.model()

    @model.setter
    def model(self, value: Any) -> None:
        """The encoder is the model here; the checkpoint's content is in the stage's id (`stage_hexid`)."""

    def build(self, wsi: Union[str, Any], mask: Any) -> 'RetrieverWinEmbed':
        if isinstance(wsi, str):
            wsi = SafeSlide(wsi)
        super().build(wsi, mask)
        self.search.build(wsi, mask)
        self.embeddings.level, self.embeddings.vectors = None, {}
        return self

    @property
    def last_level_seconds(self) -> float:
        """Seconds the last `retrieve` spent encoding the level's tiles (0 when cached)."""
        return self.search.last_level_seconds

    @property
    def last_map_seconds(self) -> float:
        """The map here is the window vectors: the level's tiles encoded, then the windows embedded (0 for what was there)."""
        return self.search.last_level_seconds + self.embeddings.last_embed_seconds

    def forget_last_map(self) -> None:
        super().forget_last_map()
        self.search.last_level_seconds = 0.0
        self.embeddings.last_embed_seconds = 0.0

    def map_tensors(self) -> List[Any]:
        return self.embeddings.map_tensors()

    def map_formula_bytes(self) -> int:
        if self.embeddings.level is None or self.search.levels is None:
            return 0
        return self.embeddings.map_formula_bytes(self.search.levels.geometry(self.embeddings.level)[1])

    def _fit_photo(self, query: Any) -> None:
        """The slide's frame fitted to the photo; window vectors embedded in another frame are dropped."""
        if self.search.fit_photo(query):
            self.embeddings.level, self.embeddings.vectors = None, {}

    def frame(self, level: int, query: Any) -> CandidateSet:
        """An empty CandidateSet in `level`'s frame for this photo (geometry only)."""
        self._fit_photo(query)
        assert self.search.levels is not None
        return self.search.levels.frame(level)

    def run(self, upstream: EstMppResult, query: np.ndarray) -> RetrievalOutput:
        made: Dict[str, Any] = {}
        self.embeddings.last_embed_seconds = 0.0
        self._fit_photo(query)

        def scorer(level: LevelFeatures, qf: QueryFeatures, frame: CandidateSet) -> CandidateSet:
            source: GridSource = GridSource(level, qf, self.tiles.pooling())
            made['scores'] = self.embeddings.window_maps(source, len(level.grids), level.level)
            return top_candidates(made['scores'], frame, self.cfg.raw_topk, self.cfg.min_sep_tiles, Candidate)

        cs, level, qf = self.search.run(int(upstream.chosen_level), query, scorer)
        assert self.search.levels is not None
        return self.tiles.output(cs, level, qf, made.get('scores', {}), int(self.search.levels.edge_px))


__all__ = ['PoolTiles', 'RetrieverWinEmbed', 'RetrieverWinEmbedConfig', 'WINEMBED_RECIPES', 'WindowEmbeddings']
