"""Window scorers and the whole-photo ("fov") cell scorer (spec_evalset 5.3). A query is a whole photo, a candidate is a window of `rows x cols` adjacent tiles; WinViT / WinEmbed
and the sliding window average only ever combine ADJACENT tiles, so each candidate window is its own small grid of tile features `[a, b, D]` and the windows do not interact. The repo is
a library here: the arm text is parsed by `stage2_retrieval.recipe`, the encoders come from `EncoderPool`, the checkpoints from `WindowEmbeddings.loaded`, the networks' own
`query` / `embed_windows` / `queries` give the vectors, `window_score` the sliding window's score.

    WindowScorer.prepare(grids [n, a, b, D]) -> the query-free part of n windows (WinEmbed: their unit vectors; sliding window: their normalised grids)
    WindowScorer.score(q_grid [a, b, D], prepared) -> float32 [n]       (the interface of the spec, split so a window is embedded ONCE for every query)

`FovScorer` (`scorer.SCORERS['fov']`) writes the same leaves as the tile scorer (`core/scorecache.py`); a cell's tile features (the pool's windows' tiles, the positives'
and the soft positives' windows' tiles) are encoded once per encoder, in memory only, and shared by every window scorer that uses that encoder. A tile that does not read gives a window
with no score (NaN). Encoders that read one trunk run it once a batch (`features/trunks.shared_pool`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Callable, ClassVar, Dict, Iterator, List, Optional, Protocol, Set, Tuple, Type

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from locascope.cli.bench.BenchCommon import stage_hexid, weights_prints
from locascope.core import stage2_retrieval
from locascope.core.config.ConfigIdentity import versions_of
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.stage1_estimation.StageInterface import weights_path
from locascope.core.stage2_retrieval.Retriever import EncoderPool
from locascope.core.stage2_retrieval.RetrieverSlidingWinSimRot import window_score
from locascope.core.stage2_retrieval.RetrieverWinEmbed import WindowEmbeddings

from ExpAndVisualization.core.contract import ID_SOURCE, FeatureIdentity
from ExpAndVisualization.core.evalsets.sets import EvalSet, Pool
from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, each_query, read_tiles
from ExpAndVisualization.core.evalsets.queries import fov_queries
from ExpAndVisualization.core.features.trunks import shared_pool
from ExpAndVisualization.core.slides.reading import open_slide
from ExpAndVisualization.core.registry import register
from ExpAndVisualization.core.scoring.scorer import SCORERS, CellScorer, FillOptions, Leaves, Row, Wanted
from ExpAndVisualization.core.scoring.timing import STAGE_ENCODE, STAGE_QUERY, STAGE_READ, STAGE_SCATTER, STAGE_SCORE, StageClock

ENCODE_BATCH: int = 512            # tiles an encoder step (not identity)
EMBED_CHUNK: int = 2048            # windows a WinEmbed / WinViT step
SCORE_CHUNK: int = 4096            # windows a sliding-window step
READ_CHUNK: int = 2048             # tiles read a step
KEY_OFFSET: int = 1 << 20          # added to a half-pixel coordinate so a tile position is one non-negative integer key
MEASURE: str = 'window score'


class WindowScorer(Protocol):
    name: str
    measures: Tuple[str, ...]
    encoder_cfg: Any                       # the TileEncoderConfig whose tile features its windows are made of
    SELF_SCORE: ClassVar[Optional[float]]  # the score of a window with itself; None = measured on the source `wsi:raw` of the same file

    def bind(self, level: int) -> None: ...
    def prepare(self, grids: torch.Tensor) -> Any: ...
    def score(self, q_grid: torch.Tensor, prepared: Any) -> torch.Tensor: ...


WINDOW_SCORERS: Dict[str, Type[WindowScorer]] = {}       # 'winembed' | 'slidewin': the arm text of the repo's ArmSpec


def phase_config(arm: str, name: str = '') -> Any:
    """The first phase's config of the repo's arm text (`uni2:WinEmbed::cls_avg-edge1024+vit1024-RankInfoNCE+SubJitter@300`); `name`: the numerics of an FM encoder
    ('' = the arm's own). A CoAE encoder does not read it: its FM has its own (the checkpoint's)."""
    cfg: Any = stage2_retrieval.recipe('arm:' + arm)[2].phases[0]
    return cfg if not name else replace(cfg, encoder=cfg.encoder.with_model(dtype=name))


def split_spec(spec: str) -> Tuple[str, str, str]:
    """`(prefix, numerics, arm)` of `<prefix>[@<numerics>]:<arm>`; no `@`: '' (the arm's own encoder, as it is)."""
    head: str
    arm: str
    head, _, arm = spec.partition(':')
    prefix: str
    name: str
    prefix, _, name = head.partition('@')
    if prefix not in WINDOW_SCORERS or not arm:
        raise ValueError(f'window scorer {spec!r}: it is <prefix>[@<numerics>]:<arm>, prefix one of {tuple(WINDOW_SCORERS)}')
    return prefix, name, arm


def window_identity(spec: str) -> FeatureIdentity:
    """What a window scorer's scores depend on, without building it: the phase config's id with the content of its checkpoint, and the code's version. A checkpoint that is not there is an
    error: its id would be another one and every score file would read as stale."""
    prefix: str
    name: str
    arm: str
    prefix, name, arm = split_spec(spec)
    cfg: Any = phase_config(arm, name)
    absent: List[str] = [key[len('weights['):-1] for key, value in weights_prints(cfg).items() if value == 'missing']
    if absent:
        raise FileNotFoundError(f'window scorer {spec!r}: missing checkpoint files: ' + ', '.join(f'{name} ({weights_path(name)})' for name in absent))
    return FeatureIdentity(stage_hexid(cfg), versions_of(WINDOW_SCORERS[prefix]))


def embed_winvit(model: Any, g: torch.Tensor) -> torch.Tensor:
    """Unit vectors [n, E] of n windows of tile features g [n, a, b, F] by a WinViT (`embed_windows` takes the projected tiles row-major)."""
    n: int
    a: int
    b: int
    n, a, b = int(g.shape[0]), int(g.shape[1]), int(g.shape[2])
    return model.embed_windows(model.embed_tiles(g.reshape(n, a * b, -1)), (a, b))


def embed_winembedder(model: Any, g: torch.Tensor) -> torch.Tensor:
    """Unit vectors [n, E] of n windows [n, a, b, F] by a WinEmbed (its `queries`)."""
    return model.queries(g)


EMBEDDERS: Dict[str, Callable[[Any, torch.Tensor], torch.Tensor]] = {'WinViT': embed_winvit, 'WinEmbedder': embed_winembedder}


@register(WINDOW_SCORERS, 'winembed')
class WinEmbedScorer:
    """`winembed:<arm>`: a trained window embedding (WinViT or WinEmbed); the score is the dot product of the window's vector and the query's (`RetrieverWinEmbed.window_maps`)."""
    VERSION: ClassVar[int] = 1
    SELF_SCORE: ClassVar[Optional[float]] = None

    def __init__(self, arm: str, numerics: str, device: torch.device) -> None:
        self.name: str = f'winembed{"@" + numerics if numerics else ""}:{arm}'
        self.measures: Tuple[str, ...] = (MEASURE,)
        self.cfg: Any = phase_config(arm, numerics)
        self.encoder_cfg: Any = self.cfg.encoder
        self.device: torch.device = device
        self.embeddings: WindowEmbeddings = WindowEmbeddings(self.cfg.weights, self.cfg.band, self.cfg.embedder)
        self.model: Any = None
        self.pooling: str = str(self.cfg.encoder.pooling)

    def bind(self, level: int) -> None:
        self.model = self.embeddings.loaded(self.device, self.pooling).for_level(level)

    @torch.no_grad()
    def prepare(self, grids: torch.Tensor) -> torch.Tensor:
        embed: Callable[[Any, torch.Tensor], torch.Tensor] = EMBEDDERS[type(self.model).__name__]
        return torch.cat([embed(self.model, grids[s:s + EMBED_CHUNK].float()).half() for s in range(0, len(grids), EMBED_CHUNK)])

    @torch.no_grad()
    def score(self, q_grid: torch.Tensor, prepared: torch.Tensor) -> torch.Tensor:
        return prepared.float() @ self.model.query(q_grid.float()).float()


@register(WINDOW_SCORERS, 'slidewin')
class SlidingWindowScorer:
    """`slidewin:<arm>`: the cosine of each tile of the window with the query's tile at the same place, combined by the arm's window score (`window_score`, 'mean'). A recipe with a tile
    move (`move_px`) takes the best neighbour in the real retriever: an isolated window cannot, and `meta['move_px']` says so."""
    VERSION: ClassVar[int] = 1
    SELF_SCORE: ClassVar[Optional[float]] = 1.0

    def __init__(self, arm: str, numerics: str, device: torch.device) -> None:
        self.name: str = f'slidewin{"@" + numerics if numerics else ""}:{arm}'
        self.measures: Tuple[str, ...] = (MEASURE,)
        self.cfg: Any = phase_config(arm, numerics)
        self.encoder_cfg: Any = self.cfg.encoder
        self.device: torch.device = device
        self.kind: str = str(self.cfg.score)
        if self.kind != 'mean':
            raise ValueError(f'{self.name}: the window score {self.kind!r} needs tile weights; only mean is built here')

    def bind(self, level: int) -> None:
        """Nothing depends on the level."""

    @torch.no_grad()
    def prepare(self, grids: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = torch.empty_like(grids)
        s: int
        for s in range(0, len(grids), SCORE_CHUNK):
            out[s:s + SCORE_CHUNK] = F.normalize(grids[s:s + SCORE_CHUNK].float(), dim=-1).to(grids.dtype)
        return out

    @torch.no_grad()
    def score(self, q_grid: torch.Tensor, prepared: torch.Tensor) -> torch.Tensor:
        q: torch.Tensor = F.normalize(q_grid.float(), dim=-1)
        return torch.cat([window_score((prepared[s:s + SCORE_CHUNK].float() * q).sum(-1), self.kind) for s in range(0, len(prepared), SCORE_CHUNK)])


# ----------------------------------------------------------------------------------------------------------------------------------
# tile positions and their features (memory only)
# ----------------------------------------------------------------------------------------------------------------------------------

def tile_keys(tops: np.ndarray, shape: Tuple[int, int], tile: int) -> np.ndarray:
    """The integer key of every tile of windows of `shape` tiles whose top-left is `tops` float [n, 2] (y, x; level px): int64 [n, a, b]. A tile position is held to half a pixel."""
    a: int
    b: int
    a, b = shape
    y: np.ndarray = tops[:, 0][:, None, None] + tile * np.arange(a)[None, :, None] + np.zeros((1, 1, b))
    x: np.ndarray = tops[:, 1][:, None, None] + tile * np.arange(b)[None, None, :] + np.zeros((1, a, 1))
    return (np.rint(2 * y).astype(np.int64) + KEY_OFFSET) * (1 << 24) + (np.rint(2 * x).astype(np.int64) + KEY_OFFSET)


def key_positions(keys: np.ndarray) -> np.ndarray:
    """The inverse of `tile_keys`: float [n, 2] (y, x) of unique keys."""
    return np.stack([((keys >> 24) - KEY_OFFSET) / 2.0, ((keys & ((1 << 24) - 1)) - KEY_OFFSET) / 2.0], axis=1)


def cut_tiles(img: np.ndarray, tile: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """The whole tiles of an image cut from its top-left: uint8 [a * b, tile, tile, 3] row-major, and (a, b)."""
    a: int = img.shape[0] // tile
    b: int = img.shape[1] // tile
    return np.ascontiguousarray(img[:a * tile, :b * tile].reshape(a, tile, b, tile, 3).transpose(0, 2, 1, 3, 4).reshape(a * b, tile, tile, 3)), (a, b)


def overlaps(box: np.ndarray, others: np.ndarray, pad: float) -> np.ndarray:
    """Where the box [y0, x0, y1, x1], grown by `pad` each side, meets each of `others` [n, 4]: bool [n]."""
    return ((box[0] - pad < others[:, 2]) & (others[:, 0] < box[2] + pad) & (box[1] - pad < others[:, 3]) & (others[:, 1] < box[3] + pad))


def encode_tiles(pool: EncoderPool, encoders: Dict[str, Any], rgb: np.ndarray, device: torch.device, clock: StageClock) -> Dict[str, torch.Tensor]:
    """The features of uint8 tiles [n, T, T, 3] by every encoder: float16 [n, D] on the device, per encoder key. The tiles go to the device once and are handed to every
    encoder ENCODE_BATCH at a time (the batch every encoder is built with: a piece is one batch of each), so the encoders of one trunk run it once a piece
    (`TileEncoder.batch_features`); the piece's trunk output is let go before the next one."""
    x: torch.Tensor = torch.from_numpy(rgb).to(device)
    parts: Dict[str, List[torch.Tensor]] = {e: [] for e in encoders}
    s: int
    e: str
    enc: Any
    for s in range(0, len(x), ENCODE_BATCH):
        piece: torch.Tensor = x[s:s + ENCODE_BATCH]
        for e, enc in encoders.items():
            with clock.time(STAGE_ENCODE, n=len(piece)):
                parts[e].append(enc.batch_features(piece).half())
        pool.release_trunks()
    return {e: torch.cat(p) for e, p in parts.items()}


@dataclass(frozen=True)
class FovJob:
    """What the whole-photo scorer loads ahead of a cell: nothing. Its query photos are encoded as they are made and its candidate tiles as they are read (neither is held in
    memory), and both need the encoders, which belong to the scoring thread."""
    es: EvalSet
    cell: str
    options: FillOptions


@dataclass
class FovCell:
    """One cell opened by the whole-photo scorer: every tile of every window read and encoded once per encoder, the query grids made once."""
    es: EvalSet
    cell: str
    qs: pd.DataFrame
    pool: Pool
    n_q: int
    n_pool: int
    n_r: int
    n_d: int
    tile: int
    centre: np.ndarray                                              # float64 [Q, 2]
    raw_shape: List[Tuple[int, int]]
    pool_tops: np.ndarray
    enc_of: Dict[str, str]                                          # feature -> its encoder's key
    qgrid: Dict[str, Dict[Tuple[int, str, int], torch.Tensor]]      # encoder -> (query, source, turn) -> grid [a, b, D]
    shape_of: Dict[Tuple[int, str, int], Tuple[int, int]]           # (query, source, turn) -> the window shape of that item
    shapes: List[Tuple[int, int]]
    keys_by_shape: Dict[Tuple[int, int], np.ndarray]
    unique: np.ndarray
    feats: Dict[str, torch.Tensor]                                  # encoder -> the features of `unique`
    tile_ok: np.ndarray
    clock: StageClock                                               # the cell's clock (`fill`'s), for the blocks of `score`


@register(SCORERS, 'fov')
class FovScorer(CellScorer):
    """The whole-photo scorer: one window scorer per feature spec (built on first use, kept for the job); an encoder is shared by every window scorer that names it."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        self.scorers: Dict[str, WindowScorer] = {}
        self.encoders: EncoderPool = shared_pool(device)

    def scorer(self, spec: str) -> WindowScorer:
        if spec not in self.scorers:
            prefix: str
            name: str
            arm: str
            prefix, name, arm = split_spec(spec)
            self.scorers[spec] = WINDOW_SCORERS[prefix](arm, name, self.device)
        return self.scorers[spec]

    def identity_of(self, feature: str) -> FeatureIdentity:
        return window_identity(feature)

    @staticmethod
    def self_score(feature: str) -> Optional[float]:
        return WINDOW_SCORERS[split_spec(feature)[0]].SELF_SCORE

    @staticmethod
    def pool_rankable(feature: str) -> bool:
        return True

    # ------------------------------------------------------------------------------------------------------------------------------
    def info(self, feature: str) -> Dict[str, Any]:
        sc: Any = self.scorer(feature)
        return {'move_px': int(getattr(sc.cfg, 'move_px', 0)) if hasattr(sc, 'cfg') else 0,
                'lattice': {'step': int(sc.cfg.tile_size), 'offset': bool(sc.cfg.overlap)}}      # the candidate windows: the retriever's tile grid and its half-tile offset grid

    def load(self, es: EvalSet, cell: str, wanted: Wanted, clock: StageClock, options: FillOptions) -> FovJob:
        return FovJob(es, cell, options)

    def open(self, loaded: FovJob, wanted: Wanted, clock: StageClock) -> FovCell:
        es: EvalSet = loaded.es
        cell: str = loaded.cell
        options: FillOptions = loaded.options
        if wanted.twins:
            raise NotImplementedError('the whole-photo scorer has no twin scores')
        features: List[str] = wanted.features()
        sources: List[str] = wanted.sources()
        turn_sources: List[str] = wanted.turn_sources()
        rows: np.ndarray = es.rows_of(cell)
        qs: pd.DataFrame = es.queries.iloc[rows].reset_index(drop=True)
        soft: np.ndarray = es.soft[rows].astype(np.float64)
        pool: Pool = es.pool(cell)
        n_q: int = len(qs)
        n_pool: int = len(pool.centres)
        n_r: int = soft.shape[1]
        n_d: int = soft.shape[2]
        tile: int = int(es.config['tile_px'])
        level: int = int(qs['level'].iloc[0])
        ds: float = float(qs['ds'].iloc[0])
        reader: SlideReader = open_slide(str(qs['slide'].iloc[0]), DATASET)
        centre: np.ndarray = np.stack([qs['cy'].to_numpy(dtype=np.float64), qs['cx'].to_numpy(dtype=np.float64)], axis=1)
        raw_shape: List[Tuple[int, int]] = [(int(r), int(c)) for r, c in zip(qs['rows'], qs['cols'])]
        scorers: Dict[str, WindowScorer] = {f: self.scorer(f) for f in features}
        enc_of: Dict[str, str] = {f: repr(scorers[f].encoder_cfg) for f in features}                       # encoder config -> its group
        encoders: Dict[str, Any] = {enc_of[f]: self.encoders.get(replace(scorers[f].encoder_cfg, batch_size=ENCODE_BATCH)) for f in features}
        f: str
        for f in features:
            scorers[f].bind(level)
        # 1. the query items and their tile features (per encoder): (query, source, turn) -> grid [a, b, D]
        image_sources: List[str] = [s for s in sources if s != ID_SOURCE]
        qgrid: Dict[str, Dict[Tuple[int, str, int], torch.Tensor]] = {e: {} for e in encoders}
        shape_of: Dict[Tuple[int, str, int], Tuple[int, int]] = {}
        missing: Dict[str, int] = {s: 0 for s in sources}

        def make(qctx: QueryContext) -> Dict[str, Optional[np.ndarray]]:
            return fov_queries(qctx, image_sources)

        made: Iterator[Dict[str, Optional[np.ndarray]]] = iter(each_query(qs, reader, make, options.workers))
        i: int
        for i in range(n_q):
            with clock.time(STAGE_QUERY):                       # the query photo of each source (made ahead on the query threads; this is the wait for the next one)
                imgs: Dict[str, Optional[np.ndarray]] = next(made)
            s: str
            for s in sources:
                if s == ID_SOURCE:
                    shape_of[(i, s, 0)] = raw_shape[i]
                    continue
                img: Optional[np.ndarray] = imgs[s]
                if img is None:
                    missing[s] += 1
                    continue
                turn: int
                for turn in ((0, 1, 2, 3) if s in turn_sources else (0,)):
                    tiles: np.ndarray
                    shape: Tuple[int, int]
                    with clock.time(STAGE_QUERY):               # the photo turned and cut into tiles
                        tiles, shape = cut_tiles(np.ascontiguousarray(np.rot90(img, turn)), tile)
                    clock.add(STAGE_QUERY, '', 0.0, len(tiles))
                    shape_of[(i, s, turn)] = shape
                    e: str
                    d: torch.Tensor
                    for e, d in encode_tiles(self.encoders, encoders, tiles, self.device, clock).items():      # the query tiles encoded
                        qgrid[e][(i, s, turn)] = d.reshape(shape[0], shape[1], -1)
        print(f'cell {cell}: {len(shape_of)} query grids of {n_q} queries x {len(sources)} sources; missing {missing}', flush=True)
        # 2. the windows: per shape, the pool's, every place's own positive (centred), every place's soft positives; the tiles they are made of
        shapes: List[Tuple[int, int]] = sorted(set(shape_of.values()))
        pool_tops: np.ndarray = pool.centres.astype(np.float64).reshape(-1, 2)

        def tops_of(shape: Tuple[int, int]) -> np.ndarray:
            pos: np.ndarray = centre - np.array([shape[0] * tile / 2.0, shape[1] * tile / 2.0])
            sf: np.ndarray = pos[:, None, None, :] + soft
            return np.concatenate([pool_tops, pos, sf.reshape(-1, 2)])

        keys_by_shape: Dict[Tuple[int, int], np.ndarray] = {sh: tile_keys(tops_of(sh), sh, tile) for sh in shapes}
        unique: np.ndarray = np.unique(np.concatenate([k.ravel() for k in keys_by_shape.values()]))
        feats: Dict[str, torch.Tensor] = {}
        tile_ok: np.ndarray = np.zeros(len(unique), dtype=bool)
        t0: float = time.time()
        start: int
        rgb: np.ndarray
        ok: np.ndarray
        reads: Iterator[Tuple[int, np.ndarray, np.ndarray]] = iter(read_tiles(reader, key_positions(unique), level, ds, tile, workers=options.workers, chunk=READ_CHUNK))
        while True:
            t_read: float = perf_counter()                      # read and encode are interleaved: the generator's step is the read, the encoders' step the encode
            chunk: Optional[Tuple[int, np.ndarray, np.ndarray]] = next(reads, None)
            if chunk is None:
                clock.add(STAGE_READ, '', perf_counter() - t_read)
                break
            start, rgb, ok = chunk
            clock.add(STAGE_READ, '', perf_counter() - t_read, len(ok))
            tile_ok[start:start + len(ok)] = ok
            for e, d in encode_tiles(self.encoders, encoders, rgb, self.device, clock).items():
                if e not in feats:
                    feats[e] = torch.zeros(len(unique), d.shape[1], dtype=torch.float16, device=d.device)
                feats[e][start:start + len(d)] = d
        print(f'cell {cell}: {len(unique)} tiles read and encoded by {len(encoders)} encoders in {time.time() - t0:.0f} s', flush=True)
        line: str
        for line in self.encoders.trunk_lines():
            print(f'cell {cell}: {line}', flush=True)
        return FovCell(es, cell, qs, pool, n_q, n_pool, n_r, n_d, tile, centre, raw_shape, pool_tops, enc_of, qgrid, shape_of, shapes, keys_by_shape, unique, feats, tile_ok, clock)

    def frame(self, ctx: FovCell) -> Dict[str, np.ndarray]:
        # the negatives that do not overlap the query: window boxes (y0, x0, y1, x1), the query's grown by (exclude - 1) tiles
        pad: float = (float(ctx.es.config['exclude']) - 1.0) * ctx.tile
        q_box: np.ndarray = np.stack([ctx.centre[:, 0] - np.array([r for r, _ in ctx.raw_shape]) * ctx.tile / 2.0, ctx.centre[:, 1] - np.array([c for _, c in ctx.raw_shape]) * ctx.tile / 2.0,
                                      ctx.centre[:, 0] + np.array([r for r, _ in ctx.raw_shape]) * ctx.tile / 2.0, ctx.centre[:, 1] + np.array([c for _, c in ctx.raw_shape]) * ctx.tile / 2.0], axis=1)
        pool_box: np.ndarray = np.concatenate([ctx.pool_tops, ctx.pool_tops + np.array([ctx.pool.shape[0] * ctx.tile, ctx.pool.shape[1] * ctx.tile])], axis=1)
        valid: np.ndarray = np.stack([~overlaps(q_box[i], pool_box, pad) for i in range(ctx.n_q)]) if ctx.n_pool else np.zeros((ctx.n_q, 0), dtype=bool)
        other_valid: np.ndarray = np.stack([~overlaps(q_box[i], q_box, pad) for i in range(ctx.n_q)]) & ~np.eye(ctx.n_q, dtype=bool)
        return {'qid': ctx.qs['qid'].to_numpy().astype(str), 'valid': valid, 'other_valid': other_valid, 'weight': np.array(ctx.pool.weight),
                'n_population': np.array(ctx.pool.n_population), 'n_drawn': np.array(ctx.pool.n_drawn)}

    def score(self, ctx: FovCell, feature: str, rows: List[Row]) -> Tuple[List[str], Leaves]:
        sc_f: WindowScorer = self.scorer(feature)
        e: str = ctx.enc_of[feature]
        n_q: int = ctx.n_q
        n_pool: int = ctx.n_pool
        n_r: int = ctx.n_r
        n_d: int = ctx.n_d
        leaves: Leaves = {}
        source: str
        kind: str
        for source, kind in rows:
            if kind == 'scores':
                leaves[(source, kind)] = {'s_pos': np.full((1, n_q), np.nan, np.float32),
                                          's_soft': np.full((1, n_q, n_r, n_d), np.nan, np.float16),
                                          's_pool': np.full((1, n_q, n_pool), np.nan, np.float16),
                                          's_other_pos': np.full((1, n_q, n_q), np.nan, np.float16),
                                          's_other_soft': np.full((1, n_q, n_q, n_r * n_d), np.nan, np.float16)}
            else:   # 'turns'
                leaves[(source, kind)] = {'s_pos_wrong': np.full((1, n_q, 3), np.nan, np.float32),
                                          's_pool_wrong': np.full((1, n_q, 3, n_pool), np.nan, np.float16)}
        want: Set[Tuple[str, int]] = {(s, turn) for s, k in rows for turn in ((0,) if k == 'scores' else (1, 2, 3))}
        sh: Tuple[int, int]
        for sh in ctx.shapes:
            items: List[Tuple[int, str, int]] = [key for key, v in ctx.shape_of.items() if v == sh and (key[1], key[2]) in want]
            if not items:
                continue
            idx: np.ndarray = np.searchsorted(ctx.unique, ctx.keys_by_shape[sh])
            win_ok: np.ndarray = ctx.tile_ok[idx].all(axis=(1, 2))                               # numpy bool [n windows]
            grids: torch.Tensor = ctx.feats[e][torch.from_numpy(idx).to(ctx.feats[e].device)]
            with ctx.clock.time(STAGE_SCORE, feature):          # the windows' query-free part (embedded / normalised) once for the shape
                prepared: Any = sc_f.prepare(grids)
            qi: int
            s: str
            turn: int
            for qi, s, turn in items:
                q_grid: torch.Tensor = grids[n_pool + qi] if s == ID_SOURCE else ctx.qgrid[e][(qi, s, turn)]
                with ctx.clock.time(STAGE_SCORE, feature, 1):   # one query against every window, up to the scores on the host (the `.cpu()` synchronises the GPU)
                    sc: np.ndarray = sc_f.score(q_grid, prepared).float().cpu().numpy()
                with ctx.clock.time(STAGE_SCATTER, feature):
                    sc[~win_ok] = np.nan
                    if turn == 0:
                        a: Dict[str, np.ndarray] = leaves[(s, 'scores')]
                        a['s_pos'][0, qi] = sc[n_pool + qi]
                        a['s_soft'][0, qi] = sc[n_pool + n_q:].reshape(n_q, n_r, n_d)[qi]
                        a['s_pool'][0, qi] = sc[:n_pool]
                        a['s_other_pos'][0, qi] = sc[n_pool:n_pool + n_q]
                        a['s_other_soft'][0, qi] = sc[n_pool + n_q:].reshape(n_q, n_r * n_d)
                    else:
                        b: Dict[str, np.ndarray] = leaves[(s, 'turns')]
                        b['s_pos_wrong'][0, qi, turn - 1] = sc[n_pool + qi]
                        b['s_pool_wrong'][0, qi, turn - 1] = sc[:n_pool]
            del prepared, grids
        return [MEASURE], leaves
