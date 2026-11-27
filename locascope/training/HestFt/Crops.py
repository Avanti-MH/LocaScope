'''The crop bank: a few hundred crops of the plane HEST reads, with their labels, read once into DRAM (precompute, do not repeat).

    bank: CropBank = build_bank(refs, labels_dir, cfg, n_per_slide)           # images [N, crop, crop, 3] uint8, labels [N, crop, crop]
    idx: np.ndarray = StainBalancedBatches(bank, cfg.batch, cfg.seed).indices(step)
    x, y, hest = bank.take(idx)

WHERE A CROP IS CENTRED is a strategy (`SAMPLERS`, named by the config): `added-edge-uniform` takes `mix[0]` of them on the cells the teacher
added to HEST, `mix[1]` on HEST's own edge, the rest uniformly over the scanned rectangle wherever the label is not ignored. A pool that is empty
gives its share to the uniform draw.

HOW IT IS READ is the deployed read: the level and rectangle of `plane_geometry` for each of `cfg.scales` (the user, 2026-11-23: ds 4, 8, 16; every scale
gets `n_per_slide` crops, the ds 4 labels pooled to it by `Labels.coarsen`) and the base recipe's limit_bounds, and
`SlideReader.read` at the level's ds with the level forced -- the call `PlaneSegmenter._segment_plane` makes -- so the pixels a crop holds are
the pixels the network sees at inference. A label plane that is not the shape of that plane is an error.
'''
from __future__ import annotations

import multiprocessing as mp
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from locascope.core.backbones.TissueSeg import PlaneGeometry, plane_geometry
from locascope.core.slides.ReadGeometry import ReadSpec
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.slides.SlideReader import SlideReader
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES
from locascope.training.HestFt.Config import HestFtConfig
from locascope.training.HestFt.Slides import SlideRef
from locascope.training.HestFt.Teacher import Labels, edge_band, labels_path, load_labels

Centre = Tuple[int, int]


def _flat_to_centres(flat: np.ndarray, cols: int) -> List[Centre]:
    return [(int(i // cols), int(i % cols)) for i in flat]


def added_edge_uniform(labels: Labels, n: int, mix: Tuple[float, float, float], band_px: int,
                       rng: np.random.Generator) -> List[Centre]:
    """`n` crop centres (row, col) on the plane: `mix[0]` on the added cells, `mix[1]` on HEST's edge, the rest uniform on cells whose label is not ignored."""
    rows, cols = labels.shape
    n_added: int = int(round(n * mix[0]))
    n_edge: int = int(round(n * mix[1]))
    out: List[Centre] = []
    added: np.ndarray = np.flatnonzero(labels.added)
    if len(added) and n_added:
        out += _flat_to_centres(rng.choice(added, size=n_added, replace=len(added) < n_added), cols)
    else:
        n_added = 0
    edge: np.ndarray = np.flatnonzero(edge_band(labels.hest, band_px))
    if len(edge) and n_edge:
        out += _flat_to_centres(rng.choice(edge, size=n_edge, replace=len(edge) < n_edge), cols)
    else:
        n_edge = 0
    n_uniform: int = n - n_added - n_edge
    r: np.ndarray = rng.integers(0, rows, 20 * n_uniform + 20)
    c: np.ndarray = rng.integers(0, cols, 20 * n_uniform + 20)
    usable: np.ndarray = ~labels.ignore[r, c]
    if int(usable.sum()) < n_uniform:
        raise ValueError(f'only {int(usable.sum())} of {len(r)} uniform draws are on cells that are not ignored; {n_uniform} are needed')
    out += list(zip(r[usable][:n_uniform].tolist(), c[usable][:n_uniform].tolist()))
    return out


#: name -> `(labels, n, mix, band_px, rng) -> centres` (the name is `HestFtConfig.sampler`)
SAMPLERS: Dict[str, Callable[[Labels, int, Tuple[float, float, float], int, np.random.Generator], List[Centre]]] = {
    'added-edge-uniform': added_edge_uniform,
}


def read_crop(reader: SlideReader, g: PlaneGeometry, y0: int, x0: int, crop: int) -> np.ndarray:
    """uint8 [crop, crop, 3]: the window (y0, x0) of the plane `g`, read as `PlaneSegmenter._segment_plane` reads a rect of it."""
    ox, oy = g.origin
    img: np.ndarray | None = reader.read(ox + int(round(x0 * g.level_ds)), oy + int(round(y0 * g.level_ds)),
                                         ReadSpec(crop, crop), g.level_ds, level=g.level)
    if img is None:
        raise RuntimeError(f'the crop at ({y0}, {x0}) of size {crop} runs off the slide')
    return img


def label_factor(level_ds: float, label_ds: float) -> int:
    """The whole number of label cells a cell of the plane READ spans: `level_ds / label_ds` (4 -> 1, 8 -> 2, 16 -> 4), `level_ds` being the
    level `plane_geometry` actually picks (the nearest one: a slide without a ds 8 level reads ds 4, as deployment does). Not within 1 % of a
    whole number is an error."""
    f: int = int(round(level_ds / label_ds))
    if f < 1 or abs(f * label_ds - level_ds) > 0.01 * f * label_ds:
        raise ValueError(f'the level ds {level_ds} is not a whole multiple (within 1 %) of the labels\' ds {label_ds}')
    return f


def crops_of_slide(wsi: Any, labels: Labels, cfg: HestFtConfig, n: int, name: str
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(images, labels, hest, scale, level_ds)` of `n` crops of one slide at EACH of `cfg.scales` (scale-major): [N, crop, crop, 3] uint8,
    [N, crop, crop] uint8, [N, crop, crop] bool, [N] float64 (the ds asked for), [N] float64 (the level ds actually read), N = n * len(scales).
    A scale reads the plane of `plane_geometry` at that ds -- the nearest level, so a slide without it gives crops at the level it has, exactly
    as deployment -- with the ds 4 labels pooled by the factor of that level (`Labels.coarsen`)."""
    seg = MASK_RECIPES[cfg.base_recipe].seg
    rng: np.random.Generator = np.random.default_rng([cfg.seed, zlib.crc32(name.encode())])
    reader: SlideReader = SlideReader(wsi)
    images: List[np.ndarray] = []
    labs: List[np.ndarray] = []
    hests: List[np.ndarray] = []
    scales: List[float] = []
    levels: List[float] = []
    for scale in cfg.scales:
        g: PlaneGeometry = plane_geometry(wsi, scale, seg.limit_bounds)
        lab_s: Labels = labels.coarsen(label_factor(g.level_ds, seg.ds)).fit_to(tuple(g.shape))      # one cell off at most (non-integer level ds)
        if lab_s.shape != tuple(g.shape) or tuple(lab_s.origin) != tuple(g.origin):
            raise ValueError(f'{name}: at ds {scale} (level ds {g.level_ds}) the labels are {lab_s.shape} at {lab_s.origin}, '
                             f'the plane {tuple(g.shape)} at {g.origin}')
        rows, cols = g.shape
        if rows < cfg.crop or cols < cfg.crop:
            raise ValueError(f'{name}: the plane at ds {scale} is {rows} x {cols}, smaller than a crop of {cfg.crop}')
        centres: List[Centre] = SAMPLERS[cfg.sampler](lab_s, n, cfg.sampler_mix, cfg.band_px, rng)
        for r, c in centres:
            y0: int = min(max(r - cfg.crop // 2, 0), rows - cfg.crop)
            x0: int = min(max(c - cfg.crop // 2, 0), cols - cfg.crop)
            images.append(read_crop(reader, g, y0, x0, cfg.crop))
            labs.append(lab_s.lab_of(y0, y0 + cfg.crop, x0, x0 + cfg.crop))
            hests.append(lab_s.hest[y0:y0 + cfg.crop, x0:x0 + cfg.crop].copy())
            scales.append(float(scale))
            levels.append(float(g.level_ds))
    return np.stack(images), np.stack(labs), np.stack(hests), np.array(scales, np.float64), np.array(levels, np.float64)


def _worker(ref: SlideRef, cfg: HestFtConfig, labels_dir: str, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels: Labels = load_labels(labels_path(labels_dir, ref))
    with SafeSlide(ref.path) as wsi:
        return crops_of_slide(wsi, labels, cfg, n, ref.stem)


@dataclass
class CropBank:
    """The crops, in DRAM. `slide` indexes `names`; `stain` is 0 Ki67, 1 HE (Slides.STAINS), used to balance and to report, never as an input; `scale` is the ds asked for, `level_ds` the level actually read (they differ on a slide without that level)."""
    images: np.ndarray
    labels: np.ndarray
    hest: np.ndarray
    slide: np.ndarray
    stain: np.ndarray
    scale: np.ndarray
    level_ds: np.ndarray
    names: List[str]

    def __len__(self) -> int:
        return len(self.images)

    def take(self, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.images[idx], self.labels[idx], self.hest[idx]


class StainBalancedBatches:
    """Which crops a step takes: half of each stain, drawn with replacement by a generator seeded with (seed, step) -- the same batch for the same step."""

    def __init__(self, bank: CropBank, batch: int, seed: int) -> None:
        self.groups: List[np.ndarray] = [np.flatnonzero(bank.stain == s) for s in (0, 1)]
        if any(len(g) == 0 for g in self.groups):
            raise ValueError('a balanced batch needs crops of both stains')
        self.batch: int = batch
        self.seed: int = seed

    def indices(self, step: int) -> np.ndarray:
        rng: np.random.Generator = np.random.default_rng([self.seed, step])
        return np.concatenate([rng.choice(g, size=self.batch // 2, replace=True) for g in self.groups])


def build_bank(refs: List[SlideRef], labels_dir: str, cfg: HestFtConfig, n_per_slide: int) -> CropBank:
    """Read `n_per_slide` crops of every slide at each scale, `cfg.workers` processes at a time (spawned), into one bank."""
    workers: int = max(1, min(cfg.workers, len(refs)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(_worker, ref, cfg, labels_dir, n_per_slide) for ref in refs]
        parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [f.result() for f in futures]
    for s in cfg.scales:                                          # a slide without the level of a scale reads the nearest one: say how many
        fell: int = sum(1 for p in parts if (np.abs(p[4][p[3] == s] - s) > 0.01 * s).any())
        print(f'  scale ds {s:g}: {fell} of {len(parts)} slides read another level', flush=True)
    return CropBank(images=np.concatenate([p[0] for p in parts]), labels=np.concatenate([p[1] for p in parts]),
                    hest=np.concatenate([p[2] for p in parts]),
                    slide=np.concatenate([np.full(len(p[0]), i, np.int64) for i, p in enumerate(parts)]),
                    stain=np.concatenate([np.full(len(p[0]), ref.stain_index, np.int64) for ref, p in zip(refs, parts)]),
                    scale=np.concatenate([p[3] for p in parts]), level_ds=np.concatenate([p[4] for p in parts]),
                    names=[ref.stem for ref in refs])
