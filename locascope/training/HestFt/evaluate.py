#!/usr/bin/env python3
"""Make each checkpoint's masks on whole slides, the way they are deployed, and tabulate them against HEST, uni2_pca and the teacher.

    python -u -m locascope.training.HestFt.evaluate --recipe v1 --out result/ExpHestFt --ckpts best.pt --cache-job ExpHestFt
    python -u -m locascope.training.HestFt.evaluate --recipe v1 --out result/ExpHestFt --ckpts best.pt ckpt_8000.pt --datasets @pure-val

A checkpoint goes through `MaskMaker` of the base recipe with `model.weights` set to it -- the same segmenter, read and ds as the `hest` recipe -- and its
masks are cached in `result/cache/<cache-job>/` (a seg_id of their own: the weights' content is in it). A path is taken as given, a bare name is looked for in
the run directory. The slides are the recipe's fixed validation draw, or every slide of `--datasets`.

One table, one harness (Metrics.compare_masks): the checkpoints, the original HEST (`hest`), the stored uni2_pca (`uni2_pca`, nearest cell onto the ds 4 grid)
and the teacher's tissue (`teacher`) are rows of the same table, so they read against each other. No threshold, no verdict.
Each checkpoint is run at every scale of the recipe (`cfg.scales`, a mask of its own per ds); the three other arms are pooled from ds 4 to that scale
(Teacher.block_majority, Labels.coarsen). The table has a `ds` column (the ds asked for) and a `level_ds` column (the level read: a slide without that level reads the nearest one, as deployed, so its "ds 8" row is the ds 4 plane); read per scale.
Writes eval.tsv and eval_summary.txt in the run directory (rerun with other checkpoints: they are overwritten).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from locascope.core.backbones.TissueSeg import PlaneGeometry, plane_geometry
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.tiles.TissueMask import SlideMask
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker, TissueMaskConfig
from locascope.paths import job_name
from locascope.training.HestFt.Config import RECIPES, HestFtConfig
from locascope.training.HestFt.Crops import label_factor
from locascope.training.HestFt.Metrics import compare_masks, summarise, write_rows
from locascope.training.HestFt.Slides import SlideRef, select_slides, slides_of_datasets
from locascope.training.HestFt.Teacher import (Labels, block_majority, build_labels, fit_plane, cached_mask, extra_on_base_grid, labels_path,
                                               load_labels)
from locascope.training.HestFt.train import run_dir_of


def checkpoint_recipe(cfg: HestFtConfig, ckpt: Path, ds: float) -> TissueMaskConfig:
    """The base recipe with `model.weights` at `ckpt` and the plane read at `ds`: what `hest_ft` is, for a checkpoint that is not yet copied
    into model_weights (ds 4 = the recipe's own)."""
    base: TissueMaskConfig = MASK_RECIPES[cfg.base_recipe]
    seg = dataclasses.replace(base.seg, ds=ds, model=dataclasses.replace(base.seg.model, weights=str(ckpt)))
    return dataclasses.replace(base, seg=seg)


def main() -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                                          allow_abbrev=False)
    ap.add_argument('--recipe', choices=sorted(RECIPES), default='v1')
    ap.add_argument('--out', required=True, help='the result directory of the training job (the run directory is inside)')
    ap.add_argument('--ckpts', nargs='+', required=True, help='checkpoints: paths, or names in the run directory')
    ap.add_argument('--datasets', nargs='*', default=None, help='every slide of these AccessDatasets ids; default the recipe\'s validation draw')
    ap.add_argument('--cache-job', default=None, help='whose cache the checkpoints\' masks go to; default the job\'s own name')
    args: argparse.Namespace = ap.parse_args()

    cfg: HestFtConfig = RECIPES[args.recipe]
    run: Path = run_dir_of(cfg, args.out)
    cache_job: str = args.cache_job or job_name('HestFt')
    refs: List[SlideRef] = slides_of_datasets(args.datasets) if args.datasets else select_slides(cfg, 'val')
    ckpts: Dict[str, Path] = {}
    for c in args.ckpts:
        p: Path = Path(c) if Path(c).is_absolute() or Path(c).exists() else run / c
        if not p.exists():
            raise FileNotFoundError(f'no checkpoint {c!r} (looked for {p})')
        ckpts[p.stem] = p
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  recipe {args.recipe}  run {run}  cache job {cache_job}  device {device}\n  checkpoints {ckpts}\n  slides ({len(refs)}) {[r.stem for r in refs]}', flush=True)

    build_labels(refs, cfg, str(run / 'labels'))                    # read back when they exist; made for a slide that has none yet
    rows: List[Dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        makers: Dict[Tuple[str, float], MaskMaker] = {(name, ds): stack.enter_context(MaskMaker(checkpoint_recipe(cfg, p, ds), cache_job, device))
                                                      for name, p in ckpts.items() for ds in cfg.scales}
        for i, ref in enumerate(refs, 1):
            print(f'[{i}/{len(refs)}] {ref.stem}', flush=True)
            scale_arms: Dict[float, Dict[str, np.ndarray]] = {}
            level_of: Dict[float, float] = {}
            with SafeSlide(ref.path) as wsi:
                base: SlideMask = cached_mask(MASK_RECIPES[cfg.base_recipe], cfg.teacher_cache, wsi)
                stored: SlideMask = cached_mask(MASK_RECIPES[cfg.extra_recipe], cfg.teacher_cache, wsi)
                hest4: np.ndarray = np.asarray(base.mask)
                uni4: np.ndarray = extra_on_base_grid(np.asarray(stored.mask), base, stored)
                labels: Labels = load_labels(labels_path(str(run / 'labels'), ref))
                for ds in cfg.scales:                            # the ds 4 arms pooled to the scale; each checkpoint makes its own mask at it
                    geo: PlaneGeometry = plane_geometry(wsi, ds, MASK_RECIPES[cfg.base_recipe].seg.limit_bounds)   # the plane the mask reads (nearest level to ds)
                    level_ds: float = geo.level_ds
                    shape: Tuple[int, int] = tuple(geo.shape)
                    f: int = label_factor(level_ds, MASK_RECIPES[cfg.base_recipe].seg.ds)
                    arms: Dict[str, np.ndarray] = {'hest': fit_plane(block_majority(hest4, f), shape, False),     # pooled, fitted to the plane (one cell off at most)
                                                   'uni2_pca': fit_plane(block_majority(uni4, f), shape, False),
                                                   'teacher': labels.coarsen(f).fit_to(shape).tissue}
                    for name in ckpts:
                        mask: SlideMask = makers[(name, ds)].slide_mask(wsi)[0]
                        if mask.shape != arms['hest'].shape or tuple(mask.origin) != tuple(base.origin):
                            raise ValueError(f'{ref.stem}: {name} at ds {ds} is {mask.shape} at {mask.origin}, '
                                             f'HEST pooled {arms["hest"].shape} at {base.origin}')
                        arms[name] = np.asarray(mask.mask)
                    scale_arms[ds] = arms
                    level_of[ds] = level_ds
            for ds, arms in scale_arms.items():
                for arm, S in arms.items():
                    rows.append(dict(arm=arm, slide=ref.stem, stain=ref.stain, ds=ds, level_ds=level_of[ds],
                                     **compare_masks(S, arms['hest'], arms['uni2_pca'], arms['teacher'])))
    write_rows(rows, str(run / 'eval.tsv'))
    lines: List[str] = summarise(rows)
    (run / 'eval_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
