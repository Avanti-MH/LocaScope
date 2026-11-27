#!/usr/bin/env python3
"""Fine-tune HEST's DeepLabV3 on the teacher's labels (README of the idea: Config.py).

    python -u -m locascope.training.HestFt.train --recipe v1 --out result/ExpHestFt       # run directory result/ExpHestFt/hestft-<id>/
    python -u -m locascope.training.HestFt.train --recipe smoke --out result/SmokeHestFt

One job: labels of the training and validation slides (a file a slide, made once and read back after) -> the crop banks in DRAM -> training
(layer4 + classifier, every BatchNorm frozen, masked cross-entropy, bf16) -> every `eval_every` steps a checkpoint and the numbers on the validation
crops -> `best.pt` = the checkpoint of the lowest validation loss, the mean over the scales (no threshold, no gate) -> `best.pt` loaded again strictly, as a recipe would.
The user decides from the masks (evaluate.py, then the demo).

Writes under the run directory: labels/<slide>.safetensors, labels_report.tsv, metrics.tsv, ckpt_<step>.pt, best.pt.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from locascope.paths import job_result_dir
from locascope.training.HestFt.Augment import AUGMENTS
from locascope.training.HestFt.Config import RECIPES, HestFtConfig
from locascope.training.HestFt.Crops import CropBank, StainBalancedBatches, build_bank
from locascope.training.HestFt.Losses import MaskedCE
from locascope.training.HestFt.Metrics import crop_stats, ratios, write_rows
from locascope.training.HestFt.Model import (freeze_for_training, load_hest, param_groups, save_checkpoint,
                                             set_training_mode, verify_checkpoint)
from locascope.training.HestFt.Slides import STAINS, SlideRef, select_slides
from locascope.training.HestFt.Teacher import build_labels


def run_dir_of(cfg: HestFtConfig, out_root: str) -> Path:
    """`<out_root>/hestft-<id>`: the one place a recipe's labels, checkpoints and tables live."""
    return Path(out_root) / f'hestft-{cfg.identity_id()}'


def to_input(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """uint8 [B, H, W, 3] -> the network's input, as `HestSegmenter.segment_batch` makes it (x / 255, ImageNet mean and std, channels_last)."""
    x: torch.Tensor = x_u8.permute(0, 3, 1, 2).float().div_(255.0)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def validate(model: torch.nn.Module, bank: CropBank, device: torch.device, mean: torch.Tensor, std: torch.Tensor,
             loss_fn: MaskedCE, batch: int = 16) -> Dict[str, float]:
    """The validation crops in fp32 (as deployed): the masked loss per scale (`val_loss_ds<ds>`) and `val_loss` = the mean of those, the number
    best.pt is picked by (the user, 2026-11-23: the mean over the scales), and per stain the recall on added cells, HEST retention and
    background false positives (all scales together)."""
    model.eval()
    scales: List[float] = sorted(set(bank.scale.tolist()))
    total: Dict[float, float] = dict.fromkeys(scales, 0.0)
    n_cells: Dict[float, float] = dict.fromkeys(scales, 0.0)
    counts: List[Dict[str, float]] = [dict.fromkeys(('added_cells', 'added_hit', 'hest_cells', 'hest_kept', 'bg_cells', 'bg_called'), 0.0) for _ in STAINS]
    for i in range(0, len(bank), batch):
        idx: np.ndarray = np.arange(i, min(len(bank), i + batch))
        xs, ys, hs = bank.take(idx)
        y: torch.Tensor = torch.from_numpy(ys).to(device)
        logits: torch.Tensor = model(to_input(torch.from_numpy(xs).to(device), mean, std))['out']
        for ds in scales:                                        # the loss of the crops of each scale, summed over its valid cells
            sel_s: torch.Tensor = torch.from_numpy(bank.scale[idx] == ds).to(device)
            if sel_s.any():
                valid: float = float((y[sel_s] != 255).sum())
                total[ds] += float(loss_fn(logits[sel_s], y[sel_s])) * valid
                n_cells[ds] += valid
        pred: np.ndarray = (logits.argmax(dim=1) == 1).cpu().numpy()
        for s in range(len(STAINS)):
            sel: np.ndarray = bank.stain[idx] == s
            if sel.any():
                for k, v in crop_stats(pred[sel], ys[sel], hs[sel]).items():
                    counts[s][k] += v
    per_scale: Dict[float, float] = {s: total[s] / max(n_cells[s], 1.0) for s in scales}
    out: Dict[str, float] = dict(val_loss=sum(per_scale.values()) / len(per_scale))
    out.update({f'val_loss_ds{s:g}': v for s, v in per_scale.items()})
    for s, stain in enumerate(STAINS):
        out.update({f'{k}_{stain}': v for k, v in ratios(counts[s]).items()})
    return out


def train(cfg: HestFtConfig, run: Path, train_bank: CropBank, val_bank: CropBank, device: torch.device) -> Path:
    """The training loop; returns the path of `best.pt`."""
    seg: Any = load_hest(cfg, device)
    model: torch.nn.Module = freeze_for_training(seg.model, cfg.train_parts)
    mean: torch.Tensor = seg._mean
    std: torch.Tensor = seg._std
    loss_fn: MaskedCE = MaskedCE(ignore_index=255)
    opt: torch.optim.Optimizer = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.weight_decay)

    def schedule(step: int) -> float:
        return min(1.0, (step + 1) / max(cfg.warmup, 1)) * 0.5 * (1.0 + math.cos(math.pi * min(step, cfg.iters) / cfg.iters))

    sched: torch.optim.lr_scheduler.LambdaLR = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=schedule)
    batches: StainBalancedBatches = StainBalancedBatches(train_bank, cfg.batch, cfg.seed)
    augment = AUGMENTS[cfg.augment]
    rng: np.random.Generator = np.random.default_rng([cfg.seed, 1])
    autocast = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if cfg.amp == 'bf16' else contextlib.nullcontext
    rows: List[Dict[str, Any]] = []
    best: Dict[str, Any] = dict(loss=float('inf'), path=None)

    def evaluate(step: int, train_loss: Optional[float]) -> None:
        m: Dict[str, float] = validate(model, val_bank, device, mean, std, loss_fn)
        row: Dict[str, Any] = dict(step=step, train_loss=train_loss if train_loss is not None else float('nan'), **m)
        if step > 0:
            path: Path = run / f'ckpt_{step}.pt'
            save_checkpoint(model, path)
            if m['val_loss'] < best['loss']:
                best.update(loss=m['val_loss'], path=path)
        rows.append(row)
        write_rows(rows, str(run / 'metrics.tsv'))
        print('  [eval] ' + '  '.join(f'{k} {v:.4g}' for k, v in row.items()), flush=True)
        set_training_mode(model)

    evaluate(0, None)                                            # the published HEST on the validation crops: the row to read the others against
    t0: float = time.perf_counter()
    running: float = 0.0
    last_loss: float = float("nan")
    for step in range(cfg.iters):
        xs, ys, _ = train_bank.take(batches.indices(step))
        x: torch.Tensor = torch.from_numpy(xs).to(device, non_blocking=True)
        y: torch.Tensor = torch.from_numpy(ys).to(device, non_blocking=True)
        x, y = augment(x, y, rng)
        with autocast():
            logits: torch.Tensor = model(to_input(x, mean, std))['out']
        loss: torch.Tensor = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += float(loss)
        if (step + 1) % 50 == 0:
            print(f'  step {step + 1}/{cfg.iters}  loss {running / 50:.4f}  lr {sched.get_last_lr()}  {time.perf_counter() - t0:.0f} s', flush=True)
            last_loss = running / 50
            running = 0.0
        if (step + 1) % cfg.eval_every == 0:
            evaluate(step + 1, last_loss)
    if best['path'] is None:
        raise RuntimeError('no checkpoint was saved: iters is below eval_every')
    best_path: Path = run / 'best.pt'
    shutil.copy2(best['path'], best_path)
    verify_checkpoint(best_path)
    print(f'  best.pt = {Path(best["path"]).name} (val_loss {best["loss"]:.4f}), loaded back strictly: ok', flush=True)
    return best_path


def main() -> int:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                                          allow_abbrev=False)
    ap.add_argument('--recipe', choices=sorted(RECIPES), default='v1', help='HestFt.Config.RECIPES')
    ap.add_argument('--out', default=None, help='result directory of the job; default result/<SLURM_JOB_NAME or HestFt>')
    args: argparse.Namespace = ap.parse_args()

    cfg: HestFtConfig = RECIPES[args.recipe]
    run: Path = run_dir_of(cfg, args.out or job_result_dir('HestFt'))
    run.mkdir(parents=True, exist_ok=True)
    train_refs: List[SlideRef] = select_slides(cfg, 'train')
    val_refs: List[SlideRef] = select_slides(cfg, 'val')
    print('======== the recipe of this run ========', flush=True)
    print(f'  recipe {args.recipe}   id {cfg.identity_id()}   run directory {run}', flush=True)
    print(f'  {cfg}', flush=True)
    print(f'  train slides ({len(train_refs)}): {[r.stem for r in train_refs]}', flush=True)
    print(f'  val slides ({len(val_refs)}): {[r.stem for r in val_refs]}', flush=True)
    print('========================================', flush=True)

    labels_dir: str = str(run / 'labels')
    reports: List[Dict[str, Any]] = build_labels(train_refs + val_refs, cfg, labels_dir)
    write_rows(reports, str(run / 'labels_report.tsv'))
    print(f'  labels: {len(reports)} slides, table {run / "labels_report.tsv"}', flush=True)
    train_bank: CropBank = build_bank(train_refs, labels_dir, cfg, cfg.crops_per_slide)
    val_bank: CropBank = build_bank(val_refs, labels_dir, cfg, cfg.val_crops_per_slide)
    print(f'  crops: train {len(train_bank)}, val {len(val_bank)}', flush=True)
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(cfg, run, train_bank, val_bank, device)
    return 0


if __name__ == '__main__':
    sys.exit(main())
