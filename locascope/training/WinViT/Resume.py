'''The training state of a WinViT run between epochs: what `train.py` writes at the end of each epoch and `--resume auto` reads back. The access to a state is
`locascope.training.Resume`'s (the same for every trainer: the file, the architecture check, the warnings of a fine-tune, the optimiser's and the generators'
restore); what is WinViT's is the fields it keeps (the network, the optimiser, the scheduler, the best epoch) and the file's name.

    <out>/state/WinViT/<data>--<encoder>--<pooling>--vit-<code>--resume.pt      (not in `weights/`: no arm reads it; not a cache)
'''
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Dict

import torch

from locascope.core.weights import WINVIT
from locascope.training import Resume as shared
from locascope.training.Resume import IGNORED, ResumeReport, RunCore, compare_run, restore_optimizer, restore_rng, resume_or_refuse, rng_state, save, state_file
from locascope.training.WinEmbed import train as base

__all__ = ['IGNORED', 'ResumeReport', 'RunState', 'compare_run', 'load', 'restore_optimizer', 'restore_rng', 'resume_or_refuse', 'rng_state', 'save', 'state_path']


@dataclass
class RunState(RunCore):
    '''`RunCore` and `trainee`, `optimizer`, `scheduler` their `state_dict`s; `best` and `best_epoch` the
    simulated R@1 of the best epoch and which. `args` holds the flags of `WinEmbed.train` and of `train.parse_own`.'''
    trainee: Dict[str, torch.Tensor]
    optimizer: Dict[str, Any]
    scheduler: Dict[str, Any]
    best: float
    best_epoch: int


def state_path(args: argparse.Namespace, encoder: str, pooling: str, code: str) -> str:
    '''`<out>/state/WinViT/<data>--<encoder>--<pooling>--vit-<code>--resume.pt`: the name of the weights file of the run (`WinEmbed.train.weights_path`), in `state/`.'''
    return state_file(base.weights_path(args, WINVIT, encoder, pooling, f'vit-{code}', 'resume'))


def run_state(**saved: Any) -> RunState:
    '''The saved dict as a `RunState`: the one place a state is read. States written before the field was removed still carry `completions` (always empty); it is dropped here.'''
    saved.pop('completions', None)
    return RunState(**saved)


def load(path: str) -> RunState:
    '''The state at `path`, every tensor on the host.'''
    return shared.load(path, run_state)
