'''The training state of a run between epochs, for EVERY trainer: what a trainer writes at the end of each epoch and `--resume auto` reads back. Only the access
to the state is here (the file, the comparison with the run that reads it, the optimiser's and the generators' restore); what a trainer keeps in it and what it does
with it is the trainer's. The ONE owner of this: a trainer imports it, and copies none of it.

WHAT A TRAINER PROVIDES to use it:
    1. a state class: a dataclass that extends `RunCore` with its own fields (its models', optimisers' and schedules' `state_dict`s, its statistics, its best
       epoch) and is written with `save` and read with `load(path, kind)`; its path is `state_file(<its weights file name, which = resume>)`;
    2. the ARCHITECTURE: `{model name: state_dict}` of the models it builds now and of the ones the state holds -- the parameter names and shapes in them are what
       `compare_run` calls the architecture (the trainer decides which models count; whatever else it keeps is a setting, not an architecture);
    3. its flags as a plain dict (`args`; `seed` among them if it has one) and a `code` string naming what the run is;
    4. after `compare_run` it loads the models and its own extra state, calls `restore_optimizer` for each optimiser and its schedule (`report.warn` of what it
       returns), puts the generators back with `restore_rng` when `report.keep_rng`, prints `report.lines(...)`, and writes `how=report.kind` (`fresh` when it
       did not resume) into the states it saves next.

    <out>/state/<Family>/<weights file name, which = resume>      (not in `weights/`: no arm reads it; not a cache; written to a temporary name and moved over the old file)

A FRESH RUN NEVER WRITES OVER WEIGHTS (`resume_or_refuse`): when any of the files it would write is in its own output folder, it stops (`WeightsTaken`, code 2).

WHAT A STATE IS ACCEPTED FOR. Whenever the MODEL ARCHITECTURE is the same: the same models, each with the same parameter names and shapes (`compare_run`).
That is the only error. Every other difference -- the losses, the negatives, the masks, the seed, the number of processes, the batch, the learning rate,
the epochs, the data lists, the code of the run -- is a WARNING listing `old -> new`, and the run goes on under the NEW settings, as a fine-tune of the
saved models: the models and every auxiliary state are loaded; the optimiser and the schedule are loaded only when their parameter groups are the same
(the saved position in the schedule is kept, the learning rate, weight decay and length are the new ones), else they start fresh; the random
generators are put back only when the number of processes and the seed are the same, else they are the new run's own. A run in which nothing differs is a
pure resume. The report says which it was (`ResumeReport.kind`), and the state the run writes next says so too (`RunCore.how`).
'''
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar

import numpy as np
import torch

#: the flags that are not a setting of the run (where the processes run, what is logged, how it is continued): never reported as a difference
IGNORED: Tuple[str, ...] = ('resume', 'rank', 'world', 'device', 'wandb_mode', 'dry_run', 'written')

#: what a state written before `how` was kept says of how its run began
UNKNOWN_HOW: str = 'unknown'


@dataclass
class RunCore:
    '''What every trainer's state has: `epoch_done` the epochs finished (1..epochs); `rng` a `rng_state` for each process (rank order); `world`, `code`
    and `args` what the run was; `wandb_id` the logging run to go on with (None: none); `how` how the run that wrote it began: `fresh`, `resume` (a pure
    resume) or `fine-tune` (a state taken with differences, `ResumeReport`).'''
    epoch_done: int
    rng: List[Dict[str, Any]]
    world: int
    code: str
    args: Dict[str, Any]
    wandb_id: Optional[str]
    how: str


S = TypeVar('S', bound=RunCore)


def state_file(weights_file: str) -> str:
    '''`<out>/weights/<Family>/<name>` -> `<out>/state/<Family>/<name>`.'''
    family_dir: str = os.path.dirname(weights_file)
    out: str = os.path.dirname(os.path.dirname(family_dir))
    return os.path.join(out, 'state', os.path.basename(family_dir), os.path.basename(weights_file))


class WeightsTaken(SystemExit):
    '''A fresh run whose own weights files are there already: exit code 2, the message names them and the ways out.'''

    def __init__(self, taken: Sequence[str]) -> None:
        super().__init__(2)
        self.taken: Tuple[str, ...] = tuple(taken)

    def __str__(self) -> str:
        return ('weights this run would write are there already:\n' + ''.join(f'  {path}\n' for path in self.taken)
                + 'use --tag <t>, another --out (an Exp job name), or move the old files away yourself')


def refuse_taken(outputs: Sequence[str]) -> None:
    '''Refuse when any of a run's own output files exists. Only the run's own output folder is looked at (copies in other Exp folders and in
    model_weights are not this run's; a same-name clash there is caught by the move plan).'''
    taken: List[str] = [path for path in outputs if os.path.exists(path)]
    if taken:
        refusal: WeightsTaken = WeightsTaken(taken)
        print(refusal, file=sys.stderr, flush=True)      # an uncaught SystemExit(2) says nothing of its own
        raise refusal


def resume_or_refuse(epochs_done: Optional[int], epochs: int, outputs: Sequence[str]) -> bool:
    '''True: resume (a saved state that is not finished; `epochs_done` None = no state is read). Otherwise a fresh start: refuse_taken(outputs), False.'''
    if epochs_done is not None and epochs_done < epochs:
        return True
    refuse_taken(outputs)
    return False


def save(path: str, state: RunCore) -> None:
    '''Write `state` to `path` (a temporary name first, then moved over it, so a reader never sees half a file).'''
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({f.name: getattr(state, f.name) for f in fields(state)}, path + '.tmp')
    os.replace(path + '.tmp', path)


def load(path: str, kind: Type[S]) -> S:
    '''The state at `path` as a `kind`, every tensor on the host. A file written before `how` was kept gets `UNKNOWN_HOW`.'''
    raw: Dict[str, Any] = torch.load(path, map_location='cpu')
    raw.setdefault('how', UNKNOWN_HOW)
    return kind(**raw)


@dataclass
class ResumeReport:
    '''What taking a state meant: `kind` is `resume` (nothing differs) or `fine-tune`; `warnings` each difference as `name: old -> new`; `keep_rng` whether the
    saved random generators are put back (the same processes and seed).'''
    kind: str
    warnings: List[str]
    keep_rng: bool

    def warn(self, text: str) -> None:
        '''One more difference found after the comparison (the optimiser could not be taken): the run is a fine-tune.'''
        self.warnings.append(text)
        self.kind = 'fine-tune'

    def lines(self, where: str, first_epoch: int, epochs: int) -> List[str]:
        '''The log: one line saying what it is, then a WARNING line for each difference.'''
        head: str = (f'resume     : {where}: a pure resume, {first_epoch} epochs are done, continuing at epoch {first_epoch + 1}/{epochs}'
                     if self.kind == 'resume' else
                     f'resume     : {where}: a FINE-TUNE of the saved models (the architecture is the same, {len(self.warnings)} setting(s) differ and the NEW '
                     f'ones are used), {first_epoch} epochs are done, continuing at epoch {first_epoch + 1}/{epochs}')
        return [head] + [f'resume     : WARNING {w}' for w in self.warnings]


def shapes_of(state: Mapping[str, Any]) -> Dict[str, Tuple[int, ...]]:
    '''`{name: shape}` of the tensors of a `state_dict`.'''
    return {k: tuple(v.shape) for k, v in state.items() if isinstance(v, torch.Tensor)}


def compare_run(saved: RunCore, world: int, code: str, args: Dict[str, Any], saved_models: Mapping[str, Mapping[str, Any]],
                now_models: Mapping[str, Mapping[str, Any]]) -> ResumeReport:
    '''Take stock of reading `saved` into this run. `saved_models` / `now_models` are the `state_dict`s of the models of the saved run and of this one, by name.
    Raises ValueError, listing each difference as `old -> new`, when the architecture differs (a model that is not in both, a parameter that is not in
    both, a shape that is not the same): the only refusal. Anything else is in the returned report's `warnings`.'''
    errors: List[str] = []
    for name in sorted(set(saved_models) | set(now_models)):
        if name not in now_models or name not in saved_models:
            errors.append(f'model {name}: {"saved" if name in saved_models else "not saved"} -> {"in this run" if name in now_models else "not in this run"}')
            continue
        before: Dict[str, Tuple[int, ...]] = shapes_of(saved_models[name])
        now: Dict[str, Tuple[int, ...]] = shapes_of(now_models[name])
        for key in sorted(set(before) | set(now)):
            if before.get(key) != now.get(key):
                errors.append(f'{name}.{key}: {before.get(key, "<not there>")} -> {now.get(key, "<not there>")}')
    if errors:
        raise ValueError('the saved state is of another model architecture; it differs in: ' + '; '.join(errors)
                         + '. Everything else would only have been a warning; to start from nothing use --resume off.')
    missing: str = '<not there>'
    warnings: List[str] = []
    if saved.world != world:
        warnings.append(f'world (processes): {saved.world} -> {world}')
    if saved.code != code:
        warnings.append(f'code: {saved.code!r} -> {code!r}')
    for key in sorted(set(saved.args) | set(args)):
        if key in IGNORED:
            continue
        before_v: Any = saved.args.get(key, missing)
        now_v: Any = args.get(key, missing)
        if before_v != now_v:
            warnings.append(f'{key}: {before_v!r} -> {now_v!r}')
    keep_rng: bool = saved.world == world and len(saved.rng) == world and saved.args.get('seed') == args.get('seed')
    if not keep_rng:
        warnings.append(f'random generators: not put back (processes {saved.world} -> {world}, seed {saved.args.get("seed")!r} -> {args.get("seed")!r}); '
                        'this run\'s own are used')
    return ResumeReport(kind='resume' if not warnings else 'fine-tune', warnings=warnings, keep_rng=keep_rng)


def restore_optimizer(opt: torch.optim.Optimizer, sched: Any, opt_state: Mapping[str, Any], sched_state: Mapping[str, Any]) -> Optional[str]:
    '''Put the saved optimiser and schedule into `opt` and `sched` -- built from the NEW settings -- when their parameter groups are the same (the same number of
    groups, the same number of parameters in each). The moments and the position in the schedule are the saved ones; every setting of a group (learning rate,
    weight decay, ...) and of the schedule (length, base rates) stays the new one, and the learning rate is the schedule's at the saved position. Returns None when
    taken, else why not (both stay as they are: fresh).'''
    now_sizes: List[int] = [len(g['params']) for g in opt.param_groups]
    saved_sizes: List[int] = [len(g['params']) for g in opt_state['param_groups']]
    if now_sizes != saved_sizes:
        return f'optimizer and schedule: parameter groups {saved_sizes} -> {now_sizes}; they start fresh'
    settings: List[Dict[str, Any]] = [{k: v for k, v in g.items() if k != 'params'} for g in opt.param_groups]
    new_sched: Dict[str, Any] = dict(sched.state_dict())
    opt.load_state_dict(dict(opt_state))
    for group, keep in zip(opt.param_groups, settings):
        group.update(keep)
    sched.load_state_dict({**new_sched, 'last_epoch': sched_state['last_epoch'], '_step_count': sched_state.get('_step_count', new_sched.get('_step_count', 0))})
    closed: Any = getattr(sched, '_get_closed_form_lr', None)
    if closed is not None and settings != [{k: v for k, v in g.items() if k != 'params'} for g in opt_state['param_groups']]:
        for group, lr in zip(opt.param_groups, closed()):
            group['lr'] = lr
        sched._last_lr = [g['lr'] for g in opt.param_groups]
    return None


def rng_state(rng: np.random.Generator, device: torch.device) -> Dict[str, Any]:
    '''This process's random generators: the numpy one of the trainer, torch's and, on a GPU, the device's.'''
    return {'numpy': rng.bit_generator.state, 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(rng: np.random.Generator, state: Dict[str, Any], device: torch.device) -> None:
    '''Put the generators back as `rng_state` found them.'''
    rng.bit_generator.state = state['numpy']
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)
