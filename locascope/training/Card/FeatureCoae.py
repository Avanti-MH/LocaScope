"""The CoAE feature provider: `coae:<run directory>[@e<k>]:<usage>`, the cosine of the unit vectors of usage `usage` (`coae_usages`:
`ArmSpec.COAE_PARTS` and the card-only `cofig_desc`, `fm_head_cofig_desc`) of the run's last checkpoint (`CoaeConfig.last_checkpoint`), or of its
epoch `k` (`weights/epoch<k>.pt`). The runs that read ONE FM share it (`CoaeGroup`): a batch goes through the FM once however many networks read it.
The heavy CoAE modules are imported where they are used, so that importing the card package does not load the training code."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from locascope.core.config.ConfigIdentity import file_fingerprint, versions_of
from locascope.paths import RESULT_DIR
from locascope.training.Card.Contract import FeatureIdentity
from locascope.training.Card.Features import CARD_SHORT, CARD_USAGES, FEATURES, Memo
from locascope.training.Card.Registry import register

COAE_RUNS: Path = Path(RESULT_DIR) / 'CoaeTrain'                                    # <dir>/weights/<checkpoint>.pt: a CoAE run's checkpoint
COAE_BATCH: int = 256                                                               # tiles a CoaeNet step


@dataclass
class CoaeRun:
    """One CoaeTrain checkpoint (the last, or an epoch's), loaded. `dirname` is the run's key: the run directory, `@e<k>` after it for an epoch."""
    dirname: str
    path: Path
    fingerprint: str              # `file_fingerprint(path)`: the checkpoint's content
    net: Any                      # CoaeNet, eval; its `fm` is its group's
    cfg: Any                      # CoaeConfig
    scale: Any                    # ChannelScale


def cofig_descriptor(o: Any, run: CoaeRun) -> torch.Tensor:
    """The place descriptor read from the DECODER's Co-figure, in the linear head's units: float32 [B, M c c] (M = n_moments = 29, c = head.pool_cells).
    x = cofig_point(o.cofig) [B, N, t, t], raw units, a cell = field_px / t px (224 / 28 = 8);
    f = [x, second_moments(x)] [B, M, t, t];
    the box of CoFigure.place_moments, in cells: pad = round(cfg.data.dilate_px / cell px) (64 / 8 = 8), 2 pad + 1 cells a side, CUT at the field's
    edge (the mean over the cells inside); then the c x c cells (t / c = 7 decoder cells a side); then (. - pool_mu) / pool_sd, as `head`.
    Three differences from the target (place_moments on the pixels), none of them tuned:
      the box is cut at the edge of the FM's field: the decoder gives nothing outside it, the target's box reaches dilate_px beyond;
      the second moments are products of 8 px cell MEANS of an MSE-trained prediction, not of pixels: lower than the target's;
      the box is 17 cells = 136 px, the target's 129 px."""
    from locascope.training.CoAE.CoFigure import second_moments
    from locascope.training.CoAE.Losses import cofig_point
    cfg: Any = run.cfg
    net: Any = run.net
    x: torch.Tensor = cofig_point(o.cofig.float(), cfg.cofig, run.scale, cfg.head.output)
    f: torch.Tensor = torch.cat([x, second_moments(x, cfg.cofig)], 1)
    t: int = int(f.shape[-1])
    c: int = int(cfg.head.pool_cells)
    if t % c:
        raise ValueError(f'the decoder\'s {t} x {t} cells do not divide into {c} x {c} pool cells')
    pad: int = int(round(cfg.data.dilate_px * t / net.field_px))
    if pad > 0:
        f = TF.avg_pool2d(f, 2 * pad + 1, stride=1, padding=pad, count_include_pad=False)
    d: torch.Tensor = TF.avg_pool2d(f, t // c)
    return ((d - net.pool_mu.view(1, -1, 1, 1)) / net.pool_sd.view(1, -1, 1, 1)).flatten(1)


def coae_parts(o: Any, run: CoaeRun) -> Dict[str, torch.Tensor]:
    """Validate.tile_parts and the part that lives here only: 'cofig_desc'."""
    from locascope.training.CoAE.Validate import tile_parts
    parts: Dict[str, torch.Tensor] = tile_parts(o, run.net, run.scale)
    parts['cofig_desc'] = cofig_descriptor(o, run)
    return parts


def coae_usages() -> Dict[str, Tuple[str, ...]]:
    """ArmSpec.COAE_PARTS and the usages that live here only."""
    from locascope.core.stage2_retrieval.ArmSpec import COAE_PARTS
    return {**COAE_PARTS, 'cofig_desc': ('cofig_desc',), 'fm_head_cofig_desc': ('cls_fm', 'head', 'cofig_desc')}


class CoaeGroup:
    """The CoAE networks of this process that read ONE FM (equal FmConfig, no LoRA). They hold the same FmTokens object, whose forward is a
    `Memo` on the batch: a batch goes through the FM once however many networks read it. `cand` / `many`: every run's parts of a
    tile set (`coae_parts`), made once however many usages and runs ask."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        self.fm: Optional[Any] = None                       # the first run's FmTokens
        self.runs: Dict[str, CoaeRun] = {}
        self.seconds: Dict[str, float] = {'fm': 0.0}        # 'fm' and a run's key -> seconds (cuda synchronised at each boundary)
        self.diag: List[str] = []                           # the runs that print the cofig_desc diagnostic of each candidate set
        self.cand: Memo = Memo(self._cand)
        self.many: Memo = Memo(self._parts)                 # the parts of a chunk of queries (`score_many`): one forward however many usages ask

    @property
    def label(self) -> str:
        """The group's name in a log or run.json: its first run."""
        return next(iter(self.runs))

    def add(self, run: CoaeRun) -> None:
        if self.fm is None:
            self.fm = run.net.fm
            self.fm.forward = Memo(self.fm.forward)         # an instance attribute: Module.__call__ finds it before the class's forward
        else:
            side: int = int(run.cfg.cofig.tile)
            x: torch.Tensor = torch.randint(0, 256, (8, side, side, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)).to(self.device)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                own: torch.Tensor = run.net.fm(x)[1]        # its own FM's CLS, BEFORE the swap
                held: torch.Tensor = self.fm(x)[1]
            if float((own - held).abs().max()) > 1e-3 * float(held.abs().max()):
                raise ValueError(f'{run.dirname}: its FM differs from the group\'s (same FmConfig): the FM cannot be shared')
            run.net.fm = self.fm                            # the run's own copy is freed
        self.runs[run.dirname] = run
        self.seconds[run.dirname] = 0.0

    @torch.no_grad()
    def outs(self, t: torch.Tensor) -> List[Tuple[CoaeRun, Any]]:
        """t uint8 [b, T, T, 3] on the device -> (run, its CoaeOut) for every run. The FM is called first, alone (timed); each net(t) then finds
        the memo (the same tensor object) and runs only its own modules."""
        out: List[Tuple[CoaeRun, Any]] = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            t0: float = time.time()
            self.fm(t)
            torch.cuda.synchronize()
            self.seconds['fm'] += time.time() - t0
            run: CoaeRun
            for run in self.runs.values():
                t0 = time.time()
                o: Any = run.net(t)
                torch.cuda.synchronize()
                self.seconds[run.dirname] += time.time() - t0
                out.append((run, o))
        return out

    def _parts(self, tiles: np.ndarray) -> Dict[str, Dict[str, torch.Tensor]]:
        """uint8 [N, T, T, 3] -> run key -> part -> float32 [N, d] (`coae_parts`), COAE_BATCH tiles a step."""
        run: CoaeRun
        for run in self.runs.values():
            side: int = int(run.cfg.cofig.tile)
            if tiles.ndim != 4 or tuple(tiles.shape[1:]) != (side, side, 3):
                raise ValueError(f'the CoAE network {run.dirname} takes tiles [N, {side}, {side}, 3], got {tuple(tiles.shape)}')
        arr: torch.Tensor = torch.from_numpy(np.ascontiguousarray(tiles))
        chunks: Dict[str, List[Dict[str, torch.Tensor]]] = {d: [] for d in self.runs}
        s: int
        o: Any
        for s in range(0, len(arr), COAE_BATCH):
            for run, o in self.outs(arr[s:s + COAE_BATCH].to(self.device)):
                chunks[run.dirname].append(coae_parts(o, run))               # tile_parts + 'cofig_desc'
        return {d: {k: torch.cat([c[k] for c in cs]) for k in cs[0]} for d, cs in chunks.items()}

    def _cand(self, tiles: np.ndarray) -> Dict[str, Dict[str, torch.Tensor]]:
        """`_parts` of a candidate set, and a line a run that reads cofig_desc: the channel means of the descriptor (in pool_sd units; a big
        second-moment value = the decoder's second moments are a common offset below the target's: it lifts every cosine and shrinks the spread)."""
        from locascope.training.CoAE.CoFigure import n_channels, n_moments
        parts: Dict[str, Dict[str, torch.Tensor]] = self._parts(tiles)
        d: str
        for d in self.diag:
            cfg: Any = self.runs[d].cfg
            desc: torch.Tensor = parts[d]['cofig_desc']
            n_first: int = n_channels(cfg.cofig)
            mean: torch.Tensor = desc.reshape(len(desc), n_moments(cfg.cofig), -1).mean(dim=(0, 2)).abs()
            print(f'cofig_desc {d}: {len(desc)} tiles, |channel mean| max over the {n_first} first-moment channels {float(mean[:n_first].max()):.3f}, '
                  f'over the {len(mean) - n_first} second-moment channels {float(mean[n_first:].max()):.3f} (pool_sd units)', flush=True)
        return parts


COAE_GROUPS: Dict[Tuple[str, str], CoaeGroup] = {}


def run_key(dirname: str, epoch: Optional[int]) -> str:
    """The key of a run: its directory, `@e<k>` after it for epoch k (no epoch: the last checkpoint, the key the file name has always had)."""
    return dirname if epoch is None else f'{dirname}@e{epoch}'


def checkpoint_path(dirname: str, epoch: Optional[int]) -> Path:
    """The checkpoint of run `dirname`: its last (`CoaeConfig.last_checkpoint`), or epoch `epoch`'s."""
    from locascope.training.CoAE.Config import config_of_dir
    return COAE_RUNS / dirname / 'weights' / (config_of_dir(dirname).last_checkpoint if epoch is None else f'epoch{epoch}.pt')


def parse_coae(arg: str) -> Tuple[str, Optional[int], str]:
    """`(run directory, epoch, usage)` of `<run directory>[@e<k>]:<usage>`; no epoch: the last checkpoint."""
    run_part: str
    usage: str
    run_part, _, usage = arg.rpartition(':')
    dirname: str
    at: str
    tail: str
    dirname, at, tail = run_part.rpartition('@e')
    epoch: Optional[int] = int(tail) if at and tail.isdigit() else None
    if epoch is None:
        dirname = run_part
    return dirname, epoch, usage


def coae_run(dirname: str, epoch: Optional[int], device: torch.device) -> Tuple[CoaeGroup, CoaeRun]:
    """The run `dirname` (its last checkpoint, or epoch `epoch`), loaded once a process, in the group of its FM: key (repr(cfg.fm), its key if
    cfg.fm.lora else '') -- a LoRA run's FM is its own, so it is a group alone. The allow_tf32 check stays here."""
    from locascope.training.CoAE.Validate import coae_of_checkpoint
    key: str = run_key(dirname, epoch)
    g: CoaeGroup
    for g in COAE_GROUPS.values():
        if key in g.runs:
            return g, g.runs[key]
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('allow_tf32 is on: the cosines would keep 10 mantissa bits')
    path: Path = checkpoint_path(dirname, epoch)
    net: Any
    cfg: Any
    scale: Any
    net, cfg, scale = coae_of_checkpoint(str(path), device)
    gkey: Tuple[str, str] = (repr(cfg.fm), key if cfg.fm.lora else '')
    group: CoaeGroup = COAE_GROUPS.setdefault(gkey, CoaeGroup(device))
    run: CoaeRun = CoaeRun(key, path, file_fingerprint(path), net, cfg, scale)
    group.add(run)
    return group, run


def coae_seconds() -> Dict[str, Dict[str, float]]:
    """The seconds this process spent in each group's forwards: group label -> {'fm' | run key: seconds}."""
    return {g.label: dict(g.seconds) for g in COAE_GROUPS.values()}


@register(FEATURES, 'coae')
class CoaeFeature:
    """`coae:<run directory>[@e<k>]:<usage>`: the cosine of the unit vectors of usage `usage` (`coae_usages`) of the run's last checkpoint
    (`CoaeConfig.last_checkpoint`), or of its epoch k. Its file records the sources the run was trained on (`info['sims']`). Every `coae:` feature
    of the process is built before the first tile goes through, so a group is complete by then."""
    VERSION: ClassVar[int] = 1

    @staticmethod
    def parsed(arg: str) -> Tuple[str, Optional[int], str]:
        """`(run directory, epoch, usage)` of `arg`, the usage checked."""
        dirname: str
        epoch: Optional[int]
        usage: str
        dirname, epoch, usage = parse_coae(arg)
        usages: Dict[str, Tuple[str, ...]] = coae_usages()
        if usage not in usages:
            raise ValueError(f'coae:{arg}: no usage {usage!r}; they are {", ".join(usages)} (or {CARD_SHORT}: all of {", ".join(CARD_USAGES)})')
        return dirname, epoch, usage

    @classmethod
    def identity(cls, arg: str) -> FeatureIdentity:
        """The checkpoint's content (its file fingerprint) and the code's version; the checkpoint is not loaded."""
        dirname: str
        epoch: Optional[int]
        dirname, epoch, _ = cls.parsed(arg)
        return FeatureIdentity(file_fingerprint(checkpoint_path(dirname, epoch)), versions_of(cls))

    def __init__(self, arg: str, device: torch.device) -> None:
        from locascope.training.CoAE.Validate import unit_feature
        dirname: str
        epoch: Optional[int]
        usage: str
        dirname, epoch, usage = self.parsed(arg)
        usages: Dict[str, Tuple[str, ...]] = coae_usages()
        self.group: CoaeGroup
        self.run: CoaeRun
        self.group, self.run = coae_run(dirname, epoch, device)
        self.parts: Tuple[str, ...] = usages[usage]
        if 'cofig_desc' in self.parts and self.run.dirname not in self.group.diag:
            self.group.diag.append(self.run.dirname)
        self.dirname: str = self.run.dirname
        self.unit: Callable[..., torch.Tensor] = unit_feature
        self.name: str = f'coae:{arg}'
        self.measures: Tuple[str, ...] = (f'CoAE {self.dirname} {usage} cosine',)
        self.info: Dict[str, Any] = {'sims': list(self.run.cfg.data.sims), 'fingerprint': self.run.fingerprint}
        self.cand: Memo = Memo(self._unit)

    def _unit(self, cand: np.ndarray) -> torch.Tensor:
        return self.unit(self.group.cand(cand)[self.dirname], self.parts)

    def score_many(self, cand: np.ndarray, queries: np.ndarray) -> Dict[str, torch.Tensor]:
        q: torch.Tensor = self.unit(self.group.many(queries)[self.dirname], self.parts)
        return {self.measures[0]: q @ self.cand(cand).T}
