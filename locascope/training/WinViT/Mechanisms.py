'''The code of a trained WinViT: which mechanisms its run switched on, as abbreviations (`RankInfoNCE+SubJitter`, ...). No torch: the arm grammar
(`core/stage2_retrieval/ArmSpec.py`) reads the same table to validate `+vit<width>-<code>`.

ONE ordered table, `MECHANISMS`: abbreviation -> the mechanism and the test of the run's own settings (the flags of `train.py`'s `parse_own`) that says it is on.
A code is the abbreviations of the mechanisms that are on, in the table's order, joined by `JOINER`, so one set of settings has one code and a code names one
set. A mechanism that is off writes nothing. An abbreviation is ASCII letters only (no `-`, `+`, `:`, `@`, `_`;
so the arm grammar can split on them (it cuts at `::`, `:`, the first `+` and `@` only; the stage-2 label is made of letters and dashes).
The mechanisms whose code was deleted are `RETIRED`: their abbreviations still name weights on disk, so they are READ and never WRITTEN. The embedder of a trained
WinViT is `vit<width>-<code>` (`embedder_name`): the file name, the checkpoint's `extra['embedder']` and the arm's
`+operation` are that text. The table is documented in `training/NAMES.md` §3.5.
'''
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

#: the vector widths a trained WinViT is written for
WIDTHS: Tuple[int, ...] = (1024, 512)

#: the settings a code is read from (`MECHANISMS`' tests read these keys and no others)
SETTINGS: Tuple[str, ...] = ('losses', 'place')

#: abbreviations of which at most one is in a code (variants of one mechanism, all of them retired: `check_code` refuses two when it reads)
EXCLUSIVE: Tuple[Tuple[str, ...], ...] = (('RankInfoNCE', 'RankVCReg'), ('OvlMask', 'OvlGrade', 'OvlSoft'))


@dataclass(frozen=True)
class Mechanism:
    '''One thing a run may switch on: its full name (what the abbreviation stands for), and the test on the run's settings.'''
    name: str
    active: Callable[[Mapping[str, Any]], bool]


#: what an abbreviation is joined to the next by in a code. The arm grammar cuts an operation at the FIRST `+` of `<pooling>+<operation>` only, so a `+` inside
#: the operation is the operation's own.
JOINER: str = '+'

#: abbreviation -> mechanism, in the order the abbreviations are written. Add a mechanism by adding a row at the end of its group; the order of existing rows
#: never changes (a code written before would read differently).
MECHANISMS: Dict[str, Mechanism] = {
    'RankInfoNCE': Mechanism('Ranking InfoNCE', lambda s: 'rank' in s['losses']),
    'SubJitter': Mechanism('Sub-tile Jitter', lambda s: s['place'] == 'subtile'),
}


@dataclass(frozen=True)
class Retired:
    '''A mechanism whose code was deleted. Its abbreviation still names weights on disk, so a name that holds it is READ (`check_code(..., reading=True)`: the
    arm grammar, inference) and never WRITTEN (`embedder_name`, the trainer).'''
    name: str           # what the abbreviation stood for
    why: str            # one line: why it was retired
    after: str          # the abbreviation of `MECHANISMS` (or an earlier retired one) it follows in a code: its place in the order


#: abbreviation -> retired mechanism, in the order they are read (a row follows an abbreviation of `MECHANISMS` or of a row above it). THE one owner of the old
#: names; nothing else knows them. Add a row when a mechanism is deleted whose weights stay on disk. A mechanism deleted when no weights, result or cache ever
#: named it has no row.
RETIRED: Dict[str, Retired] = {
    'RankVCReg':  Retired('descriptor alignment + Variance-Covariance Regularization, Ranking InfoNCE without gradient', 'no gain (LocalizationReport §5), deleted', 'RankInfoNCE'),
    'SwDistill':  Retired('slidewin-score distillation', 'no gain (LocalizationReport §5), deleted', 'RankVCReg'),
    'CatInfoNCE': Retired('Cross-Attention Teacher, token InfoNCE', 'no gain (LocalizationReport §5), deleted', 'SwDistill'),
    'OA':         Retired('Overlap Attention (loss `attn`)', 'deleted with its code; replaced by OSA / OSAphs (`attn_support`)', 'CatInfoNCE'),
    'CVC':        Retired('Cross-View Completion (loss `recon`)', 'deleted with its code; replaced by CVCF (`recon_feat`), no gain', 'OA'),
    'ReconPyr':   Retired('Reconstruction Pyramid (`--recon-cells`)', 'deleted with CVC, which it extended', 'CVC'),
    'OSA':        Retired('Overlap-Support Attention (every head)', 'no gain (LocalizationReport §5), deleted', 'ReconPyr'),
    'CVCF':       Retired('Cross-View Completion of the tile Feature', 'no gain, deleted', 'OSA'),
    'SelfNeg':    Retired('Self-mined Negatives (the first windows of the network\'s own ranking of the level)', 'no gain, deleted', 'CVCF'),
    'SharedNeg':  Retired('Shared Negative pool (windows of the step\'s other FoVs\' pools)', 'no gain, deleted', 'SelfNeg'),
    'OvlMask':    Retired('Overlap Mask (a window overlapping the truth by more than `fn_overlap` of its area is left out of the softmax)', 'did not beat the near rule (441 against 465), deleted', 'SharedNeg'),
    'OvlGrade':   Retired('Overlap Grade (a window overlapping the truth is a graded soft target)', 'did not beat the near rule (450 against 465), deleted', 'OvlMask'),
    'OvlSoft':    Retired('Overlap Soft targets (soft = `soft_alpha` x overlap, zones `overlap_soft`)', 'replaced by OvlGrade: the target did not reach 1 at full overlap', 'OvlGrade'),
    'NegNoGrad':  Retired('Negatives without gradient (`--neg-nograd`)', 'harmful (420 against 465), deleted', 'SubJitter'),
}


def _reading_order() -> List[str]:
    '''The abbreviations of `MECHANISMS` with every retired one placed after the one it follows: the order a code that names retired mechanisms reads in.'''
    order: List[str] = list(MECHANISMS)
    for abbr, old in RETIRED.items():
        order.insert(order.index(old.after) + 1, abbr)
    return order


def mechanism_code(settings: Mapping[str, Any]) -> str:
    '''The abbreviations of the mechanisms `settings` switch on, in `MECHANISMS`' order, joined by `JOINER`. A key of `SETTINGS` missing is an error (KeyError
    names it).'''
    missing: Tuple[str, ...] = tuple(k for k in SETTINGS if k not in settings)
    if missing:
        raise KeyError(f'the settings lack {", ".join(missing)}: a code is read from {", ".join(SETTINGS)}')
    return JOINER.join(abbr for abbr, m in MECHANISMS.items() if m.active(settings))


def check_code(code: str, reading: bool = False) -> None:
    '''ValueError unless `code` is a code `mechanism_code` can write: not empty, only abbreviations of `MECHANISMS`, each once, in the table's order. With
    `reading` (a name of weights already on disk) the abbreviations of `RETIRED` are valid too, at their old places.'''
    order: List[str] = _reading_order() if reading else list(MECHANISMS)
    if not code:
        raise ValueError(f'an empty mechanism code (the abbreviations: {JOINER.join(order)})')
    parts: List[str] = code.split(JOINER)
    for part in parts:
        if part not in order:
            raise ValueError(f'mechanism code {code!r}: {part!r} is not a mechanism (the abbreviations, in order: {JOINER.join(order)})')
    if parts != sorted(set(parts), key=order.index):
        raise ValueError(f'mechanism code {code!r}: the abbreviations repeat or are out of order (the order: {JOINER.join(order)})')
    for group in EXCLUSIVE:
        if sum(1 for g in group if g in parts) > 1:
            raise ValueError(f'mechanism code {code!r}: {" and ".join(group)} are variants of one mechanism, at most one of them')


def embedder_name(width: int, code: str) -> str:
    '''`vit<width>-<code>`: the embedder of a trained WinViT (`width` in `WIDTHS`, `code` valid).'''
    if width not in WIDTHS:
        raise ValueError(f'width {width}: a trained WinViT has one of {WIDTHS}')
    check_code(code)
    return f'vit{width}-{code}'


#: the shape of a trained WinViT's embedder: `vit<digits>-<anything>`; `split_embedder` judges the parts
_EMBEDDER: re.Pattern[str] = re.compile(r'^vit(\d+)-(.*)$')


def split_embedder(text: str) -> Tuple[int, str]:
    '''`(width, code)` of `vit<width>-<code>`; ValueError for a text of that shape with a width or a code that is wrong. A text not of the shape (`vit1024`,
    `pca512`) is a ValueError too: use `is_embedder` to ask.'''
    found: Optional[re.Match[str]] = _EMBEDDER.match(text)
    if found is None:
        raise ValueError(f'{text!r} is not `vit<width>-<code>`')
    width: int = int(found.group(1))
    code: str = found.group(2)
    if width not in WIDTHS:
        raise ValueError(f'width {width}: a trained WinViT has one of {WIDTHS}')
    check_code(code, reading=True)
    return width, code


def is_embedder(text: str) -> bool:
    '''True when `text` is a trained WinViT's embedder, False when it is not of the shape `vit<width>-...`; ValueError when it is of the shape with a width
    or a code that is wrong (the message says which).'''
    if _EMBEDDER.match(text) is None:
        return False
    split_embedder(text)
    return True
