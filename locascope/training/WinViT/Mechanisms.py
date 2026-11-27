'''The code of a trained WinViT: which mechanisms its run switched on, as abbreviations (`RankInfoNCE+SwDistill+OSA+CVCF`, ...). No torch: the arm grammar
(`core/stage2_retrieval/ArmSpec.py`) reads the same table to validate `+vit<width>-<code>`.

ONE ordered table, `MECHANISMS`: abbreviation -> the mechanism and the test of the run's own settings (the flags of `train.py`'s `parse_own`, or a checkpoint's
saved `args`) that says it is on. A code is the abbreviations of the mechanisms that are on, in the table's order, joined by `JOINER`, so one set of settings has
one code and a code names one set. A mechanism that is off writes nothing. An abbreviation is ASCII letters only (no `-`, `+`, `:`, `@`, `_`;
so the arm grammar can split on them (it cuts at `::`, `:`, the first `+` and `@` only; the stage-2 label is made of letters and dashes).
Variants of one mechanism have a name each (`EXCLUSIVE`). The embedder of a trained WinViT is `vit<width>-<code>` (`embedder_name`): the file name, the checkpoint's `extra['embedder']` and the arm's
`+operation` are that text. The table is documented in `training/NAMES.md` §3.5.
'''
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

#: the vector widths a trained WinViT is written for
WIDTHS: Tuple[int, ...] = (1024, 512)

#: the settings a code is read from (`MECHANISMS`' tests read these keys and no others)
SETTINGS: Tuple[str, ...] = ('losses', 'negatives', 'place', 'rank_mask_share', 'attn_heads', 'cat_form', 'shared', 'zones')

#: the settings added after weights had been written, and the value those weights were trained with: a checkpoint saved before a key existed reads as this
LATER_SETTINGS: Dict[str, Any] = {'attn_heads': 0, 'cat_form': 'infonce', 'shared': 0, 'zones': 'near'}      # weights written before `zones` existed were trained with the old rule (soft targets)

#: abbreviations of which at most one is in a code (variants of one mechanism: `mechanism_code` writes one, `check_code` refuses two)
EXCLUSIVE: Tuple[Tuple[str, ...], ...] = (('RankInfoNCE', 'RankNCEVCReg', 'RankVCReg'), ('CatInfoNCE', 'CatCos'), ('OSAphs', 'OSA'), ('OvlMask', 'OvlGrade', 'OvlSoft'))

#: the retrieval objectives, exactly one of which a run has (`train.check_options` refuses none and two): RankInfoNCE = `rank`; RankNCEVCReg = `rank` + the
#: descriptor's VCReg (`desc_vcreg`), both with gradient; RankVCReg = `desc_align` + `desc_vcreg` with gradient, `rank` only watched (`rank_nograd`)
RANK_GROUP: Tuple[str, ...] = EXCLUSIVE[0]


@dataclass(frozen=True)
class Mechanism:
    '''One thing a run may switch on: its full name (what the abbreviation stands for), and the test on the run's settings.'''
    name: str
    active: Callable[[Mapping[str, Any]], bool]


def _loss(name: str) -> Callable[[Mapping[str, Any]], bool]:
    '''The test "the loss `name` is among the run's `losses`".'''
    return lambda s: name in s['losses']


#: what an abbreviation is joined to the next by in a code. The arm grammar cuts an operation at the FIRST `+` of `<pooling>+<operation>` only, so a `+` inside
#: the operation is the operation's own.
JOINER: str = '+'

#: abbreviation -> mechanism, in the order the abbreviations are written. Add a mechanism by adding a row at the end of its group; the order of existing rows
#: never changes (a code written before would read differently).
MECHANISMS: Dict[str, Mechanism] = {
    'RankInfoNCE':  Mechanism('Ranking InfoNCE', lambda s: 'rank' in s['losses'] and 'desc_vcreg' not in s['losses']),
    'RankNCEVCReg': Mechanism('Ranking InfoNCE + descriptor Variance-Covariance Regularization', lambda s: 'rank' in s['losses'] and 'desc_vcreg' in s['losses']),
    'RankVCReg':    Mechanism('descriptor alignment + Variance-Covariance Regularization, Ranking InfoNCE without gradient', _loss('rank_nograd')),
    'SwDistill': Mechanism('slidewin-score distillation', _loss('distill')),
    'CatInfoNCE': Mechanism('Cross-Attention Teacher, token InfoNCE', lambda s: 'cat' in s['losses'] and s['cat_form'] == 'infonce'),
    'CatCos':    Mechanism('Cross-Attention Teacher, negative cosine', lambda s: 'cat' in s['losses'] and s['cat_form'] == 'cosine'),
    'VCReg':     Mechanism('Variance-Covariance Regularization', _loss('vcreg')),
    'OSAphs':    Mechanism('Overlap-Support Attention on partial heads (the first `attn_heads` heads)',
                           lambda s: 'attn_support' in s['losses'] and int(s['attn_heads']) > 0),
    'OSA':       Mechanism('Overlap-Support Attention (every head)', lambda s: 'attn_support' in s['losses'] and int(s['attn_heads']) == 0),
    'CVCF':      Mechanism('Cross-View Completion of the tile Feature', _loss('recon_feat')),
    'TokCorr':   Mechanism('Token Correspondence', _loss('match')),
    'TopoAlign': Mechanism('Second-order Topology Alignment', _loss('topo')),
    'NRP':       Mechanism('Neighbour Relation Prediction', _loss('adjacent')),
    'NearNeg':  Mechanism('Near-Ring Negatives', lambda s: 'near_ring' in s['negatives']),
    'SelfNeg':   Mechanism('Self-mined Negatives (the first windows of the current network\'s own ranking of the level, mined once a visit)',
                           lambda s: 'winvit_top' in s['negatives']),
    'SharedNeg': Mechanism('Shared Negative pool (windows of the step\'s other FoVs\' pools in each FoV\'s softmax, drawn anew each step)',
                           lambda s: int(s['shared']) > 0),
    'OvlMask':   Mechanism('Overlap Mask (no soft targets: a window overlapping the truth by more than `fn_overlap` of its area is left out of the softmax, the rest are negatives)',
                           lambda s: s['zones'] == 'overlap'),
    'OvlGrade':  Mechanism('Overlap Grade (a window overlapping the truth by o > `fn_overlap` of its area is no negative: it is a soft target ((o - fn_overlap) / (1 - fn_overlap)) ** `soft_gamma`, 0 at `fn_overlap` and 1 at full overlap, nothing is left out, the rest are negatives)',
                           lambda s: s['zones'] == 'overlap_grade'),
    'MQR':       Mechanism('Masked-Query Ranking', lambda s: float(s['rank_mask_share']) > 0.0),
    'SubJitter': Mechanism('Sub-tile Jitter', lambda s: s['place'] == 'subtile'),
}


@dataclass(frozen=True)
class Retired:
    '''A mechanism whose code was deleted. Its abbreviation still names weights on disk, so a name that holds it is READ (`check_code(..., reading=True)`: the
    arm grammar, inference) and never WRITTEN (`embedder_name`, the trainer).'''
    name: str           # what the abbreviation stood for
    why: str            # one line: why it was retired
    after: str          # the abbreviation of `MECHANISMS` (or an earlier retired one) it follows in a code: its place in the order


#: abbreviation -> retired mechanism. THE one owner of the old names; nothing else knows them. Add a row when a mechanism is deleted whose weights stay on disk.
RETIRED: Dict[str, Retired] = {
    'OA':        Retired('Overlap Attention (loss `attn`)', 'deleted 2026-11-25 with its code; replaced by OSA / OSAphs (`attn_support`)', 'VCReg'),
    'CVC':       Retired('Cross-View Completion (loss `recon`)', 'deleted 2026-11-25 with its code; replaced by CVCF (`recon_feat`), no gain', 'OA'),
    'ReconPyr':  Retired('Reconstruction Pyramid (`--recon-cells`)', 'deleted 2026-11-25 with CVC, which it extended', 'CVC'),
    'NegNoGrad': Retired('Negatives without gradient (`--neg-nograd`)', 'tried 2026-11-25, harmful (420 against 465), deleted', 'SubJitter'),
    'OvlSoft':   Retired('Overlap Soft targets (soft = `soft_alpha` x overlap, zones `overlap_soft`)', 'replaced 2026-11-26 by OvlGrade: the target did not reach 1 at full overlap', 'OvlGrade'),
}


def _reading_order() -> List[str]:
    '''The abbreviations of `MECHANISMS` with every retired one placed after the one it follows: the order a code written in the old days reads in.'''
    order: List[str] = list(MECHANISMS)
    for abbr, old in RETIRED.items():
        order.insert(order.index(old.after) + 1, abbr)
    return order


def mechanism_code(settings: Mapping[str, Any]) -> str:
    '''The abbreviations of the mechanisms `settings` switch on, in `MECHANISMS`' order, joined by `JOINER`. A key of `SETTINGS` missing is an error (KeyError
    names it).'''
    full: Dict[str, Any] = {**LATER_SETTINGS, **settings}
    missing: Tuple[str, ...] = tuple(k for k in SETTINGS if k not in full)
    if missing:
        raise KeyError(f'the settings lack {", ".join(missing)}: a code is read from {", ".join(SETTINGS)}')
    return JOINER.join(abbr for abbr, m in MECHANISMS.items() if m.active(full))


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
