"""Test: the report folders of the domain-gap analyses (`domaingap_analysis/common/layout.py`): every report the story programs write has exactly one folder, no two share
one, none sits inside another, every folder is relative and below OUT, and an unknown name is a KeyError. Imports the programs; no GPU, no file is read or written."""
from __future__ import annotations

import sys
from pathlib import PurePosixPath
from typing import Dict, List, Set, Tuple

from ExpAndVisualization.domaingap_analysis import A_phenomenon, B_intervention, C_signals, D_coae, M1_real, S_phasetiles, X_stain
from ExpAndVisualization.domaingap_analysis.common.layout import FOLDERS, OUT, report_dir
from ExpAndVisualization.tests.harness import Checks


def report_names() -> Set[str]:
    """Every name a story program writes a report folder under (the experiments of each program, and the report of its own: S_phasetiles)."""
    return ({A_phenomenon.EXPERIMENT.name, A_phenomenon.TABLE_NAME, M1_real.EXPERIMENT.name, B_intervention.CARD.name, B_intervention.CAUSE.name, S_phasetiles.NAME,
            S_phasetiles.ROUTES_NAME, S_phasetiles.LADDER_NAME, S_phasetiles.PIPELINE_NAME}
            | set(D_coae.TABLE_NAMES.values()) | set(C_signals.NAMED) | set(D_coae.NAMED) | set(X_stain.NAMED))


def programs() -> Dict[str, Set[str]]:
    """Step letter -> the report names its program writes (M1Real is not a step)."""
    return {'A': {A_phenomenon.EXPERIMENT.name, A_phenomenon.TABLE_NAME}, 'B': {B_intervention.CARD.name, B_intervention.CAUSE.name}, 'C': {n for n in C_signals.NAMED if not n.startswith('XC')},
            'XC': {n for n in C_signals.NAMED if n.startswith('XC')}, 'D': set(D_coae.NAMED) | set(D_coae.TABLE_NAMES.values()),'S': {S_phasetiles.NAME, S_phasetiles.ROUTES_NAME, S_phasetiles.LADDER_NAME, S_phasetiles.PIPELINE_NAME}, 'X': set(X_stain.NAMED)}


def inside(a: str, b: str) -> bool:
    """`b` is `a` or a folder below it."""
    pa: Tuple[str, ...] = PurePosixPath(a).parts
    return PurePosixPath(b).parts[:len(pa)] == pa


def layout(ck: Checks) -> None:
    wanted: Set[str] = report_names()
    have: Set[str] = set(FOLDERS)
    ck.ok(have == wanted, f'FOLDERS names every report and nothing else (missing {sorted(wanted - have)}, extra {sorted(have - wanted)})')
    folders: List[str] = list(FOLDERS.values())
    ck.ok(len(set(folders)) == len(folders), 'no two reports share a folder')
    nested: List[Tuple[str, str]] = [(a, b) for a in folders for b in folders if a != b and inside(a, b)]
    ck.ok(not nested, f'no report folder inside another: {nested}')
    ck.ok(all(not PurePosixPath(f).is_absolute() and '..' not in PurePosixPath(f).parts for f in folders), 'every folder is relative and stays below OUT')
    ck.ok(all(report_dir(n) == OUT / f for n, f in FOLDERS.items()), 'report_dir = OUT / FOLDERS[name]')
    raised: bool = False
    try:
        report_dir('no such experiment')
    except KeyError:
        raised = True
    ck.ok(raised, 'an unknown name is a KeyError')
    owned: Dict[str, Set[str]] = programs()
    wrong: List[Tuple[str, str, str]] = [(letter, n, FOLDERS[n]) for letter, names in owned.items() for n in names
                                         if not (n.startswith(letter) and PurePosixPath(FOLDERS[n]).parts[0] == letter)]
    ck.ok(not wrong, f'every report name starts with its program\'s step letter and lies in that letter\'s folder: {wrong}')


def main() -> int:
    ck: Checks = Checks('layout')
    layout(ck)
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
