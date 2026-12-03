"""Where each report of the domain-gap analyses is written: the one table experiment name -> folder under results/domaingap_analysis/ (the story step's letter, then
`<place in the story>_<what it shows>`, or `extra/<what it shows>` for a step's side reports; M1Real is not in the story and keeps its own top-level folder). Every writer
and every reader of a report folder asks `report_dir`; no other file names a report folder. Score files, caches and experiment names do not depend on it. Registers nothing."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from ExpAndVisualization.core.paths import report_root

OUT: Path = report_root('domaingap_analysis')      # the root of the domain-gap reports

#: experiment (or report) name -> its folder, relative to OUT; one entry a name that writes a report, no two the same, none inside another (tests/test_layout.py)
FOLDERS: Dict[str, str] = {
    'A_phenomenon': 'A/1_gain_by_domain',
    'B_intervention': 'B/1_found_by_search',
    'B3_arms_by_source': 'B/2_arms_by_source',
    'D_a_phase_is_structure': 'C/1_phase_or_amplitude',      # step C, why the signals work: the programs C_* (simulations) and D_* (real photos) together
    'C_band_phase': 'C/2_band_phase',
    'C_tolerance': 'C/3_tolerance/sim',
    'D_tolerance': 'C/3_tolerance/photo',
    'D_signal_r100': 'C/4_signal_r100',
    'D_confusion': 'C/5_confusion',
    'D_offset': 'C/6_offset',
    'D_c_local_phase_ladder': 'C/extra/local_phase_ladder',
    'D_d_amplitude': 'C/extra/amplitude',
    'D_signal_zplane': 'C/extra/signal_zplane',
    'D_gap_split': 'C/extra/gap_split',
    'E_coae_zplane': 'D/1_zplane',                            # step D, the CoAE check: the programs E_*
    'E_coae_transfer': 'D/2_transfer',
    'S_phasetiles': 'S/1_phasetiles_search',
    'M1Real': 'M1Real',
}


def report_dir(name: str) -> Path:
    """The folder of the report `name` (an experiment name, or B_intervention / S_phasetiles); a name without an entry is a KeyError (add it to FOLDERS)."""
    if name not in FOLDERS:
        raise KeyError(f'{name!r} has no report folder: add it to FOLDERS in domaingap_analysis/common/layout.py')
    return OUT / FOLDERS[name]
