"""Where each report of the domain-gap analyses is written: the one table experiment name -> folder under results/domaingap_analysis/ (the story step's letter, then
`<place in the story>_<what it shows>`; M1Real is not in the story and keeps its own top-level folder). An experiment's name starts with its folder's step and number (`C/2_tolerance/sim` -> `C2_tolerance_sim`), and it is written by the program of that step letter (A_phenomenon,
B_intervention, C_signals (the letters C, Ki67, and XC, PLISM: both are folders of its reports), D_coae, and outside the story X_stain; tests/test_layout.py checks it). Every writer
and every reader of a report folder asks `report_dir`; no other file names a report folder. Score files, caches and experiment names do not depend on it. Registers nothing."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from ExpAndVisualization.core.paths import report_root

OUT: Path = report_root('domaingap_analysis')      # the root of the domain-gap reports

#: experiment (or report) name -> its folder, relative to OUT; one entry a name that writes a report, no two the same, none inside another (tests/test_layout.py)
FOLDERS: Dict[str, str] = {
    'A_phenomenon': 'A/1_gain_by_domain',                       # step A: A_phenomenon.py
    'A2_motivation': 'A/2_motivation',                           # A's motivating table: A_phenomenon.py table
    'B1_arms_by_source': 'B/1_arms_by_source',                  # step B: B_intervention.py
    'B2_cause': 'B/2_cause',
    'C1_phase_or_amplitude': 'C/1_phase_or_amplitude',          # step C, the signals: C_signals.py
    'C2_tolerance_sim': 'C/2_tolerance/sim',
    'C2_tolerance_photo': 'C/2_tolerance/photo',
    'C3_signal_r100': 'C/3_signal_r100',
    'C4_confusion': 'C/4_confusion',
    'C5_offset': 'C/5_offset',
    'XC3_signal_r100': 'XC/3_signal_r100',                     # C3 / C4 / C5 on PLISM: C_signals.py
    'XC4_confusion': 'XC/4_confusion',
    'XC5_offset': 'XC/5_offset',
    'D1_zplane': 'D/1_zplane',                                  # step D, the CoAE check: D_coae.py
    'D2_offset': 'D/2_offset',
    'D3_variants': 'D/3_variants',                              # D's variants table: D_coae.py table
    'D1_zplane_R': 'D/R/1_zplane',                              # D's discussion batch (with the reconstruction term R): D_coae.py
    'D2_offset_R': 'D/R/2_offset',
    'D3_variants_R': 'D/R/3_variants',
    'S_phasetiles': 'S/1_phasetiles_search',                    # not in the story
    'S2_routes': 'S/2_routes',
    'S3_ladder': 'S/3_ladder',
    'S4_pipeline': 'S/4_pipeline',
    'X1_head_scan': 'X/1_head_scan',                            # not in the story: X_stain.py
    'X2_head_photo': 'X/2_head_photo',
    'M1Real': 'M1Real',
}


def report_dir(name: str) -> Path:
    """The folder of the report `name` (an experiment name, or S_phasetiles); a name without an entry is a KeyError (add it to FOLDERS)."""
    if name not in FOLDERS:
        raise KeyError(f'{name!r} has no report folder: add it to FOLDERS in domaingap_analysis/common/layout.py')
    return OUT / FOLDERS[name]
