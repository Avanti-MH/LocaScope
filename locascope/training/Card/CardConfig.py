"""The factor card's settings: the numbers of the card itself (`CardConfig`), of the dense place source (`DenseConfig`), of the real-photo place
source (`RealPhotoConfig`), and what one run is (`CardRun`, `CARD_RUNS`). Data files (the sample list, the reference numbers) are parameters,
`None` until the driver gives them: the repo names no dataset path of its own, so a change of dataset cannot meet an old file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, Optional, Tuple

from locascope.core.config.ConfigIdentity import IdentifiedConfig

S1: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-*'      # the arm the confirmed photos were found by (ExpPcaGroupsRaw's): a glob of the `stage1=` value
S2: str = 'slidewin-gigapath-cls-mean-*'                                    # a glob of the `stage2=` value
CARD_METRICS: Tuple[str, ...] = ('rank', 'parts', 'tail', 'overlap', 'source', 'factors', 'agree')       # the order PS registered them in (the report's sections)


@dataclass(frozen=True)
class CardConfig(IdentifiedConfig):
    BASELINE: ClassVar[Dict[str, Any]] = {'radii': (16, 32, 64), 'dirs': 8, 'near': 2, 'rows': 4, 'cols': 2, 'full': 16384, 'pos': 0.5,
                                          'ranks': (1, 10, 30, 100, 300, 1000), 'top': 3, 'nref': 110000, 'scales': (1.05, 1.07, 1.12),
                                          'turns': (2, 5), 'blank_sd': 3.0}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ('q', 'boot', 'card_reference')     # the queries a score_many call, the resamples of an interval, the file `Agree` checks against
    VERSION: ClassVar[int] = 1       # the numbers the card gives (the schedule, `reduce`, the galleries): moves only when a change is made to be compared (a bug fix or a refactor leaves it)

    radii: Tuple[int, ...] = (16, 32, 64)         # level px: the rings of candidates centred off the place (the shift factor)
    dirs: int = 8                                 # directions a ring
    near: int = 2                                 # the lattice neighbourhood read whole for a place: offsets -2 .. 2 on each axis (25 tiles)
    rows: int = 4                                 # realphoto gallery of a large region: one lattice row in 4,
    cols: int = 2                                 #   in it one column in 2 (the phase alternating with the row): 1 / 8
    full: int = 16384                             # a region of at most this many lattice positions is taken whole
    pos: float = 0.5                              # overlap from which a neighbourhood tile is a positive; 0 < overlap < this: neither
    ranks: Tuple[int, ...] = (1, 10, 30, 100, 300, 1000)     # the tail: the distractor score at these ranks
    top: int = 3                                  # distractors kept by name a query
    nref: int = 110_000                           # distractors a query of M-tile has: the scale a dense rank is given at
    q: int = 256                                  # query tiles a score_many call (a multiple of 4: the turns of a query stay together)
    scales: Tuple[float, ...] = (1.05, 1.07, 1.12)
    turns: Tuple[int, ...] = (2, 5)
    boot: int = 1000                              # unit resamples of an interval
    blank_sd: float = 3.0                         # a tile whose grey sd is below this is blank (no tissue in it)
    card_reference: Optional[Path] = None         # the reference numbers (tsv) `Agree` checks against; None: a check that needs it is an error


@dataclass(frozen=True)
class DenseConfig(IdentifiedConfig):
    BASELINE: ClassVar[Dict[str, Any]] = {'side': 64, 'windows': 12, 'min': 4, 'pair': (0.0, 320.0), 'apart': 1024.0,
                                          'sims': ('bench', 'bench-real', 'ad-chroma4', 'ood-heavy', 'ood-soft'),
                                          'conclusion': ('ood-heavy', 'ood-soft'), 'grid_base': 'ood-soft', 'probe_config': 'large-mix-vref',
                                          'keep': None}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ()                  # every field changes the places or their conditions

    side: int = 64                                # lattice positions a side of a cell's block (x STRIDE = 8192 px)
    windows: int = 12                             # windows a cell, two places each (a cell with fewer than `min` is left out and said)
    min: int = 4
    pair: Tuple[float, float] = (0.0, 320.0)      # (dy, dx) from a window's first place to its second
    apart: float = 1024.0                         # level px (Chebyshev) between two windows' first places
    sims: Tuple[str, ...] = ('bench', 'bench-real', 'ad-chroma4', 'ood-heavy', 'ood-soft')
    conclusion: Tuple[str, ...] = ('ood-heavy', 'ood-soft')
    grid_base: str = 'ood-soft'                   # the source the fixed scale / turn levels are made on
    probe_config: str = 'large-mix-vref'
    keep: Optional[Tuple[str, ...]] = None        # the conditions kept, in this order; None: every one


@dataclass(frozen=True)
class RealPhotoConfig(IdentifiedConfig):
    BASELINE: ClassVar[Dict[str, Any]] = {'stage1': 'prototype-uni2-attn-set-transformer-attn-score-cross-on-*', 'stage2': 'slidewin-gigapath-cls-mean-*',
                                          'dataset': 'ki67_with_photo', 'same_px': 24.0, 'min_ncc': 0.6, 'raw_max_deg': 3.0, 'box_margin': 32,
                                          'hest_seg': 'hest-caadecfe1e1afe67'}
    NOT_IDENTITY: ClassVar[Tuple[str, ...]] = ('job', 'checklists', 'samples', 'mask_job')    # where the files are read from: what the checklist and the sample list HOLD is in the places' record (`PlacesSpec.samples`, `upstream`)

    job: str = 'RealTest'                         # the cache job whose stage 3 entries hold the photos' homographies
    stage1: str = S1
    stage2: str = S2
    checklists: str = '/work/u26130998/datasets/Ki67_with_photo/checklists'
    dataset: str = 'ki67_with_photo'
    same_px: float = 24.0                         # level-0 px: the answer is the confirmed place within this
    min_ncc: float = 0.6                          # the photo and its ref (warped by H) correlate at least this
    raw_max_deg: float = 3.0                      # the most a photo may be turned from a whole quarter turn of the scan
    box_margin: int = 32                          # px added each side of the footprint box
    samples: Optional[Path] = None                # the sample list (csv: slide, photo, tile); None: an error where it is needed
    mask_job: str = 'Masks'                       # the cache job whose HEST masks are read (never written)
    hest_seg: str = 'hest-caadecfe1e1afe67'       # the segmentation every RealTest stage 2 ran on


def need_path(path: Optional[Path], what: str) -> Path:
    """A data file the driver has to name: the path, or an error that says which one is missing."""
    if path is None:
        raise ValueError(f'{what}: no path was given (the driver names the data files, the repo has none of its own)')
    return path


@dataclass(frozen=True)
class CardRun:
    recipe: str                                   # the key in CARD_RUNS
    source: str                                   # the key of the place provider in SOURCES
    features: Tuple[str, ...] = ()                # feature specs ('fm:gigapath-cls', 'coae:<dir>:@card', ...); the driver may replace them
    metrics: Tuple[str, ...] = ()
    reports: Tuple[str, ...] = ()
    out: Optional[Path] = None
    slides: Optional[Tuple[int, ...]] = None      # indices into the source's slides; None: every one
    report_only: bool = False
    cache_job: Optional[str] = None               # the cache job the places and scores are read from and written to; None: this job (`paths.job_name('Card')`)
    measure_only: bool = False                    # measure and write the cache, no report
    card: CardConfig = field(default_factory=CardConfig)
    dense: DenseConfig = field(default_factory=DenseConfig)
    photos: RealPhotoConfig = field(default_factory=RealPhotoConfig)


CARD_RUNS: Dict[str, CardRun] = {
    'realphoto': CardRun(recipe='realphoto', source='realphoto', metrics=CARD_METRICS, reports=('card',)),
    'dense': CardRun(recipe='dense', source='dense', metrics=CARD_METRICS, reports=('card',)),
}
