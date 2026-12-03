"""Where things are: the one results root and everything derived from it, the program root, the pipeline's own roots, the root of the score cache (`SCORE_CACHE`) and the tag of a name in it (`feature_tag`). Imports no torch;
`python -m ExpAndVisualization.core.paths RESULTS` prints a root for the shell scripts."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Dict, List

from locascope.paths import DATASETS_DIR, RESULT_DIR      # a module that imports os only

ROOT: Path = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the program root .../ExpAndVisualization (abspath, not resolve)
#: THE results root. To move the results elsewhere: set EXPVIS_RESULTS (or change the default on this line), then move the directory. No other file names where results are.
RESULTS: Path = Path(os.environ.get('EXPVIS_RESULTS') or ROOT / 'results')

EVALSET_ROOT: Path = RESULTS / 'evalset'       # the evaluation sets (was datasets.RESULTS)
SCORES: Path = RESULTS / 'scores'              # the score files of before the score cache: read by migrate_scores.py only
SCORE_CACHE: Path = RESULTS / 'cache'          # the score cache (core/scorecache.py): <SCORE_CACHE>/<made_by>/evalset=.../cell=.../feature=.../
TEST_OUT: Path = RESULTS / 'tests'             # the tests' output (was tests/harness.TEST_OUT)
INPUTS: Path = RESULTS / 'inputs'              # files a run reads that a report run must not clear (B_intervention's photo set)


def report_root(user: str) -> Path:
    """The directory of the reports of one user of core: 'domaingap_analysis', 'realtest', 'story', 'phasetiles' or 'pseudogt'."""
    return RESULTS / user


REALTEST_LISTS: Path = Path(RESULT_DIR) / 'RealTestLists'                        # a product of the pipeline: follows locascope's root, not RESULTS
CHECKLISTS: Path = Path(DATASETS_DIR) / 'Ki67_with_photo' / 'checklists'         # data: the same


def feature_tag(feature: str) -> str:
    """A feature spec or a source name as one path component: every character a name does not hold becomes '.' (`fm:gigapath-cls` -> `fm.gigapath-cls`)."""
    return re.sub(r'[^A-Za-z0-9._,-]', '.', feature)


def main() -> int:
    """`python -m ExpAndVisualization.core.paths ROOT|RESULTS`: the shell scripts ask here for where things are."""
    roots: Dict[str, Path] = {'ROOT': ROOT, 'RESULTS': RESULTS}
    args: List[str] = sys.argv[1:]
    print(str(roots[args[0]]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
