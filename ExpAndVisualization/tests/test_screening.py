"""Test: the screening counts on the real cache (read only): the found rules (`ncc`, `ncc+centre32`) on every photo, the hard count of the stored S report, and
the all-photo rates of the two samples."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

from ExpAndVisualization.core import screening
from ExpAndVisualization.core.screening import DEFAULT_S1, Found, Population
from ExpAndVisualization.tests.harness import Checks

S3_CASCADE: str = 'cascade-list-nms-x4-seed-x2-sift-magsac-ncc-stop-'
CASES: Tuple[Tuple[str, str, str, int, int], ...] = (           # (s1, s2 prefix, s3 prefix, found by ncc, found by ncc+centre32) on RealTest, every photo
    ('level0', 'fullscan-8192px-ds4-', 'sift-nn-ratio-magsac-ncc-stop-', 1903, 1622),
    ('level0', 'fullscan-16384px-ds8-', 'sift-nn-ratio-magsac-ncc-stop-', 1701, 1467),
    (DEFAULT_S1, 'winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-', S3_CASCADE, 1819, 1609),
    (DEFAULT_S1, 'slidewin-uni2-cls-avg-mean-', 'sift-nn-ratio-magsac-ncc-stop-b98e8f7c9605ab00', 1691, 1503))
HARD_NCC: Tuple[Tuple[str, int], ...] = (                     # ExpRealTest, cascade, the hard photos found by the ncc rule
    ('phasetiles-raw-localphase-cf65f987a76f50ec', 508), ('phasetiles-raw-grey-7097f6d90f74f01c', 495),
    ('slidewin-uni2-cls-avg-edge1024-mean-', 480), ('winembed-uni2-cls-avg-edge1024-vit1024-RankInfoNCE-SubJitter-', 444),
    ('winembed-Uni2CoAE-xP2-cls-edge1024-vit1024-RankInfoNCE-SubJitter-', 509))
N_ALL: int = 2009
N_MASTER: int = 1819


def found_in(job: str, s1: str, prefix: str, s3: str, rule: str) -> Found:
    """What the stage 3 entry starting `s3` under the one stage 2 entry starting `prefix` of cache `job` found by `rule`."""
    entries: Dict[str, List[Tuple[str, Path]]] = screening.entry_names(job, s1)
    s2: str = screening.one(prefix, sorted(entries), f'stage 2 ({job})')
    return screening.found_of(entries[s2], s3, rule)


def main() -> int:
    ck: Checks = Checks('screening')
    pop: Population = screening.population()
    ck.ok(screening.FOUND_RULE == 'ncc', f'the default found rule is ncc ({screening.FOUND_RULE})')
    ck.ok(len(pop.every) == N_ALL, f'every photo is {N_ALL} ({len(pop.every)})')
    s1: str
    prefix: str
    s3: str
    want_ncc: int
    want_centre: int
    for s1, prefix, s3, want_ncc, want_centre in CASES:
        by_ncc: Found = found_in('RealTest', s1, prefix, s3, screening.FOUND_RULE)
        by_centre: Found = found_in('RealTest', s1, prefix, s3, 'ncc+centre32')
        ck.ok(len(set(by_ncc.rank) & pop.every) == want_ncc, f'{prefix}: found by ncc {len(set(by_ncc.rank) & pop.every)} (want {want_ncc})')
        ck.ok(len(set(by_centre.rank) & pop.every) == want_centre,
              f'{prefix}: found by ncc+centre32 {len(set(by_centre.rank) & pop.every)} (want {want_centre})')
        ck.ok(set(by_centre.rank) <= set(by_ncc.rank), f'{prefix}: ncc+centre32 finds a subset of ncc')
    full: Found = found_in('RealTest', DEFAULT_S1, CASES[2][1], S3_CASCADE, screening.FOUND_RULE)
    rates_full: Dict[str, object] = screening.full_rates(full, pop, None)
    ck.close(float(rates_full['rate_all_low']), float(rates_full['rate_all']), 1e-12, 'full: rate_all_low is rate_all')
    ck.ok(rates_full['rate_all_kind'] == 'counted', 'full: rate_all_kind is counted')
    hard: int
    for prefix, hard in HARD_NCC:
        f: Found = found_in('ExpRealTest', DEFAULT_S1, prefix, S3_CASCADE, screening.FOUND_RULE)
        rates: Dict[str, object] = screening.screen_rates(f, pop, None)
        ck.ok(rates['hard'] == hard, f'{prefix}: hard found {rates["hard"]} (want {hard})')
        ck.close(float(rates['rate_all_low']), float(rates['rate1819']) * N_MASTER / N_ALL, 1e-12, f'{prefix}: rate_all_low is rate1819 x {N_MASTER} / {N_ALL}')
        ck.ok(rates['rate_all_kind'] == 'lower bound', f'{prefix}: rate_all_kind is lower bound')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
