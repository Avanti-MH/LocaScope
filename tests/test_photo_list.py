#!/usr/bin/env python3
"""Unit test for the photo list of locascope/cli/locate_photo.py (a RealTest screening run).

    python tests/test_photo_list.py

No GPU, no model, no slide. Fake photo files in a temp folder.

WHAT THIS DEFENDS
-----------------
    selection   three indices on the list = three photos processed; a slide not on
                the list has no photos to process
    no list     no list = every photo, and the photo set id is word for word the one
                the whole folder has always had
    identity    another list is another photo set id, and none equals the full set's
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_HERE: Path = Path(__file__).resolve().parent
from locascope import paths as _paths                                               # noqa: E402

from locascope.cli import locate_photo as L                                         # noqa: E402
from locascope.core.config.ConfigIdentity import short_id                           # noqa: E402

_RESULTS: List[Tuple[str, Optional[Exception]]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        _RESULTS.append((name, None))
        print(f'  ok    {name}')
    except Exception as e:                                   # noqa: BLE001
        _RESULTS.append((name, e))
        print(f'  FAIL  {name}\n        {type(e).__name__}: {e}')


def make_folder(root: Path, n: int) -> List[Tuple[int, Path]]:
    """`n` fake photos `P_<i>.bmp` of different sizes; `photo_files`' view of them."""
    i: int
    for i in range(n):
        (root / f'P_{i}.bmp').write_bytes(b'x' * (10 + i))
    return L.photo_files(str(root))


def t_three_indices_pick_three_photos() -> None:
    with tempfile.TemporaryDirectory() as d:
        every: List[Tuple[int, Path]] = make_folder(Path(d), 8)
        files: List[Tuple[int, Path]] = L.select_photos(every, [5, 1, 3])
        assert [i for i, _ in files] == [1, 3, 5], files


def t_no_list_picks_every_photo() -> None:
    with tempfile.TemporaryDirectory() as d:
        every: List[Tuple[int, Path]] = make_folder(Path(d), 8)
        assert L.select_photos(every, None) == list(every)


def t_list_is_read_by_slide_and_a_slide_off_it_is_absent() -> None:
    with tempfile.TemporaryDirectory() as d:
        tsv: Path = Path(d) / 'list.tsv'
        tsv.write_text('slide\tindex\tclass\tn_arms_found\twhy\n'
                       'A,x,1\t3\tin\t2\thard\nA,x,1\t7\tin\t16\tcanary\nB\t0\tin\t1\thard\n')
        got: Dict[str, List[int]] = L.read_photo_list(str(tsv))
        assert got == {'A,x,1': [3, 7], 'B': [0]}, got
        assert 'C' not in got
        assert L.read_photo_list('') == {}


def t_no_list_id_is_the_whole_folders_id() -> None:
    with tempfile.TemporaryDirectory() as d:
        every: List[Tuple[int, Path]] = make_folder(Path(d), 6)
        old: str = short_id(sorted(f'{p.name}:{p.stat().st_size}' for _, p in every))
        assert L.photo_set_id(every) == old
        assert L.photo_set_id(every, None) == old


def t_other_list_other_id() -> None:
    with tempfile.TemporaryDirectory() as d:
        every: List[Tuple[int, Path]] = make_folder(Path(d), 6)
        full: str = L.photo_set_id(every)
        a: str = L.photo_set_id(every, [1, 2, 3])
        b: str = L.photo_set_id(every, [1, 2, 4])
        assert len({full, a, b}) == 3, (full, a, b)
        assert L.photo_set_id(every, [3, 2, 1]) == a, 'the order of the list is not identity'


_TESTS: List[str] = ['t_three_indices_pick_three_photos', 't_no_list_picks_every_photo',
                     't_list_is_read_by_slide_and_a_slide_off_it_is_absent',
                     't_no_list_id_is_the_whole_folders_id', 't_other_list_other_id']


def main() -> int:
    name: str
    for name in _TESTS:
        check(name[2:].replace('_', ' '), globals()[name])
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        print('FAILED (exit 1)')
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
