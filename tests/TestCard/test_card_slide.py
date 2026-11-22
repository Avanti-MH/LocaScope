#!/usr/bin/env python3
"""Tests of the factor card's slide parts (`locascope/training/Card`): the HEST regions read from the stored mask (nothing segmented, a missing
or other mask is an error), and the tiles of the confirmed photos of one slide (what a tile holds, that the places do not overlap, that the
slide's draw is the same stream whether the slide is run or skipped, that the scan tile at a place can be read).

    python tests/TestCard/test_card_slide.py

The sample list is a parameter of the driver (here CARD_SAMPLES, default the list of the phase-separation experiments). One slide, the first of
the real-photo job's that the list has. The DenseSource part runs the probe's first cell that has enough windows (1 GPU).
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from locascope.core.cache.Cache import Address                                    # noqa: E402
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES                      # noqa: E402
from locascope.training.Card.CardConfig import CARD_RUNS, CardConfig, CardRun, RealPhotoConfig   # noqa: E402
from locascope.training.Card.Contract import TILE, Place                             # noqa: E402
from locascope.training.Card.Read import open_slide, tile_at                        # noqa: E402
from locascope.training.Card.RealPhotos import PhotoTile, SampleList, SlideTiles, chosen_checklist, slide_photo_tiles, stage3_entries   # noqa: E402
from locascope.training.Card.Regions import hest_regions                            # noqa: E402
from locascope.training.Card.SourceDense import DenseSource, all_conditions          # noqa: E402
from locascope.training.Card.SourceRealPhoto import RealPhotoSource                  # noqa: E402

SAMPLES: Path = Path(os.environ.get('CARD_SAMPLES', '/work/u26130998/scratch/diag/results/ExpPhaseSeparation/samples.csv'))
CFG: RealPhotoConfig = RealPhotoConfig(samples=SAMPLES)
CARD: CardConfig = CardConfig()
_RESULTS: List[Tuple[str, Optional[BaseException]]] = []
STATE: Dict[str, Any] = {}


def check(name: str, fn: Callable[[], str]) -> None:
    t0: float = time.time()
    try:
        msg: str = fn()
        _RESULTS.append((name, None))
        print(f'PASS  {name}: {msg} ({time.time() - t0:.0f} s)', flush=True)
    except BaseException as exc:                                                     # noqa: BLE001
        _RESULTS.append((name, exc))
        print(f'FAIL  {name}: {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()


def the_slide() -> Tuple[Path, str]:
    """The first stage 3 entry of the job whose slide the sample list holds."""
    if 'slide' not in STATE:
        samples: SampleList = SampleList.load(CFG.samples)
        entries: List[Tuple[Address, Path]] = stage3_entries(CFG.job, CFG.stage1, CFG.stage2)
        assert entries, f'no stage 3 entry of {CFG.job}'
        a: Address
        d: Path
        for a, d in entries:
            if samples.of(dict(a.levels)['slide']):
                STATE['slide'] = (d, dict(a.levels)['slide'])
                STATE['samples'] = samples
                break
        else:
            raise AssertionError('no slide of the real-photo job is in the sample list')
    return STATE['slide']


def t_a_hest_regions() -> str:
    _, name = the_slide()
    assert MASK_RECIPES['hest'].seg_id() == CFG.hest_seg, (MASK_RECIPES['hest'].seg_id(), CFG.hest_seg)
    reader: Any = open_slide(name, CFG.dataset)
    regions: List[Any] = hest_regions(reader, name, 1.0, CFG)
    assert regions and all(rg.w > 0 and rg.h > 0 for rg in regions), 'regions of the stored mask'
    try:
        hest_regions(reader, 'no-such-slide', 1.0, CFG)
    except RuntimeError as exc:
        assert 'no stored' in str(exc), exc
    else:
        raise AssertionError('a slide with no stored mask must be a RuntimeError')
    try:
        hest_regions(reader, name, 1.0, replace(CFG, hest_seg='hest-0000000000000000'))
    except ValueError:
        pass
    else:
        raise AssertionError('another segmentation id must be a ValueError')
    return f'{len(regions)} regions of {name} from the stored mask; no stored mask is a RuntimeError, another seg id a ValueError'


def t_b_photo_tiles() -> str:
    stage3, name = the_slide()
    samples: SampleList = STATE['samples']
    rng: np.random.Generator = np.random.default_rng(0)
    got: SlideTiles = slide_photo_tiles(stage3, name, rng, samples.of(name), CFG, CARD)
    assert got.name == name and got.tiles, 'the slide has tiles'
    by: Dict[Tuple[int, str], Dict[str, PhotoTile]] = {}
    t: PhotoTile
    for t in got.tiles:
        assert t.rgb.dtype == np.uint8 and t.rgb.shape == (TILE, TILE, 3), (t.geom, t.rgb.shape)
        by.setdefault((t.photo, t.tile), {})[t.geom] = t
    photo: int
    tile: str
    g: Dict[str, PhotoTile]
    for (photo, tile), g in by.items():
        assert 'H' in g and 'raw' in g, (photo, tile, sorted(g))
        assert g['H'].turn == 0 and 0 <= g['raw'].turn < 4 and g['raw'].variants is not None
        v = g['raw'].variants
        assert 0.5 < v.s < 1.5 and set(v.sweep_rgb) == set(CARD.scales) and set(v.rgb) == {'angle', 'scale'}, (photo, tile, v.s)
        assert {k for k in g if k.startswith('Hr')} <= {f'Hr{d:+d}' for d in CARD.turns}
        assert samples.of(name)[photo] is None or tile in samples.of(name)[photo], 'a tile of the sample list'
    centres: List[Tuple[float, float]] = [(g['raw'].cy, g['raw'].cx) for g in by.values()]
    i: int
    j: int
    for i in range(len(centres)):
        for j in range(i):
            assert not (abs(centres[i][0] - centres[j][0]) < TILE and abs(centres[i][1] - centres[j][1]) < TILE), 'two places overlap'
    scan: Optional[np.ndarray] = tile_at(got.reader, got.level, got.ds, centres[0][0], centres[0][1])
    assert scan is not None and scan.shape == (TILE, TILE, 3) and scan.dtype == np.uint8, 'the scan tile at the first place'
    skipped: np.random.Generator = np.random.default_rng(0)
    skipped.permutation(len(chosen_checklist(stage3, name, CFG.checklists, CFG.same_px)))
    assert rng.bit_generator.state == skipped.bit_generator.state, 'a skipped slide draws the same stream as a run one'
    return f'{len(by)} places of {name} ({len(got.tiles)} tiles): H, raw, variants, no two places overlap, the scan tile reads, skip = run in the stream'


def t_c_skip() -> str:
    """A slide that is not run (`skip`) draws what it would have drawn: the places of a later slide are the same whether the slides before it were made
    or skipped, and a later slide made without the ones before it is an error. The slide is the first after the first one that the sample list holds."""
    samples: SampleList = SampleList.load(CFG.samples)
    run: CardRun = replace(CARD_RUNS['realphoto'], photos=CFG)
    a: RealPhotoSource = RealPhotoSource(torch.device('cpu'), run)
    every: List[str] = a.slides()
    target: int = next((i for i in range(1, len(every)) if samples.of(every[i])), -1)
    assert target >= 1, 'no slide after the first one is in the sample list'
    made: List[Place] = []
    i: int
    for i in range(target + 1):
        made = a.places(every[i])
    b: RealPhotoSource = RealPhotoSource(torch.device('cpu'), run)
    for i in range(target):
        b.skip(every[i])
    skipped: List[Place] = b.places(every[target])
    assert made and [p.key for p in made] == [p.key for p in skipped], 'the places of the slide differ when the slides before it are skipped'
    assert [(p.cy, p.cx) for p in made] == [(p.cy, p.cx) for p in skipped], 'the centres of the places differ when the slides before it are skipped'
    c: RealPhotoSource = RealPhotoSource(torch.device('cpu'), run)
    try:
        c.places(every[target])
    except RuntimeError:
        pass
    else:
        raise AssertionError('a slide made without the ones before it drew from another stream and did not say so')
    return f'slide {every[target]} (number {target}): {len(made)} places, the same keys and centres made after {target} slides run or skipped; made after none, a RuntimeError'


def t_d_dense_source() -> str:
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run: CardRun = CARD_RUNS['dense']
    src: DenseSource = DenseSource(device, run)
    assert src.conditions == all_conditions(run.dense, run.card) and len(src.conditions) == 22, src.conditions
    cells: List[str] = src.slides()
    assert cells, 'the probe has cells'
    cell: str
    places: List[Place] = []
    for cell in cells:
        places = src.places(cell)
        if places:
            break
    assert places, 'no cell of the probe has enough windows'
    place: Place = places[0]
    got: Dict[str, Tuple[np.ndarray, float]] = src.queries(place)
    assert set(got) == set(src.conditions), sorted(set(src.conditions) ^ set(got))
    scan: np.ndarray = got['scan'][0]
    direct: Optional[np.ndarray] = tile_at(src.reader_of(src.cells[place.slide]), src.cells[place.slide].level, src.cells[place.slide].ds, place.cy, place.cx)
    assert direct is not None and scan.shape == (TILE, TILE, 3) and np.array_equal(scan, direct), 'the scan condition is the slide tile at the place, bit for bit'
    assert got['scan'][1] == 1.0 and all(t.shape == (TILE, TILE, 3) and t.dtype == np.uint8 for t, _ in got.values())
    assert len({p.window for p in places}) * 2 == len(places) and all(p.unit == place.slide for p in places), 'two places a window, the cell is the unit'
    keep: Tuple[str, ...] = ('scan', 'twin:ood-soft', 'x1.05', 'x1.07', 'x1.12', 'r+2', 'r+5')
    kept: DenseSource = DenseSource(device, replace(run, dense=replace(run.dense, keep=keep)))
    assert kept.conditions == keep, 'a keep list fixes the conditions and their order'
    return f'cell {place.slide}: {len(places)} places, 22 conditions, the scan condition equals tile_at bit for bit; a keep list gives its own conditions'


_TESTS = [t for n, t in sorted(globals().items()) if n.startswith('t_')]


def main() -> int:
    fn: Callable[[], str]
    for fn in _TESTS:
        check(fn.__name__[4:].replace('_', ' '), fn)
    failed: List[str] = [n for n, e in _RESULTS if e is not None]
    print(f'\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed')
    if failed:
        print('failed: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
