"""Test 3: the query pixels. Needs the set of test 2 (`results/tests/datasets/a`)."""
from __future__ import annotations

import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from locascope.core.slides.SlideReader import SlideReader

from ExpAndVisualization.core.evalsets.context import DATASET, QueryContext, load_geometry
from ExpAndVisualization.core.evalsets.domains import make_domain
from ExpAndVisualization.core.evalsets.queries import tile_queries
from ExpAndVisualization.core.evalsets.sets import EvalSet
from ExpAndVisualization.core.paths import TEST_OUT
from ExpAndVisualization.core.slides.photos import PhotoTile, tiles_at
from ExpAndVisualization.core.slides.reading import grey_np, open_slide
from ExpAndVisualization.tests.harness import Checks


def main() -> int:
    ck: Checks = Checks('queries')
    es: EvalSet = EvalSet.load(TEST_OUT / 'datasets' / 'a')
    q: pd.Series = es.queries.iloc[0]
    reader: SlideReader = open_slide(str(q['slide']), DATASET)
    ctx: QueryContext = QueryContext(q, reader, load_geometry(q, reader, DATASET))
    got: Dict[str, Optional[Tuple[np.ndarray, float]]] = tile_queries(ctx, ['photo:raw', 'photo:H'])
    tiles: Optional[List[PhotoTile]] = tiles_at(ctx.geo, str(q['slide']), int(q['index']), int(q['tile_y']), int(q['tile_x']))
    assert tiles is not None
    raw_direct: np.ndarray = np.ascontiguousarray(np.rot90(tiles[-1].rgb, int(tiles[-1].turn)))
    ck.ok(got['photo:raw'] is not None and bool(np.array_equal(got['photo:raw'][0], raw_direct)), 'photo:raw is the tile tiles_at cuts, bit for bit')   # type: ignore[index]
    ck.ok(got['photo:H'] is not None and bool(np.array_equal(got['photo:H'][0], tiles[0].rgb)), 'photo:H is the H tile tiles_at cuts, bit for bit')           # type: ignore[index]
    wsi: Optional[np.ndarray] = ctx.wsi_image()
    ck.ok(wsi is not None, 'the scan covers the photo')
    if wsi is not None:
        valid: np.ndarray = ctx.geo.valid
        ncc: float = float(np.corrcoef(grey_np(ctx.geo.real)[valid], grey_np(wsi)[valid])[0, 1])
        ck.close(ncc, float(q['ncc']), 1e-6, 'the wsi image correlates with the photo as PhotoGeometry.ncc says')
        a: Optional[np.ndarray] = make_domain('sim-ad-chroma4#0').image(ctx)
        b: Optional[np.ndarray] = make_domain('sim-ad-chroma4#0').image(ctx)
        c: Optional[np.ndarray] = make_domain('sim-ad-chroma4#1').image(ctx)
        ck.ok(a is not None and b is not None and c is not None and bool(np.array_equal(a, b)), 'a simulator draw is reproducible')
        ck.ok(a is not None and c is not None and not bool(np.array_equal(a, c)), 'another draw is another image')
    idt: Optional[Tuple[np.ndarray, float]] = tile_queries(ctx, ['wsi:raw'])['wsi:raw']
    ck.ok(idt is not None and bool(np.array_equal(idt[0], ctx.scan_tile())), 'wsi:raw is the positive scan tile')
    refused: bool = False
    try:
        tile_queries(ctx, ['photo:invH'])
    except ValueError:
        refused = True
    ck.ok(refused, 'invH is the geometry of a WSI-side image: photo:invH is refused')
    wsi_grid: Optional[Tuple[np.ndarray, float]] = tile_queries(ctx, ['wsi:invH'])['wsi:invH']
    ck.ok(wsi is None or wsi_grid is not None, 'wsi:invH is the scan warped onto the photo, cut like a photo (a tile where the scan covers the photo)')
    refused_h: bool = False
    try:
        tile_queries(ctx, ['wsi:H'])
    except ValueError:
        refused_h = True
    ck.ok(refused_h, 'H is the geometry back on the scan\'s grid of a photo-side image: wsi:H is refused (it is wsi:invH-H)')
    refused_ih: bool = False
    try:
        tile_queries(ctx, ['photo:invH-H'])
    except ValueError:
        refused_ih = True
    ck.ok(refused_ih, 'invH-H is the geometry back on the scan\'s grid of a WSI-side image: photo:invH-H is refused (it is photo:H)')
    wsi_back: Optional[Tuple[np.ndarray, float]] = tile_queries(ctx, ['wsi:invH-H'])['wsi:invH-H']
    ck.ok(wsi is None or wsi_back is None or wsi_back[1] == 1.0, 'wsi:invH-H is the H tile of the scan warped onto the photo (magnification 1)')
    return ck.finish()


if __name__ == '__main__':
    sys.exit(main())
