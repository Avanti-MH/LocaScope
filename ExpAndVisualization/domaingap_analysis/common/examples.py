"""The image dump of the example figures (C1 `swap_examples`, A `gain_examples`): for each chosen place of an evaluation set, one PNG per image, at its native pixels, nothing drawn on it
(PIL save). The images come from the existing domain code (`core.evalsets.domains.domain_image`, `core.evalsets.queries.fov_queries`, one `QueryContext` a place); no image is rendered
here. A figure names its places and its images; this module only writes them. It registers nothing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

if TYPE_CHECKING:
    from ExpAndVisualization.core.evalsets.context import QueryContext

#: one chosen place: (file-name prefix, qid, text added to the line printed for the place)
Place = Tuple[str, str, str]
Render = Callable[['QueryContext'], Optional[np.ndarray]]


@dataclass(frozen=True)
class ExampleImage:
    """One image of a place: `name` is the last part of its file name, `render` makes it from the place's `QueryContext` (None where the place has no such image)."""
    name: str
    render: Render


def domain_picture(domain: str, name: str = '') -> ExampleImage:
    """The photo-sized image of `domain` as `domain_image` makes it (the photo as it was taken, the WSI-side images on the photo's grid, not turned); `name` defaults to the domain."""
    from ExpAndVisualization.core.evalsets.domains import domain_image             # noqa: PLC0415

    def render(ctx: QueryContext) -> Optional[np.ndarray]:
        return domain_image(ctx, domain)

    return ExampleImage(name or domain, render)


def source_picture(source: str, name: str = '') -> ExampleImage:
    """The whole-photo query of `source` (`<domain>:<geometry>`) as the scorer receives it (`fov_queries`: `<domain>:invH` / `photo:raw` turned to the known quarter turn, `<sim>:raw` the
    simulator's own FoV of this query, upright); `name` defaults to the source with ':' as '-'."""
    from ExpAndVisualization.core.evalsets.queries import fov_queries              # noqa: PLC0415

    def render(ctx: QueryContext) -> Optional[np.ndarray]:
        return fov_queries(ctx, [source])[source]

    return ExampleImage(name or source.replace(':', '-'), render)


def write_examples(tag: str, evalset: str, places: Sequence[Place], images: Sequence[ExampleImage], out: Path) -> List[Path]:
    """One PNG per (place, image) in `out`: `<prefix>_<slide8>_<index>_<image name>.png` (`<slide8>` the first 8 characters of the slide name), the image at its native pixels. `places`
    are reported queries of the evaluation set `evalset` (`EvalSet.reported`); a place that is not one raises. An image a place does not have is said (one line, with `tag`) and not written. Returns the
    paths written, in order."""
    from ExpAndVisualization.core.evalsets.context import QueryContext, load_geometry             # noqa: PLC0415
    from ExpAndVisualization.core.evalsets.sets import EvalSet                                             # noqa: PLC0415
    from ExpAndVisualization.core.paths import EVALSET_ROOT                                                # noqa: PLC0415
    from ExpAndVisualization.core.slides.reading import open_slide                                         # noqa: PLC0415
    es: EvalSet = EvalSet.load(EVALSET_ROOT / evalset).reported()
    written: List[Path] = []
    prefix: str
    qid: str
    note: str
    for prefix, qid, note in places:
        hit: pd.DataFrame = es.queries[es.queries['qid'].astype(str) == qid]
        if not len(hit):
            raise ValueError(f'{tag}: the chosen query {qid} is not a query of {es.root.name} ({es.set_id})')
        q: pd.Series = hit.iloc[0]
        slide: str = str(q['slide'])[:8]
        index: int = int(q['index'])
        print(f'{tag}: {prefix}: {slide} #{index} (qid {qid}){note}', flush=True)
        reader: Any = open_slide(str(q['slide']), es.slide_dataset)
        ctx: QueryContext = QueryContext(q, reader, load_geometry(q, reader, es.photos))
        image: ExampleImage
        for image in images:
            img: Optional[np.ndarray] = image.render(ctx)
            if img is None:
                print(f'{tag}: {slide} index {index} has no image of {image.name} -- no file written', flush=True)
                continue
            path: Path = out / f'{prefix}_{slide}_{index}_{image.name}.png'
            Image.fromarray(img).save(path)
            written.append(path)
    return written
