"""The HEST regions of a slide, the boxes stage 2's windows live in, from the mask the real-photo job stored (read only: nothing is segmented, no
cache is written)."""
from __future__ import annotations

from typing import Any, List, Optional

from locascope.core.tiles.TissueMask import SlideMask
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker, TissueMaskConfig
from locascope.training.Card.CardConfig import RealPhotoConfig
from locascope.training.Card.Contract import TILE


def hest_regions(reader: Any, name: str, ds: float, cfg: RealPhotoConfig) -> List[Any]:
    """The HEST regions stage 2 searches: filtered, merged, patchable at 256 ds (level-0 boxes). The raw mask is the one `cfg.mask_job` stored for
    slide `name`; none stored is an error, and so is a recipe whose segmentation is not `cfg.hest_seg`."""
    recipe: TissueMaskConfig = MASK_RECIPES['hest']
    if recipe.seg_id() != cfg.hest_seg:
        raise ValueError(f"MASK_RECIPES['hest'] segments as {recipe.seg_id()}, the masks of {cfg.mask_job} were made as {cfg.hest_seg}")
    maker: MaskMaker = MaskMaker(recipe, made_by=cfg.mask_job)
    if maker.stored(name) is None:
        raise RuntimeError(f'no stored {cfg.hest_seg} mask of slide {name} in the cache of {cfg.mask_job} (nothing is segmented here)')
    mask: SlideMask = SlideMask.load(maker.entry(name).path('mask', cfg.hest_seg, '.safetensors'))
    return list(recipe.regions(reader.slide, mask).patchable(TILE * ds).tissue_regions)


def region_of(regions: List[Any], x0: float, y0: float) -> Optional[Any]:
    """The region holding level-0 (x0, y0); None when none does."""
    rg: Any
    for rg in regions:
        if rg.x <= x0 < rg.x + rg.w and rg.y <= y0 < rg.y + rg.h:
            return rg
    return None
