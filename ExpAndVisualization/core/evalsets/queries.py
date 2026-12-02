"""The pixels of the evaluation set's queries, in memory only: what a query looks like in a domain (`core.evalsets.domains.DOMAINS`) and in a geometry
(`core.evalsets.geometries.GEOMETRIES`).

A query source is `<domain>:<geometry>` (the domains: `domains.py`; the geometries: `geometries.py`). A domain is photo-side or WSI-side: the photo-sized image of a photo-side domain is
its `raw`, that of a WSI-side domain its `invH` (`grid_source`); its image back on the scan's grid is `H` of a photo-side domain, `invH-H` of a WSI-side one (`back_source`).
A native FoV is NOT pixel-paired with `photo:raw`: it has its own draw of rotation, scale, stage shift and lens, its own pixels, only the place is shared.

Every domain's image is a photo-sized image on the photo's pixel grid; it goes through the same `photos.tiles_at` the real photo does, so a simulated or
swapped photo is cut exactly as the real one is (one contract, no domain-specific cutting). Nothing here is written to disk.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, cast

import cv2
import numpy as np

from ExpAndVisualization.core.contract import TILE, Condition
from ExpAndVisualization.core.evalsets.context import NativeFov, QueryContext
from ExpAndVisualization.core.evalsets.domains import NativeDomain, domain_image, make_domain
from ExpAndVisualization.core.evalsets.geometries import condition_key, split_source
from ExpAndVisualization.core.slides.photos import PhotoGeometry, PhotoTile, geometry_queries, tiles_at


def grid_source(domain: str) -> str:
    """The source of `domain`'s photo-sized image at the photo's own scale and angle: `<domain>:raw` of a photo-side domain, `<domain>:invH` of a WSI-side one."""
    return f"{domain}:{'invH' if make_domain(domain).side == 'wsi' else 'raw'}"


def back_source(domain: str) -> str:
    """The source of `domain`'s image back on the scan's grid (the ceiling): `<domain>:H` of a photo-side domain, `<domain>:invH-H` of a WSI-side one (H(H^-1(image)))."""
    return f"{domain}:{'invH-H' if make_domain(domain).side == 'wsi' else 'H'}"


def domain_geometry(geo: PhotoGeometry, img: np.ndarray) -> PhotoGeometry:
    """The geometry of the photo with `img` as its pixels (same grid, same H): what `tiles_at` cuts from."""
    if img is geo.real:
        return geo
    return dataclasses.replace(geo, real=img, real_in_box=cv2.warpPerspective(img, geo.hb, (geo.bw, geo.bh), flags=cv2.INTER_LINEAR))



def native_source(domain: str) -> str:
    """The source `<domain>:raw` of a domain that makes its own FoV (`raw_kind` 'fov': `sim-<k>[#<j>]`): the simulator's native output, not pixel-paired with `photo:raw`."""
    if make_domain(domain).raw_kind != 'fov':
        raise ValueError(f'{domain}: it makes no FoV of its own (raw_kind {make_domain(domain).raw_kind!r}), so it has no native source')
    return f'{domain}:raw'


def domain_native(ctx: QueryContext, domain: str) -> Optional[NativeFov]:
    """The own FoV of `domain` for this query (made once): None where its read runs off the slide."""
    if domain not in ctx.natives:
        made: NativeDomain = cast(NativeDomain, make_domain(domain))
        if made.raw_kind != 'fov':
            raise ValueError(f'{domain}: it makes no FoV of its own (raw_kind {made.raw_kind!r})')
        ctx.natives[domain] = made.native(ctx)
    return ctx.natives[domain]


def domain_conditions(ctx: QueryContext, domain: str) -> Optional[Dict[str, Condition]]:
    """The conditions (`photos.geometry_queries`) of the query's tile in `domain`; None where the domain has no image or the H tile is not covered."""
    if domain not in ctx.conds:
        img: Optional[np.ndarray] = domain_image(ctx, domain)
        got: Optional[Dict[str, Condition]] = None
        if img is not None:
            tiles: Optional[List[PhotoTile]] = tiles_at(domain_geometry(ctx.geo, img), str(ctx.q['slide']), int(ctx.q['index']), int(ctx.q['tile_y']),
                                                        int(ctx.q['tile_x']))
            if tiles is not None:
                got = geometry_queries(tiles)
        ctx.conds[domain] = got
    return ctx.conds[domain]


def tile_queries(ctx: QueryContext, sources: Sequence[str]) -> Dict[str, Optional[Condition]]:
    """Per source `<domain>:<geometry>` the query tile (uint8 [256, 256, 3] at the right quarter turn) and its magnification; None where the source has none
    (no image: the scan does not cover the photo; the geometry does not exist for this photo). `raw` is the domain's native image (`raw_kind`): the photo's tile of a photo-side
    domain, the positive scan tile itself of `wsi`, the tile of the simulator's own FoV (`NativeFov.tile`, magnification its scale) of `sim-<k>`; `invH` is a WSI-side domain's
    photo-sized geometry."""
    out: Dict[str, Optional[Condition]] = {}
    source: str
    for source in sources:
        domain: str
        geometry: str
        domain, geometry = split_source(source)
        side: str = make_domain(domain).side
        kind: str = make_domain(domain).raw_kind
        if geometry == 'raw' and kind == 'scan':
            out[source] = (ctx.scan_tile(), 1.0)
            continue
        if geometry == 'raw' and kind == 'fov':
            nat: Optional[NativeFov] = domain_native(ctx, domain)
            out[source] = None if nat is None else (nat.tile(), nat.scale)
            continue
        if geometry == 'raw' and kind == 'none':
            raise ValueError(f'{source}: {domain} has no raw (the photo-sized image is {domain}:invH)')
        if geometry == 'invH' and side != 'wsi':
            raise ValueError(f'{source}: invH is the geometry of a WSI-side image, the photo-side {domain} is {domain}:raw')
        back: str = back_source(domain).partition(':')[2]
        if geometry.partition('*')[0] in ('H', 'invH-H') and geometry.partition('*')[0] != back:
            raise ValueError(f'{source}: the geometry back on the scan\'s grid of {domain} is {back} (`back_source`)')
        key: str = condition_key(geometry)
        conds: Optional[Dict[str, Condition]] = domain_conditions(ctx, domain)
        out[source] = None if conds is None else conds.get(key)
    return out


def fov_queries(ctx: QueryContext, sources: Sequence[str]) -> Dict[str, Optional[np.ndarray]]:
    """Per source the whole-photo query: `raw` (photo-side domain) / `invH` (WSI-side domain) the photo-sized image turned to the right quarter turn, `H` (photo-side) / `invH-H` (WSI-side) the largest centred block of `rows_h x cols_h` tiles
    of the image on the scan's grid; `raw` of a simulator is its own whole FoV, upright (`NativeFov.upright`). None where the domain has no image or the block does not exist."""
    out: Dict[str, Optional[np.ndarray]] = {}
    rows_h: int = int(ctx.q['rows_h'])
    cols_h: int = int(ctx.q['cols_h'])
    source: str
    for source in sources:
        domain: str
        geometry: str
        domain, geometry = split_source(source)
        if geometry == 'raw' and make_domain(domain).raw_kind == 'fov':          # the simulator's own FoV, upright: no photo-sized image is involved
            nat: Optional[NativeFov] = domain_native(ctx, domain)
            out[source] = None if nat is None else nat.upright
            continue
        img: Optional[np.ndarray] = domain_image(ctx, domain)
        if img is None:
            out[source] = None
        elif geometry == grid_source(domain).partition(':')[2]:
            out[source] = np.ascontiguousarray(np.rot90(img, ctx.geo.k_raw))
        elif geometry == back_source(domain).partition(':')[2]:
            g: PhotoGeometry = domain_geometry(ctx.geo, img)
            uvz: np.ndarray = g.hb @ np.array([img.shape[1] / 2.0, img.shape[0] / 2.0, 1.0])
            v0: int = int(round(float(uvz[1] / uvz[2]) - rows_h * TILE / 2.0))
            u0: int = int(round(float(uvz[0] / uvz[2]) - cols_h * TILE / 2.0))
            fits: bool = rows_h > 0 and cols_h > 0 and v0 >= 0 and u0 >= 0 and v0 + rows_h * TILE <= g.bh and u0 + cols_h * TILE <= g.bw
            out[source] = np.ascontiguousarray(g.real_in_box[v0:v0 + rows_h * TILE, u0:u0 + cols_h * TILE]) if fits else None
        else:
            raise ValueError(f'{source}: a whole-photo query has the geometries {grid_source(domain)!r} and {back_source(domain)!r}')
    return out
