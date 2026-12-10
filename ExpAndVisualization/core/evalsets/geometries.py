"""The geometries of a query source `<domain>:<geometry>`: the names, and the key of `core.slides.photos.geometry_queries` each stands for (no torch).

    raw (NATIVE: the image as its producer makes it, no H / H^-1: the photo turned to the scan's quarter turn; for `wsi` the positive scan tile itself; for `sim-<k>` the
                   simulator's OWN FoV, drawn as WinViT's training FoVs are, `SimDomain.native`) |
    invH (a WSI-side image warped by H^-1 into the photo's geometry: its own scale and residual angle, turned to the right quarter turn: the conclusions) |
    H (a photo-side image warped by H, onto the scan's grid: a ceiling) |
    invH-H (a WSI-side image warped by H^-1 into the photo's geometry and by H back onto the scan's grid: H(H^-1(<domain>)), a ceiling) |
    H*s<f> | invH-H*s<f> (H magnified by f) | H*r<d> | invH-H*r<d> (H turned d degrees more) | H-angle | H-scale (the photo's angle / scale put right)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


@dataclass(frozen=True)
class Geometry:
    key: Callable[[str], str]        # the argument (what follows the prefix) -> the key of `photos.geometry_queries`
    step: Optional[int] = None       # its step on the family's lightness ramp (0 dark, 1 middle, 2 light); None = a `*` geometry, which takes the step after its base
    label: str = ''                  # its legend text (mathtext for symbols; a literal brace doubled, it goes through `str.format`), `{}` the domain; '' = `<head>({})`


#: prefix -> the geometry it names (the argument is what follows the prefix)
GEOMETRIES: Dict[str, Geometry] = {
    'raw': Geometry(lambda a: 'raw', 0, 'raw {}'), 'invH': Geometry(lambda a: 'raw', 1, r'$H^{{-1}}$({})'), 'H': Geometry(lambda a: 'H', 1, r'$H$({})'),
    'invH-H': Geometry(lambda a: 'H', 2, r'$H$($H^{{-1}}$({}))'), 'H-angle': Geometry(lambda a: 'H-angle', 1), 'H-scale': Geometry(lambda a: 'H-scale', 1),
    'H*s': Geometry(lambda a: f'H*s{float(a):.2f}'), 'H*r': Geometry(lambda a: f'H*r{int(a):+d}'),
    'invH-H*s': Geometry(lambda a: f'H*s{float(a):.2f}'), 'invH-H*r': Geometry(lambda a: f'H*r{int(a):+d}')}


def split_source(source: str) -> Tuple[str, str]:
    """`(domain, geometry)` of a source `<domain>:<geometry>`."""
    domain: str
    geometry: str
    domain, _, geometry = source.partition(':')
    if not domain or not geometry:
        raise ValueError(f'source {source!r}: it is <domain>:<geometry>')
    return domain, geometry


def condition_key(geometry: str) -> str:
    """The key of `photos.geometry_queries` a geometry name stands for."""
    head: str
    star: str
    tail: str
    head, star, tail = geometry.partition('*')
    key: str = head + star + tail[:1] if star else geometry
    arg: str = tail[1:] if star else ''
    if key not in GEOMETRIES:
        raise ValueError(f'geometry {geometry!r}: the geometries are {tuple(GEOMETRIES)}')
    return GEOMETRIES[key].key(arg)
