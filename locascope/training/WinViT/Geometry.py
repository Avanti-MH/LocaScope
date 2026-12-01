'''Where a synthetic training photo stands on its slide: the placers of `Visits.fov_stream` (`PLACERS`), each a `Visits.Placer`.

    lattice    the FoV stays where the draw put it, on the slide's lattice (what `WinEmbed` trains)
    subtile    `SubTileJitter`: the FoV moved by a sub-tile amount, so that the photo's tile grid stands at every sub-tile phase of the slide's lattices
'''
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from locascope.core.query_sim.FovSupply import FovSupply
from locascope.training.WinEmbed.Visits import Placer

#: the tile stage 2 cuts the photo into (px)
TILE: int = 256


class SubTileJitter:
    '''A `Visits.Placer`: the FoV moved by (dx, dy), each uniform over the level-0 px of ONE tile of the level it is searched at, so that the photo's
    tile grid stands at every sub-tile phase of the slide's lattices with equal chance. When the moved reserve does not fit it is tried one tile back
    on x, on y, on both (the same phase); when none fits the FoV stays where it was (counted in `kept`).'''

    def __init__(self, tile: int = TILE) -> None:
        self.tile: int = int(tile)
        self.moved: int = 0
        self.kept: int = 0

    def __call__(self, supply: FovSupply, meta: Any, rng: np.random.Generator) -> Any:
        t: int = int(round(self.tile * float(meta.ds)))                 # a tile's side in level-0 px
        dx: int = int(rng.integers(0, t))
        dy: int = int(rng.integers(0, t))
        for ox, oy in ((0, 0), (-t, 0), (0, -t), (-t, -t)):
            out: Optional[Any] = supply.shifted(meta, dx + ox, dy + oy)
            if out is not None:
                self.moved += 1
                return out
        self.kept += 1
        return meta

    def line(self) -> str:
        '''What the epoch did, for the log.'''
        return f'placed: moved {self.moved} kept {self.kept}'


#: placer name -> a factory of the `Visits.Placer` (None: the FoV stays on the lattice, as `WinEmbed` trains)
PLACERS: Dict[str, Callable[[], Optional[Placer]]] = {'lattice': lambda: None, 'subtile': SubTileJitter}
