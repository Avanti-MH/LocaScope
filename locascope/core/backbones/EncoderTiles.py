'''The tile each encoder reads its level with, at its own size (px of the level, 1:1). One table for the arm grammar (no torch),
the tile encoders and the CoAE config: an encoder not listed reads DEFAULT_TILE.'''
from typing import Dict

DEFAULT_TILE: int = 256
#: registered FM name -> its own tile (px). UNI: 224 = its training input, 14 x 14 patches of 16 px, read without a resize.
ENCODER_TILES: Dict[str, int] = {'uni': 224}

def own_tile(name: str) -> int:
    """The tile the FM `name` reads by default (`DEFAULT_TILE` when it is not in ENCODER_TILES)."""
    return int(ENCODER_TILES.get(name, DEFAULT_TILE))

__all__ = ['DEFAULT_TILE', 'ENCODER_TILES', 'own_tile']
