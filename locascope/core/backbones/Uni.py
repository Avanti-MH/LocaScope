'''UNI (MahmoodLab/UNI, v1: ViT-L/16, 1024-d, CLS only) as a TileEncoder.

Its own tile is 224 px (EncoderTiles.ENCODER_TILES): the level is read 1:1, 14 x 14 patches of 16 px, no resize, no crop, no
position-embedding resampling; the card's Resize(224) is the identity on such a tile. The build recipe is Uni2.py's
_TIMM_KWARGS[UNI_ARCH] and the encoder is Uni2Encoder, which builds the arch its config names from that table.
Gated repo: HF_TOKEN_UNI or HF_TOKEN (huggingface_hub reads it at each call).
'''
from __future__ import annotations
import os
from dataclasses import dataclass, field
from locascope.core.backbones.Uni2 import UNI_ARCH, Uni2EncoderConfig      # sets HF_HOME, loads .env, imports timm
from locascope.core.backbones.TileEncoder import TransformConfig
from locascope.core.config.ConfigIdentity import ModelConfig, register

if os.environ.get('HF_TOKEN_UNI'):
    os.environ['HF_TOKEN'] = os.environ['HF_TOKEN_UNI']

@register('uni')
@dataclass(frozen=True)
class UniEncoderConfig(Uni2EncoderConfig):
    model: ModelConfig = field(default_factory=lambda: ModelConfig(source='timm', arch=UNI_ARCH, dtype='fp16'))
    transform: TransformConfig = field(default_factory=lambda: TransformConfig(scale_size=224, crop_size=224, interpolation='bilinear'))
    BASELINE = {'model': 'ModelConfig', 'transform': 'TransformConfig', 'head': '', 'pooling': 'cls'}
    POOLINGS = {'': 'cls', 'cls': 'cls', 'cls_avg': 'cls_avg', 'cls_std': 'cls_std', 'rings3': 'rings3',
                'grid2x2': 'grid2x2', 'grid7x7': 'grid7x7', 'tokens': 'tokens'}
