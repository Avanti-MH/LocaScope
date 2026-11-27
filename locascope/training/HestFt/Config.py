'''Every setting of a HestFt run, one dataclass and a recipe table (`RECIPES`).

HestFt fine-tunes HEST's DeepLabV3 (the `hest` mask recipe) on labels made OFFLINE from two masks that are already cached: HEST's
(ds 4) and uni2_pca's (ds 14). The labels (Teacher.py) are tissue where HEST says tissue or an anchored uni2_pca component does,
background where both say background, and IGNORED where neither can be trusted. At inference nothing changes: the same network, the
same plane read, the same ds 4; only `model.weights` points at the new checkpoint, so one model runs once, at HEST's own cost.

    cfg = RECIPES['v1']                      # 50 Ki67 + 50 HE training slides, 10 + 10 validation slides
    run = f'result/<job>/hestft-{cfg.identity_id()}'

DATA (the user, 2026-11-22): the training slides are 50 Ki67 and 50 HE drawn with `split_seed` from `train_set` (`@pure-train`), the
validation slides 10 + 10 from `val_set` (`@pure-val`). No slide of ki67_with_photo is read (Slides.py refuses one), no photo is read,
and there is no test split: the decision is the user looking at the masks in the demo.
'''
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from locascope.core.config.ConfigIdentity import IdentifiedConfig, register
from locascope.core.tiles.MaskPostprocess import MaskPostConfig

AMP_MODES: Tuple[str, ...] = ('bf16', 'fp32')


@dataclass(frozen=True)
class TeacherFixConfig(IdentifiedConfig):
    """The teacher's four label fixes (user 2026-11-22); every default reproduces the teacher before them, so a recipe that does not
    name one keeps its id (BASELINE). Colours are OpenCV HSV (H 0..179, S and V 0..255) on a thumbnail of `thumb_ds`.

    A `anchor_px`: with `HestFtConfig.anchor == 'near'`, an extra cell is accepted when HEST tissue lies within this many level-0 px.
    B `ink`: extra cells HEST does not hold whose thumbnail share of ink pixels reaches `ink_frac` become BACKGROUND (ink pixel: V <=
      `ink_black_v`, or hue in [`ink_hue_lo`, `ink_hue_hi`] with S >= `ink_s_min` and V <= `ink_v_max`).
    C `edge`: extra blobs that touch the plane's border and are thin (shorter bounding-box side <= `edge_width_px` level-0 px, long side
      >= `edge_aspect` times it) become BACKGROUND where HEST holds nothing.
    D `blank`: accepted extra cells whose grey thumbnail has a standard deviation under `blank_std` are IGNORED."""
    anchor_px:    int = 0
    ink:          bool = False
    ink_frac:     float = 0.25
    ink_hue_lo:   int = 35
    ink_hue_hi:   int = 130
    ink_s_min:    int = 80
    ink_v_max:    int = 140
    ink_black_v:  int = 50
    edge:         bool = False
    edge_aspect:  float = 5.0
    edge_width_px: int = 300
    blank:        bool = False
    blank_std:    float = 4.0
    thumb_ds:     float = 16.0                     # the thumbnail B and D read

    BASELINE = {'anchor_px': 0, 'ink': False, 'ink_frac': 0.25, 'ink_hue_lo': 35, 'ink_hue_hi': 130, 'ink_s_min': 80, 'ink_v_max': 140,
                'ink_black_v': 50, 'edge': False, 'edge_aspect': 5.0, 'edge_width_px': 300, 'blank': False, 'blank_std': 4.0,
                'thumb_ds': 16.0}

    def __post_init__(self) -> None:
        if min(self.anchor_px, self.edge_width_px) < 0 or self.edge_aspect < 1.0 or self.thumb_ds <= 0 or not 0.0 < self.ink_frac <= 1.0:
            raise ValueError(f'anchor_px / edge_width_px >= 0, edge_aspect >= 1, thumb_ds > 0, 0 < ink_frac <= 1; got {self}')


@register('hest-ft')
@dataclass(frozen=True)
class HestFtConfig(IdentifiedConfig):
    """One fine-tuning run: the teacher's masks and anchor, the slides, the crops, the augmentation, the optimiser.

    `base_recipe` is the network being fine-tuned and the teacher's first mask; `extra_recipe` the second (both `MASK_RECIPES`
    names, read from the cache job `teacher_cache`, never made here). `anchor` names the strategy that decides which extra components
    are accepted (Teacher.ANCHORS), `band_px` the ignore band in ds 4 px (ceil(14 / 4) = one uni2 cell). `sampler` and `augment` name
    strategies too (Crops.SAMPLERS, Augment.AUGMENTS). `train_parts` are the parameter prefixes that learn; every BatchNorm is frozen.
    `ink_edits` is the directory of the user's hand-painted ink (one `slide=<stem>.json` a slide, written by the demo's scalescope): the
    cells inside a slide's painted shapes are BACKGROUND, over HEST and uni2_pca alike, applied last (over the fixes A-D too); '' = not
    used (Teacher.labels_id adds each slide's edit content to the labels id when it is set). The directory is in the run id.
    `scales` are the ds the crops are read at (the user, 2026-11-23: multi-scale training, ds 4, 8 and 16): every scale gets `crops_per_slide`
    crops, read as the deployed plane at that ds, with the ds 4 labels pooled to it (Teacher.Labels.coarsen); evaluation makes each
    checkpoint's masks at every scale. (4.0,) = the single-scale run of v1.
    `teacher_cache` and `workers` say where and how fast, not what: NOT_IDENTITY."""
    base_recipe:  str = 'hest'
    extra_recipe: str = 'uni2_pca'
    post:         MaskPostConfig = field(default_factory=MaskPostConfig)   # how the extra mask is made from its stored PC1 (defaults = today's uni2_pca)
    fix:          TeacherFixConfig = field(default_factory=TeacherFixConfig)   # the teacher's four label fixes (defaults = no fix)
    ink_edits:    str = ''                         # the directory of the user's hand-painted ink files (InkEdits.py; '' = none): their cells are BACKGROUND
    train_set:    str = '@pure-train'
    val_set:      str = '@pure-val'
    n_train_per_stain: int = 50                    # slides drawn a stain (Ki67, HE) from train_set
    n_val_per_stain:   int = 10                    # ... from val_set
    split_seed:   int = 0                          # the fixed seed of both draws
    teacher_cache: str = 'Masks'                   # the cache job the two masks are read from (NOT_IDENTITY)
    anchor:       str = 'cells'
    anchor_frac:  float = 0.5                      # an extra cell counts as "has base" when base covers this share of it
    min_anchor_cells: int = 49                     # extra cells with base a component needs to be accepted (uni2_pca's morph_kernel ** 2)
    band_px:      int = 4
    crop:         int = 512
    crops_per_slide:     int = 96
    val_crops_per_slide: int = 32
    scales:       Tuple[float, ...] = (4.0,)       # the ds each crop is read at; every scale gets `crops_per_slide` crops; a whole multiple of the labels' ds 4
    sampler:      str = 'added-edge-uniform'
    sampler_mix:  Tuple[float, float, float] = (0.4, 0.3, 0.3)     # share of the crops on the added area, on HEST's edge, uniform
    augment:      str = 'geom+hed'
    train_parts:  Tuple[str, ...] = ('backbone.layer4', 'classifier')
    iters:        int = 8000
    batch:        int = 16
    lr_head:      float = 1e-4
    lr_layer4:    float = 1e-5
    weight_decay: float = 1e-4
    amp:          str = 'bf16'
    eval_every:   int = 1000
    warmup:       int = 200
    seed:         int = 0
    workers:      int = 12                         # processes reading slides (NOT_IDENTITY)

    BASELINE = {'base_recipe': 'hest', 'extra_recipe': 'uni2_pca', 'post': 'MaskPostConfig', 'fix': 'TeacherFixConfig', 'ink_edits': '',
                'train_set': '@pure-train', 'val_set': '@pure-val', 'n_train_per_stain': 50, 'n_val_per_stain': 10, 'split_seed': 0,
                'anchor': 'cells', 'anchor_frac': 0.5, 'min_anchor_cells': 49, 'band_px': 4, 'crop': 512, 'crops_per_slide': 96,
                'val_crops_per_slide': 32, 'scales': (4.0,), 'sampler': 'added-edge-uniform', 'sampler_mix': (0.4, 0.3, 0.3), 'augment': 'geom+hed',
                'train_parts': ('backbone.layer4', 'classifier'), 'iters': 8000, 'batch': 16, 'lr_head': 1e-4,
                'lr_layer4': 1e-5, 'weight_decay': 1e-4, 'amp': 'bf16', 'eval_every': 1000, 'warmup': 200, 'seed': 0}
    NOT_IDENTITY = ('teacher_cache', 'workers')

    def __post_init__(self) -> None:
        if self.amp not in AMP_MODES:
            raise ValueError(f'amp must be one of {AMP_MODES}, got {self.amp!r}')
        if len(self.sampler_mix) != 3 or abs(sum(self.sampler_mix) - 1.0) > 1e-6:
            raise ValueError(f'sampler_mix must be three shares that sum to 1, got {self.sampler_mix!r}')
        if not self.scales or min(self.scales) <= 0 or len(set(self.scales)) != len(self.scales):
            raise ValueError(f'scales must be distinct positive ds values, got {self.scales!r}')
        if self.batch % 2:
            raise ValueError(f'batch must be even (half Ki67, half HE), got {self.batch}')


#: one recipe, overwritten when the settings change (the user's rule); `smoke` is the same run cut to a few slides and steps
RECIPES: Dict[str, HestFtConfig] = {
    'v1': HestFtConfig(
        base_recipe='hest', extra_recipe='uni2_pca',
        post=MaskPostConfig(threshold=0.5, otsu=False, close=6, open=15, fill_holes=False, min_blob_cells=2, refine='guided',
                            refine_ds=16.0, refine_radius=8, refine_eps=5e-4, refine_band=8, refine_sat=None),   # the demo's tuned line (thumbnail ds 16)
        train_set='@pure-train', val_set='@pure-half-val',   # user 2026-11-22: val = @pure-half-val (10 Ki67 + 10 HE)
        n_train_per_stain=50, n_val_per_stain=10, split_seed=0, teacher_cache='Masks',
        anchor='cells', anchor_frac=1e-6, min_anchor_cells=1, band_px=4,     # user 2026-11-22: a component HEST touches at all is accepted
        fix=TeacherFixConfig(anchor_px=0, ink=False, ink_frac=0.25, ink_hue_lo=35, ink_hue_hi=130, ink_s_min=80, ink_v_max=140,
                             ink_black_v=50, edge=False, edge_aspect=5.0, edge_width_px=300, blank=False, blank_std=4.0, thumb_ds=16.0),
        ink_edits='',
        crop=512, crops_per_slide=96, val_crops_per_slide=32,
        sampler='added-edge-uniform', sampler_mix=(0.4, 0.3, 0.3), augment='geom+hed',
        train_parts=('backbone.layer4', 'classifier'),
        iters=3000, batch=16, lr_head=1e-4, lr_layer4=1e-5, weight_decay=1e-4, amp='bf16',   # user 2026-11-22: 5 epochs: 100 slides x 96 crops = 9600 crops / batch 16 = 600 steps an epoch
        eval_every=300, warmup=200, seed=0, workers=12, scales=(4.0,)),
    'smoke': HestFtConfig(
        base_recipe='hest', extra_recipe='uni2_pca',
        post=MaskPostConfig(threshold=0.5, otsu=False, close=7, open=7, fill_holes=False, min_blob_cells=0, refine='',
                            refine_ds=16.0, refine_radius=8, refine_eps=1e-3, refine_band=8, refine_sat=None),
        train_set='@pure-train', val_set='@pure-val',
        n_train_per_stain=2, n_val_per_stain=2, split_seed=0, teacher_cache='Masks',
        anchor='cells', anchor_frac=0.5, min_anchor_cells=49, band_px=4,
        fix=TeacherFixConfig(anchor_px=0, ink=False, ink_frac=0.25, ink_hue_lo=35, ink_hue_hi=130, ink_s_min=80, ink_v_max=140,
                             ink_black_v=50, edge=False, edge_aspect=5.0, edge_width_px=300, blank=False, blank_std=4.0, thumb_ds=16.0),
        ink_edits='',
        crop=512, crops_per_slide=16, val_crops_per_slide=8,
        sampler='added-edge-uniform', sampler_mix=(0.4, 0.3, 0.3), augment='geom+hed',
        train_parts=('backbone.layer4', 'classifier'),
        iters=200, batch=16, lr_head=1e-4, lr_layer4=1e-5, weight_decay=1e-4, amp='bf16',
        eval_every=100, warmup=20, seed=0, workers=8, scales=(4.0,)),
    # the user's multi-scale retraining (2026-11-23): the teacher fixes A-D (near anchor 512 px, ink -> background, thin border lines
    # -> background, near-blank added cells -> ignore), his hand-painted ink, and crops at ds 4, 8 and 16.
    # 100 slides x 96 crops x 3 scales / batch 16 = 1800 steps an epoch; 5 epochs = 9000
    'v2': HestFtConfig(
        base_recipe='hest', extra_recipe='uni2_pca',
        post=MaskPostConfig(threshold=0.5, otsu=False, close=6, open=15, fill_holes=False, min_blob_cells=2, refine='guided',
                            refine_ds=16.0, refine_radius=8, refine_eps=5e-4, refine_band=8, refine_sat=None),
        train_set='@pure-train', val_set='@pure-half-val',
        n_train_per_stain=50, n_val_per_stain=10, split_seed=0, teacher_cache='Masks',
        anchor='near', anchor_frac=1e-6, min_anchor_cells=1, band_px=4,
        fix=TeacherFixConfig(anchor_px=512, ink=True, ink_frac=0.25, ink_hue_lo=35, ink_hue_hi=130, ink_s_min=80, ink_v_max=140,
                             ink_black_v=50, edge=True, edge_aspect=5.0, edge_width_px=300, blank=True, blank_std=4.0, thumb_ds=16.0),
        ink_edits='/work/u26130998/result/MaskEdits/ink',
        crop=512, crops_per_slide=96, val_crops_per_slide=32, scales=(4.0, 8.0, 16.0),
        sampler='added-edge-uniform', sampler_mix=(0.4, 0.3, 0.3), augment='geom+hed',
        train_parts=('backbone.layer4', 'classifier'),
        iters=9000, batch=16, lr_head=1e-4, lr_layer4=1e-5, weight_decay=1e-4, amp='bf16',
        eval_every=900, warmup=200, seed=0, workers=12),
    # the smoke of v2: the smoke's size, crops at three scales
    'smoke-ms': HestFtConfig(
        base_recipe='hest', extra_recipe='uni2_pca',
        post=MaskPostConfig(threshold=0.5, otsu=False, close=7, open=7, fill_holes=False, min_blob_cells=0, refine='',
                            refine_ds=16.0, refine_radius=8, refine_eps=1e-3, refine_band=8, refine_sat=None),
        train_set='@pure-train', val_set='@pure-val',
        n_train_per_stain=2, n_val_per_stain=2, split_seed=0, teacher_cache='Masks',
        anchor='cells', anchor_frac=0.5, min_anchor_cells=49, band_px=4,
        fix=TeacherFixConfig(anchor_px=0, ink=False, ink_frac=0.25, ink_hue_lo=35, ink_hue_hi=130, ink_s_min=80, ink_v_max=140,
                             ink_black_v=50, edge=False, edge_aspect=5.0, edge_width_px=300, blank=False, blank_std=4.0, thumb_ds=16.0),
        ink_edits='',
        crop=512, crops_per_slide=16, val_crops_per_slide=8, scales=(4.0, 8.0, 16.0),
        sampler='added-edge-uniform', sampler_mix=(0.4, 0.3, 0.3), augment='geom+hed',
        train_parts=('backbone.layer4', 'classifier'),
        iters=200, batch=16, lr_head=1e-4, lr_layer4=1e-5, weight_decay=1e-4, amp='bf16',
        eval_every=100, warmup=20, seed=0, workers=8),
}
