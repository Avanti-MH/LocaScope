'''HestFt: fine-tune HEST's tissue segmenter (DeepLabV3-R50) on labels made offline from HEST's mask and an anchored, user-tuned part of uni2_pca's.

At inference one model runs once, at HEST's own cost: the same `HestSegmenter` with `model.weights` at the new checkpoint. See Config.py for the idea
and the data, Teacher.py for the labels (their uni2 part comes from `core/tiles/MaskPostprocess`), Crops.py, Augment.py, Losses.py, Model.py for training,
Metrics.py and evaluate.py for what is reported. Imported by full name (`locascope.training.HestFt.train`).

The three registries (strategies chosen by a config string): ANCHORS (which extra components the teacher accepts), SAMPLERS (where crops are centred),
AUGMENTS (how a training batch is changed).
'''
from locascope.training.HestFt.Augment import AUGMENTS            # noqa: F401
from locascope.training.HestFt.Crops import SAMPLERS              # noqa: F401
from locascope.training.HestFt.Teacher import ANCHORS             # noqa: F401
