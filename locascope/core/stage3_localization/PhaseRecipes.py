'''The vocabulary of stage 3's arm grammar (`Grammar.py`): one recipe table per
phase, every value a small config with every field written out (test_config_identity's
recipe lint), and the matcher an extractor takes when the text names none.

    --stage3 [x<N>:]<extractor>[-<matcher>]:<fitter>-<confirmer>[-<op>...]
    --stage3 [x<N>:]<joint>:<fitter>-<confirmer>[-<op>...]

The names are fixed beforehand, not picked on real photos. `max_keypoints` is each
package's own default.'''

from typing import Dict

from locascope.core.stage3_localization.PhaseKornia import (AdalamMatcherConfig, DedodeExtractorConfig, DualSoftmaxMatcherConfig,
                                                            KeynetAffnetHardnetExtractorConfig, LoftrConfig)
from locascope.core.stage3_localization.PhaseLightGlue import (AlikedExtractorConfig, DiskExtractorConfig, LgSiftExtractorConfig, LightGlueMatcherConfig,
                                                               SuperPointExtractorConfig)
from locascope.core.stage3_localization.PhaseOpenCV import AkazeExtractorConfig, NnRatioMatcherConfig, SiftExtractorConfig
from locascope.core.stage3_localization.PhaseRoma import RomaConfig
from locascope.core.stage3_localization.PointFit import ConfirmerConfig, EccOpConfig, FitterConfig, OpConfig
from locascope.core.stage3_localization.PointMatching import ExtractorConfig, FinderConfig, MatcherConfig

#: `--stage3 <extractor>[-<matcher>]:...`
EXTRACTOR_RECIPES: Dict[str, ExtractorConfig] = {
    'sift': SiftExtractorConfig(max_keypoints=0),
    'akaze': AkazeExtractorConfig(max_keypoints=-1),
    'lgsift': LgSiftExtractorConfig(max_keypoints=4096),
    'aliked': AlikedExtractorConfig(max_keypoints=-1),
    'superpoint': SuperPointExtractorConfig(max_keypoints=None),
    'disk': DiskExtractorConfig(max_keypoints=None),
    'keynet-affnet-hardnet': KeynetAffnetHardnetExtractorConfig(max_keypoints=8000),
    'dedode-b': DedodeExtractorConfig(detector='L-C4-v2', descriptor='B-upright', max_keypoints=10000),
    'dedode-g': DedodeExtractorConfig(detector='L-C4-v2', descriptor='G-upright', max_keypoints=10000),
}

#: a joint finder (features and matching in one model) takes the place of `<extractor>[-<matcher>]`
JOINT_RECIPES: Dict[str, FinderConfig] = {
    # the measurement recipes run at the images' own size; the `-builtin` ones are each model's own way (LoFTR: long side 840, RoMa:
    # coarse 560 then upsample 864) and serve the pseudo ground truth only
    'loftr': LoftrConfig(side=0),
    'loftr-builtin': LoftrConfig(side=840),
    'roma': RomaConfig(coarse_res=0, upsample_res=0, num_samples=10000),
    'roma-builtin': RomaConfig(coarse_res=560, upsample_res=864, num_samples=10000),
}

MATCHER_RECIPES: Dict[str, MatcherConfig] = {
    'nn-ratio': NnRatioMatcherConfig(ratio=0.75),
    'lightglue': LightGlueMatcherConfig(),
    'adalam': AdalamMatcherConfig(),
    'dual-softmax': DualSoftmaxMatcherConfig(inv_temperature=20.0, threshold=0.01, normalize=True),
}

#: `<estimator>[-<warp>]`, the homography left out of the name
FITTER_RECIPES: Dict[str, FitterConfig] = {
    'ransac': FitterConfig(estimator='ransac', warp='homography', ransac_px=5.0, min_inliers=10),
    'magsac': FitterConfig(estimator='magsac', warp='homography', ransac_px=5.0, min_inliers=10),
    'ransac-affine': FitterConfig(estimator='ransac', warp='affine', ransac_px=5.0, min_inliers=10),
    'magsac-affine': FitterConfig(estimator='magsac', warp='affine', ransac_px=5.0, min_inliers=10),
    'ransac-similarity': FitterConfig(estimator='ransac', warp='similarity', ransac_px=5.0, min_inliers=10),
}

CONFIRMER_RECIPES: Dict[str, ConfirmerConfig] = {
    'ratio': ConfirmerConfig(kind='ratio', stop=False, min_confidence=0.0),
    'ncc': ConfirmerConfig(kind='ncc', stop=False, min_confidence=0.0),
    'ncc-stop': ConfirmerConfig(kind='ncc', stop=True, min_confidence=0.6),
}

#: an op's name has no '-' (the grammar splits on it)
OP_RECIPES: Dict[str, OpConfig] = {
    'ecc': EccOpConfig(),
}

#: extractor recipe -> the matcher recipe it takes when the text names none. Every extractor recipe has a row.
DEFAULT_MATCHER: Dict[str, str] = {
    'sift': 'nn-ratio',
    'akaze': 'nn-ratio',
    'lgsift': 'lightglue',
    'aliked': 'lightglue',
    'superpoint': 'lightglue',
    'disk': 'lightglue',
    'keynet-affnet-hardnet': 'adalam',
    'dedode-b': 'dual-softmax',
    'dedode-g': 'dual-softmax',
}
