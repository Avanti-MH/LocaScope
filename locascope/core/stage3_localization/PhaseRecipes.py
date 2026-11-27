'''The vocabulary of stage 3's arm grammar (`Grammar.py`): one recipe table per
phase, every value a small config with every field written out (test_config_identity's
recipe lint), and the matcher an extractor takes when the text names none.

    --stage3 [x<N>:]<extractor>[-<matcher>]:<fitter>-<confirmer>[-<op>...]
    --stage3 [x<N>:]<joint>:<fitter>-<confirmer>[-<op>...]

The names are fixed beforehand, not picked on real photos. `max_keypoints` is each
package's own default.'''

from typing import Dict

from locascope.core.stage3_localization.PhaseKornia import (AdalamMatcherConfig, DedodeExtractorConfig,
                                                            KeynetAffnetHardnetExtractorConfig, LoftrConfig,
                                                            SmnnMatcherConfig, SteeredSmnnMatcherConfig)
from locascope.core.stage3_localization.PhaseLightGlue import (AlikedExtractorConfig, DiskExtractorConfig,
                                                               DogHardNetExtractorConfig, LightGlueMatcherConfig,
                                                               SuperPointExtractorConfig)
from locascope.core.stage3_localization.PhaseOpenCV import (AkazeExtractorConfig, NnRatioMatcherConfig,
                                                            SiftExtractorConfig)
from locascope.core.stage3_localization.PointFit import ConfirmerConfig, EccOpConfig, FitterConfig, OpConfig
from locascope.core.stage3_localization.PointMatching import ExtractorConfig, FinderConfig, MatcherConfig

#: `--stage3 <extractor>[-<matcher>]:...`
EXTRACTOR_RECIPES: Dict[str, ExtractorConfig] = {
    'sift': SiftExtractorConfig(max_keypoints=0),
    'akaze': AkazeExtractorConfig(max_keypoints=-1),
    'aliked': AlikedExtractorConfig(max_keypoints=-1),
    'superpoint': SuperPointExtractorConfig(max_keypoints=None),
    'disk': DiskExtractorConfig(max_keypoints=None),
    'doghardnet': DogHardNetExtractorConfig(max_keypoints=4096),
    'keynet-affnet-hardnet': KeynetAffnetHardnetExtractorConfig(max_keypoints=8000),
    'dedode': DedodeExtractorConfig(detector='L-C4-v2', descriptor='G-upright', max_keypoints=10000),
    'dedode-b': DedodeExtractorConfig(detector='L-C4-v2', descriptor='B-upright', max_keypoints=10000),
    'dedode-c4': DedodeExtractorConfig(detector='L-C4-v2', descriptor='B-C4', max_keypoints=10000),
    'dedode-g-c4': DedodeExtractorConfig(detector='L-C4-v2', descriptor='G-C4', max_keypoints=10000),
}

#: a joint finder (features and matching in one model) takes the place of `<extractor>[-<matcher>]`
JOINT_RECIPES: Dict[str, FinderConfig] = {
    'loftr': LoftrConfig(side=840),
    'loftr-full': LoftrConfig(side=1_000_000),
}

MATCHER_RECIPES: Dict[str, MatcherConfig] = {
    'nn-ratio': NnRatioMatcherConfig(ratio=0.75),
    'lightglue': LightGlueMatcherConfig(),
    'adalam': AdalamMatcherConfig(),
    'smnn': SmnnMatcherConfig(th=0.98),
    'steered-smnn': SteeredSmnnMatcherConfig(th=0.98),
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
#: dedode and dedode-b take `smnn` for now: the paper's `dual-softmax` matcher follows the clone of the DeDoDe repo (PhaseKornia.py)
DEFAULT_MATCHER: Dict[str, str] = {
    'sift': 'nn-ratio',
    'akaze': 'nn-ratio',
    'aliked': 'lightglue',
    'superpoint': 'lightglue',
    'disk': 'lightglue',
    'doghardnet': 'lightglue',
    'keynet-affnet-hardnet': 'adalam',
    'dedode': 'smnn',
    'dedode-b': 'smnn',
    'dedode-c4': 'steered-smnn',
    'dedode-g-c4': 'steered-smnn',
}
