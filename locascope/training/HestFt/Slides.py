'''Which slides a HestFt run reads: a fixed draw of each stain from the training and validation sets, and nothing from ki67_with_photo.

    train: List[SlideRef] = select_slides(cfg, 'train')       # n_train_per_stain Ki67 + n_train_per_stain HE of cfg.train_set
    val:   List[SlideRef] = select_slides(cfg, 'val')
    some:  List[SlideRef] = slides_of_datasets(['@pure-val'])    # every slide of the datasets, for an evaluation on other slides

The draw is `Selection.sample(n, seed=cfg.split_seed)` of each stain, so it is the same on every run and in every job. A slide whose
dataset is in FORBIDDEN is refused: its photos are the validation of the whole project, and a slide that is trained on would no
longer be a held-out one.
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from locascope.core.cache.Cache import wsi_stem_of
from locascope.core.slides.AccessDatasets import locate, select, Selection
from locascope.training.HestFt.Config import HestFtConfig

#: stain names of AccessDatasets; the index is the `stain` of a crop (Crops.CropBank): 0 Ki67, 1 HE
STAINS: Tuple[str, ...] = ('Ki67', 'HE')
FORBIDDEN: Tuple[str, ...] = ('ki67_with_photo',)
SPLITS: Tuple[str, ...] = ('train', 'val')


@dataclass(frozen=True)
class SlideRef:
    """One slide: its name in AccessDatasets, the dataset it was drawn from, its stain and its file."""
    name: str
    dataset: str
    stain: str
    path: str

    @property
    def stem(self) -> str:
        """The `<slide>` level of every per-slide cache and of a labels file."""
        return wsi_stem_of(self.path)

    @property
    def stain_index(self) -> int:
        return STAINS.index(self.stain)


def _refs(selection: Selection, stain: str) -> List[SlideRef]:
    out: List[SlideRef] = []
    for dataset, name in selection:
        if dataset in FORBIDDEN:
            raise ValueError(f'{name!r} is from {dataset}: its photos only validate, so its slide is never trained on')
        out.append(SlideRef(name=name, dataset=dataset, stain=stain, path=locate(name, dataset=dataset).path))
    return out


def select_slides(cfg: HestFtConfig, split: str) -> List[SlideRef]:
    """The fixed draw of `split` ('train' or 'val'): each stain, `n_<split>_per_stain` slides, Ki67 first."""
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    dataset: str = cfg.train_set if split == 'train' else cfg.val_set
    n: int = cfg.n_train_per_stain if split == 'train' else cfg.n_val_per_stain
    out: List[SlideRef] = []
    for stain in STAINS:
        out += _refs(select(dataset=dataset, stain=stain).sample(n, seed=cfg.split_seed), stain)
    return out


def slides_of_datasets(datasets: Sequence[str]) -> List[SlideRef]:
    """Every slide of `datasets` (registered ids or virtual `@name`), Ki67 first, each in its dataset's own order."""
    out: List[SlideRef] = []
    for stain in STAINS:
        out += _refs(select(dataset=list(datasets), stain=stain), stain)
    return out
