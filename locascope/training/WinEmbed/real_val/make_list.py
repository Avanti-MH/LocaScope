"""make_list: the real-photo lists that `train.py --real-val <list>` scores every epoch (observe only), one recipe each in `REAL_VAL_LISTS`.
Made by `train.py` itself (rank 0, before the training) when `<LISTS>/<list>.tsv` is not there yet; `train.py --real-val-build-only` makes it and
stops. By hand: `python -m locascope.training.WinEmbed.real_val.make_list <list>`.

Spec: .claude/changespec/coae/spec.md, section "winembed 訓練加真實照片觀察驗證"; .claude/changespec/coae/spec_realval.md.

Range: the photos of the recipe's `slides`. "Found" = the Demo ncc file's `ncc` >= the recipe's `found`.
  group `found`: the recipe's found arm found it; its stage 3 H is the photo's place.
  group `missed`: the found arm did not find it and at least one of the recipe's `missed_arms` did; the H is the one of the arm with the highest
           ncc among those that found it (ties in the order of `missed_arms`); when that arm's H is not sound the next one that found it is taken.
A photo is a candidate when its H is sound (stage 3 found a place, the row has an H, det > 0, the H maps the photo's centre onto the row's own
centre within `RealPhotos.CENTRE_TOL_PX`: the `RealPhoto` of the training, `centre_error()`, the one definition). `per_group` photos per group are
drawn from the candidates by `quota` (even over the slides, a slide with fewer takes all, the rest is spread in name order) and `drawn` (crc32
order, no random generator).
A recipe with `region='inside'` also asks that the footprint of the H (the photo's four corners on the scan) lies in ONE region box of
RealTest's search (`region_boxes`: the HEST regions from the stored Masks cache); a photo that fails is no candidate (`OUTSIDE_REGION`).
Reads: Demo ncc files, RealTest cache stage 3 tables, the photos' file headers. Writes `<LISTS>/<list>.tsv` and `<LISTS>/<list>.counts.txt`
(`RealPhotos.LISTS`, under the results root; no list is kept in the repo)."""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from locascope.core.backbones.CoaeUsages import coae_encoder
from locascope.core.slides.AccessDatasets import locate
from locascope.core.slides.SafeSlide import SafeSlide
from locascope.core.tiles.TissueMask import SlideMask
from locascope.core.tiles.TissueMaskConfig import MASK_RECIPES, MaskMaker, TissueMaskConfig
from locascope.paths import DEMO_DIR, RESULT_DIR
from locascope.training.WinEmbed.RealPhotos import CENTRE_TOL_PX, DATASET, LISTS, RealPhoto, list_path

PHOTO_SUFFIXES: Tuple[str, ...] = ('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff')
NCC_DIR: str = os.path.join(DEMO_DIR, 'cache', 'realtest', 'RealTest')
REALTEST_ROOT: str = os.path.join(RESULT_DIR, 'cache', 'RealTest')
MASK_JOB: str = 'Masks'                         # the cache job whose HEST masks are read (never written)
REGION_SEG: str = 'hest-caadecfe1e1afe67'       # the segmentation and the region prep of RealTest's stage 2: its `seg=` and `region=` directories
REGION_ID: str = '4f53cda18c2baa0c'


SLIDES: Tuple[str, ...] = ('S1104043,G7E,110207', 'S1128162,G7E,110727', 'S1140701,G7E,111018', 'S1151088,G7E,111220')
@dataclass(frozen=True)
class ArmRef:
    """One arm of RealTest: its three stage names (as in the cache directories, the ids cut off) and the id of its Demo ncc file."""
    stage1: str
    stage2: str
    stage3: str
    ncc: str                                    # md5('stage1=<s1>|stage2=<s2>|stage3=<s3>')[:12] of the full directory names


GROUPS: Tuple[str, ...] = ('found', 'missed')
H_KEYS: Tuple[str, ...] = tuple(f'h{i}{j}' for i in range(3) for j in range(3))
GEOM_KEYS: Tuple[str, ...] = ('crop_x0', 'crop_y0', 'center_x0', 'center_y0')
COLUMNS: Tuple[str, ...] = (('slide', 'index', 'group', 'arm', 'ncc', 'level', 'ds') + H_KEYS + GEOM_KEYS
                            + ('height', 'width', 'path'))
NO_STAGE3_ROW: str = 'no stage 3 row'
NO_PHOTO_FILE: str = 'no photo file'
RETRIEVAL_ONLY: str = 'retrieval only (no stage 3 place)'
NO_H: str = 'no homography (h00 empty)'
BAD_DET: str = 'determinant <= 0'
OFF_CENTRE: str = 'homography off its centre'
OUTSIDE_REGION: str = 'footprint not inside a region box'
Row = Dict[str, Any]                            # one merged answer / output row of a photo
Box = Tuple[float, float, float, float]         # a region box (x, y, w, h), level-0 px
Point = Tuple[float, float]                     # a level-0 point (x, y)


def inside(corners: Sequence[Point], boxes: Sequence[Box]) -> bool:
    """True when all the corners of a footprint lie in ONE box."""
    return any(all(x0 <= x <= x0 + w and y0 <= y <= y0 + h for x, y in corners) for x0, y0, w, h in boxes)


def centre_inside(corners: Sequence[Point], boxes: Sequence[Box]) -> bool:
    """True when the footprint's centre (the mean of its corners) lies in a box: a photo across a region's edge counts."""
    cx: float = sum(x for x, _ in corners) / len(corners)
    cy: float = sum(y for _, y in corners) / len(corners)
    return any(x0 <= cx <= x0 + w and y0 <= cy <= y0 + h for x0, y0, w, h in boxes)


#: `ListRecipe.region` -> the rule a photo's footprint must pass; '' keeps every photo (no boxes are read).
REGION_RULES: Dict[str, Optional[Callable[[Sequence[Point], Sequence[Box]], bool]]] = {'': None, 'inside': inside, 'centre': centre_inside}


@dataclass(frozen=True)
class ListRecipe:
    """One real-photo list: which photos are `found`, which `missed`, and how many are drawn."""
    found_arm: ArmRef                           # the arm whose finds are group `found` (and whose H is theirs)
    missed_arms: Tuple[ArmRef, ...]             # the arms whose finds, when found_arm missed, are group `missed`; the order breaks ties of ncc
    slides: Tuple[str, ...]
    per_group: int
    found: float                                # a photo is found when its ncc is >= this
    seed: int
    region: str = ''                            # a key of REGION_RULES: '' = no filter, 'inside' = the footprint of the H in one region box, 'centre' = its centre in a box



#: The ncc file id is the demo's md5('stage1=<s1>|stage2=<s2>|stage3=<s3>')[:12], the full directory names of the RealTest cache (computed with
#: `md5sum` from them).
S1_UNI2: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on'
S1_LEVEL0: str = 'level0'
S3_DEFAULT: str = 'sift-default'
S3_MAGSAC: str = 'sift-ncc-stop-magsac'
#: The arms of RealTest (stage 3 sift:ncc-stop-magsac) whose finds are a list's `missed` group.
MISSED_MAGSAC: Tuple[ArmRef, ...] = (
    ArmRef(S1_UNI2, 'phasetiles-raw-localphase', S3_MAGSAC, '173c6171b8bc'),
    ArmRef(S1_UNI2, 'slidewin-Uni2CoAE-RN3-latent-map-move96-mean', S3_MAGSAC, 'ab15e238c7ad'),
    ArmRef(S1_UNI2, 'slidewin-Uni2CoAE-RN3-fm-latent4-head-mean', S3_MAGSAC, 'e29989277733'),
    ArmRef(S1_UNI2, 'slidewin-Uni2CoAE-RN3-head-mean', S3_MAGSAC, '389cfb957cbd'),
    ArmRef(S1_UNI2, 'slidewin-Uni2CoAE-xP2-latent-map-move96-mean', S3_MAGSAC, '6a0c18b6f67c'),
    ArmRef(S1_UNI2, 'winembed-GigaCoAE-RN3-latent', S3_MAGSAC, 'aa40af361e3a'),
    ArmRef(S1_LEVEL0, 'fullscan-8192px-ds4', S3_MAGSAC, 'ebaa9648efe3'))
#: Only the photos whose H footprint's CENTRE lies in a region box of RealTest's search (both groups: 'inside' left the uni2 list
#: 20 missed photos on its four slides).
REAL_VAL_LISTS: Dict[str, ListRecipe] = {
    'uni2-slidewin-inregion_found50_missed50': ListRecipe(
        found_arm=ArmRef(S1_UNI2, 'slidewin-uni2-cls-avg-mean', S3_MAGSAC, 'a2b654175b32'), missed_arms=MISSED_MAGSAC,
        slides=SLIDES, per_group=50, found=0.6, seed=0, region='centre'),
    'gigapath-winembed-inregion_found50_missed50': ListRecipe(
        found_arm=ArmRef(S1_UNI2, 'winembed-gigapath-cls-avg', S3_DEFAULT, '5f91eab7276b'), missed_arms=MISSED_MAGSAC,
        slides=SLIDES, per_group=50, found=0.6, seed=0, region='centre'),
}


#: The list an encoder's training observes, by the FM the encoder reads: `uni2` and `Uni2CoAE+<arm>` -> uni2, `gigapath` and `GigaCoAE+<arm>` -> gigapath, `uni` and `UniCoAE+<arm>` -> the uni2 list (the same photos; observed, not selected on).
REAL_VAL_OF_FM: Dict[str, str] = {'uni2': 'uni2-slidewin-inregion_found50_missed50', 'gigapath': 'gigapath-winembed-inregion_found50_missed50',
                                  'uni': 'uni2-slidewin-inregion_found50_missed50'}


def real_val_of(encoder: str) -> str:
    """The list of the encoder `encoder` (`--real-val auto`): its FM is the one a CoAE name states (`coae_encoder`), else the plain name itself."""
    coae: Optional[Tuple[str, str]] = coae_encoder(encoder)
    fm: str = coae[0] if coae is not None else encoder
    if fm not in REAL_VAL_OF_FM:
        raise ValueError(f'no real-photo list for the encoder {encoder!r} (FM {fm!r}); the FMs with one: {", ".join(sorted(REAL_VAL_OF_FM))}')
    return REAL_VAL_OF_FM[fm]


def recipe_of(name: str) -> ListRecipe:
    """The recipe of the list `name`; an unknown name raises and names the known ones."""
    if name not in REAL_VAL_LISTS:
        raise ValueError(f'unknown real-photo list {name!r}; known: {", ".join(sorted(REAL_VAL_LISTS))}')
    return REAL_VAL_LISTS[name]


@dataclass(frozen=True)
class Pick:
    """One photo with a sound H and where the H came from."""
    photo: RealPhoto
    arm: str                                    # the stage 2 arm whose stage 3 gave the H
    ncc: float                                  # that arm's ncc


def h_of(row: Row) -> Tuple[float, ...]:
    return tuple(float(row[k]) for k in H_KEYS)


def ncc_of(arm_id: str) -> Dict[Tuple[str, int], float]:
    """`{(slide, index): ncc}` of an arm's ncc file, the photos with a value only (the slide column is quoted: it holds commas)."""
    df: pd.DataFrame = pd.read_csv(os.path.join(NCC_DIR, f'ncc_{arm_id}.csv'))
    df = df[df['ncc'].notna()]
    return {(str(s), int(i)): float(v) for s, i, v in zip(df['slide'], df['index'], df['ncc'])}


def stage3_rows(slide: str, ref: "ArmRef") -> Dict[int, Row]:
    """`{index: row}`: the arm's stage 3 answer and output tables of a slide merged on (index, rank). Exactly one stage 3 directory and one
    answer and one output file of the arm `ref`'s stage 3 (its name, then its id), else raise."""
    arm: str = ref.stage2
    stage1: str = ref.stage1
    stage3: str = ref.stage3
    pattern: str = f'{REALTEST_ROOT}/slide={slide}/seg=*/region=*/photos=*/stage1=*/stage2={arm}-*/stage3'
    dirs: List[str] = [d for d in sorted(glob.glob(pattern))
                       if re.fullmatch(re.escape(arm) + r'-[0-9a-f]+', os.path.basename(os.path.dirname(d))[len('stage2='):])
                       and re.fullmatch(re.escape(stage1) + r'(-[0-9a-f]+)?', os.path.basename(os.path.dirname(os.path.dirname(d)))[len('stage1='):])]
    if len(dirs) != 1:
        raise RuntimeError(f'{slide} {arm}: {len(dirs)} stage 3 directories for {pattern}')
    found: Dict[str, List[str]] = {kind: [f for f in sorted(glob.glob(os.path.join(dirs[0], f'{kind}_{stage3}-*.csv')))
                                          if re.fullmatch(kind + '_' + re.escape(stage3) + r'-[0-9a-f]+\.csv', os.path.basename(f))]
                                   for kind in ('answer', 'output')}
    for kind, files in found.items():
        if len(files) != 1:
            raise RuntimeError(f'{dirs[0]}: {len(files)} {kind}_{stage3}-*.csv files')
    answer: pd.DataFrame = pd.read_csv(found['answer'][0])
    output: pd.DataFrame = pd.read_csv(found['output'][0])
    merged: pd.DataFrame = answer.merge(output.drop(columns=[c for c in ('x0', 'y0', 'confidence') if c in output.columns]), on=['index', 'rank'], how='inner')
    rows: Dict[int, Row] = {int(r['index']): r for r in merged.to_dict('records')}
    if len(rows) != len(merged):
        raise RuntimeError(f'{dirs[0]}: an index twice after the merge')
    return rows


def photo_files(slide: str) -> Dict[int, str]:
    """`{index: file}` of a slide's photos: the index is the trailing digits of the file stem (the rule of the Demo's `photo_index`)."""
    folder: str = locate(slide, dataset=DATASET).related['photos']
    found: Dict[int, str] = {}
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        m: Optional['re.Match[str]'] = re.search(r'(\d+)$', stem)
        if m and ext.lower() in PHOTO_SUFFIXES:
            found[int(m.group(1))] = os.path.join(folder, name)
    return found


def region_boxes(slide: str) -> List[Box]:
    """The region boxes (level-0 px) RealTest's stage 2 searched on `slide`: the HEST regions, filtered and merged, from the raw mask stored in
    the `MASK_JOB` cache (read only: nothing is segmented, no cache is written). The recipe `hest` must be the one RealTest ran
    (`REGION_SEG`, `REGION_ID`); no stored mask is an error."""
    recipe: TissueMaskConfig = MASK_RECIPES['hest']
    if (recipe.seg_id(), recipe.region_id()) != (REGION_SEG, REGION_ID):
        raise ValueError(f"MASK_RECIPES['hest'] is seg {recipe.seg_id()} region {recipe.region_id()}, RealTest ran {REGION_SEG} {REGION_ID}")
    maker: MaskMaker = MaskMaker(recipe, made_by=MASK_JOB)
    if maker.stored(slide) is None:
        raise RuntimeError(f'no stored {REGION_SEG} mask of slide {slide} in the cache of {MASK_JOB} (nothing is segmented here)')
    wsi: SafeSlide = SafeSlide(str(locate(slide, dataset=DATASET).path))
    mask: SlideMask = SlideMask.load(maker.entry(slide).path('mask', REGION_SEG, '.safetensors'))
    return [(float(r.x), float(r.y), float(r.w), float(r.h)) for r in recipe.regions(wsi, mask).tissue_regions]


def pick_of(slide: str, index: int, group: str, arm: str, ncc: float, rows: Dict[int, Row],
            files: Dict[int, str], region: str, boxes: List[Box]) -> Tuple[Optional[Pick], str]:
    """`(pick, '')`, or `(None, reason)` when the photo's row of this arm is not a sound H or the photo has no file. Sound = stage 3 found a
    place, the row has an H, the determinant of its 2 x 2 block is > 0 (as `read_list` asks), `RealPhoto.centre_error()` <= CENTRE_TOL_PX and
    the footprint of the H (the photo's four corners on the scan) passes the rule `REGION_RULES[region]` against the region `boxes`."""
    if index not in rows:
        return None, NO_STAGE3_ROW
    if index not in files:
        return None, NO_PHOTO_FILE
    row: Row = rows[index]
    if int(row['retrieval_only']) != 0:
        return None, RETRIEVAL_ONLY
    if pd.isna(row['h00']):
        return None, NO_H
    width, height = Image.open(files[index]).size
    photo: RealPhoto = RealPhoto(slide=slide, index=index, group=group, path=files[index], level=int(row['level']), ds=float(row['ds']),
                                 h=h_of(row), crop=(float(row['crop_x0']), float(row['crop_y0'])),
                                 centre=(float(row['center_x0']), float(row['center_y0'])), size=(int(height), int(width)))
    if float(np.linalg.det(photo.matrix()[:2, :2])) <= 0.0:
        return None, BAD_DET
    if photo.centre_error() > CENTRE_TOL_PX:
        return None, OFF_CENTRE
    rule: Optional[Callable[[Sequence[Point], Sequence[Box]], bool]] = REGION_RULES[region]
    if rule is not None:
        corners: List[Point] = [photo.to_level0(u, v) for u, v in ((0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height)))]
        if not rule(corners, boxes):
            return None, OUTSIDE_REGION
    return Pick(photo=photo, arm=arm, ncc=ncc), ''


@dataclass
class SlideCount:
    """What the candidate search of one (slide, group) saw."""
    found: int = 0                              # photos the group's condition holds for (before the H is looked at)
    fallback: int = 0                           # missed: photos whose first arm's H was not sound but a later arm's was
    unsound: Dict[str, int] = field(default_factory=dict)       # reason (of the first arm tried) -> photos that are no candidate for it


def candidates(slide: str, recipe: ListRecipe, ncc_found: Dict[Tuple[str, int], float],
               ncc_missed: Dict[str, Dict[Tuple[str, int], float]], boxes: List[Box]) -> Tuple[Dict[str, List[Pick]], Dict[str, SlideCount]]:
    """The candidates of a slide by group, and the counts. found: ncc of the found arm >= `recipe.found` -> its H. missed: that ncc < `recipe.found`
    or missing, and some missed arm >= `recipe.found` -> the arms that found it by (-ncc, order in `recipe.missed_arms`); the first whose
    `pick_of` is a candidate."""
    files: Dict[int, str] = photo_files(slide)
    rows_found: Dict[int, Row] = stage3_rows(slide, recipe.found_arm)
    rows_missed: Dict[str, Dict[int, Row]] = {a.stage2: stage3_rows(slide, a) for a in recipe.missed_arms}
    out: Dict[str, List[Pick]] = {g: [] for g in GROUPS}
    counts: Dict[str, SlideCount] = {g: SlideCount() for g in GROUPS}
    indices: List[int] = sorted(set(files) | {i for (s, i) in ncc_found if s == slide} | {i for d in ncc_missed.values() for (s, i) in d if s == slide})
    for index in indices:
        f_ncc: float = ncc_found.get((slide, index), float('nan'))
        if f_ncc >= recipe.found:
            counts['found'].found += 1
            pick, reason = pick_of(slide, index, 'found', recipe.found_arm.stage2, f_ncc, rows_found, files, recipe.region, boxes)
            if pick is not None:
                out['found'].append(pick)
            else:
                counts['found'].unsound[reason] = counts['found'].unsound.get(reason, 0) + 1
            continue
        found_by: List[Tuple[float, int, str]] = [(-d[(slide, index)], order, a.stage2) for order, a in enumerate(recipe.missed_arms)
                                                  for d in (ncc_missed[a.stage2],) if d.get((slide, index), float('nan')) >= recipe.found]
        if not found_by:
            continue
        counts['missed'].found += 1
        first_reason: str = ''
        taken: Optional[Pick] = None
        for k, (neg, _, arm) in enumerate(sorted(found_by)):
            pick, reason = pick_of(slide, index, 'missed', arm, -neg, rows_missed[arm], files, recipe.region, boxes)
            if k == 0:
                first_reason = reason
            if pick is not None:
                taken = pick
                counts['missed'].fallback += int(k > 0)
                break
        if taken is not None:
            out['missed'].append(taken)
        else:
            counts['missed'].unsound[first_reason] = counts['missed'].unsound.get(first_reason, 0) + 1
    return out, counts


def quota(n_candidates: Dict[str, int], total: int) -> Dict[str, int]:
    """Split `total` over the slides that have candidates: even (the remainder one each in name order); a slide with no more candidates than
    its share takes all of them and the rest is split again over the others, until no slide is capped. Fewer candidates than `total` in all:
    every candidate."""
    take: Dict[str, int] = {s: 0 for s in n_candidates}
    pending: List[str] = sorted(s for s, n in n_candidates.items() if n > 0)
    remaining: int = total
    while pending:
        base, extra = divmod(remaining, len(pending))
        share: Dict[str, int] = {s: base + int(k < extra) for k, s in enumerate(pending)}
        capped: List[str] = [s for s in pending if n_candidates[s] <= share[s]]
        if not capped:
            take.update(share)
            break
        for s in capped:
            take[s] = n_candidates[s]
            remaining -= n_candidates[s]
        pending = [s for s in pending if s not in capped]
    return take


def crc_key(p: Pick, seed: int) -> Tuple[int, int]:
    return zlib.crc32(f'{seed}|{p.photo.slide}|{p.photo.index}'.encode()), p.photo.index


def drawn(cands: List[Pick], k: int, seed: int) -> List[Pick]:
    """The first k by crc32 of `seed|slide|index` (then index): the same on any machine."""
    return sorted(cands, key=lambda p: crc_key(p, seed))[:k]


def tsv_line(p: Pick) -> str:
    q: RealPhoto = p.photo
    cells: List[str] = [q.slide, str(q.index), q.group, p.arm, repr(p.ncc), str(q.level), repr(q.ds)]
    cells += [repr(v) for v in q.h] + [repr(v) for v in q.crop] + [repr(v) for v in q.centre] + [str(q.size[0]), str(q.size[1]), q.path]
    return '\t'.join(cells)


def make_list(name: str) -> None:
    """Make the list `name` from its recipe: write `<LISTS>/<name>.counts.txt` and, last and whole, `<LISTS>/<name>.tsv`."""
    recipe: ListRecipe = recipe_of(name)
    slides: Tuple[str, ...] = recipe.slides
    os.makedirs(LISTS, exist_ok=True)
    ncc_found: Dict[Tuple[str, int], float] = ncc_of(recipe.found_arm.ncc)
    ncc_missed: Dict[str, Dict[Tuple[str, int], float]] = {a.stage2: ncc_of(a.ncc) for a in recipe.missed_arms}
    cands: Dict[str, Dict[str, List[Pick]]] = {}
    counts: Dict[str, Dict[str, SlideCount]] = {}
    for slide in slides:
        boxes: List[Box] = region_boxes(slide) if REGION_RULES[recipe.region] is not None else []
        cands[slide], counts[slide] = candidates(slide, recipe, ncc_found, ncc_missed, boxes)
        print(f'{slide}: ' + ', '.join(f'{g} {len(cands[slide][g])}' for g in GROUPS), flush=True)
    picked: List[Pick] = []
    lines: List[str] = [f'make_list: list {name}, SEED {recipe.seed}, PER_GROUP {recipe.per_group}, FOUND {recipe.found}, CENTRE_TOL_PX {CENTRE_TOL_PX}',
                        f'slides: {", ".join(slides)}', f'region: {recipe.region or "(no filter)"}',
                        f'found arm: {recipe.found_arm.stage2}, stage 3 {recipe.found_arm.stage3}',
                        f'missed arms (tie-break order): {", ".join(m.stage2 for m in recipe.missed_arms)}', '']
    lines.append('| group | slide | ncc found | candidates | quota | drawn | missed: later arm used | not a candidate (reason: photos) |')
    lines.append('|---|---|---|---|---|---|---|---|')
    totals: Dict[str, int] = {g: 0 for g in GROUPS}
    for g in GROUPS:
        take: Dict[str, int] = quota({s: len(cands[s][g]) for s in slides}, recipe.per_group)
        for slide in slides:
            chosen: List[Pick] = drawn(cands[slide][g], take[slide], recipe.seed)
            picked += chosen
            totals[g] += len(chosen)
            c: SlideCount = counts[slide][g]
            why: str = '; '.join(f'{r}: {n}' for r, n in sorted(c.unsound.items())) or '-'
            lines.append(f'| {g} | {slide} | {c.found} | {len(cands[slide][g])} | {take[slide]} | {len(chosen)} | {c.fallback} | {why} |')
    lines.append('')
    lines.append(f'drawn: found {totals["found"]}, missed {totals["missed"]}, total {len(picked)}')
    lines.append(f'{OFF_CENTRE}: ' + str(sum(c.unsound.get(OFF_CENTRE, 0) for s in slides for c in counts[s].values()))
                 + '  (not 0 = report, do not widen CENTRE_TOL_PX)')
    lines.append(f'{OUTSIDE_REGION} (the photos the region rule dropped, per slide and group, are in the last column of the table): '
                 + ', '.join(f'{s} {sum(c.unsound.get(OUTSIDE_REGION, 0) for c in counts[s].values())}' for s in slides))
    picked.sort(key=lambda p: (p.photo.slide, p.photo.group, p.photo.index))
    with open(os.path.join(LISTS, f'{name}.counts.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    tmp: str = list_path(name) + '.tmp'                         # the list appears whole or not at all: its presence means "made"
    with open(tmp, 'w') as f:
        f.write('\t'.join(COLUMNS) + '\n')
        for p in picked:
            f.write(tsv_line(p) + '\n')
    os.replace(tmp, list_path(name))
    print('\n'.join(lines), flush=True)


def main() -> None:
    ap: argparse.ArgumentParser = argparse.ArgumentParser()
    ap.add_argument('name', choices=sorted(REAL_VAL_LISTS), help='the list to make: `<LISTS>/<name>.tsv` and `<LISTS>/<name>.counts.txt`')
    args: argparse.Namespace = ap.parse_args()
    make_list(args.name)


if __name__ == '__main__':
    code: int = 0
    try:
        main()
    except Exception:                                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 1
    print('ALL DONE' if code == 0 else f'FAILED (exit {code})', flush=True)
    sys.exit(code)
