#!/bin/bash
#SBATCH --job-name=ScreenList             # -> log/%x, result/%x/
#SBATCH --partition=8gpus                 # the partition wants a GPU; nothing here uses it (tables, masks and photo headers only)
#SBATCH --time=00:30:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x

# =============================================================================
#  THE SCREENING LISTS (result/RealTestLists/README.md): rebuilt from the RealTest cache.
#    1. python, two answer sets (found = confidence >= FOUND_AT):
#       - region class (in / edge / out): of every photo with a found answer in the cache, from ALL found answers of all stage 1 /
#         stage 2 arms and all stage 3 answer files whose confidence is an NCC (the median answer corner, a square of side max(w, h), against the stage 2
#         region boxes)
#       - n_arms_found: the number of the 16 reference arms whose stage 3 sift:ncc-stop-magsac answer found the photo (may be 0)
#    2. awk: in / edge photos -> screen_v1.tsv (hard = not all 16 arms found; easy draws = hash(slide|index) mod 20 in {0, 1, 2})
#       -> screen_v1_run.tsv (the hard photos and the three draws)
#    3. cmp of both files with REF, the lists in use
#  OUT        where the lists are written (default result/ScreenList/; never REF, so a run does not overwrite the lists in use)
#  REF        the lists in use, compared with
#    sbatch deploy/slurm/ScreenList.sh
# =============================================================================
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

OUT=${OUT:-$LOCASCOPE_OUTPUT_ROOT/result/ScreenList}
REF=${REF:-$LOCASCOPE_OUTPUT_ROOT/result/RealTestLists}
export OUT
if [ "$OUT" = "$REF" ]; then echo "OUT is REF: the lists in use would be overwritten"; echo "FAILED (exit 2)"; exit 2; fi
mkdir -p "$OUT" || exit 2
cd "$LOCASCOPE_OUTPUT_ROOT/DemoLocaScope" || exit 2
export PYTHONPATH="$LOCASCOPE_ROOT:$LOCASCOPE_OUTPUT_ROOT/DemoLocaScope${PYTHONPATH:+:$PYTHONPATH}"

# ---- 1. region class and number of arms that found it, per photo ----------------------------------------------------
python -u - <<'PY'
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import openslide
import pandas as pd

from demolocascope.locascope_api import Address, realtest_arms, realtest_region, realtest_tables, region_boxes
from demolocascope.masklab import config
from demolocascope.pages import realtest_rules as rules
from demolocascope.pages.realtest_cache import RunCache

JOB: str = 'RealTest'
OUT: Path = Path(os.environ['OUT'])
FOUND_AT: float = 0.6
NCC_MARK: str = 'ncc'                   # stage 3 names whose confidence is an NCC (the ncc-stop family, cascades included); others are left out
STAGE3: str = 'sift-nn-ratio-magsac-ncc-stop'
PROTOTYPE: str = 'prototype-uni2-attn-set-transformer-attn-score-cross-on-dc132d8fc6aa7833'
LEVEL0: str = 'level0'

Box = Tuple[int, int, int, int, int]      # (index, x, y, w, h)
Key = Tuple[str, int]                     # (slide, photo index)


class Arm(NamedTuple):
    stage1: str      # the stage 1 id
    stage2: str      # the stage 2 id without its hash


# The 16 reference arms: localphase, latent-map RN3 / xP2, slidewin RPV2 fm_cls / cls' / seed1 cls', RN3 fm_head / fm_latent4_head / head,
# FM uni2 cls_avg, uni2@t504, winembed RN3 latent / GigaCoAE RN3 latent / RPV2 cls', FullScan ds8 / ds4.
ARMS: List[Arm] = [Arm(PROTOTYPE, s2) for s2 in (
    'phasetiles-raw-localphase',
    'slidewin-Uni2CoAE-RN3-latent-map-move96-mean',
    'slidewin-Uni2CoAE-xP2-latent-map-move96-mean',
    'slidewin-Uni2CoAE-RPV2-fm-cls-mean',
    'slidewin-Uni2CoAE-RPV2-cls-mean',
    'slidewin-Uni2CoAE-RPV2-seed1-cls-mean',
    'slidewin-Uni2CoAE-RN3-fm-head-mean',
    'slidewin-Uni2CoAE-RN3-fm-latent4-head-mean',
    'slidewin-Uni2CoAE-RN3-head-mean',
    'slidewin-uni2-cls-avg-mean',
    'slidewin-uni2-t504-cls-avg-mean',
    'winembed-Uni2CoAE-RN3-latent',
    'winembed-GigaCoAE-RN3-latent',
    'winembed-Uni2CoAE-RPV2-cls')] + [Arm(LEVEL0, s2) for s2 in ('fullscan-16384px-ds8', 'fullscan-8192px-ds4')]


class Found(NamedTuple):
    xs: List[float]       # x0 (level 0) of every found answer of the photo, any arm, any stage 3
    ys: List[float]       # y0 (level 0) of every found answer of the photo, any arm, any stage 3
    side: float           # max(photo w, photo h): the footprint's side (photo px = level-0 px)
    arms: Set[Arm]        # the reference arms whose STAGE3 answer found the photo (may be empty)


def classify(x: float, y: float, side: float, boxes: List[Box]) -> str:
    """`in` when the footprint lies inside one region box, `edge` when it overlaps some but lies inside none, else `out`."""
    best: str = 'out'
    for _, bx, by, bw, bh in boxes:
        if not (x + side > bx and x < bx + bw and y + side > by and y < by + bh):
            continue
        if x >= bx and x + side <= bx + bw and y >= by and y + side <= by + bh:
            return 'in'
        best = 'edge'
    return best


def lower_median(values: List[float]) -> float:
    """The element at (n + 1) // 2 of the sorted values, counted from 1."""
    return sorted(values)[(len(values) + 1) // 2 - 1]


def region_boxes_of(cache: RunCache, slide: str) -> Optional[List[Box]]:
    """The absolute level-0 region boxes stage 2 searched on `slide`; None when the cache holds no searched region."""
    region: Optional[Tuple[str, str]] = realtest_region(JOB, slide)
    if region is None:
        return None
    wsi: Any = openslide.OpenSlide(cache.slide_path(slide))
    mask_path: Path = Path(config.OVERLAY_MASK_DIR) / f'slide={slide}' / 'mask' / f'mask_{region[0]}.safetensors'
    return region_boxes(wsi, mask_path, region[0], region[1])


def collect(cache: RunCache, slide: str, found: Dict[Key, Found], seen: Set[Arm]) -> None:
    """Adds every answer on `slide` with confidence >= FOUND_AT to `found`: its x0, y0 give the photo's position (all stage 1 / stage 2
    arms, all stage 3 answer files); the arm is counted only when it is a reference arm answered by STAGE3. `seen` collects the
    reference arms that have a STAGE3 answer file."""
    root: Optional[Address] = cache.root(slide)
    if root is None:
        return
    for s1, s2, s3 in realtest_arms(root):
        if NCC_MARK not in s3:
            continue                                                    # its confidence is not an NCC: FOUND_AT does not apply
        arm: Arm = Arm(s1, rules.strip_hash(s2))
        counted: bool = arm in ARMS and rules.strip_hash(s3) == STAGE3
        path: Optional[Path] = realtest_tables(root, s1, s2, s3)['answer']
        if path is None:
            continue
        if counted:
            seen.add(arm)
        for row in pd.read_csv(path).to_dict('records'):
            conf: float = float(row.get('confidence', float('nan')))
            if not conf >= FOUND_AT:
                continue
            index: int = int(row['index'])
            try:
                width, height = cache.photo_size(slide, index)
            except FileNotFoundError:
                continue
            f: Found = found.setdefault((slide, index), Found([], [], float(max(width, height)), set()))
            f.xs.append(float(row['x0']))
            f.ys.append(float(row['y0']))
            if counted:
                f.arms.add(arm)


def main() -> int:
    cache: RunCache = RunCache(JOB)
    slides: List[str] = [s for _, s in cache.on_disk()]
    found: Dict[Key, Found] = {}
    seen: Set[Arm] = set()
    boxes: Dict[str, List[Box]] = {}
    for slide in slides:
        b: Optional[List[Box]] = region_boxes_of(cache, slide)
        if b is None:
            print(f'{slide}: no searched region in the cache', flush=True)
            continue
        boxes[slide] = b
        collect(cache, slide, found, seen)
        print(f'{slide}: {len(b)} regions', flush=True)
    missing: List[Arm] = [a for a in ARMS if a not in seen]
    if missing:
        print(f'reference arms with no stage 3 answer in the cache: {missing}', flush=True)
        return 1
    rows: List[str] = []
    for (slide, index), f in found.items():
        if slide not in boxes:
            continue
        cls: str = classify(lower_median(f.xs), lower_median(f.ys), f.side, boxes[slide])
        if cls != 'out':
            rows.append(f'{slide}\t{index}\t{cls}\t{len(f.arms)}')
    (OUT / 'inedge_counts.unsorted.tsv').write_text('\n'.join(rows) + '\n')
    print(f'{len(ARMS)} arms, {len(found)} found photos, {len(rows)} in or edge', flush=True)
    return 0


sys.exit(main())
PY
rc=$?
[ $rc -eq 0 ] || { echo "FAILED (exit $rc)"; exit $rc; }

# ---- 2. the lists ---------------------------------------------------------------------------------------------------
sort "$OUT/inedge_counts.unsorted.tsv" > "$OUT/inedge_counts.tsv"
awk -F'\t' -v OFS='\t' 'BEGIN{print "slide","index","class","n_arms_found","group","draw"; A="0123456789,abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_|-."} {if($4<16){print $1,$2,$3,$4,"hard",""; next} s=$1"|"$2; h=0; for(i=1;i<=length(s);i++) h=(h*31+index(A,substr(s,i,1)))%1000003; r=h%20; d=(r==0)?1:((r==1)?2:((r==2)?3:"")); print $1,$2,$3,$4,"easy",d}' "$OUT/inedge_counts.tsv" > "$OUT/screen_v1.tsv"
awk -F'\t' -v OFS='\t' 'NR==1{print $1,$2,$5,$6; next} $5=="hard" || $6!="" {print $1,$2,$5,$6}' "$OUT/screen_v1.tsv" > "$OUT/screen_v1_run.tsv"
awk -F'\t' 'NR>1{g[$5]++; if($6!="") d[$6]++} END{for(k in g) print k, g[k]; for(k in d) print "draw", k, d[k]}' "$OUT/screen_v1.tsv"
echo "run list: $(($(wc -l < "$OUT/screen_v1_run.tsv")-1)) photos"

# ---- 3. against the lists in use --------------------------------------------------------------------------------------
rc=0
for f in screen_v1.tsv screen_v1_run.tsv; do
    if cmp -s "$OUT/$f" "$REF/$f"; then echo "same as $REF/$f"; else echo "DIFFERENT from $REF/$f"; diff "$OUT/$f" "$REF/$f" | head -20; rc=1; fi
done
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
