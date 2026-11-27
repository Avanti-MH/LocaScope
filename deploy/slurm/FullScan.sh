#!/bin/bash
#SBATCH --job-name=FullScan              # Job name -> log/<name>_g<task>
#SBATCH --partition=8gpus                # Partition
#SBATCH --time=08:00:00                  # Runtime (hh:mm:ss): the biggest slide at ds 4 is about 1 h
#SBATCH --account=MST114560              # Account
#SBATCH --nodes=1                        # Number of nodes
#SBATCH --gpus-per-node=1                # GPUs per node (不要設0)
#SBATCH --cpus-per-task=12               # CPU cores per task (the H200 cap per GPU)
#SBATCH --mem=200G                       # host RAM (the H200 cap per GPU)
#SBATCH --ntasks-per-node=1              # Tasks per node
#SBATCH --array=0-7                      # 8 tasks, one GPU each: the 16 slides in 8 groups (see GROUPS_)
#SBATCH -o /work/u26130998/log/%x_g%a # STDOUT
#SBATCH -e /work/u26130998/log/%x_g%a # STDERR

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
cd /work/u26130998/LocaScope || exit 2
source deploy/slurm/_env.sh    # HF_HOME; must be exported before python starts
export TORCH_HOME=/work/u26130998/model_weights/torch     # the learned matchers' weights (the compute nodes have no internet)

# ---------------- Full Scan: every real photo against every window of its slide ----------------
#
# The brute-force baseline (locascope/baselines/FullScan.py): the slide's tissue is cut into windows of 16384 px
# (RECIPE=ds8, read at ds 8) or 8192 px (RECIPE=ds4, read at ds 4), and stage 3's matcher verifies them in scan
# order until one is confirmed. Its three entries (stage 1 `level0`, stage 2 `fullscan-<px>px-ds<k>-<hex>`, stage 3)
# are written into the cache RealTest holds (result/cache/RealTest), one set per slide, when the slide is done;
# an entry that is a hit is not rerun, so a rerun of a finished slide loads no model.
#
# VARIABLES (a value left empty is the module's own):
#   RECIPE         ds8 | ds4 | ds8-ov50 | ds4-ov50 (FULLSCAN_RECIPES; -ov50 = windows overlapping by half); default ds8
#   STAGE3         the matcher, <method>:<recipe>, any stage 3 method (sift, aliked-lightglue, loftr); default sift:ncc-stop-magsac
#   STAGE3_TOPK    windows stage 3 verifies (--stage3-topk; the module's is 1000, at least a slide's windows)
#   SEG            the mask recipe (MASK_RECIPES); default hest
#   LIMIT          first N photos of each slide (a smoke run); 0 = all
#   SLIDES         slide indices to run, space separated; when set the group table is ignored
#   DRY            1 = --dry-run: print the state of the three entries of each slide, write nothing
#   EXTRA          flags passed to the module as they are
#
# The cache is RealTest's; a job named Smoke* writes its own (result/cache/<job name>), so a smoke run never lands in the real one.
# The recipes share a log name here: give each its own at submit time,
#   RECIPE=ds4 sbatch -J FullScan -o /work/u26130998/log/%x_ds4_g%a -e /work/u26130998/log/%x_ds4_g%a deploy/slurm/FullScan.sh
#   RECIPE=ds8-ov50 sbatch -J FullScan -o /work/u26130998/log/%x_ds8-ov50_g%a -e /work/u26130998/log/%x_ds8-ov50_g%a deploy/slurm/FullScan.sh
# A smoke run:   RECIPE=ds8 LIMIT=3 SLIDES=4 sbatch -J SmokeFullScan --array=0 deploy/slurm/FullScan.sh
# Bad nodes:     added by .claude/tools/submit.sh (sbatch --exclude=... otherwise)

RECIPE="${RECIPE:-ds8}"
STAGE3="${STAGE3:-sift:ncc-stop-magsac}"
STAGE3_TOPK="${STAGE3_TOPK:-}"
SEG="${SEG:-hest}"
LIMIT="${LIMIT:-0}"
SLIDES="${SLIDES:-}"
DRY="${DRY:-0}"
EXTRA="${EXTRA:-}"

# The 16 slides of ki67_with_photo in 8 groups by photo count: the same table as RealTest.sh (its GROUPS_).
GROUPS_=("15" "0" "14" "5" "3" "2" "1 9 11 13" "4 6 7 8 10 12")

CACHE_JOB=RealTest
case "$SLURM_JOB_NAME" in Smoke*) CACHE_JOB="$SLURM_JOB_NAME" ;; esac

TASK="${SLURM_ARRAY_TASK_ID:-0}"
G="${SLIDES:-${GROUPS_[$TASK]}}"
TOPK_ARG=""
[ -n "$STAGE3_TOPK" ] && TOPK_ARG="--stage3-topk $STAGE3_TOPK"
DRY_ARG=""
[ "$DRY" = "1" ] && DRY_ARG="--dry-run"

echo "======== full scan  task=$TASK  slides: $G  limit=$LIMIT ========"
echo "baseline fullscan:$RECIPE   stage 3 $STAGE3 topk ${STAGE3_TOPK:-module default}   seg $SEG   cache job $CACHE_JOB   dry run $DRY"

status=0
for s in $G; do
  echo ""; echo "======== slide index $s ========"
  python -m locascope.baselines.FullScan \
    --baseline "fullscan:$RECIPE" --stage3 "$STAGE3" $TOPK_ARG \
    --seg "$SEG" --slide-index "$s" --limit "$LIMIT" \
    --cache-job "$CACHE_JOB" $DRY_ARG $EXTRA
  rc=$?
  echo "======== slide index $s: exit $rc ========"
  [[ $rc -ne 0 && $status -eq 0 ]] && status=$rc
done

echo ""
echo "======== done -> result/cache/$CACHE_JOB/ ========"
if [ $status -eq 0 ]; then echo "======== ALL DONE ========"; else echo "======== FAILED (exit $status) ========"; fi
exit $status
