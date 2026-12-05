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
#SBATCH -o ../log/%x_g%a # STDOUT
#SBATCH -e ../log/%x_g%a # STDERR

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh    # HF_HOME; must be exported before python starts
export TORCH_HOME=$LOCASCOPE_OUTPUT_ROOT/model_weights/torch     # the learned matchers' weights (the compute nodes have no internet)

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
#   STAGE3         the matcher, <method>:<recipe>, any stage 3 arm (sift, aliked, loftr, ...); default sift:magsac-ncc-stop
#   STAGE3_TOPK    windows stage 3 verifies (--stage3-topk; the module's is 1000, at least a slide's windows)
#   SEG            the mask recipe (MASK_RECIPES); default hest
#   LIMIT          first N photos of each slide (a smoke run); 0 = all
#   SLIDES         slide indices to run, space separated; when set the group table is ignored
#   PHOTO_DATASET  the dataset (locate_photo --dataset); default ki67_with_photo; another dataset needs SLIDES (the group table is ki67's)
#   DRY            1 = --dry-run: print the state of the three entries of each slide, write nothing
#   EXTRA          flags passed to the module as they are
#
# The cache is RealTest's; a job named Smoke* writes its own (result/cache/<job name>), so a smoke run never lands in the real one.
# The recipes share a log name here: give each its own at submit time,
#   RECIPE=ds4 sbatch -J FullScan -o ../log/%x_ds4_g%a -e ../log/%x_ds4_g%a deploy/slurm/FullScan.sh
#   RECIPE=ds8-ov50 sbatch -J FullScan -o ../log/%x_ds8-ov50_g%a -e ../log/%x_ds8-ov50_g%a deploy/slurm/FullScan.sh
# A smoke run:   RECIPE=ds8 LIMIT=3 SLIDES=4 sbatch -J SmokeFullScan --array=0 deploy/slurm/FullScan.sh
# Bad nodes:     added by .claude/tools/submit.sh (sbatch --exclude=... otherwise)

source deploy/slurm/_fullscan.sh     # fullscan_task: the knobs above are read there (shared with FullScanMulti.sh)
fullscan_task "${SLURM_ARRAY_TASK_ID:-0}"
exit $?
