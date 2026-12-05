#!/bin/bash
#SBATCH --job-name=RealTest              # Job name -> log/<name>_g<task> and result/cache/<name>/
#SBATCH --partition=8gpus                # Partition
#SBATCH --time=24:00:00                  # Runtime (hh:mm:ss)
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

# ---------------- Real photos through the three stages ----------------
#
# The mainstream run: every real microscope photo of PHOTO_DATASET (default
# ki67_with_photo, all 16 slides; no val / test split), no ground truth. Each stage's tables for a
# slide are one cache entry, as the bench's are:
#   result/cache/<job>/slide=/seg=/region=/photos=<id>/
#       shots/  stage1/  stage1=<s1>/stage2/  .../stage2=<s2>/stage3/
# and `answer` in stage 3's entry is the position of each photo. See the
# docstring of locascope/cli/locate_photo.py.
#
# ONE ARRAY TASK PER GROUP OF SLIDES (GROUPS_ below). The pipeline segments the
# slide (or reads its mask cache) and the retriever encodes the whole level a
# photo is routed to; all of it is per slide, none per photo, so a task runs its
# slides one after the other and loops over each slide's photos. A slide whose
# entries all hit loads no model. There is no resume inside a slide: a task
# killed mid-slide redoes that slide. A slide that fails does not stop the
# task; the first non-zero exit code is the task's.
#
# VARIABLES, by what they belong to (a value left empty is the recipe's own):
#
#   which photos
#     PHOTO_DATASET      the AccessDatasets id (registered or @<name>) whose photos run: default
#                        ki67_with_photo; @plism-photo780 = 780 PLISM phone photos. Its task
#                        groups: GROUPS_OF in _realtest.sh
#     LIMIT             first N photos of each slide (a smoke run); 0 = all
#     SLIDES             slide indices to run, space separated; when set, the
#                        group table is ignored (one slide, or a smoke run)
#     PHOTO_LIST         a tsv (columns slide, index; --photo-list): only those
#                        photos, and a slide not on it is skipped (a screening
#                        run). Part of the photo set id, so the subset has its
#                        own photos=<id> cache. Empty = every photo.
#
#   which stages (<method>:<recipe>)
#     STAGE1  STAGE2  STAGE3      any other recipe field is a --stageN-<field>
#                                 flag in EXTRA, e.g. EXTRA="--stage2-min-sep-tiles 2"
#     SEG                         the mask stages 1 and 2 search (MASK_RECIPES)
#
#   stage 2 (retrieval)
#     STAGE2_K           how many candidates stage 2 KEEPS per photo (--stage2-raw-topk;
#                        the recipe's is 100). Part of stage 2's identity.
#     STAGE2_BATCH       the encoder's batch for the whole-level encode
#                        (--batch-size). Not identity: no cache entry changes.
#
#   stage 3 (localization)
#     STAGE3_TOPK        how many of stage 2's candidates stage 3 VERIFIES, the
#                        first N by stage 2's rank (--stage3-topk; the
#                        recipe's is 100). Part of stage 3's identity: another N
#                        is another stage-3 entry, and stages 1 and 2 are read
#                        back. It is at most STAGE2_K. There is no reranker in
#                        this run, so no other top-k exists.
#
#   anything else
#     EXTRA              flags passed to locate_photo.py as they are
#
# To run one slide only:  SLIDES=5 sbatch --array=0 deploy/slurm/RealTest.sh
# A smoke run:            LIMIT=3 SLIDES=4 sbatch --array=0 deploy/slurm/RealTest.sh
# Bad nodes:              sbatch --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn006 ...

# The knobs, their defaults and the loop over the slides live in _realtest.sh (shared with RealTestMulti.sh).
source deploy/slurm/_realtest.sh
realtest_task "${SLURM_ARRAY_TASK_ID:-0}"
exit $?
