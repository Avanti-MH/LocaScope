#!/bin/bash
#SBATCH --job-name=FullScanMulti         # Job name -> log/<name> (main), log/<name>_<recipe>_g<task> while running; cache: RealTest's (result/cache/RealTest/), as FullScan.sh
#SBATCH --partition=8gpus                # Partition
#SBATCH --time=12:00:00                  # Runtime (hh:mm:ss): 4 recipes in turn; each is as long as its slowest group (the biggest slide alone, ds4 about 1 h, the -bbox layouts longer)
#SBATCH --account=MST114560              # Account
#SBATCH --nodes=1                        # Number of nodes
#SBATCH --gpus-per-node=8                # all 8 GPUs of the node: one Full Scan task per GPU
#SBATCH --cpus-per-task=96               # 12 per GPU (the H200 cap per GPU), split by realtest_cpusets / realtest_pin (_realtest.sh)
#SBATCH --mem=400G                       # as RealTestMulti.sh
#SBATCH --ntasks-per-node=1              # Tasks per node
#SBATCH -o ../log/%x        # STDOUT: the main log; at the end every task log is appended to it and removed
#SBATCH -e ../log/%x        # STDERR

# SEVERAL FULL SCAN RECIPES IN ONE JOB, ONE WORK QUEUE. The units are (recipe, slide): RECIPES x the 16 slides, the largest slide first (order: see below).
# 8 GPU workers, each pinned to its own GPU and its own 12 cpus (`realtest_cpusets` / `realtest_pin`, deploy/slurm/_realtest.sh: the pinning RealTestMulti.sh
# uses), take the next unit from a flock-protected counter when their previous one ends: no barrier between recipes. A unit is one `fullscan_task` call
# (deploy/slurm/_fullscan.sh, FullScan.sh's own code) for one slide, one --slide-index; a failed unit is logged and the worker moves on, the job exits 1 if any failed.
# The knobs (STAGE3 STAGE3_TOPK SEG LIMIT PHOTO_DATASET DRY EXTRA) are FullScan.sh's, shared by all units; SLIDES, if set, is the slide list in the order given.
# PHOTO_DATASET  the dataset (locate_photo --dataset); default ki67_with_photo; another dataset needs SLIDES (the group table is ki67's)
# Logs: $LOCASCOPE_OUTPUT_ROOT/log/<job>_<recipe>_s<slide>, appended to the job's own log in queue order at the end and removed.
# TIME: 64 units over 8 workers; a unit is one slide, ds4 regions about 1 h for the biggest; ds4-bbox reads the whole tissue box and can be several times that
# for the biggest slides: if 12 h runs out, split RECIPES over two jobs.
#
# Example:   .claude/tools/submit.sh ... -- deploy/slurm/FullScanMulti.sh
#            RECIPES="ds8-bbox" STAGE3=sift:magsac-ncc-stop sbatch deploy/slurm/FullScanMulti.sh

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh    # HF_HOME, PRETEST (once, for the job)
export TORCH_HOME=$LOCASCOPE_OUTPUT_ROOT/model_weights/torch     # the learned matchers' weights (the compute nodes have no internet)
source deploy/slurm/_realtest.sh
source deploy/slurm/_fullscan.sh

JOB="${SLURM_JOB_NAME:-FullScanMulti}"
RECIPES="${RECIPES:-ds4-bbox ds8-bbox ds4 ds8}"
export STAGE3="${STAGE3:-sift:magsac-ncc-stop}"
CACHE_JOB=RealTest
case "$JOB" in Smoke*|Exp*) CACHE_JOB="${JOB%Multi}" ;; esac     # a smoke or an experiment writes its own cache (result/cache/<job without Multi>), never RealTest's
LOGDIR=$LOCASCOPE_OUTPUT_ROOT/log
NGPU="${SLURM_GPUS_ON_NODE:-8}"; [ "$NGPU" -gt 8 ] && NGPU=8

# The work queue: one unit = (recipe, slide), the slides largest first (SLIDES, if set, is the list in the order given), each slide's recipes together.
# The order is the group table's flattened (_fullscan.sh): the big slides alone and first, index 15 the biggest; the code exposes no slide area to a shell and the
# slide files cannot be listed without Python, so this proxy (photo count / the measured run time that table was balanced on) is the order. 
SLIDE_LIST="${SLIDES:-${FULLSCAN_GROUPS[*]}}"
UNITS=()
for s in $SLIDE_LIST; do for r in $RECIPES; do UNITS+=("$r $s"); done; done

QDIR="$LOGDIR/${JOB}_queue"
mkdir -p "$QDIR" || exit 2
echo 0 > "$QDIR/next"; : > "$QDIR/lock"

echo "======== FullScanMulti  job=$JOB  recipes=$RECIPES  units=${#UNITS[@]} (recipe x slide)  workers=$NGPU  cache=result/cache/$CACHE_JOB/ ========"
echo "stage 3 $STAGE3 topk ${STAGE3_TOPK:-module default}   seg ${SEG:-hest}   limit=${LIMIT:-0}   dataset ${PHOTO_DATASET:-ki67_with_photo}   dry run ${DRY:-0}   extra: ${EXTRA:-none}"
echo "order: ${UNITS[*]}"

realtest_cpusets "$NGPU" || exit 2
echo "$NGPU GPU workers, $RT_CPT cpus each, start $(date '+%F %T')"
pids=()
for ((g = 0; g < NGPU; g++)); do
  (
    realtest_pin "$g"
    export SLURM_JOB_NAME="$CACHE_JOB"
    while :; do
      # the next unit: a counter under flock (one lock file, no daemon)
      n=$(flock "$QDIR/lock" bash -c 'n=$(cat "$1"); echo $((n + 1)) > "$1"; echo "$n"' _ "$QDIR/next")
      [ "$n" -ge "${#UNITS[@]}" ] && break
      read -r r s <<< "${UNITS[$n]}"
      echo "$(date '+%F %T') worker $g: unit $n  $r slide $s" >> "$QDIR/worker_$g"
      ( export RECIPE="$r" SLIDES="$s"; fullscan_task 0 ) > "$LOGDIR/${JOB}_${r}_s$s" 2>&1
      echo $? > "$LOGDIR/${JOB}_${r}_s$s.rc"          # a failed unit is logged; the worker takes the next one
    done
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

# One main log: the unit logs are appended to this job's own output, in queue order, and removed.
FAILED=()
echo ""; echo "======== units ========"
for u in "${UNITS[@]}"; do
  read -r r s <<< "$u"
  rc=$(cat "$LOGDIR/${JOB}_${r}_s$s.rc" 2>/dev/null || echo 1); rm -f "$LOGDIR/${JOB}_${r}_s$s.rc"
  echo "  $r slide $s: exit $rc"
  [ "$rc" -ne 0 ] && FAILED+=("$r:$s:$rc")
done
for u in "${UNITS[@]}"; do
  read -r r s <<< "$u"
  f="$LOGDIR/${JOB}_${r}_s$s"
  [ -f "$f" ] || continue
  echo ""; echo "######## $r slide $s ($f) ########"
  cat "$f" && rm -f "$f"
done
cat "$QDIR"/worker_* 2>/dev/null | sort; rm -f "$QDIR"/worker_* "$QDIR/next" "$QDIR/lock"; rmdir "$QDIR" 2>/dev/null

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then echo "======== ALL DONE ========"; exit 0; fi
echo "======== FAILED (exit 1): ${FAILED[*]} ========"; exit 1
