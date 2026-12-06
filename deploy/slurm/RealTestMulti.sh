#!/bin/bash
#SBATCH --job-name=RealTestMulti         # Job name -> log/<name> (main), log/<name>_<arm>_g<task> while running; cache: result/cache/<name without Multi>/ (shared with RealTest.sh)
#SBATCH --partition=8gpus                # Partition
#SBATCH --time=06:00:00                  # Runtime (hh:mm:ss)
#SBATCH --account=MST114560              # Account
#SBATCH --nodes=1                        # Number of nodes
#SBATCH --gpus-per-node=8                # all 8 GPUs of the node: one RealTest task per GPU
#SBATCH --cpus-per-task=96               # 12 per GPU (the H200 cap per GPU), split by hand below
#SBATCH --mem=400G                       # above the host peak of about 133 GB
#SBATCH --ntasks-per-node=1              # Tasks per node
#SBATCH -o ../log/%x        # STDOUT: the main log; at the end every task log is appended to it and removed
#SBATCH -e ../log/%x        # STDERR

# SEVERAL ARMS ON REALTEST IN ONE JOB. RealTest.sh is an 8-task array and every task counts against the 8gpus QOS, so 4 arms
# there are 32 slots. Here one job holds the node and runs, for each arm in turn, the same 8 tasks RealTest.sh runs
# (`realtest_task t`, deploy/slurm/_realtest.sh), one per GPU, as background processes. RealTest.sh cannot be a child of
# this job (its `conda activate` leaves the base python in a child shell); the function runs in this shell's activated env.
#
# ARMS: newline- or ';'-separated `<label>|<STAGE2>[|<STAGE3>]`; STAGE3 defaults to the job's STAGE3. Every other knob
# (PHOTO_DATASET PHOTO_LIST STAGE1 STAGE3 SEG LIMIT SLIDES STAGE2_K STAGE2_BATCH STAGE3_TOPK EXTRA PRETEST) is as in RealTest.sh and shared by
# all arms. The job name is RealTestMulti (ExpRealTestMulti for a photo list, which needs an Exp* name); the cache is RealTest.sh's, the job name without "Multi" (result/cache/RealTest/ or ExpRealTest/), so both scripts share their results.
# Logs: $LOCASCOPE_OUTPUT_ROOT/log/<job>_<label>_g<task>; the job's own log has the settings, the timestamps and the exit codes.
#
# CPUs: the code reads its budget from the process's CPU affinity (locascope/host/cpu.py cpus_available -> sched_getaffinity),
# so each task is pinned to its own 12 of the job's 96 cpus (task t: cpus 12t..12t+11 of the allowed list) and gets
# OMP_NUM_THREADS=12 (MKL/OPENBLAS likewise); CpuBudget then reads 12 and splits it into reader workers + torch threads.
#
# Example (screening list, two slidewin arms):
#   PHOTO_LIST=<list.tsv> STAGE1=prototype:uni2-attn-set-transformer-attn-score-cross-on STAGE3=sift:magsac-ncc-stop \
#   ARMS="slidewin_RV2|arm:Uni2CoAE+RV2:SlidingWindow::cls+mean;slidewin_RP2|arm:Uni2CoAE+RP2:SlidingWindow::cls+mean" \
#   .claude/tools/submit.sh ... -J ExpRealTestMulti -- deploy/slurm/RealTestMulti.sh

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh    # HF_HOME, PRETEST (once, for the job)
source deploy/slurm/_realtest.sh

JOB="${SLURM_JOB_NAME:-RealTestMulti}"
ARMS="${ARMS:-}"
STAGE3="${STAGE3:-sift:ransac-ratio}"
PHOTO_LIST="${PHOTO_LIST:-}"

if [ -z "$ARMS" ]; then echo "ARMS is empty: <label>|<STAGE2>[|<STAGE3>] separated by newline or ';'"; exit 2; fi
if [ -n "$PHOTO_LIST" ] && [[ "$JOB" != Exp* ]]; then
  echo "PHOTO_LIST is a screening run: submit it under its own name (-J ExpRealTestMulti ...), not $JOB"; exit 2
fi

LABELS=(); S2S=(); S3S=()
while IFS='|' read -r label s2 s3; do
  [ -z "$label" ] && continue
  if [ -z "$s2" ]; then echo "arm '$label' has no STAGE2"; exit 2; fi
  LABELS+=("$label"); S2S+=("$s2"); S3S+=("${s3:-$STAGE3}")
done <<< "$(printf '%s' "$ARMS" | tr ';' '\n')"

echo "======== RealTestMulti  job=$JOB  arms=${#LABELS[@]}  tasks/arm=8  cpus/task=12  cache=result/cache/${JOB%Multi}/ ========"
echo "dataset=${PHOTO_DATASET:-ki67_with_photo}  photo list: ${PHOTO_LIST:-none}  limit=${LIMIT:-0}  slides=${SLIDES:-groups}  seg=${SEG:-hest}"
echo "stage 1: ${STAGE1:-knn:gigapath}   stage 2 k=${STAGE2_K:-recipe} batch=${STAGE2_BATCH:-1024}   stage 3 topk=${STAGE3_TOPK:-100}   extra: ${EXTRA:-none}"
for i in "${!LABELS[@]}"; do echo "arm $i  ${LABELS[$i]}:  stage2 ${S2S[$i]}   stage3 ${S3S[$i]}"; done

FAILED=()
for i in "${!LABELS[@]}"; do
  realtest_arm "${LABELS[$i]}" "${S2S[$i]}" "${S3S[$i]}" "${JOB%Multi}" || FAILED+=("${LABELS[$i]}")
done

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then echo "======== ALL DONE ========"; exit 0; fi
echo "======== FAILED (exit 1): ${FAILED[*]} ========"; exit 1
