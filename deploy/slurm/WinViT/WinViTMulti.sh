#!/bin/bash
#SBATCH --job-name=ExpWinViTMulti         # Job name -> log/<name> (main), log/<name>_<encoder> while running; each variant's results: result/ExpWinViT_<encoder>_RankInfoNCE+SubJitter/
#SBATCH --partition=16gpus                # 2 nodes x 8 GPUs: one variant at a time on each node
#SBATCH --time=24:00:00                   # 4 variants over 2 nodes = 2 in turn on each: (fit_init) + training + screening RealTest each; read the first variant's epoch times, then set this
#SBATCH --account=MST114560               # Account
#SBATCH --nodes=2                         # Number of nodes
#SBATCH --gpus-per-node=8                 # a variant's training runs on its node's 8 GPUs
#SBATCH --cpus-per-task=96                # 12 per GPU, the H200 cap
#SBATCH --mem=600G                        # a node, as WinViT.sh (host peak about 361 GB on 8 GPUs)
#SBATCH --ntasks-per-node=1               # Tasks per node: one worker a node
#SBATCH -o ../log/%x         # STDOUT: the main log; at the end every variant's log is appended to it and removed
#SBATCH -e ../log/%x         # STDERR

# =============================================================================
#  SEVERAL WinViT VARIANTS IN ONE JOB, ONE WORK QUEUE. A unit is a variant = an encoder (a CoAE `Uni2CoAE+<arm>`). One worker a node (`srun`, one task a node), each takes
#  the next variant from a flock-protected counter (as FullScanMulti.sh) and, on its own 8 GPUs, runs for it
#    1. WinViTInit.sh (fit_init: the anc1024 start file), only when WinViT/pure-train--<enc>--<pooling>--anc1024--best.pt is in none of result/ExpWinViTInit_<enc>/weights/,
#       result/WinEmbed/weights/ and model_weights/ (WinViTInit.sh's own defaults; it writes the first);
#    2. the training and 3. the screening RealTest of its weights, by the functions of WinViT.sh (`winvit_train_screen`, the one owner; this file sources WinViT.sh, which then
#       defines its functions only) with the recipeLOSSES=rank, NEGATIVES "slidewin_top random_level", 8 epochs, 50 training slides, --place subtile;
#       results in result/ExpWinViT_<enc>_RankInfoNCE+SubJitter/ (weights in its weights/WinViT/, as every Exp* run of WinViT.sh; a variant whose files are there and
#       whose state is not unfinished is refused). No topology diagnostics (DIAG=0).
#  A variant's failure is logged and does not stop the other node; the job exits 1 if any variant failed.
#  CLEAN_CACHE=1 (default): after a variant's training and screening succeeded, ONLY that variant's training feature cache files in result/cache/WinEmbed
#  (features_*-<pooling>-<enc with + as _>-*.safetensors and record_*-<pooling>-<enc with + as _>-*.json) are deleted; the count and size are printed. CLEAN_CACHE=0 keeps them.
#  Logs: log/<job>_<enc> (the variant's, with its rank pieces merged in), appended to the job's own log in the end by merge_pieces (_logs.sh) and removed.
#
#    PRETEST="retriever:test_winvit" .claude/tools/submit.sh ... -- deploy/slurm/WinViT/WinViTMulti.sh          # from LocaScope/
#    VARIANTS="Uni2CoAE+RPV2 Uni2CoAE+RP2" CLEAN_CACHE=0 sbatch deploy/slurm/WinViT/WinViTMulti.sh
#  Knobs: VARIANTS (default "Uni2CoAE+RPV2 Uni2CoAE+RP2 Uni2CoAE+RV2 Uni2CoAE+xV2.weightV1"), POOLING (cls), CLEAN_CACHE (1), and WinViT.sh's own (EPOCHS, N_TRAIN_WSI, SCREEN, SCREEN_EXPEDGE,
#  SCREEN_LIST, ...; EXTRA is added after `--place subtile`).
#  The script cds to the repo itself.
# =============================================================================

if [ "${1:-}" != "worker" ]; then
  # The batch part only: the workers (srun, --export=ALL) inherit this environment; redoing `ml purge` / `ml load` / `conda activate` there puts miniconda's base python ahead of the env.
  # ---------------- Load modules ----------------
  ml purge
  ml load miniconda3/26.1.1
  ml load cuda/12.6

  # ---------------- Activate environment ----------------
  conda activate locascope
  cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
  source deploy/slurm/_env.sh    # HF_HOME, PYTHONPATH; PRETEST (once, in the batch part; the workers get it emptied)
fi
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
export TORCH_HOME=$LOCASCOPE_OUTPUT_ROOT/model_weights/torch     # the learned matchers' weights (the compute nodes have no internet)
source deploy/slurm/WinViT/WinViT.sh      # winvit_defaults, winvit_init_default, winvit_train_screen (functions only)

SELF=$LOCASCOPE_ROOT/deploy/slurm/WinViT/WinViTMulti.sh
JOB="${SLURM_JOB_NAME:-ExpWinViTMulti}"
LOGDIR=$LOCASCOPE_OUTPUT_ROOT/log
QDIR="$LOGDIR/${JOB}_queue"
VARIANTS="${VARIANTS:-Uni2CoAE+RPV2 Uni2CoAE+RP2 Uni2CoAE+RV2 Uni2CoAE+xV2.weightV1}"
POOLING="${POOLING:-cls}"
CLEAN_CACHE="${CLEAN_CACHE:-1}"
RESULT_CODE="RankInfoNCE+SubJitter"                  # the run's mechanism code (rank loss, slidewin_top + random_level negatives, subtile placement): the folder name's second half
CACHE_DIR=$LOCASCOPE_OUTPUT_ROOT/result/cache/WinEmbed
read -ra VARIANT_LIST <<< "$VARIANTS"

# winvit_clean_cache <encoder>: delete ONLY this encoder's training feature cache files (the encoder's '+' is '_' in the file names), print the count and size.
winvit_clean_cache() {
  local encu="${1//+/_}" sizes n bytes
  sizes=$(find "$CACHE_DIR" -type f \( -name "*-${POOLING}-${encu}-*.safetensors" -o -name "record_*-${POOLING}-${encu}-*.json" \) -printf '%s\n')
  n=$(printf '%s' "$sizes" | grep -c .)
  bytes=$(printf '%s' "$sizes" | awk '{s += $1} END {printf "%d", s}')
  echo "CLEAN_CACHE: $1: $n files, $(awk -v b="$bytes" 'BEGIN {printf "%.1f", b / 1e9}') GB under $CACHE_DIR (-${POOLING}-${encu}-*), deleted"
  find "$CACHE_DIR" -type f \( -name "*-${POOLING}-${encu}-*.safetensors" -o -name "record_*-${POOLING}-${encu}-*.json" \) -delete
}

# winvit_variant <encoder>: fit_init when the start file is missing, then the training + screening (the log: this subshell's stdout), then the cache clean. Returns the status.
winvit_variant() {
  local enc="$1" st INIT_ROOTS
  export SLURM_JOB_NAME="${JOB}_${enc}"           # train.py's rank logs: log/<job>_<enc>.r<rank>
  ENCODER="$enc"
  INIT_ROOTS="$LOCASCOPE_OUTPUT_ROOT/result/ExpWinViTInit_${enc}/weights:$LOCASCOPE_OUTPUT_ROOT/result/WinEmbed/weights"
  INIT="$(winvit_init_default)"
  RESULT_NAME="ExpWinViT_${enc}_${RESULT_CODE}"
  echo "======== variant $enc  node $(hostname)  $(date '+%F %T')  result/$RESULT_NAME/  cpus $(taskset -cp $$ | sed 's/.*: //') ========"
  if [ -z "$INIT" ] || [ ! -f "$INIT" ]; then
    echo "fit_init: no anc1024 start file of $enc: WinViTInit.sh (its defaults) on this node's $GPUS GPUs"
    SLURM_NNODES=1 SLURM_GPUS_ON_NODE="$GPUS" SLURM_JOB_NAME="ExpWinViTInit_${enc}" PRETEST="" ENCODER="$enc" POOLING="$POOLING" EXTRA="" SMOKE=0 DRY_RUN=0 \
      bash deploy/slurm/WinViT/WinViTInit.sh || { echo "======== variant $enc: fit_init FAILED (exit $?) ========"; return 1; }
    INIT="$(winvit_init_default)"
    [ -n "$INIT" ] && [ -f "$INIT" ] || { echo "======== variant $enc: fit_init wrote no anc1024 start file ========"; return 1; }
  fi
  winvit_train_screen
  st=$?
  if [ "$st" -eq 0 ] && [ "$CLEAN_CACHE" = "1" ]; then winvit_clean_cache "$enc"; fi
  echo "======== variant $enc: exit $st  $(date '+%F %T') ========"
  return $st
}

if [ "${1:-}" = "worker" ]; then
  # The environment is the batch part's: check its python before any variant starts.
  which python
  python -c "import sys, numpy; print(sys.version.split()[0], numpy.__version__)" || { echo "worker $(hostname): python cannot import numpy (not the locascope env): exit 2"; exit 2; }
  # One worker (one node): takes variants from the queue until none is left. The settings are WinViT.sh's defaults and the recipe of 855314.
  EXTRA="--place subtile ${EXTRA:-}"
  DIAG=0
  winvit_defaults
  GPUS="${SLURM_GPUS_ON_NODE:-8}"
  NODES=1                                          # this node's own GPUs (a standalone torchrun)
  while :; do
    n=$(flock "$QDIR/lock" bash -c 'n=$(cat "$1"); echo $((n + 1)) > "$1"; echo "$n"' _ "$QDIR/next")
    [ "$n" -ge "${#VARIANT_LIST[@]}" ] && break
    enc="${VARIANT_LIST[$n]}"
    echo "$(date '+%F %T') $(hostname): variant $n  $enc" >> "$QDIR/worker_$(hostname)"
    ( winvit_variant "$enc" ) > "$LOGDIR/${JOB}_${enc}" 2>&1
    echo $? > "$QDIR/rc_${enc}"                    # a failed variant is logged; the worker takes the next one
  done
  exit 0
fi

# ---------------- The batch part: the queue, one worker a node, the logs, the exit status ----------------
mkdir -p "$QDIR" || exit 2
echo 0 > "$QDIR/next"; : > "$QDIR/lock"
echo "======== WinViTMulti  job=$JOB  variants=${#VARIANT_LIST[@]}: $VARIANTS  pooling=$POOLING  nodes=${SLURM_NNODES:-1}  clean cache=$CLEAN_CACHE  start $(date '+%F %T') ========"
export VARIANTS POOLING CLEAN_CACHE
export PRETEST=""                                  # the pretest ran once above; the workers do not repeat it
# --wait=0: no time limit after the first worker ends (the default kills the other node's worker mid-training); --nodes explicit so --ntasks-per-node matches
srun --wait=0 --nodes="${SLURM_NNODES:-1}" --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 bash "$SELF" worker
echo "workers returned $?  $(date '+%F %T')"

FAILED=()
echo ""; echo "======== variants ========"
for enc in "${VARIANT_LIST[@]}"; do
  rc=$(cat "$QDIR/rc_${enc}" 2>/dev/null || echo 1); rm -f "$QDIR/rc_${enc}"
  echo "  $enc: exit $rc   result/ExpWinViT_${enc}_${RESULT_CODE}/"
  [ "$rc" -ne 0 ] && FAILED+=("$enc:$rc")
done
cat "$QDIR"/worker_* 2>/dev/null | sort; rm -f "$QDIR"/worker_* "$QDIR/next" "$QDIR/lock"; rmdir "$QDIR" 2>/dev/null
# One main log: the variants' logs (with their rank pieces already merged in by the workers) are appended to this job's own output and removed.
merge_pieces "$(job_log)" "$LOGDIR/${JOB}_*+*"

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then echo "======== ALL DONE ========"; exit 0; fi
echo "======== FAILED (exit 1): ${FAILED[*]} ========"; exit 1
