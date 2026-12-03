#!/bin/bash
# domaingap_analysis B (B_intervention): the pipeline on the simulated photos of the evaluation set `fov` (the screening-list photos), one cache job (ExpGapDemo).
# The real photo's result is NOT run: the report reads it from ExpRealTest (same stage 1, arms and list).
# The simulated domains of a slide are ONE photo set (photos.tsv): a unit of work is one (arm, slide) = one B_intervention.py run = one run_slide_stages call with all the
# slide's simulated shots, so the stage-2 map of the slide is built once per arm, and the entries are one cache entry a (slide, arm); a unit whose entries exist is skipped.
# Scheduling (the pinning of deploy/slurm/_realtest.sh, a queue instead of its fixed groups): the units are queued big slides first, the job's 8 GPUs each run a worker
# pinned to its own 12 cpus (realtest_cpusets / realtest_pin), and a worker that is done takes the next unit (a flock'ed counter): no per-arm barrier, no idle GPU while
# one big slide of one arm is still running.
#   MODE=run     [DOMAINS=sim-ad-chroma4,sim-only-blur,sim-only-colour] [ARMS=slidewin_uni2,winvit_uni2,...]  -J ExpGapDemo     -> result/cache/ExpGapDemo/
#   MODE=report  [ARMS=...]  (no model: sbatch --gpus-per-node=1 --cpus-per-task=12 --mem=60G)                                  -> the report folder of B_intervention (common/layout.py)
# Knobs: DOMAINS (comma list of simulated domains, written to photos.tsv at the start of a run), ARMS (labels of tables/B_intervention.tsv, default all), ROUTE (stage1 |
#   oracle | both, default both), LIMIT (the first N shots of each slide: a smoke run), SLIDES (slide indices, e.g. "3"; for a smoke on one small slide with
#   sbatch --gpus-per-node=1 --cpus-per-task=12 --mem=100G -J SmokeGapDemo), STAGE1, SEG, STAGE2_BATCH, STAGE3_TOPK, EXTRA, SAVE_PHOTOS=1 (keep the made photos as png).
# The evaluation set `fov` must exist: MODE=dataset SET=fov of ExpAndVisualization/run.sh.
#SBATCH --job-name=ExpGapDemo
#SBATCH --partition=8gpus
#SBATCH --time=02:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=400G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039,25a-hgpn165,25a-hgpn057,25a-hgpn147,25a-hgpn150
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x
MODE="${MODE:-run}"
case "$MODE" in
  run|report) ;;
  *) echo "MODE must be run or report, got '$MODE'"; echo "FAILED (exit 2)"; exit 2 ;;
esac
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
source deploy/slurm/_realtest.sh            # realtest_cpusets, realtest_pin
export PYTHONUNBUFFERED=1

JOB="${SLURM_JOB_NAME:-ExpGapDemo}"
ARMS_TABLE="${PWD}/ExpAndVisualization/domaingap_analysis/tables/B_intervention.tsv"
MODULE=ExpAndVisualization.domaingap_analysis.B_intervention
DOMAINS="${DOMAINS:-sim-ad-chroma4,sim-only-blur,sim-only-colour}"
ARMS="${ARMS:-}"
ROUTE="${ROUTE:-both}"
LIMIT="${LIMIT:-0}"
SLIDES="${SLIDES:-}"
STAGE1="${STAGE1:-prototype:uni2-attn-set-transformer-attn-score-cross-on}"
SEG="${SEG:-hest}"
STAGE2_BATCH="${STAGE2_BATCH:-1024}"
STAGE3_TOPK="${STAGE3_TOPK:-300}"
EXTRA="${EXTRA:-}"
[ -n "${SAVE_PHOTOS:-}" ] && EXTRA="$EXTRA --save-photos"
# the 16 slides of ki67_with_photo, the biggest first (the order of _realtest.sh's groups: 15 0 14 5 3 2 are the big ones, then the small ones)
SLIDE_ORDER=(15 0 14 5 3 2 1 9 11 13 4 6 7 8 10 12)
LOGDIR=$LOCASCOPE_OUTPUT_ROOT/log

# gapdemo_unit <n>: unit n = one slide under one arm, all its simulated shots; the arrays are filled below. Returns the exit code of the run.
gapdemo_unit() {
  local n="$1"
  echo "======== unit $n: slide index ${U_SLIDE[$n]}  arm ${U_LABEL[$n]}  limit=$LIMIT route=$ROUTE ========"
  echo "stages $STAGE1 | ${U_S2[$n]} | ${U_S3[$n]}   seg $SEG"
  python -u -m "$MODULE" run --slide-index "${U_SLIDE[$n]}" \
    --stage1 "$STAGE1" --stage2 "${U_S2[$n]}" --stage3 "${U_S3[$n]}" --seg "$SEG" --route "$ROUTE" --limit "$LIMIT" \
    --batch-size "$STAGE2_BATCH" --stage3-topk "$STAGE3_TOPK" $EXTRA
}

# claim: print the next unit number of the queue (a counter file under flock); a worker stops when it is >= the number of units.
claim() {
  flock "$QLOCK" bash -c 'n=$(<"$1"); echo $((n + 1)) > "$1"; echo "$n"' _ "$QCTR"
}

echo "======== MODE $MODE   job $JOB   domains $DOMAINS   arms ${ARMS:-all}   route $ROUTE   limit $LIMIT   slides ${SLIDES:-all} ========"
rc=0
if [ "$MODE" = report ]; then
  python -u -m "$MODULE" report --cache-job "${CACHE_JOB:-ExpGapDemo}" ${ARMS:+--arms "$ARMS"} || rc=$?
else
  python -u -m "$MODULE" photos --domains "$DOMAINS" || { echo "FAILED (exit 2)"; exit 2; }
  U_SLIDE=(); U_LABEL=(); U_S2=(); U_S3=()
  mapfile -t ARM_LINES < <(tail -n +2 "$ARMS_TABLE")
  for s in "${SLIDE_ORDER[@]}"; do
    if [ -n "$SLIDES" ] && [[ " $SLIDES " != *" $s "* ]]; then continue; fi
    for line in "${ARM_LINES[@]}"; do
      IFS=$'\t' read -r label stage2 stage3 _ <<< "$line"
      [ -z "$label" ] && continue
      if [ -n "$ARMS" ] && [[ ",$ARMS," != *",$label,"* ]]; then continue; fi
      U_SLIDE+=("$s"); U_LABEL+=("$label"); U_S2+=("$stage2"); U_S3+=("$stage3")
    done
  done
  NUNITS=${#U_SLIDE[@]}
  NGPU="${SLURM_GPUS_ON_NODE:-8}"
  [ "$NGPU" -gt 8 ] && NGPU=8
  realtest_cpusets "$NGPU" || { echo "FAILED (exit 2)"; exit 2; }
  QCTR="$LOGDIR/${JOB}_queue"; QLOCK="$QCTR.lock"
  echo 0 > "$QCTR"
  echo "======== $NUNITS units (slide x arm), $NGPU worker(s), $RT_CPT cpus each, start $(date '+%F %T') ========"
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    (
      realtest_pin "$g"
      while :; do
        n=$(claim)
        [ "$n" -ge "$NUNITS" ] && break
        gapdemo_unit "$n" > "$LOGDIR/${JOB}_u$n" 2>&1
        echo $? > "$LOGDIR/${JOB}_u$n.rc"
      done
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  echo "======== workers done $(date '+%F %T') ========"
  FAILED=()
  for ((n = 0; n < NUNITS; n++)); do
    urc=$(cat "$LOGDIR/${JOB}_u$n.rc" 2>/dev/null || echo 1); rm -f "$LOGDIR/${JOB}_u$n.rc"
    echo "  unit $n slide ${U_SLIDE[$n]} arm ${U_LABEL[$n]}: exit $urc"
    [ "$urc" -ne 0 ] && FAILED+=("$n:${U_SLIDE[$n]}:${U_LABEL[$n]}")
  done
  # one main log: the unit logs are appended to this job's own output and removed
  for ((n = 0; n < NUNITS; n++)); do
    f="$LOGDIR/${JOB}_u$n"
    [ -f "$f" ] || continue
    echo ""; echo "######## unit $n (${U_LABEL[$n]} slide ${U_SLIDE[$n]}) ########"
    cat "$f" && rm -f "$f"
  done
  rm -f "$QCTR" "$QLOCK"
  if [ ${#FAILED[@]} -gt 0 ]; then echo "failed units: ${FAILED[*]}"; rc=1; fi
fi
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
