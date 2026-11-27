# Sourced by RealTest.sh, RealTestMulti.sh and WinViT.sh, after the environment is set up (conda activate, _env.sh). Not a job.
# Defines realtest_task <task>: ONE RealTest task (the slides of group <task>) through the three stages, reading the knobs from
# the environment, returning 0 or the first non-zero exit code of a slide. The knobs are documented in RealTest.sh.
# One contract, two callers: RealTest.sh runs realtest_task once per array task; realtest_arm (below) runs it 8 times side by side for one arm (RealTestMulti.sh per arm, WinViT.sh once after training).

realtest_task() {
  # which photos
  LIMIT="${LIMIT:-0}"
  SLIDES="${SLIDES:-}"
  PHOTO_LIST="${PHOTO_LIST:-}"

  # The 16 slides of ki67_with_photo in 8 groups by photo count: the big slides
  # alone (the biggest, S1151088 = index 15, takes about 3 h), so the whole job
  # fits one submission (QOSMaxSubmitJobPerUserLimit). Not 8 workers on one 8-GPU
  # node: that ran about 9x slower (2026-11-07).
  GROUPS_=("15" "0" "14" "5" "3" "2" "1 9 11 13" "4 6 7 8 10 12")

  # which stages
  STAGE1="${STAGE1:-knn:gigapath}"
  STAGE2="${STAGE2:-slidewin:gigapath}"
  STAGE3="${STAGE3:-sift:ransac-ratio}"
  SEG="${SEG:-hest}"

  # stage 2
  STAGE2_K="${STAGE2_K:-}"
  STAGE2_BATCH="${STAGE2_BATCH:-1024}"

  # stage 3
  STAGE3_TOPK="${STAGE3_TOPK:-100}"

  EXTRA="${EXTRA:-}"

  TASK="$1"
  G="${SLIDES:-${GROUPS_[$TASK]}}"
  STAGE2_K_ARG=""
  [ -n "$STAGE2_K" ] && STAGE2_K_ARG="--stage2-raw-topk $STAGE2_K"
  PHOTO_LIST_ARG=""
  # A photo list is a screening run: it lives under its own job name (e.g. -J ExpRealTest -> result/cache/ExpRealTest/), never in RealTest's
  # cache, whose readers (plot_locascope.py:253, real_val/make_list.py:178, the demo, the analysis scripts) take one photos= folder a slide.
  if [ -n "$PHOTO_LIST" ] && [ "${SLURM_JOB_NAME:-RealTest}" = "RealTest" ]; then
    echo "PHOTO_LIST is a screening run: submit it under its own name (sbatch -J ExpRealTest ...), not RealTest"; return 2
  fi
  [ -n "$PHOTO_LIST" ] && PHOTO_LIST_ARG="--photo-list $PHOTO_LIST"

  echo "======== real photos  task=$TASK  slides: $G  limit=$LIMIT  photo list: ${PHOTO_LIST:-none} ========"
  echo "stages $STAGE1 | $STAGE2 | $STAGE3   seg $SEG"
  echo "stage 2: k=${STAGE2_K:-recipe}  batch=$STAGE2_BATCH   stage 3: topk=$STAGE3_TOPK"

  status=0
  for s in $G; do
    echo ""; echo "======== slide index $s ========"
    python -m locascope.cli.locate_photo \
      --slide-index "$s" \
      --stage1 "$STAGE1" --stage2 "$STAGE2" --stage3 "$STAGE3" \
      --seg "$SEG" --limit "$LIMIT" \
      $STAGE2_K_ARG $PHOTO_LIST_ARG --batch-size "$STAGE2_BATCH" \
      --stage3-topk "$STAGE3_TOPK" \
      $EXTRA
    rc=$?
    echo "======== slide index $s: exit $rc ========"
    [[ $rc -ne 0 && $status -eq 0 ]] && status=$rc
  done

  echo ""
  echo "======== done -> result/cache/${SLURM_JOB_NAME:-LocatePhoto}/ ========"
  echo "to plot it: REAL=1 STAGE3_TOPK=$STAGE3_TOPK STAGE2_K=${STAGE2_K} sbatch deploy/slurm/PlotLocaScope.sh"
  if [ $status -eq 0 ]; then echo "======== ALL DONE ========"; else echo "======== FAILED (exit $status) ========"; fi
  return $status
}

# realtest_arm <label> <stage2> <stage3> <cache_job>: ONE arm on the GPUs the job has (SLURM_GPUS_ON_NODE, at most 8): the 8 tasks of RealTest.sh run over them, task t on
# GPU t mod N, a GPU's tasks one after the other (8 GPUs: one task each, side by side; 4 GPUs: two each). Each GPU's worker is pinned to its own share of the job's cpus,
# 12 or fewer (allowed / N); the code reads its budget from the affinity: locascope/host/cpu.py cpus_available. The knobs
# (PHOTO_LIST STAGE1 SEG LIMIT SLIDES STAGE2_K STAGE2_BATCH STAGE3_TOPK EXTRA) are read from the environment; the children run as SLURM_JOB_NAME=<cache_job>
# (the cache is result/cache/<cache_job>/). Task logs: /work/u26130998/log/<this job>_<label>_g<t>, appended to the job's own log at the end and removed.
# Returns 0, or 1 if a task failed.
realtest_arm() {
  local label="$1" s2="$2" s3="$3" cache_job="$4"
  local logdir=/work/u26130998/log ntask=8 cpt=12
  local jobname="${SLURM_JOB_NAME:-RealTestMulti}"
  local ngpu="${SLURM_GPUS_ON_NODE:-$ntask}"
  [ "$ngpu" -gt "$ntask" ] && ngpu=$ntask
  local -a allowed=() pids=() bad=()
  local part c t g first mine rc f
  for part in $(taskset -cp $$ | sed 's/.*: //' | tr ',' ' '); do
    if [[ "$part" == *-* ]]; then
      for ((c = ${part%-*}; c <= ${part#*-}; c++)); do allowed+=("$c"); done
    else allowed+=("$part"); fi
  done
  [ $((${#allowed[@]} / ngpu)) -lt "$cpt" ] && cpt=$((${#allowed[@]} / ngpu))
  if [ "$cpt" -lt 1 ]; then
    echo "need at least $ngpu cpus (one a GPU), the job has ${#allowed[@]}"; return 2
  fi
  echo ""; echo "======== arm $label start $(date '+%F %T') ($ngpu GPU(s), $cpt cpus each) ========"
  for ((g = 0; g < ngpu; g++)); do
    first=$((g * cpt)); mine="${allowed[$first]}-${allowed[$((first + cpt - 1))]}"
    # contiguous only if the allowed list is; otherwise spell the cpus out
    if [ $((allowed[first + cpt - 1] - allowed[first])) -ne $((cpt - 1)) ]; then
      mine=$(IFS=,; echo "${allowed[*]:first:cpt}")
    fi
    (
      export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$cpt MKL_NUM_THREADS=$cpt OPENBLAS_NUM_THREADS=$cpt
      export STAGE2="$s2" STAGE3="$s3" SLURM_JOB_NAME="$cache_job"
      taskset -cp "$mine" $BASHPID > /dev/null
      for ((t = g; t < ntask; t += ngpu)); do
        ( realtest_task "$t" ) > "$logdir/${jobname}_${label}_g$t" 2>&1
        echo $? > "$logdir/${jobname}_${label}_g$t.rc"
      done
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  for ((t = 0; t < ntask; t++)); do
    rc=$(cat "$logdir/${jobname}_${label}_g$t.rc" 2>/dev/null || echo 1); rm -f "$logdir/${jobname}_${label}_g$t.rc"
    echo "  arm $label task $t: exit $rc  $(date '+%F %T')"
    [ "$rc" -ne 0 ] && bad+=("$t:$rc")
  done
  # One main log (user 2026-11-25): the task logs are appended to this job's own output and removed, so nothing is left to clean up.
  echo ""; echo "======== arm $label: the task logs (appended, then removed) ========"
  for ((t = 0; t < ntask; t++)); do
    f="$logdir/${jobname}_${label}_g$t"
    [ -f "$f" ] || continue
    echo ""; echo "######## $label task $t ($f) ########"
    cat "$f" && rm -f "$f"
  done
  if [ ${#bad[@]} -gt 0 ]; then echo "======== arm $label FAILED (${bad[*]}) ========"; return 1; fi
  echo "======== arm $label done ========"; return 0
}
