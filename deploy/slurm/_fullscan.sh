# Sourced by FullScan.sh and FullScanMulti.sh, after the environment is set up (conda activate, _env.sh). Not a job.
# Defines fullscan_task <task>: ONE Full Scan task (the slides of group <task>) through locascope.baselines.FullScan, reading the knobs from the
# environment, returning 0 or the first non-zero exit code of a slide. The knobs are documented in FullScan.sh.
# One contract, two callers: FullScan.sh runs it once per array task; FullScanMulti.sh calls it from its own work-queue loop, one (recipe, slide) unit per call, 8 GPU workers pinned with realtest_cpusets / realtest_pin (_realtest.sh).

# ki67_with_photo's table: another PHOTO_DATASET is run with SLIDES (slide indices of that dataset), never through this table.
# The 16 slides of ki67_with_photo in 8 groups by photo count: the same table as RealTest.sh (its GROUPS_). The big slides come first, alone (index 15 is the biggest).
FULLSCAN_GROUPS=("15" "0" "14" "5" "3" "2" "1 9 11 13" "4 6 7 8 10 12")

fullscan_task() {
  local RECIPE="${RECIPE:-ds8}"
  local STAGE3="${STAGE3:-sift:magsac-ncc-stop}"
  local STAGE3_TOPK="${STAGE3_TOPK:-}"
  local SEG="${SEG:-hest}"
  local LIMIT="${LIMIT:-0}"
  local SLIDES="${SLIDES:-}"
  local DRY="${DRY:-0}"
  local EXTRA="${EXTRA:-}"
  local PHOTO_DATASET="${PHOTO_DATASET:-ki67_with_photo}"

  local CACHE_JOB=RealTest
  case "$SLURM_JOB_NAME" in Smoke*|Exp*) CACHE_JOB="$SLURM_JOB_NAME" ;; esac     # a smoke or an experiment writes its own cache (result/cache/<job>), never RealTest's

  local TASK="${1:-0}"
  local G="${SLIDES:-${FULLSCAN_GROUPS[$TASK]}}"
  local TOPK_ARG=""
  [ -n "$STAGE3_TOPK" ] && TOPK_ARG="--stage3-topk $STAGE3_TOPK"
  local DRY_ARG=""
  [ "$DRY" = "1" ] && DRY_ARG="--dry-run"

  echo "======== full scan  task=$TASK  slides: $G  limit=$LIMIT ========"
  echo "baseline fullscan:$RECIPE   stage 3 $STAGE3 topk ${STAGE3_TOPK:-module default}   seg $SEG   cache job $CACHE_JOB   dataset $PHOTO_DATASET   dry run $DRY"

  local status=0 rc s
  for s in $G; do
    echo ""; echo "======== slide index $s ========"
    python -m locascope.baselines.FullScan \
      --baseline "fullscan:$RECIPE" --stage3 "$STAGE3" $TOPK_ARG \
      --seg "$SEG" --dataset "$PHOTO_DATASET" --slide-index "$s" --limit "$LIMIT" \
      --cache-job "$CACHE_JOB" $DRY_ARG $EXTRA
    rc=$?
    echo "======== slide index $s: exit $rc ========"
    [[ $rc -ne 0 && $status -eq 0 ]] && status=$rc
  done

  echo ""
  echo "======== done -> result/cache/$CACHE_JOB/ ========"
  if [ $status -eq 0 ]; then echo "======== ALL DONE ========"; else echo "======== FAILED (exit $status) ========"; fi
  return $status
}
