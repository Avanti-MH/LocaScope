#!/bin/bash
#SBATCH --job-name=HestFt                 # -> result/%x/; submit as -J ExpHestFt (a real run) or -J SmokeHestFt (the smoke)
#SBATCH --partition=8gpus
#SBATCH --time=03:00:00                   # train: 3 h; eval: --time 02:00:00 at submit
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12                # the H200 cap per GPU
#SBATCH --mem=160G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039,25a-hgpn165,25a-hgpn057
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x

# =============================================================================
#  locascope/training/HestFt: fine-tune HEST's tissue segmenter on the teacher's labels (HEST + the anchored, user-tuned uni2_pca), then
#  make each checkpoint's masks on whole slides and tabulate them against HEST, uni2_pca and the teacher.
#
#    MODE=train RECIPE=smoke sbatch -J SmokeHestFt deploy/slurm/HestFt/HestFt.sh
#    MODE=train RECIPE=v1    sbatch -J ExpHestFt   deploy/slurm/HestFt/HestFt.sh
#    MODE=train RECIPE=v2    sbatch -J ExpHestFt   deploy/slurm/HestFt/HestFt.sh     # multi-scale (ds 4, 8, 16) + the hand-painted ink
#    MODE=train RECIPE=smoke-ms sbatch -J SmokeHestFt deploy/slurm/HestFt/HestFt.sh
#    MODE=eval  RECIPE=v1 CKPTS="best.pt" DATASETS="" sbatch -J ExpHestFt --time 02:00:00 deploy/slurm/HestFt/HestFt.sh
#
#  MODE    train | eval (eval reuses the training job's name, so it adds to the same result directory)
#  RECIPE  HestFt.Config.RECIPES (v1, v2, smoke, smoke-ms); its settings are printed at the start of the log
#  CKPTS   eval: checkpoints, paths or names in the run directory (default best.pt)
#  DATASETS eval: AccessDatasets ids (default: the recipe's fixed validation draw); EXTRA more flags of the python tool
#  Submit from the LocaScope checkout. Log: log/<job>_<MODE>; results: result/<job>/hestft-<id>/; the checkpoints' masks: result/cache/<job>/.
# =============================================================================
MODE="${MODE:-train}"
RECIPE="${RECIPE:-v1}"
CKPTS="${CKPTS:-best.pt}"
DATASETS="${DATASETS:-}"
EXTRA="${EXTRA:-}"

ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh        # HF_HOME; must be exported before python starts
export PYTHONUNBUFFERED=1

JOB="${SLURM_JOB_NAME:-HestFt}"
LOG="$LOCASCOPE_OUTPUT_ROOT/log/${JOB}_${MODE}"
: > "$LOG"
exec >> "$LOG" 2>&1

OUT="$LOCASCOPE_OUTPUT_ROOT/result/$JOB"
echo "======== job $SLURM_JOB_ID name $JOB mode $MODE recipe $RECIPE ========"
case "$MODE" in
  train) python -u -m locascope.training.HestFt.train --recipe "$RECIPE" --out "$OUT" $EXTRA ;;
  eval)  FLAGS=(--recipe "$RECIPE" --out "$OUT" --cache-job "$JOB" --ckpts $CKPTS)
         [ -n "$DATASETS" ] && FLAGS+=(--datasets $DATASETS)
         python -u -m locascope.training.HestFt.evaluate "${FLAGS[@]}" $EXTRA ;;
  *)     echo "MODE must be train or eval, got $MODE"; false ;;
esac
status=$?
if [ $status -eq 0 ]; then echo "======== ALL PASS ========"; else echo "======== FAILED (exit $status) ========"; fi
exit $status
