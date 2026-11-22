#!/bin/bash
#SBATCH --job-name=Card                   # -> log/%x, result/%x/<recipe>/
#SBATCH --partition=8gpus
#SBATCH --time=01:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039
#SBATCH -o /work/u26130998/log/%x
#SBATCH -e /work/u26130998/log/%x

# =============================================================================
#  THE FACTOR CARD (locascope/training/Card): one recipe, the settings below (overwrite them, or give them in the environment).
#    CARD_RECIPE       realphoto (M-card: real photo tiles, validation only) | dense (M-dense: the probe's simulated queries)
#    CARD_FEATURES     comma-separated feature specs; coae:<run directory>:@card stands for all the usages of a CoAE run
#    CARD_SLIDES       indices into the source's slides (a trial, e.g. 0 or 0,15); empty: every one
#    CARD_REPORT_ONLY  1: no measuring, the report from the cache (CARD_FEATURES says which features it covers)
#    CARD_MEASURE_ONLY 1: measure and write the cache, no report
#    CARD_CACHE_JOB    the cache job the places and scores are read from and written to; empty: this job's name
#    CARD_SAMPLES      the sample list of the real photo tiles (the driver's parameter: the repo names no data file)
#    CARD_REFERENCE    the reference numbers of the agree checks (M-tile, M-realtest; tsv)
#  Places and scores: the cache, /work/u26130998/result/cache/<cache job>/slide=*/.../stage1=oracle/stage2/  (a variant a cell and a feature; see Card/Files.py)
#  Reports: /work/u26130998/result/<job name>/<recipe>/   (card.txt, card.csv, run.json)
#  Tasks that run at the same time (an array) share the job name, so each one needs its own log: give sbatch -o /work/u26130998/log/%x_<tag>.
#    sbatch deploy/slurm/Card/Card.sh        (a smoke run: sbatch -J SmokeCard ... with CARD_SLIDES=0 and one feature)
# =============================================================================
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd /work/u26130998/LocaScope || exit 2
source deploy/slurm/_env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

CARD_RECIPE=${CARD_RECIPE:-realphoto}
CARD_FEATURES=${CARD_FEATURES:-fm:gigapath-cls}
CARD_SLIDES=${CARD_SLIDES:-}
CARD_REPORT_ONLY=${CARD_REPORT_ONLY:-0}
CARD_MEASURE_ONLY=${CARD_MEASURE_ONLY:-0}
CARD_CACHE_JOB=${CARD_CACHE_JOB:-}
CARD_SAMPLES=${CARD_SAMPLES:-/work/u26130998/scratch/diag/results/ExpPhaseSeparation/samples.csv}
CARD_REFERENCE=${CARD_REFERENCE:-/work/u26130998/result/Card/card_reference.tsv}
OUT=/work/u26130998/result/$SLURM_JOB_NAME/$CARD_RECIPE

echo "======== the recipe of this job ========"
echo "  job $SLURM_JOB_ID name $SLURM_JOB_NAME gpus $CUDA_VISIBLE_DEVICES"
echo "  recipe $CARD_RECIPE  features $CARD_FEATURES  slides ${CARD_SLIDES:-all}  report only $CARD_REPORT_ONLY  measure only $CARD_MEASURE_ONLY"
echo "  cache job ${CARD_CACHE_JOB:-$SLURM_JOB_NAME}"
echo "  samples $CARD_SAMPLES"
echo "  reference $CARD_REFERENCE"
echo "  out $OUT"
echo "========================================"

args=(--recipe "$CARD_RECIPE" --features "$CARD_FEATURES" --out "$OUT" --samples "$CARD_SAMPLES" --reference "$CARD_REFERENCE")
[ -n "$CARD_SLIDES" ] && args+=(--slides "$CARD_SLIDES")
[ "$CARD_REPORT_ONLY" = "1" ] && args+=(--report-only)
[ "$CARD_MEASURE_ONLY" = "1" ] && args+=(--measure-only)
[ -n "$CARD_CACHE_JOB" ] && args+=(--cache-job "$CARD_CACHE_JOB")
python -u -m locascope.training.Card.run "${args[@]}"
status=$?
echo ""
if [ $status -eq 0 ]; then echo "======== ALL PASS ========"; else echo "======== FAILED (exit $status) ========"; fi
exit $status
