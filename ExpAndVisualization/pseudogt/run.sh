#!/bin/bash
# ExpAndVisualization / pseudogt: the pseudo ground truth of the screening photos (pseudogt/pseudo_gt.py), five voters + ECC + leave-one-out.
#   RUN=fresh sbatch -J ExpPseudoGt ExpAndVisualization/pseudogt/run.sh                      (every photo of the sample file; fresh removes the two csv files first)
#   RUN=resume sbatch -J ExpPseudoGt ExpAndVisualization/pseudogt/run.sh                     (the photos without a row only; the rows already made are kept as they are)
#   UNITS=<slide>_<index>,... picks photos (in this order); SAMPLE_LIST= the sample file (tab separated: slide, index, sq_x, sq_y, share; default the screening photos
#   result/ExpStage3Scope/samples/screen_all.tsv, which the scratch tool's MODE=draw wrote and this job only reads); OUT= the result directory (default results/pseudogt).
#   -> results/pseudogt/{pseudo_gt.csv, pseudo_gt_loo.csv, manifest_pseudogt.txt}; the readers (LocalizationAccuracy, the evaluation set, the demo's verify page) take that directory.
#SBATCH --job-name=ExpPseudoGt
#SBATCH --partition=8gpus
#SBATCH --time=01:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --ntasks-per-node=1
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x
RUN="${RUN:?RUN=fresh|resume (no default): fresh removes the two csv files first, resume keeps the rows already made}"
case "$RUN" in
  fresh|resume) ;;
  *) echo "RUN must be fresh or resume, got '$RUN'"; exit 2 ;;
esac
UNITS="${UNITS:-}"
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
export TORCH_HOME=$LOCASCOPE_OUTPUT_ROOT/model_weights/torch     # the learned matchers' weights (the compute nodes have no internet)
SAMPLE_LIST="${SAMPLE_LIST:-$LOCASCOPE_OUTPUT_ROOT/result/ExpStage3Scope/samples/screen_all.tsv}"
RESULTS=$(python -m ExpAndVisualization.core.paths RESULTS)
OUT="${OUT:-$RESULTS/pseudogt}"
echo "======== pseudo ground truth: RUN $RUN   sample list $SAMPLE_LIST   units ${UNITS:-<every photo of the list>}   out $OUT ========"
rc=0
python -u -m ExpAndVisualization.pseudogt.pseudo_gt "$OUT" --run "$RUN" --sample-list "$SAMPLE_LIST" ${UNITS:+--units "$UNITS"} || rc=$?
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
