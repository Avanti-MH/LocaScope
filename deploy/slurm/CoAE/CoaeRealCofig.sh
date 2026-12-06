#!/bin/bash
#SBATCH --job-name=CoaeRealCofig         # -> log/%x, result/%x/real_cofig.json
#SBATCH --partition=8gpus
#SBATCH --time=00:20:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12               # 12 per GPU, the H200 cap
#SBATCH --mem=200G                       # 200G per GPU, the H200 cap
#SBATCH --ntasks-per-node=1
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x

# =============================================================================
#  THE RECIPE: the predicted Co-figure of the chosen checkpoint (A1's last epoch) against the one computed from the real validation
#  photo itself (locascope/training/CoAE/final.py cofig; Validate.real_cofig): a signal, cos / scaled MSE. Reads real photos: send it
#  after the RealTest arms. Reported beside the probe's `map` rows, not judged.
#    sbatch deploy/slurm/CoAE/CoaeRealCofig.sh
# =============================================================================
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
CKPT=$(python -m locascope.core.weights where CoAE/large-mix-vref/epoch2.pt) || exit 2
FOVS=$LOCASCOPE_OUTPUT_ROOT/result/CoaeTrain/val_fovs.csv
OUT=$LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME
echo "======== the recipe of this job ========"
echo "  job $SLURM_JOB_ID name $SLURM_JOB_NAME on $(hostname) gpus $CUDA_VISIBLE_DEVICES"
echo "  checkpoint $CKPT"
echo "  photos     $FOVS"
echo "  out        $OUT (real_cofig.json)"
echo "========================================"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
python -u -m locascope.training.CoAE.final cofig --checkpoint "$CKPT" --fovs "$FOVS" --out "$OUT"
status=$?
echo ""
if [ $status -eq 0 ]; then echo "======== ALL DONE ========"; else echo "======== FAILED (exit $status) ========"; fi
exit $status
