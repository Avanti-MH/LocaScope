#!/bin/bash
#SBATCH --job-name=TestCard               # -> log/%x, result/%x/
#SBATCH --partition=8gpus
#SBATCH --time=01:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1                 # the partition takes at least 1; the DenseSource test simulates on the GPU
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039
#SBATCH -o /work/u26130998/log/%x
#SBATCH -e /work/u26130998/log/%x

# =============================================================================
#  Every test of the factor card (locascope/training/Card), one after the other; each part is run once:
#    1  tests/TestCard/test_card.py        no slide, no FM: the quarter turns and the facing, the place's candidates, the reduction of the scores,
#                                          the cache's places and scores (round trip bit for bit, ids), the card's quantities and the bootstrap, the registry
#    2  tests/TestCard/test_card_slide.py  on 1 slide: the HEST regions from the stored mask, the tiles of the confirmed photos, skip = run in the random stream; DenseSource on the probe's first cell
#  Batches 1 and 2 of the port (the small modules; the sources, providers, runner). The sample list is the driver's parameter: CARD_SAMPLES (default the phase-separation experiments' list).
#    sbatch deploy/slurm/Card/TestCard.sh
# =============================================================================
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd /work/u26130998/LocaScope || exit 2
source deploy/slurm/_env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

echo "======== the recipe of this job ========"
echo "  job $SLURM_JOB_ID name $SLURM_JOB_NAME gpus $CUDA_VISIBLE_DEVICES"
echo "  samples ${CARD_SAMPLES:-/work/u26130998/scratch/diag/results/ExpPhaseSeparation/samples.csv}"
echo "========================================"
status=0
run() {                                     # name, command...: runs it, keeps the first failure's exit code
  local name=$1; shift
  echo ""; echo "======== $name ========"
  "$@"; local rc=$?
  [[ $rc -ne 0 && $status -eq 0 ]] && status=$rc
  echo "======== $name: exit $rc ========"
}
run "1 test_card" python -u tests/TestCard/test_card.py
run "2 test_card_slide" python -u tests/TestCard/test_card_slide.py
echo ""
if [ $status -eq 0 ]; then echo "======== ALL PASS ========"; else echo "======== FAILED (exit $status) ========"; fi
exit $status
