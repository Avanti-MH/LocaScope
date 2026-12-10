#!/bin/bash
# ExpAndVisualization / phasetiles: steps of the step-by-step demo, in order, in one job.  STEP="s00_pick s01_filters s02_maps s03_crop s04_tiles s05_list" sbatch -J ExpPhasetilesDemo ExpAndVisualization/phasetiles/run.sh
#SBATCH --job-name=ExpPhasetilesDemo
#SBATCH --partition=8gpus
#SBATCH --time=00:30:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks-per-node=1
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x
STEP="${STEP:?STEP=<script names without .py, space separated>, e.g. "s00_pick s01_filters"}"
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
RESULTS=$(python -m ExpAndVisualization.core.paths RESULTS)
rc=0
for s in $STEP; do
  OUT=$RESULTS/phasetiles/$s
  echo "======== phasetiles demo step $s -> $OUT ========"
  python -u -m "ExpAndVisualization.phasetiles.$s" "$OUT" || rc=$?
done
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
