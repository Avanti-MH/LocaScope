#!/bin/bash
# ExpAndVisualization: the comparison tables of the arms listed in table files (core/screening.py), any experiment's tables.
#   TABLE="story/tables/story01_fm_training.tsv story/tables/story02_coae_variants.tsv" sbatch -J ExpScreenTable ExpAndVisualization/realtest/run.sh
#   -> results/<experiment>/<table name>/{long.tsv,table.md}, each table in turn, then the marked tables of results/story/Story.md are filled (story/fill_tables.py)
#   each table line names its cache (column cache: ExpRealTest = the screening list, RealTest = every photo).
#SBATCH --job-name=ExpScreenTable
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
TABLE="${TABLE:?TABLE=<table files <experiment>/tables/<name>.tsv, space separated>}"
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
ROOT=$(python -m ExpAndVisualization.core.paths ROOT)
RESULTS=$(python -m ExpAndVisualization.core.paths RESULTS)
rc=0
for t in $TABLE; do                        # <experiment>/tables/<name>.tsv (relative to ROOT) -> results/<experiment>/<name>/
  exp=${t%%/*}
  name=$(basename "$t" .tsv)
  echo "======== table $t -> $RESULTS/$exp/$name ========"
  python -u -m ExpAndVisualization.core.screening "$ROOT/$t" "$RESULTS/$exp/$name" || rc=$?
done
echo "======== fill the tables of the story ========"
python -u -m ExpAndVisualization.story.fill_tables "$RESULTS/story/Story.md" "$RESULTS" || rc=$?
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
