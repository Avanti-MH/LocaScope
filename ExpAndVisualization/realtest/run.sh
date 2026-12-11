#!/bin/bash
# ExpAndVisualization: the tables and the matcher figures, every generator in turn, from the caches (no GPU work).
#   sbatch -J ExpScreenTable ExpAndVisualization/realtest/run.sh                       -> every generator of TABLES
#   TABLES="main matcher" sbatch -J ExpScreenTable ExpAndVisualization/realtest/run.sh  -> some of them
#   A        domaingap_analysis/A_phenomenon.py table   -> results/domaingap_analysis/A/2_motivation/
#   D        domaingap_analysis/D_coae.py table         -> results/domaingap_analysis/D/3_variants/ and D/R/3_variants/
#   S        domaingap_analysis/S_phasetiles.py         -> results/domaingap_analysis/S/{1_phasetiles_search,2_routes,3_ladder}/
#   main     main_table/report.py all                   -> results/main_table/{main,stage1,stage3,vit_size}/
#   matcher  matcher_scope/report.py                    -> results/matcher_scope/
#   stage3   stage3_merge/report.py                     -> results/stage3_merge/ (read scale, box merging, Cascaded Lists; tables and figures)
#   sim      sim_params/examples.py                     -> results/sim_params/examples/ (one WSI field through each single change and each named simulator; not in the default TABLES: TABLES=sim)
#   each writes long.tsv, table.md and table_<layout>.tex (booktabs)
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
TABLES="${TABLES:-A D S main matcher stage3}"
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
rc=0
for t in $TABLES; do
  case "$t" in
    A)       mod=(ExpAndVisualization.domaingap_analysis.A_phenomenon table) ;;
    D)       mod=(ExpAndVisualization.domaingap_analysis.D_coae table) ;;
    S)       mod=(ExpAndVisualization.domaingap_analysis.S_phasetiles) ;;
    main)    mod=(ExpAndVisualization.main_table.report all) ;;
    matcher) mod=(ExpAndVisualization.matcher_scope.report) ;;
    stage3)  mod=(ExpAndVisualization.stage3_merge.report) ;;
    sim)     mod=(ExpAndVisualization.sim_params.examples) ;;
    *) echo "unknown table generator '$t' (A D S main matcher stage3 sim)"; rc=2; continue ;;
  esac
  echo "======== $t: python -m ${mod[*]} ========"
  python -u -m "${mod[@]}" || rc=$?
done
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
