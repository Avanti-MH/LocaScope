#!/bin/bash
# ExpAndVisualization: the evaluation set, the one scorer, the card, the tests (core/; spec_evalset, milestone 1).
#   MODE=dataset SET=tile256 RUN=fresh|resume sbatch -J ExpEvalSetDataset ExpAndVisualization/run.sh      -> results/evalset/<SET>/   (SET: a key of core.evalsets.sets.EVALSETS)
#   MODE=analysis ANALYSIS=<module of domaingap_analysis> STEP=score|report NAMES=a,b|all PART=k/n(score only) RUN=resume sbatch -J ExpEvalSetCard ExpAndVisualization/run.sh
#                                                                                         -> results/cache/scores/evalset=<set>-<set_id>/cell=<cell>/feature=<tag>/{scores,turns,twins}/ (STEP=score; RUN=resume fills the leaves that are not hits, a time-out loses one feature of one cell)
#                                                                                         -> results/domaingap_analysis/<folder of EXP in domaingap_analysis/common/layout.py>/{per_query.tsv,long.tsv,table.md,*.png|*.pdf (LOCASCOPE_FIGURE_FORMAT, locascope/core/FigureFile.py),run.json} (STEP=report)
#   M1Real: MODE=analysis ANALYSIS=M1_real STEP=score|report RUN=resume
#   X_stain: MODE=analysis ANALYSIS=X_stain STEP=score|report|score,report NAMES=X1_head_scan,X2_head_photo|all RUN=fresh   (score is always fresh)
#   C_signals on PLISM: STEP=score NAMES=xc_r100,xc_offset | STEP=report NAMES=xc_r100,xc_confusion,xc_offset
#   MODE=test TESTS=card,outside,datasets,queries,scorer,layout,page sbatch -J ExpEvalSetTest ExpAndVisualization/run.sh   -> the log ends with ALL PASS or FAILED (exit N)
#   TESTS=heads: the head-fidelity measurement (core/heads/), CPU only
#   TESTS=partial,card,outside: `partial` checks the reports from partial data (core/availability.py)
#   TESTS=page: the width classes, the picture grid and the style checks of every figure (core/page.py, picture_grid.py, figure_check.py); it also writes two sample figures to results/tests/page/
#   Tests 'queries' and 'scorer' read the set that test 'datasets' builds (results/tests/datasets/a): keep that order.
#   RUN=fresh scores the leaves this job asks for again; every other leaf stays. Two jobs may run at once when they score different features.
#   Experiments: domaingap_analysis/M1_real.py (the first read of tile256) and the analyses A_phenomenon, B_intervention, C_signals, D_coae (one a step letter: its reports are that letter's folders; A, D and S also write tables, realtest/run.sh); S_phasetiles (not in the story); X_stain (not in the story: the CoAE heads on H&E beside Ki67).
#SBATCH --job-name=ExpEvalSet
#SBATCH --partition=8gpus
#SBATCH --time=01:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn167,25a-hgpn008,25a-hgpn009,25a-hgpn039,25a-hgpn165,25a-hgpn057,25a-hgpn147,25a-hgpn150
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x
MODE="${MODE:?MODE=dataset|analysis|test}"
RUN="${RUN:-resume}"
case "$RUN" in
  fresh|resume) ;;
  *) echo "RUN must be fresh or resume, got '$RUN'"; echo "FAILED (exit 2)"; exit 2 ;;
esac
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "======== MODE $MODE   RUN $RUN   SET ${SET:-} ANALYSIS ${ANALYSIS:-} STEP ${STEP:-} TESTS ${TESTS:-} ========"
rc=0
case "$MODE" in
  dataset)
    SET="${SET:?SET=<key of core.evalsets.sets.EVALSETS>}"
    python -u -m ExpAndVisualization.core.evalsets.sets "$SET" "$RUN" || rc=$?
    ;;
  analysis)
    # one analysis file of domaingap_analysis (A_phenomenon, C_signals, D_coae, M1_real): its experiments, the score step or the report
    #   MODE=analysis ANALYSIS=C_signals STEP=score|report NAMES=r100,tol_sim,tol_photo,a|all PART=k/n(score only: every n-th feature from the k-th) RUN=resume
    ANALYSIS="${ANALYSIS:?ANALYSIS=<module of domaingap_analysis>}"
    python -u -m "ExpAndVisualization.domaingap_analysis.$ANALYSIS" "${STEP:-report}" "${NAMES:-all}" "$RUN" ${PART:-} || rc=$?
    ;;
  test)
    for t in $(echo "${TESTS:-card,outside,datasets,queries,scorer,layout,page}" | tr ',' ' '); do
      echo "======== test $t ========"
      python -u -m "ExpAndVisualization.tests.test_$t" || rc=$?
    done
    ;;
  *)
    echo "MODE must be dataset, analysis or test, got '$MODE'"; rc=2 ;;
esac
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED (exit $rc)"
exit $rc
