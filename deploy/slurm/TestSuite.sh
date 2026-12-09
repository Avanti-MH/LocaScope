#!/bin/bash
#SBATCH --job-name=TestSuite              # -> log/%x, result/%x/
#SBATCH --partition=8gpus
#SBATCH --time=01:00:00
#SBATCH --account=MST114560
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1                 # the partition takes at least 1; the GPU tests use it
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G                        # the largest a suite needs (coae, stages); 8gpus caps 200G a GPU
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=25a-hgpn001,25a-hgpn003,25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn039,25a-hgpn057,25a-hgpn062,25a-hgpn069,25a-hgpn083,25a-hgpn149,25a-hgpn165,25a-hgpn167
#SBATCH -o ../log/%x
#SBATCH -e ../log/%x

# =============================================================================
#  Any list of the repo's tests in ONE job. The registry is tests/suites.py (python tests/suites.py --list).
#
#    TESTS="retriever,config,stage2" sbatch deploy/slurm/TestSuite.sh
#    LOCASCOPE_ROOT=<another checkout> TESTS=... sbatch -J Exp<Name> <that checkout>/deploy/slurm/TestSuite.sh   # run a copy, not the repo
#    TESTS="retriever:test_context,test_naming,config" sbatch deploy/slurm/TestSuite.sh     # name:sub1,sub2 = only those subsets
#    TESTS=all,weights sbatch -t 04:00:00 deploy/slurm/TestSuite.sh                      # every suite, base and weights tiers; the estimate must fit -t
#    TEST_DATA=<file> TESTS=stages,readpath sbatch deploy/slurm/TestSuite.sh             # the data steps too: the file names the data (KEY=VALUE, tests/suites.py DATA_KNOBS)
#    TESTS=all sbatch -t <time> deploy/slurm/TestSuite.sh                                # base tier only: nothing outside the repo
#
#  Suites: coae simgpu hestft routing retriever ladder datasets ainn analyze config stages patching
#          readpath store tissuemask, and stage2 (= retriever + config + the stage 1+2 run of stages).
#  Tiers (tests/suites.py TIERS): base always; weights with the weights token; data only on the data the user names.
#  Each suite prints its own ALL PASS / FAILED (exit N), one failing suite does not stop the next; a table at the end,
#  and the last line of the log is ALL PASS or FAILED (exit N). The estimated minutes of the chosen suites are printed first
#  and the job stops if they exceed its time limit. The suites' knobs (ENCODER, LEVELS, ...; the data knobs: <SUITE>_<NAME>) are
#  environment variables, listed in tests/suites.py with the suite that owns them.
#
#  The environment is the union of what the suites need: modules, conda env, _env.sh (HF_HOME, WANDB_DIR, PYTHONPATH), and
#  PYTHONUNBUFFERED. What only some of them set (OMP_NUM_THREADS=1 for coae/simgpu, PYTHONWARNINGS for coae/simgpu,
#  TORCH_HOME for stages, COAE_SIM_OUT) stays per step in the registry, so one suite's setting does not reach another's.
#  One exclude list; --mem / --cpus are the largest any suite needs.
# =============================================================================
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6
conda activate locascope
# LOCASCOPE_ROOT: the checkout the tests run (default: the directory the job was sent from); sbatch copies this script, so the root cannot come from its own path
cd "${LOCASCOPE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 2
source deploy/slurm/_env.sh
export PYTHONUNBUFFERED=1

if [ -z "${TESTS:-}" ]; then
  echo "TESTS is empty: TESTS=\"retriever,config,stage2\" sbatch deploy/slurm/TestSuite.sh   (python tests/suites.py --list)"
  echo "======== FAILED (exit 2) ========"
  exit 2
fi
echo "  job $SLURM_JOB_ID name $SLURM_JOB_NAME gpus $CUDA_VISIBLE_DEVICES"
python -u tests/suites.py --tests "$TESTS"
exit $?
