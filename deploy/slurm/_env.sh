# Sourced by every jobscript, right after `conda activate`. Not executable and
# not a job: it sets what has to be true BEFORE python starts.
#
# ---------------------------------------------------------------------------
# The roots: the ONE place a jobscript learns where things are
# ---------------------------------------------------------------------------
# A jobscript starts in the checkout (sbatch from the repo root, or `bash deploy/slurm/X.sh` from it) or with LOCASCOPE_ROOT
# set, and cds there before it sources this file: sbatch runs a COPY of the script, so the root cannot come from the
# script's own path. The three variables are exported: python reads the same two roots (locascope/paths.py), and what
# this script starts (srun workers, `bash deploy/slurm/Y.sh`) inherits them.
#   LOCASCOPE_ROOT          the checkout
#   LOCASCOPE_OUTPUT_ROOT   result/ log/ model_weights/ repo/ DemoLocaScope/   (default: the directory above the checkout)
#   LOCASCOPE_DATA_ROOT     datasets/                                          (default: the same)
# `#SBATCH -o ../log/%x` cannot read a variable: it is the default layout, written relative to the checkout. With
# LOCASCOPE_OUTPUT_ROOT somewhere else, give sbatch `-o "$LOCASCOPE_OUTPUT_ROOT/log/%x" -e "$LOCASCOPE_OUTPUT_ROOT/log/%x"`.
export LOCASCOPE_ROOT="${LOCASCOPE_ROOT:-$PWD}"
if [ ! -f "$LOCASCOPE_ROOT/locascope/paths.py" ]; then
  echo "_env.sh: $LOCASCOPE_ROOT is not the LocaScope checkout (submit from the repo root, or set LOCASCOPE_ROOT)" >&2
  exit 2
fi
export LOCASCOPE_OUTPUT_ROOT="${LOCASCOPE_OUTPUT_ROOT:-$(dirname "$LOCASCOPE_ROOT")}"
export LOCASCOPE_DATA_ROOT="${LOCASCOPE_DATA_ROOT:-$(dirname "$LOCASCOPE_ROOT")}"

# ---------------------------------------------------------------------------
# HF_HOME, and why a Python-side default cannot do this job
# ---------------------------------------------------------------------------
# huggingface_hub reads HF_HOME and HF_HUB_CACHE into module-level constants at
# ITS OWN import (huggingface_hub/constants.py -- os.getenv at import time, not
# at download time). Every value written after that is read by nobody.
#
# Each encoder module therefore does os.environ.setdefault('HF_HOME', ...) above
# its `import timm`, which is correct for the process that imports the encoder
# first -- and that process is the exception. bench_stage2_retriever imports
# TissueSeg, which imports HestSeg, which imports transformers, which
# imports huggingface_hub, all before the encoder module is named. The constants
# were frozen to ~/.cache/huggingface, and 2.6 GB of UNI2 was re-downloaded on
# 2026-08-21 while a complete copy sat in /work.
#
# Exporting here dissolves the whole race: the value is in the environment
# before the interpreter starts, so every setdefault sees it already set and
# leaves it alone, whichever module wins the import. That is also why the
# modules use setdefault and not `=` -- this line has to be able to win.
#
# One directory for all encoders, not one per model. Blobs are addressed by
# hash under $HF_HOME/hub, so sharing costs nothing and splitting bought
# nothing: the split was three chances to freeze the wrong one.
#
# It lives in /work rather than $HOME because $HOME is a small quota and the
# weights are ~7 GB before CONCH. LOCASCOPE_OUTPUT_ROOT is honoured for the same
# reason _paths.py honours it -- one knob moves everything a run touches.
export HF_HOME="${HF_HOME:-$LOCASCOPE_OUTPUT_ROOT/model_weights}"

# Offline runs are NOT set here. A missing weight file would then fail with a
# connection error rather than downloading, and the first run of a new encoder
# is exactly when that would bite. Set HF_HUB_OFFLINE=1 in the environment when
# you want the network refusal.

# ---------------------------------------------------------------------------
# wandb: writing outside the checkout, and WANDB_MODE made to work
# ---------------------------------------------------------------------------
# WANDB_MODE IS DELIBERATELY NOT SET HERE. A real run streams, and normal2
# nodes DO reach api.wandb.ai (verified 2026-08-28, after the opposite
# assumption had been written in a job script as a fact and cost one run). Offline is for
# a smoke run, not for the project.
#
# What DID change on 2026-09-16 is that the variable now works at all. Every
# training loop calls `wandb.init(mode=...)` with an EXPLICIT argument, and an
# explicit `mode=` beats WANDB_MODE -- so the literal 'online' those files
# carried made the environment variable look like it was being ignored. Their
# defaults now read it (each training CLI's
# `--wandb-mode`), so
#
#     sbatch --export=ALL,WANDB_MODE=offline ...
#
# is how a smoke run stays off the server, and `wandb sync <run dir>` uploads
# it afterwards if it turns out to be worth keeping.

# wandb writes its run directories to $WANDB_DIR/wandb, and $WANDB_DIR defaults
# to the CURRENT DIRECTORY -- which is the repo, since jobscripts are submitted
# from the checkout. That put 101 MB of run output inside the working tree by
# 2026-09-16, against the rule that everything a run produces lives
# outside the checkout where an `rm -rf` of the tree or a `git clean` cannot
# take it and nothing can be staged by accident. Same knob, same reason, as
# HF_HOME above.
export WANDB_DIR="${WANDB_DIR:-$LOCASCOPE_OUTPUT_ROOT}"

# The repo root on PYTHONPATH. Every module imports by its full name (`locascope.core.cache.Cache`).
# Entry points start as `python -m locascope.cli.x`, which already puts the working directory (the repo
# root: jobs are submitted from the checkout) on sys.path; the tests are still started by path
# (`python tests/test_x.py`), which puts only the test's own directory there, so the repo root stays here.
export PYTHONPATH="${LOCASCOPE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# torch.compile (the tile encoders, `compile` on Uni2EncoderConfig / CoaeEncoderConfig) keeps its Inductor and Triton kernels here, not in /tmp:
# a second job reads them back instead of compiling again.
export TORCHINDUCTOR_CACHE_DIR=$LOCASCOPE_OUTPUT_ROOT/result/cache/torch_compile/inductor
export TRITON_CACHE_DIR=$LOCASCOPE_OUTPUT_ROOT/result/cache/torch_compile/triton
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"


# One log per job: merge_pieces (ranks, shards) and the array-task EXIT trap that appends a task's log to the main log. See _logs.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_logs.sh"
# ---------------------------------------------------------------------------
# PRETEST: the tests a job needs, run INSIDE the job before its work
# ---------------------------------------------------------------------------
# `PRETEST="config,retriever" sbatch deploy/slurm/RealTest.sh` runs `tests/suites.py --tests "$PRETEST"` first, in this job, under this job's
# name and log; a failure ends the job (exit 1) before any work. One job instead of a TestSuite job + a dependency: no extra job slot, no
# GPU idling between them, no waiting. Array jobs: every task runs it (keep PRETEST to quick suites, minutes). TestSuite.sh itself
# ignores it (it runs TESTS).
if [ -n "${PRETEST:-}" ] && [ "${SLURM_JOB_NAME:-}" != "TestSuite" ]; then
  echo "======== pretest: $PRETEST (job ${SLURM_JOB_ID:-?} ${SLURM_JOB_NAME:-?}${SLURM_ARRAY_TASK_ID:+ task $SLURM_ARRAY_TASK_ID}) ========"
  _repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"          # the checkout this _env.sh belongs to, whatever the job cd-ed into
  if ! (cd "$_repo" && python -u tests/suites.py --tests "$PRETEST"); then
    echo "======== pretest FAILED: the job's work is not run ========"
    exit 1
  fi
  echo "======== pretest ALL PASS: the job's work starts ========"
fi
