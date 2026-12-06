#!/bin/bash
#SBATCH --job-name=WinProjFit           # Job name -> log/<name>, result/<name>/ (explained.tsv)
#SBATCH --partition=16gpus                # Partition: 2 nodes x 8 GPUs, as WinEmbed.sh
#SBATCH --time=01:00:00                   # encoding 50 slides over 16 GPUs, then the eigenvectors; a long first slide (log) means the cache missed: look, do not lengthen
#SBATCH --account=MST114560               # Account
#SBATCH --nodes=2                         # Number of nodes
#SBATCH --gpus-per-node=8                 # one process per card, sharing the slides
#SBATCH --cpus-per-task=96                # 12 per GPU, the H200 cap: slide reads
#SBATCH --mem=1600G                       # 200G per GPU, the H200 cap
#SBATCH --ntasks-per-node=1               # Tasks per node
#SBATCH -o ../log/%x         # STDOUT
#SBATCH -e ../log/%x         # STDERR

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
source deploy/slurm/_env.sh    # HF_HOME; must be exported before python starts

# =============================================================================
#  locascope/training/WinEmbed/fit_proj.py -- the window vectors nothing is trained for (WinProjector)
#
#  A window's unit tiles, concatenated, are projected: a PCA per (slide level, window shape) -- `+pca512`, `+pca1024` --, one PCA per
#  window shape over every level -- `+pca512all`, `+pca1024all`, the control --, and a seeded random matrix -- `+rand512`, `+rand1024`.
#  The slides are the Ki67 ones of @pure-train (N_TRAIN_WSI of them, as WinEmbed.sh); their levels are read from the disk cache
#  result/cache/WinEmbed/ or encoded and written to it (the processes share the slides, as the precompute of WinEmbed.sh does).
#
#    .claude/tools/submit.sh ... -- deploy/slurm/WinEmbed/WinProjFit.sh                            # the fit; from LocaScope/
#    SMOKE=1 sbatch -J SmokeWinProjFit --partition=8gpus --nodes=1 --gpus-per-node=1 --cpus-per-task=12 --mem=200G --time=01:00:00 \
#        deploy/slurm/WinEmbed/WinProjFit.sh                                                       # 2 slides, 200 windows, dim 512; its own weights, cache and result
#    DRY_RUN=1 bash deploy/slurm/WinEmbed/WinProjFit.sh                                            # the settings; opens nothing
#
#  The weights are written to <out>/weights/WinConv/pure-train--<encoder>--<pooling>--pca512--best.pt, ... (<out> is result/<job name>/ for an Exp* or
#  Smoke* job, result/WinEmbed/ for any other name; a run is refused when they are there, a smoke run clears its own weights/ and state/ first). The arms
#  `<encoder>:WinEmbed::<pooling>+pca512` read them from model_weights/<tier>/stage2/WinConv/ (the user copies them). Submit from LocaScope/ (the script has no cd).
#
#  Every flag of fit_proj.py and of cli/train.py can be given in EXTRA, e.g. EXTRA="--windows-per-level 2000".
# =============================================================================
ENCODER="${ENCODER:-Uni2CoAE+RPV2}"
POOLING="${POOLING:-cls}"
DIMS="${DIMS:-512 1024}"                 # the dims of the arms: each has +pca<dim>, +pca<dim>all, +rand<dim> (ArmSpec.WINEMBED_EMBEDDERS)
SHAPES="${SHAPES:-4x4 4x5 5x4}"          # the window shapes fitted; a query of another shape is refused
WINDOWS_PER_LEVEL="${WINDOWS_PER_LEVEL:-1000}"   # drawn per (slide, level, shape)
N_TRAIN_WSI="${N_TRAIN_WSI:-50}"         # slides per training dataset, the Ki67 ones (WinEmbed.sh: 50)
READ_WORKERS="${READ_WORKERS:-5}"        # slide-read workers a process (WinEmbed.sh)
SEED="${SEED:-0}"
EXTRA="${EXTRA:-}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [ "$SMOKE" = "1" ]; then
  DIMS="512"; N_TRAIN_WSI=2; WINDOWS_PER_LEVEL=200
  # A smoke run's weights, cache and result go under its own job name (Smoke*), so that `make clean-smoke` takes them away and a
  # real run's files are never written over.
  if [ "$DRY_RUN" != "1" ]; then
    case "${SLURM_JOB_NAME:-}" in
      Smoke*) ;;
      *) echo "SMOKE=1 needs a job name that starts with Smoke: sbatch -J SmokeWinProjFit ..."; exit 2 ;;
    esac
    # a smoke run starts from nothing: its own weights/ and state/ are cleared (a Smoke folder only), or it would be refused as taken
    case "$LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME" in
      */result/Smoke*) rm -rf "$LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME/weights" "$LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME/state" ;;
      *) echo "smoke clear: not a Smoke folder"; exit 2 ;;
    esac
    EXTRA="--out $LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME --feature-cache-job $SLURM_JOB_NAME $EXTRA"
  fi
  EXTRA="--min-windows-per-dim 0.1 $EXTRA"       # 2 slides give few windows at a coarse level
fi
# An experiment (job name Exp*) keeps its weights under result/<job name>/, as a smoke run does. Its level features are the shared ones (result/cache/WinEmbed/),
# which a real run reads too: only a smoke run has a cache of its own.
case "${SLURM_JOB_NAME:-}" in
  Exp*) [ "$DRY_RUN" != "1" ] && EXTRA="--out $LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME $EXTRA" ;;
esac

# One process per GPU the job was given (`torchrun`), two nodes: a torchrun on each, joined at the first (as WinEmbed.sh).
GPUS="${SLURM_GPUS_ON_NODE:-1}"
NODES="${SLURM_NNODES:-1}"
LAUNCH="python -u"
if [ "$NODES" -gt 1 ]; then
  HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  # --kill-on-bad-exit=1: a node's torchrun that ends non-zero (one of its processes failed: training/Ranks.run_ranked) ends the other nodes' at once
  LAUNCH="srun --kill-on-bad-exit=1 --ntasks=$NODES --ntasks-per-node=1 torchrun --nnodes=$NODES --nproc_per_node=$GPUS --rdzv_backend=c10d --rdzv_endpoint=$HEAD_NODE:29500 --rdzv_id=$SLURM_JOB_ID"
elif [ "$GPUS" -gt 1 ]; then
  LAUNCH="torchrun --standalone --nproc_per_node=$GPUS"
fi

echo "WinProjFit: encoder $ENCODER, pooling $POOLING, dims $DIMS, shapes $SHAPES, $WINDOWS_PER_LEVEL windows per (slide, level, shape), $N_TRAIN_WSI Ki67 slides, seed $SEED"
echo "  $NODES node(s) x $GPUS GPU(s): $LAUNCH"
echo "  extra: ${EXTRA:-none}"
if [ "$DRY_RUN" = "1" ]; then echo "dry run: nothing opened, nothing written"; exit 0; fi

export PYTHONUNBUFFERED=1      # under torchrun a process's stdout is a pipe: without this the log fills in blocks
export OMP_NUM_THREADS=1       # what torchrun sets anyway; set, it does not print its warning
export PYTHONWARNINGS="ignore:Plan failed with a cudnnException:UserWarning"   # the tissue segmenter's, once a call

# Every line of a process starts with [r<rank>]; they are all in this job's log.
$LAUNCH -m locascope.training.WinEmbed.fit_proj \
  --encoder "$ENCODER" --pooling "$POOLING" --n-train-wsi "$N_TRAIN_WSI" --read-workers "$READ_WORKERS" --real-val "" \
  --dims $DIMS --shapes $SHAPES --windows-per-level "$WINDOWS_PER_LEVEL" --seed "$SEED" $EXTRA
exit $?
