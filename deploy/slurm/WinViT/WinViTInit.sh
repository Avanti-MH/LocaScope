#!/bin/bash
#SBATCH --job-name=WinViTInit           # Job name -> log/<name>, result/<name>/ (explained_init.tsv)
#SBATCH --partition=16gpus                # Partition: 2 nodes x 8 GPUs, as WinProjFit.sh
#SBATCH --time=01:00:00                   # reading or encoding the levels of 100 slides over 16 GPUs, then two eigenvector fits; a long first slide (log) means the cache missed: look, do not lengthen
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
source deploy/slurm/_env.sh    # HF_HOME, PYTHONPATH; PRETEST (the tests run first, in this job)

# =============================================================================
#  locascope/training/WinViT/fit_init.py -- the start of WinViT: the PCAs of P (tile projection) and G (anchors' vector)
#
#  The slides are the ones the training uses: @pure-train, N_TRAIN_WSI of each dataset (Ki67 and HE); their levels are read from the disk cache
#  result/cache/WinEmbed/ or encoded and written to it (the processes share the slides). Every level and window shape is fitted together.
#  Writes <out>/weights/WinViT/pure-train--<encoder>--<pooling>--anc1024--best.pt and ...--anc512--best.pt (the arms `+anc1024`, `+anc512`; <out> is
#  result/<job name>/ for an Exp* or Smoke* job, result/WinEmbed/ for any other name; a run is refused when they are there, a smoke run clears its own
#  weights/ and state/ first) and result/<job>/explained_init.tsv. The arms read them from model_weights/<tier>/stage2/WinViT/ (the user copies them).
#
#    PRETEST="retriever:test_winvit,test_neural,test_arm_spec,test_naming" .claude/tools/submit.sh --note "..." -- deploy/slurm/WinViT/WinViTInit.sh   # from LocaScope/
#    SMOKE=1 sbatch -J SmokeWinViTInit --partition=8gpus --nodes=1 --gpus-per-node=1 --cpus-per-task=12 --mem=200G --time=01:00:00 \
#        deploy/slurm/WinViT/WinViTInit.sh                                                       # 2 slides a dataset, 200 windows; its own weights, cache and result
#    DRY_RUN=1 bash deploy/slurm/WinViT/WinViTInit.sh                                            # the settings; opens nothing
#
#  Submit from LocaScope/ (the script has no cd). Every flag of fit_init.py and of WinEmbed/train.py can be given in EXTRA.
# =============================================================================
ENCODER="${ENCODER:-Uni2CoAE+xP2}"
POOLING="${POOLING:-cls}"
SHAPES="${SHAPES:-4x4 4x5 5x4}"          # the window shapes fitted; a query of another shape is refused
WINDOWS_PER_LEVEL="${WINDOWS_PER_LEVEL:-1000}"   # drawn per (slide, level, shape)
N_TRAIN_WSI="${N_TRAIN_WSI:-50}"         # slides per training dataset (@pure-train: Ki67 and HE -> 100 slides)
STAIN="${STAIN:-}"                       # '' = every stain
READ_WORKERS="${READ_WORKERS:-5}"        # slide-read workers a process (WinEmbed.sh)
SEED="${SEED:-0}"
EXTRA="${EXTRA:-}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [ "$SMOKE" = "1" ]; then
  N_TRAIN_WSI=2; WINDOWS_PER_LEVEL=200
  # A smoke run's weights, cache and result go under its own job name (Smoke*), so that `make clean-smoke` takes them away and a
  # real run's files are never written over.
  if [ "$DRY_RUN" != "1" ]; then
    case "${SLURM_JOB_NAME:-}" in
      Smoke*) ;;
      *) echo "SMOKE=1 needs a job name that starts with Smoke: sbatch -J SmokeWinViTInit ..."; exit 2 ;;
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

# One process per GPU the job was given (`torchrun`), two nodes: a torchrun on each, joined at the first (as WinProjFit.sh).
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

echo "WinViTInit: encoder $ENCODER, pooling $POOLING, shapes $SHAPES, $WINDOWS_PER_LEVEL windows per (slide, level, shape), $N_TRAIN_WSI slides of each dataset, stain '${STAIN:-all}', seed $SEED"
echo "  $NODES node(s) x $GPUS GPU(s): $LAUNCH"
echo "  pretest: ${PRETEST:-none}"
echo "  extra: ${EXTRA:-none}"
if [ "$DRY_RUN" = "1" ]; then echo "dry run: nothing opened, nothing written"; exit 0; fi

export PYTHONUNBUFFERED=1      # under torchrun a process's stdout is a pipe: without this the log fills in blocks
export OMP_NUM_THREADS=1       # what torchrun sets anyway; set, it does not print its warning
export PYTHONWARNINGS="ignore:Plan failed with a cudnnException:UserWarning"   # the tissue segmenter's, once a call

# Every line of a process starts with [r<rank>]; they are all in this job's log.
$LAUNCH -m locascope.training.WinViT.fit_init \
  --encoder "$ENCODER" --pooling "$POOLING" --n-train-wsi "$N_TRAIN_WSI" --read-workers "$READ_WORKERS" --real-val "" \
  --shapes $SHAPES --windows-per-level "$WINDOWS_PER_LEVEL" --stain "$STAIN" --seed "$SEED" $EXTRA
exit $?
