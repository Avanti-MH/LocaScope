#!/bin/bash
#SBATCH --job-name=WinEmbed             # Job name -> log/<name>, result/<name>/
#SBATCH --partition=16gpus                # Partition: 2 nodes x 8 GPUs by default
#SBATCH --time=48:00:00                   # partition 16gpus caps at 2 days
#SBATCH --account=MST114560               # Account
#SBATCH --nodes=2                         # Number of nodes: on 1 node x 8 GPUs every rank holds twice the levels; job 810920 ran
                                          # out of host memory in the precompute (24 levels skipped, Errno 12 at the loaders' fork)
#SBATCH --gpus-per-node=8                 # one process per card, training one model together; fewer: see below
#SBATCH --cpus-per-task=96                # 12 per GPU, the H200 cap: slide reads and photo renders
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
#  locascope/training/WinEmbed -- the second phase of stage 2 (locascope/core/stage2_retrieval/spec.md)
#
#  Several heads are trained in ONE process on the SAME FoVs: a level of a slide
#  is encoded once and every head trains on it, and nothing of it is kept on disk
#  (no feature store, no candidate lists: they are made when used).
#
#    sbatch deploy/slurm/WinEmbed/WinEmbed.sh                       # winembed, uni2 cls_avg (K = 500 of its list)
#    ENCODER=gigapath EXTRA="--k 100" sbatch deploy/slurm/WinEmbed/WinEmbed.sh
#    HEADS=winembed TAG=run1 sbatch deploy/slurm/WinEmbed/WinEmbed.sh
#    HEADS=winembed ENCODER=GigaCoAE+RN3 POOLING=latent sbatch deploy/slurm/WinEmbed/WinEmbed.sh   # a CoAE network's usage as the tile feature (winembed only)
#    REAL_VAL=auto HEADS=winembed sbatch deploy/slurm/WinEmbed/WinEmbed.sh   # + the real photos of real_val/<name>.tsv scored every epoch, observed only (list in result/WinEmbed/real_val/; no list yet: train.py makes it first, once, from its recipe in real_val/make_list.py)
#    REAL_VAL=auto REAL_VAL_BUILD_ONLY=1 sbatch --partition=8gpus --gpus-per-node=1 --cpus-per-task=4 --mem=16G --time=00:30:00 deploy/slurm/WinEmbed/WinEmbed.sh   # only the list, no training
#    DRY_RUN=1 bash deploy/slurm/WinEmbed/WinEmbed.sh                # the plan; opens nothing
#    SMOKE=1 sbatch deploy/slurm/WinEmbed/WinEmbed.sh                # 2 slides a dataset, 3 visits, 1 epoch
#
#  The weights are written to <results>/WinEmbed/weights/ and read from there by
#  a recipe (WinEmbed/weights/<file>.pt). One checkpoint per head: `_best` (the
#  epoch best at SELECT_K on the held-out FoVs) and `_last`.
#
#  Every flag of cli/train.py can be given in EXTRA, e.g.
#    EXTRA="--sampler-n-per-rung 100 --fov-per-visit 96" sbatch ...
# =============================================================================
HEADS="${HEADS:-winembed}"
ENCODER="${ENCODER:-uni2}"              # the sliding window's encoder: uni2 | gigapath | GigaCoAE+<arm> (POOLING a usage; winembed only)
POOLING="${POOLING:-cls_avg}"
EPOCHS="${EPOCHS:-5}"                   # defaults = the Uni2CoAE+RN3 latent winembed (job 812791, its checkpoint's saved args)
TAG="${TAG:-}"
SELECT_K="${SELECT_K:-30}"
N_TRAIN_WSI="${N_TRAIN_WSI:-50}"         # slides per training dataset (@pure-train: 2 datasets -> 100 slides); 0 = all
N_VAL_WSI="${N_VAL_WSI:-10}"            # slides of each dataset @pure-half-val draws from
READ_WORKERS="${READ_WORKERS:-5}"        # slide-read workers a process; 0 = all its CPUs. Job 605745 (4 nodes x 4 GPUs x 11 workers): CPUs
                                         # peaked at 26-51% of 48, and /dev/shm (the blocks the workers hand over) ran out on a node
REAL_VAL="${REAL_VAL-auto}"   # a list of real photos (result/WinEmbed/real_val/<name>.tsv) scored every epoch beside the validation; observed only, auto = the list of the encoder's FM (uni2, Uni2CoAE+<arm> -> uni2-slidewin-inregion_found50_missed50; gigapath, GigaCoAE+<arm> -> gigapath-winembed-inregion_found50_missed50), '' = off; not there yet: made first (once) by train.py
REAL_VAL_BUILD_ONLY="${REAL_VAL_BUILD_ONLY:-0}"   # 1 = only make the list of REAL_VAL (when it is not there) and stop: no training (train.py --real-val-build-only)
FOV_PER_VISIT="${FOV_PER_VISIT:-19}"     # synthetic FoVs a slide visit (train.py --fov-per-visit; ~60 a slide an epoch)
FOVS_PER_STEP="${FOVS_PER_STEP:-16}"     # FoVs a process takes a step on (train.py --fovs-per-step); the learning rate follows sqrt(processes x this / 8). Runs compared with the earlier ones: 8
STEPS_PER_VISIT="${STEPS_PER_VISIT:-8}"  # steps on one visit's FoVs (train.py --steps-per-visit); earlier runs: 16
RESUME="${RESUME:-auto}"                 # auto: continue from the state the last finished epoch of this job's output folder left (a fine-tune when settings differ, with warnings); off: start from nothing
EXTRA="${EXTRA:-}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [ "$SMOKE" = "1" ]; then
  EPOCHS=1; N_TRAIN_WSI=2; N_VAL_WSI=2; RESUME=off
  # A smoke run's weights go under result/<job name>/ with the log (log/<job name>) and the caches, so that every trace
  # of it starts with `Smoke` and `make clean-smoke` takes it away. They used to go to result/WinEmbed/weights/ under
  # the very names of a real run's (no tag): a smoke run would have written over them.
  if [ "$DRY_RUN" != "1" ]; then
    case "${SLURM_JOB_NAME:-}" in
      Smoke*) ;;
      *) echo "SMOKE=1 needs a job name that starts with Smoke: sbatch -J SmokeWinEmbed ..."; exit 2 ;;
    esac
    EXTRA="--out $LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME $EXTRA"
  fi
  EXTRA="--max-visits 3 --fov-per-visit 8 --val-fov-per-visit 4 --steps-per-visit 4 $EXTRA"
fi

# An experiment (job name Exp*) keeps its weights with its log, under result/<job name>/, as a smoke run does: they never
# sit in result/WinEmbed/weights/, where an arm reads the real ones. There is no `make clean-exp`: rm -rf the directory.
case "${SLURM_JOB_NAME:-}" in
  Exp*) [ "$DRY_RUN" != "1" ] && EXTRA="--out $LOCASCOPE_OUTPUT_ROOT/result/$SLURM_JOB_NAME $EXTRA" ;;
esac
[ "$DRY_RUN" = "1" ] && EXTRA="--dry-run $EXTRA"

# The list of real photos (result/WinEmbed/real_val/<name>.tsv) is made by train.py itself (rank 0, before the training) when it is not
# there; REAL_VAL_BUILD_ONLY=1 passes --real-val-build-only: make the list and stop.
[ "$REAL_VAL_BUILD_ONLY" = "1" ] && { [ -n "$REAL_VAL" ] || { echo "REAL_VAL_BUILD_ONLY=1 needs REAL_VAL=<list name>"; exit 2; }; EXTRA="--real-val-build-only $EXTRA"; }

# One process per GPU the job was given (`torchrun`): each takes every Nth slide of an epoch, encodes its levels and
# trains on them, and after every step the gradients are averaged over the processes, so there is one model. With
# fewer GPUs, ask for them with their share of the CPUs and memory:
#   sbatch --gpus-per-node=4 --cpus-per-task=48 --mem=800G deploy/slurm/WinEmbed/WinEmbed.sh
# Two nodes (16 GPUs; the `16gpus` partition) are the default: a torchrun on each node, joined at the first. One node:
#   sbatch --partition=8gpus --nodes=1 --gpus-per-node=8 --cpus-per-task=96 --mem=1600G deploy/slurm/WinEmbed/WinEmbed.sh
GPUS="${SLURM_GPUS_ON_NODE:-1}"
NODES="${SLURM_NNODES:-1}"
LAUNCH="python -u"
if [ "$NODES" -gt 1 ]; then
  HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  # NOT ACTIVE, candidates for job 592907's death (see the comment block above `split_output` in cli/train.py):
  #   (2) the step gets less memory than the job:   srun --mem=0 --ntasks=$NODES ...
  #   (3) too many memory maps per process:         export MALLOC_ARENA_MAX=2
  # --kill-on-bad-exit=1: a node's torchrun that ends non-zero (one of its processes failed: training/Ranks.run_ranked) ends the other nodes' at once
  LAUNCH="srun --kill-on-bad-exit=1 --ntasks=$NODES --ntasks-per-node=1 torchrun --nnodes=$NODES --nproc_per_node=$GPUS --rdzv_backend=c10d --rdzv_endpoint=$HEAD_NODE:29500 --rdzv_id=$SLURM_JOB_ID"
elif [ "$GPUS" -gt 1 ]; then
  LAUNCH="torchrun --standalone --nproc_per_node=$GPUS"
fi
echo "  $NODES node(s) x $GPUS GPU(s): $LAUNCH"
echo "  fovs/step $FOVS_PER_STEP, steps/visit $STEPS_PER_VISIT, resume $RESUME"
export PYTHONUNBUFFERED=1      # under torchrun a process's stdout is a pipe: without this the log fills in blocks
export OMP_NUM_THREADS=1       # what torchrun sets anyway; set, it does not print its warning
export PYTHONWARNINGS="ignore:Plan failed with a cudnnException:UserWarning"   # the tissue segmenter's, once a call

$LAUNCH -m locascope.training.WinEmbed.train \
  --heads $HEADS --encoder "$ENCODER" --pooling "$POOLING" --epochs "$EPOCHS" --tag "$TAG" --select-k "$SELECT_K" \
  --n-train-wsi "$N_TRAIN_WSI" --n-val-wsi "$N_VAL_WSI" --read-workers "$READ_WORKERS" \
  --real-val "$REAL_VAL" --fov-per-visit "$FOV_PER_VISIT" --resume "$RESUME" --fovs-per-step "$FOVS_PER_STEP" --steps-per-visit "$STEPS_PER_VISIT" $EXTRA
status=$?

# With several processes each wrote its own log, <log>.r<rank>; this file has the settings, the epochs and the validation. merge_pieces (_logs.sh) appends the
# pieces to it, by rank, and deletes them: one log.
LOG="$LOCASCOPE_OUTPUT_ROOT/log/${SLURM_JOB_NAME:-WinEmbed}"
if [ "$GPUS" -gt 1 ] || [ "$NODES" -gt 1 ]; then
  merge_pieces "$LOG" "$LOG.r[0-9]*"
fi
exit $status
