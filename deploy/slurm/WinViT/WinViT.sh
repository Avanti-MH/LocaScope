#!/bin/bash
#SBATCH --job-name=WinViT               # Job name -> log/<name>, result/<name>/ ; where the weights go follows the name: see below
#SBATCH --partition=8gpus                 # 1 node x 8 GPUs (4 GPUs: CPU-bound producer, ~11 min/epoch vs ~5-7 on 8)
#SBATCH --time=05:00:00                   # after the batched step (spec_winvitfast.md): read the `time` and `steps` lines of the first run's epoch 1, then set this
#SBATCH --account=MST114560               # Account
#SBATCH --nodes=1                         # Number of nodes
#SBATCH --gpus-per-node=8                 # one process per card; 8 not 4: each card brings 12 CPUs (the H200 cap) and the CPU-side producer (slidewin search) is the bottleneck: 4 GPUs x 16 FoVs ran an epoch in ~11 min vs ~5-7 on 8
#SBATCH --cpus-per-task=96                # 12 per GPU, the H200 cap: slide reads, photo renders, the slidewin search
#SBATCH --mem=600G                       # above the host peak of about 361 GB on 8 GPUs
#SBATCH --ntasks-per-node=1               # Tasks per node
#SBATCH -o ../log/%x         # STDOUT
#SBATCH -e ../log/%x         # STDERR

# =============================================================================
#  locascope/training/WinViT/train.py -- WinViT, from the start WinViTInit.sh wrote (the +anc1024 file)
#
#  The run is RankInfoNCE with SubJitter (`--losses rank`, `--place subtile`, negatives `slidewin_top random_level`, the near label rule), the defaults below; the runs differ in
#  NEGATIVES and EXTRA (spec_winvit.md Part 3, spec_winvit2.md). Retired mechanisms: training/WinViT/Mechanisms.py RETIRED (LocalizationReport §5).
#    baseline   PRETEST="retriever:test_winvit" LOSSES="rank" NEGATIVES="slidewin_top random_level" .claude/tools/submit.sh ... -J ExpWinViT_<ENCODER>_RankInfoNCE+SubJitter -- deploy/slurm/WinViT/WinViT.sh
#    smoke      SMOKE=1 INIT=<the SmokeWinViTInit anc1024 file> LOSSES="rank" sbatch -J SmokeWinViT --partition=8gpus --nodes=1 --gpus-per-node=1 \
#                   --cpus-per-task=12 --mem=200G --time=01:00:00 deploy/slurm/WinViT/WinViT.sh          # 2 slides a dataset, 3 visits, 1 epoch (INIT defaults to the file named
#                   WinViT/pure-train--Uni2CoAE+xP2--cls--anc1024--best.pt: result/WinEmbed/weights/ first, then model_weights/)
#    DRY_RUN=1 bash deploy/slurm/WinViT/WinViT.sh                          # the plan; opens nothing
#
#  The files are named by the run's mechanisms (`vit1024-<code>`, `vit512-<code>`, best | last; the code = the letters of the losses, negatives and placement
#  the run switched on, training/WinViT/Mechanisms.py, training/NAMES.md 3.5: e.g. `vit1024-RankInfoNCE+SubJitter`), so runs of other settings do not overwrite each other.
#  The job name decides where: Exp* and Smoke* write result/<job name>/weights/WinViT/ (state in result/<job name>/state/WinViT/), every other name
#  result/WinEmbed/weights/WinViT/. A run that is not resumed is refused when its output folder already holds a file of the same mechanism code; SMOKE=1 needs a
#  Smoke* name and first clears its own weights/ and state/. Every file written is listed in result/<job name>/weights_written.tsv (an earlier one is renamed,
#  weights_written.<job id>.prev.tsv). The chosen files are copied by the user to model_weights/<tier>/stage2/WinViT/ (where the arms `+vit1024-<code>`,
#  `+vit512-<code>` read them), after the gate lines (train.py's epoch lines) are read.
#
#  SCREEN=1 (default; SCREEN=0 off; never for SMOKE=1 or DRY_RUN=1): after a training that returned 0 the same job runs the screening RealTest of the run's own weights
#  (realtest_arm in _realtest.sh, runs the 8 RealTest task groups over the job's own GPUs and cpus (8 GPUs: side by side; 4: two each, one after the other), ~20-40 min: arm `arm:<ENCODER>:WinEmbed::<POOLING>+vit512-<code>{<the best file this job wrote>}`, both read from weights_written.tsv, PHOTO_LIST
#  SCREEN_LIST default result/RealTestLists/screen_v1_run.tsv, stage 1 prototype:uni2-attn-set-transformer-attn-score-cross-on, stage 2 `...@300`, stage 3
#  cascade-list:nms-x4-seed-x2-sift-magsac-ncc-stop with STAGE3_TOPK=300, cache result/cache/ExpRealTest/).
#  SCREEN_SIZES="512 1024" (default) the vit sizes the screening covers, one after the other; SCREEN_SIZES=512 screens vit512 only (faster).
#  The weights are NOT moved: the screening arm names the file by its path. The job exits with the screening's status if the training was fine.
#
#  DIAG=1 (default; DIAG=0 off; never for SMOKE=1 or DRY_RUN=1): after the screening the same job runs the topology diagnostics (WinViTDiag.sh: gamma, shuffle, mask,
#  attn_distance probes) of the run's own best vit${DIAG_SIZE} checkpoint (DIAG_SIZE, default 1024) and of the Wa it started from (INIT): result/<job>/topodiag.tsv and the tables in this log.
#
#  Submit from LocaScope/ (the script has no cd). Every flag of WinViT/train.py and of WinEmbed/train.py can be given in EXTRA.
# =============================================================================

# ---------------- Functions: the ONE owner of the training + screening + diagnostics of a WinViT run (WinViT.sh runs them for its job, WinViTMulti.sh for each variant) ----------------
# This file is also SOURCED by WinViTMulti.sh: then only these functions are defined (the guard below returns before anything runs).

# winvit_defaults: the settings of a run. Each is the environment's value or the default; SMOKE=1 shrinks them. Sets shell variables (not exported).
winvit_defaults() {
  : "${LOSSES:=rank}"                    # rank is the one loss (Losses.LOSSES)
  : "${NEGATIVES:=slidewin_top random_level}"
  : "${EPOCHS:=8}"
  : "${ENCODER:=Uni2CoAE+xP2}"
  : "${POOLING:=cls}"
  : "${N_TRAIN_WSI:=50}"                 # slides per training dataset (@pure-train: Ki67 and HE -> 100 slides), the ones WinViTInit fitted on
  : "${N_VAL_WSI:=10}"                   # slides of each dataset @pure-half-val draws from
  : "${READ_WORKERS:=5}"                 # slide-read workers a process (WinEmbed.sh)
  : "${REAL_VAL=auto}"                   # the real photos scored every epoch, observed only ('' = off)
  : "${FOV_PER_VISIT:=19}"               # synthetic FoVs a slide visit (WinEmbed.sh)
  : "${FOVS_PER_STEP:=8}"                # FoVs a step; 8 GPUs x 8 = 64; the learning rate follows (train.py: --lr-scale of processes x this / 8); keep STEPS_PER_VISIT x this = 128
  : "${STEPS_PER_VISIT:=16}"             # steps a visit; keep STEPS_PER_VISIT x FOVS_PER_STEP = 128
  : "${RESUME:=auto}"                    # auto: a job sent again with the same name continues from the last finished epoch (<output folder>/state/WinViT/); off: start again
  : "${EXTRA:=}"
  : "${SMOKE:=0}"
  : "${SCREEN:=1}"
  : "${SCREEN_SIZES:=512 1024}"          # the vit sizes the screening covers, in this order
  : "${SCREEN_EXPEDGE=1}"               # the screening arm grows each region box by the photo's short side (`-expedge`); '' = none
  : "${DIAG_SIZE:=1024}"                 # the vit size whose best file the topology diagnostics read
  : "${DIAG:=1}"
  : "${DRY_RUN:=0}"
  if [ "$SMOKE" = "1" ]; then
    EPOCHS=1; N_TRAIN_WSI=2; N_VAL_WSI=2
    RESUME=off; STEPS_PER_VISIT=4
    EXTRA="--max-visits 3 --fov-per-visit 8 --val-fov-per-visit 4 $EXTRA"
  fi
}

# winvit_init_default: the start (the +anc1024 file WinViTInit.sh writes) of ENCODER / POOLING; nothing (and the paths tried, on stderr) when there is none.
# INIT_ROOTS: where a fresh fit_init output is looked for before model_weights (os.pathsep list); WinViTMulti.sh puts its init job's folder first.
winvit_init_default() {
  LOCASCOPE_WEIGHTS_OVERLAY="${INIT_ROOTS:-$LOCASCOPE_OUTPUT_ROOT/result/WinEmbed/weights}" \
    python -m locascope.core.weights where "WinViT/pure-train--${ENCODER}--${POOLING}--anc1024--best.pt"
}

# winvit_written_best <weights_written.tsv> <size>: `<embedder><TAB><path>` of the last best vit<size> file the tsv lists; nothing when it lists none.
winvit_written_best() {
  [ -f "$1" ] || return 0
  awk -F'\t' -v pre="vit${2}-" '$1 == "best" && index($2, pre) == 1 {e = $2; p = $4} END {if (p != "") print e "\t" p}' "$1"
}

# winvit_train_screen: the training of ENCODER from INIT (WinViT/train.py) on the GPUS x NODES the caller names, the merge of its rank logs (log/$SLURM_JOB_NAME.r<rank>), the
# screening RealTest of its own weights (SCREEN=1; not for SMOKE=1 or DRY_RUN=1) and the topology diagnostics (DIAG=1, same exclusions). The results go to result/$RESULT_NAME/
# (the weights: see the header; weights_written.tsv there lists them, and the screening arm names the best one by its path). Needs winvit_defaults and the caller's
# ENCODER POOLING INIT RESULT_NAME GPUS NODES. Prints to its stdout; returns the exit status (the screening's, when the training was fine).
winvit_train_screen() {
  local launch="python -u" head_node status screen_status size size_status embedder best code arm diag_best log extra="$EXTRA" OUT_ROOT written
  case "$RESULT_NAME" in
    Exp*|Smoke*) OUT_ROOT="$LOCASCOPE_OUTPUT_ROOT/result/$RESULT_NAME" ;;
    *) OUT_ROOT="$LOCASCOPE_OUTPUT_ROOT/result/WinEmbed" ;;
  esac
  written="$LOCASCOPE_OUTPUT_ROOT/result/$RESULT_NAME/weights_written.tsv"
  extra="--written $written $extra"
  [ "$DRY_RUN" != "1" ] && extra="--out $OUT_ROOT $extra"
  [ "$DRY_RUN" = "1" ] && extra="--dry-run $extra"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$INIT" ]; then echo "INIT is not a file: $INIT (WinViTInit writes it)"; return 2; fi
  if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$(dirname "$written")" || return 2
    if [ -f "$written" ]; then mv "$written" "${written%.tsv}.${SLURM_JOB_ID:-nojob}.prev.tsv" || return 2; fi
  fi
  # One process per GPU the run was given (`torchrun`), with several nodes a torchrun on each, joined at the first (as WinEmbed.sh).
  if [ "$NODES" -gt 1 ]; then
    head_node=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    # --kill-on-bad-exit=1: a node's torchrun that ends non-zero (one of its processes failed: training/Ranks.run_ranked) ends the other nodes' at once
    launch="srun --kill-on-bad-exit=1 --ntasks=$NODES --ntasks-per-node=1 torchrun --nnodes=$NODES --nproc_per_node=$GPUS --rdzv_backend=c10d --rdzv_endpoint=$head_node:29500 --rdzv_id=$SLURM_JOB_ID"
  elif [ "$GPUS" -gt 1 ]; then
    launch="torchrun --standalone --nproc_per_node=$GPUS"
  fi
  echo "WinViT: encoder $ENCODER, pooling $POOLING, losses [$LOSSES], negatives [$NEGATIVES], $EPOCHS epochs, $N_TRAIN_WSI training slides of each dataset, real-val '${REAL_VAL:-off}'"
  echo "  init: $INIT"
  echo "  result: result/$RESULT_NAME/"
  echo "  $NODES node(s) x $GPUS GPU(s): $launch"
  echo "  pretest: ${PRETEST:-none}"
  echo "  fovs/step $FOVS_PER_STEP, steps/visit $STEPS_PER_VISIT, resume $RESUME"
  echo "  extra: ${extra:-none}"
  export PYTHONUNBUFFERED=1      # under torchrun a process's stdout is a pipe: without this the log fills in blocks
  export OMP_NUM_THREADS=1       # what torchrun sets anyway; set, it does not print its warning
  export PYTHONWARNINGS="ignore:Plan failed with a cudnnException:UserWarning"   # the tissue segmenter's, once a call

  $launch -m locascope.training.WinViT.train \
    --encoder "$ENCODER" --pooling "$POOLING" --epochs "$EPOCHS" --select-k 1 \
    --n-train-wsi "$N_TRAIN_WSI" --n-val-wsi "$N_VAL_WSI" --read-workers "$READ_WORKERS" \
    --real-val "$REAL_VAL" --fov-per-visit "$FOV_PER_VISIT" --wandb-project winvit \
    --fovs-per-step "$FOVS_PER_STEP" --steps-per-visit "$STEPS_PER_VISIT" --resume "$RESUME" \
    --init "$INIT" --losses $LOSSES --negatives $NEGATIVES $extra
  status=$?

  # With several processes each wrote its own log, <log>.r<rank>; this file has the settings, the epochs and the validation. merge_pieces (_logs.sh) appends the
  # pieces to it, by rank, and deletes them: one log.
  log="$LOCASCOPE_OUTPUT_ROOT/log/${SLURM_JOB_NAME:-WinViT}"
  if [ "$GPUS" -gt 1 ] || [ "$NODES" -gt 1 ]; then
    merge_pieces "$log" "$log.r[0-9]*"
  fi

  # The screening RealTest of this run's own weights, on the run's own GPUs and cpus (~20-40 min): only after a training that returned 0, not for SMOKE=1, off with SCREEN=0. The weights stay where
  # the training wrote them: the arm names the best vit<size> file of weights_written.tsv by its path (`{<weights>}`).
  screen_status=$status
  if [ "$status" -eq 0 ] && [ "$SMOKE" != "1" ] && [ "$SCREEN" != "0" ] && [ "$DRY_RUN" != "1" ]; then
    screen_status=0
    for size in $SCREEN_SIZES; do
      embedder=""; best=""
      IFS=$'\t' read -r embedder best < <(winvit_written_best "$written" "$size")
      if [ -z "$best" ]; then
        echo "screening: $written lists no best vit${size} file (this job wrote none)"
        [ "$screen_status" -eq 0 ] && screen_status=2
        continue
      fi
      code="${embedder#vit${size}-}"
      arm="arm:${ENCODER}:WinEmbed::${POOLING}${SCREEN_EXPEDGE:+-expedge}+vit${size}-${code}{${best}}@300"   # SCREEN_EXPEDGE (default 1: the arm of the LocalizationReport's WinViT row); '' = no growth
      echo ""; echo "======== screening vit${size}: $arm  weights $best ========"
      cd "${LOCASCOPE_ROOT:?}" || return 2
      source deploy/slurm/_realtest.sh
      (
        export PHOTO_LIST="${SCREEN_LIST:-$LOCASCOPE_OUTPUT_ROOT/result/RealTestLists/screen_v1_run.tsv}"
        export STAGE1="prototype:uni2-attn-set-transformer-attn-score-cross-on"
        export EXTRA=""                                   # EXTRA above is the training's; realtest_task passes its own to locate_photo
        export STAGE3_TOPK=300
        realtest_arm "screen" "$arm" "cascade-list:nms-x4-seed-x2-sift-magsac-ncc-stop" "ExpRealTest" && \
        realtest_arm "screen_sift" "$arm" "sift:magsac-ncc-stop" "ExpRealTest"     # the second stage 3 (topk 300; topk 100 is cut from it)
      )
      size_status=$?
      [ "$screen_status" -eq 0 ] && screen_status=$size_status
    done
  fi
  # The topology diagnostics (WinViTDiag.sh, the same entry the job of its own uses) of this run's best checkpoint and of the Wa it started from (INIT): only after a training that
  # returned 0, not for SMOKE=1, off with DIAG=0. result/$RESULT_NAME/topodiag.tsv; a failure is said and does not change the exit status.
  if [ "$status" -eq 0 ] && [ "$SMOKE" != "1" ] && [ "$DIAG" != "0" ] && [ "$DRY_RUN" != "1" ]; then
    diag_best=""
    IFS=$'\t' read -r _ diag_best < <(winvit_written_best "$written" "$DIAG_SIZE")
    if [ -z "$diag_best" ]; then
      echo "diagnostics: $written lists no best vit${DIAG_SIZE} file (this job wrote none; DIAG_SIZE, default 1024)"
    else
      echo ""; echo "======== diagnostics (WinViTDiag.sh)  $diag_best  and the start $INIT ========"
      cd "${LOCASCOPE_ROOT:?}" || return 2
      SLURM_JOB_NAME="$RESULT_NAME" PRETEST="" DIAG_FOOTER=0 ENCODER="$ENCODER" POOLING="$POOLING" CKPTS="$diag_best $INIT" EXTRA="" bash deploy/slurm/WinViT/WinViTDiag.sh \
        || echo "======== diagnostics FAILED (exit $?) ========"
    fi
  fi
  [ "$status" -eq 0 ] && [ "$screen_status" -ne 0 ] && echo "======== screening FAILED (exit $screen_status) ========"
  return $screen_status
}

[ "${BASH_SOURCE[0]}" != "$0" ] && return 0      # sourced by WinViTMulti.sh: the functions only

# ---------------- Load modules ----------------
ml purge
ml load miniconda3/26.1.1
ml load cuda/12.6

# ---------------- Activate environment ----------------
conda activate locascope
source deploy/slurm/_env.sh    # HF_HOME, PYTHONPATH; PRETEST (the tests run first, in this job)

# ---------------- This job: one run, result/<job name>/ ----------------
winvit_defaults
INIT="${INIT:-$(winvit_init_default)}"
# The result dir is result/<job name>/ (the log is log/<job name> from the same -J, fixed at submit, so the name cannot be derived here).
RESULT_NAME="${SLURM_JOB_NAME:-WinViT}"
if [ "$SMOKE" = "1" ] && [ "$DRY_RUN" != "1" ]; then
  case "$RESULT_NAME" in
    Smoke*) ;;
    *) echo "SMOKE=1 needs a job name that starts with Smoke: sbatch -J SmokeWinViT ..."; exit 2 ;;
  esac
  # a smoke run starts from nothing: its own weights/ and state/ are cleared (a Smoke folder only), or it would be refused as taken
  case "$LOCASCOPE_OUTPUT_ROOT/result/$RESULT_NAME" in
    */result/Smoke*) rm -rf "$LOCASCOPE_OUTPUT_ROOT/result/$RESULT_NAME/weights" "$LOCASCOPE_OUTPUT_ROOT/result/$RESULT_NAME/state" ;;
    *) echo "smoke clear: not a Smoke folder"; exit 2 ;;
  esac
fi
GPUS="${SLURM_GPUS_ON_NODE:-1}"
NODES="${SLURM_NNODES:-1}"
winvit_train_screen
exit $?
