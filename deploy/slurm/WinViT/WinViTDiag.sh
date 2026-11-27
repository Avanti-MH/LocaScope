#!/bin/bash
#SBATCH --job-name=ExpWinViTDiag        # Job name -> log/<name>, result/<name>/topodiag.tsv ; submit it as ExpWinViTDiag (-J)
#SBATCH --partition=8gpus                 # one node: a process per card over the checkpoint list
#SBATCH --time=01:00:00                   # inference only: the validation FoVs once, every checkpoint on each
#SBATCH --account=MST114560               # Account
#SBATCH --nodes=1                         # Number of nodes
#SBATCH --gpus-per-node=8                 # one process per card, a share of the checkpoints each
#SBATCH --cpus-per-task=96                # 12 per GPU, the H200 cap: slide reads and photo renders
#SBATCH --mem=1600G                       # 200G per GPU, the H200 cap
#SBATCH --ntasks-per-node=1               # Tasks per node
#SBATCH -o /work/u26130998/log/%x         # STDOUT
#SBATCH -e /work/u26130998/log/%x         # STDERR

# ---------------- Load modules / activate environment ----------------
# Called from WinViT.sh (a child `bash`), the locascope env is already active and `conda activate` is not defined in the child:
# purging and re-activating there left the base python (no numpy). So set the environment up only when it is not already locascope.
if [ "$(basename "${CONDA_PREFIX:-}")" != "locascope" ]; then
  ml purge
  ml load miniconda3/26.1.1
  ml load cuda/12.6
  conda activate locascope
fi
source deploy/slurm/_env.sh    # HF_HOME, PYTHONPATH; PRETEST (the tests run first, in this job)

# =============================================================================
#  locascope/training/WinViT/Diagnose.py -- is the encoder's attention used, and does the descriptor depend on the tiles' arrangement?
#  (probes: gamma, shuffle, mask, attn_distance; spec_topodiag.md)
#
#  CKPTS="<path> <path> ..."   the checkpoints (`...--vit1024-<code>--best.pt`; the start `...--anc1024--best.pt` is `Wa` in the tables); required
#  PROBES="gamma shuffle ..."  the probes (default: all)
#  ENCODER, POOLING            the checkpoints' (default Uni2CoAE+xP2, cls); EXTRA: more flags of Diagnose.py / WinEmbed/train.py (e.g. --val-fov-per-visit 16)
#  DIAG_GPUS                   processes (default: the GPUs of the node); the checkpoints go to them round-robin, the parts are merged at the end
#  DIAG_FOOTER=0               no ALL PASS / FAILED footer (WinViT.sh runs this after its screening, in its own log)
#
#    CKPTS="<a> <b> <c>" .claude/tools/submit.sh ... -J ExpWinViTDiag -- deploy/slurm/WinViT/WinViTDiag.sh
#    DRY_RUN=1 CKPTS="<a> <b>" bash deploy/slurm/WinViT/WinViTDiag.sh        # the plan; opens nothing
#
#  Output: result/<job>/topodiag.tsv (checkpoint, probe, key, value) and a table a probe in the log. Submit from LocaScope/ (the script has no cd).
# =============================================================================
CKPTS="${CKPTS:-}"
PROBES="${PROBES:-}"
ENCODER="${ENCODER:-Uni2CoAE+xP2}"
POOLING="${POOLING:-cls}"
EXTRA="${EXTRA:-}"
DIAG_FOOTER="${DIAG_FOOTER:-1}"
DRY_RUN="${DRY_RUN:-0}"

footer() {
  [ "$DIAG_FOOTER" = "0" ] && return
  if [ "$1" -eq 0 ]; then echo "ALL PASS"; else echo "FAILED (exit $1)"; fi
}

if [ -z "$CKPTS" ]; then echo "CKPTS is empty: give the checkpoints, CKPTS=\"<path> <path> ...\""; footer 2; exit 2; fi
read -r -a CK <<< "$CKPTS"
N=${#CK[@]}
for f in "${CK[@]}"; do
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$f" ]; then echo "not a file: $f"; footer 2; exit 2; fi
done
JOB="${SLURM_JOB_NAME:-ExpWinViTDiag}"
OUT="/work/u26130998/result/$JOB"
GPUS="${DIAG_GPUS:-${SLURM_GPUS_ON_NODE:-1}}"
SHARDS=$(( N < GPUS ? N : GPUS ))
PROBE_FLAG=""
[ -n "$PROBES" ] && PROBE_FLAG="--probes $PROBES"

echo "WinViTDiag: encoder $ENCODER, pooling $POOLING, $N checkpoint(s) over $SHARDS process(es), probes [${PROBES:-all}]"
for f in "${CK[@]}"; do echo "  $f"; done
echo "  out: $OUT   extra: ${EXTRA:-none}"
if [ "$DRY_RUN" = "1" ]; then footer 0; exit 0; fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTHONWARNINGS="ignore:Plan failed with a cudnnException:UserWarning"
mkdir -p "$OUT" || { footer 2; exit 2; }

COMMON=(--encoder "$ENCODER" --pooling "$POOLING" --ckpts "${CK[@]}" --out-dir "$OUT")
PIDS=()
for ((i = 0; i < SHARDS; i++)); do
  CUDA_VISIBLE_DEVICES=$i LOCAL_WORLD_SIZE=$SHARDS python -u -m locascope.training.WinViT.Diagnose "${COMMON[@]}" \
    --shard-index "$i" --shard-count "$SHARDS" $PROBE_FLAG $EXTRA > "$OUT/topodiag.shard$i.log" 2>&1 &
  PIDS+=($!)
done
status=0
for ((i = 0; i < SHARDS; i++)); do
  wait "${PIDS[$i]}" || { echo "shard $i FAILED (exit $?)"; status=1; }
  echo "######## shard $i ($OUT/topodiag.shard$i.log)"; cat "$OUT/topodiag.shard$i.log"
done
if [ "$status" -eq 0 ]; then
  python -u -m locascope.training.WinViT.Diagnose "${COMMON[@]}" --shard-count "$SHARDS" $PROBE_FLAG --merge $EXTRA || status=1
fi
footer "$status"
exit "$status"
