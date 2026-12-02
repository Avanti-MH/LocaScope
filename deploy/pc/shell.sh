#!/bin/bash
# A shell (or one command) in the LocaScope container: the GPU, and the data folder mounted at /work/u26130998 (the nano4 layout).
# Run from WSL. The repo must sit at <DATA>/LocaScope, so the container sees it as /work/u26130998/LocaScope.
#   bash deploy/pc/shell.sh                                   # builds the image when missing, then a bash
#   bash deploy/pc/shell.sh nvidia-smi                        # one command
#   bash deploy/pc/shell.sh bash ../scratch/core_migration/core_check_pc.sh
# Knobs: DATA (the WSL folder that becomes /work/u26130998; default the folder above this repo), IMAGE (default locascope-pc),
#        SHM (shared memory for DataLoader workers, default 16g), REBUILD=1 (build the image again, e.g. after requirements.txt changed).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
IMAGE="${IMAGE:-locascope-pc}"
[ "$REPO" = "$DATA/LocaScope" ] || { echo "FAILED: the repo must be $DATA/LocaScope (it is $REPO)" >&2; exit 2; }

if [ "${REBUILD:-0}" = "1" ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$REPO/deploy/pc"
fi

tty=(-i); [ -t 0 ] && tty=(-it)
# --user: files written into DATA stay the WSL user's; HOME=/tmp inside the container (matplotlib / torch caches; nothing kept)
exec docker run --rm "${tty[@]}" --gpus all --shm-size "${SHM:-16g}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$DATA:/work/u26130998" -w /work/u26130998/LocaScope \
  "$IMAGE" "${@:-bash}"
