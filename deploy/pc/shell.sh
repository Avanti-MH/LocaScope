#!/bin/bash
# A shell (or one command) in the LocaScope container: the GPU, and the data folder mounted at /work/u26130998 (the nano4 layout).
# Run from WSL. The repo must sit at <DATA>/LocaScope, so the container sees it as /work/u26130998/LocaScope.
#   bash deploy/pc/shell.sh                                   # builds the image when missing, then a bash
#   bash deploy/pc/shell.sh nvidia-smi                        # one command
#   bash deploy/pc/shell.sh claude                            # Claude Code (installed in the image)
#   bash deploy/pc/shell.sh bash /work/u26130998/scratch/core_migration/core_check_pc.sh
# HOME inside the container is <DATA>/.pc_home (/work/u26130998/.pc_home): it outlives the container, so what a program keeps in the home
# folder (Claude Code's login and settings, shell history, tool caches) stays from one container to the next; it belongs to the WSL user.
# Knobs: DATA (the WSL folder that becomes /work/u26130998; default the folder above this repo), IMAGE (default locascope-pc),
#        SHM (shared memory for DataLoader workers, default 16g), REBUILD=1 (build the image again, after requirements.txt or the
#        Dockerfile changed, or to update Claude Code).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
IMAGE="${IMAGE:-locascope-pc}"
[ "$REPO" = "$DATA/LocaScope" ] || { echo "FAILED: the repo must be $DATA/LocaScope (it is $REPO)" >&2; exit 2; }

if [ "${REBUILD:-0}" = "1" ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$REPO/deploy/pc"
fi

mkdir -p "$DATA/.pc_home"
tty=(-i); [ -t 0 ] && tty=(-it)
# --user: files written into DATA stay the WSL user's; that uid has no home in the image, so HOME is the kept folder above.
# WSL's passwd / group, read-only: the uid gets its WSL name inside (the prompt, whoami) instead of "I have no name!"
exec docker run --rm "${tty[@]}" --gpus all --shm-size "${SHM:-16g}" \
  --user "$(id -u):$(id -g)" -e HOME=/work/u26130998/.pc_home \
  -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
  -v "$DATA:/work/u26130998" -w /work/u26130998/LocaScope \
  "$IMAGE" "${@:-bash}"
