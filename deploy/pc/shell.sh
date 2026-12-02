#!/bin/bash
# A shell (or one command) in the LocaScope container: the GPU, and the data folder mounted at the same path inside (MOUNT overrides).
# Run from WSL. The repo must sit at <DATA>/LocaScope; inside, the data folder is at MOUNT (default: DATA itself, so every path reads the same in and out).
#   bash deploy/pc/shell.sh                                   # builds the image when missing, then a bash
#   bash deploy/pc/shell.sh nvidia-smi                        # one command
#   bash deploy/pc/shell.sh claude                            # Claude Code (installed in the image)
#   MOUNT=/work/u26130998 bash deploy/pc/shell.sh bash /work/u26130998/scratch/core_migration/core_check_pc.sh   # a program with nano4's paths written into it
# HOME inside the container is <DATA>/.pc_home (<MOUNT>/.pc_home): it outlives the container, so what a program keeps in the home
# folder (Claude Code's login and settings, shell history, tool caches) stays from one container to the next; it belongs to the WSL user.
# Knobs: DATA (the WSL folder that is mounted; default the folder above this repo), MOUNT (where the container sees it, default DATA;
#        a program with a path written into it needs MOUNT set to that path), IMAGE (default locascope-pc),
#        SHM (shared memory for DataLoader workers, default 16g), REBUILD=1 (build the image again, after requirements.txt or the
#        Dockerfile changed, or to update Claude Code), CONTAINER_NAME (the container's name; none by default),
#        DETACH=1 (run in the background, no input or terminal: what pc_run.sh uses),
#        LOCASCOPE_CACHE_ENV (passed into the container when set: strict, the default, or relaxed, which accepts a cache entry
#        written under another python / library environment).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
IMAGE="${IMAGE:-locascope-pc}"
MOUNT="${MOUNT:-$DATA}"
[ "$REPO" = "$DATA/LocaScope" ] || { echo "FAILED: the repo must be $DATA/LocaScope (it is $REPO)" >&2; exit 2; }

if [ "${REBUILD:-0}" = "1" ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$REPO/deploy/pc"
fi

mkdir -p "$DATA/.pc_home"
tty=(-i); [ -t 0 ] && tty=(-it)
[ "${DETACH:-0}" = "1" ] && tty=(-d)
name=(); [ -n "${CONTAINER_NAME:-}" ] && name=(--name "$CONTAINER_NAME")
# --user: files written into DATA stay the WSL user's; that uid has no home in the image, so HOME is the kept folder above.
# WSL's passwd / group, read-only: the uid gets its WSL name inside (the prompt, whoami) instead of "I have no name!"
exec docker run --rm "${tty[@]}" "${name[@]}" --gpus all --shm-size "${SHM:-16g}" \
  --user "$(id -u):$(id -g)" -e HOME="$MOUNT/.pc_home" \
  -e HF_HOME="$MOUNT/model_weights" -e PYTHONPATH="$MOUNT/LocaScope" -e LOCASCOPE_CACHE_ENV \
  -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
  -v "$DATA:$MOUNT" -w "$MOUNT/LocaScope" \
  "$IMAGE" "${@:-bash}"
