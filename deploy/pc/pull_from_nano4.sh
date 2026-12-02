#!/bin/bash
# Copy from nano4 what ExpAndVisualization reads, into the nano4 layout under DATA (the WSL folder the container sees as /work/u26130998).
# Runs on the PC (WSL), after `git clone` put the repo at DATA/LocaScope.
# nano4's data-transfer node (port 2222) speaks sftp only: a remote rsync is refused ("This service allows sftp connections only" ->
# "protocol version mismatch"). So /work/u26130998 is mounted read-only over sftp (sshfs; password + OTP asked once per run) and rsync
# copies from the mount locally. It resumes: re-run after a break, finished files are skipped. The mount is undone when the script ends.
#   bash deploy/pc/pull_from_nano4.sh                       # results inputs caches weights   (about 92 GB)
#   bash deploy/pc/pull_from_nano4.sh migration             # the two program backups + scratch/core_migration (the core check)
#   bash deploy/pc/pull_from_nano4.sh results caches        # any groups
#   DRY=1 bash deploy/pc/pull_from_nano4.sh                 # list what would be copied, copy nothing
# Groups (paths under /work/u26130998):
#   results    LocaScope/ExpAndVisualization/results                          21 GB  score files, evaluation sets, reports (git-ignored)
#   inputs     datasets/Ki67_with_photo, result/RealTestLists,                23 GB  slides + photos + checklists; the screening lists;
#              result/WinEmbed/real_val, result/ExpStage3Scope/pseudo_gt.csv         the real-val list; the phasetiles pseudo truth
#   caches     result/cache/{ExpRealTest,RealTest,ExpGapDemo},                23 GB  stage 2 / 3 lists the A, F and story tables read;
#              result/cache/Masks/slide=S1130809,G7E,110815                          the tissue mask of the test slide
#   weights    model_weights (HF hub: UNI2, GigaPath, CONCH...), result/CoaeTrain   25 GB  FM weights; CoAE checkpoints (feature identity)
#   migration  scratch/backups_repo/ExpAndVisualization.{before-core,after-move}, scratch/core_migration   < 10 MB
# Not copied: the other 31 Ki67 tissue masks (result/cache/Masks, 22 GB): only needed to build new evaluation sets or score new features.
# Needs: sudo apt install -y sshfs rsync
# Knobs: NANO4_USER (default u26130998), DATA (default the folder above this repo), MNT (the mount point, default ~/.nano4_mnt).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
NANO4_USER="${NANO4_USER:-u26130998}"
REMOTE=/work/u26130998
MNT="${MNT:-$HOME/.nano4_mnt}"

declare -A GROUP=(
  [results]="LocaScope/ExpAndVisualization/results"
  [inputs]="datasets/Ki67_with_photo result/RealTestLists result/WinEmbed/real_val result/ExpStage3Scope/pseudo_gt.csv"
  [caches]="result/cache/ExpRealTest result/cache/RealTest result/cache/ExpGapDemo result/cache/Masks/slide=S1130809,G7E,110815"
  [weights]="model_weights result/CoaeTrain"
  [migration]="scratch/backups_repo/ExpAndVisualization.before-core scratch/backups_repo/ExpAndVisualization.after-move scratch/core_migration"
)

for t in rsync sshfs; do
  command -v "$t" >/dev/null 2>&1 || { echo "FAILED: $t is not installed (sudo apt install -y sshfs rsync)" >&2; exit 1; }
done
UMOUNT=fusermount3; command -v "$UMOUNT" >/dev/null 2>&1 || UMOUNT=fusermount
[ -d "$DATA/LocaScope/.git" ] || { echo "FAILED: clone the repo to $DATA/LocaScope first" >&2; exit 2; }

groups=("$@"); [ ${#groups[@]} -gt 0 ] || groups=(results inputs caches weights)
paths=()
for g in "${groups[@]}"; do
  [ -n "${GROUP[$g]:-}" ] || { echo "FAILED: unknown group '$g' (${!GROUP[*]})" >&2; exit 2; }
  read -r -a more <<< "${GROUP[$g]}"
  paths+=("${more[@]}")
done

# mount /work/u26130998 read-only over sftp (one password + OTP), undo it however the script ends
mkdir -p "$MNT"
if mountpoint -q "$MNT"; then echo "FAILED: $MNT is already mounted ($UMOUNT -u $MNT)" >&2; exit 2; fi
echo "== mounting $NANO4_USER@nano4.nchc.org.tw:$REMOTE on $MNT (read-only)"
# follow_symlinks: on the data-transfer node some of these folders are symbolic links (to the project's storage); without it rsync
# opens them with O_NOFOLLOW and fails with "Too many levels of symbolic links" (2026-12-02: everything but LocaScope/ failed)
sshfs -p 2222 -o ro,reconnect,follow_symlinks,ServerAliveInterval=15,ServerAliveCountMax=4 "$NANO4_USER@nano4.nchc.org.tw:$REMOTE" "$MNT"
trap '"$UMOUNT" -u "$MNT" 2>/dev/null || true' EXIT

# /./ keeps the path below /work/u26130998 (-R); a source that is not there stops before anything is copied
src=()
for p in "${paths[@]}"; do
  [ -e "$MNT/$p" ] || { echo "FAILED: $REMOTE/$p is not on nano4" >&2; exit 2; }
  src+=("$MNT/./$p")
done

echo "== ${groups[*]} -> $DATA"
printf '   %s\n' "${paths[@]}"
rsync -aR --partial --info=progress2 ${DRY:+--dry-run --itemize-changes} \
  --exclude='__pycache__/' --exclude='model_weights/hub/tmp*' \
  "${src[@]}" "$DATA/"
echo "ALL PASS"
