#!/bin/bash
# Copy from nano4 what ExpAndVisualization reads, into the nano4 layout under DATA (the WSL folder the container sees as /work/u26130998).
# Runs on the PC (WSL), after `git clone` put the repo at DATA/LocaScope. One rsync through nano4's data-transfer node (port 2222: key + OTP,
# asked once per run). It resumes: re-run after a break, finished files are skipped.
#   bash deploy/pc/pull_from_nano4.sh                       # results inputs caches weights   (about 85 GB)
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
# Knobs: NANO4_USER (default u26130998), DATA (default the folder above this repo).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
NANO4_USER="${NANO4_USER:-u26130998}"
REMOTE=/work/u26130998

declare -A GROUP=(
  [results]="LocaScope/ExpAndVisualization/results"
  [inputs]="datasets/Ki67_with_photo result/RealTestLists result/WinEmbed/real_val result/ExpStage3Scope/pseudo_gt.csv"
  [caches]="result/cache/ExpRealTest result/cache/RealTest result/cache/ExpGapDemo result/cache/Masks/slide=S1130809,G7E,110815"
  [weights]="model_weights result/CoaeTrain"
  [migration]="scratch/backups_repo/ExpAndVisualization.before-core scratch/backups_repo/ExpAndVisualization.after-move scratch/core_migration"
)

command -v rsync >/dev/null 2>&1 || { echo "FAILED: rsync is not installed (sudo apt install rsync)" >&2; exit 1; }
[ -d "$DATA/LocaScope/.git" ] || { echo "FAILED: clone the repo to $DATA/LocaScope first" >&2; exit 2; }

groups=("$@"); [ ${#groups[@]} -gt 0 ] || groups=(results inputs caches weights)
paths=()
for g in "${groups[@]}"; do
  [ -n "${GROUP[$g]:-}" ] || { echo "FAILED: unknown group '$g' (${!GROUP[*]})" >&2; exit 2; }
  read -r -a more <<< "${GROUP[$g]}"
  paths+=("${more[@]}")
done

# the first source names the host, the others start with ':' (the same connection, so one OTP); /./ keeps the path below /work/u26130998
src=("$NANO4_USER@nano4.nchc.org.tw:$REMOTE/./${paths[0]}")
for p in "${paths[@]:1}"; do src+=(":$REMOTE/./$p"); done

echo "== ${groups[*]} -> $DATA"
printf '   %s\n' "${paths[@]}"
rsync -aRs --partial --info=progress2 ${DRY:+--dry-run --itemize-changes} \
  --exclude='__pycache__/' --exclude='model_weights/hub/tmp*' \
  -e "ssh -p 2222" "${src[@]}" "$DATA/"
echo "ALL PASS"
