#!/bin/bash
# Jobs on the PC, sent like sbatch: one detached container a job, one log and one result folder named after the job.
# Run from WSL. One GPU: one job at a time. How the container is started is shell.sh's business (this script only manages jobs).
#   bash deploy/pc/pc_run.sh -J <JobName> -- <command...>   # submit, detached
#   bash deploy/pc/pc_run.sh -s                             # last 20 jobs and their state (a job whose log is gone is not listed)
#   bash deploy/pc/pc_run.sh -l <JobName> [-f]              # tail -n 40 of its log; -f follows
#   bash deploy/pc/pc_run.sh -c <JobName>                   # stop it
# A job gets <DATA>/log/<JobName> (overwritten by the next job of that name) and a line in <DATA>/log/AJobList (id, name, log,
# result). <DATA>/result/<JobName>/ is where its results go; this script does not make it (the job's own code does when it writes
# there, so a job that writes nothing leaves no empty folder). Inside, it has JOB_NAME and RESULT_DIR; the last line of its log is ALL PASS or
# FAILED (exit N). The start time in the log is the host's, with its zone (the container has no time zone).
# Knobs: DATA, MOUNT, IMAGE as in shell.sh, with the same defaults (the other knobs of shell.sh pass through, among them
# LOCASCOPE_CACHE_ENV=relaxed: the job accepts a cache entry written under another python / library environment).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${DATA:-$(dirname "$REPO")}"
MOUNT="${MOUNT:-$DATA}"
IMAGE="${IMAGE:-locascope-pc}"
PREFIX="ls-job-"
LIST="$DATA/log/AJobList"

# What runs inside the container (its first process): $1 id, $2 name, $3 log, $4 result, $5 branch, $6 commit, $7 image, $8 the
# start time as the host says it, then the command. The command has its own process group, so a stop reaches all of it and its
# EXIT traps run before the footer.
WRAPPER='
id=$1 name=$2 log=$3 result=$4 branch=$5 commit=$6 image=$7 started=$8
shift 8
exec > "$log" 2>&1
start=$(date +%s)
echo "job $id $name"
printf "command"; printf " %q" "$@"; echo
echo "branch $branch commit $commit"
echo "image $image"
echo "start $started"
export JOB_NAME="$name" RESULT_DIR="$result" PYTHONUNBUFFERED=1
setsid "$@" &
pid=$!
stopped=0 trapped=0
trap "stopped=1; trapped=1; kill -TERM -- -$pid 2>/dev/null" TERM INT
while :; do
  rc=0
  wait "$pid" || rc=$?
  [ "$trapped" = 1 ] || break       # a signal cut the wait short: wait again for the command to end
  trapped=0
done
if [ "$stopped" = 1 ] && [ "$rc" = 0 ]; then rc=143; fi   # a stopped job never passes
[ -z "$(tail -c 1 "$log")" ] || echo
echo "elapsed $(( $(date +%s) - start ))s"
if [ "$rc" = 0 ]; then echo "ALL PASS"; else echo "FAILED (exit $rc)"; fi
exit "$rc"
'

usage() {
  cat >&2 <<'USAGE'
usage: pc_run.sh -J <JobName> -- <command...>   submit, detached
       pc_run.sh -s                             last 20 jobs and their state (those with a log)
       pc_run.sh -l <JobName> [-f]              tail -n 40 of its log; -f follows
       pc_run.sh -c <JobName>                   stop it
JobName: [A-Za-z0-9_.-]+
USAGE
  exit 2
}

check_name() {
  [[ "$1" =~ ^[A-Za-z0-9_.-]+$ ]] || usage
}

# the names of the job containers that are running, one a line
running_jobs() {
  docker ps --filter "name=^$PREFIX" --format '{{.Names}}'
}

is_running() {
  local running
  running="$(running_jobs)"
  grep -qxF -- "$PREFIX$1" <<<"$running"
}

submit() {
  local name="$1"
  shift
  local running id log result branch commit started rc
  running="$(running_jobs)"
  if [ -n "$running" ]; then
    echo "a job is running (one GPU, one job at a time): $running" >&2
    echo "FAILED (exit 2)" >&2
    exit 2
  fi
  id="$(date +%y%m%d-%H%M%S)"
  log="$DATA/log/$name"
  result="$DATA/result/$name"
  mkdir -p "$DATA/log"                # not $result: a job that writes results makes its own folder (locascope/paths.py job_result_dir)
  branch="$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null)" || branch='?'
  commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)" || commit='?'
  # the first line is there before the container is: it says whose log this is, also when the start fails
  echo "job $id $name" > "$log"
  printf '%s\t%s\t%s\t%s\n' "$id" "$name" "$log" "$result" >> "$LIST"
  started="$(date '+%F %T %z')"
  rc=0
  DATA="$DATA" MOUNT="$MOUNT" IMAGE="$IMAGE" CONTAINER_NAME="$PREFIX$name" DETACH=1 \
    bash "$REPO/deploy/pc/shell.sh" bash -c "$WRAPPER" _ \
    "$id" "$name" "$MOUNT/log/$name" "$MOUNT/result/$name" "$branch" "$commit" "$IMAGE" "$started" "$@" >/dev/null || rc=$?
  if [ "$rc" != 0 ]; then
    echo "FAILED (exit $rc)" >> "$log"
    echo "the job did not start: FAILED (exit $rc)" >&2
    exit "$rc"
  fi
  echo "job    $id $name"
  echo "log    $log"
  echo "result $result"
  echo "state  bash deploy/pc/pc_run.sh -s"
  echo "follow bash deploy/pc/pc_run.sh -l $name -f"
  echo "stop   bash deploy/pc/pc_run.sh -c $name"
}

status() {
  [ -f "$LIST" ] || { echo "no job yet ($LIST is missing)"; return 0; }
  local running id name log result first last state
  running="$(running_jobs)"
  while IFS=$'\t' read -r id name log result; do
    [ -f "$log" ] || continue       # its log was cleared away: not listed (AJobList stays as it is)
    first="$(head -n 1 "$log")"
    last="$(tail -n 1 "$log")"
    if [ "$first" != "job $id $name" ]; then
      state="overwritten"
    elif grep -qxF -- "$PREFIX$name" <<<"$running"; then
      state="RUNNING"
    elif [ "$last" = "ALL PASS" ] || [[ "$last" == "FAILED (exit "*")" ]]; then
      state="$last"
    else
      state="killed"
    fi
    printf '%s  %s  %s  %s  %s\n' "$id" "$name" "$state" "$log" "$result"
  done < <(tail -n 20 "$LIST")
}

show_log() {
  local name="$1"
  shift
  local log="$DATA/log/$name"
  [ -f "$log" ] || { echo "no log of $name: $log is missing" >&2; exit 2; }
  exec tail -n 40 "$@" "$log"
}

cancel() {
  local name="$1"
  is_running "$name" || { echo "$name is not running" >&2; exit 2; }
  docker stop -t 60 "$PREFIX$name" >/dev/null       # 60 s for the program's EXIT trap to finish
  echo "stopped $name"
}

case "${1:-}" in
  -J)
    [ "$#" -ge 4 ] && [ "$3" = "--" ] || usage
    check_name "$2"
    submit "$2" "${@:4}"
    ;;
  -s)
    [ "$#" -eq 1 ] || usage
    status
    ;;
  -l)
    if [ "$#" -eq 2 ]; then
      check_name "$2"
      show_log "$2"
    elif [ "$#" -eq 3 ] && [ "$3" = "-f" ]; then
      check_name "$2"
      show_log "$2" -f
    else
      usage
    fi
    ;;
  -c)
    [ "$#" -eq 2 ] || usage
    check_name "$2"
    cancel "$2"
    ;;
  *)
    usage
    ;;
esac
