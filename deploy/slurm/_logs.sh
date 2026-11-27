# Sourced by _env.sh (so by every jobscript). Not executable and not a job: it keeps ONE log per job (user, 2026-11-26).
# A job that writes its output in pieces -- the processes of a torchrun, the shards of one job, the tasks of an array -- ends with one main log
# and nothing else: the pieces are appended to it and deleted. Two cases, one helper:
#
#   merge_pieces <main log> <glob of pieces>
#       A single job whose pieces are files like <log>.r<rank>, <log>.shard<i>, <log>.p<i>. Call it after the processes have finished. Appends
#       "######## the processes' logs, merged <date> (<n> pieces)", then each piece in natural order (r2 before r10) under "######## <piece name>",
#       checks that every piece header landed exactly once (fixed-string match: the names contain '+'), and only then deletes the pieces.
#       <main log> must be THIS job's own stdout: Slurm's open file keeps its own write offset, so a second writer of that file would be
#       overwritten by the job's next echo. The text therefore goes through stdout, and <main log> is only read, to check it. The glob is
#       passed quoted. Returns 0 (also when there is no piece), 1 when a header is missing (nothing is deleted then).
#
#   job_log
#       This job's own stdout path (scontrol StdOut), for the scripts whose log name is not fixed in their header.
#
#   array tasks (installed here, nothing to call)
#       When SLURM_ARRAY_TASK_ID is set, an EXIT trap appends this task's own log to the main log and deletes it. The task's stdout path comes
#       from `scontrol show job $SLURM_JOB_ID` (StdOut, already resolved for the task; a different StdErr is handled as a second piece); the
#       main log is that path without the task suffix (_<id> or _g<id>), so log/<job>_g3 -> log/<job> and log/<job>_ds4_g3 -> log/<job>_ds4.
#       The append is under flock on the main log itself (no .lock file is left behind). Order = finish order, said in the main log's first
#       line. SLURM_ARRAY_JOB_ID must be set too (a script that fakes SLURM_ARRAY_TASK_ID inside a plain job is not a task). Outside Slurm, or in a job that is not an array, nothing is installed; a log name without the task suffix is left alone.

merge_pieces() {
  local main="$1" glob="$2"
  local f h try ok i
  local -a pieces=() sorted=() heads=() before=()
  local nullglob_was
  nullglob_was="$(shopt -p nullglob)"; shopt -s nullglob
  pieces=($glob)
  eval "$nullglob_was"
  [ "${#pieces[@]}" -gt 0 ] || return 0
  [ -f "$main" ] || { echo "merge_pieces: no main log '$main': the ${#pieces[@]} pieces are KEPT" >&2; return 1; }
  mapfile -t sorted < <(printf '%s\n' "${pieces[@]}" | sort -V)
  for f in "${sorted[@]}"; do
    h="######## ${f##*/}"
    heads+=("$h")
    before+=("$(grep -Fxc -- "$h" "$main" 2>/dev/null)")
  done
  echo ""; echo "######## the processes' logs, merged $(date '+%F %T') (${#sorted[@]} pieces)"
  for f in "${sorted[@]}"; do
    echo ""; echo "######## ${f##*/}"
    cat "$f"; echo ""
  done
  # the job's stdout may reach the file a moment later: look a few times before giving up
  for try in 1 2 3 4 5; do
    ok=1
    for ((i = 0; i < ${#heads[@]}; i++)); do
      [ "$(grep -Fxc -- "${heads[$i]}" "$main" 2>/dev/null)" -eq $((before[i] + 1)) ] || ok=0
    done
    [ "$ok" -eq 1 ] && break
    sleep 1
  done
  if [ "$ok" -ne 1 ]; then
    echo "merge_pieces: a piece header is not in $main exactly once more: the ${#sorted[@]} pieces are KEPT" >&2
    return 1
  fi
  rm -f "${sorted[@]}"
  return 0
}

# One array task's own log(s) into the main log; $1 = the task's exit status. Called by the EXIT trap below.
_logs_merge_array_task() {
  local status="$1" id="${SLURM_ARRAY_TASK_ID:-}"
  local info out err dir name main f h n0 n1 s0 s1 ps
  local -a pieces=()
  [ -n "$id" ] && [ -n "${SLURM_JOB_ID:-}" ] || return 0
  command -v scontrol > /dev/null && command -v flock > /dev/null || return 0
  info="$(scontrol show job "$SLURM_JOB_ID" 2> /dev/null)" || return 0
  out="$(sed -n 's/^ *StdOut=//p' <<< "$info" | head -n 1)"
  err="$(sed -n 's/^ *StdErr=//p' <<< "$info" | head -n 1)"
  [ -f "$out" ] || return 0
  dir="$(dirname "$out")"; name="$(basename "$out")"
  [[ "$name" =~ ^(.+)_g?${id}$ ]] || return 0
  main="$dir/${BASH_REMATCH[1]}"
  pieces=("$out")
  [ -n "$err" ] && [ "$err" != "$out" ] && [ -f "$err" ] && pieces+=("$err")
  (
    flock 9 || exit 1
    for f in "${pieces[@]}"; do
      h="######## ${f##*/} (task $id, exit $status, $(date '+%F %T'))"
      s0="$(stat -c %s "$main")"; ps="$(stat -c %s "$f")"
      {
        [ "$s0" -eq 0 ] && echo "######## the tasks' logs, appended in finish order (a task's log is added when the task ends)"
        echo ""; echo "$h"; cat "$f"; echo ""
      } >> "$main"
      n1="$(grep -Fxc -- "$h" "$main")"; s1="$(stat -c %s "$main")"
      # the header exactly once and at least the piece's bytes added: only then the piece goes
      if [ "$n1" -eq 1 ] && [ $((s1 - s0)) -ge "$ps" ]; then rm -f "$f"; fi
    done
  ) 9>> "$main"
  return 0
}

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${LOCASCOPE_LOGS_TRAP:-}" ]; then
  export LOCASCOPE_LOGS_TRAP=1      # a script started by this one (it sources _env.sh too) must not install a second trap
  trap '_logs_merge_array_task $?' EXIT
fi

# job_log: this job's own stdout path (what `#SBATCH -o` or the -o of the sbatch command resolved to), for the scripts whose log name is not fixed by their own
# header: merge_pieces "$(job_log)" "<glob of pieces>". Prints nothing outside Slurm (merge_pieces then keeps the pieces).
job_log() {
  [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol > /dev/null || return 0
  scontrol show job "$SLURM_JOB_ID" 2> /dev/null | sed -n 's/^ *StdOut=//p' | head -n 1
}
