#!/bin/bash
# Runs INSIDE the dev container (started by run_queue.sh): the queued runs one after another.
source "$(dirname "$(readlink -f "$0")")/container_env.sh"
queue=$1; shift
extra=("$@")  # e.g. --gpus 0-3, appended to every run
done_file=$queue.done
touch "$done_file"
while true; do
  line=$(grep -v '^[[:space:]]*\(#\|$\)' "$queue" | while read -r l; do
    n=$(echo "$l" | awk '{print $2}'); grep -qx "$n" "$done_file" || { echo "$l"; break; }
  done)
  [ -n "$line" ] || break
  read -r -a words <<< "$line"
  name=${words[1]}
  echo "[queue $(date -u +%H:%M:%S)] start ${words[*]} ${extra[*]}"
  log=$CW/logs/agent_${name}_$(date +%Y%m%d_%H%M%S).log
  bash "$DEVENV/agent_run.sh" "${words[@]}" "${extra[@]}" > "$log" 2>&1
  echo "[queue $(date -u +%H:%M:%S)] $name exit $? (log $log)"
  echo "$name" >> "$done_file"
done
echo "[queue $(date -u +%H:%M:%S)] queue empty"
