#!/bin/bash
# Run several unattended optimization runs back to back on one node (or one GPU set).
# Usage: run_queue.sh <jobid|-> <queue-file> [--gpus 0-3]
#   queue file: one run per line, "<task> <name> [run_agent.sh options]"; # comments allowed.
#   Lines are read when the previous run has finished, so the file can be edited meanwhile.
# Progress: $CW/logs/queue_<file>_*.log and each run's agent_<name>_*.log.
source "$(dirname "$(readlink -f "$0")")/env.sh"
reexec_on_node "$(readlink -f "$0")" "$@"
is_job_arg "$1" && shift
queue=$(readlink -f "$1"); shift
[ -f "$queue" ] || { sed -n 2,6p "$0"; exit 2; }
log=$LOGDIR/queue_$(basename "$queue")_$(date +%Y%m%d_%H%M%S).log
args=$(printf ' %q' "$queue" "$@")
docker exec -d -w "$CW" "$CTR" bash -c "bash $DEVENV/agent_queue.sh$args > $log 2>&1"
echo "started queue $(basename "$queue") on $(hostname); log: $log"
