#!/bin/bash
# Start an unattended optimization run (end to end): evolve init, baseline self-check, the agent
# (Claude Code in print mode with /goal, resumed while time is left), then finalize: re-measure
# the frontier, compare, collect checks, archive to $CW/results/<name>/ and update the index.
# Usage: run_agent.sh <jobid|-> <task> <name> [--budget MIN] [--compare RUN[:MEMBER]]
#                     [--continues N] [--goal-file FILE] [--repeat N]
#   --budget     wall-clock minutes for the agent (default 120); the goal names the deadline
#   --compare    a previous run's candidate measured side by side at finalize
#   --continues  how often the agent is resumed when it stops with > 15 min left (default 3)
#   --goal-file  goal text ({deadline} is replaced by HH:MM UTC); default: best speedup
#   --gpus       GPUs this run may use (e.g. 0-3), for two runs side by side on one node
#   --prior      earlier runs to build on: auto (default: the best 3 of the same task), none
#                (start from scratch), or RUN[,RUN]; also the default --compare
# Progress: tail -f $CW/logs/agent_<name>_*.log ; the run is in kda_flow_runs/<name>.
source "$(dirname "$(readlink -f "$0")")/env.sh"
# on the login node: the job must outlive the budget plus ~30 min of self-check and finalize
if ! on_compute_node && [[ "$1" =~ ^[0-9]+$ ]] && command -v squeue >/dev/null; then
  left=$(squeue -h -j "$1" -o %L 2>/dev/null)
  budget=120; prev=
  for a in "$@"; do [ "$prev" = --budget ] && budget=$a; prev=$a; done
  if [[ "$left" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]]; then
    mins=$(( ${BASH_REMATCH[2]:-0} * 1440 + ${BASH_REMATCH[4]:-0} * 60 + ${BASH_REMATCH[5]} ))
    if [ "$mins" -lt $(( budget + 30 )) ]; then
      echo "job $1 has $mins min left; a $budget min run needs $(( budget + 30 )) (extend the job or lower --budget)" >&2
      exit 1
    fi
  fi
fi
reexec_on_node "$(readlink -f "$0")" "$@"
is_job_arg "$1" && shift
task=$1; name=$2; shift 2 || true
if [ -z "$task" ] || [ -z "$name" ]; then sed -n 2,11p "$0"; exit 2; fi
if [ -e "$CW/TIRx-harness/kda_flow_runs/$name" ]; then
  echo "run $name exists; pick another name" >&2; exit 1
fi
log=$LOGDIR/agent_${name}_$(date +%Y%m%d_%H%M%S).log
args=$(printf ' %q' "$task" "$name" "$@")
docker exec -d -w "$CW" "$CTR" bash -c "bash $DEVENV/agent_run.sh$args > $log 2>&1"
echo "started run $name ($task) on $(hostname); log: $log"
