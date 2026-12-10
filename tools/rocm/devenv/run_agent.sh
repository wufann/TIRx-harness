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
# Progress: tail -f $CW/logs/agent_<name>_*.log ; the run is in kda_flow_runs/<name>.
source "$(dirname "$(readlink -f "$0")")/env.sh"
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
