#!/bin/bash
# Runs INSIDE the dev container (started detached by run_agent.sh): one unattended run.
source "$(dirname "$(readlink -f "$0")")/container_env.sh"
task=$1; name=$2; shift 2
budget=120; compare=; continues=3; goal_file=; repeat=2; gpus=; prior=auto
while [ $# -gt 0 ]; do
  case $1 in
    --budget) budget=$2; shift 2 ;;
    --compare) compare=$2; shift 2 ;;
    --continues) continues=$2; shift 2 ;;
    --goal-file) goal_file=$2; shift 2 ;;
    --repeat) repeat=$2; shift 2 ;;
    --gpus) gpus=$2; shift 2 ;;
    --prior) prior=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
H=$CW/TIRx-harness
R=$H/kda_flow_runs/$name
E2E="python3 $H/tools/rocm/e2e/e2e.py"
step() { echo "[agent_run $(date -u +%H:%M:%S)] $*"; }

step "init $task -> $name (harness $(git -C "$H" rev-parse --short HEAD))"
(cd "$H" && python -m evolution.cli init --task "$task" --name "$name") || { step "init failed"; exit 1; }
exec > >(tee -a "$R/agent_run.log") 2>&1  # keep a copy with the run (archived by finalize)
$E2E selfcheck "$R" ${gpus:+--gpus "$gpus"} || { step "baseline self-check failed; not starting the agent"; exit 1; }

deadline=$(( $(date +%s) + budget * 60 ))
dl=$(date -u -d "@$deadline" +%H:%M)
if [ -n "$goal_file" ]; then
  goal=$(sed "s/{deadline}/$dl/g" "$goal_file")
else
  goal="Read ../PROMPT.md and reach the highest official geomean speedup over the task's baseline that you can, with every correctness check passing, writing the kernels in TIRx-lite (txl.rocm entry, txl.amdgcn instructions). Keep improving until the deadline: check \`date -u\`; stop by $dl UTC."
fi
# carry earlier runs of the task over (their frontiers + notes in <workload>/prior/)
if [ "$prior" != none ]; then
  out=$($E2E prior "$R" --from "$prior" ${gpus:+--gpus "$gpus"} | tee -a "$R/agent_run.log")
  note=$(sed -n 's/^NOTE: //p' <<< "$out"); best=$(sed -n 's/^COMPARE: //p' <<< "$out")
  runs=$(sed -n 's/^RUNS: //p' <<< "$out")
  if [ -n "$runs" ]; then
    goal="$goal $note"
    echo "$runs" > "$R/prior.txt"
    [ -z "$compare" ] && compare=$best
    step "prior runs carried over: $runs (compare: ${compare:-none})"
  else
    step "no earlier run of $task to carry over"
  fi
fi
if [ -n "$gpus" ]; then
  goal="$goal This node is shared with another run: use only GPUs $gpus (rocm-smi indices) for every benchmark, test and profile, and pick an idle one among them."
fi
echo "$goal" > "$R/goal.txt"

cd "$R/worktree" && source .venv/bin/activate
agent() {  # one Claude Code turn sequence in print mode; hard stop 10 min after the deadline
  local left=$(( deadline - $(date +%s) + 600 ))
  [ $left -gt 60 ] || return 0
  timeout -k 30 "$left" "$DEVENV/claude.sh" -p "$@" --permission-mode auto \
    --output-format stream-json --verbose < /dev/null >> "$R/agent_stream.jsonl" 2>> "$R/agent_stderr.log"
  step "agent exited ($?)"
}
step "agent start, budget $budget min, deadline $dl UTC"
agent "/goal $goal"
for i in $(seq 1 "$continues"); do
  left=$(( deadline - $(date +%s) ))
  [ $left -gt 900 ] || break
  step "agent stopped with $((left / 60)) min left: resume $i/$continues"
  agent --continue "It is $(date -u +%H:%M) UTC; the run ends at $dl UTC, $((left / 60)) minutes from now. Do not stop yet: re-read the frontier notes, pick the most promising unexplored family or unresolved idea, and keep working until the deadline."
done
step "agent done"

cd "$CW"
$E2E finalize "$R" --repeat "$repeat" ${compare:+--compare "$compare"} ${gpus:+--gpus "$gpus"}
step "finished; summary: $CW/results/$name/summary.md"
