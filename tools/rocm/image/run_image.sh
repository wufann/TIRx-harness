#!/bin/bash
# Start (or reuse) a container of the e2e image on a machine with MI350X / MI355X GPUs.
# Usage: run_image.sh <data_dir> [--image IMG] [--name NAME] [--claude-env FILE] [--recreate]
#   data_dir      host directory for kda_flow_runs/ results/ logs/ home/ cache/ (created)
#   --image       default: the newest local tirx-e2e:* image
#   --name        container name (default <user>-tirx-e2e)
#   --claude-env  file with `export` lines for Claude Code (AMD_LLM_GATEWAY_KEY, ANTHROPIC_*,
#                 CLAUDE_CODE_*), mounted read-only; default ~/.bashrc when it has such lines
#   --recreate    remove an existing container of that name first
# Then: docker exec -it <name> tirx-e2e help
set -eo pipefail
data=; image=; name=${USER:-$(id -un)}-tirx-e2e; env_file=; recreate=0
while [ $# -gt 0 ]; do
  case $1 in
    --image) image=$2; shift 2 ;;
    --name) name=$2; shift 2 ;;
    --claude-env) env_file=$2; shift 2 ;;
    --recreate) recreate=1; shift ;;
    -*) sed -n 2,10p "$0"; exit 2 ;;
    *) data=$1; shift ;;
  esac
done
[ -n "$data" ] || { sed -n 2,10p "$0"; exit 2; }
[ -n "$image" ] || image=$(docker images tirx-e2e --format '{{.Repository}}:{{.Tag}}' | head -1)
[ -n "$image" ] || { echo "no tirx-e2e image here; build_image.sh or --image" >&2; exit 1; }
claude_vars='^[[:space:]]*export[[:space:]]+(AMD_LLM_GATEWAY_KEY|ANTHROPIC_[A-Z_]+|CLAUDE_CODE_[A-Z_]+)='
if [ -z "$env_file" ] && grep -qE "$claude_vars" ~/.bashrc 2>/dev/null; then env_file=~/.bashrc; fi
mkdir -p "$data"/{kda_flow_runs,results,logs,home,cache}
data=$(readlink -f "$data")

[ "$recreate" = 1 ] && docker rm -f "$name" >/dev/null 2>&1 || true
state=$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || true)
if [ "$state" = running ]; then
  echo "container $name already running ($(docker inspect -f '{{.Config.Image}}' "$name"))"
elif [ -n "$state" ]; then
  docker start "$name" >/dev/null
else
  env_mount=()
  if [ -n "$env_file" ]; then
    env_mount=(-v "$(readlink -f "$env_file"):/run/tirx/claude.env:ro"
      -e CLAUDE_ENV_FILE=/run/tirx/claude.env)
  else
    echo "note: no Claude Code credentials (--claude-env); agent runs will not start" >&2
  fi
  # Separate mounts, not one: the runs must be under TIRx-harness/kda_flow_runs (the agents'
  # path bans cover it), and no second path may lead to them.
  # --init: an init that reaps the exited processes of detached runs (pid 1 is `sleep`)
  docker run -d --init --name "$name" \
    --network host --ipc host --shm-size 64g \
    --device /dev/kfd --device /dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" \
    --group-add "$(getent group render | cut -d: -f3)" \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e HOME=/opt/tirx/.home \
    -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 --ulimit core=0 \
    -v "$data/kda_flow_runs:/opt/tirx/TIRx-harness/kda_flow_runs" \
    -v "$data/results:/opt/tirx/results" -v "$data/logs:/opt/tirx/logs" \
    -v "$data/home:/opt/tirx/.home" -v "$data/cache:/opt/tirx/.cache" \
    "${env_mount[@]}" "$image" >/dev/null
  echo "created $name from $image (uid $(id -u), data $data)"
fi
# as in devenv/dev_up.sh: a passwd entry for the uid, and aiter's JIT / config dirs writable
docker exec -u 0 "$name" bash -c "getent passwd $(id -u) >/dev/null ||
  echo '$(id -un):x:$(id -u):$(id -g)::/opt/tirx/.home:/bin/bash' >> /etc/passwd;
  getent group $(id -g) >/dev/null || echo '$(id -gn):x:$(id -g):' >> /etc/group
  chmod -R a+rwX /sgl-workspace/aiter/aiter/jit 2>/dev/null
  mkdir -p /tmp/aiter_configs && chmod -R a+rwX /tmp/aiter_configs" || true
echo "ready: docker exec -it $name tirx-e2e help"
