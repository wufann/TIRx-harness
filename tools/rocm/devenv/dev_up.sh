#!/bin/bash
# Bring up (or reuse) the dev container on the job's compute node.
# Usage: crs login node: dev_up.sh <jobid>; compute node / conductor machine: dev_up.sh [-]
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
reexec_on_node "$(readlink -f "$0")" "$@"
mkdir -p "$LOGDIR" "$CW/.cache" "$CW/.home"
log() { echo "[dev_up $(date +%H:%M:%S) $(hostname)] $*"; }

# 1. Image, pinned by digest. Pull time is logged so we learn the cost of a new node.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  log "image not on node, pulling $IMAGE_PULL"
  t0=$(date +%s)
  docker pull "$IMAGE_PULL"
  echo "$(date -Is) $(hostname) pull_seconds=$(( $(date +%s) - t0 ))" >> "$LOGDIR/image_pull.log"
fi
log "image ok: $(docker image inspect "$IMAGE" --format '{{.Id}}' | cut -c1-19)"

# 2. Container: reuse if running, restart if stopped, else create (DEV_RECREATE=1: remove
#    and create again, e.g. after changing the mounts below).
# GPU memory faults would otherwise write a gpucore.<pid>.gpu of 0.2-1.5 GB into the working
# directory (and CPU crashes a core file); the fault report on stderr is unaffected. Set
# HSA_DISABLE_COREDUMP_ON_EXCEPTION=0 for one command to get a GPU core for rocgdb.
# The host home is mounted (same path) when it holds a Claude Code installation, so
# claude.sh can run the account's own installation and login inside the container.
HOST_HOME=${HOST_HOME:-$HOME}
home_mount=()
if [ -x "$HOST_HOME/.local/bin/claude" ]; then
  home_mount=(-v "$HOST_HOME:$HOST_HOME" -e HOST_HOME="$HOST_HOME")
fi
if [ "${DEV_RECREATE:-0}" = 1 ]; then
  log "DEV_RECREATE=1: removing $CTR"
  docker rm -f "$CTR" >/dev/null 2>&1 || true
fi
state=$(docker inspect -f '{{.State.Status}}' "$CTR" 2>/dev/null || true)
if [ "$state" = running ]; then
  log "container $CTR already running"
elif [ -n "$state" ]; then
  log "container $CTR is $state, starting"
  docker start "$CTR" >/dev/null
else
  render_gid=$(getent group render | cut -d: -f3)
  video_gid=$(getent group video | cut -d: -f3)
  log "creating container $CTR (uid $(id -u), render gid $render_gid, video gid $video_gid)"
  docker run -d --name "$CTR" \
    --network host --ipc host --shm-size 64g \
    --device /dev/kfd --device /dev/dri \
    --group-add "$video_gid" --group-add "$render_gid" \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
    -u "$(id -u):$(id -g)" \
    -e HOME="$CW/.home" -e USER="$(id -un)" \
    -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 --ulimit core=0 \
    "${home_mount[@]}" -v "$CW:$CW" -w "$CW" \
    --entrypoint sleep "$IMAGE" infinity >/dev/null
fi

# The image has no passwd entry for the host uid ("I have no name!"); tools that look the
# user up (getpwuid, Node's os.userInfo) need one. Container layer only.
docker exec -u 0 "$CTR" bash -c "getent passwd $(id -u) >/dev/null ||
  echo '$(id -un):x:$(id -u):$(id -g)::$CW/.home:/bin/bash' >> /etc/passwd;
  getent group $(id -g) >/dev/null || echo '$(id -gn):x:$(id -g):' >> /etc/group"

# aiter (benchmark baselines) writes JIT modules / tuned-config locks into the image;
# as a normal user it would copy its ~4 GB JIT directory into $HOME instead.
docker exec -u 0 "$CTR" bash -c 'chmod -R a+rwX /sgl-workspace/aiter/aiter/jit 2>/dev/null;
  mkdir -p /tmp/aiter_configs && chmod -R a+rwX /tmp/aiter_configs' || true

# 3. Python env inside the container (idempotent).
docker exec "$CTR" bash "$DEVENV/setup_venv.sh"
if [ ${#home_mount[@]} -gt 0 ] && ! docker exec "$CTR" test -d "$HOST_HOME/.local/share/claude"; then
  log "note: $HOST_HOME is not mounted in $CTR; rerun with DEV_RECREATE=1 to use claude.sh"
fi
log "ready: dev_exec.sh <jobid> '<cmd>'   or on the node: docker exec -it $CTR bash"
