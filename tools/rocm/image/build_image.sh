#!/bin/bash
# Build the e2e image from the three checkouts in $CW at their committed HEADs (uncommitted
# changes are not included). Needs docker and network access to the base image registry,
# GitHub (tvm-ffi submodule) and claude.ai (Claude Code installer); no GPU.
# Usage: build_image.sh [--tag TAG] [--jobs N] [-- extra docker build args]
#   default tag: tirx-e2e:<harness short sha>
set -eo pipefail
HERE=$(dirname "$(readlink -f "$0")")
CW=${CW:-$(readlink -f "$HERE/../../../..")}
tag=; jobs=64
while [ $# -gt 0 ]; do
  case $1 in
    --tag) tag=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --) shift; break ;;
    *) sed -n 2,7p "$0"; exit 2 ;;
  esac
done
[ -n "$tag" ] || tag=tirx-e2e:$(git -C "$CW/TIRx-harness" rev-parse --short HEAD)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/tirx-image.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
for r in tvm-tirx TIRx-kernels TIRx-harness; do
  git -C "$CW/$r" diff --quiet HEAD -- 2>/dev/null || echo "note: $r has uncommitted changes (not included)"
  git clone -q "$CW/$r" "$ctx/$r"
  git -C "$ctx/$r" checkout -q --detach "$(git -C "$CW/$r" rev-parse HEAD)"
  git -C "$ctx/$r" remote set-url origin "$(git -C "$CW/$r" remote get-url origin)"
  echo "$r $(git -C "$ctx/$r" rev-parse --short HEAD)"
done
git -C "$ctx/tvm-tirx" submodule update -q --init --recursive
# writable for the arbitrary runtime uid (new tasks, check_task candidates, git refs of init)
chmod -R a+rwX "$ctx/TIRx-harness" "$ctx/TIRx-kernels"
docker build -t "$tag" --build-arg JOBS="$jobs" \
  --label "tirx.commits=$(for r in tvm-tirx TIRx-kernels TIRx-harness; do
    printf '%s=%s ' "$r" "$(git -C "$ctx/$r" rev-parse --short HEAD)"; done)" \
  -f "$HERE/Dockerfile" "$@" "$ctx"
echo "built $tag"
