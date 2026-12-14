#!/bin/bash
# Runs INSIDE the dev container: start Claude Code from the host account's installation,
# with its login and settings (dev_up.sh mounts the host home when it has one), or, in the
# e2e image (tools/rocm/image), the image's installation with $HOME on the data dir.
# `docker exec` shells do not read the host ~/.bashrc, so the Claude Code / API gateway
# variables exported there (AMD_LLM_GATEWAY_KEY, ANTHROPIC_*, CLAUDE_CODE_*) are taken from
# it explicitly; CLAUDE_ENV_FILE selects another file with such `export` lines (the image:
# the file run_image.sh mounts).
# Usage (in a prepared run): cd <run_dir>/worktree && . .venv/bin/activate && claude.sh
if [ -n "$HOST_HOME" ] && [ -x "$HOST_HOME/.local/bin/claude" ]; then
  claude_bin=$HOST_HOME/.local/bin/claude
  export HOME=$HOST_HOME
  env_file=${CLAUDE_ENV_FILE:-$HOST_HOME/.bashrc}
elif claude_bin=$(command -v claude); then
  env_file=$CLAUDE_ENV_FILE
else
  echo "no Claude Code in this container; recreate it with DEV_RECREATE=1 dev_up.sh" >&2
  exit 3
fi
# agent runs must not leave GPU core dumps (0.2-1.5 GB each) in their worktrees
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=${HSA_DISABLE_COREDUMP_ON_EXCEPTION:-1}
ulimit -c 0
if [ -n "$env_file" ] && [ -f "$env_file" ]; then
  eval "$(grep -E '^[[:space:]]*export[[:space:]]+(AMD_LLM_GATEWAY_KEY|ANTHROPIC_[A-Z_]+|CLAUDE_CODE_[A-Z_]+)(=|[[:space:]]*$)' "$env_file")"
fi
[ -n "$CLAUDE_CODE_TMPDIR" ] && mkdir -p "$CLAUDE_CODE_TMPDIR"
# A root container may have created ~/.triton; Triton (aiter's Gluon baselines) then cannot
# write its cache and the baseline fails under the official benchmark command.
if [ -z "$TRITON_CACHE_DIR" ] && [ -e "$HOME/.triton" ] && [ ! -w "$HOME/.triton" ]; then
  export TRITON_CACHE_DIR="${CLAUDE_CODE_TMPDIR:-/tmp}/triton-cache-$(id -u)"
  echo "warning: $HOME/.triton is not writable; using TRITON_CACHE_DIR=$TRITON_CACHE_DIR" >&2
fi
# Optimization runs use the strongest model by default (the host ~/.bashrc may pin an
# older one for interactive work); TIRX_CLAUDE_MODEL overrides it.
model=${TIRX_CLAUDE_MODEL:-claude-opus-5.5}
export ANTHROPIC_MODEL=$model ANTHROPIC_DEFAULT_OPUS_MODEL=$model CLAUDE_CODE_SUBAGENT_MODEL=$model
exec "$claude_bin" "$@"
