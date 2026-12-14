# Self-contained image of the ROCm e2e flow: the dev image (pinned by digest) + the three
# checkouts at their committed HEADs, the venv, a built tvm-tirx and Claude Code.
# Build with build_image.sh (stages the checkouts as the context), run with run_image.sh.
# The layout is the dev layout with CW=/opt/tirx, so every devenv / e2e script works unchanged;
# runs, results, logs and the home (Claude Code login, sessions) are bind-mounted by run_image.sh.
ARG BASE=lmsysorg/sglang-rocm@sha256:7908705b0da24c2b7b3e5709818f280713bbc6dd2bc3a7e53da80f1829ea6f92
FROM ${BASE}

ARG JOBS=64
ARG CLAUDE_VERSION=2.1.293
ENV CW=/opt/tirx \
    ROCM_PATH=/opt/rocm \
    LLVM_CONFIG=/opt/rocm/llvm/bin/llvm-config \
    HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
    DISABLE_AUTOUPDATER=1

COPY tvm-tirx /opt/tirx/tvm-tirx
COPY TIRx-kernels /opt/tirx/TIRx-kernels
COPY TIRx-harness /opt/tirx/TIRx-harness

# venv chained to /opt/venv (torch, aiter), then tvm-tirx with LLVM (AMDGPU) + ROCm
RUN git config --system --add safe.directory '*' \
 && bash /opt/tirx/TIRx-harness/tools/rocm/devenv/setup_venv.sh \
 && JOBS=${JOBS} bash /opt/tirx/TIRx-harness/tools/rocm/devenv/build_tvm_tirx.sh \
 && rm -rf /opt/tirx/.cache /opt/tirx/.home

# Claude Code (pinned; no auto-update). Credentials never go into the image: run_image.sh
# mounts an env file with the export lines (CLAUDE_ENV_FILE) and the home on the data dir.
RUN curl -fsSL https://claude.ai/install.sh | bash -s "${CLAUDE_VERSION}" \
 && install -m 755 "$(readlink -f /root/.local/bin/claude)" /usr/local/bin/claude \
 && rm -rf /root/.local/bin/claude /root/.local/share/claude /root/.claude /root/.claude.json \
 && claude --version

# Mount points (run_image.sh) and the in-container command; the runtime uid is arbitrary.
RUN mkdir -p /opt/tirx/TIRx-harness/kda_flow_runs /opt/tirx/results /opt/tirx/logs \
      /opt/tirx/.home /opt/tirx/.cache \
 && chmod 1777 /opt/tirx /opt/tirx/TIRx-harness/kda_flow_runs /opt/tirx/results \
      /opt/tirx/logs /opt/tirx/.home /opt/tirx/.cache \
 && chmod a+rwx /opt/tirx/TIRx-harness /opt/tirx/TIRx-kernels \
 && ln -s /opt/tirx/TIRx-harness/tools/rocm/image/tirx-e2e /usr/local/bin/tirx-e2e \
 && git -C /opt/tirx/TIRx-harness log -1 --format='TIRx-harness %h %s' > /opt/tirx/IMAGE_INFO \
 && git -C /opt/tirx/TIRx-kernels log -1 --format='TIRx-kernels %h %s' >> /opt/tirx/IMAGE_INFO \
 && git -C /opt/tirx/tvm-tirx log -1 --format='tvm-tirx %h %s' >> /opt/tirx/IMAGE_INFO \
 && echo "claude-code ${CLAUDE_VERSION}" >> /opt/tirx/IMAGE_INFO

WORKDIR /opt/tirx
ENTRYPOINT ["sleep", "infinity"]
