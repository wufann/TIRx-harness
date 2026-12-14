# ROCm (gfx950) tools

Dev environment and analysis tools for TIRx kernels on MI350X / MI355X. The kernels themselves
live in TIRx-kernels (`tirx_kernels/rocm/`), the compiler changes in tvm-tirx; all three use the
`rocm-gfx950` branch.

## Layout on the machine

Everything stateful lives in one directory on a shared filesystem, `$CW`; the container is
disposable and recreated on whatever node the scheduler hands out:

```
$CW/                    e.g. /home/<user>/compiler_work
  tvm-tirx/             checkout + its CMake build dir (incremental across nodes)
  TIRx-kernels/         checkout (on the venv's path via a .pth file)
  TIRx-harness/         checkout; these scripts run from tools/rocm/devenv/
  venv/                 python venv chained to the image's /opt/venv (torch, ROCm)
  logs/ artifacts/ .cache/ .home/
```

`$CW` defaults to the directory above the TIRx-harness checkout; override with `CW=...`.

## devenv/

| Script | Where | What |
| --- | --- | --- |
| `env.sh` | sourced | paths, container name, image (pinned by digest), host profiles |
| `pull.sh [branch]` | host | `git pull --ff-only` the three checkouts; code reaches the cluster only through git |
| `dev_up.sh <jobid\|->` | host | pull image if missing, create/restart the container (`DEV_RECREATE=1`: recreate), `setup_venv.sh` |
| `dev_exec.sh <jobid\|-> '<cmd>'` | host | run a command in the container with the venv active (`DEV_ROOT=1`: as root) |
| `run_bg.sh <jobid\|-> <name> <script> [args]` | host | detached run, log in `$CW/logs/<name>_<ts>.log` |
| `status.sh [jobid]` | host | repos, venv, build, latest logs, jobs, container |
| `setup_venv.sh` | container | create/update the venv (idempotent; reinstalls when `requirements-venv.txt` changes) |
| `build_tvm_tirx.sh` | container | editable tvm-tirx build with LLVM (AMDGPU) + ROCm, then `smoke_tvm_tirx.py` |
| `test_tvm_tirx.sh [pytest args]` | container | ROCm-relevant tvm-tirx tests (`HIP_VISIBLE_DEVICES`, default 7) |
| `inspect_image.sh` | image | read-only toolchain inspection of a candidate image |
| `claude.sh [args]` | container | Claude Code from the host account's installation and login (host home mounted by `dev_up.sh`) |

On the crs login node the first argument is the job id and the host-side scripts re-run
themselves on the job's compute node via `spur exec`; on a compute node or a machine without a
scheduler pass `-`.

Daily start on a new node:

```bash
D=$CW/TIRx-harness/tools/rocm/devenv
$D/pull.sh                                   # after pushing from the workstation
$D/dev_up.sh <jobid>                         # ~1 s if the image is cached on the node
$D/run_bg.sh <jobid> build build_tvm_tirx.sh # only when tvm-tirx C++ changed
$D/dev_exec.sh <jobid> 'cd TIRx-kernels && HIP_VISIBLE_DEVICES=7 python -m pytest -o addopts="" tests/rocm'
```

## analysis/

| Tool | What |
| --- | --- |
| `isa_stats.py` | instruction histogram, MFMA / memory / waitcnt forms and hottest loop of `.s` / code objects (`--symbols` for bundles with zero-size symbols) |
| `isacheck.py` | static correctness checks of gfx950 assembly: data hazards (LLVM `GCNHazardRecognizer` rules), registers used before their load completes, loops spinning on global memory; the benchmark adapter runs it on every candidate kernel (warnings only) |
| `isa_model.py` | instruction / register / CFG model shared by `isacheck.py` |
| `../rocmsim/` | CPU simulator of a kernel's lowered TIR for a few workgroups: LDS races between waves (barriers, DMA waits), out-of-bounds accesses, spins; `parity()` compares with the GPU (see skill tirx-rocm-debug-kernel) |
| `prof_gemm.py` | rocprofv3 PMC passes over our kernel, an exported hsaco or rocBLAS, metrics side by side |
| `att_summary.py` | rocprofv3 ATT per-instruction stats grouped by instruction class |
| `att_timeline.py` | MFMA issue cadence of one wave from an ATT timeline |
| `export_hsaco.py` | BF16 GEMM variant -> code object + kernel name, for `hsaco_gemm` |
| `hsaco_gemm.cpp` / `rocblas_gemm.cpp` | C++ workloads for rocprofv3 (built by `build.sh`) |
| `hipblaslt_kernels.py` | which hipBLASLt kernels torch.matmul launches |
| `aiter_a4w4_bench.py` | aiter `gemm_a4w4` MXFP4 baseline (run with `DEV_ROOT=1`) |

rocprofv3 hangs on any Python process that uses HIP in the sglang ROCm 10 images (it cannot be
stopped with SIGTERM; use `timeout -s KILL`), hence the C++ workloads and the torch-free `run`
mode of `prof_gemm.py`.

## Optimization runs (evolution)

Unattended, end to end (one command on the crs login node):

```bash
$D/run_agent.sh <jobid> fp16_gemm_floor_mi355x fp16-e2e-3 --budget 120 --compare fp16-e2e-1
tail -f $CW/logs/agent_fp16-e2e-3_*.log
```

`run_agent.sh` starts `agent_run.sh` detached in the container: `evolve init`, a baseline
self-check (the agent does not start if the baseline fails), then Claude Code in print mode
with `/goal` (deadline = now + budget, written into the goal; resumed with `--continue` up
to `--continues` times while more than 15 minutes are left; killed 10 minutes after the
deadline), then `tools/rocm/e2e/e2e.py finalize`: every frontier member and the `--compare`
candidate measured `--repeat` times round-robin on an idle GPU, static ISA / rocmsim
findings and inline-asm use, session statistics (messages, benchmarks, skills, cost), the
run archived to `$CW/results/<name>/` (`summary.md`, `summary.json`, frontier, scratch,
session transcripts, logs) and a row appended to `$CW/results/index.md`. `e2e.py finalize
<run>` can be rerun by hand. The best candidate also goes through one benchmark run with
`BENCH_REQUIRE_REPEATABLE_OUTPUTS=1` (consecutive calls must give bit-identical outputs).
Two runs can share a node with `--gpus 0-3` / `--gpus 4-7` (the goal tells the agent which
GPUs are its own; self-check and finalize stay on them). On the login node `run_agent.sh`
refuses to start when the job has less than budget + 30 min left.

A day's queue: `run_queue.sh <jobid> queue.txt [--gpus 0-3]` runs the lines of `queue.txt`
("<task> <name> [run_agent options]", `#` comments) one after another; lines are read when
the previous run has finished, so the file can be extended meanwhile (done runs are listed
in `queue.txt.done`).

New task (inside the container, in the main TIRx-harness checkout):

```bash
python tools/rocm/e2e/new_task.py tools/rocm/e2e/task_specs/<name>.py   # write a spec first
python tools/rocm/e2e/check_task.py <name>                              # must print "task OK"
git add ... && git commit && git push                                   # init uses HEAD
$D/run_agent.sh <jobid> <name> <run> --budget 90                        # on the login node
```

A spec (see `task_specs/rmsnorm_qwen38_mi355x.py`) names the axes, inputs (shape, dtype,
initialization), outputs, workload rows, the PyTorch reference (`run`), optionally a
production baseline (`prepare` / `run_prepared`, e.g. an aiter kernel), tolerances and the
summary group axis. `new_task.py` writes the benchmark package, the task declaration
(platform rocm, TIRx-lite, contract `setup(data, **axes) -> callable`) and the adapter
registration. `check_task.py` runs the baseline against itself and four candidates through
the official adapter: the reference (must pass) and zeros, stale outputs computed once in
setup, and the reference plus 20x the tolerance (all must fail).

Building on earlier runs (`--prior`, default `auto`): after the self-check, `e2e.py prior`
benchmarks the best member of every earlier run of the same task once under this run's
harness (old agent-reported numbers used other baselines and timers; failing ones are
dropped), keeps the best 3 runs (`results/` for finalized runs, else `kda_flow_runs/`) and
copies their frontiers into `<workload>/prior/<run>/<member>/` with each run's `index.json`, writes
`prior/PRIOR.md` (scores, mechanisms, documented dead ends), and the goal tells the agent to
start from the strongest of them. The best prior member also becomes the default
`--compare`. `--prior none` starts from scratch; `--prior RUN[,RUN]` picks runs. The summary
records which runs a run was built on.

Library check: finalize also runs `tools/rocm/e2e/lib_check.py` on every candidate. It
records the TIRx kernels the candidate compiles, profiles three timed calls on the first and
last row (torch.profiler) and lists every other GPU kernel: library kernels (hipBLASLt /
rocBLAS `Cijk_*`, CK, Triton, aiter, ...) and timed calls without any of the candidate's own
kernels are errors, other foreign kernels and copies are to review; a static scan of the
sources adds library imports and PyTorch compute calls. A candidate with library errors
cannot be the run's best. `runs.sh [--all]` (login node) lists the active e2e runs with their
state, deadline, resumes and latest frontier commit or result.

Deliverable: finalize also writes `$CW/results/<run>/deliverable/` (+ `.tar.gz`, rebuilt by
`tools/rocm/e2e/package.py <run> [--member M]`): the kernel (`solution/`), the task's scoring
code at the run's harness commit (`bench/`), `run_standalone.py` (correctness gate and timing
against the baseline, scored as the harness scores it, no harness checkout needed),
`environment.json` (commits, image, versions) and a README with the contract and result.

Interactive (when you want to watch or steer the agent):

Prepare a ROCm run inside the container, then start the agent in it:

```bash
$D/dev_exec.sh <jobid> 'cd TIRx-harness && python -m evolution.cli init --task mxfp4_gemm_qwen38_shared_gate_up_m8192 --name <run>'
# interactive shell on the node (srun --jobid <jobid> --overlap --pty bash), then:
docker exec -it <user>-tirx-dev bash
cd $CW/TIRx-harness/kda_flow_runs/<run>/worktree && . .venv/bin/activate
$CW/TIRx-harness/tools/rocm/devenv/claude.sh
# in Claude Code: /goal Read ../PROMPT.md and beat the baseline while passing correctness.
```


## image/: the e2e flow as one image

For machines without the shared `$CW` / scheduler setup (any host with MI350X / MI355X GPUs
and docker). The image is the dev image (pinned digest) plus the three checkouts at their
committed HEADs under `CW=/opt/tirx`, the venv, a built tvm-tirx and a pinned Claude Code;
every devenv / e2e script runs unchanged inside it.

```bash
tools/rocm/image/build_image.sh [--tag tirx-e2e:X]          # from $CW's checkouts; no GPU needed
tools/rocm/image/run_image.sh ~/tirx-data [--claude-env FILE] # container <user>-tirx-e2e
docker exec -it <user>-tirx-e2e tirx-e2e selftest            # smoke, unit tests, GPU tests, check-task
docker exec <user>-tirx-e2e tirx-e2e run fp16_gemm_floor_mi355x fp16-x1 --budget 120 --gpus 0-3
docker exec <user>-tirx-e2e tirx-e2e status
```

`run_image.sh` bind-mounts `<data>/{kda_flow_runs,results,logs,home,cache}` (runs, results,
logs, the Claude Code home with its sessions) and runs as the calling uid. Claude Code
credentials never enter the image: `--claude-env` mounts a file with the `export` lines
(`AMD_LLM_GATEWAY_KEY`, `ANTHROPIC_*`, `CLAUDE_CODE_*`) read-only, default `~/.bashrc` when it
has them. `tirx-e2e help` lists the commands (`run`, `queue`, `status`, `finalize`,
`package`, `new-task`, `check-task`, `selftest`, `claude`, `info`). Code changes need a new
image: a run's worktree is made from the image's TIRx-harness commit.
