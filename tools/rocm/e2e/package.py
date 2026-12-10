"""Package a run's best kernel as a deliverable that is re-run without TIRx-harness.

  python tools/rocm/e2e/package.py <run> [--member NAME] [--results DIR]

Writes ``$CW/results/<run>/deliverable/`` and ``deliverable.tar.gz``:

  solution/              the frontier member (solution.py and its helper files)
  bench/                 the task's scoring code at the run's pinned harness commit
                         (benchmark_common.py and tasks/<package>/: inputs, reference,
                         baseline, tolerances, workload rows)
  run_standalone.py      correctness gate + timing against the baseline, scored exactly as
                         the harness scores it
  environment.json       commits of the harness, tvm-tirx and TIRx-kernels, image, versions
  README.md              contract, result, how to run

``e2e.py finalize`` calls this for the best member; it can be rerun by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e

STANDALONE = '''\
"""Re-run the delivered kernel outside TIRx-harness: the task's correctness gate and timing
against its baseline, scored exactly as the harness scores it.

  python run_standalone.py [--gpu N] [--warmup W] [--iters I]

Needs a gfx950 GPU, torch, tvm_tirx and tirx_kernels (the TIRx ROCm build, commits in
environment.json) and whatever the task baseline imports (e.g. aiter for MXFP4 / MLA).
"""

import argparse
import importlib
import importlib.util
import os
import sys
import types
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = {task!r}  # package under bench/flashinfer_bench_evolve/tasks/
SHAPE_MODE = {shape_mode!r}
PINNED_UUID = {pinned!r}
WARMUP, ITERS = {warmup}, {iters}


def load_solution():
    sol_dir = HERE / "solution"
    package = types.ModuleType("_delivered")
    package.__path__ = [str(sol_dir)]
    sys.modules["_delivered"] = package
    sys.path.insert(0, str(sol_dir))
    spec = importlib.util.spec_from_file_location(
        "_delivered.solution", sol_dir / "solution.py", submodule_search_locations=[str(sol_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["_delivered.solution"] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default=None, help="sets HIP_VISIBLE_DEVICES")
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--iters", type=int, default=ITERS)
    a = p.parse_args()
    if a.gpu is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(a.gpu)
    sys.path.insert(0, str(HERE / "bench"))
    bench = importlib.import_module(f"flashinfer_bench_evolve.tasks.{{TASK}}.benchmark")
    cfg = replace(bench.default_config(), warmup=a.warmup, iters=a.iters, shape_mode=SHAPE_MODE)
    if PINNED_UUID:
        rows = bench.make_workloads(
            replace(cfg, shape_mode="all", include_official=True, max_official=0)
        )
        workloads = [
            r for r in rows if r["suite"] == "official" and r["raw"]["uuid"] == PINNED_UUID
        ]
    else:
        workloads = bench.make_workloads(cfg)
    solution = load_solution()
    bench.run_suite(
        cfg,
        candidate_fn=bench.tirx_run,
        candidate_prepare_fn=lambda *args: bench.tirx_prepare(solution, *args),
        workloads=workloads,
    )


if __name__ == "__main__":
    main()
'''


def registry(worktree: Path, workload: str) -> tuple[str, int, int, str, str | None]:
    """(package, warmup, iters, shape mode, pinned uuid) of a workload, from the run's adapter."""
    text = (worktree / "evolution" / "benchmark" / "adapter.py").read_text()
    m = re.search(rf'"{re.escape(workload)}": \(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*"(\w+)"', text)
    if not m:
        raise SystemExit(f"{workload} not in the run's adapter PACKAGED table")
    pkg, warmup, iters, mode = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    pinned = None
    if mode == "pinned":
        p = re.search(rf'"{pkg}": "([^"]+)"', text[text.index("PINNED_WORKLOAD_UUIDS") :])
        pinned = p.group(1) if p else None
    return pkg, warmup, iters, mode, pinned


def git_head(path: Path) -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return out.stdout.strip() or None


def environment(run_dir: Path) -> dict:
    man = e2e.manifest(run_dir)
    env = {
        "harness_commit": man.get("pinned_commit"),
        "tvm_tirx_commit": git_head(e2e.CW / "tvm-tirx"),
        "tirx_kernels_commit": git_head(e2e.CW / "TIRx-kernels"),
    }
    envsh = e2e.HARNESS / "tools" / "rocm" / "devenv" / "env.sh"
    text = envsh.read_text() if envsh.exists() else ""
    m = re.search(r"([\w./-]+@sha256:[0-9a-f]{64})", text)
    env["image"] = m.group(1) if m else None
    probe = (
        "import json, torch\n"
        "d = {'torch': torch.__version__, 'hip': torch.version.hip}\n"
        "try:\n import tvm_tirx; d['tvm_tirx_build'] = getattr(tvm_tirx, '__version__', '?')\n"
        "except Exception as e: d['tvm_tirx'] = repr(e)\n"
        "print(json.dumps(d))\n"
    )
    out = subprocess.run([man["python"], "-c", probe], capture_output=True, text=True)
    try:
        env.update(json.loads(out.stdout.strip().splitlines()[-1]))
    except (json.JSONDecodeError, IndexError):
        pass
    return env


def build(run_dir: Path, member: str, out_dir: Path, summary: dict | None = None) -> Path:
    man = e2e.manifest(run_dir)
    work = run_dir / "worktree"
    workload = man["workload_dir"].removeprefix("candidates/")
    pkg, warmup, iters, mode, pinned = registry(work, workload)
    src = work / man["workload_dir"] / "frontier" / member
    if not (src / "solution.py").exists():
        raise SystemExit(f"{src}/solution.py not found")
    dst = out_dir / "deliverable"
    shutil.rmtree(dst, ignore_errors=True)
    e2e.copy_tree(src, dst / "solution")
    bench_src = work / "evolution" / "benchmark" / "flashinfer_bench_evolve"
    bench_dst = dst / "bench" / "flashinfer_bench_evolve"
    for rel in ("__init__.py", "benchmark_common.py", "tasks/__init__.py"):
        (bench_dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bench_src / rel, bench_dst / rel)
    e2e.copy_tree(bench_src / "tasks" / pkg, bench_dst / "tasks" / pkg)
    if (bench_src / "blob" / pkg).exists():
        e2e.copy_tree(bench_src / "blob" / pkg, bench_dst / "blob" / pkg)
    (dst / "run_standalone.py").write_text(
        STANDALONE.format(task=pkg, shape_mode=mode, pinned=pinned, warmup=warmup, iters=iters)
    )
    env = environment(run_dir)
    (dst / "environment.json").write_text(json.dumps(env, indent=1) + "\n")
    decl = work / "evolution" / "tasks" / f"{man['task']}.yaml"
    spec = decl.read_text() if decl.exists() else ""
    m = re.search(r"^spec: \|\n((?:  .*\n|\n)*)", spec, re.M)
    contract = "\n".join(line[2:] for line in m.group(1).splitlines()) if m else "(see task)"
    result = ""
    if summary and summary["members"].get(member):
        s = summary["members"][member]
        groups = ", ".join(
            f"{k} {v:.4f}" for k, v in sorted(s.get("groups_median", {}).items(), key=e2e.group_key)
        )
        rep = {True: "ok", False: "not ok"}.get(s.get("repeatable"), "not run")
        runs = " / ".join(e2e.fmt(g) for g in s["geomean_runs"])
        result = (
            f"Official geomean speedup {e2e.fmt(s['geomean_median'])} (runs {runs}"
            f"{'; ' + groups if groups else ''}), {s['passed']}/{s['total']} rows passing; "
            f"static ISA errors {s['isa_errors']}, rocmsim errors {s['sim_errors']}, inline asm "
            f"{s['inline_asm']}, repeat-call check {rep} (finalized {summary['finalized_at']} "
            f"on GPU {summary['gpu']})."
        )
    mech = (summary or {}).get("members", {}).get(member, {}).get("mechanism", "")
    (dst / "README.md").write_text(
        f"# {man['task']}: {member} (run {run_dir.name})\n\n"
        f"{result}\n\n"
        f"## How it works\n\n{mech or '(see solution/solution.py)'}\n\n"
        "## Run it\n\n"
        "In the ROCm dev container (or any environment with the commits in environment.json):\n\n"
        "```bash\npython run_standalone.py --gpu 0\n```\n\n"
        "It prints the per-row correctness and timing and the official geomean, as the harness"
        " does.\n\n"
        f"## Contract\n\n{contract}\n"
    )
    with tarfile.open(out_dir / "deliverable.tar.gz", "w:gz") as tar:
        tar.add(dst, arcname=f"{run_dir.name}-{member}")
    return dst


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run")
    p.add_argument("--member", default=None, help="frontier member (default: the run's best)")
    p.add_argument("--results", type=Path, default=e2e.RESULTS)
    a = p.parse_args(argv)
    run_dir = Path(a.run) if Path(a.run).is_absolute() else e2e.RUNS / a.run
    out_dir = a.results / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = None
    if (out_dir / "summary.json").exists():
        summary = json.loads((out_dir / "summary.json").read_text())
    member = a.member or (summary or {}).get("best")
    if not member:
        _, members = e2e.frontier(run_dir)
        best = [m["name"] for m in members if m.get("global_best")]
        member = best[0] if best else None
    if not member:
        raise SystemExit("no frontier member to package")
    dst = build(run_dir, member, out_dir, summary)
    print(f"deliverable: {dst} (+ {out_dir / 'deliverable.tar.gz'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
