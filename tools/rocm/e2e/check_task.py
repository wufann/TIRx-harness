"""Validate a (new) ROCm task before running agents on it.

  python tools/rocm/e2e/check_task.py <task> [--gpu N]

Runs, through the official adapter in this checkout:
  baseline    the baseline against itself: every row must pass
  reference   a candidate that calls the reference: must pass (the contract is satisfiable)
  zeros       writes zeros: must fail
  stale       computes once in setup and only copies afterwards: must fail (inputs ignored)
  noise       the reference plus 20 x (atol + rtol |y|): must fail (tolerances are tight)
Temporary candidates live in candidates/<task>/zz_check_*/ and are removed afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e  # noqa: E402

CANDIDATE = """\
import torch
from flashinfer_bench_evolve.tasks.{pkg}.baseline import run
from flashinfer_bench_evolve.tasks.{pkg}.benchmark import ATOL, INPUTS, OUTPUTS, RTOL

MODE = "{mode}"


def _outputs(data):
    res = run(*[data[k] for k in INPUTS])
    return res if isinstance(res, (tuple, list)) else (res,)


def setup(data, **axes):
    frozen = [r.clone() for r in _outputs(data)]

    def call():
        if MODE == "zeros":
            for k in OUTPUTS:
                data[k].zero_()
            return
        res = frozen if MODE == "stale" else _outputs(data)
        for k, r in zip(OUTPUTS, res):
            if MODE == "noise":
                r = r.float() + 20 * (ATOL + RTOL * r.float().abs())
            data[k].copy_(r)

    return call
"""

EXPECT = {"reference": True, "zeros": False, "stale": False, "noise": False}


def package_of(task: str) -> str:
    text = (HARNESS / "evolution" / "benchmark" / "adapter.py").read_text()
    m = re.search(rf'"{re.escape(task)}": \("(\w+)"', text)
    if not m:
        raise SystemExit(f"{task} is not registered in adapter.PACKAGED")
    return m.group(1)


def adapter(task: str, version: str | None, gpu: int) -> tuple[dict, str]:
    cmd = [sys.executable, "evolution/benchmark/adapter.py", task, version or "baseline"]
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu))
    out = subprocess.run(cmd, cwd=HARNESS, env=env, capture_output=True, text=True, timeout=1800)
    text = out.stdout + out.stderr
    return e2e.parse_bench(text), text


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("task")
    p.add_argument("--gpu", type=int, default=None)
    a = p.parse_args(argv)
    pkg = package_of(a.task)
    gpu = a.gpu if a.gpu is not None else e2e.pick_gpu()
    wl = HARNESS / "candidates" / a.task
    results, ok = {}, True
    r, text = adapter(a.task, None, gpu)
    base_ok = r["passed"] is not None and r["passed"] == r["total"]
    results["baseline"] = (r, base_ok, True)
    try:
        for mode, expect in EXPECT.items():
            d = wl / f"zz_check_{mode}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "solution.py").write_text(CANDIDATE.format(pkg=pkg, mode=mode))
            r, text = adapter(a.task, f"zz_check_{mode}", gpu)
            passed = r["passed"] is not None and r["passed"] == r["total"] and r["total"] > 0
            results[mode] = (r, passed, expect)
    finally:
        for d in wl.glob("zz_check_*"):
            shutil.rmtree(d, ignore_errors=True)
        if wl.exists() and not any(wl.iterdir()):
            wl.rmdir()
            if not any(wl.parent.iterdir()):
                wl.parent.rmdir()
    print(f"check_task {a.task} (package {pkg}, GPU {gpu})")
    for mode, (r, passed, expect) in results.items():
        good = passed == expect
        ok &= good
        print(
            f"  {mode:9s} passed {r['passed']}/{r['total']} geomean {r['geomean']}"
            f"  expected {'pass' if expect else 'fail'}: {'ok' if good else 'WRONG'}"
        )
    print("task OK" if ok else "task NOT OK: fix the benchmark before running agents")
    print(
        json.dumps(
            {m: {"passed": r["passed"], "total": r["total"]} for m, (r, _, _) in results.items()}
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
