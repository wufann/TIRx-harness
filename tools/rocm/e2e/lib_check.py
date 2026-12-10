"""Check that a candidate computes with its own TIRx kernels only.

  cd <run>/worktree && .venv/bin/python <harness>/tools/rocm/e2e/lib_check.py <workload> <candidate>

The task rules forbid hipBLASLt / rocBLAS, aiter, Composable Kernel, Triton, PyTorch tensor
operators and other runtimes for production computation, but the benchmark only checks
values: a candidate that calls torch.matmul passes it. This check prepares the candidate on
the first and the last workload row, records the TIRx kernels it compiles
(``isacheck.capture_compiles``), then profiles a few timed calls (torch.profiler) and lists
every GPU kernel that is not one of them:

  error    a library kernel (hipBLASLt / rocBLAS ``Cijk_*``, CK, Triton, aiter, ...)
  review   any other foreign kernel or copy / memset (e.g. a torch fill or copy in the
           timed call: allowed only if it is not part of the computation)

and a static scan of the candidate's sources for imports / calls of those libraries.
Prints one JSON line: {"tirx": [...], "foreign": [{"name", "count", "severity"}], "static":
[...], "errors": n, "review": n}.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

LIBRARY = re.compile(
    r"Cijk_|rocblas|hipblas|ck::|ck_tile|device_gemm|triton|aiter|fmoe|flashinfer|"
    r"pa_decode|paged_attention|_ZN2ck|gemm_a4w4|f4gemm|mla_|cutlass",
    re.I,
)
STATIC = [
    (
        re.compile(r"^\s*(import|from)\s+(aiter|triton|flashinfer|hip|hipblaslt|rocblas)\b", re.M),
        "imports a kernel library",
    ),
    (
        re.compile(r"torch\.(matmul|mm|bmm|einsum|addmm|baddbmm|nn\.functional|ops\.)"),
        "calls a PyTorch compute operator",
    ),
    (
        re.compile(r"\bF\.(linear|softmax|scaled_dot_product_attention|rms_norm|layer_norm)\("),
        "calls a PyTorch functional operator",
    ),
    (
        re.compile(r"cpp_extension|load_inline|ctypes\.CDLL|hipModuleLoad|\.hsaco|\.co['\"]"),
        "loads native code",
    ),
]


def kernel_names(asm: str) -> set[str]:
    return set(re.findall(r"^\s*\.amdhsa_kernel\s+(\S+)", asm, re.M))


def static_scan(candidate: Path) -> list[str]:
    found = []
    for path in sorted(candidate.rglob("*.py")):
        text = path.read_text(errors="ignore")
        for pattern, what in STATIC:
            for m in pattern.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                found.append(f"{path.name}:{line}: {what} ({m.group(0).strip()})")
    return found


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    workload, candidate = argv[0], argv[1]
    work = Path.cwd()
    sys.path[:0] = [
        str(work / "evolution" / "benchmark"),
        str(work / "tools" / "rocm" / "analysis"),
    ]
    import adapter  # run worktree's adapter
    import isacheck
    import torch
    from torch.profiler import ProfilerActivity, profile

    key = adapter.workload_key(workload)
    pkg, _, _, mode = adapter.PACKAGED[key]
    bench = adapter.import_benchmark(pkg)
    config = replace(bench.default_config(), shape_mode=mode)
    rows = adapter.select_workloads(bench, config)
    rows = [rows[0]] + ([rows[-1]] if len(rows) > 1 else [])
    solution_dir = adapter.CANDIDATES_ROOT / key
    tirx, counts = set(), {}
    with isacheck.capture_compiles() as captured:
        solution = adapter.load_solution(solution_dir, candidate)
        for row in rows:
            inputs = bench.make_inputs(row, torch.device("cuda"))
            fn, data = bench.tirx_prepare(solution, *inputs)
            bench.tirx_run(fn, data)
            torch.cuda.synchronize()
            for compiled in captured:
                tirx |= kernel_names(isacheck.module_asm(compiled))
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    bench.tirx_run(fn, data)
                torch.cuda.synchronize()
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    counts[e.name] = counts.get(e.name, 0) + 1
    foreign, own = [], 0
    for name, n in sorted(counts.items()):
        if name in tirx or any(name.startswith(k) for k in tirx):
            own += n
            continue
        severity = "error" if LIBRARY.search(name) else "review"
        foreign.append({"name": name[:200], "count": n, "severity": severity})
    if not own:  # the timed calls computed without any of the candidate's own kernels
        foreign.append(
            {"name": "(no TIRx kernel ran in the timed calls)", "count": 0, "severity": "error"}
        )
    static = static_scan(solution_dir / candidate)
    out = {
        "tirx": sorted(tirx),
        "foreign": foreign,
        "static": static,
        "errors": sum(f["severity"] == "error" for f in foreign),
        "review": sum(f["severity"] == "review" for f in foreign) + len(static),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
