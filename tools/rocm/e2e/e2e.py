"""End-to-end optimization runs on ROCm: pick a GPU, self-check a run, finalize it.

Used by ``tools/rocm/devenv/agent_run.sh`` (inside the dev container); runs with any Python 3
(stdlib only) and calls the run's own venv for the official benchmark.

  e2e.py pick-gpu                      first idle GPU (no use, little VRAM)
  e2e.py selfcheck <run_dir>           baseline vs baseline through the official command
  e2e.py finalize <run_dir> [--repeat N] [--compare RUN[:MEMBER]] [--results DIR]

``finalize`` re-measures every frontier member (and the compared candidate, copied into the
run's scratch for the measurement and removed afterwards), collects the static ISA / rocmsim
findings and inline-asm use, summarizes the agent session, archives the run under
``$CW/results/<run>/`` and appends a row to ``$CW/results/index.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

CW = Path(os.environ.get("CW", Path(__file__).resolve().parents[4]))
HARNESS = CW / "TIRx-harness"
RUNS = HARNESS / "kda_flow_runs"
RESULTS = CW / "results"
HOST_HOME = Path(os.environ.get("HOST_HOME", Path.home()))
BENCH_TIMEOUT = 1200
SKIP_LARGE = 50 * 1024 * 1024  # archive: skip files above this size (core dumps, traces)


def log(msg: str) -> None:
    print(f"[e2e {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


# ----------------------------------------------------------------------------- GPUs


def gpu_usage() -> dict[int, tuple[int, int]]:
    """GPU index -> (use %, VRAM %) from rocm-smi."""
    out = subprocess.run(
        ["rocm-smi", "--showuse", "--showmemuse"], capture_output=True, text=True
    ).stdout
    use, mem = {}, {}
    for line in out.splitlines():
        m = re.match(r"GPU\[(\d+)\]\s*:\s*GPU use \(%\):\s*(\d+)", line)
        if m:
            use[int(m.group(1))] = int(m.group(2))
        m = re.match(r"GPU\[(\d+)\]\s*:\s*GPU Memory Allocated \(VRAM%\):\s*(\d+)", line)
        if m:
            mem[int(m.group(1))] = int(m.group(2))
    return {g: (use[g], mem.get(g, 0)) for g in use}


def gpu_set(spec: str | None) -> list[int] | None:
    """``"0-3"`` / ``"4,5,6,7"`` -> GPU indices (None: any)."""
    if not spec:
        return None
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def pick_gpu(exclude=(), allowed: list[int] | None = None) -> int:
    for _ in range(30):
        idle = [
            g
            for g, (u, m) in sorted(gpu_usage().items())
            if u == 0 and m < 5 and g not in exclude and (allowed is None or g in allowed)
        ]
        if idle:
            return idle[-1]  # agents tend to start from GPU 0; measure from the other end
        time.sleep(10)
    raise RuntimeError("no idle GPU for 5 minutes")


# ----------------------------------------------------------------------------- benchmark


def manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def parse_bench(text: str) -> dict:
    """Pass count, official geomean and check findings from one adapter run's output."""
    res = {
        "passed": None,
        "total": None,
        "geomean": None,
        "groups": {},
        "isa_errors": 0,
        "isa_review": 0,
        "sim_errors": 0,
        "sim_review": 0,
        "sim_incomplete": 0,
        "checks_run": False,
    }
    m = re.findall(r"passed:\s*(\d+)/(\d+)", text)
    if m:
        res["passed"], res["total"] = int(m[-1][0]), int(m[-1][1])
    m = re.findall(r"official geomean:\s*([\d.]+)x", text) or re.findall(
        r"geomean speedup:\s*([\d.]+)x", text
    )
    if m:
        res["geomean"] = float(m[-1])
    # per-group geomeans: "  by <axis>:" then "    <value>: geo=1.23x n=4"
    for value, geo in re.findall(r"^\s+(\S+): geo=([\d.]+)x n=\d+", text, re.M):
        res["groups"][value] = float(geo)
    # tasks that score several row sets (e.g. mla: bf16 rows, then fp8 rows) print one
    # "OP: ... Summary" block per set: sum the counts, report each block, overall = geomean
    blocks = re.split(r"^OP: ", text, flags=re.M)[1:]
    if len(blocks) > 1:
        res["groups"], tot, ok, logs = {}, 0, 0, []
        for i, b in enumerate(blocks):
            label = re.search(r"\[0*1/\d+\] \S*?-(bf16|fp16|fp8|fp4|mxfp4|f32)\b", b)
            label = label.group(1) if label else f"set{i + 1}"
            p = re.findall(r"passed:\s*(\d+)/(\d+)", b)
            g = re.findall(r"official geomean:\s*([\d.]+)x", b)
            if p:
                ok, tot = ok + int(p[-1][0]), tot + int(p[-1][1])
            if g:
                res["groups"][label] = float(g[-1])
                logs.append(math.log(float(g[-1])))
        res["passed"], res["total"] = ok, tot
        res["geomean"] = math.exp(sum(logs) / len(logs)) if logs else None
    for e, r in re.findall(r"isacheck: \d+ kernel\(s\), (\d+) error\(s\), (\d+) to review", text):
        res["isa_errors"] += int(e)
        res["isa_review"] += int(r)
    for e, r in re.findall(r"rocmsim: .*?(\d+) error\(s\), (\d+) to review", text):
        res["sim_errors"] += int(e)
        res["sim_review"] += int(r)
    res["sim_incomplete"] = len(re.findall(r"rocmsim: .*INCOMPLETE", text))
    res["checks_run"] = "# Static ISA check" in text
    return res


def bench(run_dir: Path, candidate: str | None, gpu: int, log_path: Path, **env_extra) -> dict:
    """One official benchmark run of ``candidate`` (a path relative to the workload; None =
    the baseline self-comparison)."""
    man = manifest(run_dir)
    work = run_dir / "worktree"
    target = man["workload_dir"] if candidate else man["task"]
    cmd = [man["python"], "evolution/benchmark/adapter.py", target]
    if candidate:
        cmd.append(candidate)
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu), **env_extra)
    try:
        out = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True, timeout=BENCH_TIMEOUT
        )
        text = out.stdout + out.stderr
    except subprocess.TimeoutExpired as exc:
        text = f"TIMEOUT after {BENCH_TIMEOUT}s\n{exc.stdout or ''}"
    with open(log_path, "a") as f:
        f.write(f"\n===== {candidate or 'baseline'} on GPU {gpu} {env_extra or ''} =====\n{text}")
    return parse_bench(text)


def lib_check(run_dir: Path, candidate: str, gpu: int, log_path: Path) -> dict:
    """Foreign (library / torch) GPU kernels in the candidate's timed calls (lib_check.py)."""
    man = manifest(run_dir)
    cmd = [
        man["python"],
        str(Path(__file__).resolve().parent / "lib_check.py"),
        man["workload_dir"],
        candidate,
    ]
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu))
    try:
        out = subprocess.run(
            cmd,
            cwd=run_dir / "worktree",
            env=env,
            capture_output=True,
            text=True,
            timeout=BENCH_TIMEOUT,
        )
        text = out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        text = "TIMEOUT"
    with open(log_path, "a") as f:
        f.write(f"\n===== lib_check {candidate} on GPU {gpu} =====\n{text}")
    for line in reversed(text.splitlines()):
        if line.startswith("{") and '"foreign"' in line:
            return json.loads(line)
    return {
        "failed": text.strip().splitlines()[-1:] or ["no output"],
        "errors": None,
        "review": None,
    }


def selfcheck(run_dir: Path, allowed=None) -> bool:
    gpu = pick_gpu(allowed=allowed)
    res = bench(run_dir, None, gpu, run_dir / "selfcheck.log")
    ok = res["passed"] is not None and res["passed"] == res["total"]
    log(
        f"self-check {run_dir.name}: passed {res['passed']}/{res['total']}, "
        f"geomean {res['geomean']} -> {'ok' if ok else 'FAILED'}"
    )
    return ok


# ----------------------------------------------------------------------------- session


def session_dir(worktree: Path) -> Path:
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR", HOST_HOME / ".claude"))
    return config / "projects" / re.sub(r"[^A-Za-z0-9-]", "-", str(worktree))


def session_stats(run_dir: Path) -> dict:
    """Duration, activity and the agent's last message from the Claude Code transcripts."""
    files = sorted(session_dir(run_dir / "worktree").glob("*.jsonl"), key=os.path.getmtime)
    stats = {
        "sessions": len(files),
        "first": None,
        "last": None,
        "assistant_messages": 0,
        "tool_calls": 0,
        "benchmarks": 0,
        "skills": {},
        "last_text": "",
        "cost_usd": None,
    }
    for path in files:
        for line in open(path):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = d.get("timestamp")
            if ts:
                stats["first"] = stats["first"] or ts
                stats["last"] = ts
            if d.get("type") != "assistant":
                continue
            stats["assistant_messages"] += 1
            for b in d.get("message", {}).get("content", []):
                if b.get("type") == "tool_use":
                    stats["tool_calls"] += 1
                    blob = json.dumps(b.get("input"))
                    if "evolution/benchmark/adapter.py" in blob:
                        stats["benchmarks"] += 1
                    if b.get("name") == "Skill":
                        sk = (b.get("input") or {}).get("skill", "?")
                        stats["skills"][sk] = stats["skills"].get(sk, 0) + 1
                elif b.get("type") == "text" and len(b.get("text", "")) > 80:
                    stats["last_text"] = b["text"]
    stream = run_dir / "agent_stream.jsonl"
    if stream.exists():
        cost = 0.0
        for line in open(stream):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("type") == "result" and d.get("total_cost_usd") is not None:
                cost += d["total_cost_usd"]
        stats["cost_usd"] = round(cost, 2)
    return stats


# ----------------------------------------------------------------------------- finalize


def frontier(run_dir: Path) -> tuple[Path, list[dict]]:
    wl = run_dir / "worktree" / manifest(run_dir)["workload_dir"]
    index = wl / "frontier" / "index.json"
    members = json.loads(index.read_text()).get("members", []) if index.exists() else []
    return wl, members


def resolve_compare(spec: str, workload: str) -> tuple[str, Path] | None:
    """``RUN[:MEMBER]`` -> (label, candidate dir): the run's global best by default, looked up
    in kda_flow_runs/ first and then in results/."""
    run, _, member = spec.partition(":")
    for fr in (
        RUNS / run / "worktree" / "candidates" / workload / "frontier",
        RESULTS / run / "frontier",
    ):
        if not fr.exists():
            continue
        name = member
        if not name:
            idx = fr / "index.json"
            best = (
                [m for m in json.loads(idx.read_text()).get("members", []) if m.get("global_best")]
                if idx.exists()
                else []
            )
            name = best[0]["name"] if best else ""
        if name and (fr / name / "solution.py").exists():
            return f"{run}:{name}", fr / name
    return None


def inline_asm_count(candidate: Path) -> int:
    return sum(
        len(re.findall(r"amdgcn\.asm\(", p.read_text(errors="ignore")))
        for p in candidate.rglob("*.py")
    )


def copy_tree(src: Path, dst: Path) -> None:
    for path in src.rglob("*"):
        if path.is_dir() or "__pycache__" in path.parts or path.name.startswith("gpucore"):
            continue
        if path.stat().st_size > SKIP_LARGE:
            continue
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)


def summarize(m: list[dict]) -> dict:
    gms = [r["geomean"] for r in m if r["geomean"] is not None]
    last = m[-1] if m else {}
    groups = {}
    for r in m:
        for k, v in r.get("groups", {}).items():
            groups.setdefault(k, []).append(v)
    return {
        "geomean_runs": gms,
        "geomean_median": statistics.median(gms) if gms else None,
        "groups_median": {k: statistics.median(v) for k, v in groups.items()},
        "passed": last.get("passed"),
        "total": last.get("total"),
        "all_passed": all(r["passed"] is not None and r["passed"] == r["total"] for r in m),
        "isa_errors": max((r["isa_errors"] for r in m), default=0),
        "sim_errors": max((r["sim_errors"] for r in m), default=0),
        "sim_incomplete": max((r["sim_incomplete"] for r in m), default=0),
    }


def finalize(run_dir: Path, repeat: int, compare: str | None, results: Path, allowed=None) -> dict:
    man = manifest(run_dir)
    out_dir = results / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    measure_log = out_dir / "measure.log"
    wl, members = frontier(run_dir)
    gpu = pick_gpu(allowed=allowed)
    log(f"finalize {run_dir.name}: {len(members)} frontier member(s), GPU {gpu}, x{repeat}")
    summary = {
        "run": run_dir.name,
        "task": man["task"],
        "commit": man.get("pinned_commit"),
        "started_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "gpu": gpu,
        "members": {},
        "compare": None,
        "prior": (run_dir / "prior.txt").read_text().strip()
        if (run_dir / "prior.txt").exists()
        else "",
    }
    cands = [(m["name"], f"frontier/{m['name']}", wl / "frontier" / m["name"], m) for m in members]
    tmp = None
    if compare:
        found = resolve_compare(compare, man["workload_dir"].split("/")[-1])
        if found is None:
            log(f"compare target {compare} not found")
        else:
            label, src = found
            tmp = wl / "scratch" / "zz_e2e_compare"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("__pycache__", "gpucore*"))
            cands.append((label, "scratch/zz_e2e_compare", tmp, None))
    try:
        # interleave the candidates round by round so drift hits all of them alike
        runs = {name: [] for name, *_ in cands}
        for i in range(repeat):
            for name, rel, _, _ in cands:
                r = bench(run_dir, rel, gpu, measure_log)
                runs[name].append(r)
                log(f"  {name} #{i + 1}: passed {r['passed']}/{r['total']} geomean {r['geomean']}")
        for name, rel, path, meta in cands:
            s = summarize(runs[name])
            s["inline_asm"] = inline_asm_count(path)
            s["lib"] = lib_check(run_dir, rel, gpu, measure_log)
            log(
                f"  {name} library check: {s['lib'].get('errors')} error(s), "
                f"{s['lib'].get('review')} to review"
            )
            if meta is None:
                summary["compare"] = {"name": name, **s}
            else:
                s["global_best"] = bool(meta.get("global_best"))
                s["mechanism"] = meta.get("mechanism", "")
                summary["members"][name] = s
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    summary["session"] = session_stats(run_dir)
    best = max(
        summary["members"].items(),
        # a candidate computing with library kernels cannot be the best
        key=lambda kv: (
            kv[1]["all_passed"] and not (kv[1].get("lib") or {}).get("errors"),
            kv[1]["geomean_median"] or 0,
        ),
        default=None,
    )
    summary["best"] = best[0] if best else None
    if best:
        # consecutive calls on one prepared instance must give bit-identical outputs: catches
        # scratch state not reset between calls (tickets, workspaces) and late races
        r = bench(
            run_dir, f"frontier/{best[0]}", gpu, measure_log, BENCH_REQUIRE_REPEATABLE_OUTPUTS="1"
        )
        best[1]["repeatable"] = r["passed"] is not None and r["passed"] == r["total"]
        log(f"  {best[0]} repeat-call check: {'ok' if best[1]['repeatable'] else 'FAILED'}")
    summary["finalized_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    archive(run_dir, out_dir)
    if summary["best"]:
        try:
            import package  # sibling module (it imports this one)

            package.build(run_dir, summary["best"], out_dir, summary)
            summary["deliverable"] = str(out_dir / "deliverable.tar.gz")
        except (Exception, SystemExit) as exc:  # packaging must not lose the summary
            log(f"packaging failed: {exc}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(render(summary))
    append_index(results, summary)
    log(f"archived to {out_dir}")
    return summary


def archive(run_dir: Path, out_dir: Path) -> None:
    work = run_dir / "worktree"
    wl = work / manifest(run_dir)["workload_dir"]
    for name in (
        "PROMPT.md",
        "manifest.json",
        "agent_clock.json",
        "agent_stream.jsonl",
        "agent_stderr.log",
        "selfcheck.log",
        "agent_run.log",
        "goal.txt",
        "prior.txt",
    ):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, out_dir / name)
    for sub in ("frontier", "scratch"):
        if (wl / sub).exists():
            copy_tree(wl / sub, out_dir / sub)
    git = subprocess.run(
        ["git", "log", "--format=%h %ad %s", "--date=iso"], cwd=work, capture_output=True, text=True
    ).stdout
    (out_dir / "git_log.txt").write_text(git)
    sess = session_dir(work)
    if sess.exists():
        copy_tree(sess, out_dir / "session")


def group_key(item):
    """Sort group labels numerically when they are numbers (T = 1, 8, ..., 32768)."""
    k = item[0]
    return (0, float(k), "") if re.fullmatch(r"-?\d+(\.\d+)?", k) else (1, 0.0, k)


def fmt(x, spec=".4f"):
    return "-" if x is None else format(x, spec)


def render(s: dict) -> str:
    ss = s["session"]
    lines = [
        f"# Run {s['run']} ({s['task']})",
        "",
        f"Finalized {s['finalized_at']} (measured from {s.get('started_at', '?')}), "
        f"harness {str(s['commit'])[:9]}, GPU {s['gpu']}.",
        "",
        f"Built on earlier runs: {s.get('prior') or 'none (from scratch)'}.",
        "",
        "| candidate | geomean (median) | runs | passed | ISA errors | rocmsim errors "
        "| inline asm | foreign kernels |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = list(s["members"].items())
    if s["compare"]:
        rows.append((s["compare"]["name"] + " (compare)", s["compare"]))
    for name, m in rows:
        tag = " **best**" if name == s["best"] else ""
        if m.get("groups_median"):
            tag += " (" + ", ".join(
                f"{k}: {v:.4f}" for k, v in sorted(m["groups_median"].items(), key=group_key)
            )
            tag += ")"
        runs = " / ".join(fmt(g) for g in m["geomean_runs"])
        lines.append(
            f"| {name}{tag} | {fmt(m['geomean_median'])} | {runs} | "
            f"{m['passed']}/{m['total']} | {m['isa_errors']} | {m['sim_errors']}"
            f"{' (+incomplete)' if m['sim_incomplete'] else ''} | {m['inline_asm']} | "
            f"{lib_cell(m.get('lib'))} |"
        )
    lines += [
        "",
        "## Agent session",
        "",
        f"- {ss['first']} -> {ss['last']}, {ss['sessions']} session file(s)",
        f"- {ss['assistant_messages']} assistant messages, {ss['tool_calls']} tool calls, "
        f"{ss['benchmarks']} official benchmarks, skills {ss['skills'] or 'none'}",
        f"- cost: {ss['cost_usd'] if ss['cost_usd'] is not None else 'n/a'} USD",
        "",
        f"Repeat-call check of the best candidate: {repeat_status(s)}.",
        "",
        "Foreign kernels / library use in the timed calls (lib_check):",
        "",
        *(lib_details(s) or ["- none: every kernel in the timed calls is the candidate's own"]),
        "",
        f"Deliverable: {s.get('deliverable') or 'none'} (run_standalone.py re-runs it outside "
        "the harness).",
        "",
        "Last message:",
        "",
        "> " + ss["last_text"].strip().replace("\n", "\n> ")[:3000],
        "",
    ]
    for name, m in s["members"].items():
        if m.get("mechanism"):
            lines += [f"**{name}**: {m['mechanism'][:1500]}", ""]
    return "\n".join(lines)


def lib_cell(lib: dict | None) -> str:
    if not lib:
        return "not run"
    if lib.get("errors") is None:
        return "check failed"
    return (
        "none"
        if not (lib["errors"] or lib["review"])
        else (f"{lib['errors']} error / {lib['review']} review")
    )


def lib_details(s: dict) -> list[str]:
    out = []
    for name, m in list(s["members"].items()) + (
        [(s["compare"]["name"], s["compare"])] if s.get("compare") else []
    ):
        lib = m.get("lib") or {}
        items = [f"{f['severity']}: {f['name']} x{f['count']}" for f in lib.get("foreign", [])]
        items += [f"static: {x}" for x in lib.get("static", [])]
        items += [f"check failed: {x}" for x in lib.get("failed", [])]
        if items:
            out += [f"- {name}:"] + [f"  - {x}" for x in items[:12]]
    return out


def repeat_status(s: dict) -> str:
    flag = (s["members"].get(s["best"]) or {}).get("repeatable") if s["best"] else None
    return {True: "ok", False: "FAILED", None: "not run"}[flag]


def append_index(results: Path, s: dict) -> None:
    index = results / "index.md"
    if not index.exists():
        index.write_text(
            "| run | task | finalized | best | geomean | passed | checks | vs compare |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        )
    b = s["members"].get(s["best"]) if s["best"] else None
    comp = s["compare"]
    vs = f"{comp['name']} {fmt(comp['geomean_median'])}" if comp else "-"
    checks = (
        "-"
        if b is None
        else (
            "clean"
            if not (b["isa_errors"] or b["sim_errors"] or b["inline_asm"])
            else f"isa {b['isa_errors']} / sim {b['sim_errors']} / asm {b['inline_asm']}"
        )
    )
    if b is not None and b.get("repeatable") is False:
        checks += ", NOT repeatable"
    lib = (b or {}).get("lib") or {}
    if lib.get("errors"):
        checks += ", LIBRARY KERNELS"
    elif lib.get("review"):
        checks += f", {lib['review']} foreign to review"
    with open(index, "a") as f:
        f.write(
            f"| {s['run']} | {s['task']} | {s['finalized_at']} | {s['best'] or '-'} | "
            f"{fmt(b['geomean_median']) if b else '-'} | "
            f"{(str(b['passed']) + '/' + str(b['total'])) if b else '-'} | {checks} | {vs} |\n"
        )


# ----------------------------------------------------------------------------- CLI


# ----------------------------------------------------------------------------- prior runs

PRIOR_FIELD_CHARS = 1500  # per free-text field of a frontier entry in PRIOR.md


def _agent_score(member: dict):
    for key in ("official_geomean_median", "official_geomean", "speedup", "aggregate_speedup"):
        v = member.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def prior_runs(task: str, exclude: str, only: list[str] | None = None) -> list[dict]:
    """Earlier runs of ``task`` with a frontier: finalized ones from results/ (re-measured
    scores) and others from kda_flow_runs/ (agent-reported scores), best first."""
    found = {}
    for summ in sorted(RESULTS.glob("*/summary.json")):
        s = json.loads(summ.read_text())
        run = summ.parent.name
        fr = summ.parent / "frontier"
        if s.get("task") != task or run == exclude or not (fr / "index.json").exists():
            continue
        best = s["members"].get(s.get("best") or "", {})
        found[run] = {
            "run": run,
            "frontier": fr,
            "score": best.get("geomean_median"),
            "groups": best.get("groups_median", {}),
            "remeasured": True,
            "when": s.get("finalized_at", ""),
            "summary": s,
        }
    for man in sorted(RUNS.glob("*/manifest.json")):
        run = man.parent.name
        if run in found or run == exclude:
            continue
        try:
            m = json.loads(man.read_text())
        except json.JSONDecodeError:
            continue
        fr = man.parent / "worktree" / m.get("workload_dir", "") / "frontier"
        if m.get("task") != task or not (fr / "index.json").exists():
            continue
        members = json.loads((fr / "index.json").read_text()).get("members", [])
        best = [x for x in members if x.get("global_best")] or members[:1]
        found[run] = {
            "run": run,
            "frontier": fr,
            "score": _agent_score(best[0]) if best else None,
            "groups": {},
            "remeasured": False,
            "when": time.strftime("%Y-%m-%d", time.gmtime(man.stat().st_mtime)),
            "summary": None,
        }
    runs = [r for r in found.values() if only is None or r["run"] in only]
    return sorted(runs, key=lambda r: (r["score"] is None, -(r["score"] or 0)))


def _clip(v) -> str:
    text = v if isinstance(v, str) else json.dumps(v)
    return text if len(text) <= PRIOR_FIELD_CHARS else text[:PRIOR_FIELD_CHARS] + " [...]"


def _best_member(frontier: Path) -> str | None:
    members = json.loads((frontier / "index.json").read_text()).get("members", [])
    names = [m.get("name") for m in members if m.get("global_best")] + [
        m.get("name") for m in members
    ]
    return next((n for n in names if n and (frontier / n / "solution.py").exists()), None)


def write_prior(
    run_dir: Path, spec: str = "auto", k: int = 3, measure: bool = True, allowed=None
) -> dict:
    """Copy earlier runs' frontiers into <workload>/prior/ and write PRIOR.md there.

    With ``measure`` (default) each earlier run's best member is first benchmarked once under
    this run's harness (agent-reported numbers of old runs use other baselines / timers); runs
    are ranked by that, failing ones dropped, and the best ``k`` kept.
    Returns {"note": sentence for the goal, "compare": RUN:MEMBER of the best prior, "runs": [...]}
    (empty when there is nothing to carry over or ``spec`` is "none")."""
    if spec == "none":
        return {}
    man = manifest(run_dir)
    only = None if spec == "auto" else [x for x in spec.split(",") if x]
    runs = prior_runs(man["task"], run_dir.name, only)
    if not runs:
        return {}
    wl = run_dir / "worktree" / man["workload_dir"]
    prior = wl / "prior"
    shutil.rmtree(prior, ignore_errors=True)
    if measure:
        gpu = pick_gpu(allowed=allowed)
        kept = []
        for r in runs:
            name = _best_member(r["frontier"])
            if name is None:
                continue
            dst = prior / r["run"] / name
            copy_tree(r["frontier"] / name, dst)
            res = bench(run_dir, f"prior/{r['run']}/{name}", gpu, run_dir / "prior_measure.log")
            ok = res["passed"] is not None and res["passed"] == res["total"]
            log(
                f"  prior {r['run']}:{name}: passed {res['passed']}/{res['total']} "
                f"geomean {res['geomean']}"
            )
            shutil.rmtree(prior / r["run"], ignore_errors=True)
            if ok and res["geomean"]:
                r.update(
                    score=res["geomean"],
                    groups=res["groups"],
                    remeasured=True,
                    when=r["when"] + ", measured now",
                )
                kept.append(r)
        runs = kept
    runs = sorted(runs, key=lambda r: (r["score"] is None, -(r["score"] or 0)))[:k]
    if not runs:
        return {}
    lines = [
        f"# Earlier runs of {man['task']}",
        "",
        "Frontiers of earlier optimization runs of this same task, best first. Each run's",
        "frontier members are copied next to this file (`prior/<run>/<member>/`, with the run's",
        "`index.json`); treat them as read-only references: copy one into `scratch/` to build",
        "on it. They are scored by the same benchmark: run one with",
        f"`... adapter.py {man['workload_dir']} prior/<run>/<member>`.",
        "",
        "Start from the strongest of them rather than from scratch, do not re-try the dead ends",
        "they document unless you have a new reason, and say in your frontier entries which",
        "prior member each of yours builds on.",
        "",
    ]
    compare = None
    for r in runs:
        dst = prior / r["run"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["frontier"] / "index.json", dst / "index.json")
        index = json.loads((r["frontier"] / "index.json").read_text())
        how = (
            "measured under this run's harness"
            if measure
            else "re-measured by finalize"
            if r["remeasured"]
            else "reported by the agent"
        )
        score = "?" if r["score"] is None else f"{r['score']:.4f}x"
        groups = ", ".join(f"{g} {v:.4f}" for g, v in sorted(r["groups"].items(), key=group_key))
        lines += [
            f"## {r['run']} ({r['when']}): best {score} ({how}{'; ' + groups if groups else ''})",
            "",
        ]
        for key, val in index.items():
            if key not in ("members", "workload", "metric"):
                lines += [f"- {key}: {_clip(val)}"]
        for m in index.get("members", []):
            name = m.get("name", "?")
            if (r["frontier"] / name / "solution.py").exists():
                copy_tree(r["frontier"] / name, dst / name)
            tag = " **(global best)**" if m.get("global_best") else ""
            lines += ["", f"### {name}{tag}", ""]
            for key, val in m.items():
                if key in ("name", "path", "global_best"):
                    continue
                lines.append(f"- {key}: {_clip(val)}")
            if m.get("global_best") and compare is None:
                compare = f"{r['run']}:{name}"
        lines.append("")
    (prior / "PRIOR.md").write_text("\n".join(lines))
    best = runs[0]
    note = (
        f"Earlier runs of this task left their frontiers in {man['workload_dir']}/prior/ "
        f"(summary in prior/PRIOR.md; best so far {best['run']} at "
        f"{'?' if best['score'] is None else format(best['score'], '.4f')}x): start from the "
        "strongest of them instead of from scratch and keep improving past it."
    )
    return {"note": note, "compare": compare, "runs": [r["run"] for r in runs]}


# ----------------------------------------------------------------------------- status


def run_status(run_dir: Path) -> dict:
    """State of an e2e run from its agent_run.log, frontier history and results."""
    text = (run_dir / "agent_run.log").read_text(errors="ignore")
    st = {
        "run": run_dir.name,
        "task": "",
        "state": "starting",
        "deadline": "",
        "resumes": 0,
        "last_commit": "",
        "result": "",
    }
    with_manifest = run_dir / "manifest.json"
    if with_manifest.exists():
        st["task"] = json.loads(with_manifest.read_text()).get("task", "")
    m = re.search(r"deadline (\d\d:\d\d) UTC", text)
    st["deadline"] = m.group(1) if m else ""
    st["resumes"] = len(re.findall(r": resume \d+/\d+", text))
    if "finished; summary" in text:
        st["state"] = "done"
    elif "stopped by user" in text:
        st["state"] = "paused"
    elif "self-check failed" in text or "init failed" in text:
        st["state"] = "failed"
    elif "finalize " in text:
        st["state"] = "finalizing"
    elif "agent start" in text:
        st["state"] = "running"
    work = run_dir / "worktree"
    if work.exists():
        out = subprocess.run(
            ["git", "log", "-1", "--format=%ad %s", "--date=format:%H:%M"],
            cwd=work,
            capture_output=True,
            text=True,
        ).stdout.strip()
        st["last_commit"] = out
    summ = RESULTS / run_dir.name / "summary.json"
    if summ.exists():
        s = json.loads(summ.read_text())
        b = s["members"].get(s.get("best") or "")
        if b:
            st["result"] = f"{s['best']} {fmt(b['geomean_median'])}"
    return st


def status(show_all: bool) -> None:
    rows = [
        run_status(p.parent)
        for p in sorted(RUNS.glob("*/agent_run.log"), key=lambda p: p.stat().st_mtime)
    ]
    if not show_all:
        rows = [r for r in rows if r["state"] in ("starting", "running", "finalizing")] or rows[-5:]
    print(f"{time.strftime('%H:%M', time.gmtime())} UTC")
    for r in rows:
        print(
            f"{r['run']:18s} {r['state']:10s} deadline {r['deadline'] or '-':5s} "
            f"resumes {r['resumes']}  {r['task'][:30]:30s}  {r['result'] or r['last_commit'][:90]}"
        )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("pick-gpu")
    pg.add_argument("--gpus", default=None)
    sc = sub.add_parser("selfcheck")
    sc.add_argument("run_dir", type=Path)
    fz = sub.add_parser("finalize")
    fz.add_argument("run_dir", type=Path)
    fz.add_argument("--repeat", type=int, default=2)
    fz.add_argument("--compare", default=None, help="RUN[:MEMBER] to measure side by side")
    fz.add_argument("--results", type=Path, default=RESULTS)
    for sp in (sc, fz):
        sp.add_argument("--gpus", default=None, help="GPU indices to use, e.g. 0-3 or 4,5")
    stp = sub.add_parser("status", help="state of the e2e runs (active ones by default)")
    stp.add_argument("--all", action="store_true")
    pr = sub.add_parser("prior", help="carry earlier runs' frontiers into a run")
    pr.add_argument("run_dir", type=Path)
    pr.add_argument("--from", dest="source", default="auto", help="auto | none | RUN[,RUN]")
    pr.add_argument("--k", type=int, default=3, help="at most this many earlier runs")
    pr.add_argument("--no-measure", action="store_true", help="rank by recorded scores")
    pr.add_argument("--gpus", default=None)
    a = p.parse_args(argv)
    if a.cmd == "status":
        status(a.all)
        return 0
    if a.cmd == "pick-gpu":
        print(pick_gpu(allowed=gpu_set(a.gpus)))
        return 0
    run_dir = a.run_dir if a.run_dir.is_absolute() or a.run_dir.exists() else RUNS / a.run_dir
    if a.cmd == "prior":
        res = write_prior(run_dir, a.source, a.k, not a.no_measure, gpu_set(a.gpus))
        print(f"NOTE: {res.get('note', '')}")
        print(f"COMPARE: {res.get('compare') or ''}")
        print(f"RUNS: {','.join(res.get('runs', []))}")
        return 0
    if a.cmd == "selfcheck":
        return 0 if selfcheck(run_dir, gpu_set(a.gpus)) else 1
    finalize(run_dir, a.repeat, a.compare, a.results, gpu_set(a.gpus))
    return 0


if __name__ == "__main__":
    sys.exit(main())
