"""tools/rocm/e2e: parsing the official benchmark output and summarizing a run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/rocm/e2e"))
import e2e

OUTPUT = """
  speedup:  1.0035x
  passed: 12/12
  official geomean: 1.0219x (n=12)

# Static ISA check (does not change the score; ...)
isacheck: 3 kernel(s), 2 error(s), 1 to review
      2 x [error] hazard: MFMA result read before it is written back (inline asm)

# rocmsim check (does not change the score; ...)
rocmsim: 1 launch(es) [('gemm_kernel', (16, 16, 1), (512, 1, 1), [(0, 0, 0)])], no findings
rocmsim: 1 launch(es) [('k', (1, 1, 1), (64, 1, 1), [(0, 0, 0)])], INCOMPLETE: op; 1 error(s), 0 to review
"""


def test_parse_bench():
    r = e2e.parse_bench(OUTPUT)
    assert (r["passed"], r["total"], r["geomean"]) == (12, 12, 1.0219)
    assert (r["isa_errors"], r["isa_review"]) == (2, 1)
    assert (r["sim_errors"], r["sim_incomplete"], r["checks_run"]) == (1, 1, True)
    assert e2e.parse_bench("TIMEOUT after 1200s")["passed"] is None


def test_groups_and_gpu_sets():
    text = "  geomean speedup: 1.20x\n  by dtype:\n    bf16: geo=1.4600x n=48\n    fp8: geo=1.5000x n=46\n"
    r = e2e.parse_bench(text)
    assert r["geomean"] == 1.2 and r["groups"] == {"bf16": 1.46, "fp8": 1.5}
    assert e2e.summarize([r, r])["groups_median"] == {"bf16": 1.46, "fp8": 1.5}
    assert e2e.gpu_set("0-3") == [0, 1, 2, 3] and e2e.gpu_set("4,6-7") == [4, 6, 7]
    assert e2e.gpu_set(None) is None


MULTI = """OP: mla
workloads: 2
[001/002] official:mla-decode-h8-bf16-hnd axes={}
Summary
  passed: 2/2
  official geomean: 1.4000x (n=2)
  by num_heads:
    8: geo=1.4000x n=2
OP: mla
workloads: 1
[001/001] official:mla-decode-h8-fp8-hnd axes={}
Summary
  passed: 0/1
  official geomean: 1.6000x (n=1)
"""


def test_multi_block_output():
    r = e2e.parse_bench(MULTI)
    assert (r["passed"], r["total"]) == (2, 3)
    assert r["groups"] == {"bf16": 1.4, "fp8": 1.6}
    assert abs(r["geomean"] - (1.4 * 1.6) ** 0.5) < 1e-9


def test_summary_and_render(tmp_path):
    runs = [
        e2e.parse_bench(OUTPUT.replace("1.0219", "1.0200")),
        e2e.parse_bench(OUTPUT.replace("1.0219", "1.0300")),
    ]
    s = e2e.summarize(runs)
    assert abs(s["geomean_median"] - 1.025) < 1e-9 and s["all_passed"]
    summary = {
        "run": "r1",
        "task": "t",
        "commit": "abc",
        "finalized_at": "now",
        "gpu": 7,
        "members": {"m": {**s, "inline_asm": 0, "global_best": True, "mechanism": "x"}},
        "compare": None,
        "best": "m",
        "session": {
            "sessions": 1,
            "first": "a",
            "last": "b",
            "assistant_messages": 3,
            "tool_calls": 2,
            "benchmarks": 1,
            "skills": {},
            "last_text": "done",
            "cost_usd": None,
        },
    }
    md = e2e.render(summary)
    assert "| m **best** | 1.0250 |" in md
    e2e.append_index(tmp_path, summary)
    e2e.append_index(tmp_path, summary)
    rows = (tmp_path / "index.md").read_text().splitlines()
    assert len(rows) == 4 and "isa 2 / sim 1 / asm 0" in rows[-1]


def test_new_task_scaffold(tmp_path, monkeypatch):
    import new_task

    spec_path = Path(__file__).resolve().parents[2] / "tools/rocm/e2e/task_specs"
    s = new_task.load_spec(spec_path / "rmsnorm_qwen38_mi355x.py")
    monkeypatch.setattr(new_task, "TASKS", tmp_path / "tasks")
    monkeypatch.setattr(new_task, "DECLS", tmp_path)
    adapter = tmp_path / "adapter.py"
    adapter.write_text('PACKAGED = {\n    "x": ("x", 1, 1, "all"),\n}\n')
    monkeypatch.setattr(new_task, "ADAPTER", adapter)
    pkg = new_task.write_package(s, force=False)
    assert {p.name for p in pkg.iterdir()} == {
        "__init__.py",
        "benchmark.py",
        "baseline.py",
        "definition.json",
        "workload.jsonl",
    }
    rows = (pkg / "workload.jsonl").read_text().splitlines()
    assert len(rows) == len(s["WORKLOADS"]) and '"uuid":"t1-h5120"' in rows[0]
    compile((pkg / "benchmark.py").read_text(), "benchmark.py", "exec")
    compile((pkg / "baseline.py").read_text(), "baseline.py", "exec")
    decl = new_task.write_declaration(s).read_text()
    assert "platform: rocm" in decl and "setup(data, T, H)" in decl
    assert new_task.register(s) and not new_task.register(s)
    assert '"rmsnorm_qwen38_mi355x": ("rmsnorm_qwen38", 10, 50, "all"),' in adapter.read_text()


def test_prior_runs_carried_over(tmp_path, monkeypatch):
    import json

    results, runs = tmp_path / "results", tmp_path / "runs"
    monkeypatch.setattr(e2e, "RESULTS", results)
    monkeypatch.setattr(e2e, "RUNS", runs)
    # a finalized earlier run (re-measured) and an unfinalized one (agent-reported)
    fr = results / "old1" / "frontier"
    (fr / "m1").mkdir(parents=True)
    (fr / "m1" / "solution.py").write_text("def setup(data, **axes): pass\n")
    (fr / "index.json").write_text(
        json.dumps(
            {
                "members": [{"name": "m1", "global_best": True, "mechanism": "row in registers"}],
                "notes": "tried LDS staging: slower",
            }
        )
    )
    (results / "old1" / "summary.json").write_text(
        json.dumps(
            {
                "task": "t",
                "best": "m1",
                "finalized_at": "d1",
                "members": {"m1": {"geomean_median": 1.5, "groups_median": {}}},
            }
        )
    )
    old2 = runs / "old2"
    fr2 = old2 / "worktree" / "candidates" / "t" / "frontier"
    (fr2 / "m2").mkdir(parents=True)
    (fr2 / "m2" / "solution.py").write_text("x = 1\n")
    (fr2 / "index.json").write_text(
        json.dumps({"members": [{"name": "m2", "global_best": True, "speedup": 1.2}]})
    )
    (old2 / "manifest.json").write_text(json.dumps({"task": "t", "workload_dir": "candidates/t"}))
    new = runs / "new"
    (new / "worktree" / "candidates" / "t").mkdir(parents=True)
    (new / "manifest.json").write_text(json.dumps({"task": "t", "workload_dir": "candidates/t"}))

    res = e2e.write_prior(new, measure=False)
    assert res["runs"] == ["old1", "old2"] and res["compare"] == "old1:m1"
    prior = new / "worktree" / "candidates" / "t" / "prior"
    assert (prior / "old1" / "m1" / "solution.py").exists()
    assert (prior / "old2" / "index.json").exists()
    text = (prior / "PRIOR.md").read_text()
    assert "1.5000x (re-measured by finalize" in text and "1.2000x (reported by the agent" in text
    assert "tried LDS staging: slower" in text and "row in registers" in text
    assert e2e.write_prior(new, "none", measure=False) == {}
    assert e2e.write_prior(new, "old2", measure=False)["runs"] == ["old2"]
