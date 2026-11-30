"""The run-clock hook: elapsed wall-clock notes and the one-time check at stop."""

import json
import subprocess
import sys

from evolution.preparation import claude
from evolution.preparation.guards import (
    RUN_CLOCK_FILE_NAME,
    RUN_CLOCK_HOOK_NAME,
    _write_run_clock_hook,
)

BENCH = "cd /w && python evolution/benchmark/adapter.py candidates/x frontier/a"


def _hook(tmp_path):
    hooks = tmp_path / "run" / "worktree" / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    _write_run_clock_hook(hooks)
    return hooks / RUN_CLOCK_HOOK_NAME


def _call(hook, payload):
    out = subprocess.run(
        [sys.executable, str(hook)], input=json.dumps(payload), capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout) if out.stdout.strip() else None


def _bash(command):
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }


def test_notes_after_benchmarks_and_periodically(tmp_path):
    hook = _hook(tmp_path)
    first = _call(hook, _bash("ls"))  # the first call starts the clock and reports it
    context = first["hookSpecificOutput"]["additionalContext"]
    assert (
        context.startswith("[harness clock] run started ")
        and "elapsed wall-clock time 0h00m" in context
    )
    assert (tmp_path / "run" / RUN_CLOCK_FILE_NAME).is_file()
    assert _call(hook, _bash("ls")) is None  # within the 15-minute interval
    assert "[harness clock]" in _call(hook, _bash(BENCH))["hookSpecificOutput"]["additionalContext"]

    clock = tmp_path / "run" / RUN_CLOCK_FILE_NAME
    state = json.loads(clock.read_text())
    state["start"] -= 26 * 60
    state["last_note"] -= 16 * 60
    clock.write_text(json.dumps(state))
    context = _call(hook, _bash("ls"))["hookSpecificOutput"]["additionalContext"]
    assert "elapsed wall-clock time 0h26m" in context


def test_stop_is_checked_once_after_benchmark_work(tmp_path):
    hook = _hook(tmp_path)
    stop = {"hook_event_name": "Stop", "stop_hook_active": False}
    assert _call(hook, stop) is None  # no benchmark yet: a plain conversational stop
    _call(hook, _bash(BENCH))
    blocked = _call(hook, stop)
    assert blocked["decision"] == "block" and "[harness clock]" in blocked["reason"]
    assert _call(hook, {"hook_event_name": "Stop", "stop_hook_active": True}) is None
    assert _call(hook, stop) is None  # no new benchmark since the last check


def test_claude_settings_register_the_clock(tmp_path):
    claude._write_claude_settings(tmp_path, include_banned_paths_hook=False)
    claude._write_claude_settings(tmp_path, include_banned_paths_hook=False)  # idempotent
    hooks = json.loads((tmp_path / claude.CLAUDE_SETTINGS).read_text())["hooks"]
    command = claude._hook_command(RUN_CLOCK_HOOK_NAME)
    for event, matcher in (("PostToolUse", "Bash"), ("Stop", "")):
        entries = [e for e in hooks[event] if e["hooks"][0]["command"] == command]
        assert len(entries) == 1 and entries[0]["matcher"] == matcher


def test_hook_commands_survive_cd_and_upgrade_old_runs(tmp_path):
    """Relative hook paths failed (silently) once the agent cd'd into a subdirectory."""
    settings = tmp_path / claude.CLAUDE_SETTINGS
    settings.parent.mkdir(parents=True)
    old = {"type": "command", "command": ".claude/hooks/process-guard.py"}
    settings.write_text(
        json.dumps({"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [old]}]}})
    )
    claude._write_claude_settings(tmp_path, include_banned_paths_hook=True)
    hooks = json.loads(settings.read_text())["hooks"]
    commands = [h["command"] for event in hooks.values() for e in event for h in e["hooks"]]
    assert all(c.startswith('"$CLAUDE_PROJECT_DIR"/.claude/hooks/') for c in commands)
    assert sum(c.endswith("process-guard.py") for c in commands) == 1

    hook = _hook(tmp_path / "x")
    sub = hook.parents[2] / "candidates" / "deep"
    sub.mkdir(parents=True)
    out = subprocess.run(
        claude._hook_command(RUN_CLOCK_HOOK_NAME),
        shell=True,
        cwd=sub,
        env={"CLAUDE_PROJECT_DIR": str(hook.parents[2]), "PATH": "/usr/bin:/bin"},
        input=json.dumps(_bash(BENCH)),
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "[harness clock]" in out.stdout
