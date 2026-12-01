"""The banned-paths hook: worktree symlinks that lead out of the worktree."""

import json
import subprocess
import sys

from evolution.preparation.guards import BANNED_PATHS_HOOK_NAME, _write_banned_paths_hook


def _setup(tmp_path):
    """A harness checkout (banned) holding the run worktree (allowed), plus an outside dir."""
    harness = tmp_path / "harness"
    worktree = harness / "runs" / "r1" / "worktree"
    hooks = worktree / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    secret = tmp_path / "kernels" / "secret.py"
    secret.parent.mkdir()
    secret.write_text("x = 1\n")
    outside = tmp_path / "usr" / "bin" / "python3"
    outside.parent.mkdir(parents=True)
    outside.write_text("")
    (worktree / ".venv" / "bin").mkdir(parents=True)
    (worktree / ".venv" / "bin" / "python").symlink_to(outside)
    (worktree / "leak").symlink_to(secret.parent)
    _write_banned_paths_hook(
        hooks, [f"{harness}/**", f"{secret.parent}/**", "tools/tests/**"], [str(worktree)]
    )
    return worktree, hooks / BANNED_PATHS_HOOK_NAME


def _blocked(hook, tool, tool_input):
    payload = json.dumps({"tool_name": tool, "tool_input": tool_input})
    out = subprocess.run([sys.executable, str(hook)], input=payload, capture_output=True, text=True)
    return out.returncode == 2


def test_venv_interpreter_symlinked_out_of_the_worktree_is_allowed(tmp_path):
    """The prompt's benchmark command names <worktree>/.venv/bin/python, a symlink to the
    system interpreter; it used to be blocked by the ancestor ban on the harness checkout."""
    worktree, hook = _setup(tmp_path)
    python = worktree / ".venv" / "bin" / "python"
    command = f"cd {worktree} && timeout 600s {python} evolution/benchmark/adapter.py x CANDIDATE"
    assert not _blocked(hook, "Bash", {"command": command})
    assert not _blocked(hook, "Read", {"file_path": str(python)})


def test_symlink_into_banned_content_is_still_blocked(tmp_path):
    worktree, hook = _setup(tmp_path)
    assert _blocked(hook, "Bash", {"command": f"cat {worktree}/leak/secret.py"})
    assert _blocked(hook, "Bash", {"command": "cat leak/secret.py"})
    assert _blocked(hook, "Read", {"file_path": str(worktree / "leak" / "secret.py")})
    assert _blocked(hook, "Bash", {"command": f"ls {worktree.parent.parent}"})  # other runs
    assert _blocked(hook, "Bash", {"command": "cat tools/tests/x.py"})  # worktree-relative ban
    assert not _blocked(hook, "Bash", {"command": f"ls {worktree}/candidates"})
