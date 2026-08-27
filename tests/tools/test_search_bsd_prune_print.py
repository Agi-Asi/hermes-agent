"""Regression tests for the BSD-find pruned-directory leak (#95765).

The macOS (BSD find) fallback of ``_search_files`` built a find command
with a ``-prune`` expression but NO explicit action.  With no action
anywhere in the expression, find (GNU and BSD alike) applies an implicit
``-print`` to the whole expression — including the prune branch — so the
protected directory itself (e.g. ``~/Downloads``) was listed as a search
hit while the result warning claimed it had been skipped.

Fix: explicit ``-print`` on the keep (match) side of the expression, so
only real file matches are printed.
"""
from __future__ import annotations

import shlex
import subprocess
from types import SimpleNamespace

import pytest

from tools.file_operations import ExecuteResult, ShellFileOperations


class _FakeTerminalEnv:
    """Runs commands through a real shell, but emulates BSD find.

    Any command using GNU find's ``-printf`` primary fails the way BSD
    find does, forcing ``_search_files`` onto its no-printf fallback —
    the path macOS takes.
    """

    is_local = True

    def __init__(self, cwd: str):
        self.cwd = cwd

    def execute(self, command, cwd=None, timeout=None):
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            cwd=cwd or self.cwd,
            timeout=timeout or 60,
        )
        if "-printf" in command:
            # BSD find: the unknown-primary diagnostic goes to stderr,
            # which the tool's `2>/dev/null` swallows — so stdout is empty.
            return {"output": "", "returncode": 1}
        return {"output": proc.stdout, "returncode": proc.returncode}


@pytest.fixture
def home_tree(tmp_path):
    """A $HOME-like tree with a protected folder and a normal one."""
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "file.zip").write_text("z" * 8)
    docs = tmp_path / "Documents"
    docs.mkdir()
    (docs / "notes.md").write_text("# notes")
    (tmp_path / "root.md").write_text("root")
    return tmp_path


def _ops(home_tree, monkeypatch, exclusions):
    ops = ShellFileOperations(_FakeTerminalEnv(str(home_tree)), cwd=str(home_tree))
    ops._command_cache["rg"] = False  # force the find path
    ops._command_cache["find"] = True
    monkeypatch.setattr(
        ops, "_macos_search_exclusions", lambda path: list(exclusions)
    )
    return ops


class TestBsdFindFallbackPrunesProtectedDirs:
    def test_bsd_fallback_does_not_list_pruned_dir(self, home_tree, monkeypatch):
        ops = _ops(home_tree, monkeypatch, [str(home_tree / "Downloads")])
        result = ops._search_files("*.md", str(home_tree), limit=50, offset=0)

        assert result.error is None
        listed = [str(p) for p in result.files]
        for path in listed:
            assert "Downloads" not in path, (
                f"pruned protected dir leaked into results: {path}"
            )
        assert any("notes.md" in p for p in listed)
        assert any("root.md" in p for p in listed)

    def test_bsd_fallback_command_carries_explicit_print(self, home_tree, monkeypatch):
        """Source-of-truth guard: the fallback command must have -print.

        Without an explicit action, find's implicit -print covers the
        prune branch too — that is exactly the #95765 regression.
        """
        captured = []

        def fake_exec(command, cwd=None, timeout=None, stdin_data=None):
            captured.append(command)
            if "-printf" in command:
                # BSD find: diagnostic swallowed by 2>/dev/null -> empty.
                return ExecuteResult(stdout="", exit_code=1)
            return ExecuteResult(stdout="", exit_code=0)

        ops = ShellFileOperations(
            SimpleNamespace(cwd=str(home_tree), execute=None), cwd=str(home_tree)
        )
        ops._command_cache["rg"] = False
        ops._command_cache["find"] = True
        monkeypatch.setattr(ops, "_exec", fake_exec)
        monkeypatch.setattr(
            ops,
            "_macos_search_exclusions",
            lambda path: [str(home_tree / "Downloads")],
        )
        ops._search_files("*.md", str(home_tree), limit=50, offset=0)

        fallback = next(c for c in captured if "-printf" not in c)
        assert " -print " in fallback + " ", (
            "BSD fallback needs an explicit -print on the keep side; "
            "otherwise find default-prints prune matches (#95765)"
        )
        # ... and the -print must come after the prune clause so it only
        # applies to the match side.
        assert fallback.index("-prune") < fallback.index("-print")


class TestRecordedFindCommandShape:
    """Behavioral proof with the real find binary (GNU shows the same
    implicit-print behavior as BSD, so this guards the regression on
    Linux CI too)."""

    @pytest.mark.parametrize("explicit_print", [True, False])
    def test_prune_print_semantics(self, home_tree, explicit_print):
        prune = (
            f"\\( -path {shlex.quote(str(home_tree / 'Downloads'))} \\) -prune -o"
        )
        action = " -print" if explicit_print else ""
        cmd = (
            f"find {shlex.quote(str(home_tree))} {prune} "
            f"-not -path '*/.*' -type f -name '*.md'{action}"
        )
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if explicit_print:
            assert "Downloads" not in proc.stdout
            assert "notes.md" in proc.stdout
        else:
            # The pre-fix shape: implicit -print leaks the pruned dir.
            assert "Downloads" in proc.stdout
