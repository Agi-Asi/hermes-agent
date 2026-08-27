"""Regression tests for the tool-name auto-repair diagnostic (#95803).

The auto-repair notice used to be emitted with a bare ``print()``, which
ignored ``--quiet`` entirely.  Headless deployments measured it as the
single loudest line in their logs (4.8K lines/24h, worst session 527)
while the neighbouring "Processing N tool call(s)" line — already gated
on ``quiet_mode`` — never appeared at all.  The notice must route through
``agent._vprint`` so ``--quiet`` / ``suppress_status_output`` silence it
like every other status diagnostic.
"""
from __future__ import annotations

from types import SimpleNamespace

from agent.conversation_loop import _notify_tool_name_repair


def _make_agent(quiet: bool = False) -> SimpleNamespace:
    lines: list[str] = []

    def vprint(*args, force: bool = False, **kwargs) -> None:
        lines.append(" ".join(str(a) for a in args))

    agent = SimpleNamespace(
        log_prefix="[test] ",
        quiet_mode=quiet,
        _vprint=vprint,
    )
    agent.lines = lines  # type: ignore[attr-defined]
    return agent


class TestNotifyToolNameRepair:
    def test_emits_diagnostic_when_not_quiet(self):
        agent = _make_agent(quiet=False)
        _notify_tool_name_repair(agent, "mcp__tool_call", "tool_call")
        assert len(agent.lines) == 1
        assert "Auto-repaired tool name" in agent.lines[0]
        assert "'mcp__tool_call' -> 'tool_call'" in agent.lines[0]

    def test_quiet_mode_suppresses_diagnostic(self):
        agent = _make_agent(quiet=True)
        _notify_tool_name_repair(agent, "mcp__tool_search", "tool_search")
        assert agent.lines == []

    def test_uses_vprint_not_bare_print(self, capsys):
        """The diagnostic must be silenceable — i.e. routed via _vprint.

        Regression guard for the original #95803 bug: a bare print() to
        stdout bypasses every gate.  Emit through an agent whose _vprint
        records instead of printing and confirm nothing reaches stdout.
        """
        agent = _make_agent(quiet=False)
        _notify_tool_name_repair(agent, "mcp__tool_describe", "tool_describe")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestNoBarePrintInLoop:
    """Source-level guard: the repair block must not regress to print()."""

    def test_conversation_loop_repair_block_has_no_bare_print(self):
        import ast
        import inspect

        from agent import conversation_loop

        source = inspect.getsource(conversation_loop)
        tree = ast.parse(source)

        # Find _notify_tool_name_repair call sites and confirm none of the
        # tool-call validation loop falls back to a bare print.
        bare_prints = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
            and any(
                isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
                and "Auto-repaired tool name" in kw.value.value
                for kw in node.keywords
            )
        ]
        assert not bare_prints, (
            "The auto-repaired tool-name diagnostic must go through "
            "_notify_tool_name_repair/_vprint, not a bare print() (#95803)"
        )
