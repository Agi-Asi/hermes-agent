"""Regression tests for /snapshot restore fail-closed behavior (#95763).

``restore_quick_snapshot`` used to ignore a ``False`` return from
``_safe_restore_db`` and count the file as restored, so the slash command
printed ``Restored state from: <id>`` even though the DB restore was
refused (another process still holding ``state.db`` open).  The restore
must fail closed: a refused DB restore returns ``False`` overall so the
command prints the refusal instead of success.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import hermes_cli.backup as backup_mod
from hermes_cli.backup import restore_quick_snapshot


def _make_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES ('snapshotted')")
        conn.commit()
    finally:
        conn.close()


def _make_snapshot(home: Path, snap_id: str = "20260827_120000_test") -> str:
    snap_dir = home / "state-snapshots" / snap_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    _make_db(snap_dir / "state.db")
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": snap_id,
                "files": {"state.db": {"size": 8192}},
                "file_count": 1,
                "total_size": 8192,
            }
        ),
        encoding="utf-8",
    )
    return snap_id


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    yield home


class TestRestoreQuickSnapshotFailClosed:
    def test_refused_db_restore_returns_false(self, hermes_home, monkeypatch):
        snap_id = _make_snapshot(hermes_home)
        # Live state.db exists at the destination.
        _make_db(hermes_home / "state.db")

        calls = []

        def _refuse(src: Path, dst: Path) -> bool:
            calls.append((src, dst))
            return False

        monkeypatch.setattr(backup_mod, "_safe_restore_db", _refuse)
        assert restore_quick_snapshot(snap_id, hermes_home) is False
        assert len(calls) == 1  # the .db restore was attempted, then refused

    def test_successful_db_restore_returns_true(self, hermes_home, monkeypatch):
        snap_id = _make_snapshot(hermes_home)
        _make_db(hermes_home / "state.db")

        monkeypatch.setattr(
            backup_mod, "_safe_restore_db", lambda src, dst: True
        )
        assert restore_quick_snapshot(snap_id, hermes_home) is True

    def test_refused_db_still_refuses_when_other_files_restored(
        self, hermes_home, monkeypatch
    ):
        """A refused state.db must not be masked by a successful side file."""
        snap_id = _make_snapshot(hermes_home)
        snap_dir = hermes_home / "state-snapshots" / snap_id
        (snap_dir / "pairing.json").write_text("{}", encoding="utf-8")
        manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest["files"]["pairing.json"] = {"size": 2}
        (snap_dir / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        _make_db(hermes_home / "state.db")

        monkeypatch.setattr(
            backup_mod, "_safe_restore_db", lambda src, dst: False
        )
        assert restore_quick_snapshot(snap_id, hermes_home) is False
        # The non-DB file WAS restored on disk...
        assert (hermes_home / "pairing.json").exists()
        # ...but the overall result still reports the refusal.

    def test_real_backup_api_restore_still_works(self, hermes_home):
        """Happy path through the real SQLite backup API."""
        snap_id = _make_snapshot(hermes_home)
        live = hermes_home / "state.db"
        _make_db(live)
        conn = sqlite3.connect(str(live))
        try:
            conn.execute("INSERT INTO t VALUES ('live-only-row')")
            conn.commit()
        finally:
            conn.close()

        assert restore_quick_snapshot(snap_id, hermes_home) is True
        conn = sqlite3.connect(str(live))
        try:
            rows = [r[0] for r in conn.execute("SELECT v FROM t")]
        finally:
            conn.close()
        assert rows == ["snapshotted"]

    def test_missing_snapshot_returns_false(self, hermes_home):
        assert restore_quick_snapshot("nope", hermes_home) is False


class TestSnapshotRestoreCommandRefusal:
    """The /snapshot restore slash command must not print success on refusal."""

    def _run_restore_subcommand(self, hermes_home, capsys) -> str:
        from hermes_cli.cli_commands_mixin import CLICommandsMixin

        class _Harness(CLICommandsMixin):
            def __init__(self):
                self._session_db = None

        h = _Harness()
        h._handle_snapshot_command("snapshot restore 20260827_120000_test")
        captured = capsys.readouterr()
        return captured.out

    def test_command_prints_refusal_not_success(self, hermes_home, monkeypatch, capsys):
        snap_id = _make_snapshot(hermes_home)
        _make_db(hermes_home / "state.db")

        monkeypatch.setattr(
            backup_mod, "_safe_restore_db", lambda src, dst: False
        )
        out = self._run_restore_subcommand(hermes_home, capsys)
        assert "Restored state from" not in out
        assert "Restore refused" in out
        assert "holds state.db" in out

    def test_command_still_reports_missing_snapshot(self, hermes_home, capsys):
        out = self._run_restore_subcommand(hermes_home, capsys)
        assert "Snapshot not found" in out
