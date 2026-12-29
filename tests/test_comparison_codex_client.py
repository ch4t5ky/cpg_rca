"""Codex backend keeps each LogSynthFSM request in a fresh session."""

from __future__ import annotations

import subprocess
from pathlib import Path

from eval.comparison.codex_client import CodexClient
from eval.comparison import paths  # noqa: F401; registers vendored package paths


def test_codex_client_uses_ephemeral_isolated_session(monkeypatch, tmp_path):
    from logsynthfsm.llm.client import LLMMessage

    source_home = tmp_path / "source-home"
    source_home.mkdir()
    auth = '{"test_token":"fixture"}'
    (source_home / "auth.json").write_text(auth, encoding="utf-8")
    (source_home / "config.toml").write_text(
        'model = "test-model"\ninstructions = "local instructions"\n', encoding="utf-8"
    )
    (source_home / "AGENTS.md").write_text("Local project context", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/codex")

    session_dirs = []

    def fake_run(command, *, input, text, capture_output, timeout, check, env):
        assert command[command.index("--model") + 1] == "gpt-6-luna"
        assert "--ephemeral" in command
        assert "--ignore-user-config" in command
        assert command[command.index("--sandbox") + 1] == "read-only"
        context = Path(command[command.index("-C") + 1])
        session_home = Path(env["CODEX_HOME"])
        session_dirs.append(context)
        assert session_home.parent == context
        assert set(context.iterdir()) == {session_home}
        assert {file.name for file in session_home.iterdir()} == {"auth.json"}
        assert (session_home / "auth.json").read_text(encoding="utf-8") == auth
        assert "SYSTEM:\nOnly return JSON" in input
        assert "USER:\nExample request" in input
        Path(command[command.index("-o") + 1]).write_text('{"ok":true}', encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("LOGSYNTHFSM_CODEX_MODEL", raising=False)
    client = CodexClient()
    messages = [
        LLMMessage("system", "Only return JSON"),
        LLMMessage("user", "Example request"),
    ]
    assert client.complete(messages).content == '{"ok":true}'
    assert client.complete(messages).content == '{"ok":true}'
    assert len(set(session_dirs)) == 2
    assert all(not directory.exists() for directory in session_dirs)
    monkeypatch.setenv("LOGSYNTHFSM_CODEX_MODEL", "gpt-5.6-luna")
    assert CodexClient().model == "gpt-5.6-luna"
