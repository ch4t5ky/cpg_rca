"""Fresh Codex CLI session for each LogSynthFSM LLM request."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


def codex_model():
    return os.environ.get("LOGSYNTHFSM_CODEX_MODEL", "").strip() or "gpt-6-luna"


@dataclass
class CodexClient:
    model: str = field(default_factory=codex_model)
    timeout_seconds: int = 600

    def complete(self, messages, *, temperature: float = 0.0,
                 response_format: str | None = "json"):
        from logsynthfsm.llm.client import LLMResponse

        executable = shutil.which("codex")
        if executable is None:
            raise RuntimeError("codex CLI is not on PATH")
        prompt = ("Answer using only the messages below. Do not inspect files or use tools.\n\n"
                  + "\n\n".join(f"{message.role.upper()}:\n{message.content}" for message in messages))
        if response_format == "json":
            prompt += "\n\nReturn only one valid JSON object, without Markdown or commentary."
        with tempfile.TemporaryDirectory(prefix="logsynthfsm-codex-") as temp_dir:
            output_path = Path(temp_dir) / "response.txt"
            codex_home = Path(temp_dir) / ".codex-home"
            codex_home.mkdir()
            source_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
            auth_path = source_home / "auth.json"
            if not auth_path.is_file():
                raise RuntimeError(f"Codex auth file not found at {auth_path}")
            (codex_home / "auth.json").write_bytes(auth_path.read_bytes())
            command = [
                executable, "exec", "--model", self.model, "--ephemeral", "--ignore-user-config",
                "--sandbox", "read-only", "--skip-git-repo-check",
                "-C", temp_dir, "-o", str(output_path), "-",
            ]
            try:
                env = os.environ.copy()
                env["CODEX_HOME"] = str(codex_home)
                result = subprocess.run(
                    command, input=prompt, text=True, capture_output=True,
                    timeout=self.timeout_seconds, check=False, env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"codex exec timed out after {self.timeout_seconds}s") from exc
            if result.returncode != 0:
                errors = [line for line in result.stderr.splitlines() if line.startswith("ERROR:")]
                detail = errors[-1] if errors else f"exit status {result.returncode}"
                raise RuntimeError(f"codex exec failed ({self.model}): {detail}")
            content = output_path.read_text(encoding="utf-8").strip()
            if not content:
                raise RuntimeError("codex exec returned an empty response")
        return LLMResponse(content=content, model=self.model)
