# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
from types import SimpleNamespace

from typer.testing import CliRunner

import unsloth_cli
from unsloth_cli.commands import chat as chat_command


class _RecordingBackend:
    supports_images = False

    def __init__(self):
        self.requests = []

    def stream(self, messages, **kwargs):
        self.requests.append([dict(m) for m in messages])
        yield "ok"

    def close(self):
        pass


def _run_chat(monkeypatch, lines):
    # The command puts studio/backend first on sys.path, whose tests/ package shadows the repo's.
    monkeypatch.setattr(sys, "path", list(sys.path))
    backend = _RecordingBackend()
    monkeypatch.setattr(
        chat_command,
        "resolve_model_config",
        lambda *a, **kw: SimpleNamespace(
            display_name = "stub",
            is_gguf = True,
            is_lora = False,
            gguf_variant = None,
            path = None,
            base_model = None,
        ),
    )
    monkeypatch.setattr(chat_command, "connect_studio_server", lambda *a, **kw: backend)
    result = CliRunner().invoke(
        unsloth_cli.app, ["chat", "stub-model"], input = "\n".join(lines) + "\n"
    )
    assert result.exit_code == 0, result.output
    return backend.requests, result.output


def test_prompt_reaches_the_model_as_typed(monkeypatch):
    requests, _ = _run_chat(monkeypatch, ["        return invoice_total  ", "    if x:", "/exit"])
    assert [r[-1]["content"] for r in requests] == [
        "        return invoice_total  ",
        "    if x:",
    ]


def test_padded_slash_commands_still_work(monkeypatch):
    requests, output = _run_chat(
        monkeypatch, ["first", "   /reset   ", "   ", "second", "  /exit  ", "never sent"]
    )
    assert "history cleared" in output
    assert [[m["content"] for m in r] for r in requests] == [["first"], ["second"]]
