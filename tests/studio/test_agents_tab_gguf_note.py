# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
from pathlib import Path

import unsloth_cli.commands.start as start_cli

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _en_catalog import en_string  # noqa: E402


def test_agents_tab_note_names_every_agent_the_cli_limits_to_gguf():
    note = en_string("settings.agents.modelNote")
    assert "llama-server" in note
    gguf_only = [
        value.label for value in vars(start_cli).values() if isinstance(value, start_cli._GgufAgent)
    ]
    assert gguf_only
    for label in gguf_only:
        assert label in note.split(". Other agents")[0], label
