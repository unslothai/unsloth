# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest

loader = pytest.importorskip("unsloth.models.loader")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DSV41_GGUF_COMPILE", raising = False)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)


def test_packed_gguf_trains_eager(capsys):
    assert loader._dsv41_gguf_trains_eager(True)
    assert "DeepSeek-V4.1 GGUF trains without torch.compile" in capsys.readouterr().out


def test_not_packed_keeps_compile():
    assert not loader._dsv41_gguf_trains_eager(False)


def test_opt_in_keeps_compile(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DSV41_GGUF_COMPILE", "1")
    assert not loader._dsv41_gguf_trains_eager(True)


def test_already_disabled_is_quiet(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    assert loader._dsv41_gguf_trains_eager(True)
    assert capsys.readouterr().out == ""
    loader._set_partial_compile_disable()
    assert os.environ["UNSLOTH_COMPILE_DISABLE"] == "1"
