# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto MTP on Metal stops a draft once the drafter is unsure (--spec-draft-p-min 0.5). Every other
launch keeps its argv, and a draft length the user set always wins."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import (  # noqa: F401 (stubs are installed on import)
    LlamaCppBackend,
)
from core.inference import llama_cpp as llama_cpp_module  # noqa: E402

_QWEN = "unsloth/Qwen3.8-27B-GGUF"
_GEMMA = "unsloth/gemma-4-26B-A4B-it-GGUF"
_ENVS = ("UNSLOTH_METAL_MTP_P_MIN", "LLAMA_ARG_SPEC_DRAFT_P_MIN", "LLAMA_ARG_SPEC_DRAFT_N_MIN")


@pytest.fixture
def flags(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising = False)

    def build(
        mode = "auto",
        *,
        metal = True,
        caps = None,
        model = _QWEN,
        **kwargs,
    ):
        probed = {
            "found": True,
            "mtp_token": "draft-mtp",
            "supports_mtp": True,
            "ngram_mod_flavor": "new",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "supports_spec_draft_sampling": True,
            "supports_spec_draft_p_min": True,
            **(caps or {}),
        }
        monkeypatch.setattr(
            LlamaCppBackend,
            "probe_server_capabilities",
            classmethod(lambda cls, binary = None: probed),
        )
        monkeypatch.setattr(llama_cpp_module, "_llama_backend_is_metal", lambda binary = None: metal)
        backend = LlamaCppBackend()
        backend._nextn_predict_layers = None if model == _GEMMA else 1
        call = {
            "speculative_type": mode,
            "spec_draft_n_max": None,
            "extra_args": None,
            "model_identifier": model,
            "model_path": None,
            "gpus": False,
            "binary": "/fake/llama-server",
            **kwargs,
        }
        return backend._build_speculative_flags(**call)

    return build


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"model": _GEMMA, "mtp_draft_path": "/m/mtp-gemma.gguf"}],
    ids = ["head", "sidecar"],
)
def test_auto_mtp_on_metal_adds_only_the_cut(flags, monkeypatch, kwargs):
    got = flags(**kwargs)
    assert "draft-mtp" in got[got.index("--spec-type") + 1]
    monkeypatch.setenv("UNSLOTH_METAL_MTP_P_MIN", "0")
    assert got == [*flags(**kwargs), "--spec-draft-p-min", "0.5"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metal": False},
        {"metal": False, "gpus": True},
        {"spilled": True},
        {"mode": "mtp"},
        {"mode": "mtp+ngram"},
        {"mode": "ngram"},
        {"mode": "off"},
        {"caps": {"supports_spec_draft_p_min": False}},
        {"caps": {"mtp_token": "mtp"}},
        {"spec_draft_n_max": 3},
        {"extra_args": ["--spec-draft-p-min", "0.8"]},
        {"extra_args": ["--draft-p-min=0"]},
        {"extra_args": ["--spec-draft-n-max", "2"]},
        {"extra_args": ["--spec-draft-n-min=1"]},
    ],
    ids = lambda k: ",".join(f"{a}={b}" for a, b in k.items()),
)
def test_every_other_launch_is_unchanged(flags, monkeypatch, kwargs):
    got = flags(**kwargs)
    assert "--spec-draft-p-min" not in got
    monkeypatch.setenv("UNSLOTH_METAL_MTP_P_MIN", "off")
    assert got == flags(**kwargs)


@pytest.mark.parametrize("name", _ENVS[1:])
def test_a_llama_server_env_setting_wins(flags, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    assert "--spec-draft-p-min" not in flags()


@pytest.mark.parametrize(
    "flag_line, expected",
    [
        ("--spec-draft-p-min, --draft-p-min P     minimum probability (default: 0.00)\n", True),
        ("", False),
    ],
    ids = ["has-flag", "no-flag"],
)
def test_the_probe_reads_the_flag(tmp_path, monkeypatch, flag_line, expected):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    text = "usage: llama-server [options]\n\n-m,    --model FNAME    model path\n" + flag_line
    done = subprocess.CompletedProcess([str(binary), "--help"], 0, stdout = text, stderr = "")
    monkeypatch.setattr(llama_cpp_module.subprocess, "run", lambda *a, **k: done)
    caps = LlamaCppBackend.probe_server_capabilities(str(binary))
    assert caps["supports_spec_draft_p_min"] is expected
