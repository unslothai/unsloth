# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_DFLASH_PROMPT_TAIL=1: the DFlash drafter of Muse Glimmer reads only the end of a prompt (one NVIDIA card, Linux)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan  # noqa: E402

ENV = "LLAMA_DFLASH_PROMPT_TAIL"
DRAFTER = ["--model-draft", "d.gguf", "--spec-type", "ngram-mod,draft-dflash"]
WHOLE = ["--parallel", "4", "--flash-attn", "on", "-c", "383744", "-ngl", "-1", "--fit", "off"]


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.switch, raising = False)
        monkeypatch.delenv(row.env, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary_scan.clear()
    yield
    binary_scan.clear()


def _launch(
    path,
    keys = (ENV,),
    args = (*WHOLE, *DRAFTER),
    env = None,
    arch = "muse-glimmer",
    backend = "cuda",
    n_gpus = 1,
):
    """The Muse switches of a launch whose libllama-common holds ``keys``."""
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    (path / "libggml-cuda.so").write_bytes(b"x\0")
    (path / "libllama-server-impl.so").write_bytes(b"\x7fELF\0LLAMA_SERVER_CKPT_MIN_SPAN\0")
    (path / "libllama-common.so").write_bytes(
        b"\x7fELF\0" + b"".join(k.encode() + b"\0" for k in keys)
    )
    env = dict(env or {})
    lc._pin_opt_in_env(
        [str(path / "llama-server"), "-m", "m.gguf", *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = n_gpus,
    )
    # The checkpoints of Muse stay: the live window already reads a short prompt in one pass.
    assert "LLAMA_SERVER_CKPT_MIN_SPAN" not in env
    return env.get(ENV)


def test_the_measured_launch(tmp_path):
    assert _launch(tmp_path) == "1"


def test_a_release_without_the_switch(tmp_path):
    assert _launch(tmp_path, keys = ("LLAMA_MTP_PROMPT_TAIL",)) is None


@pytest.mark.parametrize(
    "kw",
    [
        {"arch": "qwen4exp"},
        {"arch": "gemma4"},
        {"backend": "rocm"},
        {"backend": "metal"},
        {"n_gpus": 2},
        {"args": WHOLE},
        {"args": [*WHOLE, "--spec-type", "ngram-mod"]},
        {"args": ["--parallel", "4", "-c", "32768", "--fit", "on", *DRAFTER]},
    ],
    ids = str,
)
def test_what_was_not_measured_reads_the_whole_prompt(tmp_path, kw):
    assert _launch(tmp_path, **kw) is None


def test_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _launch(tmp_path) is None


def test_off_and_a_value_of_the_user(tmp_path, monkeypatch):
    assert _launch(tmp_path, env = {ENV: "0"}) == "0"
    monkeypatch.setenv("UNSLOTH_DFLASH_PROMPT_TAIL", "off")
    assert _launch(tmp_path) is None
