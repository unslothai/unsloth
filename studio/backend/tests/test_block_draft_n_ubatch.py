# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A DFlash / DSpark drafter runs at max(64, slots * (block + 1)): launched and priced at that."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _sidecar_fit_helpers as h  # noqa: E402
from test_dflash_draft_n_max import _dflash_gguf  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

ON = {"supports_spec_draft_n_ubatch": True}
LADDER = {256, 512, 768, 1024}


@pytest.mark.parametrize(
    "block, slots, want",
    [(8, 1, 64), (8, 7, 64), (8, 8, 72), (16, 4, 68), (None, 1, None), (0, 1, None)],
)
def test_the_runtime_size(tmp_path, block, slots, want):
    path = _dflash_gguf(tmp_path / "d.gguf", block)
    assert lc._block_draft_n_ubatch(path, slots, ON, [], {}) == want


@pytest.mark.parametrize(
    "caps, args, env",
    [
        ({}, [], {}),
        (ON, ["--spec-draft-n-ubatch", "128"], {}),
        (ON, [], {"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "128"}),
        (ON, [], {"UNSLOTH_DFLASH_DRAFT_UBATCH": "off"}),
    ],
)
def test_nothing_when_unsupported_set_or_off(tmp_path, caps, args, env):
    path = _dflash_gguf(tmp_path / "d.gguf")
    assert lc._block_draft_n_ubatch(path, 1, caps, args, env) is None


def test_the_probe_reads_the_flag(tmp_path, monkeypatch):
    import subprocess  # noqa: PLC0415
    for listed in (True, False):
        binary = tmp_path / f"llama-server-{listed}"
        binary.write_text("")
        text = "usage: llama-server\n\n-m,    --model FNAME   model path\n"
        if listed:
            text += "--spec-draft-n-ubatch N   physical maximum batch size of the draft context\n"
        done = subprocess.CompletedProcess(args = [str(binary)], returncode = 0, stdout = text, stderr = "")
        monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: done)
        caps = lc.LlamaCppBackend.probe_server_capabilities(str(binary))
        assert caps["supports_spec_draft_n_ubatch"] is listed


def _launch(
    tmp_path,
    monkeypatch,
    *,
    caps_on = True,
    memory = h.ONE,
    extra_args = None,
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend, gguf = h.cuda_backend(tmp_path, memory = memory, draft_key = "dflash")
    backend._architecture = "qwen4exp"
    priced = []

    def estimate(
        n_ctx,
        n_ubatch = None,
        **kw,
    ):
        priced.append(n_ubatch)
        return 1024

    backend._estimate_mtp_overhead_bytes = estimate
    backend.probe_server_capabilities = lambda _binary = None: {
        **h.CAPS,
        "supports_spec_draft_n_ubatch": caps_on,
    }
    kw = {"extra_args": extra_args} if extra_args else {}
    cmd = h.placement._launch(
        backend,
        gguf,
        speculative_type = "dflash",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
        model_identifier = "org/qwen4-test-gguf",
        **kw,
    )["cmd"]
    assert "draft-dflash" in cmd
    return cmd, priced


def test_a_24gb_card_launches_and_prices_the_runtime_draft_ubatch(tmp_path, monkeypatch):
    cmd, priced = _launch(tmp_path, monkeypatch)
    assert h.last(cmd, "--spec-draft-n-ubatch") == "64"
    assert cmd.count("--spec-draft-n-ubatch") == 1
    # The ubatch raise gates price the draft at 64, never at a target ubatch rung.
    assert 64 in priced and not LADDER & set(priced)


def test_a_16gb_card_launches_it_but_keeps_the_target_price(tmp_path, monkeypatch):
    cmd, priced = _launch(tmp_path, monkeypatch, memory = ((0, 16_000, 16_000),))
    assert h.last(cmd, "--spec-draft-n-ubatch") == "64"
    assert LADDER <= set(priced)


def test_an_old_build_launches_and_prices_as_before(tmp_path, monkeypatch):
    cmd, priced = _launch(tmp_path, monkeypatch, caps_on = False)
    assert "--spec-draft-n-ubatch" not in cmd
    assert LADDER <= set(priced) and 64 not in priced


def test_the_env_switch_restores_the_old_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DFLASH_DRAFT_UBATCH", "off")
    cmd, priced = _launch(tmp_path, monkeypatch)
    assert "--spec-draft-n-ubatch" not in cmd
    assert LADDER <= set(priced) and 64 not in priced


def test_a_user_draft_ubatch_is_kept(tmp_path, monkeypatch):
    cmd, priced = _launch(tmp_path, monkeypatch, extra_args = ["--spec-draft-n-ubatch", "256"])
    assert h.last(cmd, "--spec-draft-n-ubatch") == "256"
    assert cmd.count("--spec-draft-n-ubatch") == 1
