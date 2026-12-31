# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

ENV = "GGML_CUDA_MMQ_PREC"
SWITCH = "UNSLOTH_FP4_ACT_PREC"
F32, Q8_0, Q4_K, MXFP4, NVFP4 = 0, 8, 12, 39, 40
NEMOCHONK = (("blk.0.attn_q.weight", Q8_0), ("blk.0.ffn_up_exps.weight", MXFP4))
INKLING = (("blk.0.attn_q.weight", Q8_0), ("blk.0.ffn_up_exps.weight", NVFP4))
KQUANT = (("blk.0.attn_q.weight", Q8_0), ("blk.0.ffn_up_exps.weight", Q4_K))
DENSE_MXFP4 = (("blk.0.attn_q.weight", MXFP4), ("output.weight", F32))


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.delenv(SWITCH, raising = False)
    _clear()
    yield
    _clear()


def _gguf(path: Path, tensors) -> str:
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    out += s("general.architecture") + struct.pack("<I", 8) + s("nemochonk")
    for name, ggml_type in tensors:
        out += s(name) + struct.pack("<I2QIQ", 2, 64, 64, ggml_type, 0)
    path.write_bytes(out)
    return str(path)


def _build(tmp_path: Path, reads_env = True) -> str:
    keys = [b"Cuda compilation tools, release 13.0, V13.0.88"] + (
        [ENV.encode()] if reads_env else []
    )
    data = b"\x7fELF" + b"\0" * 32 + b"".join(k + b"\0" for k in keys) + b"\0" * 32
    (tmp_path / "libggml-cuda.so").write_bytes(data)
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _backend(monkeypatch, caps):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    monkeypatch.setattr(lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: dict(caps)))
    return backend


def _env_for(
    tmp_path,
    monkeypatch,
    tensors,
    caps,
    env = None,
    ids = (0,),
    reads_env = True,
    args = (),
):
    binary = _build(tmp_path, reads_env)
    model = _gguf(tmp_path / "m.gguf", tensors)
    backend = _backend(monkeypatch, caps)
    cmd = [binary, "-m", model, *args]
    return backend._fp4_act_prec_spawn_env(cmd, dict(env or {}), ids)


@pytest.mark.parametrize("sm", [100, 103, 110, 120, 121])
def test_blackwell_mxfp4_gets_q8(tmp_path, monkeypatch, sm):
    out = _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: sm}, env = {"KEEP": "1"})
    assert out == {"KEEP": "1", ENV: "q8"}


def test_dense_mxfp4_counts(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, DENSE_MXFP4, {0: 120}) == {ENV: "q8"}


@pytest.mark.parametrize("sm", [75, 80, 86, 89, 90])
def test_older_cards_keep_default(tmp_path, monkeypatch, sm):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: sm}) is None


@pytest.mark.parametrize("sm", [100, 120, 121])
def test_blackwell_nvfp4_only_gets_q8_on_request(tmp_path, monkeypatch, sm):
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: sm}) is None
    out = _env_for(tmp_path, monkeypatch, INKLING, {0: sm}, env = {SWITCH: "q8"})
    assert out == {SWITCH: "q8", ENV: "q8"}


def test_mxfp4_beside_nvfp4_gets_q8(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, INKLING + DENSE_MXFP4, {0: 120}) == {ENV: "q8"}


def test_older_cards_nvfp4_keep_default(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: 89}) is None
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: 89}, env = {SWITCH: "q8"}) is None
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: 120}, env = {SWITCH: "auto"}) is None
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: 120}, env = {ENV: "q4"}) is None


def test_k_quant_keeps_default(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}) is None


@pytest.mark.parametrize("value", ["q4", "auto", "q8", ""])
def test_user_value_wins(tmp_path, monkeypatch, value):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, env = {ENV: value}) is None


@pytest.mark.parametrize("value", ["auto", "AUTO", "off", "0"])
def test_kill_switch(tmp_path, monkeypatch, value):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, env = {SWITCH: value}) is None


def test_switch_q8_and_unknown_value(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, env = {SWITCH: "q8"})[ENV] == "q8"
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, env = {SWITCH: "x"})[ENV] == "q8"
    assert _env_for(tmp_path, monkeypatch, INKLING, {0: 120}, env = {SWITCH: "x"}) is None


def test_any_selected_blackwell_card(tmp_path, monkeypatch):
    caps = {0: 89, 1: 120}
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, caps, ids = (0, 1)) == {ENV: "q8"}
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, caps, ids = (0, 0)) is None
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, caps, ids = None) == {ENV: "q8"}


def test_cpu_launch_and_unknown_sm_keep_default(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, ids = ()) is None
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, args = ("--device", "none")) is None
    monkeypatch.setattr(lc.LlamaCppBackend, "_single_cuda_gpu_sm", classmethod(lambda cls, i: None))
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {}) is None


def test_build_without_the_switch_keeps_default(tmp_path, monkeypatch):
    assert _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, reads_env = False) is None


def test_unreadable_model_keeps_default(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    backend = _backend(monkeypatch, {0: 120})
    (tmp_path / "bad.gguf").write_bytes(b"GGUF\3\0\0\0")
    for model in (tmp_path / "bad.gguf", tmp_path / "missing.gguf"):
        assert backend._fp4_act_prec_spawn_env([binary, "-m", str(model)], {}, (0,)) is None


def test_draft_gguf_with_mxfp4_counts(tmp_path, monkeypatch):
    draft = _gguf(tmp_path / "draft.gguf", DENSE_MXFP4)
    for flag in ("-md", "--model-draft", "--spec-draft-model"):
        _clear()
        out = _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}, args = (flag, draft))
        assert out == {ENV: "q8"}, flag
    _clear()
    out = _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}, env = {"LLAMA_ARG_MODEL_DRAFT": draft})
    assert out == {"LLAMA_ARG_MODEL_DRAFT": draft, ENV: "q8"}


def test_draft_gguf_without_fp4_or_missing_keeps_default(tmp_path, monkeypatch):
    draft = _gguf(tmp_path / "draft.gguf", KQUANT)
    assert _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}, args = ("-md", draft)) is None
    _clear()
    missing = str(tmp_path / "nope.gguf")
    assert _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}, args = ("-md", missing)) is None
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF\3\0\0\0")
    for draft_path in (missing, str(bad)):
        _clear()
        out = _env_for(tmp_path, monkeypatch, NEMOCHONK, {0: 120}, args = ("-md", draft_path))
        assert out == {ENV: "q8"}, draft_path
    _clear()
    assert _env_for(tmp_path, monkeypatch, KQUANT, {0: 120}, args = ("-hfd", "org/repo")) is None


def test_fp4_only_in_a_later_shard_counts(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    first = _gguf(tmp_path / "m-00001-of-00002.gguf", KQUANT)
    _gguf(tmp_path / "m-00002-of-00002.gguf", NEMOCHONK)
    backend = _backend(monkeypatch, {0: 120})
    assert backend._fp4_act_prec_spawn_env([binary, "-m", first], {}, (0,)) == {ENV: "q8"}
