# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import _discrete_linux_host, _pinned_host_ram  # noqa: F401, E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import load_planner  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3
TARGET = lc._KV_STEP_AUTO_TARGET_CTX
_DENSE = dict(n_layers = 64, n_kv = 8, head = 128)
_CARD = [(0, 48_000, 49_152)]


@pytest.fixture(autouse = True)
def _clean_kv_env(monkeypatch, _discrete_linux_host):
    for name in (
        "UNSLOTH_KV_STEP",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_NO_KV_OFFLOAD",
        "LLAMA_ARG_KV_OFFLOAD",
        "LLAMA_ARG_CTX_SIZE",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 256 * 1024)
    )


def _dense_backend(
    tmp_path,
    *,
    weights_gib: float,
    native_ctx: int = TARGET,
    architecture: str = "llama",
    head: int = 128,
    memory = None,
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = memory or _CARD)
    backend._get_gguf_size_bytes = lambda _path: int(weights_gib * GIB)

    def read(_path):
        backend._architecture = architecture
        backend._context_length = native_ctx
        backend._n_layers = _DENSE["n_layers"]
        backend._n_heads = 32
        backend._n_kv_heads = _DENSE["n_kv"]
        backend._embedding_length = 4096
        backend._kv_key_length = head
        backend._kv_value_length = head

    backend._read_gguf_metadata = read
    del backend._can_estimate_kv  # the real check, from the dims above
    backend._compute_buffer_ctx_bytes = lambda *_a, **_k: 0
    backend._estimate_compute_buffer_bytes = lambda **_k: 1
    return backend, gguf


def _plan(
    tmp_path,
    weights_gib,
    *,
    n_ctx = 0,
    backend_kwargs = None,
    **load_kwargs,
):
    backend, gguf = _dense_backend(tmp_path, weights_gib = weights_gib, **(backend_kwargs or {}))
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx, **load_kwargs)["cmd"]
    return backend, cmd


def _flag(cmd, name):
    return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None


def _ctx(cmd) -> int:
    return int(_flag(cmd, "-c"))


def _kv(cmd):
    return _flag(cmd, "--cache-type-k"), _flag(cmd, "--cache-type-v")


def _strip_port(cmd):
    per_run = {"-m", "--port", "--api-key-file"}
    return [tok for i, tok in enumerate(cmd) if not (i and cmd[i - 1] in per_run)]


def test_f16_reaching_the_target_keeps_the_launch_unchanged(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 2)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 2)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) == TARGET
    assert _strip_port(cmd) == _strip_port(off)


def test_a_short_context_steps_the_kv_type_and_keeps_the_target(tmp_path):
    _, cmd = _plan(tmp_path, 20)

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _ctx(cmd) >= TARGET, cmd
    assert _flag(cmd, "--fit") == "off", cmd


def test_q8_still_short_keeps_q8_and_shrinks_the_context_never_q4(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 30)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 30)

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _ctx(off) < _ctx(cmd) < TARGET, (cmd, off)


def test_an_explicit_context_never_steps_to_q4(tmp_path):
    _, cmd = _plan(tmp_path, 30, n_ctx = TARGET)

    assert "q4_0" not in cmd, cmd


def test_a_user_set_q4_is_kept(tmp_path):
    backend, cmd = _plan(tmp_path, 30, cache_type_kv = "q4_0")

    assert _kv(cmd) == ("q4_0", "q4_0"), cmd
    assert backend.cache_type_kv_auto_stepped is False


@pytest.mark.parametrize(
    "asked, extras, status, effective",
    [
        (None, ["-ctk", "q8_0", "-ctv", "f16"], None, None),
        (None, ["-ctk", "q8_0", "-ctv", "q8_0"], None, "q8_0"),
        ("f16", [], "f16", "f16"),
        ("Q8_0", [], "q8_0", "q8_0"),
    ],
)
def test_status_reports_the_asked_kv_type(tmp_path, asked, extras, status, effective):
    backend, _ = _plan(tmp_path, 4, n_ctx = 8192, cache_type_kv = asked, extra_args = extras)

    assert backend.cache_type_kv == status
    assert backend.effective_cache_type_kv == effective
    assert backend._requested_cache_type_kv == status


def test_the_kill_switch_keeps_f16_and_the_old_context_cut(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, cmd = _plan(tmp_path, 20)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_auto_aims_at_the_capped_target_not_the_native_length(tmp_path):
    _, cmd = _plan(tmp_path, 2, backend_kwargs = dict(native_ctx = 2 * TARGET))

    assert _kv(cmd) == (None, None), cmd
    assert TARGET <= _ctx(cmd) < 2 * TARGET, cmd


def test_an_explicit_context_steps_instead_of_offloading(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 20, n_ctx = TARGET)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 20, n_ctx = TARGET)

    assert _kv(cmd) == ("q8_0", "q8_0") and _ctx(cmd) == TARGET, cmd
    assert _flag(cmd, "--fit") == "off", cmd
    assert _kv(off) == (None, None) and _ctx(off) == TARGET and _flag(off, "--fit") == "on", off


def test_a_stepped_explicit_context_tells_the_user(tmp_path):
    stepped, _ = _plan(tmp_path / "explicit", 20, n_ctx = TARGET)
    auto, _ = _plan(tmp_path / "auto", 20)

    assert "KV cache was set to q8_0" in (stepped.last_load_warning or "")
    assert "UNSLOTH_KV_STEP=off" in stepped.last_load_warning
    assert "KV cache was set" not in (auto.last_load_warning or "")


def test_an_explicit_context_f16_holds_across_two_cards_is_not_stepped(tmp_path):
    two = [(0, 48_000, 49_152), (1, 48_000, 49_152)]
    for n_ctx in (TARGET - 4096, TARGET + 4096):
        _, cmd = _plan(tmp_path / str(n_ctx), 20, n_ctx = n_ctx, backend_kwargs = dict(memory = two))

        assert _kv(cmd) == (None, None), cmd
        assert _ctx(cmd) == n_ctx and _flag(cmd, "--fit") == "off", cmd


@pytest.mark.parametrize("platform", sorted({sys.platform, "win32"}))
def test_autos_own_context_set_by_hand_on_two_cards_keeps_autos_launch(
    tmp_path, monkeypatch, platform
):
    # Only this module's view: the fake start itself runs on the real system.
    here = types.SimpleNamespace(**{**vars(sys), "platform": platform})
    monkeypatch.setattr(lc, "sys", here)
    two = dict(memory = [(0, 48_000, 49_152), (1, 48_000, 49_152)])
    _, auto = _plan(tmp_path / "auto", 20, backend_kwargs = two)
    typed, cmd = _plan(tmp_path / "typed", 20, n_ctx = _ctx(auto), backend_kwargs = two)
    assert _strip_port(cmd) == _strip_port(auto)
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert "UNSLOTH_KV_STEP=off" in (typed.last_load_warning or "")

    monkeypatch.setenv("UNSLOTH_OWN_VALUES_AS_AUTO", "0")
    _, own = _plan(tmp_path / "own", 20, n_ctx = _ctx(auto), backend_kwargs = two)
    assert _kv(own) == (None, None) and _flag(own, "--fit") == "off", own


def test_a_step_that_buys_no_context_is_not_taken(tmp_path):
    _, cmd = _plan(tmp_path, 60)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) == lc._AUTO_OFFLOAD_CTX, cmd


@pytest.mark.parametrize(
    "load_kwargs,env",
    [
        (dict(cache_type_kv = "f16"), {}),
        (dict(extra_args = ["--cache-type-k", "f16"]), {}),
        (dict(extra_args = ["-ctv", "f16"]), {}),
        ({}, {"LLAMA_ARG_CACHE_TYPE_K": "f16"}),
        ({}, {"LLAMA_ARG_CACHE_TYPE_V": "q8_0"}),
    ],
    ids = ["field", "extras_k", "extras_v", "env_k", "env_v"],
)
def test_a_user_kv_type_is_never_stepped(tmp_path, monkeypatch, load_kwargs, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _, cmd = _plan(tmp_path, 30, **load_kwargs)

    assert "q4_0" not in cmd, cmd
    assert _kv(cmd)[0] in (None, "f16") and _kv(cmd)[1] in (None, "f16"), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_a_field_type_is_launched_as_asked(tmp_path):
    _, cmd = _plan(tmp_path, 30, cache_type_kv = "q8_0")
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_flash_attention_off_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, extra_args = ["--flash-attn", "off"])
    assert _kv(cmd) == (None, None), cmd


def test_a_host_kv_cache_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, extra_args = ["--no-kv-offload"])
    assert _kv(cmd) == (None, None), cmd


def test_a_head_width_q4_blocks_do_not_divide_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, backend_kwargs = dict(head = 80 + 8))
    assert _kv(cmd) == (None, None), cmd


def test_the_step_types_are_q8_only():
    assert lc._KV_STEP_TYPES == ("q8_0",)


def test_the_pick_takes_the_first_type_reaching_the_target():
    reach = {None: 100, "q8_0": 200, "q4_0": 400}
    seen = []

    def at(kv_type):
        seen.append(kv_type)
        return reach[kv_type]

    assert load_planner.pick_kv_type(at, 150, ("q8_0", "q4_0"))[0] == "q8_0"
    assert seen == [None, "q8_0"]
    assert load_planner.pick_kv_type(at, 100, ("q8_0", "q4_0"))[0] is None
    assert load_planner.pick_kv_type(at, 999, ("q8_0", "q4_0")) == (
        "q4_0",
        [("f16", 100), ("q8_0", 200), ("q4_0", 400)],
    )
    flat = lambda _t: 8192
    assert load_planner.pick_kv_type(flat, 131072, ("q8_0", "q4_0"))[0] is None
    dip = {None: 100, "q8_0": 90, "q4_0": 120}
    assert load_planner.pick_kv_type(dip.get, 999, ("q8_0", "q4_0"))[0] == "q4_0"
    dip = {None: 100, "q8_0": 90, "q4_0": 95}
    assert load_planner.pick_kv_type(dip.get, 999, ("q8_0", "q4_0"))[0] is None


def test_the_target_context():
    assert lc._kv_step_target_ctx(32768, 1 << 20) == 32768
    assert lc._kv_step_target_ctx(0, 1 << 20) == TARGET
    assert lc._kv_step_target_ctx(0, 65536) == 65536
    assert lc._kv_step_target_ctx(0, 0) == 0


@pytest.mark.parametrize("value", ["off", "OFF", "0", "false", "no", "disabled"])
def test_the_kill_switch_values(value):
    assert not lc._kv_step_enabled({"UNSLOTH_KV_STEP": value})
    assert lc._kv_step_enabled({})
    assert lc._kv_step_enabled({"UNSLOTH_KV_STEP": "auto"})


def test_user_owned_kv_type_sources():
    owned = lc._kv_step_user_owned
    assert not owned(None, None, {})
    assert not owned("bogus", None, {})
    assert owned("f16", None, {})
    assert owned(None, ["-ctk", "q8_0"], {})
    assert owned(None, ["--cache-type-v=f16"], {})
    assert owned(None, None, {"LLAMA_ARG_CACHE_TYPE_V": "f16"})
    assert not owned(None, None, {"LLAMA_ARG_CACHE_TYPE_K": "  "})


def _bare(**attrs) -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    for name in (
        "_context_length",
        "_n_layers",
        "_n_kv_heads",
        "_n_heads",
        "_embedding_length",
        "_kv_key_length",
        "_kv_value_length",
        "_kv_lora_rank",
        "_sliding_window",
        "_sliding_window_pattern",
        "_ssm_inner_size",
        "_ssm_state_size",
        "_ssm_group_count",
        "_ssm_conv_kernel",
        "_full_attention_interval",
        "_key_length_mla",
        "_n_kv_heads_by_layer",
        "_kv_key_length_swa",
        "_kv_value_length_swa",
        "_indexer_key_length",
        "_compress_ratios",
        "_shared_kv_layers",
        "_nextn_predict_layers",
        "_architecture",
        "_kda_head_dim",
    ):
        setattr(backend, name, None)
    for name, value in attrs.items():
        setattr(backend, name, value)
    return backend


Q8 = 34 / 32
Q4 = 18 / 32
CTX = 65536


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_gqa_kv_bytes_follow_the_ggml_block_size(kv_type, bpe):
    b = _bare(_n_layers = 32, _n_heads = 32, _n_kv_heads = 8, _kv_key_length = 128, _kv_value_length = 128)
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(CTX * 32 * 8 * 256 * bpe)
    assert b._estimate_kv_cache_bytes(CTX, "f16") == CTX * 32 * 8 * 256 * 2


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_mla_prices_one_quantized_latent_and_no_v(kv_type, bpe):
    b = _bare(
        _n_layers = 61,
        _n_heads = 128,
        _n_kv_heads = 1,
        _kv_lora_rank = 512,
        _key_length_mla = 64,
        _kv_key_length = 576,
        _kv_value_length = 512,
    )
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(61 * CTX * 576 * bpe)
    assert b._kv_step_head_dims_ok()


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_hybrid_quantizes_only_the_attention_layers(kv_type, bpe):
    # Qwen3.5-style: 40 layers, one full-attention layer in 4; the recurrent state stays f32.
    b = _bare(
        _n_layers = 40,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _ssm_inner_size = 4096,
        _ssm_state_size = 128,
        _ssm_group_count = 16,
        _ssm_conv_kernel = 4,
        _full_attention_interval = 4,
    )
    recurrent = b._mamba_recurrent_state_bytes(1)
    assert recurrent > 0
    attn = 10 * CTX * 2 * 512
    assert b._estimate_kv_cache_bytes(CTX, "f16") == attn * 2 + recurrent
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(attn * bpe) + recurrent


def test_hybrid_indexer_keys_follow_the_k_type():
    b = _bare(
        _architecture = "qwen4exp",
        _n_layers = 40,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _ssm_inner_size = 4096,
        _ssm_state_size = 128,
        _ssm_group_count = 16,
        _ssm_conv_kernel = 4,
        _full_attention_interval = 4,
        _indexer_key_length = 128,
        _compress_ratios = [4],
    )
    recurrent = b._mamba_recurrent_state_bytes(1)
    attn = 10 * 2 * 512
    indexer = 10 * 128 * 2
    assert b._estimate_kv_cache_bytes(CTX, "q4_0") == int(CTX * (attn + indexer) * Q4) + recurrent


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_swa_quantizes_both_the_window_and_the_global_layers(kv_type, bpe):
    pattern = [i % 6 != 5 for i in range(30)]
    b = _bare(
        _n_layers = 30,
        _n_heads = 16,
        _n_kv_heads = 8,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _kv_key_length_swa = 128,
        _kv_value_length_swa = 128,
        _sliding_window = 1024,
        _sliding_window_pattern = pattern,
    )
    f16 = b._estimate_kv_cache_bytes(CTX, "f16")
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == pytest.approx(f16 * bpe / 2, rel = 1e-6)


def test_the_draft_kv_stays_at_its_own_type():
    # The draft KV is sized from -ctkd/-ctvd, never -ctk/-ctv, so the main step must not move it.
    b = _bare(
        _n_layers = 41,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _nextn_predict_layers = 1,
    )
    draft = b._mtp_draft_kv_bytes(CTX)
    assert draft == CTX * 2 * 512 * 2
    import inspect

    assert "cache_type_kv" not in inspect.signature(LlamaCppBackend._mtp_draft_kv_bytes).parameters


def test_head_dims_gate():
    assert _bare(_n_layers = 1, _kv_key_length = 128, _kv_value_length = 128)._kv_step_head_dims_ok()
    assert not _bare(_n_layers = 1, _kv_key_length = 80, _kv_value_length = 80)._kv_step_head_dims_ok()
    assert not _bare(
        _n_layers = 1,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _kv_key_length_swa = 72,
    )._kv_step_head_dims_ok()
    assert _bare(_n_layers = 1, _embedding_length = 4096, _n_heads = 32)._kv_step_head_dims_ok()
    assert not _bare(_n_layers = 1)._kv_step_head_dims_ok()


def _runtime(backend) -> dict:
    from routes.inference import _llama_runtime_fields
    return _llama_runtime_fields(backend)


def test_a_stepped_type_is_reported_as_auto_with_the_applied_type_beside_it(tmp_path):
    backend, cmd = _plan(tmp_path, 20)
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd

    assert backend.cache_type_kv is None
    assert backend.effective_cache_type_kv == "q8_0"
    assert backend.cache_type_kv_auto_stepped is True
    fields = _runtime(backend)
    # The frontend echoes cache_type_kv into the next load: it must stay the request.
    assert fields["cache_type_kv"] is None
    assert fields["effective_cache_type_kv"] == "q8_0"
    assert fields["cache_type_kv_auto_stepped"] is True


@pytest.mark.parametrize(
    "weights_gib,load_kwargs,requested,effective",
    [(2, {}, None, None), (30, dict(cache_type_kv = "q8_0"), "q8_0", "q8_0")],
    ids = ["f16_auto", "user_q8"],
)
def test_an_unstepped_load_reports_its_own_type(
    tmp_path, weights_gib, load_kwargs, requested, effective
):
    backend, _cmd = _plan(tmp_path, weights_gib, **load_kwargs)
    fields = _runtime(backend)
    assert fields["cache_type_kv"] == requested
    assert fields["effective_cache_type_kv"] == effective
    assert fields["cache_type_kv_auto_stepped"] is False


def test_a_mixed_running_pair_reports_no_single_type(tmp_path):
    backend, cmd = _plan(tmp_path, 2, extra_args = ("-ctk", "q8_0", "-ctv", "q4_0"))
    assert _flag(cmd, "-ctk") == "q8_0" and _flag(cmd, "-ctv") == "q4_0", cmd

    assert backend.effective_cache_type_kv is None
    assert backend.cache_type_kv_auto_stepped is False


def test_the_same_settings_again_reuse_the_stepped_server(tmp_path):
    backend, _cmd = _plan(tmp_path, 20)
    again = dataclasses.replace(backend.last_load_intent, cache_type_kv = backend.cache_type_kv)
    assert backend._runtime_matches_intent(again, None)
    pinned = dataclasses.replace(backend.last_load_intent, cache_type_kv = "q8_0")
    assert not backend._runtime_matches_intent(pinned, None)


def test_a_reload_with_the_reported_settings_still_steps(tmp_path):
    first, _cmd = _plan(tmp_path / "first", 20)
    assert first.effective_cache_type_kv == "q8_0"
    _second, cmd = _plan(tmp_path / "second", 20, cache_type_kv = first.cache_type_kv)
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


def test_the_kv_step_prefers_a_type_that_keeps_the_floor_on_the_gpu():
    # Qwen3.8-27B on a 15 GB T4: f16 and q8_0 reach the 32K floor only by spilling; q4_0 holds it on the GPU.
    plans = {None: 32768, "q8_0": 32768, "q4_0": 36864}
    spills = {None: True, "q8_0": True, "q4_0": False}
    pick = lambda **kw: load_planner.pick_kv_type(  # noqa: E731
        plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get, **kw
    )
    assert pick(resident_floor = 32768)[0] == "q4_0"
    assert pick()[0] == "q4_0"
    plans["q4_0"] = 24576
    assert pick(resident_floor = 32768)[0] is None
    assert load_planner.pick_kv_type(plans.get, 131072, ("q8_0", "q4_0"))[0] is None


def test_the_kv_step_keeps_a_pick_that_does_not_spill():
    plans = {None: 65536, "q8_0": 131072, "q4_0": 131072}
    spills = {None: True, "q8_0": False, "q4_0": False}
    assert (
        load_planner.pick_kv_type(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0]
        == "q8_0"
    )
    spills[None] = False
    plans[None] = 131072
    assert (
        load_planner.pick_kv_type(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0]
        is None
    )


def test_a_non_reasoning_model_never_trades_context_for_residency():
    plans = {None: 131072, "q8_0": 98304, "q4_0": 120000}
    spills = {None: True, "q8_0": False, "q4_0": False}
    assert (
        load_planner.pick_kv_type(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0]
        is None
    )


# Qwen4 on a CUDA prebuilt with unslothai/llama.cpp#501: q8_0 decodes near f16, so no 131K f16 floor.
QWEN4_TARGET = lc._QWEN4_KV_STEP_AUTO_TARGET_CTX
_CUDA_STEP_ENV = "UNSLOTH_QWEN4_KV_CUDA_STEP"
_NEW_CUDA = {
    "published_repo": "unslothai/llama.cpp",
    "release_tag": "b13029-mix-3d14997",
    "binary_repo": "unslothai/llama.cpp",
    "binary_release_tag": "b13029-mix-3d14997",
    "backend": "cuda",
}
_OLD_CUDA = {
    **_NEW_CUDA,
    "release_tag": "b13019-mix-d3b4684",
    "binary_release_tag": "b13019-mix-d3b4684",
}


def _gate(
    monkeypatch,
    marker,
    caps = None,
    sms = None,
):
    import utils.llama_cpp_freshness as freshness

    monkeypatch.delenv(_CUDA_STEP_ENV, raising = False)
    monkeypatch.setattr(freshness, "read_install_marker", lambda _path: marker)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_cuda_compute_caps",
        staticmethod(lambda: {0: 86} if caps is None else caps),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_cuda_sms", staticmethod(lambda _binary = None: sms)
    )


def _qwen4_plan(
    tmp_path,
    monkeypatch,
    marker,
    *,
    caps = None,
    qwen4 = True,
    cuda_step = False,
    **load_kwargs,
):
    _gate(monkeypatch, marker, caps)
    if cuda_step:
        monkeypatch.setenv(_CUDA_STEP_ENV, "on")
    if qwen4:
        monkeypatch.setattr(LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, _path: True)
    # f16 plans ~150K on this card, q8_0 the whole 262K.
    return _plan(tmp_path, 8, backend_kwargs = dict(native_ctx = QWEN4_TARGET), **load_kwargs)[1]


def test_qwen4_on_a_cuda_501_build_keeps_the_f16_floor_by_default(tmp_path, monkeypatch):
    cmd = _qwen4_plan(tmp_path / "new", monkeypatch, _NEW_CUDA)
    old = _qwen4_plan(tmp_path / "old", monkeypatch, _OLD_CUDA)

    assert _kv(cmd) == (None, None) and 140_000 < _ctx(cmd) < QWEN4_TARGET, cmd
    assert _strip_port(cmd) == _strip_port(old), (cmd, old)


def test_qwen4_on_a_cuda_501_build_steps_to_q8_at_the_whole_target_when_switched_on(
    tmp_path, monkeypatch
):
    cmd = _qwen4_plan(tmp_path / "new", monkeypatch, _NEW_CUDA, cuda_step = True)
    old = _qwen4_plan(tmp_path / "old", monkeypatch, _OLD_CUDA, cuda_step = True)

    assert _kv(cmd) == ("q8_0", "q8_0") and _ctx(cmd) == QWEN4_TARGET, cmd
    # "on" skips the build probe (test_the_cuda_step_switch_forces_either_way), so an old build steps too.
    assert _kv(old) == ("q8_0", "q8_0"), old


@pytest.mark.parametrize(
    "marker, caps",
    [
        (_OLD_CUDA, None),
        ({**_NEW_CUDA, "backend": "rocm"}, None),
        ({**_NEW_CUDA, "backend": "vulkan"}, None),
        ({**_NEW_CUDA, "backend": "metal"}, None),
        (_NEW_CUDA, {0: 61}),
        (None, None),
    ],
    ids = ["old_build", "rocm", "vulkan", "metal", "sm_61", "custom_build"],
)
def test_qwen4_keeps_the_f16_floor_off_a_fast_cuda_build(tmp_path, monkeypatch, marker, caps):
    cmd = _qwen4_plan(tmp_path, monkeypatch, marker, caps = caps)

    assert _kv(cmd) == (None, None) and 140_000 < _ctx(cmd) < QWEN4_TARGET, cmd


@pytest.mark.parametrize(
    "load_kwargs, env",
    [
        (dict(cache_type_kv = "f16"), {}),
        (dict(extra_args = ["--flash-attn", "off"]), {}),
        (dict(gpu_memory_mode = "manual"), {}),
        ({}, {"UNSLOTH_KV_STEP": "off"}),
        ({}, {_CUDA_STEP_ENV: "off"}),
    ],
    ids = ["user_kv", "fa_off", "manual", "kv_step_off", "cuda_step_off"],
)
def test_qwen4_no_step_conditions_hold_on_a_fast_cuda_build(
    tmp_path, monkeypatch, load_kwargs, env
):
    old = _qwen4_plan(tmp_path / "old", monkeypatch, _OLD_CUDA, **load_kwargs)
    new = _qwen4_plan(tmp_path / "new", monkeypatch, _NEW_CUDA, cuda_step = True)
    _gate(monkeypatch, _NEW_CUDA)
    monkeypatch.setenv(_CUDA_STEP_ENV, "on")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cmd = _plan(tmp_path / "gated", 8, backend_kwargs = dict(native_ctx = QWEN4_TARGET), **load_kwargs)[
        1
    ]

    assert _kv(new) == ("q8_0", "q8_0"), new
    assert "q8_0" not in cmd and "q4_0" not in cmd, cmd
    if not env:
        assert _strip_port(cmd) == _strip_port(old), (cmd, old)


def test_qwen4_tensor_parallel_is_not_stepped_on_a_fast_cuda_build(tmp_path, monkeypatch):
    two = [(0, 24_000, 24_576), (1, 24_000, 24_576)]
    _gate(monkeypatch, _NEW_CUDA, caps = {0: 86, 1: 86})
    monkeypatch.setenv(_CUDA_STEP_ENV, "on")
    monkeypatch.setattr(LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, _path: True)
    _, cmd = _plan(
        tmp_path,
        8,
        backend_kwargs = dict(native_ctx = QWEN4_TARGET, memory = two),
        tensor_parallel = True,
    )

    assert "q8_0" not in cmd and "q4_0" not in cmd, cmd


def test_a_non_qwen4_model_is_unchanged_on_a_fast_cuda_build(tmp_path, monkeypatch):
    new = _qwen4_plan(tmp_path / "new", monkeypatch, _NEW_CUDA, qwen4 = False)
    old = _qwen4_plan(tmp_path / "old", monkeypatch, _OLD_CUDA, qwen4 = False)

    assert _kv(new) == (None, None), new
    assert _strip_port(new) == _strip_port(old), (new, old)


def test_the_cuda_step_switch_forces_either_way(tmp_path, monkeypatch):
    _gate(monkeypatch, _OLD_CUDA)
    monkeypatch.setenv(_CUDA_STEP_ENV, "on")
    assert LlamaCppBackend._cuda_quant_kv_decodes_near_f16("/fake/llama-server")
    _gate(monkeypatch, _NEW_CUDA)
    monkeypatch.setenv(_CUDA_STEP_ENV, "off")
    assert not LlamaCppBackend._cuda_quant_kv_decodes_near_f16("/fake/llama-server")


@pytest.mark.parametrize(
    "marker, caps, sms, gpu_ids, expected",
    [
        (_NEW_CUDA, {0: 86}, None, [0], True),
        (_NEW_CUDA, {0: 75}, frozenset({75, 80, 86}), [0], True),
        ({**_NEW_CUDA, "binary_release_tag": "b13500-mix-0000000"}, {0: 90}, None, None, True),
        (_NEW_CUDA, {0: 86, 1: 61}, None, [0, 1], False),
        (_NEW_CUDA, {0: 86, 1: 61}, None, [0], True),
        (_NEW_CUDA, {0: 86}, None, [0, 1], False),
        (_NEW_CUDA, {}, None, [0], False),
        (_NEW_CUDA, {0: 86}, frozenset({61}), [0], False),
        (_OLD_CUDA, {0: 86}, None, [0], False),
        ({"release_tag": "b13029-mix-3d14997", "backend": "cuda"}, {0: 86}, None, [0], False),
        (
            {**_NEW_CUDA, "binary_repo": "ggml-org/llama.cpp", "binary_release_tag": "b13100"},
            {0: 86},
            None,
            [0],
            False,
        ),
        ({**_NEW_CUDA, "binary_release_tag": "b13100"}, {0: 86}, None, [0], False),
        ({**_NEW_CUDA, "backend": "cpu"}, {0: 86}, None, [0], False),
        (None, {0: 86}, None, [0], False),
    ],
    ids = [
        "sm86",
        "sm75",
        "later_build_all_cards",
        "one_old_card",
        "old_card_not_planned",
        "unknown_card",
        "no_caps",
        "pascal_only_bundle",
        "pre_501_build",
        "no_repo",
        "upstream_binaries",
        "bare_tag",
        "cpu_bundle",
        "no_marker",
    ],
)
def test_the_cuda_quant_kv_gate(monkeypatch, marker, caps, sms, gpu_ids, expected):
    _gate(monkeypatch, marker, caps, sms)
    assert (
        LlamaCppBackend._cuda_quant_kv_decodes_near_f16("/fake/llama-server", gpu_ids = gpu_ids)
        is expected
    )


def test_qwen4_per_slot_kv_streams_keep_the_f16_floor_on_a_fast_cuda_build(tmp_path, monkeypatch):
    unified = _qwen4_plan(
        tmp_path / "u",
        monkeypatch,
        _NEW_CUDA,
        cuda_step = True,
        extra_args = ["-np", "4", "--kv-unified"],
    )
    split = _qwen4_plan(
        tmp_path / "s",
        monkeypatch,
        _NEW_CUDA,
        cuda_step = True,
        extra_args = ["-np", "4", "--no-kv-unified"],
    )

    assert _kv(unified) == ("q8_0", "q8_0"), unified
    assert _kv(split) == (None, None), split


_ROCM_F16_ENV = "UNSLOTH_QWEN4_KV_ROCM_F16"
_ROCM_32GB = [(0, 30_000, 32_768)]


def _qwen4_rocm_plan(
    tmp_path,
    monkeypatch,
    *,
    backend = "rocm",
    memory = None,
    qwen4 = True,
    vendors = ("amd",),
    apu_ids = (),
    classified = True,
    extra_args = None,
    env = None,
):
    import utils.llama_cpp_path_settings as path_settings

    _gate(monkeypatch, {**_NEW_CUDA, "backend": "rocm"})
    monkeypatch.setattr(
        path_settings, "host_gpu_vendors", lambda **_k: None if vendors is None else set(vendors)
    )
    monkeypatch.delenv(_ROCM_F16_ENV, raising = False)
    libs = frozenset({"hip"} if backend == "rocm" else {"cuda"})
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda _binary = None: libs)
    )
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(apu_ids))
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_classification_answered", staticmethod(lambda: classified)
    )
    if qwen4:
        monkeypatch.setattr(LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, _path: True)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    tmp_path.mkdir(parents = True, exist_ok = True)
    llama, gguf = _dense_backend(
        tmp_path, weights_gib = 8, native_ctx = QWEN4_TARGET, memory = memory or _ROCM_32GB
    )
    del llama._amd_apu_wants_unified_memory
    return placement._launch(llama, gguf, n_ctx = 0, extra_args = extra_args)["cmd"]


def test_qwen4_on_rocm_keeps_a_resident_f16_plan_past_64k(tmp_path, monkeypatch):
    cmd = _qwen4_rocm_plan(tmp_path / "rocm", monkeypatch)
    cuda = _qwen4_rocm_plan(tmp_path / "cuda", monkeypatch, backend = "cuda")

    assert _kv(cmd) == (None, None), cmd
    assert lc._QWEN4_KV_ROCM_F16_ENOUGH_CTX <= _ctx(cmd) < lc._QWEN4_KV_F16_ENOUGH_CTX, cmd
    assert _kv(cuda) == ("q8_0", "q8_0") and _ctx(cuda) > _ctx(cmd), cuda


def test_qwen4_on_rocm_switched_off_steps_as_before(tmp_path, monkeypatch):
    cuda = _qwen4_rocm_plan(tmp_path / "cuda", monkeypatch, backend = "cuda")
    _qwen4_rocm_plan(tmp_path / "warm", monkeypatch)
    monkeypatch.setenv(_ROCM_F16_ENV, "off")
    cmd = _plan(
        tmp_path / "off", 8, backend_kwargs = dict(native_ctx = QWEN4_TARGET, memory = _ROCM_32GB)
    )[1]

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _strip_port(cmd) == _strip_port(cuda), (cmd, cuda)


def test_qwen4_on_rocm_still_steps_when_f16_falls_short_of_64k(tmp_path, monkeypatch):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, memory = [(0, 21_000, 24_576)])

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


def test_a_non_qwen4_model_on_rocm_is_unchanged(tmp_path, monkeypatch):
    rocm = _qwen4_rocm_plan(tmp_path / "rocm", monkeypatch, qwen4 = False)
    cuda = _qwen4_rocm_plan(tmp_path / "cuda", monkeypatch, backend = "cuda", qwen4 = False)

    assert _strip_port(rocm) == _strip_port(cuda), (rocm, cuda)


def test_the_rocm_f16_floor_needs_f16_on_the_gpu():
    plans = {None: 70_000, "q8_0": 95_000, "q4_0": 120_000}
    spills = {None: False, "q8_0": False, "q4_0": False}
    pick = lambda **kw: load_planner.pick_kv_type(  # noqa: E731
        plans.get, 262144, ("q8_0",), spills_at = spills.get, **kw
    )
    assert pick(f16_enough_resident = 65536)[0] is None
    assert pick()[0] == "q8_0"
    spills[None] = True
    assert pick(f16_enough_resident = 65536)[0] == "q8_0"
    spills[None] = False
    plans[None] = 60_000
    assert pick(f16_enough_resident = 65536)[0] == "q8_0"


@pytest.mark.parametrize(
    "vendors", [("amd", "nvidia"), ("nvidia",), None], ids = ["mixed", "nvidia_only", "unknown"]
)
def test_the_rocm_f16_floor_needs_an_amd_only_host(tmp_path, monkeypatch, vendors):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, vendors = vendors)

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


def test_the_rocm_f16_floor_follows_the_planned_card_beside_an_igpu(tmp_path, monkeypatch):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, memory = [*_ROCM_32GB, (1, 8_000, 0)], apu_ids = (1,))

    assert _kv(cmd) == (None, None), cmd
    assert lc._QWEN4_KV_ROCM_F16_ENOUGH_CTX <= _ctx(cmd) < lc._QWEN4_KV_F16_ENOUGH_CTX, cmd


def test_the_rocm_f16_floor_skips_a_plan_on_an_apu(tmp_path, monkeypatch):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, apu_ids = (0,))

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


def test_the_rocm_f16_floor_needs_the_planned_gpu_classified(tmp_path, monkeypatch):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, classified = False)

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--cpu-moe"], None),
        (["-ot", "exps=CPU"], None),
        (["--n-cpu-moe", "8"], None),
        (None, {"LLAMA_ARG_CPU_MOE": "1"}),
        (None, {"LLAMA_ARG_OVERRIDE_TENSOR": "exps=CPU"}),
    ],
    ids = ["cpu_moe", "override_tensor", "n_cpu_moe", "env_cpu_moe", "env_override_tensor"],
)
def test_the_rocm_f16_floor_skips_weights_pinned_to_cpu(tmp_path, monkeypatch, extra_args, env):
    cmd = _qwen4_rocm_plan(tmp_path, monkeypatch, extra_args = extra_args, env = env)

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [(["--device", "ROCm1"], None), (None, {"LLAMA_ARG_DEVICE": "ROCm1"})],
    ids = ["argv", "env"],
)
def test_the_rocm_f16_floor_skips_a_user_device_pick(tmp_path, monkeypatch, extra_args, env):
    cmd = _qwen4_rocm_plan(
        tmp_path,
        monkeypatch,
        memory = [*_ROCM_32GB, (1, 8_000, 0)],
        apu_ids = (1,),
        extra_args = extra_args,
        env = env,
    )

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
