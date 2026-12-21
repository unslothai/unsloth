# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default-on ROCm pins for one discrete RDNA3.0 / RDNA4 GPU: unslothai/llama.cpp#589 (input batching, every model)
and #680 (Gemma-4 MoE scale reduce)."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

IB = "GGML_CUDA_INPUT_BATCH"
SR = "GGML_CUDA_MOE_SCALE_REDUCE"


def _lib(
    path,
    keys,
    name = "libggml-hip.so",
):
    path.mkdir(parents = True, exist_ok = True)
    (path / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return path


def _pin(
    tmp_path,
    *,
    keys = (IB, SR),
    env = None,
    switch_env = None,
    **kw,
):
    args = dict(gpu_backend = "rocm", single_gpu = True, arch = "gfx1201", gemma4 = True)
    args.update(kw)
    lib = _lib(tmp_path / ("lib_" + "_".join(keys)), keys)
    return lc._hip_pin_env(dict(env or {}), lib_dir = lib, switch_env = switch_env or {}, **args)


@pytest.mark.parametrize(
    "arch, ok",
    [
        ("gfx1100", True),
        ("gfx1101", True),
        ("gfx1102", True),
        ("gfx1103", True),
        ("gfx1200", True),
        ("gfx1201", True),
        ("gfx1201:sramecc-:xnack-", True),
        ("GFX1100", True),
        ("gfx1030", False),
        ("gfx1150", False),
        ("gfx1151", False),
        ("gfx906", False),
        ("gfx11000", False),
        ("", False),
        (None, False),
    ],
)
def test_measured_arch_gate(arch, ok):
    assert lc._hip_pin_arch_measured(arch) is ok


def test_gemma_on_rdna4_gets_both(tmp_path):
    assert _pin(tmp_path) == {IB: "1", SR: "1"}


def test_other_models_get_input_batch_only(tmp_path):
    assert _pin(tmp_path, gemma4 = False, arch = "gfx1100") == {IB: "1"}


@pytest.mark.parametrize("backend", ["cuda", "vulkan", "unified", "metal", "sycl"])
def test_only_rocm(tmp_path, backend):
    asked = []
    out = _pin(tmp_path, gpu_backend = backend, arch = lambda: asked.append(1) or "gfx1100")
    assert out is None
    assert not asked  # the arch probe (torch) is never touched off ROCm


def test_multi_gpu_and_unknown_arch(tmp_path):
    asked = []
    assert _pin(tmp_path, single_gpu = False, arch = lambda: asked.append(1) or "gfx1100") is None
    assert not asked
    assert _pin(tmp_path, arch = None) is None
    assert _pin(tmp_path, arch = lambda: None) is None
    assert _pin(tmp_path, arch = "gfx1151") is None  # Strix Halo: not measured
    assert _pin(tmp_path, arch = lambda: "gfx1100") == {IB: "1", SR: "1"}


def test_library_must_read_each_variable(tmp_path):
    assert _pin(tmp_path, keys = (IB,)) == {IB: "1"}
    assert _pin(tmp_path, keys = (SR,)) == {SR: "1"}
    asked = []
    assert _pin(tmp_path, keys = (), arch = lambda: asked.append(1) or "gfx1100") is None
    assert not asked  # a library without the markers never triggers the torch arch probe


def test_cuda_library_does_not_count(tmp_path):
    lib = _lib(tmp_path / "cudaonly", (IB, SR), name = "libggml-cuda.so")
    out = lc._hip_pin_env(
        {},
        gpu_backend = "rocm",
        single_gpu = True,
        arch = "gfx1100",
        gemma4 = True,
        lib_dir = lib,
        switch_env = {},
    )
    assert out is None


@pytest.mark.parametrize("value", ["0", "1", "", "off"])
def test_user_value_kept(tmp_path, value):
    assert _pin(tmp_path, env = {IB: value, SR: value}) is None


def test_user_value_kept_per_variable(tmp_path):
    assert _pin(tmp_path, env = {IB: "0"}) == {IB: "0", SR: "1"}


def test_kill_switches(tmp_path):
    assert _pin(tmp_path, switch_env = {"UNSLOTH_HIP_INPUT_BATCH": "0"}) == {SR: "1"}
    assert _pin(tmp_path, switch_env = {"UNSLOTH_GEMMA_MOE_SCALE_REDUCE": "off"}) == {IB: "1"}
    both_off = {"UNSLOTH_HIP_INPUT_BATCH": "off", "UNSLOTH_GEMMA_MOE_SCALE_REDUCE": "0"}
    assert _pin(tmp_path, switch_env = both_off) is None


def test_env_passthrough(tmp_path):
    out = _pin(tmp_path, env = {"HIP_VISIBLE_DEVICES": "0", "OTHER": "x"})
    assert out == {"HIP_VISIBLE_DEVICES": "0", "OTHER": "x", IB: "1", SR: "1"}


def test_listed_card_requires_one_unfiltered_device():
    listed = [("ROCm0", "AMD Radeon RX 9060 XT (16304 MiB, 16236 MiB free)")]
    rows = lc.LlamaCppBackend._hip_listed_discrete_rows(listed)
    assert lc._hip_listed_pin_card(listed, rows)
    assert not lc._hip_listed_pin_card(listed + [("ROCm1", "APU")], rows)
    assert not lc._hip_listed_pin_card([("ROCm1", listed[0][1])], rows)
    assert not lc._hip_listed_pin_card(None, [])
    assert not lc._hip_listed_pin_card(listed, [dict(rows[0], total_mib = 8192)])
    assert not lc._hip_listed_pin_card(listed, [dict(rows[0], name = "AMD Radeon Graphics")])


def test_listed_card_only_fills_a_missing_arch(tmp_path):
    def pin(**kw):
        return _pin(tmp_path, arch = lambda: None, listed = True, **kw)

    assert pin() == {IB: "1", SR: "1"}
    assert pin(gemma4 = False) == {IB: "1"}
    assert pin(single_gpu = False) is None
    assert pin(gpu_backend = "vulkan") is None
    assert pin(keys = ()) is None
    assert pin(keys = (IB,)) == {IB: "1"}
    assert pin(env = {IB: "0"}) == {IB: "0", SR: "1"}
    assert pin(switch_env = {"UNSLOTH_HIP_INPUT_BATCH": "0"}) == {SR: "1"}
    assert pin(env = {"HIP_VISIBLE_DEVICES": "1"}) is None
    assert pin(env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"}) is None
    assert _pin(tmp_path, arch = "gfx1151", listed = True) is None


def test_listed_pin_is_local_to_one_load(monkeypatch):
    import core.training.worker  # noqa: F401 - import before simulating a chat-only install

    backend = lc.LlamaCppBackend
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(lc, "_HIP_ORDINAL_MASK_ENV", ("TEST_HIP_MASK",))
    monkeypatch.setattr(lc, "_hip_inventory_cache", {})
    monkeypatch.setenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", "1")
    monkeypatch.setattr(backend, "_installed_ggml_backends", staticmethod(lambda b: {"hip"}))
    listed = [("ROCm0", "AMD Radeon RX 7900 XTX (24560 MiB, 23100 MiB free)")]
    monkeypatch.setattr(backend, "_run_list_device_rows", staticmethod(lambda b: listed))
    with lc._load_probe_memo_scope():
        assert backend.hip_device_inventory("server")
        lc._arm_load_probe_memo()
        assert lc._LOAD_PROBE_STATE.hip_pin_cards == {"server": True}
    with lc._load_probe_memo_scope():
        assert not lc._LOAD_PROBE_STATE.hip_pin_cards
        # A second discrete card (an iGPU beside it is hidden and pinned past instead).
        listed.append(("ROCm1", "AMD Radeon RX 7600 (8176 MiB, 8000 MiB free)"))
        backend.hip_device_inventory("server")
        assert lc._LOAD_PROBE_STATE.hip_pin_cards == {"server": False}


def test_listed_pin_cards_on_by_default():
    with lc._load_probe_memo_scope():
        assert lc._LOAD_PROBE_STATE.hip_pin_cards == {}


def test_pins_logged_once(monkeypatch):
    seen = []
    monkeypatch.setattr(lc, "_HIP_PINS_LOGGED", set())
    monkeypatch.setattr(lc.logger, "info", lambda *a, **k: seen.append("info"))
    monkeypatch.setattr(lc.logger, "debug", lambda *a, **k: seen.append("debug"))
    lc._log_hip_pins_once([IB, SR])
    lc._log_hip_pins_once([IB, SR])
    lc._log_hip_pins_once([IB])
    assert seen == ["info", "debug", "info"]


def test_launch_path_calls_it():
    # whitespace-free: the formatter splits the lambda over several lines
    src = re.sub(r"\s+", "", inspect.getsource(lc))
    assert "else_hip_pin_env(" in src
    # one GPU only, and the arch probe is deferred to a callable
    assert "len(_pin_gpu_ids)!=1" in src
    assert "arch=lambda_i=_pin_gpu_ids[0]:self._rocm_arch_by_physical_id().get(_i)" in src
    # the listed fallback needs one unmasked GPU and this load's own inventory, with no opt-in switch
    assert 'listed=(os.name!="nt"and_pin_gpu_ids==[0]andlen(_detected_gpus)==1' in src
    assert "UNSLOTH_HIP_LISTED_FLAGS" not in src
