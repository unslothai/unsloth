# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 launches with flash attention off on Metal: Metal refuses its FLASH_ATTN_EXT, so
--flash-attn on runs every attention layer on the CPU. The launch and the estimate share the answer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = str(_TESTS_DIR.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


def _load(module_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(module_name, _TESTS_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_placement = _load("_placement_for_inkling2_metal_fa", "test_llama_cpp_placement.py")
_plan = _load("_plan_for_inkling2_metal_fa", "test_resolved_flash_attn_plan.py")

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.llama_cpp import (  # noqa: E402
    LlamaCppBackend,
    _planned_flash_attn_state,
)

NATIVE = _plan.NATIVE
KILL_SWITCH = "UNSLOTH_METAL_INKLING_FA"


@pytest.fixture
def host(monkeypatch):
    """Point the backend probes at one host. Patched on the module and the class, both of which the
    base tree already has, so the base arm fails on its answer rather than on an import."""
    monkeypatch.delenv(KILL_SWITCH, raising = False)
    monkeypatch.delenv("LLAMA_ARG_FLASH_ATTN", raising = False)
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", raising = False)

    def set_host(*, apple_silicon: bool, metal_build: bool):
        monkeypatch.setattr(llama_cpp, "_metal_capable_host", lambda: apple_silicon)
        monkeypatch.setattr(
            LlamaCppBackend, "_build_has_metal", staticmethod(lambda binary = None: metal_build)
        )

    return set_host


def _flash_attn_values(cmd) -> list[str]:
    return [cmd[i + 1] for i, token in enumerate(cmd) if token in ("-fa", "--flash-attn")]


class TestTheResolver:
    @pytest.mark.parametrize("architecture", ["inkling2", "inkling2_loop", " Inkling2 "])
    def test_metal_inkling2_is_planned_off(self, host, architecture):
        host(apple_silicon = True, metal_build = True)
        assert _planned_flash_attn_state(architecture = architecture) is False

    @pytest.mark.parametrize("architecture", [None, "qwen3", "llama", "deepseek2", "gemma4"])
    def test_metal_other_architectures_keep_it_on(self, host, architecture):
        host(apple_silicon = True, metal_build = True)
        assert _planned_flash_attn_state(architecture = architecture) is True

    def test_cuda_rocm_and_vulkan_hosts_keep_it_on(self, host):
        """Linux / Windows hosts (CUDA, HIP, Vulkan) run Inkling's bias in the FA kernel."""
        host(apple_silicon = False, metal_build = False)
        assert _planned_flash_attn_state(architecture = "inkling2") is True

    def test_a_metal_off_build_on_apple_silicon_keeps_it_on(self, host):
        """setup.sh's -DGGML_METAL=OFF fallback runs on the CPU, which has the kernel."""
        host(apple_silicon = True, metal_build = False)
        assert _planned_flash_attn_state(architecture = "inkling2") is True

    @pytest.mark.parametrize("extras", [["-fa", "on"], ["--flash-attn", "on"], ["-fa=1"]])
    def test_a_user_flag_wins(self, host, extras):
        host(apple_silicon = True, metal_build = True)
        assert _planned_flash_attn_state(extras, architecture = "inkling2") is True

    def test_a_user_auto_is_priced_as_off(self, host):
        host(apple_silicon = True, metal_build = True)
        assert _planned_flash_attn_state(["-fa", "auto"], architecture = "inkling2") is False

    @pytest.mark.parametrize("v_type", ["q8_0", "q4_0"])
    def test_a_quantized_v_cache_keeps_it_on(self, host, v_type):
        """llama.cpp refuses a quantized V under -fa off, so the launch must keep on."""
        host(apple_silicon = True, metal_build = True)
        assert (
            _planned_flash_attn_state(planned_cache_types = ("f16", v_type), architecture = "inkling2")
            is True
        )

    @pytest.mark.parametrize("k_type", ["q8_0", "q4_0"])
    def test_a_quantized_k_alone_does_not(self, host, k_type):
        host(apple_silicon = True, metal_build = True)
        assert (
            _planned_flash_attn_state(planned_cache_types = (k_type, "f16"), architecture = "inkling2")
            is False
        )

    @pytest.mark.parametrize("value", ["on", "1", "true"])
    def test_the_kill_switch_restores_on(self, host, monkeypatch, value):
        host(apple_silicon = True, metal_build = True)
        monkeypatch.setenv(KILL_SWITCH, value)
        assert _planned_flash_attn_state(architecture = "inkling2") is True

    def test_the_kill_switch_is_read_from_the_passed_env(self, host):
        host(apple_silicon = True, metal_build = True)
        assert _planned_flash_attn_state(architecture = "inkling2", env = {KILL_SWITCH: "on"}) is True
        assert _planned_flash_attn_state(architecture = "inkling2", env = {KILL_SWITCH: "off"}) is False

    def test_the_inherited_flash_attn_env_loses_to_the_managed_off(self, host):
        """The managed flag is on the argv, which llama.cpp reads after LLAMA_ARG_FLASH_ATTN."""
        host(apple_silicon = True, metal_build = True)
        assert (
            _planned_flash_attn_state(architecture = "inkling2", env = {"LLAMA_ARG_FLASH_ATTN": "on"})
            is False
        )


def _inkling2_backend(tmp_path, architecture: str = "inkling2"):
    backend, gguf = _plan._tensor_backend(tmp_path, free_mib = 64000)
    backend._architecture = architecture
    return backend, gguf


def _launch(
    tmp_path,
    *,
    architecture: str = "inkling2",
    **load_kwargs,
):
    """Launch through load_model and record every flash_attn the KV estimate was priced with."""
    backend, gguf = _inkling2_backend(tmp_path, architecture)
    seen: list[object] = []
    real = backend._estimate_kv_cache_bytes

    def spy(*args, **kwargs):
        seen.append(kwargs.get("flash_attn"))
        return real(*args, **kwargs)

    backend._estimate_kv_cache_bytes = spy
    captured = _placement._launch(backend, gguf, **load_kwargs)
    return captured["cmd"], seen, backend


class TestTheLaunch:
    def test_metal_inkling2_launches_and_prices_off(self, tmp_path, host):
        host(apple_silicon = True, metal_build = True)
        cmd, seen, backend = _launch(tmp_path, n_ctx = 32768)
        assert _flash_attn_values(cmd) == ["off"], cmd
        assert seen and all(state is False for state in seen), seen
        assert backend._flash_attn_enabled is False

    def test_metal_other_architecture_launches_on(self, tmp_path, host):
        host(apple_silicon = True, metal_build = True)
        cmd, seen, _ = _launch(tmp_path, architecture = "qwen3", n_ctx = 32768)
        assert _flash_attn_values(cmd) == ["on"]
        assert seen and all(state is True for state in seen)

    def test_cuda_inkling2_launches_on(self, tmp_path, host):
        host(apple_silicon = False, metal_build = False)
        cmd, seen, _ = _launch(tmp_path, n_ctx = 32768)
        assert _flash_attn_values(cmd) == ["on"]
        assert seen and all(state is True for state in seen)

    def test_the_user_flag_wins(self, tmp_path, host):
        host(apple_silicon = True, metal_build = True)
        cmd, seen, _ = _launch(tmp_path, n_ctx = 32768, extra_args = ["--flash-attn", "on"])
        assert _flash_attn_values(cmd) == ["on"], cmd
        assert seen and all(state is True for state in seen)

    def test_a_quantized_v_cache_launches_on(self, tmp_path, host):
        host(apple_silicon = True, metal_build = True)
        cmd, seen, _ = _launch(tmp_path, n_ctx = 32768, cache_type_kv = "q8_0")
        assert _flash_attn_values(cmd) == ["on"], cmd
        assert seen and all(state is True for state in seen)

    def test_the_kill_switch_launches_on(self, tmp_path, host, monkeypatch):
        host(apple_silicon = True, metal_build = True)
        monkeypatch.setenv(KILL_SWITCH, "on")
        cmd, seen, _ = _launch(tmp_path, n_ctx = 32768)
        assert _flash_attn_values(cmd) == ["on"], cmd
        assert seen and all(state is True for state in seen)

    @pytest.mark.parametrize(
        "load_kwargs",
        [
            {"spec_draft_cache_type": "q8_0"},
            {"extra_args": ["--cache-type-v-draft", "q4_0"]},
            {"extra_args": ["-ctvd=q8_0"]},
        ],
    )
    def test_a_quantized_draft_v_cache_launches_on(self, tmp_path, host, load_kwargs):
        """The draft context shares --flash-attn and refuses a quantized V without it."""
        host(apple_silicon = True, metal_build = True)
        cmd, seen, _ = _launch(tmp_path, n_ctx = 32768, **load_kwargs)
        assert _flash_attn_values(cmd) == ["on"], cmd
        assert seen and all(state is True for state in seen)

    def test_an_inherited_quantized_draft_v_launches_on(self, tmp_path, host, monkeypatch):
        host(apple_silicon = True, metal_build = True)
        monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "q8_0")
        cmd, _, _ = _launch(tmp_path, n_ctx = 32768)
        assert _flash_attn_values(cmd) == ["on"], cmd

    @pytest.mark.parametrize(
        "load_kwargs",
        [{"spec_draft_cache_type": "f16"}, {"extra_args": ["--cache-type-k-draft", "q8_0"]}],
    )
    def test_an_unquantized_draft_v_still_launches_off(self, tmp_path, host, load_kwargs):
        host(apple_silicon = True, metal_build = True)
        cmd, _, _ = _launch(tmp_path, n_ctx = 32768, **load_kwargs)
        assert _flash_attn_values(cmd) == ["off"], cmd

    def test_the_off_price_is_the_costlier_one(self, tmp_path):
        """Reachability: without flash attention V is padded, so the two states price apart."""
        backend, _ = _inkling2_backend(tmp_path, "qwen3")
        on = backend._estimate_kv_cache_bytes(NATIVE, "f16", flash_attn = True)
        off = backend._estimate_kv_cache_bytes(NATIVE, "f16", flash_attn = False)
        assert off >= on
