# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Metal build whose ggml-metal runs Inkling 2's indexed relative bias on the GPU (unslothai/llama.cpp#626,
kill switch string GGML_METAL_FA_INDEXED_BIAS in the library) keeps flash attention on. Detection reads the
build itself and fails closed; the estimate and the launch argv share the answer."""

from __future__ import annotations

import importlib.util
import os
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


_placement = _load("_placement_for_inkling2_metal_idxbias", "test_llama_cpp_placement.py")
_plan = _load("_plan_for_inkling2_metal_idxbias", "test_resolved_flash_attn_plan.py")

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend, _planned_flash_attn_state  # noqa: E402

SWITCH = "UNSLOTH_METAL_INKLING_FA"
KILL = "GGML_METAL_FA_INDEXED_BIAS"
FAKE_BINARY = "/fake/llama-server"
WITH_STRING = b"\x00junk\x00GGML_METAL_FA_INDEXED_BIAS\x00GGML_METAL_FUSION_DISABLE\x00"
WITHOUT_STRING = b"\x00junk\x00GGML_METAL_FUSION_DISABLE\x00GGML_METAL_FA_INDEXED\x00"


@pytest.fixture
def host(monkeypatch, tmp_path):
    """One host: Apple Silicon or not, a Metal build or not, and the files beside llama-server.
    Only names the base tree already has are patched, so the base arm fails on its answer."""
    for name in (SWITCH, KILL, "LLAMA_ARG_FLASH_ATTN", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"):
        monkeypatch.delenv(name, raising = False)
    lib_dir = tmp_path / "build" / "bin"
    lib_dir.mkdir(parents = True)

    def set_host(
        *,
        apple_silicon: bool = True,
        metal_build: bool = True,
        files = None,
        lib_dir_fn = None,
    ):
        monkeypatch.setattr(llama_cpp, "_metal_capable_host", lambda: apple_silicon)
        monkeypatch.setattr(
            LlamaCppBackend, "_build_has_metal", staticmethod(lambda binary = None: metal_build)
        )
        monkeypatch.setattr(
            LlamaCppBackend,
            "_find_llama_server_binary",
            staticmethod(lambda include_denied = False: FAKE_BINARY),
        )
        for name, data in (files or {}).items():
            (lib_dir / name).write_bytes(data)
        monkeypatch.setattr(llama_cpp, "_llama_lib_dir", lib_dir_fn or (lambda binary: lib_dir))
        return lib_dir

    return set_host


def _flash_attn_values(cmd) -> list[str]:
    return [cmd[i + 1] for i, token in enumerate(cmd) if token in ("-fa", "--flash-attn")]


def _launch(tmp_path, **load_kwargs):
    backend, gguf = _plan._tensor_backend(tmp_path, free_mib = 64000)
    backend._architecture = "inkling2"
    seen: list[object] = []
    real = backend._estimate_kv_cache_bytes

    def spy(*args, **kwargs):
        seen.append(kwargs.get("flash_attn"))
        return real(*args, **kwargs)

    backend._estimate_kv_cache_bytes = spy
    captured = _placement._launch(backend, gguf, n_ctx = 32768, **load_kwargs)
    return captured["cmd"], seen, backend


def _assert_agrees(
    tmp_path,
    expected_on: bool,
    planned_cache_types = None,
    **load_kwargs,
):
    """The resolver (installed build), the reserve priced at launch and the argv all say the same."""
    planned = _planned_flash_attn_state(
        architecture = "inkling2", planned_cache_types = planned_cache_types
    )
    cmd, seen, backend = _launch(tmp_path, **load_kwargs)
    assert planned is expected_on
    assert _flash_attn_values(cmd) == ["on" if expected_on else "off"], cmd
    assert seen and all(state is expected_on for state in seen), seen
    assert backend._flash_attn_enabled is expected_on


_METAL_LIBS = ["libggml-metal.dylib", "libggml-metal.0.dylib", "libggml-metal.so", "llama-server"]


class TestDetection:
    @pytest.mark.parametrize("lib_name", _METAL_LIBS)
    def test_a_build_with_the_string_keeps_it_on(self, tmp_path, host, lib_name):
        host(files = {lib_name: WITH_STRING})
        _assert_agrees(tmp_path, True)

    def test_a_build_without_the_string_stays_off(self, tmp_path, host):
        host(files = {"libggml-metal.dylib": WITHOUT_STRING, "llama-server": WITHOUT_STRING})
        _assert_agrees(tmp_path, False)

    def test_the_string_in_an_unrelated_library_does_not_count(self, tmp_path, host):
        host(files = {"libllama.dylib": WITH_STRING, "libggml-cpu.dylib": WITH_STRING})
        _assert_agrees(tmp_path, False)

    def test_a_static_llama_server_found_through_the_real_resolver(
        self, tmp_path, host, monkeypatch
    ):
        lib_dir = host(lib_dir_fn = llama_cpp._llama_lib_dir)
        binary = lib_dir / "llama-server"
        binary.write_bytes(WITH_STRING)
        monkeypatch.setattr(
            LlamaCppBackend,
            "_find_llama_server_binary",
            staticmethod(lambda include_denied = False: str(binary)),
        )
        assert _planned_flash_attn_state(architecture = "inkling2") is True


class TestOverrides:
    @pytest.mark.parametrize("value", ["off", "0", "false"])
    def test_off_keeps_it_off_on_a_build_with_the_string(self, tmp_path, host, monkeypatch, value):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        monkeypatch.setenv(SWITCH, value)
        _assert_agrees(tmp_path, False)

    def test_off_from_the_passed_env(self, host):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        assert _planned_flash_attn_state(architecture = "inkling2", env = {SWITCH: "off"}) is False
        assert _planned_flash_attn_state(architecture = "inkling2", env = {}) is True

    @pytest.mark.parametrize("files", [{}, {"libggml-metal.dylib": WITH_STRING}])
    def test_on_keeps_it_on(self, tmp_path, host, monkeypatch, files):
        host(files = files)
        monkeypatch.setenv(SWITCH, "on")
        _assert_agrees(tmp_path, True)


class TestLlamaCppKillSwitch:
    """llama-server inherits Studio's env; ggml-metal reads it as env == NULL || atoi(env) != 0."""

    @pytest.mark.parametrize("value", ["0", "", " 0", "-0", "off", "false", "00"])
    def test_a_disabling_value_keeps_it_off(self, tmp_path, host, monkeypatch, value):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        monkeypatch.setenv(KILL, value)
        _assert_agrees(tmp_path, False)

    @pytest.mark.parametrize("value", ["1", " 2", "-1", "1abc"])
    def test_an_enabling_value_keeps_it_on(self, tmp_path, host, monkeypatch, value):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        monkeypatch.setenv(KILL, value)
        _assert_agrees(tmp_path, True)

    def test_from_the_passed_env(self, host):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        assert _planned_flash_attn_state(architecture = "inkling2", env = {KILL: "0"}) is False
        assert _planned_flash_attn_state(architecture = "inkling2", env = {KILL: "1"}) is True

    def test_switch_on_still_wins(self, tmp_path, host, monkeypatch):
        host(files = {"libggml-metal.dylib": WITH_STRING})
        monkeypatch.setenv(KILL, "0")
        monkeypatch.setenv(SWITCH, "on")
        _assert_agrees(tmp_path, True)


class TestUnchanged:
    def test_non_metal_hosts_keep_it_on(self, tmp_path, host):
        host(apple_silicon = False, metal_build = False, files = {"libggml-metal.dylib": WITHOUT_STRING})
        _assert_agrees(tmp_path, True)

    def test_a_metal_off_build_on_apple_silicon_keeps_it_on(self, tmp_path, host):
        host(metal_build = False)
        _assert_agrees(tmp_path, True)

    def test_a_quantized_v_cache_keeps_it_on(self, tmp_path, host):
        host(files = {"libggml-metal.dylib": WITHOUT_STRING})
        _assert_agrees(tmp_path, True, planned_cache_types = ("q8_0", "q8_0"), cache_type_kv = "q8_0")


def _raise(_binary):
    raise OSError("unreadable")


class TestFailsClosed:
    def test_a_lib_dir_that_raises(self, host):
        """Resolver only: other launch steps call _llama_lib_dir too and are not under test here."""
        host(lib_dir_fn = _raise)
        assert _planned_flash_attn_state(architecture = "inkling2") is False

    def test_a_missing_lib_dir(self, tmp_path, host):
        missing = tmp_path / "gone"
        host(lib_dir_fn = lambda binary: missing)
        _assert_agrees(tmp_path, False)

    @pytest.mark.skipif(
        sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason = "needs POSIX permissions and a non-root user",
    )
    def test_an_unreadable_library(self, tmp_path, host):
        lib_dir = host(files = {"libggml-metal.dylib": WITH_STRING})
        (lib_dir / "libggml-metal.dylib").chmod(0)
        try:
            _assert_agrees(tmp_path, False)
        finally:
            (lib_dir / "libggml-metal.dylib").chmod(0o644)

    def test_no_installed_binary(self, host, monkeypatch):
        host(files = {"libggml-metal.dylib": WITH_STRING}, lib_dir_fn = llama_cpp._llama_lib_dir)
        monkeypatch.setattr(
            LlamaCppBackend,
            "_find_llama_server_binary",
            staticmethod(lambda include_denied = False: None),
        )
        assert _planned_flash_attn_state(architecture = "inkling2") is False
