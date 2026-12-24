# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto context on a machine with no GPU fits host RAM instead of the model's native window."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_placement_harness_cpu_auto_ctx", _TESTS_DIR / "test_llama_cpp_placement.py"
)
_placement = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_placement)

from core.inference.llama_cpp import _FIT_MIN_CTX, _HOST_RAM_HEADROOM_MIB, LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
WEIGHTS = int(2.5 * GIB)
COMPUTE = 512 * MIB
NATIVE = 262144


def _qwen3_4b_header(backend, native):
    def read(_path):
        backend._context_length = native
        backend._n_layers = 36
        backend._n_kv_heads = 8
        backend._n_heads = 32
        backend._embedding_length = 2560
        backend._kv_key_length = 128
        backend._kv_value_length = 128

    return read


def _cpu_load(
    tmp_path,
    monkeypatch,
    *,
    available_mib,
    native = NATIVE,
    cpu_only_build = True,
    vulkan_lists_no_gpu = False,
    total_mib = None,
    kv_unified = False,
    cards = (),
    **load_kwargs,
):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_host_memory_capacity_mib",
        staticmethod(lambda: total_mib if total_mib is not None else available_mib),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_binary_ships_no_gpu_backend",
        staticmethod(lambda *_a, **_kw: cpu_only_build),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_vulkan_only_build_lists_no_gpu",
        staticmethod(lambda *_a, **_kw: vulkan_lists_no_gpu),
    )
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    monkeypatch.setattr("utils.hardware.is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: available_mib)
    )
    backend, gguf = _placement._backend(tmp_path, vulkan = False, memory = list(cards))
    del backend._can_estimate_kv
    backend._read_gguf_metadata = _qwen3_4b_header(backend, native)
    backend._get_gguf_size_bytes = lambda _path: WEIGHTS
    backend._estimate_compute_buffer_bytes = lambda **_kw: COMPUTE
    backend._compute_buffer_ctx_bytes = lambda *_a, **_kw: 0
    if kv_unified:
        caps = {**backend.probe_server_capabilities(), "supports_kv_unified": True}
        backend.probe_server_capabilities = lambda _binary = None: caps
    result = _placement._launch(backend, gguf, **load_kwargs)
    backend._blind_test_last_cmd = list(result["cmd"])
    return backend, int(_placement._launched(result, "-c"))


def test_auto_on_a_roomy_cpu_host_does_not_reserve_the_whole_native_window(tmp_path, monkeypatch):
    # 36 GB of KV at the native 262144 against a 32 GB share of 64 GB: past the 65536 floor, short of native.
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 64 * 1024, n_ctx = 0)
    assert 65536 < ctx < NATIVE
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= 32 * 1024 * MIB


def test_auto_on_a_16gb_cpu_host_keeps_the_65536_floor(tmp_path, monkeypatch):
    # Weights + KV at 65536 (about 12 GB) already exceed half of 16 GB: no raise, the floor fitted to free RAM.
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 15 * 1024, total_mib = 16 * 1024, n_ctx = 0
    )
    assert ctx == 65536


def test_auto_on_a_large_cpu_host_gets_the_native_window(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 120 * 1024, total_mib = 128 * 1024, n_ctx = 0
    )
    assert ctx == NATIVE


def test_the_raise_never_goes_below_the_old_floor_on_a_busy_host(tmp_path, monkeypatch):
    # Little free RAM on a big box: the share is not the binding limit, free RAM is.
    backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 20 * 1024, total_mib = 256 * 1024, n_ctx = 0
    )
    assert ctx >= 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (20 * 1024 - _HOST_RAM_HEADROOM_MIB) * MIB


def test_auto_on_a_small_cpu_host_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0)
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


GTX_970 = (0, 2886, 4096)
GPU_16 = (0, 15000, 16384)


def _planned_flags(cmd):
    out, args = [], iter(cmd)
    for arg in args:
        if arg in ("--port", "--api-key-file"):
            next(args)
        else:
            out.append(arg)
    return out


@pytest.mark.parametrize("available_mib", [4 * 1024, 8 * 1024, 64 * 1024])
def test_a_card_a_cpu_only_build_cannot_use_does_not_shape_the_plan(
    tmp_path, monkeypatch, available_mib
):
    """#25136: a GTX 970 beside a CPU-only build had the context sized to its VRAM."""
    monkeypatch.setattr(_placement, "_write_gguf", lambda _path: tmp_path / "model.gguf")
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    without, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0)
    beside, card_ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0, cards = [GTX_970]
    )
    assert card_ctx == ctx
    assert _planned_flags(beside._blind_test_last_cmd) == _planned_flags(
        without._blind_test_last_cmd
    )


def test_an_unusable_card_is_still_reported(tmp_path, monkeypatch):
    monkeypatch.setattr("core.inference.llama_cpp.llama_saw_gpu_device", lambda _lines: False)
    available = {"available_mib": 16 * 1024, "n_ctx": 0}
    card, bare = tmp_path / "card", tmp_path / "bare"
    card.mkdir()
    bare.mkdir()
    beside, _ctx = _cpu_load(card, monkeypatch, cards = [GTX_970], **available)
    assert beside.gpu_backend_unavailable is True
    # False, not None: training only spares a server known to hold no GPU.
    assert beside._gpu_offload_active is False
    without, _ctx = _cpu_load(bare, monkeypatch, **available)
    assert without.gpu_backend_unavailable is False


def test_the_llama_server_probe_lists_no_card_for_a_cpu_only_build(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    (tmp_path / "libggml-cpu.so").write_bytes(b"")
    (tmp_path / "ggml-cpu.dll").write_bytes(b"")
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    monkeypatch.setattr(
        "utils.hardware.mig.visible_devices",
        lambda **_kw: [{"index": 0, "memory_free_mib": 2886, "memory_total_mib": 4096}],
    )
    for state in ("_MIG_DEVICE_SNAPSHOT", "_GPU_IDS_ARE_PCI_INDICES"):
        monkeypatch.setattr(LlamaCppBackend, state, None, raising = False)
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    probe = LlamaCppBackend._get_gpu_memory
    assert probe(str(binary), for_llama_server = True) == []
    assert probe(str(binary)) == [GTX_970]


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


@pytest.fixture
def fresh_verdicts(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_listed_gpu_verdicts", {})
    monkeypatch.setattr(LlamaCppBackend, "_gpuless_loads", set())


@pytest.fixture
def cache_ram_build(monkeypatch, fresh_verdicts):
    real = LlamaCppBackend.probe_server_capabilities
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {**real(binary), "supports_cache_ram": True}),
    )


@pytest.mark.parametrize("via_env", [False, True])
def test_remote_rpc_servers_keep_the_slots_and_the_prompt_cache(
    tmp_path, monkeypatch, cache_ram_build, via_env
):
    load = {"n_ctx": 0, "n_parallel": 4, "n_parallel_from_default": True, "kv_unified": True}
    monkeypatch.delenv("LLAMA_ARG_RPC", raising = False)
    if via_env:
        monkeypatch.setenv("LLAMA_ARG_RPC", "10.0.0.2:50052")
    else:
        load["extra_args"] = ["--rpc", "10.0.0.2:50052"]
    backend, _ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 4 * 1024, **load)
    cmd = backend._blind_test_last_cmd
    assert _flag(cmd, "--parallel") == "4" and _flag(cmd, "--cache-ram") != "0"


@pytest.mark.parametrize("cards", [(), (GTX_970,)])
def test_a_cpu_plan_over_free_ram_drops_the_prompt_cache_and_extra_slots(
    tmp_path, monkeypatch, cache_ram_build, cards
):
    load = {"n_ctx": 0, "n_parallel": 4, "n_parallel_from_default": True, "cards": cards}
    load["kv_unified"] = True
    tight, roomy = tmp_path / "tight", tmp_path / "roomy"
    tight.mkdir()
    roomy.mkdir()
    backend, ctx = _cpu_load(tight, monkeypatch, available_mib = 4 * 1024, **load)
    cmd = backend._blind_test_last_cmd
    assert (ctx, _flag(cmd, "--parallel"), _flag(cmd, "--cache-ram")) == (_FIT_MIN_CTX, "1", "0")
    backend, _ctx = _cpu_load(roomy, monkeypatch, available_mib = 64 * 1024, **load)
    cmd = backend._blind_test_last_cmd
    assert _flag(cmd, "--parallel") == "4" and _flag(cmd, "--cache-ram") != "0"


def test_a_cpu_load_that_cannot_be_priced_keeps_the_default_prompt_cache(monkeypatch):
    backend = LlamaCppBackend()
    monkeypatch.setattr("utils.hardware.is_apple_silicon", lambda: False)
    monkeypatch.setattr(backend, "_host_ram_budget_mib", lambda: 64 * 1024)
    fit = {"model_size": WEIGHTS, "host_only_bytes": 0, "kv_sized": False, "gpus": []}
    assert backend._sized_cache_ram_mib(fit, 0, cpu_build = True) is None
    monkeypatch.setattr(backend, "_host_ram_budget_mib", lambda: 4 * 1024)
    assert backend._sized_cache_ram_mib({**fit, "kv_sized": True}, 0, cpu_build = True) == 0
    assert backend._sized_cache_ram_mib({**fit, "kv_sized": True}, 0) is None


def test_windows_refuses_no_load_on_a_computer_without_a_card(
    tmp_path, monkeypatch, fresh_verdicts
):
    asked = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_host_commit_refusal",
        lambda self, *_a, child_has_no_gpu = False, **_k: asked.append(child_has_no_gpu),
    )
    for name, cards in (("bare", ()), ("card", (GTX_970,))):
        (tmp_path / name).mkdir()
        _cpu_load(tmp_path / name, monkeypatch, available_mib = 3 * 1024, n_ctx = 0, cards = cards)
    assert asked == [False, True]


def test_a_slot_count_the_user_set_is_kept_on_a_cpu_build(tmp_path, monkeypatch, fresh_verdicts):
    load = {"available_mib": 4 * 1024, "n_ctx": 0, "n_parallel": 4, "kv_unified": True}
    backend, _ctx = _cpu_load(tmp_path, monkeypatch, **load)
    assert _flag(backend._blind_test_last_cmd, "--parallel") == "4"


def test_the_shortfall_message_of_a_cpu_load_names_system_ram(tmp_path, monkeypatch):
    backend = LlamaCppBackend()
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    backend._gguf_read_bytes = lambda *_a, **_k: WEIGHTS
    backend._lazy_read_host_bytes = lambda *_a, **_k: 0
    argv = ["llama-server", "-m", str(gguf)]
    say = lambda mib: backend._launch_host_shortfall_message(  # noqa: E731
        argv, [], {}, child_has_no_gpu = True, avail_mib = mib
    )
    assert "llama.cpp runs it on the CPU" in say(4 * 1024) and "GPU memory" not in say(4 * 1024)
    assert say(8 * 1024) is None


@pytest.mark.parametrize(
    "files, rows, cannot, probes",
    [
        (("libggml-base.so", "libggml-cpu.so", "libggml-cuda.so"), [], False, 0),
        (("libggml-base.so.1", "libggml-cpu-zen4.so"), [], True, 1),
        (("libggml-base.so.1", "libggml-cpu-zen4.so"), None, True, 1),
        (("libggml-base.so", "libggml-cpu.so"), [("WebGPU0", "GTX")], False, 1),
        (("libggml-base.so", "libggml-cpu.so"), [("BLAS", "OpenBLAS")], True, 1),
        # Static builds (setup.ps1's source build): only the build itself can say.
        ((), [], True, 1),
        ((), [("CUDA0", "GTX")], False, 1),
        ((), None, False, 1),
    ],
)
def test_only_a_build_that_lists_no_gpu_is_planned_for_the_cpu(
    tmp_path, monkeypatch, fresh_verdicts, files, rows, cannot, probes
):
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    monkeypatch.setattr("core.inference.llama_cpp.sys.platform", "linux")
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    binary = tmp_path / "llama-server"
    for name in ("llama-server", *files):
        (tmp_path / name).write_bytes(b"")
    asked = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_list_device_rows",
        staticmethod(lambda *_a, **_k: asked.append(1) or rows),
    )
    assert LlamaCppBackend._build_cannot_use_gpu(str(binary)) is cannot
    assert len(asked) == probes
    if rows is not None:
        assert LlamaCppBackend._build_cannot_use_gpu(str(binary)) is cannot
        assert len(asked) == probes  # remembered


@pytest.mark.parametrize("extra, asked_again", [((), False), (("libggml-webgpu.so",), True)])
def test_only_known_cpu_libraries_keep_a_no_gpu_answer(
    tmp_path, monkeypatch, fresh_verdicts, extra, asked_again
):
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    monkeypatch.setattr("core.inference.llama_cpp.sys.platform", "linux")
    monkeypatch.setattr("core.inference.llama_cpp._NO_GPU_LISTED_TTL_S", 0.0)
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    for name in ("llama-server", "libggml.so", "libggml-base.so", "libggml-cpu-zen4.so", *extra):
        (tmp_path / name).write_bytes(b"")
    rows = []
    monkeypatch.setattr(
        LlamaCppBackend, "_run_list_device_rows", staticmethod(lambda *_a, **_k: list(rows))
    )
    binary = str(tmp_path / "llama-server")
    assert LlamaCppBackend._build_cannot_use_gpu(binary) is True
    rows.append(("WebGPU0", "GTX"))
    assert LlamaCppBackend._build_cannot_use_gpu(binary) is not asked_again


@pytest.fixture
def gpuless_build(tmp_path, monkeypatch, fresh_verdicts):
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    monkeypatch.setattr("core.inference.llama_cpp.llama_saw_gpu_device", lambda _lines: False)
    listed = []
    monkeypatch.setattr(
        LlamaCppBackend, "_run_list_device_rows", staticmethod(lambda *_a, **_k: list(listed))
    )
    monkeypatch.setattr(
        "core.inference.llama_cpp._llama_lib_dir", lambda _binary: tmp_path / "libs"
    )
    (tmp_path / "libs").mkdir()
    for name in ("libggml-base.so", "libggml-cpu.so", "libggml-cuda.so"):
        (tmp_path / "libs" / name).write_bytes(b"")
    return listed


@pytest.mark.parametrize("cancel", ["unload", "flag"])
def test_a_cancel_before_the_second_load_is_not_lost(tmp_path, monkeypatch, gpuless_build, cancel):
    """An unload, or a load of another engine (which only sets the flag), must stay in force."""
    real = LlamaCppBackend.load_model
    loads = []

    def cancelled_at_the_second(self, *a, **k):
        entry = [self, None]
        loads.append(entry)
        if len(loads) == 2:
            self.unload_model() if cancel == "unload" else self._cancel_event.set()
        entry[1] = real(self, *a, **k)
        return entry[1]

    monkeypatch.setattr(LlamaCppBackend, "load_model", cancelled_at_the_second)
    load = {"available_mib": 4 * 1024, "n_ctx": 0, "cards": (GPU_16,), "cpu_only_build": False}
    with pytest.raises(AssertionError):
        _cpu_load(tmp_path, monkeypatch, **load)
    backend = loads[0][0]
    assert [loaded for _self, loaded in loads] == [False, False]
    assert backend._process is None and not backend._healthy


@pytest.mark.parametrize("cards", [(GPU_16,), (GPU_16, (1, 11000, 12288))])
def test_a_gpu_backend_that_finds_no_device_is_planned_again_for_the_cpu(
    tmp_path, monkeypatch, gpuless_build, cards
):
    listed = gpuless_build
    plans = []
    real = LlamaCppBackend.load_model

    def counted(self, intent, *a, **k):
        plans.append(self._build_cannot_use_gpu("/fake/llama-server"))
        return real(self, intent, *a, **k)

    monkeypatch.setattr(LlamaCppBackend, "load_model", counted)
    load = {"available_mib": 4 * 1024, "n_ctx": 0, "cards": cards, "cpu_only_build": False}
    backend, ctx = _cpu_load(tmp_path, monkeypatch, **load)
    assert plans == [False, True]
    assert ctx == _FIT_MIN_CTX and backend.gpu_backend_unavailable is True
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, **load)
    assert plans[2:] == [True] and ctx == _FIT_MIN_CTX
    listed.append(("CUDA0", "GTX"))
    monkeypatch.setattr("core.inference.llama_cpp._NO_GPU_LISTED_TTL_S", 0.0)
    assert LlamaCppBackend._build_cannot_use_gpu("/fake/llama-server") is False
    assert LlamaCppBackend._gpuless_loads == set()


def test_auto_never_grows_the_context_as_free_ram_shrinks(tmp_path, monkeypatch):
    ctxs = []
    for gib in (8, 6, 5, 4, 3):
        home = tmp_path / str(gib)
        home.mkdir()
        ctxs.append(_cpu_load(home, monkeypatch, available_mib = gib * 1024, n_ctx = 0)[1])
    assert ctxs == sorted(ctxs, reverse = True)
    assert ctxs[-1] <= _FIT_MIN_CTX


def test_a_shorter_native_window_keeps_its_own_length(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 64 * 1024, native = 40960, n_ctx = 0)
    assert ctx == 40960


@pytest.mark.parametrize("available_mib", [8 * 1024, 64 * 1024])
def test_an_explicit_context_is_launched_as_asked(tmp_path, monkeypatch, available_mib):
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 131072)
    assert ctx == 131072


@pytest.mark.parametrize("via_env", [False, True])
def test_rpc_offload_is_not_sized_against_coordinator_ram(tmp_path, monkeypatch, via_env):
    if via_env:
        monkeypatch.setenv("LLAMA_ARG_RPC", "10.0.0.2:50052")
        extra = {}
    else:
        monkeypatch.delenv("LLAMA_ARG_RPC", raising = False)
        extra = {"extra_args": ["--rpc", "10.0.0.2:50052"]}
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 8 * 1024, n_ctx = 0, **extra)
    assert ctx == NATIVE


# #21554: a Chat only install (no torch) on a Radeon 780M host without amd-smi lists no GPU on its HIP
# build. Auto launched the native 1048576 window with 4 slots; the GTT the HIP device reports as VRAM is
# host RAM, so --fit placed 25 GB of KV there and the OOM killer took the desktop app with it.
QWEN4_NATIVE = 1048576


def _blind_load(
    tmp_path,
    monkeypatch,
    *,
    reasoning = False,
    sycl = False,
    **kwargs,
):
    monkeypatch.delenv("LLAMA_ARG_RPC", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_is_sycl_only_backend", staticmethod(lambda *_a, **_kw: sycl)
    )
    if reasoning:
        read = _qwen3_4b_header

        def _header(backend, native):
            inner = read(backend, native)

            def _read(path):
                inner(path)
                backend._supports_reasoning = True

            return _read

        monkeypatch.setattr(_this_module(), "_qwen3_4b_header", _header)
    kwargs.setdefault("native", QWEN4_NATIVE)
    kwargs.setdefault("cpu_only_build", False)
    return _cpu_load(tmp_path, monkeypatch, **kwargs)


def _this_module():
    import sys
    return sys.modules[__name__]


@pytest.mark.parametrize("available_mib", [8 * 1024, 30 * 1024, 120 * 1024])
def test_an_empty_gpu_probe_on_a_gpu_build_caps_auto_to_host_ram(
    tmp_path, monkeypatch, available_mib
):
    backend, ctx = _blind_load(
        tmp_path, monkeypatch, available_mib = available_mib, total_mib = 128 * 1024, n_ctx = 0
    )
    # Never the native window, never past the 65536 floor (RAM may not describe where the KV lands).
    assert _FIT_MIN_CTX <= ctx <= 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


def test_a_blind_plan_keeps_the_per_slot_floor_of_a_reasoning_model(tmp_path, monkeypatch):
    backend, ctx = _blind_load(
        tmp_path,
        monkeypatch,
        reasoning = True,
        kv_unified = True,
        available_mib = 30 * 1024,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
    )
    assert ctx == 65536
    result = backend._blind_test_last_cmd
    assert int(result[result.index("--parallel") + 1]) == 2
    assert backend._slots_cut_for_host_ram is True


def test_a_blind_plan_keeps_slots_the_user_set(tmp_path, monkeypatch):
    backend, ctx = _blind_load(
        tmp_path,
        monkeypatch,
        reasoning = True,
        kv_unified = True,
        available_mib = 30 * 1024,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = False,
    )
    assert ctx == 65536
    result = backend._blind_test_last_cmd
    assert int(result[result.index("--parallel") + 1]) == 4


@pytest.mark.parametrize("available_mib", [8 * 1024, 64 * 1024])
def test_a_blind_plan_launches_an_explicit_context_as_asked(tmp_path, monkeypatch, available_mib):
    _backend, ctx = _blind_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 131072)
    assert ctx == 131072


@pytest.mark.parametrize("value", ["off", "0"])
def test_the_blind_plan_cap_has_a_kill_switch(tmp_path, monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_BLIND_PLAN_CTX_CAP", value)
    _backend, ctx = _blind_load(tmp_path, monkeypatch, available_mib = 8 * 1024, n_ctx = 0)
    assert ctx == QWEN4_NATIVE


def test_a_sycl_build_keeps_the_unsized_launch(tmp_path, monkeypatch):
    # SYCL is never probed: --fit on sizes the SYCL device itself.
    _backend, ctx = _blind_load(tmp_path, monkeypatch, sycl = True, available_mib = 8 * 1024, n_ctx = 0)
    assert ctx == QWEN4_NATIVE


def test_a_blind_plan_with_rpc_is_not_sized_against_coordinator_ram(tmp_path, monkeypatch):
    _backend, ctx = _blind_load(
        tmp_path,
        monkeypatch,
        available_mib = 8 * 1024,
        n_ctx = 0,
        extra_args = ["--rpc", "10.0.0.2:50052"],
    )
    assert ctx == QWEN4_NATIVE


# Intel macOS VMs (GitHub macos-15-intel): the paravirtual Metal pin turns Auto into manual/0, and the CPU-only
# sizing was skipped for "manual", so Auto launched the native 262144 window (27B IQ2: 16.6 GB of KV on a 14 GB
# runner, 657 s load, 0.6 tok/s).
def _paravirtual(monkeypatch):
    import core.inference.llama_cpp as llama_cpp
    monkeypatch.setattr(llama_cpp, "_metal_device_is_paravirtual", lambda: True)


def test_auto_on_a_paravirtual_mac_is_sized_like_any_cpu_host(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 15 * 1024, total_mib = 16 * 1024, n_ctx = 0
    )
    assert ctx == 65536


def test_auto_on_a_small_paravirtual_mac_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0)
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


def test_an_explicit_context_on_a_paravirtual_mac_is_launched_as_asked(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 8 * 1024, n_ctx = 131072)
    assert ctx == 131072


# GitHub runners: the Vulkan build on a box with no GPU (or Mesa llvmpipe only) launched -c 262144 unsized,
# where the CPU build of the same release launched 65536 fitted to RAM.
def test_a_vulkan_build_that_lists_no_hardware_gpu_is_sized_like_a_cpu_host(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = 15 * 1024,
        total_mib = 16 * 1024,
        cpu_only_build = False,
        vulkan_lists_no_gpu = True,
        n_ctx = 0,
    )
    assert ctx == 65536


def test_a_small_vulkan_host_with_no_gpu_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = available_mib,
        cpu_only_build = False,
        vulkan_lists_no_gpu = True,
        n_ctx = 0,
    )
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


class _Ran:
    def __init__(self, returncode, stdout):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def _vulkan_build(tmp_path, libs = ("libggml-base.so", "libggml-cpu-x64.so", "libggml-vulkan.so")):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    for name in libs:
        (tmp_path / name).write_text("")
    return str(binary)


_HW = "Available devices:\n  Vulkan0: AMD Radeon 840M Graphics (RADV GFX1152) (15872 MiB, 15000 MiB free)\n"
_LVP = (
    "Available devices:\n  Vulkan0: llvmpipe (LLVM 20.1.2, 128 bits) (15941 MiB, 15941 MiB free)\n"
)
_NONE = "load_backend: loaded Vulkan backend\nAvailable devices:\n  (none)\n"


@pytest.mark.parametrize(
    "ran, verdict",
    [
        (_Ran(0, _NONE), True),
        (_Ran(0, _LVP), True),
        (_Ran(0, _HW), False),
        (_Ran(1, ""), False),  # probe failed: maybe a real GPU, keep the unsized launch
        (_Ran(0, "ggml_vulkan: error\n"), False),  # no header: no evidence
        (OSError("boom"), False),
    ],
    ids = ["none", "llvmpipe", "hardware", "rc1", "no-header", "raised"],
)
def test_the_vulkan_no_gpu_probe(tmp_path, monkeypatch, ran, verdict):
    import core.inference.llama_cpp as llama_cpp

    monkeypatch.setattr(LlamaCppBackend, "_vulkan_no_gpu_verdicts", {})
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)

    def fake_run(*_a, **_kw):
        if isinstance(ran, Exception):
            raise ran
        return ran

    monkeypatch.setattr(llama_cpp.subprocess, "run", fake_run)
    assert LlamaCppBackend._vulkan_only_build_lists_no_gpu(_vulkan_build(tmp_path)) is verdict


@pytest.mark.parametrize(
    "libs, env",
    [
        (("libggml-cpu-x64.so", "libggml-vulkan.so", "libggml-cuda.so"), {}),
        (("libggml-cpu-x64.so",), {}),
        (("libggml-cpu-x64.so", "libggml-vulkan.so"), {"GGML_VK_VISIBLE_DEVICES": "1"}),
    ],
    ids = ["also-cuda", "cpu-only", "vk-mask"],
)
def test_the_vulkan_no_gpu_probe_only_answers_for_a_vulkan_only_build(
    tmp_path, monkeypatch, libs, env
):
    import core.inference.llama_cpp as llama_cpp

    monkeypatch.setattr(LlamaCppBackend, "_vulkan_no_gpu_verdicts", {})
    calls = []
    monkeypatch.setattr(
        llama_cpp.subprocess, "run", lambda *a, **k: calls.append(a) or _Ran(0, _NONE)
    )
    assert (
        LlamaCppBackend._vulkan_only_build_lists_no_gpu(_vulkan_build(tmp_path, libs), env = env)
        is False
    )
    assert calls == []


@pytest.fixture
def checkpoint_build(monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_CTX_CHECKPOINTS", raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_rollback_state_bytes", lambda self, n = 1: n * 160 * MIB)
    real = LlamaCppBackend.probe_server_capabilities
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {**real(binary), "ctx_checkpoints_flag": "--ctx-checkpoints"}
        ),
    )


@pytest.mark.parametrize(
    ("available_mib", "requested", "extra", "kept"),
    [
        (40 * 1024, None, None, 5),  # room for all
        (37_000, None, None, 4),  # as many as fit
        (12 * 1024, None, None, 2),  # never below two; then the context gives way
        (2 * 1024, None, None, 5),  # the weights alone do not fit: read from disk either way
        (12 * 1024, 5, None, 5),
        (12 * 1024, None, ["--ctx-checkpoints", "4"], 4),
        (12 * 1024, 32, None, 32),  # a chosen count costs no context below the floor
    ],
)
def test_a_cpu_plan_counts_the_checkpoints_of_every_slot(
    tmp_path, monkeypatch, cache_ram_build, checkpoint_build, available_mib, requested, extra, kept
):
    """Qwen3.8-27B with 25 GiB free: once four chats had filled five checkpoints each, the model file no
    longer fitted beside them and replies fell from 1.7 to 0.1 tokens/s."""
    backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = available_mib,
        total_mib = 64 * 1024,
        n_ctx = 0,
        n_parallel = 4,
        kv_unified = True,
        ctx_checkpoints = requested,
        extra_args = extra,
    )
    cmd = backend._blind_test_last_cmd
    assert int(_flag(cmd, "--ctx-checkpoints")) == kept
    assert _flag(cmd, "--parallel") == "4"
    if available_mib > 2 * 1024:
        need = backend._host_peak_estimate_bytes / MIB
        spare = available_mib - need
        assert ctx >= 32768
        if ctx == 32768:
            return
        assert spare >= 512
        if ctx < 200_000:  # no more context given up than needed
            assert spare < 512 + 64


@pytest.mark.parametrize(
    ("available_mib", "from_default", "slots", "ctx_kept"),
    [
        (12 * 1024, True, "4", True),  # over 32768 with every slot: only the context gives way
        (10_000, True, "2", True),
        (9_800, True, "1", True),
        (6_000, True, "1", False),  # not even the smallest context fits beside four slots
        (10_000, False, "4", False),  # four slots set in the UI stay
    ],
)
def test_a_cpu_plan_gives_up_slots_before_its_context_falls_below_32768(
    tmp_path,
    monkeypatch,
    cache_ram_build,
    checkpoint_build,
    available_mib,
    from_default,
    slots,
    ctx_kept,
):
    backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = available_mib,
        total_mib = 64 * 1024,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = from_default,
        kv_unified = True,
    )
    assert _flag(backend._blind_test_last_cmd, "--parallel") == slots
    assert (ctx >= 32768) is ctx_kept
    assert backend._slots_cut_for_host_ram is (slots != "4")


@pytest.mark.parametrize("limit", [16 * 1024, 1024])
def test_another_models_prompt_cache_is_counted_at_a_fair_share(
    tmp_path, monkeypatch, cache_ram_build, checkpoint_build, limit
):
    """A second model beside one whose prompt cache may still grow: at its full limit the context fell
    from 262144 to 8192."""
    load = dict(total_mib = 64 * 1024, n_ctx = 0, n_parallel = 4, kv_unified = True)
    _backend, alone = _cpu_load(tmp_path, monkeypatch, available_mib = 20 * 1024, **load)
    monkeypatch.setattr(LlamaCppBackend, "_other_sized_cache_mib", lambda self: limit)
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 20 * 1024, **load)
    left = 20 * 1024 - WEIGHTS / MIB
    spare = 20 * 1024 - backend._host_peak_estimate_bytes / MIB
    assert 32768 < ctx < alone
    assert spare >= min(limit, left * 0.4)


@pytest.mark.parametrize(
    ("checkpoint_mib", "available_mib", "slots"),
    [
        (0, 9000, "4"),  # slots without checkpoints cost no RAM
        (160, 6000, "1"),  # neither four nor two slots fit, one does
    ],
)
def test_slots_beside_another_models_prompt_cache(
    tmp_path, monkeypatch, cache_ram_build, checkpoint_build, checkpoint_mib, available_mib, slots
):
    monkeypatch.setattr(
        LlamaCppBackend, "_rollback_state_bytes", lambda self, n = 1: n * checkpoint_mib * MIB
    )
    monkeypatch.setattr(LlamaCppBackend, "_other_sized_cache_mib", lambda self: 16 * 1024)
    backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = available_mib,
        total_mib = 64 * 1024,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
        kv_unified = True,
    )
    assert ctx < 32768
    assert _flag(backend._blind_test_last_cmd, "--parallel") == slots
