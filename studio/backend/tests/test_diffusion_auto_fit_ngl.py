# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
import types as _types
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

_structlog_stub = _types.ModuleType("structlog")
_structlog_stub.get_logger = lambda *a, **k: __import__("logging").getLogger("stub")
sys.modules.setdefault("structlog", _structlog_stub)

import httpx  # noqa: F401

from core.inference import llama_cpp as llama_cpp_module
from core.inference.llama_cpp import LlamaCppBackend

# diffusiongemma Q4_K_M: file size in bytes, 30 blocks, 16 heads.
_Q4 = 16_806_810_208
_GIB = 1024**3


@pytest.fixture(autouse = True)
def _default_budget(monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_active_vram_fraction", lambda: 0.97)


@pytest.mark.parametrize(
    ("free", "total", "sysmem", "expected"),
    [
        (7_400, 8_188, True, 6),
        (7_800, 8_188, False, 8),
        (14_900, 15_360, False, 20),
    ],
)
def test_small_card_gets_a_partial_split(free, total, sysmem, expected):
    assert (
        llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 4096, free, total, sysmem_fallback = sysmem)
        == expected
    )


@pytest.mark.parametrize(
    ("free", "total"), [(19_500, 20_475), (23_500, 24_576), (178_000, 183_359)]
)
def test_a_gguf_that_fits_keeps_every_layer(free, total):
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 4096, free, total) is None


def test_larger_context_leaves_fewer_layers_and_auto_size_uses_the_default():
    small = llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 2048, 14_900, 15_360)
    default = llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 4096, 14_900, 15_360)
    big = llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 8192, 14_900, 15_360)
    assert small > default > big
    # The zoo sends contexts past 8192 as 0 (auto-size), priced at the default.
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 0, 14_900, 15_360) == default
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 32768, 14_900, 15_360) == default


def test_split_never_goes_negative_and_unknowns_keep_the_default():
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 8192, 2_000, 2_048) == 0
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, None, 16, 4096, 7_800, 8_188) is None
    assert llama_cpp_module._diffusion_auto_ngl(0, 30, 16, 4096, 7_800, 8_188) is None
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 4096, 0, 0) is None
    # A full card is a reading, not a missing one.
    assert llama_cpp_module._diffusion_auto_ngl(_Q4, 30, 16, 4096, 0, 8_188) == 0


def _fit_host(
    monkeypatch,
    gpus,
    *,
    vulkan = False,
):
    monkeypatch.setattr(
        LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: "/bin/ls")
    )
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: vulkan))
    monkeypatch.setattr(
        LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda _b = None: False)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gpu_memory", staticmethod(lambda _b = None, **_k: list(gpus))
    )
    monkeypatch.setattr(LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _p: _Q4))
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising = False)
    monkeypatch.delenv("NGL", raising = False)
    backend = LlamaCppBackend()
    backend._n_layers, backend._n_heads = 30, 16
    return backend


def test_fit_reads_the_runner_device(monkeypatch):
    backend = _fit_host(monkeypatch, [(0, 23_500, 24_576), (1, 7_800, 8_188)])
    assert backend._diffusion_fit_ngl("/m.gguf", "1", 4096, pinned = True) == 8
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = True) is None
    assert backend._diffusion_fit_ngl("/m.gguf", "GPU-abc", 4096, pinned = False) is None
    assert backend._diffusion_fit_ngl("/m.gguf", "", 4096, pinned = False) is None


def test_fit_leaves_an_ngl_override_alone(monkeypatch):
    backend = _fit_host(monkeypatch, [(0, 7_800, 8_188)])
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = False) == 8
    monkeypatch.setenv("NGL", "0")
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = False) is None


def test_diffusion_load_settles_vram_outside_the_lock():
    # Settle outside the lock: a just-killed runner still holds VRAM, and /unload would wait.
    import inspect

    src = inspect.getsource(LlamaCppBackend.load_model)
    branch = src[src.index("if self._is_diffusion:") :]
    settle = branch.index("self._wait_for_vram_settle(")
    assert settle < branch.index("with self._lock:") < branch.index("_start_diffusion_server(")


def test_unpinned_multi_gpu_never_cuts_a_load_that_fits_a_card(monkeypatch):
    # Without PCI order the child's "0" is CUDA's fastest card, not nvidia-smi's index 0.
    backend = _fit_host(monkeypatch, [(0, 7_800, 8_188), (1, 23_500, 24_576)])
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = False) is None
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = False) == 8


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("gpu", ["0", ""])
@pytest.mark.parametrize(
    "rows, expected",
    [
        ([(0, 15_500, 16_368)], 21),  # RX 7800 XT
        ([(0, 60_000, 0), (1, 15_500, 16_368)], 21),  # beside a Ryzen iGPU
        ([(0, 23_500, 24_576)], None),
        ([(0, 60_000, 0)], None),
        ([(0, 12_000, 0)], 15),  # iGPU whose heap is smaller than the file
        ([(0, 2_000, 16_368)], 0),
        ([(0, 12_000, 16_368), (1, 12_000, 16_368)], None),
        ([], None),
    ],
)
def test_vulkan_sizes_the_one_card_the_runner_uses(monkeypatch, rows, expected, gpu, platform):
    # Without CUDA torch the runner's CUDA mask is empty, yet Vulkan still uses the card.
    sysmem_fallback_risk = LlamaCppBackend._sysmem_fallback_risk
    backend = _fit_host(monkeypatch, rows, vulkan = True)
    monkeypatch.setattr(
        LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(sysmem_fallback_risk)
    )
    monkeypatch.setattr(LlamaCppBackend, "_SYSMEM_FALLBACK_RISK", {})
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda _b = None: {"vulkan"})
    )
    monkeypatch.setattr(llama_cpp_module.sys, "platform", platform)
    assert backend._diffusion_fit_ngl("/m.gguf", gpu, 4096, pinned = False) == expected


def test_a_respawn_at_a_smaller_context_updates_the_reported_one(monkeypatch):
    backend = _fit_host(monkeypatch, [])
    backend._is_diffusion = backend._healthy = True
    backend._effective_context_length = backend._max_context_length = 8192
    backend._process = _types.SimpleNamespace(
        pid = 999_999_999,
        args = [],
        stdout = iter(["context: MAXTOK=2048 requested=2048 budget=requested\n"]),
        poll = lambda: None,
    )
    backend._stdout_lines = []
    backend._drain_stdout()
    assert (backend._effective_context_length, backend._max_context_length) == (2048, 2048)


def test_fit_skips_a_failed_probe(monkeypatch):
    backend = _fit_host(monkeypatch, [(0, 7_800, 8_188)])

    def _boom(_b = None, **_k):
        raise OSError("nvidia-smi hung")

    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_boom))
    assert backend._diffusion_fit_ngl("/m.gguf", "0", 4096, pinned = False) is None


class _StopAtHealth(Exception):
    pass


def _launch(
    monkeypatch,
    tmp_path,
    gpus,
    *,
    shim_has_ngl = True,
    n_ctx = 4096,
    runner_log = None,
    vulkan = False,
    **kwargs,
):
    backend = _fit_host(monkeypatch, gpus, vulkan = vulkan)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("DG_GPU", raising = False)
    seen = {}

    real_popen = llama_cpp_module.subprocess.Popen

    class _FakePopen:
        pid = 999_999_999
        stdout = iter(())

        def __new__(cls, cmd, *args, **kw):
            # Other subprocess callers (macOS process_lifetime runs ps) must run for real.
            if list(cmd)[:3] != ["python", "-m", "shim"]:
                return real_popen(cmd, *args, **kw)
            return super().__new__(cls)

        def __init__(self, cmd, **kw):
            seen["cmd"] = list(cmd)
            backend.spawn_env = kw["env"]

        def poll(self):
            return None

    monkeypatch.setattr(llama_cpp_module, "_shim_supports_ngl", lambda _cmd: shim_has_ngl)
    monkeypatch.setattr(
        backend, "_find_diffusion_assets", lambda: (["python", "-m", "shim"], "/bin/vs", None)
    )
    monkeypatch.setattr(backend, "_kill_process", lambda: None)
    monkeypatch.setattr(backend, "_find_free_port", lambda: 18_123)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_effective_gpu_count",
        staticmethod(lambda *_a: 0 if vulkan else len(gpus)),
    )
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(llama_cpp_module.subprocess, "Popen", _FakePopen)

    def _health(**_kw):
        if runner_log is None:
            raise _StopAtHealth()
        backend._stdout_lines = list(runner_log)
        return True

    monkeypatch.setattr(backend, "_wait_for_health", _health)
    with pytest.raises(_StopAtHealth) if runner_log is None else contextlib.nullcontext():
        backend._start_diffusion_server(
            model_path = "/m.gguf",
            gguf_path = "/m.gguf",
            hf_repo = None,
            hf_variant = None,
            model_identifier = "unsloth/diffusiongemma-26B-A4B-it-GGUF",
            n_ctx = n_ctx,
            extra_args = None,
            **kwargs,
        )
    return seen["cmd"], backend


def _ngl(cmd):
    return cmd[cmd.index("--ngl") + 1] if "--ngl" in cmd else None


def test_auto_launch_on_a_small_gpu_passes_the_fitted_split(monkeypatch, tmp_path):
    cmd, backend = _launch(monkeypatch, tmp_path, [(0, 7_800, 8_188)])
    assert _ngl(cmd) == "8"
    assert backend.gpu_memory_mode == "auto"
    assert backend._gpu_layers == -1
    assert backend.diffusion_requested_ngl is None


def _maxtok(cmd):
    return cmd[cmd.index("--maxtok") + 1]


def test_fitted_launch_pins_the_context_it_was_sized_for(monkeypatch, tmp_path):
    # Auto-sized (0 / past the zoo's 8192 clamp): the split priced 4096, so send that.
    for n_ctx in (0, 32768):
        cmd, backend = _launch(monkeypatch, tmp_path, [(0, 7_800, 8_188)], n_ctx = n_ctx)
        assert (_ngl(cmd), _maxtok(cmd)) == ("8", "4096")
        assert backend._effective_context_length == 4096
    cmd, _backend = _launch(monkeypatch, tmp_path, [(0, 7_800, 8_188)], n_ctx = 2048)
    assert (_ngl(cmd), _maxtok(cmd)) == ("11", "2048")


def _warnings(monkeypatch):
    lines = []
    monkeypatch.setattr(
        llama_cpp_module.logger,
        "warning",
        lambda msg, *a, **_kw: lines.append(msg % a if a else msg),
    )
    return lines


@pytest.mark.parametrize(
    "gpus, n_ctx, runner_log, effective",
    [
        ([(0, 14_900, 15_360)], 24576, ["context: MAXTOK=4096 requested=4096"], 4096),
        ([(0, 23_500, 24_576)], 24576, ["context: MAXTOK=65536 requested=0 budget=vram"], 65536),
        ([(0, 23_500, 24_576)], 100_000, ["context: MAXTOK=32768 requested=0 budget=vram"], 32768),
    ],
)
def test_a_context_the_runner_did_not_apply_is_logged(
    monkeypatch, tmp_path, gpus, n_ctx, runner_log, effective
):
    lines = _warnings(monkeypatch)
    _cmd, backend = _launch(monkeypatch, tmp_path, gpus, n_ctx = n_ctx, runner_log = runner_log)
    assert backend._effective_context_length == effective
    assert [ln for ln in lines if f"{effective}-token" in ln and str(n_ctx) in ln]
    assert backend._requested_n_ctx == n_ctx


@pytest.mark.parametrize(
    "n_ctx, runner_log", [(8192, ["context: MAXTOK=8192"]), (0, ["MAXTOK=65536"])]
)
def test_an_applied_or_auto_context_logs_nothing(monkeypatch, tmp_path, n_ctx, runner_log):
    lines = _warnings(monkeypatch)
    _launch(monkeypatch, tmp_path, [(0, 23_500, 24_576)], n_ctx = n_ctx, runner_log = runner_log)
    assert not [ln for ln in lines if "context" in ln]


def test_zero_layer_fit_runs_on_the_cpu(monkeypatch, tmp_path):
    cmd, backend = _launch(monkeypatch, tmp_path, [(0, 0, 8_188)])
    assert (_ngl(cmd), cmd[cmd.index("--gpu") + 1]) == ("0", "")
    assert backend._gpu_offload_active is False
    # The arbiter must see a CPU runner, though the request stays Auto.
    backend._is_diffusion = True
    assert backend.gpu_memory_mode == "auto"
    assert backend.holds_no_vram is True


@pytest.mark.parametrize("free, ngl, mask", [(0, "0", ","), (15_500, "21", None)])
def test_vulkan_launch_splits_and_a_zero_split_hides_the_card(
    monkeypatch, tmp_path, free, ngl, mask
):
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    lines = _warnings(monkeypatch)
    cmd, backend = _launch(monkeypatch, tmp_path, [(0, free, 16_368)], n_ctx = 0, vulkan = True)
    assert (_ngl(cmd), _maxtok(cmd)) == (ngl, "4096")
    assert backend.spawn_env.get("GGML_VK_VISIBLE_DEVICES") == mask
    assert any("does not fit GPU memory: keeping" in ln for ln in lines)


def test_stop_during_the_fit_probe_spawns_nothing(monkeypatch, tmp_path):
    backend = _fit_host(monkeypatch, [(0, 7_800, 8_188)])
    monkeypatch.setattr(
        backend, "_find_diffusion_assets", lambda: (["python", "-m", "shim"], "/bin/vs", None)
    )
    monkeypatch.setattr(backend, "_kill_process", lambda: None)
    monkeypatch.setattr(backend, "_find_free_port", lambda: 18_123)
    monkeypatch.setattr(LlamaCppBackend, "_effective_gpu_count", staticmethod(lambda *_a: 1))

    def _no_spawn(*_a, **_k):
        raise AssertionError("spawned after Stop")

    monkeypatch.setattr(llama_cpp_module.subprocess, "Popen", _no_spawn)
    stopped = backend._start_diffusion_server(
        model_path = "/m.gguf",
        gguf_path = "/m.gguf",
        hf_repo = None,
        hf_variant = None,
        model_identifier = "unsloth/diffusiongemma-26B-A4B-it-GGUF",
        n_ctx = 4096,
        extra_args = None,
        cancelled = lambda: True,
    )
    assert stopped is False


def test_auto_launch_that_fits_is_unchanged(monkeypatch, tmp_path):
    for n_ctx in (0, 4096, 32768):
        cmd, _backend = _launch(monkeypatch, tmp_path, [(0, 23_500, 24_576)], n_ctx = n_ctx)
        assert _ngl(cmd) is None
        assert _maxtok(cmd) == str(n_ctx)
        _backend._is_diffusion = True
        assert _backend.holds_no_vram is False


def test_auto_launch_with_an_old_shim_keeps_the_default(monkeypatch, tmp_path):
    cmd, _backend = _launch(monkeypatch, tmp_path, [(0, 7_800, 8_188)], shim_has_ngl = False)
    assert _ngl(cmd) is None


def test_manual_split_is_not_refitted(monkeypatch, tmp_path):
    cmd, _backend = _launch(
        monkeypatch,
        tmp_path,
        [(0, 7_800, 8_188)],
        gpu_memory_mode = "manual",
        gpu_layers = 20,
    )
    assert _ngl(cmd) == "20"
