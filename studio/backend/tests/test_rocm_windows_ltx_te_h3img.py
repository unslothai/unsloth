# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: the LTX-2.5 text-encoder worker pins wide-head SDPA to math before it loads Gemma 4, and MiniMax-H3-Image
auto never picks a torchao scheme when torchao is Studio's stub. Linux keeps both paths as they were."""

import queue
import sys
import types

import pytest

torch = pytest.importorskip("torch")


def _fake_platform(monkeypatch, windows_rocm):
    # Studio's one Windows ROCm probe (sys.platform itself stays: psutil and others read it at import).
    import core._torchao_stub as stub
    monkeypatch.setattr(stub, "_is_windows_rocm", lambda: windows_rocm)


@pytest.mark.parametrize("windows_rocm", [True, False])
def test_ltx25_te_worker_guards_wide_head_sdpa_before_load(monkeypatch, tmp_path, windows_rocm):
    from core.inference import video_ltx25_te_worker as worker

    F = torch.nn.functional
    monkeypatch.setattr(F, "scaled_dot_product_attention", F.scaled_dot_product_attention)
    _fake_platform(monkeypatch, windows_rocm)
    seen = {}

    def load(config):
        seen["guarded"] = getattr(
            F.scaled_dot_product_attention, "_unsloth_windows_rocm_wide_head_guard", False
        )
        model = types.SimpleNamespace(
            config = types.SimpleNamespace(
                model_type = "gemma4_unified", text_config = types.SimpleNamespace(hidden_size = 4)
            )
        )
        return "tok", model

    monkeypatch.setattr(worker, "_activate_sidecar", lambda venv: None)
    monkeypatch.setattr(worker, "_bind_device", lambda config: None)
    monkeypatch.setattr(worker, "_load", load)
    cmd, resp = queue.Queue(), queue.Queue()
    cmd.put({"type": "shutdown"})
    worker.run_text_encoder_worker(
        cmd_queue = cmd, resp_queue = resp, config = {"venv_dir": str(tmp_path)}
    )
    assert resp.get_nowait()["type"] == "ready"
    assert seen["guarded"] is windows_rocm


@pytest.fixture
def rocm_h3i(monkeypatch):
    pytest.importorskip("torchao")
    try:
        from diffusers import DiffusionPipeline  # noqa: F401
    except Exception:  # noqa: BLE001 -- a diffusers broken against this hub: the resolver needs none of it
        # Empty module: the pipeline class falls back to its no-diffusers base, as when diffusers is absent.
        monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))
    import core._torchao_stub as stub
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference.diffusion_precision import torchao_quantize_importable

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "512")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: (11, 5))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))  # the stub's finder goes away after
    torchao_quantize_importable.cache_clear()
    yield h3i
    torchao_quantize_importable.cache_clear()


def _auto_without_room_for_bf16(h3i):
    return h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 40.0, host_gb = 512.0)


def test_h3_image_auto_is_bf16_under_the_windows_rocm_torchao_stub(rocm_h3i, monkeypatch):
    import core._torchao_stub as stub
    from core.inference.diffusion_precision import torchao_quantize_importable

    for name in [n for n in sys.modules if n == "torchao" or n.startswith("torchao.")]:
        monkeypatch.delitem(sys.modules, name)
    _fake_platform(monkeypatch, True)
    stub.install_torchao_windows_rocm_stub()
    assert stub.is_stubbed("torchao")
    import torchao  # noqa: F401 -- the stub imports fine; that is the bug

    torchao_quantize_importable.cache_clear()
    assert _auto_without_room_for_bf16(rocm_h3i) == (None, "torchao unavailable: bf16")
    assert rocm_h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 40.0)[0] is None


def test_h3_image_auto_keeps_int8_with_real_torchao_on_linux_rocm(rocm_h3i, monkeypatch):
    _fake_platform(monkeypatch, False)
    scheme, reason = _auto_without_room_for_bf16(rocm_h3i)
    assert scheme == "int8", reason
