# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on Linux unified-memory GPUs (64 GB Ryzen AI Max gfx1151, 48-64 GB unified CUDA / cgroup containers):
when a resident Gemma 4 int8 encoder would push weights past the unified-memory budget, the worker keeps the hosted
int8 encoder on its read-only file mapping and streams layers per prompt instead of refusing the load."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_backend as tvb  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402
from test_video_backend import fake_runtime  # noqa: E402,F401

# Measured distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf resident DiT size (12,295 MiB = 12,892,241,920 bytes).
_UD_Q4_K_XL_BYTES = 12_295 * 1024 * 1024


@pytest.fixture(autouse = True)
def _clean_staged_env(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.setitem(video_ltx25._APPLE_STAGED, "required_mib", None)
    monkeypatch.delenv(video_ltx25.LTX25_TE_MPS_STAGED_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_LTX25_TE_UNIFIED_STAGED", raising = False)
    monkeypatch.delenv("UNSLOTH_LTX25_TE_STREAM", raising = False)


def _unified_linux_host(
    monkeypatch,
    *,
    backend: str,
    vendor: str,
    pool_total_gib: float,
    pool_free_gib: float,
    avail_ram_gib: float,
    platform_name: str = "linux",
    memory_kind: str = "unified_memory",
):
    import core.inference.diffusion_memory as dm_mod
    import core.inference.video as video_mod
    from core.inference.diffusion_device import DiffusionDeviceTarget
    from core.inference.diffusion_memory import DeviceMemory

    is_rocm = backend == "rocm"
    monkeypatch.setattr(dm_mod.sys, "platform", platform_name)
    monkeypatch.setattr(video_mod.sys, "platform", platform_name)
    monkeypatch.setattr(dm_mod, "_torch_is_rocm", lambda _t: is_rocm)
    monkeypatch.setattr(dm_mod, "_available_system_memory_mib", lambda: int(avail_ram_gib * 1024))
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = sys.modules["torch"].bfloat16,
        backend = backend,
        vendor = vendor,
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
    mem = DeviceMemory(
        backend,
        "cuda",
        memory_kind,
        int(pool_free_gib * 1024),
        int(pool_total_gib * 1024),
    )
    monkeypatch.setattr(video_mod, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    monkeypatch.setattr(video_mod, "settled_snapshot_device_memory", lambda *_a, **_k: mem)
    monkeypatch.setattr(video_mod, "snapshot_device_memory", lambda *_a, **_k: mem)
    return target, mem


def _load_gguf(
    monkeypatch,
    tmp_path,
    *,
    gguf_bytes: int = _UD_Q4_K_XL_BYTES,
    **load_kwargs,
):
    import core.inference.video as video_mod

    started: list[dict] = []

    def _start(**kwargs):
        started.append(kwargs)
        client = tvb._FakeLtx25Encoder()
        client.config = {"te_quant": kwargs["te_quant"], "resident": kwargs["resident"]}
        return client

    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", _start)
    monkeypatch.setattr(
        "core.inference.diffusion_te_prequant.te_prequant_budget_scale", lambda *_a, **_k: 0.55
    )
    monkeypatch.setattr(
        "core.inference.video_ltx25.load_ltx25_transformer",
        lambda *_a, **_k: tvb._FakeTransformer(),
    )
    monkeypatch.setattr(
        video_mod, "_start_int8_check_builds", lambda *_a, **_k: None, raising = False
    )
    gguf = tmp_path / "ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
    with open(gguf, "wb") as fh:
        extend_sparse(fh, gguf_bytes)
    backend = tvb.VideoBackend()
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = gguf.name,
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        **load_kwargs,
    )
    return backend, status, started


def test_a_64_gb_linux_ryzen_ai_loads_the_default_ltx25_gguf(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 31.2,
        pool_free_gib = 30.4,
        avail_ram_gib = 55.0,
    )
    backend, status, started = _load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [False]
    assert [k.get("hosted_only") for k in started] == [True]
    assert backend._state.clip_room_mib is not None and backend._state.clip_room_mib >= 7839


def test_a_48_gb_linux_cuda_unified_host_loads_the_default_ltx25_gguf(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    _unified_linux_host(
        monkeypatch,
        backend = "cuda",
        vendor = "nvidia",
        pool_total_gib = 48.0,
        pool_free_gib = 44.0,
        avail_ram_gib = 44.0,
    )
    backend, status, started = _load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [False]
    assert [k.get("hosted_only") for k in started] == [True]
    assert backend._state.clip_room_mib is not None and backend._state.clip_room_mib >= 7839


def test_a_busy_128_gb_linux_ryzen_ai_picks_auto_hosted_int8_with_staged_encoder(monkeypatch):
    import core.inference.video as video_mod
    from core.inference import diffusion_transformer_quant as tq
    from core.inference import rocm_bf16
    from core.inference.video_families import detect_video_family

    target, _mem = _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 62.4,
        pool_free_gib = 46.0,
        avail_ram_gib = 96.0,
    )
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda _name: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda _t: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.setattr(
        "core.inference.diffusion_te_prequant.te_prequant_budget_scale", lambda *_a, **_k: 0.55
    )
    fam = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    picked = video_mod._video_unified_auto_int8(
        fam,
        target = target,
        kind = "pipeline",
        base = "Lightricks/LTX-2.5-Diffusers",
        transformer_quant = None,
        speed_mode = None,
        text_encoder_quant = "int8",
        hosted_ready = lambda: True,
    )
    assert picked is True


@pytest.mark.parametrize(
    "backend, vendor, total_gib, free_gib, avail_gib",
    [
        ("rocm", "amd", 62.4, 58.0, 110.0),  # 128 GB Linux Ryzen AI Max: fits resident today
        ("cuda", "nvidia", 119.0, 110.0, 110.0),  # 128 GB Linux DGX Spark: fits resident today
    ],
)
def test_loads_that_fit_resident_today_keep_resident_encoder(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    backend,
    vendor,
    total_gib,
    free_gib,
    avail_gib,
):
    _unified_linux_host(
        monkeypatch,
        backend = backend,
        vendor = vendor,
        pool_total_gib = total_gib,
        pool_free_gib = free_gib,
        avail_ram_gib = avail_gib,
    )
    backend_obj, status, started = _load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [True]
    assert not started[0].get("hosted_only")
    assert backend_obj._state.clip_room_mib is None


def test_guards_keep_32_gb_windows_discrete_pinned_and_kill_switch_unchanged(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    from core.inference.video_ltx25 import stage_encoder_on_unified

    # 32 GB Linux Ryzen AI (15.6 GiB pool): still too small even with staged TE.
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 15.6,
        pool_free_gib = 14.8,
        avail_ram_gib = 28.0,
    )
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load_gguf(monkeypatch, tmp_path)

    # 64 GB Windows Ryzen AI: HIP free-memory over-reporting (#7072) stays out.
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 31.2,
        pool_free_gib = 30.4,
        avail_ram_gib = 55.0,
        platform_name = "win32",
    )
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load_gguf(monkeypatch, tmp_path)

    # 64 GB Linux Ryzen AI with kill switch, stream=0, or user-pinned TE precision: restores refusal.
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 31.2,
        pool_free_gib = 30.4,
        avail_ram_gib = 55.0,
    )
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_LTX25_TE_UNIFIED_STAGED", "0")
        with pytest.raises(RuntimeError, match = "unified memory"):
            _load_gguf(m, tmp_path)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_LTX25_TE_STREAM", "0")
        with pytest.raises(RuntimeError, match = "unified memory"):
            _load_gguf(m, tmp_path)
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load_gguf(monkeypatch, tmp_path, text_encoder_quant = "int8")

    # Discrete VRAM never stages via stage_encoder_on_unified, even when forced by env.
    discrete_plan = SimpleNamespace(
        device_memory = SimpleNamespace(device = "cuda", memory_kind = "discrete_vram", free_mib = 12000),
        estimates = {
            "resident_required_mib": 44000,
            "safe_device_budget_mib": 10000,
            "model_dense_mib": 34000,
            "base_overhead_mib": 2048,
            "runtime_headroom_mib": 7839,
        },
    )
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_LTX25_TE_UNIFIED_STAGED", "1")
        assert not stage_encoder_on_unified(discrete_plan, 0.55)


@pytest.mark.parametrize("stream", ["1", "0"])
def test_staged_unified_cuda_worker_leaves_weights_on_file_view(monkeypatch, stream):
    from core.inference import video_ltx25_te_worker as worker
    from test_video_ltx25_te_stream_fit import _model as build_model

    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setenv("UNSLOTH_LTX25_TE_STREAM", stream)
    monkeypatch.setattr(worker, "_discrete_card", lambda _dev: False)
    model = build_model()
    ids = torch.arange(6).reshape(1, 6)
    inputs = SimpleNamespace(input_ids = ids, attention_mask = torch.ones_like(ids))
    want = worker._pack_hidden_states(model, ids, inputs.attention_mask)
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}

    live, peak, emptied = [0], [0], []

    class _Counted(worker._Onload):
        def _copy(self, key, tensor):
            out = tensor.clone()
            live[0] += out.numel() * out.element_size()
            peak[0] = max(peak[0], live[0])
            self.__dict__.setdefault("bytes", []).append(out.numel() * out.element_size())
            return out

        def restore(self):
            live[0] -= sum(self.__dict__.pop("bytes", []))
            super().restore()

    monkeypatch.setattr(worker, "_Onload", _Counted)
    monkeypatch.setattr(worker, "_empty_accelerator_cache", emptied.append)
    monkeypatch.setattr(worker, "_bounce_for_encode", lambda *_a: False)
    monkeypatch.setattr(worker, "_lookahead_ops", lambda *_a: None)
    monkeypatch.setattr(
        worker,
        "_forward_to_host",
        lambda m, _c, i, _d: (worker._pack_hidden_states(m, i.input_ids, None), None),
    )
    moves = []
    monkeypatch.setattr(type(model), "to", lambda self, *a, **k: moves.append(a) or self)
    monkeypatch.setattr("core.inference.diffusion_te_embed_host.set_device", lambda *_a: None)

    config = {"device": "cuda:0", "resident": False, "hosted_only": True}
    device, parts = worker._encode_plan(config, model)
    assert device == "cuda:0"
    assert (parts is not None) == (stream == "1")
    got, _mask = worker._run_encode(model, config, inputs, device, parts)

    assert torch.equal(got, want)
    assert moves == [], "Module.to would replace the read-only file mapping with an anonymous copy"
    assert {n: p.data_ptr() for n, p in model.named_parameters()} == pointers
    assert live[0] == 0 and emptied == ["cuda:0"]
    whole = sum(p.numel() * p.element_size() for p in model.parameters())
    if stream == "1":
        assert peak[0] < whole / 2


def test_real_videobackend_two_stage_render_and_clip_room_refusal(monkeypatch):
    import core.inference.video as video_module
    import test_video_batch_ltx25 as ltx_batch
    from core.inference import diffusion_attention, video_gallery
    from core.inference.video_families import detect_video_family

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setattr(video_module, "validate_video_request_shape", lambda *a, **k: None)
    monkeypatch.setattr(video_gallery, "save", lambda _mp4, _meta, video_id = None: {"id": video_id})
    monkeypatch.setattr(video_gallery, "record_job_outcome", lambda *a, **k: None)
    calls: list = []
    backend = video_module.VideoBackend()
    backend._state = video_module._VideoLoadState(
        pipe = ltx_batch._tiny_ltx25(calls),
        family = detect_video_family("Lightricks/LTX-2.5-Diffusers"),
        repo_id = "unsloth/LTX-2.5-GGUF",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        device = "cpu",
        dtype = "float32",
        kind = "gguf",
        gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
        clip_room_mib = 7839,
    )
    monkeypatch.setattr(
        backend,
        "_encode_mp4",
        lambda frames, fps, audio = None, pipe = None, **kw: pickle.dumps(
            (
                np.asarray(frames),
                None if audio is None else np.asarray(getattr(audio, "cpu", lambda: audio)()),
            )
        ),
        raising = False,
    )
    # Oversized 1080p 241-frame clip on a staged non-Apple device is refused with device-neutral wording.
    with pytest.raises(RuntimeError, match = "this device has about 7.7 GB"):
        backend.generate(
            prompt = "a red kite over cliffs",
            width = 1920,
            height = 1088,
            num_frames = 241,
            steps = 8,
            guidance = 1.0,
            seed = 7,
        )
    # Admitted two-stage clip renders finite frames and audio through the real VideoBackend.generate entry point.
    result = backend.generate(
        prompt = "a red kite over cliffs",
        width = 64,
        height = 64,
        num_frames = 9,
        steps = 8,
        guidance = 1.0,
        seed = 7,
    )
    assert calls == [["a red kite over cliffs"]]
    frames, audio = pickle.loads(result["mp4_bytes"])
    assert frames.shape == (9, 64, 64, 3) and np.isfinite(frames).all()
    assert audio is not None and audio.size > 0 and np.isfinite(audio).all()
