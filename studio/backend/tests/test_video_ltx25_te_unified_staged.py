# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on Linux chips that share the RAM: where only the resident text encoder makes a load too big, it streams from
its file for each new prompt and the load runs."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_backend as tvb  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402
from test_video_backend import fake_runtime  # noqa: E402,F401

# distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf
_UD_Q4_K_XL_BYTES = 14_000_000_000


@pytest.fixture(autouse = True)
def _clean_staged_env(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.setitem(video_ltx25._APPLE_STAGED, "required_mib", None)
    monkeypatch.delenv(video_ltx25.LTX25_TE_MPS_STAGED_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_LTX25_TE_LINUX_STAGED", raising = False)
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
    from core.inference.diffusion_memory import apu_pool_is_card

    started: list[dict] = []

    def _start(**kwargs):
        started.append({**kwargs, "as_card": apu_pool_is_card()})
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
        pool_free_gib = 30.2,  # the desktop holds 1 GB
        avail_ram_gib = 55.0,
    )
    backend, status, started = _load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [False]
    assert [k.get("hosted_only") for k in started] == [True]
    assert [k["as_card"] for k in started] == [False]  # every other weight stays on the GPU
    assert backend._state.clip_room_mib is not None and backend._state.clip_room_mib >= 7839


# On the card the decode of the default clip ran out of memory in both: the desktop holds 2.8 GB; it holds 1 GB and a
# LoRA of 643 MiB is loaded with the model.
@pytest.mark.parametrize("free_gib, lora_mib", [(28.4, 0), (30.2, 643)])
def test_a_load_whose_clip_would_not_fit_uses_the_ram_beside_the_gpus_half(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    free_gib,
    lora_mib,
):
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 31.2,
        pool_free_gib = free_gib,
        avail_ram_gib = 55.0,
    )
    # test_video_ltx25_connectors_linux_staged.py: what a load without a LoRA does since then
    monkeypatch.setenv("UNSLOTH_LTX25_CONNECTORS_LINUX_STAGED", "0")
    size = _UD_Q4_K_XL_BYTES + (lora_mib << 20)
    backend, status, started = _load_gguf(monkeypatch, tmp_path, gguf_bytes = size)
    assert status["loaded"] is True
    assert [(k["as_card"], k.get("hosted_only")) for k in started] == [(True, None)]
    assert backend._state.clip_room_mib is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_APU_POOL_OFFLOAD", "0")
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load_gguf(monkeypatch, tmp_path, gguf_bytes = size)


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
    assert [k["as_card"] for k in started] == [False]  # every other weight stays on the GPU
    assert backend._state.clip_room_mib is not None and backend._state.clip_room_mib >= 7839


@pytest.mark.parametrize("asked", [None, "int8"])
def test_auto_takes_the_hosted_int8_model_when_only_the_encoder_is_in_the_way(monkeypatch, asked):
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
        text_encoder_quant = video_mod.video_te_quant_request(fam, asked)[0],
        hosted_ready = lambda: True,
    )
    assert picked is (asked is None)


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


def test_loads_that_stay_refused(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv(
        "UNSLOTH_DIFFUSION_APU_POOL_OFFLOAD", "0"
    )  # its own tests: test_video_apu_pool_offload.py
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
        m.setenv("UNSLOTH_LTX25_TE_LINUX_STAGED", "0")
        with pytest.raises(RuntimeError, match = "unified memory"):
            _load_gguf(m, tmp_path)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_LTX25_TE_STREAM", "0")
        with pytest.raises(RuntimeError, match = "unified memory"):
            _load_gguf(m, tmp_path)
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load_gguf(monkeypatch, tmp_path, text_encoder_quant = "int8")


@pytest.mark.parametrize(
    "platform_name, device, memory_kind, staged",
    [
        ("linux", "cuda", "unified_memory", True),
        ("linux", "cuda", "discrete_vram", False),
        ("linux", "cpu", "unified_memory", False),
        ("darwin", "mps", "unified_memory", False),
        ("win32", "cuda", "unified_memory", False),
    ],
)
def test_only_linux_chips_that_share_the_ram(
    monkeypatch, platform_name, device, memory_kind, staged
):
    from core.inference import video_ltx25

    monkeypatch.setattr(video_ltx25.sys, "platform", platform_name)
    plan = SimpleNamespace(
        device_memory = SimpleNamespace(
            device = device, memory_kind = memory_kind, free_mib = 12000, total_mib = 16000
        ),
        estimates = {
            "safe_device_budget_mib": 10000,
            "model_dense_mib": 34000,
            "base_overhead_mib": 2048,
        },
    )
    assert video_ltx25.stage_encoder_on_linux(plan, 0.55) is staged


def test_load_anyway_streams_the_encoder_and_limits_no_clip(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    _unified_linux_host(
        monkeypatch,
        backend = "rocm",
        vendor = "amd",
        pool_total_gib = 15.6,
        pool_free_gib = 14.8,
        avail_ram_gib = 28.0,
    )
    backend, status, started = _load_gguf(monkeypatch, tmp_path, allow_oversized_load = True)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [False]
    assert backend._state.clip_room_mib is None


def test_linux_makes_every_clip_up_to_the_longest_one_measured(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.setattr(video_ltx25.sys, "platform", "linux")
    refusal = video_ltx25.staged_clip_refusal
    for size in ((1280, 704, 121), (1280, 704, 361), (704, 1280, 361), (768, 512, 825)):
        assert refusal(7839, *size) is None
    text = refusal(7839, 1280, 704, 369)
    assert "at most 361 frames at 1280x704" in text and "not 369" in text
    assert video_ltx25.LTX25_TE_LINUX_STAGED_ENV in text
    assert refusal(None, 1280, 704, 1017) is None  # Load anyway
    assert refusal(7839, 1280, 704, 121, 2) is not None  # two at once: made one after the other


def test_a_mac_keeps_its_own_limit(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.setattr(video_ltx25.sys, "platform", "darwin")
    assert video_ltx25.staged_clip_refusal(7839, 1280, 704, 121) is None
    assert "this Mac has about 7.7 GB" in video_ltx25.staged_clip_refusal(7839, 1280, 704, 241)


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


@pytest.mark.parametrize("hosted_only", [True, False])
def test_the_last_clips_cache_is_given_back_before_a_new_prompt_is_encoded(
    monkeypatch, hosted_only
):
    from core.inference import video_ltx25

    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda _dev: False)
    client = SimpleNamespace(
        config = {"resident": False, "device": "cuda:0", "hosted_only": hosted_only}
    )
    assert video_ltx25.lend_resident_dit_for_encode(SimpleNamespace(), client) is None
    assert len(emptied) == int(hosted_only)


@pytest.mark.parametrize("room, held", [(8000, True), (None, False)])
def test_only_a_load_that_just_fits_holds_the_kernel_builds(monkeypatch, room, held):
    import core.inference.diffusion_rocm_triton_conv3d as router
    import core.inference.video as video_mod

    seen = []
    monkeypatch.setattr(router, "hold_builds", seen.append)
    video_mod._hold_kernel_builds(SimpleNamespace(clip_room_mib = room))
    assert seen == [held]


def test_a_clip_renders_inside_the_hold(monkeypatch):
    import core.inference.video as video_mod

    class Held(Exception):
        pass

    def hold(_state):
        raise Held

    monkeypatch.setattr(video_mod, "_hold_kernel_builds", hold)
    with pytest.raises(Held):
        video_mod.VideoBackend().generate(prompt = "a fox")
