# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""APU pool: oversized models stay in host RAM."""

from __future__ import annotations

import types
from dataclasses import replace

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as D
from core.inference.diffusion_memory import DeviceMemory, UnifiedMemoryShortfallError
from .test_diffusion_backend import (  # noqa: F401 - fixture
    _fake_hf_api,
    _FakeSibling,
    _load_into,
    _run_te_load,
    _stub_te_run_load,
    fake_runtime,
)
from .test_diffusion_predownload_guard_platforms import _plan_probe

GIB = 1024
SWITCH = "UNSLOTH_DIFFUSION_APU_POOL_OFFLOAD"
OVERRIDE = "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD"


def _pc(
    monkeypatch,
    *,
    ram_gib = 32,
    pool_gib = None,
    rocm = True,
    integrated = True,
    platform = "linux",
    ram_free_gib = None,
):
    """A PC as Studio reads it: ``pool_gib`` for the GPU (half of the RAM by default), the rest beside it."""
    import torch

    import utils.hardware as hardware

    pool = int((pool_gib or ram_gib / 2) * GIB)
    props = types.SimpleNamespace(is_integrated = integrated, total_memory = pool << 20)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i = 0: props, raising = False)
    monkeypatch.setattr(
        hardware, "trusted_mem_get_info", lambda *_a: ((pool - 300) << 20, pool << 20)
    )
    free = int((ram_free_gib if ram_free_gib is not None else ram_gib - 3) * GIB)
    monkeypatch.setattr(dm.sys, "platform", platform)
    monkeypatch.setattr(dm, "_torch_is_rocm", lambda torch: rocm)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: ram_gib * GIB)
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)  # the test runner's own
    monkeypatch.setattr(dm, "_rss_anon_mib", lambda: 500)
    for name in (SWITCH, OVERRIDE):
        monkeypatch.delenv(name, raising = False)


def _backend(monkeypatch, tmp_path, *, denoiser_gib, encoder_gib):
    """A real ``load_pipeline`` of a stub checkpoint, priced at the given sizes."""
    (tmp_path / "model.gguf").write_bytes(b"weights")
    backend = D.DiffusionBackend()
    import torch

    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda: ("cuda", torch.bfloat16))
    monkeypatch.setattr(D, "estimate_gguf_resident_mib", lambda storage: int(denoiser_gib * GIB))
    encoder = int(encoder_gib * GIB) << 20
    monkeypatch.setattr(D.DiffusionBackend, "_companion_cache_bytes", lambda *a, **k: encoder)
    monkeypatch.setattr(D.DiffusionBackend, "_text_encoder_cache_bytes", lambda *a, **k: encoder)
    seen = []
    real = D.apply_memory_plan

    def spy(pipe, plan, *a, **k):
        seen.append(plan)
        return real(pipe, plan, *a, **k)

    monkeypatch.setattr(D, "apply_memory_plan", spy)
    return backend, seen


def test_a_model_past_the_gpu_half_loads_from_the_other_half(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch)
    backend, plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    status = _load_into(backend, tmp_path, transformer_quant = "none")
    assert status["loaded"] is True and status["cpu_offload"] is True
    assert plans[-1].offload_policy != dm.OFFLOAD_NONE
    assert plans[-1].device_memory.memory_kind == "discrete_vram"


def test_a_model_that_fits_the_gpu_half_is_planned_once_and_stays_there(
    fake_runtime, monkeypatch, tmp_path
):
    _pc(monkeypatch, ram_gib = 64)
    backend, plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    status = _load_into(backend, tmp_path, transformer_quant = "none")
    assert status["loaded"] is True and status["offload_policy"] == "none"
    assert len(plans) == 1 and plans[0].device_memory.memory_kind == "unified_memory"


REFUSED = {
    "too little RAM for all of it": dict(ram_free_gib = 18),
    "the whole RAM is the GPU's": dict(ram_gib = 16, pool_gib = 15.5),
    "Windows, its limit not readable": dict(platform = "win32"),
    "an NVIDIA chip that shares its memory": dict(rocm = False),
}


@pytest.mark.parametrize("why", REFUSED)
def test_the_refusal_stands(fake_runtime, monkeypatch, tmp_path, why):
    _pc(monkeypatch, **REFUSED[why])
    backend, plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory"):
        _load_into(backend, tmp_path, transformer_quant = "none")
    assert backend.status()["loaded"] is False and not plans


def test_the_switch_restores_the_refusal(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch)
    monkeypatch.setenv(SWITCH, "0")
    backend, _plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    with pytest.raises(UnifiedMemoryShortfallError):
        _load_into(backend, tmp_path, transformer_quant = "none")


def test_load_anyway_keeps_todays_way(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch)
    monkeypatch.setenv(OVERRIDE, "1")
    backend, plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    status = _load_into(backend, tmp_path, transformer_quant = "none")
    assert status["offload_policy"] == "none"
    assert plans[-1].device_memory.memory_kind == "unified_memory"


def test_the_next_load_does_not_inherit_the_card_view(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch)
    backend, _plans = _backend(monkeypatch, tmp_path, denoiser_gib = 6, encoder_gib = 8.5)
    _load_into(backend, tmp_path, transformer_quant = "none")
    assert _plan_now(4).device_memory.is_unified


def _plan_now(weights_gib):
    memory = dm.snapshot_device_memory(
        types.SimpleNamespace(device = "cuda", backend = "cuda", ordinal = None)
    )
    return dm.plan_diffusion_memory(
        target = types.SimpleNamespace(supports_model_cpu_offload = True),
        device_memory = memory,
        model_dense_mib = int(weights_gib * GIB),
        companion_dense_mib = 8 * GIB,
        runtime_headroom_mib = 3 * GIB,
    )


def test_a_model_that_loaded_once_loads_again(monkeypatch):
    # klein 4B in 16-bit, measured: 28.4 GB free at first; 23.2 GB in the second load, the server then holds 3.2 GB
    plan = replace(
        _plan_now_on(monkeypatch, 28448),
        estimates = dict(model_dense_mib = 15224, base_overhead_mib = 2048),
    )
    assert dm.apu_pool_offload_fits(plan, "flux.2-klein")
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 23758)
    assert not dm.apu_pool_offload_fits(plan, "flux.2-klein")
    monkeypatch.setattr(dm, "_rss_anon_mib", lambda: 3272)
    assert dm.apu_pool_offload_fits(plan, "flux.2-klein")


def _plan_now_on(monkeypatch, ram_free_mib):
    _pc(monkeypatch, ram_free_gib = ram_free_mib / GIB)
    return _plan_now(15)


def _worker(monkeypatch, second_run_gib):
    """The page's load (``_run_load``) of a model of 15 GB whose second run picks files of ``second_run_gib``."""
    _pc(monkeypatch)
    _stub_te_run_load(
        monkeypatch, base = "Qwen/Qwen-Image-2.1", base_bytes = 0, cache = {}, file_bytes = {}
    )
    monkeypatch.setattr(D.DiffusionBackend, "_prefetch_files", lambda self, *a, **k: None)
    kinds = []

    def load(backend):
        plan = _plan_now(second_run_gib if kinds else 15)
        kinds.append(plan.device_memory.memory_kind)
        dm.raise_on_unified_memory_shortfall(plan, family = "qwen-image-2.1")

    backend = _run_te_load(monkeypatch, load, repo_id = "Qwen/Qwen-Image-2.1", model_kind = "pipeline")
    return backend, kinds


def test_the_pages_load_runs_a_second_time_without_an_error(monkeypatch):
    released = []
    monkeypatch.setattr(D, "_release_failed_load_memory", lambda: released.append(1))
    backend, kinds = _worker(monkeypatch, 15)
    assert kinds == ["unified_memory", "discrete_vram"]
    assert released == [1]
    assert backend._loading is None


def test_a_second_run_with_larger_files_is_judged_by_the_ram_again(monkeypatch):
    backend, kinds = _worker(monkeypatch, 24)
    assert kinds == ["unified_memory", "discrete_vram"]
    assert backend._loading.error_code == "unified-memory-load"
    assert "unified memory" in backend._loading.error


@pytest.mark.parametrize("ram_gib, refused", [(64, True), (256, False)])
def test_the_check_before_the_download_agrees(monkeypatch, ram_gib, refused):
    # FLUX.2-dev in 16-bit: about 105 GB of weights
    _pc(monkeypatch, ram_gib = ram_gib, pool_gib = 96 if ram_gib == 256 else None)
    calls: list = []
    backend = _plan_probe(monkeypatch, calls)
    monkeypatch.setattr(D, "snapshot_device_memory", dm.snapshot_device_memory)
    plan = backend.download_plan("unsloth/FLUX.2-dev", model_kind = "pipeline")
    assert (plan["incompatible_reason"] is not None) is refused


def _gguf_plan(
    monkeypatch,
    gguf_gb,
    dtype = "bfloat16",
):
    """``download_plan`` of a Qwen-Image GGUF (16.9 GB of encoder and VAE) over a canned Hub listing."""
    gb = 10**9
    repo, base, name = "unsloth/Qwen-Image-GGUF", "Qwen/Qwen-Image", "qwen-image-Q4_K_M.gguf"
    _fake_hf_api(
        monkeypatch,
        {
            repo: [_FakeSibling(name, int(gguf_gb * gb))],
            base: [
                _FakeSibling("model_index.json", 500),
                _FakeSibling("text_encoder/model.safetensors", int(16.6 * gb)),
                _FakeSibling("vae/diffusion_pytorch_model.safetensors", int(0.3 * gb)),
                _FakeSibling("transformer/diffusion_pytorch_model.safetensors", 41 * gb),
            ],
        },
    )
    monkeypatch.setattr(D, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(D.DiffusionBackend, "_te_prequant_plan_files", lambda *a, **k: {})
    monkeypatch.setattr(D.DiffusionBackend, "_dit_prequant_plan_source", lambda *a, **k: None)
    monkeypatch.setattr(
        D.DiffusionBackend, "_dense_quant_prefetch_needed", lambda self, *a, **k: False
    )
    backend = D.DiffusionBackend()
    target = types.SimpleNamespace(
        device = "cuda",
        backend = "rocm",
        vendor = "amd",
        dtype = dtype,
        ordinal = None,
        is_cuda_torch_device = False,
        supports_model_cpu_offload = True,
    )
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: target)
    return backend.download_plan(repo, gguf_filename = name, base_repo = base, model_kind = "gguf")


@pytest.mark.parametrize(
    "gguf_gb, pc, refused",
    [
        (13, dict(ram_gib = 32), True),  # more than the RAM holds
        (13, dict(ram_gib = 32, platform = "win32"), True),
        (13, dict(ram_gib = 64), False),  # fits the GPU's half
        (4, dict(ram_gib = 36), False),  # past that half, fits the RAM
        (4, dict(ram_gib = 36, platform = "win32"), True),
        (13, dict(ram_gib = 32, integrated = False), False),
    ],
)
def test_a_gguf_gets_its_answer_before_the_download(monkeypatch, gguf_gb, pc, refused):
    _pc(monkeypatch, **pc)
    plan = _gguf_plan(monkeypatch, gguf_gb)
    assert plan["entries"] and plan["plan_failed"] is False
    assert (plan["incompatible_reason"] is not None) is refused
    assert (plan["incompatible_code"] == dm.UNIFIED_OVERSIZE_REFUSAL_CODE) is refused


def _busy_gpu(monkeypatch, free_gib, pool_gib):
    """Another program outside the container holds part of the GPU's half."""
    import utils.hardware as hardware

    memory = (int(free_gib * GIB) << 20, int(pool_gib * GIB) << 20)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *_a: memory)


@pytest.mark.parametrize("ram_free_gib, refused", [(34, False), (30, True)])
def test_a_container_with_a_busy_gpu_is_asked_what_the_load_asks(
    monkeypatch, ram_free_gib, refused
):
    _pc(monkeypatch, ram_gib = 36, pool_gib = 31, ram_free_gib = ram_free_gib)
    _busy_gpu(monkeypatch, 20, 31)
    klein = types.SimpleNamespace(headroom = lambda _tiled: 2947)
    monkeypatch.setattr(dm, "calibrated_image_activation", lambda *_a, **_k: klein)
    assert (_gguf_plan(monkeypatch, 9)["incompatible_reason"] is not None) is refused


def test_room_the_outgoing_model_leaves_on_the_gpu_is_not_room_beside_it(monkeypatch):
    """The container has 36 GB and the pool 31 GB: once Studio's own model is out, the load is refused."""
    from core.inference import gpu_residency

    _pc(monkeypatch, ram_gib = 36, pool_gib = 31, ram_free_gib = 34)
    _busy_gpu(monkeypatch, 20, 31)
    monkeypatch.setattr(gpu_residency, "media_load_frees_vram_mib", lambda: {0: 11 * GIB})
    klein = types.SimpleNamespace(headroom = lambda _tiled: 2947)
    monkeypatch.setattr(dm, "calibrated_image_activation", lambda *_a, **_k: klein)
    assert _gguf_plan(monkeypatch, 9)["incompatible_reason"] is not None


@pytest.mark.parametrize("dtype, refused", [("bfloat16", False), ("float32", True)])
def test_a_gguf_is_priced_at_the_dtype_its_encoders_load_in(monkeypatch, dtype, refused):
    _pc(monkeypatch, ram_gib = 64, platform = "win32")
    plan = _gguf_plan(monkeypatch, 4, dtype)
    assert (plan["incompatible_reason"] is not None) is refused


def test_a_gguf_whose_family_has_no_size_table_is_not_judged_early(monkeypatch):
    _pc(monkeypatch)
    monkeypatch.setattr(D, "family_bf16_components_gb", lambda *a, **k: None)
    assert _gguf_plan(monkeypatch, 13)["incompatible_reason"] is None


def test_a_request_is_checked_against_the_pool_of_an_offloaded_model():
    memory = DeviceMemory("rocm", "cuda", "unified_memory", 9_000, 16_000)
    call = dict(width = 2048, height = 2048, batch_size = 4, family = "z-image")
    assert dm.image_activation_verdict(device_memory = memory, **call).action == "run"
    assert dm.request_device_memory(memory, "none") is memory
    card = dm.request_device_memory(memory, "group")
    assert card.memory_kind == "discrete_vram" and card.free_mib == 9_000
    assert dm.image_activation_verdict(device_memory = card, **call).action == "refuse"


@pytest.mark.parametrize(
    "policy, integrated, ram_free_gib, off, limits",
    [
        ("group", True, 14, False, [0.75, 1.0]),  # 2 held + 14 free - 4 for the system, of 16 GB
        ("group", True, 40, False, [1.0, 1.0]),
        ("group", True, 3, False, [1 / 16, 1.0]),  # 1 short of the 4: out of what PyTorch holds
        ("none", True, 14, False, []),
        ("group", False, 14, False, []),
        ("group", True, 14, True, []),
    ],
)
def test_a_picture_leaves_ram_to_the_system(
    monkeypatch, policy, integrated, ram_free_gib, off, limits
):
    import torch

    from core.inference import host_pinning, rocm_card_room

    _pc(monkeypatch, ram_free_gib = ram_free_gib)
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: integrated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 << 30)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: 1.0, raising = False
    )
    seen, given_back = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: given_back.append(1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: seen.append(f))
    if off:
        monkeypatch.setenv(rocm_card_room.ROOM_ENV, "0")
    state = types.SimpleNamespace(offload_policy = policy, device = "cuda")
    with rocm_card_room.render_room(state):
        assert rocm_card_room.ram_is_limited() is bool(limits)
    assert seen == limits and not rocm_card_room.ram_is_limited()
    assert bool(given_back) is (ram_free_gib == 3)


def test_the_limit_is_set_on_the_models_own_gpu(monkeypatch):
    import torch

    from core.inference import host_pinning, rocm_card_room

    _pc(monkeypatch, ram_free_gib = 14)  # the thread is on card 0, the model on the integrated GPU
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: device == "cuda:1")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index: (2 << 30) * index)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda index: 1.0, raising = False
    )
    seen = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: seen.append(a))
    state = types.SimpleNamespace(offload_policy = "group", device = "cuda", placed_ordinal = 1)
    with rocm_card_room.render_room(state):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert seen == [(0.75, 1), (1.0, 1)]


def test_a_stopped_picture_gives_the_limit_back(monkeypatch):
    import torch

    from core.inference import host_pinning, rocm_card_room

    _pc(monkeypatch, ram_free_gib = 14)
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 << 30)
    limit = [1.0]
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: limit[-1], raising = False
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, *a: limit.append(f)
    )
    state = types.SimpleNamespace(offload_policy = "group", device = "cuda")
    with pytest.raises(KeyboardInterrupt):
        with rocm_card_room.render_room(state):
            with rocm_card_room.render_room(state, counts = False):  # Hires fix inside a picture
                raise KeyboardInterrupt
    assert limit == [1.0, 0.75, 0.75, 0.75, 1.0]
    assert not rocm_card_room.ram_is_limited()


@pytest.mark.parametrize("limited", [True, False])
def test_a_decode_short_of_memory_moves_no_weights_into_limited_ram(monkeypatch, limited):
    import torch

    from core.inference import diffusion_vae_oom, rocm_card_room

    monkeypatch.setattr(rocm_card_room, "_RAM_LIMITED", [1] if limited else [])
    session = diffusion_vae_oom.DecodeSession.__new__(diffusion_vae_oom.DecodeSession)
    session.device, session.freed, session.log = torch.device("cuda"), False, []
    for name in ("_hook_torchao_resident", "_release_groups"):
        monkeypatch.setattr(session, name, lambda pipe: 0)
    monkeypatch.setattr(session, "_move_components", lambda pipe: 1)
    assert session.free_others(types.SimpleNamespace()) == (0 if limited else 1)


@pytest.mark.parametrize("second_run", [True, False])
def test_the_second_run_reads_no_learned_peak(monkeypatch, second_run):
    labels = []
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: {"transformer": (5000, "dit")})
    monkeypatch.setattr(dm, "_learned_read_label", lambda *a: ("exact build", False))
    monkeypatch.setattr(
        dm, "measured_image_runtime_mib", lambda *a, quant, **k: labels.append(quant)
    )
    token = dm._APU_POOL_CARD.set(second_run)
    try:
        dm._refine_plan_from_loaded_weights(
            types.SimpleNamespace(),
            types.SimpleNamespace(
                requested_mode = "auto",
                offload_policy = "group",
                device_memory = DeviceMemory("rocm", "cuda", "discrete_vram", 15_000, 16_000),
                estimates = dict(safe_device_budget_mib = 13_000),
            ),
            family = "z-image",
            speed_mode = "default",
        )
    finally:
        dm._APU_POOL_CARD.reset(token)
    assert labels == (["exact build|apu_pool"] if second_run else ["exact build"])


@pytest.fixture
def group_offload(monkeypatch):
    """diffusers' group offload with Studio's patch; a second CPU copy stands in for the weights on the GPU."""
    import torch

    go = pytest.importorskip("diffusers.hooks.group_offloading")
    for name in ("_onload_from_memory", "_offload_to_memory", "_pinned_memory_tensors", "_to_cpu"):
        if name in go.ModuleGroup.__dict__:
            monkeypatch.setattr(go.ModuleGroup, name, go.ModuleGroup.__dict__[name])
    dm.install_group_offload_buffer_restore()

    def copy_to_gpu(self, *a, **k):
        for module in self.modules:
            for t in (*module.parameters(), *module.buffers()):
                t.data = t.data.clone()

    monkeypatch.setattr(go.ModuleGroup, "_process_tensors_from_modules", copy_to_gpu)
    return types.SimpleNamespace(go = go, cpu = torch.device("cpu"))


@pytest.mark.parametrize("integrated", [True, False])
def test_offloaded_weights_keep_the_ram_they_came_from(monkeypatch, group_offload, integrated):
    import torch

    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: integrated)
    layer = torch.nn.Linear(4, 4)
    layer.register_buffer("scale", torch.ones(2))
    before = [t.data_ptr() for t in (layer.weight, layer.bias, layer.scale)]
    cpu = group_offload.cpu
    group = group_offload.go.ModuleGroup(
        modules = [layer], onload_device = cpu, offload_device = cpu, offload_leader = layer
    )
    for _ in range(2):
        group.onload_()
        assert layer.weight.data_ptr() != before[0]
        group.offload_()
        after = [t.data_ptr() for t in (layer.weight, layer.bias, layer.scale)]
        assert (after == before) is integrated
        if not integrated:
            break


@pytest.mark.parametrize("packed", [False, True], ids = ["16-bit", "gguf"])
def test_loras_change_between_pictures_of_offloaded_weights(monkeypatch, group_offload, packed):
    import torch

    peft = pytest.importorskip("peft")
    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)

    class Dit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(self._block() for _ in range(2))

        def _block(self):
            block = torch.nn.Module()
            block.to_q = torch.nn.Linear(32, 32, bias = False)
            if packed:
                gguf = pytest.importorskip("gguf")
                from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

                q8 = gguf.GGMLQuantizationType.Q8_0
                data = gguf.quants.quantize(block.to_q.weight.detach().numpy(), q8)
                block.to_q = GGUFLinear(32, 32, bias = False, compute_dtype = torch.float32)
                block.to_q.weight = GGUFParameter(torch.from_numpy(data), quant_type = q8)
            block.forward = lambda x: x + block.to_q(x)
            return block

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    plain = Dit()
    torch.manual_seed(0)
    streamed = Dit()
    group_offload.go.apply_group_offloading(
        streamed,
        onload_device = group_offload.cpu,
        offload_device = group_offload.cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    x = torch.randn(1, 32)
    host = [b.to_q.weight.data_ptr() for b in streamed.blocks]
    pictures = []

    def picture():
        out = plain(x)
        for _ in range(2):
            assert torch.equal(streamed(x), out)
        assert all(not torch.equal(out, other) for other in pictures)
        pictures.append(out)

    def each(change):
        for dit in (plain, streamed):
            change(dit)

    def layers(dit):
        return [m for m in dit.modules() if isinstance(m, peft.tuners.lora.LoraLayer)]

    def attach(dit):
        config = peft.LoraConfig(r = 2, lora_alpha = 2, target_modules = ["to_q"])
        peft.inject_adapter_in_model(config, dit)
        with torch.no_grad():
            for i, layer in enumerate(layers(dit)):
                layer.lora_A["default"].weight.fill_(0.1 + i)
                layer.lora_B["default"].weight.fill_(0.2)

    with torch.no_grad():
        picture()
        each(attach)
        picture()
        assert [m.base_layer.weight.data_ptr() for m in layers(streamed)] == host
        each(lambda dit: [m.set_scale("default", 0.5) for m in layers(dit)])
        picture()
        if packed:
            return  # packed weights are never merged into
        each(lambda dit: [m.merge() for m in layers(dit)])
        each(lambda dit: [m.lora_B["default"].weight.zero_() for m in layers(dit)])
        out = plain(x)
        assert torch.equal(streamed(x), out) and torch.equal(streamed(x), out)
        assert torch.allclose(out, pictures[-1], atol = 1e-4)
