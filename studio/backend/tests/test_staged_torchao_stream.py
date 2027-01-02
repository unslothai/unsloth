# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Refusing the int8 denoiser on a 16 GB Windows PC loaded the bf16 shards, twice the bytes; it must stream instead."""

from __future__ import annotations

import contextlib
import copy
import inspect
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from . import test_diffusion_pipeline_prequant as loads
    from ._torchao_installed import needs_torchao
except ImportError:
    import test_diffusion_pipeline_prequant as loads
    from _torchao_installed import needs_torchao

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as op
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_auto_policy import estimate_dense_quant
from core.inference.diffusion_denoiser_prequant import PIPELINE_SEED_DECLINED
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_families import detect_family_for_pick

SWITCH = "UNSLOTH_DIFFUSION_STAGED_TORCHAO_STREAM"
QWEN = "Qwen/Qwen-Image-2.1-Turbo"
KLEIN = "black-forest-labs/flux-3-image-klein"
KREA = "krea/Krea-2-Turbo"


@pytest.fixture
def host(monkeypatch):
    state = {"available": 8_500, "total": 15_900, "platform": "win32", "capped": False}
    for name in (
        SWITCH,
        "UNSLOTH_DIFFUSION_PARTIAL_DENOISER_PIN",
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.LATE_DENOISER_PIN_ENV,
        dm.PARTIAL_ENCODER_PIN_ENV,
        dm.PARTIAL_RESIDENT_ENV,
        dm.STREAMING_PREFETCH_ENV,
        op.ASYNC_PREFETCH_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    for name, value in {
        "_fast_pin_supported": lambda device = None: (
            state["platform"] == "linux" and not state["capped"]
        ),
        "_pinned_memory_capped": lambda: state["capped"],
        "host_pinning_allowed": lambda *a, **k: True,
        "is_rocm_torch": lambda _torch: False,
        "_installed_torchao_version": lambda: (0, 18),
        "_installed_diffusers_version": lambda: (0, 43),
        "_int8_tensor_pinnable": lambda: True,
        "_cgroup_memory_limit_mib": lambda: None,
        "_host_ram_capacity_mib": lambda: state["total"],
        "_available_system_memory_mib": lambda: state["available"],
        "_windows_commit_headroom_mib": lambda: state["available"] + 6_000,
    }.items():
        monkeypatch.setattr(dm, name, value)
    return state


def _fake_card(monkeypatch, repo, card_mib):
    fam = detect_family_for_pick(repo, None, None)
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    none = lambda *_a, **_k: None  # noqa: E731
    for name, value in {
        "dense_transformer_supported": lambda _t: True,
        "_pipeline_quant_uncompilable_reason": none,
        "_auto_keeps_bf16_reason": none,
        "start_probe_table_prewarm": none,
        "join_probe_table_prewarm": none,
        "_planned_quant_scheme": lambda *_a, **_k: "int8",
        "_is_local_cache_entry": lambda _s: False,
        "_prequant_bakes_auto_accumulate": lambda _s: False,
        "denoiser_prequant_source": lambda *_a, **_k: types.SimpleNamespace(kind = "repo"),
        "snapshot_device_memory": lambda _t: dm.DeviceMemory(
            "cuda", "cuda", "discrete_vram", card_mib - 500, card_mib
        ),
        "resolve_dense_quant_candidate": lambda **_k: estimate_dense_quant(
            fam, "int8", base_repo = repo, prequant_available = True
        ),
    }.items():
        monkeypatch.setattr(dmod, name, value)
    monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", lambda *_a, **_k: target)
    return fam


def _picked(monkeypatch, host, repo, card_mib):
    fam = _fake_card(monkeypatch, repo, card_mib)
    with monkeypatch.context() as patch:
        patch.setattr(dm.sys, "platform", host["platform"])
        return DiffusionBackend()._pipeline_planned_denoiser_scheme(
            fam,
            base = repo,
            kind = "pipeline",
            transformer_quant = "int8",
            speed_mode = None,
            repo_id = repo,
        )


@pytest.mark.parametrize("card_mib", [8_188, 12_282, 16_376])
@pytest.mark.parametrize("repo", ["Tongyi-MAI/Z-Image-Turbo", KLEIN, QWEN, KREA])
def test_a_16gb_windows_pc_loads_the_hosted_int8_denoiser(host, monkeypatch, repo, card_mib):
    assert _picked(monkeypatch, host, repo, card_mib) == "int8"


@pytest.mark.parametrize(
    "platform, repo, card_mib, total, available",
    [
        # RTX 5070 held to 8 GB, Dec 22: bf16 at 5.9 s a step, then the server was killed
        ("linux", QWEN, 8_188, 15_700, 8_500),
        ("linux", KREA, 12_282, 32_400, 18_000),
        ("win32", KREA, 12_282, 32_400, 18_000),
    ],
)
def test_blocks_the_host_cannot_pin_do_not_cost_the_int8_pick(
    host, monkeypatch, platform, repo, card_mib, total, available
):
    host.update(platform = platform, total = total, available = available)
    assert _picked(monkeypatch, host, repo, card_mib) == "int8"


hub = loads.hub


@pytest.mark.parametrize("staged", [True, False])
def test_the_load_leaves_the_released_shards_out_of_the_download(host, hub, monkeypatch, staged):
    monkeypatch.setenv(SWITCH, "1" if staged else "0")
    planner = DiffusionBackend._pipeline_planned_denoiser_scheme
    backend, seen, fetched = loads._run_load_backend(monkeypatch, planned = "int8")
    _fake_card(monkeypatch, loads.Z_IMAGE_REPO, 12_282)
    picked = []

    def plan(self, *args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(dm.sys, "platform", host["platform"])
            picked.append(planner(self, *args, **kwargs))
        return picked[-1]

    monkeypatch.setattr(DiffusionBackend, "_pipeline_planned_denoiser_scheme", plan)
    entry = (loads.PREQUANT_REPO, loads.PREQUANT_FILE, loads.PREQUANT_BYTES)
    monkeypatch.setattr(
        DiffusionBackend,
        "_dit_prequant_plan_source",
        lambda *_a, **_k: entry if picked and picked[-1] == "int8" else None,
    )
    backend._run_load(repo_id = loads.Z_IMAGE_REPO, model_kind = "pipeline", _load_token = 1)
    assert backend._loading is None, getattr(backend._loading, "error", None)
    assert seen["_pipeline_prequant_planned"] == ("int8" if staged else PIPELINE_SEED_DECLINED)
    assert seen["_pipeline_prequant_skipped"] == (tuple(loads.DENOISER_SHARDS) if staged else ())
    assert fetched == ([entry] if staged else [])


@pytest.mark.parametrize("repo", ["Tongyi-MAI/Z-Image-Turbo", KLEIN, QWEN, KREA])
@pytest.mark.parametrize("total, available", [(15_900, 8_500), (64_000, 50_000)])
@pytest.mark.parametrize("on_disk, expected", [("", "int8"), ("full", None), ("both", "int8")])
def test_balanced_reads_the_hosted_int8_denoiser_with_little_and_with_much_ram(
    host, monkeypatch, repo, total, available, on_disk, expected
):
    host.update(platform = "linux", total = total, available = available)
    fam = _fake_card(monkeypatch, repo, 16_376)
    monkeypatch.setattr(dmod, "denoiser_prequant_cached", lambda *_a, **_k: on_disk == "both")
    monkeypatch.setattr(
        DiffusionBackend, "_released_transformer_cached", staticmethod(lambda _repo: bool(on_disk))
    )
    with monkeypatch.context() as patch:
        patch.setattr(dm.sys, "platform", host["platform"])
        picked = DiffusionBackend()._pipeline_planned_denoiser_scheme(
            fam,
            base = repo,
            kind = "pipeline",
            transformer_quant = None,
            speed_mode = None,
            memory_mode = "balanced",
            repo_id = repo,
        )
    assert picked == expected


@pytest.mark.parametrize("case", ["switch", "partial", "capped", "rocm", "no_prefetch", "pins_off"])
def test_hosts_that_cannot_stage_keep_their_pick(host, monkeypatch, case):
    if case == "switch":
        monkeypatch.setenv(SWITCH, "0")
    elif case == "partial":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_PARTIAL_DENOISER_PIN", "0")
    elif case == "capped":
        host.update(platform = "linux", capped = True)
    elif case == "rocm":
        monkeypatch.setattr(dm, "is_rocm_torch", lambda _torch: True)
    elif case == "no_prefetch":
        monkeypatch.setenv(op.ASYNC_PREFETCH_ENV, "0")
    else:
        monkeypatch.setenv(dm.GROUP_OFFLOAD_PIN_ENV, "0")
    assert _picked(monkeypatch, host, QWEN, 12_282) == PIPELINE_SEED_DECLINED


@pytest.mark.parametrize("memory", [None, ("xpu", False), ("cuda", True)])
def test_only_a_discrete_nvidia_card_stages(host, memory):
    plan = types.SimpleNamespace(
        offload_policy = "streaming",
        estimates = {"model_dense_mib": 25_472, "companion_dense_mib": 18_024},
        device_memory = memory and types.SimpleNamespace(device = memory[0], is_unified = memory[1]),
    )
    assert dm.torchao_offload_plan(plan, "int8", staged = True) is None


def test_a_build_quantised_at_load_still_has_to_pin(host):
    plan = types.SimpleNamespace(
        offload_policy = "streaming",
        estimates = {"model_dense_mib": 25_472, "companion_dense_mib": 18_024},
    )
    assert dm.torchao_offload_plan(plan, "int8") is None


def test_low_vram_keeps_its_whole_module_tier(host, monkeypatch):
    plan = types.SimpleNamespace(
        offload_policy = "streaming",
        estimates = {"model_dense_mib": 25_472, "companion_dense_mib": 18_024},
    )
    whole = object()
    monkeypatch.setattr(dm, "_low_vram_whole_module", lambda _plan: whole)
    monkeypatch.setattr(dm, "_model_offload_fits_quantised", lambda placed: placed is whole)
    assert dm.torchao_offload_plan(plan, "int8", staged = True) is whole


def test_a_host_with_room_plans_as_before(host):
    host.update(available = 40_000, total = 64_000)
    plan = types.SimpleNamespace(
        offload_policy = "streaming",
        estimates = {"model_dense_mib": 25_472, "companion_dense_mib": 18_024},
    )
    assert dm.torchao_offload_plan(plan, "int8", staged = True) is plan


@needs_torchao
@pytest.mark.parametrize("available, pageable", [(8_500, True), (40_000, False)])
@pytest.mark.parametrize("te_streams", [True, False])
def test_group_offload_pins_no_more_than_the_host_holds(
    host, monkeypatch, te_streams, available, pageable
):
    hooks = pytest.importorskip("diffusers.hooks")
    host.update(available = available, total = 64_000 if available > 16_000 else 15_900)
    net, te, asked = _int8_net(), _NoMove(4, 4), {}

    def apply_group_offloading(module, **kwargs):
        if module is net:
            asked.update(kwargs)
        raise RuntimeError("asked")

    apply_group_offloading.__signature__ = inspect.signature(hooks.apply_group_offloading)
    monkeypatch.setattr(hooks, "apply_group_offloading", apply_group_offloading)
    monkeypatch.setattr(dm, "_module_pin_mib", lambda m: 13_794 if m is net else 100)
    monkeypatch.setattr(dm, "_encoder_background_pin_wanted", lambda *_a, **_k: False)
    pipe = types.SimpleNamespace(transformer = net, text_encoder = te)
    pipe.components = {"transformer": net, "text_encoder": te}
    setattr(pipe, dm._PARTIAL_PIN_ATTR, True)
    dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = te_streams)
    assert asked["use_stream"] and asked["low_cpu_mem_usage"] is pageable


def _int8_net(blocks = 4, width = 64):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    if "version" not in inspect.signature(Int8DynamicActivationInt8WeightConfig).parameters:
        pytest.skip(reason = "this torchao builds v1 int8 weights only, which have no Int8Tensor")
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                torch.nn.Linear(width, width, bias = False).to(torch.bfloat16) for _ in range(blocks)
            )

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    net = Net()
    quantize_(net, Int8DynamicActivationInt8WeightConfig(version = 2))
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class _Stream:
    def __init__(self, *a, **k):
        pass

    wait_event = wait_stream = lambda self, other: None
    synchronize = lambda self: None


class _Event:
    def __init__(self, *a, **k):
        pass

    record = lambda self, stream = None: None
    query = lambda self: False  # never done on its own: the window has to wait for it
    synchronize = lambda self: None


class _NoMove(torch.nn.Linear):
    def to(self, *args, **kwargs):
        return self


@needs_torchao
def test_unpinned_int8_blocks_stream_through_the_window(host, monkeypatch):
    hooks = pytest.importorskip("diffusers.hooks")
    net = _int8_net()
    x = torch.randn(2, 64, dtype = torch.bfloat16)
    with torch.no_grad():
        want = copy.deepcopy(net)(x)
    cpu, staged, asked = torch.device("cpu"), [], {}
    real_apply, real_pin = hooks.apply_group_offloading, torch.Tensor.pin_memory

    def pin_memory(self, *args, **kwargs):
        if op._inner(self):
            return real_pin(self, *args, **kwargs)  # torchao's own op pins the inner tensors
        staged.append(self.numel() * self.element_size())
        return self.clone()

    def apply_group_offloading(module, **kwargs):
        if module is not net:
            return
        asked.update(kwargs)
        # diffusers refuses a stream on a CPU device: give its groups what this apply asks for
        real_apply(
            module,
            onload_device = cpu,
            offload_device = cpu,
            offload_type = kwargs["offload_type"],
            num_blocks_per_group = 1,
        )
        for group in dm._offload_groups(module):
            group.stream, group.record_stream = stream, kwargs.get("record_stream", False)
            group.cpu_param_dict = {
                t: group._to_cpu(t, kwargs.get("low_cpu_mem_usage", False))
                for t in op._group_tensors(group)
            }

    stream = _Stream()
    apply_group_offloading.__signature__ = inspect.signature(real_apply)
    monkeypatch.setattr(hooks, "apply_group_offloading", apply_group_offloading)
    for name, value in {
        "is_available": lambda: True,
        "is_current_stream_capturing": lambda: False,
        "Stream": _Stream,
        "Event": _Event,
        "current_stream": lambda *a, **k: _Stream(),
        "stream": lambda s: contextlib.nullcontext(),
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    te = torch.nn.Sequential(torch.nn.Linear(4, 4))
    for name, value in {
        "_module_pin_mib": lambda m: 7_000 if m is net else 100,
        "_encoder_background_pin_wanted": lambda *_a, **_k: False,
        "_pin_vision_embedding_device": lambda _m: None,
        "_pin_top_level_group": lambda *_a, **_k: True,
        "_streamable_components": lambda _p, _t: {
            "transformer": (net, "block_level"),
            "text_encoder": (te, "leaf_level"),
        },
    }.items():
        monkeypatch.setattr(dm, name, value)
    pipe = types.SimpleNamespace(transformer = net, text_encoder = te, vae = _NoMove(4, 4))
    pipe.components = {"transformer": net, "text_encoder": te, "vae": pipe.vae}
    setattr(pipe, dm._PARTIAL_PIN_ATTR, True)
    dm.install_group_offload_buffer_restore()
    dm._apply_streaming_offload(pipe, "cuda", None)

    assert asked["use_stream"] and asked["low_cpu_mem_usage"]
    pf = op.module_prefetcher(net)
    assert pf is not None and len(pf.groups) >= 4
    pf.device = cpu
    leaves = lambda: [op._plain_leaves(p)[0].data_ptr() for p in net.parameters()]  # noqa: E731
    before = leaves()
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(net(x), want)
    assert pf.stats["copies"] >= 12 and len(staged) >= 12
    assert 0 < pf.peak_staged_bytes <= pf.window
    assert leaves() == before
