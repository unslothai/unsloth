# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host RAM need pin only the int8 denoiser blocks that stream every step."""

import functools
import inspect
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from ._torchao_installed import needs_torchao
except ImportError:
    from _torchao_installed import needs_torchao

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_auto_policy import estimate_dense_quant
from core.inference.diffusion_denoiser_prequant import PIPELINE_SEED_DECLINED
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_families import detect_family_for_pick

RAM_16GB = 15_700
QWEN = "Qwen/Qwen-Image-2.1-Turbo"


@pytest.fixture
def real_fast_pin():
    return dm._fast_pin_supported


@pytest.fixture
def host(monkeypatch):
    """``available`` is free RAM in MiB."""
    state = {"available": 10_500, "total": RAM_16GB}
    for name in (
        "UNSLOTH_DIFFUSION_PARTIAL_DENOISER_PIN",
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.LATE_DENOISER_PIN_ENV,
        dm.PARTIAL_ENCODER_PIN_ENV,
        dm.PARTIAL_RESIDENT_ENV,
        dm.LATE_PARTIAL_PIN_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: True)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_installed_torchao_version", lambda: (0, 18))
    monkeypatch.setattr(dm, "_installed_diffusers_version", lambda: (0, 43))
    monkeypatch.setattr(dm, "_int8_tensor_pinnable", lambda: True)
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: state["total"])
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: state["available"])
    return state


def _planned(
    monkeypatch,
    repo,
    card_mib,
    speed_mode = None,
):
    """The real planner runs; only the card and the Hub are faked."""
    fam = detect_family_for_pick(repo, None, None)
    backend = DiffusionBackend()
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
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a, **_k: target)
    return backend._pipeline_planned_denoiser_scheme(
        fam,
        base = repo,
        kind = "pipeline",
        transformer_quant = "int8",
        speed_mode = speed_mode,
        repo_id = repo,
    )


@pytest.mark.parametrize("card_mib", [8_188, 12_282, 16_376])
def test_a_16gb_pc_keeps_the_hosted_int8_denoiser(host, monkeypatch, card_mib):
    assert _planned(monkeypatch, QWEN, card_mib) == "int8"


def test_the_kill_switch_restores_the_whole_pin_rule(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PARTIAL_DENOISER_PIN", "0")
    assert _planned(monkeypatch, QWEN, 12_282) == PIPELINE_SEED_DECLINED


def test_blocks_the_host_cannot_pin_still_decline(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_STAGED_TORCHAO_STREAM", "0")
    host["available"] = 5_000
    assert _planned(monkeypatch, QWEN, 8_188) == PIPELINE_SEED_DECLINED


def test_a_family_with_no_measured_peak_keeps_the_whole_pin_rule(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_STAGED_TORCHAO_STREAM", "0")
    monkeypatch.delitem(dm._MEASURED_IMAGE_PEAK_MIB, "krea-2")
    assert _planned(monkeypatch, "krea/Krea-2-Turbo", 12_282) == PIPELINE_SEED_DECLINED


def test_a_host_with_room_plans_as_before(host, monkeypatch):
    host.update(available = 40_000, total = 64_000)
    plan = types.SimpleNamespace(
        offload_policy = "streaming",
        estimates = {"model_dense_mib": 25_472, "companion_dense_mib": 18_024},
    )
    assert dm.torchao_offload_plan(plan, "int8", streamed_mib = 0) is plan


def _int8_blocks(n = 4):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    if "version" not in inspect.signature(Int8DynamicActivationInt8WeightConfig).parameters:
        pytest.skip("this torchao has no Int8Tensor weights")
    model = torch.nn.Sequential(*[torch.nn.Linear(64, 64, bias = False) for _ in range(n)])
    quantize_(model, Int8DynamicActivationInt8WeightConfig(version = 2))
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _leaf_ptrs(tensor):
    from core.inference.diffusion_pinned_arena import _plain_leaves
    return [t.data_ptr() for t in _plain_leaves(tensor)]


@needs_torchao
def test_only_the_streamed_int8_blocks_get_a_pinned_copy(host, monkeypatch):
    model = _int8_blocks()
    x = torch.randn(3, 64)
    want = model(x)
    pipe = types.SimpleNamespace()
    setattr(pipe, dm._PARTIAL_PIN_ATTR, True)
    assert dm._mark_partial_denoiser_pins(pipe, [model], None) is False  # the whole pin fits
    monkeypatch.setattr(dm, "_module_pin_mib", lambda _m: 7_000)
    monkeypatch.setenv(dm.LATE_PARTIAL_PIN_ENV, "0")
    assert dm._mark_partial_denoiser_pins(types.SimpleNamespace(), [model], None) is False
    assert dm._mark_partial_denoiser_pins(pipe, [model], None) is True
    # Keeps the copy stream, not the unstreamed fallback.
    kwargs = {"use_stream": True, "record_stream": True, "low_cpu_mem_usage": True}
    assert dm._torchao_group_offload_kwargs(model, kwargs, [0]) == kwargs
    assert dm._late_denoiser_pin_enabled(model, True)

    copies = []
    monkeypatch.setattr(
        dm, "registered_host_copy", lambda src: copies.append(src.nbytes) or src.clone()
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_a: None)
    groups = [types.SimpleNamespace(cpu_param_dict = {b.weight: b.weight.cpu()}) for b in model]
    groups[0]._unsloth_resident = groups[1]._unsloth_resident = True
    before = [_leaf_ptrs(b.weight) for b in model]
    one = sum(dm._page_bytes(n) for n in dm._storage_nbytes(model[0].weight))
    pinner = dm._GroupPinner(model, groups, torch.device("cpu"), fast = True, byte_cap = one)
    pinner.skip_resident = True
    pinner._run()

    after = [_leaf_ptrs(b.weight) for b in model]
    # blocks 0 and 1 stay on the card, block 2 fits the cap, block 3 does not
    assert [a == b for a, b in zip(after, before)] == [True, True, False, True]
    assert _leaf_ptrs(groups[2].cpu_param_dict[model[2].weight]) == after[2]
    assert sum(copies) == sum(dm._storage_nbytes(model[0].weight)) == pinner.pinned
    assert torch.equal(model(x), want)


class _NoMove(torch.nn.Linear):
    def to(self, *args, **kwargs):  # the CPU test host has no card to place the VAE on
        return self


@needs_torchao
@pytest.mark.parametrize(
    "why", ["planned", "less RAM than planned", "not even the streamed part fits", "switch"]
)
@pytest.mark.parametrize("tier", ["group", "group, encoders on the card", "streaming"])
def test_a_denoiser_ram_cannot_pin_streams_and_pins_late(host, monkeypatch, tier, why):
    """The int8 weights built during the load can take the RAM a planned whole pin needs."""
    pytest.importorskip("diffusers")
    applied, deferred = [], []
    for name, value in {
        "_apply_group_offloading_packed": lambda _apply, m, kw, _log: applied.append((m, kw)),
        "_defer_pinning": lambda _p, m, *_a, **kw: deferred.append((m, kw)) or True,
        "_module_weight_mib": lambda _m: 7_000,
        "_module_pin_mib": lambda m: 7_000 if m is dit else 100,
        "_encoder_background_pin_wanted": lambda *_a, **_k: False,
        "install_group_pin_wait": lambda: True,
        "_pin_vision_embedding_device": lambda _m: None,
        "_pin_top_level_group": lambda *_a, **_k: True,
        "install_group_prefetch": lambda *_a, **_k: 0,
        "_keep_groups_resident": lambda *_a, **_k: 0,
        "_streaming_prefetch_enabled": lambda: True,
        "_streamable_components": lambda _p, _t: {
            "transformer": (dit, "block_level"),
            "text_encoder": (te, "leaf_level"),
        },
    }.items():
        monkeypatch.setattr(dm, name, value)
    dit, te = _int8_blocks(), torch.nn.Sequential(_NoMove(4, 4))
    te.to = lambda *_a, **_k: te
    pipe = types.SimpleNamespace(transformer = dit, text_encoder = te, vae = _NoMove(4, 4))
    pipe.components = {"transformer": dit, "text_encoder": te, "vae": pipe.vae}
    setattr(pipe, dm._PARTIAL_PIN_ATTR, why == "planned")
    if why == "switch":
        monkeypatch.setenv(dm.LATE_PARTIAL_PIN_ENV, "0")
    if why == "not even the streamed part fits":
        host["available"] = 5_500
    if tier.startswith("group"):
        assert dm._apply_group_offload(
            pipe,
            "cuda",
            None,
            stream_text_encoders = tier == "group",
            resident_transformer_mib = 5_000,
        )
    else:
        dm._apply_streaming_offload(pipe, "cuda", None, resident_transformer_mib = 5_000)
    kw = next(k for m, k in applied if m is dit)
    streams = why in ("planned", "less RAM than planned")
    if why != "planned" and tier == "group, encoders on the card":
        # A whole pin replaces weights built in RAM one by one, taking no RAM beside them.
        assert kw["use_stream"] and not kw.get("low_cpu_mem_usage") and not deferred
        return
    assert kw["use_stream"] is streams
    assert [m for m, _k in deferred] == ([dit] if streams else [])
    assert bool(getattr(pipe, dm._LATE_PARTIAL_PIN_ATTR, False)) is (why == "less RAM than planned")
    if streams:
        assert kw["low_cpu_mem_usage"] and deferred[0][1]["skip_resident"]


def test_the_reserve_holds_through_the_first_picture(host, monkeypatch):
    monkeypatch.setattr(dm, "trim_host_heap_after_load", lambda *_a: None)
    module, pipe = torch.nn.Linear(2, 2), types.SimpleNamespace()
    before = dm._late_image_encoder_pin_cap(pipe, module)()
    assert before == dm._pin_budget_mib() << 20
    setattr(pipe, dm._LATE_PARTIAL_PIN_ATTR, True)
    assert before - dm._late_image_encoder_pin_cap(pipe, module)() == 2_560 << 20
    host["available"] = 5_000
    assert dm._late_image_encoder_pin_cap(pipe, module)() == 0


def _late_marked(
    monkeypatch,
    host,
    resident_mib,
    available = 12_000,
):
    host.update(available = available, total = 32_000)
    model, pipe = _int8_blocks(), types.SimpleNamespace()
    monkeypatch.setattr(dm, "_module_pin_mib", lambda _m: 13_120)
    monkeypatch.setattr(dm, "_module_weight_mib", lambda _m: 13_019)
    return model, pipe, dm._mark_partial_denoiser_pins(pipe, [model], None, resident_mib)


@needs_torchao
@pytest.mark.parametrize("resident_mib", [None, 0, 13_019, 20_000])
def test_a_denoiser_with_nothing_to_pin_or_no_known_split_loads_as_before(
    host, monkeypatch, resident_mib
):
    model, pipe, marked = _late_marked(monkeypatch, host, resident_mib)
    assert marked is False and dm._PARTIAL_PIN_ATTR not in model.__dict__
    assert dm._first_render_reserve_mib(pipe) == 0


@needs_torchao
def test_the_retry_after_an_oom_starts_without_the_mark(host, monkeypatch):
    model, pipe, marked = _late_marked(monkeypatch, host, 10_277)
    assert marked is True and dm._first_render_reserve_mib(pipe) == 2_560
    # the retry keeps nothing on the card: the whole model streams and does not fit
    assert dm._mark_partial_denoiser_pins(pipe, [model], None, None) is False
    assert dm._PARTIAL_PIN_ATTR not in model.__dict__
    assert dm._first_render_reserve_mib(pipe) == 0


@needs_torchao
@pytest.mark.parametrize("available, whole", [(9_300, False), (12_500, True)])
@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_an_encoder_pinned_whole_leaves_the_first_picture_its_ram(
    host, monkeypatch, tier, available, whole
):
    """4500 MiB to pin: blocks (2000) and encoder (2400) fit, but not with the first picture's 2560."""
    pytest.importorskip("diffusers")
    deferred = {}
    dit, te = _int8_blocks(), torch.nn.Sequential(_NoMove(4, 4))
    te.to = lambda *_a, **_k: te
    for name, value in {
        "_module_pin_mib": lambda m: 9_000 if m is dit else 2_400,
        "_module_weight_mib": lambda _m: 9_000,
        "_module_registered_mib": lambda _m: 2_400,
        "_encoder_background_pin_wanted": lambda *_a: True,
        "_apply_group_offloading_packed": lambda *_a, **_k: None,
        "_pin_top_level_group": lambda *_a, **_k: True,
        "install_group_prefetch": lambda *_a, **_k: 0,
        "install_group_pin_wait": lambda: True,
        "_keep_groups_resident": lambda *_a, **_k: 0,
        "_keep_token_table_on_host": lambda *_a, **_k: None,
        "_defer_pinning": lambda _p, m, *_a, **k: deferred.update({id(m): k}) or True,
    }.items():
        monkeypatch.setattr(dm, name, value)
    import diffusers.hooks

    from core.inference import diffusion_offload_prefetch as prefetch

    real = diffusers.hooks.apply_group_offloading
    monkeypatch.setattr(prefetch, "install_group_prefetch", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        diffusers.hooks,
        "apply_group_offloading",
        functools.wraps(real)(lambda *_a, **_k: None),
    )
    host.update(available = available, total = 32_000)
    pipe = types.SimpleNamespace(transformer = dit, text_encoder = te, vae = _NoMove(4, 4))
    pipe.components = {"transformer": dit, "text_encoder": te, "vae": pipe.vae}
    if tier == "group":
        assert dm._apply_group_offload(
            pipe, "cuda", None, stream_text_encoders = True, resident_transformer_mib = 7_000
        )
    else:
        dm._apply_streaming_offload(pipe, "cuda", None, resident_transformer_mib = 7_000)
    assert dm._first_render_reserve_mib(pipe) == 2_560
    assert callable(deferred[id(dit)]["byte_cap"])
    assert (deferred[id(te)]["byte_cap"] is None) is whole


def _pins(
    monkeypatch,
    host,
    tier,
    available,
    dit_mib,
    encoder_mib,
    planned = True,
    dit = None,
    slabs = False,
):
    """MiB a 16 GB PC page-locks for the denoiser and for the encoder, and MiB set aside before the top-level weights."""
    pytest.importorskip("diffusers")
    order, caps, aside = [], {}, []
    dit = _int8_blocks() if dit is None else dit
    te = torch.nn.Sequential(_NoMove(4, 4))
    te.to = lambda *_a, **_k: te
    size = {id(dit): dit_mib, id(te): encoder_mib}

    def defer(
        pipe,
        module,
        *_a,
        byte_cap = None,
        **_k,
    ):
        order.append(module)
        pinner = types.SimpleNamespace(
            module = module,
            byte_cap = byte_cap,
            outstanding_bytes = lambda: size[id(module)] << 20 if module not in done else 0,
        )
        pipe.__dict__.setdefault(dm._PENDING_PINS_ATTR, []).append(pinner)
        return True

    done = []
    for name, value in {
        "_module_pin_mib": lambda m: size[id(m)],
        "_module_weight_mib": lambda m: size[id(m)],
        "_module_registered_mib": lambda m: size[id(m)],
        "_encoder_background_pin_wanted": lambda *_a: True,
        "_apply_group_offloading_packed": lambda *_a, **_k: None,
        "_encoder_slab_pins": lambda: slabs,  # what Windows does in place of a prefix
        "_pin_top_level_group": lambda _m, _log, mib, **_k: aside.append(mib[0]) or True,
        "install_group_prefetch": lambda *_a, **_k: 0,
        "install_group_pin_wait": lambda: True,
        "_keep_groups_resident": lambda *_a, **_k: 0,
        "_keep_token_table_on_host": lambda *_a, **_k: None,
        "trim_host_heap_after_load": lambda *_a: None,
        "_defer_pinning": defer,
    }.items():
        monkeypatch.setattr(dm, name, value)
    import diffusers.hooks

    from core.inference import diffusion_offload_prefetch as prefetch

    real = diffusers.hooks.apply_group_offloading
    monkeypatch.setattr(prefetch, "install_group_prefetch", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        diffusers.hooks, "apply_group_offloading", functools.wraps(real)(lambda *_a, **_k: None)
    )
    host.update(available = available, total = RAM_16GB)
    pipe = types.SimpleNamespace(transformer = dit, text_encoder = te, vae = _NoMove(4, 4))
    pipe.components = {"transformer": dit, "text_encoder": te, "vae": pipe.vae}
    setattr(pipe, dm._PARTIAL_PIN_ATTR, planned)
    if tier == "group":
        assert dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True)
    else:
        dm._apply_streaming_offload(pipe, "cuda", None)
    # each pin starts when the ones before it are done and takes what its cap leaves it
    for pinner in list(pipe.__dict__.get(dm._PENDING_PINS_ATTR, ())):
        if pinner.byte_cap is None:  # locked whole, whoever comes first
            caps[id(pinner.module)] = size[id(pinner.module)]
            host["available"] -= caps[id(pinner.module)]
            done.append(pinner.module)
    for pinner in list(pipe.__dict__.get(dm._PENDING_PINS_ATTR, ())):
        if pinner.byte_cap is not None:
            take = min(size[id(pinner.module)], pinner.byte_cap() >> 20)
            caps[id(pinner.module)] = take
            host["available"] -= take
            done.append(pinner.module)
    return caps.get(id(dit), 0), caps.get(id(te), 0), aside[0]


@needs_torchao
@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_the_denoiser_every_step_reads_is_locked_before_the_encoder(host, monkeypatch, tier):
    """RTX 3060 PC with 13.5 GB: 1.6 of 12.4 GiB were locked, 3.3 GiB went to the encoder a prompt reads once."""
    budget = 10_633 - 4_096
    assert _pins(monkeypatch, host, tier, 10_633, 12_672, 4_116) == (budget, 0, 0)


@needs_torchao
@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_the_switch_locks_the_encoder_whole_as_before(host, monkeypatch, tier):
    monkeypatch.setenv(dm.DENOISER_PINS_FIRST_ENV, "0")
    dit, encoder, _aside = _pins(monkeypatch, host, tier, 10_633, 12_672, 4_116)
    assert encoder == 4_116 and dit == 10_633 - 4_096 - 4_116


@needs_torchao
@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_ram_for_both_locks_both_whole(host, monkeypatch, tier):
    _dit, encoder, _aside = _pins(monkeypatch, host, tier, 24_000, 12_672, 4_116, planned = False)
    assert encoder == 4_116


@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_a_16_bit_denoiser_first_still_locks_its_top_level_weights(host, monkeypatch, tier):
    """The encoder is promised nothing, so nothing is set aside for it."""
    dit = torch.nn.Module()
    dit.transformer_blocks = torch.nn.ModuleList(_NoMove(4, 4) for _ in range(2))
    pins = _pins(monkeypatch, host, tier, 10_633, 12_672, 4_116, planned = False, dit = dit)
    assert pins == (10_633 - 4_096, 0, 0)


@needs_torchao
@pytest.mark.parametrize("tier", ["group", "streaming"])
@pytest.mark.parametrize("system", ["Windows", "WSL2"])
def test_windows_locks_not_one_mib_more_than_before(real_fast_pin, host, monkeypatch, tier, system):
    """Page-locked RAM counts against the Windows commit limit, so no share of the denoiser is added there."""
    with monkeypatch.context() as m:
        m.setattr(dm.sys, "platform", "win32")
        assert not real_fast_pin("cuda")
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: False)
    sizes = (host, tier, 10_633, 12_672, 4_116)
    now = _pins(monkeypatch, *sizes, slabs = system == "Windows")
    monkeypatch.setenv(dm.DENOISER_PINS_FIRST_ENV, "0")
    assert now == _pins(monkeypatch, *sizes, slabs = system == "Windows")
    assert now[:2] == (0, 4_116)
