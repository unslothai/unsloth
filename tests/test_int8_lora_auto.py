# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect
import types

import pytest
import torch

from unsloth import precision as P
from unsloth.models import float8_training as f8t

GIB = 1 << 30
_REAL_SINGLE_CUDA_DEVICE = f8t._single_cuda_device


def _gpu_class_stub(gpu):
    sig = inspect.signature(P.current_gpu_class)

    def stub(*args, **kwargs):
        sig.bind(*args, **kwargs)
        return gpu

    stub.__signature__ = sig
    return stub


def _model(
    dtype = torch.bfloat16,
    quantized = False,
    hidden = 4096,
):
    model = torch.nn.Sequential(torch.nn.Linear(256, 256, bias = False, dtype = dtype))
    if quantized:
        model[0].weight.quant_state = object()
    model.config = types.SimpleNamespace(hidden_size = hidden, model_type = "qwen3")
    return model


@pytest.fixture
def geforce(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    state = {
        "name": "NVIDIA GeForce RTX 5090",
        "cap": (12, 0),
        "free": 64 * GIB,
        "offload": True,
        "vram": 24 * GIB,
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: False)
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current", device = None: None)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: state["vram"], raising = False)
    monkeypatch.setattr(
        f8t,
        "_load_fp8_lora_kernels",
        lambda: types.SimpleNamespace(offload_supported = lambda: state["offload"]),
    )
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(available = state["free"])
    )
    return state


@pytest.mark.parametrize(
    "name, cap",
    [
        ("NVIDIA GeForce RTX 5090", (12, 0)),
        ("NVIDIA GeForce RTX 4090", (8, 9)),
        ("NVIDIA GeForce RTX 3090", (8, 6)),
    ],
)
def test_measured_geforce_16bit_lora_picks_int8(geforce, capsys, name, cap):
    geforce.update(name = name, cap = cap)
    assert f8t.int8_lora_auto_reason(_model()) is None
    assert f8t.int8_lora_from_env(_model()) == "int8_lora_rotated"
    out = capsys.readouterr().out
    assert name.replace("NVIDIA ", "") in out and "UNSLOTH_LORA_BASE_INT8=0" in out


@pytest.mark.parametrize(
    "change, said",
    [
        (dict(name = "NVIDIA RTX PRO 5000 Blackwell"), "GeForce"),
        (dict(name = "NVIDIA RTX PRO 6000D Blackwell"), "GeForce"),
        (dict(name = "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb"), "GeForce"),
        (dict(name = "NVIDIA RTX A6000", cap = (8, 6)), "GeForce"),
        (dict(name = "NVIDIA L40S", cap = (8, 9)), "data-center"),
        (dict(name = "NVIDIA RTX 6000 Ada Generation", cap = (8, 9)), "data-center"),
        (dict(name = "NVIDIA A30", cap = (8, 0)), "sm_80"),
        (dict(name = "NVIDIA A100-SXM4-40GB MIG 3g.20gb", cap = (8, 0)), "sm_80"),
        (dict(name = "NVIDIA H100 80GB HBM3", cap = (9, 0)), "sm90"),
        (dict(name = "NVIDIA Jetson AGX Orin", cap = (8, 7)), "sm_87"),
        (dict(name = "NVIDIA GeForce RTX 2080 Ti", cap = (7, 5)), "sm75"),
        (dict(name = "NVIDIA B200", cap = (10, 0)), "sm100"),
        (dict(name = "NVIDIA GeForce RTX 5090", cap = (12, 1)), "sm_121"),
        (dict(free = 2 * GIB), "host RAM"),
        (dict(offload = False), "host RAM"),
        (dict(vram = 64 << 20), "free GPU memory"),
    ],
)
def test_other_cards_and_setups_stay_16bit(geforce, capsys, change, said):
    geforce.update(change)
    assert said in f8t.int8_lora_auto_reason(_model())
    assert f8t.int8_lora_from_env(_model()) is None
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "kwargs, model, said",
    [
        (dict(full_finetuning = True), _model(), "full finetuning"),
        (dict(qat_scheme = "int8-int4"), _model(), "QAT"),
        (dict(fast_inference = True), _model(), "vLLM"),
        ({}, _model(quantized = True), "16-bit"),
        ({}, _model(torch.float32), "16-bit"),
        ({}, _model(hidden = 1024), "hidden size"),
    ],
)
def test_auto_skips_what_it_was_not_measured_on(geforce, kwargs, model, said):
    assert said in f8t.int8_lora_auto_reason(model, **kwargs)
    assert f8t.int8_lora_from_env(model, **kwargs) is None


def test_loaded_adapter_keeps_its_precision(geforce):
    model = _model()
    model.peft_config = {"default": object()}
    assert "adapter" in f8t.int8_lora_auto_reason(model)


def test_multi_gpu_stays_16bit(geforce, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert "multi-GPU" in f8t.int8_lora_auto_reason(_model())
    monkeypatch.delenv("WORLD_SIZE")
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: None)
    assert "one CUDA device" in f8t.int8_lora_auto_reason(_model())


@pytest.fixture
def ddp(geforce, monkeypatch):
    for key, value in (
        ("WORLD_SIZE", "4"),
        ("LOCAL_WORLD_SIZE", "4"),
        ("LOCAL_RANK", "0"),
        ("RANK", "0"),
    ):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        f8t,
        "_load_fp8_lora_kernels",
        lambda: types.SimpleNamespace(
            offload_supported = lambda ddp = False: ddp and geforce["offload"]
        ),
    )
    return geforce


def test_ddp_waits_for_the_first_step(ddp, capsys):
    model = _model()
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_ddp == "pending"
    assert "on every GPU or on none" in capsys.readouterr().out
    assert f8t.enable_fp8_lora(model) == []
    assert model._unsloth_fp8_lora_bases == ()


def test_ddp_counts_the_masters_of_every_local_rank(ddp, monkeypatch):
    monkeypatch.setattr(f8t, "_linear_master_bytes", lambda model, from_fp8 = False: 10 * GIB)
    room = 40 * GIB + f8t._INT8_LORA_AUTO_HOST_MARGIN
    monkeypatch.setattr(f8t, "_host_ram_available", lambda: room)
    assert f8t.int8_lora_auto_reason(_model()) is None
    monkeypatch.setattr(f8t, "_host_ram_available", lambda: room - 1)
    assert "free host RAM" in f8t.int8_lora_auto_reason(_model())


@pytest.mark.parametrize(
    "name, cap, hidden",
    [
        ("NVIDIA L40S", (8, 9), 4096),
        ("NVIDIA H100 80GB HBM3", (9, 0), 4096),
        ("NVIDIA B200", (10, 0), 4096),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 2048),
        ("NVIDIA GeForce RTX 5090", (12, 1), 4096),
    ],
)
def test_int8_by_name_over_stages_runs_on_cards_the_automatic_choice_skips(
    ddp, monkeypatch, name, cap, hidden
):
    ddp.update(name = name, cap = cap)
    model = _model(hidden = hidden)
    assert f8t.int8_lora_auto_reason(model, stage = True) is not None
    assert f8t.int8_lora_auto_reason(model, stage = True, asked = True) is None
    ddp["vram"] = 64 << 20
    assert "free GPU memory" in f8t.int8_lora_auto_reason(model, stage = True, asked = True)
    ddp["vram"] = 24 * GIB
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu, device = None: "no kernels")
    assert f8t.int8_lora_auto_reason(model, stage = True, asked = True) == "no kernels"


@pytest.mark.parametrize(
    "key", ["ACCELERATE_USE_FSDP", "ACCELERATE_USE_DEEPSPEED", "UNSLOTH_FSDP2"]
)
def test_sharded_backends_stay_16bit(ddp, monkeypatch, key):
    monkeypatch.setenv(key, "1")
    assert f8t.int8_lora_auto_reason(_model()) == "multi-GPU run"


def test_parallel_layouts_stay_16bit(ddp, monkeypatch):
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: True)
    assert f8t.int8_lora_auto_reason(_model()) == "multi-GPU run"


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_kill_switch(geforce, value, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", value)
    assert f8t.int8_lora_auto_reason(_model()) == "UNSLOTH_LORA_BASE_INT8=0"
    assert f8t.int8_lora_from_env(_model()) is None


def test_auto_capabilities_are_measured_in_the_registry():
    from unsloth.precision.hardware import gpu_class
    assert {gpu_class(c) for c in f8t.INT8_LORA_AUTO_CAPABILITIES} == set(
        f8t.INT8_LORA_AUTO_CLASSES
    )
    for cap, card in f8t.INT8_LORA_AUTO_CAPABILITIES.items():
        gate = P.get_recipe("int8_lora_rotated").gate(gpu_class(cap))
        assert gate.status == "explicit" and card in gate.evidence


def test_cpu_model_never_auto(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    assert f8t.int8_lora_auto_reason(torch.nn.Linear(8, 8)) is not None


def test_master_bytes_excludes_the_head():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(64, 32, bias = False, dtype = torch.bfloat16)
            self.head = torch.nn.Linear(32, 1000, bias = False, dtype = torch.bfloat16)

        def get_output_embeddings(self):
            return self.head

    assert f8t._linear_master_bytes(M()) == 64 * 32 * 2


def test_failing_probe_keeps_16bit(geforce, monkeypatch):
    def boom(model):
        raise RuntimeError("driver hiccup")

    monkeypatch.setattr(f8t, "_single_cuda_device", boom)
    assert f8t.int8_lora_from_env(_model()) is None


def test_packed_base_is_rejected_without_decoding(geforce, monkeypatch):
    monkeypatch.setattr(f8t, "_single_cuda_device", _REAL_SINGLE_CUDA_DEVICE)

    class Packed(torch.nn.Linear):
        _unsloth_mxfp4_packed_linear = True

        def __getattribute__(self, name):
            if name == "weight" and object.__getattribute__(self, "__dict__").get("armed"):
                raise AssertionError("decoded a packed weight")
            return super().__getattribute__(name)

    model = _model()
    model.add_module("packed", Packed(16, 16, bias = False))
    model.packed.armed = True
    assert "16-bit" in f8t.int8_lora_auto_reason(model)


def _lora(dora):
    from peft import LoraConfig, get_peft_model
    from transformers import PretrainedConfig

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size = 2048)
            self.q_proj = torch.nn.Linear(2048, 2048, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.q_proj(x)

    return get_peft_model(
        Tiny().requires_grad_(False),
        LoraConfig(r = 4, target_modules = ["q_proj"], use_dora = dora),
    )


@pytest.mark.parametrize(
    "auto, dora, offload, converts",
    [
        (True, False, True, True),
        (
            True,
            True,
            True,
            False,
        ),
        (True, False, False, False),
        (False, True, True, True),
    ],
)
def test_auto_keeps_layers_whose_master_stays_on_gpu(monkeypatch, auto, dora, offload, converts):
    from unsloth.kernels import fp8_lora as FL

    monkeypatch.setattr(FL, "offload_supported", lambda: offload)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda m: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda m: None)
    model = _lora(dora)
    if auto:
        model.base_model.model._unsloth_int8_lora_auto = True
    converted = f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert bool(converted) is converts


def test_auto_pick_marks_the_model(geforce):
    model = _model()
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_auto is True


_REAL_INT8_LORA_UNAVAILABLE = f8t.int8_lora_unavailable


def test_host_ram_gate_reads_the_process_limit(geforce, monkeypatch):
    from unsloth_zoo import memory_budget

    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (128 * GIB, 1 << 20))
    assert "host RAM" in f8t.int8_lora_auto_reason(_model())
    assert f8t.int8_lora_from_env(_model()) is None


def test_kernel_support_is_checked_on_the_models_gpu(geforce, monkeypatch):
    from unsloth.kernels import int8_lora

    seen = []
    monkeypatch.setattr(f8t, "int8_lora_unavailable", _REAL_INT8_LORA_UNAVAILABLE)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 1))
    monkeypatch.setattr(
        int8_lora, "int8_lora_supported", lambda device: seen.append(torch.device(device))
    )
    assert f8t.int8_lora_auto_reason(_model()) is None
    assert seen == [torch.device("cuda", 1)]


class _PlacedParameter:
    def __init__(self, device):
        self.device = torch.device(device)


def _placed(*layers):
    """CPU-only torch cannot create CUDA tensors, even under FakeTensorMode."""
    model = torch.nn.Sequential(*(layer for layer, _ in layers))
    for layer, device in layers:
        for name in list(layer._parameters):
            layer._parameters[name] = _PlacedParameter(device)
    return model


def test_split_placements_are_not_one_device():
    def embedding():
        return torch.nn.Embedding(8, 8, device = "meta")

    def linear():
        return torch.nn.Linear(8, 8, bias = False, dtype = torch.bfloat16, device = "meta")

    model = _placed((embedding(), "cuda:0"), (linear(), "cuda:1"))
    host_embedding = _placed((embedding(), "cpu"), (linear(), "cuda:1"))
    host_linear = _placed((embedding(), "cuda:1"), (linear(), "cpu"))
    same = _placed((embedding(), "cuda:1"), (linear(), "cuda:1"))
    assert _REAL_SINGLE_CUDA_DEVICE(model) is None
    assert _REAL_SINGLE_CUDA_DEVICE(host_embedding) == torch.device("cuda", 1)
    assert _REAL_SINGLE_CUDA_DEVICE(host_linear) is None
    assert _REAL_SINGLE_CUDA_DEVICE(same) == torch.device("cuda", 1)
    same.hf_device_map = {"0": 1, "1": "cpu"}
    assert _REAL_SINGLE_CUDA_DEVICE(same) == torch.device("cuda", 1)
    same.hf_device_map = {"0": 1, "1": 0}
    assert _REAL_SINGLE_CUDA_DEVICE(same) is None


def test_attach_peak_counts_codes_and_the_fp32_chunk():
    model = torch.nn.Sequential(
        torch.nn.Linear(4096, 4096, bias = False, dtype = torch.bfloat16, device = "meta")
    )
    # 16 MiB of codes + 4096 x 4096 x 16 bytes of fp32 chunk temporaries
    assert f8t._int8_attach_peak_bytes(model) == (16 << 20) + (256 << 20)


def _moe_model(hidden = 4096):
    model = _model(hidden = hidden)
    model.config = types.SimpleNamespace(
        hidden_size = hidden, num_experts = 128, model_type = "qwen3_moe"
    )
    return model


@pytest.mark.parametrize(
    "name, cap, hidden",
    [
        ("NVIDIA A100-SXM4-40GB", (8, 0), 4096),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 2560),
        ("NVIDIA L4", (8, 9), 2048),
        ("NVIDIA L4", (8, 9), 4096),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), 2560),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", (12, 0), 4096),
        ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", (12, 0), 5120),
    ],
)
def test_measured_datacenter_dense_lora_picks_int8(geforce, capsys, name, cap, hidden):
    geforce.update(name = name, cap = cap)
    assert f8t.int8_lora_auto_reason(_model(hidden = hidden)) is None
    assert f8t.int8_lora_from_env(_model(hidden = hidden)) == "int8_lora_rotated"
    out = capsys.readouterr().out
    assert name in out and "UNSLOTH_LORA_BASE_INT8=0" in out
    assert f8t.int8_lora_auto_expected(device = 0)


@pytest.mark.parametrize(
    "name, cap, model, said",
    [
        ("NVIDIA A100-SXM4-40GB", (8, 0), _model(hidden = 2048), "below 2560"),
        ("NVIDIA A100-SXM4-40GB", (8, 0), _moe_model(), "mixture-of-experts"),
        ("NVIDIA L4", (8, 9), _moe_model(), "mixture-of-experts"),
        (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            (12, 0),
            _model(hidden = 2048),
            "below 2560",
        ),
        (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            (12, 0),
            _moe_model(),
            "mixture-of-experts",
        ),
    ],
)
def test_datacenter_skips_small_and_moe_models(geforce, capsys, name, cap, model, said):
    geforce.update(name = name, cap = cap)
    assert said in f8t.int8_lora_auto_reason(model)
    assert f8t.int8_lora_from_env(model) is None
    assert capsys.readouterr().out == ""


def test_geforce_keeps_its_rule_for_moe_and_small_models(geforce):
    geforce.update(name = "NVIDIA GeForce RTX 4090", cap = (8, 9))
    assert f8t.int8_lora_auto_reason(_moe_model()) is None
    assert f8t.int8_lora_auto_reason(_model(hidden = 2048)) is None
    assert f8t.int8_lora_auto_datacenter_refusal(_moe_model().config, 0) is None


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_datacenter_kill_switch(geforce, value, monkeypatch):
    geforce.update(name = "NVIDIA A100-SXM4-80GB", cap = (8, 0))
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", value)
    assert f8t.int8_lora_auto_reason(_model()) == "UNSLOTH_LORA_BASE_INT8=0"
    assert f8t.int8_lora_from_env(_model()) is None
    assert not f8t.int8_lora_auto_expected(device = 0)


def test_datacenter_explicit_request_still_runs_on_moe(geforce, monkeypatch, capsys):
    geforce.update(name = "NVIDIA A100-SXM4-80GB", cap = (8, 0))
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    monkeypatch.setattr(f8t._precision, "current_gpu_class", _gpu_class_stub("sm80"))
    assert f8t.int8_lora_from_env(_moe_model()) == "int8_lora_rotated"


def test_datacenter_capabilities_are_measured_in_the_registry():
    from unsloth.kernels.int8_lora import MIN_HIDDEN
    from unsloth.precision.hardware import gpu_class
    for cap, (card, min_hidden) in f8t.INT8_LORA_AUTO_DATACENTER.items():
        assert gpu_class(cap) in f8t.INT8_LORA_AUTO_CLASSES
        gate = P.get_recipe("int8_lora_rotated").gate(gpu_class(cap))
        assert gate.status == "explicit" and card in gate.evidence
        assert min_hidden >= MIN_HIDDEN


def test_free_vram_honours_the_per_process_memory_fraction(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (40 * GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 1 * GIB)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: 1.0, raising = False
    )
    assert f8t._cuda_free_bytes(0) == 41 * GIB
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: 2 / 80, raising = False
    )
    assert f8t._cuda_free_bytes(0) == 1 * GIB


@pytest.mark.parametrize("family", ["gemma4", "gemma3", "llama", "mistral", "qwen3_vl"])
@pytest.mark.parametrize(
    "name, cap",
    [
        ("NVIDIA A100-SXM4-80GB", (8, 0)),
        ("NVIDIA L4", (8, 9)),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0)),
    ],
)
def test_datacenter_auto_only_for_measured_families(geforce, capsys, family, name, cap):
    geforce.update(name = name, cap = cap)
    model = _model()
    model.config.model_type = family
    assert "family" in f8t.int8_lora_auto_reason(model)
    assert f8t.int8_lora_from_env(model) is None
    assert capsys.readouterr().out == ""
    geforce.update(name = "NVIDIA GeForce RTX 4090", cap = (8, 9))
    assert f8t.int8_lora_auto_reason(model) is None


def test_strict_engage_lets_an_automatic_pick_convert_nothing(monkeypatch):
    from unsloth.kernels import fp8_lora as FL

    monkeypatch.setattr(FL, "offload_supported", lambda: True)
    monkeypatch.setenv("UNSLOTH_STRICT_ENGAGE", "1")
    model = _lora(True)
    model.base_model.model._unsloth_int8_lora_auto = True
    assert f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True) == []
    with pytest.raises(P.EngagementError):
        f8t.enable_fp8_lora(torch.nn.Sequential(), f8t.INT8_LORA_RECIPE, allow_cpu = True)


def test_free_vram_reads_the_recorded_fraction_without_a_getter(monkeypatch):
    from unsloth.kernels import dequant_cache

    monkeypatch.delattr(torch.cuda, "get_per_process_memory_fraction", raising = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (40 * GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 1 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 1 * GIB)
    monkeypatch.setitem(dequant_cache._FRACTIONS, 0, 2 / 80)
    assert f8t._cuda_free_bytes(0) == 1 * GIB


def test_recorded_fraction_applies_to_the_current_device(monkeypatch):
    from unsloth.kernels import dequant_cache
    from unsloth.models import _utils

    monkeypatch.delattr(torch.cuda, "get_per_process_memory_fraction", raising = False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setitem(dequant_cache._FRACTIONS, 0, 0.25)
    assert _utils._memory_fraction(None) == 0.25


def _per_block_swapped(model):
    model.__dict__["_unsloth_block_swap_per_block"] = True
    return model


def test_per_block_block_swap_keeps_the_automatic_int8_base_off(geforce, capsys):
    model = _per_block_swapped(_model())
    assert f8t.int8_lora_auto_reason(model) == f8t.INT8_LORA_AUTO_PER_BLOCK_SWAP
    assert f8t.int8_lora_from_env(model) is None
    out = capsys.readouterr().out
    assert "automatic int8 LoRA base is off" in out and "UNSLOTH_LORA_BASE_INT8=1" in out
    assert "training stays in 16 bit" in out
    wrapper = types.SimpleNamespace(base_model = types.SimpleNamespace(model = model))
    assert f8t.int8_lora_auto_reason(wrapper) == f8t.INT8_LORA_AUTO_PER_BLOCK_SWAP


@pytest.mark.parametrize("unavailable", [None, "Triton is not installed"])
@pytest.mark.parametrize("kwargs", [{}, {"qat_scheme": "int4"}, {"full_finetuning": True}])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "model_kwargs",
    [{}, {"dtype": torch.float16}, {"dtype": torch.float32}, {"quantized": True}],
    ids = ["bf16", "fp16", "fp32", "quantized"],
)
def test_the_per_block_line_shows_only_where_the_variable_turns_int8_on(
    geforce, monkeypatch, capsys, model_kwargs, parallel, kwargs, unavailable
):
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda *a, **k: unavailable)
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: parallel)
    model = _per_block_swapped(_model(**model_kwargs))
    assert f8t.int8_lora_from_env(model, **kwargs) is None
    lines = capsys.readouterr().out.count("turns it on anyway")
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert lines == (f8t.int8_lora_from_env(model, **kwargs) == f8t.INT8_LORA_RECIPE)


def test_the_per_block_line_is_printed_by_the_first_process_only(geforce, monkeypatch, capsys):
    monkeypatch.setenv("RANK", "1")
    assert f8t.int8_lora_from_env(_per_block_swapped(_model())) is None
    assert capsys.readouterr().out == ""


def test_single_buffer_block_swap_keeps_the_automatic_int8_decision(geforce):
    assert f8t.int8_lora_auto_reason(_model()) is None
    assert f8t.int8_lora_from_env(_model()) == "int8_lora_rotated"
    model = _model()
    model.__dict__["_unsloth_block_swap_per_block"] = False
    assert f8t.int8_lora_auto_reason(model) is None


def test_per_block_block_swap_leaves_an_explicit_int8_request_alone(geforce, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    model = _per_block_swapped(_model())
    assert f8t.int8_lora_from_env(model) == "int8_lora_rotated"


def test_master_bytes_charge_the_pinned_block(monkeypatch):
    from unsloth.optimizers import state_offload

    model = torch.nn.Sequential(
        torch.nn.Linear(5120, 17408, bias = False, device = "meta", dtype = torch.bfloat16)
    )
    monkeypatch.setattr(state_offload, "_pinned_size", lambda n: 1 << (n - 1).bit_length())
    assert f8t._linear_master_bytes(model) == 256 << 20
    monkeypatch.setattr(state_offload, "_pinned_size", lambda n: n)
    assert f8t._linear_master_bytes(model) == 17408 * 5120 * 2


def test_host_ram_gate_counts_rounded_masters(geforce, monkeypatch):
    from unsloth.optimizers import state_offload

    monkeypatch.setattr(state_offload, "_pinned_size", lambda n: 1 << (n - 1).bit_length())
    model = _model()
    model[0] = torch.nn.Linear(5120, 17408, bias = False, device = "meta", dtype = torch.bfloat16)
    # Fits the raw 170 MiB master plus margin, not the 256 MiB pinned block.
    geforce["free"] = f8t._INT8_LORA_AUTO_HOST_MARGIN + (200 << 20)
    assert "host RAM" in f8t.int8_lora_auto_reason(model)
    geforce["free"] = f8t._INT8_LORA_AUTO_HOST_MARGIN + (300 << 20)
    assert f8t.int8_lora_auto_reason(model) is None
