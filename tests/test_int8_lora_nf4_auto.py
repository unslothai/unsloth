# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.kernels import utils as kutils
from unsloth.kernels.fp8_lora import _is_transposed
from unsloth.models import float8_training as f8t

GIB = 1 << 30
_SINGLE_CUDA_DEVICE = f8t._single_cuda_device


class Params4bit(torch.nn.Parameter):
    """Stand-in for bitsandbytes' Params4bit, matched by class name."""


def _nf4_linear(out = 256, inp = 256):
    base = torch.nn.Linear(inp, out, bias = False, dtype = torch.bfloat16)
    weight = Params4bit(torch.zeros(out * inp // 2, 1, dtype = torch.uint8), requires_grad = False)
    weight.quant_state = types.SimpleNamespace(shape = torch.Size([out, inp]), dtype = torch.bfloat16)
    base.weight = weight
    return base


class _Lora(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        n_in = base.in_features
        n_out = base.out_features
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(n_in, 4, bias = False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(4, n_out, bias = False)})
        self.scaling = {"default": 2.0}
        self.disable_adapters = False
        self.merged = False
        self.active_adapters = ["default"]


def _qlora_model(
    hidden = 4096,
    layers = 2,
    extra = None,
):
    model = torch.nn.Sequential(*[_Lora(_nf4_linear()) for _ in range(layers)])
    if extra is not None:
        model.append(extra)
    model.config = types.SimpleNamespace(hidden_size = hidden, model_type = "qwen3")
    return model


@pytest.fixture
def geforce(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    monkeypatch.delenv("RANK", raising = False)
    state = {"name": "NVIDIA GeForce RTX 5090", "cap": (12, 0), "free": 64 * GIB, "offload": True}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: False)
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current", device = None: None)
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
        ("NVIDIA L4", (8, 9)),
    ],
)
def test_qlora_base_on_measured_geforce_is_flagged_for_the_first_step(geforce, capsys, name, cap):
    geforce.update(name = name, cap = cap)
    model = _qlora_model()
    assert f8t.int8_lora_auto_reason(model) is None
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_auto is True
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_PENDING
    out = capsys.readouterr().out
    assert "4-bit" in out and "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0" in out


@pytest.mark.parametrize(
    "change, said",
    [
        (dict(name = "NVIDIA A100-SXM4-40GB", cap = (8, 0)), "GeForce cards and L4"),
        (dict(name = "NVIDIA L40S", cap = (8, 9)), "data-center"),
        (dict(name = "NVIDIA H100 80GB HBM3", cap = (9, 0)), "sm90"),
        (dict(name = "NVIDIA B200", cap = (10, 0)), "sm100"),
        (dict(name = "Tesla T4", cap = (7, 5)), "sm75"),
        (dict(name = "NVIDIA GeForce RTX 2080 Ti", cap = (7, 5)), "sm75"),
        (dict(free = 1 * GIB), "host RAM"),
        (dict(offload = False), "host RAM"),
    ],
)
def test_qlora_base_stays_4bit_elsewhere(geforce, change, said):
    geforce.update(change)
    model = _qlora_model()
    assert said in f8t.int8_lora_auto_reason(model)
    assert f8t.int8_lora_from_env(model) is None
    assert getattr(model, "_unsloth_int8_lora_nf4", None) is None


def test_asking_for_int8_keeps_the_automatic_switch_of_a_4bit_base(geforce, monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    model = _qlora_model()
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_auto is True
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_PENDING
    assert "ignored" not in capsys.readouterr().out
    # Where the automatic switch says no, the reason is printed.
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")
    model = _qlora_model()
    assert f8t.int8_lora_from_env(model) is None
    assert getattr(model, "_unsloth_int8_lora_nf4", None) is None
    assert "stays 4-bit (UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change, kwargs",
    [
        ({}, {}),
        (dict(name = "NVIDIA L4", cap = (8, 9)), {}),
        (dict(name = "Tesla T4", cap = (7, 5)), {}),
        (dict(free = 1 * GIB), {}),
        ({}, dict(full_finetuning = True)),
        ({}, dict(qat_scheme = "int4")),
        ({}, dict(fast_inference = True)),
    ],
)
def test_asking_for_int8_decides_a_4bit_base_as_with_nothing_set(
    geforce, monkeypatch, capsys, change, kwargs
):
    geforce.update(change)
    plain, asked = _qlora_model(), _qlora_model()
    recipe = f8t.int8_lora_from_env(plain, **kwargs)
    assert "ignored" not in capsys.readouterr().out
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert f8t.int8_lora_from_env(asked, **kwargs) == recipe
    for flag in ("_unsloth_int8_lora_auto", "_unsloth_int8_lora_nf4"):
        assert getattr(asked, flag, None) == getattr(plain, flag, None)
    assert capsys.readouterr().out.count("ignored") == (recipe is None)


@pytest.mark.parametrize("devices", [{"0": 0, "1": 1}, {"0": 0, "1": "cpu"}])
def test_asking_for_int8_keeps_a_split_4bit_base_4bit_and_says_so_once(
    geforce, monkeypatch, capsys, devices
):
    monkeypatch.setattr(f8t, "_single_cuda_device", _SINGLE_CUDA_DEVICE)
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    for rank, lines in (("0", 1), ("1", 0)):
        monkeypatch.setenv("RANK", rank)
        model = _qlora_model()
        model.hf_device_map = devices
        assert f8t.int8_lora_from_env(model) is None
        assert getattr(model, "_unsloth_int8_lora_nf4", None) is None
        assert capsys.readouterr().out.count("not on one CUDA device") == lines


@pytest.mark.parametrize("asked", [False, True])
def test_layers_offloaded_one_by_one_get_no_line_about_a_16bit_base(
    geforce, monkeypatch, capsys, asked
):
    model = _qlora_model()
    model.__dict__["_unsloth_block_swap_per_block"] = True
    if asked:
        monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert f8t.int8_lora_from_env(model) is None
    out = capsys.readouterr().out
    assert "16 bit" not in out and "turns it on" not in out
    # Nothing to tell a user who set nothing; one who asked for int8 reads why the base stays 4-bit.
    assert ("ignored here: the base stays 4-bit" in out) == asked and bool(out) == asked


def test_l4_keeps_the_16bit_family_and_hidden_rules(geforce):
    geforce.update(name = "NVIDIA L4", cap = (8, 9))
    model = _qlora_model(hidden = 1536)
    assert "hidden size" in f8t.int8_lora_auto_reason(model)
    model = _qlora_model()
    model.config.model_type = "gemma4"
    assert "family" in f8t.int8_lora_auto_reason(model)


def test_mixed_quantization_and_opt_out_stay_4bit(geforce, monkeypatch):
    other = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
    other.weight.quant_state = object()
    assert "16-bit" in f8t.int8_lora_auto_reason(_qlora_model(extra = other))
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "0")
    assert "UNSLOTH_LORA_BASE_INT8=0" in f8t.int8_lora_auto_reason(_qlora_model())
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8")
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: 64 * GIB)
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")
    assert "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0" in f8t.int8_lora_auto_reason(_qlora_model())
    plain = torch.nn.Sequential(torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16))
    plain.config = types.SimpleNamespace(hidden_size = 4096, model_type = "qwen3")
    assert f8t.int8_lora_auto_reason(plain) is None


def test_nothing_converts_before_the_first_step(geforce):
    model = _qlora_model()
    f8t.int8_lora_from_env(model)
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    assert f8t.enable_fp8_lora(model) == []
    assert not any("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())
    assert model.__dict__["_unsloth_fp8_lora_bases"] == ()


@pytest.fixture
def settle(monkeypatch):
    calls = {"enable": [], "restore": 0}
    state = {"vram": 32 * GIB, "reserve": 4 * GIB, "oom": False}
    model = _qlora_model(hidden = 4096)
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: state["vram"])
    monkeypatch.setattr(f8t, "_int8_revert_reserve_bytes", lambda model, inputs: state["reserve"])
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 170)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def enable(
        model,
        recipe = None,
        allow_cpu = False,
    ):
        calls["enable"].append(f8t._model_attr(model, "_unsloth_int8_lora_nf4", str))
        if state["oom"]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return ["0", "1"]

    def restore(model):
        calls["restore"] += 1

    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    monkeypatch.setattr(f8t, "restore_fp8_lora_for_inference", restore)
    return model, state, calls


def _ids(batch, seq):
    return {"input_ids": torch.zeros(batch, seq, dtype = torch.long)}


def test_first_step_converts_when_int8_and_the_step_fit(settle):
    model, state, calls = settle
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_ON
    assert calls["enable"] == [f8t.INT8_LORA_NF4_ON]
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_ON


def test_first_step_keeps_4bit_when_memory_is_short(settle, capsys):
    model, state, calls = settle
    state["vram"] = 3 * GIB
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_OFF
    assert calls["enable"] == []
    assert model._unsloth_int8_lora_auto is False
    assert "GPU memory is free" in capsys.readouterr().out
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) is None


def test_first_step_keeps_4bit_for_a_small_micro_batch_or_unknown_memory(settle):
    model, state, calls = settle
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) == f8t.INT8_LORA_NF4_OFF
    assert calls["enable"] == []
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    state["reserve"] = None
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_OFF
    assert calls["enable"] == []


def _columns(**shapes):
    return {name: torch.zeros(shape, dtype = torch.long) for name, shape in shapes.items()}


_ORPO = _columns(
    prompt_input_ids = (2, 60),
    chosen_input_ids = (2, 300),
    rejected_input_ids = (2, 512),
    chosen_labels = (2, 300),
    rejected_labels = (2, 512),
)


@pytest.mark.parametrize(
    "inputs, batch",
    [
        (_ORPO, (4, 512)),  # CPO has the same columns
        (  # DPO before TRL 1.0: the prompt is not part of the answers
            _columns(
                prompt_input_ids = (2, 60), chosen_input_ids = (2, 300), rejected_input_ids = (2, 512)
            ),
            (4, 572),
        ),
        (_columns(completion_input_ids = (3, 400), prompt_input_ids = (3, 60)), (3, 400)),  # KTO, BCO
        (_columns(input_ids = (4, 128), chosen_input_ids = (2, 300)), (4, 128)),
    ],
)
def test_the_batch_of_a_preference_trainer_is_known(inputs, batch):
    assert tuple(f8t._whole_batch(inputs)["input_ids"].shape) == batch


def test_orpo_converts_at_the_first_step_and_grpo_stays_4bit(settle):
    model, state, calls = settle
    assert f8t.settle_int8_lora_auto(model, _ORPO) == f8t.INT8_LORA_NF4_ON
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    # GRPO gets a list of prompts: rollouts on the int8 base were measured slower.
    assert f8t.settle_int8_lora_auto(model, [{"prompt": "a"}] * 4) == f8t.INT8_LORA_NF4_OFF
    assert calls["enable"] == [f8t.INT8_LORA_NF4_ON]


def test_every_gpu_of_an_orpo_run_counts_its_whole_batch(monkeypatch):
    from types import SimpleNamespace

    from unsloth.models import int8_lora_ddp

    seen = []

    def facts(trainer, model, inputs):
        seen.append(tuple(inputs["input_ids"].shape))
        return [1, 0, 0, -1, 0]

    monkeypatch.setattr(int8_lora_ddp, "_facts", facts)
    monkeypatch.setattr(int8_lora_ddp, "_recorded_layers", lambda trainer: -1)
    monkeypatch.setattr(int8_lora_ddp, "_highest", lambda ddp, values: list(values))
    trainer = SimpleNamespace(model = SimpleNamespace(peft_config = {"default": 1}))
    int8_lora_ddp.settle(trainer, None, _ORPO)
    assert seen == [(4, 512)]


def test_out_of_memory_while_converting_goes_back_to_4bit(settle, monkeypatch):
    model, state, calls = settle
    state["oom"] = True
    first = model[0].base_layer
    first.__dict__["_unsloth_fp8_lora"] = object()
    seen = []
    monkeypatch.setattr(
        f8t,
        "restore_fp8_lora_for_inference",
        lambda model: seen.append(model.__dict__.get("_unsloth_fp8_lora_bases")),
    )
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_OFF
    assert seen == [(first,)]
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF


def test_out_of_memory_drops_int8_codes_before_the_masters_return(settle, monkeypatch):
    model, state, calls = settle
    state["oom"] = True
    first = model[0].base_layer
    held = types.SimpleNamespace(wq = torch.zeros(4), ws = torch.zeros(1), wqt = None, _key = "k")
    first.__dict__["_unsloth_fp8_lora"] = held
    seen = []
    monkeypatch.setattr(
        f8t,
        "restore_fp8_lora_for_inference",
        lambda model: seen.append((held.wq, held.ws, held._key)),
    )
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_OFF
    assert seen == [(None, None, None)]


def test_growth_counts_a_cached_transpose(monkeypatch):
    base = _nf4_linear(out = 512, inp = 256)
    plain, plain_peak = f8t._nf4_int8_growth([base])
    monkeypatch.setattr(int8_lora, "_CACHE_T", True)
    grow, peak = f8t._nf4_int8_growth([base])
    assert grow == plain + 512 * 256
    assert peak == plain_peak + 512 * 256


def test_refresh_decodes_a_replaced_weight_with_its_own_quant_state(monkeypatch):
    state = _nf4_state(torch.randn(256, 256, dtype = torch.bfloat16))
    state.quant_state = "old"
    state.device = torch.device("cuda", 0)
    seen = []
    monkeypatch.setattr(
        int8_lora,
        "_nf4_dense",
        lambda weight, qs, device: seen.append(qs) or torch.randn(256, 256, dtype = torch.bfloat16),
    )
    merged = _nf4_linear().weight
    state.refresh(merged)
    assert seen == [merged.quant_state] and state.quant_state is merged.quant_state


def test_growth_counts_codes_minus_the_packed_weight():
    base = _nf4_linear(out = 512, inp = 256)
    grow, peak = f8t._nf4_int8_growth([base])
    assert grow == 512 * 256 + 4 * 512 - 512 * 256 // 2
    assert peak >= 3 * 512 * 256


def _nf4_state(dense):
    N, K = dense.shape
    state = object.__new__(int8_lora.Int8NF4BaseState)
    state.dtype = dense.dtype
    state.device = dense.device
    state.shape = (N, K)
    state.wq, state.ws = int8_lora.quantize_weight(dense)
    state.wqt = None
    state.offloaded = True
    state._key = None
    state.quantizations = 0
    state.proxy = torch.zeros((K,), dtype = dense.dtype).as_strided((N, K), (0, 1))
    return state


def test_proxy_orientation_and_dense_fallback_never_read_the_packed_weight():
    torch.manual_seed(0)
    dense = torch.randn(256, 384, dtype = torch.bfloat16)
    state = _nf4_state(dense)
    assert not _is_transposed(state.proxy)
    assert _is_transposed(state.proxy.t())
    fwd = state._dense(state.proxy)
    assert fwd.shape == (256, 384)
    assert state._dense(state.proxy.t()).shape == (384, 256)
    rel = (fwd.float() - dense.float()).norm() / dense.float().norm()
    assert rel < 0.02
    assert state._use_fp8(torch.zeros(1, 384, dtype = torch.bfloat16))
    assert state._int8_dgrad(torch.zeros(1, 256, dtype = torch.bfloat16), state.proxy.t())


def test_lora_parameters_hand_the_proxy_and_the_int8_state(monkeypatch):
    lora = _Lora(_nf4_linear())
    state = _nf4_state(torch.randn(256, 256, dtype = torch.bfloat16))
    seen = []
    monkeypatch.setattr(
        int8_lora.Int8NF4BaseState, "refresh", lambda self, weight: seen.append(weight) or self
    )
    lora.base_layer.__dict__["_unsloth_fp8_lora"] = state
    W, W_quant, A, B, s = kutils.get_lora_parameters(lora)
    assert W is state.proxy and W_quant is state
    assert seen and all(w is lora.base_layer.weight for w in seen)
    assert s == 2.0 and A is lora.lora_A["default"].weight
    del lora.base_layer.__dict__["_unsloth_fp8_lora"]
    W, W_quant, *_ = kutils.get_lora_parameters(lora)
    assert W is lora.base_layer.weight and W_quant is lora.base_layer.weight.quant_state


def test_first_step_routes_4bit_and_kept_16bit_bases(monkeypatch):
    plain = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
    plain.weight.requires_grad_(False)
    model = _qlora_model(extra = _Lora(plain))
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_ON
    routed = []

    def attach(kind):
        def run(module, offload = None):
            routed.append((kind, module))
            state = types.SimpleNamespace(offloaded = False, device = torch.device("cpu"))
            module.__dict__["_unsloth_fp8_lora"] = state
            return state

        return run

    monkeypatch.setattr(int8_lora, "attach_int8_nf4_base", attach("nf4"))
    monkeypatch.setattr(int8_lora, "attach_int8_lora_base", attach("16bit"))
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(int8_lora, "min_hidden", lambda device = None: 0)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda model: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda model: None)
    converted = f8t.enable_fp8_lora(model, allow_cpu = True)
    assert len(converted) == 3
    assert [kind for kind, _ in routed] == ["nf4", "nf4", "16bit"]
    assert routed[2][1] is plain


def test_standalone_forward_requantizes_a_reloaded_weight(monkeypatch):
    base = _nf4_linear()
    state = _nf4_state(torch.randn(256, 256, dtype = torch.bfloat16))
    base.__dict__["_unsloth_fp8_lora"] = state
    seen = []
    monkeypatch.setattr(
        int8_lora.Int8NF4BaseState, "refresh", lambda self, weight: seen.append(weight) or self
    )
    out = int8_lora._int8_nf4_base_forward(base, torch.randn(2, 256, dtype = torch.float32))
    assert seen == [base.weight] and out.shape == (2, 256)


def test_a_base_moved_off_the_gpu_keeps_the_4bit_path(monkeypatch):
    lora = _Lora(_nf4_linear())
    state = _nf4_state(torch.randn(256, 256, dtype = torch.bfloat16))
    state.offloaded = False
    state.device = torch.device("cuda", 0)
    state.quant_state = lora.base_layer.weight.quant_state
    lora.base_layer.__dict__["_unsloth_fp8_lora"] = state
    dense = []
    monkeypatch.setattr(int8_lora, "_nf4_dense", lambda *a: dense.append(a))
    W, W_quant, *_ = kutils.get_lora_parameters(lora)
    assert dense == [] and state.device.type == "cpu" and state.proxy.device.type == "cpu"
    assert state.wq is None and W is lora.base_layer.weight
    assert W_quant is lora.base_layer.weight.quant_state
    seen = []
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: seen.append(x) or x)
    x = torch.randn(2, 256)
    assert int8_lora._int8_nf4_base_forward(lora.base_layer, x) is x and seen == [x]


@pytest.mark.parametrize("most", [None, 1])
def test_a_resumed_run_has_no_more_layers_in_int8_than_before(settle, most):
    model, state, calls = settle
    bases = f8t._nf4_int8_candidates(model, exact = ())
    assert len(bases) > 1
    f8t._settle_int8_lora_nf4(model, _ids(4, 2048), floor = 0, most = most)
    part = f8t._fp8_lora_owner(model).__dict__.get("_unsloth_int8_lora_nf4_part")
    assert part == (None if most is None else frozenset({id(bases[0])}))
    assert calls["enable"] == [f8t.INT8_LORA_NF4_ON]
