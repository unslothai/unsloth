# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os
import sys

import pytest
import torch
from torch_version_tag import drop_rocm_tag  # tests/_shared, on sys.path via tests/conftest.py

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_moe", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()
_MOE_MIN_TORCH = bc._MOE_GRAPHS_MIN_TORCH


class FakeQwenMoeExperts(torch.nn.Module):
    def __init__(self, dtype = torch.bfloat16):
        super().__init__()
        self.num_experts = 4
        self.gate_up_proj = torch.nn.Parameter(
            torch.zeros(4, 8, 16, dtype = dtype), requires_grad = False
        )
        self.down_proj = torch.nn.Parameter(torch.zeros(4, 8, 8, dtype = dtype), requires_grad = False)


class Params4bit(torch.nn.Parameter):
    pass


class _Block(torch.nn.Module):
    def __init__(self, experts = None):
        super().__init__()
        self.self_attn = torch.nn.Linear(8, 8)
        self.mlp = torch.nn.Module()
        if experts is not None:
            self.mlp.experts = experts
            self.mlp.num_experts = 4


@pytest.fixture(autouse = True)
def _moe_on(monkeypatch):
    monkeypatch.setattr(bc, "_MOE_GRAPHS", True)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_FORCE", False)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_MIN_TORCH", "0")
    monkeypatch.setattr(bc, "_moe_gemm_reason", lambda layer: None)
    bc._CUDAGRAPH_STATE["notes"].clear()


def _in_backward(fn):
    seen = []

    class F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            with torch.enable_grad():
                seen.append(fn())
            return g

    x = torch.ones(2, requires_grad = True)
    F.apply(x).sum().backward()
    return seen[0]


def test_dense_layer_is_never_an_moe_call():
    layer = _Block()
    assert not bc._graphs_unsafe_moe(layer)
    assert bc._moe_graphs_static_reason(layer) is None


def test_16bit_moe_takes_graphs_on_grad_calls_outside_backward():
    layer = _Block(FakeQwenMoeExperts())
    assert bc._moe_graphs_static_reason(layer) is None
    with torch.enable_grad():
        assert not bc._graphs_unsafe_moe(layer)


def test_no_grad_first_pass_runs_plain_and_recompute_takes_graphs():
    layer = _Block(FakeQwenMoeExperts())
    with torch.no_grad():
        assert bc._graphs_unsafe_moe(layer, note = False)
    assert not _in_backward(lambda: bc._graphs_unsafe_moe(layer, note = False))
    assert bc._moe_graphs_static_reason(layer) is None


def test_checkpoint_note_names_the_checkpoint(capsys):
    layer = _Block(FakeQwenMoeExperts())
    with torch.no_grad():
        bc._graphs_unsafe_moe(layer)
    assert "no-grad calls" in capsys.readouterr().out


@pytest.mark.parametrize(
    "make",
    [
        lambda: Params4bit(torch.zeros(4, 8, dtype = torch.uint8), requires_grad = False),
        lambda: torch.nn.Parameter(torch.zeros(4, 8, dtype = torch.uint8), requires_grad = False),
        lambda: torch.nn.Parameter(torch.zeros(4, 8).to(torch.float8_e4m3fn), requires_grad = False),
    ],
)
def test_quantized_experts_always_run_plain(make):
    experts = FakeQwenMoeExperts()
    experts.gate_up_proj = make()
    layer = _Block(experts)
    assert bc._moe_graphs_static_reason(layer) == "quantized MoE experts"
    with torch.enable_grad():
        assert bc._graphs_unsafe_moe(layer, note = False)


def test_kill_switch_keeps_every_moe_call_plain(monkeypatch):
    monkeypatch.setattr(bc, "_MOE_GRAPHS", False)
    layer = _Block(FakeQwenMoeExperts())
    assert bc._moe_graphs_static_reason(layer) == "MoE layer"
    with torch.enable_grad():
        assert bc._graphs_unsafe_moe(layer, note = False)


def test_old_torch_keeps_moe_plain(monkeypatch):
    monkeypatch.setattr(bc, "_MOE_GRAPHS_MIN_TORCH", _MOE_MIN_TORCH)
    monkeypatch.setattr(bc.torch, "__version__", "2.12.1+cu128")
    layer = _Block(FakeQwenMoeExperts())
    assert bc._moe_graphs_static_reason(layer) == "MoE layer"


def test_auto_call_reason_vetoes_only_static_refusals(monkeypatch):
    for name in ("_packed_kwargs", "_grad_side_inputs", "_in_nonreentrant_checkpoint"):
        monkeypatch.setattr(bc, name, lambda *a, **k: False)
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "recompute")
    layer = _Block(FakeQwenMoeExperts())
    x = torch.zeros(1, 2, 8)
    with torch.no_grad():
        assert bc._auto_call_reason(layer, x, (), {}) is None
    monkeypatch.setattr(bc, "_MOE_GRAPHS", False)
    assert bc._auto_call_reason(_Block(FakeQwenMoeExperts()), x, (), {}) == "MoE layer"


def test_environment_switch(monkeypatch):
    for value, on, force in (
        ("0", False, False),
        ("off", False, False),
        ("1", True, True),
        ("", True, False),
        ("auto", True, False),
    ):
        monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS_MOE", value)
        mod = _load()
        assert mod._MOE_GRAPHS is on and mod._MOE_GRAPHS_FORCE is force


class _FakeMoeUtils:
    def __init__(
        self,
        backend = "grouped_mm",
        rows = None,
    ):
        self.backend, self.rows = backend, rows or {}

    def select_moe_backend(self):
        return self.backend

    def _triton_grouped_mm_max_rows(self, index, kind):
        return self.rows.get(kind, -1)


@pytest.fixture
def gemm_check(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bc, "_MOE_GRAPHS_MIN_TORCH", "0")
    monkeypatch.setattr(bc, "_MOE_GRAPHS", True)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_FORCE", False)
    monkeypatch.setattr(bc, "_moe_expert_device", lambda layer: torch.device("cuda", 0))
    monkeypatch.setattr(bc.torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, bc.torch)
    state = {"cap": (12, 0), "zoo": _FakeMoeUtils()}
    monkeypatch.setattr(bc.torch.cuda, "get_device_capability", lambda index = None: state["cap"])
    pkg = type(sys)("unsloth_zoo")
    sub = type(sys)("unsloth_zoo.temporary_patches")
    pkg.temporary_patches = sub
    monkeypatch.setitem(sys.modules, "unsloth_zoo", pkg)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.temporary_patches", sub)

    def reason(
        cap = (12, 0),
        zoo = None,
        experts = None,
    ):
        state["cap"], state["zoo"] = cap, zoo or _FakeMoeUtils()
        sub.moe_utils = state["zoo"]
        monkeypatch.setitem(sys.modules, "unsloth_zoo.temporary_patches.moe_utils", state["zoo"])
        return bc._moe_graphs_static_reason(_Block(experts or FakeQwenMoeExperts()))

    return reason


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (12, 0)])
def test_measured_gpu_with_triton_grouped_gemm_takes_graphs(gemm_check, cap):
    assert gemm_check(cap) is None


@pytest.mark.parametrize("cap", [(9, 0), (10, 0), (7, 5), (12, 1)])
def test_unmeasured_gpu_stays_plain(gemm_check, cap):
    assert gemm_check(cap) == f"MoE layer (sm_{cap[0]}{cap[1]} unproven)"


@pytest.mark.parametrize("kind", ["lora", "many", "mid", "few"])
def test_any_gemm_class_on_torch_grouped_mm_stays_plain(gemm_check, kind):
    assert gemm_check(zoo = _FakeMoeUtils(rows = {kind: 0})) == "MoE layer (torch grouped GEMM)"


@pytest.mark.parametrize("backend", ["unsloth_triton", "native_torch", "sonic_moe"])
def test_other_moe_backends_stay_plain(gemm_check, backend):
    assert gemm_check(zoo = _FakeMoeUtils(backend = backend)) == "MoE layer (MoE backend)"


def test_trainable_expert_weights_stay_plain(gemm_check):
    experts = FakeQwenMoeExperts()
    experts.down_proj.requires_grad_(True)
    assert gemm_check(experts = experts) == "MoE layer (trainable experts)"


def test_expert_lora_weights_do_not_count_as_trainable_experts(gemm_check):
    experts = FakeQwenMoeExperts()
    experts.lora_A = torch.nn.Parameter(torch.zeros(4, 8, 2, dtype = torch.bfloat16))
    assert gemm_check(experts = experts) is None


class FakeExpertMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(8, 8, bias = False, dtype = torch.bfloat16)
        self.gate_proj.weight.requires_grad_(False)


def test_per_expert_module_list_stays_plain(gemm_check):
    experts = torch.nn.ModuleList([FakeExpertMLP() for _ in range(4)])
    assert gemm_check(experts = experts) == "MoE layer (per-expert loop)"


def test_peft_wrapped_fused_experts_take_graphs(gemm_check):
    class ParamWrapper(torch.nn.Module):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

    assert gemm_check(experts = ParamWrapper(FakeQwenMoeExperts())) is None


def test_old_unsloth_zoo_without_the_helpers_stays_plain(gemm_check):
    class Old:
        pass

    assert gemm_check(zoo = Old()) == "MoE layer"


def test_cpu_experts_stay_plain(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bc, "_MOE_GRAPHS_MIN_TORCH", "0")
    monkeypatch.setattr(bc, "_MOE_GRAPHS", True)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_FORCE", False)
    assert bc._moe_graphs_static_reason(_Block(FakeQwenMoeExperts())) == "MoE layer"


def test_force_skips_the_gpu_check(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bc, "_MOE_GRAPHS_MIN_TORCH", "0")
    monkeypatch.setattr(bc, "_MOE_GRAPHS", True)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_FORCE", True)
    assert bc._moe_graphs_static_reason(_Block(FakeQwenMoeExperts())) is None


class _QuantState:
    def __init__(
        self,
        quant_type = "nf4",
        shape = (4, 8, 16),
    ):
        self.quant_type, self.shape = quant_type, shape


def _nf4(
    shape = (4, 8, 16),
    quant_type = "nf4",
    logical = True,
):
    numel = 1
    for dim in shape:
        numel *= dim
    param = Params4bit(torch.zeros(numel // 2, 1, dtype = torch.uint8), requires_grad = False)
    param.quant_state = _QuantState(quant_type, shape)
    if logical:
        param._original_shape = torch.Size(shape)
    return param


def _nf4_experts(**kw):
    experts = FakeQwenMoeExperts()
    experts.gate_up_proj = _nf4(**kw)
    experts.down_proj = _nf4((4, 8, 8))
    return experts


_HOST_PLANNED = (
    ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1"),
    ("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "4"),
    ("UNSLOTH_MOE_EXPERT_CACHE_TRACED", "1"),
    ("UNSLOTH_MOE_GC_REPLAY_PIN", "1"),
    ("UNSLOTH_MOE_NF4_FUSED", "auto"),
)


@pytest.fixture
def _no_host_planned(monkeypatch):
    for name, _ in _HOST_PLANNED:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(bc, "_MOE_GRAPHS_4BIT", True)


def test_nf4_experts_take_graphs_on_grad_calls(_no_host_planned):
    layer = _Block(_nf4_experts())
    assert bc._moe_expert_kind(layer) == "nf4"
    assert bc._moe_graphs_static_reason(layer) is None
    with torch.enable_grad():
        assert not bc._graphs_unsafe_moe(layer, note = False)
    with torch.no_grad():
        assert bc._graphs_unsafe_moe(layer, note = False)


def test_nf4_quant_state_shape_counts_without_original_shape(_no_host_planned):
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts(logical = False))) is None


@pytest.mark.parametrize(
    "kw",
    [dict(quant_type = "fp4"), dict(shape = (8, 16))],
)
def test_other_4bit_stacks_stay_plain(_no_host_planned, kw):
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts(**kw))) == "quantized MoE experts"


def test_nf4_next_to_other_quantized_stack_stays_plain(_no_host_planned):
    experts = _nf4_experts()
    experts.down_proj = torch.nn.Parameter(
        torch.zeros(4, 8, 8).to(torch.float8_e4m3fn), requires_grad = False
    )
    assert bc._moe_graphs_static_reason(_Block(experts)) == "quantized MoE experts"


def test_4bit_kill_switch_keeps_nf4_plain_and_16bit_on(_no_host_planned, monkeypatch):
    monkeypatch.setattr(bc, "_MOE_GRAPHS_4BIT", False)
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts())) == "quantized MoE experts"
    assert bc._moe_graphs_static_reason(_Block(FakeQwenMoeExperts())) is None


@pytest.mark.parametrize("name,value", _HOST_PLANNED)
def test_host_planned_dequant_keeps_nf4_plain(_no_host_planned, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    why = "quantized MoE experts (host-planned dequant)"
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts())) == why
    # 16-bit experts never take the 4-bit path.
    assert bc._moe_graphs_static_reason(_Block(FakeQwenMoeExperts())) is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0"),
        ("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0"),
        ("UNSLOTH_MOE_NF4_FUSED", "1"),
        ("UNSLOTH_MOE_NF4_FUSED", "0"),
    ],
)
def test_device_only_nf4_settings_keep_graphs(_no_host_planned, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts())) is None


def test_nf4_in_op_choice_off_keeps_graphs(_no_host_planned, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", "0")
    assert bc._moe_graphs_static_reason(_Block(_nf4_experts())) is None


def test_4bit_verdict_is_cached_per_layer(_no_host_planned, monkeypatch):
    layer = _Block(_nf4_experts())
    assert bc._moe_graphs_static_reason(layer) is None
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    assert bc._moe_graphs_static_reason(layer) is None


def test_4bit_environment_switch(monkeypatch):
    for value, on in (("0", False), ("off", False), ("1", True), ("", True)):
        monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_4BIT", value)
        assert _load()._MOE_GRAPHS_4BIT is on
    monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_4BIT")
    assert _load()._MOE_GRAPHS_4BIT is True


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (12, 0)])
def test_nf4_stacks_count_as_fused_experts(gemm_check, monkeypatch, cap):
    for name, _ in _HOST_PLANNED:
        monkeypatch.delenv(name, raising = False)
    assert gemm_check(cap, experts = _nf4_experts()) is None


def test_nf4_on_unmeasured_gpu_stays_plain(gemm_check, monkeypatch):
    for name, _ in _HOST_PLANNED:
        monkeypatch.delenv(name, raising = False)
    assert gemm_check((9, 0), experts = _nf4_experts()) == "MoE layer (sm_90 unproven)"


def test_nf4_on_torch_grouped_mm_stays_plain(gemm_check, monkeypatch):
    for name, _ in _HOST_PLANNED:
        monkeypatch.delenv(name, raising = False)
    zoo = _FakeMoeUtils(rows = {"many": 0})
    assert gemm_check(experts = _nf4_experts(), zoo = zoo) == "MoE layer (torch grouped GEMM)"


def test_nf4_on_a_gpu_proven_only_for_16bit_stays_plain(gemm_check, monkeypatch):
    for name, _ in _HOST_PLANNED:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(bc, "_MOE_4BIT_PROVEN_CAPS", ((8, 9),))
    assert gemm_check((8, 0), experts = _nf4_experts()) == "quantized MoE experts (sm_80 unproven)"
    assert gemm_check((8, 0)) is None


def test_nf4_proven_caps_are_16bit_proven_caps():
    assert set(bc._MOE_4BIT_PROVEN_CAPS) <= set(bc._MOE_GRAPHS_PROVEN_CAPS)
    assert {(8, 0), (8, 6)} <= set(bc._MOE_4BIT_PROVEN_CAPS)
