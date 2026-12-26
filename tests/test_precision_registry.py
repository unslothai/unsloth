# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import importlib.util
import inspect
import warnings

import types

import pytest
import torch

from unsloth import precision as P
from unsloth.models import float8_training as f8t

needs_torchao = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None, reason = "require torchao"
)


def _tiny_qwen3(
    layers = 2,
    tie = False,
    dtype = torch.float32,
):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 32,
        tie_word_embeddings = tie,
    )
    return Qwen3ForCausalLM(config).to(dtype)


def _tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 256,
        moe_intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 32,
        num_experts = 8,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
    return Qwen3MoeForCausalLM(config)


class _Expert(torch.nn.Module):
    def __init__(self, h, i):
        super().__init__()
        self.up = torch.nn.Linear(h, i, bias = False)
        self.down = torch.nn.Linear(i, h, bias = False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class _RemoteMoE(torch.nn.Module):
    """The router is called `wg`, which no name rule matches."""

    def __init__(
        self,
        h = 2048,
        e = 64,
    ):
        super().__init__()
        self.wg = torch.nn.Linear(h, e, bias = False)
        self.experts = torch.nn.ModuleList([_Expert(h, 32) for _ in range(e)])
        self.shared_experts = _Expert(h, 32)


class _RemoteModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_RemoteMoE() for _ in range(2)])
        self.lm_head = torch.nn.Linear(2048, 64, bias = False)

    def get_output_embeddings(self):
        return self.lm_head


def test_float8_names_and_gates_unchanged():
    # Literals from before the registry: the shipped recipe must stay byte-identical.
    assert f8t.FLOAT8_TRAINING_RECIPES == ("tensorwise",)
    assert f8t._MEASURED_FASTER == {"tensorwise": ((8, 9), (12, 0), (12, 1))}


def test_every_recipe_is_well_formed():
    gpu_classes = {"sm75", "sm80", "sm89", "sm90", "sm100", "sm120", "rocm", "rocm_gfx12"}
    for name, r in P.RECIPES.items():
        assert r.kind in ("dtype", "float8_training", "qat", "frozen_base"), name
        assert r.status in ("shipped", "planned", "refused"), name
        assert set(r.gates) <= gpu_classes, name
        for g in r.gates.values():
            assert g.status in ("named", "explicit", "refused", "unprobed"), name
            assert g.status != "refused" or g.reason, name
        assert r.status != "refused" or r.refusal, name
        assert set(r.input_dtypes) <= {"bf16", "fp16", "fp32"}, name
        assert r.grad_scaler in ("none", "dynamic", "per_dtype"), name
        if r.alias_of:
            assert r.alias_of in P.RECIPES, name
    for short, full in P.FLOAT8_TRAINING_NAMES.items():
        assert P.RECIPES[full].kind == "float8_training", short


def test_paper_recipes_encoded():
    mx = P.get_recipe("mxfp8")
    for gemm in (
        mx.fwd,
        mx.dgrad,
        mx.wgrad,
    ):  # arXiv 2506.08027: e4m3 everywhere, 1x32, e8m0, round up
        for op in (gemm.a, gemm.b):
            assert (op.dtype, op.granularity, op.scale_dtype, op.rounding) == (
                "e4m3",
                "block1x32",
                "e8m0",
                "rceil",
            )
    nv = P.get_recipe("nvfp4")  # arXiv 2509.25149
    assert nv.fwd.b.granularity == "block16x16" and nv.dgrad.b.granularity == "block16x16"
    assert nv.fwd.a.rounding == "rn" and nv.dgrad.a.rounding == "sr" and nv.wgrad.a.rounding == "sr"
    assert nv.wgrad.a.rht and nv.wgrad.b.rht and not nv.fwd.a.rht and not nv.dgrad.a.rht
    assert all(op.scale_dtype == "e4m3" for g in (nv.fwd, nv.dgrad, nv.wgrad) for op in (g.a, g.b))
    assert nv.hp_layers.last_frac == pytest.approx(0.15)
    tw = P.get_recipe("fp8_tensorwise")
    assert tw.fwd.a.dtype == "e4m3" and tw.dgrad.a.dtype == "e5m2"
    assert P.get_recipe("fp8_rowwise_gw_hp").wgrad.low_precision is False


def test_qat_schemes_match_prepare_model_for_qat():
    from unsloth.models import _utils

    tree = ast.parse(inspect.getsource(_utils._prepare_model_for_qat))
    names = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "qat_scheme"
        ):
            for c in node.comparators:
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    names.add(c.value)
    assert names, "no scheme comparisons found"
    rows = {n[len("qat:") :] for n in P.recipes_of_kind("qat")}
    assert names == rows


def test_resolve_shipped_values_unchanged():
    assert f8t.resolve_float8_training(None) is None
    assert f8t.resolve_float8_training(False) is None
    assert f8t.resolve_float8_training(True) == "tensorwise"
    assert f8t.resolve_float8_training("TensorWise") == "tensorwise"
    assert f8t.resolve_float8_training(True, dtype = torch.float16) == "tensorwise"
    with pytest.raises(ValueError, match = "slower than bfloat16"):
        f8t.resolve_float8_training("rowwise")
    with pytest.raises(ValueError, match = "is not supported. Use True or one of"):
        f8t.resolve_float8_training("int3")


def test_refuse_mxfp6_training():
    with pytest.raises(P.PrecisionRefused, match = "MXFP6 has no training kernel"):
        f8t.resolve_float8_training("mxfp6")


@pytest.mark.parametrize("name", ["mxfp8", "nvfp4", "blockwise"])
def test_refuse_fp16_for_formats_whose_quantizer_rejects_it(name):
    with pytest.raises(P.PrecisionRefused, match = "float16|fp16"):
        f8t.resolve_float8_training(name, dtype = torch.float16)


@pytest.mark.parametrize("gpu", ["sm89", "sm100", "sm120"])
def test_blockwise_runs_off_sm90_through_triton_but_is_not_offered(monkeypatch, gpu):
    gate = P.get_recipe("fp8_blockwise").gate(gpu)
    assert gate.status == "explicit", gate
    assert "Triton" in gate.evidence and "SM90 only" in gate.evidence
    monkeypatch.setattr(f8t._precision, "current_gpu_class", lambda device = None: gpu)
    with pytest.raises(P.PrecisionRefused, match = "not available in Unsloth yet"):
        f8t.resolve_float8_training("blockwise")


def test_blockwise_still_refused_without_fp8_tensor_cores(monkeypatch):
    for gpu in ("sm75", "sm80"):
        monkeypatch.setattr(f8t._precision, "current_gpu_class", lambda device = None, g = gpu: g)
        with pytest.raises(P.PrecisionRefused, match = "fp8 tensor cores"):
            f8t.resolve_float8_training("blockwise")


def test_mxfp8_grouped_gates_measured():
    r = P.get_recipe("mxfp8_grouped")
    assert r.status == "planned"
    assert r.gate("sm100").status == "explicit"
    assert "torch._scaled_grouped_mm" in r.gate("sm100").evidence
    for gpu in ("sm89", "sm120"):
        with pytest.raises(P.PrecisionRefused, match = "compute capability 9.0 / 10.0"):
            P.check_recipe("mxfp8_grouped", gpu = gpu, allow_planned = True)
    assert P.check_recipe("mxfp8_grouped", gpu = "sm100", allow_planned = True).status == "explicit"
    with pytest.raises(P.PrecisionRefused, match = "not available in Unsloth yet"):
        P.check_recipe("mxfp8_grouped", gpu = "sm100")


@pytest.mark.parametrize("name", ["mxfp8", "nvfp4"])
def test_planned_formats_refuse_with_their_gates(name, monkeypatch):
    # check_recipe raises a refusing GPU gate before "not available yet", so pin each class.
    recipe = P.get_recipe(name)
    for gpu in (None, "rocm", "sm75", "sm80", "sm89", "sm90", "sm100", "sm120"):
        monkeypatch.setattr(f8t._precision, "current_gpu_class", lambda device = None, g = gpu: g)
        gate = recipe.gate(gpu) if gpu is not None else None
        if gate is not None and gate.status == "refused":
            match = f"{name} is refused on {gpu}"
        else:
            match = "not available in Unsloth yet"
        with pytest.raises(P.PrecisionRefused, match = match):
            f8t.resolve_float8_training(name, dtype = torch.bfloat16)


def test_gw_hp_refused_by_name_with_the_config_hint():
    with pytest.raises(ValueError, match = "from_recipe_name\\('rowwise_with_gw_hp'\\)"):
        f8t.resolve_float8_training("rowwise_with_gw_hp")


def test_refusal_happens_before_any_load():
    from unsloth.models import loader
    with pytest.raises(P.PrecisionRefused, match = "MXFP6"):
        loader.FastModel.from_pretrained(
            model_name = "unsloth/does-not-exist", full_finetuning = True, float8_training = "mxfp6"
        )
    with pytest.raises(P.PrecisionRefused, match = "float16"):
        loader.FastModel.from_pretrained(
            model_name = "unsloth/does-not-exist",
            full_finetuning = True,
            float8_training = "mxfp8",
            dtype = torch.float16,
        )


def test_gate_evidence_names_no_local_paths():
    for name, r in P.RECIPES.items():
        for gpu, gate in r.gates.items():
            assert not any(p in gate.evidence for p in ("outputs/", "plans/", ".md")), (
                name,
                gpu,
                gate.evidence,
            )


def test_check_recipe_gate_table():
    with pytest.raises(P.PrecisionRefused, match = "fp8 tensor cores"):
        P.check_recipe("fp8_tensorwise", gpu = "sm75")
    assert P.check_recipe("fp8_tensorwise", gpu = "sm89").status == "named"
    assert P.check_recipe("fp8_tensorwise", gpu = "sm120").status == "named"
    assert P.check_recipe("fp8_rowwise", gpu = "sm89").status == "explicit"
    with pytest.raises(P.PrecisionRefused, match = "block-scaled"):
        P.check_recipe("mxfp8", gpu = "sm89", allow_planned = True)
    with pytest.raises(P.PrecisionRefused, match = "no bfloat16"):
        P.check_recipe("bf16", gpu = "sm75")
    assert P.check_recipe("fp16", gpu = "sm75").status == "named"
    with pytest.raises(P.PrecisionRefused, match = "training modes"):
        P.check_recipe("fp8_tensorwise", mode = "lora")


def test_gate_table_agrees_with_float8_hardware_check():
    for gpu in ("sm75", "sm80"):
        assert P.get_recipe("fp8_tensorwise").gate(gpu).status == "refused"
    assert P.get_recipe("fp8_tensorwise").gate("sm89").status == "named"
    for gpu in ("sm75", "sm80"):
        assert P.get_recipe("fp8_rowwise").gate(gpu).status == "refused"


def test_gpu_class_and_scaler_kind():
    assert (
        P.gpu_class((7, 5)) == "sm75"
        and P.gpu_class((8, 6)) == "sm80"
        and P.gpu_class((8, 9)) == "sm89"
    )
    assert (
        P.gpu_class((9, 0)) == "sm90"
        and P.gpu_class((10, 0)) == "sm100"
        and P.gpu_class((12, 0)) == "sm120"
    )
    assert P.gpu_class(None) is None and P.gpu_class((9, 0), hip = True) == "rocm"
    assert P.grad_scaler_kind("fp16", torch.float16) == "GradScaler"
    assert P.grad_scaler_kind("fp16", torch.float16, fsdp2 = True) == "ShardedGradScaler"
    assert P.grad_scaler_kind("bf16", torch.bfloat16) == "none"
    assert P.grad_scaler_kind("fp8_tensorwise", torch.float16) == "GradScaler"
    assert P.grad_scaler_kind("fp8_tensorwise", torch.bfloat16) == "none"
    assert P.grad_scaler_kind("mxfp8", "bfloat16") == "none"


def test_routers_found_by_structure():
    moe = _tiny_qwen3_moe()
    assert set(P.find_routers(moe)) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"}
    remote = _RemoteModel()
    assert set(P.find_routers(remote)) == {"layers.0.wg", "layers.1.wg"}
    assert P.find_routers(_tiny_qwen3()) == {}


def _tiny_moe_expert_width_collision():
    # Qwen3-Next: expert and dense MLP gate_proj layers can be router-wide but are not routers.
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen2MoeConfig(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 16,
        moe_intermediate_size = 16,
        shared_expert_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = 16,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [0],
    )
    return Qwen2MoeForCausalLM(config)


def test_routers_ignore_mlps_as_wide_as_the_expert_count():
    m = _tiny_moe_expert_width_collision()
    assert set(P.find_routers(m)) == {"model.layers.1.mlp.gate"}


def test_hp_layers_policy():
    m = _tiny_qwen3(layers = 8, tie = True)
    keep = P.high_precision_layers(m, P.get_recipe("nvfp4").hp_layers)
    assert "lm_head" in keep and "model.embed_tokens" in keep
    assert {k for k in keep if k.startswith("model.layers.")} == {
        "model.layers.6",
        "model.layers.7",
    }  # ceil(0.15 * 8)
    is_hp = P.hp_filter(m, P.HPLayerPolicy(first_n = 1, last_n = 1))
    assert is_hp(None, "model.layers.0.mlp.up_proj") and is_hp(
        None, "model.layers.7.self_attn.q_proj"
    )
    assert not is_hp(None, "model.layers.3.mlp.up_proj")
    assert P.decoder_layers(m) == ("model.layers", 8)


def test_num_experts_nested_config():
    assert P.num_experts_of({"text_config": {"num_local_experts": 16}}) == 16
    assert P.num_experts_of({"hidden_size": 8}) is None


@needs_torchao
def test_float8_filter_skips_structural_router():
    remote = _RemoteModel()
    fn = f8t.float8_training_filter(remote, "tensorwise", size_filter = False)
    assert not fn(remote.layers[0].wg, "layers.0.wg")
    assert fn(remote.layers[0].experts[0].up, "layers.0.experts.0.up")
    assert not fn(remote.lm_head, "lm_head")


@needs_torchao
@pytest.mark.parametrize("build", [_tiny_qwen3, _tiny_qwen3_moe, _tiny_moe_expert_width_collision])
def test_float8_filter_unchanged_on_standard_models(build, monkeypatch):
    m = build()
    for size_filter in (True, False):
        new = f8t.float8_training_filter(m, "tensorwise", size_filter = size_filter)
        new_set = {n for n, mod in m.named_modules() if new(mod, n)}
        with monkeypatch.context() as mp:
            mp.setattr(f8t, "_find_routers", lambda model: {})
            old = f8t.float8_training_filter(m, "tensorwise", size_filter = size_filter)
            old_set = {n for n, mod in m.named_modules() if old(mod, n)}
        assert new_set == old_set


def _emulated_config(recipe = "tensorwise"):
    from torchao.float8 import Float8LinearConfig

    config = Float8LinearConfig.from_recipe_name(recipe)
    object.__setattr__(config, "emulate", True)
    return config


@needs_torchao
def test_engagement_recorded_and_strict(monkeypatch):
    m = _tiny_qwen3()
    converted = f8t.convert_model_to_float8_training(m, _emulated_config(), size_filter = False)
    assert converted and P.engaged(m)["float8_training:Float8LinearConfig(tensorwise)"][
        "modules"
    ] == len(converted)

    tiny = _tiny_qwen3()  # 128 / 256 wide: the size filter keeps every layer out
    monkeypatch.delenv("UNSLOTH_STRICT_ENGAGE", raising = False)
    with warnings.catch_warnings(record = True) as w:
        warnings.simplefilter("always")
        assert f8t.convert_model_to_float8_training(tiny, _emulated_config()) == []
    assert any("no eligible Linear" in str(x.message) for x in w)
    assert P.engaged(tiny)["float8_training:Float8LinearConfig(tensorwise)"]["modules"] == 0
    monkeypatch.setenv("UNSLOTH_STRICT_ENGAGE", "1")
    with pytest.raises(P.EngagementError, match = "engaged on 0 modules"):
        f8t.convert_model_to_float8_training(_tiny_qwen3(), _emulated_config())


@needs_torchao
def test_qat_engagement_recorded():
    from unsloth.models._utils import _prepare_model_for_qat

    m = _prepare_model_for_qat(_tiny_qwen3(dtype = torch.bfloat16), "int4")
    rec = P.engaged(m)["qat:int4"]
    assert rec["modules"] == sum(1 for x in m.modules() if "FakeQuantized" in type(x).__name__) > 0


def test_require_and_counter(monkeypatch):
    monkeypatch.delenv("UNSLOTH_STRICT_ENGAGE", raising = False)
    assert P.require("x", 3) and not P.require("x", 0)
    monkeypatch.setenv("UNSLOTH_STRICT_ENGAGE", "1")
    with pytest.raises(P.EngagementError):
        P.require("x", 0)
    with P.count_lowp_gemms() as c:
        torch.ones(4, 4) @ torch.ones(4, 4)
    assert all(v == 0 for v in c.values())
    a = torch.ones(16, 16).to(torch.float8_e4m3fn)
    b = torch.ones(16, 16).to(torch.float8_e4m3fn).t()
    one = torch.ones((), dtype = torch.float32)
    try:
        with P.count_lowp_gemms() as c:
            torch._scaled_mm(a, b, scale_a = one, scale_b = one, out_dtype = torch.bfloat16)
    except (RuntimeError, NotImplementedError):
        pytest.skip("no CPU _scaled_mm in this torch")
    assert c["_scaled_mm"] == 1


def test_counter_runs_fullgraph_compiled_calls():
    # A plain TorchDispatchMode makes Dynamo refuse fullgraph frames.
    a = torch.ones(16, 16).to(torch.float8_e4m3fn)
    b = torch.ones(16, 16).to(torch.float8_e4m3fn).t()
    one = torch.ones((), dtype = torch.float32)

    def f(a, b):
        return torch._scaled_mm(a, b, scale_a = one, scale_b = one, out_dtype = torch.bfloat16)

    try:
        expected = f(a, b)
    except (RuntimeError, NotImplementedError):
        pytest.skip("no CPU _scaled_mm in this torch")
    torch._dynamo.reset()
    compiled = torch.compile(f, backend = "aot_eager", fullgraph = True)
    compiled(a, b)
    with P.count_lowp_gemms() as c:
        out = compiled(a, b)
    assert torch.equal(out, expected)
    assert c["_scaled_mm"] == 1


def test_counter_warns_when_torch_cannot_keep_compiled_calls(monkeypatch):
    # torch < 2.9 lacks ignore_compile_internals, so compiled callables run eagerly in the counter.
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth.precision import engage

    monkeypatch.delattr(TorchDispatchMode, "ignore_compile_internals", raising = False)
    monkeypatch.setattr(engage, "_EAGER_UNDER_COUNTER_WARNED", False)
    with pytest.warns(UserWarning, match = "eagerly"):
        with P.count_lowp_gemms() as c:
            torch.ones(4, 4) @ torch.ones(4, 4)
    assert all(v == 0 for v in c.values())


def test_decoder_layers_is_the_block_stack_not_an_experts_list():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    config = Qwen2MoeConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = 12,
        num_experts_per_tok = 2,
    )
    with torch.device("meta"):
        m = Qwen2MoeForCausalLM(config)
    assert P.decoder_layers(m) == ("model.layers", 4)
    is_hp = P.hp_filter(m, P.HPLayerPolicy(first_n = 1, last_n = 1))
    assert is_hp(None, "model.layers.0.self_attn.q_proj")
    assert is_hp(None, "model.layers.3.mlp.experts.5.up_proj")
    assert not is_hp(None, "model.layers.1.self_attn.q_proj")
    assert not is_hp(None, "model.layers.1.mlp.experts.0.up_proj")


def test_decoder_layers_is_the_language_decoder_not_a_longer_encoder():
    from transformers import (
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
        WhisperConfig,
        WhisperForConditionalGeneration,
    )

    text = LlamaConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    vision = CLIPVisionConfig(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        image_size = 32,
        patch_size = 16,
    )
    with torch.device("meta"):
        llava = LlavaForConditionalGeneration(LlavaConfig(vision_config = vision, text_config = text))
    name, n = P.decoder_layers(llava)
    assert n == 2 and "vision" not in name and name.endswith("layers"), (name, n)
    is_hp = P.hp_filter(llava, P.HPLayerPolicy(first_n = 1, last_n = 1))
    assert is_hp(None, f"{name}.0.self_attn.q_proj") and is_hp(None, f"{name}.1.mlp.down_proj")

    whisper = WhisperConfig(
        vocab_size = 256,
        d_model = 32,
        encoder_layers = 4,
        decoder_layers = 2,
        encoder_attention_heads = 4,
        decoder_attention_heads = 4,
        encoder_ffn_dim = 64,
        decoder_ffn_dim = 64,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        decoder_start_token_id = 1,
    )
    with torch.device("meta"):
        w = WhisperForConditionalGeneration(whisper)
    assert P.decoder_layers(w) == ("model.decoder.layers", 2)


def test_decoder_layers_accepts_a_hybrid_stack_of_mixed_block_classes():
    from transformers import JambaConfig, JambaForCausalLM

    config = JambaConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = 1,
        attn_layer_period = 2,
        attn_layer_offset = 1,
        mamba_d_state = 8,
        mamba_d_conv = 4,
        mamba_expand = 2,
        use_mamba_kernels = False,
    )
    with torch.device("meta"):
        m = JambaForCausalLM(config)
    assert len({type(b) for b in m.model.layers}) == 2
    assert P.decoder_layers(m) == ("model.layers", 4)
    is_hp = P.hp_filter(m, P.HPLayerPolicy(first_n = 1, last_n = 1))
    assert is_hp(None, "model.layers.0.mamba.in_proj") and is_hp(
        None, "model.layers.3.self_attn.q_proj"
    )
    assert not is_hp(None, "model.layers.1.self_attn.q_proj")


def test_counter_counts_opaque_custom_ops_once_at_their_boundary(monkeypatch):
    from unsloth.precision import engage

    a = torch.ones(16, 16).to(torch.float8_e4m3fn)
    b = torch.ones(16, 16).to(torch.float8_e4m3fn).t()
    one = torch.ones((), dtype = torch.float32)
    try:
        torch._scaled_mm(a, b, scale_a = one, scale_b = one, out_dtype = torch.bfloat16)
    except (RuntimeError, NotImplementedError):
        pytest.skip("no CPU _scaled_mm in this torch")

    name = "unsloth_precision_test::opaque_fp8_mm"
    if not hasattr(torch.ops.unsloth_precision_test, "opaque_fp8_mm"):

        @torch.library.custom_op(name, mutates_args = ())
        def _opaque(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            one = torch.ones((), dtype = torch.float32)
            return torch._scaled_mm(a, b, scale_a = one, scale_b = one, out_dtype = torch.bfloat16)

    monkeypatch.setattr(engage, "LOWP_GEMM_CUSTOM_OPS", engage.LOWP_GEMM_CUSTOM_OPS + (name,))
    with P.count_lowp_gemms() as c:
        torch.ops.unsloth_precision_test.opaque_fp8_mm(a, b)
    assert c[name] == 1 and c["_scaled_mm"] == 0  # the boundary, not the hidden inner call
    assert "fbgemm::f8f8bf16_rowwise" in c  # absent namespace: listed, never resolved


@needs_torchao
def test_counter_counts_the_real_nvfp4_qat_linear_op():
    from unsloth.models._utils import _nvfp4_qat_linear_op

    try:
        op = _nvfp4_qat_linear_op()
    except Exception as e:
        pytest.skip(f"torchao NVFP4 internals unavailable: {e!r}")
    x = torch.empty(16, 64, device = "meta", dtype = torch.bfloat16)
    w = torch.empty(32, 64, device = "meta", dtype = torch.bfloat16)
    with P.count_lowp_gemms() as c:
        op(x, w, None, False, False, False, False, None)
    assert c["unsloth::nvfp4_qat_linear"] == 1 and "unsloth::nvfp4_qat_linear_v2" not in c
    assert sum(c[name] for name in P.engage.LOWP_GEMM_CUSTOM_OPS) == 1
    with P.count_lowp_gemms() as c:  # the v1 name, kept for old archives, counts under the same key
        torch.ops.unsloth.nvfp4_qat_linear(x, w, None, False, False, False, False, None)
    assert c["unsloth::nvfp4_qat_linear"] == 1


def test_counter_hears_eager_fp8_triton_launchers_and_not_the_fp16_gemv():
    # fp8_block_gemv upcasts the weight before its dot, so it is not a low-precision GEMM.
    from unsloth.precision import engage

    assert "unsloth::fp8_block_gemv" not in engage.LOWP_GEMM_CUSTOM_OPS
    with P.count_lowp_gemms() as c:
        engage.release_lowp_gemm(engage.note_lowp_gemm("unsloth::fp8_block_small_m_linear"))
    assert c["unsloth::fp8_block_small_m_linear"] == 1
    engage.note_lowp_gemm("unsloth::fp8_block_small_m_linear")  # no counter open: a no-op
    assert c["unsloth::fp8_block_small_m_linear"] == 1 and not engage._active()

    fp8 = pytest.importorskip("unsloth.kernels.fp8")
    names = fp8._EAGER_COUNTED_LOWP_GEMMS
    assert "fp8_block_gemv" not in names
    for name in ("fp8_block_matmul_triton", "fp8_block_small_m_linear", "fp8_block_matmul_torchao"):
        assert name in names and f"unsloth::{name}" in engage.LOWP_GEMM_CUSTOM_OPS


def test_mxfp8_qat_registry_admits_only_bfloat16_like_its_backend():
    assert P.check_recipe("qat:mxfp8", gpu = "sm100", input_dtype = torch.bfloat16, mode = "full")
    with pytest.raises(ValueError):
        P.check_recipe("qat:mxfp8", gpu = "sm100", input_dtype = torch.float32, mode = "full")


def test_nested_counters_close_by_identity_and_delegated_gemms_count_once():
    # list.remove would match the equal, all-zero outer dict when the inner scope closes.
    from unsloth.precision import engage

    with P.count_lowp_gemms() as outer:
        with P.count_lowp_gemms() as inner:
            pass
        assert any(a is outer for a in engage._active()) and not any(
            a is inner for a in engage._active()
        )
        entered = engage.note_lowp_gemm("unsloth::fp8_block_matmul_torchao")
        try:  # the delegated Triton launch inside the torchao one
            engage.release_lowp_gemm(engage.note_lowp_gemm("unsloth::fp8_block_matmul_triton"))
        finally:
            engage.release_lowp_gemm(entered)
    assert not engage._active()
    assert outer["unsloth::fp8_block_matmul_torchao"] == 1
    assert outer.get("unsloth::fp8_block_matmul_triton", 0) == 0
    assert inner.get("unsloth::fp8_block_matmul_torchao", 0) == 0


def test_float8_filter_keeps_a_wrapped_router_and_its_inner_linear_in_high_precision():
    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64, 16, bias = False)

        def forward(self, x):
            return self.proj(x)

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wg = Gate()
            self.experts = torch.nn.ModuleList(
                torch.nn.Linear(64, 64, bias = False) for _ in range(16)
            )

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = Moe()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(num_experts = 16, num_local_experts = 16)
            self.layers = torch.nn.ModuleList([Block(), Block()])

    m = Model()
    routers = P.find_routers(m)
    assert any(r.endswith("moe.wg") for r in routers), routers
    fn = f8t.float8_training_filter(m, "tensorwise", size_filter = False)
    assert not fn(m.layers[0].moe.wg.proj, "layers.0.moe.wg.proj")
    assert fn(m.layers[0].moe.experts[0], "layers.0.moe.experts.0")


def test_float8_filter_keeps_a_router_beside_moduledict_experts_in_high_precision():
    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64, 16, bias = False)

        def forward(self, x):
            return self.proj(x)

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wg = Gate()
            self.experts = torch.nn.ModuleDict(
                {f"expert_{i}": torch.nn.Linear(64, 64, bias = False) for i in range(16)}
            )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(num_experts = 16)
            self.layers = torch.nn.ModuleList([Moe(), Moe()])

    m = Model()
    assert set(P.find_routers(m)) == {"layers.0.wg", "layers.1.wg"}
    fn = f8t.float8_training_filter(m, "tensorwise", size_filter = False)
    assert not fn(m.layers[0].wg.proj, "layers.0.wg.proj")
    assert fn(m.layers[0].experts.expert_0, "layers.0.experts.expert_0")


def test_gemm_counters_are_per_thread():
    import threading

    from unsloth.precision import engage

    seen = {}
    ready, go = threading.Barrier(2), threading.Event()

    def worker(tag, launches):
        with P.count_lowp_gemms() as c:
            ready.wait()
            for _ in range(launches):
                engage.release_lowp_gemm(engage.note_lowp_gemm("unsloth::fp8_block_small_m_linear"))
            go.wait(5)
        seen[tag] = c.get("unsloth::fp8_block_small_m_linear", 0)

    threads = [
        threading.Thread(target = worker, args = ("busy", 1)),
        threading.Thread(target = worker, args = ("idle", 0)),
    ]
    for t in threads:
        t.start()
    import time

    time.sleep(0.2)
    go.set()
    for t in threads:
        t.join()
    assert seen == {"busy": 1, "idle": 0}, seen
