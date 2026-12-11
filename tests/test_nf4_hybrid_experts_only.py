# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""NF4 on hybrid MoE models (Qwen4 MoE / Qwen4 Exp) quantizes only the routed experts by default.

The census runs the skip list the loader builds through transformers' real bitsandbytes quantizer (with
unsloth_zoo's expert-stack patch) on tiny meta-device models, and records which modules end up NF4."""

import collections
import os
import re

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from unsloth.models import nf4_hybrid  # noqa: E402
from unsloth.models.nf4_hybrid import (  # noqa: E402
    NF4_HYBRID_EXPERTS_ONLY_ENV,
    nf4_hybrid_auto_offload_decision,
    nf4_hybrid_experts_only_fits,
    nf4_hybrid_load_skip_modules,
    nf4_hybrid_resident_decision,
    nf4_hybrid_skip_modules,
)

GIB = 1024**3

_TEXT = dict(
    hidden_size = 256,
    num_hidden_layers = 4,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 64,
    full_attention_interval = 4,
    layer_types = ["linear_attention"] * 3 + ["full_attention"],
    linear_num_key_heads = 2,
    linear_num_value_heads = 8,
    linear_key_head_dim = 64,
    linear_value_head_dim = 64,
    linear_conv_kernel_dim = 4,
    num_experts = 8,
    num_experts_per_tok = 2,
    moe_intermediate_size = 64,
    shared_expert_intermediate_size = 96,
    indexer_n_heads = 4,
    indexer_kv_heads = 1,
    indexer_head_dim = 64,
    indexer_budget = 2048,
    indexer_compress_ratio = 4,
    heads_per_ngram = 8,
    ngram_size = 3,
    hc_count = 4,
    hc_lowrank = 64,
    ple_embed_dim = 128,
    ple_layer_ids = [2],
    ngram_vocab_size_base = 512,
    split_ngram_parts = 8,
    vocab_size = 1024,
    bos_token_id = 1,
    eos_token_id = 2,
    mtp_num_hidden_layers = 0,
)
_VISION = dict(
    depth = 1,
    hidden_size = 64,
    intermediate_size = 64,
    num_heads = 2,
    out_hidden_size = 256,
    patch_size = 16,
    deepstack_visual_indexes = [],
)


def _config(model_type):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    if model_type not in CONFIG_MAPPING_NAMES:
        pytest.skip(
            reason = f"needs a transformers release that ships {model_type}; {transformers.__version__} does not"
        )
    if model_type in ("qwen4_moe", "qwen4_exp"):
        return AutoConfig.for_model(
            model_type, text_config = dict(_TEXT), vision_config = dict(_VISION)
        )
    if model_type == "qwen3_5_text":  # dense hybrid: Gated DeltaNet + gated attention, no experts
        text = {
            k: v
            for k, v in _TEXT.items()
            if not k.startswith(("indexer", "hc_", "ple", "ngram", "split"))
        }
        return AutoConfig.for_model(model_type, intermediate_size = 256, **text)
    return AutoConfig.for_model(
        model_type,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = 1024,
    )


def _meta_model(config):
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        if getattr(config, "architectures", None) is None and hasattr(config, "vision_config"):
            arch = type(config).__name__.replace("Config", "ForConditionalGeneration")
            return getattr(transformers, arch)(config)
        return AutoModelForCausalLM.from_config(config)


def _model_types(config):
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return [t for t in dict.fromkeys((config.model_type, text.model_type)) if t]


def _loader_skip_list(model_types, user_quantization_config = None):
    """The llm_int8_skip_modules FastModel.from_pretrained builds for load_in_4bit = True (vision.py)."""
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    from unsloth.models.vision import _architecture_skip_modules, _with_architecture_skip_modules

    if user_quantization_config is not None:
        merged = _with_architecture_skip_modules(user_quantization_config, model_types)
        assert (
            nf4_hybrid_load_skip_modules(model_types, True, user_quantization_config = merged) == []
        )
        return list(merged.llm_int8_skip_modules)
    skip = list(SKIP_QUANTIZATION_MODULES) + _architecture_skip_modules(model_types)
    return skip + [m for m in nf4_hybrid_load_skip_modules(model_types, True) if m not in skip]


def _census(model_type, user_skip = None):
    """{"NF4" | "16bit": {module path with layer indices as N}} after the bitsandbytes quantizer's
    before-weight-loading pass, the step that picks the modules a 4-bit load quantizes."""
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    from transformers.quantizers.auto import AutoHfQuantizer

    import unsloth  # noqa: F401  (registers unsloth_zoo's expert-stack patch on the bnb quantizer)

    config = _config(model_type)
    model = _meta_model(config)
    kw = dict(
        load_in_4bit = True,
        bnb_4bit_use_double_quant = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.bfloat16,
    )
    user = None if user_skip is None else BitsAndBytesConfig(llm_int8_skip_modules = user_skip, **kw)
    skip = _loader_skip_list(_model_types(config), user)
    quantizer = AutoHfQuantizer.from_config(
        BitsAndBytesConfig(llm_int8_skip_modules = skip, **kw), pre_quantized = False
    )
    assert type(quantizer).__name__ == "Bnb4BitHfQuantizer"
    quantizer._process_model_before_weight_loading(model, device_map = None)
    out = collections.defaultdict(set)
    for name, module in model.named_modules():
        key = re.sub(r"\.\d+(?=\.|$)", ".N", name)
        if isinstance(module, bnb.nn.Linear4bit):
            out["NF4"].add(key)
        elif type(module) is torch.nn.Linear:
            out["16bit"].add(key)
        for pname, param in module.named_parameters(recurse = False):
            if param.dim() == 3:
                out["NF4" if isinstance(param, bnb.nn.Params4bit) else "16bit"].add(
                    f"{key}.{pname}"
                )
    return out


def _text_nf4(census):
    return {k for k in census["NF4"] if "visual" not in k}


@pytest.fixture
def env(monkeypatch):
    def set_mode(value):
        if value is None:
            monkeypatch.delenv(NF4_HYBRID_EXPERTS_ONLY_ENV, raising = False)
        else:
            monkeypatch.setenv(NF4_HYBRID_EXPERTS_ONLY_ENV, value)

    set_mode(None)
    return set_mode


_ROUTED = {
    "model.language_model.layers.N.mlp.experts.gate_up_proj",
    "model.language_model.layers.N.mlp.experts.down_proj",
}
_KEPT_16BIT = {
    "model.language_model.layers.N.self_attn.q_proj",
    "model.language_model.layers.N.self_attn.k_proj",
    "model.language_model.layers.N.self_attn.v_proj",
    "model.language_model.layers.N.self_attn.o_proj",
    "model.language_model.layers.N.self_attn.indexer.index_qk_proj",
    "model.language_model.layers.N.linear_attn.in_proj_qkv",
    "model.language_model.layers.N.linear_attn.in_proj_z",
    "model.language_model.layers.N.linear_attn.in_proj_a",
    "model.language_model.layers.N.linear_attn.in_proj_b",
    "model.language_model.layers.N.linear_attn.out_proj",
    "model.language_model.layers.N.mlp.shared_expert.gate_proj",
    "model.language_model.layers.N.mlp.shared_expert.up_proj",
    "model.language_model.layers.N.mlp.shared_expert.down_proj",
    "model.language_model.layers.N.ple.key_proj",
    "model.language_model.layers.N.ple.value_proj",
}


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_exp"])
@pytest.mark.parametrize("mode", [None, "1", "auto"])
def test_default_quantizes_only_routed_experts(env, model_type, mode):
    env(mode)
    census = _census(model_type)
    assert _text_nf4(census) == _ROUTED
    assert _KEPT_16BIT <= census["16bit"]


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_exp"])
@pytest.mark.parametrize("off", ["0", "off", "false"])
def test_kill_switch_restores_nf4_on_every_linear(env, model_type, off):
    env(off)
    census = _census(model_type)
    assert _ROUTED | _KEPT_16BIT <= census["NF4"]
    # What stayed 16 bit before still does (routers, hyper-connections, the output head, the vision tower).
    assert not any(
        k.endswith(
            ("shared_expert_gate", "lm_head", "input_mix_weight_down", "block_inject_weight")
        )
        for k in census["NF4"]
    )


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_exp"])
def test_user_quantization_config_keeps_full_control(env, model_type):
    # A caller's own list is used as given (plus the architecture skips it always got): attention quantizes.
    census = _census(model_type, user_skip = ["lm_head"])
    assert _ROUTED | _KEPT_16BIT <= census["NF4"]
    # A caller who lists only the experts' neighbours gets exactly that.
    census = _census(model_type, user_skip = ["lm_head", "linear_attn.in_proj_qkv"])
    assert "model.language_model.layers.N.linear_attn.in_proj_qkv" in census["16bit"]
    assert "model.language_model.layers.N.self_attn.q_proj" in census["NF4"]


@pytest.mark.parametrize("model_type", ["llama", "qwen3", "qwen3_moe", "qwen3_5_text"])
def test_other_models_unchanged(env, model_type):
    config = _config(model_type)
    assert nf4_hybrid_load_skip_modules(_model_types(config), True) == []
    env("0")
    off = _census(model_type)
    env(None)
    default = _census(model_type)
    assert default == off
    assert any("self_attn" in k for k in default["NF4"])


def test_gate():
    mts = ["qwen4_exp", "qwen4_exp_text"]
    full = nf4_hybrid_skip_modules(mts)
    assert full and nf4_hybrid_load_skip_modules(mts, True) == full
    assert nf4_hybrid_load_skip_modules(mts, False) == []
    assert nf4_hybrid_load_skip_modules(mts, True, user_quantization_config = {}) == []
    assert nf4_hybrid_load_skip_modules(mts, True, user_skip_modules = []) == []
    assert nf4_hybrid_load_skip_modules(mts, True, checkpoint_quantization_config = {"x": 1}) == []
    assert nf4_hybrid_load_skip_modules(mts, True, gguf_packed = True) == []
    assert nf4_hybrid_load_skip_modules(mts, True, load_in_16bit = True) == []
    assert nf4_hybrid_load_skip_modules(mts, True, full_finetuning = True) == []
    assert nf4_hybrid_load_skip_modules(["qwen4", "qwen4_text"], True) == []
    assert nf4_hybrid_load_skip_modules(["qwen3_5_moe"], True) == []
    # No key names a routed expert stack, under either matching rule.
    for key in full:
        assert key not in "model.language_model.layers.0.mlp.experts.gate_up_proj"
        assert key not in "model.language_model.layers.0.mlp.experts.down_proj"


def test_parallel_auto_sizes_the_same_list(env):
    from unsloth.parallel_auto import _quant_skip_modules, checkpoint_estimate

    mts = ["qwen4_moe", "qwen4_moe_text"]
    assert set(nf4_hybrid_skip_modules(mts)) <= set(_quant_skip_modules(mts, load_in_4bit = True))
    assert not set(nf4_hybrid_skip_modules(mts)) & set(_quant_skip_modules(mts, load_in_4bit = False))
    tensors = [
        ("model.language_model.layers.0.self_attn.q_proj.weight", "BF16", (4096, 2048)),
        ("model.language_model.layers.1.linear_attn.in_proj_qkv.weight", "BF16", (4096, 2048)),
        ("model.language_model.layers.0.mlp.shared_expert.up_proj.weight", "BF16", (512, 2048)),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", (64, 1024, 2048)),
    ]
    on, _ = checkpoint_estimate(
        tensors, load_in_4bit = True, skip_modules = _quant_skip_modules(mts, True)
    )
    env("0")
    off, _ = checkpoint_estimate(
        tensors, load_in_4bit = True, skip_modules = _quant_skip_modules(mts, True)
    )
    # The routed expert stack is NF4 in both; this estimator already sized "shared" names 16 bit.
    numel = 4096 * 2048 * 2
    assert on - off == pytest.approx(numel * 2 - numel * 0.53, rel = 0.01)


class _Cuda:
    def __init__(self, free):
        self.free = free

    def is_available(self):
        return True

    def device_count(self):
        return len(self.free)

    def current_device(self):
        return 0

    def mem_get_info(self, index):
        return self.free[index], 96 * GIB


def _mock_sizes(monkeypatch, free, old, new):
    import unsloth.parallel_auto as pa

    monkeypatch.setattr(torch, "cuda", _Cuda(free))
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    monkeypatch.setattr(pa, "_checkpoint_tensors", lambda *a, **k: "tensors")
    monkeypatch.setattr(
        pa,
        "checkpoint_estimate",
        lambda tensors, load_in_4bit, skip_modules, dtype_bytes = 2: (
            (new if "q_proj" in skip_modules else old) * dtype_bytes // 2,
            0,
        ),
    )


# Not offload_layers = "auto": sized from the safetensors headers (weights + max(2 GiB, 20%) per card set).
@pytest.mark.parametrize(
    "free, old, new, keep, why",
    [
        ([40 * GIB], 20 * GIB, 22 * GIB, True, None),  # fits resident on one card either way
        ([24 * GIB], 17 * GIB, 21 * GIB, False, "would not fit"),  # old fits, new does not
        (
            [24 * GIB],
            30 * GIB,
            34 * GIB,
            False,
            "either way",
        ),  # neither fits: old list, no more offload
        (
            [24 * GIB, 24 * GIB],
            17 * GIB,
            21 * GIB,
            False,
            "2 GPUs instead of 1",
        ),  # new needs 2 cards
        (
            [24 * GIB, 24 * GIB],
            30 * GIB,
            34 * GIB,
            True,
            None,
        ),  # both need the same 2 cards, resident
        (
            [24 * GIB, 24 * GIB],
            34 * GIB,
            40 * GIB,
            False,
            "would not fit",
        ),  # old fits 2 cards, new none
    ],
)
def test_fit_guard_resident(env, monkeypatch, free, old, new, keep, why):
    _mock_sizes(monkeypatch, free, old, new)
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    got_keep, extra, reason = nf4_hybrid_experts_only_fits("m", ["lm_head"], hybrid, "unsloth")
    assert (got_keep, extra) == (keep, new - old)
    assert (reason is None) if keep else (why in reason)
    env("1")  # forced: no check
    assert nf4_hybrid_experts_only_fits("m", ["lm_head"], hybrid, "unsloth") == (True, None, None)


def test_fit_guard_unknowns_fall_back(env, monkeypatch):
    _mock_sizes(monkeypatch, [40 * GIB], 20 * GIB, 22 * GIB)
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    # A map that already offloads, a map it cannot size, a checkpoint it cannot read: the old list.
    assert not nf4_hybrid_experts_only_fits("m", [], hybrid, {"a": 0, "b": "cpu"})[0]
    assert not nf4_hybrid_experts_only_fits("m", [], hybrid, "mps")[0]
    import unsloth.parallel_auto as pa

    monkeypatch.setattr(pa, "_checkpoint_tensors", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    keep, _, reason = nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth")
    assert not keep and "OSError" in reason
    # A distributed rank sizes its own card.
    _mock_sizes(monkeypatch, [40 * GIB, 8 * GIB], 20 * GIB, 22 * GIB)
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth")[0]


def test_fit_guard_explicit_placement(env, monkeypatch):
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    # An explicit map over two cards keeps its per-module placement: pooled memory cannot vouch for each card.
    _mock_sizes(monkeypatch, [24 * GIB, 24 * GIB], 30 * GIB, 34 * GIB)
    keep, _, reason = nf4_hybrid_experts_only_fits("m", [], hybrid, {"a": 0, "b": 1})
    assert not keep and "several GPUs" in reason
    _mock_sizes(monkeypatch, [40 * GIB, 40 * GIB], 20 * GIB, 22 * GIB)
    assert nf4_hybrid_experts_only_fits("m", [], hybrid, {"a": 0, "b": 0})[0]
    # A caller's max_memory bounds each card below its free memory, and cards it leaves out are not used.
    _mock_sizes(monkeypatch, [40 * GIB], 20 * GIB, 22 * GIB)
    assert nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth")[0]
    keep, _, reason = nf4_hybrid_experts_only_fits(
        "m", [], hybrid, "unsloth", max_memory = {0: "26GiB", "cpu": "100GiB"}
    )
    assert not keep and "would not fit" in reason
    assert nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth", max_memory = {0: 30 * GIB})[0]
    keep, _, reason = nf4_hybrid_experts_only_fits(
        "m", [], hybrid, "unsloth", max_memory = {"cpu": "1GiB"}
    )
    assert not keep and "max_memory" in reason


def test_fit_guard_sizes_the_load_dtype(env, monkeypatch):
    # A float32 load holds the kept modules at 4 bytes: 20 / 22 GiB at bf16 become 40 / 44 GiB.
    _mock_sizes(monkeypatch, [48 * GIB], 20 * GIB, 22 * GIB)
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    assert nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth")[0]
    keep, extra, _ = nf4_hybrid_experts_only_fits("m", [], hybrid, "unsloth", dtype_bytes = 4)
    assert not keep and extra == 4 * GIB


def test_auto_resident_fits_keeps_the_reserve_on_every_card(env, monkeypatch):
    # Two 24 GiB budgets with a 10 GiB reserve each leave 28 GiB for weights: 26 / 30 GiB must not pass.
    from unsloth.models.nf4_hybrid import nf4_hybrid_auto_resident_fits

    _mock_sizes(monkeypatch, [24 * GIB, 24 * GIB], 26 * GIB, 30 * GIB)
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    budgets = {0: 24 * GIB, 1: 24 * GIB}
    keep, _, _ = nf4_hybrid_auto_resident_fits("m", [], hybrid, budgets, 10 * GIB)
    assert not keep
    _mock_sizes(monkeypatch, [24 * GIB, 24 * GIB], 20 * GIB, 21 * GIB)
    assert nf4_hybrid_auto_resident_fits("m", [], hybrid, budgets, 2 * GIB)[0]


def test_armed_fp8_conversion_keeps_its_own_list():
    # The FP8 -> NF4 converter parks the checkpoint config under this attribute: the loader passes it as the
    # checkpoint's quantization, so UNSLOTH_FP8_TO_NF4_QUANTIZE_16BIT=1 still quantizes every linear.
    import ast

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "unsloth",
        "models",
        "vision.py",
    )
    tree = ast.parse(open(path, encoding = "utf-8").read())
    call = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "nf4_hybrid_load_skip_modules"
    )
    value = next(k.value for k in call.keywords if k.arg == "checkpoint_quantization_config")
    assert "UNSLOTH_FP8_TO_NF4_ATTR" in ast.unparse(value)
    assert (
        nf4_hybrid_load_skip_modules(["qwen4_moe"], True, checkpoint_quantization_config = {"fp8": 1})
        == []
    )


# offload_layers = "auto": one planner pass, for the old NF4 list. Its plan (layers, device_map, embedding) first:
@pytest.mark.parametrize(
    "old_plan, keep, why",
    [
        ((0, "unsloth", False), True, None),  # old load resident: the headers decide next
        (
            (26, {"": 0}, True),
            False,
            "26 decoder layers",
        ),  # old load offloads (neither fits): old list, same plan
        ((0, {"": 0}, True), False, "input embedding"),  # old load moves the embedding to host RAM
    ],
)
def test_auto_offload_decision(old_plan, keep, why):
    got, reason = nf4_hybrid_auto_offload_decision(old_plan)
    assert got == keep
    assert (reason is None) if keep else (why in reason)


# then, when the old plan is resident, the headers of both lists against the planner's budgets and reserve.
@pytest.mark.parametrize(
    "budgets, reserve, old, new, keep, why",
    [
        ({0: 40 * GIB}, 3 * GIB, 20 * GIB, 22 * GIB, True, None),  # fits resident
        (
            {0: 24 * GIB},
            3 * GIB,
            19 * GIB,
            21.5 * GIB,
            False,
            "offload part",
        ),  # old fits, new does not
        (
            {0: 24 * GIB, 1: 24 * GIB},
            3 * GIB,
            17 * GIB,
            21 * GIB,
            False,
            "2 GPUs instead of 1",
        ),  # new needs 2
        (
            {0: 24 * GIB, 1: 24 * GIB},
            3 * GIB,
            30 * GIB,
            33 * GIB,
            True,
            None,
        ),  # same 2 cards, resident
    ],
)
def test_auto_resident_fits(monkeypatch, budgets, reserve, old, new, keep, why):
    from unsloth.models.nf4_hybrid import nf4_hybrid_auto_resident_fits

    _mock_sizes(monkeypatch, [0], int(old), int(new))
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    got, extra, reason = nf4_hybrid_auto_resident_fits("m", ["lm_head"], hybrid, budgets, reserve)
    assert (got, extra) == (keep, int(new) - int(old))
    assert (reason is None) if keep else (why in reason)
    # No budget from the planner, or an unreadable checkpoint: the old list.
    assert not nf4_hybrid_auto_resident_fits("m", [], hybrid, None, reserve)[0]
    import unsloth.parallel_auto as pa

    monkeypatch.setattr(pa, "_checkpoint_tensors", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert not nf4_hybrid_auto_resident_fits("m", [], hybrid, budgets, reserve)[0]


def test_auto_path_plans_once():
    """vision.py runs the block swap planner once per load (no second pass when the default falls back)."""
    import ast
    import inspect

    from unsloth.models import vision

    tree = ast.parse(inspect.getsource(vision))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "resolve_auto_block_swap"
    ]
    assert len(calls) == 1
    # and plans the old NF4 list when the check is on: the 16-bit modules join only after the plan.
    src = inspect.getsource(vision)
    plan_at = src.index("_embedding_needed = resolve_auto_block_swap(")
    assert src.rindex("_nf4_hybrid_before_auto_plan()", 0, plan_at) < plan_at
    assert src.index("_nf4_hybrid_after_auto_plan(", plan_at) > plan_at


def test_resident_decision_never_adds_offload_or_cards():
    """Over a grid of sizes: whenever it keeps the 16-bit modules, the new load is resident on as many cards."""
    from unsloth.models.nf4_hybrid import _cards_needed
    for cards in ([24 * GIB], [16 * GIB, 16 * GIB], [80 * GIB]):
        for old in range(4, 90, 3):
            for extra in (1, 2, 4, 9):
                old_b, new_b = old * GIB, (old + extra) * GIB
                keep, _ = nf4_hybrid_resident_decision(old_b, new_b, cards)
                if keep:
                    assert _cards_needed(new_b, cards) == _cards_needed(old_b, cards) is not None


def test_placement_devices():
    place = nf4_hybrid._placement_devices
    assert place("unsloth", 2, 1) == [1, 0]
    assert place("auto", 3, 0) == [0, 1, 2]
    assert place({"": 1}, 2, 0) == [1]
    assert place("cuda:1", 2, 0) == [1]
    assert place({"a": 0, "b": "cpu", "c": 1}, 2, 0) == [0, 1]
    assert place("cpu", 2, 0) is None
    assert place(object(), 2, 0) == [0, 1]


def test_studio_estimator_counts_the_kept_linears(env, monkeypatch):
    """The estimator's 16-bit element count equals the tiny model's linears the default keeps in 16 bit."""
    import sys

    studio = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "studio", "backend"
    )
    monkeypatch.syspath_prepend(studio)
    sys.modules.pop("utils.hardware.vram_estimation", None)
    from utils.hardware import vram_estimation as ve

    for model_type in ("qwen4_moe", "qwen4_exp"):
        config = _config(model_type)
        model = _meta_model(config)
        kept = sum(
            m.weight.numel()
            for n, m in model.named_modules()
            if type(m) is torch.nn.Linear and re.sub(r"\.\d+(?=\.|$)", ".N", n) in _KEPT_16BIT
        )
        arch = ve.extract_arch_config(config)
        assert arch.nf4_kept_16bit_elements == kept
        on = ve.compute_model_weights_bytes(arch, "qlora", True)
        env("0")
        arch_off = ve.extract_arch_config(config)
        env(None)
        assert arch_off.nf4_kept_16bit_elements == 0
        off = ve.compute_model_weights_bytes(arch_off, "qlora", True)
        assert on - off == pytest.approx(kept * 2 * (1 - 1 / arch.quant_4bit_factor), abs = 2)
        # A pre-quantized checkpoint brings its own skip list.
        config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
        assert ve.extract_arch_config(config).nf4_kept_16bit_elements == 0
        # The block-FP8 release's FP8 -> NF4 load keeps the checkpoint's 16-bit linears: the same modules.
        config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        assert ve.extract_arch_config(config).nf4_kept_16bit_elements == kept
        monkeypatch.setenv("UNSLOTH_FP8_TO_NF4_QUANTIZE_16BIT", "1")
        assert ve.extract_arch_config(config).nf4_kept_16bit_elements == 0
        monkeypatch.delenv("UNSLOTH_FP8_TO_NF4_QUANTIZE_16BIT")


def test_prefetched_sizes_are_used_once(monkeypatch):
    """nf4_hybrid_prefetch_sizes reads the headers on a thread; the check then joins it instead of reading again."""
    import unsloth.parallel_auto as pa
    from unsloth.models.nf4_hybrid import nf4_hybrid_auto_resident_fits, nf4_hybrid_prefetch_sizes

    calls = []
    _mock_sizes(monkeypatch, [0], 20 * GIB, 22 * GIB)
    monkeypatch.setattr(pa, "_checkpoint_tensors", lambda *a, **k: calls.append(k) or "tensors")
    hybrid = nf4_hybrid_skip_modules(["qwen4_moe"])
    nf4_hybrid_prefetch_sizes("m", ["lm_head"], hybrid)
    assert nf4_hybrid_auto_resident_fits("m", ["lm_head"], hybrid, {0: 40 * GIB}, 3 * GIB)[0]
    # The snapshot on disk answered (local_files_only first): one read, by the thread.
    assert len(calls) == 1 and calls[0]["local_files_only"] is True
    nf4_hybrid_auto_resident_fits("m", ["lm_head"], hybrid, {0: 40 * GIB}, 3 * GIB)
    assert len(calls) == 2  # not prefetched again: read in line
