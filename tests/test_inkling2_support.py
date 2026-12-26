# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Inkling 2 (transformers >= 5.24): the usual LoRA names land on the Linears inside the wrapped attention
projections, PEFT accepts them, and the released checkpoints' "modelopt" marker skips the generic ModelOpt rewrite."""

import importlib.util
import os
import pathlib
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _inkling2():
    # By path: the helpers are plain Python, so the test needs no `import unsloth`.
    spec = importlib.util.spec_from_file_location(
        "_unsloth_inkling2", _ROOT / "unsloth" / "models" / "inkling2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny(loop = True, experts = 4):
    from transformers import AutoModelForImageTextToText
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

    text = dict(
        vocab_size = 256,
        unpadded_vocab_size = 250,
        hidden_size = 32,
        num_hidden_layers = 12,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        swa_num_attention_heads = 2,
        swa_num_key_value_heads = 1,
        swa_head_dim = 16,
        d_rel = 4,
        rel_extent = 8,
        sliding_window_size = 4,
        n_routed_experts = experts,
        num_experts_per_tok = 2,
        moe_intermediate_size = 32,
    )
    vision = dict(
        model_type = "inkling2_vision",
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        projection_hidden_dim = 32,
        text_hidden_size = 32,
    )
    if loop:
        text.update(
            loop_layer_index_start = 6, loop_layer_index_end = 12, loop_num_passes = 2, loop_gate_rank = 4
        )
        config = Inkling2LoopConfig(text_config = text, vision_config = vision)
    else:
        config = Inkling2Config(text_config = text, vision_config = vision)
    torch.manual_seed(0)
    return AutoModelForImageTextToText.from_config(config)


@pytest.mark.parametrize("loop", [True, False])
def test_default_targets_are_attention_linears(loop):
    ink = _inkling2()
    model = _tiny(loop)
    targets = ink.inkling2_lora_target_modules(model, None)
    modules = dict(model.named_modules())
    assert targets and all(isinstance(modules[t], torch.nn.Linear) for t in targets)
    leaves = {re.sub(r".*layers\.\d+\.", "", t) for t in targets}
    assert leaves == {
        "self_attn.q_proj.linear",
        "self_attn.k_proj.linear",
        "self_attn.v_proj.linear",
        "self_attn.o_proj.linear",
        "self_attn.o_proj.gate_proj",
    }
    # Every language layer, nothing from the vision tower, the message gates or the small bias / sink / conv heads.
    assert len(targets) == 5 * 12
    assert not any(
        "vision_tower" in t
        or "message_gate" in t
        or "sink_proj" in t
        or "weight_proj" in t
        or "relative_position_bias" in t
        for t in targets
    )


def test_aliases_scoping_and_passthrough():
    ink = _inkling2()
    model = _tiny()
    only_q = ink.inkling2_lora_target_modules(model, ["q_proj"])
    assert only_q and all(t.endswith("self_attn.q_proj.linear") for t in only_q)
    # Experts are 3D parameters: the MLP aliases add no module targets (get_peft_model trains them by parameter).
    assert ink.inkling2_lora_target_modules(model, ["gate_proj", "up_proj", "down_proj"]) == []
    assert ink.inkling2_lora_target_modules(model, ["q_proj"], attention = False) == []
    # An unknown name stays a PEFT suffix; a regex string is the caller's.
    assert ink.inkling2_lora_target_modules(model, ["sink_proj"]) == ["sink_proj"]
    assert ink.inkling2_lora_target_modules(model, r".*q_proj\.linear") == r".*q_proj\.linear"
    with_vision = ink.inkling2_lora_target_modules(model, None, vision = True)
    vision = [t for t in with_vision if "vision_tower" in t]
    assert {t.rsplit(".", 1)[-1] for t in vision} == {
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "fc1",
        "fc2",
    }
    modules = dict(model.named_modules())
    assert all(isinstance(modules[t], torch.nn.Linear) for t in with_vision)


def test_peft_accepts_mapped_targets_and_lora_moves_logits():
    peft = pytest.importorskip("peft")
    ink = _inkling2()
    model = _tiny()
    ink.patch_inkling2_model(model)
    targets = model.unsloth_lora_target_modules(None)
    cfg = peft.LoraConfig(
        r = 2,
        lora_alpha = 4,
        target_modules = targets,
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    model = peft.get_peft_model(model, cfg)
    ids = torch.randint(0, 250, (1, 10))
    with torch.no_grad():
        base = model(input_ids = ids, use_cache = False).logits
        for n, p in model.named_parameters():
            if "lora_B" in n and "q_proj" in n:
                p.normal_(0, 0.5)
        moved = model(input_ids = ids, use_cache = False).logits
    assert torch.isfinite(moved).all() and not torch.allclose(base, moved)


def test_modelopt_marker_is_inkling_owned():
    ink = _inkling2()
    quant = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    cfg = SimpleNamespace(
        model_type = "inkling2_loop",
        quantization_config = dict(quant),
        text_config = SimpleNamespace(model_type = "inkling2_loop_text"),
    )
    assert ink.inkling2_owns_modelopt_quantization(cfg)
    ink.drop_inkling2_quantization_config(cfg, verbose = False)
    assert getattr(cfg, "quantization_config", None) is None
    # A real ModelOpt checkpoint of another architecture still goes through the generic rewrite.
    other = SimpleNamespace(model_type = "llama", quantization_config = dict(quant))
    assert not ink.inkling2_owns_modelopt_quantization(other)
    # An Inkling 2 config without the marker, or with a bitsandbytes one, is left alone.
    bnb = SimpleNamespace(
        model_type = "inkling2", quantization_config = {"quant_method": "bitsandbytes"}
    )
    assert not ink.inkling2_owns_modelopt_quantization(bnb)
    assert not ink.inkling2_owns_modelopt_quantization(SimpleNamespace(model_type = "inkling2"))


def test_expert_dequantization_probe_sees_installed_transformers():
    # The module skips below 5.24, which is where the converters first ship.
    assert _inkling2().inkling2_expert_dequantization_available()


def test_check_and_disable_keeps_4bit_for_inkling2():
    loader_utils = pytest.importorskip("unsloth.models.loader_utils")
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

    config = Inkling2LoopConfig()
    config.quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    out = loader_utils.check_and_disable_bitsandbytes_loading(
        config, load_in_4bit = True, verbose = False
    )
    assert out == (True, False, None)
    assert getattr(config, "quantization_config", None) is None


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4(w):
    """The released ModelOpt layout: E2M1 pairs (low nibble = even element), e4m3 scale per 16, amax / denominator."""
    E, R, C = w.shape
    w = w.float()
    amax = w.abs().amax(dim = (1, 2))
    denom = 6.0 * 448.0
    factor = (amax / denom).clamp(min = 1e-12)
    blocks = w.view(E, R, C // 16, 16)
    scale = (
        (blocks.abs().amax(-1) / 6.0 / factor[:, None, None])
        .clamp(max = 448.0)
        .to(torch.float8_e4m3fn)
    )
    x = blocks / (scale.float() * factor[:, None, None]).clamp(min = 1e-30)[..., None]
    idx = (x.abs().clamp(max = 6.0)[..., None] - torch.tensor(_E2M1)).abs().argmin(-1)
    code = (idx + 8 * ((x < 0) & (idx > 0)).long()).view(E, R, C)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale, amax, torch.tensor([denom])


def _mxfp8(w):
    E, R, C = w.shape
    blocks = w.float().view(E, R, C // 32, 32)
    exp = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp(min = 1e-30) / 448.0)).clamp(-127, 127)
    return (blocks / torch.exp2(exp)[..., None]).to(torch.float8_e4m3fn).view(E, R, C), (
        exp + 127
    ).to(torch.uint8)


def test_expert_stacks_unpack_to_the_bytes_of_the_transformers_op():
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    unpack = _inkling2()._unpack_expert_stack
    names = ["weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator"]

    def check(*parts):
        found = {n: p for n, p in zip(names, parts) if p is not None}
        want = Inkling2LoopDequantizeExperts().convert(found, names, ["out"], model = None)["out"]
        got = unpack(*parts)
        assert got.shape == want.shape and got.dtype == want.dtype
        numbers = ~want.isnan()
        assert torch.equal(got.isnan(), want.isnan()) and numbers.any()
        assert torch.equal(got.view(torch.int16)[numbers], want.view(torch.int16)[numbers])

    # Every scale and code byte; 260 rows, so the 16-row chunks end on a short one.
    byte = torch.arange(256, dtype = torch.uint8)
    codes = byte.expand(3, 260, 256)
    scales = torch.cat([byte, byte[:4]])[None, :, None]
    amax = torch.tensor([0.21, 3e-4, 17.0])
    fp8 = torch.float8_e4m3fn
    check(codes, scales.expand(3, 260, 32).contiguous().view(fp8), amax, torch.tensor([2688.0]))
    check(codes.contiguous().view(fp8), scales.expand(3, 260, 8), None, None)
    weights = torch.randn(3, 20, 64) * 0.05
    check(*_nvfp4(weights))
    check(*_mxfp8(weights), None, None)
    packed = _nvfp4(weights)
    assert unpack(packed[0].float(), *packed[1:]) is None
    assert unpack(packed[0], packed[1][..., :1], *packed[2:]) is None


@pytest.mark.parametrize("loop", [True, False])
def test_released_nvfp4_mxfp8_experts_decode(tmp_path, loop):
    """Mini (loop) decodes upstream; Small (inkling2) only once its text mapping gets the loop's expert transforms."""
    import json
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForImageTextToText

    ink = _inkling2()
    assert ink.register_inkling2_expert_dequantization()
    model = _tiny(loop)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "experts" in n:
                p.normal_(0, 0.05)
    model.save_pretrained(tmp_path / "bf16")
    sd = load_file(tmp_path / "bf16" / "model.safetensors")
    out = {}
    for k, v in sd.items():
        m = re.search(r"layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$", k)
        if m is None:
            out[k] = v
        elif int(m.group(1)) == 11:
            out[k], out[k + "_scale"] = _mxfp8(v)
        else:
            out[k], out[k + "_scale"], out[k + "_amax"], out[k + "_outer_scale_denominator"] = (
                _nvfp4(v)
            )
    (tmp_path / "q").mkdir()
    save_file(out, tmp_path / "q" / "model.safetensors", metadata = {"format": "pt"})
    config = json.loads((tmp_path / "bf16" / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (tmp_path / "q" / "config.json").write_text(json.dumps(config))
    ref = AutoModelForImageTextToText.from_pretrained(
        tmp_path / "bf16", dtype = torch.float32
    ).state_dict()
    got = AutoModelForImageTextToText.from_pretrained(
        tmp_path / "q", dtype = torch.float32
    ).state_dict()
    assert set(ref) == set(got)
    for k, v in ref.items():
        if "experts" in k:
            # NVFP4 is ~10% relative error, MXFP8 ~3%; a layout mistake is O(1) or worse.
            assert float((got[k] - v).norm() / v.norm()) < (0.05 if ".11." in k else 0.15), k
        else:
            assert torch.equal(got[k], v), k


def _fast_inference_peft(
    monkeypatch,
    loop = True,
    **kwargs,
):
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision
    from unsloth.models.inkling2 import patch_inkling2_model

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    model = _tiny(loop = loop)
    assert patch_inkling2_model(model)
    model.max_seq_length = 64
    model.vllm_engine = object()
    model.fast_generate = model.fast_generate_batches = lambda *args, **kwargs: None
    return vision.FastBaseModel.get_peft_model(
        model, r = 4, use_gradient_checkpointing = False, **kwargs
    )


@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("vision", [True, False])
@pytest.mark.parametrize("targets", [None, "all-linear", ["q_proj", "k_proj", "v_proj", "o_proj"]])
def test_fast_inference_lora_targets_only_what_vllm_serves(
    monkeypatch, capsys, targets, vision, loop
):
    # vLLM 0.35 serves attention-only LoRA; expert or vision adapters break the first weight sync.
    out = _fast_inference_peft(
        monkeypatch, loop = loop, target_modules = targets, finetune_vision_layers = vision
    )
    wrapped = {n.rsplit(".lora_A", 1)[0] for n, _ in out.named_parameters() if ".lora_A." in n}
    assert wrapped and not any("vision_tower" in n for n in wrapped), sorted(wrapped)[:5]
    assert any(n.endswith("self_attn.q_proj.linear") for n in wrapped)
    assert any(n.endswith("self_attn.o_proj.gate_proj") for n in wrapped)
    assert not list(out.peft_config["default"].target_parameters or [])
    printed = capsys.readouterr().out
    assert ("vision tower" in printed) == vision
    if targets is None or targets == "all-linear":
        assert "routed experts" in printed
    sync = pytest.importorskip("unsloth_zoo.vllm_inkling2")
    from peft import get_peft_model_state_dict

    adapter = get_peft_model_state_dict(out)
    assert len(sync.remap_inkling2_lora_keys(adapter)) == len(adapter)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        ),
        dict(target_modules = ["q_proj", "down_proj"]),
        dict(target_modules = ["q_proj"], target_parameters = ["mlp.experts.gate_up_proj"]),
    ],
)
def test_fast_inference_explicit_expert_targets_refused(monkeypatch, kwargs):
    with pytest.raises(NotImplementedError, match = r"fast_inference = True cannot train"):
        _fast_inference_peft(monkeypatch, finetune_vision_layers = False, **kwargs)


def test_fast_inference_explicit_list_without_mlp_keeps_attention(monkeypatch):
    out = _fast_inference_peft(
        monkeypatch,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        finetune_mlp_modules = False,
    )
    assert not list(out.peft_config["default"].target_parameters or [])


def _quantized_checkpoint(tmp_path, loop):
    import json
    from safetensors.torch import load_file, save_file

    model = _tiny(loop)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "experts" in n:
                p.normal_(0, 0.05)
    model.to(torch.bfloat16).save_pretrained(tmp_path / "bf16")
    sd = load_file(tmp_path / "bf16" / "model.safetensors")
    out, groups = {}, {"nvfp4": [], "mxfp8": [], "bfloat16": []}
    for k, v in sd.items():
        m = re.search(r"layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$", k)
        if m is None:
            out[k] = v
            groups["bfloat16"].append(k)
        elif int(m.group(1)) == 11:
            out[k], out[k + "_scale"] = _mxfp8(v)
            groups["mxfp8"].append(k)
        else:
            out[k], out[k + "_scale"], out[k + "_amax"], out[k + "_outer_scale_denominator"] = (
                _nvfp4(v)
            )
            groups["nvfp4"].append(k)
    q = tmp_path / "q"
    q.mkdir()
    save_file(out, q / "model.safetensors", metadata = {"format": "pt"})
    config = json.loads((tmp_path / "bf16" / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (q / "config.json").write_text(json.dumps(config))
    quant = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": d, "tensors": sorted(t)} for d, t in groups.items()
            ]
        }
    }
    (q / "hf_quant_config.json").write_text(json.dumps(quant))
    return q, out


@pytest.mark.parametrize("loop", [True, False])
def test_merged_16bit_keeps_released_quantized_experts(tmp_path, loop):
    import json

    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    ink = _inkling2()
    assert ink.register_inkling2_expert_dequantization()
    q, released = _quantized_checkpoint(tmp_path, loop)
    base = AutoModelForImageTextToText.from_pretrained(q, dtype = torch.bfloat16)
    targets = ink.inkling2_lora_target_modules(base, ["q_proj", "k_proj", "v_proj", "o_proj"])
    torch.manual_seed(0)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = targets))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.data.normal_(0, 0.05)
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))

    merged = {}
    for f in (tmp_path / "merged").glob("*.safetensors"):
        merged.update(load_file(f))
    assert set(merged) == set(released)
    for k, v in released.items():
        assert merged[k].dtype == v.dtype, (k, merged[k].dtype, v.dtype)
        if ".experts." in k:
            assert torch.equal(merged[k].view(torch.uint8), v.view(torch.uint8)), k
    assert any(not torch.equal(merged[k], released[k]) for k in released if ".attn.wq_du." in k)
    assert (tmp_path / "merged" / "hf_quant_config.json").read_text() == (
        q / "hf_quant_config.json"
    ).read_text()
    assert json.loads((tmp_path / "merged" / "config.json").read_text())["quantization_config"]
    ink.save_inkling2_merged_16bit(
        model, None, str(tmp_path / "dequantized"), dequantize_experts = True
    )
    assert not (tmp_path / "dequantized" / "hf_quant_config.json").exists()

    got = AutoModelForImageTextToText.from_pretrained(
        tmp_path / "merged", dtype = torch.bfloat16
    ).state_dict()
    ref = AutoModelForImageTextToText.from_pretrained(
        tmp_path / "dequantized", dtype = torch.bfloat16
    ).state_dict()
    assert set(got) == set(ref)
    for k in ref:
        assert torch.equal(got[k], ref[k]), k


def test_merged_16bit_dequantizes_experts_that_carry_lora(tmp_path):
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    ink = _inkling2()
    assert ink.register_inkling2_expert_dequantization()
    q, _ = _quantized_checkpoint(tmp_path, True)
    base = AutoModelForImageTextToText.from_pretrained(q, dtype = torch.bfloat16)
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ink.inkling2_lora_target_modules(base, ["q_proj"]),
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    merged = {}
    for f in (tmp_path / "merged").glob("*.safetensors"):
        merged.update(load_file(f))
    experts = [k for k in merged if k.endswith(("w13_weight", "w2_weight"))]
    assert experts and all(merged[k].dtype == torch.bfloat16 for k in experts)
    assert not any(k.endswith("_scale") for k in merged)
    assert not (tmp_path / "merged" / "hf_quant_config.json").exists()


def test_4bit_keeps_mini_message_gates_out_of_bitsandbytes():
    # MessageGate.forward casts its input to `down_proj.weight.dtype`, uint8 once bitsandbytes packs it, and its two
    # gate projections are fp32-strict: none of the three may become Linear4bit. Everything else still quantizes.
    from transformers.quantizers.quantizers_utils import should_convert_module
    from unsloth.models.vision import _architecture_skip_modules
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    for model_types in (["inkling2_loop"], ["inkling2_loop", "inkling2_loop_text"]):
        assert len(_architecture_skip_modules(model_types)) == 12
    assert _architecture_skip_modules(["inkling2", "inkling2_text"]) == []

    skip = list(SKIP_QUANTIZATION_MODULES) + _architecture_skip_modules(["inkling2_loop"])
    model = _tiny(loop = True)
    kept, quantized = set(), set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "language_model" in name:
            short = re.sub(r"^.*layers\.\d+\.", "", name)
            (quantized if should_convert_module(name, skip) else kept).add(short)
    gates = {
        f"{g}_message_gate.{p}"
        for g in ("q", "k", "v", "mlp")
        for p in ("down_proj", "forget_gate_proj", "message_gate_proj")
    }
    assert gates <= kept
    assert {
        "self_attn.q_proj.linear",
        "self_attn.o_proj.linear",
        "self_attn.o_proj.gate_proj",
    } <= quantized
    assert not (kept - gates)


def test_fastmodel_keeps_inkling2_eager_unless_told_otherwise(monkeypatch):
    # Compiled, Inkling 2 recompiled per sequence length (A100 Mini QLoRA: 85-840 s per step vs 4.4 s eager). The
    # branch must cover both model types, sit in the model-type chain, and leave an explicit user choice alone.
    import unsloth.models.loader as loader_module

    source = pathlib.Path(loader_module.__file__).read_text(encoding = "utf-8")
    branch = re.search(r'elif "inkling2" in model_types_all:(.*?)\n        else:\n', source, re.S)
    assert branch
    # The shared helper (#19073) sets "partial" and keeps a full disable full.
    assert re.search(r"^\s*_set_partial_compile_disable\(\)\s*$", branch.group(1), re.M)
    for before, after in (
        (None, "partial"),
        ("0", "partial"),
        ("partial", "partial"),
        ("1", "1"),
        ("true", "1"),
    ):
        if before is None:
            monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", before)
        loader_module._set_partial_compile_disable()
        assert os.environ["UNSLOTH_COMPILE_DISABLE"] == after, before


@pytest.mark.parametrize(
    "flags",
    [
        dict(finetune_vision_layers = False),
        dict(finetune_vision_layers = False, finetune_mlp_modules = False),
        dict(finetune_attention_modules = False),
    ],
)
def test_all_linear_trains_every_family_through_the_remap(monkeypatch, flags):
    # "all-linear" turns every family flag on; the Inkling remap must see those flags, not the caller's, or it
    # returns a narrower list and get_peft_model's own all-linear handling never runs.
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision
    from unsloth.models.inkling2 import patch_inkling2_model

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    model = _tiny(loop = True)
    assert patch_inkling2_model(model)
    model.max_seq_length = 64
    out = vision.FastBaseModel.get_peft_model(
        model, r = 4, target_modules = "all-linear", use_gradient_checkpointing = False, **flags
    )
    wrapped = {n.rsplit(".lora_A", 1)[0] for n, _ in out.named_parameters() if ".lora_A." in n}
    assert any("vision_tower" in n for n in wrapped), sorted(wrapped)[:5]
    assert any(n.endswith("self_attn.q_proj.linear") and "language_model" in n for n in wrapped)
    params = list(out.peft_config["default"].target_parameters or [])
    assert any(p.endswith("experts.gate_up_proj") for p in params), params


@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("vllm_version", ["0.34.0", "0.34.1rc1.dev474"])
def test_fast_inference_switches_inkling2_to_unsloth_inference(loop, vllm_version, monkeypatch):
    import importlib.metadata
    from unsloth.models.loader import _vllm_unsupported_model_types
    from unsloth_zoo.hf_utils import get_transformers_model_type

    real = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: vllm_version if name == "vllm" else real(name)
    )
    model_types = get_transformers_model_type(_tiny(loop).config)
    unsupported = _vllm_unsupported_model_types(model_types)
    assert unsupported and "vLLM >= 0.35" in unsupported[0], unsupported
    assert _vllm_unsupported_model_types(["llama"]) == []


@pytest.mark.parametrize("loop", [True, False])
def test_fast_inference_keeps_inkling2_on_vllm_035(loop, monkeypatch):
    # unsloth_zoo.vllm_inkling2 shares its weights with training, so it is still required on vLLM >= 0.35.
    import importlib.metadata
    import importlib.util
    from unsloth.models import loader
    from unsloth_zoo.hf_utils import get_transformers_model_type

    real, real_find = importlib.metadata.version, importlib.util.find_spec
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: "0.35.0rc0" if name == "vllm" else real(name)
    )
    model_types = get_transformers_model_type(_tiny(loop).config)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "unsloth_zoo.vllm_inkling2" else real_find(name, *a),
    )
    assert loader._vllm_unsupported_model_types(model_types) == []
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "unsloth_zoo.vllm_inkling2" else real_find(name, *a),
    )
    unsupported = loader._vllm_unsupported_model_types(model_types)
    assert unsupported and "upgrade unsloth_zoo" in unsupported[0], unsupported


@pytest.mark.parametrize("loop", [True, False])
def test_inkling2_export_methods(loop):
    # merged_16bit and GGUF go through save_inkling2_merged_16bit; the generic merges (merged_4bit) re-read the
    # checkpoint under the wrong names and must still refuse. The adapter save is untouched.
    inkling2 = _inkling2()
    model = _tiny(loop)
    for method in ("merged_4bit", "forced_merged_4bit", "mxfp4"):
        with pytest.raises(NotImplementedError, match = "Inkling 2"):
            inkling2.raise_if_merging_inkling2(model, method)
    for method in ("lora", "merged_16bit", "gguf"):
        inkling2.raise_if_merging_inkling2(model, method)
    inkling2.raise_if_merging_inkling2(
        SimpleNamespace(config = SimpleNamespace(model_type = "llama")), "merged_4bit"
    )
    # Each export entry point runs it right after the Mistral-format guard.
    source = (_ROOT / "unsloth" / "save.py").read_text(encoding = "utf-8")
    sites = re.findall(
        r"raise_if_merging_mistral_format_view\((\w+), ([^)]+)\)[^\n]*\n\s*raise_if_merging_inkling2\(\1, \2\)",
        source,
    )
    assert len(sites) == 4, sites
    # Both merged_16bit entry points route Inkling 2 to its own writer before the generic merge.
    assert source.count("save_inkling2_merged_16bit(") == 2


@pytest.mark.parametrize("loop", [True, False])
def test_merged_16bit_matches_the_adapter(loop, tmp_path):
    # Colab A100, real Mini 4-bit + LoRA r 8: the generic merge wrote the released checkpoint back bit for bit
    # (0 of 1244 tensors changed). The Inkling 2 writer must place every LoRA weight, attention and experts, keep the
    # checkpoint's own names, and reload in transformers to the same logits as base + adapter.
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForImageTextToText

    inkling2 = _inkling2()
    _tiny(loop).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    base = AutoModelForImageTextToText.from_pretrained(tmp_path / "base", dtype = torch.float32)
    targets = inkling2.inkling2_lora_target_modules(base, None)
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = targets,
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    model = peft.get_peft_model(base, config)
    torch.manual_seed(1)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    ids = torch.randint(0, 250, (1, 12))
    with torch.no_grad():
        reference = model(input_ids = ids).logits
        with model.disable_adapter():
            original = model(input_ids = ids).logits
    inkling2.save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    merged = AutoModelForImageTextToText.from_pretrained(tmp_path / "merged", dtype = torch.float32)
    with torch.no_grad():
        logits = merged(input_ids = ids).logits
    effect = (reference - original).abs().max()
    assert effect > 0.1
    assert (logits - reference).abs().max() < 0.05 * effect
    import json

    names = json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert any(".attn.wq_du." in k for k in names) and not any("language_model" in k for k in names)
    assert "quantization_config" not in (tmp_path / "merged" / "config.json").read_text()


@pytest.mark.parametrize(
    "targets",
    [["o_proj"], ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]],
)
def test_vision_only_training_maps_the_vision_tower(monkeypatch, targets):
    # finetune_language_layers = False must still run the remap for the vision tower (its leaves are out_proj /
    # fc1 / fc2), and must not add language attention or the routed experts.
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision
    from unsloth.models.inkling2 import patch_inkling2_model

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    model = _tiny(loop = True)
    assert patch_inkling2_model(model)
    model.max_seq_length = 64
    out = vision.FastBaseModel.get_peft_model(
        model,
        r = 4,
        target_modules = targets,
        finetune_language_layers = False,
        finetune_vision_layers = True,
        use_gradient_checkpointing = False,
    )
    wrapped = {n.rsplit(".lora_A", 1)[0] for n, _ in out.named_parameters() if ".lora_A." in n}
    assert wrapped and all("vision_tower" in n for n in wrapped), sorted(wrapped)[:5]
    leaves = {n.rsplit(".", 1)[-1] for n in wrapped}
    assert "out_proj" in leaves
    if len(targets) > 1:
        assert {"fc1", "fc2"} <= leaves
    assert not list(out.peft_config["default"].target_parameters or [])


def _export_setup(
    tmp_path,
    loop = True,
    **lora,
):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForImageTextToText

    _tiny(loop).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    base = AutoModelForImageTextToText.from_pretrained(tmp_path / "base", dtype = torch.float32)
    lora.setdefault("target_modules", _inkling2().inkling2_lora_target_modules(base, None))
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, lora_alpha = 8, **lora))
    return model


def _checkpoint(path):
    from safetensors.torch import load_file

    out = {}
    for f in sorted(path.glob("*.safetensors")):
        out.update(load_file(f))
    return out


@pytest.mark.parametrize("init", ["pissa", "olora"])
def test_residual_init_export_before_training_is_the_checkpoint(tmp_path, init):
    # PiSSA / OLoRA subtract the initial adapter from the live base. The writer rereads the original checkpoint, so
    # it must add the delta relative to it (zero before training), not the adapter's full contribution.
    import unsloth  # noqa: F401
    from unsloth.models._utils import lora_relative_to_original_base, snapshot_residual_lora_init

    model = _export_setup(tmp_path, init_lora_weights = init)
    snapshot_residual_lora_init(model, init)
    # Exactly zero before the bf16 cast too: a delta that only cancels to the GEMM's rounding moves a near-zero
    # weight by an ulp on CPUs whose BLAS accumulates in another order, which this host's rounding may hide.
    deltas = _inkling2()._inkling2_lora_deltas(model)
    with lora_relative_to_original_base(model):
        residue = {k: float(f().abs().max()) for k, f in deltas.items()}
    assert residue and not any(residue.values()), max(residue.items(), key = lambda kv: kv[1])
    _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    original, merged = _checkpoint(tmp_path / "base"), _checkpoint(tmp_path / "merged")
    assert original.keys() == merged.keys()
    worst = max((merged[k].float() - original[k].float()).abs().max().item() for k in original)
    assert worst == 0.0, worst
    # The live factors are restored after the export.
    assert all(
        m.lora_A["default"].weight.shape[0] == 4
        for m in model.modules()
        if getattr(m, "_unsloth_initial_lora", None) and "default" in getattr(m, "lora_A", {})
    )


def test_embedding_lora_is_merged(tmp_path):
    import copy

    from transformers import AutoModelForImageTextToText

    model = _export_setup(tmp_path, target_modules = ["embed_tokens"])
    torch.manual_seed(1)
    for name, param in model.named_parameters():
        if "lora_embedding" in name:
            param.data.normal_(0, 0.1)
    _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    reference = copy.deepcopy(model).merge_and_unload().get_input_embeddings().weight.detach()
    merged = AutoModelForImageTextToText.from_pretrained(tmp_path / "merged", dtype = torch.float32)
    original = model.get_base_model().get_input_embeddings().base_layer.weight.detach()
    got = merged.get_input_embeddings().weight.detach()
    assert (reference - original).abs().max() > 0.01
    assert torch.allclose(got, reference.to(torch.bfloat16).float(), atol = 1e-2, rtol = 0)
    assert (got - reference).abs().max() < 0.05 * (reference - original).abs().max()


@pytest.mark.parametrize("bias", ["all", "lora_only"])
def test_trained_biases_are_written(tmp_path, bias):
    from transformers import AutoModelForImageTextToText

    model = _export_setup(
        tmp_path,
        target_modules = r".*vision_tower\.layers\.\d+\.self_attn\.q_proj",
        bias = bias,
    )
    torch.manual_seed(2)
    trained = {}
    for name, param in model.named_parameters():
        if name.endswith(".bias") and param.requires_grad:
            param.data.normal_(0, 1.0)
            trained[name] = param.detach().clone()
    assert trained and (bias == "all") == (len(trained) > 1)
    _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    merged = dict(
        AutoModelForImageTextToText.from_pretrained(
            tmp_path / "merged", dtype = torch.float32
        ).named_parameters()
    )
    for name, value in trained.items():
        key = re.sub(r"^base_model\.model\.", "", name).replace(".base_layer", "")
        assert torch.equal(merged[key], value.to(torch.bfloat16).float()), key


def test_unsupported_lora_exports_still_refuse(tmp_path):
    model = _export_setup(tmp_path, use_dora = True)
    with pytest.raises(NotImplementedError, match = "DoRA"):
        _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    model = _export_setup(tmp_path / "b", modules_to_save = ["lm_head"])
    with pytest.raises(NotImplementedError, match = "modules_to_save"):
        _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged_b"))


def test_trainable_token_rows_are_merged(tmp_path):
    # LoRA `trainable_token_indices` keeps the trained rows in PEFT's TrainableTokensLayer, not in the embedding the
    # writer rereads; the export must carry them (merge_and_unload replaces those rows) instead of the originals.
    import copy

    from transformers import AutoModelForImageTextToText

    rows = [3, 7, 11, 200]
    model = _export_setup(tmp_path, trainable_token_indices = rows)
    torch.manual_seed(3)
    for name, param in model.named_parameters():
        if "trainable_tokens_delta" in name or "lora_" in name:
            param.data.normal_(0, 0.1)
    original = (
        model.get_base_model()
        .get_input_embeddings()
        .token_adapter.base_layer.weight.detach()
        .clone()
    )
    reference = copy.deepcopy(model).merge_and_unload().get_input_embeddings().weight.detach()
    _inkling2().save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    got = (
        AutoModelForImageTextToText.from_pretrained(tmp_path / "merged", dtype = torch.float32)
        .get_input_embeddings()
        .weight.detach()
    )
    assert (reference[rows] - original[rows]).abs().max() > 0.01
    assert torch.equal(got, reference.to(torch.bfloat16).float())
    others = [i for i in range(got.shape[0]) if i not in rows]
    assert torch.equal(got[others], original[others])


def test_expert_delta_without_the_peft_019_swap_flag(tmp_path):
    # PEFT 0.18 (Studio pins 0.18.1) has no _did_swap_in_out_features and always contracts "o r e, e r i -> e i o".
    from peft.tuners.lora.layer import ParamWrapper

    model = _export_setup(
        tmp_path,
        loop = False,
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    inkling2 = _inkling2()
    wrappers = {n: m for n, m in model.named_modules() if isinstance(m, ParamWrapper)}
    assert wrappers
    for module in wrappers.values():
        module.__dict__.pop("_did_swap_in_out_features", None)
    deltas = inkling2._inkling2_lora_deltas(model)
    for name, module in wrappers.items():
        E = module.num_experts
        A = module.lora_A["default"].weight.detach().float()
        B = module.lora_B["default"].weight.detach().float()
        expected = (
            torch.einsum(
                "o r e, e r i -> e i o", B.reshape(B.shape[0], -1, E), A.reshape(E, -1, A.shape[-1])
            )
            * module.scaling["default"]
        )
        got = deltas[f"{inkling2._peft_name(name)}.{module.parameter_name}"]()
        assert torch.allclose(got, expected), name


def test_expert_merge_in_blocks(tmp_path, monkeypatch):
    # Ten experts: the merge goes eight at a time, so the second block is shorter than the first.
    import peft
    from transformers import AutoModelForImageTextToText

    _tiny(True, 10).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    base = AutoModelForImageTextToText.from_pretrained(tmp_path / "base", dtype = torch.float32)
    inkling2 = _inkling2()
    targets = inkling2.inkling2_lora_target_modules(base, ["q_proj"])
    stacks = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = targets, target_parameters = stacks)
    model = peft.get_peft_model(base, config)
    torch.manual_seed(6)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    deltas = {k: f for k, f in inkling2._inkling2_lora_deltas(model).items() if ".experts." in k}
    assert deltas
    whole, scratch = {k: f() for k, f in deltas.items()}, {}
    copied, to_float = [], torch.Tensor.float
    monkeypatch.setattr(torch.Tensor, "float", lambda t: (copied.append(t.shape), to_float(t))[1])
    for key, delta in deltas.items():
        for block in (slice(0, 8), slice(8, 16)):
            copied.clear()
            assert torch.equal(delta(block, scratch = scratch), whole[key][block]), key
            # Only the factors of the asked experts are converted and copied.
            assert [shape[0] for shape in copied] == [len(range(10)[block])] * 2
        assert len(scratch) == 1
    monkeypatch.undo()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        for key, delta in deltas.items():
            assert torch.equal(delta(slice(0, 8), scratch = {}), whole[key][:8]), key
    finally:
        torch.set_default_dtype(default)

    inkling2.save_inkling2_merged_16bit(model, None, str(tmp_path / "merged"))
    load = AutoModelForImageTextToText.from_pretrained
    before = load(tmp_path / "base", dtype = torch.float32).state_dict()
    after = load(tmp_path / "merged", dtype = torch.float32).state_dict()
    checked = 0
    for key, value in after.items():
        delta = next((d for k, d in whole.items() if k.endswith(key) or key.endswith(k)), None)
        if delta is not None:
            checked += 1
            assert delta.abs().max() > 0.01
            assert torch.equal(value, (before[key] + delta).to(torch.bfloat16).float()), key
    assert checked == len(whole)


@pytest.mark.parametrize("room", [8, 2, 0])
def test_expert_merge_on_the_card_equals_the_cpu_merge(tmp_path, monkeypatch, room):
    """The card's route, run on `cuda` when there is one and on the CPU otherwise. `room`: the experts that fit."""
    import peft
    from transformers import AutoModelForImageTextToText

    inkling2 = _inkling2()
    assert inkling2.register_inkling2_expert_dequantization()
    tiny = _tiny
    monkeypatch.setitem(globals(), "_tiny", lambda loop: tiny(loop, 10))
    q, _ = _quantized_checkpoint(tmp_path, True)
    base = AutoModelForImageTextToText.from_pretrained(q, dtype = torch.bfloat16)
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = inkling2.inkling2_lora_target_modules(base, ["q_proj"]),
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    model = peft.get_peft_model(base, config)
    torch.manual_seed(6)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    inkling2.save_inkling2_merged_16bit(model, None, str(tmp_path / "cpu"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    collect, merge, steps = inkling2._inkling2_lora_deltas, inkling2._merge_experts_on_card, []

    def on_the_card(model):
        deltas = collect(model)
        for delta in deltas.values():
            if hasattr(delta, "device"):
                delta.device = torch.device("cuda")
        return deltas

    def merge_here(unpack, found, delta, _, *rest):
        def small(part):
            if len(part["weight"]) > room:
                raise torch.OutOfMemoryError("no room")
            return unpack(part)

        result = merge(small, found, delta, device, *rest)
        steps.append((rest[-1]["step"], result is not None))
        return result

    monkeypatch.setattr(inkling2, "_inkling2_lora_deltas", on_the_card)
    monkeypatch.setattr(inkling2, "_merge_experts_on_card", merge_here)
    inkling2.save_inkling2_merged_16bit(model, None, str(tmp_path / "card"))
    assert set(steps) == {(room, room > 0)}
    assert len(steps) == 1 if room == 0 else len(steps) > 2  # a full card is asked only once
    want, got = _checkpoint(tmp_path / "cpu"), _checkpoint(tmp_path / "card")
    assert want.keys() == got.keys()
    for key, value in want.items():
        if device.type == "cpu" or not value.is_floating_point():
            assert torch.equal(got[key], value), key
        else:  # a product on the card may differ in its last float32 bit
            assert torch.allclose(got[key].float(), value.float(), rtol = 2**-7, atol = 1e-6), key


def test_expert_delta_relative_to_residual_snapshot(tmp_path):
    # Experts subtract the snapshot themselves: exactly zero while the factors equal it, s B A - s0 B0 A0 after.
    from peft.tuners.lora.layer import ParamWrapper

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    torch.manual_seed(5)
    wrappers = {n: m for n, m in model.named_modules() if isinstance(m, ParamWrapper)}
    assert wrappers
    for module in wrappers.values():
        for factor in (module.lora_A["default"].weight, module.lora_B["default"].weight):
            factor.data.normal_(0, 0.1)
        module._unsloth_initial_lora = {
            "default": (
                module.lora_A["default"].weight.detach().clone(),
                module.lora_B["default"].weight.detach().clone(),
                module.scaling["default"],
            )
        }
    from unsloth.models._utils import lora_relative_to_original_base

    inkling2 = _inkling2()
    deltas = inkling2._inkling2_lora_deltas(model)
    keys = {n: f"{inkling2._peft_name(n)}.{m.parameter_name}" for n, m in wrappers.items()}
    # Evaluated inside the swap, as the writer does: the expert terms are bound before it.
    with lora_relative_to_original_base(model):
        assert all(not deltas[k]().any() for k in keys.values())
    for name, module in wrappers.items():
        A0, B0, s0 = module._unsloth_initial_lora["default"]
        module.lora_A["default"].weight.data.add_(torch.randn_like(A0) * 0.01)
        module.lora_B["default"].weight.data.add_(torch.randn_like(B0) * 0.01)
        module.scaling["default"] = s0 * 1.5
        E = module.num_experts
        pattern = (
            "o r e, e r i -> e o i"
            if getattr(module, "_did_swap_in_out_features", False)
            else "o r e, e r i -> e i o"
        )

        def product(A, B):
            A, B = A.detach().double(), B.detach().double()
            return torch.einsum(
                pattern, B.reshape(B.shape[0], -1, E), A.reshape(E, -1, A.shape[-1])
            )

        expected = (
            product(module.lora_A["default"].weight, module.lora_B["default"].weight) * (s0 * 1.5)
            - product(A0, B0) * s0
        )
        bound = inkling2._inkling2_lora_deltas(model)[keys[name]]
        with lora_relative_to_original_base(model):
            got, sliced = bound().double(), bound([0]).double()
        assert expected.abs().max() > 1e-4
        assert torch.allclose(got, expected, atol = 1e-6, rtol = 0), name
        assert torch.allclose(sliced, expected[:1], atol = 1e-6, rtol = 0)


def test_float32_export_writes_float32_merge(tmp_path):
    # save_pretrained_merged(dtype = torch.float32) documents float32 safetensors with the merged delta unrounded;
    # the Inkling 2 writer must honour it (default stays bf16) and refuse dtypes it does not write.
    import copy

    from transformers import AutoModelForImageTextToText

    model = _export_setup(
        tmp_path, target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    )
    torch.manual_seed(4)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    reference = dict(copy.deepcopy(model).merge_and_unload().named_parameters())
    ink = _inkling2()
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "fp32"), dtype = torch.float32)
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "default"))
    fp32, default = _checkpoint(tmp_path / "fp32"), _checkpoint(tmp_path / "default")
    assert fp32.keys() == default.keys()
    assert all(v.dtype == torch.float32 for v in fp32.values() if v.is_floating_point())
    assert all(v.dtype == torch.bfloat16 for v in default.values() if v.is_floating_point())
    merged = dict(
        AutoModelForImageTextToText.from_pretrained(
            tmp_path / "fp32", dtype = torch.float32
        ).named_parameters()
    )
    assert merged.keys() == reference.keys()
    worst = max((merged[k] - reference[k].detach()).abs().max().item() for k in reference)
    rounding = max(
        (reference[k].detach().to(torch.bfloat16).float() - reference[k].detach())
        .abs()
        .max()
        .item()
        for k in reference
    )
    # Rounding the merge to bf16 (the old behaviour) would cost `rounding`; float32 matches the fp32 merge.
    assert rounding > 1e-4 and worst < 1e-6, (worst, rounding)
    with pytest.raises(NotImplementedError, match = "dtype"):
        ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "f16"), dtype = torch.float16)


def test_save_pretrained_merged_forwards_dtype_to_inkling2():
    source = (_ROOT / "unsloth" / "save.py").read_text(encoding = "utf-8")
    call = source[source.index("        save_inkling2_merged_16bit(\n") :]
    call = call[: call.index(")")]
    assert "dtype = dtype" in call


def test_merged_export_replaces_an_earlier_save(tmp_path):
    # transformers loads model.safetensors ahead of an index, so weights from an earlier unsharded save
    # left in the directory would silently shadow the new merged shards on reload.
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    torch.manual_seed(5)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    ink = _inkling2()
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "clean"))
    fresh = _checkpoint(tmp_path / "clean")

    stale = tmp_path / "stale"
    stale.mkdir()
    old = {k: torch.zeros_like(v) for k, v in fresh.items()}
    save_file(old, str(stale / "model.safetensors"), metadata = {"format": "pt"})
    save_file(old, str(stale / "model-00007-of-00009.safetensors"), metadata = {"format": "pt"})
    torch.save(old, stale / "pytorch_model.bin")
    (stale / "pytorch_model.bin.index.json").write_text('{"metadata": {}, "weight_map": {}}')
    (stale / "notes.txt").write_text("keep")
    ink.save_inkling2_merged_16bit(model, None, str(stale))

    assert not (stale / "model.safetensors").exists()
    assert not (stale / "model-00007-of-00009.safetensors").exists()
    assert not (stale / "pytorch_model.bin").exists()
    assert not (stale / "pytorch_model.bin.index.json").exists()
    assert (stale / "notes.txt").read_text() == "keep"
    reloaded = dict(AutoModelForImageTextToText.from_pretrained(stale).named_parameters())
    expected = dict(
        AutoModelForImageTextToText.from_pretrained(tmp_path / "clean").named_parameters()
    )
    assert reloaded.keys() == expected.keys()
    assert any(v.abs().max() > 0 for v in expected.values())
    assert all(torch.equal(reloaded[k], expected[k]) for k in expected)


def test_merged_export_removes_an_earlier_lora_save(tmp_path):
    # transformers auto-loads adapter_config.json found next to the weights, so a LoRA save left in
    # the directory would be applied a second time on top of the merged export.
    from transformers import AutoModelForImageTextToText

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    torch.manual_seed(6)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.1)
    ink = _inkling2()
    ink.save_inkling2_merged_16bit(model, None, str(tmp_path / "clean"))

    stale = tmp_path / "stale"
    model.save_pretrained(str(stale))
    assert (stale / "adapter_config.json").exists()
    assert (stale / "adapter_model.safetensors").exists()
    torch.save({}, stale / "adapter_model.bin")
    ink.save_inkling2_merged_16bit(model, None, str(stale))

    assert not (stale / "adapter_config.json").exists()
    assert not (stale / "adapter_model.safetensors").exists()
    assert not (stale / "adapter_model.bin").exists()
    loaded = AutoModelForImageTextToText.from_pretrained(stale)
    assert not getattr(loaded, "_hf_peft_config_loaded", False)
    assert not any("lora_" in n for n, _ in loaded.named_parameters())
    reloaded = dict(loaded.named_parameters())
    expected = dict(
        AutoModelForImageTextToText.from_pretrained(tmp_path / "clean").named_parameters()
    )
    assert reloaded.keys() == expected.keys()
    assert all(torch.equal(reloaded[k], expected[k]) for k in expected)


def _saved_bytes_and_grads(model, ids):
    model.zero_grad(set_to_none = True)
    saved = [0]

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(input_ids = ids, labels = ids, use_cache = False)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(out.loss), saved[0], grads


def test_loop_message_input_is_checkpointed_under_gradient_checkpointing(monkeypatch):
    """The loop message residual runs between the checkpointed layers: without its own checkpoint everything its
    fp32 attention saves stays on the GPU for the whole step (1.4 GB on Inkling-2-Mini at 1024 tokens)."""
    # The messages unfolded (an input of the next layer's checkpoint), as before folding: the residual's checkpoint.
    monkeypatch.setenv("UNSLOTH_INKLING2_FOLD_MESSAGES", "0")
    m = _inkling2()
    model = _tiny(loop = True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    ids = torch.randint(0, 250, (2, 16))
    loss0, saved0, grads0 = _saved_bytes_and_grads(model, ids)
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    assert m.checkpoint_inkling2_message_inputs(model) == 0  # idempotent
    loss1, saved1, grads1 = _saved_bytes_and_grads(model, ids)
    assert loss1 == loss0
    assert grads1.keys() == grads0.keys()
    for n in grads0:
        assert torch.equal(grads0[n], grads1[n]), n
    # 2 passes x 6 loop layers -> 6 message calls; each saved its fp32 norm, queries, keys and values before.
    assert saved1 < saved0
    # The opt-out restores the stock residual exactly.
    monkeypatch.setenv("UNSLOTH_INKLING2_MESSAGE_CHECKPOINT", "0")
    loss2, saved2, grads2 = _saved_bytes_and_grads(model, ids)
    assert loss2 == loss0 and saved2 == saved0
    for n in grads0:
        assert torch.equal(grads0[n], grads2[n]), n
    monkeypatch.delenv("UNSLOTH_INKLING2_MESSAGE_CHECKPOINT")
    # Without gradient checkpointing (or in eval) the wrapper is a pass-through.
    model.gradient_checkpointing_disable()
    _, saved_off, grads_off = _saved_bytes_and_grads(model, ids)
    for n in grads0:
        torch.testing.assert_close(grads_off[n], grads0[n])
    assert saved_off > saved0


def _fold_steps(
    model,
    ids,
    monkeypatch,
    fold,
    steps = 3,
):
    """``steps`` SGD steps: per step the loss, the bytes saved for backward and the gradients."""
    monkeypatch.setenv("UNSLOTH_INKLING2_FOLD_MESSAGES", "1" if fold else "0")
    torch.manual_seed(0)
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    out = []
    for _ in range(steps):
        out.append(_saved_bytes_and_grads(model, ids))
        optimizer.step()
    return out


@pytest.mark.parametrize("reentrant", [True, False])
def test_loop_messages_fold_into_the_consuming_layers_checkpoint(monkeypatch, reentrant):
    """Mini's loop messages (4 fp32 hidden-size vectors per token and loop layer) were an input of the next layer's
    checkpoint, so every later pass kept all of them until backward (36 MiB per loop layer at 1024 tokens). Folded,
    the layer's checkpoint computes them from the block states it reads anyway: same losses and gradients, bit for
    bit, over 3 optimizer steps, and none of the messages saved."""
    import copy

    m = _inkling2()
    base = _tiny(loop = True)
    base.train()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    assert m.checkpoint_inkling2_message_inputs(base) == 1
    folded = copy.deepcopy(base)
    ids = torch.randint(0, 250, (2, 16), generator = torch.Generator().manual_seed(0))
    stats = getattr(m, "FOLD_MESSAGES_STATS", {"folded": 0})
    want = _fold_steps(base, ids, monkeypatch, fold = False)
    before = stats["folded"]
    got = _fold_steps(folded, ids, monkeypatch, fold = True)
    hidden = base.config.text_config.hidden_size
    message_bytes = ids.numel() * 4 * hidden * 4  # q / k / v / mlp messages, fp32
    for (loss0, saved0, grads0), (loss1, saved1, grads1) in zip(want, got):
        assert loss1 == loss0
        assert grads1.keys() == grads0.keys()
        for n in grads0:
            assert torch.equal(grads0[n], grads1[n]), n
        # 1 later pass x 6 loop layers: none of their messages is saved any more.
        assert saved0 - saved1 >= 6 * message_bytes, (saved0, saved1)
    # 3 steps x 1 later pass x 6 loop layers took the folded checkpoint.
    assert stats["folded"] - before == 18
    # Off (the kill switch) keeps the messages as the layer's input: nothing folds.
    before = stats["folded"]
    _fold_steps(folded, ids, monkeypatch, fold = False, steps = 1)
    assert stats["folded"] == before


def test_loop_messages_fold_only_under_the_layers_checkpoint(monkeypatch):
    """Without checkpointing, in eval or without gradients the residual returns the messages as before; a layer that
    receives deferred messages outside its checkpoint computes them on first use."""
    m = _inkling2()
    model = _tiny(loop = True)
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    owner = model.model.language_model
    states = torch.randn(2, 5, 1, 32, requires_grad = True)
    partial = torch.randn(2, 5, 32, requires_grad = True)
    model.train()
    assert isinstance(owner.message_input(states, partial, 1), torch.Tensor)  # checkpointing off
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    deferred = owner.message_input(states, partial, 1)
    assert isinstance(deferred, m._DeferredMessages)
    assert isinstance(owner.layers[7]._gradient_checkpointing_func, m._FoldedMessagesCheckpoint)
    want = m._message_input_math(
        owner.message_input.query,
        m._message_norm(owner.message_input.norm),
        32**-0.5,
        states,
        partial,
        1,
    )
    assert torch.equal(torch.stack(deferred.unbind(-2), -2), want)
    with torch.no_grad():
        assert isinstance(owner.message_input(states, partial, 1), torch.Tensor)
    model.eval()
    assert isinstance(owner.message_input(states, partial, 1), torch.Tensor)
    model.train()
    monkeypatch.setenv("UNSLOTH_INKLING2_FOLD_MESSAGES", "0")
    assert isinstance(owner.message_input(states, partial, 1), torch.Tensor)
    monkeypatch.delenv("UNSLOTH_INKLING2_FOLD_MESSAGES")
    # Block swap wraps the layers' checkpoints itself.
    owner.layers._unsloth_block_swap = object()
    assert isinstance(owner.message_input(states, partial, 1), torch.Tensor)
    del owner.layers._unsloth_block_swap
    # A second call before the layer ran does not stack another folding checkpoint.
    func = owner.layers[7]._gradient_checkpointing_func
    owner.message_input(states, partial, 1)
    assert owner.layers[7]._gradient_checkpointing_func is func


@pytest.mark.parametrize("reentrant", [True, False])
def test_folding_leaves_the_layers_checkpoint_function_in_place(reentrant):
    """Routing replay wraps every layer's checkpoint function per forward unless it is already wrapped: a folding
    checkpoint left on the layer hid that, so the layer was recorded twice, with message addresses that differ between
    the forward and the recompute. Wrappers also read the layer call's keywords from the checkpointed function."""
    m = _inkling2()
    model = _tiny(loop = True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    layer = model.model.language_model.layers[7]
    inner, calls = layer._gradient_checkpointing_func, []

    def recording(function, *args, **kwargs):
        calls.append((set(function.keywords), all(isinstance(a, torch.Tensor) for a in args)))
        return inner(function, *args, **kwargs)

    layer._gradient_checkpointing_func = recording
    ids = torch.randint(0, 250, (2, 16), generator = torch.Generator().manual_seed(0))
    for _ in range(2):
        calls.clear()
        _saved_bytes_and_grads(model, ids)
        assert layer._gradient_checkpointing_func is recording
        (first, first_tensors), (later, later_tensors) = calls  # one call per pass
        assert first_tensors and later_tensors
        assert "attention_mask" in first and first <= later
    assert m.FOLD_MESSAGES_STATS["folded"] == 12


def test_message_input_checkpoint_skips_inkling2_small():
    m = _inkling2()
    assert m.checkpoint_inkling2_message_inputs(_tiny(loop = False)) == 0


def _message_grad(model, ids):
    # autograd.grad (not .backward) on the hidden states the loop message residual reads.
    out = model.model.language_model(input_ids = ids, use_cache = False).last_hidden_state
    params = [p for n, p in model.named_parameters() if "message_input.query" in n]
    return torch.autograd.grad(out.square().sum(), params)


def test_message_checkpoint_follows_the_models_reentrant_setting(monkeypatch):
    # transformers 5.24 checkpoints the layers non-reentrant by default, where autograd.grad works; a reentrant message
    # checkpoint inside that forward raised "torch.utils.checkpoint is incompatible with .grad()".
    monkeypatch.setenv("UNSLOTH_INKLING2_FOLD_MESSAGES", "0")
    m = _inkling2()
    model = _tiny(loop = True)
    model.train()
    ids = torch.randint(0, 250, (2, 16), generator = torch.Generator().manual_seed(0))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    want = _message_grad(model, ids)
    calls = []
    original = torch.utils.checkpoint.checkpoint

    def spy(*args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original(*args, **kwargs)

    import unittest.mock

    # The wrapper binds checkpoint when it is installed; the layers keep the one transformers bound at enable.
    with unittest.mock.patch("torch.utils.checkpoint.checkpoint", spy):
        assert m.checkpoint_inkling2_message_inputs(model) == 1
    got = _message_grad(model, ids)
    assert (
        calls.count(False) >= 6 and True not in calls
    ), calls  # the 6 message calls took the checkpoint
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    assert m._checkpoint_use_reentrant(model.model.language_model) is False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    assert m._checkpoint_use_reentrant(model.model.language_model) is True


def test_message_checkpoint_keeps_accelerate_offload_hook():
    # accelerate CPU offload keeps the residual's query on meta until the hook's pre_forward loads it: the checkpoint
    # path computed on meta. An offloaded module keeps its hooked forward.
    accelerate = pytest.importorskip("accelerate")
    m = _inkling2()
    model = _tiny(loop = True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    ids = torch.randint(0, 250, (2, 16), generator = torch.Generator().manual_seed(0))
    out = model(input_ids = ids, labels = ids, use_cache = False)
    message_input = model.model.language_model.message_input
    accelerate.cpu_offload(message_input, execution_device = "cpu")
    assert message_input.query.device.type == "meta"
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    got = model(input_ids = ids, labels = ids, use_cache = False)
    assert got.logits.device.type == "cpu"
    assert torch.equal(got.logits, out.logits)
    got.loss.backward()
    assert m._weights_offloaded(message_input)
    # Not offloaded: the checkpoint path engages.
    assert not m._weights_offloaded(_tiny(loop = True).model.language_model.message_input)


def _residual_grads(model, monkeypatch, enabled):
    monkeypatch.setenv("UNSLOTH_INKLING2_MESSAGE_CHECKPOINT", "1" if enabled else "0")
    monkeypatch.setenv(
        "UNSLOTH_INKLING2_FOLD_MESSAGES", "0"
    )  # the residual's own checkpoint, not the layer's
    owner = model.model.language_model
    hidden = owner.config.hidden_size
    gen = torch.Generator().manual_seed(1)
    states = torch.randn(1, 2, 3, hidden, generator = gen, requires_grad = True)
    partial = torch.randn(1, 2, hidden, generator = gen, requires_grad = True)
    query = owner.message_input.query
    out = owner.message_input(states, partial, 1)
    grads = torch.autograd.grad(out.square().sum(), (states, partial, query))
    return out.detach(), grads


def test_message_checkpoint_calls_the_residuals_norm_module(monkeypatch):
    # transformers calls `self.norm(stacked_states)`: a forward hook on that norm (or a replaced norm) must apply on the
    # checkpointed path too, on the original forward and on the recomputation. An inline RMSNorm skipped it.
    m = _inkling2()
    model = _tiny(loop = True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    owner = model.model.language_model
    with torch.no_grad():
        owner.message_input.query.normal_(generator = torch.Generator().manual_seed(2))
    calls = []

    def scale(_module, _args, output):
        calls.append(1)
        return output * 0.5

    owner.message_input.norm.register_forward_hook(scale)
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    want, want_grads = _residual_grads(model, monkeypatch, enabled = False)
    assert len(calls) == 1
    calls.clear()
    recomputed = []
    math = m._message_input_math
    monkeypatch.setattr(m, "_message_input_math", lambda *a: recomputed.append(1) or math(*a))
    got, got_grads = _residual_grads(model, monkeypatch, enabled = True)
    assert recomputed == [1, 1]  # the checkpoint path ran (forward + recompute)
    assert len(calls) == 2  # the norm hook fired on both
    assert torch.equal(got, want)
    for a, b in zip(got_grads, want_grads):
        assert torch.equal(a, b)


def test_message_checkpoint_inlines_only_the_stock_norm(monkeypatch):
    # The stock unweighted norm stays plain tensor ops in the recompute (a module call there gave run-to-run different
    # gradients on a model split over two GPUs); a hooked or replaced norm is called as a module.
    m = _inkling2()
    model = _tiny(loop = True)
    norm = model.model.language_model.message_input.norm
    # transformers 5.24 stores it as eps, later releases as variance_epsilon.
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", None)))
    assert m._message_norm(norm) == eps
    handle = norm.register_forward_hook(lambda *_: None)
    assert m._message_norm(norm) is norm
    handle.remove()
    monkeypatch.setattr(norm, "forward", lambda x: x)
    assert m._message_norm(norm) is norm
    monkeypatch.delattr(norm, "forward")
    assert m._message_norm(norm) == eps
    # The inlined eps and the module call give the same values bit for bit.
    x = torch.randn(2, 3, 4, 8, generator = torch.Generator().manual_seed(0))
    q = torch.randn(1, 3, 1, 8, generator = torch.Generator().manual_seed(1))
    args = (x[..., :3, :], x[..., 3, :], 0)
    assert torch.equal(
        m._message_input_math(q, eps, 8**-0.5, *args),
        m._message_input_math(q, norm, 8**-0.5, *args),
    )


def test_message_checkpoint_follows_a_deepcopy_and_pickles(monkeypatch):
    # The installed forward captured the original residual: a deepcopied model read the original's query.
    import copy
    import pickle
    import sys

    m = _inkling2()
    monkeypatch.setitem(sys.modules, m.__name__, m)
    model = _tiny(loop = True)
    model.train()
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    # Pickled before enabling gradient checkpointing: its input-grad hook is a local function that never pickles.
    pickled = pickle.loads(pickle.dumps(model))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    pickled.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    for clone in (copy.deepcopy(model), pickled):
        owner = clone.model.language_model
        assert owner.message_input.forward._module() is owner.message_input
        assert owner.message_input.forward._owner() is owner
        with torch.no_grad():
            owner.message_input.query.normal_(generator = torch.Generator().manual_seed(3))
        want, want_grads = _residual_grads(clone, monkeypatch, enabled = False)
        got, got_grads = _residual_grads(clone, monkeypatch, enabled = True)
        assert torch.equal(got, want)
        for a, b in zip(got_grads, want_grads):
            assert torch.equal(a, b)
        original, _ = _residual_grads(model, monkeypatch, enabled = True)
        assert not torch.equal(got, original)


@pytest.mark.parametrize("public", [True, False])
def test_private_push_refuses_an_existing_public_repo(tmp_path, monkeypatch, public):
    # create_repo(private = True) leaves an existing public repo public, so the merged Inkling 2 upload must refuse
    # before merging or uploading anything, as the staged Hub export does.
    import types
    import unittest.mock

    import huggingface_hub

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    api = unittest.mock.MagicMock()
    api.create_repo.return_value = types.SimpleNamespace(repo_id = "someone/inkling-merged")
    api.repo_info.return_value = types.SimpleNamespace(private = not public)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: api)
    save = lambda: _inkling2().save_inkling2_merged_16bit(
        model, None, "inkling-merged", push_to_hub = True, token = "hf_x", private = True
    )
    if public:
        with pytest.raises(RuntimeError, match = "already exists and is public"):
            save()
        api.upload_folder.assert_not_called()
    else:
        save()
        api.upload_folder.assert_called_once()
        assert api.upload_folder.call_args.kwargs["repo_id"] == "someone/inkling-merged"


def test_push_deletes_stale_remote_weights(tmp_path, monkeypatch):
    # upload_folder only adds files: an older model.safetensors or LoRA adapter already on the Hub would shadow the
    # merged shards on reload, so the push must delete them in the same commit and keep everything else.
    import types
    import unittest.mock

    import huggingface_hub

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    api = unittest.mock.MagicMock()
    api.create_repo.return_value = types.SimpleNamespace(repo_id = "someone/inkling-merged")
    api.list_repo_files.return_value = [
        ".gitattributes",
        "README.md",
        "model.safetensors",
        "model-00001-of-00001.safetensors",
        "model-00002-of-00003.safetensors",
        "pytorch_model.bin",
        "adapter_config.json",
        "adapter_model.safetensors",
        "sub/model.safetensors",
        "hf_quant_config.json",
    ]
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: api)
    _inkling2().save_inkling2_merged_16bit(
        model, None, "inkling-merged", push_to_hub = True, token = "hf_x"
    )
    api.upload_folder.assert_called_once()
    kwargs = api.upload_folder.call_args.kwargs
    assert kwargs["repo_id"] == "someone/inkling-merged"
    assert sorted(kwargs.get("delete_patterns") or []) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "hf_quant_config.json",
        "model-00002-of-00003.safetensors",
        "model.safetensors",
        "pytorch_model.bin",
    ]


def test_a_failed_push_leaves_no_merge_beside_a_temp_folder_in_ram(tmp_path, monkeypatch):
    import gc
    import os
    import types
    import unittest.mock

    import huggingface_hub

    import unsloth.save

    model = _export_setup(tmp_path, target_parameters = ["mlp.experts.gate_up_proj"])
    disk = tmp_path / "disk"
    disk.mkdir()
    monkeypatch.setattr(unsloth.save, "_temporary_merge_parent", lambda: str(disk))
    seen = []

    def upload(folder_path, **kwargs):
        seen.append(folder_path)
        assert os.path.isfile(os.path.join(folder_path, "config.json"))
        raise OSError("upload failed")

    api = unittest.mock.MagicMock()
    api.create_repo.return_value = types.SimpleNamespace(repo_id = "someone/inkling-merged")
    api.upload_folder = upload
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: api)
    with pytest.raises(OSError, match = "upload failed"):
        _inkling2().save_inkling2_merged_16bit(
            model, None, "inkling-merged", push_to_hub = True, token = "hf_x"
        )
    gc.collect()
    assert os.path.dirname(seen[0]) == str(disk)
    assert os.listdir(disk) == []
