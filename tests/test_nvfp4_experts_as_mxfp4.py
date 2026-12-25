# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import json
import os
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.core_model_loading")

if not (hasattr(torch, "float8_e8m0fnu") and hasattr(torch, "float8_e4m3fn")):
    pytest.skip("needs FP8 dtypes", allow_module_level = True)

from safetensors.torch import load_file, save_file  # noqa: E402
from unsloth.models import nvfp4_experts_as_mxfp4 as nv  # noqa: E402

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1 = torch.cat([E2M1, -E2M1])
QUANT = dict(
    quant_method = "fp8",
    activation_scheme = "dynamic",
    weight_block_size = [32, 32],
    scale_fmt = "ue8m0",
    expert_dtype = "fp4",
)


def _values(codes, scale):
    b = codes.view(torch.uint8).long()
    wide = E2M1[torch.stack([b & 15, b >> 4], -1).flatten(-2)]
    return wide * scale.float().repeat_interleave(32, -1)


def _mxfp4(rows, columns, gen):
    codes = torch.randint(0, 256, (rows, columns // 2), generator = gen, dtype = torch.uint8)
    power = torch.randint(-21, -6, (rows, columns // 32), generator = gen).float()
    return codes.view(torch.int8), torch.exp2(power).to(torch.float8_e8m0fnu)


def _as_nvidia(original):
    out = {}
    for name, t in original.items():
        if ".ffn.experts." in name and not name.startswith("mtp."):
            base, leaf = name.rsplit(".", 1)
            if leaf == "weight":
                out[name] = t.view(torch.uint8).clone()
            else:
                out[base + ".weight_scale_2"] = torch.tensor(2.0**-13)
                fine = t.float().repeat_interleave(2, -1) * 2.0**13
                out[base + ".weight_scale"] = fine.to(torch.float8_e4m3fn)
                out[base + ".input_scale"] = torch.tensor(0.25)
        elif name.endswith("engram.embed.weight") and t.dtype == torch.float8_e4m3fn:
            code = (t.float().unsqueeze(-1) == E2M1).int().argmax(-1).to(torch.uint8)
            out[name] = code[:, 0::2] | (code[:, 1::2] << 4)
        else:
            out[name] = t
    return out


def test_every_scale_and_code_survives():
    gen = torch.Generator().manual_seed(0)
    codes, scale = _mxfp4(48, 96, gen)
    original = {
        "layers.0.ffn.experts.3.w1.weight": codes,
        "layers.0.ffn.experts.3.w1.scale": scale,
        "layers.0.ffn.gate.weight": torch.ones(2),
    }
    stored = _as_nvidia(original)
    shown = nv.as_mxfp4_experts(stored)
    assert set(shown) == set(original)
    weight, scales = (shown[f"layers.0.ffn.experts.3.w1.{k}"] for k in ("weight", "scale"))
    assert (weight.get_dtype(), weight.get_shape()) == ("I8", [48, 48])
    assert (scales.get_dtype(), scales.get_shape()) == ("F8_E8M0", [48, 3])
    assert torch.equal(weight[...], codes)
    assert torch.equal(scales[...].view(torch.uint8), scale.view(torch.uint8))
    assert torch.equal(scales[2:5].view(torch.uint8), scale[2:5].view(torch.uint8))
    assert original.keys() != stored.keys() and nv.as_mxfp4_experts(original) is original


@pytest.mark.parametrize("fault", ["not a power of two", "two halves differ"])
def test_scales_that_mxfp4_cannot_hold_stop_the_load(fault):
    scale = torch.ones(4, 6)
    scale[1, 2:4] = 1.5 if fault == "not a power of two" else torch.tensor([1.0, 2.0])
    shown = nv.as_mxfp4_experts(
        {
            "layers.0.ffn.experts.0.w2.weight": torch.zeros(4, 48, dtype = torch.uint8),
            "layers.0.ffn.experts.0.w2.weight_scale": scale.to(torch.float8_e4m3fn),
            "layers.0.ffn.experts.0.w2.weight_scale_2": torch.tensor(1.0),
        }
    )
    with pytest.raises(RuntimeError, match = "experts.0.w2.*do not fit MXFP4"):
        shown["layers.0.ffn.experts.0.w2.scale"][...]


def test_a_zero_scale_stays_zero():
    name = "layers.0.ffn.experts.0.w2"
    stored = {
        name + ".weight": torch.full((1, 32), 0x77, dtype = torch.uint8),
        name + ".weight_scale": torch.tensor([[0.0, 0.0, 1.0, 1.0]]).to(torch.float8_e4m3fn),
        name + ".weight_scale_2": torch.tensor(2.0**-13),
    }
    shown = nv.as_mxfp4_experts(stored)
    values = _values(shown[name + ".weight"][...], shown[name + ".scale"][...])
    assert values[0, :32].abs().max() < 1e-17
    assert torch.equal(values[0, 32:], torch.full((32,), 6 * 2.0**-13))


def test_scales_convert_on_a_torch_without_e8m0(monkeypatch):
    from unsloth.models.deepseek_v41 import convert

    codes, scale = _mxfp4(8, 64, torch.Generator().manual_seed(0))
    name = "layers.0.ffn.experts.0.w1"
    stored = _as_nvidia({name + ".weight": codes, name + ".scale": scale})
    want, want_bytes = _values(codes, scale), scale.view(torch.uint8).clone()
    monkeypatch.delattr(torch, "float8_e8m0fnu")
    shown = nv.as_mxfp4_experts(stored)
    got = shown[name + ".weight"][...], shown[name + ".scale"][...]
    assert torch.equal(convert._dequant_fp4(*got).float(), want.to(torch.bfloat16).float())
    assert torch.equal(convert._pack_fp4(*got)[1], want_bytes)


def test_a_copy_that_older_versions_converted_wrongly_is_converted_again(tmp_path, monkeypatch):
    from unsloth.models.deepseek_v41 import convert

    monkeypatch.setenv("UNSLOTH_DSV41_CONVERTED_DIR", str(tmp_path / "converted"))
    codes, scale = _mxfp4(4, 64, torch.Generator().manual_seed(0))
    original = {}
    for which in ("w1", "w2", "w3"):
        original[f"layers.0.ffn.experts.0.{which}.weight"] = codes
        original[f"layers.0.ffn.experts.0.{which}.scale"] = scale
    src = tmp_path / "nvidia"
    src.mkdir()
    save_file(_as_nvidia(original), str(src / "model.safetensors"))
    (src / "config.json").write_text("{}")
    stale = convert._target_dir(str(src))
    os.makedirs(stale)
    open(os.path.join(stale, ".unsloth_converted"), "w").close()
    assert convert.convert_released_checkpoint(str(src)) == stale
    shard = os.path.join(stale, "model-00000.safetensors")
    down = load_file(shard)["model.layers.0.mlp.experts.down_blocks"]
    assert torch.equal(down.flatten(), codes.view(torch.uint8).flatten())
    written = os.stat(shard).st_mtime_ns
    assert convert.convert_released_checkpoint(str(src)) == stale
    assert os.stat(shard).st_mtime_ns == written


def test_fp4_rows_of_the_ngram_table_become_equal_fp8_rows():
    codes = torch.arange(256, dtype = torch.uint8).view(8, 32)
    b = codes.long()
    want = E2M1[torch.stack([b & 15, b >> 4], -1).flatten(-2)]
    got = nv._e4m3_rows(codes)
    assert torch.equal(got.float(), want) and torch.equal(
        torch.signbit(got.float()), torch.signbit(want)
    )


def _write(folder, config, tensors):
    os.makedirs(folder)
    config.save_pretrained(folder)
    path = os.path.join(folder, "config.json")
    with open(path) as f:
        saved = json.load(f)
    saved["quantization_config"] = QUANT
    with open(path, "w") as f:
        json.dump(saved, f)
    save_file(tensors, os.path.join(folder, "model.safetensors"), metadata = {"format": "pt"})
    return str(folder)


def _with_fp4_experts(tensors, pattern):
    gen = torch.Generator().manual_seed(1)
    out = {}
    for name, t in tensors.items():
        if re.match(pattern, name):
            out[name], out[name[: -len("weight")] + "scale"] = _mxfp4(*t.shape, gen)
        else:
            out[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
    return out


def _params(model):
    out = {}
    for name, p in model.state_dict().items():
        out[name] = p.view(torch.uint8) if p.dtype == torch.float8_e8m0fnu else p.detach().clone()
    return out


def _v4_original():
    v4 = pytest.importorskip("transformers.models.deepseek_v4")
    from transformers import DeepseekV4Config, FineGrainedFP8Config
    import inspect

    if "expert_dtype" not in inspect.signature(FineGrainedFP8Config.__init__).parameters:
        pytest.skip("this transformers has no FP4 experts")
    config = DeepseekV4Config(
        vocab_size = 64,
        hidden_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        head_dim = 32,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        max_position_embeddings = 128,
    )
    torch.manual_seed(0)
    model = v4.modeling_deepseek_v4.DeepseekV4ForCausalLM(config)
    return config, type(model), model


def _load_v4(cls, folder):
    nv.install_nvfp4_experts_as_mxfp4()
    return cls.from_pretrained(folder, dtype = torch.bfloat16, output_loading_info = True)


@pytest.mark.parametrize("card", ["without FP8", "with FP8"])
def test_deepseek_v4_loads_the_same_model(tmp_path, monkeypatch, card):
    if card == "with FP8":  # nothing is computed, so the hardware check can be skipped
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
        monkeypatch.setattr(FineGrainedFP8HfQuantizer, "validate_environment", lambda *a, **k: None)
    config, cls, model = _v4_original()
    model.save_pretrained(tmp_path / "plain")
    plain = load_file(tmp_path / "plain" / "model.safetensors")
    plain = {k.removeprefix("model."): t for k, t in plain.items()}  # as in the released files
    pattern = r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight$"
    assert any(re.match(pattern, k) for k in plain), sorted(plain)[:40]
    original = _with_fp4_experts(plain, pattern)
    first, info = _load_v4(cls, _write(tmp_path / "original", config, original))
    second, got_info = _load_v4(cls, _write(tmp_path / "nvidia", config, _as_nvidia(original)))
    assert got_info["missing_keys"] == info["missing_keys"]
    assert not [k for k in info["missing_keys"] if "experts" in k and "shared" not in k]
    want, got = _params(first), _params(second)
    assert want.keys() == got.keys()
    experts = [k for k in want if ".mlp.experts." in k]
    assert len(experts) == (12 if card == "with FP8" else 6)
    assert all(torch.equal(want[k], got[k]) for k in want if k not in info["missing_keys"])
    stack = got["model.layers.1.mlp.experts.down_proj"][2]
    base = "layers.1.ffn.experts.2.w2."
    if card == "with FP8":
        assert stack.dtype == torch.int8 and torch.equal(stack, original[base + "weight"])
    else:
        expected = _values(original[base + "weight"], original[base + "scale"])
        assert torch.equal(stack.float(), expected.to(torch.bfloat16).float())


@pytest.mark.parametrize("route", ["direct", "converted"])
@pytest.mark.parametrize("table", ["file", "parameter"])
def test_deepseek_v41_loads_the_same_model(tmp_path, monkeypatch, route, table):
    monkeypatch.syspath_prepend(os.path.dirname(__file__))
    from test_deepseek_v41_native import _released_state_dict, _tiny_model, dsv41, needs_native
    from unsloth.models.deepseek_v41 import convert

    if needs_native.args[0]:
        pytest.skip(needs_native.kwargs["reason"])
    monkeypatch.delenv("UNSLOTH_DSV41_CONVERT", raising = False)
    if route == "direct" and convert.released_needs_conversion():
        pytest.skip("this transformers cannot load the released layout")
    if route == "converted":
        monkeypatch.setenv("UNSLOTH_DSV41_CONVERT", "1")
        monkeypatch.setenv("UNSLOTH_DSV41_CONVERTED_DIR", str(tmp_path / "converted"))
    model = _tiny_model()
    tensors = _released_state_dict(model)
    if table == "parameter":
        monkeypatch.setenv("UNSLOTH_DSV41_FROZEN_ENGRAM", "0")
    else:
        store = pytest.importorskip("unsloth_zoo.frozen_table_store")
        if route == "direct" and not hasattr(store, "make_fp4_block_decode"):
            pytest.skip("this unsloth_zoo reads no FP4 table rows")
    original = _with_fp4_experts(tensors, r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight$")
    gen = torch.Generator().manual_seed(2)
    for name in [k for k in original if k.endswith("engram.embed.weight")]:
        rows, columns = original[name].shape
        codes, scale = _mxfp4(rows, columns, gen)
        b = codes.view(torch.uint8).long()
        original[name] = E2M1[torch.stack([b & 15, b >> 4], -1).flatten(-2)].to(torch.float8_e4m3fn)
        original[name[: -len("weight")] + "scale"] = scale
    config = model.config
    ids = torch.randint(0, 512, (2, 24), generator = gen)

    def load(folder):
        m = dsv41.DeepseekV41ForCausalLM.from_pretrained(folder, dtype = torch.float32).eval()
        m.bind_token_map([i % 97 for i in range(512)])
        with torch.no_grad():
            return _params(m), m(input_ids = ids).logits

    want, want_logits = load(_write(tmp_path / "original", config, original))
    got, got_logits = load(_write(tmp_path / "nvidia", config, _as_nvidia(original)))
    assert want.keys() == got.keys()
    assert all(torch.equal(want[k], got[k]) for k in want)
    assert torch.equal(got_logits, want_logits)
