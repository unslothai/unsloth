# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""A Gemma 4 26B-A4B NVFP4 checkpoint loads: clipped vision layers, per-layer heads, a KV cache scheme, 128 experts
stored one by one that no transformers converter fuses."""

import json
import os
import re
import sys

import pytest
import torch

pytest.importorskip("compressed_tensors")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import (  # noqa: E402
    _FP4,
    _FP8_ACT,
    _FP8_W,
    dequant_nvfp4_reference,
    fp8_channel_tensors,
    nvfp4_tensors,
)

from unsloth.import_fixes import fix_compressed_tensors_model_setup  # noqa: E402

_LANGUAGE = "model.language_model.layers."


def _config(kind):
    try:
        from transformers import Gemma4Config
    except ImportError:
        pytest.skip("this transformers has no gemma4")
    text = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 2,
        layer_types = ["sliding_attention", "full_attention"],
        enable_moe_block = True,
        num_experts = 4,
        top_k_experts = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_global_key_value_heads = 1,
        head_dim = 16,
        global_head_dim = 32,
        attention_k_eq_v = True,
        hidden_size_per_layer_input = 0,
        num_kv_shared_layers = 0,
        tie_word_embeddings = True,
        sliding_window = 8,
        rope_parameters = {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    if kind == "e2b":
        text.update(
            enable_moe_block = False,
            attention_k_eq_v = False,
            num_global_key_value_heads = None,
            hidden_size_per_layer_input = 16,
            vocab_size_per_layer_input = 128,
        )
    vision = dict(
        num_hidden_layers = 1,
        hidden_size = 32,
        intermediate_size = 32,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        use_clipped_linears = True,
    )
    return Gemma4Config(
        text_config = text,
        vision_config = vision,
        audio_config = None,
        tie_word_embeddings = True,
    )


@pytest.fixture(scope = "module")
def checkpoint(tmp_path_factory):
    return _checkpoint(tmp_path_factory.mktemp("gemma4_26b_nvfp4"), "26b")


@pytest.fixture(scope = "module")
def e2b_checkpoint(tmp_path_factory):
    return _checkpoint(tmp_path_factory.mktemp("gemma4_e2b_nvfp4"), "e2b")


def _packed_int8(weight):
    """`pack-quantized` with 8 bits and one scale per row: four codes in an int32, the lowest first."""
    scale = (weight.abs().amax(1, keepdim = True) / 127.5).clamp(min = 1e-8)  # the padding row is zero
    codes = (weight / scale).round().clamp(-128, 127)
    packed = (codes + 128).to(torch.uint8).contiguous().view(torch.int32)
    return packed, scale, codes * scale


def _checkpoint(folder, kind):
    """As the released repositories: FP8 attention, NVFP4 MLPs and experts, a packed int8 per-layer embedding (E2B),
    FP8 cache scales; the vision tower plain. Returns the folder and the decoded weights to compare."""
    gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    from safetensors.torch import save_file

    config = _config(kind)
    torch.manual_seed(0)
    model = gemma4.Gemma4ForConditionalGeneration(config).float()
    tensors, experts = {}, {}

    def nvfp4(name, weight):
        parts = nvfp4_tensors(weight)
        keys = ("weight_packed", "weight_scale", "weight_global_scale")
        tensors.update({f"{name}.{key}": part for key, part in zip(keys, parts)})
        tensors[f"{name}.input_global_scale"] = torch.ones(1)
        return dequant_nvfp4_reference(*parts, dtype = torch.float32)

    for name, value in model.state_dict().items():
        stem = name[: -len(".weight")] if name.endswith(".weight") else name
        if name.startswith("lm_head"):
            continue
        if name.startswith(_LANGUAGE) and stem.endswith("experts.gate_up_proj"):
            gate_up = []
            for e, stack in enumerate(value):
                halves = zip(("gate_proj", "up_proj"), stack.chunk(2))
                prefix = stem[: -len("gate_up_proj")]
                gate_up.append(torch.cat([nvfp4(f"{prefix}{e}.{p}", w) for p, w in halves]))
            experts[name] = torch.stack(gate_up)
        elif name.startswith(_LANGUAGE) and stem.endswith("experts.down_proj"):
            prefix = stem[: -len("down_proj")]
            experts[name] = torch.stack(
                [nvfp4(f"{prefix}{e}.down_proj", w) for e, w in enumerate(value)]
            )
        elif stem.endswith("embed_tokens_per_layer"):
            packed, scale, experts[name] = _packed_int8(value)
            tensors[f"{stem}.weight_packed"], tensors[f"{stem}.weight_scale"] = packed, scale
            tensors[f"{stem}.weight_shape"] = torch.tensor(value.shape)
        elif name.startswith(_LANGUAGE) and ".0.mlp." in name:
            nvfp4(stem, value)
        elif name.startswith(_LANGUAGE) and stem.endswith("_proj"):
            tensors[f"{stem}.weight"], tensors[f"{stem}.weight_scale"] = fp8_channel_tensors(value)
        else:
            tensors[name] = value.contiguous().clone()
    for i in range(config.text_config.num_hidden_layers):
        for scale in ("k_scale", "v_scale"):
            tensors[f"{_LANGUAGE}{i}.self_attn.{scale}"] = torch.full((1,), 0.02).bfloat16()
    save_file(tensors, folder / "model.safetensors", metadata = {"format": "pt"})
    saved = config.to_dict()
    saved["architectures"] = ["Gemma4ForConditionalGeneration"]
    saved["torch_dtype"] = "float32"
    saved["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "input_activations": _FP8_ACT,
                "output_activations": None,
                # Layer 1's MLP also matches the NVFP4 group, as in the E2B, E4B and 31B files.
                "targets": [
                    r"re:.*self_attn\.(q|k|v|o)_proj$",
                    r"re:.*layers\.(1)\.mlp\.(gate|up|down)_proj$",
                ],
                "weights": _FP8_W,
            },
            "group_1": {
                "format": "nvfp4-pack-quantized",
                "input_activations": dict(_FP4, dynamic = "local", observer = "static_minmax"),
                "output_activations": None,
                "targets": [
                    r"re:.*\.experts\.\d+\.(gate|up|down)_proj$",
                    r"re:.*language_model.*\.mlp\.(gate|up|down)_proj$",
                ],
                "weights": dict(_FP4, observer = "memoryless_minmax"),
            },
        },
        "format": "mixed-precision",
        "ignore": ["lm_head"]
        + [
            name
            for name, module in model.named_modules()
            if "vision" in name and isinstance(module, torch.nn.Linear)
        ],
        "kv_cache_scheme": dict(
            _FP8_ACT, dynamic = False, observer = "static_minmax", strategy = "tensor"
        ),
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    if kind == "e2b":
        saved["quantization_config"]["config_groups"]["group_2"] = {
            "format": "pack-quantized",
            "targets": ["re:.*embed_tokens_per_layer$"],
            "weights": {"num_bits": 8, "type": "int", "strategy": "channel", "symmetric": True},
        }
    (folder / "config.json").write_text(json.dumps(saved))
    return folder, experts


@pytest.fixture
def packed_experts(monkeypatch):
    from unsloth.models.packed_expert_loader import install_packed_expert_loading
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS", "0")
    if not install_packed_expert_loading():
        pytest.skip("this transformers loads no packed experts")


def _load(folder):
    from transformers import AutoModelForImageTextToText
    fix_compressed_tensors_model_setup()
    return AutoModelForImageTextToText.from_pretrained(
        folder, dtype = torch.float32, output_loading_info = True
    )


def test_gemma4_nvfp4_loads_with_the_experts_of_the_file(checkpoint, packed_experts):
    folder, experts = checkpoint
    model, info = _load(folder)
    assert not info["missing_keys"], sorted(info["missing_keys"])[:5]
    assert not info["unexpected_keys"], sorted(info["unexpected_keys"])[:5]
    state = dict(model.named_parameters())
    for name, want in experts.items():  # the library decodes to bf16, Unsloth exactly
        assert torch.allclose(state[name].float(), want.float(), rtol = 4e-3, atol = 1e-6), name


@pytest.mark.parametrize("kind", ["checkpoint", "e2b_checkpoint"])
def test_every_tensor_of_the_file_has_a_place_but_the_cache_scales(kind, request, packed_experts):
    """By name and shape, with layers that match two groups; the cache scales are dropped by name, nothing else is."""
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText

    folder, _ = request.getfixturevalue(kind)
    fix_compressed_tensors_model_setup()
    model, info = AutoModelForImageTextToText.from_pretrained(
        folder, dtype = torch.float32, output_loading_info = True, ignore_mismatched_sizes = True
    )
    problems = {k: sorted(map(str, v))[:5] for k, v in info.items() if v}
    assert not problems, problems
    with safe_open(folder / "model.safetensors", "pt") as file:
        names = set(file.keys())
    patterns = model._keys_to_ignore_on_load_unexpected or ()
    dropped = {name for name in names if any(re.search(p, name) for p in patterns)}
    # Unsloth fills the experts itself: test_gemma4_nvfp4_loads_with_the_experts_of_the_file compares their values.
    dropped = {name for name in dropped if ".experts." not in name}
    cache = {name for name in names if name.endswith((".k_scale", ".v_scale"))}
    assert dropped == cache and len(cache) == 4


def test_a_packed_embedding_keeps_its_scale(e2b_checkpoint):
    """Gemma 4 E2B / E4B: weight init read a `weight` the packed embedding does not have, and the load stopped."""
    from unsloth.models.loader_utils import _decompress_like_a_full_load

    folder, decoded = e2b_checkpoint
    model, info = _load(folder)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    table = model.model.language_model.embed_tokens_per_layer
    assert "embed_scale" in table._buffers and "embed_scale" not in model.state_dict()
    assert table.embed_scale.item() == table.scalar_embed_scale == 4.0
    _decompress_like_a_full_load(table)
    want = decoded["model.language_model.embed_tokens_per_layer.weight"]
    assert torch.allclose(table.weight.float(), want, atol = 1e-3 * want.abs().max().item())
    ids = torch.arange(8).view(1, 8)
    assert torch.allclose(table(ids).float(), 4 * table.weight[ids].float())


def test_a_packed_embedding_is_decoded_a_few_rows_at_a_time(e2b_checkpoint, monkeypatch):
    """E4B's table takes 10.5 GiB in float32: decoded in one piece it did not fit a 16 GB card."""
    from unsloth.models import loader_utils

    folder, _ = e2b_checkpoint
    tables = [_load(folder)[0].model.language_model.embed_tokens_per_layer for _ in range(2)]
    rows, columns = (int(n) for n in tables[0].weight_shape)
    monkeypatch.setattr(loader_utils, "_EMBEDDING_DECODE_VALUES", 10 * columns)
    largest, to = [0], torch.Tensor.to

    def counted(self, *args, **kwargs):
        out = to(self, *args, **kwargs)
        if out.dtype == torch.float32:
            largest[0] = max(largest[0], out.numel())
        return out

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", counted)
        ours = loader_utils._decode_packed_int8_embedding(tables[0])
    assert 0 < largest[0] <= 10 * columns < rows * columns
    decoded = pytest.importorskip("compressed_tensors.compressors")
    decoded.decompress_module(tables[1])
    assert ours.dtype == tables[1].weight.dtype and ours.shape == (rows, columns)
    assert torch.allclose(ours.float(), tables[1].weight.float(), rtol = 2**-7, atol = 0)


def test_the_route_without_kernels_decodes_the_embedding_the_same_way(e2b_checkpoint, monkeypatch):
    from unsloth.models import loader_utils

    folder, decoded = e2b_checkpoint
    model, _ = _load(folder)
    calls, decode = [], loader_utils._decode_packed_int8_embedding
    monkeypatch.setattr(
        loader_utils, "_decode_packed_int8_embedding", lambda m: calls.append(m) or decode(m)
    )
    assert loader_utils._decompress_compressed_tensors_model(model)
    table = model.model.language_model.embed_tokens_per_layer
    assert calls == [table] and table.embed_scale.item() == 4.0
    want = decoded["model.language_model.embed_tokens_per_layer.weight"]
    assert torch.allclose(table.weight.float(), want, atol = 1e-3 * want.abs().max().item())


def test_a_table_without_room_is_named_with_its_size(e2b_checkpoint, monkeypatch):
    """The load stops there: decoding every other layer instead took 3.5 GiB more and failed again."""
    from unsloth.models import loader_utils

    model, _ = _load(e2b_checkpoint[0])
    loader_utils._tag_compressed_tensors_modules(model)
    others = []
    monkeypatch.setattr(
        model.hf_quantizer.compressor, "decompress_model", lambda *a, **k: others.append(a)
    )

    def full(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(torch, "empty", full)
    with pytest.raises(
        torch.cuda.OutOfMemoryError, match = r"embed_tokens_per_layer` needs 0\.00 GiB"
    ):
        loader_utils._decompress_compressed_tensors_model(model)
    assert not others


def test_running_out_of_memory_stops_the_load(e2b_checkpoint, monkeypatch):
    from unsloth.models import loader_utils

    model, _ = _load(e2b_checkpoint[0])

    def full(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(model.hf_quantizer.compressor, "decompress_model", full)
    with pytest.raises(torch.cuda.OutOfMemoryError, match = "decode the quantized layers"):
        loader_utils._decompress_compressed_tensors_model(model)


def test_a_layer_of_two_groups_loads_in_the_format_of_the_file(checkpoint, packed_experts, capfd):
    folder, _ = checkpoint
    model, _ = _load(folder)
    layers = model.model.language_model.layers
    formats = [
        {str(getattr(leaf.quantization_scheme.format, "value", leaf.quantization_scheme.format))}
        for layer in layers
        for leaf in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    ]
    assert formats == [{"nvfp4-pack-quantized"}] * 3 + [{"float-quantized"}] * 3
    assert "Could not match" not in "".join(capfd.readouterr())
    assert layers[1].mlp.up_proj.weight.dtype == torch.float8_e4m3fn


def test_the_cache_scheme_leaves_gemma4_but_not_its_config(checkpoint, packed_experts):
    folder, _ = checkpoint
    model, _ = _load(folder)
    attention = model.model.language_model.layers[0].self_attn
    assert not attention._forward_pre_hooks
    assert getattr(attention, "quantization_scheme", None) is None
    # The config still says what the file holds: exports and other engines read it.
    assert model.config.quantization_config.quantization_config.kv_cache_scheme is not None


def test_other_models_keep_the_cache_scheme(checkpoint):
    from compressed_tensors.quantization import QuantizationConfig
    from transformers import LlamaConfig
    from unsloth.import_fixes import _ct_config_for_unsloth

    folder, _ = checkpoint
    quant = json.loads((folder / "config.json").read_text())["quantization_config"]
    config = QuantizationConfig.model_validate(quant)
    model = torch.nn.Module()
    model.config = LlamaConfig()
    assert _ct_config_for_unsloth(model, config) is config


def test_ignored_layers_are_found_after_a_rename():
    """Gemma 3 FP8 files ignore `vision_tower.vision_model.encoder...`; transformers 5.27 has no `vision_model`."""
    from compressed_tensors.quantization import QuantizationConfig, apply_quantization_config
    from unsloth.import_fixes import _ct_config_for_unsloth

    def model():
        root = torch.nn.Module()
        for tower in ("vision_tower", "language_model"):
            root.add_module(tower, torch.nn.Module())
            root.get_submodule(tower).encoder = torch.nn.ModuleList([torch.nn.Linear(8, 8)])
        return root

    config = QuantizationConfig.model_validate(
        {
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": _FP8_W}},
            "format": "float-quantized",
            "ignore": ["lm_head", "vision_tower.vision_model.encoder.0"],
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
        }
    )
    for ours in (False, True):
        root = model()
        apply_quantization_config(root, _ct_config_for_unsloth(root, config) if ours else config)
        assert hasattr(root.language_model.encoder[0], "quantization_scheme")
        assert hasattr(root.vision_tower.encoder[0], "quantization_scheme") is not ours


_FP8_GROUP = {"targets": ["Linear"], "weights": _FP8_W, "format": "float-quantized"}
_NVFP4_GROUP = {"targets": [r"re:.*mlp\..*"], "weights": _FP4, "format": "nvfp4-pack-quantized"}


def _tree(*names):
    root = torch.nn.Module()
    for name in names:
        *parents, leaf = name.split(".")
        module = root
        for part in parents:
            if part not in module._modules:
                module.add_module(part, torch.nn.Module())
            module = module._modules[part]
        module.add_module(leaf, torch.nn.Linear(16, 16, bias = False))
    return root


def _setup_config(groups, ignore = ()):
    from compressed_tensors.quantization import QuantizationConfig
    return QuantizationConfig.model_validate(
        {
            "config_groups": groups,
            "format": "mixed-precision",
            "ignore": list(ignore),
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
        }
    )


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
@pytest.mark.parametrize("stored", ["nvfp4", "fp8", "no file"])
def test_the_file_decides_the_group_only_where_it_disagrees(tmp_path, stored, prefix):
    """`Linear` beside a pattern: compressed-tensors takes the pattern, whichever group comes first."""
    from compressed_tensors.quantization import apply_quantization_config
    from safetensors.torch import save_file
    from unsloth.import_fixes import _ct_config_for_unsloth

    attention, mlp = "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj"
    stem = prefix + mlp.removeprefix("model.")
    if stored == "nvfp4":
        parts = zip(("packed", "scale", "global_scale"), nvfp4_tensors(torch.randn(16, 16)))
        tensors = {f"{stem}.weight_{key}": part.contiguous() for key, part in parts}
    else:
        codes, scale = fp8_channel_tensors(torch.randn(16, 16))
        tensors = {f"{stem}.weight": codes, f"{stem}.weight_scale": scale}
    save_file(tensors, tmp_path / "model.safetensors")
    files = None if stored == "no file" else [str(tmp_path / "model.safetensors")]
    root = _tree(attention, mlp)
    config = _setup_config({"group_0": _FP8_GROUP, "group_1": _NVFP4_GROUP})
    ours = _ct_config_for_unsloth(root, config, files)
    assert (ours is config) == (stored != "fp8")
    apply_quantization_config(root, ours)
    bits = [root.get_submodule(n).quantization_scheme.weights.num_bits for n in (attention, mlp)]
    assert bits == [8, 8 if stored == "fp8" else 4]


def test_an_ignored_tower_that_is_not_loaded_leaves_the_text_layers_quantized():
    from unsloth.import_fixes import _ct_config_for_unsloth

    layer = "layers.0.self_attn.q_proj"
    ignore = [f"model.{tower}.{layer}" for tower in ("vision_tower", "audio_tower", "mtp")]
    config = _setup_config({"group_0": _FP8_GROUP}, ignore)
    assert _ct_config_for_unsloth(_tree(f"model.{layer}"), config) is config
