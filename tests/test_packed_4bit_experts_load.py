# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""Compressed-tensors checkpoints with one packed 4-bit matrix per expert: INT4 with zero points, and MXFP4."""

import json

import pytest
import torch

pytest.importorskip("compressed_tensors")
transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("joined expert stacks are transformers 5", allow_module_level = True)

from safetensors.torch import load_file, save_file

import unsloth  # noqa: F401
from unsloth.models import packed_expert_loader as loader

if loader._transformers_release() < (5, 13):
    pytest.skip("this transformers joins no packed experts", allow_module_level = True)

GROUP = 32


def _nibbles(codes):
    """Two codes per byte, low half first."""
    return (
        (codes[:, 0::2] + 16 * codes[:, 1::2])
        .to(torch.uint8)
        .clone(memory_format = torch.contiguous_format)
    )


def _int4_with_zero_points(weight):
    rows, cols = weight.shape
    groups = weight.float().reshape(rows, -1, GROUP)
    low, high = groups.amin(-1).clamp(max = 0), groups.amax(-1).clamp(min = 0)
    scale = ((high - low) / 15).to(torch.float16)
    zero = (-8 - low / scale).round().clamp(-8, 7)
    codes = (groups / scale[..., None] + zero[..., None]).round().clamp(-8, 7)
    values = (codes - zero[..., None]) * scale[..., None].float()
    # Eight codes, each plus 8, fill 32 bits; the zero points are packed along the rows.
    packed = _nibbles((codes + 8).reshape(rows, cols).long()).view(torch.int32)
    zeros = _nibbles((zero + 8).long().T).view(torch.int32).T.contiguous()
    shape = torch.tensor([rows, cols])
    parts = dict(packed = packed, scale = scale, zero_point = zeros, shape = shape)
    return parts, values.reshape(rows, cols)


def _mxfp4(weight):
    rows, cols = weight.shape
    level = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    blocks = weight.float().reshape(rows, -1, GROUP)
    exponent = torch.ceil(torch.log2(blocks.abs().amax(-1) / 6))
    x = blocks / torch.exp2(exponent)[..., None]
    index = (x.abs()[..., None] - level).abs().argmin(-1)
    values = level[index] * x.sign() * torch.exp2(exponent)[..., None]
    codes = (index + 8 * (x < 0)).reshape(rows, cols)
    parts = dict(packed = _nibbles(codes), scale = (exponent + 127).to(torch.uint8))
    return parts, values.reshape(rows, cols)


INT4 = dict(num_bits = 4, type = "int", symmetric = False, strategy = "group", group_size = GROUP)
FP4 = dict(num_bits = 4, type = "float", symmetric = True, strategy = "group", group_size = GROUP)
FP8 = dict(num_bits = 8, type = "float", symmetric = True, strategy = "group", group_size = GROUP)


@pytest.mark.parametrize("kind", ["int4", "mxfp4"])
def test_the_experts_are_the_checkpoints(tmp_path, kind):
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        moe_intermediate_size = 32,
        num_experts = 3,
        num_experts_per_tok = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    tensors, want = {}, {}
    for name, weight in load_file(tmp_path / "model.safetensors").items():
        if ".experts." not in name:
            tensors[name] = weight
            continue
        parts, want[name] = (_int4_with_zero_points if kind == "int4" else _mxfp4)(weight)
        tensors |= {f"{name}_{part}": value for part, value in parts.items()}
    assert want
    save_file(tensors, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    if kind == "int4":
        # A first group for the experts of the prediction layer, which transformers does not build.
        other = dict(INT4, symmetric = True, group_size = 16)
        groups = {
            "group_0": dict(targets = [r"re:^mtp\..*experts.*"], weights = other),
            "group_1": dict(targets = ["Linear"], weights = INT4),
        }
    else:
        # As AutoRound writes it: another group comes first, here for a table this model lacks.
        groups = {
            "group_0": dict(targets = ["model.table"], weights = FP8, format = "mxfp8-quantized"),
            "group_1": dict(targets = ["Linear"], weights = FP4, format = "mxfp4-pack-quantized"),
        }
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["quantization_config"] = dict(
        quant_method = "compressed-tensors",
        format = "pack-quantized" if kind == "int4" else "mixed-precision",
        quantization_status = "compressed",
        config_groups = groups,
        ignore = ["lm_head", "re:.*mlp.gate$", "re:.*self_attn.*"],
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))

    loader.install_packed_expert_loading()
    got, info = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    params = dict(got.named_parameters())
    for name, value in want.items():
        head, _, tail = name.partition(".experts.")
        index, proj, _ = tail.split(".")
        stack = params[f"{head}.experts.{'down_proj' if proj == 'down_proj' else 'gate_up_proj'}"]
        assert stack.dtype == torch.bfloat16
        part = stack[int(index)]
        if proj != "down_proj":
            part = part.chunk(2)[proj == "up_proj"]
        torch.testing.assert_close(part.float(), value, rtol = 2**-7, atol = 0)


class _Group:
    def __init__(self, *targets):
        self.targets = list(targets)


PLAIN = "model.layers.1.mlp.experts.gate_up_proj"
KEYS = ["mlp.experts.*.gate_proj.weight_packed", "mlp.experts.*.up_proj.weight_packed"]
MIXTRAL = [r"\.experts.*.w1.weight_packed", r"\.experts.*.w3.weight_packed"]


@pytest.mark.parametrize(
    "keys, targets",
    [
        (KEYS, [r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$"]),
        (KEYS, [r"re:^language_model\.model\.layers\.\d+\.mlp\.experts\..*"]),
        (KEYS, [r"re:^thinker\.text\.layers\.\d+\.mlp\.experts\..*"]),
        (KEYS, [f"model.layers.{i}.mlp.experts.0.gate_proj" for i in range(3)]),
        (MIXTRAL, [r"re:.*block_sparse_moe\.experts\.\d+\.w[123]$"]),
        (MIXTRAL, [r"re:.*experts\.\d+\.w1$", r"re:.*experts\.\d+\.w[23]$"]),
    ],
)
@pytest.mark.parametrize("first", [True, False])
def test_the_group_that_names_the_experts_is_taken(keys, targets, first):
    from unsloth.import_fixes import _experts_group

    experts, rest = _Group(*targets), _Group("Linear")
    groups = [experts, rest] if first else [rest, experts]
    assert _experts_group(groups, PLAIN, keys) is experts


@pytest.mark.parametrize(
    "other",
    [
        r"re:^mtp\..*experts.*",
        r"re:.*layers\.2\.mlp\.experts\..*",
        r"re:.*mlp\.shared_experts\..*",
        "model.table",
        "lm_head",
    ],
)
def test_a_group_for_other_layers_is_not_taken(other):
    from unsloth.import_fixes import _experts_group
    rest = _Group("Linear")
    assert _experts_group([_Group(other), rest], PLAIN, KEYS) is rest
