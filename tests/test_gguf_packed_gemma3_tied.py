# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Packed GGUF load of a Gemma 3 file with tied embeddings (no `output.weight`, as every Gemma 3 GGUF ships).

Gemma's scaled embedding is not a plain nn.Embedding, so the GGUF load dequantizes it itself and the tie hands
lm_head that dense table. The packed conversion used to decode it again as GGUF blocks and failed."""

import numpy as np
import pytest
import torch

from unsloth.models import gguf_packed as gp

_HIDDEN, _HEADS, _KV, _HEAD_DIM, _FFN, _LAYERS, _VOCAB = 256, 2, 1, 128, 512, 2, 512


def _write_gemma3_gguf(path, embed_type):
    gguf = pytest.importorskip("gguf")
    from gguf.quants import quantize

    arch = "gemma3"
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32(f"{arch}.context_length", 256)
    writer.add_uint32(f"{arch}.embedding_length", _HIDDEN)
    writer.add_uint32(f"{arch}.block_count", _LAYERS)
    writer.add_uint32(f"{arch}.feed_forward_length", _FFN)
    writer.add_uint32(f"{arch}.attention.head_count", _HEADS)
    writer.add_uint32(f"{arch}.attention.head_count_kv", _KV)
    writer.add_uint32(f"{arch}.attention.key_length", _HEAD_DIM)
    writer.add_uint32(f"{arch}.attention.value_length", _HEAD_DIM)
    writer.add_uint32(f"{arch}.attention.sliding_window", 64)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    rng = np.random.default_rng(0)

    def tensor(name, rows, cols, type_name):
        data = (0.05 * rng.standard_normal((rows, cols))).astype(np.float32)
        t = getattr(gguf.GGMLQuantizationType, type_name)
        writer.add_tensor(name, quantize(data, t), raw_dtype = t)

    def norm(name):
        writer.add_tensor(
            name,
            (
                1
                + 0.1
                * rng.standard_normal(
                    _HIDDEN if "attn_" not in name or "attn_norm" in name else _HEAD_DIM
                )
            ).astype(np.float32),
        )

    # No output.weight: lm_head is tied to the embedding, as in every published Gemma 3 GGUF.
    tensor("token_embd.weight", _VOCAB, _HIDDEN, embed_type)
    norm("output_norm.weight")
    shapes = {
        "attn_q": (_HEADS * _HEAD_DIM, _HIDDEN),
        "attn_k": (_KV * _HEAD_DIM, _HIDDEN),
        "attn_v": (_KV * _HEAD_DIM, _HIDDEN),
        "attn_output": (_HIDDEN, _HEADS * _HEAD_DIM),
        "ffn_gate": (_FFN, _HIDDEN),
        "ffn_up": (_FFN, _HIDDEN),
        "ffn_down": (_HIDDEN, _FFN),
    }
    for layer in range(_LAYERS):
        for leaf, (rows, cols) in shapes.items():
            tensor(f"blk.{layer}.{leaf}.weight", rows, cols, "Q8_0")
        for leaf in (
            "attn_norm",
            "attn_q_norm",
            "attn_k_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ):
            norm(f"blk.{layer}.{leaf}.weight")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("embed_type", ["Q8_0", "Q5_1"])
def test_packed_gemma3_tied_lm_head_matches_dense_load(tmp_path, embed_type):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    from transformers import AutoModelForCausalLM

    _write_gemma3_gguf(tmp_path / "tiny.gguf", embed_type)
    dense = AutoModelForCausalLM.from_pretrained(
        tmp_path, gguf_file = "tiny.gguf", dtype = torch.float32, attn_implementation = "eager"
    )
    with gp.gguf_packed_load():
        packed = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    census = packed._unsloth_gguf_packed_census
    assert census["packed_linear"] == 7 * _LAYERS
    assert "lm_head" in census["dequantized"]
    # still one shared table
    assert packed.get_output_embeddings().weight is packed.get_input_embeddings().weight
    assert torch.equal(packed.get_output_embeddings().weight, dense.get_output_embeddings().weight)
    ids = torch.tensor([[1, 7, 42, 300, 511, 3]])
    with torch.no_grad():
        want = dense(input_ids = ids).logits
        got = packed(input_ids = ids).logits
    torch.testing.assert_close(got, want, atol = 1e-4, rtol = 1e-4)
