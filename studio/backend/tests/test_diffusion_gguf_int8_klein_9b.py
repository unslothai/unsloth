# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A 4-bit GGUF of FLUX.2 klein 9B multiplies in INT8 on an NVIDIA card, as the 4B's does."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
if not hasattr(diffusers, "Flux2KleinPipeline"):
    pytest.skip(reason = "this diffusers has no FLUX.2 klein", allow_module_level = True)

import core.inference.diffusion as d
from core.inference import diffusion_gguf_compile as gc
from core.inference import diffusion_gguf_int8 as gi8
from core.inference import diffusion_gguf_w8a8 as w8

from .test_diffusion_gguf_int8_real_load import (
    _drop_the_layer_patches_of_a_real_load,  # noqa: F401
    _stand_in_for_the_card,
    _stand_in_for_the_kernels,
)

DIM, HIDDEN = 512, 32
Q4 = gguf.GGMLQuantizationType.Q4_0
# Every attention and MLP layer of the blocks. The prompt layer (BF16 in the file) and the modulations stay 16-bit.
IN_DOUBLE = {
    *(f"attn.{n}" for n in ("to_q", "to_k", "to_v", "to_out.0")),
    *(f"attn.{n}" for n in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")),
    *(f"{ff}.{n}" for ff in ("ff", "ff_context") for n in ("linear_in", "linear_out")),
}
IN_SINGLE = {"attn.to_qkv_mlp_proj", "attn.to_out"}
_FUSED = (("attn.to_{}", "img_attn.qkv"), ("attn.add_{}_proj", "txt_attn.qkv"))
_DOUBLE = {
    "attn.norm_q.weight": "img_attn.norm.query_norm.scale",
    "attn.norm_k.weight": "img_attn.norm.key_norm.scale",
    "attn.norm_added_q.weight": "txt_attn.norm.query_norm.scale",
    "attn.norm_added_k.weight": "txt_attn.norm.key_norm.scale",
    "attn.to_out.0.weight": "img_attn.proj.weight",
    "attn.to_add_out.weight": "txt_attn.proj.weight",
    "ff.linear_in.weight": "img_mlp.0.weight",
    "ff.linear_out.weight": "img_mlp.2.weight",
    "ff_context.linear_in.weight": "txt_mlp.0.weight",
    "ff_context.linear_out.weight": "txt_mlp.2.weight",
}
_SINGLE = {
    "attn.to_qkv_mlp_proj.weight": "linear1.weight",
    "attn.to_out.weight": "linear2.weight",
    "attn.norm_q.weight": "norm.query_norm.scale",
    "attn.norm_k.weight": "norm.key_norm.scale",
}
_OUTER = {
    "x_embedder.weight": "img_in.weight",
    "context_embedder.weight": "txt_in.weight",
    "time_guidance_embed.timestep_embedder.linear_1.weight": "time_in.in_layer.weight",
    "time_guidance_embed.timestep_embedder.linear_2.weight": "time_in.out_layer.weight",
    "double_stream_modulation_img.linear.weight": "double_stream_modulation_img.lin.weight",
    "double_stream_modulation_txt.linear.weight": "double_stream_modulation_txt.lin.weight",
    "single_stream_modulation.linear.weight": "single_stream_modulation.lin.weight",
    "norm_out.linear.weight": "final_layer.adaLN_modulation.1.weight",
    "proj_out.weight": "final_layer.linear.weight",
}


def _transformer():
    torch.manual_seed(0)
    model = diffusers.Flux2Transformer2DModel(
        in_channels = 128,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = DIM // 4,
        num_attention_heads = 4,
        joint_attention_dim = 3 * HIDDEN,
        guidance_embeds = False,
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std = 0.02)
    return model.eval()


def _file_state(model):
    state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    out = {theirs: state.pop(ours) for ours, theirs in _OUTER.items()}
    for ours, theirs in _FUSED:
        parts = [state.pop(f"transformer_blocks.0.{ours.format(x)}.weight") for x in "qkv"]
        out[f"double_blocks.0.{theirs}.weight"] = np.concatenate(parts)
    for prefix, target, names in (
        ("transformer_blocks.0.", "double_blocks.0.", _DOUBLE),
        ("single_transformer_blocks.0.", "single_blocks.0.", _SINGLE),
    ):
        out.update({target + theirs: state.pop(prefix + ours) for ours, theirs in names.items()})
    assert not state, sorted(state)
    return out


def _write_gguf(path, model):
    writer = gguf.GGUFWriter(str(path), "flux")
    for name, value in _file_state(model).items():
        if "_blocks." in name and value.ndim == 2:
            writer.add_tensor(name, gguf.quants.quantize(value, Q4), raw_dtype = Q4)
        else:
            writer.add_tensor(name, value.astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_base(root, model):
    tok = root / "tokenizer"
    tok.mkdir(parents = True)
    words = ["<|endoftext|>", *(chr(c) for c in range(33, 127)), "\u0120"]
    (tok / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(words)}))
    (tok / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(str(tok))
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    config = transformers.Qwen3Config(
        vocab_size = 256,
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_hidden_layers = 28,  # the pipeline reads the states after layers 9, 18 and 27
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    blocks = 4
    diffusers.Flux2KleinPipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels = (16,) * blocks,
            down_block_types = ("DownEncoderBlock2D",) * blocks,
            up_block_types = ("UpDecoderBlock2D",) * blocks,
            layers_per_block = 1,
            norm_num_groups = 8,
            sample_size = 32,
        ),
        text_encoder = transformers.Qwen3ForCausalLM(config),
        tokenizer = tokenizer,
        transformer = model,
        is_distilled = True,
    ).save_pretrained(str(root), safe_serialization = True)


def test_a_tiny_klein_9b_gguf_renders_in_int8(tmp_path, monkeypatch):
    base, picks = tmp_path / "FLUX.2-klein-9B", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    name = "flux-2-klein-9b-Q4_0.gguf"
    _write_gguf(picks / name, model)
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = name, base_repo = str(base), family_override = "flux.2-klein")

    def picture():
        before = w8.call_count()
        render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
        out = np.asarray(backend.generate(**render)["images"][0]).astype(int)
        return out, w8.call_count() - before

    try:
        backend.load_pipeline(str(picks), transformer_quant = "off", **load)
        stored, calls = picture()
        assert calls == 0
        backend.load_pipeline(str(picks), **load)
        status = backend.status()
        assert status["transformer_quant"] is None  # still the GGUF
        assert "turned into INT8 as it is used" in status["resolved"]["transformer_quant"]["reason"]
        assert w8.SPEED_OPTIM in status["speed_optims"]
        blocks = backend._state.pipe.transformer
        for block, wanted in (
            (blocks.transformer_blocks[0], IN_DOUBLE),
            (blocks.single_transformer_blocks[0], IN_SINGLE),
        ):
            assert {n for n, m in block.named_modules() if getattr(m, w8._MARK, 0)} == wanted
        assert not getattr(blocks.context_embedder, w8._MARK, 0)
        int8, calls = picture()
        assert calls == 2 * (len(IN_DOUBLE) + len(IN_SINGLE))
        assert 0 < np.abs(int8 - stored).mean() < 8
        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
        backend.load_pipeline(str(picks), **load)
        off, calls = picture()
        assert calls == 0 and np.array_equal(off, stored)
    finally:
        gc.uninstall_all()


@pytest.mark.skipif(
    not hasattr(diffusers, "Flux2KleinKVPipeline"), reason = "this diffusers has no klein 9B KV"
)
def test_a_klein_9b_kv_repo_with_a_neutral_file_name_renders_as_stored(tmp_path, monkeypatch):
    base, picks = tmp_path / "FLUX.2-klein-9B", tmp_path / "FLUX.2-klein-9B-KV-GGUF"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "model-Q4_0.gguf", model)
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    backend = d.DiffusionBackend()
    try:
        backend.load_pipeline(
            str(picks),
            gguf_filename = "model-Q4_0.gguf",
            base_repo = str(base),
            family_override = "flux.2-klein",
        )
        assert type(backend._state.pipe).__name__ == "Flux2KleinKVPipeline"
        before = w8.call_count()
        backend.generate(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
        assert w8.call_count() == before
        assert w8.SPEED_OPTIM not in backend.status()["speed_optims"]
    finally:
        gc.uninstall_all()
