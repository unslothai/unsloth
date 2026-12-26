# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""4-bit GGUFs of FLUX.1 dev and Kontext multiply in INT8 on an NVIDIA card, those of schnell and Krea-dev stay as stored."""

import base64
import functools
import io

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")
diffusers = pytest.importorskip("diffusers")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")
if not hasattr(diffusers, "FluxKontextPipeline"):
    pytest.skip("this diffusers has no FLUX.1 Kontext", allow_module_level = True)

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
# Every attention and MLP layer of the blocks. The modulations and the layers outside the blocks stay 16-bit.
IN_DOUBLE = {
    *(f"attn.{n}" for n in ("to_q", "to_k", "to_v", "to_out.0")),
    *(f"attn.{n}" for n in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")),
    *(f"{ff}.net.{n}" for ff in ("ff", "ff_context") for n in ("0.proj", "2")),
}
IN_SINGLE = {"attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp", "proj_out"}


def _transformer(guided):
    torch.manual_seed(0)
    model = diffusers.FluxTransformer2DModel(
        in_channels = 64,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = DIM // 4,
        num_attention_heads = 4,
        joint_attention_dim = HIDDEN,
        pooled_projection_dim = HIDDEN,
        guidance_embeds = guided,
        axes_dims_rope = (16, 56, 56),
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std = 0.02)
    return model.eval()


def _write_gguf(path, model):
    """With the layer names of diffusers: its converter for the names of the real files knows only the full width."""
    writer = gguf.GGUFWriter(str(path), "flux")
    for name, value in model.state_dict().items():
        value = value.detach().float().numpy()
        if (
            "transformer_blocks." in name and value.ndim == 2
        ):  # the modulations too, as in the real files
            writer.add_tensor(name, gguf.quants.quantize(value, Q4), raw_dtype = Q4)
        else:
            writer.add_tensor(name, value.astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _tokenizer():
    words = {"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3, "cat": 4}
    fast = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "<unk>"))
    fast.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = fast,
        pad_token = "<pad>",
        eos_token = "</s>",
        unk_token = "<unk>",
        model_max_length = 77,
    )


def _write_base(root, model, pipeline):
    clip = transformers.CLIPTextConfig(
        vocab_size = 64,
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        max_position_embeddings = 77,
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 0,
    )
    t5 = transformers.T5Config(
        vocab_size = 64,
        d_model = HIDDEN,
        d_kv = 8,
        d_ff = 64,
        num_layers = 1,
        num_heads = 4,
        relative_attention_num_buckets = 8,
    )
    blocks = 4
    getattr(diffusers, pipeline)(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = diffusers.AutoencoderKL(
            block_out_channels = (16,) * blocks,
            down_block_types = ("DownEncoderBlock2D",) * blocks,
            up_block_types = ("UpDecoderBlock2D",) * blocks,
            latent_channels = 16,
            norm_num_groups = 8,
            sample_size = 32,
            shift_factor = 0.1159,
            scaling_factor = 0.3611,
            use_quant_conv = False,
            use_post_quant_conv = False,
        ),
        text_encoder = transformers.CLIPTextModel(clip),
        tokenizer = _tokenizer(),
        text_encoder_2 = transformers.T5EncoderModel(t5),
        tokenizer_2 = _tokenizer(),
        transformer = model,
    ).save_pretrained(str(root), safe_serialization = True)


def _write_lora(path):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    save_file(
        {
            f"transformer.{block}.0.attn.to_{x}.lora_{ab}.weight": torch.randn(
                *((4, DIM) if ab == "A" else (DIM, 4)), generator = g
            )
            * 0.2
            for block in ("transformer_blocks", "single_transformer_blocks")
            for x in "qkv"
            for ab in "AB"
        },
        str(path),
    )


def _an_input_picture():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (256, 256), (200, 60, 20)).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def _small_kontext_pictures(monkeypatch):
    """Kontext renders about one megapixel whatever the request says, too slow for the reference kernels."""
    from diffusers.pipelines.flux import pipeline_flux_kontext as kontext

    real = kontext.FluxKontextPipeline.__call__

    @functools.wraps(real)
    def call(self, *args, **kwargs):
        return real(self, *args, **{**kwargs, "max_area": 256 * 256})

    monkeypatch.setattr(kontext.FluxKontextPipeline, "__call__", call)
    monkeypatch.setattr(kontext, "PREFERRED_KONTEXT_RESOLUTIONS", [(256, 256)])


@pytest.mark.parametrize(
    "model_name, family, taken",
    [
        ("FLUX.1-schnell", "flux.1", False),
        ("FLUX.1-dev", "flux.1", True),
        ("FLUX.1-Kontext-dev", "flux.1-kontext", True),
        ("FLUX.1-Krea-dev", "flux.1", False),
    ],
)
def test_a_tiny_flux1_gguf_renders_in_int8_and_takes_a_lora(
    tmp_path, monkeypatch, model_name, family, taken
):
    edit = family == "flux.1-kontext"
    base, picks = tmp_path / model_name, tmp_path / f"{model_name}-GGUF"
    picks.mkdir()
    model = _transformer(guided = model_name != "FLUX.1-schnell")
    _write_base(base, model, "FluxKontextPipeline" if edit else "FluxPipeline")
    _write_gguf(picks / "model-Q4_0.gguf", model)
    _write_lora(tmp_path / "style.safetensors")
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = "model-Q4_0.gguf", base_repo = str(base), family_override = family)
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 1, seed = 0)
    if edit:
        render.update(init_image = _an_input_picture(), workflow = "edit")
        _small_kontext_pictures(monkeypatch)

    def picture(**k):
        before = w8.call_count()
        out = np.asarray(backend.generate(**render, **k)["images"][0]).astype(int)
        return out, w8.call_count() - before

    try:
        backend.load_pipeline(str(picks), transformer_quant = "off", **load)
        stored, calls = picture()
        assert calls == 0
        stored_lora, _ = picture(loras = [("style", 1.0)])
        assert not np.array_equal(stored_lora, stored)
        backend.load_pipeline(str(picks), **load)
        status = backend.status()
        assert status["transformer_quant"] is None  # still the GGUF
        assert (w8.SPEED_OPTIM in status["speed_optims"]) is taken
        plain, calls = picture()
        if not taken:
            assert calls == 0 and np.array_equal(plain, stored)
            return
        assert "turned into INT8 as it is used" in status["resolved"]["transformer_quant"]["reason"]
        blocks = backend._state.pipe.transformer
        for block, wanted in (
            (blocks.transformer_blocks[0], IN_DOUBLE),
            (blocks.single_transformer_blocks[0], IN_SINGLE),
        ):
            assert {n for n, m in block.named_modules() if getattr(m, w8._MARK, 0)} == wanted
        marked = sum(bool(getattr(m, w8._MARK, 0)) for m in blocks.modules())
        assert marked == len(IN_DOUBLE) + len(IN_SINGLE)
        assert calls == marked
        assert 0 < np.abs(plain - stored).mean() < 8
        with_lora, lora_calls = picture(loras = [("style", 1.0)])
        assert lora_calls == calls and not np.array_equal(with_lora, plain)
        assert np.abs(with_lora - stored_lora).mean() < 8
        assert np.array_equal(picture()[0], plain)
        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
        backend.load_pipeline(str(picks), **load)
        off, calls = picture()
        assert calls == 0 and np.array_equal(off, stored)
    finally:
        gc.uninstall_all()
