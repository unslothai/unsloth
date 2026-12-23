# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4.6 dev: family resolution, the generate kwargs (reference_images per prompt, output at the first
reference's size), the vendor fp8 and NF4 key conversions, and the vendored diffusers pipeline on a tiny random config.
CPU only."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from core.inference import diffusion_families as fams

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_backend import _FakePipe, _FakeImage, _write_pipeline, fake_runtime  # noqa: E402,F401


# ---------------------------------------------------------------- family table


@pytest.mark.parametrize(
    "repo",
    [
        "ideogram-ai/Ideogram-4.6-dev",
        "ideogram-ai/Ideogram-4.6-dev-fp8",
        "ideogram-ai/Ideogram-4.6-dev-nf4",
        "someone/ideogram4.6-dev-finetune",
    ],
)
def test_ideogram46_repos_resolve_to_their_own_family(repo):
    fam = fams.detect_family(repo)
    assert fam is not None and fam.name == "ideogram-4.6"
    assert fams.named_generation_params(repo) == (12, 1.0)


@pytest.mark.parametrize(
    "repo",
    [
        "ideogram-ai/ideogram-4-fp8",
        "ideogram-ai/ideogram-4-nf4",
        "ideogram-ai/ideogram-4-nf4-diffusers",
        "unsloth/ideogram-4-fp8",
    ],
)
def test_ideogram4_repos_are_unchanged(repo):
    fam = fams.detect_family(repo)
    assert fam is not None and fam.name == "ideogram-4"
    assert fams.named_generation_params(repo) == (20, 7.0)


def test_ideogram46_family_entry():
    fam = fams.detect_family("ideogram-ai/Ideogram-4.6-dev")
    assert fam.pipeline_class == "Ideogram46Pipeline"
    assert fam.transformer_class == "Ideogram46Transformer2DModel"
    assert fam.base_repo == "ideogram-ai/Ideogram-4.6-dev"
    assert fam.reference and fam.reference_edit and not fam.edit
    # one reference token per 32 x 32 px against one output token per 16 x 16 px
    assert fam.condition_pixel_weight == 0.25
    assert fam.max_condition_images == 20
    assert fam.pipeline_only and not fam.gguf_loadable and not fam.single_file_loadable
    # Negative prompt read only above guidance 1 (the frontend hides it at the default 1).
    assert fam.uses_negative_prompt and fam.cfg_kwarg == "guidance_scale"
    # Aliases kept apart: no Ideogram 4 spelling reaches 4.6 and vice versa.
    i4 = fams.detect_family("ideogram-ai/ideogram-4-fp8")
    assert not set(fam.aliases) & set(i4.aliases)
    assert fams.detect_family("x", override = "ideogram").name == "ideogram-4"
    assert fams.detect_family("x", override = "ideogram-4.6").name == "ideogram-4.6"
    # In-tree (vendored) pipeline, no unreleased diffusers floor, no unsloth mirror (none exists on the Hub).
    assert fams.in_tree_pipeline("Ideogram46Pipeline")
    assert "Ideogram46Pipeline" not in fams._PIPELINE_MIN_DIFFUSERS
    for repo in ("ideogram-ai/Ideogram-4.6-dev", "ideogram-ai/Ideogram-4.6-dev-fp8"):
        assert fams.mirror_repo(repo) is None


def test_ideogram46_repos_are_trusted():
    from core.inference.family_profile import trusted_repo_ids
    trusted = trusted_repo_ids(fams._FAMILIES)
    for repo in (
        "ideogram-ai/ideogram-4.6-dev",
        "ideogram-ai/ideogram-4.6-dev-fp8",
        "ideogram-ai/ideogram-4.6-dev-nf4",
    ):
        assert repo in trusted


def test_ideogram46_bf16_sizes_and_fp8_download_factor():
    from core.inference.diffusion_auto_policy import (
        _BASE_RESIDENT_FACTORS,
        family_bf16_components_gb,
    )

    fam = fams.detect_family("ideogram-ai/Ideogram-4.6-dev")
    assert family_bf16_components_gb(fam) == (18.6, 16.3, 0.2)
    assert _BASE_RESIDENT_FACTORS["ideogram-ai/ideogram-4.6-dev-fp8"] == (0.5, 0.54)


# ---------------------------------------------------------------- generate kwargs


class _Ideogram46FakePipe(_FakePipe):
    """The real ``Ideogram46Pipeline.__call__`` parameter names, so generate()'s signature gates see them."""

    def __call__(
        self,
        *,
        prompt = None,
        reference_images = None,
        height = None,
        width = None,
        num_inference_steps = 12,
        num_images_per_prompt = 1,
        generator = None,
        latents = None,
        guidance_scale = 1.0,
        negative_prompt = "",
        output_type = "pil",
        snapback = True,
        return_dict = True,
        attention_kwargs = None,
        callback_on_step_end = None,
        callback_on_step_end_tensor_inputs = None,
    ):
        self.last_kwargs = {
            "prompt": prompt,
            "reference_images": reference_images,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "num_images_per_prompt": num_images_per_prompt,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
            "snapback": snapback,
        }
        self.calls = getattr(self, "calls", 0) + 1
        n = num_images_per_prompt * (len(prompt) if isinstance(prompt, list) else 1)
        import types

        return types.SimpleNamespace(images = [_FakeImage() for _ in range(n)])


def _png_b64(w: int, h: int) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def ideogram46_backend(fake_runtime, tmp_path, monkeypatch):
    from core.inference import diffusion as dmod
    from core.inference.diffusion import DiffusionBackend

    seen = {}
    pipe = _Ideogram46FakePipe()

    def _load(
        repo_id,
        dtype,
        hf_token = None,
        check_cancelled = None,
        text_encoder = None,
        fp8_storage = False,
    ):
        seen.update(repo_id = repo_id, hf_token = hf_token, fp8_storage = fp8_storage)
        return pipe

    monkeypatch.setattr(dmod, "load_ideogram46_pipeline", _load)
    # The fake runtime has no torch: resolve the 4.6 class names to inert stand-ins instead of the vendored source.
    from core.inference import diffusion_ideogram4_6 as m
    from test_diffusion_backend import _FakePipeline, _FakeTransformer

    monkeypatch.setattr(
        m,
        "in_tree_class",
        lambda name: _FakePipeline if name == "Ideogram46Pipeline" else _FakeTransformer,
    )
    _write_pipeline(tmp_path, "Ideogram46Pipeline", weight = "pytorch_model.bin")
    backend = DiffusionBackend()
    backend.load_pipeline(str(tmp_path), family_override = "ideogram-4.6", hf_token = "hf_test_token")
    return backend, pipe, seen


def test_load_assembles_through_the_ideogram46_loader_with_the_token(ideogram46_backend):
    backend, pipe, seen = ideogram46_backend
    assert backend._state.pipe is pipe
    assert backend.status()["family"] == "ideogram-4.6"
    assert seen["hf_token"] == "hf_test_token"
    assert seen["fp8_storage"] is False


def test_t2i_passes_size_and_no_references(ideogram46_backend):
    backend, pipe, _ = ideogram46_backend
    backend.generate(prompt = "a sloth", width = 1024, height = 768, steps = 12, guidance = 1.0, seed = 3)
    call = pipe.last_kwargs
    assert call["reference_images"] is None
    assert (call["width"], call["height"]) == (1024, 768)
    assert call["num_inference_steps"] == 12 and call["guidance_scale"] == 1.0
    # No negative prompt at the default guidance 1 (one DiT pass per step).
    assert call["negative_prompt"] == ""


def test_one_reference_without_size_returns_the_reference_size(ideogram46_backend):
    from core.inference.diffusion_ideogram4_6 import snapback_available

    backend, pipe, _ = ideogram46_backend
    backend.generate(
        prompt = "make the sky green",
        width = None,
        height = None,
        steps = 12,
        guidance = 1.0,
        seed = 1,
        init_image = _png_b64(1000, 750),
    )
    call = pipe.last_kwargs
    refs = call["reference_images"]
    assert isinstance(refs, list) and len(refs) == 1 and len(refs[0]) == 1
    assert refs[0][0].size == (1000, 750)
    # No size: the pipeline renders 992 x 736 on its grid and returns 1000 x 750 (and snapback can apply).
    assert call["width"] is None and call["height"] is None
    assert call["snapback"] is snapback_available()
    # An explicit size equal to that grid size is still an explicit size ("Match Image 1" sends none).
    backend.generate(
        prompt = "make the sky green",
        width = 992,
        height = 736,
        steps = 12,
        seed = 1,
        init_image = _png_b64(1000, 750),
    )
    assert (pipe.last_kwargs["width"], pipe.last_kwargs["height"]) == (992, 736)
    backend.generate(
        prompt = "make the sky green",
        width = 1024,
        height = 1024,
        steps = 12,
        seed = 1,
        init_image = _png_b64(1040, 1040),
    )
    assert (pipe.last_kwargs["width"], pipe.last_kwargs["height"]) == (1024, 1024)
    # Any other size is rendered as asked.
    backend.generate(
        prompt = "make the sky green",
        width = 1024,
        height = 768,
        steps = 12,
        seed = 1,
        init_image = _png_b64(1000, 750),
    )
    assert (pipe.last_kwargs["width"], pipe.last_kwargs["height"]) == (1024, 768)


def test_three_references_keep_request_order_and_explicit_size(ideogram46_backend):
    backend, pipe, _ = ideogram46_backend
    backend.generate(
        prompt = "put image 2 into image 1 in the style of image 3",
        width = 1024,
        height = 1024,
        steps = 12,
        seed = 2,
        init_image = _png_b64(512, 512),
        reference_images = [_png_b64(640, 512), _png_b64(512, 768)],
    )
    call = pipe.last_kwargs
    refs = call["reference_images"]
    assert len(refs) == 1 and [im.size for im in refs[0]] == [(512, 512), (640, 512), (512, 768)]
    assert (call["width"], call["height"]) == (1024, 1024)


def test_negative_prompt_engages_only_above_guidance_one(ideogram46_backend):
    backend, pipe, _ = ideogram46_backend
    backend.generate(prompt = "a", negative_prompt = "blurry", steps = 12, guidance = 1.0, seed = 1)
    assert pipe.last_kwargs["negative_prompt"] == ""
    backend.generate(prompt = "a", negative_prompt = "blurry", steps = 12, guidance = 2.0, seed = 1)
    assert pipe.last_kwargs["negative_prompt"] == "blurry"
    assert backend.status()["negative_prompt_min_guidance"] == 1.0


def test_reference_token_budget_is_refused_before_the_call(ideogram46_backend):
    backend, pipe, _ = ideogram46_backend
    pipe.calls = 0
    with pytest.raises(ValueError, match = "reference tokens"):
        backend.generate(
            prompt = "x",
            steps = 12,
            seed = 1,
            width = 1024,
            height = 1024,
            init_image = _png_b64(4096, 4096),
            reference_images = [_png_b64(4096, 2048)],
        )
    assert pipe.calls == 0


def test_reference_budget_helpers():
    from core.inference import diffusion_ideogram4_6 as m

    assert m.reference_snap_size(1000, 750) == (992, 736)
    assert m.reference_tokens([(1024, 1024)] * 20) == 20480
    assert m.reference_budget_error([(1024, 1024)] * 20) is None
    assert "reference tokens" in m.reference_budget_error([(1024, 1024)] * 21)
    assert "6:1" in m.reference_budget_error([(2048, 256)] * 1 + [(256, 2048 * 2)])
    assert m.edit_kwargs(["a"], 512, 512, size_from_source = True) == {"reference_images": [["a"]]}
    assert m.edit_kwargs(["a", "b"], 512, 768, size_from_source = False) == {
        "reference_images": [["a", "b"]],
        "width": 512,
        "height": 768,
    }


# ---------------------------------------------------------------- checkpoint conversions

torch = pytest.importorskip("torch")

_TINY = dict(
    in_channels = 128,
    ref_in_channels = 512,
    num_layers = 2,
    attention_head_dim = 32,
    num_attention_heads = 2,
    intermediate_size = 128,
    adaln_dim = 16,
    llm_features_dim = 13 * 16,
    rope_theta = 5000000,
    mrope_section = [6, 5, 5],
    norm_eps = 1e-5,
)


_REQUIRE_ENV = "UNSLOTH_IDEOGRAM46_REQUIRE"


def _require(module: str = "diffusers"):
    """The vendored transformer and pipeline import diffusers, which Backend CI does not install;
    studio-vae-seam-guard.yml runs this file with the pinned diffusers, transformers and accelerate and requires them
    there, so these tests cannot pass by skipping."""
    import importlib
    import os

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        if os.environ.get(_REQUIRE_ENV) == "1":
            pytest.fail(f"{_REQUIRE_ENV}=1 but {module} does not import: {exc}")
        pytest.skip(
            f"needs {module} ({exc}); studio-vae-seam-guard.yml runs it with {_REQUIRE_ENV}=1"
        )


def _require_diffusers() -> None:
    _require("diffusers")


def _require_qwen3_vl():
    """transformers with Qwen3-VL (the vendored pipeline's text encoder); required where the seam guard runs."""
    import os

    transformers = _require("transformers")
    if not hasattr(transformers, "Qwen3VLModel"):
        if os.environ.get(_REQUIRE_ENV) == "1":
            pytest.fail(
                f"{_REQUIRE_ENV}=1 but transformers {transformers.__version__} has no Qwen3VLModel"
            )
        pytest.skip("transformers without Qwen3-VL")
    return transformers


def _vendored():
    from core.inference import diffusion_ideogram4_6 as m
    return m._load_vendored("transformer_ideogram4_6"), m._load_vendored("pipeline_ideogram4_6")


def _quant_fp8(w):
    # The official per-row e4m3 recipe (ideogram4 quantized_loading.quantize_weight_to_fp8).
    w = w.detach().float()
    scale = w.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 448.0
    return (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale.squeeze(1)


def _vendor_layout(state: dict, hidden: int, quant) -> dict:
    """A diffusers-layout state dict rewritten into the vendor checkpoint layout (fused qkv, ``attention.o``)."""
    out = {}
    for key, value in state.items():
        if ".attention.to_k." in key or ".attention.to_v." in key:
            continue
        if ".attention.to_q.weight" in key:
            base = key[: -len("to_q.weight")]
            fused = torch.cat([state[f"{base}{p}.weight"] for p in ("to_q", "to_k", "to_v")])
            out.update(quant(f"{base}qkv.weight", fused))
        elif ".attention.to_out.0.weight" in key:
            out.update(quant(key.replace("to_out.0.weight", "o.weight"), value))
        elif key.endswith(".weight") and value.ndim == 2 and "indicator" not in key:
            out.update(quant(key, value))
        else:
            out[key] = value.to(torch.bfloat16)
    return out


def test_fp8_checkpoint_converts_onto_the_46_transformer(tmp_path):
    _require_diffusers()
    from safetensors.torch import save_file

    from core.inference import diffusion_ideogram4 as ide4
    from core.inference import diffusion_ideogram4_6 as m

    tmod = m._load_vendored("transformer_ideogram4_6")
    torch.manual_seed(0)
    ref = tmod.Ideogram46Transformer2DModel(**_TINY).eval()
    hidden = _TINY["attention_head_dim"] * _TINY["num_attention_heads"]
    state = {k: v for k, v in ref.state_dict().items() if not k.endswith("inv_freq")}

    def quant(key, w):
        codes, scale = _quant_fp8(w)
        return {key: codes, key + "_scale": scale}

    vendor = _vendor_layout(state, hidden, quant)
    assert any(k.endswith("attention.qkv.weight") for k in vendor)
    assert (
        "ref_latent_proj.weight_scale" in vendor and "reference_latent_indicator.weight" in vendor
    )
    (tmp_path / "transformer").mkdir()
    save_file(vendor, str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"))
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(_TINY))
    assert m.checkpoint_format(str(tmp_path)) == "fp8"

    model = ide4.load_ideogram4_transformer(
        str(tmp_path), "transformer", torch.float32, model_class = tmod.Ideogram46Transformer2DModel
    )
    assert type(model).__name__ == "Ideogram46Transformer2DModel"
    loaded = model.state_dict()
    for key, value in state.items():
        if value.ndim == 2 and "indicator" not in key:
            codes, scale = _quant_fp8(value)
            want = codes.float() * scale[:, None]
        else:
            want = value.to(torch.bfloat16).float()
        assert torch.equal(loaded[key], want), key


def test_46_fp8_load_keeps_the_rope_inv_freq_in_fp32(tmp_path):
    """The fp8 path casts the module to the compute dtype; RoPE ``inv_freq`` (fp32, non persistent) must survive it,
    since image positions sit past 65536 where a bf16 table is far off."""
    _require_diffusers()
    from safetensors.torch import save_file

    from core.inference import diffusion_ideogram4_6 as m

    tmod = m._load_vendored("transformer_ideogram4_6")
    torch.manual_seed(0)
    ref = tmod.Ideogram46Transformer2DModel(**_TINY).eval()
    hidden = _TINY["attention_head_dim"] * _TINY["num_attention_heads"]
    state = {k: v for k, v in ref.state_dict().items() if not k.endswith("inv_freq")}

    def quant(key, w):
        codes, scale = _quant_fp8(w)
        return {key: codes, key + "_scale": scale}

    (tmp_path / "transformer").mkdir()
    save_file(
        _vendor_layout(state, hidden, quant),
        str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(_TINY))
    model = m.load_ideogram46_transformer(str(tmp_path), torch.bfloat16)
    buffers = {n: b for n, b in model.named_buffers() if n.endswith("inv_freq")}
    want = {n: b for n, b in ref.named_buffers() if n.endswith("inv_freq")}
    assert buffers and buffers.keys() == want.keys()
    for name, buf in buffers.items():
        assert buf.dtype == torch.float32, name
        assert torch.equal(buf, want[name]), name
    assert (
        next(p for n, p in model.named_parameters() if n.endswith("weight")).dtype == torch.bfloat16
    )


def _nf4_quantize(w: "torch.Tensor", blocksize: int = 64):
    """Plain (not double-quantised) bitsandbytes NF4: per-block absmax, nearest code, two codes per byte (high nibble
    first), row-major. Pure torch, so the split is checked without bitsandbytes."""
    code = torch.tensor(
        [
            -1.0,
            -0.6962,
            -0.5251,
            -0.3949,
            -0.2844,
            -0.1848,
            -0.0911,
            0.0,
            0.0796,
            0.1609,
            0.2461,
            0.3379,
            0.4407,
            0.5626,
            0.7230,
            1.0,
        ]
    )
    flat = w.float().reshape(-1, blocksize)
    absmax = flat.abs().amax(dim = 1).clamp(min = 1e-12)
    idx = (
        ((flat / absmax[:, None]).unsqueeze(-1) - code)
        .abs()
        .argmin(dim = -1)
        .reshape(-1)
        .to(torch.uint8)
    )
    packed = (idx[0::2] << 4 | idx[1::2]).reshape(-1, 1)
    return packed, absmax, code


def _nf4_dequant(
    packed,
    absmax,
    code,
    shape,
    blocksize = 64,
):
    flat = packed.reshape(-1)
    idx = torch.stack([flat >> 4, flat & 15], dim = 1).reshape(-1).long()
    return (code[idx].reshape(-1, blocksize) * absmax[:, None]).reshape(shape)


def test_nf4_qkv_split_is_exact_and_renames_like_the_vendor_layout():
    from core.inference import diffusion_ideogram4_6 as m

    hidden, cols = 8, 128
    torch.manual_seed(0)
    qkv = torch.randn(3 * hidden, cols)
    o = torch.randn(hidden, cols)
    raw = {}

    def put(key, w):
        packed, absmax, code = _nf4_quantize(w)
        state = {"quant_type": "nf4", "blocksize": 64, "dtype": "float32", "shape": list(w.shape)}
        raw[key] = packed
        raw[key + ".absmax"] = absmax
        raw[key + ".quant_map"] = code
        raw[key + ".quant_state.bitsandbytes__nf4"] = m._nf4_state_tensor(state)

    put("layers.0.attention.qkv.weight", qkv)
    put("layers.0.attention.o.weight", o)
    raw["layers.0.adaln_modulation.weight"] = torch.randn(4, 4, dtype = torch.bfloat16)
    dense, quantized = m.convert_nf4_state_dict(raw, hidden, torch.float32)
    assert set(quantized) == {
        "layers.0.attention.to_q.weight",
        "layers.0.attention.to_k.weight",
        "layers.0.attention.to_v.weight",
        "layers.0.attention.to_out.0.weight",
    }
    assert set(dense) == {"layers.0.adaln_modulation.weight"}
    full = _nf4_dequant(
        raw["layers.0.attention.qkv.weight"],
        raw["layers.0.attention.qkv.weight.absmax"],
        raw["layers.0.attention.qkv.weight.quant_map"],
        (3 * hidden, cols),
    )
    for i, proj in enumerate(("to_q", "to_k", "to_v")):
        item = quantized[f"layers.0.attention.{proj}.weight"]
        assert item["state"]["shape"] == [hidden, cols]
        part = _nf4_dequant(item["data"], item["absmax"], item["quant_map"], (hidden, cols))
        assert torch.equal(part, full[i * hidden : (i + 1) * hidden])
    blob = m._nf4_state_tensor(quantized["layers.0.attention.to_q.weight"]["state"])
    assert json.loads(bytes(blob.tolist()).decode())["shape"] == [hidden, cols]


def test_nf4_split_refuses_rows_that_are_not_whole_blocks():
    from core.inference import diffusion_ideogram4_6 as m
    packed, absmax, _ = _nf4_quantize(torch.randn(6, 96), blocksize = 32)
    with pytest.raises(RuntimeError, match = "whole 64-code blocks"):
        m.split_nf4_rows(packed, absmax, (6, 96), 64, (2, 2, 2))


# ---------------------------------------------------------------- vendored pipeline, tiny random config


def _tiny_pipeline(pmod, tmod):
    import diffusers
    from transformers import Qwen3VLConfig, Qwen3VLModel

    text = dict(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 36,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        vocab_size = 151936,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 4096,
        rope_parameters = {
            "rope_type": "default",
            "rope_theta": 5000000,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    vision = dict(
        depth = 1,
        hidden_size = 16,
        intermediate_size = 32,
        num_heads = 2,
        out_hidden_size = 16,
        deepstack_visual_indexes = [0],
        num_position_embeddings = 64,
    )
    torch.manual_seed(0)
    te = Qwen3VLModel(Qwen3VLConfig(text_config = text, vision_config = vision)).eval()
    vae = diffusers.AutoencoderKLFlux2(
        block_out_channels = (8, 8, 8, 8), layers_per_block = 1, norm_num_groups = 4
    ).eval()
    dit = tmod.Ideogram46Transformer2DModel(**_TINY).eval()
    sched = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps = 1000)
    return pmod.Ideogram46Pipeline(
        scheduler = sched, vae = vae, text_encoder = te, tokenizer = _qwen_tokenizer(), transformer = dit
    )


def _qwen_tokenizer():
    """A tiny word-level tokenizer with the Qwen chat specials (no download): the pipeline only tokenizes."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "user": 3, "assistant": 4}
    for word in "a red cube make it green combine the sky blue".split():
        vocab.setdefault(word, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab = vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object = tok, unk_token = "<unk>")
    fast.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    return fast


def test_vendored_pipeline_runs_t2i_and_edits_at_the_first_reference_size():
    _require_diffusers()
    transformers = _require_qwen3_vl()
    from PIL import Image

    tmod, pmod = _vendored()
    pipe = _tiny_pipeline(pmod, tmod)
    pipe.set_progress_bar_config(disable = True)
    ref_a = Image.new("RGB", (300, 260), (200, 30, 30))
    ref_b = Image.new("RGB", (256, 320), (30, 200, 30))
    ref_c = Image.new("RGB", (320, 288), (30, 30, 200))
    out = pipe(
        "a red cube",
        height = 256,
        width = 320,
        num_inference_steps = 2,
        generator = torch.Generator().manual_seed(0),
        output_type = "pil",
    ).images[0]
    assert out.size == (320, 256)
    out1 = pipe(
        "make it green",
        reference_images = [[ref_a]],
        num_inference_steps = 2,
        snapback = False,
        generator = torch.Generator().manual_seed(0),
    ).images[0]
    assert out1.size == (300, 260)
    out3 = pipe(
        "combine",
        reference_images = [[ref_a, ref_b, ref_c]],
        num_inference_steps = 2,
        snapback = False,
        generator = torch.Generator().manual_seed(0),
    ).images[0]
    assert out3.size == (300, 260)
    # Deterministic for a seed.
    again = pipe(
        "make it green",
        reference_images = [[ref_a]],
        num_inference_steps = 2,
        snapback = False,
        generator = torch.Generator().manual_seed(0),
    ).images[0]
    assert list(again.getdata()) == list(out1.getdata())


def test_layerwise_text_encoder_fallback_matches_the_upstream_taps():
    _require_diffusers()
    transformers = _require_qwen3_vl()
    from diffusers.utils import is_transformers_version

    tmod, pmod = _vendored()
    pipe = _tiny_pipeline(pmod, tmod)
    ids = torch.tensor([[0, 0, 5, 17, 99, 3000, 151000]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]])
    pos = torch.tensor([[0, 0, 0, 1, 2, 3, 4]])
    with torch.no_grad():
        layerwise = pmod._get_text_encoder_hidden_states_layerwise(
            pipe.text_encoder, ids, mask, pos
        )
        assert len(layerwise) == 13
        if not is_transformers_version(">=", "5.18.0"):
            pytest.skip("upstream tie_last_hidden_states path needs transformers >= 5.18")
        upstream = pmod._get_text_encoder_hidden_states(pipe.text_encoder, ids, mask, pos)
    for a, b in zip(layerwise, upstream):
        assert torch.equal(a, b)


def test_layerwise_fallback_runs_the_model_offload_hook_first():
    _require_diffusers()
    transformers = _require_qwen3_vl()
    hooks = _require("accelerate.hooks")
    tmod, pmod = _vendored()
    pipe = _tiny_pipeline(pmod, tmod)
    onloads = []

    class _Spy(hooks.CpuOffload):
        def pre_forward(self, module, *args, **kwargs):
            onloads.append(module)
            return super().pre_forward(module, *args, **kwargs)

    hooks.add_hook_to_module(pipe.text_encoder, _Spy(execution_device = "cpu"))
    ids = torch.tensor([[0, 5, 17, 99]])
    with torch.no_grad():
        pmod._get_text_encoder_hidden_states_layerwise(
            pipe.text_encoder, ids, torch.ones_like(ids), torch.arange(4)[None]
        )
    assert onloads == [pipe.text_encoder]


def test_vendored_classes_are_used_only_without_the_diffusers_ones(monkeypatch):
    _require_diffusers()
    _require("transformers")  # the vendored pipeline module imports it
    import diffusers

    from core.inference import diffusion_ideogram4_6 as m

    if hasattr(diffusers, "Ideogram46Pipeline"):
        assert m.classes_source() == "diffusers"
    else:
        assert m.classes_source() == "vendored"
        m.pipeline_class.cache_clear()
        m.transformer_class.cache_clear()
        assert (
            m.pipeline_class().__module__
            == "unsloth_studio_vendor_ideogram4_6.pipeline_ideogram4_6"
        )
        assert (
            m.transformer_class().__module__
            == "unsloth_studio_vendor_ideogram4_6.transformer_ideogram4_6"
        )
    sentinel_pipe = type("Ideogram46Pipeline", (), {})
    sentinel_dit = type("Ideogram46Transformer2DModel", (), {})
    monkeypatch.setattr(diffusers, "Ideogram46Pipeline", sentinel_pipe, raising = False)
    monkeypatch.setattr(diffusers, "Ideogram46Transformer2DModel", sentinel_dit, raising = False)
    m.pipeline_class.cache_clear()
    m.transformer_class.cache_clear()
    try:
        assert m.classes_source() == "diffusers"
        assert m.pipeline_class() is sentinel_pipe and m.transformer_class() is sentinel_dit
    finally:
        m.pipeline_class.cache_clear()
        m.transformer_class.cache_clear()


def test_46_quant_keeps_the_conditioning_projections_dense():
    """L4, 8 prompts, seed 1000, int8 against bf16: keeping the conditioning / embedding / final projections dense
    took the median LPIPS 0.032 -> 0.018 and the chalkboard lettering prompt 0.057 -> 0.019 for ~1% of the int8 speed."""
    from core.inference import diffusion_transformer_quant as tq

    keep = (
        "llm_cond_proj",
        "input_proj",
        "ref_latent_proj",
        "adaln_proj",
        "t_embedding",
        "final_layer",
    )
    for scheme in ("int8", "fp8"):
        tokens = tq.exclude_tokens_for_scheme(scheme, "ideogram-4.6")
        assert set(keep) <= set(tokens), scheme
        assert not set(keep) & set(tq.exclude_tokens_for_scheme(scheme, "ideogram-4")), scheme
    # the per-block attention / MLP Linears stay quantizable
    tokens = tq.exclude_tokens_for_scheme("int8", "ideogram-4.6")
    for name in (
        "layers.5.attention.to_q",
        "layers.5.feed_forward.w1",
        "layers.33.attention.to_out.0",
    ):
        assert not any(t in name for t in tokens), name


def test_46_fp8_repo_reuses_the_hosted_ideogram4_encoder():
    """The 4.6 fp8 repo's text encoder is byte-identical to Ideogram 4 fp8's (all 1117 tensors, compared on Colab
    2026-12-14), so its fp8 / int8 ConvRot pre-cast encoders are Ideogram 4's hosted files."""
    import types

    from core.inference import diffusion_te_prequant as tpq

    cuda = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    fam = fams.detect_family("ideogram-ai/Ideogram-4.6-dev-fp8")
    assert tpq.te_base_equivalent("ideogram-ai/ideogram-4-fp8", "ideogram-ai/Ideogram-4.6-dev-fp8")
    assert not tpq.te_base_equivalent("ideogram-ai/ideogram-4-fp8", "ideogram-ai/Ideogram-4.6-dev")
    fam4 = fams.detect_family("ideogram-ai/ideogram-4-fp8")
    for scheme in ("fp8", "int8"):
        src = tpq.te_prequant_sources_for_base(
            fam, "ideogram-ai/Ideogram-4.6-dev-fp8", te_quant_mode = scheme, target = cuda
        )["text_encoder"]
        assert (src.kind, src.location) == ("repo", "unsloth/ideogram-4-FP8"), scheme
        # exactly the files an Ideogram 4 fp8 load resolves for the same request
        want = tpq.te_prequant_sources_for_base(
            fam4, "ideogram-ai/ideogram-4-fp8", te_quant_mode = scheme, target = cuda
        )["text_encoder"]
        assert tpq.te_candidate_filenames(src) == tpq.te_candidate_filenames(want), scheme
    assert tpq.family_te_int8_convrot(
        tpq.te_variant_family_view(fam, "ideogram-ai/Ideogram-4.6-dev-fp8"),
        "text_encoder",
        include_pending = True,
    ) == ("unsloth/ideogram-4-FP8", "ideogram-4-text_encoder-INT8-ConvRot.safetensors")
    # the nf4 repo's encoder is bitsandbytes NF4: no pre-cast file (the bf16 repo's is Qwen-Image-2.1's, tested below)
    assert not tpq.te_prequant_sources_for_base(
        fam, "ideogram-ai/Ideogram-4.6-dev-nf4", te_quant_mode = "fp8", target = cuda
    )


def test_46_bf16_repo_reuses_the_hosted_qwen_image_2_1_encoder():
    """The 4.6 bf16 encoder is Qwen-Image-2.1's, byte for byte (749 tensors; Qwen-Image-2.1 adds lm_head, which the
    hosted files drop). A text-encoder fp8 / int8 request on it resolves the hosted Qwen-Image-2.1 files; the nf4 repo
    gets none."""
    import types

    from core.inference import diffusion_te_prequant as tpq

    cuda = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    fam = fams.detect_family("ideogram-ai/Ideogram-4.6-dev")
    qi = fams.detect_family("Qwen/Qwen-Image-2.1")
    assert tpq.te_base_equivalent("Qwen/Qwen-Image-2.1", "ideogram-ai/Ideogram-4.6-dev")
    for scheme in ("fp8", "int8"):
        src = tpq.te_prequant_sources_for_base(
            fam, "ideogram-ai/Ideogram-4.6-dev", te_quant_mode = scheme, target = cuda
        )["text_encoder"]
        want = tpq.te_prequant_sources_for_base(
            qi, "Qwen/Qwen-Image-2.1", te_quant_mode = scheme, target = cuda
        )["text_encoder"]
        assert (src.kind, src.location) == ("repo", want.location), scheme
        assert tpq.te_candidate_filenames(src) == tpq.te_candidate_filenames(want), scheme
    int8 = tpq.te_prequant_sources_for_base(
        fam, "ideogram-ai/Ideogram-4.6-dev", te_quant_mode = "int8", target = cuda
    )["text_encoder"]
    assert (
        tpq.te_candidate_filenames(int8)[0]
        == "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"
    )
    assert not tpq.te_prequant_sources_for_base(
        fam, "ideogram-ai/Ideogram-4.6-dev-nf4", te_quant_mode = "int8", target = cuda
    )


def test_46_unwraps_a_conditional_generation_encoder():
    """The hosted Qwen-Image-2.1 files build Qwen3VLForConditionalGeneration; the 4.6 pipeline runs Qwen3VLModel, which
    is that class's ``.model``. Studio's tags move to the inner module; a full reload unwraps again; the weight-file
    tag (keyed on the outer names) is dropped so a release snapshots instead."""
    from core.inference import diffusion_ideogram4_6 as m
    from core.inference.diffusion_te_preload import RELOAD_ATTR
    from core.inference.diffusion_te_release import WEIGHT_FILES_ATTR

    class Inner(torch.nn.Module):
        pass

    class Qwen3VLForConditionalGeneration(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    outer = Qwen3VLForConditionalGeneration()
    outer._unsloth_te_prequant_scheme = "int8"
    setattr(outer, WEIGHT_FILES_ATTR, ("x.safetensors",))
    setattr(outer, RELOAD_ATTR, lambda: Qwen3VLForConditionalGeneration())
    inner = m.unwrap_text_encoder(outer)
    assert isinstance(inner, Inner)
    assert inner._unsloth_te_prequant_scheme == "int8"
    assert not hasattr(inner, WEIGHT_FILES_ATTR)
    assert isinstance(getattr(inner, RELOAD_ATTR)(), Inner)
    plain = Inner()
    assert m.unwrap_text_encoder(plain) is plain and m.unwrap_text_encoder(None) is None


# ---------------------------------------------------------------- CUDA graph image scope of the packed sequence


class _PackedPipe:
    """The pipeline's call order: check_inputs (keywords) first, then the denoiser on [conditioning][image]."""

    def __init__(self):
        self.transformer = torch.nn.Linear(2, 2)
        self.checked = 0

    def check_inputs(
        self, prompt, reference_images, height, width, snapback, callback_on_step_end_tensor_inputs
    ):
        self.checked += 1

    def __call__(
        self,
        prompt,
        height = 256,
        width = 320,
        reference_images = None,
    ):
        self.check_inputs(
            prompt = prompt,
            reference_images = reference_images,
            height = height,
            width = width,
            snapback = True,
            callback_on_step_end_tensor_inputs = None,
        )
        cond_len = len(prompt.split()) + 7 * sum(len(s) for s in reference_images or ())
        return torch.zeros(1, cond_len + (height // 16) * (width // 16), 128)


def test_packed_image_scope_ignores_the_prompt_length_but_keeps_the_canvas():
    from core.inference import diffusion_cuda_graph as cg
    from core.inference import diffusion_ideogram4_6 as m

    pipe = _PackedPipe()

    def scope(hidden, module = pipe.transformer):
        return cg._image_scope((), {"hidden_states": hidden, "timestep": torch.zeros(1)}, module)

    # Before tracking, the packed length carries the prompt: every prompt length is a new scope.
    assert scope(pipe("a cat")) != scope(pipe("a cat on a red mat at noon"))

    m.track_packed_scopes(pipe)
    m.track_packed_scopes(pipe)  # idempotent: one wrapper
    assert not hasattr(pipe.check_inputs.__wrapped__, "_unsloth_packed_canvas")
    short = pipe("a cat")
    short_scope = scope(short)
    long = pipe("a cat on a red mat at noon")
    assert short.shape[1] != long.shape[1]
    assert scope(long) == short_scope and pipe.checked == 4
    # A new canvas or new references is a new scope (it records its own graphs), even at an equal packed length.
    assert scope(pipe("a cat", height = 320, width = 256)) != short_scope
    assert scope(pipe("a cat", height = 256, width = 256)) != short_scope
    ref = types.SimpleNamespace(size = (64, 64))
    assert scope(pipe("a cat", reference_images = [[ref]])) != short_scope
    # Labelled per call, not per length: the first canvas again is the first scope again (a prompt cache hit skips
    # encode_prompt, so a label kept per packed length went stale).
    assert scope(pipe("a cat")) == short_scope
    # A positional check_inputs call labels the same canvas as the keyword one.
    pipe.check_inputs("a cat", None, 256, 320, True, None)
    assert scope(short) == short_scope
    pipe.check_inputs("a cat", None, 256, 256, True, None)
    assert scope(short) != short_scope
    # Other denoisers keep the full shape key.
    assert scope(short, module = None) == cg._image_scope((short,), {})
    assert scope(short, module = torch.nn.Linear(2, 2)) == cg._image_scope((short,), {})


def test_vendored_pipeline_labels_each_packed_length_with_its_canvas():
    _require_diffusers()
    transformers = _require_qwen3_vl()
    from core.inference import diffusion_cuda_graph as cg
    from core.inference import diffusion_ideogram4_6 as m

    tmod, pmod = _vendored()
    pipe = _tiny_pipeline(pmod, tmod)
    pipe.set_progress_bar_config(disable = True)
    m.track_packed_scopes(pipe)
    scopes: list = []
    lengths: list = []

    def _pre(module, args, kwargs):
        hidden = kwargs["hidden_states"]
        lengths.append(hidden.shape[1])
        scopes.append(cg._image_scope(args, kwargs, module))

    pipe.transformer.register_forward_pre_hook(_pre, with_kwargs = True)
    for prompt in ("a red cube", "a red cube on a long wooden table beside a window at dusk"):
        pipe(
            prompt,
            height = 256,
            width = 320,
            num_inference_steps = 1,
            generator = torch.Generator().manual_seed(0),
            output_type = "pil",
        )
    assert len(set(lengths)) > 1
    assert len({s for s in scopes}) == 1 and scopes[0][0] == "packed"


# ---------------------------------------------------------------- unpadded calls run attention without a mask


def _masks_seen(monkeypatch, tmod):
    """Every ``attn_mask`` the blocks hand to attention."""
    seen: list = []
    stock = tmod.dispatch_attention_fn

    def spy(*args, **kwargs):
        seen.append(kwargs.get("attn_mask"))
        return stock(*args, **kwargs)

    monkeypatch.setattr(tmod, "dispatch_attention_fn", spy)
    return seen


def _render(pipe, prompt, **kwargs):
    return pipe(
        prompt,
        height = 256,
        width = 320,
        num_inference_steps = 2,
        generator = torch.Generator().manual_seed(0),
        output_type = "latent",
        **kwargs,
    ).images


def test_unpadded_prompt_drops_the_all_true_attention_mask(monkeypatch):
    _require_diffusers()
    _require_qwen3_vl()
    from PIL import Image
    from core.inference import diffusion_ideogram4_6 as m

    monkeypatch.delenv(m.FULL_SEGMENT_MASK_ENV, raising = False)
    tmod, pmod = _vendored()
    pipe = _tiny_pipeline(pmod, tmod)
    pipe.set_progress_bar_config(disable = True)
    seen = _masks_seen(monkeypatch, tmod)
    stock = _render(pipe, "a red cube")
    assert seen and all(x is not None and bool(x.all()) for x in seen)

    assert m.install_full_segment_mask_drop(pipe)
    assert m.install_full_segment_mask_drop(pipe)  # idempotent: one hook
    assert len(pipe.transformer._forward_pre_hooks) == 1

    # A device that is not on the list keeps the mask, and with it exactly the same image.
    seen.clear()
    kept = _render(pipe, "a red cube")
    assert seen and all(x is not None and bool(x.all()) for x in seen)
    assert torch.equal(kept, stock)

    seen.clear()
    monkeypatch.setattr(m, "_same_image_without_mask", lambda device: True)
    dropped = _render(pipe, "a red cube")
    assert seen and all(x is None for x in seen)
    assert torch.allclose(dropped, stock, atol = 1e-5)

    # Prompts of different lengths, or with different references, are left-padded: that mask matters and stays.
    reference = Image.new("RGB", (256, 256), "red")
    padded = (
        (["a red cube", "a red cube on the sky blue"], {}),
        # snapback needs OpenCV, which the tests do not require.
        (
            ["a red cube", "a red cube"],
            {"reference_images": [[reference], []], "snapback": False},
        ),
    )
    for prompts, extra in padded:
        seen.clear()
        _render(pipe, prompts, **extra)
        assert seen and all(x is not None and not bool(x.all()) for x in seen)


@pytest.mark.parametrize(
    "name, drops",
    [
        ("Tesla T4", True),
        ("NVIDIA L4", False),
        ("NVIDIA A100-SXM4-40GB", False),
        ("NVIDIA GeForce RTX 2080 Ti", False),
        ("NVIDIA GeForce RTX 5090", False),
        ("AMD Radeon 8060S", False),
    ],
)
def test_only_cards_with_the_same_image_drop_the_mask(monkeypatch, name, drops):
    from core.inference import diffusion_ideogram4_6 as m

    asked = []
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: asked.append(device) or name)
    monkeypatch.delenv(m.FULL_SEGMENT_MASK_ENV, raising = False)
    card = torch.device("cuda", 1)
    assert m._same_image_without_mask(card) is drops
    assert asked == [card]  # the card the call runs on, not the current one
    monkeypatch.setenv(m.FULL_SEGMENT_MASK_ENV, "1")
    assert m._same_image_without_mask(card)
    monkeypatch.delenv(m.FULL_SEGMENT_MASK_ENV)
    for other in ("cpu", "mps", "xpu"):
        assert not m._same_image_without_mask(torch.device(other))


@pytest.mark.parametrize("second, drops", [("Tesla T4", True), ("NVIDIA L4", False), (None, True)])
def test_a_denoiser_split_over_two_cards_drops_the_mask_only_if_both_may(
    monkeypatch, second, drops
):
    from core.inference import diffusion_ideogram4_6 as m

    names = {0: "Tesla T4", 1: second}
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: names[device.index])
    monkeypatch.delenv(m.FULL_SEGMENT_MASK_ENV, raising = False)
    monkeypatch.setattr(m, "_single_segment", lambda *_: True)

    def block(device):
        weight = types.SimpleNamespace(device = torch.device(device))
        return types.SimpleNamespace(parameters = lambda: iter([weight]))

    # None: the other blocks wait in host memory (offload), which runs no attention.
    module = types.SimpleNamespace(layers = [block("cuda:0"), block("cuda:1" if second else "cpu")])
    ids = types.SimpleNamespace(device = torch.device("cuda:0"), dim = lambda: 2)
    out = m._full_segment_pre_hook(module, (), {"segment_ids": ids})
    assert (out == ((), {"segment_ids": None})) if drops else out is None


def test_single_segment_memo_follows_the_tensor_and_keeps_none_alive():
    import copy
    import weakref

    from core.inference import diffusion_ideogram4_6 as m

    module = torch.nn.Linear(2, 2)
    ids = torch.ones(2, 6, dtype = torch.long)
    assert m._single_segment(module, ids) and m._single_segment(module, ids)
    ids[1, 0] = -1
    assert not m._single_segment(module, ids)
    with torch.inference_mode():
        render_ids = torch.ones(1, 6, dtype = torch.long)
        assert m._single_segment(module, render_ids)
    gone = weakref.ref(render_ids)
    copy.deepcopy(module)  # a multi-GPU replica copies the module's attributes
    del render_ids
    assert gone() is None


def test_masked_and_unmasked_calls_key_separate_cuda_graphs(monkeypatch):
    from core.inference.diffusion_cuda_graph import graph_key
    from core.inference.diffusion_ideogram4_6 import FULL_SEGMENT_MASK_ENV, _full_segment_pre_hook

    monkeypatch.setenv(FULL_SEGMENT_MASK_ENV, "1")
    module = torch.nn.Linear(2, 2)
    keys = []
    for first in (1, -1):
        ids = torch.ones(2, 6, dtype = torch.long)
        ids[0, 0] = first
        kwargs = {"hidden_states": torch.zeros(2, 6, 4), "segment_ids": ids}
        out = _full_segment_pre_hook(module, (), kwargs)
        keys.append(graph_key(out[1] if out else kwargs))
        assert kwargs["segment_ids"] is ids
    assert keys[0] != keys[1]


def test_full_segment_mask_drop_switch_and_unpatched_class(monkeypatch):
    from core.inference import diffusion_ideogram4_6 as m

    # diffusers' own class (no marker) builds its mask from segment_ids unconditionally: never hooked.
    pipe = types.SimpleNamespace(transformer = torch.nn.Linear(2, 2))
    assert not m.install_full_segment_mask_drop(pipe)
    assert not pipe.transformer._forward_pre_hooks
    pipe.transformer._unsloth_optional_segment_ids = True
    monkeypatch.setenv(m.FULL_SEGMENT_MASK_ENV, "0")
    assert not m.install_full_segment_mask_drop(pipe)
    monkeypatch.delenv(m.FULL_SEGMENT_MASK_ENV)
    assert m.install_full_segment_mask_drop(pipe)


def test_46_loader_installs_the_mask_drop():
    import inspect

    from core.inference import diffusion_ideogram4_6 as m
    assert "install_full_segment_mask_drop(pipe)" in inspect.getsource(m.load_ideogram46_pipeline)
