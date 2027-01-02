# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from utils import hf_cache_settings  # noqa: E402

QWEN21_BASE = "Qwen/Qwen-Image-2.1"
QWEN21_HOSTED_REPO = "unsloth/Qwen-Image-2.1-FP8"
QWEN21_HOSTED_FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"
KREA2_BASE = "krea/Krea-2-Turbo"
MOSS_BASE = "OpenMOSS-Team/MOSS-Image-SFT"


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = [
        "<unk>", "<pad>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>",
        "<|vision_end|>", "<|im_start|>", "<|im_end|>", "tree", "snow",
    ]  # fmt: skip
    raw = Tokenizer(models.WordLevel(vocab = {w: i for i, w in enumerate(words)}, unk_token = "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = (
        "{% for message in messages %}{{'<|im_start|>system ' + message['content'][0]['text'] + "
        "'<|im_end|>\\n'}}{% endfor %}"
    )
    return PreTrainedTokenizerFast(
        tokenizer_object = raw,
        unk_token = words[0],
        pad_token = words[1],
        additional_special_tokens = words[2:8],
        chat_template = template,
    )


def _qwen_text_config(hidden: int) -> dict:
    return {
        "hidden_size": hidden,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
    }


def _tiny_qwen21():
    from transformers import (
        Qwen2VLImageProcessor,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    z_dim, text_hidden = 8, 16
    torch.manual_seed(0)
    transformer = diffusers.QwenImage21Transformer2DModel(
        patch_size = 1,
        in_channels = z_dim,
        out_channels = z_dim,
        num_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        context_in_dim = text_hidden,
        mlp_ratio = 2,
        axes_dims_rope = (4, 6, 6),
    )
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLQwenImage21(
        base_dim = 4,
        decoder_base_dim = 4,
        z_dim = z_dim,
        dim_mult = [1, 1, 1, 1, 1],
        num_res_blocks = 1,
        attn_scales = [],
        temperal_downsample = [False, True, True, True],
        latents_mean = [0.0] * z_dim,
        latents_std = [1.0] * z_dim,
    )
    text = _qwen_text_config(text_hidden)
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 1000000.0,
        "mrope_section": [1, 1, 2],
    }
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config = text,
        vision_config = {
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_heads": 2,
            "out_hidden_size": text_hidden,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0],
        },
    )
    tokenizer = _tokenizer()
    processor = Qwen3VLProcessor(
        image_processor = Qwen2VLImageProcessor(
            patch_size = 16,
            merge_size = 2,
            temporal_patch_size = 2,
            min_pixels = 32 * 32,
            max_pixels = 64 * 64,
        ),  # fmt: skip
        tokenizer = tokenizer,
        video_processor = Qwen3VLVideoProcessor(patch_size = 16, merge_size = 2, temporal_patch_size = 2),
        chat_template = tokenizer.chat_template,
    )
    return diffusers.QwenImage21Pipeline(
        transformer = transformer,
        vae = vae,
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        text_encoder = Qwen3VLForConditionalGeneration(config).eval(),
        processor = processor,
    )


def _tiny_krea2():
    from transformers import Qwen3VLConfig, Qwen3VLModel

    torch.manual_seed(0)
    transformer = diffusers.Krea2Transformer2DModel(
        in_channels = 16,
        num_layers = 2,
        attention_head_dim = 8,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        intermediate_size = 32,
        timestep_embed_dim = 8,
        text_hidden_dim = 16,
        num_text_layers = 3,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 1,
        text_intermediate_size = 16,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (4, 2, 2),
        rope_theta = 1000.0,
    )
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLQwenImage(
        base_dim = 24,
        z_dim = 4,
        dim_mult = [1, 2, 4],
        num_res_blocks = 1,
        temperal_downsample = [False, True],
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    )
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting = True,
        base_shift = 0.5,
        max_shift = 1.15,
        base_image_seq_len = 256,
        max_image_seq_len = 6400,
    )
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config = _qwen_text_config(16),
        vision_config = {
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_heads": 2,
            "out_hidden_size": 16,
        },
        vocab_size = 152064,
    )
    return diffusers.Krea2Pipeline(
        transformer = transformer,
        vae = vae,
        scheduler = scheduler,
        text_encoder = Qwen3VLModel(config).eval(),
        tokenizer = _tokenizer(),
        is_distilled = True,
    )


def _tiny_moss(folder: Path):
    import json

    from core.inference import diffusion_moss_image as moss

    torch.manual_seed(0)
    text = {
        "vocab_size": 10,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    }
    vision = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
    }
    config = transformers.Qwen3_5Config(text_config = text, vision_config = vision)
    parts = {
        "tokenizer": _tokenizer(),
        "text_encoder": transformers.Qwen3_5Model(config).to(torch.bfloat16),
        "transformer": moss.MOSSImageTransformer(
            dim = 64, ffn_dim = 128, num_heads = 2, num_layers = 2, text_dim = 64
        ),
        "vae": diffusers.AutoencoderKLFlux2(
            block_out_channels = [32, 32, 32, 32],
            decoder_block_out_channels = [16, 16, 16, 16],
            norm_num_groups = 8,
            layers_per_block = 1,
            latent_channels = 32,
        ),
        "scheduler": moss.MOSSImageScheduler(),
    }
    for name, part in parts.items():
        part.save_pretrained(folder / name)
    index = {
        "_class_name": "MOSSImagePipeline",
        "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
        "text_encoder": ["transformers", "Qwen3_5Model"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["pipeline_moss_image", "MOSSImageTransformer"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }
    (folder / "model_index.json").write_text(json.dumps(index))
    return SimpleNamespace(**parts)


def _tiny_wan(experts: int = 1):
    from transformers import UMT5Config, UMT5EncoderModel

    def transformer():
        return diffusers.WanTransformer3DModel(
            num_attention_heads = 2,
            attention_head_dim = 16,
            in_channels = 4,
            out_channels = 4,
            text_dim = 16,
            freq_dim = 16,
            ffn_dim = 64,
            num_layers = 2,
            rope_max_seq_len = 32,
        )

    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(
        base_dim = 16,
        z_dim = 4,
        dim_mult = [1, 1],
        num_res_blocks = 1,
        attn_scales = [],
        temperal_downsample = [False],
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    )
    config = UMT5Config(vocab_size = 16, d_model = 16, d_kv = 8, d_ff = 16, num_layers = 1, num_heads = 2)
    return diffusers.WanPipeline(
        tokenizer = _tokenizer(),
        text_encoder = UMT5EncoderModel(config).eval(),
        vae = vae,
        scheduler = diffusers.UniPCMultistepScheduler(
            prediction_type = "flow_prediction", use_flow_sigmas = True
        ),
        transformer = transformer(),
        transformer_2 = transformer() if experts == 2 else None,
        boundary_ratio = 0.875 if experts == 2 else None,
    )


def _tiny_ltx2(**overrides):
    return diffusers.LTX2VideoTransformer3DModel(
        in_channels = 4,
        out_channels = 4,
        num_attention_heads = 2,
        attention_head_dim = 16,
        cross_attention_dim = 32,
        audio_in_channels = 4,
        audio_out_channels = 4,
        audio_num_attention_heads = 2,
        audio_attention_head_dim = 16,
        audio_cross_attention_dim = 32,
        num_layers = 1,
        caption_channels = 32,
        **overrides,
    )


def _write_model(
    module,
    path: Path,
    prefix = "",
):
    state = {prefix + name: value for name, value in module.state_dict().items()}
    if path.suffix != ".gguf":
        from safetensors.torch import save_file
        save_file(state, str(path))
        return
    gguf = pytest.importorskip("gguf")
    q8 = gguf.GGMLQuantizationType.Q8_0
    writer = gguf.GGUFWriter(str(path), "tiny")
    for name, value in state.items():
        array = value.float().numpy()
        if array.ndim == 2 and array.shape[1] % 32 == 0:
            writer.add_tensor(name, gguf.quants.quantize(array, q8), raw_dtype = q8)
        else:
            writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def two_roots(monkeypatch, tmp_path, tmp_cache_home_allowed):
    """``(original, active)``: the import-time hub root and the Settings root chosen afterwards."""
    from huggingface_hub import constants

    store = {}
    monkeypatch.setattr(hf_cache_settings, "_EXPLICIT_CACHE_ENV", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(
        "storage.studio_db.get_app_setting",
        lambda key, fallback = None: store.get(key, fallback),
    )
    monkeypatch.setattr("storage.studio_db.upsert_app_settings", store.update)
    monkeypatch.setattr("hub.utils.paths.legacy_hf_cache_dir", lambda: tmp_path / "legacy")
    monkeypatch.setattr("hub.utils.paths.hf_default_cache_dir", lambda: tmp_path / "unused")
    for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE"):
        monkeypatch.setenv(key, str(tmp_path / "unused"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    original = tmp_path / "original" / "hub"
    original.mkdir(parents = True)
    # What the server imported huggingface_hub with, before the Settings change.
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(original))
    active = hf_cache_settings.set_hf_cache_home(str(tmp_path / "active")).hub_cache
    from core.inference.diffusion import hub_cache_dir

    assert Path(hub_cache_dir()) == Path(active) != original
    try:
        yield original, Path(active)
    finally:
        hf_cache_settings.set_hf_cache_home(None)


def _hub_does_not_connect(monkeypatch):
    from huggingface_hub import constants

    from core.inference import hub_reachability

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setitem(
        hub_reachability._UNREACHABLE, hub_reachability.endpoint(), time.monotonic()
    )


def _snapshot(root: Path, repo: str, revision: str) -> Path:
    folder = root / ("models--" + repo.replace("/", "--"))
    (folder / "refs").mkdir(parents = True, exist_ok = True)
    (folder / "refs" / "main").write_text(revision)
    path = folder / "snapshots" / revision
    path.mkdir(parents = True, exist_ok = True)
    return path


def _load_offline(
    repo: str,
    model_kind = "pipeline",
    backend = None,
    **kwargs,
):
    from core.inference import diffusion as d

    loader = backend or d.DiffusionBackend()
    loader._pick_device_and_dtype = lambda *a, **k: ("cpu", torch.bfloat16)
    kwargs.setdefault("local_files_only", True)
    loader.begin_load(repo, model_kind = model_kind, **kwargs)
    deadline = time.monotonic() + 240
    while loader.load_progress()["phase"] not in ("error", "ready") and time.monotonic() < deadline:
        time.sleep(0.1)
    progress = loader.load_progress()
    pipe = loader._state.pipe if loader._state is not None else None
    try:
        loader.unload()
    except Exception:  # noqa: BLE001 -- best-effort cleanup
        pass
    return progress, pipe


def _qwen21_cache(base_root: Path, hosted_root: Path):
    """The base has no dense VAE weights; the bf16 decoder lives in hosted_root."""
    from safetensors.torch import save_file

    from core.inference import diffusion as d

    base = _snapshot(base_root, d.prefer_ungated_mirror(QWEN21_BASE, None), "a" * 40)
    pipe = _tiny_qwen21()
    pipe.save_pretrained(base)
    state = {k: v.bfloat16().contiguous() for k, v in pipe.vae.state_dict().items()}
    (base / "vae" / "diffusion_pytorch_model.safetensors").unlink()
    hosted = _snapshot(hosted_root, QWEN21_HOSTED_REPO, "b" * 40) / QWEN21_HOSTED_FILE
    hosted.parent.mkdir(parents = True, exist_ok = True)
    save_file(state, str(hosted))
    return state


@pytest.mark.parametrize("hosted_in", ["original", "active"])
def test_qwen21_hosted_decoder_loads_offline_after_a_cache_change(
    two_roots, monkeypatch, hosted_in
):
    from core.inference import diffusion_hosted_vae as hv
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(hv.HOSTED_VAE_ENV, raising = False)
    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    original, active = two_roots
    state = _qwen21_cache(original, original if hosted_in == "original" else active)
    progress, pipe = _load_offline(
        QWEN21_BASE, text_encoder_quant = "off", transformer_quant = "off", speed_mode = "off"
    )
    assert progress["phase"] == "ready", progress.get("error")
    loaded = pipe.vae.state_dict()
    assert loaded and all(torch.equal(v, state[k]) for k, v in loaded.items())


@pytest.mark.parametrize("base_in", ["the folder", "the Models folder"])
def test_qwen21_hosted_decoder_loads_from_the_folder_of_the_request(
    two_roots, monkeypatch, tmp_path, base_in
):
    from core.inference import diffusion_hosted_vae as hv
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(hv.HOSTED_VAE_ENV, raising = False)
    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    original, _active = two_roots
    folder = tmp_path / "usb" / "hub"
    state = _qwen21_cache(folder if base_in == "the folder" else original, folder)
    settings = {"text_encoder_quant": "off", "transformer_quant": "off", "speed_mode": "off"}
    progress, _pipe = _load_offline(QWEN21_BASE, **settings)
    assert progress["phase"] == "error"
    with hf_cache_settings.media_hub_cache(folder):
        progress, pipe = _load_offline(QWEN21_BASE, **settings)
    assert progress["phase"] == "ready", progress.get("error")
    loaded = pipe.vae.state_dict()
    assert loaded and all(torch.equal(v, state[k]) for k, v in loaded.items())


@pytest.mark.parametrize(
    "name", ["Z-Image-Turbo-FP8.safetensors", "Z-Image-Turbo-INT8-ConvRot.safetensors"]
)
def test_a_hosted_denoiser_is_found_in_the_folder_of_the_request(
    two_roots, tmp_path, monkeypatch, name
):
    from core.inference import diffusion as d
    from core.inference import diffusion_prequant as pq

    monkeypatch.setattr(pq, "restricted_prequant_load_supported", lambda *_: True)

    source = pq.PrequantSource(kind = "repo", location = "unsloth/Z-Image-Turbo-FP8", filename = name)
    folder = tmp_path / "usb" / "hub"
    file = _snapshot(folder, source.location, "c" * 40) / name
    file.write_bytes(b"x")

    def path() -> str:
        return pq._resolve_checkpoint_path(source, None, d.hub_cache_dir(), local_files_only = True)

    assert not pq.prequant_checkpoint_cached(source, cache_dir = d.hub_cache_dir(), online = False)
    with pytest.raises(OSError):
        path()
    with hf_cache_settings.media_hub_cache(folder):
        assert pq.prequant_checkpoint_cached(source, cache_dir = d.hub_cache_dir(), online = False)
        assert Path(path()) == file


def test_qwen21_hosted_decoder_prefers_the_active_root(two_roots, monkeypatch):
    from safetensors.torch import save_file

    from core.inference import diffusion_hosted_vae as hv
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(hv.HOSTED_VAE_ENV, raising = False)
    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    original, active = two_roots
    state = _qwen21_cache(original, original)
    marked = {k: torch.full_like(v, 0.5) for k, v in state.items()}
    hosted = _snapshot(active, QWEN21_HOSTED_REPO, "c" * 40) / QWEN21_HOSTED_FILE
    hosted.parent.mkdir(parents = True, exist_ok = True)
    save_file(marked, str(hosted))
    progress, pipe = _load_offline(
        QWEN21_BASE, text_encoder_quant = "off", transformer_quant = "off", speed_mode = "off"
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert all(torch.equal(v, marked[k]) for k, v in pipe.vae.state_dict().items())


@pytest.mark.parametrize("snapshot_in", ["original", "active"])
def test_krea2_offline_snapshot_assembles_after_a_cache_change(two_roots, snapshot_in):
    from core.inference import diffusion as d

    original, active = two_roots
    base = _snapshot(
        original if snapshot_in == "original" else active,
        d.prefer_ungated_mirror(KREA2_BASE, None),
        "a" * 40,
    )
    source = _tiny_krea2()
    source.save_pretrained(base)
    progress, pipe = _load_offline(KREA2_BASE)
    assert progress["phase"] == "ready", progress.get("error")
    for name in ("transformer", "vae", "text_encoder"):
        expected = getattr(source, name).state_dict()
        actual = getattr(pipe, name).state_dict()
        assert actual and all(
            torch.equal(v, expected[k].to(v.dtype)) for k, v in actual.items()
        ), name


@pytest.mark.parametrize("companions_in", ["original", "active"])
@pytest.mark.parametrize(
    "family, base_repo, tiny, suffix, hub_down",
    [
        ("krea-2", KREA2_BASE, _tiny_krea2, ".safetensors", False),
        ("krea-2", KREA2_BASE, _tiny_krea2, ".gguf", False),
        ("krea-2", KREA2_BASE, _tiny_krea2, ".safetensors", True),
        ("qwen-image-2.1", QWEN21_BASE, _tiny_qwen21, ".safetensors", False),
        ("qwen-image-2.1", QWEN21_BASE, _tiny_qwen21, ".gguf", False),
        ("qwen-image-2.1", QWEN21_BASE, _tiny_qwen21, ".safetensors", True),
        ("moss-image", MOSS_BASE, _tiny_moss, ".safetensors", False),
    ],
    ids = lambda v: v if isinstance(v, str) and "/" not in v else None,
)
def test_a_single_file_finds_its_companions_after_a_cache_change(
    two_roots, monkeypatch, tmp_path, family, base_repo, tiny, suffix, hub_down, companions_in
):
    from core.inference import diffusion as d

    if hub_down:
        _hub_does_not_connect(monkeypatch)
    root = two_roots[["original", "active"].index(companions_in)]
    base = _snapshot(root, d.prefer_ungated_mirror(base_repo, None), "a" * 40)
    if tiny is _tiny_moss:
        source = tiny(base)
    else:
        source = tiny()
        source.save_pretrained(base)
    folder = tmp_path / "files"
    folder.mkdir()
    _write_model(source.transformer, folder / ("model" + suffix))
    progress, pipe = _load_offline(
        str(folder),
        "gguf" if suffix == ".gguf" else "single_file",
        gguf_filename = "model" + suffix,
        family_override = family,
        text_encoder_quant = "off",
        speed_mode = "off",
        local_files_only = not hub_down,
    )
    assert progress["phase"] == "ready", progress.get("error")
    if suffix == ".gguf":
        assert any(hasattr(p, "quant_type") for p in pipe.transformer.parameters())
    for name in ("vae", "text_encoder"):
        expected = getattr(source, name).state_dict()
        actual = getattr(pipe, name).state_dict()
        assert actual and all(torch.equal(v, expected[k].to(v.dtype)) for k, v in actual.items())


@pytest.mark.parametrize("companions_in", ["original", "active"])
@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
def test_an_sdxl_file_reads_its_configs_after_a_cache_change(
    two_roots, monkeypatch, tmp_path, suffix, companions_in
):
    import json
    import struct

    from core.inference import diffusion as d

    from ._whole_model_files import write_whole
    from .test_sdxl_whole_pipeline_gguf import _SHAPES

    root = two_roots[["original", "active"].index(companions_in)]
    base = _snapshot(
        root, d.prefer_ungated_mirror("stabilityai/stable-diffusion-xl-base-1.0", None), "a" * 40
    )
    (base / "unet").mkdir()
    (base / "unet" / "config.json").write_text('{"_class_name": "UNet2DConditionModel"}')
    (base / "model_index.json").write_text('{"_class_name": "StableDiffusionXLPipeline"}')
    folder = tmp_path / "files"
    folder.mkdir()
    path = folder / ("RealVisXL_V4.0" + suffix)
    if suffix == ".gguf":
        write_whole(path, _SHAPES)
    else:
        header = {
            k: {"dtype": "F16", "shape": v, "data_offsets": [0, 0]} for k, v in _SHAPES.items()
        }
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    seen = {}

    def stop(*args, **kwargs):
        seen.update(args[3] if suffix == ".gguf" else kwargs)
        raise RuntimeError("far enough")

    monkeypatch.setattr(d, "load_whole_pipeline_gguf", stop)
    monkeypatch.setattr(diffusers.StableDiffusionXLPipeline, "from_single_file", stop)
    progress, _ = _load_offline(
        str(folder),
        "gguf" if suffix == ".gguf" else "single_file",
        gguf_filename = path.name,
        speed_mode = "off",
    )
    assert "far enough" in progress["error"]
    diffusers.StableDiffusionXLPipeline.load_config(
        seen["config"], cache_dir = seen["cache_dir"], local_files_only = True
    )
    if suffix == ".gguf":
        diffusers.UNet2DConditionModel.load_config(
            seen["config"], subfolder = "unet", local_files_only = True
        )


@pytest.fixture
def video_backend(monkeypatch):
    from core.inference import diffusion_content
    from core.inference import video as v
    from core.inference.diffusion_device import DiffusionDeviceTarget

    cpu = DiffusionDeviceTarget("cpu", torch.float32, "cpu", None, False, False, False)
    monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: cpu)
    monkeypatch.setattr(v, "refuse_video_cpu_host_ram", lambda *a, **k: None)
    monkeypatch.setattr(diffusion_content, "assert_local_pick_is_dit", lambda *a, **k: None)
    return v.VideoBackend()


@pytest.mark.parametrize("companions_in", ["original", "active"])
@pytest.mark.parametrize(
    "kind, hub_down",
    [("pipeline", False), ("single_file", False), ("gguf", False), ("single_file", True)],
)
@pytest.mark.parametrize("family, experts", [("wan2.2-ti2v-5b", 1), ("wan2.2-t2v-a14b", 2)])
def test_a_wan_model_finds_its_companions_after_a_cache_change(
    two_roots, video_backend, monkeypatch, tmp_path, family, experts, kind, hub_down, companions_in
):
    from core.inference.diffusion_families import prefer_ungated_mirror
    from core.inference.video_families import detect_video_family

    if hub_down:
        _hub_does_not_connect(monkeypatch)
    base_repo = detect_video_family(family, family).base_repo
    root = two_roots[["original", "active"].index(companions_in)]
    source = _tiny_wan(experts)
    source.save_pretrained(_snapshot(root, prefer_ungated_mirror(base_repo, None), "a" * 40))
    options = {"speed_mode": "off", "transformer_quant": "off", "text_encoder_quant": "off"}
    options["local_files_only"] = not hub_down
    repo = base_repo
    if kind != "pipeline":
        folder = tmp_path / "files"
        folder.mkdir()
        suffix = ".gguf" if kind == "gguf" else ".safetensors"
        names = ["wan_high_noise" + suffix, "wan_low_noise" + suffix][:experts]
        for part, name in zip(("transformer", "transformer_2"), names):
            _write_model(getattr(source, part), folder / name)
        repo = str(folder)
        options |= {"gguf_filename": names[0], "family_override": family}
    progress, _ = _load_offline(repo, kind, backend = video_backend, **options)
    assert progress["phase"] == "ready", progress.get("error")


def _base_copy(
    source,
    root: Path,
    repo: str,
    revision: str,
    marker: float,
    state: str = "whole",
):
    import shutil

    with torch.no_grad():
        source.vae.post_quant_conv.weight.fill_(marker)
    path = _snapshot(root, repo, revision)
    source.save_pretrained(path)
    if state == "no_ref":
        shutil.rmtree(path.parents[1] / "refs")
    if state == "partial":
        shutil.rmtree(path / "vae")
    return path


@pytest.mark.parametrize("hub_down", [False, True])
@pytest.mark.parametrize("kind", ["pipeline", "single_file"])
@pytest.mark.parametrize("family", ["qwen-image-2.1", "wan2.2-ti2v-5b"])
@pytest.mark.parametrize(
    "original, active, loads",
    [
        ("whole", "partial", 1.0),
        ("no_ref", None, 1.0),
        ("updated", None, 1.0),
        (None, "updated", 2.0),
        ("whole", "no_ref", 2.0),
        ("whole", "whole", 2.0),
        ("partial", "whole", 2.0),
        ("partial", "partial", None),
    ],
)
def test_the_complete_copy_of_a_base_loads(
    two_roots, video_backend, monkeypatch, tmp_path, original, active, loads, family, kind, hub_down
):
    from core.inference.diffusion_families import prefer_ungated_mirror

    if hub_down:
        _hub_does_not_connect(monkeypatch)
    video = family.startswith("wan")
    base_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers" if video else QWEN21_BASE
    source = _tiny_wan() if video else _tiny_qwen21()
    repo = prefer_ungated_mirror(base_repo, None)
    for root, state, revision, marker in zip(two_roots, (original, active), "ab", (1.0, 2.0)):
        if state == "updated":
            os.utime(_base_copy(source, root, repo, "f" * 40, 3.0), (1e9, 1e9))
            state = "no_ref"
        if state:
            _base_copy(source, root, repo, revision * 40, marker, state)
    options = {"speed_mode": "off", "text_encoder_quant": "off", "local_files_only": not hub_down}
    if video:
        options["transformer_quant"] = "off"
    if kind != "pipeline":
        folder = tmp_path / "files"
        folder.mkdir()
        _write_model(source.transformer, folder / "model.safetensors")
        base_repo = str(folder)
        options |= {"gguf_filename": "model.safetensors", "family_override": family}
    opened = []
    cls = type(source.vae)
    load = cls.from_pretrained.__func__

    def spy(owner, *args, **kwargs):
        vae = load(owner, *args, **kwargs)
        opened.append(float(vae.post_quant_conv.weight.flatten()[0]))
        return vae

    monkeypatch.setattr(cls, "from_pretrained", classmethod(spy))
    progress, _ = _load_offline(
        base_repo, kind, backend = video_backend if video else None, **options
    )
    if loads is None:
        assert progress["phase"] == "error"
        assert "Error no file named" in progress["error"]
    else:
        assert progress["phase"] == "ready", progress.get("error")
        assert set(opened) == {loads}


@pytest.mark.parametrize("state", ["whole", "partial"])
def test_training_opens_an_ltx2_download_without_the_hub(two_roots, state):
    import json

    from core.training.diffusion_dit_trainer import _load_pipe_without_transformer

    base = _snapshot(two_roots[1], "Lightricks/LTX-2", "a" * 40)
    index = {"_class_name": "LTX2Pipeline"}
    source = _tiny_wan()
    for name, part in (("transformer", _tiny_ltx2()), ("vae", source.vae)):
        part.save_pretrained(base / name)
        index[name] = ["diffusers", type(part).__name__]
    (base / "model_index.json").write_text(json.dumps(index))
    if state == "partial":
        (base / "vae" / "config.json").unlink()
    asked = []

    class Pipe:
        @classmethod
        def from_pretrained(cls, repo, **_options):
            asked.append(repo)
            if repo == "Lightricks/LTX-2":
                raise FileNotFoundError("latent_upsampler/diffusion_pytorch_model.safetensors")
            return SimpleNamespace(vae = source.vae)

    cfg = SimpleNamespace(base_model = "Lightricks/LTX-2", hf_token = None)
    if state == "whole":
        assert _load_pipe_without_transformer(Pipe, cfg, "cpu")[1] is source.vae
        assert asked == ["Lightricks/LTX-2", str(base)]
    else:
        with pytest.raises(FileNotFoundError, match = "latent_upsampler"):
            _load_pipe_without_transformer(Pipe, cfg, "cpu")


def test_a_base_without_the_second_experts_config_is_not_complete(
    two_roots, video_backend, tmp_path
):
    from core.inference.diffusion_families import prefer_ungated_mirror
    from core.inference.video_families import detect_video_family

    family = "wan2.2-t2v-a14b"
    repo = prefer_ungated_mirror(detect_video_family(family, family).base_repo, None)
    source = _tiny_wan(2)
    _base_copy(source, two_roots[0], repo, "a" * 40, 1.0)
    active = _base_copy(source, two_roots[1], repo, "b" * 40, 2.0)
    (active / "transformer_2" / "config.json").unlink()
    names = ["wan_high_noise.safetensors", "wan_low_noise.safetensors"]
    for part, name in zip(("transformer", "transformer_2"), names):
        _write_model(getattr(source, part), tmp_path / name)
    progress, _ = _load_offline(
        str(tmp_path),
        "single_file",
        backend = video_backend,
        gguf_filename = names[0],
        family_override = family,
        speed_mode = "off",
        transformer_quant = "off",
        text_encoder_quant = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")


def test_a_pinned_base_is_never_swapped_for_another_commit(two_roots):
    from core.inference.diffusion_offline_source import offline_base_snapshot, offline_config_source

    original, active = two_roots
    source = _tiny_wan()
    first = _base_copy(source, original, "org/base", "a" * 40, 1.0)
    second = _base_copy(source, original, "org/base", "b" * 40, 2.0)
    third = _base_copy(source, active, "org/base", "c" * 40, 3.0)
    assert offline_base_snapshot(("org/base",), revision = "a" * 40) == str(first)
    assert offline_base_snapshot(("org/base",), revision = "b" * 40) == str(second)
    assert offline_base_snapshot(("org/base",), revision = "c" * 40) is None
    assert offline_base_snapshot(("org/base",), revision = "d" * 40) is None
    config = {"local_files_only": True}
    assert offline_config_source("org/base", revision = "c" * 40, **config) == str(third)
    assert offline_config_source("org/base", revision = "d" * 40, **config) == "org/base"


def test_online_and_local_bases_are_passed_on_unchanged(two_roots, monkeypatch, tmp_path):
    from core.inference.diffusion_offline_source import offline_base_snapshot, offline_config_source

    source = _tiny_wan()
    cached = _base_copy(source, two_roots[1], "org/base", "a" * 40, 1.0)
    assert offline_config_source("org/base", str(cached), local_files_only = False) == "org/base"
    assert offline_config_source("org/base", local_files_only = True) == str(cached)
    source.save_pretrained(tmp_path / "work" / "org" / "base")
    monkeypatch.chdir(tmp_path / "work")
    assert offline_config_source("org/base", local_files_only = True) == "org/base"
    assert offline_base_snapshot(("org/base",)) is None


@pytest.mark.parametrize("companions_in", ["original", "active"])
@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
def test_an_ltx23_file_finds_its_companions_after_a_cache_change(
    two_roots, video_backend, monkeypatch, tmp_path, suffix, companions_in
):
    import json

    from core.inference import video_ltx2
    from core.inference.diffusion_families import prefer_ungated_mirror

    root = two_roots[["original", "active"].index(companions_in)]
    base = _snapshot(root, prefer_ungated_mirror("Lightricks/LTX-2", None), "a" * 40)
    wan = _tiny_wan()
    parts = {
        "scheduler": diffusers.FlowMatchEulerDiscreteScheduler(),
        "tokenizer": wan.tokenizer,
        "text_encoder": wan.text_encoder,
    }
    index = {"_class_name": "LTX2Pipeline"}
    for name, part in parts.items():
        part.save_pretrained(base / name)
        library = "diffusers" if name == "scheduler" else "transformers"
        index[name] = [library, type(part).__name__]
    (base / "model_index.json").write_text(json.dumps(index))
    _tiny_ltx2().save_pretrained(base / "transformer")
    monkeypatch.setattr(video_ltx2, "load_ltx23_connectors", lambda *a, **k: None)
    monkeypatch.setattr(video_ltx2, "load_ltx23_vae", lambda *a, **k: None)
    monkeypatch.setattr(
        video_ltx2, "load_ltx23_audio_vae_and_vocoder", lambda *a, **k: (None, None)
    )
    folder = tmp_path / "files"
    folder.mkdir()
    name = "ltx-2.3-distilled" + suffix
    dit = _tiny_ltx2(**video_ltx2.LTX_2_3_TRANSFORMER_CONFIG_OVERRIDES)
    _write_model(dit, folder / name, prefix = "model.diffusion_model.")
    progress, _ = _load_offline(
        str(folder),
        "gguf" if suffix == ".gguf" else "single_file",
        backend = video_backend,
        gguf_filename = name,
        family_override = "ltx-2",
        speed_mode = "off",
        transformer_quant = "off",
        text_encoder_quant = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")


@pytest.mark.parametrize("companions_in", ["original", "active"])
@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
def test_an_ltx25_file_finds_its_config_after_a_cache_change(
    two_roots, tmp_path, suffix, companions_in
):
    from core.inference.video_ltx25 import load_ltx25_transformer

    root = two_roots[["original", "active"].index(companions_in)]
    source = _tiny_ltx2()
    source.save_pretrained(
        _snapshot(root, "Lightricks/LTX-2.5-Diffusers", "a" * 40) / "transformer"
    )
    path = tmp_path / ("model" + suffix)
    _write_model(source, path, prefix = "model.diffusion_model.")
    loaded = load_ltx25_transformer(
        path,
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        torch_dtype = torch.float32,
        is_gguf = suffix == ".gguf",
        hf_token = None,
        cache_dir = str(two_roots[1]),
        local_files_only = True,
    )
    assert loaded.config.num_layers == 1


@pytest.mark.parametrize("case", ["current", "stale", "partial", "disabled"])
def test_krea_online_reuses_only_the_complete_listed_snapshot(two_roots, monkeypatch, case):
    import json

    from core.inference import diffusion as d

    original, active = two_roots
    mirror = d.prefer_ungated_mirror(KREA2_BASE, None)
    base = _snapshot(original, mirror, "a" * 40)
    source = _tiny_krea2()
    source.save_pretrained(base)
    if case == "partial":
        # Krea still opens the VAE even when the manifest does not declare it.
        (base / "vae" / "diffusion_pytorch_model.safetensors").unlink()
        index = base / "model_index.json"
        content = json.loads(index.read_text())
        del content["vae"]
        index.write_text(json.dumps(content))
    sha = "b" * 40 if case == "stale" else base.name
    # A commit-pinned index lookup in the active folder does not create refs/main there.
    listed = active / base.parent.parent.name / "snapshots" / sha
    listed.mkdir(parents = True)
    (listed / "model_index.json").write_bytes((base / "model_index.json").read_bytes())
    files = [
        SimpleNamespace(rfilename = f.relative_to(base).as_posix(), size = f.stat().st_size)
        for f in base.rglob("*")
        if f.is_file()
    ]
    # Exercise online planning while the Hub transport itself stays offline.
    info = SimpleNamespace(sha = sha, siblings = files, gated = False)
    monkeypatch.setattr(d.hub_reachability, "offline_mode", lambda: False)
    monkeypatch.setattr(d.hub_reachability, "model_info", lambda *a, **kw: info)
    monkeypatch.setenv("UNSLOTH_KREA2_STAGED_ONLINE", "0" if case == "disabled" else "1")
    seen = []

    def assemble(repo, *args, **kwargs):
        seen.append((repo, kwargs["local_files_only"]))
        return source

    monkeypatch.setattr(d, "load_krea2_pipeline", assemble)
    loader = d.DiffusionBackend()
    loader._pick_device_and_dtype = lambda *a, **kw: ("cpu", torch.bfloat16)
    try:
        loader.begin_load(KREA2_BASE, model_kind = "pipeline", text_encoder_quant = "off")
        deadline = time.monotonic() + 60
        while (
            loader.load_progress()["phase"] not in ("error", "ready")
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        progress = loader.load_progress()
        assert progress["phase"] == "ready", progress.get("error")
        assert seen == [(str(base) if case == "current" else mirror, False)]
    finally:
        loader.unload()
