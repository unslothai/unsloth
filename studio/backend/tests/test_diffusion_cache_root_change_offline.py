# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Offline loads after the Hugging Face cache folder is changed in Settings.

huggingface_hub reads HF_HUB_CACHE once at import, so a running server keeps that root as its default while
Studio's own lookups move to the new Settings root. Files cached before the change stay in the original root.
These tests build tiny real pipelines there, switch Settings to an empty root, and load through
DiffusionBackend.begin_load with local_files_only, as an offline reload does."""

import time
from pathlib import Path

import pytest
import torch

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from utils import hf_cache_settings  # noqa: E402

QWEN21_BASE = "Qwen/Qwen-Image-2.1"
QWEN21_HOSTED_REPO = "unsloth/Qwen-Image-2.1-FP8"
QWEN21_HOSTED_FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"
KREA2_BASE = "krea/Krea-2-Turbo"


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
    """The diffusers test fixture for Qwen-Image-2.1, with a local tokenizer."""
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
    """The diffusers test fixture for Krea-2, with a local tokenizer."""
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


def _snapshot(root: Path, repo: str, revision: str) -> Path:
    folder = root / ("models--" + repo.replace("/", "--"))
    (folder / "refs").mkdir(parents = True, exist_ok = True)
    (folder / "refs" / "main").write_text(revision)
    path = folder / "snapshots" / revision
    path.mkdir(parents = True, exist_ok = True)
    return path


def _load_offline(repo: str, **kwargs):
    from core.inference import diffusion as d

    loader = d.DiffusionBackend()
    loader._pick_device_and_dtype = lambda *a, **k: ("cpu", torch.bfloat16)
    loader.begin_load(repo, model_kind = "pipeline", local_files_only = True, **kwargs)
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
    """A hosted-decoder plan's cache: the base without dense VAE weights, the bf16 decoder in ``hosted_root``."""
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


@pytest.mark.parametrize("case", ["current", "stale", "partial", "disabled"])
def test_krea_online_reuses_only_the_complete_listed_snapshot(two_roots, monkeypatch, case):
    import json
    from types import SimpleNamespace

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
