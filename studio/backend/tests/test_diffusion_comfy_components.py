# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ComfyUI encoder and VAE files beside a single-file DiT; key rules must load strictly on CPU."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")

import core.inference.diffusion_comfy_components as C  # noqa: E402


def _save(
    path: Path,
    tensors: dict,
    metadata: dict | None = None,
) -> str:
    path.parent.mkdir(parents = True, exist_ok = True)
    safetensors_torch.save_file(
        {k: v.detach().clone().contiguous() for k, v in tensors.items()},
        str(path),
        metadata = metadata,
    )
    return str(path)


def _quant_blob(conf: dict) -> "torch.Tensor":
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype = torch.uint8)


def test_parse_local_absolute_relative_and_bare(tmp_path):
    models = tmp_path / "ComfyUI" / "models"
    te = _save(models / "text_encoders" / "clip_l.safetensors", {"x": torch.zeros(1)})
    dit_dir = models / "diffusion_models"
    dit_dir.mkdir(parents = True)
    _save(dit_dir / "vae_here.safetensors", {"x": torch.zeros(1)})
    assert C.parse_component_file(te).local_path == str(Path(te).resolve())
    rel = C.parse_component_file("../text_encoders/clip_l.safetensors", model_path = str(dit_dir))
    assert rel.local_path == str(Path(te).resolve())
    bare = C.parse_component_file("vae_here.safetensors", model_path = str(dit_dir))
    assert bare.local_path.endswith("vae_here.safetensors")


def test_status_summary_names_the_supplied_basename_of_a_symlinked_cache_file(tmp_path):
    blob = _save(tmp_path / "blobs" / "0123abcdef", {"x": torch.zeros(1)})
    snap = tmp_path / "snapshots" / "rev" / "ae.safetensors"
    snap.parent.mkdir(parents = True)
    try:
        snap.symlink_to(blob)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    ref = C.parse_component_file(str(snap), what = "vae_file")
    assert ref.local_path == str(Path(blob).resolve())  # loads still read the real file
    assert ref.name == "ae.safetensors"
    assert C.ComponentOverrides(files = {"vae": ref}).summary() == {"vae": "ae.safetensors"}
    rel = C.parse_component_file(
        "../snapshots/rev/ae.safetensors", model_path = str(tmp_path / "blobs")
    )
    assert rel.name == "ae.safetensors"


def test_parse_existing_subpath_under_model_dir_is_local(tmp_path):
    dit_dir = tmp_path / "models" / "diffusion_models"
    two = _save(dit_dir / "components" / "clip_l.safetensors", {"x": torch.zeros(1)})
    three = _save(dit_dir / "unsloth" / "nested" / "ae.safetensors", {"x": torch.zeros(1)})
    trusted = lambda r: r.startswith("unsloth/")
    assert C.parse_component_file(
        "components/clip_l.safetensors", model_path = str(dit_dir), trusted_repo = trusted
    ).local_path == str(Path(two).resolve())
    # A local file shadows the owner/repo/file reading of the same string.
    assert C.parse_component_file(
        "unsloth/nested/ae.safetensors", model_path = str(dit_dir), trusted_repo = trusted
    ).local_path == str(Path(three).resolve())
    hub = C.parse_component_file(
        "unsloth/other/ae.safetensors", model_path = str(dit_dir), trusted_repo = trusted
    )
    assert (hub.repo_id, hub.filename) == ("unsloth/other", "ae.safetensors")


def test_hub_header_reads_one_file(monkeypatch):
    calls = []

    class _Api:
        def parse_safetensors_file_metadata(
            self,
            repo_id,
            filename,
            *,
            token = None,
        ):
            calls.append((repo_id, filename, token))
            tensor = types.SimpleNamespace(dtype = "BF16", shape = [4, 8])
            return types.SimpleNamespace(tensors = {"encoder.block.0.w": tensor})

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    ref = C.ComponentFileRef(
        spec = "unsloth/r/te.safetensors", repo_id = "unsloth/r", filename = "te.safetensors"
    )
    assert C.hub_header(ref, "tok") == {"encoder.block.0.w": {"dtype": "BF16", "shape": [4, 8]}}
    assert calls == [("unsloth/r", "te.safetensors", "tok")]


def test_account_access_resolves_component_references(tmp_path):
    from hub.services.models import account_access

    models = tmp_path / "ComfyUI" / "models"
    te = _save(models / "text_encoders" / "clip_l.safetensors", {"x": torch.zeros(1)})
    dit_dir = models / "diffusion_models"
    dit_dir.mkdir(parents = True)
    request = types.SimpleNamespace(
        model_path = str(dit_dir),
        text_encoder_file = ["../text_encoders/clip_l.safetensors", "unsloth/r/te.safetensors"],
        vae_file = str(models / "vae" / "ae.safetensors"),
    )
    assert account_access.media_component_file_references(request) == [
        str(Path(te).resolve()),
        "unsloth/r",
        str((models / "vae" / "ae.safetensors").resolve()),
    ]
    hub_model = types.SimpleNamespace(
        model_path = "unsloth/FLUX.1-schnell", text_encoder_file = "../x.safetensors", vae_file = None
    )
    assert account_access.media_component_file_references(hub_model) == [None]


def test_parse_refuses_non_safetensors_missing_and_untrusted(tmp_path):
    with pytest.raises(C.ComponentFileError, match = "not a .safetensors"):
        C.parse_component_file(str(tmp_path / "t5.gguf"))
    with pytest.raises(C.ComponentFileError, match = "does not exist"):
        C.parse_component_file(str(tmp_path / "missing.safetensors"))
    with pytest.raises(C.ComponentFileError, match = "relative path"):
        C.parse_component_file("../x.safetensors", model_path = "unsloth/FLUX.1-schnell")
    with pytest.raises(C.ComponentFileError, match = "restricted"):
        C.parse_component_file(
            "someone/repo/te.safetensors", trusted_repo = lambda r: r.startswith("unsloth/")
        )
    hub = C.parse_component_file(
        "unsloth/X-ComfyUI/split_files/te.safetensors",
        trusted_repo = lambda r: r.startswith("unsloth/"),
    )
    assert (hub.repo_id, hub.filename) == ("unsloth/X-ComfyUI", "split_files/te.safetensors")


def test_normalize_text_encoder_files():
    assert C.normalize_text_encoder_files(None) == []
    assert C.normalize_text_encoder_files(" a.safetensors ") == ["a.safetensors"]
    assert C.normalize_text_encoder_files(["a", "a", " ", "b"]) == ["a", "b"]
    with pytest.raises(C.ComponentFileError):
        C.normalize_text_encoder_files(["a", "b", "c", "d", "e"])


@pytest.mark.parametrize(
    "keys, kind",
    [
        (
            [
                "text_model.encoder.layers.0.mlp.fc1.weight",
                "text_model.embeddings.token_embedding.weight",
            ],
            "clip_l",
        ),
        (["encoder.block.0.layer.0.SelfAttention.q.weight", "shared.weight"], "t5"),
        (
            [
                "encoder.block.0.layer.0.SelfAttention.q.weight",
                "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight",
                "shared.weight",
            ],
            "umt5",
        ),
        (["model.layers.0.self_attn.q_norm.weight", "model.embed_tokens.weight"], "qwen3"),
        (
            ["model.layers.0.self_attn.q_proj.weight", "visual.blocks.0.attn.qkv.weight"],
            "qwen2_5_vl",
        ),
        (
            ["model.layers.0.self_attn.q_norm.weight", "model.visual.blocks.0.attn.qkv.weight"],
            "qwen3_vl",
        ),
        (["model.layers.0.self_attn.q_proj.weight", "tekken_model"], "mistral3"),
        (
            [
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.pre_feedforward_layernorm.weight",
            ],
            "gemma2",
        ),
        (["model.layers.0.self_attn.q_proj.weight"], "llama"),
        (["decoder.conv_in.weight"], None),
    ],
)
def test_classify_text_encoder(keys, kind):
    assert C.classify_text_encoder(keys) == kind


def test_classify_clip_g_by_width():
    keys = [
        "text_model.encoder.layers.0.mlp.fc1.weight",
        "text_model.embeddings.token_embedding.weight",
    ]
    shapes = {"text_model.embeddings.token_embedding.weight": [49408, 1280]}
    assert C.classify_text_encoder(keys, shapes) == "clip_g"


@pytest.mark.parametrize(
    "keys, kind",
    [
        (["decoder.up.0.block.0.conv1.weight", "encoder.down.0.block.0.conv1.weight"], "ldm_kl"),
        (["decoder.upsamples.0.residual.0.gamma", "encoder.downsamples.0.residual.0.gamma"], "wan"),
        (
            [
                "decoder.upsamples.0.upsamples.0.residual.0.gamma",
                "encoder.downsamples.0.downsamples.1.resample.1.weight",
            ],
            "wan_nested",
        ),
        (["decoder.up_blocks.0.resnets.0.conv1.weight"], "diffusers"),
        (["model.layers.0.self_attn.q_proj.weight"], None),
    ],
)
def test_classify_vae(keys, kind):
    assert C.classify_vae(keys) == kind


def test_match_keys_vl_nest_strict_and_dead_lm_head():
    expected = {
        "model.language_model.embed_tokens.weight": (10, 4),
        "model.language_model.layers.0.self_attn.q_proj.weight": (4, 4),
        "model.language_model.norm.weight": (4,),
        "model.visual.blocks.0.attn.qkv.weight": (12, 4),
    }
    comfy = {
        "model.embed_tokens.weight": (10, 4),
        "model.layers.0.self_attn.q_proj.weight": (4, 4),
        "model.norm.weight": (4,),
        "model.visual.blocks.0.attn.qkv.weight": (12, 4),
        "lm_head.weight": (10, 4),  # trimmed by the family: dead
    }
    km = C.match_keys(comfy, expected)
    assert km.rule == "nest_language_model"
    assert km.dead_unexpected == ["lm_head.weight"]
    # Qwen2.5-VL keeps its vision tower at the top level in ComfyUI files.
    comfy25 = {
        ("visual." + k[len("model.visual.") :] if k.startswith("model.visual.") else k): v
        for k, v in comfy.items()
    }
    assert C.match_keys(comfy25, expected).rule == "nest_language_model"


def test_match_keys_refuses_missing_extra_and_shape():
    expected = {"layers.0.w.weight": (4, 4), "norm.weight": (4,)}
    with pytest.raises(C.ComponentFileError, match = "missing"):
        C.match_keys({"model.layers.0.w.weight": (4, 4)}, expected)
    with pytest.raises(C.ComponentFileError, match = "unexpected"):
        C.match_keys(
            {"layers.0.w.weight": (4, 4), "norm.weight": (4,), "extra.weight": (1,)}, expected
        )
    with pytest.raises(C.ComponentFileError, match = "shape"):
        C.match_keys({"layers.0.w.weight": (4, 8), "norm.weight": (4,)}, expected)


def test_match_keys_tied_lm_head_may_be_missing():
    expected = {"model.embed_tokens.weight": (10, 4), "lm_head.weight": (10, 4)}
    km = C.match_keys(
        {"model.embed_tokens.weight": (10, 4)}, expected, tied_missing = ("lm_head.weight",)
    )
    assert km.dead_missing == ["lm_head.weight"]
    with pytest.raises(C.ComponentFileError):
        C.match_keys({"model.embed_tokens.weight": (10, 4)}, expected)


def _tiny_clip():
    cfg = transformers.CLIPTextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        max_position_embeddings = 16,
        projection_dim = 32,
    )
    torch.manual_seed(0)
    return cfg, transformers.CLIPTextModel(cfg).eval()


def test_clip_l_full_clip_export_loads_strictly_and_matches(tmp_path):
    cfg, ref = _tiny_clip()
    state = {k: v for k, v in ref.state_dict().items() if not k.endswith("position_ids")}
    # A full-CLIP export also carries the projection and logit scale CLIPTextModel never reads.
    state["text_projection.weight"] = torch.randn(32, 32)
    state["logit_scale"] = torch.tensor(4.6)
    path = _save(
        tmp_path / "clip_l.safetensors", {k: v.to(torch.float16) for k, v in state.items()}
    )
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.CLIPTextModel, config = cfg, dtype = torch.float32
    )
    ids = torch.tensor([[1, 5, 9, 2]])
    with torch.no_grad():
        got = enc(input_ids = ids).last_hidden_state
        want = ref.to(torch.float16).float()(input_ids = ids).last_hidden_state
    assert torch.allclose(got, want, atol = 1e-5)


def test_a_published_clip_l_loads_under_every_transformers(tmp_path):
    """The published file nests its layers under text_model; newer transformers do not."""
    cfg, ref = _tiny_clip()
    state = {"text_model." + k.removeprefix("text_model."): v for k, v in ref.state_dict().items()}
    path = _save(tmp_path / "clip_l.safetensors", state)
    assert C.classify_text_encoder(state) == "clip_l"
    got = C.build_text_encoder(
        path, encoder_cls = transformers.CLIPTextModel, config = cfg, dtype = torch.float32
    ).state_dict()
    for key, value in ref.state_dict().items():
        assert torch.equal(got[key], value), key


def _tiny_vision_language(name):
    if not hasattr(transformers, f"{name}Model"):
        pytest.skip(f"this transformers has no {name}")
    text = dict(
        vocab_size = 32,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    if name == "Qwen3_5":
        text["layer_types"] = ["linear_attention"]
    vision = dict(
        depth = 1,
        hidden_size = 32,
        intermediate_size = 64,
        num_heads = 2,
        out_hidden_size = 64,
        num_position_embeddings = 16,
    )
    if name == "Qwen3VL":
        vision["deepstack_visual_indexes"] = [0]
    cfg = getattr(transformers, f"{name}Config")(text_config = text, vision_config = vision)
    torch.manual_seed(0)
    cls = getattr(transformers, f"{name}Model")
    return cls, cfg, cls(cfg).state_dict()


@pytest.mark.parametrize("name, kind", [("Qwen3VL", "qwen3_vl"), ("Qwen3_5", "qwen3_5")])
def test_a_text_encoder_saved_without_its_outer_model_prefix_loads(tmp_path, name, kind):
    """unsloth/Krea-2-Turbo-FP8 and unsloth/MOSS-Image-SFT-FP8: language_model.layers.*, visual.*"""
    cls, cfg, state = _tiny_vision_language(name)
    assert any(k.startswith("language_model.layers.") for k in state)
    assert C.classify_text_encoder(state) == kind
    path = _save(tmp_path / "text_encoder.safetensors", state)
    assert C.validate_component_specs([path], None, model_path = None)
    got = C.build_text_encoder(path, encoder_cls = cls, config = cfg, dtype = torch.float32)
    for key, value in state.items():
        assert torch.equal(got.state_dict()[key], value), key


def test_qwen35_text_encoder_leaves_out_only_its_next_token_branch(tmp_path):
    """The published qwen3.5_9b files: the encoder class has no layers for mtp.*, and transformers skips it too."""
    cls, cfg, ref = _tiny_vision_language("Qwen3_5")
    state = {"model." + k: v for k, v in ref.items()}
    said = []
    logger = types.SimpleNamespace(info = lambda text, *args: said.append(text % args))

    def load(
        extra,
        cls = cls,
        cfg = cfg,
        state = state,
    ):
        path = _save(tmp_path / "qwen3.5_9b_bf16.safetensors", {**state, **extra})
        return C.build_text_encoder(
            path, encoder_cls = cls, config = cfg, dtype = torch.float32, logger = logger
        )

    mtp = {"mtp.fc.weight": torch.ones(64, 128), "mtp.norm.weight": torch.ones(64)}
    got = load(mtp).state_dict()
    assert got.keys() == ref.keys()
    for key, value in ref.items():
        assert torch.equal(got[key], value), key
    assert any("left out 2 weights that Qwen3_5Model does not use, e.g. mtp." in m for m in said)
    for other in ("mtpx.fc.weight", "model.mtp.fc.weight", "extra.weight"):
        with pytest.raises(C.ComponentFileError, match = "1 unexpected"):
            load({other: torch.ones(2, 2)})
    qwen3, qwen3_ref = _tiny_qwen3()
    with pytest.raises(C.ComponentFileError, match = "2 unexpected"):
        load(mtp, transformers.Qwen3Model, qwen3, qwen3_ref.state_dict())


def _tiny_mistral3():
    cfg = transformers.Mistral3Config(
        text_config = dict(
            model_type = "mistral",
            vocab_size = 32,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 40,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 8,
        ),
        vision_config = dict(
            model_type = "pixtral",
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            image_size = 28,
            patch_size = 14,
        ),
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.Mistral3ForConditionalGeneration(cfg).eval()
    flat = {}
    for key, value in model.state_dict().items():
        key = key.removeprefix("model.").removeprefix("language_model.")
        if not key.startswith(("vision_tower.", "multi_modal_projector.", "lm_head.")):
            key = "model." + key
        flat[key] = value
    return cfg, model, flat


def _layer_of(key):
    return int(key.split(".")[2]) if key.startswith("model.layers.") else -1


@pytest.mark.parametrize("layers", [30, 33])
@pytest.mark.parametrize("parts", ["all", "no vision, no norm"])
def test_a_flux2_dev_text_encoder_file_with_only_the_layers_it_reads(tmp_path, layers, parts):
    """The published Mistral files stop after layer 30 of 40; the fp8 and fp4 ones also lack vision and norm."""
    cfg, ref, flat = _tiny_mistral3()
    state = {k: v for k, v in flat.items() if _layer_of(k) < layers and k != "lm_head.weight"}
    if parts != "all":
        state = {
            k: v for k, v in state.items() if k.startswith("model.") and k != "model.norm.weight"
        }
    path = _save(tmp_path / "mistral_3_small_flux2.safetensors", state)
    said = []
    logger = types.SimpleNamespace(info = lambda text, *args: said.append(text % args))
    encoder = C.build_text_encoder(
        path,
        encoder_cls = transformers.Mistral3ForConditionalGeneration,
        config = cfg,
        dtype = torch.float32,
        trim_lm_head = True,
        family = "flux.2-dev",
        logger = logger,
    )
    assert cfg.text_config.num_hidden_layers == 40
    ids = torch.tensor([[1, 5, 9, 2, 0, 0]])
    asked = dict(input_ids = ids, attention_mask = (ids > 0).long())
    with torch.no_grad():
        got = encoder(**asked, output_hidden_states = True, use_cache = False).hidden_states
        want = ref(**asked, output_hidden_states = True, use_cache = False).hidden_states
    for layer in (10, 20, 30):
        assert torch.equal(got[layer], want[layer]), layer
    assert any(f"first {layers} of 40 text layers" in line for line in said)


@pytest.mark.parametrize(
    "fault", ["29 layers", "a gap", "one layer weight", "half a vision part", "family"]
)
def test_a_text_encoder_file_cut_elsewhere_is_refused(tmp_path, fault):
    cfg, _, flat = _tiny_mistral3()
    last = 29 if fault == "29 layers" else 30
    state = {k: v for k, v in flat.items() if _layer_of(k) < last and k != "lm_head.weight"}
    if fault == "a gap":
        state = {k: v for k, v in state.items() if _layer_of(k) != 7}
    elif fault == "one layer weight":
        del state["model.layers.29.mlp.up_proj.weight"]
    elif fault == "half a vision part":
        del state[next(k for k in state if k.startswith("vision_tower."))]
    path = _save(tmp_path / "mistral.safetensors", state)
    with pytest.raises(C.ComponentFileError, match = "missing"):
        C.build_text_encoder(
            path,
            encoder_cls = transformers.Mistral3ForConditionalGeneration,
            config = cfg,
            dtype = torch.float32,
            trim_lm_head = True,
            family = None if fault == "family" else "flux.2-dev",
        )


def _tiny_t5():
    cfg = transformers.T5Config(
        vocab_size = 64,
        d_model = 32,
        d_kv = 8,
        d_ff = 64,
        num_layers = 2,
        num_heads = 4,
        feed_forward_proj = "gated-gelu",
        is_encoder_decoder = False,
        use_cache = False,
    )
    torch.manual_seed(0)
    return cfg, transformers.T5EncoderModel(cfg).eval()


def test_t5_legacy_scaled_fp8_dequantizes_strictly(tmp_path):
    cfg, ref = _tiny_t5()
    state = dict(ref.state_dict())
    out = {}
    dequant_ref = {}
    for key, value in state.items():
        if key.endswith(".weight") and value.ndim == 2 and ".block." in key:
            scale = value.abs().max() / 448.0
            codes = (value / scale).to(torch.float8_e4m3fn)
            out[key] = codes
            out[key[: -len(".weight")] + ".scale_weight"] = scale.reshape(())
            dequant_ref[key] = codes.float() * scale
        else:
            out[key] = value
    out["scaled_fp8"] = torch.zeros(0, dtype = torch.float8_e4m3fn)
    path = _save(tmp_path / "t5xxl_fp8_e4m3fn_scaled.safetensors", out)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.T5EncoderModel, config = cfg, dtype = torch.float32
    )
    loaded = enc.state_dict()
    for key, want in dequant_ref.items():
        assert torch.equal(loaded[key], want), key
    assert enc.encoder.embed_tokens.weight.data_ptr() == enc.shared.weight.data_ptr()
    ids = torch.tensor([[3, 7, 11, 1]])
    with torch.no_grad():
        cos = torch.nn.functional.cosine_similarity(
            enc(input_ids = ids).last_hidden_state.flatten(),
            ref(input_ids = ids).last_hidden_state.flatten(),
            dim = 0,
        )
    assert cos > 0.99


def _tiny_qwen3():
    cfg = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 32,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    return cfg, transformers.Qwen3Model(cfg).eval()


def _convrot_int8(weight: "torch.Tensor", group: int):
    from core.inference.diffusion_convrot import build_convrot_hadamard

    h = build_convrot_hadamard(group, device = weight.device, dtype = torch.float32)
    rows, cols = weight.shape
    rotated = (weight.float().reshape(rows, cols // group, group) @ h.T).reshape(rows, cols)
    scale = rotated.abs().amax(dim = 1, keepdim = True) / 127.0
    codes = torch.round(rotated / scale).clamp(-127, 127).to(torch.int8)
    return codes, scale.reshape(rows)


@pytest.mark.parametrize("fmt", ["int8_tensorwise", "float8_e4m3fn"])
def test_comfy_encoder_cache_blob_keeps_scales(tmp_path, monkeypatch, fmt):
    from core.inference.diffusion_comfy_quant import scan_comfy_quant

    pytest.importorskip("accelerate")
    cfg, ref = _tiny_qwen3()
    stem = "model.layers.0.mlp.down_proj"
    out = {"model." + k: v for k, v in ref.state_dict().items()}
    weight = out[stem + ".weight"]
    conf = {"format": fmt}
    if fmt == "int8_tensorwise":
        conf.update(convrot = True, convrot_groupsize = 16)
        codes, scale = _convrot_int8(weight, 16)
    else:
        scale = weight.abs().max() / 448.0
        codes = (weight / scale).to(torch.float8_e4m3fn)
    out[stem + ".weight"] = codes
    out[stem + ".weight_scale"] = scale
    out[stem + ".comfy_quant"] = _quant_blob(conf)
    blob = _save(tmp_path / "blobs" / ("a" * 64), out)
    regular = _save(tmp_path / "regular.safetensors", out)
    monkeypatch.delenv("UNSLOTH_COMFY_COMPONENT_BLOBS", raising = False)
    assert scan_comfy_quant(blob) is None

    def build(path):
        return C.build_text_encoder(
            path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.float32
        )

    expected = build(regular)
    got = build(blob)
    layer = got.layers[0].mlp.down_proj
    if fmt == "int8_tensorwise":
        assert layer.weight.dtype == torch.int8
        assert torch.equal(layer.weight_scale.flatten(), scale)
    else:
        assert torch.equal(layer.weight, codes.float() * scale)
    assert C.resident_bytes(blob) == C.resident_bytes(regular)
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3]])
        assert torch.equal(got(ids).last_hidden_state, expected(ids).last_hidden_state)
    monkeypatch.setenv("UNSLOTH_COMFY_COMPONENT_BLOBS", "0")
    assert not C.quant_layers(blob)


def test_comfy_symlinked_component_checks_quant_declaration(tmp_path, monkeypatch):
    stem = "model.layers.0.mlp.down_proj"
    blob = _save(
        tmp_path / "blobs" / "abc123",
        {
            stem + ".weight": torch.zeros(8, 8, dtype = torch.int8),
            stem + ".comfy_quant": _quant_blob({"format": "int8_tensorwise"}),
            "model.layers.0.self_attn.q_norm.weight": torch.ones(8),
        },
    )
    link = tmp_path / "qwen.safetensors"
    try:
        link.symlink_to(blob)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    monkeypatch.delenv("UNSLOTH_COMFY_COMPONENT_BLOBS", raising = False)
    with pytest.raises(C.ComponentFileError, match = "weight_scale is missing"):
        C.validate_component_specs([str(link)], None, model_path = None)


def test_qwen3_comfy_layout_int8_convrot_stays_int8(tmp_path):
    cfg, ref = _tiny_qwen3()
    group = 16
    out = {}
    for key, value in ref.state_dict().items():
        comfy_key = "model." + key  # ComfyUI keeps the causal-LM naming
        if ".mlp." in key and key.endswith(".weight"):
            codes, scale = _convrot_int8(value, group)
            stem = comfy_key[: -len(".weight")]
            out[comfy_key] = codes
            out[stem + ".weight_scale"] = scale
            out[stem + ".comfy_quant"] = _quant_blob(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
            )
        else:
            out[comfy_key] = value.to(torch.bfloat16)
    path = _save(tmp_path / "qwen_3_4b_int8_convrot.safetensors", out)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.bfloat16
    )
    assert type(enc.layers[0].mlp.gate_proj).__name__ == "Int8ConvRotLinear"
    assert enc.layers[0].mlp.gate_proj.weight.dtype == torch.int8
    assert getattr(enc, "_unsloth_te_prequant_scheme", None) == "int8"
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        got = enc(input_ids = ids).last_hidden_state.float()
        want = ref.to(torch.bfloat16)(input_ids = ids).last_hidden_state.float()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim = 0)
    assert cos > 0.98


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_comfy_convrot_avoids_unscaled_fp16_overflow(tmp_path, dtype):
    cfg, ref = _tiny_qwen3()
    out = {"model." + k: v for k, v in ref.state_dict().items()}
    stem = "model.layers.0.mlp.down_proj"
    weight = torch.full_like(out[stem + ".weight"], 0.125)
    codes, scale = _convrot_int8(weight, 16)
    out[stem + ".weight"] = codes
    out[stem + ".weight_scale"] = scale
    out[stem + ".comfy_quant"] = _quant_blob(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
    )
    path = _save(tmp_path / "qwen3_int8.safetensors", out)

    enc = C.build_text_encoder(path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = dtype)
    layer = enc.layers[0].mlp.down_proj
    assert layer.weight.dtype == torch.int8 and layer.weight_scale.dtype == torch.float32
    # 128 * 8 * 127 overflows half. The scaled product is exactly 128.
    x = torch.full((1, 2, cfg.intermediate_size), 8.0, dtype = dtype)
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, weight.to(dtype)))
    assert layer.scale_weight_first == (dtype == torch.float16)


def test_int8_convrot_encoder_releases_the_file_once_its_weights_are_repointed(tmp_path):
    """Re-point tensors with .data =, or a view keeps the file mapped (undeletable on Windows)."""
    import gc
    import os
    import sys

    cfg, ref = _tiny_qwen3()
    group = 16
    out = {}
    for key, value in ref.state_dict().items():
        comfy_key = "model." + key
        if ".mlp." in key and key.endswith(".weight"):
            codes, scale = _convrot_int8(value, group)
            stem = comfy_key[: -len(".weight")]
            out[comfy_key] = codes
            out[stem + ".weight_scale"] = scale
            out[stem + ".comfy_quant"] = _quant_blob(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
            )
        else:
            out[comfy_key] = value.to(torch.bfloat16)
    path = _save(tmp_path / "qwen_3_4b_int8_convrot.safetensors", out)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.bfloat16
    )
    expected = {k: v.clone() for k, v in enc.state_dict().items()}
    for tensor in list(enc.parameters()) + list(enc.buffers()):
        tensor.data = tensor.data.clone()  # the pinned copy, as the group pinner re-points it
    gc.collect()
    if sys.platform.startswith("linux"):
        real = os.path.realpath(path)
        with open("/proc/self/maps", encoding = "utf-8") as fh:
            assert not any(line.rstrip().endswith(real) for line in fh)
    os.remove(path)
    for key, value in enc.state_dict().items():
        assert torch.equal(value, expected[key]), key


def test_qwen3_bf16_strip_model_prefix_and_dead_lm_head(tmp_path):
    cfg, ref = _tiny_qwen3()
    out = {"model." + k: v for k, v in ref.state_dict().items()}
    out["lm_head.weight"] = torch.randn(64, 64)
    path = _save(tmp_path / "qwen_3_4b.safetensors", out)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.float32
    )
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.allclose(
            enc(input_ids = ids).last_hidden_state, ref(input_ids = ids).last_hidden_state
        )


@pytest.mark.parametrize(
    "conf",
    [
        {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": 256},
        # Block formats load (below), but a layer not stored as one is refused naming the format.
        {"format": "nvfp4"},
        {"format": "mxfp8"},
    ],
)
def test_unsupported_comfy_quant_formats_refused_by_name(tmp_path, conf):
    out = {
        "model.layers.0.mlp.down_proj.weight": torch.zeros(8, 8, dtype = torch.int8),
        "model.layers.0.mlp.down_proj.weight_scale": torch.ones(8),
        "model.layers.0.mlp.down_proj.comfy_quant": _quant_blob(conf),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(8),
    }
    path = _save(tmp_path / "te_quant.safetensors", out)
    with pytest.raises(C.ComponentFileError, match = conf["format"]):
        C.quant_layers(path)
    with pytest.raises(C.ComponentFileError, match = conf["format"]):
        C.validate_component_specs([path], None, model_path = None)


def _comfy_fp8mixed_qwen3(ref: "torch.nn.Module") -> tuple[dict, dict]:
    """Writes the layout via the independent encoder; returns each key's dense weight."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_comfy_block_encoders", Path(__file__).with_name("test_diffusion_comfy_block.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ENCODERS = module.ENCODERS

    out, want = {}, {}
    for key, value in ref.state_dict().items():
        comfy_key = "model." + key
        stem = comfy_key[: -len(".weight")]
        fmt = None
        if key.endswith(".weight") and value.dim() == 2 and "embed" not in key:
            fmt = (
                "nvfp4"
                if ".mlp.gate_proj" in key or ".mlp.up_proj" in key or ".self_attn.k_proj" in key
                else "mxfp8"
                if ".mlp.down_proj" in key
                else "float8_e4m3fn"
            )
        if fmt is None:
            out[comfy_key] = value.to(torch.bfloat16)
        elif fmt == "float8_e4m3fn":
            scale = value.abs().amax().float() / 448.0
            out[comfy_key] = (value.float() / scale).to(torch.float8_e4m3fn)
            out[stem + ".weight_scale"] = scale.reshape(())
            want[key] = out[comfy_key].float() * scale
        else:
            encode, reference = ENCODERS[fmt]
            enc = encode(value)
            for suffix, tensor in enc.items():
                out[comfy_key if suffix == "weight" else f"{stem}.{suffix}"] = tensor
            want[key] = reference(enc)
        if fmt is not None:
            out[stem + ".comfy_quant"] = _quant_blob({"format": fmt})
    return out, want


def test_qwen3_comfy_fp8mixed_with_nvfp4_and_mxfp8_dequantizes(tmp_path):
    """nvfp4 Linears pack two columns per byte, so their packed weight is half the logical width."""
    cfg, ref = _tiny_qwen3()
    out, want = _comfy_fp8mixed_qwen3(ref)
    path = _save(tmp_path / "qwen_3_8b_fp8mixed.safetensors", out)
    formats = {layer.format for layer in C.quant_layers(path).values()}
    assert formats == {"nvfp4", "mxfp8", "float8_e4m3fn"}
    assert C.validate_component_specs([path], None, model_path = None)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.float32
    )
    state = enc.state_dict()
    for key, dense in want.items():
        assert state[key].shape == dense.shape, key
        assert torch.equal(state[key], dense.to(torch.float32)), key
    # The same model with the reference weights gives the same hidden states.
    expected = transformers.Qwen3Model(cfg).eval()
    # Unquantized tensors are stored bf16.
    expected.load_state_dict(
        {**{k: v.to(torch.bfloat16).float() for k, v in ref.state_dict().items()}, **want}
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        assert torch.equal(
            enc(input_ids = ids).last_hidden_state, expected(input_ids = ids).last_hidden_state
        )
    # Priced at the logical (dense) size, not the packed one.
    dense_bytes = sum(v.numel() for k, v in ref.state_dict().items()) * 2
    assert C.resident_bytes(path, dtype_itemsize = 2) == dense_bytes


def test_wrong_class_refused_with_diagnostics(tmp_path):
    cfg, ref = _tiny_clip()
    path = _save(tmp_path / "clip.safetensors", dict(ref.state_dict()))
    qcfg, _ = _tiny_qwen3()
    with pytest.raises(C.ComponentFileError, match = "does not fit"):
        C.build_text_encoder(
            path, encoder_cls = transformers.Qwen3Model, config = qcfg, dtype = torch.float32
        )


def _ldm_vae_header(
    ch = 32,
    mult = (1, 2),
    z = 4,
    layers = 2,
) -> dict:
    """The original (``ae.safetensors``) LDM VAE naming for a tiny config."""
    t: dict = {}

    def conv(
        name,
        o,
        i,
        k = 3,
    ):
        t[name + ".weight"] = (o, i, k, k)
        t[name + ".bias"] = (o,)

    def norm(name, c):
        t[name + ".weight"] = (c,)
        t[name + ".bias"] = (c,)

    def res(name, i, o):
        norm(name + ".norm1", i)
        conv(name + ".conv1", o, i)
        norm(name + ".norm2", o)
        conv(name + ".conv2", o, o)
        if i != o:
            conv(name + ".nin_shortcut", o, i, 1)

    def attn(name, c):
        norm(name + ".norm", c)
        for p in ("q", "k", "v", "proj_out"):
            conv(f"{name}.{p}", c, c, 1)

    chans = [ch * m for m in mult]
    conv("encoder.conv_in", ch, 3)
    prev = ch
    for i, c in enumerate(chans):
        for j in range(layers):
            res(f"encoder.down.{i}.block.{j}", prev, c)
            prev = c
        if i != len(chans) - 1:
            conv(f"encoder.down.{i}.downsample.conv", c, c)
    res("encoder.mid.block_1", prev, prev)
    attn("encoder.mid.attn_1", prev)
    res("encoder.mid.block_2", prev, prev)
    norm("encoder.norm_out", prev)
    conv("encoder.conv_out", 2 * z, prev)
    conv("decoder.conv_in", chans[-1], z)
    res("decoder.mid.block_1", chans[-1], chans[-1])
    attn("decoder.mid.attn_1", chans[-1])
    res("decoder.mid.block_2", chans[-1], chans[-1])
    prev = chans[-1]
    for i in reversed(range(len(chans))):
        c = chans[i]
        for j in range(layers + 1):
            res(f"decoder.up.{i}.block.{j}", prev, c)
            prev = c
        if i != 0:
            conv(f"decoder.up.{i}.upsample.conv", c, c)
    norm("decoder.norm_out", prev)
    conv("decoder.conv_out", 3, prev)
    return t


def _tiny_kl_config():
    return {
        "in_channels": 3,
        "out_channels": 3,
        "down_block_types": ["DownEncoderBlock2D"] * 2,
        "up_block_types": ["UpDecoderBlock2D"] * 2,
        "block_out_channels": [32, 64],
        "layers_per_block": 2,
        "latent_channels": 4,
        "norm_num_groups": 32,
        "use_quant_conv": False,
        "use_post_quant_conv": False,
    }


def test_ldm_ae_vae_loads_strictly_into_autoencoderkl(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    header = _ldm_vae_header()
    state = {k: torch.randn(shape) * 0.02 for k, shape in header.items()}
    path = _save(tmp_path / "ae.safetensors", state)
    vae = C.build_vae(
        path, vae_cls = diffusers.AutoencoderKL, config = _tiny_kl_config(), dtype = torch.float32
    )
    loaded = vae.state_dict()
    assert torch.equal(loaded["encoder.conv_in.weight"], state["encoder.conv_in.weight"])
    assert torch.equal(
        loaded["encoder.mid_block.attentions.0.to_q.weight"],
        state["encoder.mid.attn_1.q.weight"].squeeze(-1).squeeze(-1),
    )
    with torch.no_grad():
        assert vae.decode(torch.randn(1, 4, 8, 8)).sample.shape == (1, 3, 16, 16)


def test_flux2_vae_with_the_quant_convs_inside_the_halves(tmp_path):
    """The published flux2-vae.safetensors for FLUX.2 klein: encoder.quant_conv, decoder.post_quant_conv."""
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "AutoencoderKLFlux2"):
        pytest.skip("this diffusers has no FLUX.2 VAE")
    cls = diffusers.AutoencoderKLFlux2
    config = dict(_tiny_kl_config(), use_quant_conv = True, use_post_quant_conv = True)
    torch.manual_seed(0)
    state = {k: torch.randn(shape) * 0.02 for k, shape in _ldm_vae_header().items()}
    own = {
        k: torch.randn(v.shape) if v.is_floating_point() else v
        for k, v in cls.from_config(config).state_dict().items()
        if k.startswith(("bn.", "quant_conv.", "post_quant_conv."))
    }
    halves = {"quant_conv": "encoder.quant_conv", "post_quant_conv": "decoder.post_quant_conv"}
    nested = {
        f"{halves.get(k.split('.')[0], k.split('.')[0])}.{k.split('.', 1)[1]}": v
        for k, v in own.items()
    }

    def load(name, weights):
        path = _save(tmp_path / name, {**state, **weights})
        return C.build_vae(path, vae_cls = cls, config = config, dtype = torch.float32)

    got, want = load("flux2-vae.safetensors", nested), load("top.safetensors", own)
    assert sum(".quant_conv." in k or ".post_quant_conv." in k for k in nested) == 4
    for key, value in want.state_dict().items():
        assert torch.equal(got.state_dict()[key], value), key
    for key in own:
        assert torch.equal(got.state_dict()[key], own[key]), key
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        z = got.encode(x).latent_dist.mode()
        assert torch.equal(z, want.encode(x).latent_dist.mode())
        assert torch.equal(got.decode(z).sample, want.decode(z).sample)
    for name, change, words in (
        ("gone", {}, "1 missing"),
        ("short", {"decoder.post_quant_conv.bias": torch.zeros(2)}, "1 shape mismatches"),
    ):
        rest = {k: v for k, v in nested.items() if k != "decoder.post_quant_conv.bias"}
        with pytest.raises(C.ComponentFileError, match = words):
            load(f"{name}.safetensors", {**rest, **change})


def test_vae_missing_tensor_refused(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    header = _ldm_vae_header()
    header.pop("decoder.conv_out.weight")
    path = _save(tmp_path / "ae.safetensors", {k: torch.zeros(s) for k, s in header.items()})
    with pytest.raises(C.ComponentFileError, match = "missing"):
        C.build_vae(
            path, vae_cls = diffusers.AutoencoderKL, config = _tiny_kl_config(), dtype = torch.float32
        )


def test_wan_nested_vae_names_and_time_axis_squeeze():
    state = {
        "encoder.downsamples.0.downsamples.0.residual.0.gamma": 0,
        "encoder.downsamples.0.downsamples.1.residual.2.weight": 1,
        "encoder.downsamples.0.downsamples.2.resample.1.weight": 2,
        "decoder.upsamples.1.upsamples.0.shortcut.bias": 3,
        "decoder.upsamples.1.upsamples.3.time_conv.weight": 4,
        "decoder.middle.0.residual.6.weight": 5,
        "decoder.middle.2.residual.3.gamma": 6,
        "decoder.middle.1.to_qkv.weight": 7,
        "encoder.head.2.bias": 8,
        "decoder.conv1.weight": 9,
        "conv1.weight": 10,
        "conv2.bias": 11,
    }
    got = C._convert_wan_nested_vae(state)
    assert got == {
        "encoder.down_blocks.0.resnets.0.norm1.gamma": 0,
        "encoder.down_blocks.0.resnets.1.conv1.weight": 1,
        "encoder.down_blocks.0.downsampler.resample.1.weight": 2,
        "decoder.up_blocks.1.resnets.0.conv_shortcut.bias": 3,
        "decoder.up_blocks.1.upsampler.time_conv.weight": 4,
        "decoder.mid_block.resnets.0.conv2.weight": 5,
        "decoder.mid_block.resnets.1.norm2.gamma": 6,
        "decoder.mid_block.attentions.0.to_qkv.weight": 7,
        "encoder.conv_out.bias": 8,
        "decoder.conv_in.weight": 9,
        "quant_conv.weight": 10,
        "post_quant_conv.bias": 11,
    }
    fitted = C.fit_conv_shapes(
        {"a": torch.zeros(4, 2, 1, 3, 3), "b": torch.zeros(4, 2, 1, 3, 3)}, {"a": (4, 2, 3, 3)}
    )
    assert tuple(fitted["a"].shape) == (4, 2, 3, 3) and tuple(fitted["b"].shape) == (4, 2, 1, 3, 3)


FLUX_INDEX = {
    "text_encoder": ["transformers", "CLIPTextModel"],
    "text_encoder_2": ["transformers", "T5EncoderModel"],
    "vae": ["diffusers", "AutoencoderKL"],
    "transformer": ["diffusers", "FluxTransformer2DModel"],
}


def _hdr(*keys, shape = (4, 4)):
    return {k: {"dtype": "BF16", "shape": list(shape)} for k in keys}


def test_assign_flux_clip_t5_vae_in_any_order():
    t5 = (
        C.ComponentFileRef("t5"),
        _hdr("encoder.block.0.layer.0.SelfAttention.q.weight", "shared.weight"),
    )
    clip = (C.ComponentFileRef("clip"), _hdr("text_model.encoder.layers.0.mlp.fc1.weight"))
    ae = (C.ComponentFileRef("ae"), _hdr("decoder.up.0.block.0.conv1.weight"))
    assigned, kinds = C.assign_components(
        [t5, clip], ae, C.component_classes_from_index(FLUX_INDEX)
    )
    assert {c: r.spec for c, r in assigned.items()} == {
        "text_encoder_2": "t5",
        "text_encoder": "clip",
        "vae": "ae",
    }
    assert kinds["vae"] == "ldm_kl"


def test_assign_refuses_wrong_family_and_double_slot():
    classes = C.component_classes_from_index(FLUX_INDEX)
    qwen = (C.ComponentFileRef("qwen_3_4b"), _hdr("model.layers.0.self_attn.q_norm.weight"))
    with pytest.raises(C.ComponentFileError, match = "qwen3 text encoder"):
        C.assign_components([qwen], None, classes, family = "flux.1")
    t5 = (
        C.ComponentFileRef("t5"),
        _hdr("encoder.block.0.layer.0.SelfAttention.q.weight", "shared.weight"),
    )
    with pytest.raises(C.ComponentFileError, match = "already taken"):
        C.assign_components([t5, t5], None, classes)
    wan = (C.ComponentFileRef("wan"), _hdr("decoder.upsamples.0.residual.0.gamma"))
    with pytest.raises(C.ComponentFileError, match = "AutoencoderKL"):
        C.assign_components([], wan, classes)


def test_resident_bytes_prices_int8_at_stored_size_and_fp8_dequantized(tmp_path):
    out = {
        "a.weight": torch.zeros(64, 64, dtype = torch.int8),
        "a.weight_scale": torch.ones(64),
        "a.comfy_quant": _quant_blob(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
        ),
        "b.weight": torch.zeros(64, 64, dtype = torch.float8_e4m3fn),
        "b.weight_scale": torch.ones(()),
        "b.comfy_quant": _quant_blob({"format": "float8_e4m3fn"}),
        "c.weight": torch.zeros(64, dtype = torch.bfloat16),
    }
    path = _save(tmp_path / "te.safetensors", out)
    assert C.resident_bytes(path, dtype_itemsize = 2) == (64 * 64 + 64 * 4) + 64 * 64 * 2 + 64 * 2


def test_planner_replaces_scanned_component_with_supplied_file(tmp_path):
    from core.inference.diffusion import DiffusionBackend

    base = tmp_path / "base"
    _save(
        base / "text_encoder" / "model.safetensors",
        {"w": torch.zeros(1024, 1024, dtype = torch.bfloat16)},
    )
    _save(
        base / "vae" / "diffusion_pytorch_model.safetensors",
        {"w": torch.zeros(512, 512, dtype = torch.bfloat16)},
    )
    (base / "model_index.json").write_text("{}")
    supplied = _save(
        tmp_path / "te.safetensors", {"w": torch.zeros(2048, 1024, dtype = torch.bfloat16)}
    )
    ov = C.ComponentOverrides(
        files = {"text_encoder": C.ComponentFileRef(supplied, local_path = supplied)},
        paths = {"text_encoder": supplied},
        classes = {"text_encoder": "Qwen3Model"},
    )
    token = C.set_active_component_overrides(ov)
    try:
        scanned, scanned_te, got, got_te = DiffusionBackend._supplied_component_mib(
            str(base), None, torch.bfloat16
        )
    finally:
        C.reset_active_component_overrides(token)
    assert (scanned, scanned_te, got, got_te) == (2, 2, 4, 4)
    assert DiffusionBackend._supplied_component_mib(str(base), None, torch.bfloat16) is None


def test_te_prequant_kwargs_inject_supplied_and_skip_precast(monkeypatch):
    import core.inference.diffusion_te_prequant as tp

    sentinel = object()
    ov = C.ComponentOverrides(
        files = {"text_encoder": C.ComponentFileRef("x")}, paths = {"text_encoder": "x"}, classes = {}
    )
    ov.modules["text_encoder"] = sentinel
    monkeypatch.setattr(
        tp,
        "te_prequant_sources_for_base",
        lambda *a, **k: {
            "text_encoder": types.SimpleNamespace(kind = "repo", location = "r", filename = "f")
        },
    )

    def _boom(*a, **k):
        raise AssertionError("the pre-cast encoder must not load for a supplied component")

    monkeypatch.setattr(tp, "load_prequant_text_encoder", _boom)
    token = C.set_active_component_overrides(ov)
    try:
        got = tp.te_prequant_pipe_kwargs(
            types.SimpleNamespace(name = "qwen-image-2.1"),
            "base",
            te_quant_mode = "fp8",
            target = None,
            dtype = None,
        )
    finally:
        C.reset_active_component_overrides(token)
    assert got == {"text_encoder": sentinel}
    assert tp.supplied_component_pipe_kwargs("base", dtype = None) == {}


def test_te_quant_auto_does_not_recast_supplied_encoder():
    from core.inference.diffusion import _te_quant_for_supplied_encoders

    assert _te_quant_for_supplied_encoders(None) == "none"
    assert _te_quant_for_supplied_encoders("auto") == "none"
    assert _te_quant_for_supplied_encoders("fp8") == "fp8"


def test_request_model_normalizes_and_validates():
    from models.inference import DiffusionLoadRequest

    req = DiffusionLoadRequest(model_path = "/x", text_encoder_file = " /a.safetensors ", vae_file = " ")
    assert req.text_encoder_file == ["/a.safetensors"] and req.vae_file is None
    assert req.supplied_text_encoder_files() == ["/a.safetensors"]
    with pytest.raises(Exception):
        DiffusionLoadRequest(
            model_path = "/x", text_encoder_file = ["/a.safetensors", "/a.safetensors"]
        )
    assert DiffusionLoadRequest(model_path = "/x").supplied_text_encoder_files() is None


def test_validate_load_request_refuses_pipeline_kind_and_missing_files(tmp_path):
    from core.inference.diffusion import DiffusionBackend

    fam = types.SimpleNamespace(name = "flux.1", single_file_is_pipeline = False, pipeline_only = False)
    with pytest.raises(ValueError, match = "single-file or GGUF"):
        DiffusionBackend._validate_component_files(
            fam, "pipeline", "unsloth/FLUX.1-schnell", ["/x.safetensors"], None
        )
    with pytest.raises(ValueError, match = "does not exist"):
        DiffusionBackend._validate_component_files(
            fam, "gguf", str(tmp_path), [str(tmp_path / "nope.safetensors")], None
        )
    sdxl = types.SimpleNamespace(name = "sdxl", single_file_is_pipeline = True, pipeline_only = False)
    with pytest.raises(ValueError, match = "whole-pipeline"):
        DiffusionBackend._validate_component_files(
            sdxl, "single_file", str(tmp_path), None, "/v.safetensors"
        )
    vae_as_te = _save(
        tmp_path / "ae.safetensors", {"decoder.up.0.block.0.conv1.weight": torch.zeros(2, 2)}
    )
    with pytest.raises(ValueError, match = "pass it as vae_file"):
        DiffusionBackend._validate_component_files(fam, "gguf", str(tmp_path), [vae_as_te], None)


def test_supplied_int8_encoder_reported_as_int8_without_a_request():
    from core.inference.diffusion_precision import quantize_text_encoders

    encoder = torch.nn.Linear(2, 2)
    encoder._unsloth_te_prequant_scheme = "int8"
    pipe = types.SimpleNamespace(text_encoder = encoder)
    outcome = quantize_text_encoders(pipe, types.SimpleNamespace(device = "cpu"), mode = None)
    assert outcome.mode == "int8" and "supplied file" in outcome.reason
    # A dense encoder with no request stays unreported, exactly as before.
    assert (
        quantize_text_encoders(
            types.SimpleNamespace(text_encoder = torch.nn.Linear(2, 2)), None, mode = None
        ).mode
        is None
    )


def test_mixed_supplied_int8_encoder_still_reported():
    from core.inference.diffusion_precision import quantize_text_encoders

    int8 = torch.nn.Linear(2, 2)
    int8._unsloth_te_prequant_scheme = "int8"
    pipe = types.SimpleNamespace(text_encoder = torch.nn.Linear(2, 2), text_encoder_2 = int8)
    outcome = quantize_text_encoders(pipe, types.SimpleNamespace(device = "cpu"), mode = None)
    assert outcome.mode == "int8" and "text_encoder_2 only" in outcome.reason


def test_hub_repo_ids_names_only_hub_specs(tmp_path):
    te = _save(tmp_path / "clip_l.safetensors", {"x": torch.zeros(1)})
    assert C.hub_repo_ids(
        [te, "unsloth/A/te.safetensors", "unsloth/A/te2.safetensors"],
        "unsloth/B/vae/ae.safetensors",
        model_path = str(tmp_path),
    ) == ("unsloth/A", "unsloth/B")


def test_quantized_hub_vae_refused_at_planning(tmp_path, monkeypatch):
    vae = _save(
        tmp_path / "hub" / "ae.safetensors",
        {k: torch.zeros(shape) for k, shape in _ldm_vae_header().items()},
    )
    monkeypatch.setattr(
        C, "quant_layers", lambda path: {"decoder.conv_in": object()} if path == vae else {}
    )
    with pytest.raises(C.ComponentFileError, match = "quantized VAE"):
        C.plan_component_overrides(
            text_encoder_files = [],
            vae_file = "unsloth/R/ae.safetensors",
            model_path = None,
            model_index = {"vae": ["diffusers", "AutoencoderKL"]},
            resolve_hub = lambda ref: vae,
        )


def _base_with_configs(
    tmp_path,
    te_cfg,
    vae_cfg = None,
):
    base = tmp_path / "base"
    te_cfg.save_pretrained(base / "text_encoder")
    if vae_cfg is not None:
        (base / "vae").mkdir(parents = True)
        (base / "vae" / "config.json").write_text(
            json.dumps({"_class_name": "AutoencoderKL", **vae_cfg}), encoding = "utf-8"
        )
    return str(base)


def _overrides(
    paths: dict,
    classes: dict,
    kinds: dict | None = None,
):
    refs = {c: C.ComponentFileRef(spec = p, local_path = p) for c, p in paths.items()}
    return C.ComponentOverrides(files = refs, paths = dict(paths), classes = classes, kinds = kinds or {})


def test_verify_fit_refuses_wrong_size_encoder_before_load(tmp_path):
    cfg, ref = _tiny_qwen3()
    path = _save(
        tmp_path / "qwen3.safetensors", {"model." + k: v for k, v in ref.state_dict().items()}
    )
    big = transformers.Qwen3Config(
        **{**cfg.to_dict(), "hidden_size": 128, "num_attention_heads": 8}
    )
    ok = _overrides({"text_encoder": path}, {"text_encoder": "Qwen3Model"})
    C.verify_override_fit(ok, base = _base_with_configs(tmp_path / "a", cfg), local_files_only = True)
    with pytest.raises(C.ComponentFileError, match = "does not fit"):
        C.verify_override_fit(
            ok, base = _base_with_configs(tmp_path / "b", big), local_files_only = True
        )


def test_verify_fit_checks_vae_from_header_only(tmp_path):
    pytest.importorskip("diffusers")
    cfg, _ = _tiny_qwen3()
    header = _ldm_vae_header()
    good = _save(tmp_path / "ae.safetensors", {k: torch.zeros(s) for k, s in header.items()})
    header.pop("decoder.conv_out.weight")
    bad = _save(tmp_path / "ae_bad.safetensors", {k: torch.zeros(s) for k, s in header.items()})
    base = _base_with_configs(tmp_path, cfg, _tiny_kl_config())
    classes = {"vae": "AutoencoderKL"}
    C.verify_override_fit(
        _overrides({"vae": good}, classes, {"vae": "ldm_kl"}), base = base, local_files_only = True
    )
    with pytest.raises(C.ComponentFileError, match = "does not fit"):
        C.verify_override_fit(
            _overrides({"vae": bad}, classes, {"vae": "ldm_kl"}), base = base, local_files_only = True
        )


def test_verify_fit_refuses_recasting_a_stored_int8_encoder(tmp_path):
    cfg, ref = _tiny_qwen3()
    out = {}
    for key, value in ref.state_dict().items():
        comfy_key = "model." + key
        if ".mlp." in key and key.endswith(".weight"):
            codes, scale = _convrot_int8(value, 16)
            stem = comfy_key[: -len(".weight")]
            out[comfy_key], out[stem + ".weight_scale"] = codes, scale
            out[stem + ".comfy_quant"] = _quant_blob(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
            )
        else:
            out[comfy_key] = value.to(torch.bfloat16)
    path = _save(tmp_path / "q_int8.safetensors", out)
    base = _base_with_configs(tmp_path, cfg)
    overrides = _overrides({"text_encoder": path}, {"text_encoder": "Qwen3Model"})
    for ok in (None, "auto", "int8"):
        C.verify_override_fit(overrides, base = base, local_files_only = True, text_encoder_quant = ok)
    with pytest.raises(C.ComponentFileError, match = "cannot be re-cast to fp8"):
        C.verify_override_fit(overrides, base = base, local_files_only = True, text_encoder_quant = "fp8")
    for dense in ("none", "off"):
        with pytest.raises(C.ComponentFileError, match = "cannot be re-cast to dense"):
            C.verify_override_fit(
                overrides, base = base, local_files_only = True, text_encoder_quant = dense
            )


def test_memory_plan_prices_hosted_precast_only_for_unsupplied_slots(monkeypatch):
    import core.inference.diffusion as D
    import core.inference.diffusion_te_prequant as P

    src = types.SimpleNamespace(kind = "path", location = __file__)
    monkeypatch.setattr(
        P,
        "te_prequant_sources_for_base",
        lambda *a, **k: {"text_encoder": src, "text_encoder_2": src},
    )
    full = D.DiffusionBackend._precast_text_encoder_mib(
        types.SimpleNamespace(name = "flux"), "b", None, "fp8"
    )
    one = D.DiffusionBackend._precast_text_encoder_mib(
        types.SimpleNamespace(name = "flux"), "b", None, "fp8", skip_components = ("text_encoder",)
    )
    both = D.DiffusionBackend._precast_text_encoder_mib(
        types.SimpleNamespace(name = "flux"),
        "b",
        None,
        "fp8",
        skip_components = ("text_encoder", "text_encoder_2"),
    )
    assert (
        full[1] == ("text_encoder", "text_encoder_2")
        and one[1] == ("text_encoder_2",)
        and both is None
    )


def test_hidream_standalone_llama_slot_refused_by_name():
    ref = C.ComponentFileRef(spec = "llama.safetensors", local_path = "llama.safetensors")
    header = {
        "model.layers.0.self_attn.q_proj.weight": {"shape": [4, 4]},
        "model.embed_tokens.weight": {"shape": [4, 4]},
    }
    with pytest.raises(C.ComponentFileError, match = "loads text_encoder_4 from its own repo"):
        C.assign_components(
            [(ref, header)], None, {"text_encoder_4": "LlamaForCausalLM"}, family = "hidream-i1"
        )


def test_resolve_hub_all_fetches_every_hub_file_in_one_call(tmp_path, monkeypatch):
    vae = _save(
        tmp_path / "hub" / "ae.safetensors",
        {k: torch.zeros(shape) for k, shape in _ldm_vae_header().items()},
    )
    monkeypatch.setattr(C, "quant_layers", lambda path: {})
    calls = []

    def _all(refs):
        calls.append([(r.repo_id, r.filename) for r in refs])
        return [vae for _ in refs]

    out = C.plan_component_overrides(
        text_encoder_files = [],
        vae_file = "unsloth/R/ae.safetensors",
        model_path = None,
        model_index = {"vae": ["diffusers", "AutoencoderKL"]},
        resolve_hub = lambda ref: pytest.fail("per-file resolve used"),
        resolve_hub_all = _all,
    )
    assert calls == [[("unsloth/R", "ae.safetensors")]]
    assert out.paths[C.COMPONENT_VAE] == vae


def test_local_klein_base_with_supplied_convrot_encoder(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from core.inference.diffusion import DiffusionBackend

    cfg, ref = _tiny_qwen3()
    base = Path(_base_with_configs(tmp_path, cfg))
    index = {
        "_class_name": "Flux2KleinPipeline",
        "text_encoder": ["transformers", "Qwen3ForCausalLM"],
        "transformer": ["diffusers", "Flux2Transformer2DModel"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    (base / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    (base / "scheduler").mkdir()
    scheduler = base / "scheduler" / "scheduler_config.json"
    scheduler.write_text("{}", encoding = "utf-8")
    out = {"model." + key: value for key, value in ref.state_dict().items()}
    stem = "model.layers.0.mlp.down_proj"
    out[stem + ".weight"], out[stem + ".weight_scale"] = _convrot_int8(out[stem + ".weight"], 16)
    out[stem + ".comfy_quant"] = _quant_blob(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
    )
    path = _save(tmp_path / "qwen3.safetensors", out)
    backend = DiffusionBackend()
    pick = dict(
        repo_id = "unsloth/FLUX.2-klein-4B-GGUF",
        gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
        family_override = "flux.2-klein",
        base_repo = str(base),
    )
    monkeypatch.delenv("UNSLOTH_COMFY_LOCAL_BASE", raising = False)
    with pytest.raises(ValueError, match = "Local base_repo"):
        backend.validate_load_request(**pick)
    with pytest.raises(ValueError, match = "Local base_repo"):
        backend.validate_load_request(**pick, text_encoder_files = ["unsloth/Example/te.safetensors"])
    pick["text_encoder_files"] = [path]
    assert backend.validate_load_request(**pick).name == "flux.2-klein"
    with monkeypatch.context() as legacy:
        legacy.setenv("UNSLOTH_COMFY_LOCAL_BASE", "0")
        with pytest.raises(ValueError, match = "Local base_repo"):
            backend.validate_load_request(**pick)
    index["text_encoder_2"] = ["transformers", "Qwen3ForCausalLM"]
    (base / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    with pytest.raises(ValueError, match = "Local base_repo"):
        backend.validate_load_request(**pick)
    del index["text_encoder_2"]
    (base / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    scheduler.unlink()
    with pytest.raises(ValueError, match = "Local base_repo"):
        backend.validate_load_request(**pick)
    scheduler.write_text("{}", encoding = "utf-8")
    cfg.hidden_size *= 2
    cfg.save_pretrained(base / "text_encoder")
    with pytest.raises(ValueError, match = "does not fit"):
        backend.validate_load_request(**pick)
    (base / "text_encoder" / "config.json").unlink()
    with pytest.raises(ValueError):
        backend.validate_load_request(**pick)


def test_local_base_with_supplied_vae_still_needs_the_encoder(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.delenv("UNSLOTH_COMFY_LOCAL_BASE", raising = False)
    cfg, encoder = _tiny_qwen3()
    base = Path(_base_with_configs(tmp_path, cfg, _tiny_kl_config()))
    index = {
        "_class_name": "ZImagePipeline",
        "text_encoder": ["transformers", "Qwen3Model"],
        "vae": ["diffusers", "AutoencoderKL"],
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
    }
    (base / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    vae = _save(
        tmp_path / "ae.safetensors", {k: torch.zeros(s) for k, s in _ldm_vae_header().items()}
    )
    pick = dict(
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q4_K_M.gguf",
        family_override = "z-image",
        base_repo = str(base),
        vae_file = vae,
    )
    backend = DiffusionBackend()
    with pytest.raises(ValueError, match = "Local base_repo"):
        backend.validate_load_request(**pick)
    _save(base / "text_encoder" / "model.safetensors", encoder.state_dict())
    assert backend.validate_load_request(**pick).name == "z-image"
