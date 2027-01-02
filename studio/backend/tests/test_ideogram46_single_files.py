# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4.6 from one .safetensors or GGUF file: tiny real models through the real load and a real picture."""

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.diffusion as d
from core.inference import diffusion_content as dc
from core.inference import diffusion_families as fams
from core.inference import diffusion_hub_evidence as evidence

FUSED = ("qkv", "o")
SPLIT = ("q", "k", "v", "o")


def _header_shapes(version: str, parts = FUSED) -> dict:
    """The layer names of the published files, one block."""
    shapes = {
        "adaln_proj.weight": [512, 4608],
        "embed_image_indicator.weight": [2, 4608],
        "final_layer.linear.weight": [128, 4608],
        "input_proj.weight": [4608, 128],
        "llm_cond_norm.weight": [53248],
        "llm_cond_proj.weight": [4608, 53248],
        "t_embedding.mlp_in.weight": [4608, 4608],
        "layers.0.feed_forward.w1.weight": [12288, 4608],
        **{
            f"layers.0.attention.{part}.weight": [13824 if part == "qkv" else 4608, 4608]
            for part in parts
        },
    }
    if version == "4.6":
        shapes["ref_latent_proj.weight"] = [4608, 512]
        shapes["reference_latent_indicator.weight"] = [2, 4608]
    return shapes


def _header_file(path: Path, version: str) -> Path:
    """A sparse file: the real header, no weights on the disk."""
    path.parent.mkdir(parents = True, exist_ok = True)
    shapes = _header_shapes(version)
    if path.suffix == ".gguf":
        out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(shapes), 1))
        text = lambda s: struct.pack("<Q", len(s)) + s.encode()  # noqa: E731
        out += text("general.architecture") + struct.pack("<I", 8) + text("ideogram")
        offset = 0
        for name, shape in shapes.items():
            out += text(name) + struct.pack("<I", len(shape))
            out += struct.pack(f"<{len(shape)}Q", *reversed(shape))
            out += struct.pack("<IQ", 1, offset)
            size = 2
            for dim in shape:
                size *= dim
            offset += (size + 31) // 32 * 32
        head, total = bytes(out), (len(out) + 31) // 32 * 32 + offset
    else:
        header, offset = {}, 0
        for name, shape in shapes.items():
            size = 2
            for dim in shape:
                size *= dim
            header[name] = {
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, offset + size],
            }
            offset += size
        raw = json.dumps(header).encode()
        head, total = struct.pack("<Q", len(raw)) + raw, 8 + len(raw) + offset
    with open(path, "wb") as handle:
        handle.truncate(total)
        handle.write(head)
    return path


@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
@pytest.mark.parametrize("version", ["4", "4.6"])
@pytest.mark.parametrize("name", ["Ideogram4_Transformer", "ideogram_4.6_bf16", "model"])
def test_the_header_names_the_version_for_the_load_and_the_folder_list(
    tmp_path, monkeypatch, suffix, version, name
):
    from hub.services.models import catalog_classification as cc
    from hub.services.models import local_inventory
    from hub.utils.comfy_models import _offer_loose_checkpoint

    monkeypatch.setattr(cc, "_family_buildable_for_listing", lambda *a, **k: True)
    path = _header_file(tmp_path / "Ideogram4" / f"{name}{suffix}", version)
    family = fams.detect_family_for_pick(str(path.parent), path.name)
    assert family.name == f"ideogram-{version}"
    runs = version == "4.6"
    if suffix == ".safetensors":
        assert _offer_loose_checkpoint(path) is runs
    else:
        rows = [m for m in local_inventory._scan_custom_folder(path.parent)]
        tasks = {cc._local_model_task(row) for row in rows}
        assert tasks == {"text-to-image" if runs else cc._UNSUPPORTED_DIFFUSION_TASK}
    validate = lambda: d.DiffusionBackend().validate_load_request(  # noqa: E731
        str(path.parent), gguf_filename = path.name
    )
    if runs:
        assert validate().name == "ideogram-4.6"
    else:
        with pytest.raises(
            ValueError,
            match = "Pick the full repository instead, for example ideogram-ai/ideogram-4-fp8",
        ):
            validate()


@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
@pytest.mark.parametrize("requested", ["ideogram-4", "ideogram-4.6"])
def test_the_header_outranks_a_requested_version(tmp_path, suffix, requested):
    pick = lambda path: d.DiffusionBackend().validate_load_request(  # noqa: E731
        str(path.parent), gguf_filename = path.name, family_override = requested
    )
    assert pick(_header_file(tmp_path / f"new{suffix}", "4.6")).name == "ideogram-4.6"
    with pytest.raises(ValueError, match = "Pick the full repository instead"):
        pick(_header_file(tmp_path / f"old{suffix}", "4"))


def test_a_base_of_ideogram_4_is_refused_for_a_4_6_file(tmp_path):
    path = _header_file(tmp_path / "files" / "model.safetensors", "4.6")
    folders = {}
    for cls in ("Ideogram4Pipeline", "Ideogram46Pipeline"):
        folders[cls] = tmp_path / "ideogram-4" / cls
        folders[cls].mkdir(parents = True)
        (folders[cls] / "model_index.json").write_text(json.dumps({"_class_name": cls}))
    fam = fams.detect_family("", override = "ideogram-4.6")
    assert not d._names_another_ideogram(fam, str(folders["Ideogram46Pipeline"]))
    assert not d._names_another_ideogram(fam, "ideogram-ai/Ideogram-4.6-dev-nf4")
    for base in ("ideogram-ai/ideogram-4-fp8", str(folders["Ideogram4Pipeline"])):
        with pytest.raises(ValueError, match = "is Ideogram 4, and this file is Ideogram 4.6"):
            d.DiffusionBackend().validate_load_request(
                str(path.parent), gguf_filename = path.name, base_repo = base
            )


@pytest.mark.parametrize("dims", ["[1e999, 4608]", '["x", 4608]', "[[1], 2]", "7"])
def test_a_header_with_impossible_shapes_never_raises(tmp_path, dims):
    path = _header_file(tmp_path / "model.safetensors", "4.6")
    raw = path.read_bytes()[8:4000].split(b"}}")[0].decode() + "}}"
    raw = raw.replace("[512, 4608]", dims)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw.encode())
    assert dc.inspect_checkpoint(str(path)).role in (dc.ROLE_UNKNOWN, dc.ROLE_DIT)


@pytest.mark.parametrize("version", ["4", "4.6"])
def test_chat_names_the_images_page_only_for_a_gguf_it_can_load(tmp_path, monkeypatch, version):
    from core.inference.llama_cpp import LlamaCppBackend
    from hub.services.models import catalog_classification as cc

    monkeypatch.setattr(cc, "_family_buildable_for_listing", lambda *a, **k: True)
    path = _header_file(tmp_path / "Ideogram4" / "model.gguf", version)
    pickable = LlamaCppBackend._ambiguous_image_arch_is_pickable(str(path), "someone/Ideogram4")
    assert pickable is (version == "4.6")


def test_diffusers_layout_and_split_projections_are_known_too():
    for parts in (SPLIT, ("to_q", "to_k", "to_v", "to_out.0")):
        for version in ("4", "4.6"):
            info = dc.classify_tensors(_header_shapes(version, parts))
            assert (info.role, info.family) == (dc.ROLE_DIT, f"ideogram-{version}")


@pytest.fixture
def no_verdicts(monkeypatch, tmp_path):
    monkeypatch.setattr(evidence, "_HEADER_VERDICTS", {})
    monkeypatch.setattr(d, "hub_cache_dir", lambda: str(tmp_path))


@pytest.mark.parametrize(
    "repo, name, version",
    [
        ("someone/Ideogram4", "transformer_bf16.safetensors", "4.6"),
        ("someone/Ideogram-4.6-dev-files", "transformer_bf16.safetensors", "4"),
        ("someone/Ideogram4", "model-Q4_K_M.gguf", "4.6"),
    ],
)
def test_a_hub_pick_reads_the_version_from_the_header(
    monkeypatch, no_verdicts, repo, name, version
):
    info = dc.classify_tensors(_header_shapes(version))
    reads = []

    def read(repo_id, filename, *a, **k):
        reads.append(filename)
        return evidence._dit_family(info)

    monkeypatch.setattr(evidence, "read_hub_checkpoint_family", read)
    monkeypatch.setattr(evidence, "read_hub_gguf_family", read)
    for _ in range(2):
        evidence.prefetch_for_pick(repo, name, None, None)
    assert reads == [name]
    assert fams.detect_family_for_pick(repo, name).name == f"ideogram-{version}"


@pytest.mark.parametrize("version", ["4", "4.6"])
def test_the_search_result_and_a_requested_version_follow_the_header(
    monkeypatch, no_verdicts, version
):
    info = dc.classify_tensors(_header_shapes(version))
    monkeypatch.setattr(evidence, "_read_hub_header", lambda *a, **k: info)
    repo, name = "someone/Ideogram-4.6-files", "model.safetensors"
    evidence.prefetch_for_pick(repo, name, "ideogram-4.6", None)
    assert fams.detect_family_for_pick(repo, name, "ideogram-4.6").name == f"ideogram-{version}"
    assert evidence.hub_checkpoint_loads_as_sdxl(repo, name, None) is (version == "4.6")


def test_without_a_header_the_file_name_outranks_the_repository(no_verdicts):
    pick = lambda repo, name: fams.detect_family_for_pick(repo, name).name  # noqa: E731
    assert pick("someone/Ideogram4", "Ideogram4_6_Transformer_bf16.safetensors") == "ideogram-4.6"
    assert pick("someone/Ideogram4", "Ideogram4_Transformer_fp8.safetensors") == "ideogram-4"
    assert pick("someone/Ideogram-4.6-dev", "ideogram_Q4_K_M.gguf") == "ideogram-4.6"


def test_a_card_that_names_ideogram_4_does_not_lend_its_vae_to_4_6(monkeypatch):
    fam = fams.detect_family("", override = "ideogram-4.6")
    monkeypatch.setattr(d, "_remember_companion_base", lambda *a: None)
    for card, base in [
        ("ideogram-ai/ideogram-4-fp8", "ideogram-ai/Ideogram-4.6-dev"),
        ("ideogram-ai/Ideogram-4.6-dev", "ideogram-ai/Ideogram-4.6-dev"),
        ("ideogram-ai/Ideogram-4.6-dev-fp8", "ideogram-ai/Ideogram-4.6-dev-fp8"),
        ("someone/else", "ideogram-ai/Ideogram-4.6-dev"),
    ]:
        monkeypatch.setattr(d, "_hf_base_model", lambda *a, _card = card: _card)
        assert d._resolve_base_repo("someone/Ideogram4", None, fam, None, "a.safetensors") == base


def test_a_vae_file_is_refused_and_the_defaults_are_those_of_4_6():
    with pytest.raises(ValueError, match = "has a VAE of its own"):
        d.DiffusionBackend().validate_load_request(
            "someone/Ideogram-4.6-dev",
            gguf_filename = "ideogram_4.6_bf16.safetensors",
            vae_file = "someone/files:flux2-vae.safetensors",
        )
    fam = fams.detect_family("", override = "ideogram-4.6")
    found = d._generation_defaults_for("someone/Ideogram", "ideogram.safetensors", None, family = fam)
    assert (found["steps"], found["guidance"]) == (12, 1.0)


def test_the_download_is_the_picked_file_and_the_parts_a_picture_needs(monkeypatch, no_verdicts):
    import types

    gb = 1000**3
    makers = {
        "model_index.json": 500,
        "scheduler/scheduler_config.json": 500,
        "text_encoder/config.json": 1500,
        "text_encoder/model.safetensors": 16 * gb,
        "tokenizer/tokenizer.json": 11_000_000,
        "transformer/config.json": 400,
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 10 * gb,
        "vae/config.json": 800,
        "vae/diffusion_pytorch_model.safetensors": 168_000_000,
        "magic_prompt_lora/adapter_model.safetensors": 2 * gb,
    }
    repos = {
        "ideogram-ai/Ideogram-4.6-dev": makers,
        "someone/Ideogram4": {"Ideogram4_6-Q4_K_M.gguf": 6 * gb, "Ideogram4_6-Q8_0.gguf": 10 * gb},
    }

    class _Hub:
        def model_info(self, repo_id, **_k):
            files = [types.SimpleNamespace(rfilename = n, size = s) for n, s in repos[repo_id].items()]
            return types.SimpleNamespace(siblings = files, sha = "abc", gated = False, cardData = {})

    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Hub())
    monkeypatch.setattr(d, "_remember_companion_base", lambda *a: None)
    monkeypatch.setattr(d, "_assert_base_repo_accessible", lambda *a, **k: None)
    plan = d.DiffusionBackend().download_plan(
        "someone/Ideogram4", gguf_filename = "Ideogram4_6-Q4_K_M.gguf", allow_device_probe = False
    )
    files = {name for entry in plan["entries"] for name in entry["files"]}
    assert plan["checkpoint_bytes"] == 6 * gb
    assert 22.1 * gb < plan["total_bytes"] < 22.3 * gb
    assert "Ideogram4_6-Q4_K_M.gguf" in files and "vae/diffusion_pytorch_model.safetensors" in files
    assert not any(name.startswith("magic_prompt_lora/") for name in files)
    assert not any(name.startswith("transformer/diffusion") for name in files)


# ---- tiny real models -------------------------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def _mark(**conf):
    return torch.tensor(list(json.dumps(conf).encode()), dtype = torch.uint8)


def _published_layout(state: dict, parts) -> dict:
    out = {}
    for key, value in state.items():
        stem, _, leaf = key.rpartition("attention.to_")
        if not stem:
            out[key] = value
        elif leaf == "out.0.weight":
            out[f"{stem}attention.o.weight"] = value
        elif parts == SPLIT:
            out[f"{stem}attention.{leaf}"] = value
        elif leaf == "q.weight":
            fused = [state[f"{stem}attention.to_{x}.weight"] for x in "qkv"]
            out[f"{stem}attention.qkv.weight"] = torch.cat(fused)
    return {k: v.contiguous().clone() for k, v in out.items()}


def _in_block(key: str, value) -> bool:
    return key.startswith("layers.") and value.ndim == 2 and "adaln" not in key


def _int8_convrot(state: dict) -> dict:
    from core.inference.diffusion_convrot import build_convrot_hadamard

    out = {}
    for key, value in state.items():
        if not _in_block(key, value):
            out[key] = value
            continue
        wide = value.float()
        rotated = (
            wide.reshape(wide.shape[0], -1, 64) @ build_convrot_hadamard(64).float().T
        ).reshape(wide.shape)
        scale = rotated.abs().amax(1, keepdim = True).clamp_min(1e-8) / 127
        out[key] = torch.round(rotated / scale).clamp(-127, 127).to(torch.int8)
        out[key + "_scale"] = scale
        out[key.removesuffix("weight") + "comfy_quant"] = _mark(
            format = "int8_tensorwise", convrot = True, convrot_groupsize = 64
        )
    out["layers.0.attention.comfy_attention.config"] = _mark(attention = "comfy_kitchen_int8")
    return out


def _fp8_scaled(state: dict) -> dict:
    """One scale per layer, and the layers outside the blocks too."""
    out = {}
    for key, value in state.items():
        if value.ndim != 2 or "indicator" in key:
            out[key] = value
            continue
        scale = value.float().abs().max() / 448
        out[key] = (value.float() / scale).to(torch.float8_e4m3fn)
        out[key + "_scale"] = scale.reshape(())
        out[key.removesuffix("weight") + "comfy_quant"] = _mark(format = "float8_e4m3fn")
    return out


def _write_gguf(path: Path, state: dict, kind: str) -> None:
    gguf = pytest.importorskip("gguf")
    quant = getattr(gguf.GGMLQuantizationType, kind)
    writer = gguf.GGUFWriter(str(path), "ideogram")
    for key, value in state.items():
        array = value.float().numpy()
        if _in_block(key, value):
            writer.add_tensor(key, gguf.quants.quantize(array, quant), raw_dtype = quant)
        else:
            writer.add_tensor(key, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture(scope = "module")
def tiny(tmp_path_factory):
    """(base folder without transformer weights, folder of one-file transformers, folder of the whole model)."""
    from safetensors.torch import save_file
    from test_diffusion_ideogram4_6 import (
        _require_diffusers,
        _require_qwen3_vl,
        _tiny_pipeline,
        _vendored,
    )

    _require_diffusers()
    _require_qwen3_vl()
    tmod, pmod = _vendored()
    root = tmp_path_factory.mktemp("ideogram46")
    pipe = _tiny_pipeline(pmod, tmod)
    dit = pipe.transformer
    table = dit.rotary_emb.inv_freq.clone()
    with torch.no_grad():
        for param in dit.parameters():
            if param.ndim == 2:
                param.normal_(std = 0.05)
    dit.to(torch.bfloat16)
    for folder in ("whole", "base"):
        for part in ("text_encoder", "tokenizer", "vae", "scheduler"):
            getattr(pipe, part).save_pretrained(str(root / folder / part))
        index = {
            "_class_name": "Ideogram46Pipeline",
            "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
        }
        index |= {"scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"]}
        index |= {"text_encoder": ["transformers", "Qwen3VLModel"]}
        index |= {
            "tokenizer": ["transformers", "AutoTokenizer"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        }
        (root / folder / "model_index.json").write_text(json.dumps(index))
    dit.save_pretrained(str(root / "whole" / "transformer"))
    dit.save_config(str(root / "base" / "transformer"))
    state = {k: v for k, v in dit.state_dict().items() if not k.endswith("inv_freq")}
    files = root / "files"
    files.mkdir()
    fused, split = _published_layout(state, FUSED), _published_layout(state, SPLIT)
    save_file(fused, str(files / "bf16-fused.safetensors"))
    save_file(split, str(files / "bf16-split.safetensors"))
    save_file(_int8_convrot(fused), str(files / "int8-fused.safetensors"))
    save_file(_int8_convrot(split), str(files / "int8-split.safetensors"))
    save_file(_fp8_scaled(fused), str(files / "fp8.safetensors"))
    return root, table


def _pictures(backend) -> list:
    import base64
    import io

    np = pytest.importorskip("numpy")
    from PIL import Image

    buffer = io.BytesIO()
    Image.linear_gradient("L").resize((300, 260)).convert("RGB").save(buffer, format = "PNG")
    source = base64.b64encode(buffer.getvalue()).decode()
    common = dict(steps = 2, guidance = 1.0, seed = 0)
    drawn = backend.generate(prompt = "a red cube", width = 256, height = 256, **common)
    edited = backend.generate(
        prompt = "make it green", width = None, height = None, init_image = source, **common
    )
    assert edited["images"][0].size == (300, 260)
    return [np.asarray(result["images"][0]).astype(int) for result in (drawn, edited)]


@pytest.fixture(scope = "module")
def reference(tiny):
    backend = d.DiffusionBackend()
    backend.load_pipeline(str(tiny[0] / "whole"), family_override = "ideogram-4.6")
    try:
        return _pictures(backend)
    finally:
        backend.unload()


@pytest.mark.parametrize(
    "name, most",
    [
        ("bf16-fused.safetensors", 0),
        ("bf16-split.safetensors", 0),
        ("int8-fused.safetensors", 4),
        ("int8-split.safetensors", 4),
        ("fp8.safetensors", 8),
        ("Q8_0.gguf", 4),
        ("Q4_0.gguf", 16),
    ],
)
def test_a_file_draws_and_edits_like_the_whole_model(tiny, reference, name, most):
    import numpy as np

    root, table = tiny
    if name.endswith(".gguf"):
        from safetensors.torch import load_file
        fused = load_file(str(root / "files" / "bf16-fused.safetensors"))
        _write_gguf(root / "files" / name, fused, name.removesuffix(".gguf"))
    backend = d.DiffusionBackend()
    backend.load_pipeline(str(root / "files"), gguf_filename = name, base_repo = str(root / "base"))
    try:
        status = backend.status()
        assert (status["loaded"], status["family"]) == (True, "ideogram-4.6")
        # 4.6 needs the exact table; Ideogram 4's rounded one is far off at its picture positions.
        loaded = backend._state.pipe.transformer.rotary_emb.inv_freq
        assert loaded.dtype == torch.float32 and torch.equal(loaded.cpu(), table)
        for drawn, want in zip(_pictures(backend), reference):
            assert np.abs(want - 128).mean() > 1
            off = np.abs(drawn - want).mean()
            assert off == 0 if most == 0 else 0 < off < most
    finally:
        backend.unload()


@pytest.mark.parametrize(
    "damage, message",
    [
        ("scalar", "does not split into q, k and v"),
        ("rows", "does not split into q, k and v"),
        ("width", "expected shape"),
        ("missing", "some layers of the model are not in it"),
    ],
)
@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
def test_a_file_with_wrong_layers_is_refused_in_words(tiny, tmp_path, damage, message, suffix):
    from safetensors.torch import load_file, save_file

    root, _table = tiny
    state = load_file(str(root / "files" / "bf16-fused.safetensors"))
    key = "layers.0.attention.qkv.weight"
    if damage == "missing":
        del state[key]
    else:
        value = state[key]
        broken = {"scalar": value[0, 0], "rows": value[:-1], "width": value[:, :-32]}[damage]
        state[key] = broken.contiguous().clone()
    path = tmp_path / f"model{suffix}"
    if suffix == ".gguf":
        _write_gguf(path, state, "Q8_0")
    else:
        save_file(state, str(path))
    backend = d.DiffusionBackend()
    with pytest.raises(ValueError, match = message):
        backend.load_pipeline(str(tmp_path), gguf_filename = path.name, base_repo = str(root / "base"))
    assert not backend.status()["loaded"]


def test_a_text_encoder_file_from_another_program_is_used(tiny, reference, tmp_path):
    """Its base has no encoder weights, so the load works only with the picked file."""
    import shutil

    import numpy as np
    from safetensors.torch import load_file, save_file

    root, _table = tiny
    base = tmp_path / "base"
    shutil.copytree(root / "base", base)
    (weights,) = (base / "text_encoder").glob("*.safetensors")
    state = load_file(str(weights))
    weights.unlink()
    renamed = {
        key.replace("language_model.", "model.", 1)
        if key.startswith("language_model.")
        else f"model.{key}": value
        for key, value in state.items()
        if key.startswith(("language_model.", "visual."))
    }
    assert len(renamed) == len(state)
    encoder = tmp_path / "qwen3vl_8b_bf16.safetensors"
    save_file(renamed, str(encoder))
    backend = d.DiffusionBackend()
    backend.load_pipeline(
        str(root / "files"),
        gguf_filename = "bf16-fused.safetensors",
        base_repo = str(base),
        text_encoder_files = [str(encoder)],
    )
    try:
        for drawn, want in zip(_pictures(backend), reference):
            assert np.array_equal(drawn, want)
    finally:
        backend.unload()
