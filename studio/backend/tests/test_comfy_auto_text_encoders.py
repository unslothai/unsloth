# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A DiT in a ComfyUI tree takes its text encoder from text_encoders/ (unslothai/unsloth#8950)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")  # the strict fit builds the encoder under init_empty_weights

import core.inference.diffusion_comfy_components as C  # noqa: E402

INDEX = {"text_encoder": ["transformers", "Qwen3Model"], "vae": ["diffusers", "AutoencoderKL"]}


def _cfg(hidden = 64):
    return transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = hidden,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 32,
        tie_word_embeddings = False,
    )


def _encoder_file(
    path: Path,
    hidden = 64,
    int8 = False,
    convrot = False,
) -> str:
    torch.manual_seed(0)
    state = transformers.Qwen3Model(_cfg(hidden)).state_dict()
    out = {}
    for key, value in state.items():
        name = "model." + key
        if int8 and ".mlp." in key and key.endswith(".weight"):
            stem = name[: -len(".weight")]
            out[name] = torch.zeros(value.shape, dtype = torch.int8)
            out[stem + ".weight_scale"] = torch.ones(value.shape[0])
            conf = {"format": "int8_tensorwise"}
            if convrot:
                conf.update(convrot = True, convrot_groupsize = 16)
            blob = json.dumps(conf).encode()
            out[stem + ".comfy_quant"] = torch.tensor(list(blob), dtype = torch.uint8)
        else:
            out[name] = value.to(torch.bfloat16)
    path.parent.mkdir(parents = True, exist_ok = True)
    safetensors_torch.save_file({k: v.contiguous() for k, v in out.items()}, str(path))
    return str(path)


def _vae_file(path: Path) -> str:
    path.parent.mkdir(parents = True, exist_ok = True)
    safetensors_torch.save_file({"decoder.up.0.block.0.conv1.weight": torch.zeros(4, 4)}, str(path))
    return str(path)


def _base(tmp_path: Path, hidden = 64) -> str:
    base = tmp_path / "base"
    _cfg(hidden).save_pretrained(base / "text_encoder")
    (base / "model_index.json").write_text(json.dumps(INDEX), encoding = "utf-8")
    return str(base)


def _fits(base: str, quant = None):
    return lambda o: C.verify_override_fit(
        o, base = base, local_files_only = True, text_encoder_quant = quant
    )


def _comfy_tree(tmp_path: Path) -> Path:
    models = tmp_path / "ComfyUI" / "models"
    for name in ("diffusion_models", "text_encoders", "vae", "loras", "checkpoints"):
        (models / name).mkdir(parents = True, exist_ok = True)
    (models / "diffusion_models" / "dit.safetensors").write_bytes(b"x")
    return models


def test_text_encoder_folders_of_the_dits_own_layout(tmp_path):
    from hub.utils.comfy_models import comfy_text_encoder_files

    models = _comfy_tree(tmp_path)
    te = _encoder_file(models / "text_encoders" / "qwen_3_4b.safetensors")
    legacy = _encoder_file(models / "clip" / "sub" / "t5.safetensors")
    (models / "text_encoders" / "notes.txt").write_text("x")
    found = comfy_text_encoder_files(models / "diffusion_models" / "dit.safetensors")
    assert [str(p) for p in found] == [te, legacy]
    assert comfy_text_encoder_files(models / "text_encoders" / "qwen_3_4b.safetensors") == ()
    (tmp_path / "plain").mkdir()
    assert comfy_text_encoder_files(tmp_path / "plain" / "dit.safetensors") == ()
    deep = models / "diffusion_models" / "a" / "b" / "c" / "dit.safetensors"
    assert [str(p) for p in comfy_text_encoder_files(deep)] == [te, legacy]


def test_a_dit_folder_listed_by_extra_model_paths_finds_its_tree(tmp_path, monkeypatch):
    import hub.storage.scan_folders as scan_folders
    from hub.utils.comfy_models import comfy_text_encoder_files

    # macOS tmp lives under the denied /private/var; the denylist is not what this test checks.
    monkeypatch.setattr(scan_folders, "is_denied_system_path", lambda path: False)

    models = _comfy_tree(tmp_path)
    te = _encoder_file(models / "text_encoders" / "qwen_3_4b.safetensors")
    shared = tmp_path / "shared" / "dits"
    shared.mkdir(parents = True)
    (models.parent / "extra_model_paths.yaml").write_text(
        f"shared:\n  diffusion_models: {shared}\n", encoding = "utf-8"
    )
    dit = shared / "dit.safetensors"
    assert comfy_text_encoder_files(dit) == ()
    assert [str(p) for p in comfy_text_encoder_files(dit, [models.parent])] == [te]


def test_the_one_fitting_encoder_is_picked(tmp_path):
    base = _base(tmp_path)
    good = _encoder_file(tmp_path / "te" / "qwen_3_4b.safetensors")
    wrong_size = _encoder_file(tmp_path / "te" / "qwen_3_8b.safetensors", hidden = 128)
    vae = _vae_file(tmp_path / "te" / "ae.safetensors")
    junk = tmp_path / "te" / "broken.safetensors"
    junk.write_bytes(b"not a safetensors file")
    picked = C.pick_comfy_text_encoders(
        [wrong_size, vae, str(junk), good], model_index = INDEX, fits = _fits(base)
    )
    assert picked == [good]


def test_dense_beats_int8_and_a_tie_falls_back_to_the_base_repo(tmp_path):
    base = _base(tmp_path)
    dense = _encoder_file(tmp_path / "te" / "qwen_3_4b.safetensors")
    int8 = _encoder_file(tmp_path / "te" / "qwen_3_4b_int8.safetensors", int8 = True)
    assert C.pick_comfy_text_encoders([int8, dense], model_index = INDEX, fits = _fits(base)) == [dense]
    twin = _encoder_file(tmp_path / "te" / "qwen_3_4b_finetune.safetensors")
    assert C.pick_comfy_text_encoders([dense, twin], model_index = INDEX, fits = _fits(base)) == []


def test_auto_scheme_family_never_takes_a_dense_file(tmp_path):
    base = _base(tmp_path)
    dense = _encoder_file(tmp_path / "te" / "qwen3vl_8b_bf16.safetensors")
    plain = _encoder_file(tmp_path / "te" / "qwen3vl_8b_int8.safetensors", int8 = True)
    convrot = _encoder_file(
        tmp_path / "te" / "qwen3vl_8b_int8_convrot.safetensors", int8 = True, convrot = True
    )
    kwargs = dict(model_index = INDEX, fits = _fits(base), auto_scheme = "int8")
    # Plain int8 dequantizes on load, so it is as large in memory as the dense file.
    assert C.pick_comfy_text_encoders([dense, plain], **kwargs) == []
    assert C.pick_comfy_text_encoders([dense, plain, convrot], **kwargs) == [convrot]
    assert C.pick_comfy_text_encoders([convrot], **{**kwargs, "auto_scheme": "fp8"}) == []


def test_an_explicit_precision_the_file_cannot_take_skips_it(tmp_path):
    base = _base(tmp_path)
    int8 = _encoder_file(tmp_path / "te" / "qwen3_int8.safetensors", int8 = True, convrot = True)
    assert (
        C.pick_comfy_text_encoders([int8], model_index = INDEX, fits = _fits(base, quant = "fp8")) == []
    )


def _backend_pick(
    tmp_path,
    monkeypatch,
    *,
    env = None,
    kind = "single_file",
):
    from core.inference import diffusion

    models = _comfy_tree(tmp_path)
    te = _encoder_file(models / "text_encoders" / "qwen_3_4b.safetensors")
    base = _base(tmp_path)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_DIFFUSION_COMFY_TEXT_ENCODERS", env)
    fam = types.SimpleNamespace(
        name = "z-image", single_file_is_pipeline = False, pipeline_only = False, te_quant_auto = None
    )
    picked = diffusion.DiffusionBackend._comfy_text_encoders(
        diffusion.DiffusionBackend.__new__(diffusion.DiffusionBackend),
        fam,
        kind,
        str(models / "diffusion_models"),
        "dit.safetensors",
        base,
        None,
        local_files_only = True,
    )
    return picked, te


def test_backend_takes_the_comfy_encoder_for_a_local_dit(tmp_path, monkeypatch):
    picked, te = _backend_pick(tmp_path, monkeypatch)
    assert picked == [str(Path(te))]


@pytest.mark.parametrize("confirmed, takes_comfy", [(False, True), (True, False)])
def test_an_automatic_default_takes_the_comfy_encoder_until_its_hosted_file_is_confirmed(
    tmp_path, monkeypatch, confirmed, takes_comfy
):
    from core.inference import diffusion, diffusion_te_prequant as tp

    models = _comfy_tree(tmp_path)
    te = _encoder_file(models / "text_encoders" / "qwen_2.5_vl_7b_fp8_scaled.safetensors")
    base = _base(tmp_path)
    fam = types.SimpleNamespace(
        name = "qwen-image", single_file_is_pipeline = False, pipeline_only = False, te_quant_auto = "int8"
    )
    hosted = {"text_encoder": object()}
    monkeypatch.setattr(tp, "te_prequant_sources_for_base", lambda *a, **k: hosted)
    monkeypatch.setattr(tp, "te_prequant_sources_confirmed", lambda sources, **k: confirmed)
    backend = diffusion.DiffusionBackend.__new__(diffusion.DiffusionBackend)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a: None, raising = False)
    picked = diffusion.DiffusionBackend._comfy_text_encoders(
        backend,
        fam,
        "single_file",
        str(models / "diffusion_models"),
        "dit.safetensors",
        base,
        None,
        local_files_only = True,
    )
    assert picked == ([str(Path(te))] if takes_comfy else [])


@pytest.mark.parametrize("env, kind", [("0", "single_file"), (None, "pipeline")])
def test_backend_opt_out_and_pipeline_loads_keep_the_base_repo(tmp_path, monkeypatch, env, kind):
    picked, _ = _backend_pick(tmp_path, monkeypatch, env = env, kind = kind)
    assert picked == []


def test_download_plan_drops_the_base_encoder_a_comfy_file_replaces(tmp_path, monkeypatch):
    from core.inference import diffusion

    models = tmp_path / "ComfyUI" / "models"
    for name in ("diffusion_models", "text_encoders", "vae", "loras"):
        (models / name).mkdir(parents = True, exist_ok = True)
    (models / "diffusion_models" / "z_image_turbo_bf16.safetensors").write_bytes(b"x")
    _encoder_file(models / "text_encoders" / "qwen_3_4b.safetensors")
    base = _base(tmp_path)
    seen = {}

    def _estimate(*args, **kwargs):
        seen.update(kwargs)
        return 0, []

    monkeypatch.setattr(
        diffusion.DiffusionBackend, "_estimate_download_bytes", staticmethod(_estimate)
    )
    monkeypatch.setattr(diffusion, "_resolve_base_repo", lambda *a, **k: base)
    backend = diffusion.DiffusionBackend.__new__(diffusion.DiffusionBackend)
    backend.download_plan(
        str(models / "diffusion_models"),
        gguf_filename = "z_image_turbo_bf16.safetensors",
        model_kind = "single_file",
        allow_device_probe = False,
        memory_verdict = False,
        # z-image defaults to a hosted int8 ConvRot encoder a bf16 file never displaces; pin the dense one.
        text_encoder_quant = "none",
    )
    assert "text_encoder" in seen["skip_te_components"]


def test_the_mlx_plan_keeps_the_base_encoder_it_always_opens(tmp_path, monkeypatch):
    """The MLX loader reads the base repo's text_encoder/, so its plan never trades it for a single file."""
    from core.inference import diffusion
    from core.inference import mlx_diffusion_backend as mb

    models = tmp_path / "ComfyUI" / "models"
    for name in ("diffusion_models", "text_encoders", "vae", "loras"):
        (models / name).mkdir(parents = True, exist_ok = True)
    (models / "diffusion_models" / "z-image-turbo-Q4_K_M.gguf").write_bytes(b"x")
    te = _encoder_file(models / "text_encoders" / "qwen_3_4b.safetensors")
    base = _base(tmp_path)
    seen = []

    def _estimate(*args, **kwargs):
        seen.append(tuple(kwargs["skip_te_components"]))
        return 0, []

    monkeypatch.setattr(
        diffusion.DiffusionBackend, "_estimate_download_bytes", staticmethod(_estimate)
    )
    monkeypatch.setattr(diffusion, "_resolve_base_repo", lambda *a, **k: base)
    backend = diffusion.DiffusionBackend.__new__(diffusion.DiffusionBackend)
    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: backend)
    pick = dict(
        gguf_filename = "z-image-turbo-Q4_K_M.gguf",
        model_kind = "gguf",
        allow_device_probe = False,
    )
    backend.download_plan(
        str(models / "diffusion_models"), memory_verdict = False, text_encoder_quant = "none", **pick
    )
    mb.MlxDiffusionBackend().download_plan(str(models / "diffusion_models"), **pick)
    mb.MlxDiffusionBackend().download_plan(
        str(models / "diffusion_models"), text_encoder_files = [te], **pick
    )
    assert "text_encoder" in seen[0]
    assert all("text_encoder" not in skip for skip in seen[1:])


def test_an_encoder_replaced_while_the_load_downloads_counts_as_changed(tmp_path, monkeypatch):
    from core.inference import diffusion
    from core.inference.same_media_load import encoder_stamps
    from studio.backend.tests.test_diffusion_backend import _stub_te_run_load

    te = tmp_path / "qwen.safetensors"
    te.write_bytes(b"first")
    at_the_pick = encoder_stamps([str(te)])
    _stub_te_run_load(monkeypatch, base = "base", base_bytes = 0, cache = {}, file_bytes = {})
    backend = diffusion.DiffusionBackend()
    backend._loading = diffusion._LoadingState(repo_id = "x/y", base_repo = None)
    backend._load_token = 7
    seen = {}

    def _stub(name, answer):
        monkeypatch.setattr(backend, name, answer, raising = False)

    _stub("_comfy_text_encoders", lambda *a, **k: [str(te)])
    _stub("_plan_component_overrides", lambda *a, **k: C.ComponentOverrides())
    _stub("_prefetch_files", lambda *a, **k: te.write_bytes(b"replaced"))
    _stub("load_pipeline", lambda **k: seen.update(k))
    backend._run_load(
        _load_token = 7,
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q4_K_S.gguf",
    )
    assert seen["_component_overrides"].discovered_stamps == at_the_pick
    assert encoder_stamps([str(te)]) != at_the_pick
