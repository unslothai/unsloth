# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4 and Ideogram 4.6 loads across Hugging Face cache-folder changes and cache-only picks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
st = pytest.importorskip("safetensors.torch")

from utils import hf_cache_settings  # noqa: E402

IDEOGRAM4_REPO = "ideogram-ai/ideogram-4-fp8"
IDEOGRAM46_FP8_REPO = "ideogram-ai/Ideogram-4.6-dev-fp8"
IDEOGRAM46_BF16_REPO = "ideogram-ai/Ideogram-4.6-dev"

_TINY_DIT = dict(
    adaln_dim = 16,
    attention_head_dim = 8,
    in_channels = 4,
    intermediate_size = 32,
    llm_features_dim = 16,
    mrope_section = [2, 1, 1],
    norm_eps = 1e-5,
    num_attention_heads = 2,
    num_layers = 2,
    rope_theta = 10000,
)


def _require_ideogram_runtime() -> None:
    if not hasattr(diffusers, "Ideogram4Transformer2DModel") or not hasattr(
        diffusers, "AutoencoderKLFlux2"
    ):
        pytest.skip("diffusers without Ideogram4 / AutoencoderKLFlux2")
    if not hasattr(transformers, "Qwen3VLModel") or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("transformers without Qwen3VLModel or torch without float8")


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = [
        "<unk>",
        "<pad>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|im_start|>",
        "<|im_end|>",
        "sloth",
        "banner",
    ]
    raw = Tokenizer(models.WordLevel(vocab = {w: i for i, w in enumerate(words)}, unk_token = "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object = raw,
        unk_token = words[0],
        pad_token = words[1],
        additional_special_tokens = words[2:8],
    )


def _quant_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.detach().float()
    scale = w.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 448.0
    return (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale.squeeze(1).to(torch.bfloat16)


def _write_vendor_fp8_dit(sub: Path, model, class_name: str) -> None:
    sub.mkdir(parents = True, exist_ok = True)
    state = {k: v for k, v in model.state_dict().items() if not k.endswith("inv_freq")}
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if ".attention.to_k." in key or ".attention.to_v." in key:
            continue
        if ".attention.to_q.weight" in key:
            base = key[: -len("to_q.weight")]
            fused = torch.cat([state[f"{base}{p}.weight"] for p in ("to_q", "to_k", "to_v")])
            codes, scale = _quant_fp8(fused)
            out[f"{base}qkv.weight"] = codes
            out[f"{base}qkv.weight_scale"] = scale
        elif ".attention.to_out.0.weight" in key:
            target = key.replace("to_out.0.weight", "o.weight")
            codes, scale = _quant_fp8(value)
            out[target] = codes
            out[f"{target}_scale"] = scale
        elif (
            key.endswith(".weight")
            and value.ndim == 2
            and "indicator" not in key
            and isinstance(model.get_submodule(key[: -len(".weight")]), torch.nn.Linear)
        ):
            codes, scale = _quant_fp8(value)
            out[key] = codes
            out[f"{key}_scale"] = scale
        else:
            out[key] = value.to(torch.bfloat16).contiguous()
    st.save_file(out, str(sub / "diffusion_pytorch_model.safetensors"))
    (sub / "config.json").write_text(
        json.dumps({"_class_name": class_name, **_TINY_DIT}), encoding = "utf-8"
    )


def _write_vendor_fp8_te(sub: Path) -> dict[str, torch.Tensor]:
    from transformers import Qwen3VLConfig, Qwen3VLModel

    text = dict(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        vocab_size = 64,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 256,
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
    config = Qwen3VLConfig(text_config = text, vision_config = vision)
    model = Qwen3VLModel(config).eval()
    sub.mkdir(parents = True, exist_ok = True)
    config.save_pretrained(sub)
    shard_name = "model-00001-of-00001.safetensors"
    out: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if key.endswith("inv_freq"):
            continue
        if (
            key.endswith(".weight")
            and value.ndim == 2
            and isinstance(model.get_submodule(key[: -len(".weight")]), torch.nn.Linear)
        ):
            codes, scale = _quant_fp8(value)
            out[key] = codes
            out[f"{key}_scale"] = scale
            expected[key] = (codes.float() * scale.float()[:, None]).to(torch.bfloat16)
        else:
            cast = value.to(torch.bfloat16).contiguous()
            out[key] = cast
            expected[key] = cast
    st.save_file(out, str(sub / shard_name))
    index = {"metadata": {}, "weight_map": {k: shard_name for k in out}}
    (sub / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    return expected


def _write_ideogram_snapshot(
    root: Path,
    *,
    is_46: bool,
    fp8: bool = True,
) -> dict[str, torch.Tensor]:
    _require_ideogram_runtime()
    from core.inference import diffusion_ideogram4_6 as ide46

    _tokenizer().save_pretrained(root / "tokenizer")
    sched = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps = 1000)
    sched.save_pretrained(root / "scheduler")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLFlux2(
        block_out_channels = (8, 8, 8, 8), layers_per_block = 1, norm_num_groups = 4
    ).eval()
    vae = vae.to(torch.bfloat16)
    vae.save_pretrained(root / "vae")
    te_expected = _write_vendor_fp8_te(root / "text_encoder")

    if is_46:
        dit_cls = ide46.transformer_class()
        torch.manual_seed(1)
        dit = dit_cls(**_TINY_DIT).eval()
        if fp8:
            _write_vendor_fp8_dit(root / "transformer", dit, "Ideogram46Transformer2DModel")
        else:
            dit.to(torch.bfloat16).save_pretrained(root / "transformer")
        index = {
            "_class_name": "Ideogram46Pipeline",
            "_diffusers_version": "0.42.0",
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
            "text_encoder": ["transformers", "Qwen3VLModel"],
            "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
            "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
        }
    else:
        torch.manual_seed(1)
        dit = diffusers.Ideogram4Transformer2DModel(**_TINY_DIT).eval()
        torch.manual_seed(2)
        uncond = diffusers.Ideogram4Transformer2DModel(**_TINY_DIT).eval()
        _write_vendor_fp8_dit(root / "transformer", dit, "Ideogram4Transformer2DModel")
        _write_vendor_fp8_dit(
            root / "unconditional_transformer", uncond, "Ideogram4Transformer2DModel"
        )
        index = {
            "_class_name": "Ideogram4Pipeline",
            "_diffusers_version": "0.42.0",
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
            "text_encoder": ["transformers", "Qwen3VLModel"],
            "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
            "transformer": ["diffusers", "Ideogram4Transformer2DModel"],
            "unconditional_transformer": ["diffusers", "Ideogram4Transformer2DModel"],
        }
    (root / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    return te_expected


@pytest.fixture
def two_roots(monkeypatch, tmp_path, tmp_cache_home_allowed):
    """``(original, active)``: the import-time Hub root and the Settings root chosen afterwards."""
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
    monkeypatch.delenv("UNSLOTH_IDEOGRAM_CACHE_ROOT", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_IDEOGRAM4_FP8_STORAGE", raising = False)
    original = tmp_path / "original" / "hub"
    original.mkdir(parents = True)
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


def _load_backend(repo: str, **kwargs):
    from core.inference import diffusion as d

    loader = d.DiffusionBackend()
    loader._pick_device_and_dtype = lambda *a, **k: ("cpu", torch.bfloat16)
    loader.begin_load(repo, model_kind = "pipeline", **kwargs)
    deadline = time.monotonic() + 180
    while loader.load_progress()["phase"] not in ("error", "ready") and time.monotonic() < deadline:
        time.sleep(0.05)
    progress = loader.load_progress()
    pipe = loader._state.pipe if loader._state is not None else None
    try:
        loader.unload()
    except Exception:  # noqa: BLE001 -- best-effort cleanup
        pass
    return progress, pipe


@pytest.mark.parametrize("where", ["active", "original"])
def test_ideogram46_fp8_loads_from_active_or_original_root_after_cache_change(
    two_roots, monkeypatch, where
):
    from core.inference import diffusion as d
    from core.inference.diffusion_comfy_quant import fp8_stored_layers

    original, active = two_roots
    root = active if where == "active" else original
    snap = _snapshot(root, IDEOGRAM46_FP8_REPO, "a" * 40)
    te_expected = _write_ideogram_snapshot(snap, is_46 = True, fp8 = True)
    # Tight host RAM (~36 GiB total, ~34 GiB free): widened Ideogram 4.6 (~33.5 GiB + reserve) exceeds available RAM,
    # so _ideogram4_fp8_storage must read the cached fp8 shard headers and engage fp8_storage=True.
    monkeypatch.setattr(d, "host_ram_mib", lambda: (int(36.0 * 1024), int(34.0 * 1024)))
    progress, pipe = _load_backend(
        IDEOGRAM46_FP8_REPO,
        local_files_only = True,
        text_encoder_quant = "off",
        transformer_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert fp8_stored_layers(pipe.transformer) > 0
    te_actual = pipe.text_encoder.state_dict()
    for key, want in te_expected.items():
        assert torch.equal(te_actual[key], want), key


@pytest.mark.parametrize("where", ["active", "original"])
def test_ideogram4_fp8_loads_from_active_or_original_root_after_cache_change(
    two_roots, monkeypatch, where
):
    from core.inference import diffusion as d
    from core.inference.diffusion_comfy_quant import fp8_stored_layers

    original, active = two_roots
    mirror = d.prefer_ungated_mirror(IDEOGRAM4_REPO, None)
    root = active if where == "active" else original
    snap = _snapshot(root, mirror, "c" * 40)
    te_expected = _write_ideogram_snapshot(snap, is_46 = False, fp8 = True)
    # 50.6 GiB Colab L4 host: _ideogram4_fp8_storage engages fp8_storage=True when shard headers are readable.
    monkeypatch.setattr(d, "host_ram_mib", lambda: (int(50.6 * 1024), int(49.5 * 1024)))
    progress, pipe = _load_backend(
        IDEOGRAM4_REPO,
        local_files_only = True,
        text_encoder_quant = "off",
        transformer_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert fp8_stored_layers(pipe.transformer) > 0
    assert fp8_stored_layers(pipe.unconditional_transformer) > 0
    te_actual = pipe.text_encoder.state_dict()
    for key, want in te_expected.items():
        assert torch.equal(te_actual[key], want), key


@pytest.mark.parametrize("is_46,repo", [(False, IDEOGRAM4_REPO), (True, IDEOGRAM46_BF16_REPO)])
@pytest.mark.parametrize("case", ["current", "stale", "partial", "disabled"])
def test_ideogram_online_reuses_only_the_complete_listed_snapshot(
    two_roots, monkeypatch, is_46, repo, case
):
    from core.inference import diffusion as d

    original, active = two_roots
    fetch = d.prefer_ungated_mirror(repo, None)
    base = _snapshot(original, fetch, "a" * 40)
    _write_ideogram_snapshot(base, is_46 = is_46, fp8 = not is_46)
    if case == "partial":
        (base / "vae" / "diffusion_pytorch_model.safetensors").unlink()
        content = json.loads((base / "model_index.json").read_text(encoding = "utf-8"))
        del content["vae"]
        (base / "model_index.json").write_text(json.dumps(content), encoding = "utf-8")
    sha = "b" * 40 if case == "stale" else base.name
    listed = active / base.parent.parent.name / "snapshots" / sha
    listed.mkdir(parents = True)
    (listed / "model_index.json").write_bytes((base / "model_index.json").read_bytes())
    files = [
        SimpleNamespace(rfilename = f.relative_to(base).as_posix(), size = f.stat().st_size)
        for f in base.rglob("*")
        if f.is_file()
    ]
    info = SimpleNamespace(sha = sha, siblings = files, gated = False)
    monkeypatch.setattr(d.hub_reachability, "offline_mode", lambda: False)
    monkeypatch.setattr(d.hub_reachability, "model_info", lambda *a, **kw: info)
    monkeypatch.setenv("UNSLOTH_IDEOGRAM_CACHE_ROOT", "0" if case == "disabled" else "1")
    seen: list[tuple[str, bool]] = []
    stub_pipe = SimpleNamespace(
        transformer = SimpleNamespace(),
        vae = SimpleNamespace(),
        text_encoder = SimpleNamespace(),
        scheduler = SimpleNamespace(),
        tokenizer = SimpleNamespace(),
        components = {},
        to = lambda *a, **k: stub_pipe,
    )

    def assemble(source, *args, **kwargs):
        seen.append((source, bool(kwargs.get("local_files_only", False))))
        return stub_pipe

    target_attr = "load_ideogram46_pipeline" if is_46 else "load_ideogram4_pipeline"
    monkeypatch.setattr(d, target_attr, assemble)
    monkeypatch.setattr(d, "ideogram4_repo_is_fp8", lambda *a, **k: False)
    progress, _ = _load_backend(
        repo,
        text_encoder_quant = "off",
        transformer_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert seen == [(str(base) if case == "current" else fetch, False)]


@pytest.mark.parametrize("local_files_only", [True, False])
def test_ideogram_assemblers_pin_every_component_to_live_cache_and_honor_local_files_only(
    monkeypatch, tmp_path, local_files_only
):
    import huggingface_hub
    import utils.hf_cache_settings as cache_settings
    from core.inference import diffusion_ideogram4 as ide4
    from core.inference import diffusion_ideogram4_6 as ide46

    live_root = str(tmp_path / "live-hub")
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: live_root)
    monkeypatch.delenv("UNSLOTH_IDEOGRAM_CACHE_ROOT", raising = False)

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"attention_head_dim": 8, "num_attention_heads": 2}), encoding = "utf-8"
    )
    shard_file = tmp_path / "shard.safetensors"
    st.save_file({"bias": torch.zeros(2, dtype = torch.bfloat16)}, str(shard_file))

    hub_calls: list[tuple[str, dict]] = []

    def _download(repo_id, filename, **kwargs):
        hub_calls.append((filename, dict(kwargs)))
        if filename.endswith(".index.json"):
            raise FileNotFoundError(filename)
        if filename.endswith("config.json"):
            return str(cfg_file)
        return str(shard_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download, raising = False)

    seen4: dict[str, dict] = {}
    monkeypatch.setattr(ide4, "_patch_create_causal_mask", lambda: None)
    monkeypatch.setattr(
        ide4,
        "load_krea2_tokenizer",
        lambda repo_id, **kw: seen4.__setitem__("tokenizer", dict(kw)) or "tok",
    )
    monkeypatch.setattr(
        ide4,
        "load_krea2_text_encoder",
        lambda repo_id, dtype, **kw: seen4.__setitem__("text_encoder", dict(kw)) or "te",
    )

    class _Comp:
        def __init__(self, store: dict, tag: str):
            self._store = store
            self._tag = tag

        def from_pretrained(self, repo_id, **kwargs):
            key = f"{self._tag}:{kwargs.get('subfolder', '')}"
            self._store[key] = dict(kwargs)
            return SimpleNamespace(
                tag = key,
                named_buffers = lambda: (),
                named_parameters = lambda: (),
                to = lambda *a, **k: None,
            )

    fake_diffusers = SimpleNamespace(
        Ideogram4Transformer2DModel = _Comp(seen4, "dit"),
        AutoencoderKLFlux2 = _Comp(seen4, "vae"),
        FlowMatchEulerDiscreteScheduler = _Comp(seen4, "scheduler"),
        Ideogram4Pipeline = lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    ide4.load_ideogram4_pipeline(
        "unsloth/ideogram-4-fp8",
        torch.bfloat16,
        local_files_only = local_files_only,
    )
    assert seen4["tokenizer"].get("local_files_only") is local_files_only
    assert seen4["text_encoder"].get("local_files_only") is local_files_only
    for key in (
        "dit:transformer",
        "dit:unconditional_transformer",
        "vae:vae",
        "scheduler:scheduler",
    ):
        assert seen4[key].get("cache_dir") == live_root, key
        assert seen4[key].get("local_files_only") is local_files_only, key
    assert hub_calls
    for filename, kw in hub_calls:
        assert kw.get("cache_dir") == live_root, filename
        assert kw.get("local_files_only") is local_files_only, filename

    hub_calls.clear()
    seen46: dict[str, dict] = {}
    fake_diffusers46 = SimpleNamespace(
        AutoencoderKLFlux2 = _Comp(seen46, "vae"),
        FlowMatchEulerDiscreteScheduler = _Comp(seen46, "scheduler"),
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers46)
    monkeypatch.setattr(
        ide46,
        "pipeline_class",
        lambda: lambda **kw: SimpleNamespace(check_inputs = lambda *a, **k: None, **kw),
    )
    monkeypatch.setattr(ide46, "classes_source", lambda: "vendored")
    monkeypatch.setattr(ide46, "transformer_class", lambda: _Comp(seen46, "dit46"))
    monkeypatch.setattr(
        ide46,
        "load_krea2_tokenizer",
        lambda repo_id, **kw: seen46.__setitem__("tokenizer", dict(kw)) or "tok",
    )
    monkeypatch.setattr(
        ide46,
        "load_ideogram4_text_encoder",
        lambda repo_id, dtype, **kw: seen46.__setitem__("text_encoder", dict(kw)) or "te",
    )

    ide46.load_ideogram46_pipeline(
        IDEOGRAM46_FP8_REPO,
        torch.bfloat16,
        local_files_only = local_files_only,
    )
    assert seen46["tokenizer"].get("local_files_only") is local_files_only
    assert seen46["text_encoder"].get("local_files_only") is local_files_only
    for key in ("dit46:transformer", "vae:vae", "scheduler:scheduler"):
        assert seen46[key].get("cache_dir") == live_root, key
        assert seen46[key].get("local_files_only") is local_files_only, key
    assert hub_calls
    for filename, kw in hub_calls:
        assert kw.get("cache_dir") == live_root, filename
        assert kw.get("local_files_only") is local_files_only, filename
