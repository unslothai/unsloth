# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

from core.inference import diffusion_ideogram4 as ide  # noqa: E402

_GB = 1000.0**3 / (1024.0 * 1024.0)
# diffusion_auto_policy's ideogram-4 bf16 table, MiB
_DIT, _TE, _VAE = int(37.2 * _GB), int(16.3 * _GB), int(0.2 * _GB)

_V46, _V4 = "ideogram-ai/Ideogram-4.6-dev-fp8", "ideogram-ai/ideogram-4-fp8"

_TINY = dict(
    adaln_dim = 16,
    attention_head_dim = 8,
    in_channels = 4,
    intermediate_size = 32,
    llm_features_dim = 24,
    mrope_section = [2, 1, 1],
    norm_eps = 1e-5,
    num_attention_heads = 2,
    num_layers = 2,
    rope_theta = 10000,
)


def _plan(total_gib, available_gib, **kw):
    return ide.ideogram4_host_plan(
        dit_bf16_mib = _DIT,
        text_encoder_mib = kw.pop("te", _TE),
        vae_mib = _VAE,
        host_total_mib = int(total_gib * 1024),
        host_available_mib = int(available_gib * 1024),
        **kw,
    )


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_IDEOGRAM4_FP8_STORAGE", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", raising = False)


def test_colab_l4_host_keeps_the_dits_stored_instead_of_widening():
    # Colab L4: 53 GB total, about 50 GiB available after the download.
    storage, refuse, reason = _plan(50.6, 49.5)
    assert storage is True and refuse is None, reason


def test_float32_target_sizes_the_stored_codes_at_one_byte():
    # A float32 target widens the encoder and norms, but stored fp8 codes stay 1 byte.
    storage, refuse, reason = _plan(64.0, 62.0, te = 2 * _TE, compute_width = 2.0)
    assert storage is True and refuse is None, reason


@pytest.mark.parametrize("total_gib, available_gib", [(83.5, 80.0), (167.0, 160.0), (177.0, 170.0)])
def test_hosts_that_load_today_keep_the_widened_load(total_gib, available_gib):
    storage, refuse, _ = _plan(total_gib, available_gib)
    assert storage is False and refuse is None


def test_a_host_too_small_even_for_stored_dits_is_refused_up_front():
    storage, refuse, _ = _plan(31.0, 28.0)
    assert refuse is not None and "Not enough system RAM" in refuse


def test_the_hosted_precast_encoder_is_not_counted_twice():
    # The hosted fp8 encoder is already built (and in the host reading) when the plan runs.
    storage, refuse, _ = _plan(31.0, 26.0, te = 0)
    assert storage is True and refuse is None


def test_lora_needs_widened_linears_so_a_small_host_refuses_instead_of_oom():
    storage, refuse, _ = _plan(50.6, 49.5, lora_active = True)
    assert storage is False and refuse is not None


def test_env_overrides(monkeypatch):
    monkeypatch.setenv(ide.FP8_STORAGE_ENV, "1")
    assert _plan(177.0, 170.0)[0] is True
    monkeypatch.setenv(ide.FP8_STORAGE_ENV, "0")
    assert _plan(50.6, 49.5) == (False, None, f"{ide.FP8_STORAGE_ENV}=0")
    monkeypatch.delenv(ide.FP8_STORAGE_ENV)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "0")
    assert _plan(31.0, 28.0)[1] is None


def test_unreadable_host_ram_keeps_todays_widened_load():
    storage, refuse, _ = ide.ideogram4_host_plan(
        dit_bf16_mib = _DIT,
        text_encoder_mib = _TE,
        vae_mib = _VAE,
        host_total_mib = None,
        host_available_mib = None,
    )
    assert storage is False and refuse is None


def _vendor_fp8_repo(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "Ideogram4Transformer2DModel") or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("diffusers without Ideogram4 / torch without float8")
    import json

    torch.manual_seed(0)
    model = diffusers.Ideogram4Transformer2DModel(**_TINY)
    dense = model.state_dict()
    out = {}
    linear_keys = {
        k
        for k in dense
        if k.endswith(".weight")
        and isinstance(model.get_submodule(k[: -len(".weight")]), torch.nn.Linear)
    }

    def quant(w):
        w = w.float()
        scale = w.abs().amax(dim = 1).clamp(min = 1e-12) / 448.0
        return (w / scale[:, None]).to(torch.float8_e4m3fn), scale.to(torch.bfloat16)

    for i in range(_TINY["num_layers"]):
        p = f"layers.{i}.attention."
        fused = torch.cat([dense.pop(p + n + ".weight") for n in ("to_q", "to_k", "to_v")])
        out[p + "qkv.weight"], out[p + "qkv.weight_scale"] = quant(fused)
        out[p + "o.weight"], out[p + "o.weight_scale"] = quant(dense.pop(p + "to_out.0.weight"))
    for k, v in dense.items():
        if k in linear_keys:
            out[k], out[k + "_scale"] = quant(v)
        else:
            out[k] = v.to(torch.bfloat16).contiguous()
    sub = tmp_path / "transformer"
    sub.mkdir(parents = True)
    st.save_file(out, str(sub / "diffusion_pytorch_model.safetensors"))
    (sub / "config.json").write_text(
        json.dumps({"_class_name": "Ideogram4Transformer2DModel", **_TINY}), encoding = "utf-8"
    )
    return str(tmp_path)


def test_stored_dit_widens_to_exactly_the_dense_load(tmp_path):
    from core.inference.diffusion_comfy_quant import fp8_stored_layers
    from core.inference.diffusion_native_quant import is_native_linear

    repo = _vendor_fp8_repo(tmp_path)
    dense = ide.load_ideogram4_transformer(repo, "transformer", torch.bfloat16)
    stored = ide.load_ideogram4_transformer(repo, "transformer", torch.bfloat16, fp8_storage = True)
    assert fp8_stored_layers(dense) == 0
    native = {n: m for n, m in stored.named_modules() if is_native_linear(m)}
    linears = {n for n, m in dense.named_modules() if type(m) is torch.nn.Linear}
    assert set(native) == linears and len(native) == fp8_stored_layers(stored) > 0
    for name, layer in native.items():
        assert layer.weight_q.element_size() == 1
        ref = dense.get_submodule(name)
        assert type(ref) is torch.nn.Linear
        assert torch.equal(layer.dequantized_weight(torch.bfloat16), ref.weight)
        x = torch.randn(3, ref.in_features, dtype = torch.bfloat16)
        assert torch.equal(layer(x), ref(x))
    dense_rest = {k: v for k, v in dense.state_dict().items() if k.rsplit(".", 1)[0] not in native}
    stored_sd = stored.state_dict()
    for key, value in dense_rest.items():
        assert torch.equal(stored_sd[key], value), key
    assert not any(p.device.type == "meta" for p in stored.parameters())
    assert not any(p.device.type == "meta" for p in dense.parameters())
    assert getattr(stored, "_unsloth_source_precision", None) == "fp8"


def test_widened_load_still_matches_a_plain_dequantization(tmp_path):
    from safetensors.torch import load_file

    repo = _vendor_fp8_repo(tmp_path)
    raw = load_file(str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"))
    hidden = _TINY["attention_head_dim"] * _TINY["num_attention_heads"]
    expected = ide._convert_fp8_state_dict(raw, hidden, torch.bfloat16)
    model = ide.load_ideogram4_transformer(repo, "transformer", torch.bfloat16)
    got = model.state_dict()
    for key, value in expected.items():
        assert torch.equal(got[key], value), key
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_loader_never_holds_a_materialised_scaffold(tmp_path, monkeypatch):
    repo = _vendor_fp8_repo(tmp_path)
    import diffusers

    seen = []
    original = diffusers.Ideogram4Transformer2DModel.from_config

    def spy(config, *a, **k):
        model = original(config, *a, **k)
        seen.append({p.device.type for p in model.parameters()})
        return model

    monkeypatch.setattr(diffusers.Ideogram4Transformer2DModel, "from_config", spy)
    ide.load_ideogram4_transformer(repo, "transformer", torch.bfloat16)
    assert seen == [{"meta"}]


def test_pipeline_threads_storage_to_both_dits(monkeypatch):
    import sys
    import types

    calls = []
    monkeypatch.setattr(ide, "_patch_create_causal_mask", lambda: None)
    monkeypatch.setattr(ide, "load_ideogram4_text_encoder", lambda *a, **k: "te")
    monkeypatch.setattr(ide, "load_krea2_tokenizer", lambda *a, **k: "tok")
    monkeypatch.setattr(
        ide, "load_ideogram4_transformer", lambda repo, sub, *a, **k: calls.append((sub, k)) or sub
    )
    fake = types.SimpleNamespace(
        Ideogram4Pipeline = lambda **kw: types.SimpleNamespace(**kw),
        AutoencoderKLFlux2 = types.SimpleNamespace(from_pretrained = lambda *a, **k: "vae"),
        FlowMatchEulerDiscreteScheduler = types.SimpleNamespace(
            from_pretrained = lambda *a, **k: "sched"
        ),
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    ide.load_ideogram4_pipeline("unsloth/ideogram-4-fp8", torch.bfloat16, fp8_storage = True)
    assert [(s, k.get("fp8_storage")) for s, k in calls] == [
        ("transformer", True),
        ("unconditional_transformer", True),
    ]
    calls.clear()
    ide.load_ideogram4_pipeline("unsloth/ideogram-4-fp8", torch.bfloat16)
    assert all("fp8_storage" not in k for _s, k in calls)


def test_backend_plans_storage_from_the_host_reading(monkeypatch):
    from core.inference import diffusion as mod
    from core.inference.diffusion_families import detect_family

    fam = detect_family("unsloth/ideogram-4-fp8")
    monkeypatch.setattr(mod, "ideogram4_repo_is_fp8", lambda *a, **k: True)
    backend = mod.DiffusionBackend.__new__(mod.DiffusionBackend)
    monkeypatch.setattr(mod, "host_ram_mib", lambda: (int(50.6 * 1024), int(49.5 * 1024)))
    assert backend._ideogram4_fp8_storage(
        fam, "x", torch.bfloat16, hf_token = None, text_encoder_ready = False, lora_active = False
    )
    monkeypatch.setattr(mod, "host_ram_mib", lambda: (int(83.5 * 1024), int(80 * 1024)))
    assert not backend._ideogram4_fp8_storage(
        fam, "x", torch.bfloat16, hf_token = None, text_encoder_ready = False, lora_active = False
    )
    assert backend._ideogram4_fp8_storage(
        fam,
        "x",
        torch.bfloat16,
        hf_token = None,
        text_encoder_ready = False,
        lora_active = False,
        planned_stored = True,
    )
    monkeypatch.setattr(mod, "host_ram_mib", lambda: (int(31 * 1024), int(28 * 1024)))
    with pytest.raises(RuntimeError, match = "Not enough system RAM"):
        backend._ideogram4_fp8_storage(
            fam, "x", torch.bfloat16, hf_token = None, text_encoder_ready = False, lora_active = False
        )


def test_a_plan_that_counts_the_stored_size_is_kept_by_the_load():
    storage, refuse, _ = _plan(177.0, 170.0, planned_stored = True)
    assert storage is True and refuse is None
    # LoRA adapters need the widened Linears.
    assert _plan(177.0, 170.0, planned_stored = True, lora_active = True)[0] is False
    storage, refuse, _ = _plan(31.0, 28.0, planned_stored = True)
    assert storage is True and "Not enough system RAM" in refuse


def _repo_plan(
    monkeypatch,
    repo,
    card_gib,
    lora = False,
):
    import types

    from core.inference import diffusion as mod
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_memory import DeviceMemory

    total = card_gib * 1024
    monkeypatch.setattr(
        mod,
        "settled_snapshot_device_memory",
        lambda *a, **k: DeviceMemory("cuda", "cuda", "discrete_vram", total - 500, total),
    )
    return mod.DiffusionBackend()._plan_memory(
        types.SimpleNamespace(device = "cuda", backend = "cuda", supports_model_cpu_offload = True),
        None,
        repo,
        detect_family(repo),
        None,
        False,
        kind = "pipeline",
        repo_id = repo,
        lora = lora,
    )


@pytest.mark.parametrize(
    "repo, card_gib, lora, setting, stored, keeps_denoiser",
    [
        (_V46, 80, False, None, False, True),  # everything fits widened
        (_V46, 48, False, None, True, True),
        (_V46, 32, False, None, False, True),  # fits beside a moved encoder at either size
        (_V46, 24, False, None, True, True),
        (_V46, 12, False, None, True, False),
        (_V46, 24, True, None, False, False),
        (_V46, 24, False, "0", False, False),
        (_V4, 80, False, None, False, True),
        (_V4, 64, False, None, True, True),
        (_V4, 48, False, None, False, True),
        (_V4, 24, False, None, True, False),
    ],
)
def test_an_ideogram_fp8_denoiser_is_stored_only_where_less_then_leaves_the_card(
    monkeypatch, repo, card_gib, lora, setting, stored, keeps_denoiser
):
    from core.inference import diffusion as mod
    from core.inference.diffusion_memory import OFFLOAD_NONE, plan_keeps_transformer_resident

    if setting:
        monkeypatch.setenv(ide.FP8_STORAGE_ENV, setting)
    plan = _repo_plan(monkeypatch, repo, card_gib, lora)
    assert bool(plan.estimates.get(mod.DENOISER_FP8_STORED)) is stored
    assert (plan.offload_policy == OFFLOAD_NONE or plan_keeps_transformer_resident(plan)) is (
        keeps_denoiser
    )


@pytest.mark.parametrize("card_gib", [48, 24, 12])
@pytest.mark.parametrize(
    "repo", ["Qwen/Qwen-Image", "black-forest-labs/FLUX.1-dev", "ideogram-ai/Ideogram-4.6-dev"]
)
def test_a_bf16_repository_is_planned_at_its_whole_size(monkeypatch, repo, card_gib):
    from core.inference import diffusion as mod

    plan = _repo_plan(monkeypatch, repo, card_gib)
    assert mod.DENOISER_FP8_STORED not in plan.estimates
    monkeypatch.setattr(mod, "ideogram4_stored_saving_mib", lambda _mib: 0)
    assert plan == _repo_plan(monkeypatch, repo, card_gib)


_FP8, _FP8_46 = "ideogram-ai/ideogram-4-fp8", "ideogram-ai/Ideogram-4.6-dev-fp8"


def _pick(monkeypatch, repo, total_gib, available_gib):
    import types

    from core.inference import diffusion as mod

    siblings = [
        types.SimpleNamespace(rfilename = name, size = size)
        for name, size in (
            ("model_index.json", 500),
            ("transformer/diffusion_pytorch_model.safetensors", 9_290_000_000),
            ("unconditional_transformer/diffusion_pytorch_model.safetensors", 9_290_000_000),
            ("text_encoder/model.safetensors", 8_780_000_000),
            ("vae/diffusion_pytorch_model.safetensors", 168_000_000),
        )
    ]
    api = types.SimpleNamespace(
        model_info = lambda *a, **k: types.SimpleNamespace(siblings = siblings, sha = "4" * 40)
    )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: api)
    monkeypatch.setattr(mod, "prefer_ungated_mirror", lambda base, *a, **k: base)
    monkeypatch.setattr(mod, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(mod, "speech_pick_refusal", lambda *a, **k: None)
    monkeypatch.setattr(mod, "ideogram4_repo_is_fp8", lambda *a, **k: True)
    monkeypatch.setattr(
        mod, "host_ram_mib", lambda: (int(total_gib * 1024), int(available_gib * 1024))
    )
    for name in ("_te_prequant_plan_files", "_hosted_vae_plan_files"):
        monkeypatch.setattr(mod.DiffusionBackend, name, lambda *a, **k: {})
    for name in ("_pipeline_planned_denoiser_scheme", "declared_footprint_shortfall"):
        monkeypatch.setattr(mod.DiffusionBackend, name, lambda *a, **k: None)
    monkeypatch.setattr(mod.DiffusionBackend, "_outgoing_host_mib", lambda self: 0)
    backend = mod.DiffusionBackend()
    target = types.SimpleNamespace(
        device = "cuda",
        backend = "cuda",
        dtype = torch.bfloat16,
        ordinal = None,
        is_cuda_torch_device = True,
    )
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: target)
    return backend, lambda: backend.download_plan(repo, model_kind = "pipeline", memory_verdict = False)


@pytest.mark.parametrize("repo", [_FP8, "unsloth/ideogram-4-fp8", _FP8_46])
def test_a_pc_too_small_for_the_fp8_release_is_told_before_the_download(monkeypatch, repo):
    from core.inference.diffusion_families import detect_family

    backend, plan = _pick(monkeypatch, repo, 32, 24)
    reason = plan()["incompatible_reason"]
    assert reason and reason.startswith("Not enough system RAM to load this model")
    with pytest.raises(RuntimeError) as late:
        backend._ideogram4_fp8_storage(
            detect_family(repo),
            repo,
            torch.bfloat16,
            hf_token = None,
            text_encoder_ready = False,
            lora_active = False,
        )
    assert str(late.value) == reason


@pytest.mark.parametrize(
    "repo, total_gib, available_gib",
    [(_FP8, 64, 57), (_FP8_46, 64, 57), ("ideogram-ai/ideogram-4-nf4-diffusers", 16, 11)],
)
def test_a_pc_that_loads_it_plans_as_before(monkeypatch, repo, total_gib, available_gib):
    plan = _pick(monkeypatch, repo, total_gib, available_gib)[1]()
    assert plan["incompatible_reason"] is None and plan["entries"]


def test_a_hosted_encoder_is_not_counted_before_the_load_can_see_it(monkeypatch):
    from core.inference import diffusion as mod

    _backend, plan = _pick(monkeypatch, _FP8, 32, 27)
    assert plan()["incompatible_reason"]
    hosted = {"text_encoder": ("unsloth/ideogram-4-fp8", [("encoder.safetensors", 8_800_000_000)])}
    monkeypatch.setattr(
        mod.DiffusionBackend, "_te_prequant_plan_files", lambda *a, **k: dict(hosted)
    )
    assert plan()["incompatible_reason"] is None


def test_the_model_being_replaced_counts_as_free(monkeypatch):
    backend, plan = _pick(monkeypatch, _FP8, 64, 20)
    monkeypatch.setattr(type(backend), "_outgoing_host_mib", lambda self: 36 * 1024)
    assert plan()["incompatible_reason"] is None


def test_the_host_ram_switch_still_lets_the_download_start(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "0")
    assert _pick(monkeypatch, _FP8, 16, 11)[1]()["incompatible_reason"] is None


def test_a_lora_beside_the_stored_layers_renders_as_beside_the_widened_ones(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    diffusers = pytest.importorskip("diffusers")
    import types

    import test_diffusion_lora_ideogram4 as adapters
    from core.inference import diffusion as mod
    from core.inference import diffusion_lora_files as lora_files
    from core.inference import diffusion_lora_fuse as lora_fuse

    for key, value in dict(
        in_channels = 4,
        num_layers = adapters.LAYERS,
        attention_head_dim = 8,
        num_attention_heads = 2,
        intermediate_size = adapters.FFN,
        adaln_dim = 8,
        llm_features_dim = 8,
        mrope_section = (2, 1, 1),
    ).items():
        monkeypatch.setitem(_TINY, key, value)
    repo = _vendor_fp8_repo(tmp_path)
    file = tmp_path / "lora.safetensors"
    st.save_file(adapters._folded(adapters._adapter(), "diffusion_model."), str(file))

    def render(pipe):
        generator = torch.Generator().manual_seed(1)
        indicator = torch.full((1, 12), 2)
        indicator[:, :4] = 3
        inputs = dict(
            hidden_states = torch.randn(1, 12, 4, generator = generator).bfloat16(),
            encoder_hidden_states = torch.randn(1, 12, 8, generator = generator).bfloat16(),
            timestep = torch.tensor([0.5], dtype = torch.bfloat16),
            position_ids = torch.arange(12)[None, :, None].expand(1, 12, 3),
            segment_ids = torch.ones(1, 12, dtype = torch.long),
            indicator = indicator,
        )
        with torch.no_grad():
            return pipe.transformer(**inputs, return_dict = False)[0]

    seen = []
    for stored in (False, True):
        model = ide.load_ideogram4_transformer(
            repo, "transformer", torch.bfloat16, fp8_storage = stored
        )
        pipe = diffusers.Ideogram4Pipeline(
            **dict.fromkeys(
                ("scheduler", "vae", "text_encoder", "tokenizer", "unconditional_transformer")
            ),
            transformer = model,
        )
        assert mod._lora_load_block_reason(pipe) is None
        plain = render(pipe)
        lora_files.load_adapter(pipe, str(file), "x", adapters.FAMILY)
        lora_files.set_adapter_weights(pipe, ["x"], [0.5])
        with_lora = render(pipe)
        if stored:
            assert not lora_fuse.fuse(pipe, [model], types.SimpleNamespace(info = print))
        lora_files.unload_adapters(pipe)
        assert torch.equal(render(pipe), plain) and not torch.equal(with_lora, plain)
        seen.append(with_lora)
    assert torch.equal(*seen)
