# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

from core.inference.diffusion import _is_trusted_diffusion_repo
from core.inference.diffusion_auto_policy import family_bf16_components_gb
from core.inference.diffusion_families import (
    IDEOGRAM4_FAMILY_NAME,
    assert_flux2_gguf_matches_base,
    default_generation_params,
    detect_family,
    excluded_model_reason,
    family_sd_cpp_supported,
    sd_cpp_companion_only_repo_ids,
    sd_cpp_text_encoders_for,
)
from core.inference.sd_cpp_args import text_encoder_flags_for_family
from core.inference.diffusion_lora import _CURATED, list_loras


@pytest.mark.parametrize(
    "repo_id",
    [
        "ideogram-ai/ideogram-4-fp8",
        "ideogram-ai/ideogram-4-nf4",
        "ideogram-ai/ideogram-4-nf4-diffusers",
    ],
)
def test_detect_family_ideogram4_repos(repo_id):
    fam = detect_family(repo_id)
    assert fam is not None and fam.name == IDEOGRAM4_FAMILY_NAME
    assert fam.pipeline_class == "Ideogram4Pipeline"
    assert fam.transformer_class == "Ideogram4Transformer2DModel"
    # The vendor ships no bf16 repo, so the fp8 export is the family base.
    assert fam.base_repo == "ideogram-ai/ideogram-4-fp8"


def test_detect_family_ideogram4_override():
    fam = detect_family("some/local-path", override = "ideogram-4")
    assert fam is not None and fam.name == IDEOGRAM4_FAMILY_NAME
    assert detect_family("x", override = "ideogram4").name == IDEOGRAM4_FAMILY_NAME


def test_ideogram4_repos_are_trusted_non_gguf():
    for rid in (
        "ideogram-ai/ideogram-4-fp8",
        "ideogram-ai/ideogram-4-nf4",
        "ideogram-ai/ideogram-4-nf4-diffusers",
    ):
        assert _is_trusted_diffusion_repo(rid)
    assert not _is_trusted_diffusion_repo("ideogram-ai/some-future-repo")


@pytest.mark.parametrize(
    "repo_id",
    [
        "black-forest-labs/FLUX.1-Krea-dev",
        "QuantStack/FLUX.1-Krea-dev-GGUF",
        "QuantStack/FLUX.1-Krea-dev-GGUF/flux1-krea-dev-Q4_K_M.gguf",
    ],
)
def test_detect_family_flux1_krea_dev(repo_id):
    # Krea's FLUX.1-dev finetune keeps the dev layout, so it is flux.1, never krea-2.
    fam = detect_family(repo_id)
    assert fam is not None and fam.name == "flux.1"
    assert fam.pipeline_class == "FluxPipeline"


def test_flux1_krea_dev_is_trusted_non_gguf():
    assert _is_trusted_diffusion_repo("black-forest-labs/FLUX.1-Krea-dev")


def test_flux1_krea_dev_generation_defaults():
    # The generic "krea" key (Turbo's recipe) must not swallow this repo.
    assert default_generation_params("black-forest-labs/FLUX.1-Krea-dev") == (20, 3.5)
    assert default_generation_params("QuantStack/FLUX.1-Krea-dev-GGUF") == (20, 3.5)
    assert default_generation_params("krea/Krea-2-Turbo") == (8, 0.0)
    assert default_generation_params("krea/Krea-2-Raw") == (52, 3.5)


def test_flux_dev_and_krea_do_not_inherit_the_schnell_nvfp4_checkpoint():
    from core.inference.diffusion_families import family_prequant_repo

    fam = detect_family("black-forest-labs/FLUX.1-schnell")
    assert fam is not None and fam.name == "flux.1"
    assert (
        family_prequant_repo(fam, "nvfp4", base_repo = "black-forest-labs/FLUX.1-schnell")
        == "unsloth/FLUX.1-schnell-NVFP4"
    )
    for base, fp8_repo in (
        ("black-forest-labs/FLUX.1-dev", "unsloth/FLUX.1-dev-FP8"),
        ("black-forest-labs/FLUX.1-Krea-dev", "unsloth/FLUX.1-Krea-dev-FP8"),
    ):
        assert family_prequant_repo(fam, "nvfp4", base_repo = base) is None
        assert family_prequant_repo(fam, "fp8", base_repo = base) == fp8_repo
        assert family_prequant_repo(fam, "int8", base_repo = base) == fp8_repo


def test_flux2_klein_generation_defaults_distinguish_base_from_distilled():
    for size in ("4B", "9B"):
        assert default_generation_params(f"unsloth/FLUX.2-klein-base-{size}") == (20, 5.0)
        assert default_generation_params(f"unsloth/FLUX.2-klein-{size}") == (4, 1.0)


def test_zimage_base_is_trusted_so_the_gguf_keeps_its_companion_base():
    # Z-Image-GGUF's base_model must pass this gate, else it gets Turbo companions (wrong shift).
    assert _is_trusted_diffusion_repo("Tongyi-MAI/Z-Image")
    assert _is_trusted_diffusion_repo("Tongyi-MAI/Z-Image-Turbo")
    assert not _is_trusted_diffusion_repo("someone/Z-Image-finetune")


def test_zimage_base_has_no_hosted_prequant_to_inherit():
    from core.inference.diffusion_families import family_prequant_repo

    fam = detect_family("Tongyi-MAI/Z-Image-Turbo")
    assert fam is not None and fam.name == "z-image"
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme) == "unsloth/Z-Image-Turbo-FP8"
        assert (
            family_prequant_repo(fam, scheme, base_repo = "Tongyi-MAI/Z-Image-Turbo")
            == "unsloth/Z-Image-Turbo-FP8"
        )
        assert family_prequant_repo(fam, scheme, base_repo = "Tongyi-MAI/Z-Image") is None
        assert family_prequant_repo(fam, scheme, base_repo = "  tongyi-mai/Z-IMAGE ") is None


def test_prequant_exclusion_does_not_break_a_family_type_that_lacks_the_field():
    # VideoFamily's exclusion list is empty by default; a bad read would silently fall back to dense.
    from core.inference.diffusion_families import family_prequant_repo
    from core.inference.diffusion_prequant import resolve_prequant_source
    from core.inference.video_families import detect_video_family

    h3 = detect_video_family("MiniMaxAI/MiniMax-H3")
    assert h3 is not None
    assert getattr(h3, "prequant_excluded_bases", ()) == ()
    for scheme in ("int8", "fp8"):
        assert (
            family_prequant_repo(h3, scheme, base_repo = "MiniMaxAI/MiniMax-H3")
            == "unsloth/MiniMax-H3-FP8"
        )
        source = resolve_prequant_source(h3, scheme, base_repo = "MiniMaxAI/MiniMax-H3")
        assert source is not None and source.location == "unsloth/MiniMax-H3-FP8"


def test_zimage_base_generation_defaults_are_not_the_distilled_recipe():
    assert default_generation_params("Tongyi-MAI/Z-Image") == (25, 3.0)
    assert default_generation_params("unsloth/Z-Image-GGUF") == (25, 3.0)
    assert default_generation_params("Tongyi-MAI/Z-Image-Turbo") == (8, 0.0)
    assert default_generation_params("unsloth/Z-Image-Turbo-GGUF") == (8, 0.0)


@pytest.mark.parametrize(
    "repo_id",
    [
        "Alpha-VLLM/Lumina-Image-2.0",
        "neta-art/NetaYume-Lumina-Image-2.0",
    ],
)
def test_detect_family_lumina2_repos(repo_id):
    fam = detect_family(repo_id)
    assert fam is not None and fam.name == "lumina-2"
    assert fam.pipeline_class == "Lumina2Pipeline"
    assert fam.transformer_class == "Lumina2Transformer2DModel"
    assert fam.base_repo == "Alpha-VLLM/Lumina-Image-2.0"
    assert fam.fp16_incompatible is True


def test_detect_family_lumina2_override_and_next_rejected():
    assert detect_family("x", override = "lumina-2").name == "lumina-2"
    assert detect_family("x", override = "lumina2").name == "lumina-2"
    assert detect_family("Alpha-VLLM/Lumina-Next-SFT-diffusers") is None


def test_lumina2_is_trusted_non_gguf():
    assert _is_trusted_diffusion_repo("Alpha-VLLM/Lumina-Image-2.0")
    assert not _is_trusted_diffusion_repo("Alpha-VLLM/some-future-repo")


def test_lumina2_generation_defaults():
    assert default_generation_params("Alpha-VLLM/Lumina-Image-2.0") == (50, 4.0)


def test_lumina2_prequant_wiring():
    from core.inference.diffusion_families import family_prequant_repo
    fam = detect_family("Alpha-VLLM/Lumina-Image-2.0")
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme) == "unsloth/Lumina-Image-2.0-FP8"


def test_lumina2_bf16_component_table_present():
    fam = detect_family("Alpha-VLLM/Lumina-Image-2.0")
    sizes = family_bf16_components_gb(fam)
    assert sizes is not None
    transformer_gb, encoders_gb, vae_gb = sizes
    # Both are fp32 on disk, so bf16-resident sizes are about half.
    assert 4.0 <= transformer_gb <= 7.0
    assert 4.0 <= encoders_gb <= 7.0
    assert vae_gb <= 0.5


@pytest.mark.parametrize(
    "repo_id",
    [
        "hunyuanvideo-community/HunyuanImage-2.1-Diffusers",
        "QuantStack/HunyuanImage-2.1-GGUF",
        # QuantStack drops the dash; the hunyuanimage2.1 alias covers it.
        "QuantStack/HunyuanImage-2.1-GGUF/HunyuanImage2.1-Q4_K_M.gguf",
    ],
)
def test_detect_family_hunyuanimage21_repos(repo_id):
    fam = detect_family(repo_id)
    assert fam is not None and fam.name == "hunyuanimage-2.1"
    assert fam.pipeline_class == "HunyuanImagePipeline"
    assert fam.transformer_class == "HunyuanImageTransformer2DModel"
    assert fam.base_repo == "hunyuanvideo-community/HunyuanImage-2.1-Diffusers"
    assert fam.cfg_kwarg == "distilled_guidance_scale"
    assert fam.fp16_incompatible is True


def test_detect_family_hunyuanimage21_override_and_30_still_excluded():
    assert detect_family("x", override = "hunyuanimage-2.1").name == "hunyuanimage-2.1"
    assert detect_family("x", override = "hunyuanimage2.1").name == "hunyuanimage-2.1"
    assert detect_family("tencent/HunyuanImage-3.0") is None
    assert excluded_model_reason("tencent/HunyuanImage-3.0") is not None
    assert excluded_model_reason("hunyuanvideo-community/HunyuanImage-2.1-Diffusers") is None


def test_hunyuanimage21_is_trusted_non_gguf():
    assert _is_trusted_diffusion_repo("hunyuanvideo-community/HunyuanImage-2.1-Diffusers")
    assert not _is_trusted_diffusion_repo("hunyuanvideo-community/some-future-repo")


def test_hunyuanimage21_generation_defaults():
    assert default_generation_params("hunyuanvideo-community/HunyuanImage-2.1-Diffusers") == (
        50,
        3.5,
    )


@pytest.mark.parametrize(
    "guidance, scale, branches", [(3.5, 3.5, 2), (6.0, 6.0, 2), (1.0, 1.0, 1), (0.0, 1.0, 1)]
)
def test_hunyuanimage21_guidance_sets_both_guiders(guidance, scale, branches):
    guiders = pytest.importorskip("diffusers.guiders")
    from core.inference.diffusion import _set_guider_scale

    pipe = types.SimpleNamespace(
        guider = guiders.AdaptiveProjectedMixGuidance(),
        ocr_guider = guiders.AdaptiveProjectedMixGuidance(adaptive_projected_guidance_start_step = 38),
    )
    _set_guider_scale(pipe, detect_family("", override = "hunyuanimage-2.1"), guidance)
    for guider in (pipe.guider, pipe.ocr_guider):
        assert (guider.guidance_scale, guider.num_conditions) == (scale, branches)
    # Without guiders (the distilled build), and in a family without them, nothing is set.
    _set_guider_scale(
        types.SimpleNamespace(guider = None), detect_family("", override = "hunyuanimage-2.1"), guidance
    )
    other = types.SimpleNamespace(guider = guiders.AdaptiveProjectedMixGuidance())
    _set_guider_scale(other, detect_family("", override = "flux.1"), 9.0)
    assert other.guider.guidance_scale == 3.5


def test_hunyuanimage21_prequant_wiring():
    from core.inference.diffusion_families import family_prequant_repo
    fam = detect_family("hunyuanvideo-community/HunyuanImage-2.1-Diffusers")
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme) == "unsloth/HunyuanImage-2.1-FP8"


def test_hunyuanimage21_bf16_component_table_present():
    fam = detect_family("hunyuanvideo-community/HunyuanImage-2.1-Diffusers")
    sizes = family_bf16_components_gb(fam)
    assert sizes is not None
    transformer_gb, encoders_gb, vae_gb = sizes
    assert 30.0 <= transformer_gb <= 35.0
    assert 15.0 <= encoders_gb <= 18.0
    assert vae_gb <= 1.0


@pytest.mark.parametrize(
    "repo_id",
    [
        "HiDream-ai/HiDream-I1-Full",
        "HiDream-ai/HiDream-I1-Dev",
        "HiDream-ai/HiDream-I1-Fast",
    ],
)
def test_detect_family_hidream_repos(repo_id):
    fam = detect_family(repo_id)
    assert fam is not None and fam.name == "hidream-i1"
    assert fam.pipeline_class == "HiDreamImagePipeline"
    assert fam.transformer_class == "HiDreamImageTransformer2DModel"
    assert fam.base_repo == "HiDream-ai/HiDream-I1-Full"
    assert fam.fp16_incompatible is True


def test_hidream_override_and_trust():
    assert detect_family("x", override = "hidream-i1").name == "hidream-i1"
    assert detect_family("x", override = "hidream").name == "hidream-i1"
    for rid in (
        "HiDream-ai/HiDream-I1-Full",
        "HiDream-ai/HiDream-I1-Dev",
        "HiDream-ai/HiDream-I1-Fast",
    ):
        assert _is_trusted_diffusion_repo(rid)
    assert not _is_trusted_diffusion_repo("HiDream-ai/some-future-repo")
    assert _is_trusted_diffusion_repo("unsloth/Meta-Llama-3.1-8B-Instruct")


def test_hidream_generation_defaults():
    assert default_generation_params("HiDream-ai/HiDream-I1-Full") == (50, 5.0)
    assert default_generation_params("HiDream-ai/HiDream-I1-Dev") == (28, 0.0)
    assert default_generation_params("HiDream-ai/HiDream-I1-Fast") == (16, 0.0)


def test_hidream_bf16_component_table_present():
    fam = detect_family("HiDream-ai/HiDream-I1-Full")
    sizes = family_bf16_components_gb(fam)
    assert sizes is not None
    transformer_gb, encoders_gb, vae_gb = sizes
    assert 32.0 <= transformer_gb <= 37.0
    assert 26.0 <= encoders_gb <= 32.0
    assert vae_gb <= 0.5


def test_ideogram4_generation_defaults():
    assert default_generation_params("ideogram-ai/ideogram-4-fp8") == (20, 7.0)


def test_ideogram4_bf16_reservation_table_present():
    fam = detect_family("ideogram-ai/ideogram-4-fp8")
    table = family_bf16_components_gb(fam, fam.base_repo)
    assert table is not None
    assert sum(table) > 50.0


def test_ideogram4_memory_table_counts_both_dits():
    fam = detect_family("ideogram-ai/ideogram-4-fp8")
    components = family_bf16_components_gb(fam)
    assert components is not None
    transformer_gb, text_encoders_gb, _vae_gb = components
    # Two bf16 DiTs: a single-DiT entry would under-reserve and OOM.
    assert transformer_gb > 30.0
    assert text_encoders_gb > 5.0


def test_hidream_prequant_wiring():
    from core.inference.diffusion_families import family_prequant_repo
    fam = detect_family("HiDream-ai/HiDream-I1-Full")
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme) == "unsloth/HiDream-I1-Full-FP8"


def test_hidream_distilled_variants_have_no_hosted_prequant_to_inherit():
    from core.inference.diffusion_families import family_prequant_repo
    for repo_id in ("HiDream-ai/HiDream-I1-Dev", "HiDream-ai/HiDream-I1-Fast"):
        fam = detect_family(repo_id)
        for scheme in ("int8", "fp8"):
            assert family_prequant_repo(fam, scheme, base_repo = repo_id) is None
            assert family_prequant_repo(fam, scheme, base_repo = f"  {repo_id.upper()} ") is None
            assert (
                family_prequant_repo(
                    fam, scheme, base_repo = repo_id.replace("HiDream-ai", "unsloth")
                )
                is None
            )


def test_qwen_image_2512_routes_to_its_own_hosted_prequant():
    from core.inference.diffusion_families import family_prequant_repo

    fam = detect_family("Qwen/Qwen-Image-2512")
    assert fam is not None and fam.name == "qwen-image"
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme) == "unsloth/Qwen-Image-FP8"
        assert (
            family_prequant_repo(fam, scheme, base_repo = "Qwen/Qwen-Image")
            == "unsloth/Qwen-Image-FP8"
        )
        for base_repo in (
            "Qwen/Qwen-Image-2512",
            "unsloth/Qwen-Image-2512",
            " QWEN/QWEN-IMAGE-2512 ",
        ):
            assert (
                family_prequant_repo(fam, scheme, base_repo = base_repo)
                == "unsloth/Qwen-Image-2512-FP8"
            )


def test_qwen_image_2512_prequant_filenames_match_its_repo():
    # The .pt the repo serves today must stay in the chain.
    from core.inference.diffusion_prequant import candidate_filenames_of, resolve_prequant_source
    fam = detect_family("Qwen/Qwen-Image-2512")
    for scheme, safetensors_name, pickle_name in (
        ("int8", "Qwen-Image-2512-INT8.safetensors", "Qwen-Image-2512-INT8.pt"),
        ("fp8", "Qwen-Image-2512-FP8.safetensors", "Qwen-Image-2512-FP8.pt"),
    ):
        source = resolve_prequant_source(fam, scheme, base_repo = "Qwen/Qwen-Image-2512")
        assert source is not None
        assert source.location == "unsloth/Qwen-Image-2512-FP8"
        names = list(candidate_filenames_of(source))
        own = [n for n in names if not n.endswith("-ComfyUI.safetensors")]
        assert own[0] == safetensors_name, names
        assert names[0] == (
            safetensors_name.replace(".safetensors", "-ComfyUI.safetensors")
            if scheme == "int8"
            else safetensors_name
        ), names
        assert pickle_name in names[1:], names
        # The legacy repo-agnostic name stays last, for repos predating the model-named one.
        assert names[-1] == f"transformer_{scheme}.pt", names


def test_hidream_quant_schemes_not_denied_and_no_extra_excludes():
    # Routed MoE expert Linears see image+text (M >> 16), so _int_mm's floor never binds.
    from core.inference.diffusion_transformer_quant import (
        _FAMILY_SCHEME_DENY,
        _INT8_EXCLUDE_NAME_TOKENS,
        exclude_tokens_for_scheme,
    )

    assert "hidream-i1" not in _FAMILY_SCHEME_DENY
    assert exclude_tokens_for_scheme("int8", "hidream-i1") == _INT8_EXCLUDE_NAME_TOKENS
    assert exclude_tokens_for_scheme("fp8", "hidream-i1") == ()


def test_hunyuanimage_is_excluded_with_reason():
    reason = excluded_model_reason("tencent/HunyuanImage-3.0")
    assert reason is not None and "diffusers" in reason
    assert detect_family("tencent/HunyuanImage-3.0") is None


def test_excluded_model_reason_none_for_supported_and_unknown():
    assert excluded_model_reason("unsloth/Z-Image-Turbo-GGUF") is None
    assert excluded_model_reason("someorg/some-model") is None


def test_validate_load_request_surfaces_exclusion_reason():
    from core.inference.diffusion import DiffusionBackend
    backend = DiffusionBackend()
    with pytest.raises(ValueError, match = "trust_remote_code"):
        backend.validate_load_request("tencent/HunyuanImage-3.0")


def test_curated_krea2_loras_present_and_well_formed():
    krea = [e for e in _CURATED if e.repo_id and e.repo_id.startswith("krea/Krea-2-LoRA-")]
    assert len(krea) == 9
    for entry in krea:
        assert entry.source == "hub" and entry.fmt == "safetensors"
        assert entry.families == ("krea-2",)
        style = entry.repo_id.split("Krea-2-LoRA-")[-1]
        assert entry.weight_name == f"{style}.safetensors"


def test_list_loras_family_filter_gates_krea_entries():
    krea_ids = {e.id for e in _CURATED if e.families == ("krea-2",)}
    assert krea_ids
    listed_for_krea = {e.id for e in list_loras(family = "krea-2")}
    assert krea_ids <= listed_for_krea
    listed_for_flux = {e.id for e in list_loras(family = "flux.1")}
    assert not (krea_ids & listed_for_flux)


def test_convert_fp8_state_dict_dequantizes_and_splits_qkv():
    torch = pytest.importorskip("torch")

    from core.inference.diffusion_ideogram4 import _convert_fp8_state_dict

    hidden = 4
    q = torch.randn(hidden, hidden)
    k = torch.randn(hidden, hidden)
    v = torch.randn(hidden, hidden)
    o = torch.randn(hidden, hidden)
    ff = torch.randn(hidden, hidden)
    fused = torch.cat([q, k, v], dim = 0)  # [3 * hidden, hidden]
    qkv_scale = torch.rand(3 * hidden) + 0.5
    o_scale = torch.rand(hidden) + 0.5
    ff_scale = torch.rand(hidden) + 0.5
    norm = torch.randn(hidden)
    raw = {
        "layers.0.attention.qkv.weight": fused / qkv_scale[:, None],
        "layers.0.attention.qkv.weight_scale": qkv_scale,
        "layers.0.attention.o.weight": o / o_scale[:, None],
        "layers.0.attention.o.weight_scale": o_scale,
        "layers.0.feed_forward.w1.weight": ff / ff_scale[:, None],
        "layers.0.feed_forward.w1.weight_scale": ff_scale,
        "layers.0.attention_norm1.weight": norm,
    }
    out = _convert_fp8_state_dict(raw, hidden, torch.bfloat16)

    # The converter must cast to this dtype, or load_state_dict would silently re-cast.
    assert all(t.dtype == torch.bfloat16 for t in out.values())
    out = _convert_fp8_state_dict(raw, hidden, torch.float32)

    assert not any(key.endswith("_scale") for key in out)
    assert "layers.0.attention.qkv.weight" not in out
    assert "layers.0.attention.o.weight" not in out
    torch.testing.assert_close(out["layers.0.attention.to_q.weight"], q)
    torch.testing.assert_close(out["layers.0.attention.to_k.weight"], k)
    torch.testing.assert_close(out["layers.0.attention.to_v.weight"], v)
    torch.testing.assert_close(out["layers.0.attention.to_out.0.weight"], o)
    torch.testing.assert_close(out["layers.0.feed_forward.w1.weight"], ff)
    torch.testing.assert_close(out["layers.0.attention_norm1.weight"], norm)


def test_ideogram4_repo_is_fp8_detects_local_layout(tmp_path):
    # fp8 is marked by a companion *.weight_scale, which the bnb-4bit mirror lacks.
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")

    from core.inference.diffusion_ideogram4 import ideogram4_repo_is_fp8

    fp8 = tmp_path / "fp8"
    (fp8 / "transformer").mkdir(parents = True)
    st.save_file(
        {
            "layers.0.attention.o.weight": torch.zeros(2, 2),
            "layers.0.attention.o.weight_scale": torch.ones(2),
        },
        str(fp8 / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    assert ideogram4_repo_is_fp8(str(fp8)) is True

    nf4 = tmp_path / "nf4"
    (nf4 / "transformer").mkdir(parents = True)
    st.save_file(
        {"layers.0.attention.to_q.weight": torch.zeros(2, 2)},
        str(nf4 / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    assert ideogram4_repo_is_fp8(str(nf4)) is False

    assert ideogram4_repo_is_fp8(str(tmp_path / "missing")) is False


def test_create_causal_mask_patch_is_self_disabling_and_idempotent():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    import core.inference.diffusion_ideogram4 as ig4
    from diffusers.pipelines.ideogram4 import pipeline_ideogram4 as pipe_mod

    original = pipe_mod.create_causal_mask
    try:
        ig4._CAUSAL_MASK_PATCHED = False
        ig4._patch_create_causal_mask()
        wrapped = pipe_mod.create_causal_mask
        assert wrapped is not original
        ig4._patch_create_causal_mask()
        assert pipe_mod.create_causal_mask is wrapped
    finally:
        pipe_mod.create_causal_mask = original
        ig4._CAUSAL_MASK_PATCHED = False


def test_flux2_klein_9b_resolves_its_own_base_and_text_encoder():
    for repo in (
        "black-forest-labs/FLUX.2-klein-9B",
        "black-forest-labs/FLUX.2-klein-base-9B",
        "black-forest-labs/FLUX.2-klein-base-4B",
    ):
        assert _is_trusted_diffusion_repo(repo), repo

    for repo_id, want_te in (
        ("unsloth/FLUX.2-klein-9B-GGUF", "Qwen3-8B"),
        ("unsloth/FLUX.2-klein-base-9B-GGUF", "Qwen3-8B"),
        ("unsloth/FLUX.2-klein-4B-GGUF", "Qwen3-4B"),
        ("unsloth/FLUX.2-klein-base-4B-GGUF", "Qwen3-4B"),
    ):
        encoders = sd_cpp_text_encoders_for(detect_family(repo_id), repo_id, None)
        assert want_te in encoders[0][1], (repo_id, encoders)


def test_flux2_gguf_base_mismatch_check_fails_open(tmp_path):
    fam = detect_family("unsloth/FLUX.2-klein-9B-GGUF")
    empty = tmp_path / "not-a-gguf.gguf"
    empty.write_bytes(b"")
    assert_flux2_gguf_matches_base(fam, "black-forest-labs/FLUX.2-klein-4B", None)
    assert_flux2_gguf_matches_base(fam, "black-forest-labs/FLUX.2-klein-4B", empty)
    assert_flux2_gguf_matches_base(fam, "unsloth/Something-FP8", empty)
    assert_flux2_gguf_matches_base(
        detect_family("unsloth/FLUX.1-dev-GGUF"), "black-forest-labs/FLUX.2-klein-4B", empty
    )


def test_qwen_image_21_is_reachable_end_to_end_not_just_detectable():
    from core.inference.diffusion_families import (
        _PIPELINE_MIN_DIFFUSERS,
        detect_family,
        detect_family_by_pipeline_class,
    )

    fam = detect_family("Qwen/Qwen-Image-2.1")
    assert fam is not None and fam.name == "qwen-image-2.1"
    assert detect_family("Qwen/Qwen-Image").name == "qwen-image"
    assert detect_family("Qwen/Qwen-Image-2512").name == "qwen-image"
    for alias in ("qwen_image_21", "qwenimage21", "qwen-image-21"):
        assert detect_family("", override = alias) is fam, alias
    assert detect_family_by_pipeline_class("QwenImage21Pipeline") is fam
    assert fam.pipeline_class in _PIPELINE_MIN_DIFFUSERS

    assert _is_trusted_diffusion_repo(fam.base_repo), (
        f"{fam.base_repo} is the family's own base and is not in _TRUSTED_NON_GGUF_REPOS, so "
        "every non-GGUF pick of this family is refused before the pipeline is built"
    )


def test_qwen_image_21_turbo_loads_as_its_own_checkpoint_of_the_family():
    from core.inference.diffusion_families import (
        default_generation_params,
        detect_family,
        family_prequant_repo,
    )
    from core.inference.diffusion_te_prequant import te_base_equivalent

    turbo = "Qwen/Qwen-Image-2.1-Turbo"
    fam = detect_family(turbo)
    assert fam is not None and fam.name == "qwen-image-2.1"
    assert _is_trusted_diffusion_repo(turbo)
    for identifier in (
        turbo,
        "qwen_image_2.1_turbo_Q4_K_M.gguf",
        "/models/qwen-image-21-turbo",
        "/models/qwen_image_21_turbo",
        "/models/qwen-image-21_turbo",
        "/models/qwenimage21-turbo",
        "/models/qwenimage21_turbo",
        "/models/qwenimage21turbo",
        "qwenimage21turbo-Q4_K_M.gguf",
    ):
        assert default_generation_params(identifier) == (8, 1.0), identifier
    for identifier in ("Qwen/Qwen-Image-2.1", "/models/qwen_image_21", "/models/qwenimage21"):
        assert default_generation_params(identifier) == (25, 1.0), identifier
    for scheme in ("int8", "fp8"):
        assert (
            family_prequant_repo(fam, scheme, base_repo = turbo) == "unsloth/Qwen-Image-2.1-Turbo-FP8"
        )
        assert (
            family_prequant_repo(fam, scheme, base_repo = "Qwen/Qwen-Image-2.1")
            == "unsloth/Qwen-Image-2.1-FP8"
        )
    assert family_prequant_repo(fam, "nvfp4", base_repo = turbo) is None
    # Turbo's Qwen3-VL encoder is byte-identical to 2.1's.
    assert te_base_equivalent("Qwen/Qwen-Image-2.1", turbo)
    assert not te_base_equivalent("Qwen/Qwen-Image", turbo)


def test_qwen_image_21_turbo_resolves_its_own_artifact_names(monkeypatch):
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_prequant import resolve_prequant_source

    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CONVROT", raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PREQUANT_COMFY", "0")
    fam = detect_family("Qwen/Qwen-Image-2.1")
    expected = {
        ("Qwen/Qwen-Image-2.1", "int8"): (
            "unsloth/Qwen-Image-2.1-FP8",
            ("Qwen-Image-2.1-INT8-ConvRot.safetensors", "Qwen-Image-2.1-INT8.safetensors"),
        ),
        ("Qwen/Qwen-Image-2.1", "fp8"): (
            "unsloth/Qwen-Image-2.1-FP8",
            ("Qwen-Image-2.1-FP8.safetensors",),
        ),
        ("Qwen/Qwen-Image-2.1-Turbo", "int8"): (
            "unsloth/Qwen-Image-2.1-Turbo-FP8",
            (
                "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors",
                "Qwen-Image-2.1-Turbo-INT8.safetensors",
            ),
        ),
        ("Qwen/Qwen-Image-2.1-Turbo", "fp8"): (
            "unsloth/Qwen-Image-2.1-Turbo-FP8",
            ("Qwen-Image-2.1-Turbo-FP8.safetensors",),
        ),
    }
    for (base, scheme), (repo, declared) in expected.items():
        source = resolve_prequant_source(fam, scheme, base_repo = base)
        assert source.location == repo, (base, scheme)
        assert source.declared_filenames == declared, (base, scheme)
        assert source.filename == declared[0], (base, scheme)
        names = [
            n
            for n in (source.filename, *source.fallback_filenames)
            if not n.startswith("transformer_")
        ]
        assert all(("-Turbo-" in n) == ("Turbo" in base) for n in names), names
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CONVROT", "0")
    for base in ("Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"):
        source = resolve_prequant_source(fam, "int8", base_repo = base)
        assert not any("ConvRot" in n for n in (source.filename, *source.fallback_filenames))


def test_every_image_family_base_repo_is_loadable():
    from core.inference.diffusion_families import _FAMILIES
    unreachable = [
        f.name for f in _FAMILIES if f.base_repo and not _is_trusted_diffusion_repo(f.base_repo)
    ]
    assert (
        not unreachable
    ), f"these families declare a base repo that validate_load_request refuses: {unreachable}"


def test_qwen_image_21_gguf_reaches_sd_cpp_with_its_own_vae_and_a_qwen3vl_encoder():
    fam = detect_family("unsloth/Qwen-Image-2.1-GGUF")
    assert fam is not None and fam.name == "qwen-image-2.1"
    assert family_sd_cpp_supported(fam)

    assert fam.sd_cpp_vae == (
        "unsloth/Qwen-Image-2.1-FP8",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
    )
    # Not the qwen-image VAE: a different latent space that decodes to noise, not an error.
    assert "2.1" in fam.sd_cpp_vae[1]

    encoders = sd_cpp_text_encoders_for(fam, "unsloth/Qwen-Image-2.1-GGUF", None)
    assert len(encoders) == 2
    assert encoders[1] == ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf", "llm_vision")
    repo, filename, kind = encoders[0]
    assert repo == "unsloth/Qwen3-VL-8B-Instruct-GGUF"
    # 4 or 8 bits by the RAM of the PC: test_qwen21_native_text_encoder.py.
    assert filename in {"Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "Qwen3-VL-8B-Instruct-Q8_0.gguf"}
    assert kind == "llm"
    assert text_encoder_flags_for_family(fam.name) == ("--llm",)

    assert fam.sd_cpp_sampling_method == "euler"
    assert fam.sd_cpp_flow_shift is None

    companions = sd_cpp_companion_only_repo_ids()
    assert "unsloth/qwen3-vl-8b-instruct-gguf" in companions
    # The GGUF repo is in no family field, so moving the VAE there would hide every denoiser.
    assert "unsloth/qwen-image-2.1-fp8" not in companions
    assert "qwen/qwen-image-2.1" not in companions


def test_the_pinned_prebuilt_is_one_that_can_load_qwen_image_21():
    """Tag names cannot show Qwen-Image-2.1 support; bump cuda12 and cuda13 together."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "install_sd_cpp_prebuilt.py"
    spec = importlib.util.spec_from_file_location("install_sd_cpp_prebuilt_pin", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DEFAULT_TAG == "master-982-0518b34-u948c5de", (
        "the pinned prebuilt must be one built from a tree carrying Qwen-Image-2.1, FLUX.3 and MOSS-Image; "
        f"{module.DEFAULT_TAG} is not"
    )
    # FLUX.3 Image Klein landed upstream in master-968, MOSS-Image in master-975.
    assert int(module.DEFAULT_TAG.split("-")[1]) >= 975


def test_a_minimum_that_has_not_shipped_does_not_prescribe_an_impossible_upgrade(
    monkeypatch, tmp_path
):
    import pathlib
    import re as _re

    from core.inference import diffusion_families as families
    from core.inference.diffusion_families import _PIPELINE_MIN_DIFFUSERS, _too_old_message

    shipped = pathlib.Path(__file__).resolve().parents[1] / "requirements" / "diffusers-main.txt"
    pin = tmp_path / "diffusers-main.txt"
    pin.write_text(
        shipped.read_text(encoding = "utf-8").replace("\n# diffusers @ git+", "\ndiffusers @ git+"),
        encoding = "utf-8",
    )
    monkeypatch.setattr(families, "_DIFFUSERS_MAIN_PIN", pin)
    monkeypatch.setattr(families, "_UNRELEASED_MIN_DIFFUSERS", frozenset({"0.41.0"}))

    message = _too_old_message("QwenImage21Pipeline", "qwen-image-2.1", "0.40.0")
    assert "pip install -U 'diffusers>=0.41.0'" not in message
    assert "has not been released yet" in message
    assert "git --version" in message, "the likely cause has to be checkable by the reader"

    commit = _re.search(r"@([0-9a-fA-F]{40})\b", pin.read_text(encoding = "utf-8"))
    assert commit is not None, "the main pin must carry a full commit for the zip route to exist"
    assert (
        f"https://github.com/huggingface/diffusers/archive/{commit.group(1).lower()}.zip" in message
    ), message

    released = _too_old_message("Krea2Pipeline", "krea-2", "0.38.0")
    assert "pip install -U 'diffusers>=0.39.0'" in released

    declared = set(_PIPELINE_MIN_DIFFUSERS.values())
    monkeypatch.undo()
    unreleased = families._UNRELEASED_MIN_DIFFUSERS
    assert unreleased <= declared, sorted(unreleased - declared)


def test_qwen_image_21_on_0_40_points_at_the_released_0_41():
    from core.inference.diffusion_families import _UNRELEASED_MIN_DIFFUSERS, _too_old_message

    assert "0.41.0" not in _UNRELEASED_MIN_DIFFUSERS
    message = _too_old_message("QwenImage21Pipeline", "qwen-image-2.1", "0.40.0")
    assert "pip install -U 'diffusers>=0.41.0'" in message
    assert "Settings, Check for updates" in message
    assert "has not been released yet" not in message and "git" not in message, message


def test_qwen_image_21_takes_reference_images_but_is_not_an_edit_only_family():
    from core.inference.diffusion_families import detect_family

    fam = detect_family("Qwen/Qwen-Image-2.1")
    assert fam is not None and fam.name == "qwen-image-2.1"
    assert fam.reference is True
    assert fam.edit is False
    assert fam.pipeline_class == "QwenImage21Pipeline"
    assert fam.img2img_pipeline_class is None
    assert fam.inpaint_pipeline_class is None

    edit = detect_family("Qwen/Qwen-Image-Edit-2511")
    assert edit is not None and edit.name == "qwen-image-edit" and edit.edit is True
    assert edit.pipeline_class != fam.pipeline_class


@pytest.mark.parametrize(
    "name, card, expected",
    [
        ("qwen_image_2.1_turbo-Q4_K_M.gguf", None, "Qwen/Qwen-Image-2.1-Turbo"),
        ("qwen-image-2.1-Q4_K_M.gguf", None, "Qwen/Qwen-Image-2.1"),
        # A card tag decides when there is one, even an untrusted one that falls back to the default.
        ("qwen_image_2.1_turbo-Q4_K_M.gguf", "someone/else", "Qwen/Qwen-Image-2.1"),
    ],
)
def test_a_local_turbo_gguf_resolves_the_turbo_base_by_name(
    monkeypatch, tmp_path, name, card, expected
):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_families import detect_family_for_pick

    monkeypatch.setattr(dmod, "_hf_base_model", lambda repo_id, token: card)
    monkeypatch.setattr(dmod, "_remember_companion_base", lambda repo_id, base: None)
    fam = detect_family_for_pick(str(tmp_path), name, "qwen-image-2.1")
    assert dmod._resolve_base_repo(str(tmp_path), None, fam, None, name) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("flux-2-klein-9b.safetensors", "black-forest-labs/FLUX.2-klein-9B"),
        ("flux-2-klein-9b-fp8.safetensors", "black-forest-labs/FLUX.2-klein-9B"),
        ("flux-2-klein-9b-Q4_K_M.gguf", "black-forest-labs/FLUX.2-klein-9B"),
        ("flux-2-klein-base-9b.safetensors", "black-forest-labs/FLUX.2-klein-base-9B"),
        ("flux-2-klein-base-4b.safetensors", "black-forest-labs/FLUX.2-klein-base-4B"),
        ("flux-2-klein-4b.safetensors", "black-forest-labs/FLUX.2-klein-4B"),
        ("flux-2-klein-4b-Q4_K_M.gguf", "black-forest-labs/FLUX.2-klein-4B"),
    ],
)
def test_a_local_klein_file_resolves_its_variant_base_by_name(
    monkeypatch, tmp_path, name, expected
):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_compat import flux2_pick_mismatch
    from core.inference.diffusion_families import detect_family_for_pick

    monkeypatch.setattr(dmod, "_hf_base_model", lambda repo_id, token: None)
    monkeypatch.setattr(dmod, "_remember_companion_base", lambda repo_id, base: None)
    fam = detect_family_for_pick(str(tmp_path), name, "flux.2-klein")
    base = dmod._resolve_base_repo(str(tmp_path), None, fam, None, name)
    assert base == expected
    if name.endswith(".gguf"):
        import core.inference.diffusion_compat as compat

        dim = 4096 if "9b" in name else 3072
        monkeypatch.setattr(compat, "flux2_inner_dim_for_pick", lambda *a, **k: dim)
        assert flux2_pick_mismatch(fam, str(tmp_path), name, base) is None


@pytest.mark.parametrize(
    "repo, gguf, expected",
    [
        (
            "someone/Qwen-Image-2.1-GGUF",
            "qwen-image-2.1-turbo-Q4_K_M.gguf",
            "Qwen/Qwen-Image-2.1-Turbo",
        ),
        ("someone/Qwen-Image-2.1-Turbo-GGUF", "model-Q4_K_M.gguf", "Qwen/Qwen-Image-2.1-Turbo"),
        # The selected file decides, not a Turbo-named repo or folder.
        ("someone/Qwen-Image-2.1-Turbo-GGUF", "qwen_image_2.1_Q4_K_M.gguf", None),
        ("/models/qwen-image-2.1-turbo", "qwenimage21-Q8_0.gguf", None),
        ("someone/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf", None),
    ],
)
def test_the_selected_file_decides_the_named_variant(repo, gguf, expected):
    from core.inference.diffusion_families import named_variant_base
    assert named_variant_base(detect_family("Qwen/Qwen-Image-2.1"), repo, gguf) == expected


@pytest.mark.parametrize(
    "base, expected",
    [
        ("Qwen/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
        # A local Turbo path gets the Turbo artifact only if the loader's tail compare accepts it.
        ("/models/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
        ("/models/qwen_image_21_turbo", None),
        ("/models/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-FP8"),
        ("Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-FP8"),
    ],
)
def test_a_local_turbo_pipeline_never_plans_the_2_1_artifact(base, expected):
    from core.inference.diffusion_families import family_prequant_repo
    fam = detect_family("Qwen/Qwen-Image-2.1")
    for scheme in ("int8", "fp8"):
        assert family_prequant_repo(fam, scheme, base_repo = base) == expected, (base, scheme)


def test_an_opaque_local_load_with_a_shipped_grid_runs_its_step_count():
    from core.inference.diffusion import _generation_defaults_for
    from core.inference.diffusion_families import generation_params_with_grid

    grid = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
    # No name matches, so the grid's own count applies.
    assert generation_params_with_grid(grid, "/models/opaque", "/models/opaque") == (8, 0.0)
    assert _generation_defaults_for("/models/opaque", None, "/models/opaque", grid) == {
        "steps": 8,
        "guidance": 0.0,
    }
    assert generation_params_with_grid(grid, "Qwen/Qwen-Image-2.1-Turbo") == (8, 1.0)
    assert generation_params_with_grid(None, "/models/opaque") == (9, 0.0)


@pytest.mark.parametrize(
    "parent",
    [
        "/home/flux.1/models",
        "/data/sdxl_backup",
        "D:\\qwen-image\\archive",
        "/srv/2.14_flux.1/test0",
    ],
)
def test_a_parent_folder_keyword_does_not_pick_the_image_family(parent):
    sep = "\\" if "\\" in parent else "/"
    assert detect_family(sep.join([parent, "plain"])) is None
    assert detect_family(sep.join([parent, "plain", "model.safetensors"])) is None
    assert detect_family(sep.join([parent, "plain", "transformer", "model.safetensors"])) is None
    assert default_generation_params(sep.join([parent, "plain", "model.safetensors"])) == (
        default_generation_params("/data/plain/model.safetensors")
    )
    fam = detect_family(sep.join([parent, "FLUX.1-dev"]))
    assert fam is not None and fam.name == "flux.1"
    fam = detect_family(sep.join([parent, "plain", "flux1-schnell-Q4_K_M.gguf"]))
    assert fam is not None and fam.name == "flux.1"
    for sub in ("weights", "checkpoints", "models", "ckpt"):
        nested = sep.join([parent, "Qwen-Image-Edit", sub, "model.safetensors"])
        assert detect_family(nested).name == "qwen-image-edit"
    hf = "/home/sdxl/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev/snapshots/0123abc"
    assert detect_family(hf).name == "flux.1"
    assert detect_family(hf + "/flux1-dev.safetensors").name == "flux.1"
