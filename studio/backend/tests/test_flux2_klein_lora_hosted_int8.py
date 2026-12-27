# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
if not hasattr(diffusers, "Flux2KleinPipeline"):
    pytest.skip("this diffusers has no FLUX.2 klein", allow_module_level = True)

from safetensors.torch import save_file

from core.inference import diffusion as D
from core.inference import diffusion_denoiser_prequant as DP
from core.inference import diffusion_lora as L
from core.inference import diffusion_lora_files as lora_files
from core.inference.diffusion_families import detect_family

from . import test_diffusion_pipeline_prequant as plans

REPO = "black-forest-labs/FLUX.2-klein-4B"
FAM = detect_family(REPO)
DIM = 512
BLOCK = "double_blocks.0.img_attn.qkv"

ORDINARY = {
    "peft": ["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"],
    "fused lora": [
        f"diffusion_model.{BLOCK}.lora_A.weight",
        f"diffusion_model.{BLOCK}.lora_B.weight",
    ],
    "kohya": ["lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight"],
    "dora": ["transformer.transformer_blocks.0.attn.to_q.lora_magnitude_vector"],
    "lokr on split layers": ["single_transformer_blocks.0.attn.to_out.lokr_w1", "proj_out.lokr_w1"],
    "lokr on the single block": [
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w1",
        "diffusion_model.single_blocks.0.linear1.lokr_w1",
    ],
    "lokr that fails on both": ["lora_unet_double_blocks_0_txt_attn_qkv.lokr_w1"],
    "lycoris": ["lycoris_transformer_blocks_0_attn_to_q.lokr_w1"],
}
FUSED = {
    "bfl": [f"diffusion_model.{BLOCK}.lokr_w1", f"diffusion_model.{BLOCK}.lokr_w2_a"],
    "diffusers": ["transformer.transformer_blocks.0.attn.to_added_qkv.lokr_w2"],
}


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(DP, "_KINDS_SEEN", {})
    monkeypatch.delenv(DP.HOSTED_INT8_LORA_ENV, raising = False)


@pytest.mark.parametrize("kind", ORDINARY)
def test_a_file_the_int8_weights_can_carry(kind):
    assert not DP.lora_keys_need_dense(FAM, ORDINARY[kind])


@pytest.mark.parametrize("kind", FUSED)
def test_a_lokr_on_joined_layers_needs_the_released_weights(kind):
    assert DP.lora_keys_need_dense(FAM, ORDINARY["peft"] + FUSED[kind])
    assert not DP.lora_keys_need_dense(detect_family("Tongyi-MAI/Z-Image-Turbo"), FUSED[kind])


def _file(folder, name, keys):
    path = folder / f"{name}.safetensors"
    save_file({k: torch.zeros(1) for k in keys}, str(path))
    return str(path)


def _plan(monkeypatch, sources, **kwargs):
    if sources is not None:
        monkeypatch.setattr(
            L, "lora_sources", lambda loras, **_k: [sources[i] for i, w in loras if w]
        )
    monkeypatch.setattr(D, "native_quant_scheme", lambda *_a, **_k: None)
    backend = plans._settle_backend(monkeypatch, scheme = "int8")
    return backend._pipeline_planned_denoiser_scheme(
        FAM,
        base = REPO,
        repo_id = REPO,
        kind = "pipeline",
        transformer_quant = None,
        speed_mode = None,
        **kwargs,
    )


def test_the_plan_follows_the_hardest_file(monkeypatch, tmp_path):
    sources = {
        "lora": _file(tmp_path, "lora", ORDINARY["fused lora"]),
        "lokr": _file(tmp_path, "lokr", FUSED["bfl"]),
        "torn": str(tmp_path / "torn.safetensors"),
    }
    (tmp_path / "torn.safetensors").write_bytes(b"\x00" * 4)
    plan = lambda *loras: _plan(monkeypatch, sources, loras = list(loras))
    assert plan() == plan(("lora", 0.8)) == plan(("lora", 1.0), ("lokr", 0.0)) == "int8"
    assert plan(("lokr", 0.8)) is None
    assert plan(("lora", 0.8), ("lokr", 0.8)) is None
    assert plan(("torn", 0.8)) is None
    monkeypatch.setenv(DP.HOSTED_INT8_LORA_ENV, "0")
    assert plan(("lora", 0.8)) is None


def test_a_hub_file_is_asked_once_and_only_its_header(monkeypatch):
    asked = []

    def keys(source, token = None):
        asked.append((source, token))
        return FUSED["bfl"] if source[0] == "a/lokr" else ORDINARY["peft"]

    monkeypatch.setattr(L, "lora_file_keys", keys)
    listed = []

    def pick(repo, token, **_kwargs):
        listed.append((repo, token))
        return "x.safetensors"

    monkeypatch.setattr(L, "_pick_repo_weight_file", pick)
    for _ in range(2):
        assert _plan(monkeypatch, None, loras = [("a/lora", 1.0)], hf_token = "t") == "int8"
        assert _plan(monkeypatch, None, loras = [("a/lora", 1), ("a/lokr", 1)], hf_token = "t") is None
    assert listed == [("a/lora", "t"), ("a/lokr", "t")]
    assert asked == [((repo, "x.safetensors"), token) for repo, token in listed]


def test_a_file_replaced_on_disk_is_read_again(monkeypatch, tmp_path):
    sources = {"mine": _file(tmp_path, "mine", ORDINARY["peft"])}
    assert _plan(monkeypatch, sources, loras = [("mine", 1.0)]) == "int8"
    _file(tmp_path, "mine", FUSED["bfl"])
    assert _plan(monkeypatch, sources, loras = [("mine", 1.0)]) is None


@pytest.mark.parametrize("kind, scheme", [("peft", "int8"), ("bfl", None)])
def test_a_load_from_disk_only_never_asks_the_hub(monkeypatch, tmp_path, kind, scheme):
    import huggingface_hub

    from utils import hf_xet_fallback

    path = _file(tmp_path, "x", (ORDINARY | FUSED)[kind])

    def cached(repo, name, token, *, local_files_only, **_kwargs):
        assert local_files_only and (repo, name) == ("a/lora", "x.safetensors")
        return path

    def hub(*_a, **_k):
        raise AssertionError("asked the Hub")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", cached)
    for name in ("list_repo_files", "parse_safetensors_file_metadata"):
        monkeypatch.setattr(huggingface_hub.HfApi, name, hub)
    seen = []
    takes = D.hosted_int8_takes_lora_files
    monkeypatch.setattr(
        D, "hosted_int8_takes_lora_files", lambda *a, **k: seen.append(k) or takes(*a, **k)
    )
    monkeypatch.setattr(D, "denoiser_prequant_cached", lambda *_a, **_k: True)
    plan = _plan(monkeypatch, None, loras = [("a/lora", 1.0)], local_files_only = True)
    assert (plan, seen) == (scheme, [{"local_files_only": True}])


def test_a_hub_that_does_not_answer_is_asked_again(monkeypatch):
    def down(*_a, **_k):
        raise OSError("offline")

    sources = {"lora": ("a/lora", "x.safetensors")}
    monkeypatch.setattr(L, "lora_file_keys", down)
    assert _plan(monkeypatch, sources, loras = [("lora", 1.0)]) is None
    monkeypatch.setattr(L, "lora_file_keys", lambda *_a, **_k: ORDINARY["peft"])
    assert _plan(monkeypatch, sources, loras = [("lora", 1.0)]) == "int8"


def _pipe():
    torch.manual_seed(0)
    model = diffusers.Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 128,
        num_attention_heads = 4,
        joint_attention_dim = 256,
        timestep_guidance_channels = 256,
        mlp_ratio = 3.0,
        axes_dims_rope = (32, 32, 32, 32),
        guidance_embeds = False,
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std = 0.02)
    return diffusers.Flux2KleinPipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = None,
        text_encoder = None,
        tokenizer = None,
        transformer = model.eval().to(torch.bfloat16),
    )


def _to_int8(pipe):
    from core.inference.diffusion_comfy_quant import _int8_tensor
    from core.inference.diffusion_convrot import _install_rotation, quantize_convrot_int8_weight

    count = 0
    for name, m in list(pipe.transformer.named_modules()):
        if (
            not isinstance(m, torch.nn.Linear)
            or "lora_" in name
            or "transformer_blocks" not in name
        ):
            continue
        codes, scale = quantize_convrot_int8_weight(m.weight.float(), 256)
        weight = _int8_tensor(name + ".weight", codes, scale, torch.bfloat16)
        m.weight = torch.nn.Parameter(weight, requires_grad = False)
        _install_rotation(m, 256)
        count += 1
    return count


def _step(pipe):
    g = torch.Generator().manual_seed(5)
    ids = lambda n: torch.cat([torch.zeros(1, n, 3), torch.arange(n)[None, :, None]], -1)
    with torch.no_grad():
        return pipe.transformer(
            hidden_states = torch.randn(1, 32, 16, generator = g).bfloat16(),
            encoder_hidden_states = torch.randn(1, 32, 256, generator = g).bfloat16(),
            timestep = torch.tensor([0.5]),
            img_ids = ids(32),
            txt_ids = ids(32),
            guidance = None,
            return_dict = False,
        )[0]


def _attach(pipe, path):
    lora_files.load_adapter(pipe, path, "style", FAM.name)
    lora_files.set_adapter_weights(pipe, ["style"], [0.8])


def _style(folder, kind):
    g = torch.Generator().manual_seed(1)
    r = lambda *s: 0.2 * torch.randn(*s, generator = g)
    if kind == "lora":
        state = {
            f"diffusion_model.{BLOCK}.lora_A.weight": r(4, DIM),
            f"diffusion_model.{BLOCK}.lora_B.weight": r(3 * DIM, 4),
        }
    elif kind == "split lokr":
        state = {
            "transformer_blocks.0.attn.to_q.lokr_w1": r(8, 8),
            "transformer_blocks.0.attn.to_q.lokr_w2": r(DIM // 8, DIM // 8),
        }
    else:
        state = {
            f"diffusion_model.{BLOCK}.lokr_w1": r(8, 8),
            f"diffusion_model.{BLOCK}.lokr_w2": r(3 * DIM // 8, DIM // 8),
        }
    path = str(folder / f"{kind.replace(' ', '_')}.safetensors")
    save_file(state, path)
    return path


@pytest.mark.parametrize("kind", ["lora", "split lokr"])
def test_an_adapter_on_the_finished_int8_file_equals_one_attached_before(tmp_path, kind):
    pytest.importorskip("torchao")
    path = _style(tmp_path, kind)
    before, hosted = _pipe(), _pipe()
    _attach(before, path)
    assert _to_int8(before) == _to_int8(hosted) > 0
    plain = _step(hosted)
    _attach(hosted, path)
    with_lora = _step(hosted)
    assert torch.equal(with_lora, _step(before))
    assert not torch.equal(with_lora, plain)


def test_why_a_joined_lokr_is_kept_away_from_int8(tmp_path):
    pytest.importorskip("torchao")
    path = _style(tmp_path, "joined lokr")
    dense = _pipe()
    _attach(dense, path)
    hosted = _pipe()
    _to_int8(hosted)
    with pytest.raises(Exception, match = "LoKr"):
        _attach(hosted, path)


@pytest.mark.parametrize(
    "repo", ["black-forest-labs/FLUX.1-dev", "black-forest-labs/FLUX.1-schnell"]
)
def test_a_flux1_lora_reads_the_hosted_int8_file(monkeypatch, repo):
    monkeypatch.setattr(D, "native_quant_scheme", lambda *_a, **_k: None)
    backend = plans._settle_backend(monkeypatch, scheme = "int8")
    asked = dict(base = repo, repo_id = repo, kind = "pipeline", transformer_quant = None)
    plan = lambda **k: backend._pipeline_planned_denoiser_scheme(  # noqa: E731
        detect_family(repo), speed_mode = None, **asked, **k
    )
    assert plan() == plan(loras = [("someone/style", 0.8)]) == "int8"
    monkeypatch.setenv(DP.HOSTED_INT8_LORA_ENV, "0")
    assert plan(loras = [("someone/style", 0.8)]) is None
