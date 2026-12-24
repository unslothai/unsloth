# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A FLUX.2-klein / Z-Image mirror snapshot staged around a hosted pre-quantized transformer holds
transformer/config.json and no shards; the media auto-switch must plan it by repo id, not refuse it."""

import json
import struct

import pytest

from core.inference import gpu_arbiter as arb
from core.inference import media_locality as locality
from core.inference import media_model_index as mmi
from core.inference.media_model_index import MediaModelPick
from core.inference.media_switch_errors import UNSIZED_MISSING

REPO = "unsloth/FLUX.2-klein-4B"

_INDEX = {
    "_class_name": "Flux2KleinPipeline",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3ForCausalLM"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "transformer": ["diffusers", "Flux2Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLFlux2"],
}


def _weights(path):
    header = json.dumps({"w": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 16)


def _snapshot(
    tmp_path,
    repo = REPO,
    *,
    transformer_weights = False,
):
    repo_dir = tmp_path / "hub" / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / "abc123"
    snapshot.mkdir(parents = True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("abc123")
    (snapshot / "model_index.json").write_text(json.dumps(_INDEX))
    (snapshot / "scheduler").mkdir()
    (snapshot / "scheduler" / "scheduler_config.json").write_text("{}")
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer" / "tokenizer.json").write_text("{}")
    (snapshot / "tokenizer" / "tokenizer_config.json").write_text("{}")
    for component, filename in (
        ("text_encoder", "model.safetensors"),
        ("vae", "diffusion_pytorch_model.safetensors"),
        ("transformer", "diffusion_pytorch_model.safetensors"),
    ):
        (snapshot / component).mkdir()
        (snapshot / component / "config.json").write_text("{}")
        if component != "transformer" or transformer_weights:
            _weights(snapshot / component / filename)
    return snapshot


class _Planner:
    def __init__(self, entries, seen):
        self.entries, self.seen = entries, seen

    def download_plan(self, model_path, **kwargs):
        self.seen.append(model_path)
        return {"total_bytes": 5 if self.entries else 0, "entries": self.entries}


def _plan_with(monkeypatch, entries):
    seen = []
    monkeypatch.setattr(locality, "plan_gpu_ordinal", lambda: None)
    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner(entries, seen)])
    return seen


def test_a_prequant_seeded_flux2_snapshot_is_planned_against_its_repo(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    pick = MediaModelPick(REPO, str(snapshot))
    # the prequant transformer is cached, so the planner (asked about the repo the switch loads) finds nothing
    seen = _plan_with(monkeypatch, [])
    assert locality.missing_download_bytes(arb.DIFFUSION, pick) == 0
    assert seen == [REPO]
    # neither the prequant nor the dense shards are cached: still refused, sized like any hub pick
    _plan_with(monkeypatch, [{"repo_id": "unsloth/FLUX.2-klein-4B-FP8"}])
    assert locality.missing_download_bytes(arb.DIFFUSION, pick) == 5


def test_a_seeded_snapshot_also_staged_for_the_encoder_seed_is_planned(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    (snapshot / "text_encoder" / "model.safetensors").unlink()
    assert locality.seeded_cache_repo(snapshot) == REPO
    _plan_with(monkeypatch, [])
    assert locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(REPO, str(snapshot))) == 0


@pytest.mark.parametrize(
    "damage",
    [
        lambda s: (s / "transformer" / "config.json").unlink(),
        lambda s: (s / "text_encoder" / "config.json").unlink(),
        # the seeded component's config is still read from the snapshot, so it has to parse
        lambda s: (s / "transformer" / "config.json").write_text("{"),
        lambda s: (s / "transformer" / "config.json").write_text("[]"),
        lambda s: (s / "vae" / "diffusion_pytorch_model.safetensors").unlink(),
        lambda s: (s / "tokenizer" / "tokenizer.json").unlink(),
        lambda s: (s.parent.parent / "refs" / "main").write_text("def456"),
    ],
)
def test_a_snapshot_with_any_other_gap_is_still_refused_unsized(tmp_path, monkeypatch, damage):
    snapshot = _snapshot(tmp_path)
    damage(snapshot)
    seen = _plan_with(monkeypatch, [])
    assert locality.seeded_cache_repo(snapshot) is None
    assert (
        locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(REPO, str(snapshot)))
        == UNSIZED_MISSING
    )
    assert seen == []


def test_a_complete_snapshot_keeps_loading_from_its_path(tmp_path):
    snapshot = _snapshot(tmp_path, transformer_weights = True)
    assert locality.seeded_cache_repo(snapshot) is None


def test_a_mirrored_base_id_resolves_to_its_downloaded_mirror(tmp_path, monkeypatch):
    pick = MediaModelPick(REPO, str(_snapshot(tmp_path)))
    monkeypatch.setattr(mmi, "_cached_index", lambda task: {REPO.lower(): pick})
    assert (
        mmi.resolve_local_media_model("black-forest-labs/FLUX.2-klein-4B", task = mmi.IMAGE_TASK)
        is pick
    )
    assert mmi.resolve_local_media_model(REPO, task = mmi.IMAGE_TASK) is pick
    # an id with no mirror still answers only for itself
    assert mmi.resolve_local_media_model("someone/other-model", task = mmi.IMAGE_TASK) is None


def test_a_base_id_does_not_resolve_to_a_quantized_file_in_its_mirror(tmp_path, monkeypatch):
    # unsloth/Z-Image-GGUF is the mirror of Tongyi-MAI/Z-Image and also holds the GGUF quants
    mirror = "unsloth/Z-Image-GGUF"
    single = tmp_path / "single"
    single.mkdir()
    _weights(single / "model-FP8.safetensors")
    for pick, found in (
        (MediaModelPick(mirror, mirror, "z-image-Q4_K_M.gguf", "gguf"), False),
        (MediaModelPick(mirror, str(single)), False),
        (mmi._AMBIGUOUS, False),
        (MediaModelPick(mirror, str(_snapshot(tmp_path, mirror))), True),
    ):
        monkeypatch.setattr(mmi, "_cached_index", lambda task, p = pick: {mirror.lower(): p})
        resolved = mmi.resolve_local_media_model("Tongyi-MAI/Z-Image", task = mmi.IMAGE_TASK)
        assert resolved is (pick if found else None)


def test_a_downloaded_base_wins_over_its_mirror(monkeypatch):
    base = MediaModelPick("Tongyi-MAI/Z-Image-Turbo", "/hub/base")
    mirror = MediaModelPick("unsloth/Z-Image-Turbo", "/hub/mirror")
    monkeypatch.setattr(
        mmi,
        "_cached_index",
        lambda task: {"tongyi-mai/z-image-turbo": base, "unsloth/z-image-turbo": mirror},
    )
    assert mmi.resolve_local_media_model("Tongyi-MAI/Z-Image-Turbo", task = mmi.IMAGE_TASK) is base


WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

_WAN_INDEX = {
    "_class_name": "WanPipeline",
    "scheduler": ["diffusers", "UniPCMultistepScheduler"],
    "text_encoder": ["transformers", "UMT5EncoderModel"],
    "tokenizer": ["transformers", "T5TokenizerFast"],
    "transformer": ["diffusers", "WanTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
}


def _wan_snapshot(tmp_path):
    """The text encoder came from a prequant seed: its folder keeps config.json and the shard index, no shards."""
    snapshot = _snapshot(tmp_path, WAN, transformer_weights = True)
    (snapshot / "model_index.json").write_text(json.dumps(_WAN_INDEX))
    encoder = snapshot / "text_encoder"
    (encoder / "model.safetensors").unlink()
    (encoder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
    )
    return snapshot


def test_a_video_snapshot_with_a_seeded_text_encoder_is_planned_against_its_repo(
    tmp_path, monkeypatch
):
    snapshot = _wan_snapshot(tmp_path)
    pick = MediaModelPick(WAN, str(snapshot))
    seen = _plan_with(monkeypatch, [])
    assert locality.missing_download_bytes(arb.VIDEO, pick) == 0
    assert seen == [WAN]
    _plan_with(monkeypatch, [{"repo_id": WAN}])
    assert locality.missing_download_bytes(arb.VIDEO, pick) == 5


def test_a_seeded_second_denoiser_or_encoder_is_planned_against_its_repo(tmp_path, monkeypatch):
    """Wan 2.2 A14B seeds both experts; FLUX.1 seeds its T5 encoder, text_encoder_2."""
    for owner, repo, spec in (
        (arb.VIDEO, "unsloth/Wan2.2-T2V-A14B-FP8", {"transformer_2": _WAN_INDEX["transformer"]}),
        (
            arb.DIFFUSION,
            "unsloth/FLUX.1-schnell",
            {"text_encoder_2": ["transformers", "T5EncoderModel"]},
        ),
    ):
        snapshot = _snapshot(tmp_path, repo)
        (snapshot / "model_index.json").write_text(json.dumps({**_WAN_INDEX, **spec}))
        config = snapshot / next(iter(spec)) / "config.json"
        config.parent.mkdir()
        config.write_text("{}")
        seen = _plan_with(monkeypatch, [])
        pick = MediaModelPick(repo, str(snapshot))
        assert locality.missing_download_bytes(owner, pick) == 0
        assert seen == [repo]
        config.unlink()
        assert locality.missing_download_bytes(owner, pick) == UNSIZED_MISSING


@pytest.mark.parametrize(
    "damage",
    [
        lambda s: (s / "vae" / "diffusion_pytorch_model.safetensors").unlink(),
        lambda s: (s / "text_encoder" / "config.json").write_text("{"),
    ],
)
def test_a_video_snapshot_with_another_gap_is_still_refused(tmp_path, monkeypatch, damage):
    snapshot = _wan_snapshot(tmp_path)
    damage(snapshot)
    seen = _plan_with(monkeypatch, [])
    assert (
        locality.missing_download_bytes(arb.VIDEO, MediaModelPick(WAN, str(snapshot)))
        == UNSIZED_MISSING
    )
    assert seen == []


def test_the_video_switch_loads_a_seeded_snapshot_by_its_repo(tmp_path, monkeypatch):
    import asyncio

    import routes.video as route
    from core.inference import media_auto_switch as mas

    seen = []

    async def _load(
        request,
        subject,
        user_initiated = True,
    ):
        seen.append((request.model_path, request.display_repo_id))

    monkeypatch.setattr(route, "load_video_model_gated", _load)
    snapshot = _wan_snapshot(tmp_path)
    asyncio.run(mas._start_load(arb.VIDEO, MediaModelPick(WAN, str(snapshot)), "s"))
    full = _snapshot(tmp_path / "full", WAN, transformer_weights = True)
    (full / "model_index.json").write_text(json.dumps(_WAN_INDEX))
    asyncio.run(mas._start_load(arb.VIDEO, MediaModelPick(WAN, str(full)), "s"))
    assert seen == [(WAN, WAN), (str(full), WAN)]


def test_a_complete_ltx25_dev_snapshot_keeps_loading_from_its_path(tmp_path, monkeypatch):
    """Only a distilled LTX-2.5 load reads latent_upsampler/, and the cache folder's repo name tells the two apart."""
    from core.inference import video_ltx25

    monkeypatch.delenv(video_ltx25.TWO_STAGE_ENV, raising = False)
    repo = "org/LTX-2.5-dev"
    snapshot = _snapshot(tmp_path, repo, transformer_weights = True)
    index = {
        "_class_name": "LTX2Pipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Gemma4UnifiedForConditionalGeneration"],
        "tokenizer": ["transformers", "GemmaTokenizer"],
        "transformer": ["diffusers", "LTX2VideoTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLLTX2Video"],
        "audio_vae": ["diffusers", "AutoencoderKLLTX2Audio"],
        "vocoder": ["ltx2", "LTX2VocoderWithBWE"],
        "connectors": ["ltx2", "LTX2TextConnectors"],
    }
    (snapshot / "model_index.json").write_text(json.dumps(index))
    for component in ("audio_vae", "vocoder", "connectors"):
        (snapshot / component).mkdir()
        (snapshot / component / "config.json").write_text("{}")
        _weights(snapshot / component / "diffusion_pytorch_model.safetensors")
    assert locality._pipeline_components_present(snapshot, display_repo_id = repo)
    assert locality.seeded_cache_repo(snapshot) is None
