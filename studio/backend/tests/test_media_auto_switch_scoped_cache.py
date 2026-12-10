# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Media auto-switch serves a model its own page downloaded (unslothai/unsloth#22554)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import core.inference.gpu_arbiter as arb
import core.inference.media_auto_switch as mas
import core.inference.media_locality as locality
from core.inference.media_model_index import MediaModelPick

_REPO = "MiniMaxAI/MiniMax-H3-Image"


def _scoped_snapshot(
    root: Path,
    repo: str = _REPO,
    *,
    main: bool = True,
) -> Path:
    """An Images page fp8 load: hosted DiT and encoder elsewhere, so both folders lack weights."""
    repo_dir = root / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / "abc123"
    for folder in ("transformer", "text_encoder", "vae", "scheduler"):
        (snapshot / folder).mkdir(parents = True)
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3ImagePipeline",
                "transformer": ["diffusers", "MiniMaxH3DiTModel"],
                "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
                "vae": ["diffusers", "MiniMaxH3ImageVAE"],
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            }
        )
    )
    (snapshot / "transformer" / "config.json").write_text("{}")
    (snapshot / "vae" / "config.json").write_text("{}")
    (snapshot / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"\0")
    (snapshot / "scheduler" / "scheduler_config.json").write_text("{}")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("abc123" if main else "other")
    return snapshot


class _Planner:
    """Missing bytes per transformer_quant; the load the Images page ran was fp8."""

    def __init__(self, missing_by_quant: dict, seen: list):
        self.missing_by_quant = missing_by_quant
        self.seen = seen

    def download_plan(self, model_path, **kwargs):
        quant = kwargs.get("transformer_quant")
        self.seen.append((model_path, quant))
        missing = self.missing_by_quant.get(quant, 27_000)
        return {"total_bytes": missing, "entries": [{"repo_id": "x"}] if missing else []}


@pytest.fixture
def planner(monkeypatch):
    seen: list = []
    missing = {None: 27_000, "fp8": 0}
    monkeypatch.setattr(locality, "plan_gpu_ordinal", lambda: None)
    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner(missing, seen)])
    return missing, seen


def test_a_scoped_cache_snapshot_is_planned_by_its_repo_id(tmp_path, planner):
    missing, seen = planner
    missing[None] = 0
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    # Before: the empty text_encoder/ refused it unsized, without asking the planner.
    assert locality.missing_download_bytes(arb.DIFFUSION, pick) == 0
    assert seen == [(_REPO, None)]


def test_a_partial_folder_outside_the_cache_is_still_refused(tmp_path, planner):
    _missing, seen = planner
    plain = _scoped_snapshot(tmp_path).rename(tmp_path / "plain")
    assert locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(_REPO, str(plain))) == -1
    stale = _scoped_snapshot(tmp_path / "stale", main = False)
    assert locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(_REPO, str(stale))) == -1
    assert seen == []


def test_the_downloaded_build_is_found_when_auto_would_fetch_another(tmp_path, planner):
    _missing, seen = planner
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    assert locality.cached_build(arb.DIFFUSION, pick) == (0, "fp8")
    assert seen == [(_REPO, None), (_REPO, "fp8")]


def test_nothing_cached_keeps_the_auto_shortfall(tmp_path, planner):
    missing, _seen = planner
    missing["fp8"] = 5
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    assert locality.cached_build(arb.DIFFUSION, pick) == (27_000, None)


def test_an_unanswered_plan_tries_no_other_build(tmp_path, monkeypatch, planner):
    _missing, seen = planner
    monkeypatch.setattr(locality, "missing_download_bytes", lambda *a, **k: seen.append(k) or None)
    assert locality.cached_build(arb.DIFFUSION, MediaModelPick(_REPO, _REPO)) == (None, None)
    assert seen == [{}]


def test_a_gguf_pick_has_no_other_build(tmp_path, monkeypatch, planner):
    _missing, seen = planner
    pick = MediaModelPick("org/x-GGUF", "org/x-GGUF", "x-Q4_K_M.gguf", "gguf")
    assert locality.cached_build(arb.DIFFUSION, pick) == (27_000, None)
    assert [quant for _path, quant in seen] == [None]


@pytest.mark.parametrize("owner", [arb.DIFFUSION, arb.VIDEO])
def test_the_switch_loads_the_cached_build_by_repo_id(tmp_path, monkeypatch, owner):
    snapshot = _scoped_snapshot(tmp_path)
    requests: list = []

    async def _load(request, subject, user_initiated):
        requests.append((request, user_initiated))

    import routes.inference as inference_routes
    import routes.video as video_routes

    monkeypatch.setattr(inference_routes, "load_diffusion_model_gated", _load)
    monkeypatch.setattr(video_routes, "load_video_model_gated", _load)

    asyncio.run(
        mas._start_load(owner, MediaModelPick(_REPO, str(snapshot)), "s", transformer_quant = "fp8")
    )

    ((request, user_initiated),) = requests
    assert request.model_path == _REPO
    assert request.display_repo_id == _REPO
    assert request.transformer_quant == "fp8"
    assert user_initiated is False


def test_a_complete_local_pipeline_still_loads_by_path(tmp_path, monkeypatch):
    snapshot = _scoped_snapshot(tmp_path)
    for folder, name in (
        ("transformer", "model.safetensors"),
        ("text_encoder", "model.safetensors"),
    ):
        (snapshot / folder / name).write_bytes(b"\0")
    (snapshot / "text_encoder" / "config.json").write_text("{}")
    requests: list = []

    async def _load(request, subject, user_initiated):
        requests.append(request)

    import routes.inference as inference_routes

    monkeypatch.setattr(inference_routes, "load_diffusion_model_gated", _load)
    asyncio.run(mas._start_load(arb.DIFFUSION, MediaModelPick(_REPO, str(snapshot)), "s"))

    assert [(r.model_path, r.transformer_quant) for r in requests] == [(str(snapshot), None)]


_H3_FILES = (
    "minimax_h3_fl2va_pruned-Q8_0.gguf",
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
    "vae/official/minimax_h3_video_vae_fp16.safetensors",
    "vae/official/minimax_h3_audio_vae_fp32.safetensors",
)


def _h3_plan_with_hub_down(monkeypatch, cached):
    import httpx
    from core.inference import hub_reachability
    from core.inference.diffusion import DiffusionBackend
    from core.inference.video import VideoBackend

    # The timeout marks the Hub down process-wide; keep that out of other tests.
    monkeypatch.setattr(hub_reachability, "_UNREACHABLE", {})

    class _Down:
        def model_info(self, *args, **kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Down())
    monkeypatch.setattr(
        DiffusionBackend,
        "_hub_file_is_loadable",
        staticmethod(lambda repo, name, revision = None, size = None: name in cached),
    )
    monkeypatch.setattr("core.inference.video._cached_checkpoint_file", lambda repo, name: None)
    return VideoBackend._h3_native_download_plan(
        "unsloth/MiniMax-H3-GGUF", _H3_FILES[0], hf_token = None
    )


def test_an_unanswered_hub_plans_a_cached_h3_gguf_from_the_cache(monkeypatch):
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES))
    assert not plan.get("plan_failed")
    assert plan["entries"] == [] and plan["total_bytes"] == 0


def test_an_unanswered_hub_with_a_file_missing_stays_unverified(monkeypatch):
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES[:-1]))
    assert plan["plan_failed"] is True
