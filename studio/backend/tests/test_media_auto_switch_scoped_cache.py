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
    """Missing GB per (DiT, encoder) quant, as an L4 planned with a 96 GB budget measured after an
    Images page fp8 / fp8 load: auto wants the hosted int8 DiT and the bf16 encoder."""

    def __init__(self, dit: dict, te: dict, seen: list):
        self.dit, self.te, self.seen = dit, te, seen

    def download_plan(self, model_path, **kwargs):
        dit_quant = kwargs.get("transformer_quant")
        te_quant = kwargs.get("text_encoder_quant")
        self.seen.append((model_path, dit_quant, te_quant))
        missing = self.dit.get(dit_quant, 30) + self.te.get(te_quant, 40)
        return {"total_bytes": missing, "entries": [{"repo_id": "x"}] if missing else []}


@pytest.fixture
def planner(monkeypatch):
    seen: list = []
    monkeypatch.setattr(locality, "_SEARCHES", {})
    dit = {None: 20, "int8": 20, "fp8": 0}
    te = {None: 67, "int8": 0}
    monkeypatch.setattr(locality, "plan_gpu_ordinal", lambda *a: None)
    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner(dit, te, seen)])
    return dit, te, seen


def test_a_scoped_cache_snapshot_is_planned_by_its_repo_id(tmp_path, planner):
    dit, te, seen = planner
    dit[None] = te[None] = 0
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    # Before: the empty text_encoder/ refused it unsized, without asking the planner.
    assert locality.missing_download_bytes(arb.DIFFUSION, pick) == 0
    assert seen == [(_REPO, None, None)]


def test_a_partial_folder_outside_the_cache_is_still_refused(tmp_path, planner):
    *_, seen = planner
    plain = _scoped_snapshot(tmp_path).rename(tmp_path / "plain")
    assert locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(_REPO, str(plain))) == -1
    stale = _scoped_snapshot(tmp_path / "stale", main = False)
    assert locality.missing_download_bytes(arb.DIFFUSION, MediaModelPick(_REPO, str(stale))) == -1
    assert seen == []


def test_the_downloaded_build_is_found_when_auto_would_fetch_another(tmp_path, planner):
    *_, seen = planner
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    build = {"transformer_quant": "fp8", "text_encoder_quant": "int8"}
    assert locality.cached_build(arb.DIFFUSION, pick) == (0, build)
    assert seen[:2] == [(_REPO, None, None), (_REPO, "fp8", None)]
    assert seen[-1] == (_REPO, "fp8", "int8")


def test_a_lucky_dit_shortfall_does_not_hide_the_cached_build(tmp_path, monkeypatch, planner):
    # Seen on an L4: another DiT quant cut the shortfall more than fp8 yet never matched the cache.
    dit, te, seen = planner

    class _Lucky(_Planner):
        def download_plan(self, model_path, **kwargs):
            plan = super().download_plan(model_path, **kwargs)
            if kwargs.get("transformer_quant") == "mxfp8":
                plan["total_bytes"] = 60 if kwargs.get("text_encoder_quant") is None else 5
            return plan

    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Lucky(dit, te, seen)])
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    build = {"transformer_quant": "fp8", "text_encoder_quant": "int8"}
    assert locality.cached_build(arb.DIFFUSION, pick) == (0, build)
    assert len(seen) <= 18


def test_nothing_cached_keeps_the_auto_shortfall(tmp_path, planner):
    dit, te, seen = planner
    dit["fp8"] = 5
    te["int8"] = 1
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))

    assert locality.cached_build(arb.DIFFUSION, pick) == (87, {})
    assert len(seen) <= 18


def test_a_found_build_is_tried_first_and_dropped_once_deleted(tmp_path, planner):
    dit, te, seen = planner
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))
    build = {"transformer_quant": "fp8", "text_encoder_quant": "int8"}
    assert locality.cached_build(arb.DIFFUSION, pick) == (0, build)

    seen.clear()
    assert locality.cached_build(arb.DIFFUSION, pick) == (0, build)
    assert seen == [(_REPO, None, None), (_REPO, "fp8", "int8")]

    dit["fp8"] = 5
    assert locality.cached_build(arb.DIFFUSION, pick) == (87, {})


def test_only_the_catalog_reuses_a_miss_and_a_cache_change_ends_it(tmp_path, monkeypatch, planner):
    dit, te, seen = planner
    dit["fp8"] = 5
    epoch = [1]
    monkeypatch.setattr(locality, "_hf_cache_epoch", lambda: epoch[0])
    pick = MediaModelPick(_REPO, str(_scoped_snapshot(tmp_path)))
    build = {"transformer_quant": "fp8", "text_encoder_quant": "int8"}

    assert locality.cached_build(arb.DIFFUSION, pick, reuse_miss = True) == (87, {})
    seen.clear()
    assert locality.cached_build(arb.DIFFUSION, pick, reuse_miss = True) == (87, {})
    assert len(seen) == 1

    dit["fp8"] = 0
    epoch[0] = 2
    assert locality.cached_build(arb.DIFFUSION, pick, reuse_miss = True) == (0, build)

    locality._SEARCHES.clear()
    dit["fp8"] = 5
    assert locality.cached_build(arb.DIFFUSION, pick, reuse_miss = True) == (87, {})
    dit["fp8"] = 0
    # A request never trusts a remembered miss.
    assert locality.cached_build(arb.DIFFUSION, pick) == (0, build)


def test_an_unanswered_plan_tries_no_other_build(tmp_path, monkeypatch, planner):
    *_, seen = planner
    monkeypatch.setattr(locality, "missing_download_bytes", lambda *a, **k: seen.append(k) or None)
    assert locality.cached_build(arb.DIFFUSION, MediaModelPick(_REPO, _REPO)) == (None, {})
    assert seen == [{}]


def test_a_gguf_pick_has_no_other_build(tmp_path, monkeypatch, planner):
    *_, seen = planner
    pick = MediaModelPick("org/x-GGUF", "org/x-GGUF", "x-Q4_K_M.gguf", "gguf")
    assert locality.cached_build(arb.DIFFUSION, pick) == (87, {})
    assert [quants for _path, *quants in seen] == [[None, None]]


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
        mas._start_load(
            owner,
            MediaModelPick(_REPO, str(snapshot)),
            "s",
            transformer_quant = "fp8",
            text_encoder_quant = "int8",
        )
    )

    ((request, user_initiated),) = requests
    assert request.model_path == _REPO
    assert request.display_repo_id == _REPO
    assert (request.transformer_quant, request.text_encoder_quant) == ("fp8", "int8")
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

    assert [(r.model_path, r.transformer_quant, r.text_encoder_quant) for r in requests] == [
        (str(snapshot), None, None)
    ]


_H3_FILES = (
    "minimax_h3_fl2va_pruned-Q8_0.gguf",
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
    "vae/official/minimax_h3_video_vae_fp16.safetensors",
    "vae/official/minimax_h3_audio_vae_fp32.safetensors",
)


def _h3_plan_with_hub_down(
    monkeypatch,
    cached,
    *,
    wrong_size = False,
    blob = None,
    sizes_out = None,
):
    from types import SimpleNamespace

    import httpx
    from core.inference import hub_reachability
    from core.inference.diffusion import DiffusionBackend
    from core.inference.video import VideoBackend

    # The timeout marks the Hub down process-wide; keep that out of other tests.
    monkeypatch.setattr(hub_reachability, "_UNREACHABLE", {})

    class _Down:
        calls = 0

        def model_info(self, *args, **kwargs):
            self.calls += 1
            if wrong_size and self.calls == 1:
                return SimpleNamespace(siblings = [SimpleNamespace(rfilename = _H3_FILES[0], size = 100)])
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Down())
    monkeypatch.setattr(
        DiffusionBackend,
        "_hub_file_is_loadable",
        staticmethod(lambda repo, name, revision = None, size = None: name in cached and size is None),
    )
    monkeypatch.setattr("core.inference.video._cached_checkpoint_file", lambda repo, name: blob)
    return VideoBackend._h3_native_download_plan(
        "unsloth/MiniMax-H3-GGUF", _H3_FILES[0], hf_token = None, sizes_out = sizes_out
    )


def test_an_unanswered_hub_plans_a_cached_h3_gguf_from_the_cache(monkeypatch):
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES))
    assert not plan.get("plan_failed")
    assert plan["entries"] == [] and plan["total_bytes"] == 0


def test_the_cached_h3_plan_reports_file_sizes_for_the_memory_check(tmp_path, monkeypatch):
    blob = tmp_path / "blob"
    blob.write_bytes(b"x" * 7)
    sizes: dict = {}
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES), blob = blob, sizes_out = sizes)
    assert plan["required_bytes"] == 28 and plan["checkpoint_bytes"] == 7
    assert sizes == dict.fromkeys(_H3_FILES, 7)


def test_an_unanswered_hub_with_a_file_missing_stays_unverified(monkeypatch):
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES[:-1]))
    assert plan["plan_failed"] is True


def test_a_timeout_does_not_erase_a_known_checkpoint_size_mismatch(monkeypatch):
    plan = _h3_plan_with_hub_down(monkeypatch, set(_H3_FILES), wrong_size = True)
    assert plan["plan_failed"] is True
