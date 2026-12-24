# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Fast FP8/INT8 download stages only the base's companions: the chat swap must load it by repo id."""

from types import SimpleNamespace

import pytest

import core.inference.diffusion_families as families
import core.inference.diffusion_prequant as prequant
import core.inference.media_auto_switch as mas
import hub.utils.inventory_scan as inventory_scan
from core.inference.gpu_arbiter import DIFFUSION
from core.inference.media_model_index import IMAGE_TASK, MediaModelPick

BASE = "unsloth/Z-Image-Turbo"
SNAPSHOT = "/cache/models--unsloth--Z-Image-Turbo/snapshots/abc"
LIVE_ROOT = "/models/hub"


class _Source:
    kind = "repo"
    location = "unsloth/Z-Image-Turbo-FP8"
    filename = "Z-Image-Turbo-INT8-ConvRot.safetensors"
    fallback_filename = None


@pytest.fixture
def probes(monkeypatch):
    state = {"missing_denoiser": True, "cached": True, "schemes": [], "checked_roots": []}
    monkeypatch.setattr(prequant, "_twin_cache_roots", lambda cache_dir: (None, LIVE_ROOT))
    monkeypatch.setattr(prequant, "_hosted_repo_on_disk", lambda location, roots: True)
    monkeypatch.setattr(
        mas,
        "resolve_local_media_model",
        lambda name, task: MediaModelPick(BASE, SNAPSHOT) if name == BASE else None,
    )
    monkeypatch.setattr(
        inventory_scan, "snapshot_pipeline_missing_denoiser", lambda path: state["missing_denoiser"]
    )
    fam = SimpleNamespace(
        prequant_repos = (
            ("int8", "unsloth/Z-Image-Turbo-FP8"),
            ("fp8", "unsloth/Z-Image-Turbo-FP8"),
        ),
        prequant_variant_repos = (),
    )
    monkeypatch.setattr(families, "detect_family", lambda repo_id, override = None: fam)

    def usable(fam, scheme, **kwargs):
        state["schemes"].append(scheme)
        # A scan never asks the Hub to verify a cached pickle twin.
        assert prequant._LOCAL_FILES_ONLY.get() is True
        assert kwargs == {"base_repo": BASE, "local_files_only": True, "cache_dir": LIVE_ROOT}
        return _Source()

    monkeypatch.setattr(prequant, "usable_prequant_source", usable)

    def cached(
        src,
        cache_dir = None,
        names = None,
        online = None,
    ):
        state["checked_roots"].append(cache_dir)
        assert prequant._LOCAL_FILES_ONLY.get() is True
        return "/cache/fp8/file" if state["cached"] else None

    monkeypatch.setattr(prequant, "cached_checkpoint_path", cached)
    return state


def test_companion_only_base_with_a_cached_prequant_loads_by_repo_id(probes):
    pick = mas._resolve_pick(DIFFUSION, BASE, IMAGE_TASK)
    assert pick == MediaModelPick(BASE, BASE, None, "pipeline")
    assert probes["schemes"] == ["int8"]


def test_no_cached_prequant_keeps_the_local_snapshot(probes):
    probes["cached"] = False
    assert mas._resolve_pick(DIFFUSION, BASE, IMAGE_TASK) == MediaModelPick(BASE, SNAPSHOT)
    assert probes["schemes"] == ["int8", "fp8"]


def test_a_complete_snapshot_is_not_probed(probes):
    probes["missing_denoiser"] = False
    assert mas._resolve_pick(DIFFUSION, BASE, IMAGE_TASK) == MediaModelPick(BASE, SNAPSHOT)
    assert probes["schemes"] == []


def test_gguf_and_video_picks_are_unchanged(probes, monkeypatch):
    gguf = MediaModelPick(BASE, "/cache/z.gguf", "z-Q4_K_M.gguf", "gguf")
    assert mas._prequant_base_as_repo(gguf) is gguf
    assert mas._resolve_pick("video", BASE, IMAGE_TASK) == MediaModelPick(BASE, SNAPSHOT)
    assert probes["schemes"] == []


def test_a_failed_probe_keeps_the_pick(probes, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(families, "detect_family", boom)
    assert mas._resolve_pick(DIFFUSION, BASE, IMAGE_TASK) == MediaModelPick(BASE, SNAPSHOT)


def test_stands_in_needs_the_prequant_file_on_disk(probes):
    assert prequant.cached_prequant_stands_in(BASE) is True
    # The Models folder chosen in Settings, not only huggingface_hub's import-time root.
    assert probes["checked_roots"] == [LIVE_ROOT]
    assert prequant._LOCAL_FILES_ONLY.get() is False
    probes["cached"] = False
    assert prequant.cached_prequant_stands_in(BASE) is False


def test_stands_in_is_false_for_an_unknown_family(probes, monkeypatch):
    monkeypatch.setattr(families, "detect_family", lambda repo_id, override = None: None)
    assert prequant.cached_prequant_stands_in(BASE) is False


@pytest.mark.parametrize(
    "module, guard",
    [
        (
            "hub/services/models/cache_inventory.py",
            "not (identity.load_id == cached_id and _prequant_stands_in(",
        ),
        ("hub/services/models/local_inventory.py", "not (active_cache and _prequant_stands_in("),
        ("routes/models.py", "not (model_load_id is None and cached_prequant_stands_in("),
    ],
)
def test_a_row_loaded_by_snapshot_path_keeps_its_denoiser_less_snapshot_partial(module, guard):
    """/images/load validates a snapshot path as a local pipeline, so only a load by repo id may use the prequant."""
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / module).read_text(encoding = "utf-8"))
    conditions = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.BoolOp)]
    assert any(guard in condition for condition in conditions)


def test_stands_in_tries_only_the_schemes_the_family_publishes(probes, monkeypatch):
    monkeypatch.setattr(
        families,
        "detect_family",
        lambda repo_id, override = None: SimpleNamespace(
            prequant_repos = (), prequant_variant_repos = ()
        ),
    )
    assert prequant.cached_prequant_stands_in(BASE) is False
    assert probes["schemes"] == []
