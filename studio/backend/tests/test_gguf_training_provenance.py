# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA trained on a GGUF resumes: its repo has no safetensors, the GGUF pins it (#27113)."""

import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from core.training.provenance import (
    ExactResumeResourcesUnavailable,
    RESOURCE_PROVENANCE_KEY,
    build_worker_provenance_event,
    exact_gguf_snapshot_path,
    exact_resume_resource_requirements,
    normalize_worker_provenance_event,
    resource_provenance_resume_blocker,
    validate_exact_model_pin,
)
from hub.utils import dataset_cache, hf_cache_state

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
_real_cache_roots = hf_cache_state.hf_cache_roots


@pytest.fixture(autouse = True)
def _cache_roots(monkeypatch, tmp_path):
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [tmp_path])
    datasets_cache = tmp_path / "datasets-processed"
    datasets_cache.mkdir()
    monkeypatch.setattr(dataset_cache, "hf_datasets_cache_roots", lambda: [datasets_cache])


def _gguf_snapshot(
    root: Path,
    commit: str = "gguf-commit",
    *names: str,
) -> Path:
    snapshot = root / f"models--{REPO.replace('/', '--')}" / "snapshots" / commit
    snapshot.mkdir(parents = True)
    for name in names or ("Qwen4-35B-A3B-Q4_K_M.gguf",):
        path = snapshot / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"GGUF")
    return snapshot


def _symlink_to_blobs(snapshot: Path) -> None:
    """The Hub cache's layout on Linux and macOS: each file links to an extensionless blob."""
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir()
    for index, path in enumerate(sorted(p for p in snapshot.rglob("*") if p.is_file())):
        blob = blobs / f"{index:064x}"
        path.replace(blob)
        _symlink(path, os.path.relpath(blob, path.parent))


def _symlink(link: Path, target) -> None:
    try:
        link.symlink_to(target, target_is_directory = Path(target).is_dir())
    except OSError as error:
        pytest.skip(f"cannot create a symlink here: {error}")


def _dataset_snapshot(root: Path) -> Path:
    snapshot = root / "datasets--org--dataset" / "snapshots" / "dataset-commit"
    snapshot.mkdir(parents = True)
    (snapshot / "train.parquet").write_bytes(b"dataset")
    return snapshot


def _gguf_run(
    tmp_path: Path,
    gguf_name: str = "Qwen4-35B-A3B-Q4_K_M.gguf",
    *names: str,
):
    model = _gguf_snapshot(tmp_path, "gguf-commit", *(names or (gguf_name,)))
    dataset = _dataset_snapshot(tmp_path)
    config = {
        "model_name": REPO,
        "model_format": "gguf",
        "gguf_file": str(model / gguf_name),
        # A GGUF snapshot has no config.json, so the start leaves the model unpinned.
        "model_snapshot_path": None,
        "actual_model_repo_id": None,
        "hf_dataset": "org/dataset",
        "dataset_snapshot_path": str(dataset),
        "load_in_4bit": False,
    }
    return config, model


def _attest(config: dict) -> dict:
    event = build_worker_provenance_event(
        config,
        object(),
        model_load_target = REPO,
        model_load_in_4bit = False,
        dataset_loaded_from_exact_snapshot = True,
    )
    return {**config, **normalize_worker_provenance_event(event, config)}


def _load_training_route():
    path = Path(__file__).resolve().parents[1] / "routes" / "training.py"
    spec = importlib.util.spec_from_file_location("gguf_provenance_route", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_a_gguf_run_attests_its_gguf_and_can_resume(tmp_path):
    config, model = _gguf_run(tmp_path)

    persisted = _attest(config)

    marker = persisted[RESOURCE_PROVENANCE_KEY]
    assert marker["status"] == "complete"
    assert marker["model_status"] == "attested"
    assert marker["model_load_mode"] == "gguf_packed"
    assert marker["reasons"] == []
    assert persisted["actual_model_repo_id"] == REPO
    assert persisted["model_snapshot_path"] == str(model.resolve())
    assert resource_provenance_resume_blocker(persisted) is None
    assert exact_resume_resource_requirements(persisted) == (True, True)
    assert validate_exact_model_pin(persisted) == str(model.resolve())


def test_a_config_json_beside_the_gguf_changes_nothing(tmp_path):
    config, model = _gguf_run(tmp_path)
    (model / "config.json").write_text("{}", encoding = "utf-8")

    persisted = _attest(config)

    assert persisted[RESOURCE_PROVENANCE_KEY]["model_load_mode"] == "gguf_packed"
    assert resource_provenance_resume_blocker(persisted) is None


def test_a_split_gguf_attests_only_with_every_shard(tmp_path):
    first = "Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
    second = "Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf"
    config, model = _gguf_run(tmp_path, first, first, second)

    assert exact_gguf_snapshot_path(config["gguf_file"], REPO) == str(model.resolve())
    persisted = _attest(config)
    assert persisted[RESOURCE_PROVENANCE_KEY]["model_status"] == "attested"

    (model / second).unlink()
    assert exact_gguf_snapshot_path(config["gguf_file"], REPO) is None
    with pytest.raises(ExactResumeResourcesUnavailable, match = "exact GGUF"):
        validate_exact_model_pin(persisted)


@pytest.mark.parametrize("cache_is_a_link", [False, True])
@pytest.mark.parametrize(
    "names",
    [
        ("Qwen4-35B-A3B-Q4_K_M.gguf",),
        (
            "Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf",
        ),
    ],
)
def test_a_gguf_linked_to_its_blob_attests(tmp_path, monkeypatch, names, cache_is_a_link):
    disk = tmp_path / "disk"
    config, model = _gguf_run(disk, names[0], *names)
    _symlink_to_blobs(model)
    cache = disk
    if cache_is_a_link:
        cache = tmp_path / "cache"
        _symlink(cache, disk)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [cache])
    for key in ("gguf_file", "dataset_snapshot_path"):
        config[key] = str(cache / Path(config[key]).relative_to(disk))

    persisted = _attest(config)

    assert persisted[RESOURCE_PROVENANCE_KEY]["status"] == "complete"
    assert resource_provenance_resume_blocker(persisted) is None
    assert validate_exact_model_pin(persisted) == str(model.resolve())


def test_a_gguf_linked_outside_its_repo_is_not_attested(tmp_path):
    config, _model = _gguf_run(tmp_path)
    gguf = Path(config["gguf_file"])
    outside = tmp_path / "outside.gguf"
    gguf.replace(outside)
    _symlink(gguf, outside)

    marker = _attest(config)[RESOURCE_PROVENANCE_KEY]

    assert marker["model_status"] == "incomplete"
    assert "model_gguf_unattested" in marker["reasons"]


def test_a_gguf_outside_the_repo_cache_is_not_attested(tmp_path):
    config, _model = _gguf_run(tmp_path)
    loose = tmp_path / "elsewhere" / "Qwen4-35B-A3B-Q4_K_M.gguf"
    loose.parent.mkdir()
    loose.write_bytes(b"GGUF")
    other_repo = _gguf_snapshot(tmp_path / "other", "c", "Qwen4-35B-A3B-Q4_K_M.gguf")

    for path in (loose, other_repo / "Qwen4-35B-A3B-Q4_K_M.gguf"):
        persisted = _attest({**config, "gguf_file": str(path)})
        marker = persisted[RESOURCE_PROVENANCE_KEY]
        assert marker["model_status"] == "incomplete"
        assert "model_gguf_unattested" in marker["reasons"]


def test_the_worker_cannot_name_another_snapshot_for_the_gguf(tmp_path):
    config, _model = _gguf_run(tmp_path)
    other = _gguf_snapshot(tmp_path, "other-commit")
    event = build_worker_provenance_event(
        config,
        object(),
        model_load_target = REPO,
        model_load_in_4bit = False,
        dataset_loaded_from_exact_snapshot = True,
    )
    event["model"]["snapshot_path"] = str(other)

    updates = normalize_worker_provenance_event(event, config)

    assert updates["model_snapshot_path"] is None
    assert "model_event_invalid" in updates[RESOURCE_PROVENANCE_KEY]["reasons"]


@pytest.mark.parametrize("own_repo", [True, False])
def test_the_worker_cannot_attest_a_gguf_run_by_safetensors(tmp_path, own_repo):
    config, model = _gguf_run(tmp_path)
    repo = REPO if own_repo else "org/other"
    if not own_repo:
        model = tmp_path / "models--org--other" / "snapshots" / "c"
        model.mkdir(parents = True)
    (model / "config.json").write_text("{}", encoding = "utf-8")
    (model / "model.safetensors").write_bytes(b"x")
    event = {
        "version": 1,
        "model": {
            "status": "attested",
            "repo_id": repo,
            "snapshot_path": str(model),
            "load_mode": "unquantized",
        },
    }

    updates = normalize_worker_provenance_event(event, config)

    assert updates["model_snapshot_path"] is None
    assert updates["actual_model_repo_id"] is None


def _legacy_gguf_run(
    tmp_path: Path,
    reasons = None,
    *names: str,
) -> dict:
    """How a GGUF run was stored before GGUF attestation, as the issue reports it."""
    config, _model = _gguf_run(tmp_path, *names)
    return {
        **config,
        RESOURCE_PROVENANCE_KEY: {
            "version": 1,
            "status": "incomplete",
            "model_status": "incomplete",
            "model_load_mode": None,
            "dataset_status": "attested",
            "reasons": reasons or ["model_snapshot_unattested", "model_event_invalid"],
        },
    }


def test_a_gguf_run_stored_before_attestation_can_resume(tmp_path):
    stored = _legacy_gguf_run(tmp_path)

    assert resource_provenance_resume_blocker(stored) is None
    assert exact_resume_resource_requirements(stored) == (True, True)


def test_a_stored_gguf_run_stays_blocked_once_its_gguf_is_gone(tmp_path):
    stored = _legacy_gguf_run(tmp_path)
    Path(stored["gguf_file"]).unlink()

    assert resource_provenance_resume_blocker(stored) == (
        "The model revision used by this run was not attested."
    )


@pytest.mark.parametrize(
    "reasons",
    [
        ["model_metadata_ambiguous"],
        ["model_snapshot_unattested", "model_gguf_unattested"],
        ["provenance_attestation_failed", "model_event_invalid"],
        ["model_event_invalid"],
    ],
)
def test_other_model_failures_of_a_stored_gguf_run_stay_blocked(tmp_path, reasons):
    stored = _legacy_gguf_run(tmp_path, reasons)

    assert resource_provenance_resume_blocker(stored) == (
        "The model revision used by this run was not attested."
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_trains_the_stored_gguf_not_the_folder_default(tmp_path, legacy):
    from models.training import TrainingStartRequest

    route = _load_training_route()
    if legacy:
        stored = _legacy_gguf_run(tmp_path)
    else:
        config, _model = _gguf_run(tmp_path)
        stored = _attest(config)
    snapshot = Path(stored["gguf_file"]).parent
    # A newer quant in the same snapshot must not replace the one the checkpoint trained on.
    (snapshot / "Qwen4-35B-A3B-UD-Q2_K_XL.gguf").write_bytes(b"GGUF")
    request = TrainingStartRequest(
        model_name = REPO,
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/dataset",
    )

    repo_id, requires_model, _, _, load_mode, overrides = route._prepare_resume_resource_provenance(
        request, {"model_name": REPO, "config_json": stored}
    )

    assert repo_id == REPO
    assert requires_model is True
    assert load_mode == "gguf_packed"
    assert overrides["gguf_file"] == stored["gguf_file"]
    assert request.model_snapshot_path == str(snapshot.resolve())
    assert request.model_format == "gguf"
    # The start's GGUF checks must run on that file too.
    from utils.models.gguf_training import resolve_training_gguf

    picked = resolve_training_gguf(REPO, request.gguf_variant, str(snapshot))
    assert Path(picked).samefile(stored["gguf_file"])


def _other_drive(tmp_path_factory, tmp_path: Path) -> Path:
    """On Windows a folder on a drive other than the temp one, when the machine has it."""
    if os.name == "nt":
        for letter in "DCE":
            if tmp_path.drive.upper() == f"{letter}:":
                continue
            try:
                folder = Path(tempfile.mkdtemp(prefix = "unsloth-cache-", dir = f"{letter}:\\"))
            except OSError:
                continue
            return folder
    return tmp_path_factory.mktemp("other-drive")


@pytest.mark.parametrize("linked", [False, True])
def test_a_split_dynamic_quant_in_a_custom_cache_on_another_drive_resumes(
    tmp_path, tmp_path_factory, monkeypatch, linked
):
    from core.training.training import _apply_cache_pins
    from models.training import TrainingStartRequest

    drive = _other_drive(tmp_path_factory, tmp_path)
    try:
        hub = drive / "AI-Interface" / "hub"
        shards = [f"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)]
        stored = _legacy_gguf_run(hub, None, shards[0], *shards)
        if linked:
            _symlink_to_blobs(Path(stored["gguf_file"]).parents[1])
        monkeypatch.setattr(hf_cache_state, "hf_cache_roots", _real_cache_roots)
        monkeypatch.setattr("utils.hf_cache_settings.known_hf_hub_caches", lambda: [hub])
        # An API start may leave the format out, and the resume may be offline.
        stored["model_format"] = None
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        if os.name == "nt":
            stored["gguf_file"] = stored["gguf_file"][0].lower() + stored["gguf_file"][1:]

        assert resource_provenance_resume_blocker(stored) is None
        request = TrainingStartRequest(
            model_name = REPO,
            training_type = "LoRA/QLoRA",
            format_type = "alpaca",
            hf_dataset = "org/dataset",
        )
        route = _load_training_route()
        repo_id, *_, mode, overrides = route._prepare_resume_resource_provenance(
            request, {"model_name": REPO, "config_json": stored}
        )
        assert request.gguf_variant == shards[0]
        # The active cache is another one, so the start's checks must look at the run's own file.
        request.resume_from_checkpoint = "/outputs/run/checkpoint-4"
        monkeypatch.setattr(route, "cached_read_refused", lambda *a, **kw: False)
        monkeypatch.setattr(
            "utils.models.gguf_training.gguf_training_block_reason", lambda path: None
        )
        monkeypatch.setattr(
            "utils.transformers_version.gguf_training_transformers_ready", lambda path: (True, None)
        )
        preflight = route._reject_untrainable_model_request(request, repo_id, None)
        assert Path(preflight.gguf_file).samefile(stored["gguf_file"])
        resumed = {
            **stored,
            **overrides,
            "actual_model_repo_id": repo_id,
            "model_snapshot_path": request.model_snapshot_path,
            "resume_from_checkpoint": str(tmp_path / "outputs" / "checkpoint-4"),
            "resume_model_load_mode": mode,
            "require_exact_model_resource": True,
            "require_exact_dataset_resource": True,
        }
        _apply_cache_pins(resumed)
        assert Path(resumed["model_snapshot_path"]).samefile(Path(stored["gguf_file"]).parents[1])
        assert _attest(resumed)[RESOURCE_PROVENANCE_KEY]["status"] == "complete"
    finally:
        shutil.rmtree(drive, ignore_errors = True)


@pytest.mark.parametrize("still_there", [True, False])
def test_a_local_folder_run_resumes_on_its_own_quant(tmp_path, still_there):
    from models.training import TrainingStartRequest
    from utils.models.gguf_training import resolve_training_gguf

    folder = tmp_path / "local"
    folder.mkdir()
    trained = folder / "Tiny-Q4_K_M.gguf"
    (folder / "Tiny-Q8_0.gguf").write_bytes(b"GGUF" * 8)
    if still_there:
        trained.write_bytes(b"GGUF")
    request = TrainingStartRequest(
        model_name = str(folder),
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "",
        local_datasets = ["train.jsonl"],
    )
    stored = {
        "model_name": str(folder),
        "model_format": "gguf",
        "gguf_file": str(trained.resolve()),
        "local_datasets": ["train.jsonl"],
        "hf_dataset": "",
    }

    _load_training_route()._prepare_resume_resource_provenance(
        request, {"model_name": str(folder), "config_json": stored}
    )

    picked = resolve_training_gguf(str(folder), request.gguf_variant, str(folder))
    assert Path(picked).name == ("Tiny-Q4_K_M.gguf" if still_there else "Tiny-Q8_0.gguf")


def test_the_worker_config_keeps_the_gguf_snapshot_pin_on_resume(tmp_path):
    from core.training.training import _apply_cache_pins

    config, model = _gguf_run(tmp_path)
    persisted = _attest(config)
    resumed = {
        **{key: persisted[key] for key in config},
        "actual_model_repo_id": REPO,
        "model_snapshot_path": persisted["model_snapshot_path"],
        "resume_from_checkpoint": str(tmp_path / "outputs" / "checkpoint-4"),
        "resume_model_load_mode": "gguf_packed",
        "require_exact_model_resource": True,
    }

    _apply_cache_pins(resumed)

    assert resumed["model_snapshot_path"] == str(model.resolve())
    assert resumed["actual_model_repo_id"] == REPO

    (model / "Qwen4-35B-A3B-Q4_K_M.gguf").unlink()
    with pytest.raises(ExactResumeResourcesUnavailable):
        _apply_cache_pins({**resumed, "model_snapshot_path": str(model)})
