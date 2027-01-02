# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import shutil
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def _make_repo(
    root: Path,
    dir_name: str,
    sha: str = "abc",
) -> Path:
    repo = root / dir_name
    snapshot = repo / "snapshots" / sha
    blobs = repo / "blobs"
    snapshot.mkdir(parents = True, exist_ok = True)
    blobs.mkdir(parents = True, exist_ok = True)
    for index, name in enumerate(("config.json", "model.safetensors")):
        blob = blobs / f"blob{index}"
        blob.write_text("{}")
        link = snapshot / name
        if not link.exists():
            try:
                link.symlink_to(Path("..") / ".." / "blobs" / f"blob{index}")
            except (OSError, NotImplementedError):
                link.write_text("{}")
    return snapshot


def _share_blobs(snapshot: Path) -> Path:
    """The huggingface_hub >= 1.32 layout: snapshot -> repo blob -> <cache>/blobs/<xx>/<hash>."""
    repo = snapshot.parent.parent
    for index, blob in enumerate(sorted((repo / "blobs").iterdir())):
        digest = f"{index:02x}" * 32
        stored = repo.parent / "blobs" / digest[:2] / digest
        stored.parent.mkdir(parents = True, exist_ok = True)
        blob.replace(stored)
        with stored.with_name(f"{digest}.refs").open("a") as refs:
            refs.write(f"{blob.relative_to(repo.parent).as_posix()}\n")
        try:
            blob.symlink_to(Path("..") / ".." / "blobs" / digest[:2] / digest)
        except (OSError, NotImplementedError):
            pytest.skip("this filesystem does not allow symlinks")
    return snapshot


@pytest.fixture(autouse = True)
def restore_environ():
    """monkeypatch cannot undo the child-side scrub's direct os.environ writes."""
    import os

    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def cache_root(monkeypatch, tmp_path):
    from hub.utils import hf_cache_state

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda scan_errors = None: [root])
    return root


def test_snapshot_symlink_into_blobs_still_names_its_repo(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path
    snapshot = _make_repo(cache_root, "models--Org--Private-Model")
    assert cached_repo_ref_for_path(snapshot / "model.safetensors") == (
        "Org/Private-Model",
        "model",
    )


@pytest.mark.parametrize("repo_type", ["model", "dataset", "space"])
def test_a_file_in_the_shared_blob_store_still_names_its_repo(cache_root, tmp_path, repo_type):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    snapshot = _share_blobs(_make_repo(cache_root, f"{repo_type}s--org--private"))
    file = snapshot / "model.safetensors"
    assert file.resolve().is_relative_to(cache_root / "blobs")
    assert cached_repo_ref_for_path(file) == ("org/private", repo_type)
    assert cached_repo_ref_for_path(snapshot) == ("org/private", repo_type)

    file_link = tmp_path / "looks_harmless.safetensors"
    file_link.symlink_to(file)
    folder_link = tmp_path / "looks_harmless"
    folder_link.symlink_to(snapshot, target_is_directory = True)
    assert cached_repo_ref_for_path(file_link) == ("org/private", repo_type)
    assert cached_repo_ref_for_path(folder_link / file.name) == ("org/private", repo_type)


def test_a_link_from_a_public_snapshot_names_the_private_repo_it_opens(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    private = _share_blobs(_make_repo(cache_root, "models--org--private"))
    link = _make_repo(cache_root, "models--org--public") / "extra.safetensors"
    link.symlink_to(private / "model.safetensors")
    assert cached_repo_ref_for_path(link) == ("org/private", "model")


def test_a_link_straight_to_the_stored_file_still_names_its_repo(cache_root, tmp_path):
    from hub.utils.hf_cache_state import cached_repo_id_for_path, cached_repo_ref_for_path

    file = _share_blobs(_make_repo(cache_root, "models--org--private")) / "model.safetensors"
    stored = file.resolve()
    link = tmp_path / "my-model.gguf"
    link.symlink_to(stored)
    for path in (link, stored):
        assert cached_repo_ref_for_path(path) == ("org/private", "model")
        assert cached_repo_id_for_path(path) == "org/private"

    # A forced download can give the repo its own copy and leave the stored file behind.
    for blob in (cache_root / "models--org--private" / "blobs").iterdir():
        blob.unlink()
        blob.write_text("{}")
    assert cached_repo_ref_for_path(link) == ("org/private", "model")

    upper = cache_root / "BLOBS" / stored.parent.name / stored.name
    if upper.exists():
        assert cached_repo_ref_for_path(upper) == ("org/private", "model")


def test_a_repo_link_to_a_file_in_another_cache_has_no_identity(monkeypatch, cache_root, tmp_path):
    from hub.utils import hf_cache_state

    monkeypatch.setattr(
        hf_cache_state, "hf_cache_roots", lambda scan_errors = None: [cache_root, tmp_path / "hub2"]
    )
    other = _share_blobs(_make_repo(tmp_path / "hub2", "models--org--other")) / "model.safetensors"
    link = _make_repo(cache_root, "models--org--private") / "extra.safetensors"
    link.symlink_to(other.resolve())
    assert hf_cache_state.cached_repo_id_for_path(other) == "org/other"
    assert hf_cache_state.cached_repo_id_for_path(link) is None


def test_repos_that_share_one_stored_file_each_keep_their_own_name(cache_root, tmp_path):
    from hub.utils.hf_cache_state import cached_repo_id_for_path, cached_repo_ref_for_path

    names = ("private", "public")
    files = [
        _share_blobs(_make_repo(cache_root, f"models--org--{name}")) / "model.safetensors"
        for name in names
    ]
    assert files[0].resolve() == files[1].resolve()
    for name, file in zip(names, files):
        assert cached_repo_ref_for_path(file) == (f"org/{name}", "model")
        assert cached_repo_id_for_path(file) == f"org/{name}"
        link = tmp_path / name
        link.symlink_to(file)
        assert cached_repo_ref_for_path(link) == (f"org/{name}", "model")

    stored = files[0].resolve()
    assert cached_repo_ref_for_path(stored) == ("org/private", "model")
    shutil.rmtree(cache_root / "models--org--private")
    assert cached_repo_ref_for_path(stored) == ("org/public", "model")


def test_a_repo_file_kept_outside_the_cache_needs_access_but_has_no_identity(cache_root, tmp_path):
    """A private repo's file moved to another disk stays private, but the link does not prove what it holds."""
    from hub.utils.hf_cache_state import cached_repo_id_for_path, cached_repo_ref_for_path

    file = _share_blobs(_make_repo(cache_root, "models--org--private")) / "model.safetensors"
    assert cached_repo_id_for_path(file) == "org/private"

    moved = tmp_path / "other-disk.safetensors"
    moved.write_text("{}")
    file.unlink()
    file.symlink_to(moved)
    assert cached_repo_ref_for_path(file) == ("org/private", "model")
    assert cached_repo_id_for_path(file) is None


def test_shared_blobs_outside_every_cache_root_are_not_attributed(cache_root, tmp_path):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path
    outside = _share_blobs(_make_repo(tmp_path / "elsewhere", "models--org--private"))
    assert cached_repo_ref_for_path(outside / "model.safetensors") is None


def test_dots_that_leave_a_repo_folder_are_not_attributed(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path
    snapshot = _make_repo(cache_root, "models--org--private")
    assert cached_repo_ref_for_path(snapshot / ".." / ".." / "..") is None


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("target", ["file", "folder"])
def test_training_on_a_cached_model_path_requires_caller_authorization(
    monkeypatch, cache_root, shared, target
):
    import routes.training as training_routes
    from fastapi import HTTPException
    from models.training import TrainingStartRequest

    snapshot = _make_repo(cache_root, "models--org--private-GGUF")
    try:
        (snapshot / "model-Q8_0.gguf").symlink_to(Path("..") / ".." / "blobs" / "blob1")
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem does not allow symlinks")
    if shared:
        # Another repo stored the same file first.
        _share_blobs(_make_repo(cache_root, "models--org--other"))
        _share_blobs(snapshot)
    seen = []
    monkeypatch.setattr(
        training_routes,
        "cached_read_refused",
        lambda token, **kwargs: seen.append(kwargs["repo_id"]) or True,
    )
    request = TrainingStartRequest(
        model_name = str(snapshot / "model-Q8_0.gguf" if target == "file" else snapshot),
        model_format = "gguf",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/dataset",
    )
    with pytest.raises(HTTPException) as error:
        training_routes._reject_untrainable_model_request(request, hf_token = False)
    assert error.value.detail["code"] == "hf_model_access_denied"
    assert seen == ["org/private-GGUF"]


def test_cached_private_dataset_path_is_attributed_to_the_dataset_repo(cache_root):
    from hub.utils.hf_cache_state import cached_repo_id_for_path, cached_repo_ref_for_path

    snapshot = _make_repo(cache_root, "datasets--org--private-data")
    assert cached_repo_ref_for_path(snapshot) == ("org/private-data", "dataset")
    assert cached_repo_id_for_path(snapshot) is None
    assert cached_repo_id_for_path(snapshot, "dataset") == "org/private-data"


def test_cached_space_path_is_attributed(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path
    snapshot = _make_repo(cache_root, "spaces--org--private-space")
    assert cached_repo_ref_for_path(snapshot) == ("org/private-space", "space")


def test_a_decoy_repo_dir_inside_a_snapshot_does_not_hide_the_real_repo(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    snapshot = _make_repo(cache_root, "models--org--private")
    decoy = snapshot / "models--foo--bar"
    decoy.mkdir()
    (decoy / "config.json").write_text("{}")

    assert cached_repo_ref_for_path(decoy) == ("org/private", "model")
    assert cached_repo_ref_for_path(decoy / "config.json") == ("org/private", "model")


def test_a_symlink_from_outside_cannot_launder_a_private_snapshot(cache_root, tmp_path):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    snapshot = _make_repo(cache_root, "models--org--private")
    link = tmp_path / "looks_harmless"
    try:
        link.symlink_to(snapshot, target_is_directory = True)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem does not allow symlinks")
    assert cached_repo_ref_for_path(link) == ("org/private", "model")


def test_a_single_segment_repo_id_round_trips(cache_root):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path
    assert cached_repo_ref_for_path(_make_repo(cache_root, "models--gpt2")) == ("gpt2", "model")


def test_a_repo_in_a_second_cache_root_is_attributed(monkeypatch, tmp_path):
    from hub.utils import hf_cache_state

    first = tmp_path / "hub"
    second = tmp_path / "hub2"
    first.mkdir()
    second.mkdir()
    monkeypatch.setattr(
        hf_cache_state,
        "hf_cache_roots",
        lambda scan_errors = None: [first, second],
    )
    snapshot = _make_repo(second, "models--other--secret")
    assert hf_cache_state.cached_repo_ref_for_path(snapshot) == ("other/secret", "model")


def test_a_prefix_collision_sibling_of_a_cache_root_is_not_attributed(monkeypatch, tmp_path):
    from hub.utils import hf_cache_state

    root = tmp_path / "hub"
    root.mkdir()
    sibling = tmp_path / "hub_evil"
    sibling.mkdir()
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda scan_errors = None: [root])
    assert hf_cache_state.cached_repo_ref_for_path(_make_repo(sibling, "models--org--p")) is None


def test_a_lookalike_outside_every_cache_root_is_not_attributed(cache_root, tmp_path):
    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    outside = _make_repo(tmp_path / "elsewhere", "models--org--private")
    assert cached_repo_ref_for_path(outside) is None
    assert cached_repo_ref_for_path(cache_root) is None


def test_an_unreadable_cache_root_authorizes_rather_than_skips(monkeypatch, tmp_path):
    from hub.utils import hf_cache_state

    missing = tmp_path / "gone"

    def roots(scan_errors = None):
        if scan_errors is not None:
            scan_errors.append(OSError("unreadable"))
        return [missing]

    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", roots)
    snapshot = _make_repo(tmp_path / "elsewhere", "models--org--private")
    assert hf_cache_state.cached_repo_ref_for_path(snapshot) == ("org/private", "model")


def test_repo_ids_round_trip_through_the_cache_dir_name(cache_root):
    """Repo ids cannot contain "--", so cache dir names split unambiguously on it."""
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    from hub.utils.hf_cache_state import cached_repo_ref_for_path

    for repo_id in ("org/private", "Org/Private-Model", "org/name_with_underscores"):
        validate_repo_id(repo_id)
        snapshot = _make_repo(cache_root, "models--" + repo_id.replace("/", "--"))
        assert cached_repo_ref_for_path(snapshot) == (repo_id, "model")

    with pytest.raises(HFValidationError):
        validate_repo_id("org/my--model")


def test_local_dataset_paths_in_the_cache_require_caller_authorization(monkeypatch, cache_root):
    import routes.training as training_routes
    from fastapi import HTTPException

    snapshot = _make_repo(cache_root, "datasets--org--private-data")
    target = str(snapshot / "config.json")

    seen = {}

    def refuse(
        hf_token,
        *,
        repo_id,
        is_cached,
        repo_type = "model",
        offline = False,
    ):
        seen["repo_id"] = repo_id
        seen["repo_type"] = repo_type
        assert is_cached() is True
        return hf_token is False

    monkeypatch.setattr(training_routes, "cached_read_refused", refuse)

    with pytest.raises(HTTPException) as error:
        training_routes._refuse_unauthorized_cached_local_paths([target], False)
    assert error.value.status_code == 422
    assert seen == {"repo_id": "org/private-data", "repo_type": "dataset"}

    training_routes._refuse_unauthorized_cached_local_paths([target], None)


def test_local_dataset_paths_outside_the_cache_are_left_alone(monkeypatch, cache_root, tmp_path):
    import routes.training as training_routes

    plain = tmp_path / "my_data.jsonl"
    plain.write_text("{}")

    def refuse(*args, **kwargs):  # pragma: no cover - must not be consulted
        raise AssertionError("a path outside the Hub cache must not be authorized against a repo")

    monkeypatch.setattr(training_routes, "cached_read_refused", refuse)
    training_routes._refuse_unauthorized_cached_local_paths([str(plain)], False)


def test_diffusion_child_drops_the_saved_login_for_a_tokenless_api_key(monkeypatch):
    """The diffusion child is spawned, so it must scrub inside itself, before any Hub import."""
    from core.training import diffusion_training_service as service

    for key in ("HF_TOKEN", "HF_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.setenv(key, "operator-saved-login")
    monkeypatch.delenv("HF_TOKEN_PATH", raising = False)
    monkeypatch.setattr(service, "_run_diffusion_child", lambda **kwargs: None)

    service._default_target(event_queue = None, stop_queue = None, config = {"allow_ambient": False})

    import os

    assert "HF_TOKEN" not in os.environ
    assert "HF_HUB_TOKEN" not in os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
    assert os.environ["HF_TOKEN_PATH"] == os.devnull
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_diffusion_child_forwards_the_callers_own_token(monkeypatch):
    from core.training import diffusion_training_service as service

    monkeypatch.setenv("HF_TOKEN", "operator-saved-login")
    monkeypatch.setattr(service, "_run_diffusion_child", lambda **kwargs: None)

    service._default_target(
        event_queue = None,
        stop_queue = None,
        config = {"allow_ambient": False, "hf_token": "  caller-own-token  "},
    )

    import os

    assert os.environ["HF_TOKEN"] == "caller-own-token"
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "0"


def test_diffusion_child_leaves_a_studio_session_alone(monkeypatch):
    from core.training import diffusion_training_service as service

    monkeypatch.setenv("HF_TOKEN", "operator-saved-login")
    monkeypatch.setattr(service, "_run_diffusion_child", lambda **kwargs: None)

    import os

    token_path_before = os.environ.get("HF_TOKEN_PATH")
    # Another test may have left HF_HUB_DISABLE_IMPLICIT_TOKEN set.
    implicit_before = os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
    for config in ({}, {"allow_ambient": True}):
        service._default_target(event_queue = None, stop_queue = None, config = config)
        assert os.environ["HF_TOKEN"] == "operator-saved-login"
        assert os.environ.get("HF_TOKEN_PATH") == token_path_before
        assert os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == implicit_before


def test_a_cached_diffusion_base_requires_caller_authorization(monkeypatch, cache_root):
    import routes.training as training_routes
    from fastapi import HTTPException

    snapshot = _make_repo(cache_root, "models--org--private-sdxl")
    seen = {}

    def refuse(
        hf_token,
        *,
        repo_id,
        is_cached,
        repo_type = "model",
        offline = False,
    ):
        seen["repo_id"] = repo_id
        return hf_token is False and is_cached()

    monkeypatch.setattr(training_routes, "cached_read_refused", refuse)

    with pytest.raises(HTTPException) as error:
        training_routes._refuse_unauthorized_cached_local_paths(
            [str(snapshot), ""],
            False,
            "model",
        )
    assert error.value.status_code == 422
    assert error.value.detail["code"] == "hf_model_access_denied"
    assert seen["repo_id"] == "org/private-sdxl"

    training_routes._refuse_unauthorized_cached_local_paths(
        ["black-forest-labs/FLUX.2-klein-4B", ""],
        False,
        "model",
    )


def test_a_remote_named_cached_base_is_authorized_when_the_hub_probe_fails_open(
    monkeypatch, cache_root
):
    """An offline Hub probe fails open, so a cached base must be authorized from disk."""
    import routes.training as training_routes
    from fastapi import HTTPException

    _make_repo(cache_root, "models--org--private-sdxl")
    seen = {}

    def refuse(
        hf_token,
        *,
        repo_id,
        is_cached,
        repo_type = "model",
        offline = False,
    ):
        seen["repo_id"] = repo_id
        seen["repo_type"] = repo_type
        seen["is_cached"] = is_cached()
        return hf_token is False and seen["is_cached"]

    monkeypatch.setattr(training_routes, "cached_read_refused", refuse)

    with pytest.raises(HTTPException) as error:
        training_routes._refuse_unauthorized_cached_local_paths(
            ["org/private-sdxl"],
            False,
            "model",
        )
    assert error.value.status_code == 422
    assert seen == {"repo_id": "org/private-sdxl", "repo_type": "model", "is_cached": True}

    training_routes._refuse_unauthorized_cached_local_paths(
        ["org/never-downloaded"],
        False,
        "model",
    )
    assert seen["is_cached"] is False

    (cache_root / "models--org--interrupted-base").mkdir()
    training_routes._refuse_unauthorized_cached_local_paths(
        ["org/interrupted-base"],
        False,
        "model",
    )
    assert seen["is_cached"] is False

    seen.clear()
    training_routes._refuse_unauthorized_cached_local_paths(["gpt2", ""], False, "model")
    assert seen == {}


def test_the_worker_rebuilds_the_anonymous_sentinel_rather_than_none():
    """None would authorize cached private weights."""
    from core.training.worker import _worker_hf_token
    from hub.utils.hf_tokens import AmbientAuthorizedToken, cache_reads_authorized, is_anonymous

    token = _worker_hf_token({"allow_ambient": False})
    assert is_anonymous(token)
    assert cache_reads_authorized(token, repo_id = "org/private") is False

    assert _worker_hf_token({"allow_ambient": True}) is None
    assert _worker_hf_token({}) is None

    # A plain str token is probed rather than trusted outright.
    own = _worker_hf_token({"allow_ambient": False, "hf_token": "  hf_caller  "})
    assert own == "hf_caller"
    assert not isinstance(own, AmbientAuthorizedToken)

    ui = _worker_hf_token({"allow_ambient": True, "hf_token": " hf_ui "})
    assert isinstance(ui, AmbientAuthorizedToken) and ui == "hf_ui"
    assert cache_reads_authorized(ui, repo_id = "org/private") is True


def test_the_worker_no_longer_launders_the_sentinel_through_or_none():
    import inspect

    from core.training import worker

    source = inspect.getsource(worker)
    assert 'config.get("hf_token") or None' not in source


def test_an_interrupted_download_is_not_evidence_of_a_cached_read(monkeypatch, cache_root):
    from hub.utils.hf_cache_state import repo_cache_has_usable_snapshot

    metadata = ("config.json", "adapter_config.json")

    def usable(repo_id: str) -> bool:
        return repo_cache_has_usable_snapshot("model", repo_id, metadata)

    (cache_root / "models--org--interrupted").mkdir()
    assert usable("org/interrupted") is False

    (cache_root / "models--org--partial" / "snapshots" / "abc").mkdir(parents = True)
    assert usable("org/partial") is False

    snapshot = _make_repo(cache_root, "models--org--usable")
    assert (snapshot / "config.json").exists()
    assert usable("org/usable") is True

    assert usable("org/absent") is False


def test_an_unreadable_repo_directory_still_counts_as_cached(monkeypatch, cache_root):
    import os

    from hub.utils.hf_cache_state import repo_cache_has_usable_snapshot

    repo = cache_root / "models--org--locked"
    (repo / "snapshots").mkdir(parents = True)
    os.chmod(repo / "snapshots", 0o000)
    try:
        if os.access(repo / "snapshots", os.R_OK):
            pytest.skip("running as a user that ignores directory permissions")
        assert repo_cache_has_usable_snapshot("model", "org/locked", ("config.json",)) is True
    finally:
        os.chmod(repo / "snapshots", 0o755)


def test_a_disabled_eval_path_is_not_authorized(monkeypatch, cache_root):
    import inspect

    import routes.training as training_routes

    source = inspect.getsource(training_routes._admit_training_request)
    marker = "request.local_eval_datasets if evaluation_enabled(request.eval_steps) else []"
    assert marker in source

    assert training_routes.evaluation_enabled(0) is False
    assert training_routes.evaluation_enabled(None) is False
    assert training_routes.evaluation_enabled(10) is True


def test_only_the_effective_diffusion_fetch_target_is_authorized():
    import inspect

    import routes.training as training_routes

    source = inspect.getsource(training_routes.start_diffusion_training)
    assert '[normalized_cfg.fetch_base_model or normalized_cfg.base_model or ""]' in source
    assert "normalized_cfg.fetch_base_model or normalized_cfg.base_model" in source


def test_a_metadata_less_probe_needs_content_not_just_a_revision_dir(cache_root):
    from hub.utils.hf_cache_state import repo_cache_has_usable_snapshot

    (cache_root / "models--org--empty-rev" / "snapshots" / "abc").mkdir(parents = True)
    assert repo_cache_has_usable_snapshot("model", "org/empty-rev") is False

    unet = cache_root / "models--org--pipeline" / "snapshots" / "abc" / "unet"
    unet.mkdir(parents = True)
    (unet / "diffusion_pytorch_model.safetensors").write_text("w")
    assert repo_cache_has_usable_snapshot("model", "org/pipeline") is True


def test_a_streaming_start_skips_the_cached_dataset_check():
    import inspect

    import routes.training as training_routes

    source = inspect.getsource(training_routes._admit_training_request)
    assert "not request.dataset_streaming" in source
    guarded = source.split("not request.dataset_streaming", 1)[1]
    assert "_refuse_unauthorized_cached_dataset" in guarded.split("\n\n", 1)[0]


def test_a_metadata_less_probe_ignores_repo_boilerplate(cache_root):
    """huggingface_hub fetches the model card and .gitattributes first."""
    from hub.utils.hf_cache_state import repo_cache_has_usable_snapshot

    revision = cache_root / "models--org--card-only" / "snapshots" / "abc"
    revision.mkdir(parents = True)
    (revision / "README.md").write_text("# model card")
    (revision / ".gitattributes").write_text("*.safetensors filter=lfs")
    (revision / "LICENSE").write_text("apache-2.0")
    assert repo_cache_has_usable_snapshot("model", "org/card-only") is False

    # The denylist must never become a weight-format allowlist.
    (revision / "weights.unknown-format").write_bytes(b"w")
    assert repo_cache_has_usable_snapshot("model", "org/card-only") is True


def test_a_shadowed_hub_dataset_is_not_the_source():
    from types import SimpleNamespace

    from routes.training import _hf_dataset_is_the_source

    def request(**kwargs):
        base = dict(hf_dataset = "org/private", local_datasets = [], s3_config = None)
        base.update(kwargs)
        return SimpleNamespace(**base)

    assert _hf_dataset_is_the_source(request()) is True
    assert _hf_dataset_is_the_source(request(local_datasets = ["/data/train.jsonl"])) is False
    assert _hf_dataset_is_the_source(request(s3_config = {"bucket": "b"})) is False
    assert _hf_dataset_is_the_source(request(hf_dataset = "")) is False


def test_the_shadowed_dataset_gate_is_wired_into_the_start():
    import inspect

    import routes.training as training_routes

    source = inspect.getsource(training_routes._admit_training_request)
    assert "_hf_dataset_is_the_source(request)" in source
    guarded = source.split("_hf_dataset_is_the_source(request)", 1)[1]
    assert "_refuse_unauthorized_cached_dataset" in guarded.split("\n\n", 1)[0]


def test_a_diffusion_data_dir_cannot_name_a_cached_repo(tmp_path, monkeypatch):
    import routes.training as training_routes
    from utils.paths import datasets_root

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    cache = tmp_path / "hfcache" / "datasets--org--private" / "snapshots" / "abc"
    cache.mkdir(parents = True)
    (cache / "0001.png").write_bytes(b"x")

    with pytest.raises(ValueError):
        training_routes._resolve_diffusion_data_dir(str(cache))
    with pytest.raises(ValueError):
        training_routes._resolve_diffusion_data_dir(
            "../hfcache/datasets--org--private/snapshots/abc"
        )

    datasets_root().mkdir(parents = True, exist_ok = True)
    (datasets_root() / "shadow").symlink_to(cache)
    with pytest.raises(Exception) as caught:
        training_routes._resolve_diffusion_data_dir("shadow")
    assert "symbolic link" in str(caught.value)


def test_the_diffusion_config_tolerates_the_new_policy_key():
    from core.training.diffusion_train_common import _config_from_dict
    cfg = _config_from_dict(
        {
            "base_model": "org/sdxl",
            "data_dir": "/tmp/data",
            "output_dir": "/tmp/out",
            "allow_ambient": False,
        }
    )
    assert not hasattr(cfg, "allow_ambient")
