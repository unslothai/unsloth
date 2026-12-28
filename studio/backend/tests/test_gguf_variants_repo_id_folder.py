# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cwd folder named like a repo id must not hide that repo's quants (#23350)."""

import asyncio
import contextlib
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import hub.services.models.gguf_variants as GV
from hub.services.models.gguf_variants import get_gguf_variants_response

REPO = "org/model-GGUF"


def _variants(repo_id: str, **kwargs):
    return asyncio.run(get_gguf_variants_response(repo_id, **kwargs))


def _cancelled_local_dir_download(cwd: Path, repo_id: str = REPO) -> Path:
    folder = cwd / repo_id
    download = folder / ".cache" / "huggingface" / "download" / "UD-Q4_K_XL"
    download.mkdir(parents = True)
    (download / "model-UD-Q4_K_XL.gguf.incomplete").write_bytes(b"GGUF")
    (download / "model-UD-Q4_K_XL.gguf.lock").write_bytes(b"")
    return folder


@pytest.fixture()
def cached_repo(tmp_path, monkeypatch):
    import huggingface_hub
    import utils.hf_cache_settings as hf_cache_settings
    from hub.utils import hf_cache_state

    hub_cache = tmp_path / "hf" / "hub"
    snapshot = hub_cache / ("models--" + REPO.replace("/", "--")) / "snapshots" / "rev"
    snapshot.mkdir(parents = True)
    (snapshot / "model-Q8_0.gguf").write_bytes(b"GGUF" + b"\0" * 32)
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(
            hf_home = hub_cache.parent,
            hub_cache = hub_cache,
            xet_cache = hub_cache.parent / "xet",
            source = "test",
        ),
    )
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *_a, **_kw: [hub_cache])

    def _unreachable(self, *args, **kwargs):
        raise OSError("hub unreachable")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", _unreachable)
    monkeypatch.setattr(GV, "list_partial_gguf_variants_from_state", lambda *a, **k: None)

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def test_a_gguf_less_repo_id_folder_falls_through_to_the_repo(cached_repo):
    _cancelled_local_dir_download(cached_repo)

    response = _variants(REPO)

    assert [v.quant for v in response.variants] == ["Q8_0"]
    assert response.resolved_locally is False


def test_without_the_folder_the_answer_is_the_same(cached_repo):
    response = _variants(REPO)

    assert [v.quant for v in response.variants] == ["Q8_0"]
    assert response.resolved_locally is False


def _on_device(response) -> dict:
    return {v.quant: v.downloaded and not v.partial for v in response.variants}


def _hub_lists(monkeypatch, *files: str):
    import huggingface_hub

    siblings = [SimpleNamespace(rfilename = name, size = 36, lfs = None, blob_id = name) for name in files]
    info = SimpleNamespace(
        id = REPO,
        sha = "rev",
        siblings = siblings,
        tags = [],
        pipeline_tag = None,
        library_name = None,
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, *a, **k: info)


def test_a_repo_id_folder_holding_ggufs_answers_for_its_own_sizes_only(cached_repo):
    folder = _cancelled_local_dir_download(cached_repo)
    (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")

    response = _variants(REPO)

    assert _on_device(response) == {"Q8_0": True, "Q4_K_M": True}
    assert response.resolved_locally is False


def test_the_sizes_on_the_hub_stay_listed_and_one_on_the_device_is_the_default(
    cached_repo, monkeypatch
):
    _hub_lists(monkeypatch, "model-Q2_K.gguf", "model-Q4_K_M.gguf", "model-Q8_0.gguf")
    folder = _cancelled_local_dir_download(cached_repo)
    (folder / "model-Q2_K.gguf").write_bytes(b"GGUF")
    shutil.rmtree(cached_repo.parent / "hf/hub" / ("models--" + REPO.replace("/", "--")))

    response = _variants(REPO)

    assert _on_device(response) == {"Q2_K": True, "Q4_K_M": False, "Q8_0": False}
    assert response.default_variant == "Q2_K"


@pytest.mark.parametrize(
    "finished",
    [
        ["engram/model-engram-Q4_K.gguf_file"],
        ["UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00003.gguf", "engram/model-engram-Q4_K.gguf_file"],
        ["mmproj-F16.gguf"],
        ["README.md", "config.json"],
    ],
    ids = ["lookup-table", "missing-shards", "projector", "stopped-after-the-readme"],
)
def test_a_folder_without_a_whole_model_is_the_repo(cached_repo, monkeypatch, finished):
    from utils.models.model_config import ModelConfig

    _hub_lists(monkeypatch, "model-Q8_0.gguf", "model-UD-Q4_K_XL.gguf")
    folder = _cancelled_local_dir_download(cached_repo)
    for name in finished:
        (folder / name).parent.mkdir(exist_ok = True)
        (folder / name).write_bytes(b"GGUF")

    assert _on_device(_variants(REPO)) == {"Q8_0": True, "UD-Q4_K_XL": False}
    for size in ("Q8_0", "UD-Q4_K_XL", None):
        config = ModelConfig.from_identifier(REPO, gguf_variant = size, require_llama_server = False)
        assert config.gguf_hf_repo == REPO


@pytest.fixture()
def folder_size(cached_repo, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path = _cancelled_local_dir_download(cached_repo) / "model-Q4_K_M.gguf"
    path.write_bytes(b"GGUF")
    snapshots = cached_repo.parent / "hf/hub" / ("models--" + REPO.replace("/", "--")) / "snapshots"
    return SimpleNamespace(path = path, cached = snapshots / "rev/model-Q8_0.gguf")


def test_each_size_loads_from_where_it_is(folder_size):
    from utils.models.model_config import ModelConfig

    def config(size):
        return ModelConfig.from_identifier(REPO, gguf_variant = size, require_llama_server = False)

    for size in ("Q4_K_M", None):
        assert Path(config(size).gguf_file) == folder_size.path
    assert config("Q8_0").is_local is False
    assert Path(config("Q8_0").gguf_verified[2]) == folder_size.cached


def test_checkpoint_folder_does_not_claim_the_root_quant(folder_size):
    from utils.models.model_config import ModelConfig

    local = folder_size.path.parent / "distilled" / folder_size.cached.name
    local.parent.mkdir()
    folder_size.path.rename(local)
    qualified = "distilled/model-Q8_0"
    assert _on_device(_variants(REPO, offline = True)) == {qualified: True, "Q8_0": True}

    def config(variant):
        return ModelConfig.from_identifier(REPO, gguf_variant = variant, require_llama_server = False)

    assert Path(config(qualified).gguf_file) == local
    root = config("Q8_0")
    assert not root.is_local
    assert Path(root.gguf_verified[2]) == folder_size.cached


def test_the_hub_is_only_probed_for_a_size_the_folder_lacks(folder_size, monkeypatch):
    from core.inference import llama_cpp
    from models.inference import EstimateMemoryRequest, LoadRequest, ValidateModelRequest
    from routes import inference

    probed = []

    @contextlib.contextmanager
    def guard():
        probed.append(True)
        yield True

    def unresolved(*_args, **_kwargs):
        raise ValueError("stop here")

    monkeypatch.setattr(llama_cpp, "_hf_offline_if_unreachable", guard)
    monkeypatch.setattr(inference, "_estimate_disk_residency", lambda *_a: None)
    monkeypatch.setattr(inference.ModelConfig, "from_identifier", unresolved)
    for size, expected in (("Q4_K_M", []), ("Q8_0", [True]), ("weights/model-Q8_0", [True])):
        for route, request in (
            (inference.validate_model, ValidateModelRequest),
            (inference._load_model_impl, LoadRequest),
            (inference.estimate_memory, EstimateMemoryRequest),
        ):
            probed.clear()
            asked = request(model_path = REPO, gguf_variant = size)
            with contextlib.suppress(HTTPException):
                asyncio.run(route(asked, None, "owner"))
            assert probed == expected, (route.__name__, size)


def test_a_folder_size_is_described_from_the_folder(folder_size, monkeypatch):
    import hub.utils.gguf as hub_gguf

    monkeypatch.setattr(hub_gguf, "mmproj_accepts_image", lambda _path: True)
    folder_size.path.with_name("mmproj-F16.gguf").write_bytes(b"GGUF")

    answer = asyncio.run(GV.get_gguf_variants_answer(REPO, offline = True))
    assert Path(answer.variant_context_sources["q4_k_m"]) == folder_size.path
    assert answer.response.has_vision is True

    folder_size.cached.rename(folder_size.cached.with_name("model-Q4_K_M.gguf"))
    alone = asyncio.run(
        GV.get_gguf_variants_answer(REPO, offline = True, include_cache_locations = True)
    )
    assert alone.response.resolved_locally is True
    assert (alone.context_source, alone.variant_context_sources) == (REPO, {})


def test_a_row_of_one_cached_copy_offers_only_what_that_copy_holds(folder_size):
    pinned = _variants(REPO, offline = True, local_path = str(folder_size.cached.parent))
    assert _on_device(pinned) == {"Q8_0": True}
    by_name = _variants(REPO, offline = True, local_path = REPO)
    assert _on_device(by_name) == {"Q8_0": True, "Q4_K_M": True}


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize(
    "file",
    [
        "model-Q4_K_M.gguf",
        "engram/model-engram-Q4_K.gguf_file",
        "model-UD-Q4_K_XL-00001-of-00002.gguf",
    ],
)
def test_without_the_hub_and_the_cache_the_folder_alone_answers(cached_repo, offline, file):
    shutil.rmtree(cached_repo.parent / "hf/hub" / ("models--" + REPO.replace("/", "--")))
    folder = _cancelled_local_dir_download(cached_repo)
    (folder / file).parent.mkdir(exist_ok = True)
    (folder / file).write_bytes(b"GGUF")

    by_name = _variants(REPO, offline = offline)

    assert by_name.resolved_locally is True
    assert _on_device(by_name) == _on_device(_variants("./" + REPO, offline = offline))
    for local_path in (REPO, str(folder)):
        assert _variants(REPO, offline = offline, local_path = local_path) == by_name


@pytest.mark.parametrize(
    "name, file",
    [
        (REPO, "model.safetensors"),
        ("org/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf"),
        ("models/bolt", "model-Q4_K_M.gguf"),
    ],
)
def test_other_marked_folders_stay_the_whole_answer(cached_repo, monkeypatch, name, file):
    from utils.models.model_config import gguf_source_name

    _hub_lists(monkeypatch, "qwen-image-2.1-Q8_0.gguf", "model-Q8_0.gguf")
    (_cancelled_local_dir_download(cached_repo, name) / file).write_bytes(b"GGUF")

    response = _variants(name)

    assert response.resolved_locally is True
    assert _on_device(response) == ({"Q4_K_M": True} if file.endswith(".gguf") else {})
    assert gguf_source_name(name, "Q8_0") == name


def test_unreadable_folder_is_not_a_hub_request(folder_size, monkeypatch):
    from utils.models.model_config import is_hf_gguf_folder

    original = os.listdir

    def listdir(path):
        if Path(path) == Path(REPO):
            raise PermissionError
        return original(path)

    monkeypatch.setattr(os, "listdir", listdir)
    assert not is_hf_gguf_folder(REPO)


def test_a_folder_made_by_hand_stays_the_whole_answer(cached_repo):
    (cached_repo / REPO).mkdir(parents = True)
    (cached_repo / REPO / "model-Q4_K_M.gguf").write_bytes(b"GGUF")

    response = _variants(REPO)

    assert response.resolved_locally is True
    assert _on_device(response) == {"Q4_K_M": True}


def test_folder_scans_are_shared_only_within_a_role(folder_size, monkeypatch):
    from hub.utils import hf_tokens
    from utils.account_context import AccountContext, run_as

    keys = []
    scan = GV._shared_variants_scan

    async def record(key, *args, **kwargs):
        keys.append(key)
        return await scan(key, *args, **kwargs)

    monkeypatch.setattr(GV, "_shared_variants_scan", record)
    monkeypatch.setattr(hf_tokens, "public_cache_read_authorized", lambda **kw: True)
    monkeypatch.setattr(GV.account_access, "require_model_access", lambda *a, **kw: None)
    sam = AccountContext("s" * 32, "sam")
    owner = _variants(REPO, hf_token = False, offline = True)
    managed = run_as(sam, _variants, REPO, hf_token = False, offline = True)
    assert set(_on_device(owner)) == {"Q4_K_M", "Q8_0"}
    assert set(_on_device(managed)) == {"Q4_K_M"}
    assert keys[0] != keys[1]


def test_nothing_changes_for_another_account(folder_size):
    from utils.account_context import AccountContext, run_as
    from utils.models.model_config import ModelConfig, is_hf_gguf_folder

    sam = AccountContext("s" * 32, "sam")
    assert is_hf_gguf_folder(REPO) and not run_as(sam, is_hf_gguf_folder, REPO)
    config = run_as(sam, ModelConfig.from_identifier, REPO, gguf_variant = "Q8_0")
    assert config.is_local and not config.is_gguf


def test_a_path_written_as_one_stays_local_even_when_empty(cached_repo):
    _cancelled_local_dir_download(cached_repo)

    response = _variants("./" + REPO)

    assert response.variants == []
    assert response.resolved_locally is True


def test_the_loader_reads_the_repo_id_as_the_repo_too(cached_repo):
    from utils.paths import is_local_path

    folder = _cancelled_local_dir_download(cached_repo)
    assert is_local_path(REPO) is False

    (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
    assert is_local_path(REPO) is True


def test_only_a_folder_hf_left_without_a_finished_file_is_skipped(tmp_path, monkeypatch):
    from utils.paths import is_unfinished_hf_local_dir

    monkeypatch.chdir(tmp_path)
    assert is_unfinished_hf_local_dir(REPO) is False

    (tmp_path / REPO).mkdir(parents = True)
    assert is_unfinished_hf_local_dir(REPO) is False

    folder = _cancelled_local_dir_download(tmp_path, "org/other-GGUF")
    (folder / "UD-Q4_K_XL").mkdir()
    assert is_unfinished_hf_local_dir("org/other-GGUF") is True
    assert is_unfinished_hf_local_dir("./org/other-GGUF") is False
    assert is_unfinished_hf_local_dir(str(folder)) is False

    (folder / "UD-Q4_K_XL" / "README.md").write_text("x")
    assert is_unfinished_hf_local_dir("org/other-GGUF") is False

    nested = _cancelled_local_dir_download(tmp_path, "org/a/b")
    assert nested.is_dir()
    assert is_unfinished_hf_local_dir("org/a/b") is False


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason = "needs a non-root POSIX user"
)
def test_an_unreadable_subfolder_keeps_the_folder_local(tmp_path, monkeypatch):
    from utils.paths import is_unfinished_hf_local_dir

    monkeypatch.chdir(tmp_path)
    folder = _cancelled_local_dir_download(tmp_path)
    locked = folder / "UD-Q4_K_XL"
    locked.mkdir()
    (locked / "model-UD-Q4_K_XL.gguf").write_bytes(b"GGUF")
    locked.chmod(0o300)
    try:
        assert is_unfinished_hf_local_dir(REPO) is False
    finally:
        locked.chmod(0o700)


def test_a_linked_subfolder_keeps_the_folder_local(tmp_path, monkeypatch):
    from utils.paths import is_unfinished_hf_local_dir

    monkeypatch.chdir(tmp_path)
    folder = _cancelled_local_dir_download(tmp_path)
    checkpoint = tmp_path / "elsewhere" / "checkpoint"
    checkpoint.mkdir(parents = True)
    (checkpoint / "model.safetensors").write_bytes(b"x")
    try:
        (folder / "checkpoint").symlink_to(checkpoint, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert is_unfinished_hf_local_dir(REPO) is False
