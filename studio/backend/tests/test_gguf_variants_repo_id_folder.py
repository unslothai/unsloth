# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A folder in the working directory named like a repo id must not hide that repo's quants (#23350).

`hf download owner/name --local-dir owner/name` (the Qwen4 docs' engram command) leaves such a
folder; cancelled, it holds only `.cache/huggingface/download/*.incomplete` files.
"""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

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
    """The repo's quant in a real HF cache layout, the Hub unreachable, and a separate cwd."""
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
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [hub_cache])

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


def test_a_repo_id_folder_holding_ggufs_still_answers_locally(cached_repo):
    folder = _cancelled_local_dir_download(cached_repo)
    (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")

    response = _variants(REPO)

    assert [v.quant for v in response.variants] == ["Q4_K_M"]
    assert response.resolved_locally is True


def test_a_path_written_as_one_stays_local_even_when_empty(cached_repo):
    _cancelled_local_dir_download(cached_repo)

    response = _variants("./" + REPO)

    assert response.variants == []
    assert response.resolved_locally is True


def test_the_loader_reads_the_repo_id_as_the_repo_too(cached_repo):
    from utils.paths import is_local_path

    folder = _cancelled_local_dir_download(cached_repo)
    assert is_local_path(REPO) is False

    # One finished file makes it a folder the user filled, and the folder wins as before.
    (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
    assert is_local_path(REPO) is True


def test_only_a_folder_hf_left_without_a_finished_file_is_skipped(tmp_path, monkeypatch):
    from utils.paths import is_unfinished_hf_local_dir

    monkeypatch.chdir(tmp_path)
    assert is_unfinished_hf_local_dir(REPO) is False  # no folder

    (tmp_path / REPO).mkdir(parents = True)
    assert is_unfinished_hf_local_dir(REPO) is False  # a plain empty folder is not hf's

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
