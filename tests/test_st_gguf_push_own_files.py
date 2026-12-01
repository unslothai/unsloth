# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""save_pretrained_gguf(push_to_hub=True) on a SentenceTransformer uploads the local folder named
like the repo id. Files an earlier save left in that folder must not ride along: only what this
export wrote (or rewrote) is uploaded."""

from __future__ import annotations

import os
import types

import pytest


def test_push_uploads_only_this_exports_files(monkeypatch, tmp_path):
    st = pytest.importorskip("unsloth.models.sentence_transformer")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(st.__file__).startswith(here), st.__file__

    folder = tmp_path / "me" / "repo"
    (folder / "checkpoint-500").mkdir(parents = True)
    (folder / "checkpoint-500" / "optimizer.pt").write_bytes(b"private state")
    (folder / "old-q8_0.gguf").write_bytes(b"earlier export")
    (folder / "modules.json").write_text("[]")
    old = os.stat(folder / "modules.json")
    os.utime(folder / "modules.json", ns = (old.st_atime_ns, old.st_mtime_ns - 10**9))

    class _FakeST:
        tokenizer = object()

        def save_pretrained(self, path):
            os.makedirs(os.path.join(path, "0_Transformer"), exist_ok = True)
            with open(os.path.join(path, "modules.json"), "w") as f:
                f.write('[{"path": "0_Transformer", "type": "x.Transformer"}]')
            with open(os.path.join(path, "0_Transformer", "config.json"), "w") as f:
                f.write("{}")

        def __getitem__(self, _index):
            return types.SimpleNamespace(auto_model = object())

    def _fake_gguf(*_a, save_directory, **_kw):
        out = os.path.join(save_directory, "model-Q4_K_M[1].gguf")
        with open(out, "wb") as f:
            f.write(b"GGUF")
        return {"gguf_files": [out]}

    uploads = []

    class _Api:
        def __init__(self, *a, **kw):
            pass

        def create_repo(self, **kw):
            pass

        def upload_folder(self, **kw):
            uploads.append(kw)

    monkeypatch.setattr(st, "unsloth_save_pretrained_gguf", _fake_gguf)
    monkeypatch.setattr(st, "HfApi", _Api)
    import unsloth.save as save_mod

    monkeypatch.setattr(save_mod, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)

    st._save_pretrained_gguf(_FakeST(), "me/repo", push_to_hub = True, token = "x")

    assert len(uploads) == 1
    from huggingface_hub.utils import filter_repo_objects

    local = []
    for root, _d, files in os.walk(folder):
        for name in files:
            local.append(os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/"))
    sent = set(
        filter_repo_objects(
            local,
            allow_patterns = uploads[0].get("allow_patterns"),
            ignore_patterns = uploads[0].get("ignore_patterns"),
        )
    )
    assert "checkpoint-500/optimizer.pt" not in sent
    assert "old-q8_0.gguf" not in sent
    assert {"modules.json", "0_Transformer/config.json", "model-Q4_K_M[1].gguf"} <= sent


def test_no_push_keeps_folder_untouched_by_the_filter(monkeypatch, tmp_path):
    st = pytest.importorskip("unsloth.models.sentence_transformer")
    stamps = st._folder_file_stamps(str(tmp_path))
    (tmp_path / "a.txt").write_text("x")
    assert st._files_written_since(str(tmp_path), stamps) == ["a.txt"]
    assert st._files_written_since(str(tmp_path), st._folder_file_stamps(str(tmp_path))) == []
