# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Where a temporary 16-bit merge is made: not in RAM, and on Kaggle still on the large temp disk."""

import ast
import inspect
import io
import os
import tempfile
import types

import pytest

import unsloth.save as S

MOUNTS = """/dev/sda1 / ext4 rw 0 0
tmpfs /tmp tmpfs rw,nosuid,nodev 0 0
/dev/sdb1 /tmp/big xfs rw 0 0
tmpfs /mnt/ram\\040disk tmpfs rw 0 0
"""


@pytest.fixture
def mounts(monkeypatch):
    monkeypatch.setattr(S, "open", lambda *a, **k: io.StringIO(MOUNTS), raising = False)
    monkeypatch.setattr(S.os.path, "realpath", lambda path: path)


@pytest.mark.skipif(os.name == "nt", reason = "Linux paths")
@pytest.mark.parametrize(
    "path, ram",
    [
        ("/tmp", True),
        ("/tmp/x/y", True),
        ("/tmp/big/x", False),
        ("/tmpfile", False),
        ("/home/me", False),
        ("/mnt/ram disk/x", True),
    ],
)
def test_which_folders_are_in_ram(mounts, path, ram):
    assert S._in_ram(path) is ram


def test_no_mount_table_means_not_in_ram(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(S, "open", missing, raising = False)
    assert S._in_ram(tempfile.gettempdir()) is False


@pytest.fixture
def folders(monkeypatch, tmp_path):
    """The system's temp folder in RAM, the current folder on a disk."""
    temp, here = tmp_path / "temp", tmp_path / "here"
    temp.mkdir(), here.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.chdir(here)
    monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
    in_ram = {str(temp)}
    monkeypatch.setattr(S, "_in_ram", lambda path: str(path) in in_ram)
    return str(temp), os.getcwd(), in_ram


def test_an_upload_leaves_a_temp_folder_in_ram(folders, monkeypatch):
    temp, here, in_ram = folders
    assert S._temporary_merge_parent() == here
    in_ram.add(here)  # no better place
    assert S._temporary_merge_parent() == temp
    in_ram.clear()  # an ordinary temp folder is used as before
    assert S._temporary_merge_parent() == temp
    in_ram.add(temp)
    monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)
    assert S._temporary_merge_parent() == S._temporary_merge_parent("out/model-fp8") == temp


def test_a_folder_that_cannot_be_written_is_not_used(folders, monkeypatch):
    temp, _, _ = folders
    monkeypatch.setattr(S.os, "access", lambda path, mode: False)
    assert S._temporary_merge_parent() == temp


@pytest.mark.parametrize("push", [False, True])
def test_a_torchao_export_merges_on_the_disk_and_cleans_up(folders, monkeypatch, push):
    pytest.importorskip("torchao")
    temp, here, _ = folders
    seen = []

    def merge(**kwargs):
        seen.append(kwargs["save_directory"])
        assert os.path.isdir(os.path.dirname(seen[0]))
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "unsloth_generic_save", merge)
    monkeypatch.setattr(S, "_attached_mtp_head", lambda model: None)
    monkeypatch.setattr(S, "_source_tokenizer_class", lambda *a, **k: None)
    monkeypatch.setattr(S, "_report_lora_quant_survival", lambda *a: None)
    if push:
        import huggingface_hub
        import unsloth.models.quantized_base_export as Q

        class Api:
            def __init__(self, token = None):
                pass

            def create_repo(self, **kwargs):
                pass

        monkeypatch.setattr(huggingface_hub, "HfApi", Api)
        monkeypatch.setattr(Q, "refuse_packed_merge", lambda *a: None)
        monkeypatch.setattr(S, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt):
        S._unsloth_save_torchao(
            object(),
            "me/model" if push else os.path.join("out", "model"),
            None,
            "fp8",
            "torchao-fp8",
            push_to_hub = push,
            token = "x",
        )
    parent = here if push else os.path.join(here, "out")
    assert os.path.dirname(os.path.dirname(seen[0])) == parent
    assert os.listdir(parent) == [] and os.listdir(temp) == []


def test_an_interrupted_gguf_upload_leaves_nothing_in_the_current_folder(folders, monkeypatch):
    temp, here, _ = folders

    def convert(save_directory, **kwargs):
        assert os.path.dirname(os.path.dirname(save_directory)) == here
        os.makedirs(save_directory + "_gguf")
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "unsloth_save_pretrained_gguf", convert)
    with pytest.raises(KeyboardInterrupt):
        S.unsloth_push_to_hub_gguf(object(), "me/model", tokenizer = object(), token = "x")
    assert os.listdir(here) == [] and os.listdir(temp) == []


def test_an_upload_with_an_mtp_head_merges_on_the_disk(folders, monkeypatch):
    temp, here, _ = folders
    seen = []

    class Api:
        def __init__(self, token = None):
            pass

        def create_repo(self, **kwargs):
            pass

    def merge(save_directory, **kwargs):
        seen.append(save_directory)
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "HfApi", Api)
    monkeypatch.setattr(S, "_determine_username", lambda repo, old, token: (repo, "me"))
    monkeypatch.setattr(S, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    monkeypatch.setattr(S, "unsloth_save_model", merge)
    with pytest.raises(KeyboardInterrupt):
        S._push_with_mtp_head(
            dict(
                is_main_process = True,
                token = "x",
                save_directory = "me/model",
                private = None,
                revision = None,
                create_pr = False,
            )
        )
    assert os.path.dirname(seen[0]) == here
    assert os.listdir(here) == [] and os.listdir(temp) == []


def test_an_embedding_upload_merges_on_the_disk(folders, monkeypatch):
    import unsloth.models.sentence_transformer as st

    temp, here, _ = folders
    seen = []

    class Api:
        def __init__(self, token = None):
            pass

        def create_repo(self, **kwargs):
            pass

    def merge(save_directory, **kwargs):
        seen.append(save_directory)
        raise KeyboardInterrupt

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr(st, "HfApi", Api)
    monkeypatch.setattr(S, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    tree = ast.parse(inspect.getsource(st))
    pushes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_push_to_hub_merged"
    ]
    assert len(pushes) == 2
    model = types.SimpleNamespace(save_pretrained_merged = merge, tokenizer = None)
    for push in pushes:
        scope = dict(vars(st))
        exec(compile(ast.Module([push], []), st.__file__, "exec"), scope)
        with pytest.raises(KeyboardInterrupt):
            scope["_push_to_hub_merged"](model, "me/model", token = "x")

    monkeypatch.setattr(st, "_save_pretrained_gguf", lambda model, **kwargs: merge(**kwargs))
    with pytest.raises(KeyboardInterrupt):
        st._push_to_hub_gguf(model, "me/model", token = "x")
    parents = [os.path.dirname(folder) for folder in seen]
    parents[2] = os.path.dirname(
        parents[2]
    )  # a GGUF is converted from a folder with the repo's name
    assert parents == [here] * 3
    assert os.listdir(here) == [] and os.listdir(temp) == []
