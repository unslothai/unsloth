# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import tempfile
from types import SimpleNamespace

import huggingface_hub
import pytest

import unsloth.save as save_mod


class _RecordingApi:
    calls = []
    hub_card = None

    def __init__(self, *args, **kwargs):
        pass

    def file_exists(self, repo_id, filename, **kwargs):
        _RecordingApi.calls.append(("file_exists", kwargs))
        if isinstance(self.hub_card, Exception):
            raise self.hub_card
        return filename == "README.md" and self.hub_card is not None

    def hf_hub_download(self, repo_id, filename, **kwargs):
        path = os.path.join(tempfile.mkdtemp(), filename)
        with open(path, "w", encoding = "utf-8") as file:
            file.write(self.hub_card)
        return path

    def __getattr__(self, name):
        def record(*args, **kwargs):
            if name == "create_commit":
                files = {op.path_in_repo: op.path_or_fileobj for op in kwargs["operations"]}
                if "README.md" in files:
                    kwargs["readme"] = files["README.md"].decode("utf-8")
            _RecordingApi.calls.append((name, kwargs))
            if name == "create_commit" and kwargs.get("create_pr"):
                return SimpleNamespace(pr_url = "https://huggingface.co/u/my-model/discussions/1")
            return SimpleNamespace(pr_url = None)

        return record


def _fake_convert(**kwargs):
    directory = kwargs["save_directory"]
    os.makedirs(directory, exist_ok = True)
    stem = os.path.basename(directory)
    files = []
    for name in (f"{stem}.Q8_0.gguf", f"{stem}.BF16.gguf", f"mmproj-{stem}.BF16.gguf"):
        path = os.path.join(directory, name)
        open(path, "wb").write(b"GGUF")
        files.append(path)
    open(os.path.join(directory, "config.json"), "w").write("{}")
    modelfile = os.path.join(directory, "Modelfile")
    open(modelfile, "w").write("FROM x")
    return {
        "gguf_files": files,
        "modelfile_location": modelfile,
        "want_full_precision": False,
        "is_vlm": True,
        "fix_bos_token": False,
        "save_directory": directory,
    }


@pytest.fixture
def push(monkeypatch):
    _RecordingApi.calls = []
    monkeypatch.setattr(_RecordingApi, "hub_card", None)
    monkeypatch.setattr(huggingface_hub, "HfApi", _RecordingApi)
    monkeypatch.setattr(save_mod, "unsloth_save_pretrained_gguf", _fake_convert)

    def run(**kwargs):
        save_mod.unsloth_push_to_hub_gguf(object(), "u/my-model", tokenizer = object(), **kwargs)
        return _RecordingApi.calls

    return run


EXPECTED_PATHS = {
    "my-model.Q8_0.gguf",
    "my-model.BF16.gguf",
    "mmproj-my-model.BF16.gguf",
    "config.json",
    "Modelfile",
    "README.md",
}


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"create_pr": True}, {"revision": "new-branch"}, {"revision": "refs/pr/3"}],
)
def test_all_files_go_in_one_commit(push, kwargs):
    calls = push(**kwargs)
    names = [name for name, _ in calls]
    assert "upload_file" not in names
    assert names.count("create_commit") == 1
    commit = next(kw for name, kw in calls if name == "create_commit")
    assert {op.path_in_repo for op in commit["operations"]} == EXPECTED_PATHS
    assert commit["create_pr"] == kwargs.get("create_pr", False)
    assert commit["revision"] == kwargs.get("revision")


def test_new_revision_is_created_before_the_commit(push):
    names = [name for name, _ in push(revision = "new-branch")]
    assert names.index("create_branch") < names.index("create_commit")
    branch = next(kw for name, kw in _RecordingApi.calls if name == "create_branch")
    assert branch["branch"] == "new-branch" and branch["exist_ok"] is True


@pytest.mark.parametrize("kwargs", [{}, {"create_pr": True}, {"revision": "refs/pr/3"}])
def test_no_branch_is_created_without_a_new_revision(push, kwargs):
    assert "create_branch" not in [name for name, _ in push(**kwargs)]


@pytest.mark.parametrize(
    "revision, expected",
    [("exp/q4", "/tree/exp%2Fq4"), ("v2", "/tree/v2"), ("refs/pr/3", "/discussions/3")],
)
def test_printed_destination_encodes_the_branch(push, capsys, revision, expected):
    push(revision = revision)
    assert f"https://huggingface.co/u/my-model{expected}\n" in capsys.readouterr().out


@pytest.mark.parametrize("datasets", [["org/data", "other"], "org/data"])
def test_datasets_go_in_the_same_commit(push, monkeypatch, datasets):
    def fail(*args, **kwargs):
        raise AssertionError("datasets must not be written in a separate commit")

    monkeypatch.setattr(huggingface_hub, "metadata_update", fail)
    calls = push(create_pr = True, datasets = datasets)
    readme = next(kw for name, kw in calls if name == "create_commit")["readme"]
    card = huggingface_hub.ModelCard(readme)
    expected = [datasets] if isinstance(datasets, str) else datasets
    assert card.data.datasets == expected
    assert "gguf" in card.data.tags


def test_readme_is_not_written_into_the_save_directory(push, tmp_path, monkeypatch):
    """For a non-PEFT model the returned save directory is the user's own checkpoint."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "README.md").write_text("my model card")

    def _convert_reusing_checkpoint(**kwargs):
        result = _fake_convert(**kwargs)
        result["save_directory"] = str(checkpoint)
        return result

    monkeypatch.setattr(save_mod, "unsloth_save_pretrained_gguf", _convert_reusing_checkpoint)
    calls = push()
    commit = next(kw for name, kw in calls if name == "create_commit")
    assert "Unsloth" in commit["readme"]
    assert (checkpoint / "README.md").read_text() == "my model card"


@pytest.mark.parametrize("tags", [["my-tag", "second"], "my-tag"])
def test_tags_go_in_the_readme_card(push, tags):
    """HfApi has no add_tags, so tags only reach the Hub through the README card."""
    calls = push(create_pr = True, tags = tags)
    assert "add_tags" not in [name for name, _ in calls]
    readme = next(kw for name, kw in calls if name == "create_commit")["readme"]
    card_tags = huggingface_hub.ModelCard(readme).data.tags
    assert set([tags] if isinstance(tags, str) else tags) <= set(card_tags)
    assert {"gguf", "llama-cpp", "unsloth"} <= set(card_tags)


def test_tags_argument_is_not_modified(push):
    tags = ["my-tag"]
    push(tags = tags)
    assert tags == ["my-tag"]


@pytest.mark.parametrize("tags", [None, ["my-tag", "gguf"], "my-tag"])
def test_sentence_transformer_tags_go_in_the_readme_card(monkeypatch, tags):
    st_mod = pytest.importorskip("unsloth.models.sentence_transformer")
    _RecordingApi.calls = []
    readmes = []

    def upload_file(self, **kwargs):
        if kwargs["path_in_repo"] == "README.md":
            readmes.append(kwargs["path_or_fileobj"].decode("utf-8"))

    def fake_convert(self, save_directory, **kwargs):
        return {**_fake_convert(save_directory = save_directory), "modelfile_location": None}

    monkeypatch.setattr(_RecordingApi, "upload_file", upload_file, raising = False)
    monkeypatch.setattr(st_mod, "HfApi", _RecordingApi)
    monkeypatch.setattr(st_mod, "_save_pretrained_gguf", fake_convert)
    st_mod._push_to_hub_gguf(object(), "u/my-model", token = "x", tags = tags)

    assert "add_tags" not in [name for name, _ in _RecordingApi.calls]
    card_tags = huggingface_hub.ModelCard(readmes[0]).data.tags
    expected = {"gguf", "llama-cpp", "unsloth", "sentence-transformers", "vision-language-model"}
    expected |= {tags} if isinstance(tags, str) else set(tags or [])
    assert expected <= set(card_tags)
    assert len(card_tags) == len(set(card_tags))


USER_CARD = """---
license: mit
base_model: me/base
tags:
- mine
datasets:
- me/notes
---

# My own text
"""
UNREADABLE = ConnectionError("the Hub did not answer")


@pytest.mark.parametrize("hub_card", [USER_CARD, UNREADABLE], ids = ["existing", "lookup_failed"])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"create_pr": True}, {"revision": "new-branch"}, {"revision": "refs/pr/3"}],
)
def test_a_push_leaves_the_card_on_the_hub_alone(push, monkeypatch, hub_card, kwargs):
    monkeypatch.setattr(_RecordingApi, "hub_card", hub_card)
    calls = push(**kwargs)
    commit = next(kw for name, kw in calls if name == "create_commit")
    assert {op.path_in_repo for op in commit["operations"]} == EXPECTED_PATHS - {"README.md"}
    names = [name for name, _ in calls]
    assert calls[names.index("file_exists")][1] == {"revision": kwargs.get("revision")}
    if "create_branch" in names:
        assert names.index("create_branch") < names.index("file_exists")


def test_tags_and_datasets_passed_in_are_added_to_the_card_on_the_hub(push, monkeypatch):
    monkeypatch.setattr(_RecordingApi, "hub_card", USER_CARD)
    commit = next(
        kw
        for name, kw in push(tags = ["mine", "new"], datasets = "org/data")
        if name == "create_commit"
    )
    card = huggingface_hub.ModelCard(commit["readme"])
    assert card.data.tags == ["mine", "new"]
    assert card.data.datasets == ["me/notes", "org/data"]
    assert (card.data.license, card.data.base_model) == ("mit", "me/base")
    assert card.text.strip() == "# My own text"


@pytest.mark.parametrize("kwargs", [{"tags": "mine"}, {"datasets": ["me/notes"]}])
def test_the_card_is_not_rewritten_when_it_already_has_them(push, monkeypatch, kwargs):
    monkeypatch.setattr(_RecordingApi, "hub_card", USER_CARD)
    commit = next(kw for name, kw in push(**kwargs) if name == "create_commit")
    assert "readme" not in commit


class _SentenceTransformer:
    tokenizer = object()

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok = True)
        for name in ("modules.json", "README.md"):
            with open(os.path.join(path, name), "w", encoding = "utf-8") as file:
                file.write("[]")

    def __getitem__(self, _index):
        return SimpleNamespace(auto_model = object())


@pytest.mark.parametrize("hub_card", [None, USER_CARD, UNREADABLE], ids = ["new", "old", "failed"])
@pytest.mark.parametrize("entry", ["push_to_hub_gguf", "save_pretrained_gguf"])
def test_sentence_transformer_pushes_only_write_the_first_card(
    monkeypatch, tmp_path, entry, hub_card
):
    st_mod = pytest.importorskip("unsloth.models.sentence_transformer")
    sent = []

    def upload_folder(self, folder_path, **kwargs):
        files = [name for name in os.listdir(folder_path)]
        sent.extend(
            huggingface_hub.utils.filter_repo_objects(
                files,
                allow_patterns = kwargs["allow_patterns"],
                ignore_patterns = kwargs.get("ignore_patterns"),
            )
        )

    monkeypatch.setattr(
        _RecordingApi,
        "upload_file",
        lambda self, **kwargs: sent.append(kwargs["path_in_repo"]),
        raising = False,
    )
    monkeypatch.setattr(_RecordingApi, "upload_folder", upload_folder, raising = False)
    monkeypatch.setattr(_RecordingApi, "hub_card", hub_card)
    monkeypatch.setattr(st_mod, "HfApi", _RecordingApi)
    monkeypatch.setattr(
        st_mod,
        "unsloth_save_pretrained_gguf",
        lambda *args, save_directory, **kwargs: _fake_convert(save_directory = save_directory),
    )
    monkeypatch.chdir(tmp_path)
    if entry == "push_to_hub_gguf":
        st_mod._push_to_hub_gguf(_SentenceTransformer(), "u/my-model", token = "x")
    else:
        st_mod._save_pretrained_gguf(
            _SentenceTransformer(), "u/my-model", push_to_hub = True, token = "x"
        )
    assert any(name.endswith(".gguf") for name in sent)
    assert ("README.md" in sent) is (hub_card is None)


def test_sentence_transformer_tags_are_added_to_the_card_on_the_hub(monkeypatch):
    st_mod = pytest.importorskip("unsloth.models.sentence_transformer")
    readmes = []

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        if path_in_repo == "README.md":
            readmes.append(path_or_fileobj.decode("utf-8"))

    monkeypatch.setattr(_RecordingApi, "upload_file", upload_file, raising = False)
    monkeypatch.setattr(_RecordingApi, "hub_card", USER_CARD)
    monkeypatch.setattr(st_mod, "HfApi", _RecordingApi)
    monkeypatch.setattr(st_mod, "_save_pretrained_gguf", lambda *args, **kwargs: {"gguf_files": []})
    st_mod._push_to_hub_gguf(object(), "u/my-model", token = "x", tags = ["new"])
    card = huggingface_hub.ModelCard(readmes[0])
    assert card.data.tags == ["mine", "new"] and card.data.license == "mit"
    assert "# My own text" in card.text


@pytest.mark.parametrize("hub_card", [None, USER_CARD, UNREADABLE], ids = ["new", "old", "failed"])
def test_clef_pushes_only_write_the_first_card(monkeypatch, hub_card):
    import torch
    from peft import LoraConfig, get_peft_model

    from unsloth.models import decision

    # PEFT writes a README.md next to every adapter it saves.
    adapter = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(2, 2)), LoraConfig(target_modules = ["0"])
    )
    model = SimpleNamespace(
        save_pretrained = lambda folder, tokenizer: adapter.save_pretrained(folder)
    )
    sent = []

    def upload_folder(
        self,
        folder_path,
        repo_id,
        ignore_patterns = None,
    ):
        sent.extend(
            huggingface_hub.utils.filter_repo_objects(
                os.listdir(folder_path), ignore_patterns = ignore_patterns
            )
        )

    monkeypatch.setattr(
        _RecordingApi,
        "create_repo",
        lambda self, repo_id, **kwargs: SimpleNamespace(repo_id = repo_id),
        raising = False,
    )
    monkeypatch.setattr(_RecordingApi, "upload_folder", upload_folder, raising = False)
    monkeypatch.setattr(_RecordingApi, "hub_card", hub_card)
    monkeypatch.setattr(huggingface_hub, "HfApi", _RecordingApi)
    decision.push_to_hub_clef(model, "u/my-model")
    assert "adapter_config.json" in sent
    assert ("README.md" in sent) is (hub_card is None)
