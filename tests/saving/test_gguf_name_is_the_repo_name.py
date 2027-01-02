# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

import unsloth.save as save_mod
from unsloth.disk_utils import gguf_folder_name

REPO = "me/My-Model-1B-v2.5"
NAME = "My-Model-1B-v2.5"


class _Api:
    fails = False

    def __init__(self, *args, **kwargs):
        pass

    def whoami(self, *args, **kwargs):
        return {"name": "me"}

    def create_repo(
        self,
        repo_id = None,
        **kwargs,
    ):
        return SimpleNamespace(repo_id = repo_id)

    def file_exists(self, *args, **kwargs):
        return False

    def upload_file(self, **kwargs):
        pass

    def upload_folder(self, **kwargs):
        if _Api.fails:
            raise OSError("upload failed")

    def create_commit(self, **kwargs):
        if _Api.fails:
            raise OSError("upload failed")
        _Api.files = [op.path_in_repo for op in kwargs["operations"]]


@pytest.fixture
def temp(monkeypatch, tmp_path):
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(save_mod, "_in_ram", lambda path: False)
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(_Api, "fails", False)
    monkeypatch.setattr(
        save_mod, "_refuse_private_push_to_public_repo", lambda *args, **kwargs: None
    )
    return folder


@pytest.mark.parametrize(
    "name, folder",
    [
        (REPO, NAME),
        (NAME, NAME),
        ("me/My Model", "My Model"),
        ("me/..", "model"),
        ("..", "model"),
        ("me/.", "model"),
        ("", "model"),
        ("me\\..\\..", "model"),
        ("a:b*c?", "a-b-c-"),
        ("me/name. ", "name"),
        ("me/nul", "nul-model"),
        ("me/COM1.v2", "COM1-model"),
        ("me/COM¹", "COM¹-model"),
        ("me/lpt³.v2", "lpt³-model"),
        ("me/CONIN$", "CONIN$-model"),
        ("me/conout$.txt", "conout$-model"),
        ("me/COM10", "COM10"),
        ("me/\u6a21\u578b", "\u6a21\u578b"),
    ],
)
def test_the_folder_keeps_the_name_and_stays_inside_its_parent(tmp_path, name, folder):
    assert gguf_folder_name(name) == folder
    path = os.path.join(tmp_path, folder)
    os.mkdir(path)
    assert os.path.dirname(os.path.realpath(path)) == os.path.realpath(tmp_path)


@pytest.mark.parametrize("name", ["x" * 400, "\u6a21" * 400])
def test_a_very_long_name_still_makes_both_folders(tmp_path, name):
    folder = gguf_folder_name(name)
    assert name.startswith(folder) and len(folder) >= 50
    os.mkdir(tmp_path / folder)
    os.mkdir(tmp_path / f"{folder}_gguf")


def _export(seen, error = None):
    def run(**kwargs):
        directory = kwargs["save_directory"]
        seen.append(directory)
        os.makedirs(f"{directory}_gguf")
        for path in (os.path.join(directory, "config.json"), f"{directory}_gguf/base.Q8_0.gguf"):
            with open(path, "w") as file:
                file.write("{}")
        if error is not None:
            raise error
        return {
            "gguf_files": [f"{directory}_gguf/base.Q8_0.gguf"],
            "modelfile_location": None,
            "want_full_precision": False,
            "is_vlm": False,
            "fix_bos_token": False,
            "save_directory": directory,
        }

    return run


@pytest.mark.parametrize("fails", [None, "convert", "disk", "stop", "upload"])
def test_push_merges_into_a_folder_with_the_repo_name_and_removes_it(monkeypatch, temp, fails):
    error = {
        "convert": RuntimeError("no"),
        "disk": OSError(28, "No space left on device"),
        "stop": KeyboardInterrupt(),
    }.get(fails)
    monkeypatch.setattr(_Api, "fails", fails == "upload")
    seen = []
    monkeypatch.setattr(save_mod, "unsloth_save_pretrained_gguf", _export(seen, error))
    with (
        pytest.raises(KeyboardInterrupt if fails == "stop" else RuntimeError)
        if fails
        else (contextlib.nullcontext())
    ):
        save_mod.unsloth_push_to_hub_gguf(object(), REPO, tokenizer = object())
    assert os.path.basename(seen[0]) == NAME
    assert os.path.realpath(seen[0]).startswith(os.path.realpath(temp) + os.sep)
    kept = [os.path.join(temp, name) for name in os.listdir(temp)]
    assert len(kept) == (fails == "upload")
    if fails == "upload":
        assert sorted(os.listdir(kept[0])) == [".repo_id", NAME]
    if not fails:
        assert _Api.files[0] == "base.Q8_0.gguf"


def test_push_without_a_temporary_folder_is_unchanged(monkeypatch, temp, tmp_path):
    monkeypatch.chdir(tmp_path)
    os.mkdir(NAME)
    seen = []
    monkeypatch.setattr(save_mod, "unsloth_save_pretrained_gguf", _export(seen))
    save_mod.unsloth_push_to_hub_gguf(object(), REPO, tokenizer = object(), use_temp_dir = False)
    assert seen == [NAME] and os.path.isdir(NAME)


def test_a_reused_checkpoint_is_staged_under_the_name_of_the_save_folder(tmp_path):
    checkpoint = tmp_path / "0a1b2c3d"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"W")
    output = tmp_path / "out_gguf"
    staged = save_mod._stage_reused_checkpoint(str(checkpoint), str(output), NAME)
    assert os.path.basename(staged) == NAME
    assert os.listdir(staged) == ["model.safetensors"]
    save_mod._drop_staged_checkpoint(staged)
    assert os.listdir(output) == [] and os.listdir(checkpoint) == ["model.safetensors"]


class _LoraModel:
    def named_modules(self):
        return []


@pytest.fixture
def lora(monkeypatch, temp, tmp_path):
    seen = []

    @contextlib.contextmanager
    def converter(cmd, **kwargs):
        folder = cmd[cmd.index("--outfile") - 1]
        with open(os.path.join(folder, "adapter_config.json")) as file:
            seen.append((folder, json.load(file)))
        with open(cmd[cmd.index("--outfile") + 1], "wb") as file:
            file.write(b"GGUF")
        yield SimpleNamespace(stdout = [], returncode = 0, wait = lambda: 0, args = cmd)

    def save(model, tokenizer, folder):
        os.makedirs(folder, exist_ok = True)
        with open(os.path.join(folder, "adapter_config.json"), "w") as file:
            json.dump({"saved": True}, file)

    (tmp_path / "convert_lora_to_gguf.py").write_text("")
    monkeypatch.setattr(save_mod, "PeftModel", _LoraModel)
    monkeypatch.setattr(save_mod, "LLAMA_CPP_DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(save_mod, "install_llama_cpp", lambda **kwargs: None)
    monkeypatch.setattr(save_mod, "save_lora_to_custom_dir", save)
    monkeypatch.setattr(save_mod, "_lora_base_model_id", lambda model: "u/base")
    monkeypatch.setattr(save_mod, "_loaded_via_remote_code", lambda model: False)
    monkeypatch.setattr(save_mod.subprocess, "Popen", converter)
    monkeypatch.setattr(save_mod, "raise_if_merging_mistral_format_view", lambda *args: None)

    def rewrite():
        def rewritten(
            model,
            tokenizer,
            lora_dir,
            scratch_dir,
            fold_scale = True,
        ):
            out = os.path.join(scratch_dir, "gguf")
            os.makedirs(out)
            with open(os.path.join(out, "adapter_config.json"), "w") as file:
                json.dump({"rewritten": True}, file)
            return out

        monkeypatch.setattr(save_mod, "_lora_gguf_converter_input", rewritten)

    return SimpleNamespace(seen = seen, rewrite = rewrite)


@pytest.mark.parametrize("rewritten", [False, True])
@pytest.mark.parametrize("upload_fails", [False, True])
def test_lora_push_converts_from_a_folder_with_the_repo_name(
    monkeypatch, temp, lora, rewritten, upload_fails
):
    if rewritten:
        lora.rewrite()
    monkeypatch.setattr(_Api, "fails", upload_fails)
    with pytest.raises(OSError) if upload_fails else contextlib.nullcontext():
        save_mod.unsloth_push_to_hub_gguf(
            _LoraModel(), REPO, tokenizer = object(), save_method = "lora", token = "t"
        )
    folder, config = lora.seen[0]
    assert os.path.basename(folder) == NAME
    assert config == ({"rewritten": True} if rewritten else {"saved": True})
    assert os.listdir(temp) == []


@pytest.mark.parametrize("rewritten", [False, True])
def test_local_lora_keeps_the_name_of_its_folder(temp, lora, tmp_path, rewritten):
    if rewritten:
        lora.rewrite()
    target = tmp_path / "my-lora"
    save_mod._unsloth_save_lora_gguf(_LoraModel(), object(), str(target), outtype = "f16")
    folder, _ = lora.seen[0]
    assert os.path.basename(folder) == "my-lora"
    assert (folder == str(target)) is not rewritten
    assert sorted(os.listdir(target)) == ["adapter_config.json", "base-lora-f16.gguf"]
    assert os.listdir(temp) == []


def test_sentence_transformer_push_uses_the_repo_name(monkeypatch, temp):
    st = pytest.importorskip("unsloth.models.sentence_transformer")
    seen = []

    def save(self, save_directory, **kwargs):
        assert os.path.isdir(save_directory)
        os.makedirs(f"{save_directory}_gguf")
        seen.append(save_directory)
        return {"gguf_files": []}

    monkeypatch.setattr(st, "HfApi", _Api, raising = False)
    monkeypatch.setattr(st, "_save_pretrained_gguf", save)
    st._push_to_hub_gguf(SimpleNamespace(tokenizer = None), REPO, token = "t")
    assert os.path.basename(seen[0]) == NAME
    assert os.listdir(temp) == []


def test_decision_push_and_save_use_the_repo_and_the_folder_name(monkeypatch, temp):
    from unsloth.models import decision_gguf as gguf

    converted = []
    monkeypatch.setattr(gguf, "gguf_eligibility", lambda *a: {"eligible": True, "layout": "clef"})
    monkeypatch.setattr(gguf, "_converter_dir", lambda *args: None)

    def export(
        folder,
        quants,
        output_dir = None,
        **kwargs,
    ):
        converted.append((folder, os.path.isdir(folder)))
        os.makedirs(output_dir)
        return {}

    monkeypatch.setattr(gguf, "export_decision_gguf", export)
    model = SimpleNamespace(save_pretrained_merged = lambda folder, tokenizer, **kwargs: None)
    model.save_pretrained_gguf = lambda *a, **k: gguf.save_pretrained_gguf(model, *a, **k)
    gguf.push_to_hub_gguf(model, REPO)
    assert [(os.path.basename(folder), there) for folder, there in converted] == [(NAME, True)]
    assert os.listdir(temp) == []


def test_mac_decision_save_merges_into_a_folder_with_the_save_folders_name(monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "unsloth._decision_common", raising = False)
    path = Path(__file__).resolve().parents[2] / "unsloth" / "models" / "decision_mlx.py"
    spec = importlib.util.spec_from_file_location("_decision_mlx_under_test", path)
    mlx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mlx)
    gguf = mlx._decision_gguf()
    monkeypatch.setattr(mlx, "_decision_gguf", lambda: gguf)
    monkeypatch.setattr(gguf, "_converter_dir", lambda *args: None)
    seen = []
    monkeypatch.setattr(
        gguf, "export_decision_gguf", lambda folder, *args, **kwargs: seen.append(Path(folder))
    )

    def merge(folder, tokenizer):
        (Path(folder) / "config.json").write_text("{}")

    target = tmp_path / NAME
    mlx._decision_save_gguf(SimpleNamespace(save_pretrained_merged = merge), target)
    assert seen[0].name == NAME and seen[0].parent.parent == target
    assert seen[0].parent.name.startswith(".unsloth-merged-")
    assert os.listdir(target) == []
