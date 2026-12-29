# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A managed account's paths, model references and checkpoint loads stay inside what it may read."""

import contextlib
import json
import os
import sys
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from auth import policy  # noqa: E402
from core.training.account_jobs import account_path  # noqa: E402
from hub.services.models import account_access  # noqa: E402
from utils.account_context import OWNER, AccountContext, run_as  # noqa: E402
from utils.paths import storage_roots  # noqa: E402

ALICE = AccountContext("alice-confine", "alice")
BOB = AccountContext("bob-confine", "bob")

symlinks = pytest.mark.skipif(sys.platform == "win32", reason = "symlinks need privileges on Windows")


@pytest.fixture(autouse = True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True, raising = False)
    elsewhere = tmp_path / "server-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return tmp_path / "studio"


def _workspace(account):
    root = run_as(account, storage_roots.workspace_root)
    root.mkdir(parents = True, exist_ok = True)
    return root


def _refused(call, *args, **kwargs):
    with pytest.raises(HTTPException) as exc:
        call(*args, **kwargs)
    return exc.value.status_code


# account_path: the name itself, not only its target, must sit inside the account.


@symlinks
def test_outside_link_into_own_workspace_is_refused(tmp_path):
    ws = _workspace(ALICE)
    (ws / "data.jsonl").write_text("{}")
    link = tmp_path / "outside-link"
    link.symlink_to(ws, target_is_directory = True)
    assert _refused(run_as, ALICE, account_path, str(link / "data.jsonl")) == 403


@pytest.mark.skipif(not Path("/proc/self/cwd").exists(), reason = "needs procfs")
def test_proc_cwd_spelling_is_refused(monkeypatch):
    ws = _workspace(ALICE)
    (ws / "data.jsonl").write_text("{}")
    monkeypatch.chdir(ws)
    assert _refused(run_as, ALICE, account_path, "/proc/self/cwd/data.jsonl") == 403


@symlinks
def test_workspace_paths_through_a_linked_studio_home_still_pass(tmp_path, monkeypatch):
    real_home = tmp_path / "real-home"
    real_home.mkdir()
    linked_home = tmp_path / "linked-home"
    linked_home.symlink_to(real_home, target_is_directory = True)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(linked_home))
    ws = _workspace(ALICE)
    (ws / "data.jsonl").write_text("{}")
    for spelling in (
        ws / "data.jsonl",
        real_home / "accounts" / ALICE.account_id / "data.jsonl",
        linked_home / "accounts" / ALICE.account_id / "data.jsonl",
    ):
        assert run_as(ALICE, account_path, str(spelling)) == str(spelling)


def test_plain_workspace_path_and_owner_unchanged(tmp_path):
    ws = _workspace(ALICE)
    assert run_as(ALICE, account_path, str(ws / "x.jsonl")) == str(ws / "x.jsonl")
    assert run_as(OWNER, account_path, "/proc/self/cwd/x") == "/proc/self/cwd/x"


# account_path reference mode: packaged datasets builders are not Hub ids.


@pytest.mark.parametrize("name", ["pandas", "json", "csv", "text", "parquet", "arrow"])
def test_packaged_builder_names_are_not_hub_references(name):
    assert _refused(run_as, ALICE, account_path, name, reference = True) == 403
    assert run_as(OWNER, account_path, name, reference = True) == name


@pytest.mark.parametrize("name", ["imdb", "org/dataset", "unsloth/Llama-3.2-1B"])
def test_real_hub_ids_still_pass_reference_mode(name):
    assert run_as(ALICE, account_path, name, reference = True) == name


# Backslash spellings: the gate judges what the loader opens after normalizing separators.


def _backslash_escape():
    alice_ws = _workspace(ALICE)
    bob_ws = _workspace(BOB)
    (bob_ws / "m.gguf").write_bytes(b"GGUF")
    return f"{alice_ws}/\\..\\{bob_ws.name}\\m.gguf", alice_ws


@pytest.mark.skipif(os.sep == "\\", reason = "a backslash is a separator on Windows")
def test_backslash_spelling_of_another_workspace_is_refused():
    reference, alice_ws = _backslash_escape()
    assert run_as(ALICE, account_access.model_visible, reference) is False
    assert _refused(run_as, ALICE, account_path, reference) == 403
    assert _refused(run_as, ALICE, account_access.private_directory, reference, "models") == 404
    (alice_ws / "sub").mkdir()
    assert run_as(ALICE, account_access.model_visible, str(alice_ws / "sub" / "x.gguf")) is True


# Weight index entries pointing outside the model folder.


def _write(folder, files):
    folder.mkdir(parents = True, exist_ok = True)
    for name, payload in files.items():
        (folder / name).parent.mkdir(parents = True, exist_ok = True)
        (folder / name).write_text(json.dumps(payload) if not isinstance(payload, str) else payload)
    return folder


@pytest.mark.parametrize(
    "files",
    [
        {"model.safetensors.index.json": {"weight_map": {"w": "../victim/model.safetensors"}}},
        {"pytorch_model.bin.index.json": {"weight_map": {"w": "/abs/pytorch_model.bin"}}},
        {"config.json": {"transformers_weights": "../victim/model.safetensors.index.json"}},
        {
            "LLM/model.safetensors.index.json": {
                "weight_map": {"w": "../../victim/model.safetensors"}
            }
        },
        {
            "config.json": {"transformers_weights": "custom.safetensors.index.json"},
            "custom.safetensors.index.json": {"weight_map": {"w": "../victim/model.safetensors"}},
        },
        {
            "modules.json": [{"idx": 0, "name": "0", "path": "0_Transformer"}],
            "0_Transformer/model.safetensors.index.json": {
                "weight_map": {"w": "D:\\victim\\model.safetensors"}
            },
        },
    ],
    ids = [
        "safetensors_dotdot",
        "bin_absolute",
        "transformers_weights",
        "bicodec_llm_subfolder",
        "custom_index",
        "module_shard_on_a_drive",
    ],
)
def test_escaping_weight_references_flagged(tmp_path, files):
    from utils.security.file_security import escaping_weight_references
    assert escaping_weight_references(_write(tmp_path / "m", files))


def test_normal_weight_index_is_clean(tmp_path):
    from utils.security.file_security import escaping_weight_references
    folder = _write(
        tmp_path / "m",
        {
            "config.json": {"model_type": "llama"},
            "model.safetensors.index.json": {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "sub/model-00002-of-00002.safetensors",
                    # Walks back up but lands inside the folder, where the loader reads it.
                    "c": "sub/../model-00001-of-00002.safetensors",
                }
            },
        },
    )
    assert escaping_weight_references(folder) == []


@symlinks
@pytest.mark.parametrize(
    "files",
    [
        {"model.safetensors.index.json": {"weight_map": {"w": "bridge/../model.safetensors"}}},
        {"config.json": {"transformers_weights": "bridge/../model.safetensors"}},
        {
            "modules.json": [{"idx": 0, "name": "0", "path": "0_Transformer"}],
            "0_Transformer/model.safetensors.index.json": {
                "weight_map": {"w": "../bridge/../model.safetensors"}
            },
        },
        {"modules.json": [{"idx": 0, "name": "0", "path": "bridge/../nested"}]},
    ],
    ids = ["index", "transformers_weights", "module_index", "module_path"],
)
def test_a_dotdot_after_a_linked_directory_is_judged_where_it_lands(tmp_path, files):
    from utils.security.file_security import escaping_weight_references

    victim = tmp_path / "victim"
    (victim / "nested").mkdir(parents = True)
    (victim / "model.safetensors").write_text("victim")
    folder = _write(tmp_path / "m", files)
    (folder / "bridge").symlink_to(victim / "nested", target_is_directory = True)
    assert escaping_weight_references(folder)


@symlinks
def test_links_that_do_not_change_where_dotdot_lands_still_pass(tmp_path):
    from utils.security.file_security import escaping_weight_references

    real = tmp_path / "real-model"
    _write(
        real,
        {
            "model.safetensors.index.json": {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "sub/../sub/model-00002-of-00002.safetensors",
                    "c": "inner/model-00003-of-00003.safetensors",
                }
            },
        },
    )
    (real / "sub").mkdir()
    (real / "inner").symlink_to(real / "sub", target_is_directory = True)
    linked = tmp_path / "linked-model"
    linked.symlink_to(real, target_is_directory = True)
    assert escaping_weight_references(real) == []
    assert escaping_weight_references(linked) == []


@symlinks
@pytest.mark.parametrize(
    "files",
    [
        {"model.safetensors.index.json": {"weight_map": {"w": "alias/../model.safetensors"}}},
        {"config.json": {"transformers_weights": "alias/../model.safetensors"}},
        {"modules.json": [{"idx": 0, "name": "0", "path": "alias/../more"}]},
    ],
    ids = ["index", "transformers_weights", "module_path"],
)
def test_a_dotdot_through_a_link_that_stays_in_the_folder_passes(tmp_path, files):
    # alias/../x opens actual/x: not where the text says, but still inside the model.
    from utils.security.file_security import escaping_weight_references

    folder = _write(tmp_path / "m", files)
    (folder / "actual" / "nested").mkdir(parents = True)
    (folder / "actual" / "more").mkdir()
    (folder / "actual" / "model.safetensors").write_text("w")
    (folder / "alias").symlink_to(folder / "actual" / "nested", target_is_directory = True)
    assert escaping_weight_references(folder) == []
    # The same layout with the link pointing out of the folder is still flagged.
    victim = tmp_path / "victim"
    (victim / "nested").mkdir(parents = True)
    (folder / "alias").unlink()
    (folder / "alias").symlink_to(victim / "nested", target_is_directory = True)
    assert escaping_weight_references(folder)


@symlinks
def test_a_module_path_that_reads_as_the_root_but_lands_elsewhere_has_its_index_read(tmp_path):
    from utils.security.file_security import escaping_weight_references

    folder = _write(
        tmp_path / "m",
        {"modules.json": [{"idx": 0, "name": "0", "path": "link/..", "type": "x"}]},
    )
    (folder / "deep" / "child").mkdir(parents = True)
    (folder / "link").symlink_to(folder / "deep" / "child", target_is_directory = True)
    index = {"weight_map": {"w": "../../victim.safetensors"}}
    _write(folder / "deep", {"model.safetensors.index.json": index})
    assert escaping_weight_references(folder) == ["link/../../../victim.safetensors"]
    _write(
        folder / "deep", {"model.safetensors.index.json": {"weight_map": {"w": "s.safetensors"}}}
    )
    assert escaping_weight_references(folder) == []


@symlinks
def test_a_module_index_climbing_back_into_the_folder_from_where_it_lands_passes(tmp_path):
    from utils.security.file_security import escaping_weight_references

    folder = _write(
        tmp_path / "m",
        {"modules.json": [{"idx": 0, "name": "0", "path": "link/..", "type": "x"}]},
    )
    (folder / "model.safetensors").write_bytes(b"")
    (folder / "deep" / "child").mkdir(parents = True)
    (folder / "link").symlink_to(folder / "deep" / "child", target_is_directory = True)
    index = {"weight_map": {"w": "../model.safetensors"}}
    _write(folder / "deep", {"model.safetensors.index.json": index})
    assert escaping_weight_references(folder) == []


@symlinks
def test_a_module_index_shard_linking_outside_from_where_it_lands_is_flagged(tmp_path):
    from utils.security.file_security import escaping_weight_references

    victim = tmp_path / "victim"
    victim.mkdir()
    folder = _write(
        tmp_path / "m",
        {"modules.json": [{"idx": 0, "name": "0", "path": "link/..", "type": "x"}]},
    )
    (folder / "deep" / "child").mkdir(parents = True)
    (folder / "link").symlink_to(folder / "deep" / "child", target_is_directory = True)
    (folder / "deep" / "out").symlink_to(victim, target_is_directory = True)
    for shard, flagged in (
        ("out/s.safetensors", "link/../out/s.safetensors"),
        ("/abs/s.safetensors", "/abs/s.safetensors"),
        ("C:/s.safetensors", "C:/s.safetensors"),
    ):
        _write(folder / "deep", {"model.safetensors.index.json": {"weight_map": {"w": shard}}})
        assert escaping_weight_references(folder) == [flagged]


@symlinks
def test_a_module_path_climbing_through_a_link_into_a_subfolder_is_judged_where_it_lands(tmp_path):
    from utils.security.file_security import escaping_weight_references

    victim = tmp_path / "victim"
    (victim / "child").mkdir(parents = True)
    folder = _write(
        tmp_path / "m",
        {"modules.json": [{"idx": 0, "name": "0", "path": "link/../x", "type": "x"}]},
    )
    (folder / "deep" / "child").mkdir(parents = True)
    (folder / "deep" / "x").mkdir()
    (folder / "link").symlink_to(folder / "deep" / "child", target_is_directory = True)
    (folder / "deep" / "x" / "out").symlink_to(victim / "child", target_is_directory = True)
    index = {"weight_map": {"w": "out/../s.safetensors"}}
    _write(folder / "deep" / "x", {"model.safetensors.index.json": index})
    assert escaping_weight_references(folder) == ["link/../x/out/../s.safetensors"]
    index = {"weight_map": {"w": "s.safetensors"}}
    _write(folder / "deep" / "x", {"model.safetensors.index.json": index})
    assert escaping_weight_references(folder) == []


@symlinks
def test_a_hub_cache_snapshot_with_blob_links_passes(tmp_path):
    from utils.security.file_security import escaping_weight_references

    repo = tmp_path / "hub" / "models--org--name"
    snapshot = repo / "snapshots" / "abc123"
    blobs = repo / "blobs"
    (snapshot / "sub").mkdir(parents = True)
    blobs.mkdir()
    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "sub/../sub/model-00002-of-00002.safetensors",
        }
    }
    for name, blob, payload in (
        ("config.json", "c0", json.dumps({"model_type": "llama"})),
        ("model.safetensors.index.json", "i0", json.dumps(index)),
        ("model-00001-of-00002.safetensors", "w1", "w1"),
        ("sub/model-00002-of-00002.safetensors", "w2", "w2"),
    ):
        (blobs / blob).write_text(payload)
        depth = "../" * (name.count("/") + 2)
        (snapshot / name).symlink_to(f"{depth}blobs/{blob}")
    assert (snapshot / "sub/../sub/model-00002-of-00002.safetensors").read_text() == "w2"
    assert escaping_weight_references(snapshot) == []


# Export: what loads is what was checked.


class _RecordingLoader:
    calls: list = []

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.calls.append(kwargs)
        return types.SimpleNamespace(), types.SimpleNamespace()


def _export_backend(monkeypatch):
    from test_export_absolute_paths import _install_export_backend_stubs, _load_module

    _install_export_backend_stubs(monkeypatch)
    mod = _load_module("test_core_export_backend_confinement", "core/export/export.py", monkeypatch)
    _RecordingLoader.calls = []
    monkeypatch.setattr(mod, "FastLanguageModel", _RecordingLoader)
    monkeypatch.setattr(mod, "detect_audio_type", lambda *a, **k: None)
    monkeypatch.setattr(mod, "is_vision_model", lambda *a, **k: False)
    monkeypatch.setattr(mod, "_hf_offline", lambda *a, **k: False)
    monkeypatch.setattr(mod, "_offline_window_if", lambda flag: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_multi_gpu_device_map_kwargs", lambda: {})
    backend = mod.ExportBackend.__new__(mod.ExportBackend)
    backend.cleanup_memory = lambda: None
    return backend


def test_export_refuses_an_adapter_whose_base_changed_after_the_check(monkeypatch, tmp_path):
    backend = _export_backend(monkeypatch)
    checkpoint = _write(
        tmp_path / "ckpt",
        {"adapter_config.json": {"base_model_name_or_path": "other/private-base"}},
    )
    ok, _ = backend.load_checkpoint(str(checkpoint), base_model = "alice/checked-base")
    assert not ok
    assert _RecordingLoader.calls == []


def test_export_refuses_a_weight_index_outside_the_checkpoint(monkeypatch, tmp_path):
    backend = _export_backend(monkeypatch)
    checkpoint = _write(
        tmp_path / "ckpt",
        {"model.safetensors.index.json": {"weight_map": {"w": "../victim/model.safetensors"}}},
    )
    ok, _ = backend.load_checkpoint(str(checkpoint))
    assert not ok
    assert _RecordingLoader.calls == []


def test_export_still_loads_an_unchanged_adapter(monkeypatch, tmp_path):
    backend = _export_backend(monkeypatch)
    checkpoint = _write(
        tmp_path / "ckpt",
        {"adapter_config.json": {"base_model_name_or_path": "alice/checked-base"}},
    )
    ok, message = backend.load_checkpoint(str(checkpoint), base_model = "alice/checked-base")
    assert ok, message
    assert len(_RecordingLoader.calls) == 1


def test_export_route_authorizes_the_decision_config_base(tmp_path):
    from routes import export as export_routes

    ws = _workspace(ALICE)
    own_base = _write(ws / "base", {"config.json": {"model_type": "llama"}})
    foreign = _write(tmp_path / "foreign-base", {"config.json": {"model_type": "llama"}})
    checkpoint = _write(
        ws / "outputs" / "run",
        {
            "adapter_config.json": {"base_model_name_or_path": str(own_base)},
            "unsloth_decision_config.json": {"base_model": str(foreign)},
        },
    )
    (checkpoint / "adapter_model.safetensors").write_bytes(b"x")
    assert _refused(run_as, ALICE, export_routes._authorized_adapter_base, str(checkpoint)) == 404
    del_decision = checkpoint / "unsloth_decision_config.json"
    del_decision.unlink()
    assert run_as(ALICE, export_routes._authorized_adapter_base, str(checkpoint)) == str(own_base)


# Training: a folder with full weights and an adapter config still has its base authorized.


def test_training_preflight_authorizes_adapter_base_beside_full_weights(tmp_path, monkeypatch):
    from models.training import TrainingStartRequest
    from routes import training

    ws = _workspace(ALICE)
    foreign = _write(tmp_path / "owner-base", {"config.json": {"model_type": "llama"}})
    (foreign / "model.safetensors").write_bytes(b"x" * 16)
    folder = _write(
        ws / "models" / "mixed",
        {
            "config.json": {"model_type": "llama"},
            "adapter_config.json": {"base_model_name_or_path": str(foreign)},
        },
    )
    (folder / "model.safetensors").write_bytes(b"x" * 16)
    (folder / "adapter_model.safetensors").write_bytes(b"x" * 16)
    monkeypatch.setattr(training, "_has_trainable_local_weights", lambda *a, **k: True)
    request = TrainingStartRequest(
        model_name = str(folder),
        dataset_name = "public/set",
        hf_token = "x",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
    )
    assert _refused(run_as, ALICE, training._reject_untrainable_model_request, request) == 403
    result = run_as(OWNER, training._reject_untrainable_model_request, request)
    assert result.adapter_base_pin is None


def test_a_cached_snapshot_adapter_pin_is_rechecked_against_the_snapshot(tmp_path):
    import json

    from core.training import worker

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    config = {
        "model_name": "org/finetune",
        "model_snapshot_path": str(snapshot),
        "adapter_base_pin": "org/base",
    }
    assert worker._adapter_base_changed_error(config) is None
    assert worker._adapter_base_changed_error({**config, "adapter_base_pin": "org/other"})


def test_a_sentence_transformers_module_index_outside_the_model_is_flagged(tmp_path):
    from utils.security.file_security import escaping_weight_references

    folder = _write(
        tmp_path / "st",
        {"modules.json": [{"idx": 0, "name": "0", "path": "0_Transformer", "type": "x"}]},
    )
    _write(
        folder / "0_Transformer",
        {"model.safetensors.index.json": {"weight_map": {"w": "../../victim/model.safetensors"}}},
    )
    assert escaping_weight_references(folder)
    _write(
        folder / "0_Transformer",
        {
            "model.safetensors.index.json": {
                "weight_map": {"w": "../0_Transformer/model.safetensors"}
            }
        },
    )
    assert escaping_weight_references(folder) == []


def test_an_export_base_whose_index_escapes_is_refused(tmp_path):
    from core.export.export import _checkpoint_load_refusal

    adapter = _write(
        tmp_path / "adapter", {"adapter_config.json": {"base_model_name_or_path": "x"}}
    )
    base = _write(
        tmp_path / "base",
        {"model.safetensors.index.json": {"weight_map": {"w": "../victim/model.safetensors"}}},
    )
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    assert _checkpoint_load_refusal(str(adapter), str(base))


@pytest.mark.parametrize("path", ["..", "../..", "/", "\\", "./..", "..\\.."])
def test_a_module_folder_of_only_dots_and_slashes_outside_the_model_is_flagged(tmp_path, path):
    from utils.security.file_security import escaping_weight_references
    folder = _write(
        tmp_path / "st", {"modules.json": [{"idx": 0, "name": "0", "path": path, "type": "x"}]}
    )
    assert escaping_weight_references(folder) == [path]


@pytest.mark.parametrize("path", ["", ".", "./"])
def test_a_module_at_the_model_root_is_not_flagged(tmp_path, path):
    from utils.security.file_security import escaping_weight_references
    folder = _write(
        tmp_path / "st", {"modules.json": [{"idx": 0, "name": "0", "path": path, "type": "x"}]}
    )
    assert escaping_weight_references(folder) == []


# "..." and "...." are ordinary folder names, not the model root: their index is read too.
_DOT_NAMED_MODULE_PATHS = ["...", "./...", "..../", "....", "0_Transformer/..."]
if os.name != "nt":
    # On POSIX a backslash is part of the folder name, as Path(folder, sub) opens it.
    _DOT_NAMED_MODULE_PATHS.append(".\\...")


@pytest.mark.skipif(sys.platform == "win32", reason = "Win32 strips trailing dots from folder names")
@pytest.mark.parametrize("path", _DOT_NAMED_MODULE_PATHS)
def test_a_dot_named_module_folder_index_outside_the_model_is_flagged(tmp_path, path):
    from utils.security.file_security import escaping_weight_references

    folder = _write(
        tmp_path / "st", {"modules.json": [{"idx": 0, "name": "0", "path": path, "type": "x"}]}
    )
    module = Path(folder, path)
    depth = len(module.resolve().relative_to(folder.resolve()).parts)
    victim = "../" * (depth + 1) + "victim/model.safetensors"
    _write(module, {"model.safetensors.index.json": {"weight_map": {"w": victim}}})
    assert escaping_weight_references(folder)
    _write(module, {"model.safetensors.index.json": {"weight_map": {"w": "model.safetensors"}}})
    assert escaping_weight_references(folder) == []


@pytest.mark.parametrize("path", ["0_Transformer", ".", "./"])
def test_a_normal_module_folder_keeps_its_verdict(tmp_path, path):
    from utils.security.file_security import escaping_weight_references

    folder = _write(
        tmp_path / "st", {"modules.json": [{"idx": 0, "name": "0", "path": path, "type": "x"}]}
    )
    module = Path(folder, path)
    _write(module, {"model.safetensors.index.json": {"weight_map": {"w": "model.safetensors"}}})
    assert escaping_weight_references(folder) == []
    _write(
        module,
        {"model.safetensors.index.json": {"weight_map": {"w": "../../victim/model.safetensors"}}},
    )
    assert escaping_weight_references(folder)


def test_a_resume_checkpoint_whose_index_escapes_is_refused(tmp_path):
    # A one-byte adapter file made the checkpoint look valid while its index named another account's model.
    from core.training import worker

    checkpoint = _write(
        tmp_path / "checkpoint-1",
        {
            "model.safetensors.index.json": {
                "weight_map": {"w": "/home/owner/outputs/run/model.safetensors"}
            }
        },
    )
    (checkpoint / "adapter_model.safetensors").write_bytes(b"x")
    assert worker._escaping_weights_error({"resume_from_checkpoint": str(checkpoint)})
    assert (
        worker._escaping_weights_error({"resume_from_checkpoint": str(_write(tmp_path / "ok", {}))})
        is None
    )


def test_gguf_export_rechecks_an_index_written_after_the_load(tmp_path):
    # A full model's GGUF export re-stages its folder from disk, so the check runs again right before.
    import ast
    import inspect
    import textwrap

    from core.export import export as export_mod

    folder = _write(tmp_path / "m", {"config.json": {"model_type": "llama"}})
    assert export_mod._restaged_checkpoint_refusal(str(folder)) is None
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "/home/owner/outputs/run/model.safetensors"}})
    )
    assert export_mod._restaged_checkpoint_refusal(str(folder))
    assert export_mod._restaged_checkpoint_refusal("org/repo") is None

    source = inspect.getsource(export_mod.ExportBackend.export_gguf)
    tree = ast.parse(textwrap.dedent(source))
    order = [
        n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))
    ]
    lines = {
        name: [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and getattr(n.func, "attr", getattr(n.func, "id", None)) == name
        ]
        for name in ("_restaged_checkpoint_refusal", "save_pretrained_gguf", "push_to_hub_gguf")
    }
    assert "_restaged_checkpoint_refusal" in order
    assert min(lines["_restaged_checkpoint_refusal"]) < min(lines["save_pretrained_gguf"])
    assert max(lines["_restaged_checkpoint_refusal"]) < min(lines["push_to_hub_gguf"])
