# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Adapter-format export: platform default, conversion routing, GGUF rejects, feature metadata."""

import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.export import export as export_mod
from utils.models.checkpoints import parse_adapter_features


def _backend(monkeypatch, is_mlx, tmp_path):
    monkeypatch.setattr(export_mod, "_IS_MLX", is_mlx)
    monkeypatch.setattr(export_mod, "_export_runtime_available", lambda: True)
    monkeypatch.setattr(export_mod, "resolve_export_write_dir", lambda p: tmp_path / "out")
    monkeypatch.setattr(export_mod, "ensure_dir", lambda p: os.makedirs(p, exist_ok = True))
    backend = export_mod.ExportBackend.__new__(export_mod.ExportBackend)
    backend.current_model = MagicMock()
    backend.current_tokenizer = MagicMock()
    backend.current_checkpoint = None
    backend.is_peft = True
    return backend


def _peft_writer(model):
    # the real zoo converter refuses an existing destination
    def _save(
        path,
        adapter_config = None,
        adapter_format = "mlx",
    ):
        assert not os.path.lexists(path)
        os.makedirs(path)
        with open(os.path.join(path, "adapter_model.safetensors"), "w") as f:
            f.write(adapter_format)
        with open(os.path.join(path, "adapter_config.json"), "w") as f:
            json.dump({"r": 8}, f)

    model.save_lora_adapters = MagicMock(side_effect = _save)


@pytest.mark.parametrize(
    "is_mlx,requested,expect",
    [
        (True, None, "mlx"),
        (True, "mlx", "mlx"),
        (True, "peft", "peft"),
        (False, None, "peft"),
        (False, "peft", "peft"),
        (False, "mlx", "error"),
    ],
)
def test_six_cell_matrix(monkeypatch, tmp_path, is_mlx, requested, expect):
    backend = _backend(monkeypatch, is_mlx, tmp_path)
    if expect == "peft" and is_mlx:
        _peft_writer(backend.current_model)
    ok, message, _path = backend.export_lora_adapter(
        str(tmp_path / "dst"),
        adapter_format = requested,
    )
    if expect == "error":
        assert not ok and "MLX" in message
        backend.current_model.save_pretrained.assert_not_called()
        return
    assert ok, message
    if is_mlx:
        args, kwargs = backend.current_model.save_lora_adapters.call_args
        backend.current_model.save_pretrained.assert_not_called()
        if expect == "mlx":
            assert args == (str(tmp_path / "out"),) and kwargs == {}
        else:
            assert kwargs == {"adapter_format": "peft"}
            assert (tmp_path / "out" / "adapter_model.safetensors").read_text() == "peft"
    else:
        backend.current_model.save_pretrained.assert_called_once()
        backend.current_model.save_lora_adapters.assert_not_called()


def test_repeat_peft_export_overwrites(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, True, tmp_path)
    _peft_writer(backend.current_model)
    out = tmp_path / "out"
    out.mkdir()
    (out / "adapter_model.safetensors").write_text("stale")
    for _ in range(2):
        ok, message, _ = backend.export_lora_adapter(str(out), adapter_format = "peft")
        assert ok, message
    assert (out / "adapter_model.safetensors").read_text() == "peft"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_cuda_hub_push_unchanged(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, False, tmp_path)
    monkeypatch.setattr(export_mod, "HfApi", lambda token = None: MagicMock())
    monkeypatch.setattr(export_mod, "_open_hub_repo", lambda hf_api, repo_id, private: repo_id)
    monkeypatch.setattr(export_mod, "_publish_unsloth_model_card", lambda *a: None)
    ok, message, _ = backend.export_lora_adapter("", push_to_hub = True, repo_id = "u/r", hf_token = "t")
    assert ok, message
    backend.current_model.push_to_hub.assert_called_once_with("u/r", token = "t", private = False)


@pytest.mark.parametrize("stale", [None, "old", "recent"])
def test_gguf_lora_export_rejects_missing_artifact(monkeypatch, tmp_path, stale):
    backend = _backend(monkeypatch, False, tmp_path)
    backend.current_model.peft_config = {}
    backend._write_export_metadata = MagicMock()
    out = tmp_path / "out"
    if stale:
        out.mkdir()
        (out / "model-lora-q8_0.gguf").write_bytes(b"old GGUF")
        if stale == "old":
            os.utime(out / "model-lora-q8_0.gguf", (1000, 1000))

    def _save(directory, tokenizer, save_method, **kwargs):
        os.makedirs(directory, exist_ok = True)
        with open(os.path.join(directory, "adapter_model.safetensors"), "wb") as f:
            f.write(b"adapter")
        return os.path.join(directory, "model-lora-q8_0.gguf")

    backend.current_model.save_pretrained_gguf = _save
    ok, message, path = backend.export_lora_adapter(str(out), gguf = True)

    assert not ok
    assert "conversion reported success but wrote no" in message
    assert ".gguf" in message
    assert path is None
    backend._write_export_metadata.assert_not_called()
    if stale:
        assert (out / "model-lora-q8_0.gguf").read_bytes() == b"old GGUF"


@pytest.mark.parametrize("stale", [None, "old", "recent"])
def test_gguf_lora_export_accepts_new_artifact(monkeypatch, tmp_path, stale):
    backend = _backend(monkeypatch, False, tmp_path)
    backend.current_model.peft_config = {}
    backend._write_export_metadata = MagicMock()
    out = tmp_path / "out"
    if stale:
        out.mkdir()
        (out / "model-lora-q8_0.gguf").write_bytes(b"old GGUF")
        if stale == "old":
            os.utime(out / "model-lora-q8_0.gguf", (1000, 1000))

    saved = []

    def _save(directory, tokenizer, save_method, **kwargs):
        saved.append(directory)
        with open(os.path.join(directory, "model-lora-q8_0.gguf"), "wb") as f:
            f.write(b"new GGUF")

    backend.current_model.save_pretrained_gguf = _save
    ok, message, path = backend.export_lora_adapter(str(out), gguf = True)

    assert ok, message
    assert path == str(out.resolve())
    assert (out / "model-lora-q8_0.gguf").read_bytes() == b"new GGUF"
    assert len(saved) == 1
    backend._write_export_metadata.assert_called_once_with(str(out))


@pytest.mark.parametrize("link", [os.link, os.symlink])
def test_mlx_gguf_lora_reexport_leaves_linked_originals_alone(monkeypatch, tmp_path, link):
    backend = _backend(monkeypatch, True, tmp_path)
    _peft_writer(backend.current_model)
    backend.current_model.peft_config = {}
    backend._write_export_metadata = MagicMock()

    def _convert(directory, outtype, token):
        with open(os.path.join(directory, f"model-lora-{outtype}.gguf"), "wb") as f:
            f.write(b"GGUF")

    backend._convert_peft_dir_to_gguf = _convert
    out = tmp_path / "out"
    out.mkdir()
    original = tmp_path / "original.safetensors"
    original.write_text("user adapter")
    try:
        link(original, out / "adapter_model.safetensors")
    except OSError as exception:  # Windows without the symlink privilege
        pytest.skip(f"{link.__name__} unavailable: {exception}")

    ok, message, _ = backend.export_lora_adapter(str(out), gguf = True)

    assert ok, message
    assert original.read_text() == "user adapter"
    assert (out / "adapter_model.safetensors").read_text() == "peft"
    assert (out / "model-lora-q8_0.gguf").read_bytes() == b"GGUF"


def test_outdated_zoo_hard_error(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, True, tmp_path)

    def _old_zoo_saver(path, adapter_config = None):  # no adapter_format kwarg
        raise AssertionError("an outdated saver must not be invoked")

    backend.current_model.save_lora_adapters = _old_zoo_saver
    ok, message, _ = backend.export_lora_adapter(
        str(tmp_path / "dst"),
        adapter_format = "peft",
    )
    assert not ok and "unsloth-zoo" in message

    def _modern_saver_with_internal_bug(
        path,
        adapter_config = None,
        adapter_format = "mlx",
    ):
        raise TypeError("scale must be a float")

    backend.current_model.save_lora_adapters = _modern_saver_with_internal_bug
    ok, message, _ = backend.export_lora_adapter(
        str(tmp_path / "dst2"),
        adapter_format = "peft",
    )
    assert not ok and "unsloth-zoo" not in message and "scale" in message


@pytest.mark.parametrize(
    "cfg,fs_attr,reason",
    [
        ({"alpha_pattern": {"^q_proj": 32}}, None, "alpha"),
        ({"use_rslora": True, "rank_pattern": {"^q_proj": 4}}, None, "rsLoRA"),
        ({"use_dora": True}, None, "DoRA"),
        ({"modules_to_save": ["lm_head"]}, None, "full-module state"),
        ({}, {"model.embed_tokens": "embedding_auto"}, "full-module state"),
        ({"target_parameters": ["experts.gate_up_proj"]}, None, "expert"),
    ],
)
def test_gguf_rejects(monkeypatch, tmp_path, cfg, fs_attr, reason):
    backend = _backend(monkeypatch, True, tmp_path)
    backend.current_model._unsloth_full_state_modules = fs_attr
    (tmp_path / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(RuntimeError, match = reason):
        backend._convert_peft_dir_to_gguf(str(tmp_path), "q8_0", None)


def _converter_harness(monkeypatch, tmp_path, with_converter):
    import importlib.util
    import subprocess
    import sys
    import types

    from core._lora_gguf_converter import LORA_CONVERTER_RUNNER

    llama = tmp_path / "home" / "llama.cpp"
    llama.mkdir(parents = True)
    if with_converter:
        (llama / "gguf-py").mkdir()
        (llama / "convert_lora_to_gguf.py").write_text("")
    zoo = types.ModuleType("unsloth_zoo")
    zoo.llama_cpp = types.SimpleNamespace(
        LLAMA_CPP_DEFAULT_DIR = str(llama),
        _resolve_converter_revision = lambda d: ("unslothai/llama.cpp", "b9000-mix-abc"),
    )
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.llama_cpp", zoo.llama_cpp)
    calls = []

    def _run(
        cmd,
        env = None,
        **kwargs,
    ):
        assert cmd[1:3] == ["-c", LORA_CONVERTER_RUNNER]
        cmd = [cmd[0], *cmd[3:]]
        calls.append((cmd, env))
        with open(cmd[cmd.index("--outfile") + 1], "wb") as f:
            f.write(b"GGUF")
        return types.SimpleNamespace(returncode = 0, stdout = "", stderr = "")

    monkeypatch.setattr(subprocess, "run", _run)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "torch" else real_find_spec(name, *a),
    )
    backend = _backend(monkeypatch, True, tmp_path)
    backend.current_model._unsloth_full_state_modules = None
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "o/m"}))
    return backend, str(adapter), calls


def test_gguf_converter_log_names_the_layers_left_out(monkeypatch, tmp_path):
    from core.export import export as export_module

    backend, adapter, _calls = _converter_harness(monkeypatch, tmp_path, True)
    said, warnings = "Unsloth: Warning: 4 of the 8 trained layers", []

    def _run(cmd, **kwargs):
        with open(cmd[cmd.index("--outfile") + 1], "wb") as f:
            f.write(b"GGUF")
        return SimpleNamespace(returncode = 0, stdout = f"INFO:x\n{said}\n", stderr = "")

    monkeypatch.setattr(subprocess, "run", _run)
    monkeypatch.setattr(export_module.logger, "warning", warnings.append)
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert warnings == [said]


def test_gguf_converter_refusal_is_shown_without_the_log(monkeypatch, tmp_path):
    backend, adapter, _calls = _converter_harness(monkeypatch, tmp_path, True)
    refusal = "This LoRA trained only the vision / audio layers, and more."
    failed = SimpleNamespace(
        returncode = 1, stdout = "", stderr = f"INFO:exported to x.gguf\nRuntimeError: {refusal}\n"
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: failed)
    with pytest.raises(RuntimeError) as error:
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert str(error.value) == refusal
    failed.stderr = "INFO:x\nValueError: Can not map tensor\n"
    with pytest.raises(RuntimeError, match = r"failed \(exit 1\): INFO:x\nValueError: Can not map"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)


def test_gguf_converter_rejects_missing_outfile(monkeypatch, tmp_path):
    backend, adapter, _calls = _converter_harness(monkeypatch, tmp_path, True)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode = 0, stdout = ""),
    )
    with pytest.raises(RuntimeError, match = "conversion reported success but wrote no .gguf"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)


@pytest.mark.parametrize("token,expect", [(False, None), ("hf_x", "hf_x")])
def test_gguf_converter_token_env(monkeypatch, tmp_path, token, expect):
    monkeypatch.setenv("HF_TOKEN", "host-token")
    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, True)
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", token)
    env = calls[-1][1]
    assert env.get("HF_TOKEN") == expect
    assert env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == ("1" if token is False else "0")


def _fork_source_tarball(tag, members = None):
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj = buf, mode = "w:gz") as tar:
        for name, data in members or [
            (f"llama.cpp-{tag}/convert_lora_to_gguf.py", b"import sys\n"),
            (f"llama.cpp-{tag}/gguf-py/gguf/__init__.py", b""),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _serve_fork_release(
    monkeypatch,
    tag,
    tarball,
    sha = None,
    releases = (),
):
    """Fake GitHub: the fork release's sha256 json + source asset, and the release listing."""
    import hashlib
    import io

    from utils import llama_cpp_source

    sha = sha or hashlib.sha256(tarball).hexdigest()
    checksums = {
        "release_tag": tag,
        "upstream_tag": tag.split("-mix-")[0],
        "artifacts": {
            f"llama.cpp-source-{tag}.tar.gz": {"sha256": sha, "repo": "unslothai/llama.cpp"}
        },
    }
    urls = []

    def _open(url, timeout = 60):
        urls.append(url)
        assert "ggml-org" not in url
        if url.endswith("/llama-prebuilt-sha256.json"):
            return io.BytesIO(json.dumps(checksums).encode())
        if url.endswith(f"/llama.cpp-source-{tag}.tar.gz"):
            return io.BytesIO(tarball)
        if "/releases?" in url:
            return io.BytesIO(json.dumps(list(releases)).encode())
        raise AssertionError(url)

    monkeypatch.setattr(llama_cpp_source, "_open", _open)
    return urls


def test_gguf_converter_downloaded_from_fork_release_without_git(monkeypatch, tmp_path):
    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    tag = "b9000-mix-abc"
    urls = _serve_fork_release(monkeypatch, tag, _fork_source_tarball(tag))
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert not any(c[0][0] == "git" for c in calls)
    assert urls == [
        f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/llama-prebuilt-sha256.json",
        f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/llama.cpp-source-{tag}.tar.gz",
    ]
    source = tmp_path / "home" / f"llama.cpp-source-{tag}"
    assert [c[0][1] for c in calls] == [str(source / "convert_lora_to_gguf.py")]
    assert sorted(p.name for p in (tmp_path / "home").iterdir()) == [
        "llama.cpp",
        f"llama.cpp-source-{tag}",
    ]
    # Cached: a second export makes no request.
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert len(urls) == 2


def test_gguf_converter_maps_upstream_tag_to_fork_release(monkeypatch, tmp_path):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    sys.modules["unsloth_zoo.llama_cpp"]._resolve_converter_revision = lambda d: (
        "ggml-org/llama.cpp",
        "b9000",
    )
    tag = "b9000-mix-def"
    urls = _serve_fork_release(
        monkeypatch,
        tag,
        _fork_source_tarball(tag),
        releases = [
            {"tag_name": "b9001-mix-aaa", "draft": False},
            {"tag_name": "b9000-mix-zzz", "draft": True},
            {"tag_name": tag, "draft": False},
        ],
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )
    assert any("/releases?" in u for u in urls)
    # Offline later: the fork tree fetched for that upstream tag is reused.
    sys.modules["unsloth_zoo.llama_cpp"]._converter_network_allowed = lambda: False
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )


def test_gguf_converter_rejects_checksum_mismatch(monkeypatch, tmp_path):
    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    tag = "b9000-mix-abc"
    _serve_fork_release(monkeypatch, tag, _fork_source_tarball(tag), sha = "0" * 64)
    with pytest.raises(RuntimeError, match = "sha256 mismatch"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls == []
    assert sorted(p.name for p in (tmp_path / "home").iterdir()) == ["llama.cpp"]


@pytest.mark.parametrize(
    "name",
    ["../evil.py", "/abs/evil.py", "llama.cpp-x/../../evil.py"],
)
def test_gguf_converter_refuses_path_traversal(monkeypatch, tmp_path, name):
    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    tag = "b9000-mix-abc"
    tarball = _fork_source_tarball(
        tag, [(f"llama.cpp-{tag}/convert_lora_to_gguf.py", b"x"), (name, b"x")]
    )
    _serve_fork_release(monkeypatch, tag, tarball)
    with pytest.raises(RuntimeError, match = "unsafe path"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls == []
    assert not (tmp_path / "evil.py").exists() and not (tmp_path / "home" / "evil.py").exists()


def test_parse_adapter_features(tmp_path):
    def _dir(cfg):
        d = tmp_path / f"a{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps(cfg))
        return str(d)

    assert parse_adapter_features(str(tmp_path)) is None
    base = parse_adapter_features(_dir({"r": 8}))
    assert base == {
        "dora": False,
        "full_state": None,
        "moe_target_parameters": False,
        "non_uniform": False,
    }
    assert parse_adapter_features(_dir({"fine_tune_type": "lora"}))["full_state"] is None
    np = pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.numpy").save_file

    d_mlx = _dir({"fine_tune_type": "lora"})
    save_file(
        {"model.layers.0.self_attn.q_proj.lora_a": np.zeros((2, 2), dtype = "float32")},
        os.path.join(d_mlx, "adapters.safetensors"),
    )
    assert parse_adapter_features(d_mlx)["full_state"] is False
    save_file(
        {
            "model.layers.0.self_attn.q_proj.lora_a": np.zeros((2, 2), dtype = "float32"),
            "lm_head.bias": np.zeros((2,), dtype = "float32"),
        },
        os.path.join(d_mlx, "adapters.safetensors"),
    )
    assert parse_adapter_features(d_mlx)["full_state"] is True
    assert parse_adapter_features(_dir({"use_dora": True}))["dora"] is True
    assert parse_adapter_features(_dir({"fine_tune_type": "dora"}))["dora"] is True
    assert parse_adapter_features(_dir({"modules_to_save": ["lm_head"]}))["full_state"] is True
    assert (
        parse_adapter_features(_dir({"full_state_modules": {"lm_head": "modules_to_save"}}))[
            "full_state"
        ]
        is True
    )
    assert (
        parse_adapter_features(_dir({"target_parameters": ["experts.g"]}))["moe_target_parameters"]
        is True
    )
    assert parse_adapter_features(_dir({"rank_pattern": {"q": 4}}))["non_uniform"] is True
    assert (
        parse_adapter_features(_dir({"unsloth_mlx_lora_module_scales": {"q": 2.0}}))["non_uniform"]
        is True
    )


def test_local_dir_never_format_mixed(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, True, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "adapter_model.safetensors").write_bytes(b"x")
    ok, message, _ = backend.export_lora_adapter(str(out))
    assert not ok and "mix" in message
    backend.current_model.save_lora_adapters.assert_not_called()
    (out / "adapter_model.safetensors").unlink()
    (out / "named").mkdir()
    (out / "named" / "adapter_model.safetensors").write_bytes(b"x")
    ok, message, _ = backend.export_lora_adapter(str(out))
    assert not ok and "mix" in message
    (out / "named" / "adapter_model.safetensors").unlink()
    (out / "adapter_model.bin").write_bytes(b"x")
    ok, message, _ = backend.export_lora_adapter(str(out))
    assert not ok and "mix" in message


def test_gguf_converter_offline_refuses_download(monkeypatch, tmp_path):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    sys.modules["unsloth_zoo.llama_cpp"]._converter_network_allowed = lambda: False
    with pytest.raises(RuntimeError, match = "offline"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls == []


def test_gguf_converter_honors_scripts_dir(monkeypatch, tmp_path):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", str(pinned))
    sys.modules["unsloth_zoo.llama_cpp"]._resolve_converter_revision = None
    with pytest.raises(RuntimeError, match = "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    (pinned / "convert_lora_to_gguf.py").write_text("")
    (pinned / "gguf-py").mkdir()
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert [c[0][1] for c in calls] == [str(pinned / "convert_lora_to_gguf.py")]


def test_gguf_converter_patches_granite_layer_types_first(monkeypatch, tmp_path):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, True)
    patched = []
    sys.modules["unsloth_zoo.llama_cpp"]._patch_granite_layer_types = lambda folder: patched.append(
        (folder, len(calls))
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert patched == [(str(tmp_path / "home" / "llama.cpp"), 0)]
    assert len(calls) == 1


def test_gguf_converter_uses_loaded_snapshot(monkeypatch, tmp_path):
    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, True)
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    backend.current_model._config_src_path = None
    backend.current_model._src_path = str(snap)
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    cmd = calls[-1][0]
    assert cmd[cmd.index("--base") + 1] == str(snap) and "--base-model-id" not in cmd


def _fake_github(monkeypatch, routes):
    """routes: url suffix or substring -> bytes/obj (served) or Exception (raised)."""
    import io
    import urllib.error

    from utils import llama_cpp_source

    urls = []

    def _open(url, timeout = 60):
        urls.append(url)
        assert "ggml-org" not in url
        for key, value in routes.items():
            if url.endswith(key) or key in url:
                if value is None:
                    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                data = value if isinstance(value, bytes) else json.dumps(value).encode()
                return io.BytesIO(data)
        raise AssertionError(url)

    monkeypatch.setattr(llama_cpp_source, "_open", _open)
    return urls


def test_gguf_converter_reads_exact_commit_source_archive(monkeypatch, tmp_path):
    import hashlib

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    tag, commit = "b9000-mix-abc", "a" * 40
    tarball = _fork_source_tarball(tag)
    asset = f"llama.cpp-source-commit-{commit}.tar.gz"
    _fake_github(
        monkeypatch,
        {
            "/llama-prebuilt-sha256.json": {
                "release_tag": tag,
                "source_commit": commit,
                "artifacts": {asset: {"sha256": hashlib.sha256(tarball).hexdigest()}},
            },
            f"/{asset}": tarball,
        },
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )


def test_gguf_converter_bare_fork_tag_maps_to_mix_release_across_pages(monkeypatch, tmp_path):
    import hashlib
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    sys.modules["unsloth_zoo.llama_cpp"]._resolve_converter_revision = lambda d: (
        "unslothai/llama.cpp",
        "b9000",
    )
    tag = "b9000-mix-def"
    tarball = _fork_source_tarball(tag)
    urls = _fake_github(
        monkeypatch,
        {
            "/download/b9000/llama-prebuilt-sha256.json": None,
            f"/download/{tag}/llama-prebuilt-sha256.json": {
                "release_tag": tag,
                "artifacts": {
                    f"llama.cpp-source-{tag}.tar.gz": {
                        "sha256": hashlib.sha256(tarball).hexdigest()
                    }
                },
            },
            f"/llama.cpp-source-{tag}.tar.gz": tarball,
            "&page=1": [{"tag_name": f"b{9100 + i}-mix-x", "draft": False} for i in range(100)],
            "&page=2": [{"tag_name": tag, "draft": False}],
        },
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )
    assert any("&page=2" in u for u in urls)


@pytest.mark.parametrize(
    "revision,legacy",
    [
        (("unslothai/llama.cpp", "b9000-mix-abc"), "llama.cpp-source-b9000"),
        ((None, None), "llama.cpp-source"),
    ],
)
def test_gguf_converter_reuses_tree_from_previous_exporter_offline(
    monkeypatch, tmp_path, revision, legacy
):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    zoo = sys.modules["unsloth_zoo.llama_cpp"]
    zoo._resolve_converter_revision = lambda d: revision
    zoo._converter_network_allowed = lambda: False
    old = tmp_path / "home" / legacy
    (old / "gguf-py").mkdir(parents = True)
    (old / "convert_lora_to_gguf.py").write_text("")
    _fake_github(monkeypatch, {})
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(old / "convert_lora_to_gguf.py")


def test_gguf_converter_lookup_failure_keeps_the_revision(monkeypatch, tmp_path):
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    sys.modules["unsloth_zoo.llama_cpp"]._resolve_converter_revision = lambda d: (
        "ggml-org/llama.cpp",
        "b9000",
    )
    urls = _fake_github(monkeypatch, {"/releases?": None})
    with pytest.raises(RuntimeError, match = "converter sources"):
        backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert not any("/latest/" in u for u in urls)
    assert calls == []


def test_gguf_converter_skips_prerelease_when_mapping_upstream_tag(monkeypatch):
    from utils import llama_cpp_source
    _fake_github(
        monkeypatch,
        {
            "&page=1": [
                {"tag_name": "b9000-mix-pre", "draft": False, "prerelease": True},
                {"tag_name": "b9000-mix-rel", "draft": False, "prerelease": False},
            ]
        },
    )
    assert llama_cpp_source._matching_fork_tag("b9000") == "b9000-mix-rel"


def test_gguf_converter_takes_the_newest_release_of_a_build_by_date(monkeypatch):
    from utils import llama_cpp_source

    def release(tag, published_at):
        return {
            "tag_name": tag,
            "draft": False,
            "prerelease": False,
            "published_at": published_at,
        }

    urls = _fake_github(
        monkeypatch,
        {
            "&page=1": [
                *(release(f"b{13300 - i}-mix-x", "2026-12-20T00:00:00Z") for i in range(99)),
                release("b13171-mix-ed41b12", "2026-12-19T03:07:07Z"),
            ],
            "&page=2": [
                release("b13171-mix-036ab38", "2026-12-19T10:21:24Z"),
                release("b13171-mix-8dc11a8", "2026-12-18T12:33:00Z"),
                release("b13146-mix-b2e591c", "2026-12-11T11:24:58Z"),
            ],
        },
    )
    assert llama_cpp_source._matching_fork_tag("b13171") == "b13171-mix-036ab38"
    assert len(urls) == 2


def test_gguf_converter_keeps_the_found_release_when_the_next_page_fails(monkeypatch):
    from utils import llama_cpp_source

    def fetch(first_page):
        def fetch_json(url):
            if url.endswith("&page=1"):
                return first_page
            raise OSError("HTTP Error 403: rate limit exceeded")

        return fetch_json

    others = [{"tag_name": f"b{13300 - i}-mix-x"} for i in range(99)]
    found = {"tag_name": "b13171-mix-036ab38", "published_at": "2026-12-19T10:21:24Z"}
    monkeypatch.setattr(llama_cpp_source, "_fetch_json", fetch([*others, found]))
    assert llama_cpp_source._matching_fork_tag("b13171") == "b13171-mix-036ab38"

    monkeypatch.setattr(
        llama_cpp_source, "_fetch_json", fetch([*others, {"tag_name": "b13180-mix-x"}])
    )
    with pytest.raises(OSError):
        llama_cpp_source._matching_fork_tag("b13171")


def test_gguf_converter_offline_without_revision_reuses_newest_fork_tree(monkeypatch, tmp_path):
    import os
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    zoo = sys.modules["unsloth_zoo.llama_cpp"]
    zoo._resolve_converter_revision = lambda d: (None, None)
    zoo._converter_network_allowed = lambda: False
    trees = []
    for i, tag in enumerate(["b8000-mix-old", "b9000-mix-new"]):
        tree = tmp_path / "home" / f"llama.cpp-source-{tag}"
        (tree / "gguf-py").mkdir(parents = True)
        (tree / "convert_lora_to_gguf.py").write_text("")
        os.utime(tree, (1000 + i, 1000 + i))
        trees.append(tree)
    _fake_github(monkeypatch, {})
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(trees[-1] / "convert_lora_to_gguf.py")


def test_gguf_converter_reads_legacy_upstream_named_source_archive(monkeypatch, tmp_path):
    import hashlib

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    tag = "b9000-mix-abc"
    tarball = _fork_source_tarball(tag)
    asset = "llama.cpp-source-b9000.tar.gz"
    _fake_github(
        monkeypatch,
        {
            "/llama-prebuilt-sha256.json": {
                "release_tag": tag,
                "upstream_tag": "b9000",
                "artifacts": {asset: {"sha256": hashlib.sha256(tarball).hexdigest()}},
            },
            f"/{asset}": tarball,
        },
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )


def test_gguf_converter_online_bare_tag_ignores_an_unrelated_mix_cache(monkeypatch, tmp_path):
    import hashlib
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, False)
    sys.modules["unsloth_zoo.llama_cpp"]._resolve_converter_revision = lambda d: (
        "ggml-org/llama.cpp",
        "b9000",
    )
    stale = tmp_path / "home" / "llama.cpp-source-b9000-mix-pre"
    (stale / "gguf-py").mkdir(parents = True)
    (stale / "convert_lora_to_gguf.py").write_text("")
    tag = "b9000-mix-rel"
    tarball = _fork_source_tarball(tag)
    _fake_github(
        monkeypatch,
        {
            "&page=1": [{"tag_name": tag, "draft": False}],
            f"/download/{tag}/llama-prebuilt-sha256.json": {
                "release_tag": tag,
                "artifacts": {
                    f"llama.cpp-source-{tag}.tar.gz": {
                        "sha256": hashlib.sha256(tarball).hexdigest()
                    }
                },
            },
            f"/llama.cpp-source-{tag}.tar.gz": tarball,
        },
    )
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert calls[-1][0][1] == str(
        tmp_path / "home" / f"llama.cpp-source-{tag}" / "convert_lora_to_gguf.py"
    )


def test_source_artifact_accepts_abbreviated_commit():
    from utils import llama_cpp_source
    name, digest = llama_cpp_source.source_artifact(
        {
            "source_commit": "abc1234",
            "artifacts": {"llama.cpp-source-commit-abc1234.tar.gz": {"sha256": "a" * 64}},
        },
        "b9000-mix-abc",
    )
    assert name == "llama.cpp-source-commit-abc1234.tar.gz"


def test_safe_extract_without_data_filter_drops_links(monkeypatch, tmp_path):
    import io
    import tarfile

    from utils import llama_cpp_source

    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        link = tarfile.TarInfo("root/a")
        link.type = tarfile.SYMTYPE
        link.linkname = "."
        tar.addfile(link)
        data = b"x"
        info = tarfile.TarInfo("root/convert_lora_to_gguf.py")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    monkeypatch.delattr(tarfile, "data_filter", raising = False)
    out = tmp_path / "out"
    out.mkdir()
    llama_cpp_source.safe_extract_tar(archive, out)
    assert (out / "root" / "convert_lora_to_gguf.py").is_file()
    assert not (out / "root" / "a").exists() and not (out / "root" / "a").is_symlink()


def _new_model_harness(monkeypatch, tmp_path, answer):
    """An installed converter, a base model it may not know, and unsloth_zoo's _newer_converter_for."""
    import sys

    backend, adapter, calls = _converter_harness(monkeypatch, tmp_path, True)
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "config.json").write_text('{"architectures": ["BrandNewForCausalLM"]}')
    backend.current_model._config_src_path = None
    backend.current_model._src_path = str(snap)
    zoo, asked = sys.modules["unsloth_zoo.llama_cpp"], []

    def newer(architecture, converter_location):
        asked.append((architecture, converter_location))
        return answer

    zoo._newer_converter_for = newer
    return backend, adapter, calls, zoo, asked


def test_gguf_converter_newer_than_the_install_for_a_new_base_model(monkeypatch, tmp_path):
    stage = tmp_path / "cache" / "b9999"
    (stage / "gguf-py").mkdir(parents = True)
    (stage / "convert_lora_to_gguf.py").write_text("")
    answer = (str(stage / "unsloth_convert_hf_to_gguf.py"), {"BrandNewForCausalLM"}, set())
    backend, adapter, calls, zoo, asked = _new_model_harness(monkeypatch, tmp_path, answer)
    patched = []
    zoo._patch_granite_layer_types = patched.append
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    llama = tmp_path / "home" / "llama.cpp"
    assert asked == [("BrandNewForCausalLM", str(llama / "convert_hf_to_gguf.py"))]
    assert [c[0][1] for c in calls] == [str(stage / "convert_lora_to_gguf.py")]
    assert patched == [str(stage)]
    assert sorted(os.listdir(llama)) == ["convert_lora_to_gguf.py", "gguf-py"]


@pytest.mark.parametrize(
    "case", ["pinned-or-offline-or-known", "older-unsloth_zoo", "no-auto-install"]
)
def test_gguf_converter_keeps_the_installed_one(monkeypatch, tmp_path, case):
    backend, adapter, calls, zoo, asked = _new_model_harness(monkeypatch, tmp_path, None)
    if case == "older-unsloth_zoo":
        del zoo._newer_converter_for
    if case == "no-auto-install":
        zoo._auto_install_enabled = lambda: False
    backend._convert_peft_dir_to_gguf(adapter, "q8_0", None)
    assert [c[0][1] for c in calls] == [
        str(tmp_path / "home" / "llama.cpp" / "convert_lora_to_gguf.py")
    ]
    assert len(asked) == (case == "pinned-or-offline-or-known")
