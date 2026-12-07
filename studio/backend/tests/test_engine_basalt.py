# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Basalt: the pinned archive, the Blackwell gate, pack choice and headers, and its launch command."""

import hashlib
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from core.inference import engine_basalt, engine_install, engine_specs
from core.inference.engine_basalt import CUDA_WHEELS, HEADER_BYTES, choose_pack, pack_sections
from core.inference.engine_specs import Launch, model_format

BASALT = engine_specs.SERVER_ENGINES["basalt"]

# jesdga/Qwen3.8-Flash-Next-Basalt, as the Hub lists it.
FLASH_NEXT = {
    "Qwen3.8-FN-NVFP4-DQ6_K.basalt": 131681979197,
    "Qwen3.8-FN-NVFP4-DQ8.basalt": 132367747589,
    "Qwen3.8-FN-Q8_0.basalt": 192197543485,
    "Qwen3.8-FN-UD-IQ1_M.basalt": 72032776054,
    "Qwen3.8-FN-UD-IQ2_XS.basalt": 79859347594,
    "Qwen3.8-FN-UD-Q4_K_XL.basalt": 115307561176,
    "README.md": 6803,
}


def _pack(sections = ("meta", "tokenizer/vocab.json"), version = 2, magic = b"BASALTMF") -> bytes:
    """The first 64 KiB of a pack holding ``sections``."""
    header = engine_basalt._HEADER.pack(magic, version, len(sections), 0, b"\0" * 40)
    entries = b"".join(
        engine_basalt._ENTRY.pack(name.encode(), 0, 0, b"\0" * 32, b"\0" * 16) for name in sections
    )
    return (header + entries).ljust(HEADER_BYTES, b"\0")


def _host(monkeypatch, system = "Linux", machine = "x86_64"):
    monkeypatch.setattr(engine_specs.platform, "system", lambda: system)
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: machine)


def test_the_section_table_is_read_from_the_first_64_kib():
    assert pack_sections(_pack(("meta", "vision/mmproj"))) == {"meta", "vision/mmproj"}
    with pytest.raises(ValueError, match = "basalt_v1_to_v2.py"):
        pack_sections(_pack(version = 1))
    with pytest.raises(ValueError, match = "needs a newer Basalt"):
        pack_sections(_pack(version = 3))
    with pytest.raises(ValueError, match = "not a Basalt pack"):
        pack_sections(_pack(magic = b"GGUF\0\0\0\0"))
    with pytest.raises(ValueError, match = "too short"):
        pack_sections(b"BASALTMF")
    damaged = bytearray(_pack())
    damaged[12:16] = (600).to_bytes(4, "little")
    with pytest.raises(ValueError, match = "damaged"):
        pack_sections(bytes(damaged))


def test_a_pack_is_chosen_by_variant_else_basalts_own_nvfp4_build():
    assert choose_pack(FLASH_NEXT) == "Qwen3.8-FN-NVFP4-DQ6_K.basalt"
    assert choose_pack(FLASH_NEXT, "UD-Q4_K_XL") == "Qwen3.8-FN-UD-Q4_K_XL.basalt"
    assert choose_pack(FLASH_NEXT, " q4_k_xl ") == "Qwen3.8-FN-UD-Q4_K_XL.basalt"
    assert choose_pack(FLASH_NEXT, "Qwen3.8-FN-Q8_0.basalt") == "Qwen3.8-FN-Q8_0.basalt"
    assert choose_pack(FLASH_NEXT, "nvfp4-dq8") == "Qwen3.8-FN-NVFP4-DQ8.basalt"
    with pytest.raises(ValueError, match = r"'IQ4_XS' is not one of .*Qwen3\.8-FN-UD-IQ1_M"):
        choose_pack(FLASH_NEXT, "IQ4_XS")
    with pytest.raises(ValueError, match = "matches several"):
        choose_pack({"a-Q4_K_M.basalt": 1, "b-Q4_K_M.basalt": 1}, "Q4_K_M")
    assert choose_pack({"Qwen4-35B-A3B-NVFP4.basalt": 1}) == "Qwen4-35B-A3B-NVFP4.basalt"
    with pytest.raises(ValueError, match = "No Basalt pack"):
        choose_pack({"README.md": 1})


def test_without_an_nvfp4_build_the_pick_follows_unslothss_gguf_ranking():
    from hub.utils.gguf import pick_best_gguf

    packs = {"m-Q8_0.basalt": 3, "m-UD-Q4_K_XL.basalt": 2, "m-UD-IQ1_M.basalt": 1}
    best = pick_best_gguf([name.replace(".basalt", ".gguf") for name in packs])
    assert best and choose_pack(packs) == best.replace(".gguf", ".basalt")


@pytest.mark.parametrize(
    "rows, ok",
    [
        ([("580.95.05", " 12.0")], True),
        ([("590.10", " 12.1")], True),
        ([("580.95", " 8.9"), ("580.95", " 12.0")], True),
        ([("580.95", " 8.9")], False),
        ([("580.95", " 10.0")], False),
        ([("575.64", " 12.0")], False),
    ],
)
def test_basalt_needs_a_blackwell_gpu_and_driver_580(monkeypatch, rows, ok):
    _host(monkeypatch)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *args, **kwargs: rows)

    reason = engine_install.support_reason("basalt")

    assert (reason is None) is ok
    if not ok:
        assert "Blackwell" in reason and "driver 580" in reason


def test_other_server_engines_keep_accepting_any_nvidia_gpu(monkeypatch):
    _host(monkeypatch)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *a, **k: [("580.95", "8.6")])

    assert engine_install.support_reason("tabbyapi") is None
    assert "Blackwell" in engine_install.support_reason("basalt")


@pytest.mark.parametrize(
    "system, machine, ok",
    [
        ("Linux", "x86_64", True),
        ("Linux", "aarch64", True),
        ("Windows", "AMD64", True),
        ("Windows", "ARM64", False),
        ("Darwin", "arm64", False),
    ],
)
def test_basalt_is_offered_where_a_release_archive_exists(monkeypatch, system, machine, ok):
    _host(monkeypatch, system, machine)

    assert (BASALT.support_reason("cuda") is None) is ok
    if ok:
        assert "Blackwell" in BASALT.support_reason("rocm")


@pytest.mark.parametrize(
    "system, machine, archive",
    [
        ("Linux", "x86_64", "basalt-v0.7.1-linux-x64.tar.gz"),
        ("Linux", "aarch64", "basalt-v0.7.1-linux-arm64.tar.gz"),
        ("Windows", "AMD64", "basalt-v0.7.1-windows-x64.zip"),
    ],
)
def test_install_fetches_the_pinned_archive_then_builds_its_server_env(
    monkeypatch, tmp_path, system, machine, archive
):
    _host(monkeypatch, system, machine)
    monkeypatch.setattr(engine_install, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(engine_install, "package_link_mode", lambda path: "copy")
    calls = []

    BASALT.install(tmp_path, lambda argv, cwd = None, env = None: calls.append(argv), lambda *_: None)

    root = tmp_path / "basalt"
    windows = system == "Windows"
    python = root / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
    fetch, venv, pip, check = calls
    assert fetch[:3] == [sys.executable, "-I", "-c"]
    assert fetch[4] == f"https://github.com/jesdga95/basalt/releases/download/v0.7.1/{archive}"
    assert fetch[5] == engine_basalt._ARCHIVE_SHA256[archive] and fetch[6] == tmp_path
    assert venv == ["uv", "venv", "--python", "3.12", root / ".venv"]
    assert pip[pip.index("--python") + 1] == python
    assert pip[pip.index("-r") + 1] == root / "requirements.txt"
    assert tuple(pip[-len(CUDA_WHEELS) :]) == CUDA_WHEELS
    assert check == [root / "bin" / ("basalt.exe" if windows else "basalt"), "--version"]


def _run_fetch(source: Path, digest: str, target: Path):
    target.mkdir()
    return subprocess.run(
        [sys.executable, "-I", "-c", engine_basalt._FETCH, source.as_uri(), digest, str(target)],
        capture_output = True,
        text = True,
        timeout = 60,
    )


def _tarball(path: Path, files: dict) -> Path:
    with tarfile.open(path, "w:gz") as bundle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            bundle.addfile(info, io.BytesIO(data))
    return path


def test_the_fetch_script_unpacks_a_verified_archive_as_basalt(tmp_path):
    source = _tarball(
        tmp_path / "basalt-v0.7.1-linux-x64.tar.gz",
        {"basalt-v0.7.1-linux-x64/bin/basalt": b"#!/bin/sh\n", "basalt-v0.7.1-linux-x64/requirements.txt": b""},
    )
    target = tmp_path / "env"

    result = _run_fetch(source, hashlib.sha256(source.read_bytes()).hexdigest(), target)

    assert result.returncode == 0, result.stderr
    assert (target / "basalt" / "bin" / "basalt").is_file()
    assert (target / "basalt" / "requirements.txt").is_file()
    assert sorted(p.name for p in target.iterdir()) == ["basalt"]
    if os.name == "posix":
        assert os.access(target / "basalt" / "bin" / "basalt", os.X_OK)


def test_the_fetch_script_refuses_an_archive_that_is_not_the_pinned_one(tmp_path):
    source = _tarball(tmp_path / "basalt.tar.gz", {"basalt/bin/basalt": b"x"})
    target = tmp_path / "env"

    result = _run_fetch(source, "0" * 64, target)

    assert result.returncode != 0 and "pinned checksum" in result.stderr
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    "name, ok",
    [("basalt-v0.7.1-windows-x64/bin/basalt.exe", True), ("../evil.exe", False), ("C:/evil.exe", False)],
)
def test_the_fetch_script_refuses_a_zip_that_escapes_its_folder(tmp_path, name, ok):
    source = tmp_path / "basalt-v0.7.1-windows-x64.zip"
    with zipfile.ZipFile(source, "w") as bundle:
        bundle.writestr(name, b"MZ")
    target = tmp_path / "env"

    result = _run_fetch(source, hashlib.sha256(source.read_bytes()).hexdigest(), target)

    assert (result.returncode == 0) is ok, result.stderr
    if ok:
        assert (target / "basalt" / "bin" / "basalt.exe").is_file()
    else:
        assert "unsafe path" in result.stderr and not (tmp_path / "evil.exe").exists()


def _launch(tmp_path, **overrides):
    (tmp_path / "work").mkdir()
    fields = dict(
        env_path = tmp_path / "env",
        model_path = str(tmp_path / "models"),
        served_name = "jesdga/Qwen4-35B-A3B-Basalt",
        port = 40123,
        key = "studio-secret",
        context = 65536,
        gpu_ids = [0, 1],
        workdir = tmp_path / "work",
        options = {"model_file": "Qwen4-35B-A3B-NVFP4.basalt", "is_vision": True},
    )
    return Launch(**{**fields, **overrides})


def test_the_launch_keeps_the_key_in_a_private_file_and_names_the_pack(monkeypatch, tmp_path):
    _host(monkeypatch)
    (tmp_path / "models").mkdir()
    launch = _launch(tmp_path)

    command = BASALT.command(launch)

    argv = [str(part) for part in command.argv]
    assert "studio-secret" not in " ".join(argv) and command.cwd == str(launch.workdir)
    key_file = Path(argv[argv.index("--api-key-file") + 1])
    assert key_file.parent == launch.workdir
    assert key_file.read_text(encoding = "utf-8") == "studio-secret\n"
    if os.name == "posix":
        assert key_file.stat().st_mode & 0o777 == 0o600
    assert argv[0] == str(launch.env_path / "basalt" / "bin" / "basalt") and argv[1] == "serve"
    flag = lambda name: argv[argv.index(name) + 1]
    assert flag("--model") == str(tmp_path / "models" / "Qwen4-35B-A3B-NVFP4.basalt")
    assert flag("--alias") == "jesdga/Qwen4-35B-A3B-Basalt"
    assert (flag("--host"), flag("--port"), flag("--max-context")) == ("127.0.0.1", "40123", "65536")
    assert (flag("--gpu"), flag("--gpu-mode"), flag("--vision")) == ("0,1", "peer", "dynamic")


def test_one_gpu_and_a_text_only_pack_add_no_gpu_mode_or_vision(monkeypatch, tmp_path):
    _host(monkeypatch, "Windows", "AMD64")
    pack = tmp_path / "ERNIE-5.5-Flash.basalt"
    launch = _launch(tmp_path, model_path = str(pack), gpu_ids = [0], options = {"model_file": pack.name})

    argv = [str(part) for part in BASALT.command(launch).argv]

    assert argv[0].endswith("basalt.exe") and argv[argv.index("--model") + 1] == str(pack)
    assert argv[argv.index("--gpu") + 1] == "0"
    assert "--gpu-mode" not in argv and "--vision" not in argv


@pytest.mark.parametrize(
    "system, variable, folder, libraries",
    [
        ("Linux", "LD_LIBRARY_PATH", "lib/python3.12/site-packages", ("libcudart.so.13", "libcublas.so.13")),
        ("Windows", "PATH", "Lib/site-packages", ("cudart64_13.dll", "cublas64_13.dll")),
    ],
)
def test_the_engine_finds_its_cuda_runtime_ahead_of_the_hosts(
    monkeypatch, tmp_path, system, variable, folder, libraries
):
    _host(monkeypatch, system, "x86_64" if system == "Linux" else "AMD64")
    root = tmp_path / "env" / "basalt"
    lib = root / ".venv" / folder / "nvidia" / "cu13" / ("lib" if system == "Linux" else "bin")
    lib.mkdir(parents = True)
    for name in libraries:
        (lib / name).write_bytes(b"")

    assert engine_basalt.library_environment(root, {variable: "host"}) == {
        variable: os.pathsep.join([str(lib.resolve()), "host"])
    }
    (tmp_path / "models").mkdir()
    assert BASALT.command(_launch(tmp_path)).env == {variable: str(lib.resolve())}
    assert engine_basalt.library_environment(tmp_path / "empty", {variable: "host"}) == {variable: "host"}


def test_basalt_is_ready_only_once_its_model_has_loaded():
    assert BASALT.ready({"status": "ok", "loaded": False, "service": "basalt"}, None) is False
    assert BASALT.ready({"status": "ok", "loaded": True, "service": "basalt"}, None) is True
    assert BASALT.ready({"status": "starting", "service": "basalt"}, None) is False
    assert BASALT.ready(None, None) is False


def test_basalt_counts_tokens_through_its_anthropic_endpoint():
    sent = {}

    def post(path, body):
        sent.update(path = path, body = body)
        return {"input_tokens": 9}

    count = BASALT.count_tokens(
        post, "m", {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
    )

    assert count == 9 and sent["path"] == "/v1/messages/count_tokens"
    assert sent["body"] == {"model": "m", "system": "s", "messages": [{"role": "user", "content": "u"}]}


def test_a_pack_is_recognised_as_a_file_a_folder_or_a_path(tmp_path):
    pack = tmp_path / "Gemma-4.basalt"
    pack.write_bytes(_pack())

    assert model_format(pack) == "basalt" and model_format(tmp_path) == "basalt"
    assert model_format(None, "C:/models/Gemma-4.BASALT") == "basalt"
    assert model_format(None, "jesdga/Qwen3.8-Flash-Next-Basalt") is None


def _local(path):
    return SimpleNamespace(
        is_local = True, path = str(path), identifier = str(path), is_gguf = False, is_vision = False
    )


def test_a_local_pack_is_validated_from_its_header_before_anything_unloads(tmp_path):
    from core.inference.managed_engine import validate_model

    pack = tmp_path / "Qwen4-35B-A3B-NVFP4.basalt"
    pack.write_bytes(_pack(("meta", "vision/mmproj")))

    options = validate_model(_local(pack), engine = "basalt")

    assert options["model_format"] == "basalt" and options["model_file"] == pack.name
    assert options["is_vision"] is True and options["tool_parser"] == "native"
    assert options["reasoning_parser"] == "native"
    (tmp_path / "old.basalt").write_bytes(_pack(version = 1))
    with pytest.raises(ValueError, match = "basalt_v1_to_v2"):
        validate_model(_local(tmp_path / "old.basalt"), engine = "basalt")


def test_a_folder_of_packs_takes_the_variant_and_reads_that_packs_header(tmp_path):
    from core.inference.managed_engine import validate_model

    (tmp_path / "m-NVFP4.basalt").write_bytes(_pack(("meta", "vision/mmproj")))
    (tmp_path / "m-UD-Q4_K_XL.basalt").write_bytes(_pack(("meta",)))

    assert validate_model(_local(tmp_path), engine = "basalt")["model_file"] == "m-NVFP4.basalt"
    options = validate_model(_local(tmp_path), engine = "basalt", variant = "UD-Q4_K_XL")
    assert options["model_file"] == "m-UD-Q4_K_XL.basalt" and options["is_vision"] is False


def test_basalt_refuses_a_safetensors_checkpoint_before_anything_unloads(tmp_path):
    from core.inference.managed_engine import validate_model

    (tmp_path / "config.json").write_text("{}", encoding = "utf-8")

    with pytest.raises(ValueError, match = "Basalt loads BASALT models"):
        validate_model(_local(tmp_path), engine = "basalt")


def test_a_hub_repo_of_packs_needs_no_config_json(monkeypatch):
    import huggingface_hub

    from core.inference.managed_engine import validate_model

    heads = []
    monkeypatch.setattr(
        engine_basalt, "hub_packs", lambda repo, token, sizes = True: {k: v for k, v in FLASH_NEXT.items() if k.endswith(".basalt")}
    )
    monkeypatch.setattr(
        engine_basalt,
        "hub_head",
        lambda repo, name, token: heads.append((repo, name, token)) or _pack(("vision/mmproj",)),
    )
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("config.json was fetched")
    )
    repo = "jesdga/Qwen3.8-Flash-Next-Basalt"
    config = SimpleNamespace(is_local = False, path = repo, identifier = repo, is_gguf = False, is_vision = False)

    options = validate_model(config, "hf_token", engine = "basalt")

    assert options["model_format"] == "basalt" and options["is_vision"] is True
    assert options["model_file"] == "Qwen3.8-FN-NVFP4-DQ6_K.basalt"
    assert heads == [(repo, "Qwen3.8-FN-NVFP4-DQ6_K.basalt", "hf_token")]
    options = validate_model(config, "hf_token", engine = "basalt", variant = "UD-IQ1_M")
    assert options["model_file"] == "Qwen3.8-FN-UD-IQ1_M.basalt"


_REAL_CLIENT = httpx.Client


def _mock_http(monkeypatch, handler):
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: _REAL_CLIENT(transport = httpx.MockTransport(handler), **kwargs),
    )


def test_a_hub_header_is_one_ranged_read_never_the_whole_pack(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    seen = []

    def ranged(request):
        # huggingface_hub's own session (its user-agent lookup) may share the patched client.
        if request.url.path.endswith("/m.basalt"):
            seen.append(request.headers.get("range"))
        return httpx.Response(206, content = _pack(("vision/mmproj",)))

    _mock_http(monkeypatch, ranged)
    head = engine_basalt.hub_head("org/m-Basalt", "m.basalt", False)
    assert pack_sections(head) == {"vision/mmproj"} and seen == [f"bytes=0-{HEADER_BYTES - 1}"]

    # A server that ignores Range sends the whole file: only the header is kept.
    _mock_http(monkeypatch, lambda request: httpx.Response(200, content = _pack() * 3))
    assert len(engine_basalt.hub_head("org/m-Basalt", "m.basalt", False)) == HEADER_BYTES
    _mock_http(monkeypatch, lambda request: httpx.Response(404))
    assert engine_basalt.hub_head("org/m-Basalt", "m.basalt", False) is None


def test_a_downloaded_pack_header_is_read_from_the_cache(monkeypatch, tmp_path):
    import huggingface_hub

    cached = tmp_path / "m.basalt"
    cached.write_bytes(_pack(("meta",)))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached))
    _mock_http(monkeypatch, lambda request: pytest.fail("the Hub was asked"))

    assert pack_sections(engine_basalt.hub_head("org/m-Basalt", "m.basalt", None)) == {"meta"}


def test_only_the_chosen_pack_is_downloaded_never_the_repository(monkeypatch, tmp_path):
    import huggingface_hub

    from core.inference.managed_engine import ManagedEngine

    calls = []
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("whole snapshot")
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, name, **kw: calls.append((repo, name)) or str(tmp_path / name),
    )
    engine = ManagedEngine.__new__(ManagedEngine)

    path = engine._local_snapshot("org/m-Basalt", {}, {"model_file": "m-NVFP4.basalt"})

    assert path == str(tmp_path / "m-NVFP4.basalt") and calls == [("org/m-Basalt", "m-NVFP4.basalt")]


def test_a_basalt_repo_picked_on_default_is_offered_basalt(monkeypatch, tmp_path):
    import huggingface_hub

    from routes import inference as route

    (tmp_path / "m-NVFP4.basalt").write_bytes(_pack())
    monkeypatch.setattr(engine_install, "support_reason", lambda *a, **k: None)
    expected = {"quantization": "basalt", "engines": ["basalt"], "names": {"basalt": "Basalt"}}

    assert route._managed_engine_offer_for(_local(tmp_path), None) == expected

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(OSError("404"))
    )
    monkeypatch.setattr(engine_basalt, "hub_packs", lambda repo, token, sizes = True: {"m.basalt": 0})
    remote = SimpleNamespace(is_local = False, path = "org/m-Basalt", identifier = "org/m-Basalt")
    assert route._managed_engine_offer_for(remote, None) == expected

    monkeypatch.setattr(engine_install, "support_reason", lambda *a, **k: "Basalt requires ...")
    assert route._managed_engine_offer_for(_local(tmp_path), None) is None
