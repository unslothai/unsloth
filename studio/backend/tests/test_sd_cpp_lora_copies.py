# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA the native engine needs converted is written once, not again for every picture."""

import gc
import io
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from core.inference import diffusion_lora as dl
from core.inference import sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_args import SdCppModelFiles

from .test_sd_cpp_flux1_lora import _write_safetensors

KEY = "transformer_blocks.0.attn.to_q"


@pytest.fixture(autouse = True)
def _disk(tmp_path, monkeypatch):
    """A private temp folder on a roomy disk, and counted conversions."""
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    monkeypatch.setattr(dl, "_NATIVE_LORA_WIDTH", {})
    try:
        from core.inference import sd_cpp_lora_copies
    except ImportError:
        return
    monkeypatch.setattr(sd_cpp_lora_copies, "_worth_keeping", lambda _folder: True)


@pytest.fixture
def written(monkeypatch):
    done, replace = [], os.replace

    def spy(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        done.append(Path(dst).name)

    monkeypatch.setattr(os, "replace", spy)
    return done


def _lora(
    path,
    fill = 1.0,
    key = KEY,
):
    tensors = {
        f"{key}.lora_A.weight": np.full((2, 8), fill, dtype = np.float32),
        f"{key}.lora_B.weight": np.full((8, 2), fill, dtype = np.float32),
    }
    _write_safetensors(path, tensors)
    return dl.ResolvedLora(f"o/{path.stem}", path.stem, str(path), "safetensors", 0.8)


def _expected(tmp_path, lora):
    plain = tmp_path / "expected.safetensors"
    assert dl.write_native_lora_copy(lora.path, plain, "qwen-image")
    return plain.read_bytes()


def _state(**fields):
    fam = detect_family("qwen-image")
    return bk._SdState(
        repo_id = "o/m-GGUF",
        base_repo = fam.base_repo,
        family = fam,
        device = "cpu",
        files = SdCppModelFiles(diffusion_model = "/m/d.gguf", vae = "/m/v", llm_vision = "/m/p"),
        **fields,
    )


def _png():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (64, 64)).save(out, "PNG")
    return out.getvalue()


def _server():
    server = bk.SdCppServer("/x/sd-server")
    server._scratch_dir = tempfile.mkdtemp(prefix = "sdcpp_dirs_")
    server.seen = []

    def img_gen(payload, **_kwargs):
        listed = sorted(
            p.relative_to(server.lora_dir).as_posix()
            for p in Path(server.lora_dir).rglob("*")
            if p.is_file()
        )
        # Exactly the staged files, under the form of path sd-server has always been sent.
        assert listed == sorted(entry["path"] for entry in payload.get("lora") or [])
        assert all(p.startswith("gen_") and p.count("/") == 1 for p in listed)
        server.seen.append([Path(server.lora_dir, p).read_bytes() for p in listed])
        return [_png()]

    server.img_gen = img_gen
    server.is_alive = lambda: True
    return server


def _request(server, *loras):
    bk.SdCppDiffusionBackend()._generate_server(
        _state(server = server, mode = "server"),
        prompt = "a fox",
        negative_prompt = None,
        width = 64,
        height = 64,
        steps = 4,
        seed = 1,
        batch_size = 1,
        cfg_scale = None,
        flux_guidance = None,
        lora_resolved = list(loras),
        cancel = threading.Event(),
    )
    assert not list(Path(server.lora_dir).glob("gen_*"))


def _kept_files():
    return [p for d in Path(tempfile.gettempdir()).glob("sdcpp_loras_*") for p in d.iterdir()]


@pytest.fixture
def server():
    made = _server()
    yield made
    made.stop()


def test_a_second_picture_does_not_write_the_lora_again(tmp_path, server, written):
    lora = _lora(tmp_path / "speed.safetensors")
    expected = _expected(tmp_path, lora)
    written.clear()
    for _ in range(3):
        _request(server, lora)
    assert server.seen == [[expected]] * 3
    assert written == ["speed.safetensors"]


def test_the_command_line_engine_does_not_write_it_again_either(tmp_path, monkeypatch, written):
    lora, seen = _lora(tmp_path / "speed.safetensors"), []
    expected = _expected(tmp_path, lora)
    written.clear()

    class _Engine:
        binary = None

        def generate(self, _files, params, *, output_path, **_kwargs):
            seen.append([p.read_bytes() for p in Path(params.lora_dir).iterdir()])
            Path(output_path).write_bytes(_png())

    backend = bk.SdCppDiffusionBackend()
    monkeypatch.setattr(backend, "_resolve_engine", _Engine)
    backend._state = state = _state(mode = "oneshot")
    for _ in range(2):
        backend._generate_oneshot(
            state,
            prompt = "a fox",
            negative_prompt = None,
            width = 64,
            height = 64,
            steps = 4,
            seed = 1,
            batch_size = 1,
            cfg_scale = None,
            flux_guidance = None,
            lora_resolved = [lora],
            cancel = threading.Event(),
        )
    assert seen == [[expected]] * 2
    assert written == ["speed.safetensors"]
    assert len(_kept_files()) == 1
    backend.unload()
    assert not list(Path(tempfile.gettempdir()).iterdir())


def test_only_the_loras_of_the_last_request_are_kept(tmp_path, server, written):
    a, b, c = (_lora(tmp_path / f"{n}.safetensors", i) for i, n in enumerate("abc"))
    _request(server, a, b)
    assert len(_kept_files()) == 2
    _request(server, b, c)
    assert written == ["a.safetensors", "b.safetensors", "c.safetensors"]
    assert len(_kept_files()) == 2
    _request(server, c)
    assert len(_kept_files()) == 1
    _request(server)
    assert _kept_files() == []


@pytest.mark.parametrize("same_size", [True, False])
def test_a_changed_file_is_converted_again(tmp_path, server, written, same_size):
    path = tmp_path / "speed.safetensors"
    _request(server, _lora(path, 1.0))
    stat = path.stat()
    key = KEY if same_size else KEY.replace("0", "10")
    lora = _lora(path, 2.0, key)
    os.utime(path, ns = (stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    _request(server, lora)
    assert written == ["speed.safetensors"] * 2
    assert server.seen[1] == [_expected(tmp_path, lora)] != server.seen[0]
    assert len(_kept_files()) == 1


def test_the_family_decides_the_conversion_too(tmp_path):
    from core.inference.sd_cpp_lora_copies import KeptLoraCopies

    path = tmp_path / "speed.safetensors"
    tensors = {
        "single_transformer_blocks.0.attn.to_q.lora_A.weight": np.ones((1, 8), np.float32),
        "single_transformer_blocks.0.attn.to_q.lora_B.weight": np.ones((8, 1), np.float32),
        "single_transformer_blocks.1.attn.to_k.lora_A.weight": np.ones((2, 8), np.float32),
        "single_transformer_blocks.1.attn.to_k.lora_B.weight": np.ones((8, 2), np.float32),
    }
    _write_safetensors(path, tensors)
    lora = dl.ResolvedLora("o/a", "a", str(path), "safetensors", 1.0)
    kept = KeptLoraCopies()
    for i, family in enumerate(("flux.1", "flux.3", "flux.1")):
        plain = tmp_path / f"plain{i}"
        with_kept = dl.materialize_native_dir(
            [lora], tmp_path / f"kept{i}", real_files = True, family = family, kept = kept
        )
        without = dl.materialize_native_dir([lora], plain, real_files = True, family = family)
        assert Path(with_kept[0].path).read_bytes() == Path(without[0].path).read_bytes()
    kept.close()


def test_a_refused_file_is_refused_every_time(tmp_path, server):
    good = _lora(tmp_path / "good.safetensors")
    bad = tmp_path / "bad.safetensors"
    _write_safetensors(bad, {"lora_te_x.lora_A.weight": np.ones((2, 8), np.float32)})
    refused = dl.ResolvedLora("o/bad", "bad", str(bad), "safetensors", 1.0)
    _request(server, good)
    for _ in range(2):
        with pytest.raises(dl.LoraSelectionError, match = "o/bad holds no LoRA weights"):
            _request(server, good, refused)
    good_path = Path(good.path)
    good_path.write_bytes(good_path.read_bytes()[:-8])
    for _ in range(2):
        with pytest.raises(dl.LoraSelectionError, match = "damaged or incomplete"):
            _request(server, good)


@pytest.mark.parametrize("why", ["no hard links", "not worth keeping"])
def test_without_a_place_to_keep_it_every_request_writes_its_own(
    tmp_path, monkeypatch, server, written, why
):
    from core.inference import sd_cpp_lora_copies

    lora = _lora(tmp_path / "speed.safetensors")
    if why == "no hard links":

        def refuse(*_args, **_kwargs):
            raise OSError(1, "Operation not permitted")

        monkeypatch.setattr(os, "link", refuse)
    else:
        monkeypatch.setattr(sd_cpp_lora_copies, "_worth_keeping", lambda _folder: False)
    for _ in range(2):
        _request(server, lora)
    assert server.seen[0] == server.seen[1] == [_expected(tmp_path, lora)]
    assert written[:2] == ["speed.safetensors"] * 2
    assert _kept_files() == []


def test_a_kept_file_that_was_removed_or_changed_is_not_used(tmp_path, server, written):
    lora = _lora(tmp_path / "speed.safetensors")
    _request(server, lora)
    (kept,) = _kept_files()
    kept.write_bytes(b"x" * kept.stat().st_size)
    os.utime(kept, ns = (1, 1))
    _request(server, lora)
    (kept,) = _kept_files()
    kept.unlink()
    kept.parent.rmdir()
    _request(server, lora)
    _request(server, lora)
    assert server.seen == [[_expected(tmp_path, lora)]] * 4
    assert written[:3] == ["speed.safetensors"] * 3 and len(_kept_files()) == 1


def test_a_copy_cut_short_or_of_a_changing_file_is_not_kept(tmp_path, monkeypatch, server):
    lora = _lora(tmp_path / "speed.safetensors")
    replace = os.replace

    def cut(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", cut)
    with pytest.raises(KeyboardInterrupt):
        _request(server, lora)
    assert _kept_files() == []

    def changed(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        os.utime(lora.path, ns = (1, 1))

    monkeypatch.setattr(os, "replace", changed)
    _request(server, lora)
    assert _kept_files() == []


def test_the_kept_folder_is_private_and_outside_the_scanned_one(tmp_path, server):
    _request(server, _lora(tmp_path / "speed.safetensors"))
    (kept,) = _kept_files()
    assert Path(server.lora_dir) not in kept.parents
    if os.name == "posix":
        assert kept.parent.stat().st_mode & 0o777 == 0o700


def test_stopping_or_dropping_the_owner_removes_the_kept_files(tmp_path):
    from core.inference.sd_cpp_lora_copies import KeptLoraCopies

    lora, server = _lora(tmp_path / "speed.safetensors"), _server()
    _request(server, lora)
    assert len(_kept_files()) == 1
    server.stop()
    assert not list(Path(tempfile.gettempdir()).iterdir())
    # A request still running on the stopped server leaves nothing either.
    dl.materialize_native_dir(
        [lora], tmp_path / "late", real_files = True, family = "qwen-image", kept = server.lora_copies
    )
    assert _kept_files() == []
    dropped = KeptLoraCopies()
    dl.materialize_native_dir(
        [lora], tmp_path / "s", real_files = True, family = "qwen-image", kept = dropped
    )
    assert len(_kept_files()) == 1
    del dropped
    gc.collect()
    assert not list(Path(tempfile.gettempdir()).iterdir())


def test_a_server_that_dies_by_itself_leaves_nothing(tmp_path, monkeypatch):
    from core.inference import sd_cpp_server as srv

    # A process that is ready at once and exits when told to.
    code = "import sys; sys.stdin.readline()"
    popen, procs = subprocess.Popen, []

    def spawn(_cmd, **kwargs):
        proc = popen([sys.executable, "-c", code], stdin = subprocess.PIPE, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(
        srv, "subprocess", types.SimpleNamespace(**{**vars(subprocess), "Popen": spawn})
    )
    monkeypatch.setattr(srv.SdCppServer, "_wait_ready", lambda *_a, **_k: True)
    server = srv.SdCppServer("/x/sd-server")
    server.start(SdCppModelFiles(diffusion_model = "/m/d.gguf", vae = "/m/v"))
    lora = _lora(tmp_path / "speed.safetensors")
    dl.materialize_native_dir(
        [lora], tmp_path / "s", real_files = True, family = "qwen-image", kept = server.lora_copies
    )
    assert len(_kept_files()) == 1
    procs[0].stdin.write("\n")
    procs[0].stdin.close()
    server._stdout_thread.join(timeout = 20)
    assert _kept_files() == []
    server.stop()


def test_leftovers_of_a_killed_studio_go_and_a_running_one_keeps_its_own(tmp_path):
    from core.inference.sd_cpp_lora_copies import sweep_leftovers

    root = Path(tempfile.gettempdir())
    done = subprocess.Popen([sys.executable, "-c", ""])
    done.wait()
    names = {
        "dead": f"sdcpp_loras_{done.pid}_a",
        "own pid, not ours": f"sdcpp_loras_{os.getpid()}_a",
        "running": f"sdcpp_loras_{os.getppid()}_a",
        "other": "sdcpp_loras_x",
        "no such pid": "sdcpp_loras_2147483648_a",
    }
    for name in names.values():
        (root / name).mkdir()
        (root / name / "f").write_bytes(b"x")
    sweep_leftovers()
    assert {p.name for p in root.iterdir()} == {
        names["running"], names["other"], names["no such pid"]
    }  # fmt: skip


def test_studio_starts_without_a_usable_temp_folder(monkeypatch):
    from core.inference.sd_cpp_lora_copies import sweep_leftovers

    def none():
        raise FileNotFoundError(2, "No usable temporary directory found")

    monkeypatch.setattr(tempfile, "gettempdir", none)
    sweep_leftovers()
    main = Path(bk.__file__).parents[2] / "main.py"
    assert "\n    sweep_leftovers()\n" in main.read_text(encoding = "utf-8")


def test_a_file_the_engine_still_has_open_goes_later(tmp_path):
    from core.inference.sd_cpp_lora_copies import KeptLoraCopies

    kept = KeptLoraCopies()
    a, b = (_lora(tmp_path / f"{n}.safetensors", i) for i, n in enumerate("ab"))

    def stage(lora, name):
        (made,) = dl.materialize_native_dir(
            [lora], tmp_path / name, real_files = True, family = "qwen-image", kept = kept
        )
        return Path(made.path)

    with open(stage(a, "1"), "rb"):  # Windows refuses to delete it now
        assert stage(b, "2").read_bytes() == _expected(tmp_path, b)
    stage(b, "3")
    assert len(_kept_files()) == 1
    kept.close()
    assert not list(Path(tempfile.gettempdir()).iterdir())


def test_two_servers_at_once_keep_their_own(tmp_path):
    servers = [_server(), _server()]
    loras = [_lora(tmp_path / f"{n}.safetensors", i) for i, n in enumerate("ab")]
    expected = [_expected(tmp_path, lora) for lora in loras]
    errors = []

    def run(i):
        try:
            for _ in range(10):
                _request(servers[i], loras[i])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target = run, args = (i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert [s.seen for s in servers] == [[[e]] * 10 for e in expected]
    assert len(_kept_files()) == 2
    for s in servers:
        s.stop()
    assert not list(Path(tempfile.gettempdir()).iterdir())


def test_ram_and_a_full_disk_are_not_worth_keeping(tmp_path, monkeypatch):
    from core.inference import diffusion_small_host
    from core.inference import sd_cpp_lora_copies as copies

    monkeypatch.undo()  # the fixture's stub
    free = types.SimpleNamespace(free = 100 * 1024**3)
    monkeypatch.setattr(copies.shutil, "disk_usage", lambda _p: free)
    monkeypatch.setattr(copies.sys, "platform", "linux")
    for kind, keep in (("ext4", True), ("tmpfs", False), (None, False)):
        monkeypatch.setattr(diffusion_small_host, "_fs_type", lambda _p, kind = kind: kind)
        assert copies._worth_keeping(str(tmp_path)) is keep
    monkeypatch.setattr(copies.sys, "platform", "win32")
    assert copies._worth_keeping(str(tmp_path)) is True
    free.free = 1024**3
    assert copies._worth_keeping(str(tmp_path)) is False
