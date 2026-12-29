# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "unsloth"
FILE = ROOT / "_compressed_quantize.py"
spec = importlib.util.spec_from_file_location("compressed_quantize_child", FILE)
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)
GB = 10**9


def _checkpoint(folder, shapes):
    header, start = {"__metadata__": {"format": "pt"}}, 0
    for name, shape in shapes.items():
        size = 2 * torch.Size(shape).numel()
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [start, start + size],
        }
        start += size
    text = json.dumps(header).encode()
    folder.mkdir(exist_ok = True)
    # Only the header is read, so the tensors themselves can be missing.
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text)
    return folder


def _card(monkeypatch, *free):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(free))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(free))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i = 0: (free[i], 16 * GB))


def test_what_an_export_needs_on_the_card(tmp_path, monkeypatch):
    # About Qwen3-4B: 8.29 GB as FP8, at most 11.56 GB as NVFP4.
    layers = {f"{i}.up_proj.weight": (9728, 2560) for i in range(145)}
    folder = _checkpoint(
        tmp_path / "m", layers | {"wte.weight": (151936, 2560), "norm.weight": (2560,)}
    )
    (folder / "config.json").write_text(json.dumps({"vocab_size": 151936}))
    fp8, fp4 = (child._card_bytes_needed(str(folder), s) for s in ("FP8_DYNAMIC", "NVFP4A16"))
    assert 8.29 * GB < fp8 < 9 * GB < fp4 < 11.56 * GB
    # A model that keeps its vocab_size in text_config.
    (folder / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 151936}}))
    assert child._card_bytes_needed(str(folder), "FP8_DYNAMIC") == fp8
    _card(monkeypatch, 6 * GB)
    assert child._no_room(str(folder), "FP8_DYNAMIC") == (fp8, 6 * GB)
    _card(monkeypatch, fp8)
    assert child._no_room(str(folder), "FP8_DYNAMIC") is None
    assert child._no_room(str(folder), "NVFP4A16") == (fp4, fp8)
    _card(monkeypatch, fp4 // 2 + 1, fp4 // 2 + 1)
    assert child._no_room(str(folder), "NVFP4A16") is None
    _card(monkeypatch)
    assert child._no_room(str(folder), "FP8_DYNAMIC") is None


def _run(
    monkeypatch,
    tmp_path,
    *flags,
    error = None,
):
    argv = [
        "x",
        "--model",
        str(tmp_path),
        "--scheme",
        "FP8_DYNAMIC",
        "--out",
        str(tmp_path / "o"),
        *flags,
    ]
    ran = []

    def export(args):
        ran.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
        if error is not None:
            raise error

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(child, "_export", export)
    try:
        child.main()
    except SystemExit as e:
        return ran, e.code
    return ran, 0


def test_a_full_card_ends_the_process_before_the_model_is_loaded(tmp_path, monkeypatch, capsys):
    """Where the export cannot read the files layer by layer and has to load the model."""
    _checkpoint(tmp_path, {f"{i}.weight": (4000, 40000) for i in range(10)})
    for name in (
        "llmcompressor",
        "llmcompressor.modifiers",
        "llmcompressor.modifiers.quantization",
    ):
        module = types.ModuleType(name)
        module.oneshot = module.QuantizationModifier = None
        monkeypatch.setitem(sys.modules, name, module)

    def loads():
        raise KeyError("loads the model")

    monkeypatch.setattr(child, "_use_the_cpu_without_a_card", loads)

    def run(or_cpu):
        args = types.SimpleNamespace(model = str(tmp_path), scheme = "FP8_DYNAMIC", or_cpu = or_cpu)
        child._export_loaded(args, None, None)

    _card(monkeypatch, GB)
    with pytest.raises(SystemExit) as stop:
        run(True)
    assert stop.value.code == child.NO_ROOM_ON_THE_CARD
    said = capsys.readouterr().out
    assert said.count("\n") == 1 and "1.0 GB are free" in said and "on the CPU instead" in said
    # Without the flag the caller cannot use the CPU.
    with pytest.raises(KeyError):
        run(False)
    _card(monkeypatch, 16 * GB)
    with pytest.raises(KeyError):
        run(True)


def _memory_error():
    try:
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 48.00 MiB.")
        except Exception as e:
            raise ValueError("could not compress") from e
    except ValueError as e:
        return e


def test_a_card_that_fills_up_later(tmp_path, monkeypatch, capsys):
    _card(monkeypatch, 16 * GB)
    error = _memory_error()
    assert _run(monkeypatch, tmp_path, "--or-cpu", error = error)[1] == child.NO_ROOM_ON_THE_CARD
    assert capsys.readouterr().out.count("\n") == 1
    told = tmp_path / "error.txt"
    monkeypatch.setenv("UNSLOTH_EXPORT_ERROR_FILE", str(told))
    for flags, text in (((), "too little free RAM"), (("--needs-calibration",), "nvfp4a16")):
        with pytest.raises(ValueError):
            _run(monkeypatch, tmp_path, *flags, error = error)
        assert "the card ran out of memory" in told.read_text() and text in told.read_text()
        assert text in capsys.readouterr().out
    with pytest.raises(KeyError):
        _run(monkeypatch, tmp_path, "--or-cpu", error = KeyError("weight"))


def test_the_cpu_run_does_not_see_the_card(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    assert _run(monkeypatch, tmp_path, "--cpu") == (["-1"], 0)
    assert os.environ["HIP_VISIBLE_DEVICES"] == "-1"
    assert os.environ["ONEAPI_DEVICE_SELECTOR"] == "opencl:cpu"
    code = "import torch, sys; sys.exit(torch.cuda.is_available())"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.fixture
def parent(monkeypatch, tmp_path):
    names = ("_enough_ram_to_quantize", "_run_compressed_quantize")
    tree = ast.parse((ROOT / "save.py").read_text(encoding = "utf-8"))
    body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert len(body) == 2
    calls = types.SimpleNamespace(ram = 64 * GB, codes = [], ran = [], out = None)

    def check_call(cmd, env = None):
        calls.ran.append(cmd[1:])
        if calls.out is not None:
            calls.out.mkdir(exist_ok = True)
            (calls.out / f"part{len(calls.ran)}").write_text("x")
        code = calls.codes.pop(0) if calls.codes else 0
        if code:
            raise subprocess.CalledProcessError(code, cmd)

    fake = types.SimpleNamespace(
        check_call = check_call, CalledProcessError = subprocess.CalledProcessError
    )
    scope = dict(os = os, shutil = shutil, subprocess = fake)
    scope["_host_memory_bytes"] = lambda: (128 * GB, calls.ram)
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth._compressed_quantize", child)
    exec(compile(ast.Module(body, []), "save.py", "exec"), scope)
    (tmp_path / "model.safetensors").write_bytes(b"x")
    calls.run = lambda *a: scope["_run_compressed_quantize"](["python"], {}, *a)
    return calls


def test_the_caller_starts_it_again_on_the_cpu(parent, tmp_path):
    parent.out = tmp_path / "o"
    parent.out.mkdir()
    (parent.out / "earlier").write_text("kept")
    parent.codes = [child.NO_ROOM_ON_THE_CARD]
    parent.run(str(tmp_path), str(parent.out), False)
    assert parent.ran == [["--or-cpu"], ["--cpu"]]
    # The first run's file is gone, the earlier export's is not.
    assert sorted(os.listdir(parent.out)) == ["earlier", "part2"]


def test_only_once_and_only_for_a_full_card(parent, tmp_path):
    for codes, runs in (([1], 1), ([child.NO_ROOM_ON_THE_CARD, 1], 2)):
        parent.codes, parent.ran = list(codes), []
        with pytest.raises(subprocess.CalledProcessError):
            parent.run(str(tmp_path), str(tmp_path / "o"), False)
        assert len(parent.ran) == runs


@pytest.mark.parametrize("name", ["model.safetensors", "pytorch_model-00001-of-00001.bin"])
def test_samples_or_little_ram_keep_the_card(parent, tmp_path, name):
    parent.run(str(tmp_path), str(tmp_path / "o"), True)
    (tmp_path / "model.safetensors").unlink()
    # 100 MB of weights needs 2.15 GB of RAM.
    with open(tmp_path / name, "wb") as file:
        file.truncate(10**8)
    parent.ram = 21 * GB // 10
    parent.run(str(tmp_path), str(tmp_path / "o"), False)
    assert parent.ran == [[], []]
    parent.ram = 22 * GB // 10
    parent.run(str(tmp_path), str(tmp_path / "o"), False)
    assert parent.ran[2:] == [["--or-cpu"]]
    (tmp_path / name).unlink()
    parent.run(str(tmp_path), str(tmp_path / "o"), False)
    assert parent.ran[3:] == [[]]
