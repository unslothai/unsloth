# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_GPU_INIT = Path(__file__).resolve().parents[1] / "unsloth" / "_gpu_init.py"
_HELPER = "_reraise_device_type_error_with_gpu_hint"

# Messages copied from unsloth_zoo/device_type.py.
_ROCM_HINT = "Unsloth detected signs of an AMD ROCm GPU, but your current PyTorch build has no usable HIP accelerator."
_NO_ACCELERATOR = "Unsloth cannot find any torch accelerator? You need a GPU."
_VENDOR_LIST = "Unsloth currently only works on NVIDIA, AMD and Intel GPUs."


@pytest.fixture(scope = "module")
def helper():
    """The shipped function, without importing unsloth (it `del`s the name at import)."""
    tree = ast.parse(_GPU_INIT.read_text(encoding = "utf-8"))
    names = (_HELPER, "_nvidia_smi_gpu_name", "_nvidia_smi_driver_cuda", "_cuda_torch_install_hint")
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    wanted += [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "_TORCH_CUDA_INDEXES" for t in n.targets)
    ]
    assert _HELPER in [getattr(n, "name", None) for n in wanted]
    namespace = {"subprocess": subprocess, "os": os, "sys": sys, "re": re}
    exec(compile(ast.Module(body = wanted, type_ignores = []), str(_GPU_INIT), "exec"), namespace)
    return namespace[_HELPER]


def _smi(
    monkeypatch,
    *,
    returncode = 0,
    stdout = "NVIDIA GB10\n",
    raises = None,
    banner = "| NVIDIA-SMI 580.00   Driver Version: 580.00   CUDA Version: 13.0 |\n",
    compute_cap = "12.1\n",
):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if raises is not None:
            raise raises
        if argv == ["nvidia-smi"]:
            out = banner
        elif "--query-gpu=compute_cap" in argv:
            out = compute_cap
        else:
            out = stdout
        return subprocess.CompletedProcess(argv, returncode, stdout = out, stderr = "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    return calls


def _raise_through_handler(helper, original):
    """Call the helper the way _gpu_init does: from inside `except NotImplementedError`."""
    try:
        raise original
    except NotImplementedError as caught:
        helper(caught)


def test_every_raise_site_is_wrapped():
    tree = ast.parse(_GPU_INIT.read_text(encoding = "utf-8"))
    handlers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ExceptHandler)
        and isinstance(n.type, ast.Name)
        and n.type.id == "NotImplementedError"
        and any(
            isinstance(c, ast.Call) and getattr(c.func, "id", None) == _HELPER for c in ast.walk(n)
        )
    ]
    assert len(handlers) == 2, [h.lineno for h in handlers]

    deletes = [n for n in ast.walk(tree) if isinstance(n, ast.Delete)]
    freed = [
        n.lineno
        for n in deletes
        if any(isinstance(t, ast.Name) and t.id == _HELPER for t in ast.walk(n))
    ]
    assert len(freed) == 1
    assert freed[0] > max(h.lineno for h in handlers)


@pytest.mark.parametrize("message", [_NO_ACCELERATOR, _VENDOR_LIST])
def test_generic_failure_gets_the_reinstall_hint(helper, monkeypatch, message):
    original = NotImplementedError(message)
    _smi(monkeypatch)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(original)

    assert "NVIDIA GB10" in str(excinfo.value)
    assert "torch.cuda.is_available() is False" in str(excinfo.value)
    assert excinfo.value.__cause__ is original


def _torch(monkeypatch, version):
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    sys.modules["torch"].__version__ = version


@pytest.fixture(autouse = True)
def _cuda_torch(monkeypatch):
    """Default to a CUDA wheel so the CPU-wheel command only appears where a test asks for it."""
    _torch(monkeypatch, "2.11.0+cu128")


def _message(helper, monkeypatch, torch_version, **smi):
    _torch(monkeypatch, torch_version)
    _smi(monkeypatch, **smi)
    with pytest.raises(NotImplementedError) as excinfo:
        helper(NotImplementedError(_NO_ACCELERATOR))
    return str(excinfo.value)


@pytest.fixture(autouse = True)
def _x86_64(monkeypatch):
    import platform
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")


def test_cpu_wheel_on_blackwell_names_the_exact_cuda_reinstall(helper, monkeypatch):
    message = _message(
        helper,
        monkeypatch,
        "2.15.0+cpu",
        stdout = "NVIDIA GeForce RTX 5090\n",
        banner = "| NVIDIA-SMI 616.56   KMD Version: 616.56   CUDA UMD Version: 13.4 |\n",
        compute_cap = "12.0\n",
    )
    assert "NVIDIA GeForce RTX 5090" in message
    assert "CPU-only PyTorch wheel" in message
    assert f"-m pip install --force-reinstall torch==2.15.0+cu134" in message
    assert "--index-url https://download.pytorch.org/whl/cu134" in message
    assert "--reinstall torch==2.15.0+cu134" in message
    assert "--index https://download.pytorch.org/whl/cu134" in message


@pytest.mark.parametrize(
    "torch_version, banner_cuda, cap, expected",
    [
        ("2.16.0+cpu", "13.5", "8.6", "cu134"),
        ("2.16.0+cpu", "13.2", "12.0", "cu132"),
        ("2.15.0+cpu", "13.3", "8.6", "cu132"),
        ("2.15.0+cpu", "13.0", "12.0", "cu134"),
        ("2.14.1+cpu", "12.9", "8.6", "cu126"),
        ("2.14.1+cpu", "13.0", "12.0", "cu130"),
        ("2.11.0+cpu", "12.9", "12.0", "cu128"),
        ("2.11.0+cpu", "13.1", "9.0", "cu130"),
        ("2.8.0+cpu", "13.0", "8.0", "cu129"),
        ("2.6.0+cpu", "12.4", "8.0", "cu124"),
        ("2.7.1+cpu", "11.8", "8.6", "cu118"),
        ("2.8.0+cpu.cxx11.abi", "12.8", "8.0", "cu128"),
    ],
)
def test_index_follows_torch_release_driver_and_gpu(
    helper, monkeypatch, torch_version, banner_cuda, cap, expected
):
    message = _message(
        helper,
        monkeypatch,
        torch_version,
        banner = f"| Driver Version: 1   CUDA Version: {banner_cuda} |\n",
        compute_cap = cap,
    )
    assert f"torch=={torch_version.split('+')[0]}+{expected} " in message
    assert f"whl/{expected}" in message


def _assert_link_only(message):
    assert "CPU-only PyTorch wheel" in message
    assert "pytorch.org/get-started/locally" in message
    assert "pip install" not in message


@pytest.mark.parametrize("torch_version", ["2.17.0+cpu", "2.16.0.dev20261126+cpu", "2.5.1+cpu"])
def test_unlisted_or_nightly_release_gets_no_guessed_command(helper, monkeypatch, torch_version):
    message = _message(helper, monkeypatch, torch_version)
    _assert_link_only(message)
    assert "CUDA 13.0" in message


@pytest.mark.parametrize(
    "smi",
    [
        {"compute_cap": ""},
        {"compute_cap": "8.6\n[N/A]\n"},
    ],
    ids = ["no_capability", "partial_inventory"],
)
def test_unreadable_gpu_inventory_gets_no_guessed_command(helper, monkeypatch, smi):
    _assert_link_only(_message(helper, monkeypatch, "2.15.0+cpu", **smi))


@pytest.mark.parametrize("machine", ["aarch64", "arm64", "ARM64"])
def test_arm_hosts_get_no_guessed_command(helper, monkeypatch, machine):
    import platform
    monkeypatch.setattr(platform, "machine", lambda: machine)
    _assert_link_only(_message(helper, monkeypatch, "2.15.0+cpu", banner = "CUDA Version: 13.4\n"))


@pytest.mark.parametrize("caps", ["6.1\n", "7.0\n", "7.0\n12.0\n", "3.7\n", "6.1\n8.6\n"])
def test_pre_turing_gpu_gets_no_guessed_command(helper, monkeypatch, caps):
    message = _message(
        helper, monkeypatch, "2.11.0+cpu", banner = "CUDA Version: 13.0\n", compute_cap = caps
    )
    _assert_link_only(message)
    assert "Pre-Turing" in message


def test_blackwell_on_a_release_without_a_blackwell_build(helper, monkeypatch):
    message = _message(
        helper, monkeypatch, "2.6.0+cpu", banner = "CUDA Version: 12.8\n", compute_cap = "12.0\n"
    )
    assert "supports Blackwell" in message
    assert "update the NVIDIA driver" not in message
    assert "pip install" not in message


def test_driver_of_an_older_cuda_major_says_update_the_driver(helper, monkeypatch):
    message = _message(
        helper, monkeypatch, "2.15.0+cpu", banner = "CUDA Version: 12.8\n", compute_cap = "8.6\n"
    )
    assert "update the NVIDIA driver" in message
    assert "pip install" not in message


@pytest.mark.parametrize(
    "platform, exe, pip_line, uv_arg",
    [
        (
            "win32",
            r"C:\Users\A B\v\Scripts\python.exe",
            r'& "C:\Users\A B\v\Scripts\python.exe" -m pip',
            r'--python "C:\Users\A B\v\Scripts\python.exe" ',
        ),
        (
            "win32",
            r"C:\v\Scripts\python.exe",
            "    " + r"C:\v\Scripts\python.exe -m pip",
            r'--python "C:\v\Scripts\python.exe" ',
        ),
        (
            "linux",
            "/home/a b/v/bin/python",
            "    '/home/a b/v/bin/python' -m pip",
            "--python '/home/a b/v/bin/python' ",
        ),
        (
            "linux",
            "/opt/$x/bin/python",
            "    '/opt/$x/bin/python' -m pip",
            "--python '/opt/$x/bin/python' ",
        ),
        ("linux", "/v/bin/python", "    /v/bin/python -m pip", "--python /v/bin/python "),
    ],
)
def test_commands_run_as_typed_in_powershell_cmd_and_posix_shells(
    helper, monkeypatch, platform, exe, pip_line, uv_arg
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "executable", exe)
    message = _message(
        helper, monkeypatch, "2.15.0+cpu", banner = "CUDA Version: 13.4\n", compute_cap = "8.6\n"
    )
    assert pip_line in message
    assert uv_arg in message


def test_companions_are_named_but_left_to_the_resolver(helper, monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: {"torchvision": "0.29.1+cpu", "torchaudio": "2.11.0"}[name],
    )
    message = _message(
        helper, monkeypatch, "2.15.0+cpu", banner = "CUDA Version: 13.4\n", compute_cap = "8.6\n"
    )
    assert "torch==2.15.0+cu134 torchvision torchaudio --index-url" in message
    assert "0.29.1" not in message and "torchaudio==" not in message


@pytest.mark.parametrize("torch_version", ["2.15.0+cpu", "2.11.0+cu128", "unknown"])
def test_every_hint_names_the_cpu_opt_ins_and_the_powershell_pitfall(
    helper, monkeypatch, torch_version
):
    message = _message(helper, monkeypatch, torch_version)
    assert "UNSLOTH_FORCE_CPU=1" in message
    assert "CUDA_VISIBLE_DEVICES=-1" in message
    assert "PowerShell 5.1" in message


def test_hint_diagnoses_and_links_rather_than_printing_a_command(helper, monkeypatch):
    """A CUDA wheel that cannot start is a driver / runtime problem: link, do not hand out a pip line."""
    _smi(monkeypatch)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(NotImplementedError(_NO_ACCELERATOR))

    message = str(excinfo.value)
    assert "https://github.com/unslothai/unsloth#-install" in message
    assert sys.executable in message
    assert not re.search(
        r"pip install|--index-url|download\.pytorch\.org|--torch-backend|torch[<>=]", message
    )


def test_rocm_advice_passes_through_without_probing(helper, monkeypatch):
    original = NotImplementedError(_ROCM_HINT)
    calls = _smi(monkeypatch)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(original)

    assert excinfo.value is original
    assert calls == []


@pytest.mark.parametrize("mask", ["", "-1", " ", " -1 "])
def test_deliberately_hidden_gpu_is_not_a_broken_build(helper, monkeypatch, mask):
    original = NotImplementedError(_NO_ACCELERATOR)
    calls = _smi(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(original)

    assert excinfo.value is original
    assert calls == []


@pytest.mark.parametrize("mask", ["0", "0,1", "1", "GPU-fake-uuid"])
def test_a_partial_mask_keeps_the_hint_but_names_itself(helper, monkeypatch, mask):
    _smi(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(NotImplementedError(_NO_ACCELERATOR))

    assert "NVIDIA GB10" in str(excinfo.value)
    assert f"CUDA_VISIBLE_DEVICES={mask!r}" in str(excinfo.value)


def test_no_mask_note_when_the_variable_is_unset(helper, monkeypatch):
    _smi(monkeypatch)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(NotImplementedError(_NO_ACCELERATOR))

    assert "CUDA_VISIBLE_DEVICES=" not in str(excinfo.value).split(")", 1)[0]


def test_undecodable_probe_output_does_not_escape_the_handler(helper, monkeypatch):
    """The probe decodes with errors="replace", so bad bytes cannot raise UnicodeDecodeError."""
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(kwargs)
        stdout = b"NVIDIA GB\xc5\x31\n".decode("utf-8", kwargs.get("errors", "strict"))
        return subprocess.CompletedProcess(argv, 0, stdout = stdout, stderr = "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)

    with pytest.raises(NotImplementedError) as excinfo:
        helper(NotImplementedError(_NO_ACCELERATOR))

    assert seen["errors"] == "replace"
    assert "NVIDIA GB" in str(excinfo.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"raises": FileNotFoundError(2, "No such file or directory", "nvidia-smi")},
        {"raises": subprocess.TimeoutExpired("nvidia-smi", 5)},
        {"returncode": 9},
        {"stdout": "  \n"},
    ],
    ids = ["missing", "timeout", "nonzero_exit", "empty_stdout"],
)
def test_probe_failures_return_the_original_error(helper, monkeypatch, kwargs):
    original = NotImplementedError(_NO_ACCELERATOR)
    _smi(monkeypatch, **kwargs)

    with pytest.raises(NotImplementedError) as excinfo:
        _raise_through_handler(helper, original)

    assert excinfo.value is original
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_unknown_driver_still_prints_the_newest_index(helper, monkeypatch):
    message = _message(helper, monkeypatch, "2.15.0+cpu", banner = "", compute_cap = "8.6\n")
    assert "torch==2.15.0+cu134 " in message
