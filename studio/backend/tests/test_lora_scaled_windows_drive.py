# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#22638: older llama.cpp builds split --lora-scaled / --control-vector-scaled items on every ':'."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from core.inference.llama_cpp import LlamaCppBackend
from core.inference.llama_server_args import drive_free_scaled_adapter_argv

_CWD = r"C:\Program Files\Unsloth"
_LORA = r"C:\Users\User\.unsloth\studio\loras\example.gguf"


def _on_platform(monkeypatch, platform: str) -> None:
    """Only llama_server_args sees it, so a real load around the call keeps the host's platform."""
    import core.inference.llama_server_args as server_args
    monkeypatch.setattr(server_args, "sys", SimpleNamespace(platform = platform))


def _llama_cpp_split(value: str) -> list[list[str]]:
    """llama.cpp's parse: comma list, then string_split on every ':' (must give two parts)."""
    return [item.split(":") for item in value.split(",")]


@pytest.mark.parametrize(
    "argv, expected",
    [
        (
            ["--lora-scaled", _LORA + ":0.25"],
            ["--lora-scaled", r"\Users\User\.unsloth\studio\loras\example.gguf:0.25"],
        ),
        (
            ["--lora-scaled=" + _LORA + ":0.25"],
            [r"--lora-scaled=\Users\User\.unsloth\studio\loras\example.gguf:0.25"],
        ),
        (
            ["--control-vector-scaled", r"c:\cv\happy.gguf:-1.5e0,c:\cv\calm.gguf:0.8"],
            ["--control-vector-scaled", r"\cv\happy.gguf:-1.5e0,\cv\calm.gguf:0.8"],
        ),
        # The older two-token form: the path is the next token, the scale the one after.
        (
            ["--lora-scaled", r"C:\a.gguf", "0.5"],
            ["--lora-scaled", r"\a.gguf", "0.5"],
        ),
        # A drive-relative path keeps resolving against the same cwd.
        (["--lora-scaled", r"C:loras\a.gguf:1"], ["--lora-scaled", r"loras\a.gguf:1"]),
        # Windows collapses doubled separators after a drive, but reads a leading pair as a UNC share.
        (["--lora-scaled", r"C:\\loras\\a.gguf:1"], ["--lora-scaled", r"\loras\\a.gguf:1"]),
        (["--lora-scaled", "C://loras/a.gguf:1"], ["--lora-scaled", "/loras/a.gguf:1"]),
        # std::stof reads the leading number, so llama.cpp loads this one.
        (["--lora-scaled", r"C:\a.gguf:0.5f"], ["--lora-scaled", r"\a.gguf:0.5f"]),
    ],
)
def test_same_drive_scaled_adapters_drop_the_drive_letter(argv, expected):
    fixed, elsewhere = drive_free_scaled_adapter_argv(argv, _CWD)

    assert fixed == expected
    assert elsewhere == []
    value = fixed[1] if len(fixed) > 1 else fixed[0].partition("=")[2]
    if len(fixed) < 3:
        assert all(len(parts) == 2 for parts in _llama_cpp_split(value))


def test_unrelated_args_and_paths_without_a_drive_are_untouched():
    argv = [
        "-m",
        r"C:\models\base.gguf",
        "--lora",
        r"C:\loras\plain.gguf",
        "--lora-scaled",
        r"\\server\share\a.gguf:0.5",
        "--control-vector-scaled",
        "relative/cv.gguf:2",
        "--mmproj",
        r"C:\models\mmproj.gguf",
    ]

    assert drive_free_scaled_adapter_argv(argv, _CWD) == (argv, [])


def test_another_drive_is_reported_not_rewritten():
    argv = ["--lora-scaled", r"D:\loras\a.gguf:0.25,C:\loras\b.gguf:0.5"]

    fixed, elsewhere = drive_free_scaled_adapter_argv(argv, _CWD)

    assert fixed == ["--lora-scaled", r"D:\loras\a.gguf:0.25,\loras\b.gguf:0.5"]
    assert elsewhere == [r"D:\loras\a.gguf"]
    argv = ["--lora-scaled", r"D:\loras\a.gguf:0.5f"]
    assert drive_free_scaled_adapter_argv(argv, _CWD) == (argv, [r"D:\loras\a.gguf"])


def test_drive_letters_compare_case_insensitively():
    fixed, elsewhere = drive_free_scaled_adapter_argv(["--lora-scaled", r"c:\a.gguf:1"], r"C:\x")

    assert (fixed, elsewhere) == (["--lora-scaled", r"\a.gguf:1"], [])


def test_another_drive_without_a_scale_is_not_blamed_on_the_drive():
    """The legacy two-token form never splits on ':', and a value with no scale fails on any drive."""
    argv = ["--lora-scaled", r"D:\loras\a.gguf", "0.25"]

    assert drive_free_scaled_adapter_argv(argv, _CWD) == (argv, [])


def test_a_cwd_without_a_drive_letter_rewrites_nothing():
    """A UNC cwd has no drive a rooted path could resolve against."""
    argv = ["--lora-scaled", _LORA + ":0.25"]

    assert drive_free_scaled_adapter_argv(argv, r"\\server\share\studio") == (argv, [_LORA])


def test_backend_hook_warns_about_another_drive(monkeypatch):
    import core.inference.llama_cpp as llama_cpp

    warnings = []
    monkeypatch.setattr(llama_cpp.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    argv = ["llama-server", "--lora-scaled", r"D:\loras\a.gguf:0.25"]

    fixed = LlamaCppBackend._drive_free_scaled_adapters(argv, _CWD)

    assert fixed == argv
    (warning,) = warnings
    assert r"D:\loras\a.gguf" in warning
    assert "(C:)" in warning


def test_a_network_folder_is_not_called_a_drive(monkeypatch):
    import core.inference.llama_cpp as llama_cpp

    warnings = []
    monkeypatch.setattr(llama_cpp.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    argv = ["llama-server", "--lora-scaled", _LORA + ":0.25"]

    assert LlamaCppBackend._drive_free_scaled_adapters(argv, r"\\server\share\studio") == argv
    (warning,) = warnings
    assert r"the drive or network share Unsloth runs from (\\server\share)" in warning


def test_backend_hook_rewrites_the_reported_command():
    argv = ["llama-server", "-m", r"C:\models\gemma.gguf", "--lora-scaled", _LORA + ":0.25"]

    fixed = LlamaCppBackend._drive_free_scaled_adapters(argv, _CWD)

    assert fixed[:3] == argv[:3]
    assert fixed[3:] == ["--lora-scaled", r"\Users\User\.unsloth\studio\loras\example.gguf:0.25"]


@pytest.mark.parametrize("flag", ["--lora", "--control-vector"])
@pytest.mark.parametrize("cwd", [_CWD, r"\\server\share\studio"])
def test_rejected_drive_letter_explains_itself(monkeypatch, flag, cwd):
    import core.inference.llama_server_args as server_args

    _on_platform(monkeypatch, "win32")
    monkeypatch.setattr(server_args.os, "getcwd", lambda: cwd)
    text = LlamaCppBackend._classify_start_failure_text(
        f'error while handling argument "{flag}-scaled": {flag[2:]}-scaled format: FNAME:SCALE\n',
        r"C:\models\gemma.gguf",
        None,
        extra_args = [f"{flag}-scaled", r"D:\loras\a.gguf:0.25"],
    )

    assert f"rejected the value for '{flag}-scaled'" in text
    assert "Windows drive letter" in text
    assert "the drive or network share Unsloth runs from" in text
    assert f"or use {flag} for a scale of 1.0" in text


def test_a_colon_in_a_posix_file_name_is_not_a_drive_letter(monkeypatch):
    _on_platform(monkeypatch, "linux")
    text = LlamaCppBackend._classify_start_failure_text(
        'error while handling argument "--lora-scaled": lora-scaled format: FNAME:SCALE\n',
        "/models/gemma.gguf",
        None,
        extra_args = ["--lora-scaled", "m:adapter.gguf:0.5"],
    )

    assert "Fix it in the extra arguments for this model." in text
    assert "drive" not in text


def test_other_rejected_scaled_values_keep_the_plain_message():
    text = LlamaCppBackend._classify_start_failure_text(
        'error while handling argument "--lora-scaled": lora-scaled format: FNAME:SCALE\n',
        "/models/gemma.gguf",
        None,
        extra_args = ["--lora-scaled", "/loras/a.gguf"],
    )

    assert "Fix it in the extra arguments for this model." in text
    assert "drive letter" not in text


@pytest.mark.parametrize("scale", ["0.5", "0.5f", " 0.5"])
@pytest.mark.parametrize("drive", ["C:", "D:"])
def test_drive_lettered_scaled_adapter_is_charged_on_windows(monkeypatch, tmp_path, drive, scale):
    """The child loads it (newer builds from any drive), so the memory plan must count its bytes."""
    import core.inference.llama_cpp as llama_cpp

    adapter = tmp_path / "a.gguf"
    adapter.write_bytes(b"x" * 4096)
    win_path = drive + str(adapter)
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    monkeypatch.setattr(llama_cpp.os, "getcwd", lambda: r"C:\Program Files\Unsloth")
    real_stat = llama_cpp.os.stat
    monkeypatch.setattr(
        llama_cpp.os, "stat", lambda p, *a, **k: real_stat(p[2:] if p == win_path else p, *a, **k)
    )

    args = ["--lora-scaled", f"{win_path}:{scale}"]
    assert llama_cpp._sidecar_adapter_paths(args) == [win_path]
    assert llama_cpp._sidecar_adapter_bytes(args) == 4096


def test_off_windows_sizing_is_unchanged(monkeypatch):
    import core.inference.llama_cpp as llama_cpp

    monkeypatch.setattr(llama_cpp.sys, "platform", "linux")
    assert llama_cpp._sidecar_adapter_paths(["--lora-scaled", r"C:\x\a.gguf:0.5"]) == []
    assert llama_cpp._sidecar_adapter_paths(["--lora-scaled", r"\x\a.gguf:0.5f"]) == [r"\x\a.gguf"]


@pytest.mark.parametrize(
    "value",
    [
        r"C:\loras\a.gguf",
        r"C:\loras\a.gguf:bad",
        r"D:\loras\a.gguf",
        r"D:\loras\a.gguf:bad",
        r"C:\loras\a.gguf:bad,D:\loras\b.gguf:1",
        r"2026.gguf,D:\loras\b.gguf:1",
        r"D:\loras\a.gguf:1,",
    ],
)
def test_scale_error_keeps_the_plain_hint(monkeypatch, value):
    """No build reads these without a scale, so the drive is not what llama.cpp refused."""
    import core.inference.llama_server_args as server_args

    _on_platform(monkeypatch, "win32")
    monkeypatch.setattr(server_args.os, "getcwd", lambda: r"C:\Program Files\Unsloth")
    text = LlamaCppBackend._classify_start_failure_text(
        'error while handling argument "--lora-scaled": lora-scaled format: FNAME:SCALE\n',
        r"C:\models\gemma.gguf",
        None,
        extra_args = ["--lora-scaled", value],
    )

    assert "Fix it in the extra arguments for this model." in text
    assert "drive letter" not in text


def test_a_refusal_other_than_the_format_gets_no_drive_advice(monkeypatch):
    import core.inference.llama_server_args as server_args

    _on_platform(monkeypatch, "win32")
    monkeypatch.setattr(server_args.os, "getcwd", lambda: r"C:\Program Files\Unsloth")
    text = LlamaCppBackend._classify_start_failure_text(
        'error while handling argument "--lora-scaled": stof\n',
        r"C:\models\gemma.gguf",
        None,
        extra_args = ["--lora-scaled", r"D:\loras\a.gguf:1e999"],
    )

    assert "the value is not a number" in text
    assert "drive letter" not in text


def test_drive_advice_follows_the_rejected_flag_only(monkeypatch):
    import core.inference.llama_server_args as server_args

    _on_platform(monkeypatch, "win32")
    monkeypatch.setattr(server_args.os, "getcwd", lambda: r"C:\Program Files\Unsloth")
    text = LlamaCppBackend._classify_start_failure_text(
        'error while handling argument "--lora-scaled": lora-scaled format: FNAME:SCALE\n',
        r"C:\models\gemma.gguf",
        None,
        extra_args = [
            "--lora-scaled",
            r"C:\loras\a.gguf:bad",
            "--control-vector-scaled",
            r"D:\cv\b.gguf:1",
        ],
    )

    assert "drive letter" not in text


def test_a_refused_load_is_judged_on_its_own_arguments(tmp_path, monkeypatch):
    """A refused start commits no extras, so the ones on the backend belong to an earlier load."""
    import subprocess

    from test_llama_cpp_placement import _REAL_POPEN, GgufLoadIntent, _backend

    _on_platform(monkeypatch, "win32")
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24000, 24000)])

    class Refused:
        pid, returncode, stdout = 2**31 - 1, 1, ()
        poll = terminate = kill = lambda self: 1
        wait = lambda self, timeout = None: 1

    def popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        return Refused()

    def health(*args, **kwargs):
        backend._stdout_lines = [
            'error while handling argument "--lora-scaled": lora-scaled format: FNAME:SCALE'
        ]
        return False

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(backend, "_wait_for_health", health)

    def refusal(extra_args, **intent):
        with pytest.raises(RuntimeError) as error:
            backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf),
                    model_identifier = "test",
                    n_ctx = 4096,
                    extra_args = extra_args,
                    **intent,
                )
            )
        return str(error.value)

    # Q: is never the drive these tests run from.
    other_drive = ["--lora-scaled", r"Q:\loras\a.gguf:0.5"]
    assert "Windows drive letter" in refusal(other_drive)

    backend._extra_args = other_drive
    text = refusal(["--lora-scaled", "a.gguf:bad"])
    assert "Fix it in the extra arguments for this model." in text
    assert "drive letter" not in text
    assert "Check it in this model's extra arguments" in refusal(None)
