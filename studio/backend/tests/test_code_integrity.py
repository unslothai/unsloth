# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A code integrity refusal needs the opposite advice to a corrupt download."""

import contextlib
import importlib.util
import queue
import sys
import types
from pathlib import Path

import pytest

from utils import code_integrity
from utils.code_integrity import (
    code_integrity_block_reason,
    code_integrity_user_message,
    failed_import_message,
    is_bad_image_text,
    refused_library_message,
)


class _WinError(OSError):
    def __init__(self, winerror: int):
        super().__init__("launch failed")
        self.winerror = winerror


@pytest.mark.parametrize(
    "platform, state, expected",
    [
        ("win32", 1, True),
        ("win32", 0, False),
        ("win32", 2, False),
        ("win32", None, False),
        ("linux", 1, False),
    ],
)
def test_smart_app_control_is_read_from_the_registry(monkeypatch, platform, state, expected):
    def query(_key, name):
        assert name == "VerifiedAndReputablePolicyState"
        if state is None:
            raise FileNotFoundError(name)
        return state, 4

    winreg = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE = 0, OpenKey = lambda *_: contextlib.nullcontext(), QueryValueEx = query
    )
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    monkeypatch.setattr(code_integrity.sys, "platform", platform)
    assert code_integrity.smart_app_control_is_on() is expected


def test_smart_app_control_status_from_text():
    text = (
        r"C:\Users\x\.unsloth\llama.cpp\build\bin\Release\llama-common.dll is either "
        r"not designed to run on Windows or it contains an error. Error status 0xc0e90002."
    )
    reason = code_integrity_block_reason(text)
    assert reason is not None
    assert "Smart App Control" in reason


@pytest.mark.parametrize("winerror", [577, 1260, 4551])
def test_win32_error_numbers_are_recognised(winerror: int):
    assert code_integrity_block_reason(_WinError(winerror)) is not None


@pytest.mark.parametrize("status", [0xC0E90002, 0xC0000428, 0xC0000602])
def test_ntstatus_return_codes_are_recognised(status: int):
    assert code_integrity_block_reason(status) is not None
    assert code_integrity_block_reason(status - (1 << 32)) is not None


def test_application_control_phrasing():
    """The wording from unslothai/unsloth#8490."""
    text = (
        "Program 'unsloth.exe' failed to run: An Application Control policy has blocked this file"
    )
    assert code_integrity_block_reason(text) is not None


def test_ordinary_failures_are_not_misreported():
    assert code_integrity_block_reason(FileNotFoundError("no such file")) is None
    assert code_integrity_block_reason(_WinError(2)) is None
    assert code_integrity_block_reason("llama-server: unknown argument --nope") is None
    assert code_integrity_block_reason(1) is None
    assert code_integrity_block_reason("") is None
    assert code_integrity_block_reason(None) is None


def test_user_message_names_the_binary_and_rules_out_reinstalling():
    message = code_integrity_user_message(r"C:\Users\x\.unsloth\llama.cpp", "blocked")
    assert r"C:\Users\x\.unsloth\llama.cpp" in message
    assert "reinstalling" in message
    assert "administrator" in message


def test_an_administrator_policy_block_is_not_sent_to_smart_app_control():
    for error in (
        _WinError(1260),
        "This program is blocked by group policy. For more information, contact your system administrator.",
    ):
        reason = code_integrity_block_reason(error)
        assert reason is not None
        message = code_integrity_user_message(r"C:\Users\x\.unsloth\llama.cpp", reason)
        assert "administers this device" in message
        assert "only local workaround" not in message

    sac_reason = code_integrity_block_reason("This app was blocked by Smart App Control")
    assert sac_reason is not None
    sac_message = code_integrity_user_message(r"C:\x", sac_reason)
    assert "only local workaround" in sac_message
    assert "administers this device" not in sac_message

    # SAC and WDAC both report 0xC0E90002, so it offers both remedies.
    ambiguous = code_integrity_user_message(r"C:\x", code_integrity_block_reason(0xC0E90002))
    assert "Smart App Control" in ambiguous
    assert "managed by an administrator" in ambiguous


@pytest.mark.parametrize(
    "error",
    [
        _WinError(4551),
        "DLL load failed while importing _umath_linalg: An Application Control policy has blocked this file.",
    ],
)
def test_the_application_control_wording_offers_both_remedies(error):
    reason = code_integrity_block_reason(error)
    assert reason == code_integrity_block_reason(_WinError(4551))
    message = code_integrity_user_message(r"C:\x", reason)
    assert "If Smart App Control is on" in message
    assert "managed by an administrator" in message


def test_an_invalid_image_hash_does_not_deny_corruption():
    """0xC0000428 / winerror 577 also fire on damaged files, so do not rule out a reinstall."""
    for error in (0xC0000428, 0xC0000428 - (1 << 32), _WinError(577)):
        reason = code_integrity_block_reason(error)
        assert reason is not None
        message = code_integrity_user_message(r"C:\Users\x\.unsloth\llama.cpp", reason)
        assert r"C:\Users\x\.unsloth\llama.cpp" in message
        assert "not a corrupt download" not in message
        assert "Reinstalling" in message
        assert "Smart App Control" in message
        assert "managed by an administrator" in message

    policy = code_integrity_user_message(r"C:\x", code_integrity_block_reason(0xC0E90002))
    assert "not a corrupt download" in policy


def test_bad_image_without_a_status_is_not_called_a_policy_block():
    """Windows prints the same text for a corrupt or wrong-architecture DLL, which needs a reinstall."""
    corrupt = (
        r"C:\Users\x\.unsloth\llama.cpp\build\bin\Release\ggml-base.dll is either not "
        r"designed to run on Windows or it contains an error."
    )
    assert code_integrity_block_reason(corrupt) is None
    assert is_bad_image_text(corrupt) is True
    assert code_integrity_block_reason(corrupt + " Error status 0xc0e90002.") is not None


def test_a_blocked_start_is_explained_to_the_user_not_blamed_on_the_model():
    import sys
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from core.inference.llama_cpp import LlamaCppBackend

    message = LlamaCppBackend._classify_start_failure_text(
        output = (
            r"C:\Users\x\.unsloth\llama.cpp\build\bin\Release\llama-common.dll is either "
            r"not designed to run on Windows or it contains an error. Error status 0xc0e90002."
        ),
        gguf_path = "C:\\models\\qwen.gguf",
        model_identifier = "unsloth/Qwen3.5-2B-MTP-GGUF",
        binary = r"C:\Users\x\.unsloth\llama.cpp",
    )
    assert "Smart App Control" in message
    assert "reinstalling" in message
    assert "out of memory" not in message.lower()

    by_status = LlamaCppBackend._classify_start_failure_text(
        output = "",
        gguf_path = None,
        model_identifier = None,
        returncode = 0xC0E90002,
        binary = r"C:\Users\x\.unsloth\llama.cpp",
    )
    assert "Smart App Control" in by_status


_REFUSED = (
    "DLL load failed while importing _duckdb: An Application Control policy has blocked this file."
)


def test_a_refused_library_is_named_and_the_rest_still_works():
    message = refused_library_message(ImportError(_REFUSED, name = "_duckdb"), "Data Recipes")
    assert message.startswith("Data Recipes is not available: Windows blocked a library (_duckdb)")
    assert "try again" in message and "The rest of Unsloth still works" in message


def test_a_refused_library_is_found_behind_another_error():
    try:
        try:
            raise ImportError(_REFUSED, path = r"C:\env\Lib\site-packages\lxml\etree.pyd")
        except ImportError as exc:
            raise ValueError("bad recipe") from exc
    except ValueError as exc:
        assert "(etree.pyd)" in refused_library_message(exc, "Data Recipes")


@pytest.mark.parametrize(
    "error",
    [
        ImportError("DLL load failed while importing x: The specified module could not be found."),
        ModuleNotFoundError("No module named 'data_designer'"),
        ValueError(_REFUSED),  # the text of a model or a user, not a failed import
        _WinError(577),  # can be a damaged file
        _WinError(2),
    ],
)
def test_other_errors_keep_their_own_message(error):
    assert refused_library_message(error, "Data Recipes") is None


def test_a_translated_windows_is_understood(monkeypatch):
    german = "Eine Anwendungssteuerungsrichtlinie hat diese Datei blockiert"
    error = ImportError(f"DLL load failed while importing _duckdb: {german}.")
    assert code_integrity_block_reason(error) is None
    monkeypatch.setattr(code_integrity, "_local_violation_text", lambda: german.lower())
    assert code_integrity_block_reason(error) is not None


def test_the_translated_text_comes_from_windows(monkeypatch):
    import ctypes

    monkeypatch.setattr(sys, "platform", "win32")
    for said, kept in (("Datei blockiert.\r\n", "datei blockiert"), ("<no description>", "")):
        monkeypatch.setattr(ctypes, "FormatError", lambda code, said = said: said, raising = False)
        code_integrity._local_violation_text.cache_clear()
        assert code_integrity._local_violation_text() == kept
    code_integrity._local_violation_text.cache_clear()


@pytest.mark.skipif(sys.platform != "win32", reason = "asks Windows for its own text")
def test_windows_own_text_is_recognised():
    import ctypes

    error = ImportError(f"DLL load failed while importing _duckdb: {ctypes.FormatError(4551)}")
    code_integrity._local_violation_text.cache_clear()
    assert code_integrity._local_violation_text()
    assert code_integrity_block_reason(error) is not None


@pytest.mark.parametrize("absent", [True, False])
def test_a_failed_import_of_a_missing_torch_names_the_full_install(monkeypatch, absent):
    from core.inference import torch_free

    monkeypatch.setattr(torch_free, "torch_absent", lambda: absent)
    missing = ModuleNotFoundError("No module named 'torch'", name = "torch")
    wrapped = RuntimeError("diffusers could not import")
    wrapped.__cause__ = missing
    for error in (missing, wrapped):
        said = failed_import_message(error, "Training", "own")
        assert said == (torch_free.torch_required_for("Training") if absent else "own")
    # An audio.cpp worker runs without PyTorch, so its own missing package keeps its name.
    other = ModuleNotFoundError("No module named 'numpy'", name = "numpy")
    assert failed_import_message(other, "This model") == f"Failed to import ML libraries: {other}"


def test_a_failed_import_names_a_library_that_was_refused_before_it(monkeypatch):
    late = ImportError("cannot import name 'NP_SUPPORTED_MODULES' from 'torch._dynamo.utils'")
    plain = f"Failed to import ML libraries: {late}"
    own = "Failed to import embedding libraries. Ensure they are installed."
    assert failed_import_message(late, "Training") == plain
    assert failed_import_message(late, "Training", own) == own

    file = r"C:\\site-packages\\numpy\\random\\_pcg64.cp313-win_arm64.pyd".replace("\\\\", "\\")
    hook = types.FunctionType(
        (lambda self, spec: None).__code__, {"_still_refused": [("numpy", file, 1.0)] * 2}
    )
    monkeypatch.setattr(
        code_integrity.importlib.machinery.ExtensionFileLoader, "create_module", hook
    )
    said = failed_import_message(late, "Training")
    assert said.startswith(plain) and said.count("_pcg64.cp313-win_arm64.pyd") == 1
    assert "Smart App Control" in said and "site-packages" not in said
    assert failed_import_message(late, "Training", own).startswith(f"{own} Windows Smart App")


def test_a_failed_import_that_is_a_refusal_itself_keeps_the_short_message():
    refused = ImportError("An Application Control policy has blocked this file.", name = "numpy")
    assert failed_import_message(refused, "Training").startswith(
        "Training is not available: Windows blocked"
    )


@pytest.mark.parametrize("python", [(3, 12), (3, 13)])
def test_a_refused_pytorch_dll_keeps_its_name_and_the_advice(monkeypatch, python):
    path = Path(__file__).resolve().parents[3] / "unsloth" / "_windows_refused_libraries.py"
    spec = importlib.util.spec_from_file_location("_hook_under_test", path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    monkeypatch.setattr(hook, "WAIT_FOR", frozenset())
    monkeypatch.setattr(hook, "_say", lambda text: None)
    monkeypatch.setattr(hook, "sys", types.SimpleNamespace(version_info = python))
    error = OSError(22, "An Application Control policy has blocked this file.")
    error.winerror = 4551

    def load():
        raise error

    file = r"C:\Users\x\site-packages\torch\lib\torch_cuda.dll"
    with pytest.raises(OSError) as refused:
        hook._try_again(load, error, "torch", file)
    said = failed_import_message(refused.value, "Training")
    assert said.startswith("Training is not available: Windows blocked a library (torch_cuda.dll)")
    assert ("a new environment with Python 3.13" in said) == (python == (3, 12))
    assert "site-packages" not in said and "Windows said" not in said


@pytest.mark.parametrize("wrapped", [False, True])
def test_picture_and_video_training_names_the_blocked_library_too(monkeypatch, wrapped):
    from core.training import diffusion_lora_trainer

    late = ImportError("cannot import name 'x' from 'torch'")
    error = RuntimeError("Failed to import diffusers.models") if wrapped else late
    if wrapped:
        error.__cause__ = late

    def fail(config):
        raise error

    def reported():
        events = queue.Queue()
        diffusion_lora_trainer.run_diffusion_training_process(
            event_queue = events, stop_queue = queue.Queue(), config = {}
        )
        event = events.get_nowait()
        assert event["message"] == event["error"]
        return event["error"]

    monkeypatch.setattr(diffusion_lora_trainer, "_config_from_dict", fail)
    assert reported() == str(error)
    monkeypatch.setattr(code_integrity, "_refused_in_this_process", lambda: ["_pcg64.pyd"])
    assert reported().startswith(f"{error}. Windows Smart App Control blocked _pcg64.pyd")
