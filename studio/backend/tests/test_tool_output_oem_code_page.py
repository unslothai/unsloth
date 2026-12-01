# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows cmd and native programs write the OEM code page; Terminal and Python tool output must read it."""

from __future__ import annotations

import io
import sys

import pytest

from utils import child_stdio


def _decode(
    data: bytes,
    codec: str,
    chunk: int = 0,
) -> str:
    decoder = child_stdio.console_output_decoder(codec)("replace")
    if not chunk:
        return decoder.decode(data, final = True)
    out = "".join(decoder.decode(data[i : i + chunk]) for i in range(0, len(data), chunk))
    return out + decoder.decode(b"", final = True)


@pytest.mark.parametrize(
    "text, codec",
    [
        ("Directory of C:\\Users\\Zoë\\résumé.txt", "cp437"),
        ("Le fichier spécifié est introuvable.", "cp850"),
        ("Каталог: C:\\Пользователи", "cp866"),
        # 0x5C (a backslash in ASCII) is the trail byte of 表 in cp932.
        ("表示 C:\\ユーザー\\表.txt", "cp932"),
        # Much of GBK is valid UTF-8 byte for byte: 目录 is C4 BF C2 BC, which UTF-8 reads as "Ŀ¼".
        ("目录 C:\\用户", "cp936"),
    ],
)
def test_console_bytes_read_in_the_oem_code_page(text, codec):
    assert _decode(text.encode(codec) + b"\r\n", codec) == text + "\r\n"


def test_utf8_output_reads_as_before():
    text = "café 日本 🦥\nplain ascii\n"
    assert _decode(text.encode("utf-8"), "cp437") == text


def test_only_the_line_that_is_not_utf8_falls_back():
    data = "naïve\n".encode("utf-8") + "résumé\n".encode("cp437") + "日本\n".encode("utf-8")
    assert _decode(data, "cp437") == "naïve\nrésumé\n日本\n"


@pytest.mark.parametrize("codec", ["cp850", "cp936"])
@pytest.mark.parametrize("chunk", [1, 2, 7, 4096])
def test_a_streamed_pipe_reads_the_same_as_one_read(chunk, codec):
    data = ("é" * 5000 + "\n").encode("cp850") + "ü 日本\n".encode("utf-8") + "目录".encode("cp936")
    assert _decode(data, codec, chunk) == _decode(data, codec)
    assert _decode(data, "cp850", chunk).startswith("é" * 5000 + "\nü 日本\n")


def test_an_ascii_partial_line_streams_before_its_newline():
    decoder = child_stdio.console_output_decoder("cp437")("replace")
    assert decoder.decode(b"Downloading... 42%") == "Downloading... 42%"
    assert decoder.decode("é".encode("cp437")) == ""
    assert decoder.decode(b" done\n") == "é done\n"


def test_a_long_line_without_a_newline_is_not_held_forever():
    decoder = child_stdio.console_output_decoder("cp437")("replace")
    line = "é".encode("cp437") * (child_stdio._MAX_PENDING_LINE_BYTES + 1)
    assert decoder.decode(line) == "é" * len(line)


def test_a_progress_bar_redrawn_with_cr_streams():
    decoder = child_stdio.console_output_decoder("cp437")("replace")
    assert decoder.decode("\r 50%|█████".encode("utf-8")) == "\r 50%|"
    assert decoder.decode("\r100%|██████████".encode("utf-8")) == "█████\r100%|"


def test_a_long_utf8_line_cut_mid_character_stays_utf8():
    data = ("a" + "é" * child_stdio._MAX_PENDING_LINE_BYTES).encode("utf-8")
    assert _decode(data, "cp437", 8192) == data.decode("utf-8")


def test_bytes_no_code_page_can_read_never_raise():
    assert "\ufffd" in _decode(b"ok \x80 \x81\n", "cp932")


def test_other_platforms_read_plain_utf8(monkeypatch):
    monkeypatch.setattr(child_stdio, "_oem_codec", lambda: None)
    assert child_stdio.console_output_encoding() == "utf-8"


_WINDOWS = pytest.mark.skipif(
    sys.platform != "win32", reason = "the OEM code page is a Windows setting"
)


@_WINDOWS
def test_windows_pipes_read_through_the_console_codec():
    name = child_stdio.console_output_encoding()
    assert name == child_stdio.CONSOLE_OUTPUT_CODEC
    raw = "naïve\n".encode("utf-8") + "café\r\n".encode(child_stdio._oem_codec())
    pipe = io.TextIOWrapper(io.BytesIO(raw), encoding = name, errors = "replace")
    assert pipe.read() == "naïve\ncafé\n"


@pytest.fixture
def non_ascii_word():
    """A word the OEM code page holds, so cmd itself does not turn it into '?'."""
    codec = child_stdio._oem_codec()
    for word in ("café", "Каталог", "表示"):
        try:
            word.encode(codec)
        except (UnicodeEncodeError, TypeError):
            continue
        return word
    pytest.skip(f"no test word fits {codec}")


@_WINDOWS
def test_cmd_writes_a_pipe_that_plain_utf8_cannot_read(non_ascii_word):
    """Control: without it the cmd tests below would pass vacuously on a UTF-8 console."""
    import subprocess

    if child_stdio._oem_codec() == "utf-8":
        pytest.skip("OEM code page is UTF-8")
    raw = subprocess.run(
        ["cmd", "/d", "/c", f"echo {non_ascii_word}"],
        capture_output = True,
        stdin = subprocess.DEVNULL,
        creationflags = subprocess.CREATE_NO_WINDOW,
    ).stdout
    assert "\ufffd" in raw.decode("utf-8", "replace")
    assert raw.decode(child_stdio.console_output_encoding()).strip() == non_ascii_word


@_WINDOWS
def test_terminal_without_git_bash_reads_cmd_output(monkeypatch, non_ascii_word):
    from core.inference import tools

    # A PC without Git for Windows: every command runs through cmd.
    monkeypatch.setattr(tools, "_windows_bash", lambda: None)
    assert tools._terminal_profile() == "cmd_fallback"
    result = tools._bash_exec(f"echo {non_ascii_word}", timeout = 60)
    assert non_ascii_word in result, result
    assert "\ufffd" not in result


@_WINDOWS
def test_terminal_reads_a_native_program_run_from_git_bash(non_ascii_word):
    from core.inference import tools

    if tools._windows_bash() is None:
        pytest.skip("needs Git Bash")
    result = tools._bash_exec(f"cmd //d //c echo {non_ascii_word}", timeout = 60)
    assert non_ascii_word in result, result
    assert "\ufffd" not in result


@_WINDOWS
def test_python_tool_reads_a_native_program_it_starts(non_ascii_word):
    from core.inference import tools

    code = f"import os\nos.system('echo {non_ascii_word}')\nprint('{non_ascii_word}')\n"
    result = tools._python_exec(code, timeout = 60)
    assert result.count(non_ascii_word) == 2, result
    assert "\ufffd" not in result
