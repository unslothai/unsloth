# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What stable-diffusion.cpp prints reaches Studio's log, without the user's prompt."""

import sys

import pytest

from core.inference import sd_cpp_log
from core.inference.sd_cpp_log import EngineLog
from core.inference.sd_cpp_server import SdCppServer

PROMPT = "a red fox under the northern lights\nwith an error in the sky"


class _Lines:
    def __init__(self):
        self.said = []

    def __getattr__(self, level):
        return lambda text, *args: self.said.append((level, text % args))


@pytest.fixture
def said(monkeypatch):
    lines = _Lines()
    monkeypatch.setattr(sd_cpp_log, "logger", lines)
    return lines.said


def _feed(*lines, texts = (PROMPT,)):
    log = EngineLog("sd-server")
    log.hide(texts)
    for line in lines:
        log.feed(line)


def test_warnings_and_errors_are_said_at_once_and_the_rest_is_debug(said):
    _feed(
        "[I] loading model from 'z.gguf' --- stable-diffusion.cpp:301",
        "[W] clip_l text encoder not found! --- conditioner.hpp:1139",
        "[W] clip_l text encoder not found! --- conditioner.hpp:1139",
        "[ERROR] ggml_extend.hpp:83   - vk::Queue::submit: ErrorDeviceLost",
    )
    assert [level for level, _ in said] == ["debug", "warning", "error"]
    assert said[2][1] == (
        "[sd-server] [ERROR] ggml_extend.hpp:83   - vk::Queue::submit: ErrorDeviceLost"
    )


def test_a_crash_line_without_a_level_is_a_warning(said):
    _feed("  |==>   | 3/20 - 1.20s/it", "ggml-vulkan.cpp:5071: GGML_ASSERT(buf) failed")
    assert [level for level, _ in said] == ["debug", "warning"]


@pytest.mark.parametrize(
    "lines",
    [
        ["[V] parse 'a red fox' to [['a red fox', 1], ] --- conditioner.hpp:414"],
        ['[V] split prompt "a red fox" to 4 tokens ["a</w>", ] --- bpe_tokenizer.cpp:245'],
        [
            "[D] SDGenerationParams {",
            '  prompt: "a red',
            'fox failed"',
            "} --- routes_sdapi.cpp:595",
        ],
        ['[E] json parse failed {"prompt": "a red', 'fox"} --- common.cpp:2242'],
        ["[DEBUG] main.cpp:785  - SDGenerationParams {", '  "a red', "fox error", "}"],
        ["[W] odd: with an error in the sky --- a.cpp:1"],
    ],
)
def test_prompt_text_is_never_logged(said, lines):
    _feed(*lines)
    text = "\n".join(line for _, line in said)
    assert "fox" not in text and "in the sky" not in text and "a red" not in text


def test_the_line_after_a_long_message_is_logged_again(said):
    _feed("[D] Params {", "  steps: 4", "} --- main.cpp:96", "[W] low memory --- a.cpp:2")
    assert said[-1] == ("warning", "[sd-server] [W] low memory --- a.cpp:2")


def test_a_real_engine_process_reaches_the_log(said, tmp_path):
    import subprocess

    code = "print('[I] starts --- a.cpp:1'); print('[E] device lost --- b.cpp:2')"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout = subprocess.PIPE, text = True)
    SdCppServer(str(tmp_path / "sd-server"))._drain_stdout(proc)
    proc.wait()
    assert said == [
        ("debug", "[sd-server] [I] starts --- a.cpp:1"),
        ("error", "[sd-server] [E] device lost --- b.cpp:2"),
    ]
