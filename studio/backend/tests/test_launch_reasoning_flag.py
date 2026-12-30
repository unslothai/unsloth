# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import pytest  # noqa: E402

from test_llama_cpp_placement import _backend, _launch  # noqa: E402

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.llama_cpp import (  # noqa: E402
    LlamaCppBackend,
    _build_launch_reasoning_args,
)
from core.inference.llama_server_args import strip_shadowing_flags  # noqa: E402

# b10909. The name-alike flags are deliberate: a substring match would misreport them.
MODERN_HELP = """usage: llama-server [options]

-m,    --model FNAME                    model path
--reasoning-format FORMAT               controls whether thought tags are allowed and/or extracted from the
                                        response, and in which format they're returned; one of:
                                        - none: leaves thoughts unparsed in `message.content`
-rea,  --reasoning [on|off|auto]        Use reasoning/thinking in the chat ('on', 'off', or 'auto', default:
                                        'auto' (detect from template))
                                        (env: LLAMA_ARG_REASONING)
--reasoning-effort LEVEL                reasoning effort level given to the chat template: 'default' to keep
                                        the template default,
--reasoning-budget N                    token budget for thinking: -1 for unrestricted, 0 for immediate end,
                                        N>0 for token budget (default: -1)
                                        (env: LLAMA_ARG_THINK_BUDGET)
--reasoning-preserve, --no-reasoning-preserve
                                        preserve reasoning trace in the full history, not just the last
                                        assistant message (default: enabled)
--chat-template-kwargs STRING           sets additional params for the json template parser, must be a valid
                                        JSON object
--jinja, --no-jinja                     whether to use jinja template engine for chat (default: disabled)
"""

OLD_HELP = """usage: llama-server [options]

-m,    --model FNAME                    model path
--reasoning-format FORMAT               controls whether thought tags are allowed and/or extracted from the
                                        response, and in which format they're returned; one of:
                                        - none: leaves thoughts unparsed in `message.content`
--reasoning-budget N                    controls the amount of thinking allowed; currently only one of: -1 for
                                        unrestricted thinking budget, or 0 to disable thinking (default: -1)
                                        (env: LLAMA_ARG_THINK_BUDGET)
--chat-template-kwargs STRING           sets additional params for the json template parser
--jinja, --no-jinja                     whether to use jinja template engine for chat (default: disabled)
"""

REMOVAL_STUB_HELP = """usage: llama-server [options]

-m,    --model FNAME                    model path
-rea,  --reasoning [on|off|auto]        (argument has been removed)
--chat-template-kwargs STRING           sets additional params for the json template parser
"""

MODERN_CAPS = {"supports_reasoning_flag": True}
OLD_CAPS = {"supports_reasoning_flag": False}


def _probe(
    tmp_path,
    monkeypatch,
    help_text,
    returncode = 0,
    stream = "stdout",
):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    completed = subprocess.CompletedProcess(
        args = [str(binary), "--help"],
        returncode = returncode,
        stdout = help_text if stream == "stdout" else "",
        stderr = help_text if stream == "stderr" else "",
    )
    monkeypatch.setattr(llama_cpp.subprocess, "run", lambda *a, **k: completed)
    LlamaCppBackend._capability_cache.clear()
    return LlamaCppBackend.probe_server_capabilities(str(binary))


class TestTheProbeReadsTheFlagAndNotItsNamesakes:
    def test_the_bundled_prebuilt_advertises_the_flag(self, tmp_path, monkeypatch):
        assert _probe(tmp_path, monkeypatch, MODERN_HELP)["supports_reasoning_flag"] is True

    def test_a_build_with_only_the_namesakes_does_not(self, tmp_path, monkeypatch):
        assert _probe(tmp_path, monkeypatch, OLD_HELP)["supports_reasoning_flag"] is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"help_text": "", "returncode": 0},
            {"help_text": "", "returncode": 1},
            {"help_text": "usage: llama-server [options]\n"},
            {"help_text": REMOVAL_STUB_HELP},
        ],
        ids = ["empty-help", "failed-probe", "usage-only", "removal-stub"],
    )
    def test_the_gate_is_closed_on_anything_but_a_positive_answer(
        self, tmp_path, monkeypatch, kwargs
    ):
        """Unlike --jinja, this gate must fail CLOSED: the flag aborts an old build."""
        assert _probe(tmp_path, monkeypatch, **kwargs)["supports_reasoning_flag"] is False

    def test_a_parsed_catalogue_counts_even_on_a_nonzero_exit(self, tmp_path, monkeypatch):
        """A nonzero exit after full help still counts; doubt goes in *_probe_inconclusive."""
        caps = _probe(tmp_path, monkeypatch, MODERN_HELP, returncode = 1)
        assert caps["supports_reasoning_flag"] == caps["supports_reasoning_budget"] is True
        assert caps["reasoning_budget_probe_inconclusive"] is True

    def test_a_missing_binary_reports_it_unsupported(self, tmp_path):
        caps = LlamaCppBackend.probe_server_capabilities(str(tmp_path / "nope"))
        assert caps["supports_reasoning_flag"] is False

    def test_the_flag_is_read_from_stderr_too(self, tmp_path, monkeypatch):
        caps = _probe(tmp_path, monkeypatch, MODERN_HELP, stream = "stderr")
        assert caps["supports_reasoning_flag"] is True


class TestOnlyTheDeprecatedKeyMoves:
    def test_thinking_on_becomes_the_flag_and_nothing_else_is_emitted(self):
        assert _build_launch_reasoning_args(MODERN_CAPS, {"enable_thinking": True}) == [
            "--reasoning",
            "on",
        ]

    def test_thinking_off_becomes_the_flag(self):
        assert _build_launch_reasoning_args(MODERN_CAPS, {"enable_thinking": False}) == [
            "--reasoning",
            "off",
        ]

    @pytest.mark.parametrize("preserve", [True, False])
    def test_preserve_thinking_stays_in_the_kwargs(self, preserve):
        """It is a template variable with no flag: #9096's default has to survive."""
        args = _build_launch_reasoning_args(
            MODERN_CAPS, {"enable_thinking": True, "preserve_thinking": preserve}
        )
        assert args[:2] == ["--reasoning", "on"]
        assert args[2] == "--chat-template-kwargs"
        assert json.loads(args[3]) == {"preserve_thinking": preserve}

    def test_a_reasoning_effort_ladder_is_untouched(self):
        """gpt-oss style never sets enable_thinking, so nothing is deprecated there."""
        kwargs = {"reasoning_effort": "high"}
        assert _build_launch_reasoning_args(MODERN_CAPS, kwargs) == [
            "--chat-template-kwargs",
            json.dumps(kwargs),
        ]

    def test_an_unrelated_future_key_is_untouched(self):
        kwargs = {"enable_thinking": False, "some_new_template_variable": "x"}
        args = _build_launch_reasoning_args(MODERN_CAPS, kwargs)
        assert args[:2] == ["--reasoning", "off"]
        assert json.loads(args[3]) == {"some_new_template_variable": "x"}

    def test_the_caller_s_dict_is_not_mutated(self):
        kwargs = {"enable_thinking": True}
        _build_launch_reasoning_args(MODERN_CAPS, kwargs)
        assert kwargs == {"enable_thinking": True}

    @pytest.mark.parametrize(
        "caps",
        [OLD_CAPS, {}, {"supports_reasoning_flag": None}],
        ids = ["old-build", "nothing-known", "unset"],
    )
    def test_without_the_flag_the_argv_is_what_main_emits(self, caps):
        kwargs = {"enable_thinking": True, "preserve_thinking": False}
        assert _build_launch_reasoning_args(caps, kwargs) == [
            "--chat-template-kwargs",
            json.dumps(kwargs),
        ]

    @pytest.mark.parametrize(
        "caps", [MODERN_CAPS, OLD_CAPS, {}], ids = ["modern", "old-build", "nothing-known"]
    )
    def test_an_empty_dict_still_goes_out_as_main_sends_it(self, caps):
        """The empty kwargs argument must still be appended, as main does."""
        assert _build_launch_reasoning_args(caps, {}) == ["--chat-template-kwargs", "{}"]


THINKING_TEMPLATE = (
    "{% if enable_thinking %}<think>\n{% endif %}"
    "{% if preserve_thinking %}{{ messages[0].reasoning_content }}{% endif %}"
    "{{ messages[0].content }}"
)
EFFORT_TEMPLATE = "{{ reasoning_effort }}{% if reasoning_effort == 'high' %}<think>{% endif %}"

OSES = {
    "linux": ("linux", False),
    "windows": ("win32", False),
    "wsl": ("linux", True),
    "macos": ("darwin", False),
}
VENDORS = ("nvidia", "amd", "cpu")


def _fake_torch(*, rocm: bool, device_count: int) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0+rocm6.2" if rocm else "2.11.0+cu130"
    version = types.ModuleType("torch.version")
    version.hip = "6.2.0" if rocm else None
    version.cuda = None if rocm else "13.0"
    torch.version = version
    torch.cuda = types.SimpleNamespace(
        is_available = lambda: device_count > 0,
        device_count = lambda: device_count,
    )
    return torch


def _launched(
    tmp_path,
    monkeypatch,
    *,
    os_label,
    vendor,
    modern,
    template,
    model_identifier = "test",
    architecture = None,
    gguf_template = None,
    extra_args = None,
):
    platform, is_wsl = OSES[os_label]
    monkeypatch.setattr(llama_cpp.sys, "platform", platform, raising = False)
    monkeypatch.setattr(llama_cpp, "_is_wsl", lambda: is_wsl, raising = False)
    if not hasattr(os, "uname"):
        machine = types.SimpleNamespace(machine = "x86_64")
        monkeypatch.setattr(os, "uname", lambda: machine, raising = False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _fake_torch(rocm = vendor == "amd", device_count = 0 if vendor == "cpu" else 1),
    )
    memory = [] if vendor == "cpu" else [(0, 24_000, 24_000)]
    backend, gguf = _backend(tmp_path, vulkan = False, memory = memory)
    backend._architecture = architecture
    if gguf_template is not None:
        # A silent plan runs on a copy, which has the template already; this stub would write to the original.
        backend._read_gguf_metadata = lambda _path: (
            llama_cpp._AS_AUTO_PLAN.silent
            or _embed_template(backend, gguf_template, model_identifier)
        )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: dict(MODERN_CAPS if modern else OLD_CAPS)),
    )
    captured = _launch(
        backend,
        gguf,
        model_identifier = model_identifier,
        n_ctx = 4096,
        chat_template_override = template,
        extra_args = tuple(extra_args) if extra_args else None,
    )
    return backend, captured["cmd"]


def _embed_template(backend, template, model_identifier):
    backend._chat_template = template
    flags = llama_cpp.detect_reasoning_flags(template, model_identifier)
    backend._supports_reasoning = flags["supports_reasoning"]
    backend._reasoning_style = flags["reasoning_style"]
    backend._reasoning_always_on = flags["reasoning_always_on"]
    backend._supports_preserve_thinking = flags["supports_preserve_thinking"]
    backend._preserve_thinking_default = flags["preserve_thinking_default"]


def _argv_for(tmp_path, monkeypatch, **kwargs):
    return _launched(tmp_path, monkeypatch, **kwargs)[1]


@pytest.mark.parametrize("source", ["env", "argv"])
@pytest.mark.parametrize("override_m3", [True, False])
def test_tool_healing_uses_the_launched_template(tmp_path, monkeypatch, source, override_m3):
    path = tmp_path / "own.jinja"
    m3, generic = "]<]minimax[>[", "<tool_call>"
    path.write_text(m3 if override_m3 else generic, encoding = "utf-8")
    if source == "env":
        monkeypatch.setenv("LLAMA_ARG_CHAT_TEMPLATE_FILE", str(path))
    backend, _ = _launched(
        tmp_path,
        monkeypatch,
        os_label = "linux",
        vendor = "cpu",
        modern = True,
        template = None,
        architecture = "minimax-m3",
        gguf_template = generic if override_m3 else m3,
        extra_args = ["--chat-template-file", str(path)] if source == "argv" else None,
    )
    path.unlink()
    assert (backend.passthrough_tool_format is not None) == override_m3


@pytest.mark.parametrize(
    "arch, model, enabled",
    [
        ("minimax-m3", "renamed.gguf", True),
        ("minimax_m3", "custom", True),
        (None, "unsloth/MiniMax-M3.1-Flash-GGUF", True),
        (None, "MiniMax-M30", False),
        (None, "MiniMax-M3/other.gguf", False),
        ("qwen3", "MiniMax-M3", False),
        ("minimax-m2", "MiniMax-M2", False),
        ("minimax-m4", "MiniMax-M4", False),
    ],
)
def test_only_m3_selects_the_native_healer(tmp_path, monkeypatch, arch, model, enabled):
    backend, _ = _launched(
        tmp_path,
        monkeypatch,
        os_label = "linux",
        vendor = "cpu",
        modern = True,
        template = None,
        gguf_template = "]<]minimax[>[",
        architecture = arch,
        model_identifier = model,
    )
    assert (backend.passthrough_tool_format is not None) == enabled


@pytest.fixture(autouse = True)
def _no_inherited_reasoning(monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_REASONING", raising = False)
    monkeypatch.delenv("LLAMA_ARG_REASONING_EFFORT", raising = False)
    monkeypatch.delenv("LLAMA_ARG_REASONING_PRESERVE", raising = False)
    monkeypatch.delenv("LLAMA_ARG_CHAT_TEMPLATE", raising = False)
    monkeypatch.delenv("LLAMA_ARG_CHAT_TEMPLATE_FILE", raising = False)


def _reasoning_slice(cmd: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(cmd):
        if cmd[i] in {"--reasoning", "--chat-template-kwargs"}:
            out.extend(cmd[i : i + 2])
            i += 2
            continue
        i += 1
    return out


_HOSTS = [(o, v) for o in OSES for v in VENDORS]


class TestTheRealLaunchOnEveryHost:
    @pytest.mark.parametrize("os_label,vendor", _HOSTS)
    def test_a_modern_build_gets_the_flag_and_keeps_the_preserve_kwarg(
        self, tmp_path, monkeypatch, os_label, vendor
    ):
        cmd = _argv_for(
            tmp_path,
            monkeypatch,
            os_label = os_label,
            vendor = vendor,
            modern = True,
            template = THINKING_TEMPLATE,
        )
        assert _reasoning_slice(cmd) == [
            "--reasoning",
            "on",
            "--chat-template-kwargs",
            '{"preserve_thinking": false}',
        ]
        assert cmd.count("--reasoning") == 1

    @pytest.mark.parametrize("os_label,vendor", _HOSTS)
    def test_an_old_build_never_sees_the_flag(self, tmp_path, monkeypatch, os_label, vendor):
        cmd = _argv_for(
            tmp_path,
            monkeypatch,
            os_label = os_label,
            vendor = vendor,
            modern = False,
            template = THINKING_TEMPLATE,
        )
        assert "--reasoning" not in cmd
        assert _reasoning_slice(cmd) == [
            "--chat-template-kwargs",
            '{"enable_thinking": true, "preserve_thinking": false}',
        ]

    @pytest.mark.parametrize("modern", [True, False], ids = ["modern", "old"])
    def test_an_effort_ladder_model_is_unchanged_on_both_vintages(
        self, tmp_path, monkeypatch, modern
    ):
        cmd = _argv_for(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = modern,
            template = EFFORT_TEMPLATE,
        )
        assert "--reasoning" not in cmd
        assert _reasoning_slice(cmd)[0] == "--chat-template-kwargs"
        assert "reasoning_effort" in _reasoning_slice(cmd)[1]


class TestAnInheritedReasoningModeIsHonoured:
    """The inherited reasoning env becomes the launch default, since argv would otherwise override it."""

    @pytest.mark.parametrize("modern", [True, False], ids = ["flag", "kwargs"])
    @pytest.mark.parametrize(
        "model_identifier,value,expected",
        [
            ("unsloth/Qwen3.6-35B-A3B-GGUF", "off", False),
            ("unsloth/Qwen3.6-35B-A3B-GGUF", "disabled", False),
            ("unsloth/Qwen3.5-9B-GGUF", "on", True),
            ("unsloth/Qwen3.5-9B-GGUF", "1", True),
            ("test", "false", False),
        ],
    )
    def test_on_or_off_overrides_the_default(
        self, tmp_path, monkeypatch, modern, model_identifier, value, expected
    ):
        monkeypatch.setenv("LLAMA_ARG_REASONING", value)
        backend, cmd = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = modern,
            template = THINKING_TEMPLATE,
            model_identifier = model_identifier,
        )
        if modern:
            assert _reasoning_slice(cmd)[:2] == ["--reasoning", "on" if expected else "off"]
        else:
            kwargs = json.loads(_reasoning_slice(cmd)[1])
            assert kwargs["enable_thinking"] is expected
        assert backend.reasoning_default is expected

    @pytest.mark.parametrize("modern", [True, False], ids = ["flag", "kwargs"])
    @pytest.mark.parametrize("value", [None, "auto", "-1"])
    @pytest.mark.parametrize(
        "model_identifier,expected",
        [("unsloth/Qwen3.6-35B-A3B-GGUF", True), ("unsloth/Qwen3.5-9B-GGUF", False)],
    )
    def test_auto_or_unset_keeps_the_model_default(
        self, tmp_path, monkeypatch, modern, value, model_identifier, expected
    ):
        if value is not None:
            monkeypatch.setenv("LLAMA_ARG_REASONING", value)
        backend, cmd = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = modern,
            template = THINKING_TEMPLATE,
            model_identifier = model_identifier,
        )
        thinking = "true" if expected else "false"
        if modern:
            assert _reasoning_slice(cmd) == [
                "--reasoning",
                "on" if expected else "off",
                "--chat-template-kwargs",
                '{"preserve_thinking": false}',
            ]
        else:
            assert _reasoning_slice(cmd) == [
                "--chat-template-kwargs",
                f'{{"enable_thinking": {thinking}, "preserve_thinking": false}}',
            ]
        assert backend.reasoning_default is expected

    @pytest.mark.parametrize(
        "reasoning,effort_env,effort,thinks",
        [
            ("on", None, "high", True),
            ("off", None, "low", True),
            ("off", "default", "low", True),
            ("auto", "medium", "medium", True),
            ("off", "medium", "medium", True),
            ("on", "none", "none", False),
            ("off", None, "off", False),
            ("off", None, "no_think", False),
        ],
    )
    def test_an_effort_ladder_takes_the_pinned_effort(
        self, tmp_path, monkeypatch, reasoning, effort_env, effort, thinks
    ):
        """Off maps to low like the chat toggle, which still thinks; a pinned effort wins."""
        monkeypatch.setenv("LLAMA_ARG_REASONING", reasoning)
        if effort_env is not None:
            monkeypatch.setenv("LLAMA_ARG_REASONING_EFFORT", effort_env)
        template = EFFORT_TEMPLATE
        if effort in ("off", "no_think"):
            template = (
                "{% if reasoning_effort not in ['high', 'low', 'OFF'] %}"
                "{{ raise_exception('effort') }}{% endif %}"
            ).replace("OFF", effort)
        backend, cmd = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = True,
            template = template,
        )
        assert "--reasoning" not in cmd
        assert json.loads(_reasoning_slice(cmd)[1]) == {"reasoning_effort": effort}
        assert backend.reasoning_default is thinks

    @pytest.mark.parametrize(
        "effort_env,effort,thinks", [("medium", 0.7, True), ("none", 0.0, False)]
    )
    def test_an_inkling_ladder_coerces_the_pinned_effort(
        self, tmp_path, monkeypatch, effort_env, effort, thinks
    ):
        monkeypatch.setenv("LLAMA_ARG_REASONING_EFFORT", effort_env)
        backend, cmd = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = True,
            template = EFFORT_TEMPLATE,
            architecture = "inkling",
        )
        assert json.loads(_reasoning_slice(cmd)[1]) == {"reasoning_effort": effort}
        assert backend.reasoning_default is thinks


QWEN38 = "unsloth/Qwen3.8-27B-GGUF"
_HISTORY_TEMPLATE = (
    "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}"
    "{% if PRESERVE %}{{ m.reasoning_content }}{% endif %}{{ m.content }}{% endfor %}"
)
KEEPS_TEMPLATE = _HISTORY_TEMPLATE.replace(
    "PRESERVE", "preserve_thinking is undefined or preserve_thinking is true"
)
DROPS_TEMPLATE = _HISTORY_TEMPLATE.replace("PRESERVE", "preserve_thinking|default(false)")


class TestThePreserveThinkingLaunchDefault:
    """The preserve_thinking kwarg beats --[no-]reasoning-preserve, so it must follow flag and template (#15115)."""

    def _preserve(self, tmp_path, monkeypatch, **kwargs):
        kwargs.setdefault("model_identifier", QWEN38)
        kwargs.setdefault("os_label", "linux")
        backend, cmd = _launched(tmp_path, monkeypatch, vendor = "nvidia", modern = True, **kwargs)
        kwargs_json = json.loads(_reasoning_slice(cmd)[3])
        assert kwargs_json["preserve_thinking"] is backend.preserve_thinking_default
        return backend.preserve_thinking_default

    @pytest.mark.parametrize("os_label", list(OSES))
    @pytest.mark.parametrize("model_identifier", [QWEN38, "test"])
    def test_a_models_own_template_decides_whatever_its_name(
        self, tmp_path, monkeypatch, model_identifier, os_label
    ):
        for template, kept in (
            (KEEPS_TEMPLATE, True),
            (DROPS_TEMPLATE, True),
            (THINKING_TEMPLATE, False),
        ):
            assert (
                self._preserve(
                    tmp_path,
                    monkeypatch,
                    template = None,
                    gguf_template = template,
                    model_identifier = model_identifier,
                    os_label = os_label,
                )
                is kept
            )

    @pytest.mark.parametrize("name", ["gemma-4.jinja", "gemma-4-edge.jinja"])
    def test_one_that_keeps_only_the_thoughts_of_calls_stays_off(self, tmp_path, monkeypatch, name):
        from core.inference.chat_templates import load_bundled_chat_template
        assert not self._preserve(
            tmp_path,
            monkeypatch,
            template = load_bundled_chat_template(name),
            model_identifier = "unsloth/gemma-4-E2B-it-GGUF",
        )

    @pytest.mark.parametrize(
        "always, override, told",
        [
            (KEEPS_TEMPLATE, False, True),
            # llama.cpp keeps them unless it is told not to, so a request without the field still has them.
            (THINKING_TEMPLATE, False, None),
            (DROPS_TEMPLATE, True, False),
        ],
    )
    def test_what_a_template_that_always_thinks_is_launched_with(
        self, tmp_path, monkeypatch, always, override, told
    ):
        always = "<think></think>" + always.replace("enable_thinking", "false")
        backend, cmd = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = True,
            **({"template": always} if override else {"template": None, "gguf_template": always}),
        )
        assert backend.reasoning_always_on and backend.preserve_thinking_default is bool(told)
        sent = _reasoning_slice(cmd)
        assert "--reasoning" not in cmd and bool(sent) is (told is not None)
        assert not sent or json.loads(sent[1]) == {"preserve_thinking": told}

    def test_an_override_defaulting_off_turns_the_qwen38_default_off(self, tmp_path, monkeypatch):
        assert not self._preserve(tmp_path, monkeypatch, template = DROPS_TEMPLATE)

    @pytest.mark.parametrize("model_identifier", [QWEN38, "test"])
    def test_an_override_defaulting_on_keeps_it_on(self, tmp_path, monkeypatch, model_identifier):
        assert self._preserve(
            tmp_path, monkeypatch, template = KEEPS_TEMPLATE, model_identifier = model_identifier
        )

    def test_an_unrenderable_override_gets_the_off_default(self, tmp_path, monkeypatch):
        assert not self._preserve(
            tmp_path, monkeypatch, template = THINKING_TEMPLATE + "{{ raise_exception('x') }}"
        )

    @pytest.mark.parametrize("flag", ["--no-reasoning-preserve", "--no_reasoning_preserve"])
    def test_no_reasoning_preserve_turns_the_qwen38_default_off(self, tmp_path, monkeypatch, flag):
        assert not self._preserve(
            tmp_path,
            monkeypatch,
            template = None,
            gguf_template = KEEPS_TEMPLATE,
            extra_args = [flag],
        )

    @pytest.mark.parametrize(
        "template, extra_args, added",
        [
            (DROPS_TEMPLATE, [], True),
            (KEEPS_TEMPLATE, [], False),
            (DROPS_TEMPLATE, ["--reasoning-preserve"], False),
            ("<think></think>" + DROPS_TEMPLATE.replace("enable_thinking", "false"), [], False),
        ],
    )
    def test_whose_default_it_is_is_known(self, tmp_path, monkeypatch, template, extra_args, added):
        backend, _ = _launched(
            tmp_path,
            monkeypatch,
            os_label = "linux",
            vendor = "nvidia",
            modern = True,
            template = None,
            gguf_template = template,
            extra_args = extra_args,
        )
        assert backend.preserve_thinking_default
        assert backend._adds_earlier_thoughts is added

    def test_reasoning_preserve_turns_it_on_for_an_override(self, tmp_path, monkeypatch):
        assert self._preserve(
            tmp_path,
            monkeypatch,
            template = THINKING_TEMPLATE,
            model_identifier = "test",
            extra_args = ["--reasoning-preserve"],
        )

    def test_the_last_flag_wins(self, tmp_path, monkeypatch):
        assert not self._preserve(
            tmp_path,
            monkeypatch,
            template = None,
            gguf_template = KEEPS_TEMPLATE,
            extra_args = ["--reasoning-preserve", "--no-reasoning-preserve"],
        )

    @pytest.mark.parametrize("value,expected", [("0", False), ("off", False), ("1", True)])
    def test_the_inherited_env_is_honoured(self, tmp_path, monkeypatch, value, expected):
        monkeypatch.setenv("LLAMA_ARG_REASONING_PRESERVE", value)
        assert (
            self._preserve(
                tmp_path,
                monkeypatch,
                template = THINKING_TEMPLATE,
                model_identifier = "test",
            )
            is expected
        )

    def test_the_extras_beat_the_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LLAMA_ARG_REASONING_PRESERVE", "0")
        assert self._preserve(
            tmp_path,
            monkeypatch,
            template = None,
            gguf_template = KEEPS_TEMPLATE,
            extra_args = ["--reasoning-preserve"],
        )

    @pytest.mark.parametrize("given", ["file", "inline", "env file", "env"])
    @pytest.mark.parametrize("model_keeps", [True, False])
    def test_the_users_own_template_decides(self, tmp_path, monkeypatch, given, model_keeps):
        model, own = (KEEPS_TEMPLATE, DROPS_TEMPLATE)[:: 1 if model_keeps else -1]
        path = tmp_path / "own.jinja"
        path.write_text(own, encoding = "utf-8")
        extra_args = {
            "file": ["--chat-template", model, "--chat-template-file", str(path)],
            "inline": [f"--chat-template={own}"],
        }.get(given)
        if given == "env file":
            monkeypatch.setenv("LLAMA_ARG_CHAT_TEMPLATE_FILE", str(path))
        elif given == "env":
            monkeypatch.setenv("LLAMA_ARG_CHAT_TEMPLATE", own)
        kept = self._preserve(
            tmp_path, monkeypatch, template = None, gguf_template = model, extra_args = extra_args
        )
        assert kept is not model_keeps

    def test_an_unreadable_template_file_gets_the_off_default(self, tmp_path, monkeypatch):
        assert not self._preserve(
            tmp_path,
            monkeypatch,
            template = None,
            gguf_template = KEEPS_TEMPLATE,
            extra_args = ["--chat-template-file", str(tmp_path / "missing.jinja")],
        )


@pytest.mark.parametrize(
    "body",
    [
        "{% set r = range(99999) %}{% for a in r %}{% for b in r %}{% endfor %}{% endfor %}",
        "{{ 9 ** (9 ** 9) }}",
    ],
)
def test_a_template_that_never_finishes_does_not_hold_up_the_load(body):
    from core.inference.chat_template_helpers import render_template_probe

    with pytest.raises((TimeoutError, ValueError)):
        render_template_probe(body, timeout = 0.2)
    for _ in range(100):
        if not any(t.name == "chat-template-probe" for t in threading.enumerate()):
            break
        time.sleep(0.05)
    else:
        pytest.fail("the render is still running")
    assert render_template_probe("{{ 2 ** 3 }}{{ x }}", x = "y") == "8y"


class TestInheritedExtrasTreatBothSpellingsAlike:
    """An inherited template override is appended last and would win, so both spellings must be stripped."""

    @pytest.mark.parametrize(
        "args",
        [
            ["--reasoning", "off"],
            ["--reasoning=off"],
            ["-rea", "off"],
            ["--chat-template-kwargs", '{"enable_thinking": false}'],
        ],
    )
    def test_a_template_override_strips_the_inherited_default(self, args):
        assert strip_shadowing_flags([*args, "--threads", "8"], strip_template = True) == [
            "--threads",
            "8",
        ]

    @pytest.mark.parametrize(
        "args",
        [["--reasoning", "off"], ["--chat-template-kwargs", '{"enable_thinking": false}']],
    )
    def test_without_a_template_override_both_survive(self, args):
        assert strip_shadowing_flags([*args], strip_template = False) == args
