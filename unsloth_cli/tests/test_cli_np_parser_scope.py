# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attached -np values are a run option, not a rewrite of arbitrary argv values."""

import sys

import pytest
import typer
from typer.main import get_command

import unsloth_cli


def _entry_args(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["unsloth", *args])
    monkeypatch.setattr(unsloth_cli, "_entry_point_prepared", False)
    monkeypatch.setattr(unsloth_cli, "_reconfigure_entry_point_streams", lambda: None)
    monkeypatch.setattr(unsloth_cli, "_drop_unwritable_ssl_keylog_file", lambda: None)
    unsloth_cli._prepare_entry_point()
    return sys.argv[1:]


@pytest.mark.parametrize(
    "args",
    [
        ["inference", "model", "hello", "--system-prompt", "-np8"],
        ["chat", "model", "--system-prompt", "-np8"],
    ],
)
def test_non_run_system_prompt_is_not_rewritten(monkeypatch, args):
    actual = _entry_args(monkeypatch, args)
    command = get_command(unsloth_cli.app).commands[args[0]]
    with command.make_context(args[0], actual[1:]) as ctx:
        assert ctx.params["system_prompt"] == "-np8"
    assert actual == args


def _run_context(subcommand, args):
    root = get_command(unsloth_cli.app)
    cmd = (
        root.commands["run"] if subcommand == ("run",) else root.commands["studio"].commands["run"]
    )
    return cmd.make_context("run", args)


@pytest.mark.parametrize("subcommand", [("run",), ("studio", "run")])
def test_run_parser_accepts_attached_np_without_entrypoint_rewrite(subcommand):
    with _run_context(subcommand, ["--model", "X", "-np8"]) as ctx:
        assert ctx.params["parallel"] == 8
        assert ctx.params["port"] == 8888


@pytest.mark.parametrize("subcommand", [("run",), ("studio", "run")])
@pytest.mark.parametrize("model_args", [["--model", "-np8"], ["--model=-np8"]])
def test_run_keeps_model_value_that_looks_like_attached_np(monkeypatch, subcommand, model_args):
    args = [*subcommand, *model_args, "-np16"]
    actual = _entry_args(monkeypatch, args)
    with _run_context(subcommand, actual[len(subcommand) :]) as ctx:
        assert ctx.params["model"] == "-np8"
        assert ctx.params["parallel"] == 16
        assert ctx.params["port"] == 8888


@pytest.mark.parametrize("subcommand", [("run",), ("studio", "run")])
def test_run_does_not_rewrite_positional_tail_after_double_dash(subcommand):
    with _run_context(subcommand, ["--model", "X", "--", "-np8"]) as ctx:
        assert ctx.params["port"] == 8888
        assert "-np8" in ctx.args


@pytest.mark.parametrize(
    ("flags", "slots"),
    [(["-np", "8"], 8), (["-np=8"], 8), (["-np+8"], 8), (["-np8", "-np16"], 16)],
)
def test_run_keeps_parallel_spellings(flags, slots):
    with _run_context(("run",), ["--model", "X", *flags]) as ctx:
        assert ctx.params["parallel"] == slots
        assert ctx.params["port"] == 8888


@pytest.mark.parametrize("flag", ["-np-1", "-np8x", "-np-1foo"])
def test_run_reports_a_malformed_attached_parallel_value(flag):
    with pytest.raises(typer.BadParameter) as error:
        _run_context(("run",), ["--model", "X", flag])
    assert error.value.param.name == "parallel"


def test_run_keeps_unknown_np_prefix_flag_as_passthrough():
    with _run_context(("run",), ["--model", "X", "-npfoo"]) as ctx:
        assert ctx.args == ["-npfoo"]
        assert ctx.params["port"] == 8888
