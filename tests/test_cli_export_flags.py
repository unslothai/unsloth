# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth-cli.py: --save_gguf, --push_gguf and --push_model export without --save_model."""

import argparse
import contextlib
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "unsloth_legacy_cli_export_flags", Path(__file__).resolve().parents[1] / "unsloth-cli.py"
)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


class _RecordingModel:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name not in {
            "save_pretrained_gguf",
            "push_to_hub_gguf",
            "save_pretrained_merged",
            "push_to_hub_merged",
        }:
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, a, k))


def _export(is_mlx = False, **flags):
    args = dict(
        save_model = False,
        save_gguf = False,
        push_model = False,
        push_gguf = False,
        save_method = "merged_16bit",
        save_path = "model",
        quantization = ["q8_0"],
        hub_path = "hf/model",
        hub_token = "tok",
    )
    args.update(flags)
    model = _RecordingModel()
    cli._save_or_push_model(model, "tokenizer", argparse.Namespace(**args), is_mlx)
    return model.calls


@pytest.mark.parametrize(
    "flags, expected",
    [
        (dict(save_gguf = True), ["save_pretrained_gguf"]),
        (dict(push_gguf = True), ["push_to_hub_gguf"]),
        (dict(push_model = True), ["push_to_hub_merged"]),
        (dict(save_model = True), ["save_pretrained_merged"]),
        (dict(save_model = True, push_model = True), ["save_pretrained_merged", "push_to_hub_merged"]),
        (dict(save_gguf = True, push_gguf = True), ["save_pretrained_gguf", "push_to_hub_gguf"]),
        (dict(save_gguf = True, quantization = ["f16", "q8_0"]), ["save_pretrained_gguf"] * 2),
    ],
)
def test_each_export_flag_exports_on_its_own(flags, expected):
    assert [name for name, _, _ in _export(**flags)] == expected


@pytest.mark.parametrize(
    "quantization, exports",
    [
        ("q4_k_m", ["q4_k_m"]),
        (["q4_k_m"], ["q4_k_m"]),
        (["q4_k_m", "Q5_K_M"], [["q4_k_m", "Q5_K_M"]]),
        # The converter writes q8_0 / bf16 / f16 / f32 itself when asked for one alone.
        (["q8_0", "q4_k_m"], ["q8_0", "q4_k_m"]),
        (["bf16", "q4_k_m", "q5_k_m"], ["bf16", ["q4_k_m", "q5_k_m"]]),
        # The Modelfile names the last type, so it stays last.
        (["q4_k_m", "q8_0", "q5_k_m"], ["q8_0", ["q4_k_m", "q5_k_m"]]),
        (["q4_k_m", "q5_k_m", "q8_0"], [["q4_k_m", "q5_k_m"], "q8_0"]),
        (["quantized", "q4_k_m"], [["quantized", "q4_k_m"]]),
    ],
)
def test_types_made_by_llama_quantize_share_one_export(quantization, exports, capsys):
    calls = _export(save_gguf = True, push_gguf = True, quantization = quantization)
    for name in ("save_pretrained_gguf", "push_to_hub_gguf"):
        assert [k["quantization_method"] for n, _, k in calls if n == name] == exports
    assert calls[-1][0] == "push_to_hub_gguf"
    assert "Saving model with quantization method: " in capsys.readouterr().out


def test_a_packed_gguf_base_keeps_one_export_per_type():
    # One type at a time can merge into a copy of the source GGUF; a list goes through a 16-bit merge.
    model = _RecordingModel()
    model.config = argparse.Namespace(unsloth_gguf_packed = True)
    types = ["q4_k_m", "q5_k_m"]
    assert cli._group_quantization_methods(types, model) == types
    model.config.unsloth_gguf_packed = False
    assert cli._group_quantization_methods(types, model) == [types]


@pytest.mark.parametrize("message, split", [("Not enough disk space", True), ("401", False)])
def test_a_group_too_big_for_the_disk_is_pushed_one_type_at_a_time(message, split):
    pushed = []

    class Model:
        def push_to_hub_gguf(self, *args, quantization_method, token):
            if isinstance(quantization_method, list):
                raise RuntimeError(f"Failed to convert model to GGUF: RuntimeError: {message}")
            pushed.append(quantization_method)

    args = argparse.Namespace(hub_path = "hf/model", hub_token = "tok")
    with contextlib.nullcontext() if split else pytest.raises(RuntimeError, match = message):
        cli._push_gguf(Model(), "tokenizer", args, ["q4_k_m", "q5_k_m"])
    assert pushed == (["q4_k_m", "q5_k_m"] if split else [])


def test_push_only_routes_hub_path_token_and_method():
    [(_, gguf_args, gguf_kwargs)] = _export(push_gguf = True)
    assert gguf_args[0] == "hf/model"
    assert gguf_kwargs == {"quantization_method": "q8_0", "token": "tok"}
    [(_, merged_args, merged_kwargs)] = _export(push_model = True, save_method = "lora")
    assert merged_args == ("hf/model", "tokenizer", "lora")
    assert merged_kwargs == {"token": "tok"}


def test_mlx_push_model_alone_pushes():
    [(name, _, kwargs)] = _export(is_mlx = True, push_model = True)
    assert name == "save_pretrained_merged"
    assert kwargs["push_to_hub"] is True
    assert kwargs["repo_id"] == "hf/model"


def test_no_export_flag_warns_and_exports_nothing(capsys):
    assert _export() == []
    assert "not saved" in capsys.readouterr().out
