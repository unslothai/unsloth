# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

import unsloth.models.packed_expert_loader as loader


def _zoo(count, summary):
    calls = []

    def quantize(
        model,
        fmt,
        summary = None,
    ):
        calls.append(fmt)
        if summary is not None:
            summary.update(summary_out)
        return count

    summary_out = summary
    return types.SimpleNamespace(
        experts_quantize_format = lambda: "nvfp4",
        quantize_moe_expert_stacks = quantize,
    ), calls


def _run(monkeypatch, capsys, count, summary):
    zoo, calls = _zoo(count, summary)
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.setattr(loader, "_expert_preloads", lambda model: None)
    monkeypatch.setattr(loader, "_restore_expert_preloads", lambda preloaded: None)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    assert loader.quantize_moe_experts_if_requested(object()) == count
    assert calls == ["nvfp4"]
    return capsys.readouterr().out


def test_summary_printed_when_nothing_converted(monkeypatch, capsys):
    out = _run(
        monkeypatch,
        capsys,
        0,
        {
            "converted": 0,
            "dense": {"unknown layout": [4, 3 * 2**30]},
            "unrouted": [],
        },
    )
    assert "left 4 routed-expert stacks (3.00 GiB) in 16 bit: unknown layout." in out


def test_summary_lists_converted_and_dense(monkeypatch, capsys):
    out = _run(
        monkeypatch,
        capsys,
        2,
        {
            "converted": 2,
            "dense": {"NF4 routing failed": [2, 2**29]},
            "unrouted": ["model.layers.3.mlp.experts: RuntimeError: no"],
        },
    )
    assert "quantized 2 16-bit routed-expert stacks to NVFP4" in out
    assert "(0.50 GiB) in 16 bit: NF4 routing failed." in out
    assert "could not be routed (model.layers.3.mlp.experts: RuntimeError: no)" in out


def test_no_candidates_says_so(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, 0, {"converted": 0, "dense": {}, "unrouted": []})
    assert "found no frozen 16-bit routed-expert stacks" in out


def test_older_zoo_without_summary(monkeypatch, capsys):
    zoo = types.SimpleNamespace(
        experts_quantize_format = lambda: "nvfp4",
        quantize_moe_expert_stacks = lambda model, fmt: 3,
    )
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.setattr(loader, "_expert_preloads", lambda model: None)
    monkeypatch.setattr(loader, "_restore_expert_preloads", lambda preloaded: None)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    assert loader.quantize_moe_experts_if_requested(object()) == 3
    assert "quantized 3 16-bit routed-expert stacks" in capsys.readouterr().out


EXPERTS = ["model.layers.0.mlp.experts", "model.layers.1.mlp.experts"]


@pytest.mark.parametrize(
    "device_map, offloads",
    [
        # accelerate hooks every descendant of an offloaded key, so a GPU child under a CPU parent still offloads.
        ({"model": "cpu", "model.layers": 0}, True),
        ({"model": 0, "model.layers.1.mlp": "cpu"}, True),
        ({"model.layers.0.mlp.experts.gate_up_proj": "cpu", "": 0}, True),
        ({"model": 0, "lm_head": "cpu"}, False),
        ({"": "cpu"}, False),
        ({"model": "meta"}, True),
        ("auto", False),
    ],
)
def test_offloads(device_map, offloads):
    assert loader._offloads(device_map, EXPERTS) is offloads


def test_older_zoo_count_zero_claims_nothing(monkeypatch, capsys):
    zoo = types.SimpleNamespace(
        experts_quantize_format = lambda: "nvfp4",
        quantize_moe_expert_stacks = lambda model, fmt: 0,
    )
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.setattr(loader, "_expert_preloads", lambda model: None)
    monkeypatch.setattr(loader, "_restore_expert_preloads", lambda preloaded: None)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    assert loader.quantize_moe_experts_if_requested(object()) == 0
    assert "found no" not in capsys.readouterr().out
