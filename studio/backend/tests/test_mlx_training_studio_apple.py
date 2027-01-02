# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Real _run_mlx_training runs, on Apple Silicon only."""

from __future__ import annotations

import json
import math
import platform
import queue
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(
        sys.platform != "darwin" or platform.machine() != "arm64",
        reason = "MLX runs on Apple Silicon only",
    ),
    pytest.mark.allow_network,
]

_TINY = "mlx-community/SmolLM-135M-Instruct-4bit"


class _Events:
    def __init__(self):
        self.events = []

    def put(self, event):
        self.events.append(event)

    def of(self, kind):
        return [e for e in self.events if e.get("type") == kind]

    def statuses(self):
        return [e.get("status_message") or "" for e in self.of("status")]


def _rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    with path.open("w", encoding = "utf-8") as f:
        for i in range(16):
            f.write(
                json.dumps(
                    {
                        "instruction": f"Add {i} and {i}.",
                        "input": "",
                        "output": f"{i} plus {i} is {2 * i}.",
                        "text": f"Row {i}: the number {i} doubled is {2 * i}.",
                    }
                )
                + "\n"
            )
    return path


def _train(tmp_path, name, **overrides):
    pytest.importorskip("mlx_lm")
    pytest.importorskip("unsloth_zoo.mlx.loader")
    import core.training.worker as worker

    config = {
        "model_name": _TINY,
        "training_type": "LoRA/QLoRA",
        "load_in_4bit": True,
        "max_seq_length": 128,
        "max_steps": 2,
        "num_epochs": 1,
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "learning_rate": "2e-4",
        "warmup_steps": 0,
        "eval_steps": 0,
        "save_steps": 0,
        "lora_r": 8,
        "lora_alpha": 16,
        "random_seed": 3407,
        "output_dir": str(tmp_path / name),
        "allow_external_output_dir": True,
        "local_datasets": [str(_rows(tmp_path))],
        **overrides,
    }
    events = _Events()
    worker._run_mlx_training(events, queue.Queue(), config)
    assert not events.of("error"), events.of("error")
    complete = events.of("complete")
    assert complete and complete[-1].get("output_dir"), events.events[-5:]
    losses = [e.get("loss") for e in events.of("progress") if e.get("loss") is not None]
    assert losses and all(math.isfinite(loss) for loss in losses), losses
    return events, complete[-1]["output_dir"]


def test_mlx_continued_pretraining_on_a_4bit_checkpoint(tmp_path):
    events, _ = _train(
        tmp_path,
        "cpt",
        training_type = "Continued Pretraining",
        target_modules = ["q_proj", "v_proj", "embed_tokens", "lm_head"],
    )
    assert any("continued pretraining" in s for s in events.statuses())
    # The quantized embedding cannot train in full; the run says so instead of failing in zoo.
    assert any("embed_tokens" in e.get("message", "") for e in events.of("warning"))


def test_mlx_lora_continues_from_its_saved_adapter(tmp_path):
    _, adapter_dir = _train(tmp_path, "first")
    events, _ = _train(
        tmp_path,
        "second",
        model_name = adapter_dir,
        model_format = "adapter",
    )
    statuses = events.statuses()
    assert any("Continuing from existing LoRA adapters" in s for s in statuses), statuses
    assert not any("Configuring LoRA adapters" in s for s in statuses), statuses


def test_mlx_streams_a_hub_dataset(tmp_path):
    events, _ = _train(
        tmp_path,
        "stream",
        local_datasets = None,
        hf_dataset = "yahma/alpaca-cleaned",
        dataset_streaming = True,
    )
    assert any("Streaming dataset" in s for s in events.statuses())


def test_mlx_streams_a_local_dataset(tmp_path):
    rows = _rows(tmp_path)
    evals = tmp_path / "eval.jsonl"
    evals.write_bytes(rows.read_bytes())
    events, _ = _train(
        tmp_path,
        "stream_local",
        local_eval_datasets = [str(evals)],
        eval_steps = 0.5,
        dataset_streaming = True,
    )
    assert any("Streaming local files" in s for s in events.statuses())


def _chats(tmp_path, cut):
    """10 chats that fit, and `cut` more whose answer starts past the maximum length."""
    path = tmp_path / f"chats_{cut}.jsonl"
    rows = [
        (f"Add {i} and {i}. " + "Be brief. " * (200 if i >= 10 else 0), f"It is {2 * i}.")
        for i in range(10 + cut)
    ]
    with path.open("w", encoding = "utf-8") as f:
        for question, answer in rows:
            turns = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
            f.write(json.dumps({"messages": turns}) + "\n")
    return path


def _train_chats(tmp_path, name, cut, **overrides):
    return _train(
        tmp_path,
        name,
        local_datasets = [str(_chats(tmp_path, cut))],
        train_on_completions = True,
        batch_size = 2,
        gradient_accumulation_steps = 2,
        **{"max_steps": 0, **overrides},
    )


def _curve(events):
    steps = [e for e in events.of("progress") if e.get("loss") is not None]
    return [(e["step"], e["total_steps"], e["loss"], e["learning_rate"]) for e in steps]


def test_mlx_epochs_count_only_the_chats_that_are_left(tmp_path):
    schedule = {"num_epochs": 2, "warmup_steps": None, "warmup_ratio": 0.5}
    dropped, _ = _train_chats(tmp_path, "dropped", 3, **schedule)
    clean, _ = _train_chats(tmp_path, "clean", 0, **schedule)

    assert [step[:2] for step in _curve(dropped)] == [(i, 6) for i in range(1, 7)]
    assert dropped.of("progress")[-1]["epoch"] == 2
    for ours, wanted in zip(_curve(dropped), _curve(clean), strict = True):
        assert ours == pytest.approx(wanted, rel = 1e-4)


def test_mlx_fixed_steps_ignore_the_chats_that_were_left_out(tmp_path):
    events, _ = _train_chats(tmp_path, "fixed", 3, max_steps = 4)
    assert [step[:2] for step in _curve(events)] == [(i, 4) for i in range(1, 5)]


@pytest.mark.parametrize("masks", [False, True])
def test_mlx_trains_a_prompt_completion_pair_as_the_chat_it_shows(tmp_path, masks):
    pairs = [(f"Add {i} and {i}.", f"{i} plus {i} is {2 * i}.") for i in range(8)]
    files = {
        "pair": [{"prompt": p, "completion": c} for p, c in pairs],
        "chat": [
            {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": c}]}
            for p, c in pairs
        ],
    }
    curves = {}
    for name, rows in files.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
        events, _ = _train(
            tmp_path,
            name,
            local_datasets = [str(path)],
            format_type = "auto",
            train_on_completions = masks,
            max_steps = 4,
        )
        curves[name] = [step[2] for step in _curve(events)]
    assert len(curves["pair"]) == 4
    assert curves["pair"] == pytest.approx(curves["chat"], rel = 1e-4)


@pytest.mark.parametrize("streaming", [False, True])
def test_mlx_masks_uploaded_token_ids_as_the_chats_they_show(tmp_path, streaming):
    from transformers import AutoTokenizer

    import core.training.worker as worker

    if not worker._mlx_zoo_masks_token_ids():
        pytest.skip("this unsloth-zoo cannot mask token ids")
    tokenizer = AutoTokenizer.from_pretrained(_TINY)
    chats = _chats(tmp_path, 0)
    texts = [
        tokenizer.apply_chat_template(json.loads(line)["messages"], tokenize = False)
        for line in chats.read_text(encoding = "utf-8").splitlines()
    ]
    encode = lambda text: tokenizer.encode(text, add_special_tokens = False)  # noqa: E731
    plain = encode("No chat, but its labels say what to train.")
    files = {
        "tokens": [{"input_ids": encode(text)} for text in texts],
        "labelled": [{"input_ids": plain, "labels": plain}] * 2,
    }
    for name, rows in files.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8"
        )
    curves = {}
    for name, path in (("messages", chats), ("tokens", tmp_path / "tokens.jsonl")):
        evaluates = name == "tokens" and not streaming
        extra = {"local_eval_datasets": [str(tmp_path / "labelled.jsonl")]} if evaluates else {}
        events, _ = _train(
            tmp_path,
            name,
            local_datasets = [str(path)],
            format_type = "auto",
            train_on_completions = True,
            batch_size = 2,
            max_steps = 3,
            eval_steps = 1 if evaluates else 0,
            dataset_streaming = streaming,
            **extra,
        )
        curves[name] = [step[2] for step in _curve(events)]
        assert not any("completions" in e.get("message", "") for e in events.of("warning"))
    assert len(curves["tokens"]) == 3
    assert curves["tokens"] == pytest.approx(curves["messages"], rel = 1e-4)
