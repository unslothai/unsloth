# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Image rows and text rows in one GRPO / RLOO batch. TRL hands the processor None for a text row, which the image
processors reject, and a micro-batch of text rows only reaches the model with empty image tensors."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
pytest.importorskip("peft")

REPO = Path(__file__).resolve().parents[1]
SKIP = 77
IMAGE = "image"


def _source(trainer, method):
    path = Path(trl.__file__).parent / "trainer" / f"{trainer}_trainer.py"
    if not path.exists() or f"def {method}(" not in path.read_text(encoding = "utf-8"):
        pytest.skip(f"this TRL has no {trainer} {method}")
    source = path.read_text(encoding = "utf-8")
    start = source.index(f"    def {method}(")
    end = source.find("\n    def ", start + 10)
    return source[start : end if end != -1 else None]


@pytest.mark.parametrize("trainer", ["grpo", "rloo", "distillation"])
def test_text_rows_become_empty_lists(trainer):
    from unsloth.models.rl_replacements import RL_FUNCTIONS, rl_trainer_text_rows_in_image_batch

    assert rl_trainer_text_rows_in_image_batch in RL_FUNCTIONS[f"{trainer}_trainer"]
    source = _source(trainer, "_generate_and_score_completions")
    if "num_images = [" not in source:
        pytest.skip("TRL < 0.24 has its own image path")
    patched = rl_trainer_text_rows_in_image_batch("_generate_and_score_completions", source)
    lines = [l.strip() for l in patched.splitlines()]
    at = next(i for i, l in enumerate(lines) if l.startswith("num_images = ["))
    scope = {"images": [[IMAGE], None]}
    exec("\n".join(lines[at - 1 : at + 1]), scope)
    assert scope["images"] == [[IMAGE], []] and scope["num_images"] == [1, 0]
    scope = {"images": None}
    exec("\n".join(lines[at - 1 : at + 1]), scope)
    assert scope["images"] is None and scope["num_images"] is None


@pytest.mark.parametrize(
    "trainer, method",
    [("rloo", "_get_per_token_logps_and_entropies"), ("distillation", "_get_last_hidden_state")],
)
def test_trl_scoring_forwards_drop_empty_images(trainer, method):
    from unsloth.models.rl_replacements import (
        RL_FUNCTIONS,
        _unsloth_drop_empty_images,
        rl_trainer_text_only_micro_batches,
    )

    assert rl_trainer_text_only_micro_batches in RL_FUNCTIONS[f"{trainer}_trainer"]
    source = _source(trainer, method)
    if trainer == "rloo" and "num_images" not in source:
        pytest.skip("TRL < 0.24 RLOO takes no images")
    assert "_unsloth_drop_empty_images(model_inputs" in rl_trainer_text_only_micro_batches(
        method, source
    )

    ids = torch.zeros(2, 3)
    padded = {
        "input_ids": ids,
        "pixel_values": torch.zeros(2, 1, 3, 4, 4),
        "pixel_attention_mask": 1,
    }
    padded["token_type_ids"] = 2
    assert _unsloth_drop_empty_images(padded, [1, 0, 0, 0], 0) is padded
    assert set(_unsloth_drop_empty_images(padded, [1, 0, 0, 0], 2)) == {
        "input_ids",
        "token_type_ids",
    }
    empty = {
        "input_ids": ids,
        "pixel_values": torch.zeros(0, 12),
        "image_grid_thw": torch.zeros(0, 3),
    }
    assert set(_unsloth_drop_empty_images(empty)) == {"input_ids"}
    text = {"input_ids": ids}
    assert _unsloth_drop_empty_images(text, None, 0) is text


SCRIPT = textwrap.dedent(
    """
    import os, sys
    import unsloth
    from unsloth import PatchFastRL
    algorithm, column = sys.argv[1:]
    os.environ["UNSLOTH_ALLOW_CPU"] = "0"
    PatchFastRL(algorithm, None)
    os.environ["UNSLOTH_ALLOW_CPU"] = "1"
    import torch, trl
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    name = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
    try:
        processor = AutoProcessor.from_pretrained(name)
        model = Gemma3ForConditionalGeneration.from_pretrained(name, dtype = torch.float32)
    except OSError as exc:  # checkpoint not cached and no network
        print("tiny model unavailable:", exc)
        sys.exit(77)
    for key in ("pad_token", "pad_token_id", "eos_token", "eos_token_id"):
        if not hasattr(processor, key):
            setattr(processor, key, getattr(processor.tokenizer, key))
    if not hasattr(type(model), "warnings_issued"):
        type(model).warnings_issued = {}
    model = get_peft_model(model, LoraConfig(r = 2, target_modules = r".*language_model.*q_proj"))
    for m in (model, model.base_model.model):
        m.for_training = lambda *a, **k: (model.train(), model)[1]
        m.for_inference = lambda *a, **k: (model.eval(), model)[1]
    picture = Image.new("RGB", (32, 32), (255, 0, 0))
    cells = {"image": [picture, None], "images": [[picture], []]}[column]
    rows = [{"prompt": [{"role": "user", "content": "What is this?"}], column: cell} for cell in cells]
    args = getattr(trl, f"{algorithm}Config")(
        output_dir = "out", per_device_train_batch_size = 4, gradient_accumulation_steps = 1, num_generations = 2,
        max_completion_length = 3, max_steps = 1, report_to = [], use_cpu = True, bf16 = False, fp16 = False,
        save_strategy = "no", logging_steps = 1, optim = "adamw_torch", shuffle_dataset = False,
        gradient_checkpointing = False,
    )
    trainer = getattr(trl, f"{algorithm}Trainer")(
        model = model, args = args, train_dataset = Dataset.from_list(rows * 2), processing_class = processor,
        reward_funcs = lambda completions, **k: [float(i % 3) for i in range(len(completions))],
    )
    assert type(trainer).__name__ == f"Unsloth{algorithm}Trainer"
    trainer.train()
    assert trainer.state.global_step == 1
    print("TRAINED")
    """
)


@pytest.mark.parametrize("algorithm, column", [("GRPO", "images"), ("RLOO", "image")])
def test_a_mixed_batch_trains(tmp_path, algorithm, column):
    pytest.importorskip("PIL")
    pytest.importorskip("torchvision")
    env = dict(
        os.environ, PYTHONPATH = os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])
    )
    env.update(UNSLOTH_ALLOW_CPU = "1", UNSLOTH_FORCE_GPU_PATH = "1", CUDA_VISIBLE_DEVICES = "")
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, algorithm, column],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    if result.returncode == SKIP:
        pytest.skip(result.stdout.strip().splitlines()[-1])
    assert result.returncode == 0 and "TRAINED" in result.stdout, result.stderr[-3000:]
