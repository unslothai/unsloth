# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trl_fake_train_cpu import (  # noqa: E402, F401
    _cpu_only_torch,
    _load_plain,
    _require_stack,
)
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


def _bare_processor(tokenizer):
    """As AutoProcessor returns it: the special tokens are on its tokenizer only."""
    transformers = pytest.importorskip("transformers")
    processor = transformers.LlavaProcessor(
        image_processor = transformers.CLIPImageProcessor(), tokenizer = tokenizer, patch_size = 14
    )
    assert not hasattr(processor, "pad_token_id")
    return processor


def _trainer(name, tmp_path, **more):
    import trl
    from datasets import Dataset

    if Version(trl.__version__) < Version("0.20.0"):
        pytest.skip(
            "this TRL reads pad_token from the processor itself, and Unsloth's GRPO needs 0.20"
        )
    if name in ("DPO", "KTO") and trl.__version__.startswith("0."):
        pytest.skip("this TRL reads text rows with a tokenizer only")
    model, tokenizer = _load_plain()
    processor = _bare_processor(tokenizer)
    model.config.image_token_id = processor.image_token_id  # TRL looks for pictures in the prompt
    config = dict(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        max_steps = 2,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        gradient_checkpointing = False,
    )
    if name in ("GRPO", "RLOO"):
        rows = [{"prompt": f"Hi {w}"} for w in ("sun", "tree") * 4]
        config.update(num_generations = 2, max_completion_length = 8)
        more["reward_funcs"] = [lambda completions, **kwargs: [float(len(c)) for c in completions]]
    elif name == "KTO":
        words = ("sun", "tree") * 4
        rows = [dict(prompt = "Hi", completion = f" {w}", label = w == "sun") for w in words]
    elif name == "DPO":
        rows = [dict(prompt = "Hi", chosen = " sun", rejected = " tree")] * 8
    else:
        rows = [dict(text = "Hi sun")] * 8
    return getattr(trl, name + "Trainer")(
        model = model,
        processing_class = processor,
        args = getattr(trl, name + "Config")(**config),
        train_dataset = Dataset.from_list(rows),
        **more,
    )


@pytest.mark.parametrize("name", ["GRPO", "RLOO", "DPO", "KTO", "SFT"])
def test_the_special_tokens_are_on_the_processor(name, tmp_path):
    trainer = _trainer(name, tmp_path)
    processor = trainer.processing_class
    for field in ("pad_token", "eos_token", "bos_token"):
        assert getattr(processor, field) == getattr(processor.tokenizer, field)
        assert getattr(processor, field + "_id") == getattr(processor.tokenizer, field + "_id")


def test_grpo_trains_with_a_bare_processor(tmp_path):
    trainer = _trainer("GRPO", tmp_path)
    trainer.train()
    assert trainer.state.global_step == 2


@pytest.mark.parametrize("loaded_by_unsloth", [False, True])
def test_sft_loads_its_own_tokenizer_for_a_model_with_empty_rows(loaded_by_unsloth, tmp_path):
    import torch
    import trl
    from datasets import Dataset

    model, tokenizer = _load_plain()
    with torch.no_grad():
        model.get_input_embeddings().weight[-4:] = 0
        model.get_output_embeddings().weight[-4:] = 0
    if loaded_by_unsloth:
        model._saved_temp_tokenizer = tokenizer
    trainer = trl.SFTTrainer(
        model = model,
        args = trl.SFTConfig(output_dir = str(tmp_path), report_to = "none", use_cpu = True, bf16 = False),
        train_dataset = Dataset.from_list([dict(text = "Hi sun")] * 4),
    )
    assert trainer.processing_class.pad_token_id is not None


def test_a_tokenizer_that_raises_for_its_pad_token_is_left_alone():
    from types import SimpleNamespace
    from unsloth.models._processor_fields import show_tokenizer_fields

    class MistralCommon:
        tokenizer = SimpleNamespace(instruct_tokenizer = None)

        @property
        def pad_token(self):
            raise TypeError("'set' object is not callable")

    tokenizer = MistralCommon()
    show_tokenizer_fields(tokenizer)
    assert vars(tokenizer) == {}


def test_prompts_with_and_without_a_bos_are_padded_after_the_trainer_is_built():
    from unsloth.models._processor_fields import show_tokenizer_fields
    from unsloth.utils.single_bos import tokenize_prompts

    processor = _bare_processor(_load_plain()[1])
    prompts = [processor.tokenizer.bos_token + " Hi sun tree", "Hi"]
    options = dict(return_tensors = "pt", padding = True, padding_side = "left")
    before = tokenize_prompts(processor, prompts, **options)["input_ids"].tolist()
    show_tokenizer_fields(processor)
    assert tokenize_prompts(processor, prompts, **options)["input_ids"].tolist() == before
