# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""VLM DPO on TRL < 0.29: mm_token_type_ids and token_type_ids must label the ids the forward sees.

Transformers 5 processors (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Gemma3) return mm_token_type_ids by default. The legacy
row format keeps it at prompt width, the collator pads it to [B, P] and concatenated_inputs stacks it to [2B, P],
while the model gets prompt + completion ids. Qwen's rope index then masks a [P] row with a [P + C] attention mask
and raises IndexError. The forward rewrite relabels the final ids from the prompt's (token id, type) pairs.

Gemma 3 and PaliGemma build their attention mask from token_type_ids: TRL < 0.24 drops them, and TRL 0.24 - 0.28 marks
PaliGemma's completion as prefix, which lets it see its own later tokens. CPU only.
"""

from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dpo_vision_grid_rows as grid  # noqa: E402

IMAGE, VIDEO = 151655, 151656


def _labels(ids):
    out = torch.zeros_like(ids)
    out[ids == IMAGE] = 1
    out[ids == VIDEO] = 2
    return out


def test_relabels_flushed_truncated_and_packed_ids():
    align = grid._lift()["_unsloth_dpo_align_mm_token_type_ids"]
    prompt = torch.tensor(
        [[0, 0, 7, IMAGE, IMAGE, 8], [5, VIDEO, VIDEO, IMAGE, 9, 4], [0, 0, 0, 3, 4, 5]]
    )
    prompt_mm = _labels(prompt)
    # Prompt + completion after flush_left, a keep_end cut and padding-free packing.
    for ids in (
        torch.tensor(
            [
                [7, IMAGE, IMAGE, 8, 1, 2, 3, 0],
                [5, VIDEO, VIDEO, IMAGE, 9, 4, 6, 6],
                [3, 4, 5, 1, 0, 0, 0, 0],
            ]
        ),
        torch.tensor([[IMAGE, 8, 1, 2], [IMAGE, 9, 4, 6], [5, 1, 0, 0]]),
        torch.tensor([[7, IMAGE, IMAGE, 8, 1, 5, VIDEO, VIDEO, IMAGE, 9, 4, 6, 3, 4, 5, 1]]),
    ):
        got = align(prompt, prompt_mm, ids)
        assert got.shape == ids.shape and got.dtype == prompt_mm.dtype
        assert torch.equal(got, _labels(ids))
    # Already the right width, or a text-only batch: unchanged / all text.
    same = torch.randint(0, 10, (3, 6))
    assert align(prompt, prompt_mm, same) is prompt_mm
    text = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert torch.equal(
        align(text[:, :2], torch.zeros(2, 2, dtype = torch.long), text), torch.zeros_like(text)
    )


def test_rewrite_lands_before_every_forward_of_the_installed_trl():
    mod = grid._legacy_module()
    if not hasattr(mod.DPOTrainer, "concatenated_forward"):
        pytest.skip(reason = "TRL >= 0.29 has no legacy concatenated_forward")
    ns = grid._lift()
    for name, rewrite in (
        ("concatenated_forward", "dpo_trainer_concatenated_forward"),
        ("_compute_loss_liger", "dpo_trainer_compute_loss_liger"),
    ):
        if rewrite not in ns or not hasattr(mod.DPOTrainer, name):
            continue
        source = ns[rewrite](name, inspect.getsource(getattr(mod.DPOTrainer, name)))
        assert source.count("_unsloth_dpo_align_mm_token_type_ids(") == 1, name
        if name == "concatenated_forward":
            # Same indent as the attention mask: padding-free, which passes none, never gets there.
            pad = " " * 16
            assert (
                f'{pad}model_kwargs["attention_mask"] = attention_mask\n'
                f"{pad}_unsloth_dpo_set_token_types(self.model.config, model_kwargs, input_ids, loss_mask)\n"
            ) in source


@pytest.mark.parametrize("max_length", [None, 35])
def test_forward_gets_full_width_mm_token_type_ids(max_length, tmp_path):
    mod = grid._legacy_module()
    if not hasattr(mod.DPOTrainer, "concatenated_forward"):
        pytest.skip(reason = "TRL >= 0.29 has no legacy concatenated_forward")
    torch.manual_seed(0)
    model, proc = grid._load(grid.MODELS["qwen2_5_vl"])
    cls = grid._patched_trainer_class(mod)
    cfg = mod.DPOConfig(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        max_length = max_length,
        truncation_mode = "keep_end",
        max_prompt_length = None,
        remove_unused_columns = False,
        dataset_num_proc = None,
    )
    cfg.dataset_num_proc = None
    trainer = cls(
        model = model,
        ref_model = copy.deepcopy(model),
        args = cfg,
        train_dataset = grid._dataset(),
        processing_class = proc,
    )
    rows = [trainer.train_dataset[i] for i in range(2)]
    batch = trainer.data_collator(rows)
    image_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if "mm_token_type_ids" not in batch:
        # Transformers 4.x processors do not return it: build the prompt-width tensor the 5.x row carries.
        batch["mm_token_type_ids"] = (batch["prompt_input_ids"] == image_id).long()
    assert batch["mm_token_type_ids"].shape == batch["prompt_input_ids"].shape

    seen = []
    forward = model.forward

    def checked_forward(input_ids = None, **kwargs):
        mm = kwargs.get("mm_token_type_ids")
        seen.append(
            None
            if mm is None
            else (tuple(mm.shape), torch.equal(mm, (input_ids == image_id).to(mm.dtype)))
        )
        assert mm is not None and mm.shape == input_ids.shape, (
            None if mm is None else tuple(mm.shape),
            tuple(input_ids.shape),
        )
        return forward(input_ids = input_ids, **kwargs)

    model.forward = checked_forward
    model.eval()
    with torch.no_grad():
        out = trainer.concatenated_forward(model, batch)
    assert seen and all(ok for _, ok in seen), seen
    assert torch.isfinite(out["chosen_logps"]).all() and torch.isfinite(out["rejected_logps"]).all()


def test_token_types_are_set_for_gemma3_and_paligemma_images_only():
    set_types = grid._lift()["_unsloth_dpo_set_token_types"]
    ids = torch.tensor([[5, 9, 9, 6, 7, 0]])
    completion = torch.tensor([[0, 0, 0, 1, 1, 0]])

    def types(model_type, **model_kwargs):
        config = SimpleNamespace(model_type = model_type, image_token_id = 9)
        set_types(config, model_kwargs, ids, completion)
        return model_kwargs.get("token_type_ids")

    assert types("gemma3", pixel_values = 0).tolist() == [[0, 1, 1, 0, 0, 0]]
    assert types("paligemma", pixel_values = 0).tolist() == completion.tolist()
    for name in ("qwen2_5_vl", "llava", "mllama", None):
        assert types(name, pixel_values = 0) is None, name
    # A text-only batch keeps whatever TRL made of it.
    assert types("gemma3") is None and types("paligemma") is None


@pytest.mark.parametrize(
    "name, truncation_mode, cut",
    [
        ("gemma3", "keep_end", 0),
        ("gemma3", "keep_start", 3),
        ("gemma3", "keep_end", 2),
        ("paligemma", "keep_end", 0),
        ("paligemma", "keep_start", 3),
    ],
)
def test_forward_masks_like_each_row_alone(name, truncation_mode, cut):
    import transformers
    from PIL import Image

    mod = grid._legacy_module()
    if not hasattr(mod.DPOTrainer, "concatenated_forward"):
        pytest.skip(reason = "TRL >= 0.29 has no legacy concatenated_forward")
    model, proc = grid._load(
        {
            "gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            "paligemma": "hf-internal-testing/tiny-random-PaliGemmaForConditionalGeneration",
        }[name]
    )
    model.eval()
    cls = grid._patched_trainer_class(mod)
    process_row = grid._lift()["dpo_trainer_vision_process_row"]
    image_token = {"gemma3": "<start_of_image>", "paligemma": "<image>"}[name]
    rows = [
        process_row(
            {
                "images": [Image.new("RGB", (56, 56), color)],
                "prompt": f"{image_token}Color?{extra}",
                "chosen": "It is red, a warm and bright one.",
                "rejected": "No idea" + extra,
            },
            proc,
            add_special_tokens = False,
        )
        for color, extra in (((200, 30, 30), ""), ((30, 60, 200), " Please name it."))
    ]
    pad_id = proc.tokenizer.pad_token_id
    batch = mod.DataCollatorForPreference(pad_token_id = pad_id)(rows)
    width = batch["prompt_input_ids"].shape[1] + max(
        batch[f"{side}_input_ids"].shape[1] for side in ("chosen", "rejected")
    )
    longest = max(
        len(row["prompt_input_ids"]) + len(row[f"{side}_input_ids"])
        for row in rows
        for side in ("chosen", "rejected")
    )
    trainer = cls.__new__(cls)
    trainer.__dict__.update(
        model = model,
        args = SimpleNamespace(rpo_alpha = None, ld_alpha = None),
        loss_type = "sigmoid",
        max_length = longest - cut if cut else width,
        truncation_mode = truncation_mode,
        padding_value = pad_id,
        pad_token_id = pad_id,
        label_pad_token_id = -100,
        aux_loss_enabled = False,
        is_encoder_decoder = False,
        use_logits_to_keep = False,
        use_weighting = False,
        padding_free = False,
    )

    seen = []
    forward = model.forward

    def spy(input_ids = None, **kwargs):
        seen.append((input_ids.clone(), kwargs))
        return forward(input_ids = input_ids, **kwargs)

    model.forward = spy
    with torch.no_grad():
        out = trainer.concatenated_forward(model, batch)
    model.forward = forward
    ((ids, kwargs),) = seen
    got = torch.cat([out["chosen_logps"], out["rejected_logps"]])
    assert kwargs["token_type_ids"].shape == ids.shape

    for i, row in enumerate(rows * 2):
        real = kwargs["attention_mask"][i].bool()
        alone = ids[i][real][None]
        completion = row["chosen_input_ids" if i < len(rows) else "rejected_input_ids"]
        start = len(row["prompt_input_ids"])
        if truncation_mode == "keep_end":
            start = alone.shape[1] - len(completion)
        if name == "gemma3":
            types = (alone == model.config.image_token_id).long()
            assert types.any()
        else:
            types = (torch.arange(alone.shape[1])[None] >= start).long()
        assert torch.equal(kwargs["token_type_ids"][i][real][None], types)
        if name == "paligemma" and int(transformers.__version__.split(".")[0]) < 5:
            continue  # transformers 4 ignores the types unless labels come with them
        with torch.no_grad():
            logits = model(
                input_ids = alone,
                attention_mask = torch.ones_like(alone),
                token_type_ids = types,
                pixel_values = kwargs["pixel_values"][i : i + 1],
                use_cache = False,
            ).logits[0]
        logps = logits[:-1].log_softmax(-1).gather(-1, alone[0, 1:, None])
        assert torch.allclose(got[i], logps[start - 1 :].sum(), atol = 1e-3)
