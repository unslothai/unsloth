# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "FastDecisionModel",
    "DecisionTrainer",
]

from .._lora_init_seed import seed_default_lora_init
import contextlib
import copy
import dataclasses
import json
import math
import os
import random
import tempfile
import types
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import torch
from accelerate.utils import recursively_apply
from transformers import Trainer, TrainingArguments
from transformers.training_args import ParallelMode

from ._utils import (
    _gpu_lacks_bf16,
    _mark_full_finetuning,
    apply_unsloth_gradient_checkpointing,
    is_bfloat16_supported,
)
from ._compute_device import compute_device
from .loader_utils import is_distributed
from ..device_type import xpu_keeps_explicit_bf16
from ._decision_fast import compiled_encoder, pad_length
from ._lean_lora import apply_lean_lora as _lean_lora, lean_lora_forward as _lean_lora_forward
from .hub_saves import copy_for_hub
from ._decision_common import *  # noqa: F401,F403

HEAD_LEARNING_RATE = 1e-4
# DecisionTrainer defaults for Clef; every key is also a DecisionTrainer argument.
CLEF_RECIPE = {}
_PIXEL_KEYS = ("pixel_values", "pixel_values_videos")
_DECISION_CONFIG = "unsloth_decision_config.json"
# Copied byte for byte: transformers would rewrite the tokenizer / processor files.
_CLEF_EXTRA_FILES = (
    "joint_schema_model.py",
    "LICENSE",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "generation_config.json",
)


def _encoder_config(folder):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(folder))
    # transformers 4 ignores transformers 5's rope_parameters; copy the trained thetas over.
    rope = getattr(config, "rope_parameters", None)
    if isinstance(rope, dict):
        for layer_type, name in (
            ("full_attention", "global_rope_theta"),
            ("sliding_attention", "local_rope_theta"),
        ):
            theta = (rope.get(layer_type) or {}).get("rope_theta")
            if theta is not None and hasattr(config, name):
                setattr(config, name, float(theta))
    return config


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _pin_device_map(kwargs) -> None:
    """Without a caller's device_map, pin the load to one device: the decision head reads its embedding rows there."""
    if kwargs.get("device_map") is not None:
        return
    from .loader_utils import prepare_device_map

    device_map, _ = prepare_device_map()
    if device_map is None:
        device = _device()
        backend = getattr(torch, device.type, None)
        index = backend.current_device() if backend is not None and backend.is_available() else 0
        device_map = {"": f"{device.type}:{index}"}
    kwargs["device_map"] = device_map


def _amp_dtype(device):
    if device.type in ("cuda", "xpu"):
        return (
            torch.bfloat16
            if is_bfloat16_supported() and not _gpu_lacks_bf16(device)
            else torch.float16
        )
    return None


def _no_cudnn_attention():
    # cuDNN SDPA rebuilds its bf16 plan for every new sequence length, about 100x slower steps on a B200.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(
        [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )


def _gradient_checkpointing(model, use_gradient_checkpointing) -> None:
    device = compute_device(model)
    # Unsloth's offloaded checkpointing needs an accelerator, and its re-entrant backward breaks DDP (#3713).
    if use_gradient_checkpointing == "unsloth" and (device.type == "cpu" or is_distributed()):
        use_gradient_checkpointing = True
    mode = apply_unsloth_gradient_checkpointing(
        use_gradient_checkpointing, model.decision_config["max_len"], _amp_dtype(device)
    )
    if mode == "unsloth" or mode is True:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs = {"use_reentrant": mode == "unsloth"}
        )
        if mode == "unsloth":
            model.encoder.enable_input_require_grads()
    else:
        model.encoder.gradient_checkpointing_disable()


def _soft_cross_entropy(logits, target, mask):
    logits = logits.float().masked_fill(~mask, -1e4)
    return -(target * torch.log_softmax(logits, -1)).sum(-1).mean()


def _decision_loss(
    logits,
    target,
    mask,
    ordinal = None,
    label_smoothing = 0.0,
    brier_weight = 0.0,
    ordinal_weight = 0.0,
    ordinal_normalizer = None,
):
    # Cloudflare's Clef recipe: label smoothing, Brier term, ordinal partial credit.
    if not (label_smoothing or brier_weight or ordinal_weight):
        return _soft_cross_entropy(logits, target, mask)
    log_p = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), -1)
    smoothed = target
    if label_smoothing:
        uniform = mask.float() / mask.sum(-1, keepdim = True).clamp(min = 1)
        smoothed = (1.0 - label_smoothing) * target + label_smoothing * uniform
    loss = -(smoothed * log_p).sum(-1).mean()
    p = log_p.exp()
    if brier_weight:
        loss = loss + brier_weight * ((p - target) ** 2 * mask).sum(-1).mean()
    if ordinal_weight and ordinal is not None and ordinal.any():
        levels = torch.arange(p.shape[-1], device = p.device, dtype = p.dtype)
        distance = (levels[:, None] - levels[None, :]).abs()
        span = (mask.sum(-1) - 1).clamp(min = 1).to(p.dtype)
        expected = torch.einsum("ri,ij,rj->r", p, distance, target) / span
        if ordinal_normalizer is None:
            ordinal_normalizer = ordinal.sum()
        loss = loss + ordinal_weight * (expected * ordinal).sum() / ordinal_normalizer
    return loss


class DecisionDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, items: list) -> dict:
        rows, length = len(items), max(len(item["input_ids"]) for item in items)
        options = max(len(item["markers"]) for item in items)
        batch = {
            "input_ids": torch.full((rows, length), self.pad_token_id, dtype = torch.long),
            "attention_mask": torch.zeros((rows, length), dtype = torch.long),
            "marker_pos": torch.zeros((rows, options), dtype = torch.long),
            "marker_mask": torch.zeros((rows, options), dtype = torch.bool),
            "qtype": torch.tensor([item["qtype"] for item in items]),
            "target": torch.zeros((rows, options), dtype = torch.float32),
        }
        for i, item in enumerate(items):
            ids, markers = item["input_ids"], item["markers"]
            batch["input_ids"][i, : len(ids)] = torch.tensor(ids)
            batch["attention_mask"][i, : len(ids)] = 1
            batch["marker_pos"][i, : len(markers)] = torch.tensor(markers)
            batch["marker_mask"][i, : len(markers)] = True
            batch["target"][i, : len(item["target"])] = torch.tensor(item["target"])
        return batch


class ClefDataCollator:
    def __init__(
        self,
        pad_token_id: int,
        tokenizer = None,
        max_len = None,
        permute_fields = False,
        seed = 3407,
    ):
        self.pad_token_id = pad_token_id
        self.processor = tokenizer if hasattr(tokenizer, "tokenizer") else None
        self.tokenizer, self.max_len = getattr(tokenizer, "tokenizer", tokenizer), max_len
        self.permute_fields = permute_fields and tokenizer is not None
        self.random = random.Random(seed)

    def _permuted(self, item) -> dict:
        from .clef import encode_record

        order = list(range(len(item["targets"])))
        self.random.shuffle(order)
        names = list(item["source"]["questions"])
        questions = {names[i]: item["source"]["questions"][names[i]] for i in order}
        try:
            record = encode_record(
                self.tokenizer,
                {**item["source"], "questions": questions},
                max_length = self.max_len,
                processor = self.processor,
            )
        except ValueError:
            return item
        return {
            **item,
            "input_ids": list(record.input_ids),
            "record": record,
            "qtypes": [item["qtypes"][i] for i in order],
            "targets": [item["targets"][i] for i in order],
        }

    def _with_pixels(self, item) -> dict:
        from .._vendor.clef.joint_schema_model import _encode_media

        record = item["record"]
        if not record.media or any(key in record.media for key in _PIXEL_KEYS):
            return item
        _, media = _encode_media(self.processor, item["source"])
        pixels = {key: media[key] for key in _PIXEL_KEYS if key in media}
        return {**item, "record": dataclasses.replace(record, media = {**record.media, **pixels})}

    def __call__(self, items: list) -> dict:
        from .clef import QUESTION_TYPES as CLEF_TYPES, collate_records

        if self.permute_fields:
            items = [self._permuted(item) if "source" in item else item for item in items]
        items = [self._with_pixels(item) for item in items]
        inputs = collate_records(
            [item["record"] for item in items], self.pad_token_id, torch.device("cpu")
        )
        targets = [target for item in items for target in item["targets"]]
        options = max(len(target) for target in targets)
        batch = {
            **{key: value for key, value in inputs.items() if key != "media"},
            **inputs["media"],
            "marker_mask": torch.zeros((len(targets), options), dtype = torch.bool),
            "target": torch.zeros((len(targets), options), dtype = torch.float32),
            "ordinal": torch.tensor(
                [qtype == CLEF_TYPES["score"] for item in items for qtype in item["qtypes"]],
                dtype = torch.bool,
            ),
        }
        for i, target in enumerate(targets):
            batch["marker_mask"][i, : len(target)] = True
            batch["target"][i, : len(target)] = torch.tensor(target)
        return batch


class ClefDecisionModel(torch.nn.Module):
    # `encoder` is the Qwen3.5 backbone, named like Laya's so the trainer treats both alike.
    is_clef = True

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def _backbone(self):
        return (
            self.encoder.get_base_model()
            if hasattr(self.encoder, "get_base_model")
            else self.encoder
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        records,
        head = None,
        **kwargs,
    ):
        from .._vendor.clef.joint_schema_model import MEDIA_BATCH_KEYS, MEDIA_TOKEN_KEYS

        head = self.head if head is None else head
        backbone = self._backbone()
        # GPT-2 style models keep their decoder under base_model_prefix (.transformer), not .model.
        text_model = getattr(backbone, "model", None) or backbone.base_model
        media = {
            k: kwargs[k]
            for k in (*MEDIA_BATCH_KEYS, *MEDIA_TOKEN_KEYS)
            if kwargs.get(k) is not None
        }
        if not media:
            text_model = getattr(text_model, "language_model", text_model)
        hidden = text_model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            use_cache = False,
            return_dict = True,
            **media,
        ).last_hidden_state
        logits = head(
            hidden,
            input_ids,
            attention_mask,
            records,
            backbone.get_output_embeddings().weight.detach(),
        )
        if hasattr(logits, "flat_padded"):
            return logits.flat_padded, None
        flat = [question for record in logits for question in record]
        padded = torch.full(
            (len(flat), max(len(z) for z in flat)), -1e4, dtype = flat[0].dtype, device = flat[0].device
        )
        for i, z in enumerate(flat):
            padded[i, : len(z)] = z
        return padded, None


def _clef_items(rows, tokenizer, max_len, validate, report, skip) -> list:
    from .clef import QUESTION_TYPES as CLEF_TYPES, encode_record, question_options

    processor = tokenizer if hasattr(tokenizer, "tokenizer") else None
    tokenizer = _MemoTokenizer(getattr(tokenizer, "tokenizer", tokenizer))
    items, read, json_text = [], 0, 0
    for index, row in enumerate(rows):
        row = row if isinstance(row, dict) else {}
        state = row.get("state")
        questions = _parsed(row.get("questions"))
        gold = _parsed(row["gold"] if row.get("gold") is not None else row.get("answers"))
        if state is None or not isinstance(questions, dict) or not isinstance(gold, dict):
            report["total"] += 1
            skip(index, "needs state, questions and gold")
            continue
        kept, targets, labels = {}, [], []
        for name, question in questions.items():
            report["total"] += 1
            if name not in gold:
                skip(index, "has no gold", name)
                continue
            try:
                if validate is not None:
                    validate(name, question)
                clef_question = _clef_question(question)
                keys = [key for key, _ in question_options(clef_question)]
                target, label = _target_for(
                    clef_question["type"],
                    keys,
                    _parsed(gold[name]),
                    _count_unused(report, index, name),
                )
            except (TypeError, ValueError, KeyError) as exc:
                skip(index, str(exc) or "is not a valid question", name)
                continue
            kept[str(name)], targets, labels = clef_question, targets + [target], labels + [label]
        if not kept:
            continue
        read, json_text = read + 1, json_text + _reads_apart_from_its_object(state)
        source = {"state": state, "questions": kept}
        try:
            images = _row_images(row)
            if images:
                source.update(images = images, media_kwargs = row.get("media_kwargs"))
            record = encode_record(tokenizer, source, max_length = max_len, processor = processor)
        except (TypeError, ValueError, OSError) as exc:
            for name in kept:
                skip(index, f"does not fit: {exc}", name)
            continue
        if record.media:
            # ClefDataCollator makes the pixels again per batch: kept here they cost 24 MiB per 1024x1024 image.
            media = {k: v for k, v in record.media.items() if k not in _PIXEL_KEYS}
            record = dataclasses.replace(record, media = media)
        items.append(
            {
                "input_ids": list(record.input_ids),
                "record": record,
                "qtypes": [CLEF_TYPES[q["type"]] for q in kept.values()],
                "targets": targets,
                "labels": labels,
                "row": index,
                "source": source,
            }
        )
    _report_json_text_states(json_text, read, report)
    return items


@torch.no_grad()
def _clef_logits(
    model,
    items: list,
    pad_token_id: int,
    batch_size: int = 4,
    processor = None,
) -> tuple:
    # Per question logits plus one Laya-shaped item per question for the shared metrics.
    from .clef import QUESTION_TYPES as CLEF_TYPES

    device = compute_device(model)
    amp_dtype = _clef_amp_dtype(model, device)
    if not hasattr(processor, "tokenizer"):
        processor = getattr(model, "_saved_temp_tokenizer", None)
    collate = ClefDataCollator(pad_token_id, tokenizer = processor)
    # Clef numbers question types noul, choice, score; Laya's metrics use choice, score, noul.
    laya_type = {CLEF_TYPES[kind]: QUESTION_TYPES.index(kind) for kind in QUESTION_TYPES}
    was_training = model.training
    model.eval()
    logits, questions = [], []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = collate(chunk)
        batch.pop("target")
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(device.type, dtype = amp_dtype, enabled = amp_dtype is not None):
            z, _ = model(**inputs)
        z = z.float().cpu()
        flat = [
            (target, label, qtype, item["row"])
            for item in chunk
            for target, label, qtype in zip(item["targets"], item["labels"], item["qtypes"])
        ]
        for row, (target, label, qtype, record_row) in enumerate(flat):
            logits.append(z[row, : len(target)])
            questions.append(
                {"target": target, "label": label, "qtype": laya_type[qtype], "row": record_row}
            )
    model.train(was_training)
    return logits, questions


def _decision_logits(
    model,
    tokenizer,
    items: list,
    batch_size = None,
) -> tuple:
    pad_token_id = getattr(tokenizer, "tokenizer", tokenizer).pad_token_id
    if getattr(model, "is_clef", False):
        # A run that lowered its batch to fit a 9B / 27B backbone scores in that batch too.
        return _clef_logits(model, items, pad_token_id, batch_size or 4, tokenizer)
    return _logits(model, items, pad_token_id), items


@torch.no_grad()
def _clef_decide(
    model,
    tokenizer,
    state,
    questions: dict,
    max_length = None,
    predicted = False,
    images = None,
) -> dict:
    # One Decision API request over every question in one prefill, at served temperatures.
    from .clef import collate_records, encode_record, systemone_answer

    processor = tokenizer if hasattr(tokenizer, "tokenizer") else None
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    max_length = int(max_length or model.decision_config.get("max_len", CLEF_MAX_LEN))
    encoded = encode_record(
        tokenizer,
        {"state": state, "questions": questions, "images": images},
        max_length = max_length,
        processor = processor,
    )
    device = compute_device(model)
    amp_dtype = _clef_amp_dtype(model, device)
    batch = collate_records([encoded], tokenizer.pad_token_id, device)
    was_training = model.training
    model.eval()
    try:
        with torch.autocast(device.type, dtype = amp_dtype, enabled = amp_dtype is not None):
            logits, _ = model(
                input_ids = batch["input_ids"],
                attention_mask = batch["attention_mask"],
                records = batch["records"],
                **batch["media"],
            )
    finally:
        model.train(was_training)
    rows = [
        row[: len(question.option_ids)]
        for question, row in zip(encoded.questions, logits.float().cpu())
    ]
    scales = _served_temperatures(
        model.decision_config,
        rows,
        [
            {"qtype": QUESTION_TYPES.index(questions[q.question_id]["type"])}
            for q in encoded.questions
        ],
    )
    answers = {}
    for question, row, scale in zip(encoded.questions, rows, scales):
        probabilities = dict(zip(question.option_ids, (row / scale).softmax(-1).tolist()))
        asked = questions[question.question_id]
        answer = systemone_answer(asked, probabilities)
        answers[question.question_id] = (
            _predicted(asked, answer, probabilities) if predicted else answer
        )
    return {
        "answers": answers,
        "input_tokens": len(encoded.input_ids),
        "truncated": _clef_truncated(
            tokenizer, state, questions, encoded, max_length, images = images, processor = processor
        ),
    }


def _clef_truncated(
    tokenizer,
    state,
    questions,
    encoded,
    max_length,
    images = None,
    processor = None,
) -> bool:
    # One spare token tells a cut state from one that fits exactly.
    if len(encoded.input_ids) < max_length:
        return False
    from .clef import encode_record

    record = {"state": state, "questions": questions, "images": images}
    return (
        len(
            encode_record(
                tokenizer, record, max_length = max_length + 1, processor = processor
            ).input_ids
        )
        > max_length
    )


def _laya_decide(
    model,
    tokenizer,
    state,
    questions: dict,
    predicted = False,
) -> dict:
    from .clef import systemone_answer

    common = _laya().common
    config = model.decision_config
    max_len = int(config.get("max_len", 512))
    texts = _MemoTokenizer(tokenizer)
    items, keys = [], []
    for name, question in questions.items():
        internal = _internal(question, name)
        ids, markers = common.build_sequence(
            texts, _parsed(state), internal, max_len, int(config.get("head_max_len", 192))
        )
        if len(markers) != len(_option_keys(internal)):
            raise DecisionDataError(f'"{name}" has more options than fit in {max_len} tokens')
        items.append(
            {
                "input_ids": ids,
                "markers": markers,
                "qtype": common.QTYPES[internal["t"]],
                "target": [0.0] * len(markers),
            }
        )
        keys.append(_option_keys(internal))
    logits = _logits(model, items, tokenizer.pad_token_id)
    temperatures = _served_temperatures(config, logits, items)
    answers = {}
    for (name, question), z, t, options in zip(questions.items(), logits, temperatures, keys):
        probabilities = dict(zip(options, torch.softmax(z / t, -1).tolist()))
        answer = systemone_answer(question, probabilities)
        answers[name] = _predicted(question, answer, probabilities) if predicted else answer
    return {
        "answers": answers,
        "input_tokens": max(len(item["input_ids"]) for item in items),
        "truncated": any(len(item["input_ids"]) >= max_len for item in items),
    }


# The modules unsloth/Qwen3.8-27B-unsloth-bnb-4bit keeps in 16-bit.
CLEF_4BIT_SKIP_MODULES = (
    "model.visual",
    r".*\.visual\..*",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
)


def _clef_bnb_config(dtype):
    from transformers import BitsAndBytesConfig
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    # XPU keeps an explicit bf16 request in bf16 (emulated if need be), as the loaders do.
    keep_bf16 = dtype == torch.bfloat16 and _device().type == "xpu" and xpu_keeps_explicit_bf16()
    float16 = dtype == torch.float16 or (not is_bfloat16_supported() and not keep_bf16)
    return BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_use_double_quant = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.float16 if float16 else torch.bfloat16,
        llm_int8_skip_modules = list(SKIP_QUANTIZATION_MODULES) + list(CLEF_4BIT_SKIP_MODULES),
    )


def _clef_forced_float32(model) -> bool:
    return bool(getattr(model, "_unsloth_forced_float32", False))


def _clef_amp_dtype(model, device):
    # The float32 path never autocasts: Qwen3.5's gated delta net overflows in fp16.
    if _clef_forced_float32(model):
        return None
    if device.type == "xpu":
        backbone = model._backbone() if hasattr(model, "_backbone") else model
        dtype = getattr(backbone, "dtype", None)
        if dtype is None:
            dtype = next((p.dtype for p in backbone.parameters() if p.is_floating_point()), None)
        if dtype == torch.bfloat16:
            return torch.bfloat16
    return _amp_dtype(device)


def _load_clef(
    folder,
    max_seq_length,
    dtype,
    load_in_4bit,
    full_finetuning,
    token,
    use_gradient_checkpointing,
    kwargs,
    model_name = None,
):
    from safetensors.torch import load_file

    from .clef import JointSchemaHead

    max_len = int(max_seq_length or CLEF_MAX_LEN)
    config = {"layout": "clef", "max_len": max_len, "temperature": [1.0] * 3}
    saved = folder / _DECISION_CONFIG
    if saved.is_file():
        config.update(json.loads(saved.read_text(encoding = "utf-8")), max_len = max_len)
        # The parent run's training record does not describe the next fine-tune, as for Laya.
        config.pop("training", None)
    adapter = _is_clef_adapter(folder)
    if adapter:
        # LoRA adapters over the base LLM: the base comes from where it was trained from.
        adapter_base = json.loads((folder / _ADAPTER_CONFIG).read_text(encoding = "utf-8")).get(
            "base_model_name_or_path"
        )
        base = config.get("base_model") or adapter_base
        if not base:
            raise ValueError(f"Unsloth: {folder} has adapters but does not name their base model.")
        # A Hub repo resolves to a local snapshot, so the loader's own check would see a folder.
        from .loader import _refuse_network_share_adapter_base

        for named in {str(base), str(adapter_base or base)}:
            _refuse_network_share_adapter_base(
                str(model_name or folder), types.SimpleNamespace(base_model_name_or_path = named)
            )
        if full_finetuning:
            # PEFT would freeze the base and the adapters, leaving only the head to train.
            raise ValueError(
                f"Unsloth: {folder} holds LoRA adapters. Save it with save_pretrained_merged and "
                "full finetune the merged folder instead."
            )
        config["base_model"] = str(base)
        if config.get("base_revision"):
            kwargs.setdefault("revision", config["base_revision"])
    else:
        # A later adapter save sits on these merged weights, not on what they were trained from.
        config["base_model"] = str(model_name or folder)
        config.pop("base_revision", None)
    fast = _device().type != "cpu"
    if fast:
        from .loader import FastModel

        # FastModel drops load_in_4bit for full finetuning, but not an explicit quantization config.
        if load_in_4bit and not full_finetuning and kwargs.get("quantization_config") is None:
            kwargs["quantization_config"] = _clef_bnb_config(dtype)
        _pin_device_map(kwargs)
        backbone, processor = FastModel.from_pretrained(
            str(folder),
            max_seq_length = max_len,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            full_finetuning = full_finetuning,
            token = token,
            use_gradient_checkpointing = use_gradient_checkpointing,
            **kwargs,
        )
    else:
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer

        source = config["base_model"] if adapter else str(folder)
        # Clef's own backbones are vision models; ones converted from a text-only LM are not.
        revision = {"revision": kwargs["revision"]} if adapter and kwargs.get("revision") else {}
        if (
            getattr(
                AutoConfig.from_pretrained(source, token = token, **revision), "vision_config", None
            )
            is not None
        ):
            from transformers import AutoModelForImageTextToText as AutoClass
        else:
            from transformers import AutoModelForCausalLM as AutoClass
            AutoProcessor = AutoTokenizer
        backbone = AutoClass.from_pretrained(
            source, dtype = dtype or torch.float32, token = token, **revision
        )
        if adapter:
            from peft import PeftModel
            backbone = PeftModel.from_pretrained(backbone, str(folder), is_trainable = True)
        processor = AutoProcessor.from_pretrained(str(folder))
        if not full_finetuning and not adapter:
            backbone.requires_grad_(False)
    backbone.config.use_cache = False
    head_config = json.loads((folder / _CLEF_HEAD_FILES[1]).read_text(encoding = "utf-8"))
    head = JointSchemaHead(**head_config)
    head.load_state_dict(load_file(str(folder / _CLEF_HEAD_FILES[0])), strict = True)
    device = compute_device(backbone)
    # The head trains in fp32 over the 16-bit backbone, as the Laya head does.
    model = ClefDecisionModel(backbone, head.to(device = device, dtype = torch.float32))
    config["load_in_4bit"] = bool(load_in_4bit)
    model.decision_config = config
    _mark_full_finetuning(model, full_finetuning)
    model._unsloth_forced_float32 = bool(getattr(backbone, "_unsloth_forced_float32", False))
    model._unsloth_fast_backbone = fast
    model._saved_temp_tokenizer = processor
    source = folder
    if adapter:
        from .decision_from_lm import _source_folder
        source = _source_folder(config["base_model"], token, None, False) or folder
    model._unsloth_source_folder = str(source)
    model._unsloth_source_vocab = len(getattr(processor, "tokenizer", processor))
    _attach_clef_saving(model)
    return model, processor


def _clef_peft_model(model, target_modules, use_gradient_checkpointing, random_state, **kwargs):
    # LoRA on the language model only; the vision tower and the lm_head the head reads stay frozen.
    if target_modules == "all-linear":
        target_modules = None
    backbone = model.encoder
    if getattr(model, "_unsloth_fast_backbone", False):
        from .loader import FastModel
        model.encoder = FastModel.get_peft_model(
            backbone,
            target_modules = target_modules,
            finetune_vision_layers = False,
            finetune_language_layers = True,
            use_gradient_checkpointing = use_gradient_checkpointing,
            random_state = random_state,
            **kwargs,
        )
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import set_seed

        if random_state is not None:
            set_seed(random_state)
        kwargs.pop("max_seq_length", None)
        model.encoder = get_peft_model(
            backbone,
            LoraConfig(
                target_modules = target_modules
                or r"model\.(?:language_model\.)?layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)",
                **kwargs,
            ),
        )
    return model


def _commit_staged(
    staging: Path,
    output: Path,
    marker: str,
    stale = (),
) -> None:
    # The marker moves in last, so a failed save leaves the previous checkpoint loadable.
    import shutil

    staged = sorted(staging.iterdir(), key = lambda path: path.name == marker)
    names = {path.name for path in staged}
    for path in staged:
        target = output / path.name
        if path.is_dir() and target.is_dir():
            old = output / f".{path.name}.unsloth-old"
            shutil.rmtree(old, ignore_errors = True)
            os.replace(target, old)
            os.replace(path, target)
            shutil.rmtree(old, ignore_errors = True)
        else:
            os.replace(path, target)
    for path in output.iterdir():
        if path.name not in names and any(path.match(pattern) for pattern in stale):
            path.unlink()


@contextlib.contextmanager
def _staging(output: Path):
    import shutil

    output.mkdir(parents = True, exist_ok = True)
    staging = Path(tempfile.mkdtemp(prefix = ".unsloth-save-", dir = output))
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def _fold_temperature(state: dict, temperature: float) -> bool:
    # Folding T is exact while the rescaled log scales stay under the clamp at log 100.
    cap = math.log(100.0)
    scales = {}
    for name in ("prior_logit_scale", "joint_logit_scale"):
        value = min(float(state[name]), cap) - math.log(temperature)
        if value > cap:
            return False
        scales[name] = value
    for name, value in scales.items():
        state[name] = torch.tensor(value, dtype = state[name].dtype)
    last = max(int(key.split(".")[1]) for key in state if key.startswith("residual_scorer."))
    for kind in ("weight", "bias"):
        state[f"residual_scorer.{last}.{kind}"] = (
            state[f"residual_scorer.{last}.{kind}"] / temperature
        )
    return True


def _stamp_transformers_version(config_file: Path) -> None:
    # Without transformers_version, transformers warns of an incorrect regex pattern on load.
    import transformers

    if not config_file.is_file():
        return
    config = json.loads(config_file.read_text(encoding = "utf-8"))
    if "transformers_version" not in config:
        config["transformers_version"] = transformers.__version__
        config_file.write_text(json.dumps(config, indent = 2) + "\n", encoding = "utf-8")


def _clef_head_weights(self, exact = False) -> tuple:
    # exact: a resumable trainer checkpoint, so float32 and no temperature folded in.
    config = {**self.decision_config, "fine_tuned": True}
    state = {k: v.detach().to("cpu", torch.float32) for k, v in self.head.state_dict().items()}
    if exact:
        return config, {k: v.contiguous() for k, v in state.items()}
    # Folded in, so Cloudflare's loader serves calibrated confidences too.
    temperature = config.pop("head_temperature", None)
    if temperature and temperature != 1.0:
        if _fold_temperature(state, temperature):
            config["folded_temperature"] = config.get("folded_temperature", 1.0) * temperature
        else:
            config["head_temperature"] = temperature
    weights = {}
    for name, value in state.items():
        # Logit scales stay float32: bfloat16 would blur a folded temperature in every logit.
        value = value.to(torch.float32 if value.dim() == 0 else torch.bfloat16).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(
                f"Unsloth: head weight {name} is not finite, so the model cannot be saved."
            )
        weights[name] = value
    return config, weights


def _write_clef_head(self, staging: Path, config: dict, weights: dict) -> None:
    from safetensors.torch import save_file

    (staging / _DECISION_CONFIG).write_text(json.dumps(config, indent = 2), encoding = "utf-8")
    (staging / _CLEF_HEAD_FILES[1]).write_text(
        json.dumps(self.head.config, indent = 2), encoding = "utf-8"
    )
    save_file(weights, str(staging / _CLEF_HEAD_FILES[0]))


# Cloudflare's joint_schema_model.py, vendored unmodified.
_REFERENCE_CODE = Path(__file__).resolve().parents[1] / "_vendor" / "clef" / "joint_schema_model.py"
_MERGED_FILES = ("config.json", "model*.safetensors", "model.safetensors.index.json")
_ADAPTER_FILES = (_ADAPTER_CONFIG, "adapter_model.safetensors", "adapter_model.bin")


def _save_clef(
    self,
    save_directory,
    tokenizer,
    token = None,
    exact = False,
) -> None:
    import shutil

    from .fsdp2_save import writes_off_rank0

    output = Path(save_directory)
    config, weights = _clef_head_weights(self, exact)
    source = Path(getattr(self, "_unsloth_source_folder", "") or output)
    dist = torch.distributed
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    # transformers 5 writes weights on rank 0 only; the cleanup of another rank would then delete them.
    with _staging(output) as staging, writes_off_rank0(self.encoder, rank):
        encoder = self.encoder
        if hasattr(encoder, "save_pretrained_merged"):
            # Unsloth's merge dequantizes a 4-bit base and writes the processor files too.
            encoder.save_pretrained_merged(
                str(staging),
                tokenizer,
                save_method = "merged_16bit",
                **({} if token is None else {"token": token}),
            )
            # A merge with local_dir = the save folder leaves huggingface_hub's .cache behind.
            shutil.rmtree(staging / ".cache", ignore_errors = True)
        else:
            if hasattr(encoder, "merge_and_unload"):
                encoder = copy.deepcopy(encoder).merge_and_unload()
            encoder.save_pretrained(str(staging))
            tokenizer.save_pretrained(str(staging))
        text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        # A tokenizer the caller grew (added tokens) is saved as it is.
        same_tokenizer = len(text_tokenizer) == getattr(self, "_unsloth_source_vocab", -1)
        for name in _CLEF_EXTRA_FILES:
            if not same_tokenizer and name.startswith("tokenizer"):
                continue
            if (source / name).is_file():
                shutil.copyfile(source / name, staging / name)
        # Cloudflare's loader is for Qwen3.5 vision backbones; ship it so the folder loads there too.
        architectures = getattr(self._backbone().config, "architectures", None) or []
        if (
            "Qwen3_5ForConditionalGeneration" in architectures
            and _REFERENCE_CODE.is_file()
            and not (staging / "joint_schema_model.py").exists()
        ):
            shutil.copyfile(_REFERENCE_CODE, staging / "joint_schema_model.py")
        _stamp_transformers_version(staging / "config.json")
        _write_clef_head(self, staging, config, weights)
        _commit_staged(
            staging, output, _CLEF_HEAD_FILES[0], stale = _MERGED_FILES[1:] + _ADAPTER_FILES
        )


def _save_clef_adapter(
    self,
    save_directory,
    tokenizer,
    exact = False,
) -> None:
    # Only the LoRA adapters, the head and the configs; from_pretrained puts them back on the base.
    output = Path(save_directory)
    config, weights = _clef_head_weights(self, exact)
    with _staging(output) as staging:
        self.encoder.save_pretrained(str(staging))
        adapter_config = staging / _ADAPTER_CONFIG
        if not adapter_config.is_file():
            raise RuntimeError(f"Unsloth: the adapters were not saved to {output}.")
        # Named as the user loaded it, not a local snapshot path or a pre-quantized mirror.
        if config.get("base_model"):
            adapter = json.loads(adapter_config.read_text(encoding = "utf-8"))
            adapter["base_model_name_or_path"] = config["base_model"]
            if config.get("base_revision"):
                adapter["revision"] = config["base_revision"]
            adapter_config.write_text(json.dumps(adapter, indent = 2), encoding = "utf-8")
        tokenizer.save_pretrained(str(staging))
        # A processor save can write a config.json of its own; this folder holds no merged weights.
        (staging / "config.json").unlink(missing_ok = True)
        _write_clef_head(self, staging, config, weights)
        _commit_staged(staging, output, _CLEF_HEAD_FILES[0], stale = _MERGED_FILES)


def _load_clef_checkpoint(model, folder: Path) -> None:
    # Resumes a DecisionTrainer checkpoint: the adapters and the float32 head saved by _save.
    from safetensors.torch import load_file

    if hasattr(model.encoder, "peft_config"):
        if not (folder / "adapter_model.safetensors").is_file():
            raise NotImplementedError(
                f"Unsloth: {folder} holds no LoRA adapters to resume this run from; start a new run."
            )
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(
            model.encoder, load_file(str(folder / "adapter_model.safetensors"))
        )
    else:
        # A full finetune checkpoints merged weights (_save); tied embeddings may be stored once.
        shards = sorted(folder.glob("model*.safetensors"))
        if not shards:
            raise NotImplementedError(f"Unsloth: {folder} holds no merged weights to resume from.")
        state = {}
        for shard in shards:
            state.update(load_file(str(shard)))
        missing, unexpected = model.encoder.load_state_dict(state, strict = False)
        tied = {k for k in missing if "lm_head" in k or "embed" in k}
        if unexpected or set(missing) - tied:
            raise RuntimeError(
                f"Unsloth: {folder} does not match this model "
                f"(missing {sorted(set(missing) - tied)[:3]}, unexpected {sorted(unexpected)[:3]})."
            )
    device = next(model.head.parameters()).device
    head = load_file(str(folder / _CLEF_HEAD_FILES[0]), device = str(device))
    model.head.load_state_dict({k: v.float() for k, v in head.items()}, strict = True)


def save_pretrained_clef(
    self,
    save_directory,
    tokenizer = None,
    **kwargs,
) -> None:
    # Adapters plus the head, as Unsloth's other models; a full finetune has none, so it saves merged.
    tokenizer = self._saved_temp_tokenizer if tokenizer is None else tokenizer
    if not hasattr(self.encoder, "peft_config"):
        return _save_clef(self, save_directory, tokenizer)
    return _save_clef_adapter(self, save_directory, tokenizer)


def push_to_hub_clef(
    self,
    repo_id,
    tokenizer = None,
    token = None,
    private = None,
    **kwargs,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token = token)
    repo_id = api.create_repo(repo_id, private = private, exist_ok = True).repo_id
    from ..save import _keep_hub_model_card, _refuse_private_push_to_public_repo

    _refuse_private_push_to_public_repo(repo_id, private, api = api)
    with tempfile.TemporaryDirectory() as folder:
        self.save_pretrained(folder, tokenizer)
        api.upload_folder(
            folder_path = folder,
            repo_id = repo_id,
            ignore_patterns = ["README.md"] if _keep_hub_model_card(api, repo_id) else None,
        )
    print(f"Unsloth: Saved the decision model to https://huggingface.co/{repo_id}")


def _attach_clef_saving(model) -> None:
    model.save_pretrained = types.MethodType(save_pretrained_clef, model)
    model.save_pretrained_merged = types.MethodType(save_pretrained_merged, model)
    model.push_to_hub = types.MethodType(push_to_hub_clef, model)
    model.push_to_hub_merged = types.MethodType(push_to_hub_merged, model)
    _attach_gguf_saving(model)


def _attach_gguf_saving(model) -> None:
    from .decision_gguf import push_to_hub_gguf, save_pretrained_gguf
    model.save_pretrained_gguf = types.MethodType(save_pretrained_gguf, model)
    model.push_to_hub_gguf = types.MethodType(push_to_hub_gguf, model)


def _install_clef_loss_scaler(accelerator, scaler, get_optimizer):
    accelerator.scaler = scaler
    # Accelerate unscales itself under native fp16; unscaling twice raises in GradScaler.
    if getattr(accelerator, "native_amp", False) and accelerator.mixed_precision == "fp16":
        return
    clip = accelerator.clip_grad_norm_

    def _clip_grad_norm(
        parameters,
        max_norm,
        norm_type = 2,
    ):
        scaler.unscale_(get_optimizer())
        return clip(parameters, max_norm, norm_type)

    accelerator.clip_grad_norm_ = _clip_grad_norm


def _clef_loss_scaler(model, args):
    """GradScaler for the float32 path, whose float16 backward loses Gemma 3's gradients unscaled (#14439)."""
    from .loader_utils import deepspeed_zero_stage, fsdp_version_requested

    device = compute_device(model)
    if (
        not _clef_forced_float32(model)
        or device.type not in ("cuda", "xpu")
        or getattr(args, "deepspeed", None)
        or getattr(args, "fsdp", None)
        or deepspeed_zero_stage() is not None
        or fsdp_version_requested()
    ):
        return None
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type)
    # torch < 2.3 has only the CUDA scaler.
    return torch.cuda.amp.GradScaler() if device.type == "cuda" else None


def _clef_mixed_precision(model, args) -> None:
    if _clef_forced_float32(model):
        if args.fp16 or args.bf16:
            print(
                "Unsloth: Qwen3.5 overflows under float16 autocast, so Clef trains without autocast, keeping float32 activations."
            )
        args.fp16 = args.bf16 = False
    elif args.fp16 and getattr(model._backbone(), "dtype", None) == torch.bfloat16:
        print("Unsloth: Clef is in bfloat16, so fp16 = True is switched to bf16 = True.")
        args.fp16, args.bf16 = False, True
    elif not args.fp16 and not args.bf16:
        # float32 norms (UNSLOTH_HIGH_PRECISION_LAYERNORM) beside 16-bit projections only run under autocast.
        amp = _clef_amp_dtype(model, compute_device(model))
        args.bf16 = amp == torch.bfloat16
        args.fp16 = amp == torch.float16
    precision = "bf16" if args.bf16 else "fp16" if args.fp16 else "no"
    # transformers 5 reads args.mixed_precision; 4.x reads this variable, set before the switches above.
    os.environ["ACCELERATE_MIXED_PRECISION"] = precision
    if hasattr(args, "mixed_precision"):
        args.mixed_precision = precision


class _LengthGroupedBatches(torch.utils.data.Sampler):
    # Similar-length micro-batches, shuffled so a step mixes lengths; longest first to show OOM.
    def __init__(self, lengths: list, batch_size: int, seed: int):
        self.lengths, self.batch_size, self.seed, self.epoch = lengths, batch_size, seed, 0

    def __len__(self):
        return len(self.lengths)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        from transformers.trainer_pt_utils import get_length_grouped_indices

        seed = self.seed + self.epoch
        order = get_length_grouped_indices(
            self.lengths, self.batch_size, generator = torch.Generator().manual_seed(seed)
        )
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        short = batches.pop() if len(batches) > 1 and len(batches[-1]) < self.batch_size else []
        rest = batches[1:]
        random.Random(seed).shuffle(rest)
        return iter([index for batch in batches[:1] + rest + [short] for index in batch])


class DecisionTrainer(Trainer):
    _pushes = False

    def __init__(
        self,
        model = None,
        args = None,
        *,
        head_learning_rate: Optional[float] = None,
        tokenizer = None,
        label_smoothing: Optional[float] = None,
        brier_weight: Optional[float] = None,
        ordinal_weight: Optional[float] = None,
        kl_weight: float = 0.0,
        permute_fields: Optional[bool] = None,
        **kwargs,
    ):
        # transformers 5.0 - 5.5 divides accumulated gradients twice without this patch.
        from ._utils import patch_gradient_accumulation_fix

        patch_gradient_accumulation_fix(Trainer)
        args = copy.copy(args) if args is not None else TrainingArguments(output_dir = "tmp_trainer")
        recipe = CLEF_RECIPE if getattr(model, "is_clef", False) else {}
        if label_smoothing is None:
            label_smoothing = args.label_smoothing_factor or recipe.get("label_smoothing", 0.0)
        self.label_smoothing = float(label_smoothing)
        self.brier_weight = float(
            recipe.get("brier_weight", 0.0) if brier_weight is None else brier_weight
        )
        self.ordinal_weight = float(
            recipe.get("ordinal_weight", 0.0) if ordinal_weight is None else ordinal_weight
        )
        self.kl_weight = float(kl_weight)
        if permute_fields is None:
            permute_fields = recipe.get("permute_fields", False)
        # KL penalty to the starting model, against forgetting.
        self._reference_head = None
        if self.kl_weight:
            if not getattr(model, "is_clef", False):
                raise NotImplementedError("Unsloth: kl_weight needs a Clef decision model.")
            # The reference is the backbone with its adapters off, which full finetuning does not have.
            if not hasattr(model.encoder, "disable_adapter"):
                raise NotImplementedError(
                    "Unsloth: kl_weight needs a LoRA Clef model, not full finetuning."
                )
            self._reference_head = copy.deepcopy(model.head).requires_grad_(False)
        args.remove_unused_columns = False
        # The model trains on one GPU: no DataParallel, and the batch stays per_device_train_batch_size.
        if args.parallel_mode == ParallelMode.NOT_DISTRIBUTED:
            args._n_gpu = 1
        if args.label_names is None:
            args.label_names = ["target"]
        clef = getattr(model, "is_clef", False)
        if clef:
            _clef_mixed_precision(model, args)
        if args.gradient_checkpointing:
            # Trainer would call model.gradient_checkpointing_enable, which only the encoder has.
            args.gradient_checkpointing = False
            if hasattr(args, "activation_checkpointing"):
                args.activation_checkpointing = False
            from unsloth.models._gc_config_default import (
                is_activation_checkpointing as _is_activation_checkpointing,
            )

            if not clef and not _is_activation_checkpointing(model.encoder):
                _gradient_checkpointing(model, True)
        if kwargs.get("processing_class") is None:
            kwargs["processing_class"] = tokenizer
        if kwargs.get("data_collator") is None:
            processing_class = kwargs["processing_class"]
            if processing_class is None:
                pad_token_id = getattr(model, "_saved_temp_tokenizer", None)
                pad_token_id = (
                    getattr(pad_token_id, "tokenizer", pad_token_id).pad_token_id
                    if clef
                    else model.encoder.config.pad_token_id
                )
            else:
                pad_token_id = getattr(processing_class, "tokenizer", processing_class).pad_token_id
            if clef:
                kwargs["data_collator"] = ClefDataCollator(
                    pad_token_id,
                    tokenizer = kwargs["processing_class"]
                    or getattr(model, "_saved_temp_tokenizer", None),
                    max_len = model.decision_config["max_len"],
                    permute_fields = permute_fields,
                    seed = args.seed,
                )
            else:
                kwargs["data_collator"] = DecisionDataCollator(pad_token_id)
        self.head_learning_rate = head_learning_rate
        super().__init__(model = model, args = args, **kwargs)
        backward = self.accelerator.backward

        def _backward(loss, **backward_kwargs):
            # Checkpointed layers rerun their forward here, so they need the forward's attention.
            with _no_cudnn_attention():
                return backward(loss, **backward_kwargs)

        self.accelerator.backward = _backward
        scaler = _clef_loss_scaler(model, self.args) if clef else None
        if scaler is not None:
            _install_clef_loss_scaler(
                self.accelerator,
                scaler,
                lambda: getattr(self.optimizer, "optimizer", self.optimizer),
            )

    @contextlib.contextmanager
    def _dataset_field_order(self):
        collator = self.data_collator
        permute = getattr(collator, "permute_fields", False)
        if permute:
            collator.permute_fields = False
        try:
            yield
        finally:
            if permute:
                collator.permute_fields = True

    _gathers_loss, _batch_questions = False, None

    def prediction_step(self, model, inputs, *args, **kwargs):
        self._batch_questions = [len(record.questions) for record in inputs.get("records", ())]
        step = super().prediction_step(model, inputs, *args, **kwargs)
        self._gathers_loss = step[0] is not None
        return step

    def _gather_questions(self, value):
        accelerator, questions = self.accelerator, self._batch_questions
        if accelerator.num_processes == 1:
            return accelerator.gather(value)

        def sizes(count):
            return accelerator.gather(torch.tensor([count], device = accelerator.device)).tolist()

        keep, state = len(questions), accelerator.gradient_state
        before = sum(sizes(keep)[: accelerator.process_index])
        if state.end_of_dataloader and state.remainder > 0:
            keep = min(keep, max(state.remainder - before, 0))
        kept_rows = {sum(questions): sum(questions[:keep]), len(questions): keep}

        def gather(tensor):
            if not tensor.ndim:
                return accelerator.gather(tensor)
            tensor = tensor[: kept_rows.get(len(tensor), len(tensor))]
            rows = sizes(len(tensor))
            padded = accelerator.gather(accelerator.pad_across_processes(tensor, dim = 0))
            return torch.cat([part[:n] for part, n in zip(padded.chunk(len(rows)), rows)])

        return recursively_apply(gather, value, error_on_other_type = True)

    def evaluation_loop(self, *args, **kwargs):
        if not getattr(self.model, "is_clef", False):
            return super().evaluation_loop(*args, **kwargs)
        trimmed = self.gather_function

        def gather(value):
            # Trainer trims to records: fits the loss, not Clef logits (one row per question).
            if self._gathers_loss or self._batch_questions is None:
                self._gathers_loss = False
                return trimmed(value)
            return self._gather_questions(value)

        self.gather_function = gather
        try:
            return super().evaluation_loop(*args, **kwargs)
        finally:
            self.gather_function = trimmed

    def evaluate(self, *args, **kwargs):
        with self._dataset_field_order():
            return super().evaluate(*args, **kwargs)

    def predict(self, *args, **kwargs):
        with self._dataset_field_order():
            return super().predict(*args, **kwargs)

    def train(self, *args, **kwargs):
        forwards = self.args.max_steps * self.args.gradient_accumulation_steps
        if forwards <= 0 and self.train_dataset is not None:
            batches = math.ceil(len(self.train_dataset) / self.args.train_batch_size)
            forwards = int(batches * self.args.num_train_epochs)
        amp_dtype = torch.bfloat16 if self.args.bf16 else torch.float16 if self.args.fp16 else None
        try:
            max_length = max(len(item["input_ids"]) for item in self.train_dataset)
        except (TypeError, KeyError, ValueError):
            max_length = None
        with compiled_encoder(self.model, forwards, amp_dtype, max_length):
            return super().train(*args, **kwargs)

    def _save(
        self,
        output_dir = None,
        state_dict = None,
    ):
        clef = getattr(self.model, "is_clef", False)
        if not clef and not self._pushes:
            return super()._save(output_dir, state_dict)
        # transformers >= 5.23 calls _save on every process.
        if not self.args.should_save:
            return
        output = Path(self.args.output_dir if output_dir is None else output_dir)
        tokenizer = self.processing_class or self.model._saved_temp_tokenizer
        if not clef:
            # The hub upload is the end product: a folder from_pretrained and Laya open.
            self.model.save_pretrained_merged(output, tokenizer)
            torch.save(self.args, str(output / "training_args.bin"))
            return
        if hasattr(self.model.encoder, "peft_config"):
            _save_clef_adapter(self.model, output, tokenizer, exact = True)
        else:
            _save_clef(self.model, output, tokenizer, exact = True)
        torch.save(self.args, str(output / "training_args.bin"))

    def _push_from_checkpoint(self, checkpoint_folder):
        # Trainer copies a fixed list of files from the checkpoint to the upload; the decision head is not on it.
        clef = getattr(self.model, "is_clef", False)
        names = (*_CLEF_HEAD_FILES, _DECISION_CONFIG, *_CLEF_EXTRA_FILES) if clef else ()
        if not copy_for_hub(self, checkpoint_folder, names):
            return
        return super()._push_from_checkpoint(checkpoint_folder)

    def push_to_hub(self, *args, **kwargs):
        self._pushes = True
        try:
            return super().push_to_hub(*args, **kwargs)
        finally:
            self._pushes = False

    def create_model_card(self, *args, **kwargs):
        # push_to_hub writes the card before it uploads, from two attributes that only the encoder has.
        base = self.model.decision_config.get("base_model")
        shown = {"config": types.SimpleNamespace(**({"_name_or_path": base} if base else {}))}
        if hasattr(self.model.encoder, "create_or_update_model_card"):
            shown["create_or_update_model_card"] = self.model.encoder.create_or_update_model_card
        vars(self.model).update(shown)
        try:
            return super().create_model_card(*args, **kwargs)
        finally:
            for name in shown:
                del vars(self.model)[name]

    def _load_from_checkpoint(
        self,
        resume_from_checkpoint,
        model = None,
    ):
        model = self.model if model is None else model
        if not getattr(model, "is_clef", False):
            return super()._load_from_checkpoint(resume_from_checkpoint, model)
        _load_clef_checkpoint(model, Path(resume_from_checkpoint))

    def _load_best_model(self):
        if not getattr(self.model, "is_clef", False):
            return super()._load_best_model()
        _load_clef_checkpoint(self.model, Path(self.state.best_model_checkpoint))

    def _get_train_sampler(self, train_dataset = None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        # With one micro-batch per step, length grouping would make each step one question type.
        if dataset is None or self.args.gradient_accumulation_steps == 1:
            return super()._get_train_sampler(train_dataset)
        return _LengthGroupedBatches(
            [len(item["input_ids"]) for item in dataset], self.args.train_batch_size, self.args.seed
        )

    _step_normalizers = None

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, num_items = super().get_batch_samples(epoch_iterator, num_batches, device)
        world = self.accelerator.num_processes
        if not getattr(self.args, "average_tokens_across_devices", True):
            world = 1
        self._step_normalizers = None
        if batches and (len(batches) > 1 or world > 1):
            counts = torch.zeros(2, dtype = torch.long, device = device)
            for batch in batches:
                counts[0] += len(batch["target"])
                if batch.get("ordinal") is not None:
                    counts[1] += batch["ordinal"].to(device).sum()
            if world > 1:
                counts = self.accelerator.gather(counts[None]).sum(0)
            # Trainer and DDP each average, so cancel both (#21279).
            self._step_normalizers = counts.clamp_min(1) / (len(batches) * world)
        return batches, num_items

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        target = inputs.pop("target")
        ordinal = inputs.pop("ordinal", None)
        share, ordinal_normalizer = 1.0, None
        if model.training and self._step_normalizers is not None:
            share = len(target) / self._step_normalizers[0]
            ordinal_normalizer = self._step_normalizers[1] * share
        inputs = pad_length(model, inputs)
        with _no_cudnn_attention():
            logits, _ = model(**inputs)
        mask = inputs["marker_mask"]
        loss = _decision_loss(
            logits,
            target,
            mask,
            ordinal,
            self.label_smoothing,
            self.brier_weight,
            self.ordinal_weight,
            ordinal_normalizer,
        )
        if self._reference_head is not None:
            unwrapped = self.accelerator.unwrap_model(model)
            with torch.no_grad(), unwrapped.encoder.disable_adapter(), _no_cudnn_attention():
                reference, _ = unwrapped(**inputs, head = self._reference_head)
            log_ref = torch.log_softmax(reference.float().masked_fill(~mask, -1e4), -1)
            log_p = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), -1)
            kl = (log_ref.exp() * (log_ref - log_p) * mask).sum(-1).mean()
            loss = loss + self.kl_weight * kl
        loss = loss * share
        return (loss, {"loss": loss, "logits": logits}) if return_outputs else loss

    def create_optimizer(self, model = None):
        if self.optimizer is not None:
            return self.optimizer
        model = self.model if model is None else model
        decay = set(self.get_decay_parameter_names(model))
        head_lr = HEAD_LEARNING_RATE if self.head_learning_rate is None else self.head_learning_rate
        groups = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                groups.setdefault((name.startswith("encoder."), name in decay), []).append(param)
        optimizer_cls, optimizer_kwargs = (
            self.optimizer_cls_and_kwargs or self.get_optimizer_cls_and_kwargs(self.args, model)
        )
        self.optimizer = optimizer_cls(
            [
                {
                    "params": params,
                    "weight_decay": self.args.weight_decay if decayed else 0.0,
                    **({} if encoder else {"lr": head_lr}),
                }
                for (encoder, decayed), params in groups.items()
            ],
            **optimizer_kwargs,
        )
        return self.optimizer


@torch.no_grad()
def _logits(
    model,
    items: list,
    pad_token_id: int,
    batch_size: int = 16,
) -> list:
    device = compute_device(model)
    amp_dtype = _amp_dtype(device)
    collate = DecisionDataCollator(pad_token_id)
    was_training = model.training
    model.eval()
    # Similar lengths share a batch, so little is padded; logits go back in the callers' order.
    order = sorted(range(len(items)), key = lambda i: len(items[i]["input_ids"]))
    out = [None] * len(items)
    for start in range(0, len(items), batch_size):
        indices = order[start : start + batch_size]
        chunk = [items[i] for i in indices]
        batch = collate(chunk)
        batch.pop("target")
        autocast = torch.autocast(device.type, dtype = amp_dtype, enabled = amp_dtype is not None)
        with autocast, _no_cudnn_attention():
            logits, _ = model(**{k: v.to(device) for k, v in batch.items()})
        logits = logits.float().cpu()
        for row, i in enumerate(indices):
            out[i] = logits[row, : len(items[i]["markers"])]
    model.train(was_training)
    return out


def save_pretrained_merged(
    self,
    save_directory,
    tokenizer = None,
    save_method = "merged_16bit",
    **kwargs,
) -> None:
    from safetensors.torch import save_file

    if save_method != "merged_16bit":
        raise NotImplementedError(
            f"Unsloth: decision models are saved merged in 16-bit, not as {save_method!r}."
        )
    tokenizer = self._saved_temp_tokenizer if tokenizer is None else tokenizer
    if getattr(self, "is_clef", False):
        return _save_clef(self, save_directory, tokenizer, kwargs.get("token"))
    encoder = self.encoder
    if hasattr(encoder, "merge_and_unload"):
        # Merged on a CPU copy: the model keeps its adapters and the GPU never holds a second encoder.
        device = next(encoder.parameters()).device
        encoder.to("cpu")
        try:
            encoder = copy.deepcopy(encoder).merge_and_unload()
        finally:
            self.encoder.to(device)
    state = {f"encoder.{k}": v for k, v in encoder.state_dict().items()}
    state.update((k, v) for k, v in self.state_dict().items() if not k.startswith("encoder."))
    weights = {}
    for name, value in state.items():
        value = value.detach().to("cpu", torch.float16).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(
                f"Unsloth: {name} has NaN or values too large for float16, so the model cannot be saved."
            )
        weights[name] = value
    encoder_config = self._unsloth_encoder_config
    vocab = encoder.get_input_embeddings().num_embeddings
    if json.loads(encoder_config).get("vocab_size") != vocab:
        # A caller-grown tokenizer resized the embedding; the source config keeps its bytes otherwise.
        encoder_config = json.dumps({**json.loads(encoder_config), "vocab_size": vocab}, indent = 2)
    del encoder, state
    config = json.dumps({**self.decision_config, "fine_tuned": True}, indent = 2)

    with _staging(Path(save_directory)) as staging:
        save_file(weights, str(staging / "model.safetensors"))
        (staging / "encoder").mkdir()
        (staging / "encoder" / "config.json").write_text(encoder_config, encoding = "utf-8")
        tokenizer.save_pretrained(str(staging / "tokenizer"))
        _laya().agent._fix_tokenizer_config(str(staging))
        (staging / "rl_agent_config.json").write_text(config, encoding = "utf-8")
        # A folder with rl_agent_config.json is a complete checkpoint, so it moves in last.
        _commit_staged(staging, Path(save_directory), "rl_agent_config.json")


def push_to_hub_merged(
    self,
    repo_id,
    tokenizer = None,
    save_method = "merged_16bit",
    token = None,
    private = None,
    **kwargs,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token = token)
    repo_id = api.create_repo(repo_id, private = private, exist_ok = True).repo_id
    from ..save import _refuse_private_push_to_public_repo

    _refuse_private_push_to_public_repo(repo_id, private, api = api)
    with tempfile.TemporaryDirectory() as folder:
        self.save_pretrained_merged(folder, tokenizer, save_method)
        api.upload_folder(folder_path = folder, repo_id = repo_id)
    print(f"Unsloth: Saved the decision model to https://huggingface.co/{repo_id}")


# Decision models in Laya's rl_agent_config.json layout: any encoder plus a typed decision head.
class FastDecisionModel:
    @staticmethod
    def from_pretrained(
        model_name: str,
        subfolder: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        dtype = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        full_finetuning: bool = False,
        token: Optional[str] = None,
        revision: Optional[str] = None,
        local_files_only: bool = False,
        use_gradient_checkpointing = "unsloth",
        random_state: int = 3407,
        **kwargs,
    ):
        if load_in_8bit:
            raise NotImplementedError("Unsloth: decision models do not support load_in_8bit.")
        if kwargs.get("decision_head") is None and _is_plain_lm(
            model_name, subfolder, token, revision, local_files_only
        ):
            kwargs["decision_head"] = "clef"
        if kwargs.get("decision_head") is not None:
            # A plain language model plus a fresh (or given) decision head: see decision_from_lm.py.
            from .decision_from_lm import load_lm_as_decision_model
            if subfolder:
                model_name = _lm_subfolder(model_name, subfolder, token, revision, local_files_only)
            return load_lm_as_decision_model(
                model_name,
                max_seq_length = max_seq_length,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                full_finetuning = full_finetuning,
                token = token,
                revision = revision,
                local_files_only = local_files_only,
                use_gradient_checkpointing = use_gradient_checkpointing,
                random_state = random_state,
                **kwargs,
            )
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        folder = _checkpoint_folder(model_name, subfolder, token, revision, local_files_only)
        if load_in_4bit and not is_clef_checkpoint(folder):
            raise NotImplementedError(
                "Unsloth: Laya decision models train in 16-bit, so load_in_4bit is not supported."
            )
        if is_clef_checkpoint(folder):
            return _load_clef(
                folder,
                max_seq_length,
                dtype,
                load_in_4bit,
                full_finetuning,
                token,
                use_gradient_checkpointing,
                kwargs,
                model_name = model_name,
            )
        config = json.loads((folder / "rl_agent_config.json").read_text(encoding = "utf-8"))
        # The base model's training record does not describe the fine-tune.
        config.pop("training", None)
        tokenizer = AutoTokenizer.from_pretrained(str(folder / "tokenizer"))
        encoder = AutoModel.from_config(
            _encoder_config(folder / "encoder"), attn_implementation = "sdpa"
        )
        model = _laya().common.DecisionModel(
            encoder, config.get("head_layers", 2), len(config.get("act_costs", {})) + 1
        )
        model.load_state_dict(load_file(str(folder / "model.safetensors")), strict = True)
        # ModernBERT would otherwise torch.compile parts of the encoder.
        model.encoder.config.reference_compile = False

        positions = int(getattr(model.encoder.config, "max_position_embeddings", TRAIN_MAX_LEN))
        config["max_len"], config["head_max_len"] = _served_lengths(
            config, positions, max_seq_length
        )
        model.decision_config = config

        device = _device()
        model.float()
        if not full_finetuning:
            dtype = dtype or (torch.float32 if device.type == "cpu" else torch.float16)
            # Weights only: the rotary buffers stay fp32, as they are when the model is served.
            for param in model.encoder.parameters():
                param.requires_grad_(False)
                param.data = param.data.to(dtype)
        model.to(device)
        _mark_full_finetuning(model, full_finetuning)
        _gradient_checkpointing(model, use_gradient_checkpointing)

        model._saved_temp_tokenizer = tokenizer
        model._unsloth_encoder_config = (folder / "encoder" / "config.json").read_text(
            encoding = "utf-8"
        )
        model.save_pretrained_merged = types.MethodType(save_pretrained_merged, model)
        model.push_to_hub_merged = types.MethodType(push_to_hub_merged, model)
        _attach_gguf_saving(model)
        return model, tokenizer

    @staticmethod
    @seed_default_lora_init
    def get_peft_model(
        model,
        r = 64,
        target_modules = "all-linear",
        lora_alpha = 64,
        lora_dropout = 0.0,
        bias = "none",
        layers_to_transform = None,
        layers_pattern = None,
        use_gradient_checkpointing = "unsloth",
        # None keeps the caller's RNG (#14327); pass an int for a fixed LoRA init.
        random_state = None,
        max_seq_length = None,
        use_rslora = False,
        use_dora = False,
        modules_to_save = None,
        init_lora_weights = True,
        loftq_config = {},
        **kwargs,
    ):
        if getattr(model, "_unsloth_full_finetuning", False):
            print("Unsloth: Full finetuning is enabled, so .get_peft_model has no effect")
            return model
        if hasattr(model.encoder, "peft_config"):
            raise RuntimeError("Unsloth: You already added LoRA adapters to your model!")
        if getattr(model, "is_clef", False):
            unsupported = {
                "use_dora": use_dora,
                "layers_to_transform": layers_to_transform,
                "layers_pattern": layers_pattern,
                "loftq_config": loftq_config,
                "init_lora_weights": init_lora_weights is not True,
            }
            unsupported = [name for name, value in unsupported.items() if value]
            if unsupported:
                raise NotImplementedError(
                    f"Unsloth: Clef LoRA does not support {', '.join(unsupported)} yet."
                )
            return _clef_peft_model(
                model,
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                lora_dropout = lora_dropout,
                bias = bias,
                use_gradient_checkpointing = use_gradient_checkpointing,
                random_state = random_state,
                use_rslora = use_rslora,
                modules_to_save = modules_to_save,
                **kwargs,
            )
        from peft import LoraConfig, get_peft_model
        from transformers import set_seed
        from ._utils import _save_new_tokens, _train_embedding_in_float32

        modules_to_save = _save_new_tokens(
            model.encoder, modules_to_save, kwargs.get("trainable_token_indices")
        )
        if random_state is not None:
            set_seed(random_state)
        model.encoder = get_peft_model(
            model.encoder,
            LoraConfig(
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                lora_dropout = lora_dropout,
                bias = bias,
                layers_to_transform = layers_to_transform,
                layers_pattern = layers_pattern,
                use_rslora = use_rslora,
                use_dora = use_dora,
                modules_to_save = modules_to_save,
                init_lora_weights = init_lora_weights,
                loftq_config = {} if loftq_config is None else loftq_config,
                **kwargs,
            ),
        )
        _train_embedding_in_float32(model.encoder)
        _lean_lora(model.encoder)
        _gradient_checkpointing(model, use_gradient_checkpointing)
        return model

    @staticmethod
    def freeze_backbone(model):
        # Head-only warm-up for a fresh decision head; undo with unfreeze_backbone.
        from .decision_from_lm import freeze_backbone
        return freeze_backbone(model)

    @staticmethod
    def unfreeze_backbone(model):
        from .decision_from_lm import unfreeze_backbone
        return unfreeze_backbone(model)

    @staticmethod
    def for_inference(model):
        model.eval()
        return model

    @staticmethod
    def for_training(model, use_gradient_checkpointing = True):
        model.train()
        if getattr(model, "is_clef", False):
            return model
        from unsloth.models._gc_config_default import (
            is_activation_checkpointing as _is_activation_checkpointing,
        )

        if not use_gradient_checkpointing:
            model.encoder.gradient_checkpointing_disable()
        elif not _is_activation_checkpointing(model.encoder):
            _gradient_checkpointing(model, use_gradient_checkpointing)
        return model

    @staticmethod
    def build_dataset(
        rows,
        tokenizer,
        model,
        validate: Optional[Callable[[str, dict], None]] = None,
    ) -> tuple:
        max_len = int(model.decision_config.get("max_len", 512))
        head_max_len = int(model.decision_config.get("head_max_len", 192))
        items, report, skips = (
            [],
            {"total": 0, "skipped": 0, "reason": None, "truncated": 0, "json_text_states": 0},
            {},
        )

        def skip(
            index,
            reason,
            name = None,
        ):
            report["skipped"] += 1
            report.get("unused", {}).pop((index, str(name)), None)
            where = f"row {index + 1}" if name is None else f'row {index + 1}: "{name}"'
            skips.setdefault(reason, [0, f"{where} {reason}"])[0] += 1

        if getattr(model, "is_clef", False):
            items = _clef_items(rows, tokenizer, max_len, validate, report, skip)
            rows = ()
        else:
            common, tokenizer = _laya().common, _MemoTokenizer(tokenizer)
        for index, row in enumerate(rows):
            row = row if isinstance(row, dict) else {}
            state = _parsed(row.get("state"))
            questions = _parsed(row.get("questions"))
            gold = _parsed(row["gold"] if row.get("gold") is not None else row.get("answers"))
            if state is None or not isinstance(questions, dict) or not isinstance(gold, dict):
                report["total"] += 1
                skip(index, "needs state, questions and gold")
                continue
            for name, question in questions.items():
                report["total"] += 1
                if name not in gold:
                    skip(index, "has no gold", name)
                    continue
                try:
                    if validate is not None:
                        validate(name, question)
                    internal = _internal(question, name)
                    target, label = _target(
                        internal, _parsed(gold[name]), _count_unused(report, index, name)
                    )
                    ids, markers = common.build_sequence(
                        tokenizer, state, internal, max_len, head_max_len
                    )
                except (TypeError, ValueError) as exc:
                    skip(index, str(exc), name)
                    continue
                if len(markers) != len(target):
                    skip(index, f"options exceed the {max_len}-token context", name)
                    continue
                items.append(
                    {
                        "input_ids": ids,
                        "markers": markers,
                        "qtype": common.QTYPES[internal["t"]],
                        "target": target,
                        "label": label,
                        "row": index,
                    }
                )
        if skips:
            # The most common reason, shown with the first decision it applied to.
            count, example = max(skips.values(), key = lambda skipped: skipped[0])
            report["reason"] = (
                example if count == 1 else f"{example} (and {count - 1:,} more like it)"
            )
        _tell_unused(report)
        # Over max_seq_length the end of the state is cut, never questions or options.
        report["truncated"] = sum(len(item["input_ids"]) >= max_len for item in items)
        if report["truncated"]:
            print(
                f"Unsloth: {report['truncated']:,} of {len(items):,} training inputs are longer than "
                f"max_seq_length = {max_len}, so the end of their state is cut. Raise "
                "max_seq_length to train on all of it."
            )
        return items, report

    rows_problem = staticmethod(_rows_problem)

    @staticmethod
    def split_holdout(
        items: list,
        seed: int = 3407,
        fraction: float = 0.1,
        max_items: int = HOLDOUT_MAX,
    ):
        # Counted in decisions: a Clef item holds every question of its row.
        sizes = Counter()
        for item in items:
            sizes[item["row"]] += len(item.get("labels", (None,)))
        target = min(max_items, int(sum(sizes.values()) * fraction))
        rows = sorted(sizes)
        random.Random(seed).shuffle(rows)
        held, count = set(), 0
        # Whole rows that still fit under the target; the last row always stays in training.
        for row in rows[:-1]:
            if count + sizes[row] <= target:
                held.add(row)
                count += sizes[row]
        return (
            [item for item in items if item["row"] not in held],
            [item for item in items if item["row"] in held],
        )

    @staticmethod
    def predict(
        model,
        tokenizer,
        state,
        questions: dict,
        *,
        images = None,
    ) -> dict:
        """Answers one Decision API request; a Clef reads `images` when tokenizer is the processor."""
        if not isinstance(questions, dict) or not questions:
            raise DecisionDataError("questions must be a non-empty dict of name to question")
        if getattr(model, "is_clef", False):
            questions = {str(name): _clef_question(q) for name, q in questions.items()}
            # Read up to CLEF_SERVE_MAX_LEN tokens, like serving, even past the training cut.
            max_length = max(
                int(model.decision_config.get("max_len", CLEF_MAX_LEN)), CLEF_SERVE_MAX_LEN
            )
            return _clef_decide(
                model,
                tokenizer,
                state,
                questions,
                max_length = max_length,
                predicted = True,
                images = _row_images({"images": images}),
            )["answers"]
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if images:
            raise DecisionDataError("images require a Clef multimodal model and processor")
        decided = _laya_decide(model, tokenizer, _parsed(state), questions, predicted = True)
        return decided["answers"]

    @staticmethod
    def evaluate(
        model,
        tokenizer,
        items: list,
        batch_size = None,
    ) -> dict:
        logits, items = _decision_logits(model, tokenizer, items, batch_size)
        return _metrics(logits, items, _served_temperatures(model.decision_config, logits, items))

    @staticmethod
    def calibrate(
        model,
        tokenizer,
        items: list,
        batch_size = None,
    ) -> dict:
        common = _laya().common
        config = model.decision_config
        fallback = [common.clamp_temperature(t) for t in config.get("temperature", [1.0] * 3)]
        logits, items = _decision_logits(model, tokenizer, items, batch_size)
        clef = getattr(model, "is_clef", False)
        if clef:
            return _calibrate_clef(config, logits, items)
        everything = range(len(items))
        temperature, fitted = _fit_temperatures(logits, items, everything, fallback)
        # Reported numbers score each half of the rows with temperatures fitted on the other half.
        half = {row: i % 2 for i, row in enumerate(sorted({item["row"] for item in items}))}
        per_item = [1.0] * len(items)
        for side in (0, 1):
            other = [i for i in everything if half[items[i]["row"]] != side]
            side_temperature, _ = _fit_temperatures(logits, items, other, fallback)
            for i in everything:
                if half[items[i]["row"]] == side:
                    per_item[i] = side_temperature[items[i]["qtype"]]
        config["temperature"] = temperature
        buckets = {
            key: value
            for key, value in (config.pop("temperature_by_options", None) or {}).items()
            if common.QTYPES.get(key.split(":")[0]) not in fitted
        }
        if buckets:
            config["temperature_by_options"] = buckets
        return {**_metrics(logits, items, per_item), "fitted_types": sorted(fitted)}
