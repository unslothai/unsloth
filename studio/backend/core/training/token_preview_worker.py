# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tokenizer-only preview subprocess; same formatting and masking as training, and never uses a GPU."""

from __future__ import annotations

import copy
import os
import queue
import sys
import traceback
import types
from pathlib import Path
from typing import Any

# Long enough to type between edits, short enough that an abandoned dialog does not keep torch in memory.
IDLE_TIMEOUT_S = 300
# A token list this long already fills the dialog; the counts below still cover the whole row.
MAX_TOKENS_SHOWN = 4096
PRETOKENIZED_FORMAT = "pretokenized"  # utils.datasets.pretokenized, kept import-free here

_EXAMPLE_CONVERSATION = [
    {"role": "user", "content": "What is the capital of Hungary?"},
    {"role": "assistant", "content": "The capital of Hungary is Budapest."},
]

_STANDARD_CONTEXT_LENGTHS = (
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
)


def _recommend_max_seq_length(lengths: list[int], tokenizer: Any = None) -> int | None:
    """Smallest standard context length bucket covering the longest sampled dataset row (#18236)."""
    valid = [int(n) for n in lengths if isinstance(n, (int, float)) and n > 0]
    if not valid:
        return None
    max_tokens = max(valid)
    model_cap = getattr(tokenizer, "model_max_length", None)
    if (
        not isinstance(model_cap, int)
        or isinstance(model_cap, bool)
        or model_cap < _STANDARD_CONTEXT_LENGTHS[0]
        or model_cap > _STANDARD_CONTEXT_LENGTHS[-1]
    ):
        model_cap = _STANDARD_CONTEXT_LENGTHS[-1]
    for bucket in _STANDARD_CONTEXT_LENGTHS:
        if bucket >= max_tokens:
            return min(bucket, model_cap)
    return min(_STANDARD_CONTEXT_LENGTHS[-1], model_cap)


def _load_tokenizer(config: dict):
    from transformers import AutoTokenizer

    source = config.get("tokenizer_source") or config["model_name"]
    token = config.get("hf_token")
    try:
        return AutoTokenizer.from_pretrained(source, token = token, trust_remote_code = False)
    except Exception as root_error:
        # Spark-TTS keeps its tokenizer under LLM/, as _spark_tts_tokenizer_kwargs reads it for training. No
        # adapter base fallback: that repo comes from the adapter's own config, which the route never authorized.
        try:
            return AutoTokenizer.from_pretrained(
                source, token = token, trust_remote_code = False, subfolder = "LLM"
            )
        except Exception:
            raise root_error from None


def _byte_level_decoder() -> dict:
    """GPT-2's byte-to-unicode table, inverted: byte-level BPE vocabularies spell every byte as one of these."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    printable += list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = {}, 0
    for byte in range(256):
        if byte in printable:
            chars[chr(byte)] = byte
        else:
            chars[chr(256 + extra)] = byte
            extra += 1
    return chars


_BYTE_LEVEL = _byte_level_decoder()


def _token_text(tokenizer, token_id: int, raw: str) -> str:
    """The token as text. A piece holding part of a multi-byte character decodes to U+FFFD on its
    own, so its bytes are spelled out instead: Llama's "ű" after a space is "Ġ" + 0xC5, then 0xB1."""
    text = tokenizer.decode([token_id])
    # Legacy SentencePiece decoding (Mistral, Llama 2) drops the word-initial space of a lone "▁" piece.
    if raw.startswith("▁") and not text.startswith(" "):
        text = " " + text
    if "\ufffd" not in text or not raw:
        return text
    if all(char in _BYTE_LEVEL for char in raw):
        data = bytes(_BYTE_LEVEL[char] for char in raw)
        return "".join(
            char if char.isprintable() or char in " \n\t" else f"<0x{ord(char) - 0xDC00:02X}>"
            for char in data.decode("utf-8", errors = "surrogateescape")
        )
    return raw


def _render_tokens(tokenizer, input_ids: list, labels: list | None) -> dict:
    shown = input_ids[:MAX_TOKENS_SHOWN]
    raw_pieces = tokenizer.convert_ids_to_tokens(shown)
    tokens = []
    for index, token_id in enumerate(shown):
        trained = labels is None or labels[index] != -100
        tokens.append(
            [int(token_id), _token_text(tokenizer, token_id, raw_pieces[index] or ""), trained]
        )
    trained_count = (
        len(input_ids) if labels is None else sum(1 for label in labels if label != -100)
    )
    return {
        "tokens": tokens,
        "input_ids": [int(token_id) for token_id in input_ids],
        "num_tokens": len(input_ids),
        "num_trained": trained_count,
        "num_hidden": max(0, len(input_ids) - len(shown)),
    }


def _mask(
    tokenizer,
    model_name: str,
    encoded: dict,
    dataset_template: str | None = None,
) -> tuple[list, dict]:
    """Labels for each row via apply_completion_masking, the call the training worker makes."""
    from datasets import Dataset
    from unsloth.chat_templates import train_on_responses_only
    from utils.datasets.completion_masking import apply_completion_masking

    markers: dict[str, Any] = {}
    notes: list[str] = []

    def preview_train_fn(
        trainer,
        instruction_part = None,
        response_part = None,
        **_ignored,
    ):
        inner = getattr(trainer.processing_class, "tokenizer", trainer.processing_class)
        markers["instruction_part"] = instruction_part or getattr(
            inner, "_unsloth_input_part", None
        )
        markers["response_part"] = response_part or getattr(inner, "_unsloth_output_part", None)
        label_fn = train_on_responses_only(
            None,
            instruction_part = instruction_part,
            response_part = response_part,
            tokenizer = trainer.processing_class,
            return_function = True,
        )
        trainer.train_dataset = trainer.train_dataset.map(label_fn, batched = True)
        return trainer

    trainer = types.SimpleNamespace(
        processing_class = tokenizer,
        train_dataset = Dataset.from_dict({"input_ids": encoded["input_ids"]}),
        eval_dataset = None,
    )
    trainer, applied = apply_completion_masking(
        trainer,
        model_name,
        preview_train_fn,
        notify = lambda level, message: notes.append(message),
        dataset_template = dataset_template,
    )
    masking = {"applied": bool(applied), "notes": notes, **markers}
    if not applied:
        return [None] * len(encoded["input_ids"]), masking
    return list(trainer.train_dataset["labels"]), masking


def _format_rows(tokenizer, config: dict, rows: list) -> tuple[list, str, str | None]:
    from datasets import Dataset
    from utils.datasets import format_and_template_dataset
    from utils.datasets.raw_text import prepare_raw_text_dataset

    dataset = Dataset.from_list(rows)
    if config.get("raw_text"):
        result = prepare_raw_text_dataset(
            dataset,
            mode_label = "CPT" if config.get("is_cpt") else "raw text",
            split_name = "train",
            eos_token = getattr(tokenizer, "eos_token", None),
            append_eos = True,
        )
        return list(result.dataset["text"]), "raw_text", None

    info = format_and_template_dataset(
        dataset,
        model_name = config["model_name"],
        tokenizer = tokenizer,
        is_vlm = False,
        format_type = config.get("format_type") or "auto",
        dataset_name = config.get("dataset_name"),
        custom_format_mapping = config.get("custom_format_mapping"),
        prefer_native_alpaca = True,
        # In-process: a pool for three rows costs seconds and changes nothing in the output.
        num_proc = 1,
    )
    if not info.get("success", True):
        raise ValueError("; ".join(info.get("errors") or []) or "Dataset formatting failed")
    final_format = str(info.get("final_format", "")).lower()
    if final_format == PRETOKENIZED_FORMAT:
        return info["dataset"].to_list(), final_format, None
    return list(info["dataset"]["text"]), final_format, info.get("dataset_template")


def _pretokenized(tokenizer, model_name: str, rows: list, max_length: int, request: dict):
    """IDs, labels, full lengths and masking for pre-tokenized rows, as training prepares them: truncated by
    prepare_pretokenized_dataset, trained where the rows' own labels say, else masked from input_ids."""
    from datasets import Dataset
    from utils.datasets.pretokenized import (
        _checked_masks,
        effective_labels,
        has_custom_labels,
        prepare_pretokenized_dataset,
        resolve_completion_only_loss,
    )

    # Lengths after masked padding is trimmed, so only a real max_seq_length cut reads as truncation.
    dataset = prepare_pretokenized_dataset(Dataset.from_list(rows), max_seq_length = None)
    full_lengths = [len(ids) for ids in dataset["input_ids"]]
    dataset = prepare_pretokenized_dataset(dataset, max_seq_length = max_length)
    input_ids = [list(ids) for ids in dataset["input_ids"]]
    custom = has_custom_labels(dataset)
    if not custom and request.get("train_on_completions"):
        labels, masking = _mask(tokenizer, model_name, {"input_ids": input_ids})
        return input_ids, labels, full_lengths, masking
    completion_only = resolve_completion_only_loss(dataset, request.get("completion_only_loss"))
    if custom or _checked_masks(dataset.column_names, completion_only):
        labels = [effective_labels(row, completion_only) for row in dataset]
        return input_ids, labels, full_lengths, {"applied": False, "notes": []}
    return input_ids, [None] * len(input_ids), full_lengths, {"applied": False, "notes": []}


def _sample_indices(total: int, count: int, seed: int) -> list[int]:
    import random
    if total <= count:
        return list(range(total))
    return random.Random(seed).sample(range(total), count)


def _sample(texts: list, count: int, seed: int) -> list:
    return [texts[i] for i in _sample_indices(len(texts), count, seed)]


def _preview(tokenizer, config: dict, request: dict) -> dict:
    from utils.datasets.chat_templates import get_training_chat_template
    from utils.datasets.online_tokenization import resolve_add_special_tokens

    model_name = config["model_name"]
    pool_rows = None
    sample_indices: list[int] | None = None
    if request.get("text") and request.get("raw_text"):
        texts, final_format, dataset_template = _format_rows(
            tokenizer, request, [{"text": request["text"]}]
        )
        first_text = texts[0]
    elif request.get("text") is not None:
        texts, final_format = [request["text"]], str(request.get("final_format") or "").lower()
        dataset_template = (
            "alpaca"
            if final_format == "alpaca" and request.get("alpaca_serialization") != "native"
            else None
        )
        first_text = texts[0]
    else:
        # Copy the tokenizer: templates mutate it; the pool decides raw-text and BOS rules.
        pool_rows, final_format, dataset_template = _format_rows(
            copy.deepcopy(tokenizer), {**config, **request}, request["rows"]
        )
        first_text = pool_rows[0] if pool_rows else None
        sample_indices = _sample_indices(
            len(pool_rows), int(request.get("num_samples") or 3), request.get("seed") or 0
        )
        texts = [pool_rows[i] for i in sample_indices]
    if not getattr(tokenizer, "chat_template", None):
        tokenizer = copy.deepcopy(tokenizer)
    tokenizer = get_training_chat_template(tokenizer, model_name, final_format)

    max_length = int(request.get("max_seq_length") or 2048)
    if final_format == PRETOKENIZED_FORMAT:
        add_special_tokens = False
        if pool_rows is not None and sample_indices is not None:
            from datasets import Dataset
            from utils.datasets.pretokenized import has_custom_labels, prepare_pretokenized_dataset

            pool_ds = prepare_pretokenized_dataset(
                Dataset.from_list(pool_rows), max_seq_length = None
            )
            pool_lengths = [len(ids) for ids in pool_ds["input_ids"]]
            sampled_ds = prepare_pretokenized_dataset(
                pool_ds.select(sample_indices), max_seq_length = max_length
            )
            full_lengths = [pool_lengths[i] for i in sample_indices]
            all_ids = [list(ids) for ids in sampled_ds["input_ids"]]
            if has_custom_labels(sampled_ds):
                labels = [list(row) for row in sampled_ds["labels"]]
                masking = {"applied": False, "notes": []}
            elif request.get("train_on_completions"):
                labels, masking = _mask(tokenizer, model_name, {"input_ids": all_ids})
            else:
                labels = [None] * len(all_ids)
                masking = {"applied": False, "notes": []}
        else:
            all_ids, labels, full_lengths, masking = _pretokenized(
                tokenizer, model_name, texts, max_length, request
            )
            pool_lengths = list(full_lengths)
        texts = [tokenizer.decode(ids) for ids in all_ids]
    else:
        add_special_tokens = resolve_add_special_tokens(tokenizer, first_text)
        if pool_rows is not None and sample_indices is not None:
            pool_ids = tokenizer(pool_rows, add_special_tokens = add_special_tokens)["input_ids"]
            pool_lengths = [len(ids) for ids in pool_ids]
            full_lengths = [pool_lengths[i] for i in sample_indices]
            all_ids = [list(pool_ids[i][:max_length]) for i in sample_indices]
            encoded = {"input_ids": all_ids}
        else:
            full_ids = tokenizer(texts, add_special_tokens = add_special_tokens)["input_ids"]
            pool_lengths = [len(ids) for ids in full_ids]
            full_lengths = pool_lengths
            all_ids = [list(ids[:max_length]) for ids in full_ids]
            encoded = {"input_ids": all_ids}
        masking = {"applied": False, "notes": []}
        labels = [None] * len(texts)
        if request.get("train_on_completions") and final_format != "raw_text" and any(texts):
            labels, masking = _mask(tokenizer, model_name, encoded, dataset_template)

    samples = []
    for text, input_ids, row_labels, full_length in zip(texts, all_ids, labels, full_lengths):
        sample = _render_tokens(tokenizer, list(input_ids), row_labels)
        sample["text"] = text
        sample["truncated_from"] = full_length if full_length > len(input_ids) else None
        samples.append(sample)

    example_text = None
    if getattr(tokenizer, "chat_template", None):
        try:
            example_text = tokenizer.apply_chat_template(_EXAMPLE_CONVERSATION, tokenize = False)
        except Exception:
            example_text = None

    max_row_tokens = max(pool_lengths) if pool_lengths else None
    recommended_max_seq_length = _recommend_max_seq_length(pool_lengths, tokenizer)

    return {
        "samples": samples,
        "masking": masking,
        "final_format": final_format or None,
        "alpaca_serialization": (
            ("legacy" if dataset_template == "alpaca" else "native")
            if final_format == "alpaca"
            else None
        ),
        "add_special_tokens": add_special_tokens,
        "vocab_size": len(tokenizer),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "example_text": example_text,
        "max_row_tokens": max_row_tokens,
        "recommended_max_seq_length": recommended_max_seq_length,
    }


def _skip_fingerprint_hashing() -> None:
    """Random fingerprints replace dill-hashing; the preview writes no cache files. Idempotent."""
    import datasets.arrow_dataset as arrow_dataset
    import datasets.fingerprint as fingerprint

    random_fingerprint = fingerprint.generate_random_fingerprint
    for module in (fingerprint, arrow_dataset):
        if hasattr(module, "update_fingerprint"):
            module.update_fingerprint = lambda *args, **kwargs: random_fingerprint()


def run_token_preview_process(*, cmd_queue: Any, resp_queue: Any, config: dict) -> None:
    """Subprocess entrypoint. ``config`` names the model; each command on ``cmd_queue`` is a preview
    request answered on ``resp_queue`` with the same ``id``."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONWARNINGS"] = "ignore"
    backend_path = str(Path(__file__).resolve().parent.parent.parent)
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)

    from utils.security.hub_data_files import install as guard_hub_data_files
    from utils.security.dataset_media import install as guard_dataset_media

    guard_hub_data_files()
    guard_dataset_media()

    tokenizer = None
    load_error = None
    try:
        from utils.transformers_version import activate_transformers_for_subprocess
        from utils.transformers_backports import install as guard_transformers_parsing

        activate_transformers_for_subprocess(config["model_name"], config.get("hf_token"))
        # The unsloth import below comes too late: the tokenizer load parses the repo's config.json.
        guard_transformers_parsing()
        tokenizer = _load_tokenizer(config)
    except Exception as exc:  # noqa: BLE001 - reported on every request instead
        load_error = f"Could not load the tokenizer for {config['model_name']}: {exc}"
    if tokenizer is not None:
        try:
            # Paid once here rather than on the first preview; both are needed by most requests.
            import unsloth.chat_templates  # noqa: F401
            import unsloth_zoo.dataset_utils  # noqa: F401
            _skip_fingerprint_hashing()
        except Exception:  # noqa: BLE001 - the request that needs them reports the failure
            pass

    while True:
        try:
            request = cmd_queue.get(timeout = IDLE_TIMEOUT_S)
        except queue.Empty:
            return
        if not isinstance(request, dict) or request.get("op") == "shutdown":
            return
        reply: dict[str, Any] = {"id": request.get("id")}
        if load_error is not None:
            # Fatal: the parent starts a fresh worker for the next request, so a retry can succeed.
            reply.update(ok = False, error = load_error, fatal = True)
            resp_queue.put(reply)
            return
        try:
            reply.update(ok = True, result = _preview(tokenizer, config, request))
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the worker
            traceback.print_exc()
            reply.update(ok = False, error = str(exc) or type(exc).__name__)
        resp_queue.put(reply)
