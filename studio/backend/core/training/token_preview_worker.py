# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tokenizer-only preview subprocess; same formatting and masking as training, and never uses a GPU."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import queue
import sys
import traceback
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any

# An abandoned dialog must not keep torch in memory for long.
IDLE_TIMEOUT_S = 300
# Cap on tokens shown; the token counts still cover the whole row.
MAX_TOKENS_SHOWN = 4096
PRETOKENIZED_FORMAT = "pretokenized"  # utils.datasets.pretokenized, kept import-free here

_EXAMPLE_CONVERSATION = [
    {"role": "user", "content": "What is the capital of Hungary?"},
    {"role": "assistant", "content": "The capital of Hungary is Budapest."},
]


_STANDARD_CONTEXT_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def _recommend_max_seq_length(lengths: list[int], tokenizer: Any = None) -> int | None:
    valid = [int(n) for n in lengths if isinstance(n, (int, float)) and n > 0]
    if not valid:
        return None
    longest = max(valid)
    cap = getattr(tokenizer, "model_max_length", None)
    # Tokenizers without a limit report int(1e30).
    if (
        not isinstance(cap, int)
        or isinstance(cap, bool)
        or not (_STANDARD_CONTEXT_LENGTHS[0] <= cap <= _STANDARD_CONTEXT_LENGTHS[-1])
    ):
        cap = _STANDARD_CONTEXT_LENGTHS[-1]
    bucket = next(
        (b for b in _STANDARD_CONTEXT_LENGTHS if b >= longest), _STANDARD_CONTEXT_LENGTHS[-1]
    )
    return min(bucket, cap)


def _load_gguf_tokenizer(gguf_file: str, token = None):
    """The folder's own tokenizer, else the GGUF's metadata, as in training."""
    from transformers import AutoTokenizer
    from unsloth._gguf_load import (
        _packed_config_scope,
        cache_original_tokenizer,
        load_gguf_tokenizer_if_missing,
    )

    folder, name = os.path.split(gguf_file)
    cache_original_tokenizer(gguf_file, token)
    # Training's packed loader builds its tokenizer in this scope: same pre-tokenizer splits, whole specials.
    with _packed_config_scope() or contextlib.nullcontext():
        tokenizer = load_gguf_tokenizer_if_missing(folder, name, local_files_only = True)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only = True)
    return tokenizer


def _load_tokenizer(config: dict):
    from transformers import AutoTokenizer

    if config.get("gguf_file"):
        return _load_gguf_tokenizer(config["gguf_file"], config.get("hf_token"))
    source = config.get("tokenizer_source") or config["model_name"]
    token = config.get("hf_token")
    try:
        return AutoTokenizer.from_pretrained(source, token = token, trust_remote_code = False)
    except Exception as root_error:
        # Spark-TTS keeps its tokenizer under LLM/. Skip the adapter base because the route never authorized it.
        try:
            return AutoTokenizer.from_pretrained(
                source, token = token, trust_remote_code = False, subfolder = "LLM"
            )
        except Exception:
            pass
        if isinstance(root_error, ValueError) and "`trust_remote_code=True`" in str(root_error):
            try:
                return AutoTokenizer.from_pretrained(
                    source, token = token, trust_remote_code = False, subfolder = "tokenizer-compat"
                )
            except Exception:
                pass
        raise root_error from None


def _byte_level_decoder() -> dict:
    """GPT-2's byte-to-unicode table, inverted."""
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
    """A piece with part of a multi-byte character decodes alone to U+FFFD, so its bytes are spelled out."""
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
    from datasets import Dataset
    from unsloth.chat_templates import train_on_responses_only
    from utils.datasets.completion_masking import apply_completion_masking, resolved_markers

    markers: dict[str, Any] = {}
    notes: list[str] = []

    def preview_train_fn(
        trainer,
        instruction_part = None,
        response_part = None,
        **_ignored,
    ):
        markers["instruction_part"], markers["response_part"] = resolved_markers(
            trainer.processing_class, instruction_part, response_part
        )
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


def _chat_prompts(dataset, template) -> list:
    from utils.datasets.chat_templates import _row_tools
    from utils.datasets.format_detection import without_columns_read_before_text

    dataset = without_columns_read_before_text(dataset, True)
    if not {"prompt", "completion"} <= set(dataset.column_names):
        return [None] * len(dataset)
    # Formatting can replace the model's template, and training then renders the prompt with the new one.
    shared = {"chat_template": template} if template else {}
    return [
        (
            row["prompt"],
            _row_tools(row.get("tools")),
            {**shared, **(row.get("chat_template_kwargs") or {})},
        )
        for row in dataset
    ]


def _leave_out_the_prompt(tokenizer, text, input_ids, labels, chat, add_special_tokens) -> list:
    from unsloth_zoo.dataset_utils import _prompt_completion_boundary

    prompt, tools, options = chat
    prompt = [{k: v for k, v in turn.items() if v is not None} for turn in prompt]
    prompt_text = tokenizer.apply_chat_template(
        prompt, tokenize = False, add_generation_prompt = True, tools = tools, **options
    )
    prompt_ids = tokenizer([prompt_text], add_special_tokens = add_special_tokens)["input_ids"][0]
    whole_ids = tokenizer([text], add_special_tokens = add_special_tokens)["input_ids"][0]
    end = min(_prompt_completion_boundary(prompt_ids, whole_ids), len(input_ids))
    return [-100] * end + list(input_ids if labels is None else labels)[end:]


def _format_rows(tokenizer, config: dict, rows: list) -> tuple[list, str, str | None, list]:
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
        return list(result.dataset["text"]), "raw_text", None, [None] * len(result.dataset)

    info = format_and_template_dataset(
        dataset,
        model_name = config["model_name"],
        tokenizer = tokenizer,
        is_vlm = False,
        format_type = config.get("format_type") or "auto",
        dataset_name = config.get("dataset_name"),
        custom_format_mapping = config.get("custom_format_mapping"),
        prefer_native_alpaca = True,
        # A worker pool for three rows costs seconds.
        num_proc = 1,
    )
    if not info.get("success", True):
        raise ValueError("; ".join(info.get("errors") or []) or "Dataset formatting failed")
    final_format = str(info.get("final_format", "")).lower()
    if final_format == PRETOKENIZED_FORMAT:
        return info["dataset"].to_list(), final_format, None, [None] * len(info["dataset"])
    texts = list(info["dataset"]["text"])
    prompts = _chat_prompts(info["dataset"], getattr(tokenizer, "chat_template", None))
    return texts, final_format, info.get("dataset_template"), prompts


def _pretokenized(tokenizer, model_name: str, rows: list, max_length: int, request: dict):
    """As in training: the rows' own labels decide what is trained, else masking from input_ids."""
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


_FORMAT_MEMO_SIZE = 4
_FORMAT_MEMO: OrderedDict = OrderedDict()
# Every setting _format_rows reads; a missing one would serve stale memo hits.
_FORMAT_KEYS = (
    "model_name",
    "raw_text",
    "is_cpt",
    "format_type",
    "dataset_name",
    "custom_format_mapping",
)
_PLAIN_SCALARS = (str, int, float, bool, type(None))


def _plain(value) -> bool:
    stack = [value]
    while stack:
        item = stack.pop()
        kind = type(item)
        if kind is dict:
            if any(type(key) is not str for key in item):
                return False
            stack.extend(item.values())
        elif kind is list:
            stack.extend(item)
        elif kind not in _PLAIN_SCALARS:
            return False
    return True


def _format_memo_key(config: dict, rows: list) -> str | None:
    from utils.datasets.format_detection import _is_file_name_column

    settings = [config.get(name) for name in _FORMAT_KEYS]
    if type(rows) is not list or not _plain(rows) or not _plain(settings):
        return None
    if any(type(row) is not dict for row in rows):
        return None
    if any(_is_file_name_column(column) for row in rows for column in row):
        return None
    payload = json.dumps([settings, rows], ensure_ascii = False, separators = (",", ":"))
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def _format_pool(tokenizer, config: dict, rows: list) -> tuple[list, str, str | None, list]:
    key = _format_memo_key(config, rows)
    hit = _FORMAT_MEMO.get(key) if key is not None else None
    if hit is not None and hit[0] is tokenizer:
        _FORMAT_MEMO.move_to_end(key)
        return copy.deepcopy(hit[1])
    # Copy the tokenizer: templates mutate it.
    result = _format_rows(copy.deepcopy(tokenizer), config, rows)
    if key is not None:
        _FORMAT_MEMO[key] = (tokenizer, copy.deepcopy(result))
        _FORMAT_MEMO.move_to_end(key)
        while len(_FORMAT_MEMO) > _FORMAT_MEMO_SIZE:
            _FORMAT_MEMO.popitem(last = False)
    return result


def _sample(texts: list, count: int, seed: int) -> list:
    import random
    if len(texts) <= count:
        return texts
    return random.Random(seed).sample(texts, count)


def _preview(tokenizer, config: dict, request: dict) -> dict:
    from utils.datasets.chat_templates import get_training_chat_template
    from utils.datasets.online_tokenization import resolve_add_special_tokens

    model_name = config["model_name"]
    pool = None
    chats: list = [None]
    if request.get("text") and request.get("raw_text"):
        texts, final_format, dataset_template, _ = _format_rows(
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
        # The pool decides raw-text and BOS rules.
        texts, final_format, dataset_template, chats = _format_pool(
            tokenizer, {**config, **request}, request["rows"]
        )
        pool = texts if request.get("measure_pool") else None
        first_text = texts[0] if texts else None
        # Sampling picks by position, so both lists give the same rows.
        count, seed = int(request.get("num_samples") or 3), request.get("seed") or 0
        texts, chats = _sample(texts, count, seed), _sample(chats, count, seed)
    if not getattr(tokenizer, "chat_template", None):
        tokenizer = copy.deepcopy(tokenizer)
    tokenizer = get_training_chat_template(tokenizer, model_name, final_format)

    max_length = int(request.get("max_seq_length") or 2048)
    if final_format == PRETOKENIZED_FORMAT:
        add_special_tokens = False
        all_ids, labels, full_lengths, masking = _pretokenized(
            tokenizer, model_name, texts, max_length, request
        )
        pool_lengths = full_lengths
        if pool:
            from datasets import Dataset
            from utils.datasets.pretokenized import prepare_pretokenized_dataset

            pool_ids = prepare_pretokenized_dataset(Dataset.from_list(pool), max_seq_length = None)
            pool_lengths = [len(ids) for ids in pool_ids["input_ids"]]
        texts = [tokenizer.decode(ids) for ids in all_ids]
    else:
        add_special_tokens = resolve_add_special_tokens(tokenizer, first_text)
        encoded = tokenizer(
            texts, truncation = True, max_length = max_length, add_special_tokens = add_special_tokens
        )
        all_ids = encoded["input_ids"]
        full_lengths = [
            len(ids) for ids in tokenizer(texts, add_special_tokens = add_special_tokens)["input_ids"]
        ]
        pool_lengths = full_lengths
        if pool:
            # One row at a time: long documents never hold every row's ids at once.
            pool_lengths = [
                len(tokenizer(row, add_special_tokens = add_special_tokens)["input_ids"])
                for row in pool
            ]
        masking = {"applied": False, "notes": []}
        labels = [None] * len(texts)
        if request.get("train_on_completions") and final_format != "raw_text" and any(texts):
            labels, masking = _mask(tokenizer, model_name, dict(encoded), dataset_template)
            labels = [
                _leave_out_the_prompt(tokenizer, text, ids, row_labels, chat, add_special_tokens)
                if chat
                else row_labels
                for text, ids, row_labels, chat in zip(texts, all_ids, labels, chats)
            ]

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
        **(
            {
                "max_row_tokens": max(pool_lengths, default = None),
                "recommended_max_seq_length": _recommend_max_seq_length(pool_lengths, tokenizer),
            }
            if request.get("measure_pool")
            else {}
        ),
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
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONWARNINGS"] = "ignore"
    backend_path = str(Path(__file__).resolve().parent.parent.parent)
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)

    from utils.security.hub_data_files import install as guard_hub_data_files
    from utils.security.dataset_media import install as guard_dataset_media
    from utils.security.dataset_media import restore_after_unsloth_import

    guard_hub_data_files()
    guard_dataset_media()

    tokenizer = None
    load_error = None
    try:
        from utils.transformers_version import activate_transformers_for_subprocess
        from utils.transformers_backports import install as guard_transformers_parsing

        if config.get("gguf_file"):
            from utils.transformers_version import activate_transformers_for_gguf_training

            # The GGUF sidecar training uses: the default transformers may not read this architecture.
            activate_transformers_for_gguf_training(config["gguf_file"])
        else:
            activate_transformers_for_subprocess(config["model_name"], config.get("hf_token"))
        # The unsloth import below comes too late: the tokenizer load parses the repo's config.json.
        guard_transformers_parsing()
        tokenizer = _load_tokenizer(config)
    except Exception as exc:  # noqa: BLE001 - reported on every request instead
        load_error = f"Could not load the tokenizer for {config['model_name']}: {exc}"
    if tokenizer is not None:
        try:
            from utils.datasets.chat_templates import with_loader_repairs

            tokenizer = with_loader_repairs(tokenizer)
            _skip_fingerprint_hashing()
            # Last: a Mac without torch cannot import these.
            import unsloth.chat_templates  # noqa: F401
            import unsloth_zoo.dataset_utils  # noqa: F401
        except Exception:  # noqa: BLE001 - the request that needs them reports the failure
            pass
        finally:
            restore_after_unsloth_import()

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
