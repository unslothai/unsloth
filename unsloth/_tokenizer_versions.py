# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Lets Transformers 4 read tokenizer files written by Transformers 5. No torch: MLX uses it too."""

import functools
import inspect
import json
import logging
import os
import re
import tempfile

__all__ = [
    "fix_transformers_tokenizers_of_other_versions",
]

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_unsloth_reads_transformers_5_tokenizers"
_GENERIC_CLASS = "TokenizersBackend"
# How Transformers 5 loaded the tokenizer; Transformers 4 would write them back into its own files.
_LOADING_FIELDS = ("backend", "is_local", "local_files_only")


def _read_post_processor(tokenizer_file):
    """Reads one field: parsing a whole tokenizer.json can take a second."""
    with open(tokenizer_file, "rb") as file:
        data = file.read()
    # Quotes inside a JSON string are escaped, so this only finds the field itself.
    field = re.search(rb'"post_processor"\s*:\s*', data)
    if field is None:
        return None
    text = data[field.end() : field.end() + (1 << 16)].decode("utf-8", errors = "ignore")
    try:
        return json.JSONDecoder().raw_decode(text)[0]
    except ValueError:
        return json.loads(data).get("post_processor")


def _adds_token(post_processor, token):
    """Whether tokenizer.json puts token (before, after) a single text; None when it does not say."""
    if not isinstance(post_processor, dict):
        return False, False
    if post_processor.get("type") == "Sequence":
        for processor in post_processor.get("processors") or []:
            if processor.get("type") == "TemplateProcessing":
                return _adds_token(processor, token)
        return False, False
    if post_processor.get("type") != "TemplateProcessing":
        return None
    ids = [piece.get("SpecialToken", {}).get("id") for piece in post_processor.get("single") or []]
    text = ids.index(None) if None in ids else len(ids)
    return token in ids[:text], token in ids[text + 1 :]


def _content(token):
    return token.get("content") if isinstance(token, dict) else token


def _for_transformers_4(config, tokenizer_file):
    """Returns the Transformers 4 form of a tokenizer_config.json, or None when it is one already."""
    extra = config.get("extra_special_tokens")
    named = config.get("model_specific_special_tokens")
    if (
        "backend" not in config
        and config.get("tokenizer_class") != _GENERIC_CLASS
        and not isinstance(extra, list)
        and not named
    ):
        return None
    config = dict(config)
    if config.get("tokenizer_class") == _GENERIC_CLASS:
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
    if isinstance(extra, list):
        config["additional_special_tokens"] = config.get("additional_special_tokens") or extra
        config["extra_special_tokens"] = {}
    if isinstance(named, dict):
        config["extra_special_tokens"] = {**named, **(config.get("extra_special_tokens") or {})}
    config.pop("model_specific_special_tokens", None)
    if "backend" in config and tokenizer_file and os.path.isfile(tokenizer_file):
        if config.get("tokenizer_class") != "PreTrainedTokenizerFast":
            # Transformers 5 reads both from tokenizer.json. The Llama and Gemma classes of
            # Transformers 4 would add a BOS and rebuild the post processor instead.
            post_processor = _read_post_processor(tokenizer_file)
            for field, side in (("bos", 0), ("eos", 1)):
                adds = _adds_token(post_processor, _content(config.get(f"{field}_token")))
                if adds is not None:
                    config.setdefault(f"add_{field}_token", adds[side])
    for field in _LOADING_FIELDS:
        config.pop(field, None)
    return config


def fix_transformers_tokenizers_of_other_versions():
    try:
        import transformers

        if int(transformers.__version__.split(".")[0]) >= 5:
            return
        from transformers import PreTrainedTokenizerFast
        from transformers.models.auto import tokenization_auto
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase

        current = PreTrainedTokenizerBase.__dict__["_from_pretrained"]
        class_from_name = tokenization_auto.tokenizer_class_from_name
        if getattr(class_from_name, _PATCH_FLAG, False) or not isinstance(current, classmethod):
            return
        original = current.__func__
        if list(inspect.signature(original).parameters)[1:2] != ["resolved_vocab_files"]:
            logger.info("Unsloth: Skipping the tokenizer version fix (unknown signature)")
            return
    except Exception as e:
        logger.info(f"Unsloth: Skipping the tokenizer version fix ({e})")
        return

    @functools.wraps(class_from_name)
    def tokenizer_class_from_name(class_name, *args, **kwargs):
        if class_name == _GENERIC_CLASS:
            return PreTrainedTokenizerFast
        return class_from_name(class_name, *args, **kwargs)

    @functools.wraps(original)
    def _from_pretrained(cls, resolved_vocab_files, *args, **kwargs):
        config = None
        files = resolved_vocab_files or {}
        try:
            if files.get("tokenizer_config_file"):
                with open(files["tokenizer_config_file"], encoding = "utf-8") as file:
                    config = _for_transformers_4(json.load(file), files.get("tokenizer_file"))
        except Exception as e:
            logger.info(f"Unsloth: Left a tokenizer config as it is ({e})")
        if config is None:
            return original(cls, resolved_vocab_files, *args, **kwargs)
        with tempfile.TemporaryDirectory(prefix = "unsloth_tokenizer_") as folder:
            path = os.path.join(folder, "tokenizer_config.json")
            with open(path, "w", encoding = "utf-8") as file:
                json.dump(config, file)
            files = {**files, "tokenizer_config_file": path}
            return original(cls, files, *args, **kwargs)

    setattr(tokenizer_class_from_name, _PATCH_FLAG, True)
    tokenization_auto.tokenizer_class_from_name = tokenizer_class_from_name
    PreTrainedTokenizerBase._from_pretrained = classmethod(_from_pretrained)
