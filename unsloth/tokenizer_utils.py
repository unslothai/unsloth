# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import convert_slow_tokenizer
from .import_fixes import _use_qwen35_split
from .tokenizers_compat import backend_from_str, encoding_view, has_rust_backend
from transformers import PreTrainedTokenizerFast
from transformers import __version__ as transformers_version
import re
import os
import functools
import json
import shutil
import tempfile
import weakref
from transformers.trainer import logger
from trl.trainer.sft_trainer import SFTConfig, SFTTrainer  # noqa: F401 (public notebooks import these from here)
from peft import PeftModelForCausalLM
import torch
import collections
import contextlib
import contextvars
import numpy as np
import gc
import subprocess
import psutil

from unsloth_zoo.tokenizer_utils import (
    mean_of_trained_tokens,
    add_new_tokens,
    fix_untrained_tokens as _fix_untrained_tokens,
)
from unsloth_zoo.training_utils import (
    fix_zero_training_loss,
)

__all__ = [
    "load_correct_tokenizer",
    "fix_sentencepiece_tokenizer",
    "check_tokenizer",
    "add_new_tokens",
    "fix_sentencepiece_gguf",
    "get_tokenizer_info",
]


IGNORED_TOKENIZER_CHECKING = frozenset(
    (
        "CodeLlamaTokenizerFast",
        "CodeLlamaTokenizer",
    )
)


IGNORED_TOKENIZER_NAMES = [
    # Qwen Coder did not train on tool calling; Math did.
    "unsloth/Qwen2.5-Coder-1.5B-Instruct",
    "unsloth/Qwen2.5-Coder-7B-Instruct",
]
IGNORED_TOKENIZER_NAMES = frozenset(
    [x.lower() for x in IGNORED_TOKENIZER_NAMES]
    + [x.lower() + "-bnb-4bit" for x in IGNORED_TOKENIZER_NAMES]
)
os.environ["UNSLOTH_IGNORED_TOKENIZER_NAMES"] = "\n".join(IGNORED_TOKENIZER_NAMES)

# gemma-4 base mirrors do not prepend <bos>; -it is skipped, its chat_template emits BOS (unsloth#7903).
_GEMMA4_INSTRUCT_EOS = "<turn|>"

# Anchored: a future gemma-4.5 / gemma_45 has its own BOS policy, and DiffusionGemma4... is not gemma 4.
_GEMMA4_NAME_RE = re.compile(r"^gemma[\s_-]*4(?![\d.])", re.IGNORECASE)

# A bos_token inside a Jinja comment renders to nothing, so it is not an emission.
_JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)


def _tokenizer_objects(tokenizer):
    seen = []
    for obj in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        # Identity, not equality: a wrapper defining __eq__ would compare fields.
        if obj is None or any(obj is s for s in seen):
            continue
        seen.append(obj)
        yield obj


def _is_gemma4_config(config):
    if config is None:
        return False
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        model_type = getattr(cfg, "model_type", None)
        if model_type is not None and _GEMMA4_NAME_RE.match(str(model_type)):
            return True
        if any(_GEMMA4_NAME_RE.match(str(a)) for a in (getattr(cfg, "architectures", None) or [])):
            return True
    return False


def _is_gemma4_tokenizer(tokenizer):
    """processor_class is usually only in init_kwargs; the class is GemmaTokenizer, so its name never matches."""
    for obj in _tokenizer_objects(tokenizer):
        processor_class = getattr(obj, "processor_class", None)
        if processor_class is None:
            processor_class = (getattr(obj, "init_kwargs", None) or {}).get("processor_class")
        if str(processor_class or "").strip().lower() == "gemma4processor":
            return True
    return False


def _chat_template_emits_bos(tokenizer):
    for obj in _tokenizer_objects(tokenizer):
        template = getattr(obj, "chat_template", None)
        if not template:
            continue
        chunks = template.values() if isinstance(template, dict) else (template,)
        for chunk in chunks:
            text = _JINJA_COMMENT_RE.sub("", chunk if isinstance(chunk, str) else str(chunk))
            if "bos_token" in text or "<bos>" in text:
                return True
    return False


def _tokenizer_auto_adds_bos(tokenizer):
    """Probes by encoding: google/gemma-4-E2B reports add_bos_token False and still prepends <bos>."""
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    if bos_token_id is None:
        return bool(getattr(tokenizer, "add_bos_token", False))
    try:
        input_ids = tokenizer("A")["input_ids"]
    except Exception:
        return bool(getattr(tokenizer, "add_bos_token", False))
    # Processors return a batched nested list.
    while (
        isinstance(input_ids, (list, tuple))
        and input_ids
        and isinstance(input_ids[0], (list, tuple))
    ):
        input_ids = input_ids[0]
    return bool(input_ids) and input_ids[0] == bos_token_id


def _special_ids_added_on_encode(tokenizer):
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    try:
        with_special = tokenizer("A")["input_ids"]
        without_special = tokenizer("A", add_special_tokens = False)["input_ids"]
    except Exception:
        return frozenset()

    def flat(ids):
        while isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return ids if isinstance(ids, (list, tuple)) else []

    return frozenset(flat(with_special)) - frozenset(flat(without_special))


def _as_id_set(ids):
    if ids is None:
        return set()
    if isinstance(ids, int):
        return {ids}
    return {i for i in ids if isinstance(i, int)}


def fix_untrained_tokens(model, tokenizer, *args, **kwargs):
    if tokenizer is None:
        # SFTTrainer without processing_class: TRL loads the tokenizer after this check.
        tokenizer = getattr(model, "_saved_temp_tokenizer", None)
        if tokenizer is None:
            return
    from .models.fsdp2_load import has_sharded_vocab

    if has_sharded_vocab(model):
        logger.warning(
            "Unsloth: Skipping the untrained token fix: each rank holds only its rows of the embedding / lm_head."
        )
        return
    return _fix_untrained_tokens(model, tokenizer, *args, **kwargs)


def zero_pad_embedding_rows(model, tokenizer):
    """Skips a pad that is EOS, auto-added to inputs (#4984) or lm_head-tied (logit 0 beats Gemma's negatives)."""
    pad_token_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
    if not isinstance(pad_token_id, int):
        return
    eos_ids = _as_id_set(getattr(tokenizer, "eos_token_id", None))
    for config in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        eos_ids |= _as_id_set(getattr(config, "eos_token_id", None))
    if pad_token_id in eos_ids or pad_token_id in _special_ids_added_on_encode(tokenizer):
        return
    lm_head = getattr(model, "lm_head", None)
    # A packed head is untied by construction, and reading its `weight` decodes the whole matrix on the GPU.
    if getattr(lm_head, "_unsloth_packed_lm_head", False):
        lm_head = None
    lm_head_weight = getattr(lm_head, "weight", None)
    from .models.fsdp2_load import local_row

    with torch.no_grad():
        for module in model.modules():
            if (
                type(module) is torch.nn.Embedding
                and module.padding_idx == pad_token_id
                and (row := local_row(module.weight, pad_token_id)) is not None
                and (
                    lm_head_weight is None or module.weight.data_ptr() != lm_head_weight.data_ptr()
                )
            ):
                module.weight[row] = 0


def _strip_bos_from_chat_template_text(chat_template, gap = ""):
    if not isinstance(chat_template, str) or not chat_template:
        return chat_template
    # `gap` (from _auto_bos_gap) goes too: llama.cpp re-adds that space after its own BOS.
    pattern = r"\{[\s\-]*\{[\s\-]*bos\_token[\s\-]*\}[\s\-]*\}" + (" ?" if gap else "")
    stripped = re.sub(pattern, "", chat_template, count = 1)
    # Drop only the `bos_token +` term: Llama 2's `{{ }}` and Llama 3's `{% set %}` must survive.
    return re.sub(r"\bbos\_token\s*\+\s*", "", stripped, count = 1)


def _dedupe_bos_chat_template(tokenizer):
    """Drop the template's BOS if the tokenizer adds one; a processor saves its own template copy, so fix both."""
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    if not _tokenizer_auto_adds_bos(inner):
        return
    from .chat_templates import _auto_bos_gap

    gap = _auto_bos_gap(inner, "A") or ""
    for obj in _tokenizer_objects(tokenizer):
        template = getattr(obj, "chat_template", None)
        if template is None:
            continue
        if isinstance(template, dict):
            obj.chat_template = {
                k: _strip_bos_from_chat_template_text(v, gap) if isinstance(v, str) else v
                for k, v in template.items()
            }
        elif isinstance(template, str):
            obj.chat_template = _strip_bos_from_chat_template_text(template, gap)


def _is_gemma4_instruct_tokenizer(tokenizer):
    """-it emits BOS from its chat template, so flipping the flag would double it."""
    if _chat_template_emits_bos(tokenizer):
        return True
    return any(
        getattr(o, "eos_token", None) == _GEMMA4_INSTRUCT_EOS for o in _tokenizer_objects(tokenizer)
    )


def _needs_gemma4_base_bos(tokenizer, config = None):
    if tokenizer is None or _is_gemma4_instruct_tokenizer(tokenizer):
        return False
    return _is_gemma4_tokenizer(tokenizer) or _is_gemma4_config(config)


def _enable_add_bos_token(tokenizer):
    """transformers 5.x drops add_bos_token on save, so the setter's post_processor rewrite is what persists."""
    for obj in _tokenizer_objects(tokenizer):
        # Already correct: keep its post_processor rather than rebuilding one.
        if _tokenizer_auto_adds_bos(obj):
            continue
        try:
            obj.add_bos_token = True
        except AttributeError:
            continue  # Read-only property, or rejects the attribute.
        except ValueError as error:
            # Raised when bos_token is None; swallowing it would fake success.
            logger.warning(f"Unsloth: Could not enable add_bos_token for Gemma 4: {error}")
            continue
        # Pre-5.x fast tokenizers accept the attribute without changing what they emit.
        if not _tokenizer_auto_adds_bos(obj):
            logger.warning(
                "Unsloth: add_bos_token was set for this Gemma 4 base tokenizer but it still "
                "does not prepend <bos>. See unslothai/unsloth#7903."
            )


def _fix_gemma4_base_bos_token(tokenizer, config = None):
    if tokenizer is None or not _needs_gemma4_base_bos(tokenizer, config = config):
        return tokenizer
    _enable_add_bos_token(tokenizer)
    return tokenizer


def _fix_llava_num_additional_image_tokens(tokenizer, config = None):
    # A CLIP tower adds a CLS token; a processor left at 0 is one image token short and generate raises (#2225).
    if getattr(tokenizer, "num_additional_image_tokens", None) != 0:
        return tokenizer
    vision_config = getattr(config, "vision_config", None)
    if isinstance(vision_config, dict):
        model_type = vision_config.get("model_type")
    else:
        model_type = getattr(vision_config, "model_type", None)
    if model_type != "clip_vision_model":
        return tokenizer
    tokenizer.num_additional_image_tokens = 1
    return tokenizer


# v5 loads byte-level BPE LlamaTokenizerFast repos with Metaspace, dropping spaces (transformers#45488).
_BACKEND_ROUNDTRIP_PROBE = "Hello world, this is a test."
_BACKEND_IDS_PROBE = (
    "Hello world! def f(x): return x**2  # code\n你好 éè Αβγ 12345.678 नमस्ते दुनिया open(path):\n"
)
# v5 __init__ overwrites tokenizer.json's pre-tokenizer: text round-trips but ids differ (#21115).
_V5_REBUILT_PRETOKENIZER_CLASSES = frozenset(("CohereTokenizer", "GPT2Tokenizer", "Qwen2Tokenizer"))


def _backend_roundtrip(backend, text):
    # One leading space still counts: ByteLevel(add_prefix_space = True) adds it by design.
    try:
        backend = encoding_view(backend)
        ids = backend.encode(text, add_special_tokens = False).ids
        return backend.decode(ids, skip_special_tokens = False) in (text, " " + text), ids
    except Exception:
        return None, None


def _resolve_tokenizer_json(
    tokenizer,
    cache_dir = None,
    revision = None,
    filename = "tokenizer.json",
    allow_default_cache = True,
):
    name = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name, str) or not name:
        return None
    if os.path.isdir(name):
        path = os.path.join(name, filename)
        return path if os.path.isfile(path) else None
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return None
    cache_dirs = (cache_dir, None) if allow_default_cache else (cache_dir,)
    for _cache_dir in dict.fromkeys(cache_dirs):
        try:
            path = try_to_load_from_cache(name, filename, cache_dir = _cache_dir, revision = revision)
        except Exception:
            path = None
        if isinstance(path, str) and os.path.isfile(path):
            return path
    return None


def _inferred_tokenizer_max_length(
    tokenizer,
    cache_dir = None,
    revision = None,
):
    backend = getattr(tokenizer, "_tokenizer", None)
    truncation = getattr(backend, "truncation", None)
    padding = getattr(backend, "padding", None)
    limit = truncation["max_length"] if truncation else padding.get("length") if padding else None
    if limit is None or getattr(tokenizer, "init_kwargs", {}).get("max_length") != limit:
        return None
    path = _resolve_tokenizer_json(
        tokenizer,
        cache_dir = cache_dir,
        revision = revision,
        filename = "tokenizer_config.json",
        allow_default_cache = False,
    )
    if path is None:
        return None
    try:
        with open(path, "r", encoding = "utf-8") as file:
            config = json.load(file)
        return limit if isinstance(config, dict) and "max_length" not in config else None
    except Exception:
        return None


@functools.lru_cache(maxsize = 32)
def _reference_probe(path, mtime_ns, size):
    # mtime and size in the key: a rewritten file is re-read.
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(path)
    _use_qwen35_split(reference)
    ref_ok, _ = _backend_roundtrip(reference, _BACKEND_ROUNDTRIP_PROBE)
    _, ref_ids = _backend_roundtrip(reference, _BACKEND_IDS_PROBE)
    return ref_ok, ref_ids


def _repair_one_tokenizer_backend(
    tokenizer,
    cache_dir = None,
    revision = None,
):
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "pre_tokenizer"):
        return False
    ok, _ = _backend_roundtrip(backend, _BACKEND_ROUNDTRIP_PROBE)
    if ok is None or (ok and type(tokenizer).__name__ not in _V5_REBUILT_PRETOKENIZER_CLASSES):
        return False
    path = _resolve_tokenizer_json(tokenizer, cache_dir = cache_dir, revision = revision)
    if path is None:
        return False
    try:
        stat = os.stat(path)
        ref_ok, ref_ids = _reference_probe(path, stat.st_mtime_ns, stat.st_size)
    except Exception:
        return False
    if not ref_ok:
        return False
    if ok and _backend_roundtrip(backend, _BACKEND_IDS_PROBE)[1] == ref_ids:
        return False
    try:
        from tokenizers import Tokenizer
        reference = Tokenizer.from_file(path)
        _use_qwen35_split(reference)
    except Exception:
        return False
    try:
        if encoding_view(backend).get_vocab(with_added_tokens = False) != encoding_view(
            reference
        ).get_vocab(with_added_tokens = False):
            return False
    except Exception:
        return False
    saved = (backend.model, backend.normalizer, backend.pre_tokenizer, backend.decoder)
    try:
        # Keep the loaded post_processor, padding, truncation and added tokens.
        backend.model = reference.model
        backend.normalizer = reference.normalizer
        backend.pre_tokenizer = reference.pre_tokenizer
        backend.decoder = reference.decoder
        new_ok, _ = _backend_roundtrip(backend, _BACKEND_ROUNDTRIP_PROBE)
        _, new_ids = _backend_roundtrip(backend, _BACKEND_IDS_PROBE)
        if new_ok and new_ids == ref_ids:
            return True
    except Exception:
        pass
    try:
        backend.model, backend.normalizer, backend.pre_tokenizer, backend.decoder = saved
    except Exception:
        pass
    return False


def _repair_tokenizer_backend_from_json(
    tokenizer,
    cache_dir = None,
    revision = None,
):
    for obj in _tokenizer_objects(tokenizer):
        backend = getattr(obj, "_tokenizer", None)
        if backend is None or hasattr(obj, "_unsloth_loaded_runtime_max_length"):
            continue
        obj._unsloth_loaded_runtime_max_length = _inferred_tokenizer_max_length(
            obj, cache_dir = cache_dir, revision = revision
        )
    if tokenizer is None or os.environ.get("UNSLOTH_DISABLE_TOKENIZER_JSON_REPAIR", "0") == "1":
        return tokenizer
    for obj in _tokenizer_objects(tokenizer):
        backend = getattr(obj, "_tokenizer", None)
        if backend is not None and getattr(obj, "_unsloth_tokenizer_json_checked", None) is backend:
            continue
        repaired = _repair_one_tokenizer_backend(obj, cache_dir = cache_dir, revision = revision)
        if backend is not None:
            obj._unsloth_tokenizer_json_checked = backend
        if repaired:
            obj._unsloth_tokenizer_json_repaired = True
            getattr(logger, "warning_once", logger.warning)(
                f"Unsloth: {type(obj).__name__} for {getattr(obj, 'name_or_path', '')} did not "
                "match tokenizer.json (transformers v5 replaced its pre-tokenizer), so it was "
                "rebuilt from tokenizer.json."
            )
    return tokenizer


def _mark_inline_reasoning_split(tokenizer):
    # Unsaved marks: datasets keys cached maps on the tokenizer, not the renderer, so old rows would come back.
    from transformers.utils.chat_template_utils import render_jinja_template

    from .import_fixes import (
        _reads_harmony_thinking,
        _text_block_format,
        _turns_with_a_second_think_block,
    )

    render = getattr(render_jinja_template, "__wrapped__", render_jinja_template)
    for obj in _tokenizer_objects(tokenizer):
        template = getattr(obj, "chat_template", None)
        if isinstance(template, str) and _turns_with_a_second_think_block(template, render):
            obj._unsloth_inline_reasoning_split = True
        if isinstance(template, str) and any(
            _text_block_format(template, render, role, key) in ("silent", "text")
            for role in ("system", "user", "assistant")
            for key in ("text", "value")
        ):
            obj._unsloth_text_blocks = True
        if isinstance(template, str) and _reads_harmony_thinking(template):
            obj._unsloth_harmony_channels = True
    return tokenizer


def _literal_regex(text):
    return r"\s*".join(re.escape(part) for part in text.split())


# Match mistral_common: tools precede the last user message even if an assistant turn is last (#3096).
_MISTRAL_TOOLS_REWRITES = (
    (
        re.compile(
            _literal_regex(
                "{#- Tool description appended ONLY to last user message. Edits made by Unsloth #}"
            )
            + r".*?(?="
            + _literal_regex(
                "{%- for message in loop_messages %} {%- if message['role'] == 'user' %}"
            )
            + r")",
            re.S,
        ),
        '{%- set tools_description = "" %}\n'
        "{%- set has_tools = false %}\n"
        "{%- set ns = namespace(last_user_index=-1) %}\n"
        "{%- if tools is defined and tools is not none and tools|length > 0 %}\n"
        "    {%- set has_tools = true %}\n"
        '    {%- set tools_description = "[AVAILABLE_TOOLS]" + (tools | tojson) + "[/AVAILABLE_TOOLS]" %}\n'
        "    {%- for message in loop_messages %}\n"
        "        {%- if message['role'] == 'user' %}\n"
        "            {%- set ns.last_user_index = loop.index0 %}\n"
        "        {%- endif %}\n"
        "    {%- endfor %}\n"
        "{%- endif %}\n\n",
    ),
    (
        re.compile(
            _literal_regex(
                "{%- if has_tools and loop.last %} {{- tools_description }} {%- endif %} "
                "{#- If directly called tools in first turn, prepend to user #} "
                "{%- if ns.append_tools and ns.append_tools_index == 0 %} {{- tools_description }} {%- endif %}"
            )
        ),
        "{%- if has_tools and loop.index0 == ns.last_user_index %}\n"
        "            {{- tools_description }}\n"
        "        {%- endif %}",
    ),
    (
        re.compile(
            _literal_regex(
                "{#- If User,Assistant,Tool,Tool we also need to append tools_description. Edits made by Unsloth #} "
                "{%- if has_tools and (loop.index0 == ns.append_tools_index) %} {{- eos_token }} {{- tools_description }} {%- endif %}"
            )
            + r"\s*"
        ),
        "",
    ),
    (
        re.compile(
            _literal_regex(
                "{#- Must not add EOS if added tools_description. Unsloth edits. #} "
                "{%- if (loop.index0 != ns.append_tools_index) %} {{- eos_token }} {%- endif %}"
            )
        ),
        "{{- eos_token }}",
    ),
)


def _rewrite_mistral_tools_chat_template(template):
    if not isinstance(template, str) or "ns.append_tools_index" not in template:
        return template
    new = template
    for pattern, replacement in _MISTRAL_TOOLS_REWRITES:
        new, n = pattern.subn(lambda _: replacement, new)
        if n != 1:
            return template
    if "append_tools" in new:
        return template
    try:
        import jinja2
        jinja2.Environment(extensions = ["jinja2.ext.loopcontrols"]).parse(new)
    except Exception:
        return template
    return new


def _fix_mistral_tools_chat_template(tokenizer):
    for obj in _tokenizer_objects(tokenizer):
        template = getattr(obj, "chat_template", None)
        new = _rewrite_mistral_tools_chat_template(template)
        if new is not template:
            obj.chat_template = new
    return tokenizer


_LOADS_A_LORA = contextvars.ContextVar("unsloth_loads_a_lora", default = False)


@contextlib.contextmanager
def _loads_a_lora(lora):
    """The tokenizer of a LoRA does not tell: it can be the one of its base, or of a Hub repo."""
    token = _LOADS_A_LORA.set(lora)
    try:
        yield
    finally:
        _LOADS_A_LORA.reset(token)


def _repair_chat_template(tokenizer):
    # Also fix the stored template: saves, exports and Dataset.map cache keys read it.
    from ._chat_template_repairs import repaired_model_template

    # A processor has no name of its own.
    name = getattr(getattr(tokenizer, "tokenizer", tokenizer), "name_or_path", None)
    for obj in _tokenizer_objects(tokenizer):
        template = getattr(obj, "chat_template", None)
        if isinstance(template, str):
            new = repaired_model_template(
                template, getattr(obj, "name_or_path", None) or name, lora = _LOADS_A_LORA.get()
            )
            if new != template:
                obj.chat_template = new
    return tokenizer


def _apply_post_load_template_fixes(tokenizer, config = None):
    """The repairs that change rendered text; Studio also makes them on the tokenizer it loads before the model."""
    tokenizer = _fix_gemma4_base_bos_token(tokenizer, config = config)
    tokenizer = _mark_inline_reasoning_split(tokenizer)
    tokenizer = _fix_mistral_tools_chat_template(tokenizer)
    tokenizer = _repair_chat_template(tokenizer)
    return _fix_post_load_chat_template(tokenizer)


def _apply_post_load_tokenizer_fixes(
    tokenizer,
    fix_tokenizer = True,
    config = None,
    cache_dir = None,
    revision = None,
):
    # Runs even with fix_tokenizer = False: a tokenizer dropping spaces is never wanted.
    tokenizer = _repair_tokenizer_backend_from_json(
        tokenizer, cache_dir = cache_dir, revision = revision
    )
    from .models.loader_utils import _mark_loaded_revision

    _mark_loaded_revision(tokenizer, revision, cache_dir = cache_dir, load_kwargs = {})
    tokenizer = _fix_llava_num_additional_image_tokens(tokenizer, config = config)
    if not fix_tokenizer:
        return tokenizer
    return _apply_post_load_template_fixes(tokenizer, config = config)


def _fix_post_load_chat_template(tokenizer):
    # FastModel twin of load_correct_tokenizer's template repair, same exclusions.
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    old = getattr(text_tokenizer, "chat_template", None)
    if not isinstance(old, str) or not old:
        return tokenizer
    name = str(getattr(text_tokenizer, "name_or_path", "")).lower()
    if any(s in name for s in ("mistral", "qwen3guard")):
        return tokenizer
    if "[/INST]" in old and "[INST]" in old and "bos_token" in old and "eos_token" in old:
        return tokenizer
    try:
        new = _fix_chat_template_for_tokenizer(text_tokenizer, old)
    except RuntimeError:
        raise  # UNSLOTH_STRICT_CHAT_TEMPLATE=1
    except Exception:
        return tokenizer
    if isinstance(new, str) and new != old:
        text_tokenizer.chat_template = new
        if tokenizer is not text_tokenizer and getattr(tokenizer, "chat_template", None) == old:
            tokenizer.chat_template = new
    return tokenizer


# A KAGGLE_* variable is not a Kaggle kernel: the Kaggle CLI reads KAGGLE_USERNAME on ordinary machines.
from .disk_utils import (
    KAGGLE_TMP,
    is_colab_environment,
    is_kaggle_environment,
)

IS_COLAB_ENVIRONMENT = is_colab_environment()
IS_KAGGLE_ENVIRONMENT = is_kaggle_environment()


def try_fix_tokenizer(tokenizer, prepend = True):
    if hasattr(tokenizer, "_tokenizer"):
        converted_tokenizer = tokenizer._tokenizer
    else:
        converted_tokenizer = convert_slow_tokenizer(tokenizer)

    tokenizer_string = converted_tokenizer.to_str()

    # Llama does _apple; sometimes this is wrong.
    prepend_text = '{"type":"Prepend","prepend":"▁"},'
    if not prepend and prepend_text in tokenizer_string:
        tokenizer_string = tokenizer_string.replace(prepend_text, "", 1)

    dir_names = dir(tokenizer)
    token_names = [x for x in dir_names if x.endswith("_token") and x.count("_") == 1]

    for token_name in token_names:
        token = getattr(tokenizer, token_name, None)
        if token is None:
            continue
        token_id = getattr(tokenizer, token_name + "_id", None)
        if token_id is None:
            continue

        find_text = f'"id":{token_id},"content":"'
        find_pos = tokenizer_string.find(find_text)
        if find_pos == -1:
            continue
        start = find_pos + len(find_text)
        end = tokenizer_string.find('",', start)
        if end == -1:
            continue

        bad_token = tokenizer_string[start:end]
        if bad_token != token:
            bad_text = f'{find_text}{bad_token}",'
            good_text = f'{find_text}{token}",'
            tokenizer_string = tokenizer_string.replace(bad_text, good_text, 1)

            bad_text = f'"{bad_token}":{token_id},'
            good_text = f'"{token}":{token_id},'
            tokenizer_string = tokenizer_string.replace(bad_text, good_text, 1)

    fixed_tokenizer = backend_from_str(converted_tokenizer, tokenizer_string)
    return fixed_tokenizer


def get_sorted_dict(dictionary):
    sorted_keys = sorted(dictionary.values())
    inverted_dictionary = {value: key for key, value in dictionary.items()}

    sorted_dictionary = {}
    for key in sorted_keys:
        value = inverted_dictionary[key]
        sorted_dictionary[value] = key
    return sorted_dictionary


def convert_to_fast_tokenizer(slow_tokenizer, temporary_location = "_unsloth_sentencepiece_temp"):
    if has_rust_backend(slow_tokenizer):
        return slow_tokenizer

    try:
        tokenizer_name = slow_tokenizer.__class__.__name__
        lowered_tokenizer_name = tokenizer_name.lower()
        if lowered_tokenizer_name.endswith("tokenizer"):
            class_name = lowered_tokenizer_name[: -len("tokenizer")]
            FastTokenizer = eval(
                f'__import__(f"transformers.models.{class_name}").{tokenizer_name}Fast'
            )
        else:
            FastTokenizer = PreTrainedTokenizerFast
    except:
        FastTokenizer = PreTrainedTokenizerFast

    docs = FastTokenizer.__doc__
    docs = docs[docs.find("Args:") :]
    args = re.findall(r"\n[\s]+([^\s]{1,}) \(", docs, flags = re.MULTILINE)
    args = [x for x in args if not x.endswith("_file")]

    docs = PreTrainedTokenizerFast.__doc__
    docs = docs[docs.find("Args:") :]
    args2 = re.findall(r"\n[\s]+([^\s]{1,}) \(", docs, flags = re.MULTILINE)
    args2 = [x for x in args2 if not x.endswith("_file")]
    args = list(set(args + args2))

    kwargs = {}
    for arg in args:
        kwargs[arg] = getattr(slow_tokenizer, arg, None)
    # Remote-code slow tokenizers (e.g. Teuken's SPTokenizer, no vocab_file) can't always be converted.
    try:
        kwargs["tokenizer_object"] = try_fix_tokenizer(slow_tokenizer, prepend = True)
        fast_tokenizer = FastTokenizer(**kwargs)
    except Exception:
        return slow_tokenizer

    sorted_slow_tokenizer = get_sorted_dict(slow_tokenizer.get_vocab())
    sorted_fast_tokenizer = get_sorted_dict(fast_tokenizer.get_vocab())

    check_vocab = sorted_slow_tokenizer == sorted_fast_tokenizer
    check_special = slow_tokenizer.all_special_tokens == fast_tokenizer.all_special_tokens

    if not check_vocab or not check_special:
        return slow_tokenizer

    if not assert_same_tokenization(slow_tokenizer, fast_tokenizer):
        kwargs["tokenizer_object"] = try_fix_tokenizer(slow_tokenizer, prepend = False)
        fast_tokenizer = FastTokenizer(**kwargs)
        if not assert_same_tokenization(slow_tokenizer, fast_tokenizer):
            return slow_tokenizer

    name = slow_tokenizer.name_or_path.replace("/", "_")
    # exist_ok: a check-then-create races when two processes share a working directory.
    os.makedirs(temporary_location, exist_ok = True)
    new_location = f"{temporary_location}/{name}"
    slow_tokenizer.save_pretrained(new_location)
    fast_tokenizer.save_pretrained(new_location)

    fast_tokenizer = AutoTokenizer.from_pretrained(new_location)
    if assert_same_tokenization(slow_tokenizer, fast_tokenizer):
        return fast_tokenizer
    return slow_tokenizer


def _same_tokenization_special_tokens(slow_tokenizer):
    dir_names = dir(slow_tokenizer)
    special_tokens = list(
        filter(
            None,
            (
                getattr(slow_tokenizer, x)
                for x in dir_names
                if x.endswith("_token") and x.count("_") == 1
            ),
        )
    )
    all_special_tokens = list(set(special_tokens + slow_tokenizer.all_special_tokens))

    replacement_char = b"\xc3\xaf\xc2\xbf\xc2\xbd".decode("utf-8")
    return [x for x in all_special_tokens if x != replacement_char]


def _same_tokenization_text(all_special_tokens):
    return (
        "\n".join(all_special_tokens)
        + "A quick brown fox jumps over the lazy dog!!\n\nHi</s>\n\n"
        + "".join(all_special_tokens)
    )


def assert_same_tokenization(slow_tokenizer, fast_tokenizer):
    if not hasattr(slow_tokenizer, "all_special_tokens"):
        return True
    all_special_tokens = _same_tokenization_special_tokens(slow_tokenizer)

    try:
        string = _same_tokenization_text(all_special_tokens)
        return slow_tokenizer(string).input_ids == fast_tokenizer(string).input_ids
    except:
        # Some tokenizers have weird tokens that break combined tokenization, e.g. CodeLlama (#292).
        if slow_tokenizer.__repr__().split("(", 1)[0] in IGNORED_TOKENIZER_CHECKING:
            return True
        else:
            return False


def fix_sentencepiece_tokenizer(
    old_tokenizer,
    new_tokenizer,
    token_mapping,
    temporary_location = "_unsloth_sentencepiece_temp",
):
    # The sentencepiece model must be edited manually; see google/sentencepiece#121.
    try:
        from transformers.convert_slow_tokenizer import import_protobuf
        sentencepiece_model_pb2 = import_protobuf()
    except Exception as e:
        try:
            import google.protobuf
            from unsloth_zoo.utils import Version

            protobuf_version = Version(google.protobuf.__version__)
            if protobuf_version > Version("3.20.3"):
                raise RuntimeError(
                    f"Unsloth: Your protobuf version = {protobuf_version} is too new.\n"
                    f"Please downgrade via `pip install --force-reinstall protobuf==3.20.3`"
                )
        except:
            # This only works with protobuf <= 3.20.3.
            from transformers.utils import sentencepiece_model_pb2

    os.makedirs(temporary_location, exist_ok = True)

    # Fresh per-call subdir so concurrent or repeated calls cannot clobber each other's tokenizer.model.
    temporary_location = tempfile.mkdtemp(prefix = "tokenizer_", dir = temporary_location)

    old_tokenizer.save_pretrained(temporary_location)

    if not os.path.isfile(f"{temporary_location}/tokenizer.model"):
        shutil.rmtree(temporary_location, ignore_errors = True)
        return new_tokenizer

    tokenizer_file = sentencepiece_model_pb2.ModelProto()
    tokenizer_file.ParseFromString(open(f"{temporary_location}/tokenizer.model", "rb").read())

    new_tokenizer.save_pretrained(temporary_location)

    for old_token, new_token in token_mapping.items():
        ids = old_tokenizer([old_token], add_special_tokens = False).input_ids
        ids = ids[0]
        if len(ids) != 1:
            print(
                f"Skip mapping {old_token} to {new_token} since {new_token} is already in the tokenizer!"
            )
            continue
        ids = ids[0]
        # Hack for Starling: try/except.
        try:
            tokenizer_piece = tokenizer_file.pieces[ids]
        except:
            continue
        assert tokenizer_piece.piece == old_token
        tokenizer_piece.piece = new_token

    with open(f"{temporary_location}/tokenizer.model", "wb") as file:
        file.write(tokenizer_file.SerializeToString())

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        temporary_location,
        eos_token = new_tokenizer.eos_token,
        pad_token = new_tokenizer.pad_token,
    )
    # vocab_file points here and a later save_pretrained copies from it, so remove the dir only on GC.
    weakref.finalize(tokenizer, shutil.rmtree, temporary_location, ignore_errors = True)
    return tokenizer


def fix_sentencepiece_gguf(saved_location):
    """llama.cpp chat inference needs special tokens typed CONTROL; based on its convert_hf_to_gguf.py."""
    from copy import deepcopy
    import sys

    try:
        from transformers.convert_slow_tokenizer import import_protobuf
        sys.modules.setdefault(
            "transformers.utils.sentencepiece_model_pb2",
            import_protobuf(),
        )
    except Exception:
        pass
    from transformers.utils import sentencepiece_model_pb2
    import json
    from enum import IntEnum

    class SentencePieceTokenTypes(IntEnum):
        NORMAL = 1
        UNKNOWN = 2
        CONTROL = 3
        USER_DEFINED = 4
        UNUSED = 5
        BYTE = 6

    tokenizer_file = sentencepiece_model_pb2.ModelProto()
    if not os.path.isfile(f"{saved_location}/tokenizer.model"):
        return
    tokenizer_file.ParseFromString(open(f"{saved_location}/tokenizer.model", "rb").read())
    sentence_piece_size = len(tokenizer_file.pieces)

    special_token_ids = set()
    if os.path.isfile(f"{saved_location}/tokenizer.json"):
        with open(f"{saved_location}/tokenizer.json", "r", encoding = "utf-8") as f:
            tokenizer_json = json.load(f)
        for entry in tokenizer_json.get("added_tokens", []):
            token_id = entry.get("id")
            if entry.get("special", False) and isinstance(token_id, int):
                special_token_ids.add(token_id)

    patched = 0
    for token_id in special_token_ids:
        if 0 <= token_id < sentence_piece_size:
            piece = tokenizer_file.pieces[token_id]
            if piece.type == SentencePieceTokenTypes.NORMAL:
                piece.type = SentencePieceTokenTypes.CONTROL
                patched += 1
    if patched > 0:
        logger.warning(
            f"Unsloth: Patched {patched} special token(s) in {saved_location}/tokenizer.model "
            f"from NORMAL to CONTROL type so llama.cpp / GGUF chat inference works correctly."
        )

    if not os.path.isfile(f"{saved_location}/added_tokens.json"):
        if patched > 0:
            with open(f"{saved_location}/tokenizer.model", "wb") as file:
                file.write(tokenizer_file.SerializeToString())
        return
    with open(f"{saved_location}/added_tokens.json", "r", encoding = "utf-8") as file:
        added_tokens_json = json.load(file)
    if len(added_tokens_json) == 0:
        if patched > 0:
            with open(f"{saved_location}/tokenizer.model", "wb") as file:
                file.write(tokenizer_file.SerializeToString())
        return

    added_tokens_json = dict(sorted(added_tokens_json.items(), key = lambda item: item[1]))
    new_size = sentence_piece_size + len(added_tokens_json)

    added_tokens_ids = np.array(list(added_tokens_json.values()))
    _real_added_tokens_ids = added_tokens_ids
    if len(added_tokens_ids) < 2:
        added_tokens_ids = np.array([sentence_piece_size, sentence_piece_size + 1])
    diff = np.diff(added_tokens_ids)
    if diff.min() != 1 or diff.max() != 1:
        if patched > 0:
            with open(f"{saved_location}/tokenizer.model", "wb") as file:
                file.write(tokenizer_file.SerializeToString())
        return
    added_tokens_ids = _real_added_tokens_ids
    if added_tokens_ids.min() != sentence_piece_size:
        if patched > 0:
            with open(f"{saved_location}/tokenizer.model", "wb") as file:
                file.write(tokenizer_file.SerializeToString())
        return

    logger.warning(
        f"Unsloth: Extending {saved_location}/tokenizer.model with added_tokens.json.\n"
        f"Originally tokenizer.model is of size ({sentence_piece_size}).\n"
        f"But we need to extend to sentencepiece vocab size ({new_size})."
    )
    new_tokens = deepcopy(tokenizer_file.pieces[-len(added_tokens_ids) :])
    for new_token, added_token_str in zip(new_tokens, added_tokens_json.keys()):
        added_token_id = added_tokens_json[added_token_str]
        new_token.piece = added_token_str.encode("utf-8")
        new_token.score = -1000.0
        if added_token_id in special_token_ids:
            new_token.type = SentencePieceTokenTypes.CONTROL
        else:
            new_token.type = SentencePieceTokenTypes.USER_DEFINED

    tokenizer_file.pieces.extend(new_tokens)

    with open(f"{saved_location}/tokenizer.model", "wb") as file:
        file.write(tokenizer_file.SerializeToString())

    return


def _sync_add_special_tokens(fast_tokenizer, slow_tokenizer):
    if hasattr(fast_tokenizer, "add_bos_token") and hasattr(slow_tokenizer, "add_bos_token"):
        fast_tokenizer.add_bos_token = slow_tokenizer.add_bos_token
    if hasattr(fast_tokenizer, "add_eos_token") and hasattr(slow_tokenizer, "add_eos_token"):
        fast_tokenizer.add_eos_token = slow_tokenizer.add_eos_token


# v5 ignores use_fast/from_slow: the "slow" load is the fast one plus legacy = False, unread by these classes.
_TRANSFORMERS_V5 = int(transformers_version.split(".")[0]) >= 5
_V5_LEGACY_FREE_TOKENIZERS = frozenset(
    (
        "TokenizersBackend",
        "Qwen2Tokenizer",
        "Qwen3_5Tokenizer",
        "GemmaTokenizer",
        "GPT2Tokenizer",
        "CohereTokenizer",
    )
)


def _slow_load_copies_fast(fast_tokenizer):
    cls = type(fast_tokenizer)
    if not _TRANSFORMERS_V5 or not cls.__module__.startswith("transformers."):
        return False
    if cls.__name__ in _V5_LEGACY_FREE_TOKENIZERS:
        return True
    # LlamaTokenizer builds its pre-tokenizer from legacy, so the copy only matches at legacy = False.
    return cls.__name__ == "LlamaTokenizer" and getattr(fast_tokenizer, "legacy", None) is False


def _same_tokenization_as_own_copy(fast_tokenizer):
    try:
        string = _same_tokenization_text(_same_tokenization_special_tokens(fast_tokenizer))
        before = fast_tokenizer(string).input_ids
    except Exception:
        return False
    # The setters rebuild the post_processor in place; undo them if ids move so the slow path starts as loaded.
    backend = getattr(fast_tokenizer, "_tokenizer", None)
    saved_post_processor = getattr(backend, "post_processor", None)
    saved_flags = {
        k: fast_tokenizer.__dict__[k]
        for k in ("_add_bos_token", "_add_eos_token")
        if k in fast_tokenizer.__dict__
    }
    try:
        _sync_add_special_tokens(fast_tokenizer, fast_tokenizer)
        same = fast_tokenizer(string).input_ids == before
    except Exception:
        same = False
    if not same:
        for k in ("_add_bos_token", "_add_eos_token"):
            if k in saved_flags:
                object.__setattr__(fast_tokenizer, k, saved_flags[k])
            else:
                fast_tokenizer.__dict__.pop(k, None)
        if backend is not None:
            backend.post_processor = saved_post_processor
    return same


def _load_correct_tokenizer(
    tokenizer_name,
    model_max_length = None,
    padding_side = "right",
    token = None,
    trust_remote_code = False,
    cache_dir = "huggingface_tokenizers_cache",
    fix_tokenizer = True,
    revision = None,
    config = None,
    local_files_only = False,
):
    if IS_COLAB_ENVIRONMENT or cache_dir is None:
        cache_dir = cache_dir
    elif IS_KAGGLE_ENVIRONMENT:
        # Kaggle's /tmp seems to have an 80GB limit, so use it.
        cache_dir = os.path.join(KAGGLE_TMP, cache_dir)
    elif cache_dir == "huggingface_tokenizers_cache":
        # This default name is Colab/Kaggle-only; elsewhere use the HF default cache.
        cache_dir = None
    # A caller-supplied cache_dir is kept so the load uses the prefetch-warmed dir, not a Hub/Xet transfer.

    _repair_kwargs = dict(cache_dir = cache_dir, revision = revision)
    _load_kwargs = dict(
        model_max_length = model_max_length,
        padding_side = padding_side,
        token = token,
        trust_remote_code = trust_remote_code,
        local_files_only = local_files_only,
    )
    from .models.loader_utils import _resolved_revision

    # Only the AutoTokenizer loads take it; the repairs and _mark_loaded_revision keep the plain ref.
    revision_for_transformers = _resolved_revision(
        tokenizer_name, revision, token, local_files_only = local_files_only, cache_dir = cache_dir
    )
    _name_lower = tokenizer_name.lower()
    # These never use the slow tokenizer, so skip its load.
    if (
        not fix_tokenizer
        or _name_lower in IGNORED_TOKENIZER_NAMES
        or "mistral" in _name_lower
        or "phi-4" in _name_lower
    ):
        fast_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, cache_dir = cache_dir, revision = revision_for_transformers, **_load_kwargs
        )
        return _apply_post_load_tokenizer_fixes(
            fast_tokenizer, fix_tokenizer, config, **_repair_kwargs
        )

    fast_tokenizer = None
    if _TRANSFORMERS_V5:
        fast_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, cache_dir = cache_dir, revision = revision_for_transformers, **_load_kwargs
        )
        _repair_tokenizer_backend_from_json(fast_tokenizer, **_repair_kwargs)
        if _slow_load_copies_fast(fast_tokenizer) and _same_tokenization_as_own_copy(
            fast_tokenizer
        ):
            return _apply_post_load_tokenizer_fixes(
                fast_tokenizer, fix_tokenizer, config, **_repair_kwargs
            )

    # The slow load may fail: some Deepseek models have no tokenizer.model file.
    slow_tokenizer = None
    try:
        slow_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            # use_fast = False alone is not enough; see twitter.com/danielhanchen/status/1789659394302718373
            use_fast = False,
            legacy = False,
            from_slow = True,
            cache_dir = cache_dir,
            revision = revision_for_transformers,
            **_load_kwargs,
        )
    except:
        slow_tokenizer = None
    if type(slow_tokenizer) is bool:
        slow_tokenizer = None

    load_fast = fast_tokenizer is None
    if load_fast:
        fast_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, cache_dir = cache_dir, revision = revision_for_transformers, **_load_kwargs
        )
    # Repair both before comparing them, or a v5 byte-level mismatch detours into the legacy path.
    if slow_tokenizer is not None:
        _repair_tokenizer_backend_from_json(slow_tokenizer, **_repair_kwargs)
    if load_fast:
        _repair_tokenizer_backend_from_json(fast_tokenizer, **_repair_kwargs)

    if slow_tokenizer is not None:
        _sync_add_special_tokens(fast_tokenizer, slow_tokenizer)

        if assert_same_tokenization(slow_tokenizer, fast_tokenizer):
            return _apply_post_load_tokenizer_fixes(
                fast_tokenizer, fix_tokenizer, config, **_repair_kwargs
            )
        else:
            logger.warning(f"Unsloth: Will load {tokenizer_name} as a legacy tokenizer.")
            return _apply_post_load_tokenizer_fixes(
                convert_to_fast_tokenizer(slow_tokenizer),
                fix_tokenizer,
                config,
                **_repair_kwargs,
            )
    else:
        return _apply_post_load_tokenizer_fixes(
            fast_tokenizer, fix_tokenizer, config, **_repair_kwargs
        )


def _fix_pad_token(tokenizer):
    """allow_add = False: there is no model here to resize embeddings, so a new pad token is never added."""
    if tokenizer is None:
        return tokenizer
    try:
        from unsloth_zoo.pad_token import fix_pad_token
    except Exception:
        return tokenizer
    fix_pad_token(tokenizer, allow_add = False)
    return tokenizer


def _sync_pad_token_id(model, tokenizer):
    """An older unsloth_zoo could leave the config on a pad id the fallback tokenizer lacks."""
    if model is None or tokenizer is None:
        return model
    inner = getattr(tokenizer, "tokenizer", None) or tokenizer
    pad_id = getattr(inner, "pad_token_id", None)
    if type(pad_id) is not int or pad_id < 0:
        return model
    from .models.fsdp2_load import table_rows

    try:
        rows = table_rows(model.get_input_embeddings().weight)
    except Exception:
        return model
    if pad_id >= rows:
        return model
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "pad_token_id", None) != pad_id:
        config.update({"pad_token_id": pad_id})
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None and getattr(generation_config, "pad_token_id", None) != pad_id:
        generation_config.update(pad_token_id = pad_id)
    return model


def load_correct_tokenizer(
    tokenizer_name,
    model_max_length = None,
    padding_side = "right",
    token = None,
    trust_remote_code = False,
    cache_dir = "huggingface_tokenizers_cache",
    fix_tokenizer = True,
    revision = None,
    config = None,
    gguf_file = None,
    local_files_only = False,
):
    # A GGUF repo without tokenizer files keeps its tokenizer in the GGUF metadata.
    from ._gguf_load import load_gguf_tokenizer_if_missing
    from .models.loader_utils import _force_hf_offline

    # transformers < 5 still calls model_info() under local_files_only, so force offline too.
    with _force_hf_offline() if local_files_only else contextlib.nullcontext():
        tokenizer = load_gguf_tokenizer_if_missing(
            tokenizer_name,
            gguf_file,
            revision = revision,
            token = token,
            cache_dir = None if cache_dir == "huggingface_tokenizers_cache" else cache_dir,
            local_files_only = local_files_only,
            model_max_length = model_max_length,
            padding_side = padding_side,
            trust_remote_code = trust_remote_code,
        )
        if tokenizer is None:
            tokenizer = _load_correct_tokenizer(
                tokenizer_name = tokenizer_name,
                model_max_length = model_max_length,
                padding_side = padding_side,
                token = token,
                trust_remote_code = trust_remote_code,
                cache_dir = cache_dir,
                fix_tokenizer = fix_tokenizer,
                revision = revision,
                config = config,
                local_files_only = local_files_only,
            )

    if fix_tokenizer:
        _fix_pad_token(tokenizer)
        # A tokenizer read from a GGUF has not been through the fixes above.
        tokenizer = _repair_chat_template(tokenizer)

    old_chat_template = getattr(tokenizer, "chat_template", None)

    # Mistral type models have no add_generation_prompt, so keep their template as is.
    if any(
        s in str(getattr(tokenizer, "name_or_path", "")).lower() for s in ["mistral", "qwen3guard"]
    ):
        chat_template = old_chat_template

    elif (
        old_chat_template is not None
        and "[/INST]" in old_chat_template
        and "[INST]" in old_chat_template
        and "bos_token" in old_chat_template
        and "eos_token" in old_chat_template
    ):
        chat_template = old_chat_template

    else:
        chat_template = fix_chat_template(tokenizer)
        if old_chat_template is not None and chat_template is None:
            raise RuntimeError(
                "Unsloth: Fixing chat template failed - please file a report immediately!"
            )
        pass

    if fix_tokenizer:
        chat_template = _rewrite_mistral_tools_chat_template(chat_template)
    tokenizer.chat_template = chat_template
    # Saving restores sentencepiece assets by repo name alone, so stamp the revision. Late import: circular.
    from .models.loader_utils import _mark_loaded_revision

    _mark_loaded_revision(tokenizer, revision)
    return tokenizer


_RE_ENDFOR = re.compile(r"\{%(-?)\s*endfor\s*(-?)%\}")
_RE_ENDIF = re.compile(r"\{%(-?)\s*endif\s*(-?)%\}")
_RE_JINJA_COMMENT = re.compile(r"\{#.*?#\}", flags = re.DOTALL)


def _find_end_position(
    template,
    endfor = None,
    endif = None,
):
    """Rightmost endfor/endif outside Jinja comments; the `endfor`/`endif` kwargs are ignored, kept for back-compat."""
    scrubbed = _RE_JINJA_COMMENT.sub(lambda m: " " * len(m.group(0)), template)
    endfor_matches = list(_RE_ENDFOR.finditer(scrubbed))
    endif_matches = list(_RE_ENDIF.finditer(scrubbed))
    last_endfor = endfor_matches[-1] if endfor_matches else None
    last_endif = endif_matches[-1] if endif_matches else None
    candidates = [m for m in (last_endfor, last_endif) if m is not None]
    if not candidates:
        return None
    m = max(candidates, key = lambda x: x.end())
    return {
        "start": m.start(),
        "end": m.end(),
        "text": m.group(0),
        "dash_left": bool(m.group(1)),
        "dash_right": bool(m.group(2)),
    }


def _template_ends_with_toplevel_for(chat_template):
    """True if the last top-level node is a For loop, looking through benign outer If guards."""
    try:
        import jinja2
        import jinja2.nodes
        ast = jinja2.Environment().parse(chat_template)
    except Exception:
        return False

    def _last_structural(nodes):
        for node in reversed(nodes):
            if isinstance(node, jinja2.nodes.Output):
                only_ws = all(
                    isinstance(child, jinja2.nodes.TemplateData) and child.data.strip() == ""
                    for child in node.nodes
                )
                if only_ws:
                    continue
            return node
        return None

    node = _last_structural(ast.body)
    while isinstance(node, jinja2.nodes.If) and not node.else_:
        names = []
        if isinstance(node.test, jinja2.nodes.Name):
            names.append(node.test)
        names.extend(node.test.find_all(jinja2.nodes.Name))
        if any(n.name == "add_generation_prompt" for n in names):
            break
        node = _last_structural(node.body)

    return isinstance(node, jinja2.nodes.For)


def _if_body_emits_content(if_node):
    """Separates a real generation block from a header guard that only does `{% set ... %}`."""
    import jinja2.nodes

    for node in if_node.body:
        if isinstance(node, jinja2.nodes.Output):
            return True
        if any(isinstance(d, jinja2.nodes.Output) for d in node.find_all(jinja2.nodes.Output)):
            return True
    return False


def _has_add_generation_prompt_block(chat_template):
    """True if a positive add_generation_prompt gate emits output; header guards that only set it do not count."""
    try:
        import jinja2
        import jinja2.nodes
        ast = jinja2.Environment().parse(chat_template)
    except Exception:
        return "if add_generation_prompt" in chat_template and "%}" in chat_template
    for if_node in ast.find_all(jinja2.nodes.If):
        test = if_node.test
        # `{% if not add_generation_prompt %}` fires when the flag is False, so it is no generation block.
        if isinstance(test, jinja2.nodes.Not):
            continue
        # find_all skips the test root, so check bare Name tests explicitly.
        references_agp = False
        if isinstance(test, jinja2.nodes.Name) and test.name == "add_generation_prompt":
            references_agp = True
        else:
            for name_node in test.find_all(jinja2.nodes.Name):
                if name_node.name == "add_generation_prompt":
                    references_agp = True
                    break
        if references_agp and _if_body_emits_content(if_node):
            return True
    return False


# The sentinels must diverge at char 0, or commonprefix would absorb part of them.
_RENDER_DIFF_SENTINEL_A = "AAAA_0123456789_UNSLOTH_RENDER_DIFF_SENTINEL"
_RENDER_DIFF_SENTINEL_B = "BBBB_0123456789_UNSLOTH_RENDER_DIFF_SENTINEL"
_RENDER_DIFF_SENTINEL_C = "CCCC_0123456789_UNSLOTH_RENDER_DIFF_SENTINEL"


def _derive_assistant_prefix_by_render(chat_template, is_sharegpt = False):
    """Assistant-turn prefix, from rendering two dialogs that differ only in assistant content; None if a guard fails."""
    try:
        from jinja2.sandbox import SandboxedEnvironment
    except Exception:
        return None

    if is_sharegpt:
        base_msgs = [{"from": "human", "value": "Hi"}]
        sent_a_msgs = base_msgs + [{"from": "gpt", "value": _RENDER_DIFF_SENTINEL_A}]
        sent_b_msgs = base_msgs + [{"from": "gpt", "value": _RENDER_DIFF_SENTINEL_B}]
        sent_c_msgs = base_msgs + [{"from": "human", "value": _RENDER_DIFF_SENTINEL_C}]
    else:
        base_msgs = [{"role": "user", "content": "Hi"}]
        sent_a_msgs = base_msgs + [{"role": "assistant", "content": _RENDER_DIFF_SENTINEL_A}]
        sent_b_msgs = base_msgs + [{"role": "assistant", "content": _RENDER_DIFF_SENTINEL_B}]
        sent_c_msgs = base_msgs + [{"role": "user", "content": _RENDER_DIFF_SENTINEL_C}]

    # Whitespace or comments after the last endfor/endif would break Guard A.
    probe_template = chat_template
    end = _find_end_position(chat_template)
    if end is not None:
        after = chat_template[end["end"] :]
        if _RE_JINJA_COMMENT.sub("", after).strip() == "":
            probe_template = chat_template[: end["end"]]

    # Sandboxed: this renders untrusted templates at load time, before the user calls apply_chat_template.
    try:
        env = SandboxedEnvironment(
            autoescape = False,
            keep_trailing_newline = True,
        )
        tmpl = env.from_string(probe_template)
        out_base = tmpl.render(messages = base_msgs, add_generation_prompt = False)
        out_a = tmpl.render(messages = sent_a_msgs, add_generation_prompt = False)
        out_b = tmpl.render(messages = sent_b_msgs, add_generation_prompt = False)
    except Exception:
        return None

    # Templates that enforce alternation (Gemma) raise on [user, user]; that is not a probe failure.
    out_user_c = None
    try:
        out_user_c = tmpl.render(messages = sent_c_msgs, add_generation_prompt = False)
    except Exception:
        pass

    # Guard A: assistant renders extend base (no reordering).
    if not (out_a.startswith(out_base) and out_b.startswith(out_base)):
        return None

    tail_a = out_a[len(out_base) :]
    tail_b = out_b[len(out_base) :]
    if not tail_a or not tail_b:
        return None

    prefix = os.path.commonprefix([tail_a, tail_b])

    # Guard B: divergence is exactly at the content-insertion site.
    if not (
        tail_a[len(prefix) :].startswith(_RENDER_DIFF_SENTINEL_A)
        and tail_b[len(prefix) :].startswith(_RENDER_DIFF_SENTINEL_B)
    ):
        return None

    # Guard C: reject a role-insensitive template, where a [user, user] render emits the same prefix.
    if out_user_c is not None and out_user_c.startswith(out_base):
        tail_c = out_user_c[len(out_base) :]
        if tail_c.startswith(prefix) and prefix != "":
            return None

    if not prefix:
        return None

    return prefix


def _fix_chat_template(chat_template, is_sharegpt = False):
    if _has_add_generation_prompt_block(chat_template):
        return chat_template

    end = _find_end_position(chat_template)
    if end is None:
        return chat_template

    after_endfor = chat_template[end["end"] :]
    dash_l = "-" if end["dash_left"] else ""
    dash_r = "-" if end["dash_right"] else ""
    open_tag = lambda body: "{%" + dash_l + " " + body + " " + dash_r + "%}"

    # Case 1: a single trailing {{ expr }} is the generation prefix; wrap it in an add_generation_prompt block.
    trailing = after_endfor.strip()
    if (
        "{%" + dash_l + " if" not in after_endfor
        and "{%" + dash_l + " set " not in after_endfor
        and trailing.startswith("{{")
        and trailing.endswith("}}")
        and trailing.count("{{") == 1
        and trailing.count("}}") == 1
        # An EOS footer closes the last turn; wrapping it would strip EOS from every training text.
        and "eos_token" not in trailing
    ):
        wrapped = open_tag("if add_generation_prompt") + after_endfor + open_tag("endif")
        return chat_template[: end["end"]] + wrapped

    # Case 2 (#4150): the template ends at the message loop, so inject a block with the derived assistant prefix.
    if _RE_JINJA_COMMENT.sub("", after_endfor).strip() == "" and _template_ends_with_toplevel_for(
        chat_template
    ):
        # A mere reference to add_generation_prompt (header guard) must still be repaired, so do not check for it.
        assistant_prefix = _derive_assistant_prefix_by_render(chat_template, is_sharegpt)
        if assistant_prefix is None and not is_sharegpt:
            assistant_prefix = _derive_assistant_prefix_by_render(chat_template, is_sharegpt = True)
        if assistant_prefix is None:
            return chat_template
        escaped = (
            assistant_prefix.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        generation_block = (
            open_tag("if add_generation_prompt") + '{{ "' + escaped + '" }}' + open_tag("endif")
        )
        return chat_template[: end["end"]] + generation_block

    return chat_template


def _is_strict_chat_template_mode():
    val = os.environ.get("UNSLOTH_STRICT_CHAT_TEMPLATE", "0")
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _name_is_local_path(name_or_path):
    if not name_or_path:
        return False
    try:
        return os.path.isdir(str(name_or_path))
    except Exception:
        return False


def _format_chat_template_message(
    name_or_path,
    repaired,
    has_generation_block = False,
    local_path_source = None,
    strict = False,
):
    local = _name_is_local_path(
        local_path_source if local_path_source is not None else name_or_path
    )
    if local:
        source_hint = (
            "This tokenizer was loaded from a local path. The likely cause is a "
            "downstream tool (LlamaFactory, Axolotl, etc.) that re-serialized "
            "the tokenizer during save and stripped the generation-prompt "
            "block. Either re-save with the original template, or set "
            "`tokenizer.chat_template` manually before loading."
        )
    else:
        source_hint = (
            "The chat_template shipped with `{name}` appears incomplete. "
            "Consider filing a bug report with the model maintainers."
        ).format(name = name_or_path)
    strict_suffix = (
        "" if strict else (" Set UNSLOTH_STRICT_CHAT_TEMPLATE=1 to raise instead of warn.")
    )
    if repaired:
        return (
            "Unsloth: Patched the chat_template on `{name}` to add a "
            "{{% if add_generation_prompt %}} block. {hint}"
        ).format(name = name_or_path, hint = source_hint)
    if has_generation_block:
        return (
            "Unsloth: The tokenizer `{name}` has a "
            "{{% if add_generation_prompt %}} block, but it does not change "
            "the rendered output. {hint}{suffix}"
        ).format(name = name_or_path, hint = source_hint, suffix = strict_suffix)
    load_clause = (
        "Loading is blocked in strict mode."
        if strict
        else "The model will still load, but "
        "`apply_chat_template(add_generation_prompt=True)` may not produce a "
        "correct assistant-turn marker."
    )
    return (
        "Unsloth: The tokenizer `{name}` does not have a "
        "{{% if add_generation_prompt %}} block for generation purposes, and "
        "automatic repair was not possible. {load_clause} {hint}{suffix}"
    ).format(
        name = name_or_path,
        load_clause = load_clause,
        hint = source_hint,
        suffix = strict_suffix,
    )


def _validate_patched_template(tokenizer, patched_template, is_sharegpt):
    """True if add_generation_prompt makes the patched template append content, not replace it."""
    msgs = (
        [{"from": "human", "value": "Hi"}] if is_sharegpt else [{"role": "user", "content": "Hi"}]
    )
    original = getattr(tokenizer, "chat_template", None)
    try:
        try:
            tokenizer.chat_template = patched_template
        except Exception:
            return False
        try:
            yes = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt = True,
                tokenize = False,
            )
            no = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt = False,
                tokenize = False,
            )
        except Exception:
            return False
    finally:
        try:
            tokenizer.chat_template = original
        except Exception:
            pass
    return yes != no and yes.startswith(no)


def _repair_string_template(tokenizer, chat_template, is_sharegpt):
    """Returns the repaired template, or None if repair or validation failed."""
    candidate = _fix_chat_template(chat_template, is_sharegpt = is_sharegpt)
    if not _has_add_generation_prompt_block(candidate):
        return None
    # _fix_chat_template may have fallen back to the ShareGPT schema, so try the opposite one too.
    if _validate_patched_template(tokenizer, candidate, is_sharegpt):
        return candidate
    if _validate_patched_template(tokenizer, candidate, not is_sharegpt):
        return candidate
    return None


# These render no generation prompt on purpose; all markers must match, so broken templates still warn.
_TEMPLATES_WITHOUT_GENERATION_PROMPT = {
    "Inkling 2": (
        "<|message_user|>",
        "<|message_model|>",
        "<|end_message|>",
        "<|content_text|>",
    ),
}


def _template_without_generation_prompt_by_design(chat_template):
    if not isinstance(chat_template, str) or "add_generation_prompt" in chat_template:
        return None
    for family, markers in _TEMPLATES_WITHOUT_GENERATION_PROMPT.items():
        if all(marker in chat_template for marker in markers):
            return family
    return None


def _fix_chat_template_for_tokenizer(tokenizer, chat_template):
    """Returns the template, repaired if needed; a failed repair warns, or raises under UNSLOTH_STRICT_CHAT_TEMPLATE."""
    name = getattr(tokenizer, "name_or_path", "unknown")
    source_path = getattr(tokenizer, "_source_path", name)

    is_sharegpt = None
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Who are you?"}],
            add_generation_prompt = False,
            tokenize = False,
        )
        is_sharegpt = False
    except Exception:
        try:
            tokenizer.apply_chat_template(
                [{"from": "human", "value": "Who are you?"}],
                add_generation_prompt = False,
                tokenize = False,
            )
            is_sharegpt = True
        except Exception:
            is_sharegpt = None

    if is_sharegpt is None:
        return chat_template

    messages = (
        [{"from": "human", "value": "Who are you?"}]
        if is_sharegpt
        else [{"role": "user", "content": "Who are you?"}]
    )
    try:
        no = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt = False,
            tokenize = False,
        )
        yes = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt = True,
            tokenize = False,
        )
    except Exception:
        return chat_template

    if no != yes:
        return chat_template

    family = _template_without_generation_prompt_by_design(chat_template)
    if family is not None:
        # Not broken: the model writes its own turn marker, so neither repair nor warn.
        logger.info(
            f"Unsloth: `{name}` uses the {family} chat template, which has no "
            "add_generation_prompt block by design; the model emits its own turn marker."
        )
        return chat_template

    # The renders are equal, so the template ignores add_generation_prompt.
    if _has_add_generation_prompt_block(chat_template):
        strict = _is_strict_chat_template_mode()
        msg = _format_chat_template_message(
            name,
            repaired = False,
            has_generation_block = True,
            local_path_source = source_path,
            strict = strict,
        )
        if strict:
            raise RuntimeError(msg)
        logger.warning_once(msg)
        return chat_template

    repaired = _repair_string_template(tokenizer, chat_template, is_sharegpt)
    if repaired is not None:
        logger.warning_once(
            _format_chat_template_message(
                name,
                repaired = True,
                local_path_source = source_path,
            )
        )
        return repaired

    strict = _is_strict_chat_template_mode()
    msg = _format_chat_template_message(
        name,
        repaired = False,
        local_path_source = source_path,
        strict = strict,
    )
    if strict:
        raise RuntimeError(msg)
    logger.warning_once(msg)
    return chat_template


class _VariantTokenizerProxy:
    """Single-variant view of a multi-variant tokenizer, so each variant gets the full repair and validation."""

    def __init__(
        self,
        base_tokenizer,
        variant_template,
        variant_label = "",
    ):
        self._base = base_tokenizer
        self._template = variant_template
        base_name = getattr(base_tokenizer, "name_or_path", "unknown")
        self._source_path = base_name
        self.name_or_path = f"{base_name} ({variant_label})" if variant_label else base_name

    @property
    def chat_template(self):
        return self._template

    @chat_template.setter
    def chat_template(self, value):
        self._template = value

    def apply_chat_template(self, *args, **kwargs):
        base_original = getattr(self._base, "chat_template", None)
        swapped = False
        try:
            try:
                self._base.chat_template = self._template
                swapped = True
            except Exception:
                swapped = False
            if swapped:
                return self._base.apply_chat_template(*args, **kwargs)
            # Read-only base: fall back to sandboxed Jinja.
            from jinja2.sandbox import SandboxedEnvironment

            env = SandboxedEnvironment(
                autoescape = False,
                keep_trailing_newline = True,
            )
            messages = args[0] if args else kwargs.get("messages", [])
            add_generation_prompt = kwargs.get("add_generation_prompt", False)
            return env.from_string(self._template).render(
                messages = messages,
                add_generation_prompt = add_generation_prompt,
            )
        finally:
            if swapped:
                try:
                    self._base.chat_template = base_original
                except Exception:
                    pass


def fix_chat_template(tokenizer):
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template is None:
        return None

    # Multi-variant dict, e.g. Hermes-3 {default, tool_use}.
    if isinstance(chat_template, dict):
        fixed = {}
        for key, tmpl in chat_template.items():
            if not isinstance(tmpl, str):
                fixed[key] = tmpl
                continue
            proxy = _VariantTokenizerProxy(tokenizer, tmpl, variant_label = f"variant={key!r}")
            fixed[key] = _fix_chat_template_for_tokenizer(proxy, tmpl)
        return fixed

    if isinstance(chat_template, list):
        fixed = []
        for item in chat_template:
            if not isinstance(item, dict) or "template" not in item:
                fixed.append(item)
                continue
            tmpl = item["template"]
            if not isinstance(tmpl, str):
                fixed.append(item)
                continue
            label = f"variant={item.get('name', '?')!r}"
            proxy = _VariantTokenizerProxy(tokenizer, tmpl, variant_label = label)
            new_tmpl = _fix_chat_template_for_tokenizer(proxy, tmpl)
            if new_tmpl is tmpl or new_tmpl == tmpl:
                fixed.append(item)
            else:
                fixed.append({**item, "template": new_tmpl})
        return fixed

    return _fix_chat_template_for_tokenizer(tokenizer, chat_template)


def check_tokenizer(
    model,
    tokenizer,
    model_name = "unsloth/llama-2-7b-bnb-4bit",
    model_max_length = 4096,
    padding_side = "right",
    token = None,
    _reload = True,
    cache_dir = None,
):
    # Finds out of bounds token ids, e.g. <sep> = 32002 in berkeley-nest/Starling-LM-7B-alpha.

    if tokenizer.__repr__().split("(", 1)[0] in IGNORED_TOKENIZER_CHECKING:
        return tokenizer

    from .models.fsdp2_load import table_rows

    max_embedding_size = table_rows(model.model.embed_tokens.weight)
    added_tokens_fast = tokenizer.added_tokens_decoder
    added_tokens_fast = {index: str(value) for index, value in added_tokens_fast.items()}
    sorted_keys = sorted(added_tokens_fast)
    added_tokens_fast = {key: added_tokens_fast[key] for key in sorted_keys}

    for j, index in enumerate(added_tokens_fast.keys()):
        if index >= max_embedding_size:
            bad_indices = list(added_tokens_fast.keys())[j:]
            bad_tokens = list(added_tokens_fast.values())[j:]
            if not _reload:
                # special_tokens_map drops the extra special tokens on transformers 5.x
                special_tokens = frozenset(str(x) for x in tokenizer.all_special_tokens)
                # dir(tokenizer) misses the *_token attributes on transformers 5.x
                generic_tokens = [
                    (x, y) for x, y in tokenizer.special_tokens_map.items() if type(y) is str
                ]
                # One token can fill several slots (pad_token == sep_token): clear all of them.
                slots_by_token = {
                    token: [name for name, check in generic_tokens if check == token]
                    for token in bad_tokens
                }
                can_be_removed = all(
                    token in tokenizer.added_tokens_encoder
                    and (token not in special_tokens or slots_by_token[token])
                    for token in bad_tokens
                )

                if can_be_removed:
                    if has_rust_backend(tokenizer):
                        # Fast tokenizers read added tokens from the Rust backend, so drop them there.
                        import json

                        state = json.loads(tokenizer._tokenizer.to_str())
                        state["added_tokens"] = [
                            x for x in state["added_tokens"] if x["content"] not in bad_tokens
                        ]
                        tokenizer._tokenizer = backend_from_str(
                            tokenizer._tokenizer, json.dumps(state)
                        )
                    else:
                        for bad_token in bad_tokens:
                            remove_id = tokenizer._added_tokens_encoder[bad_token]
                            del tokenizer._added_tokens_decoder[remove_id]
                            del tokenizer._added_tokens_encoder[bad_token]
                        # Slow tokenizers split text on a trie of added tokens, so rebuild it without them.
                        if hasattr(tokenizer, "_update_trie"):
                            tokenizer.tokens_trie = type(tokenizer.tokens_trie)()
                            tokenizer._update_trie()
                        if hasattr(tokenizer, "_update_total_vocab_size"):
                            tokenizer._update_total_vocab_size()
                    for bad_token in bad_tokens:
                        for name_token in slots_by_token[bad_token]:
                            setattr(tokenizer, name_token, None)
                            setattr(tokenizer, name_token + "_id", None)
                    # A token also listed as an extra special token outlives its cleared slots and comes back on reload.
                    still_special = frozenset(str(x) for x in tokenizer.all_special_tokens)
                    # Ids left in the base vocab or emitted by a post-processor template must fit too.
                    probe_ids = [max(tokenizer.get_vocab().values(), default = -1)]
                    probe_ids += tokenizer("a").input_ids
                    try:
                        probe_ids += tokenizer("a", "a").input_ids
                    except Exception:
                        pass
                    probe_ok = max(probe_ids, default = -1) < max_embedding_size and not any(
                        token in still_special for token in bad_tokens
                    )
                    if probe_ok:
                        logger.warning_once(
                            f"Unsloth loaded a broken tokenizer `{model_name}`, but managed to repair it!\n"
                            f"Tokens {bad_tokens} with ids {bad_indices} exceeds the max vocab size of {max_embedding_size}.\n"
                            "We removed these bad tokens. If you think this is incorrect, fix your tokenizer first."
                        )
                        return convert_to_fast_tokenizer(tokenizer)

                raise RuntimeError(
                    f"Unsloth tried to load `{model_name}`, but cannot succeed.\n"
                    f"Tokens {bad_tokens} with ids {bad_indices} exceeds the max vocab size of {max_embedding_size}.\n"
                    f"Fix your tokenizer since it'll perform out of bounds memory accesses."
                )

            # The slow tokenizer fails for some models, e.g. Deepseek, but can fix others.
            try:
                reloaded = AutoTokenizer.from_pretrained(
                    model_name,
                    model_max_length = model_max_length,
                    padding_side = padding_side,
                    token = token,
                    # use_fast = False alone is not enough; see twitter.com/danielhanchen/status/1789659394302718373
                    use_fast = False,
                    legacy = False,
                    from_slow = True,
                    cache_dir = cache_dir,
                )
                # transformers 4.52 returns False for a fast-only repo asked for use_fast = False.
                if hasattr(reloaded, "added_tokens_decoder"):
                    tokenizer = reloaded
            except Exception:
                # No usable slow tokenizer (fast-only repos on transformers 4.x): repair the one we have.
                pass
            # Outside the try: an unrepairable tokenizer must raise, not come back with a warning.
            return check_tokenizer(
                model = model,
                tokenizer = tokenizer,
                model_name = model_name,
                model_max_length = model_max_length,
                padding_side = padding_side,
                token = token,
                _reload = False,
                cache_dir = cache_dir,
            )
    return convert_to_fast_tokenizer(tokenizer)


def get_tokenizer_info(tokenizer) -> dict:
    """JSON-safe diagnostic summary of a tokenizer; missing attributes fall back to a default and do not raise."""
    return {
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "tokenizer_class": type(tokenizer).__name__,
        "is_fast": getattr(tokenizer, "is_fast", False),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "added_tokens_count": len(getattr(tokenizer, "added_tokens_decoder", {})),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "unk_token": getattr(tokenizer, "unk_token", None),
        "has_chat_template": getattr(tokenizer, "chat_template", None) is not None,
        "special_tokens_count": len(getattr(tokenizer, "all_special_tokens", [])),
    }
