# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import warnings as python_warnings

from .cells import cell_text, content_text, join_question_options, only_text_parts, system_cells
from .format_detection import detect_dataset_format, detect_multimodal_dataset, detect_custom_format_heuristic
from .iterable import is_streaming_dataset
from .model_mappings import MODEL_TO_TEMPLATE_MAPPER
from loggers import get_logger
logger = get_logger(__name__)




DEFAULT_ALPACA_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

# Renders a single-turn conversation byte-identical to a DEFAULT_ALPACA_TEMPLATE row with an empty input.
STUDIO_ALPACA_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% if messages[0]['role'] == 'system' %}"
    "{{ messages[0]['content'] + '\\n\\n' }}{% set loop_messages = messages[1:] %}"
    "{% else %}"
    "{{ '" + DEFAULT_ALPACA_TEMPLATE.split("\n\n", 1)[0] + "\\n\\n' }}{% set loop_messages = messages %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ '### Instruction:\\n' + message['content'] + '\\n\\n### Input:\\n\\n\\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '### Response:\\n' + message['content'] + eos_token }}"
    "{% if not loop.last %}{{ '\\n\\n' }}{% endif %}"
    "{% else %}"
    "{{ raise_exception('Only user and assistant roles are supported!') }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '### Response:\\n' }}{% endif %}"
)

_TEMPLATE_ERROR_COLUMN = "__chat_template_error"

# Rows per batch for error-column scans/filters, so neither pass materialises the whole column.
_ERROR_SCAN_BATCH = 10_000

_TEMPLATE_PROBE_ROWS = 8

_CHOSEN_TEMPLATE_ATTR = "_unsloth_studio_chat_template_choice"

_CUSTOM_PROMPT_TEMPLATE_ERROR = (
    "custom_prompt_template is deprecated and unsupported because Unsloth Studio cannot persist a "
    "matching template for inference. Pass None to continue without a custom prompt template."
)


def _map_with_pickle_fallback(dataset, function, map_kwargs):
    """Retries dataset.map in one process when workers cannot pickle the function: a remote-code
    tokenizer pickled by value can drag in unpicklable state, e.g. an SSLContext."""
    try:
        return dataset.map(function, **map_kwargs)
    except Exception as exc:
        if (map_kwargs.get("num_proc") or 1) <= 1 or "pickle" not in str(exc).lower():
            raise
        logger.warning(f"Formatting in one process: the worker processes could not be started ({exc})")
        return dataset.map(function, **{k: v for k, v in map_kwargs.items() if k != "num_proc"})


def _custom_prompt_template_error(custom_prompt_template):
    if custom_prompt_template is None:
        return None
    python_warnings.warn(_CUSTOM_PROMPT_TEMPLATE_ERROR, DeprecationWarning, stacklevel = 3)
    return _CUSTOM_PROMPT_TEMPLATE_ERROR


def _is_mlx_runtime() -> bool:
    try:
        from unsloth_zoo.mlx import is_mlx_available
    except ImportError:
        return False
    return is_mlx_available()


def _chat_template_kwargs() -> dict:
    if not _is_mlx_runtime():
        return {}
    return {
        "patch_saving": False,
        "use_zoo_tokenizer_patch": True,
    }


def get_tokenizer_chat_template(tokenizer, model_name):
    """Apply a chat template to ``tokenizer``, using Unsloth's get_chat_template when ``model_name`` (a model class name such as "Gemma3ForCausalLM") is in the mapper. Returns the tokenizer with the template applied."""
    try:
        from unsloth.chat_templates import get_chat_template
    except ImportError:
        return tokenizer

    model_name_lower = model_name.lower()

    matched_template = None

    if model_name_lower in MODEL_TO_TEMPLATE_MAPPER:
        matched_template = MODEL_TO_TEMPLATE_MAPPER[model_name_lower]
        logger.info(f"📝 Applying Unsloth chat template: {matched_template}")
        try:
            tokenizer = get_chat_template(
                tokenizer,
                chat_template = matched_template,
                **_chat_template_kwargs(),
            )
        except Exception as e:
            logger.info(f"⚠️ Failed to apply Unsloth template '{matched_template}': {e}")
            logger.info(f"   Falling back to tokenizer's default chat template")
    else:
        has_chat_template = (
            hasattr(tokenizer, 'chat_template')
            and tokenizer.chat_template is not None
        )
        if has_chat_template:
            logger.info(f"📝 Using tokenizer's own chat template (no Unsloth template match)")
        else:
            # Base model with no chat template: apply default ChatML.
            logger.info(f"📝 No chat template found — applying default ChatML template (base model)")
            try:
                tokenizer = get_chat_template(
                    tokenizer,
                    chat_template = "chatml",
                    **_chat_template_kwargs(),
                )
            except Exception as e:
                logger.info(f"⚠️ Failed to apply default ChatML template: {e}")
                logger.info(f"   Falling back to tokenizer as-is")

    return tokenizer


def get_training_chat_template(tokenizer, model_name, final_format):
    if getattr(tokenizer, "chat_template", None):
        return tokenizer
    if final_format in ("chatml_messages", "chatml_conversations"):
        return get_tokenizer_chat_template(tokenizer, model_name)
    if final_format != "alpaca":
        return tokenizer
    try:
        from unsloth.chat_templates import get_chat_template
        tokenizer = get_chat_template(
            tokenizer,
            chat_template = "alpaca",
            **_chat_template_kwargs(),
        )
        # Unsloth's "alpaca" template words the preamble differently and has no Input section.
        _set_chat_template(tokenizer, STUDIO_ALPACA_CHAT_TEMPLATE)
        logger.info(f"📝 Set alpaca chat template on tokenizer for model saving")
    except Exception as e:
        logger.info(f"⚠️ Could not set alpaca template on tokenizer: {e}")
    return tokenizer


def _set_chat_template(tokenizer, chat_template):
    """Set on processor and tokenizer; does not undo ``get_chat_template`` EOS remapping (Gemma 1/2)."""
    tokenizer.chat_template = chat_template
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and inner is not tokenizer and hasattr(inner, "chat_template"):
        inner.chat_template = chat_template


def allow_null_thinking(tokenizer):
    """OpenAI's gpt-oss template fails on the null `thinking` Arrow gives turns without reasoning."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and '"thinking" in message' in template:
        _set_chat_template(
            tokenizer, template.replace('"thinking" in message', "message.thinking is string")
        )


def _drop_none_values(value):
    # loaded dicts cannot distinguish nulls from keys added by another row, unlike JSON strings.
    if isinstance(value, dict):
        return {key: _drop_none_values(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_none_values(item) for item in value]
    return value


def _json_cell(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def _row_tools(tools):
    if isinstance(tools, list):
        tools = [tool if isinstance(tool, str) else _drop_none_values(tool) for tool in tools]
    else:
        tools = _json_cell(tools)
    if not isinstance(tools, list):
        return None
    tools = [_json_cell(tool) for tool in tools]
    if not tools or not all(isinstance(tool, dict) for tool in tools):
        return None
    normalized = []
    for tool in tools:
        if tool.get("type") is None and isinstance(tool.get("function"), dict):
            tool = {**tool, "type": "function"}
        elif "function" not in tool and "name" in tool:
            tool = {"type": "function", "function": tool}
        normalized.append(tool)
    return normalized


def _sharegpt_tool_turns(conversation, content = "", probe = False,):
    """Maps ShareGPT function_call/observation turns to OpenAI tool turns; with probe, arguments and
    results become markers. Returns the conversation as is without either role."""
    if not any(
        isinstance(message, dict) and message.get("role") in ("observation", "function_call")
        for message in conversation
    ):
        return conversation, []
    turns = []
    markers = []
    result_ids = []
    calls_made = 0
    for index, message in enumerate(conversation):
        role = message.get("role") if isinstance(message, dict) else None
        if role == "observation":
            message = {**message, "role": "tool"}
            if result_ids:
                message["tool_call_id"] = result_ids.pop(0)
            if probe:
                markers.append(f"unslothresult{len(markers)}end")
                message["content"] = markers[-1]
        elif role == "function_call":
            raw = message.get("content")
            if isinstance(raw, list):
                # A processor-loaded model gets every turn standardized into text parts.
                raw = "".join(
                    part.get("text") or ""
                    for part in raw
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            try:
                calls = json.loads(raw)
            except (TypeError, ValueError, RecursionError):
                calls = None
            calls = calls if isinstance(calls, list) else [calls]
            if calls and all(isinstance(call, dict) and call.get("name") for call in calls):
                tool_calls = []
                for call in calls:
                    arguments = call.get("arguments", {})
                    # A JSON string keeps explicit nulls through _drop_none_values.
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii = False)
                    name = call["name"]
                    if probe:
                        markers.append(f"unslothname{len(markers)}end")
                        name = markers[-1]
                        markers.append(f"unslothcall{len(markers)}end")
                        arguments = json.dumps({"probe": markers[-1]})
                    calls_made += 1
                    tool_calls.append(
                        {
                            # Nine alphanumerics, as Mistral requires.
                            "id": f"call{calls_made:05d}",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
                message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
                results = 0
                for later in conversation[index + 1 :]:
                    if not (isinstance(later, dict) and later.get("role") == "observation"):
                        break
                    results += 1
                # Results pair with calls by position only when there is one per call.
                result_ids = [call["id"] for call in tool_calls] if results == len(calls) else []
            else:
                result_ids = []
                if probe:
                    # Kept as written: a template skipping unknown roles must not pass on its result.
                    markers.append(f"unslothraw{len(markers)}end")
                    message = {**message, "content": markers[-1]}
        turns.append(message)
    return turns, markers


def _one_call_per_message(turns):
    # Each call then its own result: gpt-oss names a result after the latest call.
    split = []
    index = 0
    while index < len(turns):
        message = turns[index]
        index += 1
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not calls or len(calls) < 2:
            split.append(message)
            continue
        run = []
        while (
            index < len(turns)
            and isinstance(turns[index], dict)
            and turns[index].get("role") == "tool"
        ):
            run.append(turns[index])
            index += 1
        results = {result.get("tool_call_id"): result for result in run}
        paired = len(run) == len(calls) and all(call.get("id") in results for call in calls)
        for i, call in enumerate(calls):
            # Later pieces repeat no text, but keep a None content for templates gating on it.
            content = message.get("content")
            split.append({**message, "tool_calls": [call], "content": "" if i and content else content})
            if paired:
                split.append(results[call["id"]])
        if not paired:
            split.extend(run)
    return split if len(split) != len(turns) else turns


def _flatten_text_parts(message):
    content = message.get("content") if isinstance(message, dict) else None
    if only_text_parts(content):
        return {**message, "content": content_text(content)}
    return message


def _render_conversation(tokenizer, conversation, tools = None, fallback_without_tools = True,):
    if not (hasattr(tokenizer, "image_processor") or hasattr(tokenizer, "tokenizer")):
        conversation = [_flatten_text_parts(message) for message in conversation]
    candidates = []
    # None content for DeepSeek-style templates; one call per message for Llama 3.x and gpt-oss.
    for content in ("", None):
        turns, _ = _sharegpt_tool_turns(conversation, content)
        if turns is conversation:
            break
        probe, markers = _sharegpt_tool_turns(conversation, content, probe = True)
        candidates.append((turns, probe, markers))
        split = _one_call_per_message(turns)
        if split is not turns:
            candidates.append((split, _one_call_per_message(probe), markers))
    for turns, probe, markers in candidates:
        # Templates may ignore tool_calls, drop tool turns, or render only the first call (gpt-oss).
        try:
            shown = _render_messages(tokenizer, probe, tools, fallback_without_tools)
            if all(marker in shown for marker in markers):
                return _render_messages(tokenizer, turns, tools, fallback_without_tools)
        except Exception:
            pass
    return _render_messages(tokenizer, conversation, tools, fallback_without_tools)


def _thinking_as_reasoning_content(tokenizer, conversation):
    def wants_alias(message):
        return (
            isinstance(message, dict)
            and message.get("thinking")
            and message.get("reasoning_content") is None
            and "</think>" not in str(message.get("content") or "")
        )

    # Rows are checked first: stringifying a named-template catalog per row is costly.
    if not any(wants_alias(message) for message in conversation):
        return conversation
    if "reasoning_content" not in str(getattr(tokenizer, "chat_template", None) or ""):
        return conversation
    return [
        {**message, "reasoning_content": message["thinking"]} if wants_alias(message) else message
        for message in conversation
    ]


def _render_with_empty_call_content(tokenizer, messages, tools_kwargs):
    # For templates reading content unguarded; kept only if unique per-call probes render, as names may appear elsewhere.
    from core.inference.chat_template_helpers import _normalize_tool_call_arguments

    def is_null_call(message):
        return isinstance(message, dict) and message.get("tool_calls") and message.get("content") is None

    def filled(markers = None):
        turns = []
        for message in messages:
            if not is_null_call(message):
                turns.append(message)
                continue
            calls = message["tool_calls"]
            if markers is not None:
                calls = []
                for call in message["tool_calls"]:
                    markers.append(f"unslothname{len(markers)}end")
                    markers.append(f"unslothcall{len(markers)}end")
                    function = {**call["function"], "name": markers[-2]}
                    function["arguments"] = json.dumps({"probe": markers[-1]})
                    calls.append({**call, "function": function})
            turns.append({**message, "content": "", "tool_calls": calls})
        return turns

    null_calls = [message for message in messages if is_null_call(message)]
    if not null_calls or not all(
        isinstance(message["tool_calls"], list)
        and all(isinstance(call, dict) and isinstance(call.get("function"), dict) for call in message["tool_calls"])
        for message in null_calls
    ):
        return None
    markers = []
    probe = filled(markers)
    for normalize in (_normalize_tool_call_arguments, lambda turns: turns):
        try:
            shown = tokenizer.apply_chat_template(
                normalize(probe), tokenize = False, add_generation_prompt = False, **tools_kwargs
            )
            if all(marker in shown for marker in markers):
                return tokenizer.apply_chat_template(
                    normalize(filled()), tokenize = False, add_generation_prompt = False, **tools_kwargs
                )
        except Exception:
            continue
    return None


def _render_messages(tokenizer, conversation, tools = None, fallback_without_tools = True):
    from core.inference.chat_template_helpers import _normalize_tool_call_arguments

    conversation = _thinking_as_reasoning_content(tokenizer, conversation)
    attempts = []
    for messages in (_drop_none_values(conversation), conversation):
        for attempt in (_normalize_tool_call_arguments(messages), messages):
            if not any(attempt is seen for seen in attempts):
                attempts.append(attempt)
    tools_kwargs = {"tools": tools} if tools else {}
    first_error = None
    for attempt in attempts:
        try:
            return tokenizer.apply_chat_template(
                attempt, tokenize = False, add_generation_prompt = False, **tools_kwargs
            )
        except Exception as error:
            # allow DeepSeek V3 None content; prefer cleaned errors when loaders add None keys.
            if first_error is None:
                first_error = error
    text = _render_with_empty_call_content(tokenizer, _drop_none_values(conversation), tools_kwargs)
    if text is not None:
        return text
    if tools and fallback_without_tools:
        return _render_messages(tokenizer, conversation)
    raise first_error


def _template_render_stats(tokenizer, rows):
    rendered = 0
    advertised = 0
    tool_rows = 0
    for conversation, tools in rows:
        try:
            if tools:
                tool_rows += 1
                with_tools = _render_conversation(tokenizer, conversation, tools)
                try:
                    without_tools = _render_conversation(tokenizer, conversation)
                except Exception:
                    advertised += 1
                else:
                    advertised += with_tools != without_tools
            else:
                _render_conversation(tokenizer, conversation)
            rendered += 1
        except Exception:
            pass
    return rendered, advertised, tool_rows


def _sample_template_rows(dataset, chat_column, limit = _TEMPLATE_PROBE_ROWS,):
    """sample finite datasets evenly, adding one missed sparse tool row; stream from the front."""
    n_rows = len(dataset) if hasattr(dataset, "__len__") else 0
    sampled = []
    try:
        if n_rows > limit:
            step = (n_rows - 1) / (limit - 1)
            rows = (dataset[round(i * step)] for i in range(limit))
        else:
            rows = dataset
        for row in rows:
            conversation = row.get(chat_column)
            if conversation:
                sampled.append((conversation, _row_tools(row.get("tools"))))
            if len(sampled) >= limit:
                break
        if (
            n_rows > limit
            and not any(tools for _, tools in sampled)
            and "tools" in (getattr(dataset, "column_names", None) or ())
        ):
            for index, value in enumerate(dataset["tools"]):
                tools = _row_tools(value)
                if not tools:
                    continue
                conversation = dataset[index].get(chat_column)
                if conversation:
                    sampled.append((conversation, tools))
                    break
    except Exception:
        return []
    return sampled


def keep_renderable_chat_template(tokenizer, dataset, chat_column, own_template):
    """restore the checkpoint template when it renders more rows or preserves tool catalogs."""
    override = getattr(tokenizer, "chat_template", None)
    if not own_template or override == own_template:
        return None

    sampled = _sample_template_rows(dataset, chat_column)
    if not sampled:
        return None

    override_rendered, override_advertised, tool_rows = _template_render_stats(
        tokenizer, sampled
    )
    if override_rendered == len(sampled) and override_advertised == tool_rows:
        return None

    _set_chat_template(tokenizer, own_template)
    own_rendered, own_advertised, _ = _template_render_stats(tokenizer, sampled)
    restores_tools = (
        tool_rows
        and override_advertised < tool_rows
        and own_advertised == tool_rows
        and own_rendered == len(sampled)
    )
    if own_rendered <= override_rendered and not restores_tools:
        _set_chat_template(tokenizer, override)
        return None

    return (
        "📝 The Unsloth chat template cannot render every conversation or tool catalog; "
        "using the model's own chat template instead"
    )


def resolve_dataset_chat_template(tokenizer, model_name, dataset, chat_column):
    """choose a template on the first split and reuse it for evaluation and saving."""
    remembered = getattr(tokenizer, _CHOSEN_TEMPLATE_ATTR, None)
    if remembered is not None and remembered[0] == model_name:
        _set_chat_template(tokenizer, remembered[1])
        return tokenizer, None

    own_template = getattr(tokenizer, "chat_template", None)
    tokenizer = get_tokenizer_chat_template(tokenizer, model_name)
    note = keep_renderable_chat_template(tokenizer, dataset, chat_column, own_template)
    try:
        chosen = (model_name, getattr(tokenizer, "chat_template", None))
        setattr(tokenizer, _CHOSEN_TEMPLATE_ATTR, chosen)
    except Exception:
        # Wrappers that reject new attributes cannot retain the choice across splits.
        pass
    return tokenizer, note


def get_dataset_info_summary(dataset_info):
    """Return a human-readable summary for UI display."""
    detected_format = dataset_info["detected_format"]
    final_format = dataset_info["final_format"]

    format_descriptions = {
        "alpaca": "Alpaca format (instruction/input/output)",
        "sharegpt": "ShareGPT format (needs standardization)",
        "chatml_messages": "ChatML format (messages column) - OpenAI compatible",
        "chatml_conversations": "ChatML format (conversations column) - HuggingFace standard",
        "pretokenized": "Pre-tokenized (input_ids / labels)",
        "unknown": "Unknown format"
    }

    return {
        "detected_format": detected_format,
        "final_format": final_format,
        "detected_description": format_descriptions.get(detected_format, "Unknown"),
        "final_description": format_descriptions.get(final_format, "Unknown"),
        "chat_column": dataset_info["chat_column"],
        "is_standardized": dataset_info["is_standardized"],
        "warnings": dataset_info.get("warnings", []),
        "ready_for_training": dataset_info["is_standardized"] and final_format != "unknown"
    }


def _with_system_turn(convo, system):
    if (
        isinstance(system, str)
        and system.strip()
        and convo
        and isinstance(convo[0], dict)
        and convo[0].get("role") != "system"
    ):
        return [{"role": "system", "content": system}, *convo]
    return convo


def _with_template(tokenizer):
    if getattr(tokenizer, "chat_template", None):
        return tokenizer
    return getattr(tokenizer, "tokenizer", tokenizer)


def takes_system_beside_image(tokenizer):
    """Whether the system turn rows get, one text part, renders as its text beside an image: Llama 3.2
    Vision raises, GLM-4.1V prints the part's repr."""
    tokenizer = _with_template(tokenizer)
    probe = "unsloth-studio-vision-probe"

    def _turn(role, parts):
        text = f"{probe}-{role}"
        if not parts:
            return {"role": role, "content": text}
        image = [{"type": "image"}] if role == "user" else []
        return {"role": role, "content": [*image, {"type": "text", "text": text}]}

    def _renders(*turns):
        try:
            text = tokenizer.apply_chat_template([_turn(*turn) for turn in turns], tokenize = False)
        except Exception:
            return False
        return f"{probe}-{turns[0][0]}" in text and "'type': 'text'" not in text

    # The collator sends answers as strings, or every turn for a template that takes no parts, if it must.
    for answer in (True, False):
        chat = (("user", True), ("assistant", answer))
        if _renders(*chat):
            return _renders(("system", True), *chat)
    return _renders(("system", False), ("user", False), ("assistant", False))


def _prints_parts(text, turns):
    """Whether the template wrote a content part as an object, in Python or JSON form, instead of its text."""
    parts = [part for turn in turns if isinstance(turn["content"], list) for part in turn["content"]]
    return any(
        str(part) in text
        or (part.get("type") == "text" and json.dumps(part, ensure_ascii = False) in text)
        for part in parts
    )


def accepted_tool_turns(tokenizer, messages, tools = None):
    """Image chat turns and tools in the first form the template renders, None when it refuses them all.
    Llama 3.2 Vision raises on two calls in one turn and, given tools, prints the image instead of placing it."""
    from core.inference.chat_template_helpers import _normalize_tool_call_arguments

    tokenizer = _with_template(tokenizer)

    def _forms(turns):
        parsed = _normalize_tool_call_arguments(turns)
        for form in (parsed, turns, _one_call_per_message(parsed)):
            yield form
            yield [_flatten_text_parts(turn) for turn in form]

    def _render(turns, schemas):
        try:
            return tokenizer.apply_chat_template(turns, tokenize = False, tools = schemas)
        except Exception:
            return None

    # ShareGPT function_call and observation turns as calls first, where the template shows those.
    called, _ = _sharegpt_tool_turns(messages)
    probe, markers = _sharegpt_tool_turns(messages, probe = True)
    for turns, probed in ((called, probe), (messages, None)) if markers else ((messages, None),):
        for schemas in (tools, None) if tools else (None,):
            for shown, marked in zip(_forms(turns), _forms(probed or turns)):
                text = _render(shown, schemas)
                if text is None or _prints_parts(text, shown):
                    continue
                if probed is None or all(m in (_render(marked, schemas) or "") for m in markers):
                    return shown, schemas
    return None


def apply_chat_template_to_dataset(
    dataset_info,
    tokenizer,
    model_name = None,
    custom_prompt_template = None,
    add_eos_token = False,
    remove_bos_prefix = False,
    custom_format_mapping = None,
    auto_detect_mapping = True,
    batch_size = 1000,
    num_proc = None,
    progress_callback = None,
    native_alpaca = False,
):
    """Rejects a non-None custom_prompt_template: Studio cannot persist a matching inference template."""
    dataset = dataset_info["dataset"]
    final_format = dataset_info["final_format"]
    chat_column = dataset_info["chat_column"]
    is_standardized = dataset_info["is_standardized"]

    warnings = list(dataset_info.get("warnings", []))
    errors = []

    custom_prompt_error = _custom_prompt_template_error(custom_prompt_template)
    if custom_prompt_error:
        errors.append(custom_prompt_error)
        return {
            "dataset": dataset,
            "success": False,
            "warnings": warnings,
            "errors": errors,
        }

    # A processor (Gemma 3 on the text path) keeps eos_token on its inner tokenizer.
    eos_token = (
        getattr(tokenizer, 'eos_token', None)
        or getattr(getattr(tokenizer, 'tokenizer', None), 'eos_token', None)
        or ""
    )
    if not eos_token and (add_eos_token or final_format == "alpaca"):
        warnings.append("Tokenizer has no eos_token, so EOS was not appended")

    # CUSTOM FORMAT MAPPING (for non-standard datasets)
    if final_format == "unknown":
        if custom_format_mapping is None and auto_detect_mapping:
            if not dataset_info.get("auto_detection_attempted", False):
                custom_format_mapping = detect_custom_format_heuristic(dataset)
                if custom_format_mapping:
                    warnings.append(f"Auto-detected column mapping: {custom_format_mapping}")
                else:
                    errors.append("Could not auto-detect format mapping")
                    return {
                        "dataset": dataset,
                        "success": False,
                        "warnings": warnings,
                        "errors": errors
                    }
            else:
                errors.append(
                    "Format remains unknown after detection attempts. "
                    "Please provide custom_format_mapping to specify column roles manually."
                )
                return {
                    "dataset": dataset,
                    "success": False,
                    "warnings": warnings,
                    "errors": errors
                }

        if custom_format_mapping:
            warnings.append(f"Applying custom format mapping: {custom_format_mapping}")
            is_user_provided = dataset_info.get("custom_format_mapping") is not None

            def _apply_custom_mapping(examples):
                examples = join_question_options(examples, custom_format_mapping)
                conversations = []
                num_examples = len(examples[list(examples.keys())[0]])

                # Preserve unmapped columns only if auto-detected.
                preserved_columns = {}
                if not is_user_provided:
                    all_columns = set(examples.keys())
                    mapped_columns = set(custom_format_mapping.keys())
                    non_mapped_columns = all_columns - mapped_columns

                    for col in non_mapped_columns:
                        preserved_columns[col] = examples[col]

                for i in range(num_examples):
                    convo = []
                    role_order = ['system', 'user', 'assistant']

                    for target_role in role_order:
                        for col_name, role in custom_format_mapping.items():
                            if role == target_role and col_name in examples:
                                content = examples[col_name][i]

                                if is_user_provided:
                                    # User-mapped: include even if empty.
                                    convo.append({"role": role, "content": cell_text(content)})
                                else:
                                    # Auto-detected: skip empty.
                                    text = cell_text(content)
                                    if text.strip():
                                        convo.append({"role": role, "content": text})

                    conversations.append(convo)

                result = {"conversations": conversations}
                if not is_user_provided:
                    result.update(preserved_columns)
                return result

            try:
                # Mirror the other call sites: omit eager-only kwargs (num_proc/desc) for streaming IterableDatasets, whose .map() rejects them.
                custom_map_kwargs = {"batched": True, "batch_size": batch_size}
                if not is_streaming_dataset(dataset):
                    custom_map_kwargs["desc"] = "Applying custom ChatML mapping"
                dataset = dataset.map(_apply_custom_mapping, **custom_map_kwargs)
                final_format = "chatml_conversations"
                chat_column = "conversations"
                is_standardized = True
                warnings.append("Successfully converted to ChatML format via custom mapping")
            except Exception as e:
                errors.append(f"Custom format mapping failed: {e}")
                return {
                    "dataset": dataset,
                    "success": False,
                    "warnings": warnings,
                    "errors": errors
                }

    # ALPACA FORMAT
    if final_format == "alpaca":

        dataset_template = None if native_alpaca else "alpaca"
        tokenizer = get_training_chat_template(tokenizer, model_name, final_format)
        uses_content_parts = hasattr(tokenizer, "image_processor") or hasattr(tokenizer, "tokenizer")
        if native_alpaca:
            # Later splits (a ChatML eval file) must not swap the template the masker reads.
            remembered = getattr(tokenizer, _CHOSEN_TEMPLATE_ATTR, None)
            if remembered is not None and remembered[0] == model_name:
                _set_chat_template(tokenizer, remembered[1])
            else:
                try:
                    setattr(tokenizer, _CHOSEN_TEMPLATE_ATTR, (model_name, tokenizer.chat_template))
                except Exception:
                    pass

        def _alpaca_message(role, text, parts):
            return {"role": role, "content": [{"type": "text", "text": text}] if parts else text}

        def _render_alpaca(prompt, answer, system, parts, system_turn = True):
            def message(role, text):
                return _alpaca_message(role, text, parts)

            turns = [message("user", prompt), message("assistant", answer)]
            if not (isinstance(system, str) and system.strip()):
                return _render_messages(tokenizer, turns)
            if system_turn:
                try:
                    return _render_messages(tokenizer, [message("system", system), *turns])
                except Exception:
                    pass
            turns[0] = message("user", system + "\n\n" + prompt)
            return _render_messages(tokenizer, turns)

        def _probe_content_parts():
            # A list-only template given strings renders empty turns.
            # Strings first: a string template on a processor prints a parts list as its repr.
            probe = "unsloth-studio-alpaca-probe"
            for parts in (False, True):
                try:
                    text = _render_alpaca(probe, probe, None, parts)
                except Exception:
                    continue
                if probe in text and "'type': 'text'" not in text:
                    return parts
            return uses_content_parts

        alpaca_parts = _probe_content_parts() if native_alpaca else uses_content_parts

        def _probe_system_turn():
            # Mistral v0.3 and Nemo render the system turn only before a final user turn.
            probe = "unsloth-studio-alpaca-probe"
            system_probe = "unsloth-studio-alpaca-system-sentinel"
            # Render the system turn directly: the user-turn fallback would also contain the sentinel.
            messages = [
                _alpaca_message(role, text, alpaca_parts)
                for role, text in (("system", system_probe), ("user", probe), ("assistant", probe))
            ]
            try:
                text = _render_messages(tokenizer, messages)
            except Exception:
                return False
            return isinstance(text, str) and system_probe in text

        alpaca_system_turn = _probe_system_turn() if native_alpaca else True

        def _native_alpaca(prompt, answer, system):
            text = _render_alpaca(prompt, answer, system, alpaca_parts, alpaca_system_turn)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("The model's chat template did not render the Alpaca example")
            return text

        preamble, alpaca_body = DEFAULT_ALPACA_TEMPLATE.split("\n\n", 1)

        def _format_alpaca(examples):
            texts = []
            instructions = examples["instruction"]
            n = len(instructions)
            inputs = examples["input"] if "input" in examples else [""] * n
            systems = system_cells(examples, n)
            for instruction, input_, output, system in zip(
                instructions, inputs, examples["output"], systems
            ):
                if native_alpaca:
                    prompt = cell_text(instruction)
                    context = cell_text(input_)
                    if context:
                        prompt += "\n\n" + context
                    trimmed_answer = cell_text(output).removesuffix(eos_token)
                    text = _native_alpaca(prompt, trimmed_answer, system)
                    if (
                        eos_token
                        and trimmed_answer.strip()
                        and text.rstrip().endswith(trimmed_answer.rstrip())
                    ):
                        # The template closes no turn after the answer, so the row needs EOS.
                        text = _native_alpaca(prompt, trimmed_answer + eos_token, system)
                    if remove_bos_prefix and (bos := getattr(tokenizer, "bos_token", None)):
                        text = text.removeprefix(bos)
                    texts.append(text)
                    continue
                if not (isinstance(system, str) and system.strip()):
                    system = preamble

                text = system + "\n\n" + alpaca_body.format(
                    cell_text(instruction), cell_text(input_), cell_text(output)
                )
                if not text.endswith(eos_token):
                    text += eos_token
                texts.append(text)

            return {"text": texts}

        try:
            dataset_map_kwargs = {
                'batched': True,
                'batch_size': batch_size,
            }

            is_iterable = is_streaming_dataset(dataset)

            if not is_iterable:
                from utils.hardware import light_map_num_proc
                dataset_map_kwargs['num_proc'] = light_map_num_proc(dataset, num_proc)
                dataset_map_kwargs['desc'] = "Applying template to Alpaca format"

            formatted_dataset = _map_with_pickle_fallback(dataset, _format_alpaca, dataset_map_kwargs)

            return {
                "dataset": formatted_dataset,
                "dataset_template": dataset_template,
                "success": True,
                "warnings": warnings,
                "errors": errors
            }
        except Exception as e:
            errors.append(f"Failed to format Alpaca dataset: {e}")
            return {
                "dataset": dataset,
                "success": False,
                "warnings": warnings,
                "errors": errors
            }

    # CHATML FORMATS
    elif final_format in ["chatml_messages", "chatml_conversations"]:

        if not is_standardized:
            warnings.append("Dataset may not be fully standardized")

        if model_name:
            tokenizer, kept_own_template = resolve_dataset_chat_template(
                tokenizer, model_name, dataset, chat_column
            )
            if kept_own_template:
                logger.info(kept_own_template)

        streamed_failures = []

        # protect real marker columns; generator-backed IterableDataset needs a first-row probe.
        from .raw_text import resolve_column_names

        existing_columns = set(resolve_column_names(dataset))
        error_column = _TEMPLATE_ERROR_COLUMN
        while error_column in existing_columns:
            error_column += "_"

        batch_chat = False
        if getattr(tokenizer, "is_fast", False):
            from transformers import PreTrainedTokenizerBase

            batch_chat = (
                getattr(tokenizer.apply_chat_template, "__func__", None)
                is PreTrainedTokenizerBase.apply_chat_template
            )

        def _format_chatml(examples):
            convos = examples[chat_column]
            systems = system_cells(examples, len(convos))
            row_tools = examples.get("tools") or [None] * len(convos)
            if batch_chat and not any(row_tools) and all(
                isinstance(convo, list) and convo and all(
                    isinstance(turn, dict) and len(turn) == 2
                    and turn.get("role") in ("system", "user", "assistant")
                    and isinstance(turn.get("content"), str)
                    for turn in convo
                )
                for convo in convos
            ):
                try:
                    texts = tokenizer.apply_chat_template(
                        [_with_system_turn(c, s) for c, s in zip(convos, systems)],
                        tokenize = False, add_generation_prompt = False,
                    )
                except Exception:
                    pass
                else:
                    if remove_bos_prefix:
                        texts = [text.removeprefix('<bos>') for text in texts]
                    if add_eos_token:
                        texts = [text + eos_token for text in texts]
                    return {"text": texts, error_column: [""] * len(texts)}

            texts = []
            row_errors = []

            for convo, system, tools in zip(convos, systems, row_tools):
                try:
                    with_system = _with_system_turn(convo, system)
                    tools = _row_tools(tools)
                    try:
                        text = _render_conversation(
                            tokenizer,
                            with_system,
                            tools,
                            fallback_without_tools = with_system is convo,
                        )
                    except Exception:
                        # unsupported system turns are omitted so the original conversation renders.
                        if with_system is convo:
                            raise
                        text = _render_conversation(tokenizer, convo, tools)

                    if remove_bos_prefix:
                        text = text.removeprefix('<bos>')
                    if add_eos_token:
                        text += eos_token

                    texts.append(text)
                    row_errors.append("")
                except Exception as e:
                    texts.append("")
                    row_errors.append(str(e) or type(e).__name__)

            return {"text": texts, error_column: row_errors}

        def _keep_streamed_row(row_error):
            if row_error and not streamed_failures:
                streamed_failures.append(row_error)
                logger.warning(f"Dropping rows whose chat template failed: {row_error}")
            return not row_error

        try:
            is_iterable = is_streaming_dataset(dataset)

            dataset_map_kwargs = {
                'batched': True,
                'batch_size': batch_size,
            }

            if not is_iterable:
                from utils.hardware import dataset_map_num_proc
                if num_proc is None or type(num_proc) is not int:
                    num_proc = dataset_map_num_proc()
                else:
                    num_proc = dataset_map_num_proc(num_proc)
                dataset_map_kwargs['num_proc'] = num_proc
                dataset_map_kwargs['desc'] = f"Applying chat template to {final_format}"

            _tqdm_monitor_stop = None
            if progress_callback and not is_iterable:
                import threading
                from tqdm.auto import tqdm as _tqdm_cls

                _tqdm_monitor_stop = threading.Event()
                _total = len(dataset) if hasattr(dataset, "__len__") else 0
                _desc = f"Applying chat template to {final_format}"

                def _poll_tqdm():
                    while not _tqdm_monitor_stop.is_set():
                        for bar in list(getattr(_tqdm_cls, "_instances", set())):
                            try:
                                n = bar.n or 0
                                total = bar.total or _total
                                if total > 0 and n > 0:
                                    pct = min(int(n * 100 / total), 100)
                                    progress_callback(
                                        status_message = f"{_desc}... {pct}% ({n:,}/{total:,})"
                                    )
                            except (AttributeError, ReferenceError):
                                pass
                        _tqdm_monitor_stop.wait(3)

                threading.Thread(target = _poll_tqdm, daemon = True).start()

            formatted_dataset = _map_with_pickle_fallback(dataset, _format_chatml, dataset_map_kwargs)

            if _tqdm_monitor_stop is not None:
                _tqdm_monitor_stop.set()

            dropped_rows_warning = None
            if is_iterable:
                formatted_dataset = formatted_dataset.filter(
                    _keep_streamed_row, input_columns = [error_column]
                ).remove_columns(error_column)
            elif len(formatted_dataset):
                # Stay Arrow-side and batched: Python lists here OOM on huge datasets.
                n_total = len(formatted_dataset)
                kept = formatted_dataset.filter(
                    lambda row_errors: [not row_error for row_error in row_errors],
                    input_columns = [error_column],
                    batched = True,
                    batch_size = _ERROR_SCAN_BATCH,
                    desc = "Dropping rows whose chat template failed",
                )
                n_failed = n_total - len(kept)
                if n_failed:
                    first_error = next(
                        (
                            row_error
                            for batch in formatted_dataset.select_columns(
                                [error_column]
                            ).iter(batch_size = _ERROR_SCAN_BATCH)
                            for row_error in batch[error_column]
                            if row_error
                        ),
                        "",
                    )
                if n_failed == n_total:
                    errors.append(
                        f"Chat template failed on all {n_total:,} rows: {first_error}"
                    )
                    return {
                        "dataset": dataset,
                        "success": False,
                        "warnings": warnings,
                        "errors": errors,
                        "dropped_rows_warning": None,
                    }
                if n_failed:
                    formatted_dataset = kept
                    dropped_rows_warning = (
                        f"Dropped {n_failed:,} of {n_total:,} rows because the "
                        f"chat template failed: {first_error}"
                    )
                    warnings.append(dropped_rows_warning)
                formatted_dataset = formatted_dataset.remove_columns(error_column)

            return {
                "dataset": formatted_dataset,
                "success": True,
                "warnings": warnings,
                "errors": errors,
                "dropped_rows_warning": dropped_rows_warning,
            }
        except Exception as e:
            errors.append(f"Failed to format ChatML dataset: {e}")
            return {
                "dataset": dataset,
                "success": False,
                "warnings": warnings,
                "errors": errors
            }

    # UNKNOWN FORMAT
    else:
        errors.append(
            f"Cannot apply chat template to format: {final_format}. "
            f"This should not happen after custom mapping."
        )
        return {
            "dataset": dataset,
            "success": False,
            "warnings": warnings,
            "errors": errors
        }
