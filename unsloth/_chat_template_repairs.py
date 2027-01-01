# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Repairs for chat templates that lose text silently. Keep it import-free: Studio loads it by path."""

import functools
import hashlib
import os
import re


_MISTRAL_SYSTEM_GUARD = "loop.last and system_message is defined"
_MISTRAL_TURNS_LOOP = "{%- for message in loop_messages %}"


def _mistral_system_in_last_user_turn(template):
    start = template.rfind(_MISTRAL_TURNS_LOOP, 0, max(template.find(_MISTRAL_SYSTEM_GUARD), 0))
    if start < 0 or template.count(_MISTRAL_SYSTEM_GUARD) != 1:
        return template
    find_last_user = (
        "{%- if system_message is defined %}\n"
        "    {%- set last_user = namespace(index = -1) %}\n"
        "    {%- for message in loop_messages %}\n"
        "        {%- if message['role'] == 'user' %}{%- set last_user.index = loop.index0 %}{%- endif %}\n"
        "    {%- endfor %}\n"
        "{%- endif %}\n"
    )
    return (template[:start] + find_last_user + template[start:]).replace(
        _MISTRAL_SYSTEM_GUARD, "system_message is defined and loop.index0 == last_user.index"
    )


# Phi-4-reasoning: with a system message, repeats the fixed system prompt and drops the chat.
_PHI4_TESTS_FIRST_ROLE = (
    "{% for message in messages %}{% if messages[0]['role'] == 'system' %}{{'<|im_start|>system"
)
# LLaVA 1.6 Mistral: a mistyped `</s>`.
_LLAVA_MISTYPED_END = "+ '<\\s> '}}"
# Our first Qwen3.6 copies write True and None in a tool call, where Qwen writes true and null. Recognised by their exact
# text: Qwen3.5, Qwen3-Coder, Nemotron 3, MiMo and Ornith write True on purpose, Ornith in nearly the same template.
_QWEN36_SHA256 = "55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c"
_QWEN36_PYTHON_ARGUMENT = (
    "args_value | tojson | safe if args_value is mapping or "
    "(args_value is sequence and args_value is not string) else args_value | string"
)
_QWEN36_JSON_ARGUMENT = (
    "args_value | string if args_value is string else args_value | tojson | safe"
)


@functools.lru_cache(maxsize = 64)
def repaired_prompt_template(template):
    """Only the repairs a chat needs."""
    if hashlib.sha256(template.encode("utf-8", "replace")).hexdigest() == _QWEN36_SHA256:
        return template.replace(_QWEN36_PYTHON_ARGUMENT, _QWEN36_JSON_ARGUMENT)
    template = _mistral_system_in_last_user_turn(template)
    template = template.replace(_LLAVA_MISTYPED_END, "+ '</s> '}}")
    return template.replace(
        _PHI4_TESTS_FIRST_ROLE,
        _PHI4_TESTS_FIRST_ROLE.replace("{% if messages", "{% if loop.first and messages"),
    )


# DeepSeek R1 Distill, R1-0528-Qwen3 and DeepScaleR. [1] is the condition.
_R1_CUTS_REASONING = re.compile(
    r"\{%-? if ('</think>' in content) %\}\s*"
    r"\{%-? set content = \(?content\.split\('</think>'\)(?:\[-1\]|\|last)\)? %\}\s*(?=\{%-? endif %\})"
)
_R1_KEEPS_LAST_REASONING = (
    "{%- elif loop.last and '</think>' in content and '<think>' not in content %}"
    "{%- set content = '<think>\\n' + content %}"
    "{%- elif loop.last and message['reasoning_content'] and '</think>' not in content %}"
    "{%- set content = '<think>\\n' + message['reasoning_content'] + '\\n</think>\\n\\n' + content %}"
)
_REKA_CUTS_REASONING = (
    "if message['role'] == 'assistant' and '</reasoning>' in message['content'] else"
)


def _reasoning_of_the_last_answer(template):
    """Earlier turns lose their reasoning on purpose. The last answer is what a training row teaches: it keeps it."""
    template = template.replace(
        _REKA_CUTS_REASONING, _REKA_CUTS_REASONING.replace(" else", " and not loop.last else")
    )
    cut = _R1_CUTS_REASONING.search(template) if "<｜Assistant｜>" in template else None
    if cut is None:
        return template
    kept = cut[0].replace(cut[1], cut[1] + " and not loop.last", 1) + _R1_KEEPS_LAST_REASONING
    return template[: cut.start()] + kept + template[cut.end() :]


# TRL's assistant_only_loss templates keep reasoning inside an answer, but not the separate field.
_TRL_R1_ADDS_REASONING = (
    "{%- if message['reasoning_content'] and '</think>' not in content %}"
    "{%- set content = '<think>\\n' + message['reasoning_content'] + '\\n</think>\\n\\n' + content %}{%- endif %}"
)
_TRL_R1_ANSWERS = (
    ("{%- set content = message['content'] %}", "{%- if content.startswith('<think>\\n') %}"),
    (
        "{%- set ns.is_tool = false -%}{%- else %}",
        "{%- generation %}{{content + '<｜end▁of▁sentence｜>'}}",
    ),
)
_TRL_DEEPSCALER_ANSWER = "{%- else %}{{'<｜Assistant｜>'}}{%- generation %}{{message['content'] +"


def _reasoning_field_of_trl_r1(template):
    for before, after in _TRL_R1_ANSWERS:
        template = template.replace(before + after, before + _TRL_R1_ADDS_REASONING + after)
    # DeepSeek V3 has this answer but no reasoning: skip it.
    if "is_first_sp" in template:
        return template
    return template.replace(
        _TRL_DEEPSCALER_ANSWER,
        "{%- else %}{{'<｜Assistant｜>'}}{%- set content = message['content'] %}"
        + _TRL_R1_ADDS_REASONING
        + "{%- generation %}{{content +",
    )


_LAST_IS_ANSWER = "not add_generation_prompt and messages[-1]['role'] == 'assistant'"
# (text, repair): Apertus, Reka Flash 3, LLaVA 1.5.
_ENDS_THE_LAST_ANSWER = (
    (
        "{%- if add_generation_prompt -%}\n    {{ assistant_token }}",
        "{%- if " + _LAST_IS_ANSWER + " and not messages[-1].tool_calls -%}\n"
        "    {{ end_assistant_token }}\n{%- endif -%}\n"
        "{%- if add_generation_prompt -%}\n    {{ assistant_token }}",
    ),
    (
        "{% if add_generation_prompt and merged_messages[-1]['role'] != 'assistant' %}{{ 'assistant:' }}{% endif %}",
        "{% if add_generation_prompt and merged_messages[-1]['role'] != 'assistant' %}{{ 'assistant:' }}"
        "{% elif " + _LAST_IS_ANSWER + " %}{{ ' <sep>' + eos_token }}{% endif %}",
    ),
    (
        # From the generation block on: Vicuna ends alike but already writes the end token.
        "{% endgeneration %}{% endfor %}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}",
        "{% endgeneration %}{% endfor %}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% elif "
        + _LAST_IS_ANSWER
        + " %}{% generation %}{{ eos_token }}{% endgeneration %}{% endif %}",
    ),
)


@functools.lru_cache(maxsize = 64)
def repaired_chat_template(template):
    """Also those only a training row needs."""
    template = _reasoning_of_the_last_answer(repaired_prompt_template(template))
    template = _reasoning_field_of_trl_r1(template)
    for text, repaired in _ENDS_THE_LAST_ANSWER:
        if repaired not in template:
            template = template.replace(text, repaired)
    return template


# GLM-5.3-Flash was online for a few hours with the template of a model that sees no pictures.
_GLM53_FLASH = re.compile(r"glm-5\.3-flash", re.IGNORECASE)
_GLM53_FLASH_SEES_NOTHING = re.compile(
    r"\{%- elif item is mapping and item\.type in \['image', 'image_url', 'video', [^]]*\] -%\}\s*"
    r"\{%- set media_type = [^%]*%\}\s*\{\{- \"<reminder>You are unable to process this [^}]*\}\}\s*(?=\{%- endif -%\})"
)
_GLM53_FLASH_MEDIA = (
    "{%- elif item is mapping and item.type in ['image', 'image_url'] -%}"
    "{{- '<|begin_of_image|><|image|><|end_of_image|>' -}}"
    "{%- elif item is mapping and item.type in ['video', 'video_url'] -%}"
    "{{- '<|begin_of_video|><|video|><|end_of_video|>' -}}"
    "{%- elif item is mapping and item.type in ['audio', 'audio_url', 'input_audio'] -%}"
    "{{- '<|begin_of_audio|><|end_of_audio|>' -}}"
)
# A tool call without text has the content None.
_GLM53_FLASH_WRITES_NONE = "{%- endfor -%}\n    {%- else -%}\n        {{- content }}"
_GLM53_FLASH_SKIPS_NONE = _GLM53_FLASH_WRITES_NONE.replace("else", "elif content is not none")
# Results are written call by call: one with an unknown id was lost, one with a repeated id came twice.
_GLM53_FLASH_SORTS = "{%- if ns_chk.can_sort -%}"
_GLM53_FLASH_KEEPS_RESULTS = (
    "{%- set ns_ids = namespace(calls=[], results=[]) -%}"
    "{%- for tc in ns_a.tool_calls or [] -%}"
    "{%- if id_of(tc) in ns_ids.calls -%}{%- set ns_chk.can_sort = false -%}{%- endif -%}"
    "{%- set ns_ids.calls = ns_ids.calls + [id_of(tc)] -%}"
    "{%- endfor -%}"
    "{%- for k in range(block_start, ns_blk.end + 1) -%}"
    "{%- for entry in (messages[k].content if is_list_of_outputs(messages[k]) else [messages[k]]) -%}"
    "{%- if id_of(entry) not in ns_ids.calls or id_of(entry) in ns_ids.results -%}"
    "{%- set ns_chk.can_sort = false -%}{%- endif -%}"
    "{%- set ns_ids.results = ns_ids.results + [id_of(entry)] -%}"
    "{%- endfor -%}{%- endfor -%}"
)


_QWEN3_INSTRUCT_2507 = re.compile(r"qwen3-.*instruct-2507", re.IGNORECASE)


def repaired_model_template(
    template,
    name_or_path,
    loaded = None,
    lora = False,
):
    """Also the repairs that depend on the model. `loaded`: what was loaded, if the tokenizer has another name.
    `lora`: it is a LoRA, which the name does not tell on the Hub or if its tokenizer comes from the base."""
    template = repaired_chat_template(template)
    loaded = str(loaded or name_or_path or "")
    names = f"{name_or_path} {loaded}"
    if _GLM53_FLASH.search(names):
        template, first = _GLM53_FLASH_SEES_NOTHING.subn(lambda _: _GLM53_FLASH_MEDIA, template)
        if first:
            template = template.replace(_GLM53_FLASH_WRITES_NONE, _GLM53_FLASH_SKIPS_NONE)
            template = template.replace(
                _GLM53_FLASH_SORTS, _GLM53_FLASH_KEEPS_RESULTS + _GLM53_FLASH_SORTS
            )
        # Earlier answers keep their reasoning, but a saved LoRA learned without it.
        lora = lora or os.path.isfile(os.path.join(loaded, "adapter_config.json"))
        if _GLM53_FLASH.search(loaded) and not lora:
            template = template.replace(
                "(clear_thinking is defined and not clear_thinking)",
                "(clear_thinking is not defined or not clear_thinking)",
            )
    if _QWEN3_INSTRUCT_2507.search(names):
        template = template.replace(
            "{%- if loop.last or (not loop.last and reasoning_content) %}",
            "{%- if reasoning_content %}",
        )
    return template


def repair_mlx_tokenizer(model, tokenizer, loaded):
    """For Macs: tokenizer_utils needs TRL and PEFT. There the tokenizer of a LoRA has the name of its base."""
    modules = getattr(model, "named_modules", dict)()
    names = [type(module).__name__.lower() for _, module in modules]
    lora = any("lora" in name or "dora" in name for name in names)
    # A text load returns only the tokenizer, but saves write the processor.
    for owner in (tokenizer, getattr(model, "_processor", None)):
        # mlx-lm's wrapper or a processor, and the tokenizer inside.
        inner = getattr(owner, "_tokenizer", None) or getattr(owner, "tokenizer", None)
        name = getattr(inner or owner, "name_or_path", None)
        for obj in (owner, inner):
            template = getattr(obj, "chat_template", None)
            if isinstance(template, str):
                repaired = repaired_model_template(template, name, loaded, lora)
                if repaired != template:
                    obj.chat_template = repaired
