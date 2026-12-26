# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Known faults of chat templates that lose text without an error, and their repairs. A template that has none of them
comes back unchanged. Studio loads this file by path, because `import unsloth` would load torch: keep it free of imports."""

import functools
import re


_MISTRAL_SYSTEM_GUARD = "loop.last and system_message is defined"
_MISTRAL_TURNS_LOOP = "{%- for message in loop_messages %}"


def _mistral_system_in_last_user_turn(template):
    """Put the system message in the last user turn even when the chat ends in an answer, as training rows do."""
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


# With a system message first, writes the fixed system prompt for every turn and none of the chat.
_PHI4_TESTS_FIRST_ROLE = (
    "{% for message in messages %}{% if messages[0]['role'] == 'system' %}{{'<|im_start|>system"
)
# LLaVA 1.6 Mistral: a mistyped `</s>` after every answer.
_LLAVA_MISTYPED_END = "+ '<\\s> '}}"


@functools.lru_cache(maxsize = 64)
def repaired_prompt_template(template):
    """The template without the known faults that lose text of a prompt: what a chat with the model needs."""
    template = _mistral_system_in_last_user_turn(template)
    template = template.replace(_LLAVA_MISTYPED_END, "+ '</s> '}}")
    return template.replace(
        _PHI4_TESTS_FIRST_ROLE,
        _PHI4_TESTS_FIRST_ROLE.replace("{% if messages", "{% if loop.first and messages"),
    )


# DeepSeek R1 Distill, R1-0528-Qwen3 and DeepScaleR cut the reasoning out of every answer. [1] is the condition.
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


_LAST_IS_ANSWER = "not add_generation_prompt and messages[-1]['role'] == 'assistant'"
# (text of the template, what it becomes): Apertus, Reka Flash 3, LLaVA 1.5.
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
    """Also without those that lose the reasoning or the end of the last answer: what a training row needs."""
    template = _reasoning_of_the_last_answer(repaired_prompt_template(template))
    for text, repaired in _ENDS_THE_LAST_ANSWER:
        if repaired not in template:
            template = template.replace(text, repaired)
    return template
