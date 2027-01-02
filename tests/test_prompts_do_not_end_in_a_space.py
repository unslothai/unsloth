# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A prompt ending in "Assistant: " asks for an answer in tokens the training never showed (" Yes" is one token)."""

import re

import jinja2
import pytest

from unsloth.chat_templates import CHAT_TEMPLATES
from unsloth.ollama_template_mappers import OLLAMA_TEMPLATES

CHAT = [
    {"role": "user", "content": "Hi there"},
    {"role": "assistant", "content": "Yes"},
    {"role": "user", "content": "More"},
    {"role": "assistant", "content": "No"},
]


def _render(template, messages, **kwargs):
    env = jinja2.Environment(
        trim_blocks = True, lstrip_blocks = True, extensions = ["jinja2.ext.loopcontrols"]
    )
    return env.from_string(template).render(
        messages = messages, bos_token = "<s>", eos_token = "</s>", **kwargs
    )


@pytest.mark.parametrize("name", ["unsloth", "vicuna", "vicuna_old", "starling", "alpaca"])
def test_the_prompt_is_the_start_of_the_training_text(name):
    template = CHAT_TEMPLATES[name][0].replace("{system_message}", "Be brief.")
    prompt = _render(template, CHAT[:-1], add_generation_prompt = True)
    text = _render(template, CHAT, add_generation_prompt = False)
    assert not prompt.endswith(" ")
    assert text.startswith(prompt) and text[len(prompt) :].strip().startswith("No")


def test_no_ollama_prompt_ends_in_a_space():
    # Ollama up to 0.2.1 cuts only at a .Response outside of any block: inside one, the end token joins the prompt.
    space = "{{ if .Response }} {{ end }}{{ .Response }}"
    wrong = [
        name
        for name, text in OLLAMA_TEMPLATES.items()
        if re.search(r" \{\{-? *\.Response", text)
        or text.count("{{ if .Response }} ") != text.count(space)
    ]
    assert wrong == []
