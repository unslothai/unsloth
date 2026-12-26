# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Every chat template of a model in the mapper, and every one of get_chat_template, renders training rows. A row has to
hold the text of all its messages, start with the inference prompt and end with something after the last answer. A
template that loses text does it without an error, so what is known to be lost is listed in a fixture; anything else
fails. scripts/refresh_chat_templates.py rewrites both files before a release."""

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
FUNCTION = {"name": "weather", "description": "Tdesc", "parameters": SCHEMA}
TOOLS = [{"type": "function", "function": FUNCTION}]


def _turn(role, content, **fields):
    return {"role": role, "content": content, **fields}


def _call(value, id):
    return {
        "id": id,
        "type": "function",
        "function": {"name": "weather", "arguments": {"city": value}},
    }


SYSTEM, ONE, TWO = _turn("system", "Sone"), _turn("user", "Uone"), _turn("user", "Utwo")
CALL = _turn("assistant", "", tool_calls = [_call("Cone", "abcdefghi")])
RESULT = _turn("tool", "Rone", name = "weather", tool_call_id = "abcdefghi")
A_ONE, A_TWO = _turn("assistant", "Aone"), _turn("assistant", "Atwo")
THINKS = _turn("assistant", "<think>\nTone\n</think>\n\nAone")
# name: (messages, tools, the text that has to be there)
ROWS = {
    "chat": ([ONE, A_ONE], None, "Uone Aone"),
    "system": ([SYSTEM, ONE, A_ONE], None, "Sone Uone Aone"),
    "two turns": ([ONE, A_ONE, TWO, A_TWO], None, "Uone Aone Utwo Atwo"),
    "system, two turns": ([SYSTEM, ONE, A_ONE, TWO, A_TWO], None, "Sone Uone Aone Utwo Atwo"),
    "tools": ([ONE, CALL, RESULT, A_ONE], TOOLS, "Tdesc Uone Cone Rone Aone"),
    "call without content": (
        [ONE, {**CALL, "content": None}, RESULT, A_ONE], TOOLS, "Uone Cone Rone Aone",
    ),
    "thinking in the answer": ([ONE, THINKS], None, "Uone Tone Aone"),
    "thinking as a field": ([ONE, {**A_ONE, "reasoning_content": "Tone"}], None, "Uone Tone Aone"),
    "text blocks": (
        [{**turn, "content": [{"type": "text", "text": turn["content"]}]} for turn in (ONE, A_ONE)], None, "Uone Aone",
    ),
}  # fmt: skip


def _tokenizer(entry):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    special = {k: entry[k] for k in ("bos_token", "eos_token") if entry.get(k)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>", **special)
    tokenizer.chat_template = entry["template"]
    tokenizer.name_or_path = "unsloth/" + entry["models"][0]
    return tokenizer_utils._apply_post_load_tokenizer_fixes(tokenizer)


def _render(
    tokenizer,
    row,
    tools,
    want = "Uone",
    **kwargs,
):
    """Vision templates read the text only from content parts."""
    parts = [
        {**m, "content": [{"type": "text", "text": m["content"]}]}
        if isinstance(m["content"], str) and m["content"]
        else m
        for m in row
    ]
    best = error = None
    for turns in (row, parts):
        try:
            text = tokenizer.apply_chat_template(
                copy.deepcopy(turns), tools = tools, tokenize = False, **kwargs
            )
        except Exception:
            error = error or "stops"
            continue
        if best is None or sum(w in text for w in want.split()) > sum(
            w in best for w in want.split()
        ):
            best = text
    return error if best is None else best


def _losses(entry):
    tokenizer, losses = _tokenizer(entry), {}
    for name, (row, tools, want) in ROWS.items():
        if name == "call without content" and "tools" in losses:
            # A template without tool support, listed already. What it does here depends on the Transformers version.
            continue
        text = _render(tokenizer, row, tools, want)
        if text == "stops":
            losses[name] = text
            continue
        found = (
            ["loses " + " ".join(lost)]
            if (lost := [w for w in want.split() if w not in text])
            else []
        )
        if name == "chat":
            prompt = _render(tokenizer, row[:-1], tools, add_generation_prompt = True)
            if not text.startswith(prompt):
                found.append("does not start with the prompt")
            if not text.split(want.split()[-1])[-1].strip():
                found.append("ends without an end token")
        if name == "text blocks" and "'type'" in text:
            found.append("prints the list")
        if name.startswith("thinking") and "<think></think>" in "".join(text.split()):
            found.append("empty think block")
        if found:
            losses[name] = ", ".join(found)
    return losses


def _own_templates():
    from unsloth.chat_templates import CHAT_TEMPLATES

    entries = {}
    for name, (template, eos, *_) in CHAT_TEMPLATES.items():
        eos = eos if isinstance(eos, str) else eos[-1]
        eos = "</s>" if eos == "eos_token" else eos
        entries.setdefault(json.dumps([template, eos]), []).append("get_chat_template " + name)
    return [
        dict(zip(("template", "eos_token"), json.loads(entry)), models = names, bos_token = "<s>")
        for entry, names in entries.items()
    ]


def _joined(template):
    """Stored line by line, so that a change of a template can be read in a diff. Some models have several, by name."""
    if isinstance(template, dict):
        return {name: _joined(text) for name, text in template.items()}
    return "".join(template)


def _entries():
    stored = json.loads((FIXTURES / "chat_templates.json").read_text(encoding = "utf-8"))
    return [*({**e, "template": _joined(e["template"])} for e in stored), *_own_templates()]


def all_losses():
    return {entry["models"][0]: losses for entry in _entries() if (losses := _losses(entry))}


@pytest.fixture(scope = "module")
def known():
    return json.loads((FIXTURES / "chat_templates_known_losses.json").read_text(encoding = "utf-8"))


@pytest.mark.parametrize("entry", _entries(), ids = lambda entry: entry["models"][0])
def test_a_training_row_holds_all_of_its_text(entry, known):
    losses, listed = _losses(entry), known.get(entry["models"][0], {})
    new = {row: loss for row, loss in losses.items() if listed.get(row) != loss}
    assert not new, f"{', '.join(entry['models'])}: repair the template or list it as known"
    fixed = sorted(set(listed) - set(losses))
    assert not fixed, f"no longer lost, remove it from the known losses: {fixed}"
