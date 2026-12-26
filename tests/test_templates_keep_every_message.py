# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Chat templates that dropped text from training rows: DeepSeek R1 Distill, R1-0528-Qwen3, DeepScaleR and Reka cut the
reasoning out of the last answer too, and Phi-4-reasoning wrote only its system prompt when a chat had a system turn."""

import copy

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

R1_DISTILL = (
    "{{ bos_token }}{%- for message in messages %}"
    "{%- if message['role'] == 'user' %}{{'<｜User｜>' + message['content']}}{%- endif %}"
    "{%- if message['role'] == 'assistant' %}{% set content = message['content'] %}"
    "{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}"
    "{{'<｜Assistant｜>' + content + '<end>'}}{%- endif %}{%- endfor -%}"
    "{% if add_generation_prompt %}{{'<｜Assistant｜><think>\\n'}}{% endif %}"
)
R1_0528 = """{{- bos_token }}
{%- for message in messages %}
    {%- set content = message['content'] %}
    {%- if message['role'] == 'user' %}
        {{- '<｜User｜>' + content }}
    {%- endif %}
    {%- if message['role'] == 'assistant' %}
        {%- if '</think>' in content %}
            {%- set content = (content.split('</think>')|last) %}
        {%- endif %}
        {{- '<｜Assistant｜>' + content + '<end>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<｜Assistant｜>' }}{%- endif %}"""
REKA = (
    "{% for message in messages %}{{('human' if message['role'] == 'user' else message['role']) + ': ' + "
    "(message['content'].split('<reasoning>')|first + message['content'].split('</reasoning>')|last "
    "if message['role'] == 'assistant' and '</reasoning>' in message['content'] else message['content'])}}"
    "{% if not loop.last %}{{ ' <sep> ' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ ' <sep> assistant:' }}{% endif %}"
)
PHI4 = (
    "{% if messages[0]['role'] != 'system' %}{{'<|im_start|>system<|im_sep|>FIXED<|im_end|>'}}{% endif %}"
    "{% for message in messages %}{% if messages[0]['role'] == 'system' %}"
    "{{'<|im_start|>system<|im_sep|>FIXED<|im_end|>'}}"
    "{% elif message['role'] == 'user' %}{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif message['role'] == 'assistant' %}{{'<|im_start|>assistant<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
)
R1 = {"distill": R1_DISTILL, "0528": R1_0528}


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>", bos_token = "<s>")
    tokenizer.chat_template = template
    return tokenizer


def _loaded(template):
    return tokenizer_utils._apply_post_load_tokenizer_fixes(_tokenizer(template))


def _chat(*texts):
    return [
        turn
        if isinstance(turn, dict)
        else {"role": "assistant" if i % 2 else "user", "content": turn}
        for i, turn in enumerate(texts)
    ]


def _text(tokenizer, turns, **kwargs):
    before = copy.deepcopy(turns)
    text = tokenizer.apply_chat_template(turns, tokenize = False, **kwargs)
    assert turns == before
    return text


@pytest.fixture(params = R1)
def r1(request):
    return R1[request.param]


THOUGHT = "<think>\nR\n</think>\n\nA"


@pytest.mark.parametrize(
    "answer",
    [
        THOUGHT,
        "R\n</think>\n\nA",
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
    ],
    ids = ["inline", "opening tag in the prompt", "own field"],
)
def test_r1_trains_on_the_reasoning_of_the_last_answer(r1, answer):
    want = f"<s><｜User｜>Q<｜Assistant｜>{THOUGHT}<end>"
    assert _text(_loaded(r1), _chat("Q", answer)) == want
    # A trainer may bring its own copy of the template.
    assert _text(_tokenizer(r1), _chat("Q", answer), chat_template = r1) == want


def test_r1_drops_earlier_reasoning_as_before(r1):
    text = _text(_loaded(r1), _chat("Q", THOUGHT, "P", THOUGHT))
    assert (
        text == f"<s><｜User｜>Q<｜Assistant｜>\n\nA<end><｜User｜>P<｜Assistant｜>{THOUGHT}<end>"
    )


def test_reka_trains_on_the_reasoning_of_the_last_answer():
    thought = "<reasoning>\nR\n</reasoning>\n\nA"
    text = _text(_loaded(REKA), _chat("Q", thought, "P", thought))
    assert text == f"human: Q <sep> assistant: \n\nA <sep> human: P <sep> assistant: {thought}"


def test_phi4_reasoning_keeps_the_chat_after_a_system_turn():
    tokenizer = _loaded(PHI4)
    chat = [{"role": "system", "content": "S"}, *_chat("Q", "A")]
    assert (
        _text(tokenizer, chat)
        == _text(tokenizer, chat[1:])
        == (
            "<|im_start|>system<|im_sep|>FIXED<|im_end|><|im_start|>user<|im_sep|>Q<|im_end|>"
            "<|im_start|>assistant<|im_sep|>A<|im_end|>"
        )
    )
    prompt = _text(tokenizer, chat[:-1], add_generation_prompt = True)
    assert "Q" in prompt and _text(tokenizer, chat).startswith(prompt)
    # A later system turn stays out, as in the original template.
    later = [*chat[1:], chat[0], *_chat("P", "B")]
    assert _text(tokenizer, later) == _text(tokenizer, _chat("Q", "A", "P", "B"))


@pytest.mark.parametrize(
    "template", [R1_DISTILL, R1_0528, REKA, PHI4], ids = ["distill", "0528", "reka", "phi4"]
)
def test_other_text_is_unchanged(template):
    environment = ImmutableSandboxedEnvironment(trim_blocks = True, lstrip_blocks = True)
    original = environment.from_string(template)
    tokenizer = _loaded(template)
    for chat, prompt in (
        (_chat("Q"), True),
        (_chat("Q", THOUGHT, "P"), True),
        (_chat("Q", "A"), False),
        (_chat("Q", "A", "P", "B"), False),
    ):
        want = original.render(messages = chat, bos_token = "<s>", add_generation_prompt = prompt)
        assert _text(tokenizer, chat, add_generation_prompt = prompt) == want


def test_the_repaired_template_is_saved(r1, tmp_path):
    tokenizer = _loaded(r1)
    assert tokenizer.chat_template != r1
    tokenizer.save_pretrained(str(tmp_path))
    saved = PreTrainedTokenizerFast.from_pretrained(str(tmp_path)).chat_template
    assert saved == tokenizer.chat_template == _loaded(saved).chat_template


@pytest.mark.parametrize(
    "family, reasons",
    [
        ("deepseek_r1_distill", True),
        ("deepseek_r1_distill_v2", True),  # DeepScaleR
        ("deepseekv3", True),  # DeepSeek R1
        ("deepseekv3_v2", True),  # R1-0528-Qwen3
        ("deepseekv3_v3", False),
        ("deepseekv3_v4", False),
    ],
)
def test_assistant_only_loss_trains_on_the_reasoning_field_of_r1(family, reasons):
    trl_utils = pytest.importorskip("trl.chat_template_utils", exc_type = ImportError)
    if not hasattr(trl_utils, f"{family}_training_chat_template"):
        pytest.skip(reason = f"this TRL has no training template for {family}")
    from unsloth.models._trl_tool_templates import patch_trl_tool_chat_templates

    patch_trl_tool_chat_templates()
    tokenizer = _loaded(getattr(trl_utils, f"{family}_chat_template"))
    training = trl_utils.get_training_chat_template(tokenizer)
    field = {"role": "assistant", "reasoning_content": "R", "content": "A"}
    same = {"role": "assistant", "content": THOUGHT if reasons else "A"}
    texts = [
        _text(tokenizer, _chat("Q", turn), chat_template = template)
        for turn in (field, same)
        for template in (training, tokenizer.chat_template)
    ]
    assert (THOUGHT in texts[0]) == reasons and set(texts) == {texts[0]}
