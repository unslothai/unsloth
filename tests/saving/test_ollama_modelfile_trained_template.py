# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, CLIPImageProcessor, LlavaProcessor, PreTrainedTokenizerFast

from unsloth.chat_templates import apply_chat_template, get_chat_template
from unsloth.ollama_template_mappers import (
    OLLAMA_TEMPLATE_TO_MODEL_MAPPER,
    OLLAMA_TEMPLATES,
    _ollama_turn_format,
)
from unsloth.save import create_ollama_modelfile

ALPACA = """Below are some instructions that describe some tasks. Write responses that appropriately complete each request.

### Instruction:
{INPUT}

### Response:
{OUTPUT}"""

CONVERSATION = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
CONVERSATIONS = Dataset.from_dict({"conversations": [CONVERSATION]})


def _tokenizer(name):
    vocab = {"<|begin_of_text|>": 0, "<|end_of_text|>": 1, "[UNK]": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "[UNK]")),
        bos_token = "<|begin_of_text|>",
        eos_token = "<|end_of_text|>",
        unk_token = "[UNK]",
    )
    tokenizer.name_or_path = name
    return tokenizer


def test_base_model_gets_the_trained_template():
    tokenizer = _tokenizer("unsloth/llama-3-8b-bnb-4bit")
    apply_chat_template(CONVERSATIONS, tokenizer = tokenizer, chat_template = ALPACA)

    modelfile = create_ollama_modelfile(tokenizer, "unsloth/llama-3-8b", "x.gguf")

    assert modelfile is not None
    assert modelfile.startswith("FROM x.gguf\n")
    assert "### Instruction:\n{{ .Prompt }}" in modelfile
    assert "### Response:\n{{ .Response }}<|end_of_text|>" in modelfile
    assert "__FILE_LOCATION__" not in modelfile


def test_instruct_model_trained_on_a_custom_template_keeps_it():
    tokenizer = _tokenizer("unsloth/llama-3-8b-Instruct")
    apply_chat_template(CONVERSATIONS, tokenizer = tokenizer, chat_template = ALPACA)

    modelfile = create_ollama_modelfile(tokenizer, "unsloth/llama-3-8b-Instruct", "x.gguf")

    assert "### Instruction:" in modelfile
    assert "<|start_header_id|>" not in modelfile


def test_stock_template_picked_after_training_replaces_the_custom_one():
    tokenizer = _tokenizer("unsloth/llama-3-8b-Instruct")
    apply_chat_template(CONVERSATIONS, tokenizer = tokenizer, chat_template = ALPACA)
    tokenizer = get_chat_template(tokenizer, chat_template = "vicuna")

    modelfile = create_ollama_modelfile(tokenizer, "unsloth/llama-3-8b-Instruct", "x.gguf")

    assert "USER: {{ .Prompt }}" in modelfile
    assert "### Instruction:" not in modelfile
    assert "<|start_header_id|>" not in modelfile


SHAREGPT = {"role": "from", "content": "value", "user": "human", "assistant": "gpt"}


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize(
    "name, picked, kwargs, turn",
    [
        ("unsloth/mistral-7b-instruct-v0.3", "chatml", {}, "<|im_start|>user"),
        ("unsloth/mistral-7b-instruct-v0.3", "chatml", {"mapping": SHAREGPT}, "<|im_start|>user"),
        ("unsloth/Llama-3.2-3B-Instruct", "chatml", {}, "<|im_start|>user"),
        ("unsloth/Llama-3.2-3B-Instruct", "alpaca", {"system_message": "Hi."}, "### Instruction:"),
        ("unsloth/phi-4", "chatml", {}, "<|im_start|>user\n"),
        ("unsloth/Qwen3.5-2B", "llama-3.1", {}, "<|start_header_id|>"),
    ],
)
def test_picked_template_with_other_turns_beats_the_mapped_one(
    tmp_path, name, picked, kwargs, turn, reload
):
    tokenizer = get_chat_template(_tokenizer(name), chat_template = picked, **kwargs)
    if reload:
        tokenizer.save_pretrained(tmp_path)
        tokenizer = AutoTokenizer.from_pretrained(tmp_path)

    modelfile = create_ollama_modelfile(tokenizer, name, "x.gguf")

    assert turn in modelfile
    assert _ollama_turn_format(modelfile) == _ollama_turn_format(OLLAMA_TEMPLATES[picked])


def test_a_tokenizer_saved_with_the_older_unsloth_prompt_keeps_its_modelfile(tmp_path):
    name = "unsloth/llama-3-8b-Instruct"
    tokenizer = get_chat_template(_tokenizer(name), chat_template = "unsloth")
    older = tokenizer.chat_template.replace("'>>> Assistant:' }}", "'>>> Assistant: ' }}")
    assert older != tokenizer.chat_template
    tokenizer.chat_template = older
    tokenizer.save_pretrained(tmp_path)

    modelfile = create_ollama_modelfile(AutoTokenizer.from_pretrained(tmp_path), name, "x.gguf")

    assert ">>> User: {{ .Prompt }}" in modelfile


@pytest.mark.parametrize(
    "name, picked, kept",
    [
        ("unsloth/mistral-7b-instruct-v0.3", "mistral", "[AVAILABLE_TOOLS]"),
        ("unsloth/Llama-3.2-11B-Vision-Instruct", "llama-3.1", "<|start_header_id|>"),
        ("unsloth/Qwen3.5-2B", "chatml", "RENDERER qwen3.5"),
        ("unsloth/Qwen2.5-Coder-7B-Instruct", "qwen-2.5", "<|fim_prefix|>"),
    ],
)
def test_picked_template_with_the_same_turns_keeps_the_mapped_one(name, picked, kept):
    unpicked = create_ollama_modelfile(_tokenizer(name), name, "x.gguf")
    tokenizer = get_chat_template(_tokenizer(name), chat_template = picked, map_eos_token = False)

    assert kept in unpicked
    assert create_ollama_modelfile(tokenizer, name, "x.gguf") == unpicked


def test_chat_template_replaced_after_a_pick_keeps_the_mapped_one():
    name = "unsloth/mistral-7b-instruct-v0.3"
    tokenizer = get_chat_template(_tokenizer(name), chat_template = "chatml", map_eos_token = False)
    tokenizer.chat_template = "{{ messages[0]['content'] }}"

    assert "[INST]" in create_ollama_modelfile(tokenizer, name, "x.gguf")


@pytest.mark.parametrize("key", sorted(OLLAMA_TEMPLATE_TO_MODEL_MAPPER))
def test_every_mapped_modelfile_has_a_known_turn_format(key):
    assert _ollama_turn_format(OLLAMA_TEMPLATES[key])


def test_instruct_model_without_a_custom_template_uses_its_own():
    tokenizer = _tokenizer("unsloth/llama-3-8b-Instruct")

    modelfile = create_ollama_modelfile(tokenizer, "unsloth/llama-3-8b-Instruct", "x.gguf")

    assert "FROM x.gguf\n" in modelfile
    assert "<|start_header_id|>" in modelfile
    assert getattr(tokenizer, "_ollama_modelfile", None) is None


def test_unmapped_model_without_a_template_has_no_modelfile():
    assert create_ollama_modelfile(_tokenizer("some/model"), "some/model", "x.gguf") is None


def test_processor_template_survives_the_gguf_unwrap():
    processor = LlavaProcessor(
        image_processor = CLIPImageProcessor(), tokenizer = _tokenizer("some/vlm"), patch_size = 14
    )
    processor = get_chat_template(processor, chat_template = "alpaca")

    modelfile = create_ollama_modelfile(processor.tokenizer, "some/vlm", "x.gguf")

    assert modelfile is not None
    assert "### Instruction:" in modelfile


def test_system_message_passed_to_get_chat_template_reaches_the_modelfile():
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "alpaca", system_message = "You are a pirate."
    )

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert modelfile.endswith('SYSTEM """You are a pirate."""')
    assert modelfile.count("SYSTEM ") == 1
    assert "Below are some instructions" not in modelfile


def test_system_message_replaces_the_default_of_a_mapped_model():
    name = "unsloth/Qwen2.5-0.5B-Instruct"
    tokenizer = get_chat_template(
        _tokenizer(name), chat_template = "qwen-2.5", system_message = "Be brief."
    )

    modelfile = create_ollama_modelfile(tokenizer, name, "x.gguf")

    assert modelfile.endswith('SYSTEM """Be brief."""')
    assert "You are Qwen" not in modelfile
    assert "<|im_start|>system" in modelfile


def test_qwen_tool_prompt_uses_the_same_system_message_as_the_modelfile():
    name = "unsloth/Qwen2.5-0.5B-Instruct"
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    tokenizer = get_chat_template(
        _tokenizer(name), chat_template = "qwen-2.5", system_message = "Be brief."
    )
    stock = get_chat_template(_tokenizer(name), chat_template = "qwen-2.5")

    prompt = tokenizer.apply_chat_template(CONVERSATION, tools = tools, tokenize = False)

    assert prompt.startswith("<|im_start|>system\nBe brief.\n\n# Tools")
    assert create_ollama_modelfile(tokenizer, name, "x.gguf").endswith('SYSTEM """Be brief."""')
    assert stock.apply_chat_template(CONVERSATION, tools = tools, tokenize = False).startswith(
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n\n"
    )


def test_system_message_is_added_when_the_modelfile_has_none():
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "llama-3.1", system_message = "Be brief."
    )

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert modelfile.endswith('PARAMETER min_p 0.1\nSYSTEM """Be brief."""')
    assert modelfile.count("SYSTEM ") == 1


def test_empty_system_message_drops_the_default_from_the_modelfile():
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "unsloth", system_message = ""
    )

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert "SYSTEM " not in modelfile
    assert ">>> Assistant:{{ if .Response }} {{ end }}{{ .Response }}" in modelfile


def test_default_system_message_leaves_the_stock_modelfile():
    tokenizer = get_chat_template(_tokenizer("some/model"), chat_template = "alpaca")

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert tokenizer._ollama_modelfile == OLLAMA_TEMPLATES["alpaca"]
    assert tokenizer._ollama_system_message is None
    assert modelfile.endswith(
        'SYSTEM """Below are some instructions that describe some tasks. '
        'Write responses that appropriately complete each request."""'
    )


def test_system_message_without_a_template_default_leaves_the_modelfile():
    # chatml has no default, so get_chat_template only warns and the Jinja template ignores it.
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "chatml", system_message = "Be brief."
    )
    stock = get_chat_template(_tokenizer("some/model"), chat_template = "chatml")

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert modelfile == create_ollama_modelfile(stock, "some/model", "x.gguf")


def test_system_message_keeps_the_mapped_template_choice():
    # qwen-2.5 and qwen-2.5-coder train the same; the mapper picks the coder Modelfile, which adds FIM.
    name = "unsloth/Qwen2.5-Coder-7B-Instruct"
    tokenizer = get_chat_template(
        _tokenizer(name), chat_template = "qwen-2.5", system_message = "Be brief."
    )

    modelfile = create_ollama_modelfile(tokenizer, name, "x.gguf")

    assert "<|fim_prefix|>" in modelfile
    assert modelfile.endswith('SYSTEM """Be brief."""')
    assert modelfile.count("SYSTEM ") == 1


def test_system_message_reaches_the_modelfile_of_a_processor():
    processor = LlavaProcessor(
        image_processor = CLIPImageProcessor(), tokenizer = _tokenizer("some/vlm"), patch_size = 14
    )
    processor = get_chat_template(processor, chat_template = "alpaca", system_message = "Be brief.")

    modelfile = create_ollama_modelfile(processor.tokenizer, "some/vlm", "x.gguf")

    assert modelfile.endswith('SYSTEM """Be brief."""')


def test_later_get_chat_template_without_system_message_restores_the_default():
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "alpaca", system_message = "Be brief."
    )
    tokenizer = get_chat_template(tokenizer, chat_template = "alpaca")

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert "Be brief." not in modelfile
    assert 'SYSTEM """Below are some instructions' in modelfile


def test_system_message_is_written_verbatim():
    message = 'Say "hi" and use {braces}, {__EOS_TOKEN__}, \\1 and """ freely.'
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "alpaca", system_message = message
    )

    modelfile = create_ollama_modelfile(tokenizer, "some/model", "x.gguf")

    assert modelfile.endswith(f'SYSTEM """{message}"""')


def test_system_message_that_ollama_would_cut_short_is_rejected():
    tokenizer = get_chat_template(
        _tokenizer("some/model"), chat_template = "alpaca", system_message = 'Use """ \nfor code.'
    )

    with pytest.raises(ValueError, match = "Ollama Modelfile"):
        create_ollama_modelfile(tokenizer, "some/model", "x.gguf")


def _custom(tokenizer):
    apply_chat_template(CONVERSATIONS, tokenizer = tokenizer, chat_template = ALPACA)
    return tokenizer


def _pirate(tokenizer):
    return get_chat_template(tokenizer, chat_template = "alpaca", system_message = "You are a pirate.")


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize(
    "train, line",
    [(_custom, "### Instruction:\n{{ .Prompt }}"), (_pirate, 'SYSTEM """You are a pirate."""')],
)
def test_a_saved_tokenizer_keeps_the_modelfile_of_its_session(tmp_path, train, line, vision):
    name = "unsloth/llama-3-8b-Instruct"
    tokenizer = _tokenizer(name)
    if vision:
        tokenizer = LlavaProcessor(
            image_processor = CLIPImageProcessor(), tokenizer = tokenizer, patch_size = 14
        )
    tokenizer = train(tokenizer)
    session = create_ollama_modelfile(getattr(tokenizer, "tokenizer", tokenizer), name, "x.gguf")
    tokenizer.save_pretrained(tmp_path)
    loaded = type(tokenizer).from_pretrained(tmp_path)
    if vision:
        assert create_ollama_modelfile(loaded, name, "x.gguf") == session
        loaded = loaded.tokenizer

    assert line in session
    assert create_ollama_modelfile(loaded, name, "x.gguf") == session

    loaded.chat_template = "{{ messages[0]['content'] }}"
    modelfile = create_ollama_modelfile(loaded, name, "x.gguf")
    assert "<|start_header_id|>" in modelfile and line not in modelfile


def test_a_template_picked_after_a_reload_replaces_the_saved_one(tmp_path):
    name = "unsloth/llama-3-8b-Instruct"
    _custom(_tokenizer(name)).save_pretrained(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    assert "### Instruction:" in create_ollama_modelfile(tokenizer, name, "x.gguf")
    tokenizer = get_chat_template(tokenizer, chat_template = "vicuna")
    assert "unsloth_ollama" not in tokenizer.init_kwargs
    tokenizer.save_pretrained(tmp_path)

    modelfile = create_ollama_modelfile(AutoTokenizer.from_pretrained(tmp_path), name, "x.gguf")

    assert "USER: {{ .Prompt }}" in modelfile


def test_custom_format_keeps_inline_quotes_after_reload(tmp_path):
    name = "unsloth/llama-3-8b-Instruct"
    tokenizer = _tokenizer(name)
    apply_chat_template(
        CONVERSATIONS,
        tokenizer = tokenizer,
        chat_template = "{SYSTEM}\n" + ALPACA,
        default_system_message = 'Use """ for strings.',
    )
    session = create_ollama_modelfile(tokenizer, name, "x.gguf")
    assert 'SYSTEM """Use """ for strings."""' in session
    tokenizer.save_pretrained(tmp_path)
    assert (
        create_ollama_modelfile(AutoTokenizer.from_pretrained(tmp_path), name, "x.gguf") == session
    )


@pytest.mark.parametrize(
    "added",
    ["\nADAPTER /tmp/other", "\nfrom /tmp/other", '\nPARAMETER stop """\nADAPTER /x\n"""', 7],
)
def test_a_saved_modelfile_cannot_name_other_weights(tmp_path, added):
    name = "unsloth/llama-3-8b-Instruct"
    _custom(_tokenizer(name)).save_pretrained(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    assert "### Instruction:" in create_ollama_modelfile(tokenizer, name, "x.gguf")
    kept = tokenizer.init_kwargs["unsloth_ollama"]
    kept["modelfile"] = added if added == 7 else kept["modelfile"] + added

    modelfile = create_ollama_modelfile(tokenizer, name, "x.gguf")

    assert (
        "<|start_header_id|>" in modelfile
        and "ADAPTER" not in modelfile
        and "/tmp" not in modelfile
    )
