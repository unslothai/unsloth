# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ChatML on a tokenizer that prepends BOS (Mistral v0.3): the SFT text and the tokenized chat prompt
(apply_chat_template(tokenize = True), vLLM) must start with the same single BOS (#23522)."""

import pytest

tokenizers = pytest.importorskip("tokenizers")
import string

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from unsloth.chat_templates import CHAT_TEMPLATES, check_dataset, get_chat_template

SHAREGPT = {"role": "from", "content": "value", "user": "human", "assistant": "gpt"}
ROW = [{"from": "human", "value": "hi there"}, {"from": "gpt", "value": "hello"}]
BOS, EOS = "<s>", "</s>"


@pytest.fixture(autouse = True)
def _scratch_cwd(tmp_path, monkeypatch):
    # get_chat_template writes a scratch dir under CWD; isolate it per test and xdist worker.
    monkeypatch.chdir(tmp_path)


def _tokenizer(
    prepends_bos = True,
    bos_token = BOS,
    metaspace = False,
    appends_eos = False,
):
    specials = [BOS, EOS] if metaspace else [BOS, EOS, "<|im_start|>"]
    if metaspace:
        # Mistral v0.3: <|im_start|> is plain text and Metaspace prepend_scheme "first" puts the
        # space marker before it only at offset 0. Char-level BPE keeps that marker visible.
        chars = ["<unk>", *specials, "\u2581", "\n", *string.ascii_letters, *string.punctuation]
        tk = Tokenizer(models.BPE({c: i for i, c in enumerate(chars)}, [], unk_token = "<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme = "first", split = False)
        tk.decoder = decoders.Metaspace(prepend_scheme = "first", split = False)
    else:
        words = ["user", "assistant", "system", "hi", "there", "hello"]
        vocab = {
            "<unk>": 0,
            BOS: 1,
            EOS: 2,
            "<|im_start|>": 3,
            **{w: i + 4 for i, w in enumerate(words)},
        }
        tk = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
        tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.add_special_tokens([AddedToken(t, special = True) for t in specials])
    if prepends_bos:
        # Mistral v0.3's tokenizer.json post-processor: `<s> $A`.
        eos = f" {EOS}" if appends_eos else ""
        tk.post_processor = processors.TemplateProcessing(
            single = f"{BOS} $A{eos}",
            pair = f"{BOS} $A {BOS} $B{eos}",
            special_tokens = [(BOS, 1), (EOS, 2)],
        )
    return PreTrainedTokenizerFast(
        tokenizer_object = tk, bos_token = bos_token, eos_token = EOS, unk_token = "<unk>"
    )


def _sft_ids(tokenizer, text):
    # Unsloth's SFT prep (tokenizer_utils / check_dataset): no automatic BOS when the text has one.
    bos = tokenizer.bos_token
    has_bos = bos is not None and (text.startswith(bos) or bos in tokenizer.chat_template)
    return tokenizer(text, add_special_tokens = not has_bos).input_ids


def _prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize = True, add_generation_prompt = True, return_dict = False
    )


@pytest.mark.parametrize("appends_eos", [False, True], ids = ["bos", "bos-eos"])
@pytest.mark.parametrize("metaspace", [False, True], ids = ["wordlevel", "metaspace"])
@pytest.mark.parametrize("map_eos_token", [True, False])
def test_chatml_training_and_chat_prompt_start_with_one_bos(
    map_eos_token, metaspace, appends_eos, tmp_path
):
    tok = get_chat_template(
        _tokenizer(metaspace = metaspace, appends_eos = appends_eos),
        "chatml",
        mapping = SHAREGPT,
        map_eos_token = map_eos_token,
    )
    text = tok.apply_chat_template(ROW, tokenize = False, add_generation_prompt = False)
    train = _sft_ids(tok, text)
    bos_id = tok.bos_token_id

    assert (
        text.startswith(BOS + (" " if metaspace else "") + "<|im_start|>") and text.count(BOS) == 1
    )
    assert train[0] == bos_id and train.count(bos_id) == 1
    # Same SFT ids as before (the BOS-less render plus the automatic BOS), up to an appended EOS.
    assert tok(text[len(BOS) :].lstrip(" ")).input_ids[: len(train)] == train

    tok.save_pretrained(tmp_path)
    saved = AutoTokenizer.from_pretrained(tmp_path)
    prompt = _prompt_ids(saved, ROW[:1])
    assert prompt.count(bos_id) == 1
    assert train[: len(prompt)] == prompt


def test_chatml_check_dataset_counts_the_bos_once():
    tok = get_chat_template(_tokenizer(), "chatml", mapping = SHAREGPT)
    report = check_dataset([{"conversations": ROW}], tok, max_seq_length = 64)
    text = tok.apply_chat_template(ROW, tokenize = False)
    assert report["lengths"] == [len(tok(text, add_special_tokens = False).input_ids)]


@pytest.mark.parametrize(
    "tokenizer",
    [
        pytest.param(lambda: _tokenizer(prepends_bos = False), id = "bos-not-prepended"),
        pytest.param(lambda: _tokenizer(prepends_bos = False, bos_token = None), id = "no-bos-token"),
        pytest.param(
            lambda: _tokenizer(prepends_bos = False, bos_token = "<|im_start|>"), id = "bos-is-im-start"
        ),
    ],
)
def test_chatml_without_an_automatic_bos_keeps_the_plain_template(tokenizer):
    tok = get_chat_template(tokenizer(), "chatml")
    assert tok.chat_template == CHAT_TEMPLATES["chatml"][0]
    text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize = False)
    assert text.startswith("<|im_start|>")


def test_other_templates_are_unchanged():
    tok = get_chat_template(_tokenizer(), "zephyr")
    assert tok.chat_template == CHAT_TEMPLATES["zephyr"][0]


@pytest.mark.parametrize("metaspace", [False, True], ids = ["wordlevel", "metaspace"])
def test_gguf_export_keeps_a_single_bos(metaspace):
    # save.fix_tokenizer_bos_token strips the template BOS (and its gap) because llama.cpp adds its own.
    from unsloth.tokenizer_utils import _dedupe_bos_chat_template

    tok = get_chat_template(_tokenizer(metaspace = metaspace), "chatml")
    messages = [{"role": "user", "content": "hi"}]
    train = tok(
        tok.apply_chat_template(messages, tokenize = False), add_special_tokens = False
    ).input_ids
    _dedupe_bos_chat_template(tok)
    assert tok.chat_template == CHAT_TEMPLATES["chatml"][0]
    assert tok(tok.apply_chat_template(messages, tokenize = False)).input_ids == train
