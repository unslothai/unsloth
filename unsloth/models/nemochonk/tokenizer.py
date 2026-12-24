# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""tekken.json (Mistral's tokenizer file) -> tokenizer.json, on every transformers version."""

import base64
import json
import os

__all__ = ["write_tokenizer"]


def _tekken_vocab(data):
    config = data["config"]
    count = config["default_num_special_tokens"]
    special = {t["rank"]: t["token_str"] for t in data.get("special_tokens") or []}
    specials = [special.get(rank, f"<SPECIAL_{rank}>") for rank in range(count)]
    ranks = {}
    for entry in data["vocab"][: config["default_vocab_size"] - count]:
        ranks[base64.b64decode(entry["token_bytes"])] = entry["rank"]
    if len(ranks) != config["default_vocab_size"] - count or len(set(specials)) != count:
        raise ValueError("Unsloth: tekken.json has duplicate or missing tokens.")
    return specials, ranks


def write_tokenizer(
    tekken_file,
    output,
    chat_template = None,
):
    from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers, processors
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    with open(tekken_file, encoding = "utf-8") as f:
        data = json.load(f)
    specials, ranks = _tekken_vocab(data)
    # GPT-2's printable stand-in of every byte.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    letters = {b: chr(b) for b in printable}
    letters.update(
        {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in letters)}
    )
    text = {token: "".join(letters[b] for b in token) for token in ranks}
    vocab = {token: i for i, token in enumerate(specials)}
    for token, rank in ranks.items():
        if text[token] in vocab:
            raise ValueError("Unsloth: a tekken.json token has the text of a special token.")
        vocab[text[token]] = rank + len(specials)
    merges = []
    for token, rank in ranks.items():
        pairs = [
            (ranks[token[:i]], ranks[token[i:]], token[:i], token[i:])
            for i in range(1, len(token))
            if token[:i] in ranks and token[i:] in ranks
        ]
        merges.extend((rank, a, b, text[left], text[right]) for a, b, left, right in sorted(pairs))
    merges.sort(key = lambda m: m[0])
    tokenizer = Tokenizer(
        BPE(vocab, [(m[3], m[4]) for m in merges], fuse_unk = False, ignore_merges = True)
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(data["config"]["pattern"]), behavior = "isolated", invert = False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(specials)
    bos = specials[1]
    tokenizer.post_processor = processors.TemplateProcessing(
        single = f"{bos} $A", pair = f"{bos} $A $B", special_tokens = [(bos, 1)]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        bos_token = bos,
        eos_token = specials[2],
        unk_token = specials[0],
        pad_token = specials[11],
        clean_up_tokenization_spaces = False,
        model_input_names = ["input_ids", "attention_mask"],
    )
    if chat_template is not None:
        fast.chat_template = chat_template
    fast.save_pretrained(output)
    # Transformers 5 saves another class name; both major versions read this one.
    path = os.path.join(output, "tokenizer_config.json")
    with open(path, encoding = "utf-8") as f:
        config = json.load(f)
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, ensure_ascii = False)
    return fast
