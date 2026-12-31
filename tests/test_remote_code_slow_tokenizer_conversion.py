# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from transformers import PreTrainedTokenizer
from transformers.convert_slow_tokenizer import convert_slow_tokenizer

import unsloth.tokenizer_utils as tu


class SPTokenizer(PreTrainedTokenizer):
    # Like Teuken's: a slow class with no vocab_file.
    def __init__(self, **kwargs):
        self._vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4}
        super().__init__(unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>", **kwargs)

    @property
    def vocab_size(self):
        return len(self._vocab)

    def get_vocab(self):
        return dict(self._vocab)

    def _tokenize(self, text, **kwargs):
        return text.split()

    def _convert_token_to_id(self, token):
        return self._vocab.get(token, 0)

    def _convert_id_to_token(self, index):
        return {v: k for k, v in self._vocab.items()}.get(index, "<unk>")


def test_unconvertible_slow_tokenizer_is_returned_unchanged():
    tok = SPTokenizer()
    try:
        convert_slow_tokenizer(tok)
    except Exception:
        pass
    else:
        raise AssertionError("premise: transformers must fail to convert this tokenizer")

    assert tu.convert_to_fast_tokenizer(tok) is tok


if __name__ == "__main__":
    test_unconvertible_slow_tokenizer_is_returned_unchanged()
    print("ok")
