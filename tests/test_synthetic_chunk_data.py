#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only

import os
import tempfile
from itertools import groupby, product
from types import SimpleNamespace

from unsloth.dataprep.synthetic import SyntheticDataKit


class _MockTokenizer:
    def __call__(
        self,
        text,
        add_special_tokens = False,
    ):
        return SimpleNamespace(input_ids = list(range(len(text.split()))))

    def decode(self, token_ids):
        return " ".join(f"w{i}" for i in token_ids)


class _ByteTokenizer:
    """One token per UTF-8 byte, so a character is up to four tokens."""

    def __call__(
        self,
        text,
        add_special_tokens = False,
    ):
        return SimpleNamespace(input_ids = list(text.encode("utf-8")))

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8", errors = "replace")


class _ByteFallbackTokenizer(_ByteTokenizer):
    """Like Mistral and Llama 2: one bad byte turns its whole run of byte tokens into U+FFFD."""

    def decode(self, token_ids):
        out = []
        for _, run in groupby(token_ids, key = lambda token: token < 128):
            run = bytes(run)
            try:
                out.append(run.decode("utf-8"))
            except UnicodeDecodeError:
                out.append("\ufffd" * len(run))
        return "".join(out)


def _make_kit(
    max_seq_length = 2048,
    max_generation_tokens = 512,
    overlap = 64,
):
    kit = SyntheticDataKit.__new__(SyntheticDataKit)
    kit.tokenizer = _MockTokenizer()
    kit.max_seq_length = max_seq_length
    kit.max_generation_tokens = max_generation_tokens
    kit.overlap = overlap
    return kit


def _chunk(text, kit = None):
    if kit is None:
        kit = _make_kit()
    with tempfile.NamedTemporaryFile("w", suffix = ".txt", delete = False, encoding = "utf-8") as f:
        f.write(text)
        path = f.name
    created = []
    try:
        created = kit.chunk_data(filename = path)
        contents = []
        for fn in created:
            with open(fn, encoding = "utf-8") as fh:
                contents.append(fh.read())
        return list(created), contents
    finally:
        os.unlink(path)
        for fn in created:
            if os.path.exists(fn):
                os.unlink(fn)


def test_chunk_data_keeps_single_chunk_document():
    out, contents = _chunk("word " * 50)
    assert len(out) == 1, f"single-chunk doc should yield 1 file, got {len(out)}"
    assert contents[0] != "", "the chunk file must contain the document text"


def test_chunk_data_still_splits_long_document():
    out, _ = _chunk("word " * 5000)
    assert len(out) > 1, f"long doc should yield multiple chunks, got {len(out)}"


def test_chunk_data_empty_document_yields_no_chunks():
    out, _ = _chunk("")
    assert out == [], f"empty doc should yield no files, got {len(out)}"


def test_chunk_data_short_document_is_not_split_into_fragments():
    kit = _make_kit(max_seq_length = 2048, max_generation_tokens = 920, overlap = 64)  # max_tokens = 80
    out, contents = _chunk("word " * 50, kit = kit)  # 50 tokens < overlap
    assert len(out) == 1, f"sub-overlap doc should yield 1 chunk, got {len(out)}"
    assert contents[0].split() == [
        f"w{i}" for i in range(50)
    ], f"chunk must cover the whole document, not a fragment; got: {contents[0]!r}"


def test_chunk_data_rejects_overlap_not_smaller_than_chunk():
    kit = _make_kit(max_seq_length = 2048, max_generation_tokens = 950, overlap = 64)  # max_tokens = 20
    with tempfile.NamedTemporaryFile("w", suffix = ".txt", delete = False) as f:
        f.write("word " * 50)
        path = f.name
    try:
        try:
            kit.chunk_data(filename = path)
            raise AssertionError("expected RuntimeError when overlap >= chunk size")
        except RuntimeError as e:
            assert "overlap" in str(e), f"error should mention overlap, got: {e}"
    finally:
        os.unlink(path)


def test_chunk_data_uninitialized_error_names_real_class():
    kit = SyntheticDataKit.__new__(SyntheticDataKit)
    kit.tokenizer = _MockTokenizer()
    with tempfile.NamedTemporaryFile("w", suffix = ".txt", delete = False) as f:
        f.write("word " * 50)
        path = f.name
    try:
        try:
            kit.chunk_data(filename = path)
            raise AssertionError("expected RuntimeError when max_seq_length is unset")
        except RuntimeError as e:
            msg = str(e)
            assert (
                "SyntheticDataKit.from_pretrained" in msg
            ), f"error must name SyntheticDataKit.from_pretrained, got: {msg}"
            assert (
                "SynthetidDataKit" not in msg
            ), f"error must not misspell the class name, got: {msg}"
    finally:
        os.unlink(path)


def test_chunk_data_chunks_do_not_exceed_max_tokens():
    kit = _make_kit(max_seq_length = 2048, max_generation_tokens = 760, overlap = 64)
    max_tokens = 2048 - 760 * 2 - 128

    for n_words in (500, 2000):
        out, contents = _chunk("word " * n_words, kit = kit)
        assert (
            len(out) >= 2
        ), f"a {n_words}-token doc (> max_tokens={max_tokens}) must be split, got {len(out)}"
        for content in contents:
            n_tokens = len(content.split())
            assert (
                n_tokens <= max_tokens
            ), f"chunk has {n_tokens} tokens, exceeding max_tokens={max_tokens}"


def test_chunk_data_does_not_over_split():
    # n_chunks = ceil((length - overlap) / stride); 673 tokens (max 400, overlap 64) give 2.
    kit = _make_kit(max_seq_length = 2048, max_generation_tokens = 760, overlap = 64)
    max_tokens = 2048 - 760 * 2 - 128
    out, contents = _chunk("word " * 673, kit = kit)
    assert len(out) == 2, f"673-token doc should yield the minimal 2 chunks, got {len(out)}"
    for content in contents:
        n_tokens = len(content.split())
        assert (
            n_tokens <= max_tokens
        ), f"chunk has {n_tokens} tokens, exceeding max_tokens={max_tokens}"


def test_chunk_data_cuts_between_characters():
    text = "".join(chr(0x4E00 + i) + chr(0x1F600 + i % 64) + "é" * (i % 3) for i in range(150))
    # The byte length shifts every window edge through all positions inside a character.
    for tokenizer, overlap, pad in product(
        (_ByteTokenizer(), _ByteFallbackTokenizer()), (0, 1, 2, 3, 16), range(12)
    ):
        document = "a" * pad + text
        kit = _make_kit(max_seq_length = 188, max_generation_tokens = 10, overlap = overlap)
        kit.tokenizer = tokenizer
        _, contents = _chunk(document, kit = kit)  # max_tokens = 40
        end = 0
        for content in contents:
            assert "\ufffd" not in content, (overlap, pad, content)
            assert len(content.encode("utf-8")) <= 40 + max(0, 3 - overlap), (overlap, pad, content)
            start = document.find(content)
            assert 0 <= start <= end, f"text lost between chunks: {(overlap, pad, content)}"
            end = start + len(content)
        assert end == len(document), (overlap, pad)


def test_chunk_data_omits_windows_without_a_whole_character():
    kit = _make_kit(max_seq_length = 154, max_generation_tokens = 10, overlap = 3)
    kit.tokenizer = _ByteTokenizer()
    text = "😀😁😂😃😄😅😆😇"
    paths, contents = _chunk(text, kit)
    assert contents == list(text)
    assert all(path.endswith(f"_{i}.txt") for i, path in enumerate(paths))


def test_chunk_data_keeps_spaces_before_punctuation():
    class CleanUpTokenizer(_ByteTokenizer):
        # Llama 3 ships this on, and transformers 4 applies it in decode().
        clean_up_tokenization_spaces = True

        def decode(
            self,
            token_ids,
            clean_up_tokenization_spaces = None,
        ):
            text = super().decode(token_ids)
            if clean_up_tokenization_spaces is None:
                clean_up_tokenization_spaces = self.clean_up_tokenization_spaces
            return text.replace(" !", "!") if clean_up_tokenization_spaces else text

    kit = _make_kit()
    kit.tokenizer = CleanUpTokenizer()
    _, contents = _chunk("if a != b: pass", kit = kit)
    assert contents == ["if a != b: pass"]


if __name__ == "__main__":
    test_chunk_data_keeps_single_chunk_document()
    test_chunk_data_still_splits_long_document()
    test_chunk_data_empty_document_yields_no_chunks()
    test_chunk_data_short_document_is_not_split_into_fragments()
    test_chunk_data_rejects_overlap_not_smaller_than_chunk()
    test_chunk_data_uninitialized_error_names_real_class()
    test_chunk_data_chunks_do_not_exceed_max_tokens()
    test_chunk_data_does_not_over_split()
    test_chunk_data_cuts_between_characters()
    test_chunk_data_omits_windows_without_a_whole_character()
    test_chunk_data_keeps_spaces_before_punctuation()
    print("OK")
