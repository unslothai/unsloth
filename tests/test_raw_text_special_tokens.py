# SPDX-License-Identifier: AGPL-3.0-only

import importlib.util
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")
pytest.importorskip("torch")
pytest.importorskip("datasets")


@pytest.fixture(scope = "module")
def raw_text():
    path = Path(__file__).resolve().parents[1] / "unsloth" / "dataprep" / "raw_text.py"
    spec = importlib.util.spec_from_file_location("raw_text_special_tokens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tokenizer():
    vocabulary = {
        "[UNK]": 0,
        "[EOS]": 1,
        "[BOS]": 2,
        "[USER]": 3,
        "[ASSISTANT]": 4,
        "alpha": 5,
        "beta": 6,
        "gamma": 7,
        "delta": 8,
        ".": 9,
        "?": 10,
    }
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token = "[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = backend,
        unk_token = "[UNK]",
        eos_token = "[EOS]",
        bos_token = "[BOS]",
        additional_special_tokens = ["[USER]", "[ASSISTANT]"],
        clean_up_tokenization_spaces = True,
    )


@pytest.mark.parametrize("chunk_size", [3, 4, 64])
@pytest.mark.parametrize("stride", [0, 1])
def test_text_chunks_preserve_the_same_tokens_as_tokenized_chunks(
    raw_text, tokenizer, chunk_size, stride
):
    text = "[BOS] alpha . [USER] beta ? [EOS] [ASSISTANT] gamma . delta"
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = chunk_size, stride = stride)
    tokenized = loader.chunk_text(text, return_tokenized = True)
    texts = loader.chunk_text(text, return_tokenized = False)

    assert len(texts) == len(tokenized)
    assert all(chunk.removesuffix("[EOS]").strip() in text for chunk in texts)
    assert [tokenizer(chunk, add_special_tokens = False)["input_ids"] for chunk in texts] == [
        chunk["input_ids"] for chunk in tokenized
    ]


def test_raw_file_text_dataset_keeps_chat_role_tokens(raw_text, tokenizer, tmp_path):
    text = "[BOS] alpha [USER] beta [EOS] [ASSISTANT] gamma delta"
    path = tmp_path / "corpus.txt"
    path.write_text(text, encoding = "utf-8")
    loader = raw_text.RawTextDataLoader(
        tokenizer,
        chunk_size = 4,
        stride = 0,
        return_tokenized = False,
    )

    dataset = loader.load_from_file(path)
    output = " ".join(dataset["text"])

    for token in ("[BOS]", "[USER]", "[ASSISTANT]"):
        assert token in output
    assert output.count("[EOS]") == 2


@pytest.fixture
def byte_tokenizer():
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {symbol: index for index, symbol in enumerate(alphabet)}
    vocabulary["[EOS]"] = len(vocabulary)
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocabulary, []))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    return transformers.PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "[EOS]")


@pytest.mark.parametrize("stride", [0, 2])
def test_text_chunks_cut_between_characters_not_inside_one(raw_text, byte_tokenizer, stride):
    tokenizer = byte_tokenizer
    text = "日本語のテキスト 😀 naïve café " * 4
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 8, stride = stride)
    chunks = loader.chunk_text(text, return_tokenized = False)

    assert len(chunks) > 4
    assert not any("�" in chunk for chunk in chunks)
    assert chunks[-1].endswith("[EOS]")
    lengths = [len(tokenizer(chunk, add_special_tokens = False)["input_ids"]) for chunk in chunks]
    assert max(lengths) <= 8
    if stride == 0:
        assert "".join(chunks) == text + "[EOS]"

    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 6, stride = 4)
    chunks = loader.chunk_text("aébb é語\né", return_tokenized = False)
    assert chunks[-1] == "\né[EOS]" and not any("�" in chunk for chunk in chunks)


def test_text_chunks_cut_between_byte_fallback_characters(raw_text):
    vocabulary = {f"<0x{byte:02X}>": byte for byte in range(256)}
    vocabulary.update({"[UNK]": 256, "[EOS]": 257})
    model = tokenizers.models.BPE(vocabulary, [], unk_token = "[UNK]", byte_fallback = True)
    backend = tokenizers.Tokenizer(model)
    decoders = tokenizers.decoders
    backend.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "[EOS]")
    text = "日本語のテキスト😀é" * 4
    for chunk_size in range(7, 13):
        loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = chunk_size, stride = 0)
        chunks = loader.chunk_text(text, return_tokenized = False)
        assert len(chunks) > 4 and all(chunk in text + "[EOS]" for chunk in chunks)


def test_text_chunks_keep_literal_replacement_characters(raw_text, byte_tokenizer):
    loader = raw_text.RawTextDataLoader(byte_tokenizer, chunk_size = 4, stride = 0)
    assert loader.chunk_text("a\ufffd\ufffd", return_tokenized = False) == ["a\ufffd", "\ufffd[EOS]"]


def test_text_chunks_keep_overlap_when_a_cut_moves(raw_text, byte_tokenizer):
    loader = raw_text.RawTextDataLoader(byte_tokenizer, chunk_size = 12, stride = 10)
    chunks = loader.chunk_text("日本語日本語", return_tokenized = False)
    assert chunks == ["日本語日", "本語日本", "語日本語", "日本語[EOS]"]


def test_text_chunks_with_a_strict_decoder(raw_text, byte_tokenizer):
    class Strict(type(byte_tokenizer)):
        def decode(self, *args, **kwargs):
            text = super().decode(*args, **kwargs)
            if "�" in text:
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "invalid start byte")
            return text

    byte_tokenizer.__class__ = Strict
    loader = raw_text.RawTextDataLoader(byte_tokenizer, chunk_size = 6, stride = 0)
    assert loader.chunk_text("日本語", return_tokenized = False) == ["日本", "語[EOS]"]


def test_text_chunks_never_skip_tokens_when_no_character_edge_is_near(raw_text):
    # Merges that straddle characters ("\xa9\xc3", "\xa9x") leave no clean edge near the cut.
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {symbol: index for index, symbol in enumerate(alphabet)}
    for symbol in ("\u00a9\u00c3", "\u00a9x", "[EOS]"):
        vocabulary[symbol] = len(vocabulary)
    merges = [("\u00a9", "\u00c3"), ("\u00a9", "x")]
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocabulary, merges))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space = False, use_regex = False
    )
    backend.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "[EOS]")

    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 5, stride = 2)
    chunks = loader.chunk_text("\u00e9\u00e9\u00e9\u00e9\u00e9xabcdefghi", return_tokenized = False)
    assert "x" in "".join(chunks)


@pytest.mark.parametrize("chunk_size", [5, 64])
@pytest.mark.parametrize("corpus", ["alpha beta gamma delta " * 3, "[BOS] alpha beta"])
def test_tokenized_chunks_start_with_one_bos_when_the_tokenizer_adds_it(
    raw_text, tokenizer, chunk_size, corpus
):
    tokenizer.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single = "[BOS] $A", special_tokens = [("[BOS]", tokenizer.bos_token_id)]
    )
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = chunk_size, stride = 1)

    chunks = [chunk["input_ids"] for chunk in loader.chunk_text(corpus)]

    assert all(ids[0] == tokenizer.bos_token_id for ids in chunks)
    assert all(ids[1:2] != [tokenizer.bos_token_id] for ids in chunks)
    assert max(map(len, chunks)) <= chunk_size
    assert chunks[-1][-1] == tokenizer.eos_token_id


def test_tokenized_chunks_get_bos_from_a_batch_shaped_tokenizer(raw_text, tokenizer):
    class BatchShaped(type(tokenizer)):
        def __call__(self, *args, **kwargs):
            encoded = super().__call__(*args, **kwargs)
            if "return_tensors" not in kwargs:  # a "pt" result is already batch-shaped
                encoded["input_ids"] = [encoded["input_ids"]]
            return encoded

    tokenizer.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single = "[BOS] $A", special_tokens = [("[BOS]", tokenizer.bos_token_id)]
    )
    tokenizer.__class__ = BatchShaped
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 64, stride = 0)

    assert loader.chunk_text("alpha beta")[0]["input_ids"] == [2, 5, 6, 1]


@pytest.mark.parametrize("chunk_size", [5, 2048])
def test_a_literal_leading_bos_does_not_cost_a_second_slot(raw_text, tokenizer, chunk_size):
    tokenizer.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single = "[BOS] $A", special_tokens = [("[BOS]", tokenizer.bos_token_id)]
    )
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = chunk_size, stride = 0)
    words = "alpha beta gamma" if chunk_size == 5 else "alpha " * 2046

    plain = loader.chunk_text(words)
    prefixed = loader.chunk_text("[BOS] " + words)

    assert prefixed == plain
    assert len(plain) == 1


def test_the_bos_probe_runs_once_per_tokenizer(raw_text, tokenizer):
    tokenizer.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single = "[BOS] $A", special_tokens = [("[BOS]", tokenizer.bos_token_id)]
    )
    probes = []

    class Counting(type(tokenizer)):
        def __call__(self, text, *args, **kwargs):
            probes.append(text == "a")
            return super().__call__(text, *args, **kwargs)

    tokenizer.__class__ = Counting
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 64, stride = 0)
    chunks = loader._chunk_documents(["alpha beta", "gamma delta"], True)

    assert [chunk["input_ids"][0] for chunk in chunks] == [2, 2]
    assert sum(probes) == 1


@pytest.mark.parametrize("tokenized", [True, False])
def test_batch_encoding_matches_independent_documents(raw_text, tokenizer, tokenized):
    tokenizer.backend_tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single = "[BOS] $A", special_tokens = [("[BOS]", tokenizer.bos_token_id)]
    )
    calls = []

    class Counting(type(tokenizer)):
        def __call__(self, text, **kwargs):
            calls.append(text)
            return super().__call__(text, **kwargs)

    tokenizer.__class__ = Counting
    loader = raw_text.RawTextDataLoader(tokenizer, chunk_size = 5, stride = 2)
    docs = ["[BOS] alpha", " ", "beta gamma", "delta . [USER] beta ? alpha " * 3]
    expected = [row for text in docs for row in loader.chunk_text(text, tokenized)]
    calls.clear()

    assert loader._chunk_documents(docs, tokenized) == expected
    assert calls == [[docs[0], docs[2], docs[3]]]


@pytest.mark.parametrize("error", [TypeError, AttributeError])
def test_batch_encoding_limits_live_records_and_falls_back(raw_text, tokenizer, error):
    sizes = []

    class Limited(type(tokenizer)):
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                sizes.append(len(text))
                if "delta" in text:
                    raise error("single input only")
            return super().__call__(text, **kwargs)

    tokenizer.__class__ = Limited
    loader = raw_text.RawTextDataLoader(tokenizer)
    docs = ["alpha"] * 1024 + ["beta", "delta"]
    rows = loader._chunk_documents(docs, True)
    assert sizes == [256, 256, 256, 256, 2]
    assert [row["input_ids"] for row in rows] == [[5, 1]] * 1024 + [[6, 1], [8, 1]]


@pytest.mark.parametrize("batch_ids", [1, [[[5]]] * 256])
def test_invalid_batch_shape_retries_documents_individually(raw_text, tokenizer, batch_ids):
    attempts = []

    class Scalar(type(tokenizer)):
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                attempts.append(len(text))
                return {"input_ids": batch_ids}
            return super().__call__(text, **kwargs)

    tokenizer.__class__ = Scalar
    loader = raw_text.RawTextDataLoader(tokenizer)
    rows = loader._chunk_documents(["alpha"] * 300, True)
    assert attempts == [256]
    assert [row["input_ids"] for row in rows] == [[5, 1]] * 300


def test_batching_isolates_oversized_documents(raw_text):
    long_doc = "x" * 256001
    groups = raw_text.RawTextDataLoader._document_batches(["a", long_doc, "b", "c"])
    assert list(groups) == [["a"], [long_doc], ["b", "c"]]


def test_document_chunking_respects_smart_chunk_text_override(raw_text, tokenizer):
    class Loader(raw_text.RawTextDataLoader):
        def smart_chunk_text(self, text, chunk_size, stride, return_tokenized):
            return [(text, chunk_size, stride, return_tokenized)]

    loader = Loader(tokenizer, chunk_size = 5, stride = 2)
    docs = ["alpha", " ", "beta"]
    assert loader._chunk_documents(docs, False) == [(text, 5, 2, False) for text in docs]


def test_single_document_uses_smart_chunk_text_directly(raw_text, tokenizer):
    class Loader(raw_text.RawTextDataLoader):
        def chunk_text(self, text):
            return [text]

    loader = Loader(tokenizer)
    assert loader._chunk_documents(["alpha"], True)[0]["input_ids"] == [5, 1]


def test_document_batches_validate_updated_stride(raw_text, tokenizer):
    loader = raw_text.RawTextDataLoader(tokenizer)
    loader.stride = loader.chunk_size
    with pytest.raises(ValueError, match = "stride"):
        loader._chunk_documents(["alpha", "beta"], True)
