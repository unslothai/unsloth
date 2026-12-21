# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import json
import csv
import threading
import unicodedata
from typing import List, Dict, Any, Union, Optional
from datasets import Dataset
from pathlib import Path

__all__ = [
    "RawTextDataLoader",
    "TextPreprocessor",
]

# csv.field_size_limit is process-global: overlapping reads must not restore it under each other.
_CSV_FIELD_LIMIT_LOCK = threading.Lock()

SUPPORTED_FORMATS = {
    ".txt": "plain_text",
    ".md": "markdown",
    ".json": "json_lines",
    ".jsonl": "json_lines",
    ".csv": "csv_text_column",
}


class RawTextDataLoader:
    def __init__(
        self,
        tokenizer,
        chunk_size = 2048,
        stride = 512,
        return_tokenized = True,
        join_records = False,
    ):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if stride < 0:
            raise ValueError(f"stride must be non-negative, got {stride}")
        if stride >= chunk_size:
            raise ValueError(f"stride ({stride}) must be smaller than chunk_size ({chunk_size})")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.stride = stride
        self.return_tokenized = return_tokenized
        # True: chunk JSON/JSONL/CSV records as one "\n\n"-joined text (pre per-record behavior).
        self.join_records = join_records

    def detect_format(self, file_path):
        """Auto-detect file format and parse accordingly"""
        extension = Path(file_path).suffix.lower()
        return SUPPORTED_FORMATS.get(extension, "plain_text")

    @staticmethod
    def supports_file(file_path):
        return Path(file_path).suffix.lower() in SUPPORTED_FORMATS

    def load_from_file(
        self,
        file_path,
        return_tokenized = None,
    ):
        """Load raw text and convert to dataset"""
        if return_tokenized is None:
            return_tokenized = self.return_tokenized
        chunks = self._chunk_documents(self._read_documents(file_path), return_tokenized)
        if not chunks:
            raise ValueError(f"File '{file_path}' is empty or contains only whitespace")
        return self.create_causal_dataset(chunks)

    def load_from_files(
        self,
        file_paths,
        return_tokenized = None,
    ):
        """Load multiple text files"""
        if return_tokenized is None:
            return_tokenized = self.return_tokenized
        all_chunks = []
        for file_path in file_paths:
            all_chunks.extend(
                self._chunk_documents(self._read_documents(file_path), return_tokenized)
            )
        if not all_chunks:
            # Raise like load_from_file instead of returning a 0-row dataset.
            raise ValueError("All files are empty or contain only whitespace")
        return self.create_causal_dataset(all_chunks)

    def _read_documents(self, file_path):
        file_format = self.detect_format(file_path)
        if self.join_records or file_format in ("plain_text", "markdown"):
            return [self._read_file_by_format(file_path, file_format)]
        return self._read_records(file_path, file_format)

    @staticmethod
    def _document_batches(documents):
        batch, chars = [], 0
        for text in documents:
            if not text or not text.strip():
                continue
            if batch and (len(batch) >= 256 or chars + len(text) > 256_000):
                yield batch
                batch, chars = [], 0
            batch.append(text)
            chars += len(text)
        if batch:
            yield batch

    def _encode_batch(self, batch):
        try:
            encoded = self.tokenizer(batch, add_special_tokens = False, return_attention_mask = False)
            ids = encoded["input_ids"]
            if len(ids) == len(batch) and all(
                isinstance(row, list) and (not row or isinstance(row[0], int)) for row in ids
            ):
                return ids
        except (TypeError, ValueError, KeyError, AttributeError, NotImplementedError):
            pass
        return None

    def _chunk_documents(self, documents, return_tokenized):
        chunks = []
        batchable = (
            getattr(self.smart_chunk_text, "__func__", None) is RawTextDataLoader.smart_chunk_text
            and getattr(self.tokenizer, "is_fast", False)
            and 0 <= self.stride < self.chunk_size
        )
        batches = self._document_batches(documents) if batchable else (documents,)
        for batch in batches:
            ids = None
            if batchable and len(batch) > 1:
                ids = self._encode_batch(batch)
                batchable = ids is not None
            if ids is None:
                for text in batch:
                    chunks.extend(
                        self.smart_chunk_text(text, self.chunk_size, self.stride, return_tokenized)
                    )
            else:
                for text, tokens in zip(batch, ids):
                    chunks.extend(
                        self._chunk_tokens(
                            text, tokens, self.chunk_size, self.stride, return_tokenized
                        )
                    )
        return chunks

    def chunk_text(
        self,
        text,
        return_tokenized = None,
    ):
        """Split text into overlapping chunks"""
        if return_tokenized is None:
            return_tokenized = self.return_tokenized
        return self.smart_chunk_text(text, self.chunk_size, self.stride, return_tokenized)

    def create_causal_dataset(self, chunks):
        """Create dataset for causal language modeling"""
        if chunks and isinstance(chunks[0], dict):
            input_ids = [chunk["input_ids"] for chunk in chunks]
            attention_mask = [chunk["attention_mask"] for chunk in chunks]
            # Labels == input_ids for causal LM
            labels = [list(ids) for ids in input_ids]
            return Dataset.from_dict(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )
        else:
            return Dataset.from_dict({"text": chunks})

    def _bos_prefix(self):
        cached = getattr(self, "_bos_cache", None)
        if cached is not None and cached[0] is self.tokenizer:
            return cached[1]
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        prefix = []
        if bos_id is not None:
            probe = self.tokenizer("a")["input_ids"]
            if len(probe) and hasattr(probe[0], "__len__"):
                probe = probe[0]
            if list(probe[:1]) == [bos_id]:
                prefix = [bos_id]
        self._bos_cache = (self.tokenizer, prefix)
        return prefix

    def smart_chunk_text(
        self,
        text,
        chunk_size,
        stride,
        return_tokenized = True,
    ):
        """Chunk at sentence/paragraph boundaries with stride overlap; tokens or text chunks."""
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if stride < 0:
            raise ValueError(
                f"stride must be non-negative, got {stride}: a negative stride advances the loop by "
                f"more than chunk_size and silently skips the tokens in between"
            )
        if stride >= chunk_size:
            raise ValueError(
                f"stride ({stride}) must be smaller than chunk_size ({chunk_size}) to progress the chunking loop"
            )

        # BPE/SentencePiece emit tokens for whitespace, so check text, not len(tokens), to avoid lone-EOS rows.
        if not text or not text.strip():
            return []

        tokenized = self.tokenizer(text, return_tensors = "pt", add_special_tokens = False)
        tokens = tokenized["input_ids"]

        if hasattr(tokens, "__len__") and len(tokens) > 0:
            if hasattr(tokens[0], "__len__"):
                tokens = tokens[0]
        elif isinstance(tokens, int):
            tokens = list(range(tokens))

        return self._chunk_tokens(text, tokens, chunk_size, stride, return_tokenized)

    def _chunk_tokens(self, text, tokens, chunk_size, stride, return_tokenized):
        # Tokenized rows are never re-tokenized, so BOS is added here and takes a chunk_size slot.
        bos = self._bos_prefix() if return_tokenized and chunk_size > 2 else []
        bos_id = bos[0] if bos else None
        if bos:
            chunk_size -= 1
            stride = min(stride, chunk_size - 1)

        # A literal leading BOS is re-added below; keeping it would spend a second slot.
        if bos and len(tokens) and int(tokens[0]) == bos_id:
            tokens = tokens[1:]

        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        eos_token = getattr(self.tokenizer, "eos_token", None) or ""
        has_eos = eos_token_id is not None if return_tokenized else bool(eos_token)
        # The final EOS counts toward chunk_size; chunk_size 1 cannot hold a token plus EOS.
        reserve_eos = has_eos and chunk_size > 1
        num_tokens = len(tokens) + int(reserve_eos)

        if num_tokens <= chunk_size:
            if return_tokenized:
                tokens = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
                if eos_token_id is not None:
                    tokens.append(eos_token_id)
                if tokens[:1] != bos:
                    tokens = bos + tokens

                attention_mask = [1] * len(tokens)
                return [{"input_ids": tokens, "attention_mask": attention_mask}]
            else:
                return [text + eos_token]

        def cut(idx, step = -1):
            # Text chunks: move a cut inside a multi-token character (U+FFFD on both sides) to its edge, at most 3 tokens.
            if return_tokenized:
                return idx
            decode = self.tokenizer.decode
            for at in range(idx, idx + 4 * step, step):
                if not 0 < at < len(tokens):
                    return at
                lo = max(0, at - 4)
                try:
                    left, right = decode(tokens[lo:at]), decode(tokens[at : at + 4])
                    # Literal U+FFFD in the corpus decodes the same split or joined.
                    if not (left.endswith("\ufffd") and right.startswith("\ufffd")) or (
                        left + right == decode(tokens[lo : at + 4])
                    ):
                        return at
                except UnicodeDecodeError:  # errors="strict" tokenizers: keep the plain cut.
                    return at
            return idx

        bounds = []
        start_idx = 0
        while True:
            end_idx = min(start_idx + chunk_size, num_tokens)
            end_idx = max(cut(end_idx), start_idx + 1)
            bounds.append([start_idx, end_idx])
            if end_idx == num_tokens:
                break
            next_idx = cut(end_idx - stride)
            if next_idx <= start_idx:
                next_idx = min(cut(end_idx - stride, 1), end_idx)
            start_idx = next_idx if next_idx > start_idx else end_idx

        # Stride 0 with an exact multiple leaves a lone-EOS chunk; end a full window at EOS so EOS keeps context and no token loses its label.
        if reserve_eos and len(bounds) > 1 and bounds[-1][0] == len(tokens):
            # Forward keeps the window within chunk_size.
            first = cut(num_tokens - chunk_size, 1)
            bounds[-1][0] = first if first < len(tokens) else num_tokens - chunk_size

        chunks = []
        for i, (start_idx, end_idx) in enumerate(bounds):
            chunk_tokens = tokens[start_idx:end_idx]
            # EOS only at the true end: a full chunk mid-stride continues in the next chunk.
            is_last = i == len(bounds) - 1

            if return_tokenized:
                chunk_tokens_list = (
                    chunk_tokens.tolist() if hasattr(chunk_tokens, "tolist") else list(chunk_tokens)
                )
                if is_last and eos_token_id is not None:
                    chunk_tokens_list.append(eos_token_id)
                if chunk_tokens_list[:1] != bos:
                    chunk_tokens_list = bos + chunk_tokens_list

                attention_mask = [1] * len(chunk_tokens_list)

                chunks.append({"input_ids": chunk_tokens_list, "attention_mask": attention_mask})
            else:
                # Literal special tokens are corpus text; clean-up would rewrite spacing (Llama 3 enables it).
                decode_kwargs = {"skip_special_tokens": False}
                if getattr(self.tokenizer, "clean_up_tokenization_spaces", False):
                    decode_kwargs["clean_up_tokenization_spaces"] = False
                chunk_text = self.tokenizer.decode(chunk_tokens, **decode_kwargs)
                if is_last:
                    chunk_text += eos_token

                chunks.append(chunk_text)

        return chunks

    def _read_file_by_format(self, file_path, file_format):
        """Read file content based on detected format."""
        if file_format == "plain_text" or file_format == "markdown":
            # utf-8-sig strips the BOM Windows tools prepend; otherwise identical to utf-8.
            with open(file_path, "r", encoding = "utf-8-sig") as f:
                return f.read()
        return "\n\n".join(self._read_records(file_path, file_format))

    def _read_records(self, file_path, file_format):
        with open(file_path, "r", encoding = "utf-8-sig") as f:
            if file_format == "json_lines":
                if Path(file_path).suffix.lower() == ".json":
                    # A .json file is one JSON document, not JSON lines, so per-line parsing would drop the whole file.
                    try:
                        parsed = json.load(f)
                        records = parsed if isinstance(parsed, list) else [parsed]
                    except json.JSONDecodeError:
                        # Some files carry JSON Lines under a .json name.
                        f.seek(0)
                        records = self._iter_json_lines(f)
                else:
                    # Stream .jsonl so large files are never held in memory.
                    records = self._iter_json_lines(f)
                lines = []
                for data in records:
                    text = self._extract_text_from_json(data)
                    if text:
                        lines.append(text)
                return lines
            elif file_format == "csv_text_column":
                # Default 128 KB cell limit rejects whole documents; sys.maxsize overflows a C long on Windows.
                with _CSV_FIELD_LIMIT_LOCK:
                    previous_limit = csv.field_size_limit(2**31 - 1)
                    try:
                        reader = csv.DictReader(f)
                        texts = []
                        for row in reader:
                            text = self._extract_text_from_csv_row(row)
                            if text:
                                texts.append(text)
                    finally:
                        csv.field_size_limit(previous_limit)
                return texts
        return []

    _TEXT_FIELDS = ("text", "content", "message", "body", "description", "prompt")
    _TEXT_COLUMNS = _TEXT_FIELDS

    def _iter_json_lines(self, handle):
        """Yield one parsed JSON value per line, skipping blank and malformed lines."""
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

    def _extract_text_from_json(self, data):
        """Extract text from JSON object using common field names."""
        # Skip non-dict lines: `field in data` would be a substring test, and `data[field]` raises.
        if not isinstance(data, dict):
            return ""
        for field in self._TEXT_FIELDS:
            if field in data and isinstance(data[field], str) and data[field]:
                return data[field]
        return ""

    def _extract_text_from_csv_row(self, row):
        """Extract text from CSV row using common column names."""
        for column in self._TEXT_COLUMNS:
            if column in row and row[column]:
                return row[column]
        return ""


def _iter_column(dataset, column):
    """Yield one column value at a time.

    `dataset[column]` copies the whole column into Python objects, which for token
    ids dominates validate_dataset's peak memory on datasets<4 (4.x returns a lazy
    Column). Dataset.iter() streams Arrow batches instead; anything without it
    (DataFrames, dicts, custom __getitem__) falls back to plain indexing.
    """
    batched = getattr(dataset, "iter", None)
    if callable(batched):
        for batch in batched(batch_size = 256):
            yield from batch[column]
    else:
        yield from dataset[column]


class _TextCharTable(dict):
    """str.translate table for clean_text, filled in the first time each character is seen."""

    # Drop only invisible characters; other format chars (ZWJ, emoji tags) are text, and Cn may be newer Unicode.
    _DROP_CATEGORIES = frozenset(("Cc", "Co", "Cs"))
    _JUNK_CHARS = frozenset(
        chr(codepoint)
        for first, last in (
            (0x00AD, 0x00AD),  # soft hyphen
            (0x061C, 0x061C),  # Arabic letter mark
            (0x200B, 0x200B),  # zero-width space
            (0x200E, 0x200F),  # left-to-right and right-to-left marks
            (0x202A, 0x202E),  # bidi embeddings and overrides
            (0x2060, 0x2060),  # word joiner
            (0x2066, 0x206F),  # bidi isolates and deprecated format controls
            (0xFEFF, 0xFEFF),  # byte order mark
            (0xFFF9, 0xFFFB),  # interlinear annotation
            (0xFFFD, 0xFFFD),  # replacement character left by a bad decode
            (0xE0001, 0xE0001),  # deprecated language tag
        )
        for codepoint in range(first, last + 1)
    )

    def __missing__(self, codepoint):
        char = chr(codepoint)
        if char == "\n":
            keep = True
        elif (
            char in self._JUNK_CHARS
            or 0xFDD0 <= codepoint <= 0xFDEF
            or (codepoint & 0xFFFE) == 0xFFFE
        ):
            keep = False
        else:
            keep = unicodedata.category(char) not in self._DROP_CATEGORIES
        self[codepoint] = codepoint if keep else None
        return self[codepoint]

    def __reduce__(self):
        # Pickle empty: the MLX path pickles TextPreprocessor by value, and datasets would hash the cache.
        return type(self), ()


class TextPreprocessor:
    _WHITESPACE_PATTERN = re.compile(r"[^\S\n]+")
    _TEXT_CHARS = _TextCharTable()
    _MULTIPLE_SPACES_PATTERN = re.compile(r"[ ]{2,}")
    _NEWLINE_SPACES_PATTERN = re.compile(r" *\n *")
    _MULTIPLE_NEWLINES_PATTERN = re.compile(r"\n\n\n+")
    # A fence fills its line (an inline ```span``` is none); info string = backtick-free, word 1 = language.
    _STRUCTURE_PATTERN = re.compile(
        r"^([^\S\n]*)(```+)[^\S\n]*([^\s`]*)([^\n]*)$|^(#{1,3}) (.+)$",
        re.MULTILINE,
    )
    _HEADING_TAGS = {1: "chapter", 2: "section", 3: "subsection"}

    def clean_text(self, text):
        """Remove unwanted characters, normalize whitespace"""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = self._WHITESPACE_PATTERN.sub(" ", text)
        text = text.translate(self._TEXT_CHARS)
        text = self._MULTIPLE_SPACES_PATTERN.sub(" ", text)
        text = self._NEWLINE_SPACES_PATTERN.sub("\n", text)
        text = self._MULTIPLE_NEWLINES_PATTERN.sub("\n\n", text)
        return text.strip()

    def extract_sections(self, text, patterns):
        """Extract specific sections (e.g., code blocks, quotes)"""
        sections = []
        for pattern in patterns:
            # Patterns are user-provided, so just use re.findall with compiled flags rather than a compile cache.
            matches = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
            sections.extend(matches)
        return sections

    def add_structure_tokens(self, text):
        """Add special tokens for structure (chapters, sections)"""

        found = [(m.start(), m.end(), *m.groups()) for m in self._STRUCTURE_PATTERN.finditer(text)]
        # Closers (CommonMark): >= as many backticks, no info string; a stack keeps it linear.
        stop = [None] * len(found)
        stack = []
        for k in range(len(found) - 1, -1, -1):
            _, end, _, ticks, word, rest, _, _ = found[k]
            if ticks is None or ("`" in rest if word else rest):
                continue
            n = len(ticks)
            while stack and stack[-1][0] < n:
                stack.pop()
            if stack and end < len(text):
                stop[k] = stack[-1][1]
            stack.append((n, k))
        out, last, k = [], 0, 0
        while k < len(found):
            start, end, indent, _, word, _, hashes, title = found[k]
            j = stop[k]
            if hashes is not None:
                name = self._HEADING_TAGS[len(hashes)]
                out += (text[last:start], f"<|{name}|>{title}<|/{name}|>")
                last = end
            elif j is not None and not found[j][4]:
                body = text[end + 1 : found[j][0] - 1]
                out += (text[last:start], f"{indent}<|code|{word}|>{body}<|/code|>")
                last, k = found[j][1], j
            k += 1
        out.append(text[last:])
        return "".join(out)

    def validate_dataset(
        self,
        dataset,
        tokenizer = None,
    ):
        """Checks min/max sequence lengths, encoding issues, repeated content and empty chunks."""
        stats = {
            "total_samples": 0,
            "empty_samples": 0,
            "min_length": float("inf"),
            "max_length": 0,
            "avg_length": 0,
            "repeated_content": 0,
            "encoding_issues": 0,
            "warnings": [],
        }

        # None means a mapping-like (DataFrame, dict), which this method accepts.
        column_names = getattr(dataset, "column_names", None)
        if column_names is None or "text" in column_names:
            texts = _iter_column(dataset, "text")

        elif "input_ids" in column_names:
            if tokenizer is None:
                raise ValueError(
                    "Dataset has 'input_ids' but no 'text' column; "
                    "pass `tokenizer=` to validate_dataset() to decode it for validation."
                )
            # Generator, not a list: decoded text is consumed once by the loop below.
            texts = (
                tokenizer.decode(ids, skip_special_tokens = True)
                for ids in _iter_column(dataset, "input_ids")
            )

        else:
            raise ValueError("Dataset must have either 'text' or 'input_ids' column")

        text_lengths = []
        seen_texts = set()

        for i, text in enumerate(texts):
            stats["total_samples"] += 1
            if not text or len(text.strip()) == 0:
                stats["empty_samples"] += 1
                continue

            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                stats["encoding_issues"] += 1

            length = len(text)
            text_lengths.append(length)
            stats["min_length"] = min(stats["min_length"], length)
            stats["max_length"] = max(stats["max_length"], length)

            text_hash = hash(text.strip())
            if text_hash in seen_texts:
                stats["repeated_content"] += 1
            else:
                seen_texts.add(text_hash)

        if text_lengths:
            stats["avg_length"] = sum(text_lengths) / len(text_lengths)

        # min_length keeps its float("inf") seed when no sample had content; report 0 like max_length and avg_length.
        if stats["min_length"] == float("inf"):
            stats["min_length"] = 0

        if stats["empty_samples"] > 0:
            stats["warnings"].append(f"Found {stats['empty_samples']} empty samples")

        if stats["repeated_content"] > 0:
            stats["warnings"].append(f"Found {stats['repeated_content']} repeated samples")

        if stats["encoding_issues"] > 0:
            stats["warnings"].append(f"Found {stats['encoding_issues']} encoding issues")

        # Guard on text_lengths, not min_length: with nothing measured min_length is 0, which must not warn as very short.
        if text_lengths and stats["min_length"] < 10:
            stats["warnings"].append("Some samples are very short (< 10 characters)")

        return stats
