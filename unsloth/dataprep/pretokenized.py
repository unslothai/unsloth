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

"""Train from a pretokenized token file instead of a text dataset.

The input is a flat binary file of token ids (`tokens.bin`, uint32 or uint16,
native byte order, no header) plus a `document_offsets.npy` index with
`num_documents + 1` monotonically non-decreasing entries: document `i` is
`tokens[offsets[i] : offsets[i + 1]]`.

`load_pretokenized_dataset` streams those documents into an on-disk Arrow file
(one sequential copy, no tokenizer, bounded host memory) and returns a
memory-mapped `datasets.Dataset` with a single `input_ids` column. That is the
same shape as a dataset tokenized with `Dataset.map`, so SFTTrainer skips its
tokenization pass and the usual truncation, `packing = True` and padding-free
paths run unchanged; their own caches also land on disk next to the Arrow file.
"""

import hashlib
import json
import os
import tempfile

__all__ = [
    "load_pretokenized_dataset",
]

# Bump when the on-disk layout or row semantics change so stale caches are not reused.
_FORMAT_VERSION = 1
_SUPPORTED_DTYPES = {"uint16": 2, "uint32": 4}
# Tokens per Arrow record batch. 16M int32 tokens = 64 MB per read buffer.
_DEFAULT_CHUNK_TOKENS = 1 << 24
# Arrow `list<int32>` offsets are int32, so one record batch (and one document) must stay below this.
_MAX_BATCH_TOKENS = (1 << 31) - 1


def _normalize_dtype(dtype):
    import numpy as np

    if dtype is None:
        return None
    name = np.dtype(dtype).name
    if name not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsloth: pretokenized `dtype` must be uint16 or uint32, got {dtype!r}.")
    return name


def _load_offsets(offsets_path):
    import numpy as np

    offsets = np.load(offsets_path, mmap_mode = "r", allow_pickle = False)
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError(
            f"Unsloth: `{offsets_path}` must be a 1-D array of num_documents + 1 offsets, got shape {offsets.shape}."
        )
    if offsets.dtype.kind not in "iu":
        raise ValueError(
            f"Unsloth: `{offsets_path}` must hold integers, got dtype {offsets.dtype}."
        )
    offsets = np.asarray(offsets, dtype = np.int64)
    if offsets[0] < 0:
        raise ValueError(
            f"Unsloth: `{offsets_path}` starts at a negative offset {int(offsets[0])}."
        )
    if offsets.shape[0] > 1 and bool((np.diff(offsets) < 0).any()):
        bad = int(np.argmax(np.diff(offsets) < 0))
        raise ValueError(
            f"Unsloth: `{offsets_path}` must be non-decreasing, but offsets[{bad}] = {int(offsets[bad])} > "
            f"offsets[{bad + 1}] = {int(offsets[bad + 1])}."
        )
    return offsets


def _resolve_dtype(tokens_path, file_size, offsets, dtype):
    end = int(offsets[-1])
    if dtype is None:
        if end == 0:
            dtype = "uint32"
        elif file_size % end == 0 and file_size // end in (2, 4):
            dtype = "uint16" if file_size // end == 2 else "uint32"
        else:
            raise ValueError(
                f"Unsloth: cannot infer the token dtype of `{tokens_path}`: it has {file_size} bytes but the offsets "
                f"end at token {end}. Pass dtype = 'uint16' or 'uint32'."
            )
    itemsize = _SUPPORTED_DTYPES[dtype]
    if file_size % itemsize != 0:
        raise ValueError(
            f"Unsloth: `{tokens_path}` has {file_size} bytes, not a multiple of {dtype}'s {itemsize}."
        )
    num_tokens = file_size // itemsize
    if end != num_tokens:
        raise ValueError(
            f"Unsloth: the last offset ({end}) must equal the number of {dtype} tokens in `{tokens_path}` "
            f"({num_tokens}). Document i is tokens[offsets[i]:offsets[i + 1]], so the offsets need "
            f"num_documents + 1 entries ending at the total token count."
        )
    return dtype


def _cache_key(tokens_path, offsets_path, dtype, skip_empty_documents):
    parts = {"version": _FORMAT_VERSION, "dtype": dtype, "skip_empty": bool(skip_empty_documents)}
    for name, path in (("tokens", tokens_path), ("offsets", offsets_path)):
        stat = os.stat(path)
        parts[name] = [os.path.realpath(path), stat.st_size, stat.st_mtime_ns]
    return hashlib.sha256(json.dumps(parts, sort_keys = True).encode()).hexdigest()[:32]


def _default_cache_dir():
    try:
        from datasets import config as datasets_config
        root = str(datasets_config.HF_DATASETS_CACHE)
    except Exception:
        root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "datasets")
    return os.path.join(root, "unsloth_pretokenized")


def _iter_batches(offsets, chunk_tokens):
    """Yield (first_doc, last_doc_exclusive) ranges of at most `chunk_tokens` tokens (one document minimum)."""
    num_documents = offsets.shape[0] - 1
    start = 0
    while start < num_documents:
        limit = offsets[start] + chunk_tokens
        # Largest stop with offsets[stop] <= limit; always take at least one document.
        stop = int(offsets.searchsorted(limit, side = "right")) - 1
        stop = min(max(stop, start + 1), num_documents)
        yield start, stop
        start = stop


def _write_arrow(tokens_path, offsets, dtype, out_path, skip_empty_documents, chunk_tokens):
    import numpy as np
    import pyarrow as pa
    from datasets.arrow_writer import ArrowWriter

    lengths = np.diff(offsets)
    longest = int(lengths.max()) if lengths.shape[0] else 0
    if longest > _MAX_BATCH_TOKENS:
        raise ValueError(
            f"Unsloth: a document has {longest} tokens; at most {_MAX_BATCH_TOKENS} are supported."
        )
    chunk_tokens = max(1, min(int(chunk_tokens), _MAX_BATCH_TOKENS))
    np_dtype = np.dtype(dtype)
    itemsize = np_dtype.itemsize
    schema = pa.schema([pa.field("input_ids", pa.list_(pa.int32()))])

    num_rows = 0
    writer = ArrowWriter(schema = schema, path = out_path)
    try:
        with open(tokens_path, "rb", buffering = 0) as handle:
            for first, stop in _iter_batches(offsets, chunk_tokens):
                doc_offsets = offsets[first : stop + 1]
                begin, end = int(doc_offsets[0]), int(doc_offsets[-1])
                # Plain reads into a fresh buffer instead of np.memmap: mapped pages would stay
                # resident (and count as RSS) for the whole conversion.
                values = np.empty(end - begin, dtype = np_dtype)
                if end > begin:
                    handle.seek(begin * itemsize)
                    view = memoryview(values).cast("B")
                    read = 0
                    while read < view.nbytes:
                        got = handle.readinto(view[read:])
                        if not got:
                            raise ValueError(
                                f"Unsloth: `{tokens_path}` ended early while reading token {begin}."
                            )
                        read += got
                if np_dtype == np.uint32:
                    values = values.view(np.int32)
                    if values.shape[0] and int(values.min()) < 0:
                        raise ValueError(
                            "Unsloth: token ids must be below 2**31 to be stored as int32 input_ids."
                        )
                else:
                    values = values.astype(np.int32)
                row_offsets = (doc_offsets - begin).astype(np.int32)
                if skip_empty_documents:
                    row_lengths = np.diff(row_offsets)
                    if bool((row_lengths == 0).any()):
                        row_offsets = np.concatenate(
                            [row_offsets[:1], row_offsets[1:][row_lengths != 0]]
                        )
                if row_offsets.shape[0] <= 1:
                    continue
                column = pa.ListArray.from_arrays(pa.array(row_offsets), pa.array(values))
                writer.write_table(pa.Table.from_arrays([column], schema = schema))
                num_rows += row_offsets.shape[0] - 1
        if num_rows == 0:
            # An empty Arrow stream still needs its schema so `Dataset.from_file` can open it.
            writer.write_table(schema.empty_table())
        writer.finalize()
    finally:
        writer.close()
    return num_rows


def load_pretokenized_dataset(
    tokens_path,
    offsets_path = None,
    dtype = None,
    cache_dir = None,
    skip_empty_documents = True,
    chunk_tokens = _DEFAULT_CHUNK_TOKENS,
):
    """Load a pretokenized `tokens.bin` + `document_offsets.npy` pair as a `datasets.Dataset`.

    Args:
        tokens_path: flat binary file of uint32 or uint16 token ids (native byte order, no header).
        offsets_path: `.npy` file with num_documents + 1 non-decreasing integer offsets ending at the
            total token count. Defaults to `document_offsets.npy` next to `tokens_path`.
        dtype: "uint32" or "uint16". `None` infers it from the file size and the last offset.
        cache_dir: where the converted Arrow file is kept. Defaults to the Hugging Face datasets
            cache. The conversion is reused while both input files keep their size and mtime.
        skip_empty_documents: drop zero-length documents, which hold no training signal.
        chunk_tokens: tokens read per Arrow record batch; bounds the conversion's host memory.

    Returns:
        A memory-mapped `datasets.Dataset` with one `input_ids` column (int32), one row per
        document. Pass it to `SFTTrainer(train_dataset = ...)` with `packing = True` or `False`;
        documents are used as is, so include any BOS / EOS tokens in the file.
    """
    from datasets import Dataset

    tokens_path = os.fspath(tokens_path)
    if offsets_path is None:
        offsets_path = os.path.join(
            os.path.dirname(os.path.abspath(tokens_path)), "document_offsets.npy"
        )
    offsets_path = os.fspath(offsets_path)
    for path in (tokens_path, offsets_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unsloth: pretokenized file `{path}` does not exist.")

    offsets = _load_offsets(offsets_path)
    dtype = _resolve_dtype(
        tokens_path, os.path.getsize(tokens_path), offsets, _normalize_dtype(dtype)
    )

    cache_dir = os.path.abspath(
        os.fspath(cache_dir) if cache_dir is not None else _default_cache_dir()
    )
    key = _cache_key(tokens_path, offsets_path, dtype, skip_empty_documents)
    out_dir = os.path.join(cache_dir, key)
    out_path = os.path.join(out_dir, "input_ids.arrow")
    if not os.path.isfile(out_path):
        os.makedirs(out_dir, exist_ok = True)
        # Write to a temporary name and rename, so an interrupted or concurrent conversion never
        # leaves a truncated file that a later call would trust.
        fd, tmp_path = tempfile.mkstemp(prefix = "input_ids.", suffix = ".arrow.tmp", dir = out_dir)
        os.close(fd)
        try:
            _write_arrow(tokens_path, offsets, dtype, tmp_path, skip_empty_documents, chunk_tokens)
            try:
                os.replace(tmp_path, out_path)
            except PermissionError:
                # Windows refuses to replace a file another process has mapped: a concurrent
                # conversion of the same inputs already finished, so keep its file.
                if not os.path.isfile(out_path):
                    raise
                os.remove(tmp_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    return Dataset.from_file(out_path)
