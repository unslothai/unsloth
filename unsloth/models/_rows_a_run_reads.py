# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A max_steps run prepares only the rows it reads. All else asked of the dataset gives what preparing every row gives."""

import contextlib
import copy
import functools
import hashlib
import inspect
import io
import itertools
import logging
import operator
import os
import random
import sys
import threading
import unicodedata
import warnings
import weakref

import numpy as np
import torch
from datasets import Dataset
from tokenizers.pre_tokenizers import ByteLevel

__all__ = ["prepare_rows_on_request", "mask_rows_on_request"]

_VERSION = 4
_LARGEST_SHARE = 5
_MOST_ROWS = 10_000
# The next run of the script loses about 2 s: every row was on the disk. So the first one has to gain more.
_FEWEST_ROWS_SAVED = 15_000
_FIRST_ROWS = 128
_ROWS_TO_LOOK_AT = 1024
_TOKENS_TO_SPARE = 8
_LETTERS_AROUND = 48
_SPACES = 'Replace(pattern=String(" "), content="\u2581")'
# These make no text of ASCII letters longer, but for one space.
_NORMALIZERS = (
    "NFC()",
    "NFKC()",
    _SPACES,
    f'Sequence(normalizers=[Prepend(prepend="\u2581"), {_SPACES}])',
)
_SPACES_IN_BYTES = "\u0120\u010a\u0109\u010d"  # as a byte level vocabulary writes them
_SPACES_IN_TOKENS = {*_SPACES_IN_BYTES, *"\u2581 \n\t\r"}
_ROWS_IN_MEMORY = 500  # preparing more takes longer than finding them in the datasets cache
_BYTES_TO_COUNT = 40_000_000  # about 5 s on two cores, once
_DATA_METHODS = (
    "_prepare_dataset",
    "get_train_dataloader",
    "_get_dataloader",
    "_get_train_sampler",
    "_remove_unused_columns",
    "get_batch_samples",
)
_OUR_MODULES = ("transformers", "trl", "unsloth", "unsloth_zoo", "UnslothSFTTrainer")
# Of a Dataset in datasets 3.4 to 5.2. One with others is not taken apart.
_DATASET_FIELDS = {
    "_data",
    "_indices",
    "_info",
    "_split",
    "_format_type",
    "_format_kwargs",
    "_format_columns",
    "_output_all_columns",
    "_fingerprint",
}
# What preparing and masking read of a trainer, besides its plain values and its model.
_SETTINGS = (
    "args",
    "processing_class",
    "_tokenizer",
    "data_collator",
    "label_names",
    "chat_template",
)


def _switched_off():
    if os.environ.get("UNSLOTH_PREPARE_ALL_ROWS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    return any(
        os.environ.get(name, "0").strip().lower() not in ("", "0", "auto")
        for name in ("UNSLOTH_TOKEN_BALANCE", "UNSLOTH_TOKEN_BUDGET")
    )


def _one_process():
    if int(os.environ.get("WORLD_SIZE") or 1) > 1:
        return False
    distributed = torch.distributed
    return not (
        distributed.is_available()
        and distributed.is_initialized()
        and distributed.get_world_size() > 1
    )


def _rows_of_run(
    args,
    n_rows,
    batch_size = None,
):
    steps = getattr(args, "max_steps", None) or 0
    if steps <= 0:
        return None
    batches = steps * max(getattr(args, "gradient_accumulation_steps", 1) or 1, 1) + 2
    rows = batches * (batch_size or args.train_batch_size)
    if rows > _MOST_ROWS or n_rows < _FEWEST_ROWS_SAVED + rows * _LARGEST_SHARE:
        return None
    return rows


def _plain_text(dataset, args):
    field = getattr(args, "dataset_text_field", None) or "text"
    columns = dataset.column_names
    if (
        type(dataset) is not Dataset
        or set(vars(dataset)) - {"_indexes"} != _DATASET_FIELDS
        or dataset._format_type is not None
        or dataset._format_columns is not None
    ):
        return False
    if (
        field not in columns
        or {"input_ids", "labels"} & set(columns)
        or {"prompt", "completion"} <= set(columns)
    ):
        return False
    if getattr(dataset.features[field], "dtype", None) not in ("string", "large_string"):
        return False
    return not dataset.data.column(field).null_count


def _reads_plain_rows(trainer, args):
    if getattr(args, "packing", False) or getattr(args, "assistant_only_loss", False):
        return False
    # A spawned worker cannot prepare rows.
    if getattr(args, "group_by_length", False) or getattr(args, "dataloader_num_workers", 0):
        return False
    if getattr(args, "train_sampling_strategy", "random") not in (None, "random", "sequential"):
        return False
    if type(trainer).__name__ not in ("UnslothSFTTrainer", "_UnslothSFTTrainer"):
        return False
    for name in _DATA_METHODS:
        # Unsloth's own wrappers of the first two are on the trainer.
        if name in vars(trainer) and name not in ("_prepare_dataset", "get_train_dataloader"):
            return False
        method = getattr(type(trainer), name, None)
        if method and (method.__module__ or "").split(".")[0] not in _OUR_MODULES:
            return False
    return True


@contextlib.contextmanager
def _quiet():
    import datasets

    bars = not datasets.are_progress_bars_disabled()
    level = logging.root.manager.disable
    if bars:
        datasets.disable_progress_bars()
    logging.disable(max(level, logging.WARNING))
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(level)
        if bars:
            datasets.enable_progress_bars()


def _own_tokenizer(tokenizer):
    own = copy.copy(tokenizer)
    if isinstance(getattr(own, "_special_tokens_map", None), dict):
        own._special_tokens_map = dict(own._special_tokens_map)
    inner = vars(own).get("tokenizer")
    if inner is not None:
        own.tokenizer = _own_tokenizer(inner)
    else:
        own._tokenizer = _own_backend(tokenizer._tokenizer)
    return own


def _own_backend(backend):
    from tokenizers import Tokenizer

    # The vocabulary is shared: copying it takes seconds.
    own = Tokenizer(backend.model)
    for name in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        if getattr(backend, name) is not None:
            setattr(own, name, getattr(backend, name))
    own.encode_special_tokens = backend.encode_special_tokens
    added = backend.get_added_tokens_decoder()
    own.add_tokens([added[i] for i in sorted(added)])
    if repr(own.get_added_tokens_decoder()) != repr(added):
        return copy.deepcopy(backend)
    return own


def _masking_code():
    import unsloth_zoo.dataset_utils as zoo

    names = {getattr(value, "__module__", None) for value in vars(zoo).values()}
    names = sorted(n for n in names if isinstance(n, str) and n.startswith("unsloth_zoo."))
    code = []
    for name in names:
        with open(sys.modules[name].__file__, "rb") as file:
            code.append((name, hashlib.sha256(file.read()).hexdigest()))
    return code, sorted(item for item in os.environ.items() if item[0].startswith("UNSLOTH_TRAIN_"))


def _like(thing):
    return type(type(thing).__name__, (), {"__module__": type(thing).__module__})()


def _facts_of(model):
    from unsloth_zoo.dataset_utils import _model_forward_parameter_names

    if model is None:
        return None

    def forward():
        pass

    names = sorted(_model_forward_parameter_names(model))
    forward.__signature__ = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY) for name in names]
    )
    facts = _like(model)
    facts.forward = forward
    facts.model = _like(getattr(model, "model", None))
    facts.generation_config = copy.deepcopy(getattr(model, "generation_config", None))
    return facts


def _as_it_is_now(trainer):
    """Its settings only: rows that the user keeps must not keep the model on the GPU."""
    own = object.__new__(type(trainer))
    for name, value in vars(trainer).items():
        if name in _SETTINGS or isinstance(value, (bool, int, float, str)):
            own.__dict__[name] = value
    if "args" in own.__dict__:
        own.args = copy.copy(own.args)
    model = getattr(trainer, "model", None)
    own._unsloth_model_ref = own.model = _facts_of(
        getattr(trainer, "_unsloth_model_ref", None) if model is None else model
    )
    if isinstance(getattr(own.__dict__.get("data_collator"), "model", None), torch.nn.Module):
        own.data_collator = copy.copy(own.data_collator)
        own.data_collator.model = own.model
    return own


def _copy_of(own):
    again = copy.copy(own)
    if "args" in again.__dict__:
        again.args = copy.copy(again.args)
    return again


class _OnlyNow(Dataset):
    def map(self, *args, **kwargs):
        from datasets.fingerprint import generate_random_fingerprint

        kwargs.pop("cache_file_name", None)
        kwargs.update(keep_in_memory = True, new_fingerprint = generate_random_fingerprint())
        return super().map(*args, **kwargs)


def _only_now(rows):
    if len(rows) > _ROWS_IN_MEMORY:
        return rows
    own = copy.copy(rows)
    own.__class__ = _OnlyNow
    return own


class _Preparation:
    def __init__(self, prepare, trainer, dataset, tokenizer, args):
        self.prepare = prepare
        self.trainer = _as_it_is_now(trainer)
        self.args = copy.copy(args)
        self.source = copy.copy(dataset)
        self.tokenizer = _own_tokenizer(tokenizer)
        self.masker = self.mask_all = self.columns = self.asked = self.answer = self.short = (
            self.room
        ) = None
        self.run = self.kept = self.lengths = None
        self.names = {}
        self.lock = threading.RLock()

    def masked(
        self,
        masker,
        mask_all,
        question,
        answer,
        asked = (),
        columns = None,
    ):
        own = copy.copy(self)
        own.masker, own.mask_all, own.columns = masker, mask_all, columns
        own.answer, own.asked = answer, (question, answer, *asked)
        # One letter could also be the start of the next question.
        own.short = not question[:1].isalnum()
        # After an empty answer all of the next question's marker has to be seen.
        own.room = _LETTERS_AROUND + len(question)
        own.run = own.kept = own.lengths = None
        return own

    def _prepared(self, dataset, **changes):
        args = copy.copy(self.args)
        for name, value in changes.items():
            setattr(args, name, value)
        return self.prepare(
            _copy_of(self.trainer), dataset, self.tokenizer, args, False, None, "train"
        )

    def some(self, indices):
        indices = [int(i) for i in indices]
        with _quiet():
            # The first row decides how every row is prepared.
            rows = self._prepared(_only_now(self.source.select([0, *indices])), dataset_num_proc = 1)
            if len(rows) != len(indices) + 1:
                raise RuntimeError("Unsloth: a text dataset lost rows while it was prepared")
            rows = rows.select(range(1, len(rows)))
            if self.masker is None:
                return rows, np.zeros(len(rows), bool)
            rows = _only_now(rows).map(self.masker, batched = True)
        empty = [all(label == -100 for label in row) for row in rows["labels"]]
        return rows.select_columns(self.columns or rows.column_names), np.array(empty, bool)

    def all(self):
        rows = self._prepared(self.source)
        return rows if self.mask_all is None else self.mask_all(rows)

    def _kept_on_disk(self, texts, find, *reads):
        """What `find` tells of each text. The next run of the same script finds it in the datasets cache."""
        from datasets.fingerprint import Hasher

        if "tokenizer" not in self.names:  # hashing a large vocabulary takes up to a second
            self.names["tokenizer"] = Hasher.hash(find.tokenizer)
        reads = (type(find).__name__, _VERSION, self.names["tokenizer"], find.field, *reads)
        search = functools.partial(
            texts.map,
            find,
            batched = True,
            batch_size = 10_000,
            remove_columns = texts.column_names,
            new_fingerprint = Hasher.hash(reads),
        )
        with _quiet():
            try:
                return search()
            except OSError:  # a cache folder that is full or cannot be written
                return search(keep_in_memory = True, load_from_cache_file = False)

    def _limit(self):
        return getattr(self.args, "max_length", None) or getattr(self.args, "max_seq_length", None)

    def _normalizer(self):
        """The tokenizer's, and if it is one that makes no text longer."""
        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        normalizer = tokenizer._tokenizer.normalizer
        return normalizer, normalizer is None or repr(normalizer) in _NORMALIZERS

    def longest_row(self):
        """Never fewer tokens than the longest row has. None if nothing limits them."""
        import pyarrow.compute as pc

        limit = self._limit()
        normalizer, known = self._normalizer()
        if not known:
            return limit
        field = getattr(self.args, "dataset_text_field", None) or "text"
        sizes = pc.binary_length(self.source.data.column(field)).to_numpy()
        if self.source._indices is not None:
            sizes = sizes[self.source._indices.column(0).to_numpy()]
        order = np.argsort(-sizes, kind = "stable")
        longest = max(map(len, self.some(order[:4])[0]["input_ids"]))
        if limit and longest >= limit:
            return longest
        count = _TokenCounts(self)
        texts = self.source.select_columns([field])
        first = order[:_FIRST_ROWS]
        found = self._kept_on_disk(texts.select(first), count, texts._fingerprint, first.tolist())
        longest = max(longest, *found["tokens"])
        if limit and longest >= limit:
            return limit
        if repr(normalizer) in ("NFC()", "NFKC()"):
            # These can make letters that are not ASCII longer.
            normal = functools.partial(unicodedata.normalize, repr(normalizer)[:-2])
            every = (text for rows in texts.iter(10_000) for text in rows[field])
            sizes = [len(t if t.isascii() else normal(t).encode()) for t in every]
            sizes = np.array(sizes, np.int64)
            order = np.argsort(-sizes, kind = "stable")
        # No text has more tokens than bytes: only these can be longer rows.
        more = int((sizes + _TOKENS_TO_SPARE > longest).sum())
        if sizes[order[:more]].sum(dtype = np.int64) > _BYTES_TO_COUNT:
            most = int(sizes[order[0]]) + _TOKENS_TO_SPARE
            return min(most, limit or most)
        if not more:
            return longest
        longer = order[:more]
        found = self._kept_on_disk(texts.select(longer), count, texts._fingerprint, longer.tolist())
        tokens = found.data.column("tokens").to_numpy()
        order, tokens = longer[np.argsort(-tokens, kind = "stable")], -np.sort(-tokens)
        rows = self.some(order[:_FIRST_ROWS])[0]
        longest = max(longest, *map(len, rows["input_ids"]))
        # Preparing a row can add tokens, such as the one that ends it, to some of the rows only.
        most = int(tokens[_FIRST_ROWS : _FIRST_ROWS + 1].max(initial = 0)) + _TOKENS_TO_SPARE
        return (
            longest if len(tokens) <= _FIRST_ROWS or most <= longest else min(most, limit or most)
        )

    def rows_to_train_on(self):
        if self.kept is None:
            kept = np.ones(self.source.num_rows, bool)
            if self.masker is not None:
                answer = self._answers()
                if answer is None:
                    return None
                kept, doubtful = answer == 1, np.flatnonzero(answer < 0)
                if len(doubtful):
                    kept[doubtful] = ~self.some(doubtful)[1]
            self.kept = np.flatnonzero(kept)
        return self.kept

    def _answers(self):
        if not self._limit():
            return None
        find = _SureAnswers(self)
        field = find.field
        texts, n_rows = self.source.select_columns([field]), self.source.num_rows
        # The look at a few rows from everywhere saves the whole search where it would be for nothing.
        few = np.unique(np.linspace(0, n_rows - 1, _ROWS_TO_LOOK_AT, dtype = np.int64))
        some = (texts._fingerprint, *find.reads, few.tolist())
        found = self._kept_on_disk(texts.select(few), find, *some)
        if _LARGEST_SHARE * (found.data.column("answer").to_numpy() < 1).sum() > len(few):
            return None
        # Hashing the masker too would take as long again.
        found = self._kept_on_disk(texts, find, texts._fingerprint, *find.reads)
        answer = found.data.column("answer").to_numpy()
        return None if (answer < 1).sum() * _LARGEST_SHARE > n_rows else answer


class _TokenCounts:
    def __init__(self, preparation):
        own = _own_tokenizer(preparation.tokenizer)
        self.tokenizer = getattr(own, "tokenizer", own)
        self.field = getattr(preparation.args, "dataset_text_field", None) or "text"

    def __call__(self, batch):
        return {"tokens": list(map(len, _encode(self.tokenizer, batch[self.field])))}


def _encode(tokenizer, texts):
    import unsloth_zoo.dataset_utils as zoo

    if not texts:
        return []
    backend = tokenizer._tokenizer
    backend.no_truncation()
    backend.no_padding()
    with getattr(zoo, "_tokenizer_threads", contextlib.nullcontext)(None):
        return backend.encode_batch_fast(texts, add_special_tokens = False)


class _SureAnswers:
    """Tells of each text if its tokens have an answer to train on: 1, 0, or -1 where only preparing it tells."""

    def __init__(self, preparation):
        own = _own_tokenizer(preparation.tokenizer)
        self.tokenizer = getattr(own, "tokenizer", own)
        self.masker, self.answer = preparation.masker, preparation.answer
        self.question = preparation.asked[0]
        self.short, self.room = preparation.short, preparation.room
        self.cut = preparation._limit()
        self.limit = self.cut - _TOKENS_TO_SPARE - self.tokenizer.num_special_tokens_to_add()
        self.field = getattr(preparation.args, "dataset_text_field", None) or "text"
        self.known = preparation._normalizer()[1]
        backend = self.tokenizer._tokenizer
        added = [] if backend.encode_special_tokens else backend.get_added_tokens_decoder().values()
        self.added = {token.content: token for token in added}
        self.added_sizes, self.ends = sorted({*map(len, self.added)}, reverse = True), {}
        self.joins = {}
        self.reads = (preparation.asked, self.limit, self.field)

    def _token_at_the_end(self, word):
        """An added token there makes the rest of the word the same to the tokens after it."""
        for text, splits in self.ends.items():
            if word.endswith(text):
                return text if splits else None
        text = next((word[-n:] for n in self.added_sizes if word[-n:] in self.added), None)
        if text is None:
            return None
        token = self.added[text]
        splits = not (
            token.single_word or token.normalized and self.tokenizer._tokenizer.normalizer
        )
        for other in self.added if splits else ():
            # A token that begins before this one and reaches into it would be read first.
            rests = [other[i:] for i in range(1, len(other)) if other[i] == text[0]]
            splits &= not any(r.startswith(text) or text.startswith(r) for r in rests)
        self.ends[text] = splits
        return text if splits else None

    def _joins_the_word(self, space):
        """If a token can hold the end of the marker and two letters of the answer: "YES" then hides the marker, "Y" not.
        2 if such a token can reach past the first word, else 1 or 0."""
        if not space and self._token_at_the_end(self.answer):
            return 0
        if space not in self.joins:
            marker = self.answer + space
            in_bytes = ByteLevel(add_prefix_space = False, use_regex = False).pre_tokenize_str(marker)
            # A vocabulary writes spaces in one of these three ways.
            spellings = {
                marker,
                marker.replace(" ", "\u2581"),
                "".join(part for part, _ in in_bytes),
            }
            ends = tuple({spelling[i:] for spelling in spellings for i in range(len(spelling))})

            def joins(token):
                words = [token[len(end) :] for end in ends if token.startswith(end)]
                if words:
                    words = [
                        w
                        for w in words
                        if len(w) > 1 and w[0].isalnum() and w[0] not in _SPACES_IN_BYTES
                    ]
                else:
                    words = [token.split(s, 1)[1] for s in spellings if s in token]
                return max((1 if _SPACES_IN_TOKENS.isdisjoint(w) else 2 for w in words), default = 0)

            # A quick look first: most tokens have none of them.
            lasts = {spelling[-1] for spelling in spellings}
            tokens = (token for token in self.tokenizer.get_vocab() if not lasts.isdisjoint(token))
            self.joins[space] = max(map(joins, tokens), default = 0) if self.known else 1
        return self.joins[space]

    def _most_tokens(self, text):
        """No text has more tokens than bytes, once it is normalized."""
        normalizer = self.tokenizer._tokenizer.normalizer
        if normalizer is not None and not (self.known and text.isascii()):
            text = normalizer.normalize_str(text).replace("\u2581", " ")
        return len(text.encode())

    def _too_long(self, heads):
        """The tokens of the texts up to the answer that may not fit."""
        begins, rooms = [], []
        for head in heads.values():
            # Fewer tokens than bytes in the first part mostly show that all of a text fits.
            cut = head.find(" ", (self._most_tokens(head) - self.limit) * 3 // 2)
            cut = len(head) if cut < 0 else cut
            begins.append(head[:cut])
            rooms.append(self.limit - self._most_tokens(head[cut:]))
        parts = zip(heads.items(), _encode(self.tokenizer, begins), rooms)
        heads = dict(head for head, part, room in parts if len(part) > room)
        whole = zip(heads, _encode(self.tokenizer, list(heads.values())))
        return {i: tokens.ids for i, tokens in whole if len(tokens) > self.limit}

    def _trains(self, ids):
        """If each of these rows has something to train on."""
        labels = self.masker({"input_ids": ids})["labels"] if ids else []
        return [set(of_row) > {-100} for of_row in labels]

    def _around_the_answer(self, text, start):
        end = start + len(self.answer)
        after = text[end : end + self.room]
        before = text[max(start - _LETTERS_AROUND, 0) : start]
        if before.isspace():
            return text[:end] + after
        word = before.rstrip()
        token = self._token_at_the_end(word)
        if token:
            before = (
                "a" + token + before[len(word) :]
            )  # not the first token: that one may mean a new turn
        else:
            before = before[max(word.rfind(" "), word.rfind("\n")) + 1 :]
        answer = after.lstrip()
        if self.short and answer[:1].isalnum():
            space = after[: len(after) - len(answer)]
            joins = self._joins_the_word(space)
            if joins < 2:
                after = space + answer[: len(answer.split(None, 1)[0]) if joins else 1]
        return before + self.answer + after

    def __call__(self, batch):
        import unsloth_zoo.dataset_utils as zoo

        threads = getattr(zoo, "_tokenizer_threads", contextlib.nullcontext)
        texts = batch[self.field]
        answer, parts, long = [-1] * len(texts), {}, {}
        for i, text in enumerate(texts):
            start = text.find(self.answer)
            if start < 0:
                continue
            end = start + len(self.answer)
            head, seen = text[:end], end + self.room
            # If the first answer is empty, a later one must not speak for the row unless it fits and is not empty too.
            markers = self.answer, end, seen + len(self.answer)
            stop = text.find(*markers)
            if stop >= 0 and self._most_tokens(text[:seen]) <= self.limit:
                stop = text.rfind(*markers)
                after = text[stop + len(self.answer) : seen].strip()
                # Only a part of the next question's marker would look like an answer.
                if seen >= len(text) or not self.question.startswith(after):
                    stop = -1
            if stop >= 0:
                text = text[:stop]
                # Without the text after them, spaces can become other tokens that hide the marker before.
                if text.rstrip().endswith((self.question, self.answer)):
                    text = head
            parts[i] = self._around_the_answer(text, start)
            if self._most_tokens(head) > self.limit:
                long[i] = head
        new = list(dict.fromkeys(parts.values()))
        with threads(None):
            long = self._too_long(long)
            ids = self.tokenizer(new, add_special_tokens = False)["input_ids"] if new else []
        answered = dict(zip(new, self._trains(ids)))
        for i, part in parts.items():
            if answered[part] and i not in long:
                answer[i] = 1
        # Cut long before the answer.
        cut = {
            i: ids[: self.cut] for i, ids in long.items() if len(ids) > self.cut + _TOKENS_TO_SPARE
        }
        for i, trains in zip(cut, self._trains(list(cut.values()))):
            answer[i] = -1 if trains else 0
        return {"answer": answer}


class _Unprepared(Dataset):
    def __init__(self, like):
        for name in (
            "_info",
            "_split",
            "_indexes",
            "_format_type",
            "_format_kwargs",
            "_format_columns",
            "_output_all_columns",
        ):
            if name in vars(like):
                setattr(self, name, copy.deepcopy(vars(like)[name]))
        self._columns = list(like.column_names)

    def _all_rows(self):
        raise NotImplementedError

    def _become_plain(self):
        if type(self) is not Dataset:
            with self._preparation.lock:
                if type(self) is not Dataset:
                    rows = self._all_rows()
                    for name in ("_columns", "_preparation", "_first", "_dataset", "_table"):
                        self.__dict__.pop(name, None)
                    self.__dict__.update(vars(rows))
                    self.__class__ = Dataset
                    with contextlib.suppress(Exception):
                        from datasets.fingerprint import (
                            maybe_register_dataset_for_temp_dir_deletion,
                        )
                        maybe_register_dataset_for_temp_dir_deletion(self)
        return self

    def __getattr__(self, name):
        if name in ("_data", "_indices", "_fingerprint") and "_preparation" in self.__dict__:
            return getattr(self._become_plain(), name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __del__(self):
        # Dataset.__del__ asks for the table.
        pass

    def __reduce_ex__(self, protocol):
        return self._become_plain().__reduce_ex__(protocol)

    @property
    def column_names(self):
        return list(self._columns)


def _positions(key):
    try:
        if isinstance(key, slice):
            if key.stop is None or min(key.start or 0, key.stop) < 0 or (key.step or 1) < 0:
                return None
            return range(key.start or 0, key.stop, key.step or 1)
        if isinstance(key, (str, bool)):
            return None
        rows = [operator.index(i) for i in (key if hasattr(key, "__iter__") else [key])]
        if any(isinstance(i, (bool, np.bool_)) for i in (key if hasattr(key, "__iter__") else ())):
            return None
    except TypeError:
        return None
    return rows if rows and min(rows) >= 0 else None


class RowsOnRequest(_Unprepared):
    def __init__(self, preparation, first):
        super().__init__(first)
        self._preparation, self._first = preparation, first

    def _all_rows(self):
        return self._preparation.all()

    @property
    def num_rows(self):
        with self._preparation.lock:
            kept = self._preparation.rows_to_train_on()
        return len(self._become_plain() if kept is None else kept)

    def _unsloth_rows_at(self, indices):
        """The rows that the whole dataset has there, or None if only preparing all of them tells."""
        kept = self._preparation.rows_to_train_on()
        if kept is None:
            return None
        rows, empty = self._preparation.some(kept[np.asarray(indices)])
        return None if empty.any() else rows

    def _unsloth_token_lengths(self):
        """Enough to plan the memory of a run: of its rows or some from everywhere, and at least the longest."""
        preparation = self._preparation
        with preparation.lock:
            if preparation.lengths is None:
                longest = preparation.longest_row()
                rows = None if preparation.run is None else preparation.run.rows
                if rows is None or len(rows) < _FIRST_ROWS:
                    some = np.linspace(0, len(self) - 1, _ROWS_IN_MEMORY - 1, dtype = np.int64)
                    rows = self._unsloth_rows_at(some)
                if rows is None or longest is None:
                    return None
                preparation.lengths = np.array([*map(len, rows["input_ids"]), longest])
        return preparation.lengths

    @property
    def cache_files(self):
        # TRL's telemetry looks for the name of the dataset here.
        return (
            self._preparation.source.cache_files
            if type(self) is RowsOnRequest
            else Dataset.cache_files.fget(self)
        )

    def _start(self, stop):
        # If one of the first rows is dropped, the next ones have other places in the whole dataset.
        if stop > _ROWS_TO_LOOK_AT:
            return None
        if stop > len(self._first):
            rows, empty = self._preparation.some(range(_ROWS_TO_LOOK_AT))
            if empty.any():
                return None
            self._first = rows
        return self._first

    def __getitem__(self, key):
        rows = _positions(key)
        first = self._start(max(rows) + 1) if rows else None
        if first is None:
            return self._become_plain()[key]
        return first[key]

    def __iter__(self):
        for i in itertools.count():
            if type(self) is not Dataset and i >= _ROWS_TO_LOOK_AT:
                self._become_plain()
            if type(self) is Dataset:
                yield from itertools.islice(Dataset.__iter__(self), i, None)
                return
            yield self[i]


class _Run:
    def __init__(self, preparation, order):
        self.preparation, self.order = preparation, order
        self.sources = preparation.kept
        self.where = np.full(len(order), -1, np.int64)
        self.rows, self.asked = None, 0

    def prepare(self, stop):
        indices = self.order[self.asked : stop]
        rows, empty = self.preparation.some(self.sources[indices])
        self._add(rows, empty, indices)
        self.asked = max(stop, self.asked)
        return not empty.any()

    def _add(self, rows, empty, indices):
        from datasets import concatenate_datasets

        start = 0 if self.rows is None else len(self.rows)
        self.rows = rows if self.rows is None else concatenate_datasets([self.rows, rows])
        places = np.arange(start, start + len(indices))
        if empty.any() and not empty.all():
            # Past the planned rows, if the text did not tell: a row with nothing to train on gives its place to the next one.
            kept = places[~empty]
            places = kept[np.searchsorted(kept, places) % len(kept)]
        self.where[np.asarray(indices)] = places

    def find(self, rows):
        places = self.where[rows]
        if (places < 0).any():
            with self.preparation.lock:
                while self.asked < len(self.order) and (self.where[rows] < 0).any():
                    try:
                        self.prepare(min(2 * self.asked, len(self.order)))
                    except Exception as error:
                        raise RuntimeError(
                            "Unsloth: the run reads more rows than max_steps asked for when it started, and preparing "
                            "more of them failed. Set UNSLOTH_PREPARE_ALL_ROWS=1 before you build the trainer to "
                            "prepare all of them first."
                        ) from error
                places = self.where[rows]
        return places.tolist()


class _RowsOfRun(_Unprepared):
    def __init__(
        self,
        dataset,
        preparation,
        like,
        columns = None,
    ):
        super().__init__(like)
        self._dataset, self._preparation = dataset, preparation
        if columns is not None:
            self._columns = columns
            self._info.features = type(self._info.features)(
                {c: self._info.features[c] for c in columns}
            )

    def _all_rows(self):
        return self._dataset.select_columns(self._columns)

    @property
    def num_rows(self):
        return len(self._preparation.kept)

    def remove_columns(self, column_names):
        gone = {column_names} if isinstance(column_names, str) else set(column_names)
        kept = [c for c in self._columns if c not in gone]
        return _RowsOfRun(self._dataset, self._preparation, self, kept)

    def __getitem__(self, key):
        rows, run = _positions(key), self._preparation.run
        if rows is None or run is None or self._format_type is not None:
            return self._become_plain()[key]
        single = not isinstance(key, slice) and not hasattr(key, "__iter__")
        places = run.find(np.fromiter(rows, np.int64))
        table = self.__dict__.get("_table")
        if table is None or table[0] is not run.rows:
            table = self._table = (run.rows, run.rows.select_columns(self._columns))
        return table[1][places[0] if single else places]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def _order_of(loader):
    from accelerate.data_loader import SeedableRandomSampler
    from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

    batches = getattr(loader, "batch_sampler", None)
    batches = getattr(batches, "batch_sampler", batches)
    sampler = getattr(batches, "sampler", None)
    if type(batches) is not BatchSampler:
        return None, None
    if type(sampler) is SequentialSampler:
        return np.arange(len(sampler)), batches.batch_size
    if type(sampler) not in (SeedableRandomSampler, RandomSampler) or sampler.replacement:
        return None, None
    if type(sampler) is RandomSampler and sampler.generator is None:
        # Seeded from the global state when the run starts.
        return None, None
    sampler = copy.copy(sampler)
    if sampler.generator is not None:
        generator = torch.Generator(device = sampler.generator.device)
        generator.set_state(sampler.generator.get_state())
        sampler.generator = generator
    order = np.fromiter(sampler, np.int64)
    if len(np.unique(order)) != len(sampler.data_source):
        return None, None
    return order, batches.batch_size


def _random_state():
    return torch.get_rng_state(), random.getstate(), np.random.get_state()


def _set_random_state(state):
    torch.set_rng_state(state[0])
    random.setstate(state[1])
    np.random.set_state(state[2])


def _loader_of_run(trainer, original, preparation, *args, **kwargs):
    dataset = trainer.train_dataset
    with _quiet():
        kept = preparation.rows_to_train_on()
    if kept is None:
        return None
    trainer.train_dataset = _RowsOfRun(dataset, preparation, dataset)
    try:
        loader = original(*args, **kwargs)
    finally:
        trainer.train_dataset = dataset
    order, batch_size = _order_of(loader) if type(loader.dataset) is _RowsOfRun else (None, None)
    rows = _rows_of_run(trainer.args, len(kept), batch_size) if order is not None else None
    if rows is None or len(order) != len(kept):
        return None
    run = preparation.run
    if run is not None and run.asked >= rows and (run.order == order).all():
        return loader
    run = _Run(preparation, order)
    if not run.prepare(rows):
        return None
    preparation.run = run
    n_rows = preparation.source.num_rows
    dropped = n_rows - len(kept)
    print(
        f"Unsloth: Prepared {rows:,} of the {n_rows:,} rows, as max_steps = {trainer.args.max_steps} reads no more. "
        + f"Left out {dropped:,} without an answer to train on. " * bool(dropped)
        + "Set UNSLOTH_PREPARE_ALL_ROWS=1 to prepare all of them."
    )
    return loader


def _read_the_rows_of_the_run(trainer):
    original = type(trainer).get_train_dataloader
    # A strong reference would be a cycle.
    trainer = weakref.ref(trainer)

    @functools.wraps(original)
    def get_train_dataloader(*args, **kwargs):
        own = trainer()
        read, dataset = original.__get__(own), own.train_dataset
        if type(dataset) is not RowsOnRequest:
            return read(*args, **kwargs)
        preparation = dataset._preparation
        if (
            not _switched_off()
            and _one_process()
            and _reads_plain_rows(own, own.args)
            and _rows_of_run(own.args, preparation.source.num_rows)
        ):
            state = _random_state()
            try:
                loader = _loader_of_run(own, read, preparation, *args, **kwargs)
            except Exception:
                # Raised again below if it is not about preparing some of the rows.
                loader = None
            if loader is not None:
                return loader
            _set_random_state(state)
        dataset._become_plain()
        return read(*args, **kwargs)

    trainer().get_train_dataloader = get_train_dataloader


def prepare_rows_on_request(trainer, prepare):
    def prepare_dataset(dataset, *given, **named):
        def every_row(rows = dataset):
            return prepare(rows, *given, **named)

        try:
            processing_class, args, packing, formatting_func, dataset_name = given
            fits = (
                dataset_name == "train"
                and not named
                and not packing
                and formatting_func is None
                and type(dataset) is Dataset
                and not _switched_off()
                and _one_process()
                and _rows_of_run(args, len(dataset)) is not None
                and _plain_text(dataset, args)
                and _reads_plain_rows(trainer, args)
            )
            if fits:
                whole = inspect.unwrap(prepare).__func__
                preparation = _Preparation(whole, trainer, dataset, processing_class, args)
        except Exception:
            fits = False
        if not fits:
            return every_row()
        import datasets

        bars = not datasets.are_progress_bars_disabled()
        datasets.disable_progress_bars()
        try:
            first = every_row(_only_now(dataset.select(range(_FIRST_ROWS))))
        finally:
            if bars:
                datasets.enable_progress_bars()
        if (
            type(first) is not Dataset
            or len(first) != _FIRST_ROWS
            or "labels" in first.column_names
            or not _same_rows(preparation, first)
        ):
            return every_row()
        _read_the_rows_of_the_run(trainer)
        return RowsOnRequest(preparation, first)

    return prepare_dataset


def _same_rows(preparation, first):
    try:
        rows = preparation.some(range(_FIRST_ROWS))[0]
        return rows.features == first.features and rows[:] == first[:]
    except Exception:
        return False


def _no_reasoning_to_leave_out(masker, preparation):
    """A template that drops earlier reasoning makes masking depend on every row, unless no row has any."""
    if not getattr(masker, "finds_lost_reasoning", False):
        return True
    opener = getattr(masker, "reasoning_opener", None)
    if not opener:
        return False
    import pyarrow.compute as pc

    field = getattr(preparation.args, "dataset_text_field", None) or "text"
    return not pc.any(pc.match_substring(preparation.source.data.column(field), opener)).as_py()


def _parts(arguments):
    from unsloth_zoo.dataset_utils import get_chat_template_parts

    tokenizer = arguments["tokenizer"]
    given = [arguments.get("instruction_part"), arguments.get("response_part")]
    for owner in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        for i, name in enumerate(("_unsloth_input_part", "_unsloth_output_part")):
            given[i] = given[i] or getattr(owner, name, None)
    if not all(given):
        given = get_chat_template_parts(tokenizer)
    return given


def mask_rows_on_request(mask, trainer, arguments):
    dataset = getattr(trainer, "train_dataset", None)
    if type(dataset) is not RowsOnRequest:
        return False
    preparation = dataset._preparation
    if preparation.masker is not None or _switched_off():
        return False
    if arguments.get("last_response_only") or arguments.get("mask_out_tokens"):
        return False
    own_ids = getattr(preparation.tokenizer, "tokenizer", preparation.tokenizer)  # of a processor
    cut_at_the_start = getattr(own_ids, "truncation_side", None) == "left"
    if cut_at_the_start or getattr(preparation.args, "truncation_mode", None) == "keep_end":
        return False
    before = {name: getattr(trainer, name, None) for name in ("data_collator", "eval_dataset")}
    tokenizer = arguments.get("tokenizer")
    tokenizer = trainer.processing_class if tokenizer is None else tokenizer

    def mask_all(rows):
        once = _copy_of(own)
        once.train_dataset = rows
        mask(once, **later)
        return once.train_dataset

    try:
        code = _masking_code()
        later = {**arguments, "tokenizer": _own_tokenizer(tokenizer)}
        own = _as_it_is_now(trainer)
        with _quiet():
            masker = mask(own, **{**later, "return_function": True})
            given = _parts(later)
            parts = [part.strip() for part in given]
        if not all(parts) or not _no_reasoning_to_leave_out(masker, preparation):
            return False
        rows, empty = preparation.masked(masker, mask_all, *parts).some(range(_FIRST_ROWS))
        if empty.any():
            return False
        trainer.train_dataset = _only_now(dataset._first)
        mask(trainer, **arguments)
        first = trainer.train_dataset
        if "labels" not in first.column_names and first.column_names == dataset.column_names:
            trainer.train_dataset = dataset
            return True
        if rows.select_columns(first.column_names)[:] == first[:] and rows.features == {
            **rows.features,
            **first.features,
        }:
            # What else the masker depends on: the key of the result that stays on the disk.
            own_ids = getattr(later["tokenizer"], "tokenizer", later["tokenizer"])
            # The markers as they are: a newline more can match other rows.
            asked = [own_ids(part, add_special_tokens = False)["input_ids"] for part in given]
            asked += [given, code]
            asked += [
                arguments.get(x) for x in ("instruction_part", "response_part", "force_match")
            ]
            # It can be another tokenizer than the trainer's, or have another template by now.
            asked += [getattr(own, "chat_template", None) for own in (later["tokenizer"], own_ids)]
            trainer.train_dataset = RowsOnRequest(
                preparation.masked(masker, mask_all, *parts, asked, first.column_names), first
            )
            return True
    except Exception as error:
        logging.getLogger(__name__).debug("masking every row: %r", error)
    for name, value in before.items():
        setattr(trainer, name, value)
    trainer.train_dataset = dataset
    return False
