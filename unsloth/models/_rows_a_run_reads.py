# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A short max_steps run reads few rows of a large text dataset, so SFTTrainer prepares only those.

Everything else asked of `trainer.train_dataset` gives what preparing every row gives, if need be by preparing them.
UNSLOTH_PREPARE_ALL_ROWS=1 always prepares every row.
"""

import contextlib
import copy
import functools
import inspect
import io
import itertools
import logging
import operator
import os
import random
import string
import threading
import warnings

import numpy as np
import torch
from datasets import Dataset

__all__ = ["prepare_rows_on_request", "mask_rows_on_request"]

# A run may read a fifth of the rows, and at most this many.
_LARGEST_SHARE = 5
_MOST_ROWS = 10_000
# Fewer rows are prepared faster than all of this is decided.
_FEWEST_ROWS_SAVED = 2_000
# Checked at once: fix_zero_training_loss reads the first 101.
_FIRST_ROWS = 128
# Rows from the start that can be read without preparing all of them.
_ROWS_TO_LOOK_AT = 1024
_LETTERS = string.ascii_letters.encode()
# For the tokens around the text, and for the first of the answer.
_TOKENS_TO_SPARE = 8
# Naming a map for the disk cache hashes the whole tokenizer, which takes longer than preparing this many rows.
_ROWS_IN_MEMORY = 2_000
# What a subclass can change to read other rows, or to read them in another way.
_DATA_METHODS = (
    "_prepare_dataset",
    "get_train_dataloader",
    "_get_dataloader",
    "_get_train_sampler",
    "_remove_unused_columns",
    "get_batch_samples",
)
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
    # Both read the length of every row.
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
    """How many rows the run reads, or None if it reads too many to gain from this."""
    steps = getattr(args, "max_steps", None) or 0
    if steps <= 0:
        return None
    workers = getattr(args, "dataloader_num_workers", 0) or 0
    # The loader stays one batch ahead, and each worker a few.
    ahead = 2 + workers * (getattr(args, "dataloader_prefetch_factor", None) or 2)
    batches = steps * max(getattr(args, "gradient_accumulation_steps", 1) or 1, 1) + ahead
    rows = batches * (batch_size or args.train_batch_size)
    if rows * _LARGEST_SHARE > n_rows or rows > _MOST_ROWS or n_rows - rows < _FEWEST_ROWS_SAVED:
        return None
    return rows


def _plain_text(dataset, args):
    """Only a column of plain text makes one training row out of each row."""
    field = getattr(args, "dataset_text_field", None) or "text"
    columns = dataset.column_names
    if (
        type(dataset) is not Dataset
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


def _reads_plain_rows(trainer):
    """No packing, no order by length, and no class of the user's between the rows and the model."""
    args = trainer.args
    if getattr(args, "packing", False) or getattr(args, "assistant_only_loss", False):
        return False
    if getattr(args, "group_by_length", False):
        return False
    if getattr(args, "train_sampling_strategy", "random") not in (None, "random", "sequential"):
        return False
    for name in _DATA_METHODS:
        if name != "_prepare_dataset" and name in vars(trainer):
            return False
        owner = next((c for c in type(trainer).__mro__ if name in vars(c)), None)
        home = owner.__module__.split(".")[0] if owner else "transformers"
        if home not in ("transformers", "trl") and not owner.__name__.startswith("_Unsloth"):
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
    """Changes made to the tokenizer before the rows are read must not reach them."""
    own = copy.copy(tokenizer)
    if isinstance(getattr(own, "_special_tokens_map", None), dict):
        own._special_tokens_map = dict(own._special_tokens_map)
    inner = vars(own).get("tokenizer") if hasattr(own, "__dict__") else None
    if inner is not None:
        own.tokenizer = _own_tokenizer(inner)
    return own


def _like(thing):
    """Nothing but the name and the module of its class."""
    return type(type(thing).__name__, (), {"__module__": type(thing).__module__})()


def _facts_of(model):
    """What preparing and masking rows ask of the model, as it is now and without its weights."""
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


def _most_tokens(text):
    """More tokens than real text of these bytes has: a space joins a word, and a token of letters has two or more."""
    others = len(text.translate(None, _LETTERS))
    return others - text.count(b" ") + (len(text) - others) // 2


class _OnlyNow(Dataset):
    """Rows whose map is neither looked up in the disk cache nor written to it."""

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
    """Prepares the rows asked for, or all of them, as they are when the trainer is built."""

    def __init__(self, prepare, trainer, dataset, tokenizer, args):
        self.prepare = prepare
        self.trainer = _as_it_is_now(trainer)
        self.args = copy.copy(args)
        self.source = copy.copy(dataset)
        self.tokenizer = _own_tokenizer(tokenizer)
        self.masker = self.mask_all = self.columns = self.answer = self.run = self.kept = None
        self.lock = threading.RLock()

    def masked(
        self,
        masker,
        mask_all,
        answer,
        columns = None,
    ):
        own = copy.copy(self)
        own.masker, own.mask_all, own.answer, own.columns = masker, mask_all, answer, columns
        own.run = own.kept = None
        return own

    def _prepared(self, dataset, **changes):
        args = copy.copy(self.args)
        for name, value in changes.items():
            setattr(args, name, value)
        return self.prepare(
            _copy_of(self.trainer), dataset, self.tokenizer, args, False, None, "train"
        )

    def some(self, indices):
        """The rows at `indices`, and which of them have nothing to train on."""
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

    def rows_to_train_on(self):
        """The rows that masking leaves, or None if too many have to be tokenized to tell."""
        if self.kept is None:
            kept = np.ones(self.source.num_rows, bool)
            if self.masker is not None:
                doubtful = self._without_a_sure_answer()
                if len(doubtful) * _LARGEST_SHARE > len(kept):
                    return None
                if len(doubtful):
                    kept[doubtful[self.some(doubtful)[1]]] = False
            self.kept = np.flatnonzero(kept)
        return self.kept

    def _without_a_sure_answer(self):
        """The rows whose text does not show that an answer starts before max_length cuts the row."""
        import pyarrow.compute as pc

        field = getattr(self.args, "dataset_text_field", None) or "text"
        texts = self.source.data.column(field)
        starts = pc.find_substring(texts, self.answer).to_numpy()
        places = np.arange(len(starts))
        if self.source._indices is not None:
            places = self.source._indices.column(0).to_numpy()
            starts = starts[places]
        limit = getattr(self.args, "max_length", None) or getattr(self.args, "max_seq_length", None)
        if not limit:
            return np.flatnonzero(starts < 0)
        ends = starts + len(self.answer.encode())
        limit -= _TOKENS_TO_SPARE
        # No text has more tokens than bytes.
        unsure = []
        for row in np.flatnonzero((starts >= 0) & (ends > limit)).tolist():
            text = texts[places[row]].as_py().encode()[: ends[row]]
            if _most_tokens(text) > limit:
                unsure.append((row, text.decode(errors = "ignore")))
        if len(unsure) * _LARGEST_SHARE > len(ends):
            return np.arange(len(ends))
        cut = [np.flatnonzero(starts < 0)]
        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        for i in range(0, len(unsure), 1000):
            rows, some = zip(*unsure[i : i + 1000])
            with _quiet():
                sizes = [
                    len(ids) for ids in tokenizer(list(some), add_special_tokens = False)["input_ids"]
                ]
            cut.append(np.array(rows)[np.array(sizes) > limit])
        return np.sort(np.concatenate(cut))


class _Unprepared(Dataset):
    """A Dataset whose table is made when something needs it; it then is a plain Dataset."""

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
    """The rows a key names, or None for a column or a key that needs the length."""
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
    """`trainer.train_dataset` until all of it is needed."""

    def __init__(self, preparation, first):
        super().__init__(first)
        self._preparation, self._first = preparation, first

    def _all_rows(self):
        return self._preparation.all()

    @property
    def num_rows(self):
        # Rows with nothing to train on are dropped, and only preparing all of them counts those.
        if self._preparation.masker is not None:
            self._become_plain()
            return self.num_rows
        return self._preparation.source.num_rows

    @property
    def cache_files(self):
        # TRL's telemetry looks for the name of the dataset here.
        return (
            self._preparation.source.cache_files
            if type(self) is RowsOnRequest
            else Dataset.cache_files.fget(self)
        )

    def _start(self, stop):
        """The first rows if they are the same in the whole dataset, so if none of them is dropped."""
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
    """The rows of one run, in the order the sampler gives them."""

    def __init__(self, preparation, order):
        self.preparation, self.order = preparation, order
        self.sources = preparation.kept
        self.where = np.full(len(order), -1, np.int64)
        self.rows, self.asked = None, 0

    def prepare(self, stop):
        """Prepares the next rows of the run; returns whether each of them can be trained on."""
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
                # More steps than planned: twice as many rows each time, so that this stays rare.
                while self.asked < len(self.order) and (self.where[rows] < 0).any():
                    self.prepare(min(2 * self.asked, len(self.order)))
                places = self.where[rows]
        return places.tolist()


class _RowsOfRun(_Unprepared):
    """What the train dataloader reads: as long as the dataset, and only the rows of the run are prepared."""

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

    def __reduce_ex__(self, protocol):
        # A spawned dataloader worker gets the prepared rows, without the model.
        run = self._preparation.run
        if run is None or run.rows is None:
            return super().__reduce_ex__(protocol)
        return _RowsInWorker, (run.rows.select_columns(self._columns), run.where)


class _RowsInWorker(torch.utils.data.Dataset):
    def __init__(self, rows, where):
        self.rows, self.where = rows, where

    def __len__(self):
        return len(self.where)

    def __getitems__(self, keys):
        places = self.where[np.asarray(keys)]
        if (places < 0).any():
            raise IndexError(
                "Unsloth: the run reads more rows than max_steps asked for when it started. "
                "Set UNSLOTH_PREPARE_ALL_ROWS=1 to prepare all of them."
            )
        return self.rows.__getitems__(places.tolist())

    def __getitem__(self, key):
        return self.__getitems__([key])[0]


def _order_of(loader):
    """The order in which the loader reads the rows, or None if only reading it can tell."""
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
    """The dataloader with the rows of the run prepared, or None if one of them would be dropped."""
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
        # Only masking every row finds all of those.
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
    original = trainer.get_train_dataloader

    @functools.wraps(original)
    def get_train_dataloader(*args, **kwargs):
        dataset = trainer.train_dataset
        if type(dataset) is not RowsOnRequest:
            return original(*args, **kwargs)
        preparation = dataset._preparation
        if _reads_plain_rows(_without_own_loader(trainer)) and _rows_of_run(
            trainer.args, preparation.source.num_rows
        ):
            state = _random_state()
            try:
                loader = _loader_of_run(trainer, original, preparation, *args, **kwargs)
            except Exception:
                # Raised again below if it is not about preparing some of the rows.
                loader = None
            if loader is not None:
                return loader
            _set_random_state(state)
        dataset._become_plain()
        return original(*args, **kwargs)

    trainer.get_train_dataloader = get_train_dataloader


def _without_own_loader(trainer):
    own = object.__new__(type(trainer))
    own.__dict__.update(
        (k, v)
        for k, v in vars(trainer).items()
        if k not in ("get_train_dataloader", "_prepare_dataset")
    )
    return own


def prepare_rows_on_request(trainer, prepare):
    """Wraps SFTTrainer._prepare_dataset, which prepares every row."""
    whole = getattr(inspect.unwrap(prepare), "__func__", None)
    calls = itertools.count()

    @functools.wraps(prepare)
    def prepare_dataset(dataset, *given, **named):
        def every_row(rows = dataset):
            return prepare(rows, *given, **named)

        try:
            processing_class, args, packing, formatting_func, dataset_name = given
            fits = (
                # Any later call prepares an eval dataset, which can have this name too.
                next(calls) == 0
                and dataset_name == "train"
                and whole is not None
                and not named
                and not packing
                and formatting_func is None
                and type(dataset) is Dataset
                and not _switched_off()
                and _one_process()
                and _rows_of_run(args, len(dataset)) is not None
                and _plain_text(dataset, args)
                and _reads_plain_rows(_holding(trainer, args))
            )
            preparation = (
                _Preparation(whole, trainer, dataset, processing_class, args) if fits else None
            )
        except Exception:
            preparation = None
        if preparation is None:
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
        ):
            return every_row()
        _read_the_rows_of_the_run(trainer)
        return RowsOnRequest(preparation, first)

    return prepare_dataset


def _holding(trainer, args):
    own = _without_own_loader(trainer)
    own.args = args
    return own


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


def _answer_part(arguments):
    from unsloth_zoo.dataset_utils import get_chat_template_parts

    given = arguments.get("response_part")
    tokenizer = arguments["tokenizer"]
    for owner in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        given = given or getattr(owner, "_unsloth_output_part", None)
    return given or get_chat_template_parts(tokenizer)[1]


def mask_rows_on_request(mask, trainer, arguments):
    """train_on_responses_only on rows that are not prepared yet; False if every row has to be masked now."""
    dataset = getattr(trainer, "train_dataset", None)
    if type(dataset) is not RowsOnRequest:
        return False
    preparation = dataset._preparation
    if preparation.masker is not None or _switched_off():
        return False
    if arguments.get("last_response_only") or arguments.get("mask_out_tokens"):
        return False
    if getattr(trainer.args, "truncation_mode", None) == "keep_end":
        return False
    before = {name: getattr(trainer, name, None) for name in ("data_collator", "eval_dataset")}
    tokenizer = arguments.get("tokenizer")
    tokenizer = trainer.processing_class if tokenizer is None else tokenizer
    later = {**arguments, "tokenizer": _own_tokenizer(tokenizer)}
    own = _as_it_is_now(trainer)
    own.eval_dataset = None

    def mask_all(rows):
        once = _copy_of(own)
        once.train_dataset = rows
        mask(once, **later)
        return once.train_dataset

    try:
        with _quiet():
            masker = mask(own, **{**later, "return_function": True})
            answer = _answer_part(later).strip()
        if not answer or not _no_reasoning_to_leave_out(masker, preparation):
            return False
        rows, empty = preparation.masked(masker, mask_all, answer).some(range(_FIRST_ROWS))
        if empty.any():
            return False
        # Masks the first rows and eval_dataset, and changes the collator.
        trainer.train_dataset = _only_now(dataset._first)
        mask(trainer, **arguments)
        first = trainer.train_dataset
        if "labels" not in first.column_names and first.column_names == dataset.column_names:
            # The collator masks.
            trainer.train_dataset = dataset
            return True
        if rows.select_columns(first.column_names)[:] == first[:] and rows.features == {
            **rows.features,
            **first.features,
        }:
            trainer.train_dataset = RowsOnRequest(
                preparation.masked(masker, mask_all, answer, first.column_names), first
            )
            return True
    except Exception as error:
        logging.getLogger(__name__).debug("masking every row: %r", error)
    for name, value in before.items():
        setattr(trainer, name, value)
    trainer.train_dataset = dataset
    return False
