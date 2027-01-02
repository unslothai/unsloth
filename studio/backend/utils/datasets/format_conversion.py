# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import contextvars
import functools
import os
import re
import sys
from itertools import islice, repeat
from numbers import Number

from .cells import _SHAREGPT_ROLES, cell_text, content_text, system_cells
from .chat_media import may_rename_parts, part_media, pictures_as_image_parts
from .iterable import is_streaming_dataset
from .vision_rows import THREADS_FROM, PictureKeeper, VisionRows, cell_reader
from .remote_images import (
    fetch_opted_in_image_bytes,
    fetch_untrusted_image_bytes,
    is_network_share,
    private_sources_allowed,
)
from .training_pictures import open_training_picture
from loggers import get_logger

logger = get_logger(__name__)


def _quiet_bar_kwargs() -> dict:
    """Our bars go to a null stream while the log is quiet but must still count: the UI polls tqdm._instances."""
    try:
        from loggers.config import quiet_bar_kwargs
        return quiet_bar_kwargs()
    except Exception:  # noqa: BLE001 - a bar is never worth failing a conversion for
        return {}


class _RowProblem(ValueError):
    """Its text names no path and quotes no row, so the page may show it."""


def _page_reason(error):
    if isinstance(error, _RowProblem):
        return f" First failure: {error}"
    what = "An image" if isinstance(error, OSError) else "The row"
    return f" First failure: {what} could not be read ({type(error).__name__}, details in the server log)"


def _own_image_path(path, account):
    """account is captured at conversion start: the URL thread pool does not carry it."""
    from utils.account_context import run_as
    from utils.security.dataset_media import require_readable_media

    if isinstance(path, str) and is_network_share(path) and not private_sources_allowed():
        raise OSError(
            f"Refusing an image path on a network share: {path}. "
            "Set UNSLOTH_ALLOW_PRIVATE_URL_FETCH=1 to load images from shares you trust."
        )
    run_as(account, require_readable_media, path)
    return path


@contextlib.contextmanager
def _picture_source(name, account, pictures):
    own = pictures.open(name) if pictures is not None else None
    if own is None:
        yield _own_image_path(name, account)
        return
    with own:
        yield own


def _normalize_role_alias(role) -> str:
    if role is None:
        return ""
    return str(role).strip().lower()


def standardize_chat_format(
    dataset,
    tokenizer = None,
    aliases_for_system = [
        "system",
    ],
    aliases_for_user = [
        "user",
        "human",
        "input",
    ],
    aliases_for_assistant = [
        "gpt",
        "assistant",
        "output",
    ],
    batch_size = 1000,
    num_proc = None,
    chat_column: str | None = None,
):
    """Map non-standard role names and keys in messages and conversations to the standard format."""
    import collections
    import itertools

    is_vlm = False
    if tokenizer is not None:
        if hasattr(tokenizer, "image_processor") or hasattr(tokenizer, "tokenizer"):
            is_vlm = True

    column_names = set((next(iter(dataset), None) or {}).keys())

    if chat_column:
        if chat_column not in column_names:
            return dataset
    elif "conversations" in column_names:
        chat_column = "conversations"
    elif "messages" in column_names:
        chat_column = "messages"
    elif "texts" in column_names:
        chat_column = "texts"
    else:
        return dataset

    def _iter_probe_rows():
        try:
            total = min(len(dataset), 100)
            for index in range(total):
                yield dataset[index]
            return
        except Exception:
            pass
        for example in itertools.islice(dataset, 100):
            yield example

    uniques = collections.defaultdict(list)
    has_sharegpt_parts = has_chatml_parts = False
    for example in _iter_probe_rows():
        chat_data = example.get(chat_column)
        if not isinstance(chat_data, list) or len(chat_data) == 0:
            continue
        for message in chat_data:
            if not isinstance(message, dict):
                continue
            has_sharegpt_parts = has_sharegpt_parts or (
                isinstance(message.get("from"), str) and isinstance(message.get("value"), list)
            )
            has_chatml_parts = has_chatml_parts or (
                isinstance(message.get("role"), str) and isinstance(message.get("content"), list)
            )
            for key, value in message.items():
                if type(value) is not str:
                    continue
                uniques[key].append(value)

    if "from" in uniques and "value" in uniques:
        role_key = "from"
        content_key = "value"
    elif "role" in uniques and "content" in uniques:
        role_key = "role"
        content_key = "content"
    elif has_sharegpt_parts:
        role_key = "from"
        content_key = "value"
    elif has_chatml_parts:
        role_key = "role"
        content_key = "content"
    elif len(uniques.keys()) == 2:
        keys = list(uniques.keys())
        distinct = [set(uniques[key]) for key in keys]
        known_roles = {
            _normalize_role_alias(alias)
            for aliases in (aliases_for_system, aliases_for_user, aliases_for_assistant)
            for alias in aliases
        }
        hits = [sum(_normalize_role_alias(v) in known_roles for v in values) for values in distinct]
        role_index = 0 if len(distinct[0]) < len(distinct[1]) else 1
        other = 1 - role_index
        if len(distinct[0]) == len(distinct[1]):
            role_like = [2 * hits[i] >= len(distinct[i]) for i in (0, 1)]
            if role_like[0] != role_like[1]:
                role_index = 0 if role_like[0] else 1
        elif hits[other] == len(distinct[other]) and hits[role_index] == 0:
            # Canned replies only; a few "Human" lines in text must not overrule cardinality.
            role_index = other
        role_key = keys[role_index]
        content_key = keys[1 - role_index]
    else:
        raise ValueError(f"Could not infer role/content keys for chat column '{chat_column}'")

    # Keyed on the normalised alias: "Human" / " user " would reach the template raw.
    aliases_mapping = {}
    for x in aliases_for_system:
        aliases_mapping[_normalize_role_alias(x)] = "system"
    for x in aliases_for_user:
        aliases_mapping[_normalize_role_alias(x)] = "user"
    for x in aliases_for_assistant:
        aliases_mapping[_normalize_role_alias(x)] = "assistant"

    def _standardize_dataset(examples):
        convos = examples[chat_column]
        all_convos = []
        for convo in convos:
            if not isinstance(convo, list):
                all_convos.append([])
                continue

            new_convo = []
            for message in convo:
                if not isinstance(message, dict):
                    continue

                # Fall back per message so mixed ShareGPT/ChatML rows keep valid turns.
                original_role = message.get(role_key)
                original_content = message.get(content_key)
                # A blank role counts as absent, as in the preview; blank content is legitimate.
                if not _normalize_role_alias(original_role):
                    original_role = message.get("role") or message.get("from") or ""
                if original_content is None:
                    original_content = message.get("content")
                if original_content is None:
                    original_content = message.get("value")
                if original_content is None and not message.get("tool_calls"):
                    original_content = ""

                # Unknown alias left as written; blank is "user", as most templates reject one.
                normalized_role = _normalize_role_alias(original_role)
                standard_role = (
                    aliases_mapping.get(normalized_role, original_role)
                    if normalized_role
                    else "user"
                )

                if (
                    is_vlm
                    and original_content is not None
                    and not isinstance(original_content, list)
                ):
                    original_content = [{"type": "text", "text": original_content}]

                new_message = {
                    key: value
                    for key, value in message.items()
                    if key not in (role_key, content_key, "from", "value")
                }
                new_message.update(role = standard_role, content = original_content)
                new_convo.append(new_message)

            all_convos.append(new_convo)

        return {chat_column: all_convos}

    dataset_map_kwargs = {
        "batched": True,
        "batch_size": batch_size,
    }

    if not is_streaming_dataset(dataset):
        from utils.hardware import light_map_num_proc

        num_proc = light_map_num_proc(dataset, num_proc)

        dataset_map_kwargs["num_proc"] = num_proc
        dataset_map_kwargs["desc"] = "Standardizing chat format"

    result = dataset.map(_standardize_dataset, **dataset_map_kwargs)

    # Surfaces streaming errors before training; safe, as IterableDataset re-iterates from its source.
    if is_streaming_dataset(dataset):
        try:
            next(iter(result))
        except Exception as exc:
            raise ValueError(
                f"Streaming chat-format standardization failed on the first row: {exc}"
            ) from exc

    return result


# Chat templates only match these names, and drop a "human" or "gpt" turn without an error.
_CHATML_ROLES = {role: role for role in ("system", "user", "assistant", "tool")} | _SHAREGPT_ROLES


def _chatml_role(role):
    return _CHATML_ROLES.get(_normalize_role_alias(role), role)


_INPUT_OUTPUT_ROLES = {"input": "user", "output": "assistant"}


def _may_rename_turns(dataset, chat_column) -> bool:
    try:
        import pyarrow.compute as pc
        roles = pc.unique(
            pc.struct_field(pc.list_flatten(dataset.data.column(chat_column)), "role")
        ).to_pylist()
    except Exception:
        return True
    return any(
        _chatml_role(role) != role or _normalize_role_alias(role) in _INPUT_OUTPUT_ROLES
        for role in roles
    )


def _rename_turns(convo):
    """ "input"/"output" keep their name beside a user/assistant turn: they can be a tool's."""
    if not isinstance(convo, list):
        return convo
    roles = [_chatml_role(turn.get("role")) if isinstance(turn, dict) else None for turn in convo]

    def _rename(turn, role):
        other = _INPUT_OUTPUT_ROLES.get(_normalize_role_alias(role))
        if other is not None and other not in roles:
            role = other
        if not isinstance(turn, dict) or turn.get("role") == role:
            return turn
        return {**turn, "role": role}

    return [_rename(turn, role) for turn, role in zip(convo, roles)]


def normalize_chatml_roles(
    dataset,
    chat_column,
    batch_size = 1000,
):
    if not _may_rename_turns(dataset, chat_column):
        return dataset
    return dataset.map(
        lambda examples: {chat_column: [_rename_turns(convo) for convo in examples[chat_column]]},
        batched = True,
        batch_size = batch_size,
        features = getattr(dataset, "features", None),
    )


_PAIR = ("prompt", "completion")


def _rename_pair(*sides):
    turns = iter(_rename_turns([t for side in sides if isinstance(side, list) for t in side]))
    return [list(islice(turns, len(s))) if isinstance(s, list) else s for s in sides]


def _rename_pair_batch(batch):
    pairs = map(_rename_pair, *(batch[column] for column in _PAIR))
    return dict(zip(_PAIR, map(list, zip(*pairs))))


def _rename_pair_row(row):
    # Without a schema, rows from another streamed file can lack either column.
    columns = [column for column in _PAIR if column in row]
    return dict(zip(columns, _rename_pair(*(row[column] for column in columns))))


def normalize_pair_roles(dataset, batch_size = 1000):
    if not any(_may_rename_turns(dataset, column) for column in _PAIR):
        return dataset
    if dataset.features is None:
        return dataset.map(_rename_pair_row)
    return dataset.map(
        _rename_pair_batch, batched = True, batch_size = batch_size, features = dataset.features
    )


def _with_system_column(messages, system):
    if (
        isinstance(system, str)
        and system.strip()
        and messages
        and isinstance(messages[0], dict)
        and _chatml_role(messages[0].get("role")) != "system"
    ):
        # Match the chat's content type: a typed column holds text or parts, not both.
        as_text = isinstance(messages[0].get("content"), str)
        content = system if as_text else [{"type": "text", "text": system}]
        return [{"role": "system", "content": content}, *messages]
    return messages


def _rename_vision_batch(column, system_column, rename_parts, batch):
    systems = batch.get(system_column) or [None] * len(batch[column])
    chats = map(_rename_turns, batch[column])
    if rename_parts:
        chats = map(rename_parts, chats)
    return {
        **batch,
        column: [_with_system_column(convo, system) for convo, system in zip(chats, systems)],
    }


def name_vision_turns(
    rows,
    system_column = None,
    own_pictures = False,
):
    first = next(iter(rows), None) or {}
    # The vision collator reads the same two columns in this order.
    column = next((name for name in ("messages", "conversations") if name in first), None)
    rename_parts = pictures_as_image_parts if own_pictures else None
    if column is None or not (
        system_column in first
        or _may_rename_turns(rows, column)
        or (rename_parts and may_rename_parts(rows, column))
    ):
        return rows

    def _named(row):
        turns = _rename_turns(row.get(column))
        if rename_parts:
            turns = rename_parts(turns)
        return {column: _with_system_column(turns, row.get(system_column))}

    if isinstance(rows, list):
        stored = rows.as_stored() if isinstance(rows, VisionRows) else rows
        return type(rows)([{**row, **_named(row)} for row in stored])
    if is_streaming_dataset(rows):
        from utils.account_context import current_account, run_as

        account = current_account()

        def _named_own(row):
            run_as(account, require_own_message_images, [row])
            return _named(row)

        named = _named_own if own_pictures else _named
        return rows.map(named, features = getattr(rows, "features", None))
    # Rename as rows are read: a list would hold every image, map would re-encode them. Only shown columns.
    rename = functools.partial(_rename_vision_batch, column, system_column, rename_parts)
    return rows.with_transform(rename, columns = list(first))


_SOURCE_COLUMN = "__unsloth_source_row"


def _numbers(*values):
    # NaN marks a missing cell, so it is not a number answer.
    return [value for value in values if isinstance(value, Number) and value == value]


def _chat_turn_text(msg):
    content, value = msg.get("content"), msg.get("value")
    text = content_text(content or value)
    # Present content without text (e.g. image-only parts) stays blank; `value` is then metadata.
    if text or (content and content == content):
        return text
    # 0 or False with no text beside it is the answer, not a blank turn.
    numbers = _numbers(content, value)
    return cell_text(numbers[0]) if numbers else ""


def convert_chatml_to_alpaca(
    dataset,
    batch_size = 1000,
    num_proc = None,
    chat_column: str | None = None,
    stats: dict | None = None,
):
    """stats receives {"conversations", "dropped"} counts for non-streaming datasets."""
    is_iterable = is_streaming_dataset(dataset)
    roles = {
        "system": "system",
        "user": "user",
        "human": "user",
        "input": "user",
        "assistant": "assistant",
        "gpt": "assistant",
        "output": "assistant",
    }

    def _convo_rows(convo, column_system):
        turns = []
        for msg in convo or []:
            role = roles.get(_normalize_role_alias(msg.get("role") or msg.get("from")))
            content = _chat_turn_text(msg)
            if role is None or not content:
                continue
            if turns and turns[-1][0] == role:
                turns[-1][1] = f"{turns[-1][1]}\n\n{content}"
            else:
                turns.append([role, content])
        if (
            isinstance(column_system, str)
            and column_system.strip()
            and not (turns and turns[0][0] == "system")
        ):
            turns.insert(0, ["system", column_system])

        rows = []
        system = ""
        context = []
        instruction = None
        for role, content in turns:
            if role == "system":
                system = f"{system}\n\n{content}" if system else content
            elif role == "user":
                instruction = content
            elif instruction is not None:
                rows.append(
                    (
                        instruction,
                        "\n\n".join(part for part in (system, "\n".join(context)) if part),
                        content,
                    )
                )
                context += [f"User: {instruction}", f"Assistant: {content}"]
                instruction = None
        return rows

    def _convert(examples, indices = None):
        chatml_data = examples.get(chat_column) if chat_column else None
        if chatml_data is None:
            chatml_data = (
                examples.get("messages") or examples.get("conversations") or examples.get("texts")
            )

        if chatml_data is None:
            raise ValueError("No 'messages' or 'conversations' or 'texts' column found.")

        instructions = []
        outputs = []
        inputs = []
        sources = []
        column_systems = system_cells(examples, len(chatml_data))

        for index, convo, column_system in zip(
            indices or range(len(chatml_data)), chatml_data, column_systems
        ):
            for instruction, input_text, output in _convo_rows(convo, column_system):
                instructions.append(instruction)
                inputs.append(input_text)
                outputs.append(output)
                sources.append(index)

        converted = {"instruction": instructions, "input": inputs, "output": outputs}
        if indices is not None:
            converted[_SOURCE_COLUMN] = sources
        return converted

    dataset_map_kwargs = {
        "batched": True,
        "batch_size": batch_size,
        "remove_columns": dataset.column_names or list(next(iter(dataset), {})),
    }

    count = stats is not None and not is_iterable
    if not is_iterable:
        from utils.hardware import light_map_num_proc

        num_proc = light_map_num_proc(dataset, num_proc)

        dataset_map_kwargs["num_proc"] = num_proc
        dataset_map_kwargs["desc"] = "Converting ChatML to Alpaca format"
        dataset_map_kwargs["with_indices"] = count

    result = dataset.map(_convert, **dataset_map_kwargs)

    # Surface streaming column/format errors before training, not mid-iteration.
    if is_iterable:
        try:
            next(iter(result))
        except Exception as exc:
            raise ValueError(
                f"Streaming ChatML-to-Alpaca conversion failed on the first row: {exc}"
            ) from exc

    if count:
        import pyarrow.compute as pc

        answered = pc.count_distinct(result.data.column(_SOURCE_COLUMN)).as_py()
        result = result.remove_columns(_SOURCE_COLUMN)
        stats["conversations"] = len(dataset)
        stats["dropped"] = len(dataset) - answered

    return result


def convert_alpaca_to_chatml(
    dataset,
    batch_size = 1000,
    num_proc = None,
):
    is_iterable = is_streaming_dataset(dataset)

    def _convert(examples):
        conversations = []

        for i in range(len(examples["instruction"])):
            instruction = examples["instruction"][i]
            input_text = examples.get("input", [""] * len(examples["instruction"]))[i]
            output = examples["output"][i]
            instruction, input_text, output = (
                cell_text(value) for value in (instruction, input_text, output)
            )

            if input_text and input_text.strip():
                user_content = f"{instruction}\n\n{input_text}".strip()
            else:
                user_content = instruction

            convo = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": output},
            ]
            conversations.append(convo)

        return {"conversations": conversations}

    dataset_map_kwargs = {
        "batched": True,
        "batch_size": batch_size,
    }

    if not is_iterable:
        from utils.hardware import light_map_num_proc

        num_proc = light_map_num_proc(dataset, num_proc)

        dataset_map_kwargs["num_proc"] = num_proc
        dataset_map_kwargs["desc"] = "Converting Alpaca to ChatML format"

    result = dataset.map(_convert, **dataset_map_kwargs)

    # Surface streaming column/format errors before training, not mid-iteration.
    if is_iterable:
        try:
            next(iter(result))
        except Exception as exc:
            raise ValueError(
                f"Streaming Alpaca-to-ChatML conversion failed on the first row: {exc}"
            ) from exc

    return result


def _format_eta(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"
    else:
        h, remainder = divmod(int(seconds), 3600)
        m, _ = divmod(remainder, 60)
        return f"{h}h {m}m"


# huggingface_hub snapshot_download's default; caps parallel requests to one image host or the Hub.
_MAX_ROW_FETCH_WORKERS = 8


def _fetch_row_image(url):
    from io import BytesIO
    fetch = fetch_opted_in_image_bytes if private_sources_allowed() else fetch_untrusted_image_bytes
    return open_training_picture(BytesIO(fetch(url)))


def _settle_in_order(
    rows,
    task,
    record,
    num_workers,
    keeper = None,
    size = None,
):
    """record(row, future) runs in row order; future is None if serial or task(row) gives None."""
    if num_workers <= 1:
        for row in rows:
            record(row, None)
        return
    with contextlib.closing(_in_order(rows, task, num_workers, keeper, size)) as settled:
        for row, future in settled:
            record(row, future)


def _in_order(
    rows,
    task,
    num_workers,
    keeper = None,
    size = None,
):
    """With a keeper, only rows large enough to gain and small enough for its RAM go to a thread."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    # Settling here keeps output and first-failure log as serial; 2x workers bounds images held.
    pending = deque()

    def settled():
        row, future, ahead = pending.popleft()
        if keeper is not None:
            keeper.waiting -= ahead
        return row, future

    with ThreadPoolExecutor(max_workers = num_workers) as executor:
        try:
            for row in rows:
                ahead = 0
                if keeper is not None:
                    ahead = size(row) if keeper.has_large else 0
                    if not THREADS_FROM <= ahead <= keeper.left:
                        ahead = 0
                    # Counted first, or the rows settled here would take the room for good.
                    keeper.waiting += ahead
                    while pending and keeper.waiting > keeper.left:
                        yield settled()
                fn = task(row) if keeper is None or ahead else None
                # A fresh context copy per task: it sees the caller's account / HF cache settings.
                future = None if fn is None else executor.submit(contextvars.copy_context().run, fn)
                pending.append((row, future, ahead))
                while len(pending) > (2 * num_workers if keeper is None or keeper.has_large else 0):
                    yield settled()
            while pending:
                yield settled()
        except BaseException:
            executor.shutdown(wait = False, cancel_futures = True)
            raise


def _decode_threads():
    from utils.cpu_threads import _cpu_quota_cpus, _usable_cpus
    return min(8, _usable_cpus(), _cpu_quota_cpus() or 8)


def _decoded_bytes(
    cell,
    account,
    pictures = None,
):
    """From the headers alone; 0 if one cannot be read, so that the usual path reports it."""
    from io import BytesIO
    from PIL import Image

    total = 0
    for value in cell if isinstance(cell, list) else [cell]:
        if isinstance(value, dict):
            value = value.get("bytes") or value.get("path")
        try:
            source = (
                _picture_source(value, account, pictures)
                if isinstance(value, str)
                else contextlib.nullcontext(BytesIO(value))
            )
            with source as opened, Image.open(opened) as image:
                total += image.width * image.height * 4
        except Exception:  # noqa: BLE001
            return 0
    return total


def _read_ahead(
    dataset,
    first_image,
    keeper,
    account,
    pictures = None,
):
    """The same rows and errors as iterating, but embedded pictures are decoded on several threads."""
    from datasets import Dataset
    from datasets import Image as ImageFeature
    from PIL import Image

    num_workers = _decode_threads()
    if (
        num_workers <= 1
        or not isinstance(first_image, Image.Image)
        or first_image.width * first_image.height * 4 < THREADS_FROM
        or not isinstance(dataset, Dataset)
        or dataset.format["type"] is not None  # a transform may be unsafe on several threads
    ):
        return dataset

    def _is_picture(feature):
        feature = feature[0] if isinstance(feature, list) else getattr(feature, "feature", feature)
        return isinstance(feature, ImageFeature)

    columns = [name for name, feature in dataset.features.items() if _is_picture(feature)]
    stored = dataset.select_columns(columns).with_format("arrow")

    def _size(index):
        cells = [column[0].as_py() for column in stored[index].columns]
        return sum(_decoded_bytes(cell, account, pictures) for cell in cells)

    def _rows():
        task = lambda index: functools.partial(dataset.__getitem__, index)
        ahead = _in_order(range(len(dataset)), task, num_workers, keeper, _size)
        with contextlib.closing(ahead) as settled:
            for index, future in settled:
                yield dataset[index] if future is None else future.result()

    return _rows()


def _non_null_rows(dataset, column):
    """Reads Arrow validity so cells are never built or decoded."""
    try:
        # numpy / pandas / torch / custom formats turn nulls into values (NaN, pd.NA) the walk keeps.
        if dataset.format["type"] not in (None, "python"):
            raise TypeError("formatted dataset")
        values = dataset.with_format("arrow")[column]
        if values.null_count == 0:
            return range(len(values))
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc

        valid = pc.is_valid(values)
        if isinstance(valid, pa.ChunkedArray):
            valid = valid.combine_chunks()
        return np.flatnonzero(valid.to_numpy(zero_copy_only = False)).tolist()
    except Exception:
        return [i for i, value in enumerate(dataset[column]) if value is not None]


def _content_at_markers(text, images):
    content = []
    for i, part in enumerate(text.split("<image>")):
        if i:
            content.append({"type": "image", "image": next(images)})
        if part.strip():
            content.append({"type": "text", "text": part.strip()})
    return content


_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff")


class AmbiguousImageNameError(ValueError):
    """Rows name an image by a bare file name that several repo folders hold."""


def _refuse_ambiguous_names(matches, dataset, column, dataset_name):
    ambiguous = {name: paths for name, paths in matches.items() if len(paths) > 1}
    if not ambiguous:
        return
    # Select only this column, as decoded images are slow; a custom transform may read the others.
    rows = dataset
    if hasattr(dataset, "select_columns") and dataset.format["type"] != "custom":
        rows = dataset.select_columns([column])
    count, example = 0, None
    for row in rows:
        cell = row.get(column)
        names = cell if isinstance(cell, list) else [cell]
        name = next((n for n in names if isinstance(n, str) and n in ambiguous), None)
        if name is not None:
            count += 1
            example = example or name
    if count:
        paths = ambiguous[example]
        shown = ", ".join(paths[:5]) + (", ..." if len(paths) > 5 else "")
        raise AmbiguousImageNameError(
            f"{count:,} of {len(dataset):,} rows name an image that is in several folders of "
            f"{dataset_name}, so the right picture is unknown: '{example}' matches several files "
            f"({shown}). Use repo-relative paths in the '{column}' column, such as '{paths[0]}'."
        )


def _repo_image_lookup(dataset, column, first_image, dataset_name, revision, notify):
    """{repo path or bare file name: repo path} when the column names Hub repo files, else None."""
    if (
        not isinstance(first_image, str)
        or first_image.startswith(("http://", "https://"))
        or is_network_share(first_image)
        or os.path.exists(first_image)
        or not dataset_name
    ):
        return None
    try:
        from huggingface_hub import HfApi

        notify("Resolving image filenames from HF repo...")
        logger.info(
            f"🔍 Image column contains bare filenames (e.g. '{first_image}') — building repo lookup..."
        )
        repo_files = HfApi().list_repo_files(dataset_name, repo_type = "dataset", revision = revision)
    except Exception as e:
        logger.info(f"⚠️ Failed to build HF repo image lookup: {e}")
        return None

    images = [f for f in repo_files if f.lower().endswith(_IMAGE_EXTS)]
    matches = {}
    for f in images:
        matches.setdefault(os.path.basename(f), []).append(f)
    # An exact repo path means only itself.
    matches.update((f, [f]) for f in images)
    _refuse_ambiguous_names(matches, dataset, column, dataset_name)

    lookup = {name: paths[0] for name, paths in matches.items()}
    if first_image in lookup:
        logger.info(
            f"✅ Matched {len(images)} image files in repo (e.g. '{first_image}' → '{lookup[first_image]}')"
        )
    else:
        logger.info(
            f"⚠️ Built lookup with {len(images)} images but '{first_image}' not found; unmatched filenames use local paths"
        )
    return lookup


def _number_text(value, as_label):
    if as_label and isinstance(value, int):
        return as_label(value) if value >= 0 else ""
    return cell_text(value)


def _shows_choices(dataset, question_column, text_column, as_label):
    """(question, row, answer) -> question, with the row's options when the answer is only the name of one."""
    from core.training.grpo import find_choices, show_named_choice

    features = getattr(dataset, "features", None) or {}
    # Reading the answers must not open the pictures of picture options.
    dataset = dataset.select_columns(
        [name for name in dataset.column_names if "Image(" not in repr(features.get(name))]
    )
    # A label's names are in the answer text, not in the numbers of its column.
    found = [
        (columns, None if as_label else kind)
        for columns, kind in find_choices(dataset, text_column, (question_column,))
    ]
    named = [choice for choice in found if choice[1]]
    if not named and len(found) != 1:
        return lambda question, row, answer: question
    columns, kind = (named or found)[0]
    return lambda question, row, answer: show_named_choice(question, row, columns, kind, answer)


def convert_to_vlm_format(
    dataset,
    instruction = None,
    text_column = "text",
    image_column = "image",
    dataset_name = None,
    progress_callback = None,
    dataset_revision = None,
    seed = 3407,
    system_column = None,
    pictures = None,
    left_out = None,
):
    """Returns a list, not a Dataset, so PIL Images are preserved; `left_out` takes a warning for the page."""
    from utils.account_context import current_account
    from .format_detection import first_cell
    from .vlm_processing import empty_question_instruction, generate_smart_vlm_instruction

    account = current_account()

    def _notify(msg):
        if progress_callback:
            progress_callback(status_message = msg)

    if instruction is None:
        instruction_info = generate_smart_vlm_instruction(
            dataset,
            text_column = text_column,
            image_column = image_column,
            dataset_name = dataset_name,
        )

        instruction = instruction_info["instruction"]
        instruction_column = instruction_info.get("instruction_column")
        uses_dynamic = instruction_info["uses_dynamic_instruction"]

        logger.info(f"📝 Auto-detected instruction type: {instruction_info['instruction_type']}")
        logger.info(f"📝 Confidence: {instruction_info['confidence']:.2f}")
        if not uses_dynamic:
            logger.info(f"📝 Using instruction: '{instruction}'")
        else:
            logger.info(f"📝 Using dynamic instructions from column: '{instruction_column}'")
    else:
        instruction_column = None
        uses_dynamic = False

    as_label = getattr((getattr(dataset, "features", None) or {}).get(text_column), "int2str", None)
    if uses_dynamic and instruction_column:
        show_choices = _shows_choices(dataset, instruction_column, text_column, as_label)
    _repo_files = {}  # name -> downloaded file, so that reading a picture again asks no server

    def _fetch_repo_image(name):
        if name in _repo_files:
            return open_training_picture(_repo_files[name])
        from huggingface_hub import hf_hub_download
        from utils.hf_cache_settings import active_hf_hub_cache

        local_path = hf_hub_download(
            dataset_name,
            _image_lookup[name],
            repo_type = "dataset",
            revision = dataset_revision,
            cache_dir = active_hf_hub_cache(),
        )
        _repo_files[name] = local_path
        return open_training_picture(local_path)

    def _load_image(image_data):
        if isinstance(image_data, str):
            if image_data.startswith(("http://", "https://")):
                return _fetch_row_image(image_data)
            if _image_lookup is not None and image_data in _image_lookup:
                return _fetch_repo_image(image_data)
            with _picture_source(image_data, account, pictures) as source:
                return open_training_picture(source)
        if image_data is None:
            raise _RowProblem("The row has no image")
        return image_data

    def _load_images(cell):
        return [_load_image(image_data) for image_data in cell]

    def _convert_single_sample(
        sample,
        index,
        fetched = None,
    ):
        image_data = sample[image_column]
        is_image_list = isinstance(image_data, list)
        if is_image_list:
            images = fetched if fetched is not None else _load_images(image_data)
            if not images:
                raise _RowProblem("The row has no image")
        else:
            images = [fetched if fetched is not None else _load_image(image_data)]
        if not has_urls:
            for k, image in enumerate(images):
                _reader.mark(image, index, k, image_data)

        text_data = sample[text_column]
        if isinstance(text_data, list) and len(text_data) > 0:
            import random
            text_data = random.Random(f"{seed}:{index}").choice(text_data)
        if isinstance(text_data, (int, float)):
            text_data = _number_text(text_data, as_label)
            if not text_data:
                raise _RowProblem("The row has no text")

        if uses_dynamic and instruction_column:
            current_instruction = sample[instruction_column]
            if not isinstance(current_instruction, str) or not current_instruction.strip():
                current_instruction = empty_question_instruction(instruction_column, text_column)
            else:
                shown = show_choices(current_instruction, sample, text_data)
                # Options that are only "<image>" must not ask for more pictures than the row has.
                if shown.count("<image>") in (current_instruction.count("<image>"), len(images)):
                    current_instruction = shown
                if (
                    instruction_column == "question"
                    and sample.get("question_type") == "multi_choice"
                ):
                    choices = sample.get("choices")
                    if isinstance(choices, list) and all(isinstance(c, str) for c in choices):
                        if text_data in choices and "choices:" not in current_instruction.lower():
                            current_instruction += "\nChoices:\n" + "\n".join(choices)
        else:
            current_instruction = instruction

        marker_count = current_instruction.count("<image>") if is_image_list else 0
        if marker_count not in (0, len(images)):
            raise _RowProblem(
                f"Image list has {len(images)} images but the question has "
                f"{marker_count} <image> placeholders"
            )
        if marker_count:
            content = _content_at_markers(current_instruction, iter(images))
        else:
            content = [
                {"type": "text", "text": current_instruction},
                *({"type": "image", "image": image} for image in images),
            ]
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": text_data}]},
        ]

        return {"messages": _with_system_column(messages, sample.get(system_column))}

    given = total = len(dataset)
    page_reason = ""
    first_image = first_cell(dataset, image_column)
    image_lists = isinstance(first_image, list)
    if image_lists:
        first_image = next(image for image in first_image if image is not None)
    has_urls = isinstance(first_image, str) and first_image.startswith(("http://", "https://"))

    if has_urls:
        with_image = (
            [i for i, cell in enumerate(dataset[image_column]) if cell]
            if image_lists
            else _non_null_rows(dataset, image_column)
        )
        if len(with_image) < total:
            logger.info(f"Skipping {total - len(with_image)}/{total} rows without an image")
            page_reason = " First failure: The row has no image"
            dataset = dataset.select(with_image)
            total = len(with_image)

    # A null caption would render as the word "None" in the assistant turn.
    with_text = _non_null_rows(dataset, text_column)
    first_text = first_cell(dataset.select_columns([text_column]), text_column)
    if isinstance(first_text, (int, float)):
        # Here, not per row: a URL dataset would count them as broken pictures.
        with_text = [
            i for i, cell in enumerate(dataset[text_column]) if _number_text(cell, as_label)
        ]
    if len(with_text) < total:
        logger.info(f"Skipping {total - len(with_text)}/{total} rows without text")
        page_reason = page_reason or " First failure: The row has no text"
        dataset = dataset.select(with_text)
        total = len(with_text)
    if isinstance(first_text, list) and any(isinstance(item, dict) for item in first_text):
        raise ValueError(f"Column '{text_column}' holds lists of records, not text")

    _image_lookup = _repo_image_lookup(
        dataset,
        image_column,
        first_image,
        dataset_name if pictures is None else None,
        dataset_revision,
        _notify,
    )

    PROBE_SIZE = 200
    MAX_FAIL_RATE = 0.3

    probe_images = {}

    if has_urls and total > PROBE_SIZE:
        import time
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from utils.hardware import safe_thread_num_proc

        num_workers = safe_thread_num_proc()
        _notify(f"Probing {PROBE_SIZE} image URLs with {num_workers} workers...")
        logger.info(f"🔍 Probing {PROBE_SIZE}/{total} image URLs with {num_workers} workers...")

        probe_samples = [dataset[i] for i in range(PROBE_SIZE)]
        probe_ok = 0
        probe_fail = 0
        probe_start = time.time()

        def _probe_sample(index, sample):
            url = sample[image_column]
            if isinstance(url, list):
                probe_images[index] = _load_images(url)
            elif isinstance(url, str) and url.startswith(("http://", "https://")):
                probe_images[index] = _fetch_row_image(url)
            return _convert_single_sample(sample, index, probe_images.get(index))

        with ThreadPoolExecutor(max_workers = num_workers) as executor:
            futures = {executor.submit(_probe_sample, i, s): s for i, s in enumerate(probe_samples)}
            for future in as_completed(futures):
                try:
                    future.result()
                    probe_ok += 1
                except Exception:
                    probe_fail += 1

        probe_elapsed = time.time() - probe_start
        probe_total = probe_ok + probe_fail
        fail_rate = probe_fail / probe_total if probe_total > 0 else 0
        throughput = probe_total / probe_elapsed if probe_elapsed > 0 else 0

        if fail_rate >= MAX_FAIL_RATE:
            issues = [
                f"{fail_rate:.0%} of the first {PROBE_SIZE} image URLs failed to download ({probe_fail}/{probe_total})",
                "Images are external URLs, not embedded in the dataset",
            ]
            friendly = None
            try:
                from .llm_assist import llm_generate_dataset_warning
                friendly = llm_generate_dataset_warning(
                    issues,
                    dataset_name = dataset_name,
                    modality = "vision",
                    column_names = [image_column, text_column],
                )
            except Exception:
                pass
            msg = friendly or (
                f"⚠️ {fail_rate:.0%} of the first {PROBE_SIZE} images failed to download "
                f"({probe_fail}/{probe_total}). "
                "This dataset has too many broken or unreachable image URLs. "
                "Consider using a dataset with embedded images instead."
            )
            logger.info(msg)
            _notify(msg)
            raise ValueError(msg)

        remaining = total - PROBE_SIZE
        estimated_seconds = remaining / throughput if throughput > 0 else 0
        eta_str = _format_eta(estimated_seconds)

        info_msg = (
            f"Downloading {total:,} images ({num_workers} workers, ~{throughput:.1f} img/s). "
            f"Estimated time: ~{eta_str}"
        )
        if probe_fail > 0:
            info_msg += f" | {fail_rate:.0%} broken URLs will be skipped"

        logger.info(
            f"✅ Probe passed: {probe_ok}/{probe_total} ok, {probe_fail} failed ({fail_rate:.0%}), {throughput:.1f} img/s"
        )
        logger.info(f"⏱️ Estimated time for {total:,} samples: ~{eta_str}")
        _notify(info_msg)

    from tqdm import tqdm

    logger.info(f"🔄 Converting {total} samples to VLM format...")
    converted_list = [] if has_urls else PictureKeeper()
    _reader = None if has_urls else cell_reader(dataset, image_column, _load_image)
    failed_count = 0
    first_failure = ""

    if has_urls:
        import time
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from utils.hardware import safe_thread_num_proc

        num_workers = safe_thread_num_proc()
        batch_size = 500
        start_time = time.time()

        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_samples = [dataset[i] for i in range(batch_start, batch_end)]

            with ThreadPoolExecutor(max_workers = num_workers) as executor:
                futures = {
                    executor.submit(
                        _convert_single_sample,
                        s,
                        batch_start + i,
                        probe_images.pop(batch_start + i, None),
                    ): i
                    for i, s in enumerate(batch_samples)
                }
                batch_results = [None] * len(batch_samples)
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        batch_results[idx] = future.result()
                    except Exception as e:
                        failed_count += 1
                        if failed_count == 1:
                            first_failure = f" First failure: {str(e)[:300]}"
                            page_reason = page_reason or _page_reason(e)
                            logger.info(f"First VLM conversion failure: {type(e).__name__}: {e}")

            converted_list.extend(r for r in batch_results if r is not None)

            elapsed = time.time() - start_time
            done = batch_end
            rate = done / elapsed if elapsed > 0 else 0
            remaining_time = (total - done) / rate if rate > 0 else 0
            eta_str = _format_eta(remaining_time)
            progress_msg = f"Downloading images: {done:,}/{total:,} ({done*100//total}%) | ~{eta_str} remaining | {failed_count} skipped"
            logger.info(
                f"  [{done}/{total}] {rate:.1f} img/s, {failed_count} failed, ETA {eta_str}"
            )
            _notify(progress_msg)
    else:
        pbar = tqdm(
            _read_ahead(dataset, first_image, converted_list, account, pictures),
            total = total,
            desc = "Converting VLM samples",
            unit = "sample",
            **_quiet_bar_kwargs(),
        )

        def _record(row, future = None):
            nonlocal failed_count, first_failure, page_reason
            index, sample = row
            try:
                fetched = future.result() if future is not None else None
                converted_list.add(_convert_single_sample(sample, index, fetched))
            except Exception as e:
                failed_count += 1
                if failed_count == 1:
                    first_failure = f" First failure: {str(e)[:300]}"
                    page_reason = page_reason or _page_reason(e)
                    logger.info(f"First VLM conversion failure: {type(e).__name__}: {e}")
            pbar.set_postfix(ok = len(converted_list), failed = failed_count, refresh = False)

        num_workers, keeper = 1, None
        if _image_lookup is not None:
            from utils.hardware import safe_thread_num_proc
            num_workers = min(safe_thread_num_proc(), _MAX_ROW_FETCH_WORKERS)
        elif isinstance(first_image, str):
            num_workers, keeper = _decode_threads(), converted_list

        def _load(row):
            name = row[1][image_column]
            if isinstance(name, list):
                return functools.partial(_load_images, name)
            if isinstance(name, str):
                return functools.partial(_load_image, name)
            return None

        try:
            _settle_in_order(
                enumerate(pbar),
                _load,
                _record,
                num_workers,
                keeper,
                lambda row: _decoded_bytes(row[1][image_column], account, pictures),
            )
        finally:
            pbar.close()

    if failed_count > 0:
        fail_rate = failed_count / total
        logger.info(
            f"⚠️ Skipped {failed_count}/{total} ({fail_rate:.0%}) samples with broken/unreachable images"
        )
        # Small URL datasets skip the probe, so check the fail rate here.
        if has_urls and fail_rate >= MAX_FAIL_RATE:
            issues = [
                f"{fail_rate:.0%} of images failed to download ({failed_count}/{total})",
                "Images are external URLs, not embedded in the dataset",
            ]
            friendly = None
            try:
                from .llm_assist import llm_generate_dataset_warning
                friendly = llm_generate_dataset_warning(
                    issues,
                    dataset_name = dataset_name,
                    modality = "vision",
                    column_names = [image_column, text_column],
                )
            except Exception:
                pass
            msg = friendly or (
                f"⚠️ {fail_rate:.0%} of images failed to download ({failed_count}/{total}). "
                "This dataset has too many broken or unreachable image URLs. "
                "Consider using a dataset with embedded images instead."
            )
            _notify(msg)
            raise ValueError(msg)

    if len(converted_list) == 0:
        issues = [
            f"All {total} samples failed during VLM conversion — no usable images found",
            f"Image column '{image_column}' may contain URLs that are no longer accessible, "
            "or local file paths that don't exist",
        ]
        friendly = None
        try:
            from .llm_assist import llm_generate_dataset_warning
            friendly = llm_generate_dataset_warning(
                issues,
                dataset_name = dataset_name,
                modality = "vision",
                column_names = [image_column, text_column],
            )
        except Exception:
            pass
        raise ValueError(
            friendly
            or (
                f"All {total} samples failed during VLM conversion — no usable images found. "
                "This dataset may contain only image URLs that are no longer accessible."
            )
            + (first_failure or page_reason)
        )

    if len(converted_list) < given and left_out is not None:
        left_out.append(f"Left out {given - len(converted_list):,} of {given:,} rows.{page_reason}")

    logger.info(f"✅ Converted {len(converted_list)}/{total} samples")
    _notify(f"Converted {len(converted_list):,}/{total:,} images successfully")

    return converted_list if has_urls else converted_list.finish()


# A playlist saved as clip.mp4 would make FFmpeg fetch its URLs, bypassing the remote-media guard.
_PLAYLIST_HEADS = (b"#EXTM3U", b"<", b"ffconcat", b"\xef\xbb\xbf", b" ", b"\t", b"\r", b"\n")


def _refuse_hub_playlist(local_path, name):
    try:
        with open(local_path, "rb") as handle:
            head = handle.read(64)
    except OSError:
        return local_path  # unreadable: the decoder reports it
    if head.startswith(_PLAYLIST_HEADS):
        raise ValueError(f"'{name}' is a playlist or text document, not a media file.")
    return local_path


class _HubClips:
    def __init__(
        self,
        dataset_name,
        revision = None,
    ):
        self.repo, self.revision, self.files, self.listed = dataset_name, revision, None, False
        if (
            not isinstance(dataset_name, str)
            or dataset_name.count("/") != 1
            or os.path.exists(dataset_name)
        ):
            self.repo = None

    def resolve(self, path):
        if self.repo is None or os.path.exists(path) or "://" in path or os.path.isabs(path):
            return None
        if self.files is None:
            from huggingface_hub import HfApi

            from .format_detection import _VIDEO_EXTENSIONS

            self.files, ambiguous = {}, {}
            try:
                repo_files = HfApi().list_repo_files(
                    self.repo, repo_type = "dataset", revision = self.revision
                )
                self.listed = True
            except Exception as e:  # noqa: BLE001 -- not a Hub repo or offline: paths stay local
                logger.info(f"Could not list {self.repo} to resolve video filenames: {e}")
                repo_files = []
            for f in repo_files:
                if f.lower().endswith(_VIDEO_EXTENSIONS + (".webm",)):
                    ambiguous.setdefault(os.path.basename(f), []).append(f)
            for f in repo_files:
                if f.lower().endswith(_VIDEO_EXTENSIONS + (".webm",)):
                    name = os.path.basename(f)
                    # A name in several folders resolves to its list, refused below: one copy is a guess.
                    self.files.setdefault(name, f if len(ambiguous[name]) == 1 else ambiguous[name])
                    self.files[f] = f
        from huggingface_hub import hf_hub_download

        from utils.hf_cache_settings import active_hf_hub_cache

        if path not in self.files:
            if self.listed:
                return None
            # Offline: an exact repo path may still be in the cache.
            try:
                cached = hf_hub_download(
                    self.repo,
                    path,
                    repo_type = "dataset",
                    revision = self.revision,
                    cache_dir = active_hf_hub_cache(),
                    local_files_only = True,
                )
            except Exception:  # noqa: BLE001 -- not cached: the path stays local
                return None
            return _refuse_hub_playlist(cached, path)
        if isinstance(self.files[path], list):
            raise ValueError(
                f"Video '{path}' matches several files in {self.repo} ({', '.join(self.files[path])}); "
                "use the repo-relative path."
            )
        return _refuse_hub_playlist(
            hf_hub_download(
                self.repo,
                self.files[path],
                repo_type = "dataset",
                revision = self.revision,
                cache_dir = active_hf_hub_cache(),
            ),
            path,
        )


def _own_video_part(
    video,
    account,
    hub = None,
):
    from .format_detection import encoded_video

    video = encoded_video(video)
    embedded = isinstance(video, dict) and bool(video.get("bytes"))
    if isinstance(video, dict):
        video = video.get("path")
    # Before any stat: probing a UNC path can already contact the share.
    if isinstance(video, str) and is_network_share(video) and not private_sources_allowed():
        raise OSError(
            f"Refusing a video path on a network share: {video}. "
            "Set UNSLOTH_ALLOW_PRIVATE_URL_FETCH=1 to load videos from shares you trust."
        )
    # An embedded clip's path is often just its original filename, with no file behind it.
    if embedded and not (isinstance(video, str) and os.path.isfile(video)):
        resolved = (
            hub.resolve(video)
            if hub is not None and isinstance(video, str) and video.strip()
            else None
        )
        if resolved is not None:
            return resolved
        raise ValueError(
            "A video is stored as embedded bytes with no readable file path; training reads clips from "
            "files, so save the clips to files and point the column at their paths."
        )
    if not isinstance(video, str) or not video.strip():
        raise ValueError("Row has no video")
    if video.strip().lower().startswith(("http://", "https://")):
        # The collator would fetch it unguarded; the image fetchers' 64 MB cap does not fit clips.
        raise ValueError(
            f"Remote video URLs are not fetched for training: {video}. "
            "Download the clips and point the column at local files or a Hub dataset."
        )
    resolved = hub.resolve(video) if hub is not None else None
    if resolved is not None:
        return resolved
    opened = [] if account.is_owner else list(_opened_paths(video))
    for path in opened or [video]:
        _own_image_path(path, account)
    return video


def own_message_videos(
    rows,
    dataset_name = None,
    dataset_revision = None,
):
    from utils.account_context import current_account
    from .format_detection import video_parts

    account = current_account()
    hub = _HubClips(dataset_name, dataset_revision)
    rows = [row for row in rows]
    for row in rows:
        if not isinstance(row.get("messages"), list):
            continue
        for message in row["messages"]:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            # Arrow fills absent keys with None; templates and the collator read key presence.
            content[:] = [
                {k: v for k, v in part.items() if v is not None} if isinstance(part, dict) else part
                for part in content
            ]
        for part in video_parts(row["messages"]):
            part["video"] = _own_video_part(part["video"], account, hub)
    return rows


_AUDIO_KEYS = ("audio", "audio_url")
_VIDEO_KEYS = ("video", "video_url", "input_video")
_PART_MEDIA_KEYS = ("image", "image_url", *_VIDEO_KEYS, *_AUDIO_KEYS)
# Only the MLX collator opens clips from a column beside the messages.
_READS_VIDEO_COLUMNS = sys.platform == "darwin"
_PROTOCOL = re.compile(r"[A-Za-z0-9+.-]{2,}:|subfile,")


def _refuse_media(path):
    from utils.security.dataset_media import MediaPathRefused
    raise MediaPathRefused(f"Dataset media path is not readable by this account: {path}")


def _file_uri_path(uri):
    """Must stay equal to unsloth_zoo's resolve_file_uri_to_path."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    parsed = urlparse(uri)
    host, path = parsed.netloc, parsed.path
    if len(host) == 2 and host[0].isalpha() and host[1] in ":|":
        host, path = "", f"/{host}{path}"
    if host not in ("", "localhost"):
        return uri
    return url2pathname(path) or uri


def _opened_paths(text, audio = False):
    """Exact text only: the collator does not trim or lowercase, so other URL spellings are file names."""
    if text.startswith(("http://", "https://")):
        return
    # Windows folds `..` even after a missing folder.
    if text.startswith("data:") and ".." not in text:
        if audio:
            _refuse_inline_playlist(text)
        return
    path = _file_uri_path(text) if text.startswith("file://") else text
    if _PROTOCOL.match(path):
        _refuse_media(text)
    yield path
    # ffmpeg opens the rest of the URI undecoded.
    if audio and path != text:
        if not re.match(r"/+[A-Za-z][:|]", text[7:]):
            yield text[7:]
        # Windows folds the text as written, so it can open another file.
        elif re.search(r"[\\/]\.\.[. ]*[\\/]", text):
            _refuse_media(text)


def _refuse_inline_playlist(uri):
    import base64
    payload = re.match(r"data:[^,]*;base64,((?:[A-Za-z0-9+/]{4}){1,16})", uri)
    if payload is None or base64.b64decode(payload.group(1)).startswith(_PLAYLIST_HEADS):
        _refuse_media(uri[:64])


def _local_media_paths(value, audio = False):
    if isinstance(value, (list, tuple)):
        if audio and value and isinstance(value[0], (int, float)):
            return
        for item in value:
            yield from _local_media_paths(item, audio)
        return
    if isinstance(value, dict):
        yield from _local_media_paths(value.get("url"), audio)
        yield from _local_media_paths(value.get("video"), audio)
        if not audio and isinstance(value.get("bytes"), str):
            yield from _local_media_paths(value["bytes"])
        # `path` is opened unless the collator reads embedded `array` (audio) or `bytes` (image).
        array = value.get("array")
        if audio and isinstance(array, str):
            yield from _local_media_paths(array, audio)
        elif not (array is not None if audio else value.get("bytes")):
            path = value.get("path")
            if isinstance(path, bytes):
                path = os.fsdecode(path)
                if _PROTOCOL.match(path):
                    _refuse_media(path)
            yield from _local_media_paths(path, audio)
        return
    if isinstance(value, str) and value.strip():
        yield from _opened_paths(value, audio)


def require_own_message_images(rows, videos_checked = False) -> None:
    """Managed accounts: the vision collator opens messages-row files itself, outside the typed media checks."""
    from utils.account_context import current_account

    account = current_account()
    if account.is_owner or is_streaming_dataset(rows):
        return
    for row in rows.as_stored() if isinstance(rows, VisionRows) else rows:
        if not isinstance(row, dict):
            continue
        values = [(key, row.get(key)) for key in ("images", "image", "audio")]
        if isinstance(row.get("images"), dict):
            values.append(("images", list(row["images"])))
        bare_video = False
        for column in ("messages", "conversations", "prompt", "completion"):
            messages = row.get(column)
            bare_video = bare_video or (
                column in ("prompt", "completion") and isinstance(messages, str)
            )
            for message in messages if isinstance(messages, list) else []:
                content = message.get("content") if isinstance(message, dict) else None
                for part in content if isinstance(content, list) else []:
                    if not isinstance(part, dict):
                        continue
                    found = part_media(part)
                    if found and found[0] == "image":
                        values.append(("image", found[1]))
                    checked = (
                        videos_checked and column == "messages" and part.get("type") == "video"
                    )
                    bare_video = bare_video or (
                        part.get("type") in _VIDEO_KEYS
                        and all(part.get(key) is None for key in _VIDEO_KEYS)
                    )
                    values.extend(
                        (key, part.get(key))
                        for key in _PART_MEDIA_KEYS
                        if not (checked and key == "video")
                    )
                    clip = part.get("audio")
                    if part.get("type") == "audio" and (
                        clip is None or (isinstance(clip, str) and not clip)
                    ):
                        values.extend(("audio", part.get(key)) for key in ("path", "url"))
        if _READS_VIDEO_COLUMNS:
            values.append(("videos", row.get("videos")))
            if bare_video:
                values.append(("video", row.get("video")))
        for key, value in values:
            audio = key in _AUDIO_KEYS
            for path in _local_media_paths(value, audio):
                _own_image_path(path, account)
                if audio:
                    _refuse_hub_playlist(path, path)


def convert_video_to_vlm_format(
    dataset,
    video_column,
    text_column,
    question_column = None,
    instruction = None,
    video_columns = None,
    dataset_name = None,
    dataset_revision = None,
    system_column = None,
):
    from utils.account_context import current_account

    from .format_detection import _holds_images, _is_image_value
    from .vlm_processing import empty_question_instruction

    account = current_account()
    hub = _HubClips(dataset_name, dataset_revision)
    answer_feature = (getattr(dataset, "features", None) or {}).get(text_column)
    as_label = getattr(answer_feature, "int2str", None)
    default_instruction = instruction or (
        empty_question_instruction(question_column, text_column, "video")
        if question_column
        else "Describe this video."
    )
    show_choices = None
    if question_column and getattr(dataset, "column_names", None):
        show_choices = _shows_choices(dataset, question_column, text_column, as_label)
    converted = []
    for row in dataset:
        answer = row.get(text_column)
        clip_columns = video_columns or [video_column]
        # Detection probes a few rows; an image further down would otherwise be dropped silently.
        images = [
            c
            for c, v in row.items()
            if c not in clip_columns and (_is_image_value(v) or _holds_images(v))
        ]
        if images:
            raise ValueError(
                f"Rows mix video with image columns {images}; video conversion would drop the images, "
                "so remove those columns or split the dataset."
            )
        clips = [
            row[c]
            for c in clip_columns
            if row.get(c) is not None and not (isinstance(row[c], str) and not row[c].strip())
        ]
        answer = _number_text(answer, as_label) if isinstance(answer, (int, float)) else answer
        if not clips or answer is None or not str(answer).strip():
            continue
        answer = str(answer)
        question = row.get(question_column) if question_column else None
        if not isinstance(question, str) or not question.strip():
            question = default_instruction
        elif show_choices:
            question = show_choices(question, row, answer)
        messages = [
            {
                "role": "user",
                "content": [
                    *(
                        {"type": "video", "video": _own_video_part(clip, account, hub)}
                        for clip in clips
                    ),
                    {"type": "text", "text": question},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        converted.append({"messages": _with_system_column(messages, row.get(system_column))})
    if not converted:
        raise ValueError(
            f"No rows have both a video in '{video_column}' and text in '{text_column}'"
        )
    skipped = len(dataset) - len(converted) if hasattr(dataset, "__len__") else 0
    if skipped:
        logger.info(f"Skipping {skipped} rows without a video or text")
    return converted


_KEPT_TURN_FIELDS = (
    "name",
    "tool_calls",
    "tool_call_id",
    "tool_responses",
    "reasoning",
    "reasoning_content",
    "thinking",
)


def _kept_turn_fields(msg):
    from .chat_templates import _drop_none_values, _json_cell

    fields = {key: _drop_none_values(msg[key]) for key in _KEPT_TURN_FIELDS if msg.get(key)}
    if "tool_calls" in fields:
        fields["tool_calls"] = _json_cell(fields["tool_calls"])
    return fields


def _chat_turns(conversation):
    from .format_detection import PAIR_KEYS

    turns = []
    for msg in conversation:
        # Arrow gives each turn every key, so only filled ones show the shape.
        is_pair = PAIR_KEYS <= msg.keys() and any(msg[key] is not None for key in PAIR_KEYS)
        if is_pair and not (msg.get("role") or msg.get("from")):
            turns.extend({"role": role, "content": msg[role]} for role in ("user", "assistant"))
        else:
            turns.append(msg)
    return turns


def _sharegpt_turn_text(msg):
    value, content = msg.get("value"), msg.get("content")
    for text in (value, content):
        if text and not isinstance(text, Number):
            return text
    # No text: a number in the turn's own key is the answer (0, False too); the other key's only if own is missing.
    own, other = (value, content) if msg.get("from") else (content, value)
    numbers = _numbers(own) or (_numbers(other) if own is None or own != own else [])
    return cell_text(numbers[0]) if numbers else ""


def _marker_text(msg):
    text = _sharegpt_turn_text(msg)
    if isinstance(text, list) and all(isinstance(part, dict) for part in text):
        return "\n".join(
            "<image>" if part.get("type") == "image" else part.get("text") or "" for part in text
        )
    return text


# Not HTML's <img src="a.png">.
_MEDIA_MARK = re.compile(
    r"<\|?(?:image|img|video|audio|vision)(?:[ _-]?(?:\d+|pad|start|token|placeholder|here))?\s*/?\|?>",
    re.IGNORECASE,
)
_MEDIA_COLUMN_WORDS = ("image", "images", "img", "picture", "video", "videos", "audio", "audios")
# Below this share of marked picture chats, a chat without picture and mark may have lost its picture.
_MARKED_SHARE = 0.9


def _names_media(row, skip):
    from .format_detection import _is_image_value, _is_video_value, _keyword_in_column
    for column, cell in row.items():
        if column in skip:
            continue
        named = any(_keyword_in_column(word, column) for word in _MEDIA_COLUMN_WORDS)
        for value in cell if isinstance(cell, list) else [cell]:
            if named and value or _is_image_value(value) or _is_video_value(value):
                return True
    return False


_TOOLS_LEFT_OUT = (
    "The chat template of this model does not take some of the tools or tool calls in this dataset, "
    "so they are left out of training"
)


def _plain_turns(tokenizer, turns):
    """Gemma 3 has no tool role, so tool results become user turns."""
    from .chat_templates import accepted_tool_turns

    plain = [{key: turn[key] for key in ("role", "content")} for turn in turns]
    as_user = []
    for turn in plain:
        role, content = turn["role"], turn["content"]
        if role == "function_call":
            role = "assistant"
        elif role not in ("system", "user", "assistant"):
            role = "user"
        if role == "user" and as_user and as_user[-1]["role"] == "user":
            parts = as_user[-1]["content"]
            if parts and content and parts[-1]["type"] == content[0]["type"] == "text":
                text = f"{parts[-1]['text']}\n{content[0]['text']}"
                parts[-1], content = {"type": "text", "text": text}, content[1:]
            parts += content
        else:
            as_user.append({"role": role, "content": list(content)})
    accepted = accepted_tool_turns(tokenizer, plain) or accepted_tool_turns(tokenizer, as_user)
    return accepted[0] if accepted else plain


def _vision_chat_row(new_messages, sample, system_column, tokenizer, notes):
    from .chat_templates import _row_tools, accepted_tool_turns

    messages = _with_system_column(new_messages, sample.get(system_column))
    tools = _row_tools(sample.get("tools"))
    if tokenizer is not None and (
        tools
        or any(
            len(turn) > 2 or turn["role"] not in ("system", "user", "assistant")
            for turn in messages
        )
    ):
        accepted = accepted_tool_turns(tokenizer, messages, tools)
        called = any(turn.get("tool_calls") for turn in messages)
        if (tools and not (accepted and accepted[1]) or called and not accepted) and not notes:
            notes.add(_TOOLS_LEFT_OUT)
            logger.warning(_TOOLS_LEFT_OUT)
        messages, tools = accepted or (_plain_turns(tokenizer, messages), None)
    return {"messages": messages, **({"tools": tools} if tools else {})}


def convert_sharegpt_with_images_to_vlm_format(
    dataset,
    image_column = "image",
    messages_column = "conversations",
    dataset_name = None,
    progress_callback = None,
    dataset_revision = None,
    system_column = None,
    tokenizer = None,
    pictures = None,
    left_out = None,
):
    from tqdm import tqdm
    from utils.account_context import current_account
    from .format_detection import is_text_chat

    account = current_account()
    own_tokens = [getattr(tokenizer, name, None) for name in ("image_token", "boi_token")]
    own_tokens = [str(token) for token in own_tokens if token and str(token) != "<image>"]
    _ROLE_MAP = {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "system": "system",
        **{role: role for role in ("tool", "function_call", "observation")},
    }

    def _notify(msg):
        if progress_callback:
            progress_callback(status_message = msg)

    total = len(dataset)
    first_image = None
    for sample in dataset:
        image_data = sample.get(image_column)
        if isinstance(image_data, list):
            image_data = next((image for image in image_data if image not in (None, "")), None)
        if image_data not in (None, ""):
            first_image = image_data
            break

    _image_lookup = _repo_image_lookup(
        dataset,
        image_column,
        first_image,
        dataset_name if pictures is None else None,
        dataset_revision,
        _notify,
    )

    _repo_files = {}  # name -> downloaded file, so that reading a picture again asks no server

    def _resolve_image(image_data):
        if hasattr(image_data, "size") and hasattr(image_data, "mode"):
            return image_data
        if image_data in (None, ""):
            raise _RowProblem("The row has no image")
        if isinstance(image_data, (bytes, bytearray)):
            image_data = {"bytes": image_data}
        if isinstance(image_data, str):
            if image_data.startswith(("http://", "https://")):
                return _fetch_row_image(image_data)
            elif _image_lookup is not None and image_data in _image_lookup:
                from huggingface_hub import hf_hub_download
                from utils.hf_cache_settings import active_hf_hub_cache

                local_path = _repo_files.get(image_data) or hf_hub_download(
                    dataset_name,
                    _image_lookup[image_data],
                    repo_type = "dataset",
                    revision = dataset_revision,
                    cache_dir = active_hf_hub_cache(),
                )
                _repo_files[image_data] = local_path
                return open_training_picture(local_path)
            else:
                with _picture_source(image_data, account, pictures) as source:
                    return open_training_picture(source)
        if isinstance(image_data, dict) and ("bytes" in image_data or "path" in image_data):
            if image_data.get("bytes"):
                from io import BytesIO
                return open_training_picture(BytesIO(image_data["bytes"]))
            if image_data.get("path"):
                with _picture_source(image_data["path"], account, pictures) as source:
                    return open_training_picture(source)
        raise ValueError(f"Cannot resolve image: {type(image_data)}")

    _reader = cell_reader(dataset, image_column, _resolve_image)
    empty_list_is_text = (messages_column, image_column) == ("messages", "images")
    marked = []
    tool_notes = set()

    def _convert_single_sample(index, sample):
        image_data = [] if first_image is None else sample[image_column]
        trl_text = empty_list_is_text and image_data == []
        if image_data in (None, ""):
            image_data = []
        conversation = _chat_turns(sample[messages_column])
        texts = [_marker_text(msg) for msg in conversation]
        marker_count = sum(text.count("<image>") for text in texts if isinstance(text, str))
        is_image_list = isinstance(image_data, list)
        if is_image_list:
            if not image_data and first_image is not None:
                if (
                    not is_text_chat(conversation)
                    or not trl_text
                    and (
                        any(_MEDIA_MARK.search(str(text)) for text in texts)
                        or _names_media(sample, (image_column, messages_column))
                    )
                ):
                    raise _RowProblem(
                        "The chat refers to an image or a clip, but the row has no image"
                    )
                if not any(
                    _chatml_role(turn.get("from") or turn.get("role")) == "assistant"
                    and str(text or "").strip()
                    for turn, text in zip(conversation, texts)
                ):
                    raise _RowProblem("The chat has no image and no answer")
            if marker_count not in (0, len(image_data)):
                raise _RowProblem(
                    f"Image list has {len(image_data)} images but conversation has "
                    f"{marker_count} <image> placeholders"
                )
            pil_images = [_resolve_image(image) for image in image_data]
        else:
            pil_images = [_resolve_image(image_data)]
        for k, image in enumerate(pil_images):
            _reader.mark(image, index, k, image_data)
        if pil_images:
            marked.append(marker_count > 0)

        new_messages = []
        next_images = iter(pil_images) if is_image_list else repeat(pil_images[0])
        for msg, text in zip(conversation, texts):
            role_raw = str(msg.get("from") or msg.get("role") or "")
            role = _ROLE_MAP.get(_normalize_role_alias(role_raw) or "user", role_raw.lower())

            if "<image>" in text:
                content = _content_at_markers(text, next_images)
            else:
                content = [{"type": "text", "text": text}]

            new_messages.append({"role": role, "content": content, **_kept_turn_fields(msg)})
        new_messages = _rename_turns(new_messages)

        placed = max(
            (
                sum(text.count(token) for text in texts if isinstance(text, str))
                for token in own_tokens
            ),
            default = 0,
        )
        if not marker_count and placed not in (0, len(pil_images)):
            raise _RowProblem(f"The row has {len(pil_images)} images but its text places {placed}")
        if not marker_count and not placed:
            roles = [turn["role"] for turn in new_messages]
            if "user" not in roles:
                raise _RowProblem("The chat has no user turn to put the image in")
            new_messages[roles.index("user")]["content"][:0] = [
                {"type": "image", "image": image} for image in pil_images
            ]

        row = _vision_chat_row(new_messages, sample, system_column, tokenizer, tool_notes)
        if placed and not marker_count:
            row["images"] = pil_images
        return row

    logger.info(f"🔄 Converting {total} samples from ShareGPT+image format...")
    converted_list = PictureKeeper()
    failed_count = text_count = 0
    first_failure = page_reason = ""
    unmarked_texts = []

    def _record(row, future):
        nonlocal failed_count, first_failure, page_reason, text_count
        try:
            converted_list.add(
                future.result() if future is not None else _convert_single_sample(*row)
            )
            if first_image is not None:
                cell = row[1][image_column]
                if empty_list_is_text and cell == []:
                    text_count += 1
                elif cell in (None, "", []):
                    unmarked_texts.append(len(converted_list) - 1)
        except Exception as e:
            failed_count += 1
            if failed_count == 1:
                first_failure = f" First failure: {str(e)[:300]}"
                page_reason = _page_reason(e)
                logger.info(f"⚠️ First conversion failure: {type(e).__name__}: {e}")
        pbar.set_postfix(ok = len(converted_list), failed = failed_count, refresh = False)

    num_workers, keeper = 1, None
    if _image_lookup is not None or (
        isinstance(first_image, str) and first_image.startswith(("http://", "https://"))
    ):
        from utils.hardware import safe_thread_num_proc
        num_workers = min(safe_thread_num_proc(), _MAX_ROW_FETCH_WORKERS)
    elif isinstance(first_image, (str, bytes, dict)):
        num_workers, keeper = _decode_threads(), converted_list

    pbar = tqdm(
        _read_ahead(dataset, first_image, converted_list, account, pictures),
        total = total,
        desc = "Converting ShareGPT+image",
        unit = "sample",
        **_quiet_bar_kwargs(),
    )
    try:
        _settle_in_order(
            enumerate(pbar),
            lambda row: functools.partial(_convert_single_sample, *row),
            _record,
            num_workers,
            keeper,
            lambda row: _decoded_bytes(row[1][image_column], account, pictures),
        )
    finally:
        pbar.close()

    if unmarked_texts and sum(marked) < _MARKED_SHARE * max(len(marked), 1):
        lost = set(unmarked_texts)
        converted_list.rows = [row for i, row in enumerate(converted_list.rows) if i not in lost]
        failed_count += len(lost)
        first_failure = first_failure or " First failure: The row has no image"
        page_reason = page_reason or first_failure
        unmarked_texts = []
    text_count += len(unmarked_texts)

    if failed_count > 0:
        logger.info(f"⚠️ Skipped {failed_count}/{total} ({failed_count*100//total}%) samples")

    if text_count > 0:
        logger.info(f"{text_count}/{total} samples have no image and train as text only")

    if len(converted_list) == 0:
        raise ValueError(
            f"All {total} samples failed during ShareGPT+image conversion — "
            f"no usable samples found.{first_failure}"
        )

    if first_image is not None and text_count == len(converted_list):
        raise ValueError(
            f"None of the {failed_count} samples with an image could be used, "
            f"only text chats are left.{first_failure}"
        )

    if left_out is not None:
        notes = []
        if failed_count:
            notes.append(f"Left out {failed_count:,} of {total:,} rows.{page_reason}")
        if unmarked_texts:
            notes.append(
                f"Trained as text chats, as they have no image and no <image> mark: {len(unmarked_texts):,} of {total:,} rows"
            )
        notes.extend(tool_notes)
        if notes:
            left_out.append(". ".join(notes))

    logger.info(f"✅ Converted {len(converted_list)}/{total} samples")
    _notify(f"Converted {len(converted_list):,}/{total:,} samples successfully")
    return converted_list.finish()


def convert_llava_to_vlm_format(
    dataset,
    system_column = None,
    tokenizer = None,
    pictures = None,
    left_out = None,
):
    """Llava {'type': 'image', 'index': N} blocks plus an images list become inline PIL images."""
    from PIL import Image
    from utils.account_context import current_account

    account = current_account()
    tool_notes = set()

    is_iterable = is_streaming_dataset(dataset)
    if is_iterable:
        logger.info("🔄 Converting streaming samples from Llava format to standard VLM format...")
    else:
        logger.info(
            f"🔄 Converting {len(dataset)} samples from Llava format to standard VLM format..."
        )

    def _own_picture(image):
        if isinstance(image, str):
            with _picture_source(image, account, pictures) as source:
                return open_training_picture(source)
        return image

    def _convert_single_sample(sample, index = None):
        messages = sample["messages"]
        images = sample.get("images", [])
        unindexed_image_index = 0
        explicit_image_indices = set()
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                image_index = item.get("index")
                if isinstance(image_index, int) and not isinstance(image_index, bool):
                    explicit_image_indices.add(image_index)

        new_messages = []
        for msg in messages:
            fields = _kept_turn_fields(msg) if len(msg) > 2 or "content" not in msg else {}
            message_content = msg.get("content")
            if message_content is None and fields:
                message_content = []
            if isinstance(message_content, str):
                message_content = [{"type": "text", "text": message_content}]

            new_content = []
            for item in message_content:
                if item["type"] == "image":
                    img_idx = item.get("index")
                    if img_idx is None:
                        while unindexed_image_index in explicit_image_indices:
                            unindexed_image_index += 1
                        img_idx = unindexed_image_index
                        unindexed_image_index += 1
                    if not isinstance(img_idx, int) or isinstance(img_idx, bool):
                        raise ValueError(f"Invalid Llava image index: {img_idx!r}")
                    if not 0 <= img_idx < len(images):
                        raise ValueError(
                            f"Llava image index {img_idx} is missing from a row with "
                            f"{len(images)} images"
                        )

                    pil_image = _own_picture(images[img_idx])
                    if not isinstance(pil_image, Image.Image):
                        raise ValueError(
                            f"Unsupported Llava image value at index {img_idx}: "
                            f"{type(pil_image).__name__}"
                        )

                    if index is not None:
                        reader.mark(pil_image, index, img_idx, images)
                    new_content.append({"type": "image", "image": pil_image})

                elif item["type"] == "text":
                    new_content.append({"type": "text", "text": item.get("text", "")})

            new_messages.append({"role": msg["role"], "content": new_content, **fields})

        named = _rename_turns(new_messages)
        return _vision_chat_row(named, sample, system_column, tokenizer, tool_notes)

    if is_iterable:
        remove_columns = dataset.column_names or list(next(iter(dataset), {}))
        converted_dataset = dataset.map(
            _convert_single_sample,
            remove_columns = remove_columns,
        )
        try:
            next(iter(converted_dataset), None)
        except Exception as exc:
            raise ValueError(f"Streaming Llava conversion failed on the first row: {exc}") from exc
        if left_out is not None:
            left_out.extend(tool_notes)
        logger.info("✅ Configured streaming Llava conversion")
        return converted_dataset

    keeper = PictureKeeper()
    reader = cell_reader(dataset, "images", _own_picture)

    first_image = next(
        (image for row in dataset for image in row.get("images") or () if image is not None), None
    )
    _settle_in_order(
        enumerate(_read_ahead(dataset, first_image, keeper, account, pictures)),
        lambda row: functools.partial(_convert_single_sample, row[1], row[0]),
        lambda row, future: keeper.add(
            _convert_single_sample(row[1], row[0]) if future is None else future.result()
        ),
        _decode_threads() if isinstance(first_image, str) else 1,
        keeper,
        lambda row: _decoded_bytes(row[1].get("images"), account, pictures),
    )
    if left_out is not None:
        left_out.extend(tool_notes)
    logger.info(f"✅ Converted {len(keeper)} samples")
    return keeper.finish()
