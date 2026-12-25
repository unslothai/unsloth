# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Completion-only masking for CUDA and MLX: explicit dataset markers if requested, else template
detection with manual markers as fallback; candidates are checked on a chat-template probe."""

from .iterable import is_streaming_dataset
from .model_mappings import (
    MODEL_TO_TEMPLATE_MAPPER,
    TEMPLATE_TO_RESPONSES_MAPPER,
    is_gpt_oss_model_name,
)


def lookup_manual_markers(model_name):
    """Return (template_name, instruction_part, response_part) from the
    manual template table, with None parts when the model or template is
    not mapped."""
    template = MODEL_TO_TEMPLATE_MAPPER.get((model_name or "").lower())
    markers = TEMPLATE_TO_RESPONSES_MAPPER.get(template) if template else None
    if markers:
        return template, markers["instruction"], markers["response"]
    return template, None, None


def count_truncated_drops(rows, kept_rows, max_length):
    """Rows masking dropped (rows minus kept_rows) that had been truncated at max_length."""
    from collections import Counter

    kept = Counter(map(tuple, kept_rows))
    cut = 0
    for row in rows:
        key = tuple(row)
        if kept[key]:
            kept[key] -= 1
        elif len(row) >= max_length:
            cut += 1
    return cut


def truncated_drop_cause(cut, dropped, max_length):
    """Error text when dropped rows reached the context length, or None when none did."""
    if not cut:
        return None
    # Reaching the cap suggests truncation but does not prove it, so the template advice stays as the fallback.
    cause = (
        f"{cut} of them reach the context length ({max_length} tokens), so truncation most likely "
        f"cut off their response: raise the context length or shorten those rows."
    )
    if dropped > cut:
        cause += (
            f" For the other {dropped - cut}, this model's response template was not found, so "
            f"'Train on completions' should be turned off for this dataset."
        )
    else:
        cause += (
            " If they are not that long, this model's response template was not found, so "
            "'Train on completions' should be turned off for this dataset."
        )
    return cause


def _text_follower(inner):
    """follows_text(ids, i): ids[i] comes after ordinary text, not a special token or the row start."""
    vocab = inner.get_added_vocab() if hasattr(inner, "get_added_vocab") else {}
    specials = set(vocab.values()) | set(getattr(inner, "all_special_ids", None) or [])
    blank = {}

    def is_blank(token):
        if token not in blank:
            try:
                blank[token] = not inner.decode([token]).strip()
            except Exception:
                blank[token] = False
        return blank[token]

    def follows_text(ids, i):
        k = i - 1
        while k >= 0 and ids[k] not in specials and is_blank(ids[k]):
            k -= 1
        return k >= 0 and ids[k] not in specials, k

    return specials, is_blank, follows_text


_TURN_PAIRS = (("<|turn>", "<turn|>"), ("<start_of_turn>", "<end_of_turn>"))


def _tool_block_rules(inner):
    """(opens_block(ids, i), block_end(ids, start, limit, end_id)) for tool results rendered in the model turn."""
    vocab = inner.get_added_vocab() if hasattr(inner, "get_added_vocab") else {}
    specials, is_blank, follows_text = _text_follower(inner)
    pairs = [(vocab[a], vocab[b]) for a, b in _TURN_PAIRS if a in vocab and b in vocab]
    openers = {a for a, _ in pairs}
    closers = {b for _, b in pairs}
    bos = getattr(inner, "bos_token_id", None)

    def opens_block(ids, i):
        if not follows_text(ids, i)[0]:
            return True
        # A tool result with no call before it may follow the model header or earlier reply text.
        try:
            return inner.decode(ids[i + 1 : i + 17]).lstrip().startswith("response:")
        except Exception:
            return False

    def boundary(ids, start, stop):
        """First <bos> or completed turn after start: the block was never answered."""
        found = stop
        if bos is not None:
            try:
                found = ids.index(bos, start + 1, found)
            except ValueError:
                pass
        for opener in openers:
            j = start
            while True:
                try:
                    j = ids.index(opener, j + 1, found)
                except ValueError:
                    break
                k = j - 1
                while k > start and ids[k] not in specials and is_blank(ids[k]):
                    k -= 1
                if k == start or ids[k] in closers:
                    found = j
                    break
        return found

    def block_end(ids, start, limit, end_id):
        """(index, closed): the block's closer, else where its unanswered span stops."""
        try:
            end = ids.index(end_id, start + 1, limit)
        except ValueError:
            end = limit
        stop = boundary(ids, start, end)
        return (end, True) if stop == end and end < limit else (stop, False)

    return opens_block, block_end


def _ints(values):
    """A row (list, array or tensor) as a list of Python ints, so set lookups and comparisons hold."""
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _lengths(seq_lengths):
    """A row's packed document lengths as a list of ints (they may come as an array or tensor)."""
    if seq_lengths is None:
        return []
    return [int(length) for length in _ints(seq_lengths)]


def _any_row(dataset, check):
    """False only if ``check(ids, starts)`` is False for every stored batch: ``ids`` are the token ids of its rows
    one after the other, ``starts`` where each row begins. NumPy over the stored table, no Python lists."""
    import numpy as np
    import pyarrow as pa
    from datasets import Dataset

    if not isinstance(dataset, Dataset) or dataset.format["type"] == "custom":
        return True
    try:
        batches = dataset.select_columns(["input_ids"]).with_format("arrow")
        for table in batches.iter(batch_size = 1000):
            # Selected rows come as one chunk each.
            rows = pa.concat_arrays(table.column("input_ids").chunks)
            values = rows.flatten()
            if rows.null_count or values.null_count or not pa.types.is_integer(values.type):
                return True
            lengths = np.diff(rows.offsets.to_numpy())
            if check(values.to_numpy(), np.cumsum(lengths) - lengths):
                return True
    except (AttributeError, TypeError, ValueError, pa.ArrowException):
        return True  # an unusual column: look at every row
    return False


def _batch_lengths(batch):
    lengths = batch.get("seq_lengths")
    return [None] * len(batch["input_ids"]) if lengths is None else list(lengths)


def _documents(size, seq_lengths = None):
    """(start, stop) of each document in a row; TRL packing records their lengths in seq_lengths."""
    spans, start = [], 0
    for length in _lengths(seq_lengths) + [size]:
        stop = min(start + int(length), size)
        spans.append((start, stop))
        start = stop
        if start >= size:
            break
    return spans


def _mask_tool_responses(
    trainer,
    start_id,
    end_id,
    rules,
    names = None,
):
    opens_block, block_end = rules

    def mask(batch):
        lengths = _batch_lengths(batch)
        all_labels = []
        for input_ids, labels, seq_lengths in zip(batch["input_ids"], batch["labels"], lengths):
            input_ids = _ints(input_ids)
            if start_id in input_ids:
                labels = _ints(labels)
                for first, last in _documents(len(input_ids), seq_lengths):
                    # The template opens a tool result after a tool call; one after plain text is quoted.
                    starts = [
                        i
                        for i in range(first, last)
                        if input_ids[i] == start_id and opens_block(input_ids, i)
                    ]
                    for start, limit in zip(starts, starts[1:] + [last]):
                        end, closed = block_end(input_ids, start, limit, end_id)
                        stop = end - start if closed else end - start - 1
                        labels[start + 1 : start + 1 + stop] = [-100] * stop
            all_labels.append(labels)
        return {"labels": all_labels}

    def has_tool_result(ids, _starts):
        return bool((ids == start_id).any())

    names = [
        name
        for name in (_SPLITS if names is None else names)
        if _any_row(getattr(trainer, name, None), has_tool_result)
    ]
    return _map_labels(trainer, mask, names)


_SPLITS = ("train_dataset", "eval_dataset")


def _forged_marker_finder(inner, instruction, response):
    """Return find(ids, seq_lengths) for openers in message text (after ordinary text or in a tool response), else None."""
    vocab = inner.get_added_vocab() if hasattr(inner, "get_added_vocab") else {}
    specials, is_blank, follows_text = _text_follower(inner)
    opens_block, block_end = _tool_block_rules(inner)
    openers = set()
    for marker in (instruction, response):
        try:
            ids = list(inner(marker, add_special_tokens = False)["input_ids"])
        except Exception:
            return None
        if ids and ids[0] in specials:
            openers.add(ids[0])
    if not openers:
        return None
    tool_pairs = [
        (vocab[a], vocab[b])
        for a, b in (
            ("<|tool_response>", "<tool_response|>"),
            ("<start_function_response>", "<end_function_response>"),
        )
        if a in vocab and b in vocab
    ]

    def find_document(ids):
        hits = [i for i, token in enumerate(ids) if token in openers]
        if not hits:
            return []
        forged = set()
        for i in hits:
            after_text, k = follows_text(ids, i)
            if after_text:
                forged.add(i)
        for start_id, end_id in tool_pairs:
            starts = [i for i, token in enumerate(ids) if token == start_id and opens_block(ids, i)]
            for start, limit in zip(starts, starts[1:] + [len(ids)]):
                end, closed = block_end(ids, start, limit, end_id)
                if closed:
                    forged.update(i for i in hits if start < i < end)
        return sorted(forged)

    def find(ids, seq_lengths = None):
        # Packed rows: each document starts its own turns.
        return [
            start + i
            for start, stop in _documents(len(ids), seq_lengths)
            for i in find_document(ids[start:stop])
        ]

    def may_find(ids, starts):
        """Whether find() can return anything for these rows. Packed documents are not told apart: it may say yes
        where find() says no, never the other way round."""
        import numpy as np

        hits = np.flatnonzero(np.isin(ids, list(openers)))
        if not len(hits):
            return False
        if any((ids == start_id).any() for start_id, _ in tool_pairs):
            return True
        first = starts[np.searchsorted(starts, hits, side = "right") - 1]
        k = hits - 1
        while len(k):
            inside = k >= first
            k, first = k[inside], first[inside]
            tokens = ids[k]
            text = ~np.isin(tokens, list(specials))
            k, first, tokens = k[text], first[text], tokens[text]
            blank = [token for token in np.unique(tokens).tolist() if is_blank(token)]
            spaces = np.isin(tokens, blank)
            if not spaces.all():
                return True
            k = k - 1
        return False

    find.may_find = may_find
    return find


def resolved_markers(processor, instruction, response):
    if instruction is not None:
        return instruction, response
    inner = getattr(processor, "tokenizer", processor)
    if hasattr(inner, "_unsloth_input_part") and hasattr(inner, "_unsloth_output_part"):
        return inner._unsloth_input_part, inner._unsloth_output_part
    from unsloth_zoo.dataset_utils import get_chat_template_parts

    return get_chat_template_parts(processor)


def _ignore_forged_markers(train_fn, processor, inner, get_probe):
    def wrapped(trainer, **kwargs):
        before = {n: _split_columns(getattr(trainer, n, None)) for n in _SPLITS}
        masked = train_fn(trainer, **kwargs)
        after = {n: _split_columns(getattr(masked, n, None)) for n in _SPLITS}
        # A packed split whose document lengths the masker dropped can no longer be told apart by document.
        targets = [
            n
            for n in _SPLITS
            if "labels" not in before[n]
            and "labels" in after[n]
            and ("seq_lengths" in after[n] or "seq_lengths" not in before[n])
        ]
        if not targets:
            return masked
        instruction, response = kwargs.get("instruction_part"), kwargs.get("response_part")
        pair = resolved_markers(processor, instruction, response)
        if not all(isinstance(part, str) and part for part in pair):
            return masked
        find = _forged_marker_finder(inner, *pair)
        probe = get_probe()
        # The rule must hold on a clean conversation, or this template opens turns some other way.
        if find is None or probe is None or find(list(probe["ids"])):
            return masked
        filler = list(inner(".", add_special_tokens = False)["input_ids"])
        if not filler:
            return masked
        targets = [name for name in targets if _any_row(getattr(masked, name), find.may_find)]
        if not targets:
            return masked
        from unsloth_zoo.dataset_utils import train_on_responses_only

        relabel = train_on_responses_only(
            None,
            tokenizer = processor,
            return_function = True,
            instruction_part = instruction,
            response_part = response,
        )

        def mask(batch):
            lengths = _batch_lengths(batch)
            all_labels = []
            for input_ids, labels, seq_lengths in zip(batch["input_ids"], batch["labels"], lengths):
                input_ids = _ints(input_ids)
                forged = find(input_ids, seq_lengths)
                if forged:
                    plain = list(input_ids)
                    for i in forged:
                        plain[i] = filler[0]
                    row = {"input_ids": [plain]}
                    if seq_lengths is not None:
                        row["seq_lengths"] = [_lengths(seq_lengths)]
                    fixed = relabel(row)["labels"][0]
                    fixed = fixed.tolist() if hasattr(fixed, "tolist") else list(fixed)
                    # The masker already dropped rows it left empty; one emptied here would give a NaN loss.
                    if any(label != -100 for label in fixed[1:]):
                        labels = [
                            t if label != -100 else -100 for t, label in zip(input_ids, fixed)
                        ]
                all_labels.append(labels)
            return {"labels": all_labels}

        for name in targets:
            setattr(masked, name, getattr(masked, name).map(mask, batched = True))
        return masked

    return wrapped


def _split_columns(dataset):
    if dataset is None:
        return ()
    columns = (
        next(iter(dataset), {})
        if is_streaming_dataset(dataset)
        else getattr(dataset, "column_names", None)
    )
    return columns or ()


def _map_labels(
    trainer,
    mask,
    names = None,
):
    for name in ("train_dataset", "eval_dataset") if names is None else names:
        dataset = getattr(trainer, name, None)
        if "labels" in _split_columns(dataset):
            setattr(trainer, name, dataset.map(mask, batched = True))
    return trainer


def _train_role_headers(trainer, header_ids, names):
    """Train the response header before each trained reply: with no generation prompt the model emits it itself."""
    width, first = len(header_ids), header_ids[0]

    def mask(batch):
        all_labels = []
        for input_ids, labels in zip(batch["input_ids"], batch["labels"]):
            input_ids, labels = list(input_ids), list(labels)
            i, stop = -1, len(input_ids) - width
            while True:
                try:
                    i = input_ids.index(first, i + 1, stop)
                except ValueError:
                    break
                # Only a header opening a trained reply: the reply's first token (or its tag) is trained.
                if (
                    labels[i] == -100
                    and input_ids[i : i + width] == header_ids
                    and any(label != -100 for label in labels[i + 1 : i + width + 1])
                ):
                    labels[i : i + width] = input_ids[i : i + width]
            all_labels.append(labels)
        return {"labels": all_labels}

    for name in names:
        setattr(trainer, name, getattr(trainer, name).map(mask, batched = True))
    return trainer


def _leading_special(text, specials):
    return next((s for s in specials if text.startswith(s)), "")


def _emitted_header(probe, response):
    """The part of the response marker the model writes itself, from its role token on, else ""."""
    header = (probe or {}).get("emitted_header") or ""
    role = _leading_special(header, probe["specials"]) if header.strip() else ""
    if not role:
        return ""
    # Role-only markers stop at the role token, so thinking and tool-call replies get it too.
    start = response.find(role) if response else -1
    return response[start:].rstrip(" \t") if start >= 0 else header


def _emitted_header_ids(
    probe,
    inner,
    response = None,
):
    """Token ids of the reply header the model must generate itself, else None.

    A template whose generation prompt renders nothing (Inkling 2's GGUF template) ends the
    prompt at the user turn's end, so the model writes ``<|message_model|><|content_text|>``
    itself; masked, a fine-tune learns only ``<|end_message|>`` -> end-of-sequence and replies
    with an empty message.
    """
    header = _emitted_header(probe, response)
    if not header:
        return None
    try:
        ids = list(inner(header, add_special_tokens = False)["input_ids"])
    except Exception:
        return None
    return ids or None


_PROBE_SYSTEM = "Probe system note Kq7"
_PROBE_USER = ("Probe user one Xw3", "Probe user two Jm5")
_PROBE_ASSISTANT = ("Probe answer one Zr8", "Probe answer two Vb2")


def _probe_conversation(system, user_wrap, assistant_wrap):
    messages = [{"role": "system", "content": user_wrap(_PROBE_SYSTEM)}] if system else []
    for user, assistant in zip(_PROBE_USER, _PROBE_ASSISTANT):
        messages.append({"role": "user", "content": user_wrap(user)})
        messages.append({"role": "assistant", "content": assistant_wrap(assistant)})
    return messages


def _special_texts(inner):
    try:
        added = set(inner.get_added_vocab())
    except Exception:
        added = set()
    specials = added | set(getattr(inner, "all_special_tokens", None) or [])
    return sorted((s for s in specials if isinstance(s, str) and s.strip()), key = len, reverse = True)


def _peel(text, specials):
    out = []
    while text:
        stripped = text.lstrip()
        if stripped != text:
            text = stripped
            continue
        out.append(text)
        token = next((s for s in specials if text.startswith(s)), None)
        if token is None:
            break
        text = text[len(token) :]
    return out


def build_marker_probe(processor, inner):
    render_tok = processor if getattr(processor, "chat_template", None) else inner
    if not isinstance(getattr(render_tok, "chat_template", None), str) or not callable(
        getattr(render_tok, "apply_chat_template", None)
    ):
        return None
    as_text, as_parts = (lambda s: s), (lambda s: [{"type": "text", "text": s}])
    text = messages = None
    for system in (True, False):
        for user_wrap, assistant_wrap in (
            (as_text, as_text),
            (as_parts, as_parts),
            (as_parts, as_text),
        ):
            candidate = _probe_conversation(system, user_wrap, assistant_wrap)
            try:
                rendered = render_tok.apply_chat_template(candidate, tokenize = False)
            except Exception:
                continue
            if isinstance(rendered, str) and all(
                piece in rendered for piece in _PROBE_USER + _PROBE_ASSISTANT
            ):
                text, messages = rendered, candidate
                break
        if text is not None:
            break
    if text is None:
        return None
    try:
        encoded = inner(text, add_special_tokens = False, return_offsets_mapping = True)
        ids, offsets = list(encoded["input_ids"]), [tuple(o) for o in encoded["offset_mapping"]]
    except Exception:
        return None
    if len(ids) != len(offsets) or not ids:
        return None

    def span(piece, after = 0):
        start = text.find(piece, after)
        return None if start < 0 else (start, start + len(piece))

    u1 = span(_PROBE_USER[0])
    a1 = span(_PROBE_ASSISTANT[0], u1[1])
    u2 = span(_PROBE_USER[1], a1[1] if a1 else u1[1])
    a2 = span(_PROBE_ASSISTANT[1], u2[1] if u2 else 0)
    if None in (a1, u2, a2):
        return None
    tail = text[a2[1] :]
    eot = tail.strip()
    header = ""
    emitted_header = ""
    try:
        prompt_off = render_tok.apply_chat_template(messages[:-1], tokenize = False)
        prompt_on = render_tok.apply_chat_template(
            messages[:-1], tokenize = False, add_generation_prompt = True
        )
        if prompt_on.startswith(prompt_off):
            header = prompt_on[len(prompt_off) :].strip()
        if isinstance(prompt_on, str) and prompt_on == prompt_off and text.startswith(prompt_on):
            # The model writes everything between the prompt and the reply text itself.
            emitted_header = text[len(prompt_on) : a2[0]].strip(" \t")
    except Exception:
        header = ""
    return {
        "text": text,
        "ids": ids,
        "offsets": offsets,
        "system": span(_PROBE_SYSTEM),
        "users": (u1, u2),
        "assistants": (a1, a2),
        "eot": eot,
        "eot_spans": _eot_spans(text, (a1, a2), eot),
        "instruction_gap": text[a1[1] : u2[0]],
        "response_gap": text[u2[1] : a2[0]],
        "header": header,
        "emitted_header": emitted_header,
        "specials": _special_texts(inner),
    }


def _eot_spans(text, assistants, eot):
    if not eot:
        return ()
    spans = []
    for _, end in assistants:
        start = end + len(text[end:]) - len(text[end:].lstrip())
        following = text[start:]
        shared = 0
        while shared < min(len(eot), len(following)) and eot[shared] == following[shared]:
            shared += 1
        # gpt-oss closes a non-final turn with <|end|> but the last with <|return|>: check the first token.
        spans.append((start, start + max(shared, 1)))
    return tuple(spans)


def _probe_labels(train_on_responses_only, processor, probe, instruction, response):
    kwargs = (
        {}
        if instruction is None
        else {
            "instruction_part": instruction,
            "response_part": response,
        }
    )
    mask = train_on_responses_only(None, tokenizer = processor, return_function = True, **kwargs)
    labels = mask({"input_ids": [list(probe["ids"])]})["labels"][0]
    return list(labels.tolist() if hasattr(labels, "tolist") else labels)


def marker_problems(processor, probe, instruction, response):
    if probe is None:
        return None
    try:
        from unsloth_zoo.dataset_utils import train_on_responses_only
    except Exception:
        return None
    try:
        labels = _probe_labels(train_on_responses_only, processor, probe, instruction, response)
    except Exception as e:
        return [f"they cannot be matched ({e})"]
    if len(labels) != len(probe["ids"]):
        return None
    offsets = probe["offsets"]

    def tokens(span):
        return [
            i for i, (s, e) in enumerate(offsets) if span and e > s and s < span[1] and e > span[0]
        ]

    def trained(span):
        return [labels[i] != -100 for i in tokens(span)]

    problems = []
    a1, a2 = probe["assistants"]
    if not all(trained(a1)) or not all(trained(a2)):
        problems.append("assistant replies would not be fully trained")
    if any(trained(probe["system"])) or any(any(trained(u)) for u in probe["users"]):
        problems.append("user or system text would be trained")

    def eot_tokens(span):
        # The shared prefix can end mid-token (Phi-3.5 "<|end|>\n<|"): only the first token may overrun it.
        found = tokens(span)
        return [i for k, i in enumerate(found) if k == 0 or offsets[i][1] <= span[1]]

    text = probe["text"]
    missed = [
        text[slice(*offsets[i])]
        for span in probe["eot_spans"]
        for i in eot_tokens(span)
        if labels[i] == -100
    ]
    if missed:
        problems.append(
            f"end-of-turn tokens ({''.join(dict.fromkeys(missed))}) would not be trained"
        )
    return problems


def _only_specials(text, specials):
    while text:
        token = next((s for s in specials if text.startswith(s)), None)
        if token is None:
            return False
        text = text[len(token) :]
    return True


def _role_only(instruction, response, probe):
    """Strip a content tag both markers share: the generation prompt stops at the role token."""
    header = probe["header"] if probe else ""
    if probe and not header:
        # No generation prompt: the role token opens the header the model writes itself.
        header = _leading_special(probe.get("emitted_header") or "", probe["specials"])
        start = response.find(header) if header else -1
        if start > 0 and _only_specials(response[:start], probe["specials"]):
            # Glued markers open with the previous turn's end, which the role-only pair leaves out.
            response = response[start:]
            eot = probe.get("eot") or ""
            if eot and instruction.startswith(eot) and instruction != eot:
                instruction = instruction[len(eot) :]
    if not header or not response.startswith(header) or response == header:
        return None
    tag = response[len(header) :]
    if not _only_specials(tag, probe["specials"]):
        return None
    if not instruction.endswith(tag) or not instruction[: -len(tag)].strip():
        return None
    return instruction[: -len(tag)], header


def _template_candidates(probe):
    if probe is None:
        return []
    specials = probe["specials"]
    gap = probe["response_gap"]
    header = probe["header"]
    if header and header in gap:
        responses = [gap[gap.find(header) :].rstrip(" \t"), header]
    else:
        responses = [r.rstrip(" \t") for r in _peel(gap, specials)]
    instructions = [i.rstrip(" \t") for i in _peel(probe["instruction_gap"], specials)]
    # Prefer markers starting at the role token, not the previous turn's end token: shortest first.
    opening = probe["text"][: probe["users"][0][0]].rstrip(" \t")
    response_gap = gap.rstrip(" \t")
    preferred = sorted(
        (
            i
            for i in instructions
            if any(i.startswith(t) for t in specials)
            and opening.endswith(i)
            and not response_gap.endswith(i)
        ),
        key = len,
    )
    instructions = preferred + [i for i in instructions if i not in preferred]
    pairs = []
    for response in dict.fromkeys(r for r in responses if r.strip()):
        for instruction in dict.fromkeys(i for i in instructions if i.strip()):
            if instruction != response:
                pairs.append((instruction, response))
    return pairs


def apply_completion_masking(
    trainer,
    model_name,
    train_fn,
    num_proc = None,
    notify = None,
    detect_fn = None,
    dataset_template = None,
):
    """Only marker detection failures use the table fallback; masking errors propagate so a real failure stops the run instead of silently changing the objective."""
    if notify is None:
        notify = lambda level, message: None
    kwargs = {}
    if num_proc is not None:
        kwargs["num_proc"] = num_proc

    processor = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    if type(processor).__name__ == "TokenizerWrapper":
        wrapped = getattr(processor, "_tokenizer", None)
        if wrapped is not None:
            processor = wrapped
    inner = getattr(processor, "tokenizer", processor)

    probe_cache = []

    def get_probe():
        if not probe_cache:
            probe_cache.append(build_marker_probe(processor, inner))
        return probe_cache[0]

    if type(trainer).__name__ != "MLXTrainer":
        train_fn = _ignore_forged_markers(train_fn, processor, inner, get_probe)

    # Gemma 4 puts tool results inside the model turn; MLX labels its batches inside train_fn, out of reach here.
    vocab = inner.get_added_vocab() if hasattr(inner, "get_added_vocab") else {}
    tool_response = (vocab.get("<|tool_response>"), vocab.get("<tool_response|>"))
    if None not in tool_response and type(trainer).__name__ != "MLXTrainer":
        mask_responses = train_fn

        def train_fn(trainer, **kwargs):
            before = {n: _split_columns(getattr(trainer, n, None)) for n in _SPLITS}
            masked = mask_responses(trainer, **kwargs)
            # A packed split whose document lengths the masker dropped no longer shows where conversations end.
            names = [
                n
                for n in _SPLITS
                if "seq_lengths" not in before[n]
                or "seq_lengths" in _split_columns(getattr(masked, n, None))
            ]
            return _mask_tool_responses(masked, *tool_response, _tool_block_rules(inner), names)

    if dataset_template is not None:
        markers = TEMPLATE_TO_RESPONSES_MAPPER.get(dataset_template)
        if not markers:
            raise ValueError(f"Unknown completion masking template: {dataset_template}")
        has_preset_markers = hasattr(inner, "_unsloth_input_part") and hasattr(
            inner, "_unsloth_output_part"
        )
        if has_preset_markers:
            previous_instruction = inner._unsloth_input_part
            previous_response = inner._unsloth_output_part
            inner._unsloth_input_part = markers["instruction"]
            inner._unsloth_output_part = markers["response"]
            try:
                trainer = train_fn(trainer, **kwargs)
            finally:
                inner._unsloth_input_part = previous_instruction
                inner._unsloth_output_part = previous_response
        else:
            trainer = train_fn(
                trainer,
                instruction_part = markers["instruction"],
                response_part = markers["response"],
                **kwargs,
            )
        notify(
            "info",
            f"Train on responses only configured with dataset template markers ({dataset_template})",
        )
        return trainer, True

    template, instruction_part, response_part = lookup_manual_markers(model_name)

    # gpt-oss goes auto-first: some checkpoints ship a channel-less template, so manual markers match nothing and zero tokens train.
    if is_gpt_oss_model_name(model_name) and not (instruction_part and response_part):
        markers = TEMPLATE_TO_RESPONSES_MAPPER.get("gpt-oss")
        if markers:
            template = "gpt-oss"
            instruction_part = markers["instruction"]
            response_part = markers["response"]
    probe = get_probe()

    def warn_rejected(source, instruction, response, problems):
        shown = "" if instruction is None else f" ({instruction!r} / {response!r})"
        notify(
            "objective_warning",
            f"'Train on completions': {source} markers{shown} rejected: {'; '.join(problems)}.",
        )

    if hasattr(inner, "_unsloth_input_part") and hasattr(inner, "_unsloth_output_part"):
        # Markers preset on the tokenizer; zoo reuses them on a bare call and refuses others.
        problems = marker_problems(processor, probe, None, None)
        if problems:
            warn_rejected("tokenizer preset", None, None, problems)
        trainer = train_fn(trainer, **kwargs)
        notify(
            "info",
            "Train on responses only configured via tokenizer preset markers",
        )
        return trainer, True

    def apply(instruction, response, message, auto):
        notify("info", message)
        header_ids = _emitted_header_ids(probe, inner, response)
        if type(trainer).__name__ == "MLXTrainer":
            header_ids = None
        # Labels a split brought with it stay as given: only completion masking may have hidden the header.
        labelled = (
            {
                name
                for name in ("train_dataset", "eval_dataset")
                if "labels" in _split_columns(getattr(trainer, name, None))
            }
            if header_ids
            else set()
        )
        if not auto:
            kwargs.update(instruction_part = instruction, response_part = response)
        masked = train_fn(trainer, **kwargs)
        # Collate-time maskers (vision, audio) leave no labels column to edit, so they keep the header masked.
        targets = (
            [
                name
                for name in ("train_dataset", "eval_dataset")
                if name not in labelled and "labels" in _split_columns(getattr(masked, name, None))
            ]
            if header_ids
            else []
        )
        if targets:
            masked = _train_role_headers(masked, header_ids, targets)
            notify(
                "info",
                f"The chat template adds no generation prompt, so the reply header "
                f"{_emitted_header(probe, response)!r} the model writes itself is trained too",
            )
        return masked, True

    use_zoo = detect_fn is None
    auto_instruction = auto_response = None
    try:
        if detect_fn is None:
            # MLX train_fn needs unsloth_zoo.dataset_utils anyway, so torch import is fine.
            from unsloth_zoo.dataset_utils import get_chat_template_parts as detect_fn
        auto_instruction, auto_response = detect_fn(processor)
    except Exception as e:
        notify(
            "warning",
            f"Auto-detection of instruction/response markers failed ({e}); "
            f"falling back to the template table",
        )

    # With no probe (template cannot render), candidates keep their old order.
    candidates = []
    if auto_instruction and auto_response:
        candidates.append(
            ("auto-detected", (auto_instruction, auto_response), "via chat template auto-detection")
        )
    for pair in _template_candidates(probe):
        candidates.append(("template probe", pair, "with markers read off the chat template"))
    if instruction_part and response_part:
        candidates.append(
            (
                "template table",
                (instruction_part, response_part),
                f"with template table markers ({template})",
            )
        )
    for source, (instruction, response), how in candidates:
        verified = source != "template probe"
        problems = None
        for pair in filter(
            None, (_role_only(instruction, response, probe), (instruction, response))
        ):
            # Explicit markers disable Zoo's assistant tool-call handling on Harmony templates.
            auto = use_zoo and source == "auto-detected" and pair == (instruction, response)
            problems = marker_problems(processor, probe, *((None, None) if auto else pair))
            # Only a pair the probe confirmed may differ from the candidate as given.
            if problems == [] or (
                problems is None and verified and pair == (instruction, response)
            ):
                shown = (
                    ""
                    if verified and pair == (instruction, response)
                    else f" ({pair[0]!r} / {pair[1]!r})"
                )
                return apply(*pair, f"Train on responses only configured {how}{shown}", auto)
        if verified and problems:
            warn_rejected(source, instruction, response, problems)

    if probe is not None:
        raise ValueError(
            f"'Train on completions': no marker pair passed the chat template check for "
            f"{model_name}. Check the dataset format and chat template, or turn off "
            "'Train on completions' to train on full sequences."
        )

    notify(
        "warning",
        f"'Train on completions' could not be applied for {model_name}: no "
        f"auto-detected or mapped instruction/response markers. Training "
        f"will run on full sequences (prompts included).",
    )
    return trainer, False
