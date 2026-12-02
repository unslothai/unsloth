# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Completion-only masking for CUDA and MLX: explicit dataset markers if requested, else template
detection with manual markers as fallback; gpt-oss must use detection, not markers.

Candidate markers are scored on a probe conversation rendered through the chat template; a pair
that would train user text or skip reply or end-of-turn tokens is rejected with an
"objective_warning" notice, which callers show as a sticky warning."""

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


def _mask_tool_responses(trainer, start_id, end_id, turn_id):
    def mask(batch):
        all_labels = []
        for input_ids, labels in zip(batch["input_ids"], batch["labels"]):
            if start_id in input_ids:
                input_ids, labels = list(input_ids), list(labels)
                starts = [i for i, token in enumerate(input_ids) if token == start_id]
                for start, limit in zip(starts, starts[1:] + [len(input_ids)]):
                    span = input_ids[start + 1 : limit]
                    # An unanswered tool call has no closing marker; its span ends at the next turn.
                    if end_id in span:
                        stop = span.index(end_id) + 1
                    else:
                        stop = span.index(turn_id) if turn_id in span else len(span)
                    labels[start + 1 : start + 1 + stop] = [-100] * stop
            all_labels.append(labels)
        return {"labels": all_labels}

    for name in ("train_dataset", "eval_dataset"):
        dataset = getattr(trainer, name, None)
        columns = (
            next(iter(dataset), {})
            if is_streaming_dataset(dataset)
            else getattr(dataset, "column_names", None)
        )
        if "labels" in (columns or ()):
            setattr(trainer, name, dataset.map(mask, batched = True))
    return trainer


# Plain text no template rewrites; each piece is located in the render to score the markers.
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
    """Suffixes of text, longest first, cut after each leading special token or whitespace run."""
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
    """Render a two-turn probe through the chat template, or None when it cannot be rendered.

    Records the token offsets of every probe text, the assistant end-of-turn text, and the
    generation prompt header, so candidate markers can be scored before training."""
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
    try:
        prompt_off = render_tok.apply_chat_template(messages[:-1], tokenize = False)
        prompt_on = render_tok.apply_chat_template(
            messages[:-1], tokenize = False, add_generation_prompt = True
        )
        if prompt_on.startswith(prompt_off):
            header = prompt_on[len(prompt_off) :].strip()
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
        "specials": _special_texts(inner),
    }


def _eot_spans(text, assistants, eot):
    """Character spans of each assistant turn's end-of-turn text, empty when the template emits none."""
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
    """What the markers would get wrong on the probe ([] when correct), or None when unverifiable.

    Labels come from unsloth_zoo's own train_on_responses_only, so the check matches training."""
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
        # The shared prefix can end mid-token (Phi-3.5 "<|end|>\n<|" before "<|user|>"): past the
        # first token, only tokens wholly inside it belong to the end-of-turn text.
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


def _role_only(instruction, response, probe):
    """Drop a content tag both roles carry after the role token (Inkling <|content_text|>).

    The generation prompt stops at the role token, and a marker holding the tag skips the
    reasoning and tool-call parts of a turn that open with another tag."""
    header = probe["header"] if probe else ""
    if not header or not response.startswith(header) or response == header:
        return None
    tag = response[len(header) :]
    specials = probe["specials"]
    rest = tag
    while rest:
        token = next((s for s in specials if rest.startswith(s)), None)
        if token is None:
            return None
        rest = rest[len(token) :]
    if not instruction.endswith(tag) or not instruction[: -len(tag)].strip():
        return None
    return instruction[: -len(tag)], header


def _template_candidates(probe):
    """(instruction, response) pairs read off the probe render, most anchored first."""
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
    # Prefer the shortest special-token-led marker that opens the first user turn and is not shared
    # with the assistant header: it starts at the role marker, not at the previous turn's end token.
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

    # Gemma 4 puts tool results inside the model turn; MLX labels its batches inside train_fn, out of reach here.
    vocab = inner.get_added_vocab() if hasattr(inner, "get_added_vocab") else {}
    tool_response = (vocab.get("<|tool_response>"), vocab.get("<tool_response|>"))
    if None not in tool_response and type(trainer).__name__ != "MLXTrainer":
        mask_responses = train_fn

        def train_fn(trainer, **kwargs):
            return _mask_tool_responses(
                mask_responses(trainer, **kwargs), *tool_response, vocab.get("<|turn>")
            )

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
    probe = build_marker_probe(processor, inner)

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

    def apply(instruction, response, message):
        notify("info", message)
        return train_fn(
            trainer,
            instruction_part = instruction,
            response_part = response,
            **kwargs,
        ), True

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

    # Every candidate is scored on the probe; the first that trains exactly the replies and their
    # end-of-turn tokens wins. Unverifiable candidates (no template) keep the old order.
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
            problems = marker_problems(processor, probe, *pair)
            # Only a pair the probe confirmed may differ from the candidate as given.
            if problems == [] or (
                problems is None and verified and pair == (instruction, response)
            ):
                shown = (
                    ""
                    if verified and pair == (instruction, response)
                    else f" ({pair[0]!r} / {pair[1]!r})"
                )
                return apply(*pair, f"Train on responses only configured {how}{shown}")
        if verified and problems:
            warn_rejected(source, instruction, response, problems)

    # Nothing verified: keep the previous choice, already named in a warning above.
    fallback = next((c for c in candidates if c[0] != "template probe"), None)
    if fallback is not None:
        source, (instruction, response), how = fallback
        notify(
            "objective_warning",
            f"'Train on completions': no marker pair passed the chat template check, so the "
            f"{source} markers ({instruction!r} / {response!r}) are used as before. Check the "
            f"token preview: the trained tokens may be wrong.",
        )
        return apply(instruction, response, f"Train on responses only configured {how}")

    notify(
        "warning",
        f"'Train on completions' could not be applied for {model_name}: no "
        f"auto-detected or mapped instruction/response markers. Training "
        f"will run on full sequences (prompts included).",
    )
    return trainer, False
