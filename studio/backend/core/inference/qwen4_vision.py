# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep Qwen4's image instruction at the same token position on live chat replay."""

from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import json
from threading import Lock

from utils.current_date_prompt_settings import template_accepts_followup_system


_CUE = "Provide only the requested answer, without a thinking process or thinking tags."
_REPLAYABLE_CUE = (
    "Provide the requested answer without a thinking process or thinking tags "
    "for image requests. Respect explicit output formats."
)
# Store only fingerprints of successfully answered prompts, never images or chat text.
_answered: OrderedDict[bytes, None] = OrderedDict()
_lock = Lock()


def _digest(value) -> bytes:
    serialized = json.dumps(value, sort_keys = True, ensure_ascii = False)
    return sha256(serialized.encode("utf-8", "replace")).digest()


def _key(prefix: bytes, answer: str) -> bytes:
    return sha256(prefix + answer.encode("utf-8", "replace")).digest()


def remember_image_answer(prefix: bytes, answer: str) -> None:
    key = _key(prefix, answer)
    with _lock:
        _answered[key] = None
        _answered.move_to_end(key)
        if len(_answered) > 256:
            _answered.popitem(last = False)


def apply_image_instruction(messages, template, controls, scope) -> bytes | None:
    """Update the request-local prompt before counting it. Return a key to commit on success.

    Only an exact replay of the original image exchange can restore the instruction.
    A single image-scoped instruction covers later images, without growing the prompt.
    """
    prefix = _digest(scope) if scope is not None else None
    for index, message in enumerate(messages):
        if prefix is not None:
            prefix = sha256(prefix + _digest(message)).digest()
        content = message.get("content")
        if not (
            message["role"] == "user"
            and isinstance(content, list)
            and any(part.get("type") == "image_url" for part in content)
        ):
            continue
        latest = index == len(messages) - 1
        if not latest:
            if prefix is None:
                continue
            reply = messages[index + 1]
            answer = reply.get("content")
            if not isinstance(answer, str) or reply != {"role": "assistant", "content": answer}:
                continue
            key = _key(prefix, answer)
            with _lock:
                if key not in _answered:
                    continue
                _answered.move_to_end(key)

        cue = _REPLAYABLE_CUE if scope is not None else _CUE
        date_line = messages[0]["content"]
        if index == 1:
            messages[0] = {**messages[0], "content": f"{date_line}\n\n{cue}"}
        elif template_accepts_followup_system(template, date_line, controls):
            messages.insert(index, {"role": "system", "content": cue})
        else:
            return None
        return prefix if latest else None
    return None
