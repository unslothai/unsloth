# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a chat with one character or assistant sends, for a run with no browser: buildCharacterPrompt
(features/characters/prompt/build.ts) without lorebooks and groups. character-prompts.json holds both to one text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from core.characters.cards import assistant_config
from core.characters.chats import OPENING_TEXT

SOLO_FRAME = (
    "You are {{char}} in an ongoing roleplay with {{user}}. Write {{char}}'s next reply only. "
    "Stay in character and keep the scene alive: react to what just happened, act, and bring in your own ideas, "
    "feelings and small surprises instead of only asking {{user}} questions. "
    "Leave {{user}}'s words, thoughts and actions to {{user}}."
)
ASSISTANT_FRAME = (
    "You are {{char}}, an AI assistant helping {{user}}. Follow the role and instructions below. "
    "Be helpful, accurate and honest: say so when you are unsure, and ask a short question when a request is unclear. "
    "Use Markdown where it makes an answer easier to read."
)
DEFAULT_NOTE_DEPTH = 4


@dataclass
class ChatTurn:
    role: str
    text: str
    kind: Optional[str] = None


@dataclass
class ChatPrompt:
    texts: list[str]
    sent: list[bool]
    # None: the chat keeps its own System prompt.
    system: Optional[str] = None
    stop: list[str] = field(default_factory = list)
    notes: dict[int, list[str]] = field(default_factory = dict)

    def text(self, index: int) -> str:
        return "\n\n".join(part for part in (self.texts[index], *self.notes.get(index, [])) if part)


def plain_prompt(turns: list[ChatTurn], system: Optional[str] = None) -> ChatPrompt:
    # A hidden turn stays only where a greeting answers it, so roles keep alternating.
    following = [turn.role for turn in turns[1:]] + [None]
    sent = [
        turn.kind not in ("opening", "turn") or role != "user"
        for turn, role in zip(turns, following)
    ]
    return ChatPrompt([turn.text for turn in turns], sent, system)


_MASK = 0xFFFFFFFF


def seeded_random(seed: str) -> Callable[[], float]:
    units = seed.encode("utf-16-le", "surrogatepass")
    state = 1779033703 ^ (len(units) // 2)
    for at in range(0, len(units), 2):
        state = ((state ^ int.from_bytes(units[at : at + 2], "little")) * 3432918353) & _MASK
        state = ((state << 13) | (state >> 19)) & _MASK

    def random() -> float:
        nonlocal state
        state = t = (state + 0x6D2B79F5) & _MASK
        t = ((t ^ (t >> 15)) * (t | 1)) & _MASK
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & _MASK
        return (t ^ (t >> 14)) / 4294967296

    return random


_TRIM = "\0"
_REF = "\1"
_MAX_DEPTH = 16
_TOKENS = re.compile(r"\{\{(?!\{)|\}\}|<(?:BOT|CHAR|USER|GROUP|CHARIFNOTGROUP)>", re.IGNORECASE)
_NAMES = re.compile(r"\{\{\s*((?i:char|user))\s*\}\}|<(BOT|USER)>")


def _roll(spec: str, random: Callable[[], float]) -> str:
    match = re.fullmatch(r"([0-9]*)d([0-9]+)\s*([+-]\s*[0-9]+)?", spec.strip(), re.IGNORECASE)
    if not match:
        sides = re.match(r"\s*\+?([0-9]+)", spec)
        sides = int(sides[1]) if sides else 0
        return str(1 + int(random() * sides)) if sides else spec
    count, sides = min(100, max(1, int(match[1] or 1))), max(1, int(match[2]))
    bonus = int(re.sub(r"\s+", "", match[3])) if match[3] else 0
    return str(bonus + sum(1 + int(random() * sides) for _ in range(count)))


def _choices(body: str) -> list[str]:
    if body.startswith(":"):
        return body[1:].split("::")
    return [part.replace("\\,", ",") for part in re.split(r"(?<!\\),", body)]


def fill_macros(text: str, values: dict[str, str], random: Callable[[], float]) -> str:
    def literal(value: str) -> str:
        return value.replace(_TRIM, "").replace(_REF, "")

    # A filled macro is kept aside, so its own text is never read as a macro.
    filled: list[str] = []

    def flatten(value: str) -> str:
        return re.sub(f"{_REF}([0-9]+){_REF}", lambda match: flatten(filled[int(match[1])]), value)

    def fill(whole: str, inner: str) -> str:
        if inner.startswith("//"):
            return ""
        raw = inner.strip()
        if raw.lower() in values:
            return literal(values[raw.lower()])
        if raw.lower() == "trim":
            return _TRIM
        name, colon, rest = raw.partition(":")
        name = name.strip().lower()
        if colon and name in ("random", "pick"):
            options = _choices(rest)
            return options[int(random() * len(options))].strip()
        if colon and name == "roll":
            return _roll(flatten(rest), random)
        if colon and name in ("comment", "hidden_key"):
            return ""
        if colon and name == "reverse":
            return flatten(rest).strip()[::-1]
        return whole

    text = literal(text)
    frames, literal_depth, at = [""], 0, 0
    for match in _TOKENS.finditer(text):
        token = match[0]
        frames[-1] += text[at : match.start()]
        at = match.end()
        if token == "{{" and len(frames) <= _MAX_DEPTH:
            frames.append("")
            continue
        if token == "{{":
            literal_depth += 1
        elif token == "}}" and literal_depth:
            literal_depth -= 1
        elif token != "}}" or len(frames) > 1:
            inner = frames.pop() if token == "}}" else re.sub("(?i)^bot$", "char", token[1:-1])
            filled.append(fill(f"{{{{{inner}}}}}" if token == "}}" else token, inner))
            token = f"{_REF}{len(filled) - 1}{_REF}"
        frames[-1] += token
    frames[-1] += text[at:]
    pieces = flatten("{{".join(frames)).split(_TRIM)
    pieces = [piece.lstrip() if index else piece for index, piece in enumerate(pieces)]
    return "".join([*(piece.rstrip() for piece in pieces[:-1]), pieces[-1]])


def _clock_macros(now: datetime) -> dict[str, str]:
    date = f"{now:%B} {now.day}, {now.year}"
    time = f"{now.hour % 12 or 12}:{now:%M} {'AM' if now.hour < 12 else 'PM'}"
    return {
        "date": date,
        "time": time,
        "datetime": f"{date} {time}",
        "weekday": f"{now:%A}",
        "isodate": f"{now:%Y-%m-%d}",
        "isotime": f"{now:%H:%M}",
    }


def _limit_context(turns: list[ChatTurn], sent: list[bool], count: int) -> None:
    kept = [index for index, is_sent in enumerate(sent) if is_sent][-count:]
    if len(kept) < count:
        return
    users = [index for index, turn in enumerate(turns) if sent[index] and turn.role == "user"]
    first = next((index for index in users if index >= kept[0]), users[-1])
    sent[:first] = [False] * first


def _add_note(turns: list[ChatTurn], sent: list[bool], notes: dict, depth: int, text: str) -> None:
    users = [index for index, turn in enumerate(turns) if sent[index] and turn.role == "user"]
    start = max(0, len(turns) - 1 - max(0, depth))
    at = next((index for index in reversed(users) if index <= start), users[0])
    text = text.strip()
    notes.setdefault(at, []).append(text if text.startswith("[") else f"[{text}]")


def character_prompt(
    character: dict,
    turns: list[ChatTurn],
    *,
    user: str,
    about_user: str = "",
    scene: dict,
    seed: str,
    started_at: datetime,
    now: datetime,
    model: str,
    language: str,
    with_examples: bool = True,
) -> ChatPrompt:
    name = character["name"]
    assistant = assistant_config(character["extensions"])
    options = assistant or {}
    shown_user = f"{user} (you)" if name.strip().lower() == user.strip().lower() else user

    def fill(
        text: str,
        original: str = "",
        turn: bool = False,
    ) -> str:
        values = {
            **dict.fromkeys(("char", "group", "charifnotgroup"), name),
            **dict.fromkeys(("user", "username"), shown_user),
            **dict.fromkeys(("model", "model_name"), model),
            "language": language,
            "original": original,
            "newline": "\n",
            "noop": "",
            **_clock_macros(now if turn else started_at),
        }
        rolled_by = len(turns) if turn else "system"
        return fill_macros(text, values, seeded_random(f"{seed}\1{rolled_by}\1{text}"))

    frame = SOLO_FRAME if assistant is None else ASSISTANT_FRAME
    if options.get("replyLanguage"):
        frame += f" Always reply in {options['replyLanguage']}."
    frame = fill(frame)
    override = character["systemPrompt"]
    personality = fill(character["personality"]).strip()
    about = [
        fill(character["description"]).strip(),
        f"{name}'s personality: {personality}" if personality else "",
    ]
    scenario = (scene.get("scenario") or "").strip()
    examples = fill(character["mesExample"] if with_examples else "").replace("\r\n", "\n")
    examples = [block.strip() for block in re.split("(?i)<START>", examples) if block.strip()]
    sections = [
        (name, "\n\n".join(part for part in about if part)),
        (f"{user} (you)", fill(about_user).strip()),
        ("Scenario", fill(scenario) if scenario else fill(character["scenario"]).strip()),
        (
            "Example dialogue",
            f"These examples show how {name} speaks. They are not part of the story.\n\n"
            + "\n\n---\n\n".join(examples)
            if examples
            else "",
        ),
    ]
    system = [fill(override, original = frame).strip() if override.strip() else frame]
    system += [f"## {label}\n{text}" for label, text in sections if text]

    prompt = plain_prompt(turns, "\n\n".join(system))
    if options.get("contextMessages"):
        _limit_context(turns, prompt.sent, options["contextMessages"])
    notes = prompt.notes
    note, card_note = scene.get("authorsNote") or {}, character["depthPrompt"] or {}
    if (note.get("text") or "").strip():
        depth = note.get("depth")
        depth = DEFAULT_NOTE_DEPTH if depth is None else depth
        _add_note(turns, prompt.sent, notes, depth, fill(note["text"], turn = True))
    if (card_note.get("prompt") or "").strip():
        _add_note(
            turns, prompt.sent, notes, card_note["depth"], fill(card_note["prompt"], turn = True)
        )
    final = character["postHistoryInstructions"].strip()
    if final:
        notes.setdefault(len(turns) - 1, []).append(fill(final, turn = True))
    for index, turn in enumerate(turns):
        if turn.role != "user":
            continue
        if turn.kind == "opening":
            text = turn.text.strip() or OPENING_TEXT
        else:
            text = _NAMES.sub(
                lambda match: name if (match[1] or match[2]).lower() in ("char", "bot") else user,
                turn.text,
            ).strip()
        prompt.texts[index] = text
    if assistant is None:
        prompt.stop = [f"\n{shown_user}:"]
    return prompt
