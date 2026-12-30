# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import difflib
import math
import re
from typing import Any, Optional

# Nemotron's spans are sub-word pieces ("f ever ed"), so it is not listed: its text stays whole.
ALWAYS_TIMESTAMPED = frozenset(
    {"moss_transcribe_diarize", "vibevoice_asr", "parakeet_tdt", "kroko_asr"}
)
ON_REQUEST_TIMESTAMPS = frozenset({"qwen3_asr", "cohere_asr2"})
_REBUILT_TEXT_FAMILIES = ALWAYS_TIMESTAMPED | {
    "qwen3_asr",
    "phonon2_asr",
    "haas_asr",
    "fluid_speech",
    "underdog_bark3",
}
_SUB_WORD_FAMILIES = frozenset({"nemotron_asr"})
_SPAN_KEYS = ("words", "segments", "speaker_turns")
# VibeVoice-ASR counts its spans at 24 kHz whatever rate it was fed (and reports the input's rate).
FIXED_SPAN_RATES = {"vibevoice_asr": 24000, "vibevoice_asr_streaming": 24000}
# MOSS-Transcribe-Diarize embeds "[0.12][S01]" markers in its text; its segments carry the prose.
_MARKED_TEXT_FAMILIES = frozenset({"moss_transcribe_diarize"})
_MARKER_RE = re.compile(r"\[\d+(?:\.\d+)?\]|\[S\d+\]")
_SPEAKER_TAG_RE = re.compile(r"<spk:\d+>")

_SEGMENT_GAP_SECONDS = 0.6
_UNTIMED_SECONDS = 0.35
_SEGMENT_MAX_SECONDS = 10.0
_SENTENCE_END = tuple(".?!。？！")
_CLAUSE_END = tuple(",;:，；：")
_TRUE = ("true", "1", "yes", "on")


def _spec_asr(family: str) -> tuple[frozenset[str], dict[str, Any]]:
    from core.inference.audio_cpp_models import runtime_spec

    spec = runtime_spec(family) or {}
    carries = (spec.get("capabilities") or {}).get("asr") or ()
    request = (spec.get("options") or {}).get("request") or ()
    options = {o["name"]: o.get("default") for o in request if isinstance(o, dict) and "name" in o}
    return frozenset(carries), options


def timestamp_mode(family: str) -> str:
    if family in ALWAYS_TIMESTAMPED:
        return "always"
    if family in ON_REQUEST_TIMESTAMPS:
        return "on_request"
    carries, options = _spec_asr(family)
    if family in _SUB_WORD_FAMILIES or not carries & {"word_timestamps", "segments"}:
        return "unsupported"
    return "on_request" if options.get("return_timestamps") is False else "always"


def speaker_options(family: str) -> dict:
    return {"diarization": "true"} if "diarization" in _spec_asr(family)[1] else {}


def asks_for_speakers(options: dict) -> bool:
    return str(options.get("diarization")).strip().lower() in _TRUE


def asks_for_spans(options: dict) -> bool:
    timed = str(options.get("return_timestamps")).strip().lower() in _TRUE
    return timed or asks_for_speakers(options)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _span(item: dict, rate: int) -> Optional[tuple[float, float]]:
    start, end = _number(item.get("start_sample")), _number(item.get("end_sample"))
    if start is not None and end is not None:
        start, end = start / rate, end / rate
    else:
        start, end = _number(item.get("start")), _number(item.get("end"))
        if start is None or end is None:
            return None
    if start < 0 or end < start:
        return None
    return round(start, 3), round(end, 3)


def _clean_lines(text: str) -> str:
    return " ".join(part.strip() for part in text.splitlines() if part.strip()).strip()


def _is_cjk(char: str) -> bool:
    # Han and kana run together; Hangul is left out because Korean puts spaces between words.
    code = ord(char)
    return (
        0x3000 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def _join_words(words: list[str]) -> str:
    out = ""
    for word in words:
        if out and not (_is_cjk(out[-1]) and _is_cjk(word[0])):
            out += " "
        out += word
    return out


def _spanned(raw: Any, rate: int):
    for item in raw if isinstance(raw, list) else ():
        span = _span(item, rate) if isinstance(item, dict) else None
        if span is not None:
            yield item, span


def _words(raw: Any, rate: int) -> list[dict]:
    words = []
    for item, (start, end) in _spanned(raw, rate):
        if isinstance(word := item.get("word", item.get("text")), str) and word.strip():
            words.append({"start": start, "end": end, "word": word.strip()})
            confidence = _number(item.get("confidence"))
            if confidence is not None and 0 < confidence <= 1:
                words[-1]["confidence"] = round(confidence, 3)
    return words


def _speaker(item: dict) -> Optional[str]:
    speaker = item.get("speaker_id", item.get("speaker"))
    if isinstance(speaker, (str, int)) and not isinstance(speaker, bool) and str(speaker).strip():
        return str(speaker).strip()
    return None


def _segments(
    raw: Any,
    rate: int,
    *,
    speakers: bool = False,
) -> list[dict]:
    segments = []
    for item, (start, end) in _spanned(raw, rate):
        if isinstance(text := item.get("text"), str):
            segment = {"start": start, "end": end, "text": _clean_lines(text)}
            if speakers and (speaker := _speaker(item)):
                segment["speaker"] = speaker
            segments.append(segment)
    return segments


def _turns(raw: Any, rate: int) -> list[tuple[float, float, str, Optional[str]]]:
    turns = []
    for item, (start, end) in _spanned(raw, rate):
        if speaker := _speaker(item):
            text = item.get("text")
            text = _clean_lines(text) if isinstance(text, str) else None
            turns.append((start, end, speaker, text))
    return turns


def _pair_speakers(
    segments: list[dict], turns: list[tuple[float, float, str, Optional[str]]]
) -> None:
    """MOSS and VibeVoice emit segment i and turn i from one span, so turn i names segment i's speaker."""
    if len(segments) == len(turns) and all(
        (segment["start"], segment["end"]) == (start, end) and text in (None, segment["text"])
        for segment, (start, end, _, text) in zip(segments, turns)
    ):
        for segment, (_, _, speaker, _) in zip(segments, turns):
            segment["speaker"] = speaker


def _assign_speakers(
    segments: list[dict], turns: list[tuple[float, float, str, Optional[str]]]
) -> None:
    """A turn with the segment's exact span names its speaker, as overlap alone can tie on an interruption."""
    for segment in segments:
        if "speaker" in segment:
            continue
        paired = {
            speaker
            for start, end, speaker, text in turns
            if (start, end) == (segment["start"], segment["end"])
            and text in (None, segment.get("text"))
        }
        if len(paired) == 1:
            segment["speaker"] = paired.pop()
            continue
        overlap: dict[str, float] = {}
        for start, end, speaker, _ in turns:
            shared = min(segment["end"], end) - max(segment["start"], start)
            if shared > 0 or (shared == 0 and start <= segment["start"] <= end):
                overlap[speaker] = overlap.get(speaker, 0.0) + shared
        if overlap:
            segment["speaker"] = max(overlap, key = lambda s: overlap[s])


def _letters(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def _respell(token: str, word: str) -> str:
    """A chunk can restart mid-sentence with a capital, so the case of word is kept."""
    letters = iter(ch for ch in word if ch.isalnum())
    return "".join(next(letters, ch) if ch.isalnum() else ch for ch in token)


def _split_cjk(token: str) -> list[str]:
    units, run = [], ""
    for ch in token:
        if ch.isalnum() and _is_cjk(ch):
            if run:
                units.append(run)
                run = ""
            units.append(ch)
        else:
            run += ch
    return units + [run] if run else units


def punctuate_words(words: list[dict], text: str) -> list[dict]:
    """A word takes the text's spelling only if all its pieces matched."""
    tokens = [unit for token in text.split() for unit in _split_cjk(token)]
    if not words or not tokens:
        return words
    pieces = [(i, unit) for i, word in enumerate(words) for unit in _split_cjk(word["word"])]
    letters = [_letters(token) for token in tokens]
    matcher = difflib.SequenceMatcher(
        None, [_letters(unit) for _, unit in pieces], letters, autojunk = False
    )
    shown: dict[int, str] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            index = block.b + offset
            piece = _respell(tokens[index], pieces[block.a + offset][1])
            following = index + 1
            while following < len(tokens) and not letters[following]:
                piece += tokens[following]
                following += 1
            shown[block.a + offset] = piece
    spelled = [dict(word) for word in words]
    by_word: dict[int, list[int]] = {}
    for n, (i, _) in enumerate(pieces):
        by_word.setdefault(i, []).append(n)
    for i, ns in by_word.items():
        if all(n in shown for n in ns):
            spelled[i]["word"] = "".join(shown[n] for n in ns)
    return spelled


def _with_untimed(words: list[dict], text: str) -> list[dict]:
    tokens = [unit for token in text.split() for unit in _split_cjk(token) if _letters(unit)]
    units = [(i, unit) for i, word in enumerate(words) for unit in _split_cjk(word["word"])]
    if len(tokens) <= len(units):
        return words
    timed = [_letters(unit) for _, unit in units]
    said = [_letters(token) for token in tokens]

    def alike(a: int, b: int, count: int) -> float:
        pair = "".join(timed[a : a + count]), "".join(said[b : b + count])
        return difflib.SequenceMatcher(None, *pair, autojunk = False).ratio()

    filled: list[dict] = []
    done = 0
    matcher = difflib.SequenceMatcher(None, timed, said, autojunk = False)
    for tag, a, a_end, b, b_end in matcher.get_opcodes():
        count = a_end - a
        if tag not in ("insert", "replace") or b_end - b <= count:
            continue
        if count and alike(a, b_end - count, count) > alike(a, b, count):
            missing, before = tokens[b : b_end - count], a
        else:
            missing, before = tokens[b + count : b_end], a_end
        at = units[before][0] if before < len(units) else len(words)
        if at < done or (0 < before < len(units) and units[before - 1][0] == at):
            continue
        filled += words[done:at]
        done = at
        start = words[at - 1]["end"] if at else 0.0
        end = words[at]["start"] if at < len(words) else start + _UNTIMED_SECONDS * len(missing)
        step = max(0.0, end - start) / len(missing)
        filled += [
            {
                "start": round(start + n * step, 3),
                "end": round(start + (n + 1) * step, 3),
                "word": token,
            }
            for n, token in enumerate(missing)
        ]
    return filled + words[done:]


def _last_speaker(words: list[dict]) -> Optional[str]:
    return next((w["speaker"] for w in reversed(words) if "speaker" in w), None)


def group_words(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    current: list[dict] = []

    def flush() -> None:
        if current:
            segments.append(
                {
                    "start": current[0]["start"],
                    "end": max(w["end"] for w in current),
                    "text": _join_words([w["word"] for w in current]),
                }
            )
            if speaker := _last_speaker(current):
                segments[-1]["speaker"] = speaker
            current.clear()

    for word in words:
        if current and word["start"] - current[-1]["end"] >= _SEGMENT_GAP_SECONDS:
            flush()
        elif None not in (speaker := word.get("speaker"), last := _last_speaker(current)) and (
            speaker != last
        ):
            flush()
        elif current and word["end"] - current[0]["start"] >= _SEGMENT_MAX_SECONDS:
            cut = next(
                (
                    i
                    for i in range(len(current) - 1, 0, -1)
                    if current[i - 1]["word"].endswith(_CLAUSE_END)
                ),
                len(current),
            )
            tail = current[cut:]
            del current[cut:]
            flush()
            current.extend(tail)
        current.append(word)
        if word["word"].endswith(_SENTENCE_END):
            flush()
    flush()
    return segments


def normalize(
    payload: dict,
    family: str,
    sent_rate: int,
    *,
    requested: bool = False,
) -> dict:
    """sent_rate is the WAV's rate, used only when the answer names none."""
    payload = payload if isinstance(payload, dict) else {}
    timed = timestamp_mode(family) != "unsupported"
    if not timed and not requested:
        payload = {k: v for k, v in payload.items() if k not in _SPAN_KEYS}
    rate = FIXED_SPAN_RATES.get(family)
    if rate is None:
        reported = payload.get("sample_rate")
        rate = (
            int(reported)
            if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0
            else int(sent_rate)
        )
    words = _words(payload.get("words"), rate)
    segments = _segments(payload.get("segments"), rate)
    turns = _turns(payload.get("speaker_turns"), rate)
    if not segments and turns:
        segments = _segments(payload.get("speaker_turns"), rate, speakers = True)
    elif turns:
        _pair_speakers(segments, turns)
    # Diarized answers can come grouped per speaker; the player assumes time order.
    _by_time = lambda span: (span["start"], span["end"])  # noqa: E731
    words.sort(key = _by_time)
    segments.sort(key = _by_time)
    native_segments = bool(segments)
    if turns:
        _assign_speakers(segments, turns)
    raw_text = payload.get("text")
    text = raw_text if isinstance(raw_text, str) else ""
    if not segments and words and family not in _SUB_WORD_FAMILIES:
        _assign_speakers(words, turns)
        rebuilt = family in _REBUILT_TEXT_FAMILIES
        if timed and not rebuilt:
            words = _with_untimed(words, text)
        words = punctuate_words(words, _clean_lines(_SPEAKER_TAG_RE.sub(" ", text)))
        segments = group_words(words)
        if rebuilt:
            # Text rebuilt from words: the runtime's punctuated text repeats each chunk's overlap.
            text = _join_words([w["word"] for w in words])

    if native_segments and (family in _MARKED_TEXT_FAMILIES or _MARKER_RE.search(text)):
        text = _join_words([s["text"] for s in segments if s["text"]])
    elif _MARKER_RE.search(text):
        text = " ".join(_MARKER_RE.sub(" ", text).split())
    language = payload.get("language")
    if family == "ming3_audio" and "\t" in text:
        heard, text = text.split("\t", 1)
        language = language or heard
    text = _clean_lines(text)

    result: dict = {
        "text": text,
        "language": language.strip() if isinstance(language, str) and language.strip() else None,
    }
    if segments:
        result["segments"] = segments
    if words:
        result["words"] = words
    if requested and turns:
        result["speaker_turns"] = [
            {"start": start, "end": end, "speaker": speaker} for start, end, speaker, _ in turns
        ]
    speaker_ids = list(dict.fromkeys(s["speaker"] for s in segments if "speaker" in s))
    if speaker_ids:
        result["speaker_ids"] = speaker_ids
    return result
