# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Preserve native tool-control tokens without leaking unrelated special tokens."""

from __future__ import annotations

import re


# Must survive decoding so the parser can tell a native call from prose
NATIVE_TOOL_CONTROL_TOKENS = frozenset(
    {
        "<tool_call>",
        "</tool_call>",
        "<function=",
        '<function name="',
        "</function>",
        "<parameter=",
        '<parameter name="',
        "</parameter>",
        "<param=",
        '<param name="',
        "</param>",
        # GLM argument markup.
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<|python_tag|>",
        # Gemma native wrapper and quoted-string delimiter.
        "<|tool_call>",
        "<tool_call|>",
        '<|"|>',
        "[TOOL_CALLS]",
        "[/TOOL_CALLS]",
        "[CALL_ID]",
        "[ARGS]",
        "<｜tool▁calls▁begin｜>",
        "<｜tool_calls_begin｜>",
        "<｜tool▁calls｜>",
        "<｜tool calls begin｜>",
        "<｜tool\\_calls\\_begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁sep｜>",
        "<｜tool▁call▁end｜>",
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        # LFM2 / LFM2.5 opener; its closer is the Kimi <|tool_call_end|> above.
        "<|tool_call_start|>",
        # Inkling's role opener omitted on purpose: alone it would prefix replies with raw markup
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        # The parser skips calls rehearsed inside these; dropping them makes a thought a real call
        "<think>",
        "</think>",
        "[THINK]",
        "[/THINK]",
    }
)


# Openers that make a closer load-bearing; a bare tool-signal mention is too broad
_NATIVE_CONTROL_OPENERS = {
    "</tool_call>": ("<tool_call>",),
    "<tool_call|>": ("<|tool_call>",),
    "</function>": ("<function=", '<function name="'),
    "</parameter>": ("<parameter=", '<parameter name="'),
    "</param>": ("<param=", '<param name="'),
    "</arg_key>": ("<arg_key>",),
    "</arg_value>": ("<arg_value>",),
    "[/TOOL_CALLS]": ("[TOOL_CALLS]",),
    "<｜tool▁calls▁end｜>": (
        "<｜tool▁calls▁begin｜>",
        "<｜tool_calls_begin｜>",
        "<｜tool▁calls｜>",
        "<｜tool calls begin｜>",
        "<｜tool\\_calls\\_begin｜>",
    ),
    "<｜tool▁call▁end｜>": ("<｜tool▁call▁begin｜>",),
    "<|tool_calls_section_end|>": ("<|tool_calls_section_begin|>",),
    "<|tool_call_end|>": (
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_start|>",
    ),
    # Call marker only: _TC_JSON_START_RE matches <|content_invoke_tool_json|>{, not the role opener.
    "<|end_message|>": ("<|content_invoke_tool_json|>",),
    "</think>": ("<think>",),
    "[/THINK]": ("[THINK]",),
}


# Openers honored only with a body; not <tool_call>, which holds function markup, so a brace check would drop its closer
_OPENER_REQUIRES_BODY = {"<|content_invoke_tool_json|>": re.compile(r"\s*\{")}


def closes_an_open_envelope(text: str, token: str) -> bool:
    """True when ``token`` is a native CLOSER whose own opener appears in ``text``, so a
    runtime stop token is kept for the parser rather than trimmed for display."""
    openers = _NATIVE_CONTROL_OPENERS.get(token)
    if not openers:
        return False
    body = text[: text.rfind(token)] if token in text else text
    for opener in openers:
        body_re = _OPENER_REQUIRES_BODY.get(opener)
        if body_re is None:
            if opener in body:
                return True
            continue
        pos = body.find(opener)
        while pos != -1:
            if body_re.match(body, pos + len(opener)):
                return True
            pos = body.find(opener, pos + 1)
    return False


_ATEM_REASONING_MARKERS = ("self", "user")
_ATEM_REASONING_CONTROL_TOKENS = frozenset({"<|start|>", "<|message|>", "<|eom|>", "<|eot|>"})
# Inkling 2 also needs its message headers, so the normalizer can drop a tool call's name prefix.
_INKLING_REASONING_MARKERS = ("<|content_thinking|>", "<|end_message|>")
_INKLING_REASONING_CONTROL_TOKENS = frozenset(
    _INKLING_REASONING_MARKERS + ("<|message_model|>", "<|content_text|>")
)


def reasoning_control_tokens(markers) -> frozenset[str]:
    """Special-token strings required by the selected reasoning protocol."""
    if not markers:
        return frozenset()
    if tuple(markers) == _ATEM_REASONING_MARKERS:
        return _ATEM_REASONING_CONTROL_TOKENS
    if tuple(markers) == _INKLING_REASONING_MARKERS:
        return _INKLING_REASONING_CONTROL_TOKENS
    return frozenset(str(marker) for marker in markers if marker)


def _decode_without_special_spacing(
    tokenizer, token_ids, *, skip_special_tokens: bool, **decode_kwargs
) -> str:
    """Decode without slow-tokenizer spaces between preserved control segments."""
    try:
        return tokenizer.decode(
            token_ids,
            skip_special_tokens = skip_special_tokens,
            spaces_between_special_tokens = False,
            **decode_kwargs,
        )
    except TypeError as exc:
        # Lightweight tokenizers lack the option and do not add that spacing themselves.
        if "spaces_between_special_tokens" not in str(exc):
            raise
        return tokenizer.decode(token_ids, skip_special_tokens = skip_special_tokens, **decode_kwargs)


def _token_is_preserved(token, preserved_tokens) -> bool:
    if not isinstance(token, str) or not token:
        return False
    if token in NATIVE_TOOL_CONTROL_TOKENS or token in preserved_tokens:
        return True
    # A marker may combine a special token with text (``<|channel>thought``): keep the token.
    return any(token in marker or marker in token for marker in preserved_tokens)


def _special_token_sets(tokenizer, preserved_tokens = ()) -> tuple[frozenset[int], frozenset[int]]:
    """``(all_special_ids, native_tool_ids)``, both empty when the tokenizer exposes no ids,
    which leaves the caller on fail-closed ``skip_special_tokens=True``."""
    try:
        special_ids = frozenset(int(token_id) for token_id in tokenizer.all_special_ids)
    except Exception:  # noqa: BLE001 -- adapters raise their own types; any of them means
        # no usable ids, and the streamers build this decoder unguarded on every tool turn.
        return frozenset(), frozenset()

    preserved_tokens = frozenset(str(token) for token in preserved_tokens if token)
    kept_ids: set[int] = set()
    for token_id in special_ids:
        try:
            token = tokenizer.convert_ids_to_tokens(token_id)
        except Exception:  # noqa: BLE001 -- third-party tokenizer adapters vary
            token = None
        if _token_is_preserved(token, preserved_tokens):
            kept_ids.add(token_id)
            continue
        try:
            decoded = _decode_without_special_spacing(
                tokenizer, [token_id], skip_special_tokens = False
            )
        except Exception:  # noqa: BLE001 -- absence means this id stays suppressed
            decoded = None
        if _token_is_preserved(decoded, preserved_tokens):
            kept_ids.add(token_id)
    return special_ids, frozenset(kept_ids)


def _as_id_sequence(token_ids):
    """transformers 5.24's ``TextStreamer`` decodes one bare id (``token_cache[-1]``) after each newline."""
    if isinstance(token_ids, int) or getattr(token_ids, "ndim", None) == 0:
        return [int(token_ids)]
    return token_ids


def _decode_with_token_sets(tokenizer, token_ids, special_ids, tool_ids) -> str:
    token_ids = _as_id_sequence(token_ids)
    if not special_ids:
        return _decode_without_special_spacing(tokenizer, token_ids, skip_special_tokens = True)
    filtered = [
        int(token_id)
        for token_id in token_ids
        if int(token_id) not in special_ids or int(token_id) in tool_ids
    ]
    return _decode_without_special_spacing(tokenizer, filtered, skip_special_tokens = False)


def decode_with_native_tool_tokens(
    tokenizer,
    token_ids,
    preserved_tokens = (),
) -> str:
    """Decode ids while retaining only recognized native tool special tokens."""
    return _decode_with_token_sets(
        tokenizer, token_ids, *_special_token_sets(tokenizer, preserved_tokens)
    )


def stop_token_text(tokenizer, token_id) -> "str | None":
    """Falls back to decoding, since some adapters cannot name an id via convert_ids_to_tokens; else an EOS control stays in the reply as raw markup"""
    for lookup in (
        lambda: tokenizer.convert_ids_to_tokens(int(token_id)),
        lambda: _decode_without_special_spacing(
            tokenizer, [int(token_id)], skip_special_tokens = False
        ),
    ):
        try:
            token = lookup()
        except Exception:  # noqa: BLE001 -- third-party tokenizer adapters vary
            continue
        if isinstance(token, str) and token:
            return token
    return None


def decoder_preserves_token(
    tokenizer,
    token: str,
    preserved_tokens = (),
) -> bool:
    """Whether a ``NativeToolTokenDecoder`` over ``tokenizer`` would really keep ``token``."""
    if tokenizer is None:
        return False
    try:
        return NativeToolTokenDecoder(tokenizer, preserved_tokens = preserved_tokens).preserves(token)
    except Exception:  # noqa: BLE001 -- an unusable tokenizer keeps the fail-closed answer
        return False


class NativeToolTokenDecoder:
    """Tokenizer proxy used by ``TextIteratorStreamer`` on tool-enabled turns."""

    def __init__(
        self,
        tokenizer,
        *,
        preserved_tokens = (),
    ):
        self._tokenizer = tokenizer
        self._special_ids, self._tool_ids = _special_token_sets(tokenizer, preserved_tokens)

    def dropped_ids(self) -> "frozenset[int] | None":
        """The special ids this decoder removes, or None when it falls back to dropping all."""
        return (self._special_ids - self._tool_ids) if self._special_ids else None

    def preserves(self, token: str) -> bool:
        """Whether this decoder really keeps ``token``, which the allowlist does not settle:
        with no usable ``all_special_ids`` every decode falls back to
        ``skip_special_tokens=True`` and drops it anyway."""
        if not self._special_ids:
            return False
        for token_id in self._tool_ids:
            # The two steps _special_token_sets retained the id by; some adapters answer only the second.
            for lookup in (
                lambda: self._tokenizer.convert_ids_to_tokens(token_id),
                lambda: _decode_without_special_spacing(
                    self._tokenizer, [token_id], skip_special_tokens = False
                ),
            ):
                try:
                    if lookup() == token:
                        return True
                except Exception:  # noqa: BLE001 -- third-party tokenizer adapters vary
                    continue
        return False

    def decode(self, token_ids, **_decode_kwargs) -> str:
        return _decode_with_token_sets(
            self._tokenizer, token_ids, self._special_ids, self._tool_ids
        )

    def incremental(self, *, clean_up_tokenization_spaces = None) -> "_IncrementalNativeDecode":
        return _IncrementalNativeDecode(self, clean_up_tokenization_spaces)

    def suppresses(self, token_id) -> bool:
        token_id = int(token_id)
        return token_id in self._special_ids and token_id not in self._tool_ids

    def keeps(self, token_id) -> bool:
        return int(token_id) in self._tool_ids

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


class _IncrementalNativeDecode:
    """``NativeToolTokenDecoder.decode`` of the ids fed so far; suppressed ids are dropped as fed."""

    def __init__(self, decoder: NativeToolTokenDecoder, clean_up_tokenization_spaces):
        from core.inference.incremental_decode import IncrementalDecode

        self._decoder = decoder
        decode_kwargs = {"skip_special_tokens": not decoder._special_ids}
        if clean_up_tokenization_spaces is not None:
            decode_kwargs["clean_up_tokenization_spaces"] = clean_up_tokenization_spaces
        self._text = IncrementalDecode(
            decoder._tokenizer,
            {**decode_kwargs, "spaces_between_special_tokens": False},
            fallback = lambda ids: _decode_without_special_spacing(
                decoder._tokenizer, ids, **decode_kwargs
            ),
        )

    @property
    def text(self) -> str:
        return self._text.text

    @property
    def stable_text(self) -> str:
        return self._text.stable_text

    def reset(self):
        self._text.reset()

    def feed(self, token_id) -> str:
        if self._decoder._special_ids and self._decoder.suppresses(token_id):
            return self._text.text
        return self._text.feed(int(token_id))
