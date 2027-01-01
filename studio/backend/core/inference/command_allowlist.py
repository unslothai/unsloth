# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The user's allowlist of terminal commands that skip the approval prompt.

Entries are trusted exactly as written (allowing ``git`` trusts every git subcommand). Matching
is segment-wise and fails closed: a command runs unasked only when every segment matches an
entry, case-insensitively; unreadable syntax — subshells, substitutions, backticks anywhere in
the segment, variables in command position — asks instead. Extends "auto"; short-circuits
"ask". It never changes what the OS sandbox does with a call it lets through."""

from __future__ import annotations

import re
import shlex
import threading
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)


class AllowlistStoreError(ValueError):
    """The settings store failed mid-mutation: retryable server-side, not a bad entry."""


# add/remove are read-modify-write over the stored row; concurrent saves could lose an entry
# or cross the cap. Only mutations and the cache load lock, and _read_entries re-enters from
# add/remove under the same lock.
_MUTATION_LOCK = threading.RLock()

SETTING_KEY = "terminal_allowed_commands"
MAX_COMMAND_ALLOWLIST_ENTRIES = 200
# The request model in routes/command_allowlist.py caps with this same constant.
MAX_ENTRY_CHARS = 240
# Far longer than any ordinary command. Screening is linear but pointless at this size, and a
# hostile multi-megabyte "command" should ask rather than occupy the gate: fail closed.
_MAX_COMMAND_SCAN_CHARS = 8192

_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# An env prefix in front of a trusted head is skipped only when it cannot make the head load
# different code: loader and interpreter hooks (LD_*, GIT_PAGER, GIT_SSH_COMMAND, GCONV_PATH,
# JAVA_TOOL_OPTIONS...) fail closed. This set configures output, locale or environment branching
# at most; everything else asks, because "inert" is an open-ended claim about every program a
# head might be.
_INERT_ENV_NAMES = frozenset(
    {"CI", "DEBUG", "NODE_ENV", "NO_COLOR", "FORCE_COLOR", "TERM", "LANG", "LC_ALL"}
)
_FOLDED_INERT_ENV_NAMES = frozenset(name.casefold() for name in _INERT_ENV_NAMES)

# `2>&1` reaches shlex as three tokens ("2>", "&", "1"): these glue the redirection back into
# one word so the common idiom does not read as a second, unmatched command.
# fullmatch only: a genuine `N>`/`N>>` target glues; a word merely ending in ">" does not.
_FDUP_TARGET_RE = re.compile(r"\d*>+$")
# A continuation digit only: `&` is punctuation to shlex, so the next token can never be "&1".
_FDUP_CONTINUATION_RE = re.compile(r"\d+")


def _normalize_entry(entry: str) -> str:
    """Whitespace-collapsed form every comparison uses, on both the entry and the command side."""
    return " ".join(entry.split())


def normalize_entries(entries: Any) -> list[str]:
    """Validated, whitespace-normalized, deduplicated entries; blank entries are dropped.

    Patterns that could never match — separators, quotes, backticks, `$(`, headless
    assignments — are refused rather than stored. Backslashes are kept: a quoted path on the
    command side preserves them and can match one."""
    if not isinstance(entries, list):
        raise ValueError("Commands must be given as a list of strings")
    normalized: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError("Command allowlist entries must be strings")
        text = _normalize_entry(entry)
        if not text:
            continue
        if len(text) > MAX_ENTRY_CHARS:
            raise ValueError(f"{text!r} is longer than {MAX_ENTRY_CHARS} characters")
        if not all(ch.isprintable() for ch in text):
            raise ValueError("Command allowlist entries must be printable text")
        if any(sep_char in text for sep_char in ";|&"):
            raise ValueError(
                "Each entry is one command; split compound commands into separate entries"
            )
        if any(quote_char in text for quote_char in "\"'"):
            # shlex strips quotes from the command side, so a quoted entry could never equal
            # the tokenized text; refusing beats storing an entry that only ever prompts.
            raise ValueError(
                "Write entries without quotes; shell quoting is stripped before matching"
            )
        split_words = text.split()
        if all(_ASSIGNMENT_RE.match(word) for word in split_words):
            # No command word: such an entry would silently act as a wildcard prefix, allowing
            # `CI=1 <anything>` through the raw-text comparison. It is not a command; refuse it.
            raise ValueError(
                "An entry needs a command after any environment prefix ('CI=1' alone matches every CI=1 command)"
            )
        if "`" in text or "$(" in text:
            # Segments carrying a backtick or `$(` fail closed, so an entry holding one could
            # never match anything: refuse it instead of storing dead weight.
            raise ValueError(
                "A backtick or $( ) can never match; the entry is a plain command without them"
            )
        folded = text.casefold()
        if folded not in seen:
            seen.add(folded)
            normalized.append(text)
    if len(normalized) > MAX_COMMAND_ALLOWLIST_ENTRIES:
        raise ValueError(f"At most {MAX_COMMAND_ALLOWLIST_ENTRIES} commands can be listed")
    return normalized


# Normalized entries, cached (the gate reads them on every terminal call). Only this process
# writes the row, so a save refreshes the cache; a corrupt read caches [] (fail closed), while a
# failed READ returns None uncached so mutations retry rather than save over a stale [].
_entries_cache: Optional[list[str]] = None


def invalidate_allowlist_cache() -> None:
    """Drop the cached entries; tests that swap the store underneath call this."""
    global _entries_cache
    with _MUTATION_LOCK:
        _entries_cache = None


def get_allowlist() -> list[str]:
    """The stored entries; an unreadable store reads as empty, so everything asks (fails closed)."""
    entries = _read_entries()
    return [] if entries is None else entries


def _read_entries() -> Optional[list[str]]:
    """The cached or freshly-read entries, or None when the STORE failed — which mutations must
    not mistake for an empty list and save over."""
    global _entries_cache
    if _entries_cache is not None:
        return _entries_cache
    with _MUTATION_LOCK:
        if _entries_cache is not None:  # another thread loaded it first
            return _entries_cache
        try:
            from storage.studio_db import get_app_settings
            stored = get_app_settings([SETTING_KEY]).get(SETTING_KEY)
        except Exception:  # noqa: BLE001 - a broken settings store must not crash the gate
            # NOT cached and reported as None: a transient failure (a locked database, say)
            # must not outlive this call, and an add right now must abort rather than read []
            # and overwrite the real row with itself.
            logger.warning(
                "command allowlist could not be read; every command will ask", exc_info = True
            )
            return None
        entries: list[str] = []
        if stored is not None and not isinstance(stored, list):
            logger.warning(
                "stored command allowlist row is %s, not a list; every command will ask",
                type(stored).__name__,
            )
        if isinstance(stored, list):
            try:
                entries = normalize_entries(stored)
            except ValueError as exc:
                # A corrupt row must not silently grant everything it happens to contain;
                # log why, or "my allowlist stopped working" is undebuggable from outside.
                logger.warning(
                    "stored command allowlist row is invalid (%s); every command will ask", exc
                )
        _entries_cache = entries
        return entries


def _save(entries: list[str]) -> list[str]:
    global _entries_cache
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({SETTING_KEY: entries}, read_back = False)
    # Callers hold _MUTATION_LOCK; publish the new value so no stale cache outlives a save.
    _entries_cache = entries
    return entries


def add_command(command: Any) -> list[str]:
    """Always allow one command, exactly as typed (whitespace-collapsed). Duplicates are no-ops."""
    if not isinstance(command, str):
        raise ValueError("Give the command to allow.")
    cleaned = normalize_entries([command])
    if not cleaned:
        raise ValueError("Give the command to allow.")
    with _MUTATION_LOCK:
        current = _read_entries()
        if current is None:
            raise AllowlistStoreError("The command list could not be read; try again.")
        folded = {entry.casefold() for entry in current}
        if cleaned[0].casefold() in folded:
            return current
        if len(current) >= MAX_COMMAND_ALLOWLIST_ENTRIES:
            raise ValueError("The list is full. Remove a command first.")
        return _save([*current, cleaned[0]])


def remove_command(command: Any) -> list[str]:
    """Remove one command (case/whitespace-insensitive); an unknown entry is a no-op."""
    text = _normalize_entry(command) if isinstance(command, str) else ""
    folded = text.casefold()
    with _MUTATION_LOCK:
        current = _read_entries()
        if current is None:
            raise AllowlistStoreError("The command list could not be read; try again.")
        remaining = [entry for entry in current if entry.casefold() != folded]
        if len(remaining) == len(current):
            return current
        return _save(remaining)


def _segments(command: str) -> Optional[list[list[str]]]:
    """Tokenized segments of `command`, or None when any syntax here cannot be read with confidence.

    Reuses tools.py's quoted-operator masking and shlex setup so `-o ";"` stays word text and a
    newline reads as the command separator it is in bash."""
    # tools.py masks quoted operators into PUA chars and unmasks them back here.
    from core.inference.tools import _OPERATOR_UNMASK, _mask_quoted_operators

    try:
        # A lone \r is left alone: shlex treats it as whitespace, bash would not split there,
        # and the difference can only cost a prompt (fail closed), never a false allow.
        lexer = shlex.shlex(
            _mask_quoted_operators(command.replace("\r\n", " ; ").replace("\n", " ; ")),
            posix = True,
            punctuation_chars = ";&|()",
        )
        lexer.whitespace_split = True
        # As a `#` would swallow the rest of the line here but not in every shell context.
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = []
    current: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        # `(...)` is a subshell and `$(` a command substitution: hidden code, so ask. Masked
        # (quoted) operators are PUA chars by now, so only real parentheses reach this test.
        if any(ch in "()" for ch in token):
            return None
        if token and all(ch in "&;|" for ch in token):
            # A bare "&" glues back into a preceding redirection target ONLY when the next
            # token continues it (`2>&1`). Anything else splits, so `git status & whoami`
            # still prompts: misgluing could only merge two commands into one false allow.
            if (
                token == "&"
                and current
                and _FDUP_TARGET_RE.fullmatch(current[-1])
                and i + 1 < len(tokens)
                and _FDUP_CONTINUATION_RE.fullmatch(tokens[i + 1])
            ):
                current[-1] += "&" + tokens[i + 1].translate(_OPERATOR_UNMASK)
                i += 2
                continue
            segments.append(current)
            current = []
            i += 1
            continue
        # `<>` rides along in tools.py's mask table but is inert here: it is not in this
        # lexer's punctuation_chars, so those PUA chars only ever sit inside a word.
        current.append(token.translate(_OPERATOR_UNMASK))
        i += 1
    segments.append(current)
    # A trailing separator leaves one empty segment; interior empties (`ls;;rm`) run nothing.
    return [segment for segment in segments if segment] or None


def _entry_matches(segment: list[str], folded_entries: list[str]) -> bool:
    """Whether one segment is an entry itself or an invocation of it with arguments.

    `folded_entries` are casefolded, matching the casefolded dedup in normalize_entries:
    an entry added as "Git Status" still covers what bash runs as `git status`.

    Env-assignment prefixes are skipped only if inert (see _INERT_ENV_NAMES); otherwise fail closed."""
    # A backtick or `$(` anywhere in the segment is a substitution bash runs while the head
    # matches — including inside double quotes, where `_mask_quoted_operators` hid the `(` and
    # unmasking restored it as text: `git commit -m "$(rm -rf /)"` still executes rm. A quoted
    # `$(` that bash would treat literally fails closed too, like an escaped backtick does.
    if any("`" in word or "$(" in word for word in segment):
        return False
    words = segment
    index = 0
    blocked_by_prefix = False
    while index < len(words) and _ASSIGNMENT_RE.match(words[index]):
        # Compared casefolded: matching itself is case-insensitive on both sides.
        if words[index].split("=", 1)[0].casefold() not in _FOLDED_INERT_ENV_NAMES:
            blocked_by_prefix = True
            break
        index += 1
    words = words[index:]
    if not words:
        return False
    # A command word assembled from a variable (`$CMD x`) is invisible here: ask.
    if words[0].startswith("$"):
        return False
    raw_text = " ".join(segment).casefold()
    if blocked_by_prefix:
        # Only an entry carrying this exact prefix verbatim clears it; a bare-head entry must
        # not match the stripped text, or `FOO=1 git x` would ride under a plain `git`.
        return any(
            raw_text == entry or raw_text.startswith(f"{entry} ") for entry in folded_entries
        )
    texts = {" ".join(words).casefold()}
    if index:
        # An entry may legitimately carry its own inert prefix ("CI=1 npm test"); comparing the
        # raw segment too keeps such an entry live instead of silently dead.
        texts.add(raw_text)
    return any(
        text == entry or text.startswith(f"{entry} ") for text in texts for entry in folded_entries
    )


def command_is_allowed(command: Any, *, allowlist: Optional[list[str]] = None) -> bool:
    """Whether `command` runs without asking. Anything unreadable, empty or unmatched is False.

    `allowlist`: an explicit entry list (test seam only; production omits it). It goes through
    the same normalization as a stored row, so both read paths match identically. The whole
    body fails closed on any unexpected error."""
    if not isinstance(command, str):
        return False
    try:
        entries = get_allowlist() if allowlist is None else normalize_entries(allowlist)
        if not entries or len(command) > _MAX_COMMAND_SCAN_CHARS:
            return False
        normalized = command.strip()
        if not normalized:
            return False
        segments = _segments(normalized)
        if not segments:
            return False
        folded = [entry.casefold() for entry in entries]
        return all(_entry_matches(segment, folded) for segment in segments)
    except Exception:  # noqa: BLE001 - the gate must never crash on a weird command
        logger.warning(
            "command allowlist check errored on this command; asking instead", exc_info = True
        )
        return False
