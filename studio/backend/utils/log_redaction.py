# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import re
from collections.abc import Callable

from utils.prebuilt.child_env import SECRET_ENV_EXACT, SECRET_ENV_MARKERS

REDACTED = "<redacted>"

# Keep masking malformed passwords with raw ? or #, but spare host:port and IPv6 queries.
_RAW_PASSWORD = r"(?!\[)[^/\s:@?#]*:(?!\d*[?#])[^/\s@]+"
_URL_LOGIN = re.compile(
    r"""((?:(?:(?<!\\)\\*['"]|[?&][\w.-]+=)[\w+.-]+)?://)"""
    rf"""((?:[^/\s?#]+|{_RAW_PASSWORD})@)([^/\s?#@,;|&'"\\}}\]]*)"""
)
_URL_END_QUOTE = re.compile(r"""[^\s'",@)]*'""")
_JSON_VALUE_OPEN = re.compile(r'(?:^|[:,\[])\s*(\\*")')


def _mask_login(
    match: re.Match[str],
    replacement: str = REDACTED + "@",
    *,
    password_only: bool = True,
    quote: str = "",
) -> str:
    prefix, value, tail = match.groups()

    field = next(
        (
            m
            for m in _FIELD_END.finditer(value)
            if (quote.endswith(m["json_end"]) if m["json_end"] else prefix.startswith(m[1]))
        ),
        None,
    )
    if (
        field
        and field[1] == "'"
        and "'" not in value[field.end() :]
        and _URL_END_QUOTE.match(match.string, match.end())
    ):
        field = None
    # A field separator can belong to a username even without a password.
    if field and not field.start() and not value.startswith("["):
        if (
            prefix.startswith(("?", "&"))
            and value.startswith("&", field.end())
            and ":" not in value
        ):
            return match[0]
        if not field[1] or (
            field[1] == "'" and not match.string.endswith((":", "=", "("), 0, match.start())
        ):
            return prefix + REDACTED
    at = value.rfind("@", 0, field.start() if field else len(value))
    if at < 0 or (password_only and ":" not in value[:at]):
        return match[0]
    return prefix + replacement + value[at + 1 :] + tail


def redact_url_logins(
    text: str,
    replacement: str = "",
    *,
    password_only: bool = False,
) -> str:
    openings = _JSON_VALUE_OPEN.finditer(text) if '"' in text else iter(())
    opening = next(openings, None)
    quote = ""

    def mask(match: re.Match[str]) -> str:
        nonlocal opening, quote
        while opening and opening.start(1) < match.start(2):
            quote = opening[1]
            opening = next(openings, None)
        return _mask_login(match, replacement, password_only = password_only, quote = quote)

    return _URL_LOGIN.sub(mask, text)


# Output must match the old lazy regex; fixing truncated cases moved a leak.
_CSI_7BIT_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CSI_8BIT_RE = re.compile(r"\x9b[0-?]*[ -/]*[@-~]")
# Fe also matches an unterminated control string's "]" or "P", so try it last.
_FE_RE = re.compile(r"\x1b[@-Z\\-_]")
_ANSI_INTRODUCER_RE = re.compile(r"[\x1b\x90\x98\x9b\x9d-\x9f]")
_C1_STRING_INTRODUCERS = "\x9d\x90\x98\x9e\x9f"


def _strip_ansi(text: str) -> str:
    first = _ANSI_INTRODUCER_RE.search(text)
    if first is None:
        return text
    out: list[str] = []
    written = 0
    index = first.start()
    length = len(text)
    found: dict[str, int] = {}

    def next_index(needle: str, start: int) -> int:
        cached = found.get(needle, -2)
        if cached == -1:
            return -1
        if cached == -2 or cached < start:
            cached = text.find(needle, start)
            found[needle] = cached
        return cached

    def string_end(terminators: tuple[str, ...], start: int) -> int:
        best, best_length = -1, 0
        for terminator in terminators:
            at = next_index(terminator, start)
            if at >= 0 and (best < 0 or at < best):
                best, best_length = at, len(terminator)
        return best + best_length if best >= 0 else -1

    while index < length:
        char = text[index]
        end = -1
        if char == "\x1b" and index + 1 < length and text[index + 1] == "]":
            end = string_end(("\x07", "\x1b\\", "\x9c"), index + 2)
        elif char == "\x1b" and index + 1 < length and text[index + 1] in "P^_X":
            end = string_end(("\x1b\\", "\x9c"), index + 2)
        elif char in _C1_STRING_INTRODUCERS:
            end = string_end(("\x07", "\x9c"), index + 1)
        if end < 0:
            if char == "\x1b":
                match = _CSI_7BIT_RE.match(text, index) or _FE_RE.match(text, index)
            elif char == "\x9b":
                match = _CSI_8BIT_RE.match(text, index)
            else:
                match = None
            end = match.end() if match else -1
        if end < 0:
            following = _ANSI_INTRODUCER_RE.search(text, index + 1)
            if following is None:
                break
            index = following.start()
            continue
        out.append(text[written:index])
        written = end
        following = _ANSI_INTRODUCER_RE.search(text, end)
        index = following.start() if following else length
    out.append(text[written:])
    return "".join(out)


# Bare "token" is omitted so n_tokens and token_id survive.
_SECRET_KEYS = (
    "authorization|x-api-key|api[-_]?key|apikey|hf[-_]?token|access[-_]?token|"
    "refresh[-_]?token|auth[-_]?token|bearer[-_]?token|client[-_]?secret|"
    "aws_secret_access_key|aws_session_token|wandb[-_]?token|hub[-_]?token|"
    "secret[-_]?access[-_]?key|"
    "password|passwd|secret"
)

# No leading \b, so OPENAI_API_KEY matches; the trailing one spares eos_token_id.
_KEY_START = r"(?<![A-Za-z0-9])"
_SECRET_NAME = rf"{_KEY_START}(?P<key>{_SECRET_KEYS})\b"
# Bare "key" names the object in storage URLs.
_QUERY_KEYS = (
    "token|api[-_]key|apikey|sig|signature|x-amz-signature|"
    "x-amz-credential|x-amz-security-token|access_token"
)

# An apostrophe and comma can belong to a password (RFC 3986, 3.2.1).
# Preserve adjacent keys so the credential rule can still mask the entire value.
_FIELD_END = re.compile(
    r"""(?:^|(?<=@))(?:\[[^\]@]+\]|[^\\:@'",;|&)]+)(?::\d*)?"""
    r"""((?:'|\\*")?\)*(?P<json_end>\\*")(?=[\]}]|,(?:\\*"|[\[{]|[^@",]+[,\]]))"""
    r"""|'(?=\)*[,;|]['"][\w.-]+['"][:=]|[\]}])|(?:\\*['"])?(?="""
    rf"""\)*[,;|&][^@]*?(?:{_SECRET_NAME}|\bcookie|\b(?:{_QUERY_KEYS}))\\*['"]?[:=]))""",
    re.IGNORECASE,
)

_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    # No \b: escaped " hf_..." or "Bearer%20hf_..." still has the token.
    (re.compile(r"hf_(?:oauth_[A-Za-z0-9._~+/=-]{20,}|[A-Za-z0-9]{20,})"), "hf_" + REDACTED),
    # No \b before sk-: it fires after a hyphen and eats filenames.
    (
        re.compile(
            r"(?<![A-Za-z0-9-])sk-(?:proj-|ant-api\d{2}-|or-v1-)?[A-Za-z0-9_-]{16,}"
            r"|(?<![A-Za-z0-9])sk-unsloth-\w+"
        ),
        "sk-" + REDACTED,
    ),
    (
        re.compile(
            r"\b(?:(?:gsk_|xai-|glpat-|xox[abpsr]-|ya29\.)[A-Za-z0-9_.-]{16,}"
            r"|(?:ghp_|gho_|ghu_|ghs_|ghr_|github_pat_)[A-Za-z0-9_.-]+)"
        ),
        REDACTED,
    ),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), REDACTED),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"), REDACTED),
    (_URL_LOGIN, _mask_login),
    (re.compile(rf"""(?i)([?&](?:{_QUERY_KEYS})=)[^&\s"']+"""), r"\1" + REDACTED),
)

# Match the whole quoted value, or "correct horse battery staple" leaks.
_QUOTED_VALUE = r"(?:[^\"'\\\n]|\\.){6,}"
_KV_RE = re.compile(
    rf"(?i){_SECRET_NAME}"
    r"(?P<sep>[\"']?\s*[:=]\s*(?P<q>[\"'])?)"
    r"(?P<val>(?(q)" + _QUOTED_VALUE + r"|[^\"'\s,}\]]{6,}))"
)
_FLAG_RE = re.compile(
    r"(?i)(?P<key>--(?:" + _SECRET_KEYS + r"))"
    r"(?P<sep>\s+(?P<q>[\"'])?)"
    r"(?P<val>(?(q)" + _QUOTED_VALUE + r"|[^\s\"']{6,}))"
)

_SCHEMES = ("bearer", "basic", "digest", "token", "apikey")
# Require an Authorization header: bare "digest sha256:..." is ordinary.
_CREDENTIAL = r"[^\s\"',}\]]+"
_AUTH_HEADER_RE = re.compile(
    r"(?i)((?:proxy-)?authorization[\"']?\s*[:=]\s*[\"']?"
    r"(?:" + "|".join(_SCHEMES) + r"))(\s+)(" + _CREDENTIAL + r")"
)
_SCHEME_RE = re.compile(r"(?i)\b(Bearer)(\s+)(" + _CREDENTIAL + r")")
_COOKIE_RE = re.compile(
    r"(?i)\b(?P<key>(?:set-)?cookie)(?P<sep>[\"']?\s*[:=]\s*(?P<q>[\"'])?)(?P<val>\S.*)$",
    re.MULTILINE,
)

# Elsewhere a bare number is a count or id; a numeric password is still secret.
_NUMERIC_IS_STILL_SECRET = re.compile(r"(?i)pass(word|wd)?$|secret$")


def _looks_like_credential(value: str) -> bool:
    """Spares English like "Bearer credentials were not accepted"."""
    if len(value) < 8:
        return False
    if len(value) >= 20:
        return True
    has_digit = any(char.isdigit() for char in value)
    has_symbol = any(char in "._-+/=~" for char in value)
    mixed_case = any(char.isupper() for char in value) and any(char.islower() for char in value)
    return has_digit or has_symbol or mixed_case


def _redact_kv(match: re.Match[str]) -> str:
    value = match.group("val")
    if value.isdigit() and not _NUMERIC_IS_STILL_SECRET.search(match.group("key")):
        return match.group(0)
    scheme, sep, rest = value.partition(" ")
    if scheme.lower() in _SCHEMES:
        if not sep or not rest.strip():
            return match.group(0)
        return f"{match.group('key')}{match.group('sep')}{scheme}{sep}{REDACTED}"
    return f"{match.group('key')}{match.group('sep')}{REDACTED}"


def _redact_shaped(match: re.Match[str]) -> str:
    if not _looks_like_credential(match.group(3)):
        return match.group(0)
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


_COOKIE_PAIR_RE = re.compile(r"^[A-Za-z0-9_.\-]+=\S")


def _redact_cookie(match: re.Match[str]) -> str:
    value, tail = match.group("val"), ""
    quote = match.group("q")
    if quote:
        end = value.find(quote)
        if end != -1:
            value, tail = value[:end], value[end:]
    if not _COOKIE_PAIR_RE.match(value.strip()):
        return match.group(0)
    return f"{match.group('key')}{match.group('sep')}{REDACTED}{tail}"


# Case-sensitive literals in each match of a _PATTERNS rule (None = always run).
_PATTERN_LITERALS: tuple[tuple[str, ...] | None, ...] = (
    ("hf_",),
    ("sk-",),
    (
        "gsk_",
        "xai-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "glpat-",
        "xox",
        "ya29.",
    ),
    ("AIza",),
    ("AKIA", "ASIA"),
    ("eyJ",),
    None,
    ("=",),
)
_PATTERN_GATES: tuple[re.Pattern[str] | None, ...] = tuple(
    None if literals is None else re.compile("|".join(re.escape(literal) for literal in literals))
    for literals in _PATTERN_LITERALS
)
if len(_PATTERN_GATES) != len(_PATTERNS):
    raise RuntimeError("every _PATTERNS rule needs an entry in _PATTERN_GATES")

_SECRET_KEY_WORDS = ("authorization", "key", "token", "secret", "pass")
if not all(any(word in key for word in _SECRET_KEY_WORDS) for key in _SECRET_KEYS.split("|")):
    raise RuntimeError("every _SECRET_KEYS alternative needs a word in _SECRET_KEY_WORDS")
# IGNORECASE folds e.g. the Kelvin sign onto "k", so regex gates non-ASCII text.
_FOLDED_GATE_RES = {
    words: re.compile("(?i)" + "|".join(words))
    for words in (("authorization",), ("bearer",), ("cookie",), _SECRET_KEY_WORDS)
}


def _has_folded(text: str, lowered: str | None, words: tuple[str, ...]) -> bool:
    if lowered is None:
        return _FOLDED_GATE_RES[words].search(text) is not None
    for word in words:
        if word in lowered:
            return True
    return False


def _lowered(text: str) -> str | None:
    return text.lower() if text.isascii() else None


# _KV_RE can't match across escaped quotes, so decode nested JSON strings.
_JSON_STRING = re.compile(r'"(?:[^"\\\x00-\x1f]|\\.)*"?')
_JSON_COLON = re.compile(r"\s*:\s*")
_JSON_SECRET_KEY = re.compile(_KEY_START + r"(?:" + _SECRET_KEYS + r")$", re.IGNORECASE)
_JSON_DECODER = json.JSONDecoder()
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _mask_json_strings(text: str, *, inside_message: bool = False) -> str:
    parts: list[str] = []
    written = pos = 0
    while match := _JSON_STRING.search(text, pos):
        pos = match.end()
        token = match[0]
        if inside_message and (colon := _JSON_COLON.match(text, pos)):
            try:
                key = json.loads(token) if "\\" in token else token[1:-1]
            except ValueError:
                continue
            if _JSON_SECRET_KEY.search(key):
                # A string may be truncated, so don't decode it.
                if value := _JSON_STRING.match(text, colon.end()):
                    end = value.end()
                    if value[0] == '""':
                        continue
                else:
                    try:
                        parsed, end = _JSON_DECODER.raw_decode(text, colon.end())
                    except (ValueError, RecursionError):
                        continue
                    if parsed is None or isinstance(parsed, bool):
                        continue
                    is_number = isinstance(parsed, (int, float))
                    if is_number and not _NUMERIC_IS_STILL_SECRET.search(key):
                        continue
                parts.extend((text[written : colon.end()], '"<redacted>"'))
                written = pos = end
            continue
        if r"\"" in token and ":" in token:
            try:
                message = json.loads(token)
            except ValueError:
                continue
            masked = _mask_json_strings(message, inside_message = True)
            if masked != message:
                # Keep non-ASCII for redact_native_paths; lone surrogates stay escaped.
                encoded = json.dumps(masked, ensure_ascii = token.isascii())
                if not token.isascii():
                    encoded = _SURROGATE_RE.sub(lambda m: f"\\u{ord(m[0]):04x}", encoded)
                parts.extend((text[written : match.start()], encoded))
                written = pos
    if not parts:
        return text
    parts.append(text[written:])
    return "".join(parts)


def redact_log_text(text: str) -> str:
    if not text:
        return text
    # Strip ANSI first: escapes between key and value defeat the rules.
    if _ANSI_INTRODUCER_RE.search(text):
        text = _strip_ansi(text)
    if r"\"" in text and ":" in text:
        text = _mask_json_strings(text)
    for (pattern, replacement), gate in zip(_PATTERNS, _PATTERN_GATES):
        if pattern is _URL_LOGIN:
            if "://" in text:
                text = redact_url_logins(text, REDACTED + "@", password_only = True)
        elif gate is None or gate.search(text) is not None:
            text = pattern.sub(replacement, text)
    lowered = _lowered(text)
    # Before _KV_RE, which would mask "Basic" and leave the credential.
    if _has_folded(text, lowered, ("authorization",)):
        text = _AUTH_HEADER_RE.sub(r"\1\2" + REDACTED, text)
        lowered = _lowered(text)
    if _has_folded(text, lowered, ("bearer",)):
        text = _SCHEME_RE.sub(_redact_shaped, text)
        lowered = _lowered(text)
    if _has_folded(text, lowered, ("cookie",)):
        text = _COOKIE_RE.sub(_redact_cookie, text)
        lowered = _lowered(text)
    if (":" in text or "=" in text) and _has_folded(text, lowered, _SECRET_KEY_WORDS):
        text = _KV_RE.sub(_redact_kv, text)
        lowered = _lowered(text)
    if "--" in text and _has_folded(text, lowered, _SECRET_KEY_WORDS):
        text = _FLAG_RE.sub(_redact_kv, text)
    try:
        from utils.native_path_leases import redact_native_paths
        text = redact_native_paths(text)
    except Exception:
        pass
    return text


_ASSIGNED_RE = re.compile(
    r"""(?<![\w.-])-{0,2}"""
    r"""(?P<name>(?:(?i:(?:api|access|auth|client|private|refresh|secret)[ ](?=key|token|secret)))?"""
    r"""[A-Za-z_][\w.-]{0,63})"""
    r"""\\*["']?(?P<sep>[ \t]*[:=][ \t]*)"""
    r"""(?:\\*"(?P<double>[^"\\\n]+)|\\*'(?P<single>[^'\\\n]+)|(?P<bare>[^\s"',;]+))"""
)
_CAMEL_HUMP_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_PASSWORD_NAME_RE = re.compile(r"(?i)pass(word|wd|phrase)$|secret$")
# A variable, a template slot, a type or a call.
_STAND_IN_RE = re.compile(
    r"(?i)\$[{(]?[a-z_].*|%\w+%?|<[^<>]*>?|\{+\s*[\w.]*|\*+|(?:your|xxx|\.\.\.).*"
    r"|[a-z_][\w.]*[\[(].*|[a-z_]+(?:\.[a-z_]+)+"
)
_WORDS_RE = re.compile(r"[A-Za-z][a-z]{1,18}(?:[-/_][a-z]{1,19})*")


def _is_secret_name(name: str) -> bool:
    snake = _CAMEL_HUMP_RE.sub("_", re.sub(r"[-. ]", "_", name)).upper()
    # Not max_tokens or tokenizer.
    words = re.sub(r"TOKENS|TOKENI[SZ]\w*", "", snake)
    return (
        snake in SECRET_ENV_EXACT
        or any(marker in words for marker in SECRET_ENV_MARKERS)
        or _JSON_SECRET_KEY.search(name) is not None
    )


def _is_secret_value(name: str, value: str, assigned: bool) -> bool:
    value = value.strip().rstrip(".,:!?)}]")
    if len(value) < 6 or _STAND_IN_RE.fullmatch(value):
        return False
    has_digit = any(char.isdigit() for char in value)
    if _PASSWORD_NAME_RE.search(name):
        # After a colon, a plain word is prose: "password: required".
        return assigned or has_digit or len(value) >= 20 or any(c in "!@#$%^&*+=~" for c in value)
    if value.isdigit():
        return False
    return len(value) >= 8 and (has_digit or len(value) >= 20) and not _WORDS_RE.fullmatch(value)


def holds_credential(text: str) -> bool:
    """Whether text about to be shared holds a secret. Unlike in a log, a harmless word must not count."""
    for pattern, _ in _PATTERNS:
        # Shorter ones only name a format: "ghp_...".
        if pattern is not _URL_LOGIN and any(len(m[0]) >= 16 for m in pattern.finditer(text)):
            return True
    if any(_is_secret_value("", match[3], False) for match in _SCHEME_RE.finditer(text)):
        return True
    for match in _ASSIGNED_RE.finditer(text):
        value = match["double"] or match["single"] or match["bare"]
        if _is_secret_name(match["name"]) and _is_secret_value(
            match["name"], value, match["sep"] == "="
        ):
            return True
    return any(
        _is_secret_value(match["key"], match["val"], False) for match in _FLAG_RE.finditer(text)
    )
