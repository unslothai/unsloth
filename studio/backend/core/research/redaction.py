# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Strips credentials and private addresses from search queries; escapes prompt tags in evidence."""

from __future__ import annotations

import difflib
import ipaddress
import re
from urllib.parse import quote, quote_plus, unquote


# Any occurrence inside untrusted evidence is escaped so gathered content cannot close a prompt block early.
_PROMPT_DELIMITER_TAGS = re.compile(
    r"</?\s*(?:untrusted_web_evidence|untrusted_evidence|source_catalog"
    r"|document_source_catalog|conversation_context_json|research_question"
    r"|approved_plan|untrusted_research_state_json|research_state_json"
    r"|untrusted_query_history_json|query_history_json"
    r"|untrusted_synthesis_audit_json|synthesis_audit_json|user_attachments|user_message)\s*>",
    re.IGNORECASE,
)
# Escaped so evidence cannot move the report boundary; spelled out to avoid importing prompts.
_REPORT_BOUNDARY_TAG = re.compile(r"<!--\s*UNSLOTH_FINAL_REPORT\s*-->")
# RFC 9110 11.4: credentials = auth-scheme [ 1*SP ( token68 / #auth-param ) ].
# IANA registry plus vendor schemes; not OAuth/Mutual, mostly prose ("OAuth 2.0", "Mutual TLS").
_REGISTERED_AUTH_SCHEMES = frozenset(
    {
        "aws4-hmac-sha256",
        "basic",
        "bearer",
        "concealed",
        "digest",
        "dpop",
        "gnap",
        "hawk",
        "hoba",
        "negotiate",
        "ntlm",
        "privatetoken",
        "scram-sha-1",
        "scram-sha-256",
        "sharedkey",
        "sharedkeylite",
        "token",
        "vapid",
    }
)
_SCHEME_ALTERNATION = "|".join(
    sorted(map(re.escape, _REGISTERED_AUTH_SCHEMES), key = len, reverse = True)
)
# Rich-text pastes carry no-break and thin spaces where a header has plain ones.
_HSPACE = "[ \\t\u00a0\u2000-\u200a\u202f\u205f\u3000]"
_AUTH_PARAM = r"""(?:[\w!#$%&'*+.^`|~-]+=(?:[ \t]+(?=\\?["'“‘]|[^\s,"]+[ \t]*,[ \t]*[\w!#$%&'*+.^`|~-]+[ \t]*=)|(?:(?<=key=)|(?<=token=)|(?<=secret=)|(?<=password=)|(?<=credential=)|(?<=signature=)|(?<=nonce=)|(?<=response=))(?:[ \t]*\r?\n)?[ \t]+)?|[\w!#$%&'*+.^`|~-]+[ \t]+=[ \t]*|(?=[A-Za-z_-]{1,15}\*?=)(?-i:[A-Z]?[a-z][a-z_-]*(?:[A-Z][a-z_-]+)*|[A-Z][A-Z_-]*)\*?=[ \t]*)(?:\\"[^"\r\n]*?\\"|"(?:[^"\\\r\n]|\\.)*"|'[^'\r\n]*'|“[^”\r\n]*”|‘[^’\r\n]*’|[^\s\u00a0\u2000-\u200a\u202f\u205f\u3000,"=()<>\[\]{}”’][^\s\u00a0\u2000-\u200a\u202f\u205f\u3000,"()<>\[\]{}”’]*)""".replace(
    r"[ \t]", _HSPACE
)
_QUERY_AUTHORIZATION = re.compile(
    rf"""(?aix)(?<![A-Za-z0-9])(?:(?<=proxy-)|(?<=x-)|(?<=http_)|(?<=x_)|(?<![a-z][-_]))authorization(?:[ \t_-]*header(?:[ \t_-]*value)?)?(?:\\?["'”’]\]?[ \t]*(?:=>|[:=,])(?:[ \t]*(?:\r?\n[ \t]*)?\\?["'“‘]value\\?["'”’][ \t]*[:=])?|\]?[*_~`]*[ \t]*(?:=>|[:=])[*_~`]*)(?:[ \t]*\r?\n)?[ \t]*(?:\[[ \t]*(?:\r?\n[ \t]*)?)?\\?["'“‘]?(?P<scheme>[\w!#$%&'*+.^`|~-]+)(?:[ \t]+|[ \t]*\r?\n[ \t]+)[*_~`"'“‘]*
    (?P<credentials>(?:(?<=basic\s)|(?<=bearer\s)|(?<=negotiate\s)|(?<=ntlm\s))(?:[\w.~+/-]|\\/)+=*(?![\w"'“‘])
    |(?:,[ \t]*)*{_AUTH_PARAM}(?:(?:[ \t]*,)+[ \t]*(?:\r?\n[ \t]*)?{_AUTH_PARAM})*|[\w.~+/-]+(?::[\w.~+/-]+)*=*)
    (?P<more>(?:[ \t]*,[ \t]*(?:\r?\n[ \t]*)?(?:
    (?:{_SCHEME_ALTERNATION}
    |[\w-]*(?:key|token|secret|password|credential|signature)|(?P=scheme))(?:[ \t]+|[ \t]*\r?\n[ \t]+)
    (?:[\w.~+/-]+(?::[\w.~+/-]+)*=*(?=[\s,"'`)\]}}>”’.;!?—–]|$)(?![ \t]*=)(?!(?<==)["'“‘][^"'”’\s,]*["'”’])|{_AUTH_PARAM}(?:(?:[ \t]*,)+[ \t]*{_AUTH_PARAM})*)
    |(?!(?:HTTP|GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|CONNECT|TRACE)[ \t])(?:(?-i:[A-Z][A-Za-z0-9]*[-\d][\w!#$%&'*+.^`|~-]*|[A-Z]{{2,}}(?=[ \t]+[\w!#$%&'*+.^`|~-]*(?:key|token|secret|password|credential|signature)\*?[ \t]*=)))[ \t]+{_AUTH_PARAM}(?:(?:[ \t]*,)+[ \t]*{_AUTH_PARAM})*
    |(?!(?:HTTP|GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|CONNECT|TRACE)[ \t])(?-i:[A-Z][A-Za-z0-9-]*[ \t]+(?![\w.~+/-]+=+[^\s,=])(?=[\w.~+-][\w.~+/-]{{7}})(?=[\w.~+/:-]*(?:[\d+/=]|[a-z][A-Z]|[A-Z]{{2}})|[\w.~+/-]{{16}})[\w.~+/-]+(?::[\w.~+/-]+)*=*)))*)""".replace(
        r"[ \t]", _HSPACE
    )
)
_REVERSED_HAR_HEADER = re.compile(
    r"""(?i)(?P<value>\\?"value\\?"\s*:\s*\\?"(?:[^"\\]|\\.)*?\\?")(?P<sep>\s*,\s*)"""
    r"""(?P<name>\\?"name\\?"\s*:\s*\\?"(?:proxy-|x-)?authorization\\?")"""
)
_QUERY_AUTHORIZATION_ARRAY = re.compile(
    r"""(?i)(?<![A-Za-z0-9])authorization(?:\\?["'”’]\]?\s*(?:=>|[:=,])|\]?\s*(?:=>|[:=]))\s*\[(?P<members>[^\[\]]*)\]"""
)
_ARRAY_MEMBER = re.compile(
    r"""(?<!\\)"((?:[^"\\]|\\.)*)"|\\"((?:[^"\\]|\\.)*?)\\"|'([^']*)'|“([^”]*)”|‘([^’]*)’"""
)
_AUTH_PARAM_PAIR = re.compile(
    r"""([\w!#$%&'*+.^`|~-]+)[ \t]*=(?:[ \t]*\r?\n)?[ \t]*(\\"[^"\r\n]*?\\"|"(?:[^"\\\r\n]|\\.)*"|'[^'\r\n]*'|“[^”\r\n]*”|‘[^’\r\n]*’|[^\s\u00a0\u2000-\u200a\u202f\u205f\u3000,]+)""".replace(
        r"[ \t]", _HSPACE
    )
)
# Digest parameters that describe the challenge rather than prove identity.
_PUBLIC_AUTH_PARAMS = frozenset(
    {"algorithm", "charset", "domain", "nc", "qop", "realm", "stale", "uri", "userhash"}
)
# Prose after "Authorization:" ("design patterns", "RBAC role=admin") is not a credential.
_CREDENTIAL_SHAPE = re.compile(r"(?=.{4})(?:.*(?:[\d+/=]|[a-z][A-Z]|[A-Z]{2})|.{16})")
_AUTH_SECRET_PARAM_SUFFIXES = (
    "credential",
    "key",
    "nonce",
    "password",
    "response",
    "secret",
    "signature",
    "token",
)
_REGISTERED_SCHEME_NAMES = frozenset(
    re.sub(r"[^a-z0-9]", "", name) for name in _REGISTERED_AUTH_SCHEMES
)
_COALESCED_MEMBER = re.compile(
    rf"\s*,\s*(?=(?:{_SCHEME_ALTERNATION}|[\w-]*(?:key|token|secret|password|credential|signature))\s"
    r"|(?!(?-i:HTTP|GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|CONNECT|TRACE)\s)(?-i:[A-Z][A-Za-z0-9]*[-\d][\w!#$%&'*+.^`|~-]*|[A-Z]{2,}(?=\s+[\w!#$%&'*+.^`|~-]*(?:key|token|secret|password|credential|signature)\*?\s*=))\s+[\w!#$%&'*+.^`|~-]+\s*="
    r"|(?!(?-i:HTTP|GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|CONNECT|TRACE)\s)(?-i:[A-Z][A-Za-z0-9-]*\s+(?![\w.~+/-]+=+[^\s,=])(?=[\w.~+-][\w.~+/-]{7})(?=[\w.~+/:-]*(?:[\d+/=]|[a-z][A-Z]|[A-Z]{2})|[\w.~+/-]{16})))",
    re.IGNORECASE,
)
_TOKEN_PUNCTUATION = "\"'`,;:()[]{}<>“”‘’"
_QUERY_CREDENTIAL = re.compile(
    r"""(?ix)(?<![A-Za-z0-9])(?P<label>api[\s_-]?key|access[\s_-]?(?:key|token)
    |auth[\s_-]?token|bearer[\s_-]?token|client[\s_-]?secret|private[\s_-]?key
    |refresh[\s_-]?token|session[\s_-]?token|password|secret
    |(?<!(?<![a-z])pre[\s_-])(?<!(?<![a-z])post[\s_-])(?<!(?<![a-z])non[\s_-])
    (?<!(?<![a-z])prior[\s_-])authorization
    |(?<!(?<![A-Za-z0-9])design[\s_-])(?<!(?<![A-Za-z0-9])cancellation[\s_-])
    (?<!(?<![A-Za-z0-9])unexpected[\s_-])
    (?<!(?<![A-Za-z0-9])(?:pad|eos|bos|unk|sep|cls)[\s_-])(?<!(?<![A-Za-z0-9])mask[\s_-])
    (?<!(?<![A-Za-z0-9])(?:image|audio|video)[\s_-])token)\s*[:=]\s*
    (?P<value>"[^"]*"|'[^']*'|“[^”]*”|‘[^’]*’|[^\s,;]+)"""
)
_QUERY_NAMED_ASSIGNMENT = re.compile(
    r"""(?x)(?<![A-Za-z0-9])(?P<label>[A-Za-z][A-Za-z0-9_-]{0,100})\s*[:=]\s*
    (?P<value>"[^"]*"|'[^']*'|“[^”]*”|‘[^’]*’|[^\s,;]+)"""
)
_QUERY_CREDENTIAL_SUFFIXES = (
    "apikey",
    "accesskey",
    "accesstoken",
    "authtoken",
    "bearertoken",
    "clientsecret",
    "privatekey",
    "refreshtoken",
    "secretkey",
    "sessiontoken",
    "authorization",
    "password",
    "token",
)
# Tokenizer special tokens ("pad_token = eos_token") are config, not credentials.
_QUERY_PUBLIC_ASSIGNMENT_SUFFIXES = (
    "designtoken",
    "cancellationtoken",
    "unexpectedtoken",
    "padtoken",
    "eostoken",
    "bostoken",
    "unktoken",
    "septoken",
    "clstoken",
    "masktoken",
    "imagetoken",
    "audiotoken",
    "videotoken",
)
# Bearer tokens carry no key=value label; short words and prose ("bearer authentication") are kept.
_QUERY_BEARER = re.compile(r"""(?i)\bbearer\s+\\?["'“‘]?((?:[A-Za-z0-9._~+/=-]|\\/){8,}\S*)""")
_BEARER_PROSE_WORD = (
    r"(?:auth(?:entication|enticated?|ori[sz]ation|ori[sz]ed)|credentials?|securit(?:y|ies)"
    r"|instruments?|certificates?|documents?|middleware|mechanisms?|strateg(?:y|ies)"
    # Lowercase English words by suffix ("validation", "implementation"); random keys rarely end so.
    r"|(?-i:[a-z]+(?:tion|sion|ment|ness|ance|ence|ity|ing|ture|able|ible|ive|ator))s?)"
)
_BEARER_PROSE = re.compile(
    rf"""(?i){_BEARER_PROSE_WORD}(?:\\?/{_BEARER_PROSE_WORD})*[.,;:!?)\]}}"'”’]*"""
)
# Chat search rewrites only plain "scheme://user:password@host" userinfo; any other userinfo shape,
# and any credential near quotes, escapes or brackets, makes the whole query too risky to send.
_QUERY_URL_PASSWORD = re.compile(
    r"(?<=://)([\w.~%!$*+-]*):(?P<password>[\w.~%!$*+=:-]*)@(?=[^\s/?#@]*(?:[\s/?#]|$))"
)
# Userinfo scans stop at "/" or "%2F" so repeated URL candidates stay linear.
# Backticks and Markdown brackets close a URL, so a scan never runs past them.
_USERINFO_CHAR = r"""(?:(?!%2[Ff])[^/?#@"'”’`)\]>])"""
_USERINFO_WORD = r"""(?:(?!%2[Ff])[^\s/?#@"'”’`)\]>])"""
_USERNAME_WORD = r"""(?:(?!%2[Ff])[^\s/?#@:"'”’`)\]>]|['’](?=\w))"""
# curl -u / --user / --proxy-user / -U take "user:password" (docker -u uid:gid does not);
# --oauth2-bearer takes a token.
_CURL_USER = re.compile(
    # Only argument-free flags group before u/U ("-sSu"); "-HUser-Agent:x" is a header.
    # -x / --proxy may embed "user:password@" without a scheme.
    # A long option needs its separator: "option --user: requires parameter" is an error message.
    # Short options are case-sensitive (-e is --referer, -E is --cert); long ones are not.
    r"(?s)\b(?i:curl)\b.*?\s(?:(?:-[0-9#BGIJLNORSZafgijklnqsvZ]*[uU](?:\s+|=)?|(?i:--user|--proxy-user)(?:\s+|=))"
    r"""(?:"[^"\n]*:|'[^'\n]*:|[^\s:]+:|:\S)"""
    r"|(?i:--(?:proxy-)?pass)(?:\s+|=)\S"
    # --cert file:password; a Windows drive ("C:\\certs") is part of the file name.
    r"|(?:-E(?:\s+|=)?|(?i:--cert|--proxy-cert)(?:\s+|=))['\"]?"
    r"(?:[A-Za-z]:[\\/][^\s:'\"]+|(?![A-Za-z]:[\\/])[^\s:'\"]+):[^\s'\"]"
    r"|(?:-[0-9#BGIJLNORSZafgijklnqsvZ]*x|(?i:--proxy))(?:\s+|=)?['\"]?[^\s@]*:[^\s@]*@"
    r"|(?i:--oauth2-bearer)(?:\s+|=)['\"]?[\w.~+/=-]{8,})"
)
# A subscript assignment names its credential in brackets: headers["X-API-Key"] = "...".
_SUBSCRIPT_LABEL = re.compile(
    r"""\[\s*\\?["']([A-Za-z][\w-]{0,100})\\?["']\s*\]\s*(?::|=(?!=))"""
    # ... and so does a header setter call: headers.set("X-API-Key", "...").
    r"""|\.(?i:set|append|add|put|\w*header|\w*request_?property)\s*\(\s*"""
    r"""\\?["']([A-Za-z][\w-]{0,100})\\?["']\s*,"""
    # ... and a name/value pair in a headers array: new Headers([["X-API-Key", "..."]]).
    r"""|\[\s*\\?["']([A-Za-z][\w-]{0,100})\\?["']\s*,"""
)
# A credential passed as its own CLI argument ("--api-key VALUE"), checked for a key shape.
_CLI_SECRET_OPTION = re.compile(
    r"(?i)(?:^|\s)--?(api[-_]?key|token|(?:[a-z]+[-_])?(?:password|passwd)|secret|client[-_]?secret"
    r"|(?:access|auth|hf|bearer|refresh)[-_]?token)(?:\s+|=)(\"[^\"\n]+\"|'[^'\n]+'|[^\s'\"-][^\s'\"]*)"
)
# Words that follow an option name in a question about it, not a value.
_CLI_PROSE_VALUES = frozenset(
    "option options flag flags argument arguments parameter parameters prompt field value "
    "usage example examples is not and or the to for in with without does doesnt required "
    "missing stdin file env variable".split()
)
# HTTP(S)_PROXY=user:password@host needs no scheme.
_PROXY_ENV_USERINFO = re.compile(r"(?i)\b\w*_proxy\s*=\s*['\"]?(?:\w+://)?[^\s:@/'\"]*:[^\s@'\"]+@")
# Any HAR object naming Authorization, whatever members sit between its name and value.
_HAR_AUTHORIZATION = re.compile(
    r'(?i)\{[^{}]*?\\?"name\\?"\s*:\s*\\?"[\w-]*authorization\\?"[^{}]*\}'
)
_HAR_VALUE = re.compile(r'(?i)\\?"value\\?"\s*:\s*\\?"((?:[^"\\]|\\[^"])*)')
# A HAR header entry names its credential in "name" ({"name":"X-Api-Key","value":...}).
_HAR_HEADER_NAME = re.compile(r'(?i)\\?"name\\?"\s*:\s*\\?"([^"\\]{1,100})\\?"')
_SPACED_PUBLIC_LABEL = re.compile(
    r"(?i)(?<![a-z0-9])(pre|post|non|prior|design|cancellation|unexpected)[ \t]+(authorization|token)(?=\s*[:=])"
)
_VARIABLE_REFERENCE = re.compile(r"\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*)|%[A-Za-z_]\w*%")
_JSON_ESCAPE = re.compile(r"\\+u([0-9A-Fa-f]{4})")
# "scheme://service account:password@host": whitespace inside a username.
_QUERY_URL_SPACED_USERNAME = re.compile(
    rf"(?::|%3A)(?:/|\\/|%2F){{2}}{_USERNAME_WORD}+(?:[ \t]+{_USERNAME_WORD}+)+:(?:(?!%2[Ff])[^\s/?#])*@",
    re.I,
)
_QUERY_URL_SPACED_USERINFO = re.compile(
    rf"""(?::|%3A)(?:/|\\/|%2F){{2}}(?:(?!%2[Ff])[^\s/?#:\[])*:(?!\d*(?:,[\w.-]+(?::\d+)?)*[,.;:)]?["'”’]?\s)"""
    rf"(?:{_USERINFO_WORD}|@)*\s{_USERINFO_CHAR}*@",
    re.I,
)
# Any whitespace in userinfo (username or a port-like first password word); refused next to quotes
# or other ambiguous syntax.
_QUERY_URL_SPACED_ANY = re.compile(
    rf"(?::|%3A)(?:/|\\/|%2F){{2}}(?!\[)(?![\w.-]+:\d+(?:,[\w.-]+(?::\d+)?)+\s)"
    rf"(?={_USERINFO_CHAR}*:){_USERINFO_WORD}*\s{_USERINFO_CHAR}*@",
    re.I,
)
_QUERY_LABEL = re.compile(r"""(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9_-]{0,100})\\*["'”’]?\s*[:=]""")
_QUERY_SPACED_LABEL = re.compile(
    r"""(?i)(?<![a-z0-9])(?:api|access|private|client|secret|refresh|session|auth|bearer)\s+"""
    r"""(?:key|token|secret)\\*["'”’]?\s*[:=]"""
)
_SCHEME_ONLY_VALUE = re.compile(
    rf"""(?i)\s*(?:\\?["'“‘])?(?:{_SCHEME_ALTERNATION})"""
    # A concatenation ("Bearer" + " " + token) is not scheme-only.
    r"""(?:\\?["'”’](?![^\s,;}\])])(?!\s*\+)|(?=\s*(?:$|[,;}\])])))"""
)
# Anything beyond plain ASCII query text (quotes, escapes, brackets, line breaks, odd whitespace).
_QUERY_AMBIGUOUS = re.compile(r"[^A-Za-z0-9 \t.:/@=+_!$*~%?&#,-]|[,&](?=\S)")
_QUERY_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_QUERY_PRIVATE_ID = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_QUERY_OPAQUE_TOKEN = re.compile(
    r"\b(?:eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|sk-[A-Za-z0-9_-]{16,}|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{16,}"
    r"|hf_(?:oauth_[A-Za-z0-9._~+/=-]{20,}|[A-Za-z0-9]{20,})|glpat-[A-Za-z0-9_-]{20,}"
    r"|AKIA[A-Z0-9]{16})\b"
    # A Google key may end in "-", where \b cannot close it.
    r"|\bAIza[0-9A-Za-z_-]{35}(?![\w-])"
)
# Requires separators or '+' so bare numeric research terms are not redacted.
_QUERY_PHONE = re.compile(
    r"(?<!\w)\+\d[\d\s().-]{7,17}\d(?!\w)|(?<!\w)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_QUERY_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_QUERY_IPV6 = re.compile(
    r"(?<![0-9A-Fa-f:])\[?(?:[0-9A-Fa-f]{0,4}:){2,}[0-9A-Fa-f.]*(?:%[A-Za-z0-9_.-]+)?\]?"
    r"(?![0-9A-Fa-f:])"
)
_QUERY_LABELED_PRIVATE_ID = re.compile(
    r"(?ix)\b(?:passport|driver(?:'s)?[\s_-]?licen[cs]e|national[\s_-]?id"
    r"|tax[\s_-]?id|account[\s_-]?(?:number|no))\s*[:=#-]?\s*[A-Za-z0-9][A-Za-z0-9_-]{4,24}\b"
)
_QUERY_PAYMENT_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def _luhn_valid(candidate: str) -> bool:
    digits = [int(character) for character in candidate if character.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _redact_nonpublic_ip(match: "re.Match[str]") -> str:
    try:
        return " " if not ipaddress.ip_address(match.group(0)).is_global else match.group(0)
    except ValueError:
        return match.group(0)


def _redact_nonpublic_ipv6(match: "re.Match[str]") -> str:
    # Strip brackets and any zone id before validating; redact non-global addresses.
    candidate = match.group(0).strip("[]").split("%", 1)[0]
    try:
        return " " if not ipaddress.ip_address(candidate).is_global else match.group(0)
    except ValueError:
        return match.group(0)


def _escape_link_destination(url: str) -> str:
    # Escape an unbalanced ")" so a source URL cannot close the citation and inject a link.
    out: list[str] = []
    depth = 0
    for char in url:
        if char == "\\":
            out.append("\\\\")
        elif char == "(":
            depth += 1
            out.append(char)
        elif char == ")" and depth == 0:
            out.append("\\)")
        else:
            if char == ")":
                depth -= 1
            out.append(char)
    return "".join(out)


def _shield_untrusted(text: str) -> str:
    """Escapes delimiter tags and the report boundary marker in untrusted evidence so it cannot
    close a wrapper block to inject model instructions or move the report boundary."""
    if not text:
        return text

    def escape(match: re.Match) -> str:
        return match.group(0).replace("<", "&lt;").replace(">", "&gt;")

    return _REPORT_BOUNDARY_TAG.sub(escape, _PROMPT_DELIMITER_TAGS.sub(escape, text))


def _escape_echo(text: str) -> str:
    return re.sub(
        r"%([0-9A-Fa-f])([0-9A-Fa-f])",
        lambda m: "%"
        + "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else c for c in m.groups()),
        re.escape(text),
    )


def _authorization_values(match: re.Match) -> list[str]:
    """Decoded credential values of an Authorization match; empty when it reads as prose."""
    found = match["credentials"]
    if re.fullmatch(r"(?:[\w.~+/-]|\\/)+(?::[\w.~+/-]+)*=*", found):
        pairs = [("", found)]
    else:
        pairs = [
            (name.lower(), value)
            for name, value in _AUTH_PARAM_PAIR.findall(found)
            if name.lower() not in _PUBLIC_AUTH_PARAMS
        ]
    raw = [value.strip("\\\"'“”‘’") for _, value in pairs]
    pairs = [(name, re.sub(r"\\(.)", r"\1", value.strip("\\\"'“”‘’"))) for name, value in pairs]
    values = [value for _, value in pairs] + [value for value in raw if "\\" in value]
    coalesced = []
    repeated = rf"\s*,\s*(?={re.escape(match['scheme'])}\s)"
    members = _COALESCED_MEMBER.split(match["more"] or "")
    members = [piece for member in members for piece in re.split(repeated, member, flags = re.I)]
    for member in members[1:]:
        parsed = _QUERY_AUTHORIZATION.match("Authorization: " + member)
        coalesced += _authorization_values(parsed) if parsed else []
    scheme = re.sub(r"[^a-z0-9]", "", match["scheme"].lower())
    if (
        scheme in _REGISTERED_SCHEME_NAMES
        or (scheme.endswith(_AUTH_SECRET_PARAM_SUFFIXES) and not _public_label(match["scheme"]))
    ) or any(
        (name.endswith(_AUTH_SECRET_PARAM_SUFFIXES) and not _public_label(name))
        or _CREDENTIAL_SHAPE.match(value)
        for name, value in pairs
    ):
        # "dXNl...= server" also parses as a parameter; keep the padded token68 itself.
        padded = [piece for piece in found.split() if re.fullmatch(r"[\w.~+/-]+=+", piece)]
        return values + padded + coalesced
    return coalesced


def _array_values(match: re.Match) -> list[str]:
    values = []
    members = ["".join(groups) for groups in _ARRAY_MEMBER.findall(match["members"])]
    # Unquoted lists, as Java/Spring prints them: {Authorization=[Basic a, Basic b]}.
    for text in members or [member.strip() for member in match["members"].split(",")]:
        member = _QUERY_AUTHORIZATION.match("Authorization: " + text)
        if member:
            values += _authorization_values(member)
    return values


def _public_label(label: str) -> bool:
    # Public labels must be whole components: pad_token is tokenizer config, SPLUNK_TOKEN is not.
    return any(
        re.search(rf"(?:^|[^a-z0-9]){suffix[:-5]}[\s_-]?token$", label.lower())
        for suffix in _QUERY_PUBLIC_ASSIGNMENT_SUFFIXES
    )


_PROSE_AUTHORIZATION_PREFIXES = frozenset({"pre", "post", "non", "prior"})


def _credential_label(label: str) -> bool:
    # "pre-authorization" (insurance, payments) is prose; APP_AUTHORIZATION is a credential.
    prefix = re.search(r"(?:^|[^a-z0-9])([a-z]+)[\s_-]authorization$", label.lower())
    if prefix and prefix[1] in _PROSE_AUTHORIZATION_PREFIXES:
        return False
    normalized = re.sub(r"[^a-z0-9]", "", label.lower())
    return normalized.endswith(_QUERY_CREDENTIAL_SUFFIXES) and not _public_label(label)


def _scheme_only(label: str, value: str) -> bool:
    # "Authorization: Basic" names a scheme; real headers are left to the Authorization pass.
    return (
        re.sub(r"[^a-z0-9]", "", label.lower()).endswith("authorization")
        and value.strip("\"'“”‘’").lower() in _REGISTERED_AUTH_SCHEMES
    )


def _has_credential_label(text: str) -> bool:
    for match in _QUERY_LABEL.finditer(text):
        label = match[1].lower()
        # An authorization label holds a credential unless only a scheme follows;
        # "pre-authorization" is prose.
        if label.endswith("authorization"):
            if _credential_label(label) and not _SCHEME_ONLY_VALUE.match(text, match.end()):
                return True
        elif _credential_label(label) or label.endswith("secret"):
            return True
    return bool(_QUERY_SPACED_LABEL.search(text))


_AUTHORITY_START = re.compile(r"//|%2f%2f")
# Literal delimiters only: an encoded "%2F" inside a password does not end its authority.
# A shell escape ("\\$") stays in the authority; an escaped quote still ends it.
# "#" stays in: a raw "#" inside a pasted password must not end it before its "@".
_AUTHORITY = re.compile(r"""(?:[^/?\s"'`”’<>\\]|\\[^\s"'/]|'(?![\s,;:}\])]*(?:[,;}\])\s]|$)))*""")


def _authorities(token: str) -> list[str]:
    # The authority after every "//" (scheme, scheme-relative or encoded), up to a literal delimiter.
    token = token.lower().replace("\\u003a", ":").replace("\\u002f", "/").replace("\\u0040", "@")
    token = token.replace("\\/", "/").replace("%3a", ":").replace("%40", "@")
    found, position = [], 0
    # Each scan resumes past the previous authority, so repeated separators stay linear.
    while start := _AUTHORITY_START.search(token, position):
        authority = _AUTHORITY.match(token, start.end())
        # A bracketed IPv6 host ("[::1]:3000") holds colons that are not a password separator.
        found.append(re.sub(r"^\[[^\]/]*\]", "", authority[0]))
        position = max(authority.end(), start.end())
    return found


def _has_userinfo(token: str) -> bool:
    return any(":" in part and "@" in part[part.index(":") :] for part in _authorities(token))


def _has_split_userinfo(query: str) -> bool:
    # "scheme://user:pass word@host": the userinfo runs past a space into a later "@".
    tokens = query.split()
    at = [
        index
        for index, token in enumerate(tokens)
        if "@" in token.lower().replace("%40", "@").replace("\\u0040", "@")
    ]
    for index, token in enumerate(tokens[: max(at, default = 0)]):
        for part in _authorities(token):
            # A host list ("h1:27017,h2:27017") is host:port pairs, not a password.
            hosts = part.rstrip("\"'”’)]>,;.:").split(",")
            if (
                ":" in part
                and "@" not in part
                and not all(host.partition(":")[2].isdigit() for host in hosts if ":" in host)
            ):
                return True
    return False


def _loose_credential(label: str, previous: str) -> bool:
    name = re.search(r"[A-Za-z][A-Za-z0-9_-]*$", label)
    name = name[0] if name else ""
    if name.lower() == "key":
        name = f"{previous} {name}"
    lowered = name.lower()
    return (_credential_label(name) or lowered.endswith("secret")) and not lowered.endswith(
        "authorization"
    )


def _has_loose_assignment(query: str) -> bool:
    # YAML ("key: two words") and INI ("key = two words") values may hold spaces and commas; shell
    # "KEY=value" cannot. A credential assigned the loose way with more words after it is ambiguous.
    tokens = query.split()
    for index, token in enumerate(tokens):
        word = lambda offset: tokens[index + offset] if 0 <= index + offset < len(tokens) else ""
        if token in (":", "=") or token.startswith("="):
            label, previous, values = word(-1), word(-2), 2 - bool(token[1:])
        elif ":" in token:
            label, _, value = token.partition(":")
            previous, values = word(-1), 2 - bool(value)
        elif token.endswith("="):
            label, previous, values = token[:-1], word(-1), 2
        else:
            continue
        if word(values) and _loose_credential(label, previous):
            return True
    return False


def _risky_chat_query(query: str, redacted: str) -> bool:
    # Rewriting is trusted only for plain text: a credential near quotes, escapes or brackets, a
    # userinfo shape the URL rule does not cover, or a label that survived redaction all refuse.
    if any(_has_userinfo(_QUERY_URL_PASSWORD.sub(r"\1@", token)) for token in query.split()):
        return True
    # A spaced password is never rewritten, so it refuses with or without quotes; a port is not one.
    if _has_credential_label(redacted) or _QUERY_URL_SPACED_USERINFO.search(query):
        return True
    if _has_split_userinfo(query) or _QUERY_URL_SPACED_USERNAME.search(query):
        return True
    if _has_loose_assignment(query):
        return True
    found = (
        redacted.split() != query.split()
        or _has_credential_label(query)
        or bool(_QUERY_URL_SPACED_ANY.search(query))
    )
    return found and bool(_QUERY_AMBIGUOUS.search(query))


def _chat_query_holds_credential(query: str) -> bool:
    if any(
        # JSON escapes ("\\tBasic ...") count as whitespace, so they cannot hide the credential.
        re.sub(r"\\.", " ", value).strip().lower() not in {"", *_REGISTERED_AUTH_SCHEMES}
        for entry in _HAR_AUTHORIZATION.finditer(query)
        for value in _HAR_VALUE.findall(entry[0])
    ):
        return True
    if (
        _CURL_USER.search(query)
        or _PROXY_ENV_USERINFO.search(query)
        or any(
            # A password can be any word ("opensesame"); keys and tokens must look like keys.
            (
                option.lower().endswith(("password", "passwd"))
                and value.strip("\"'").lower() not in _CLI_PROSE_VALUES
            )
            or _CREDENTIAL_SHAPE.match(value.strip("\"'"))
            for option, value in _CLI_SECRET_OPTION.findall(query)
            # Only a whole $VAR / ${VAR} / %VAR% reference is exempt; single quotes keep "$" literal.
            if value.startswith("'") or not _VARIABLE_REFERENCE.fullmatch(value.strip('"'))
        )
        or any(
            # Authorization values are judged by the header pass, which keeps a bare scheme.
            (_credential_label(name) or name.lower().endswith("secret"))
            and not name.lower().endswith("authorization")
            for name in _HAR_HEADER_NAME.findall(query)
        )
        or any(
            (_credential_label(name) or name.lower().endswith("secret"))
            and not (
                name.lower().endswith("authorization")
                and _SCHEME_ONLY_VALUE.match(query, match.end())
            )
            for match in _SUBSCRIPT_LABEL.finditer(query)
            for name in [match[1] or match[2] or match[3]]
        )
    ):
        return True
    # Spaced public modifiers read like their hyphenated forms ("prior authorization: ...").
    query = _SPACED_PUBLIC_LABEL.sub(r"\1-\2", query)
    # HAR entries are compared in name-first order, so member order alone never refuses.
    query = _REVERSED_HAR_HEADER.sub(r"\g<name>\g<sep>\g<value>", query)
    plain = _redact_public_query(query, authorization = False, credentials_only = True)
    with_authorization = _redact_public_query(query, authorization = True, credentials_only = True)
    return (
        plain != query.split()
        or with_authorization != plain
        or _risky_chat_query(query, " ".join(plain))
    )


def _sanitize_public_query(query: str, *, credentials_only: bool = False) -> str:
    if credentials_only:
        # Chat never sends a rewritten query: any detected credential refuses the whole search.
        # JSON escapes are decoded and Markdown backticks / bold dropped too, so {"pass\u0077ord": ...}
        # and `api_key`=`...` read as password and key labels.
        decoded = _JSON_ESCAPE.sub(lambda match: chr(int(match[1], 16)), query)
        if any(
            map(
                _chat_query_holds_credential,
                dict.fromkeys((query, decoded, re.sub(r"[`*]", "", decoded))),
            )
        ):
            raise ValueError("Query held a credential")
        return query
    # Keep only tokens the plain passes also keep, so this can never remove less than they do.
    query = _REVERSED_HAR_HEADER.sub(r"\g<name>\g<sep>\g<value>", query)
    plain = _redact_public_query(query, authorization = False)
    with_authorization = _redact_public_query(query, authorization = True)
    credentials, exact = set(), set()
    found = [
        value
        for match in _QUERY_AUTHORIZATION.finditer(query)
        for value in _authorization_values(match)
    ]
    found += [
        value
        for match in _QUERY_AUTHORIZATION_ARRAY.finditer(query)
        for value in _array_values(match)
    ]
    for value in found:
        trimmed = value.rstrip(_TOKEN_PUNCTUATION + ".!?")
        for variant in {value, trimmed, trimmed.rstrip("=")}:
            exact.update(
                {
                    quote(variant, safe = "", errors = "surrogatepass"),
                    quote(variant, errors = "surrogatepass"),
                    quote_plus(variant, errors = "surrogatepass"),
                }
            )
            exact.update({variant, variant.replace("/", "\\/")})
            credentials.update(piece for piece in [variant, *variant.split()] if len(piece) >= 8)
    exact.discard("")
    plain = [token for token in plain if not any(piece in token for piece in credentials)]
    tokens = plain
    if with_authorization != plain:
        # 600 tokens cover the 500-character output; the matcher is quadratic past that.
        plain, with_authorization = plain[:600], with_authorization[:600]
        matcher = difflib.SequenceMatcher(None, plain, with_authorization, autojunk = False)
        tokens = [
            token for a, _, size in matcher.get_matching_blocks() for token in plain[a : a + size]
        ]
    query = " ".join(tokens)
    if exact:
        values = sorted(exact, key = len, reverse = True)
        echo = "|".join(r"\s+".join(map(_escape_echo, value.split())) for value in values)
        query = re.sub(
            rf"(?:(?<![\w.~+-])|(?<=%[0-9A-Fa-f]{{2}}))(?:{echo})(?![\w~+-])", " ", query
        )
    query = " ".join(query.split()).strip(" ,;:-")[:500]
    if not any(character.isalnum() for character in query):
        raise ValueError("Research query contained only private or credential-like data")
    return query


def _redact_public_query(
    query: str,
    *,
    authorization: bool,
    credentials_only: bool = False,
) -> list[str]:
    def redact_named_assignment(match: re.Match) -> str:
        if _credential_label(match["label"]) and not _scheme_only(match["label"], match["value"]):
            return " "
        return match.group(0)

    if credentials_only:
        query = _QUERY_URL_PASSWORD.sub(r"\1@", query)
    if authorization:
        query = _QUERY_AUTHORIZATION_ARRAY.sub(
            lambda match: " " if _array_values(match) else match[0], query
        )
        query = _QUERY_AUTHORIZATION.sub(
            lambda match: " " if _authorization_values(match) else match[0], query
        )
    query = _QUERY_CREDENTIAL.sub(
        lambda match: match[0] if _scheme_only(match["label"], match["value"]) else " ", query
    )
    query = _QUERY_NAMED_ASSIGNMENT.sub(redact_named_assignment, query)

    def bearer(match: re.Match) -> str:
        # Chat keeps any word without a key shape ("bearer challenge"); Deep Research stays strict.
        value = match[1].rstrip(".,;:!?)]}\"'”’")
        # A challenge's auth-params ("Bearer error_description=...") are not a token either.
        if _BEARER_PROSE.fullmatch(match[1]) or (
            credentials_only
            and (not _CREDENTIAL_SHAPE.match(value) or re.match(r"[A-Za-z][\w-]*=(?!=|$)", value))
        ):
            return match[0]
        return " "

    query = _QUERY_BEARER.sub(bearer, query)
    if credentials_only:
        return _QUERY_OPAQUE_TOKEN.sub(" ", query).split()
    query = _QUERY_EMAIL.sub(" ", query)
    query = _QUERY_PRIVATE_ID.sub(" ", query)
    query = _QUERY_OPAQUE_TOKEN.sub(" ", query)
    query = _QUERY_PHONE.sub(" ", query)
    query = _QUERY_LABELED_PRIVATE_ID.sub(" ", query)
    query = _QUERY_IPV4.sub(_redact_nonpublic_ip, query)
    query = _QUERY_IPV6.sub(_redact_nonpublic_ipv6, query)
    query = _QUERY_PAYMENT_CARD.sub(
        lambda match: " " if _luhn_valid(match.group(0)) else match.group(0),
        query,
    )
    return query.split()
