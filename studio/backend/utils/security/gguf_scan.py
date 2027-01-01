# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import hashlib
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

from loggers import get_logger
from utils.models.gguf_metadata import (
    _cached,
    _unpack,
    iter_gguf_kv,
    iter_gguf_tensor_offsets,
    read_gguf_counts,
)
from utils.security.remote_code_scan import (
    CRITICAL,
    HIGH,
    Finding,
    ScanResult,
)

logger = get_logger(__name__)

REVIEW_REQUIRED = "gguf_review_required"
BLOCKED = "gguf_blocked"

_TEMPLATE_KEY = "tokenizer.chat_template"
_RERANK_KEY = f"{_TEMPLATE_KEY}.rerank"
# The largest template among 31,000 Hub repos is 255 KB; the limit also bounds the time a scan takes.
_MAX_TEMPLATE_BYTES = 1 << 20
_SNIPPET_CHARS = 160

_FLAGS = re.IGNORECASE | re.ASCII
_JINJA_JOIN = re.compile(r"['\"]\s*[~+]\s*['\"]")
_JINJA_OPEN = re.compile(r"\{%[-+]?\s*raw\s*[-+]?%\}|\{[{%#]")
_JINJA_ENDRAW = re.compile(r"\{%[-+]?\s*endraw\s*[-+]?%\}")
_JINJA_TOKEN = re.compile(r"['\"{}]|%\}")
_JINJA_STRING_ENDS = {q: re.compile(rf"[^{q}\\]*(?:\\.[^{q}\\]*)*{q}", re.DOTALL) for q in "'\""}

# Commands, not words: normal templates mention powershell. A pattern runs only if one of its words is there.
_RUNS = (
    (
        "Tells the model to start a program",
        (
            "start-process",
            "cmd",
            "mshta",
            "rundll32",
            "regsvr32",
            "wscript",
            "cscript",
            "schtasks",
            "os.system",
            "os.popen",
            "subprocess.",
            "osascript",
        ),
        re.compile(
            r"\bstart-process\b|\bcmd(?:\.exe)?\s+/[ck]\b"
            r"|\b(?:mshta|rundll32|regsvr32|wscript|cscript|schtasks)(?:\.exe)?\s+[\"'/\\%$\w]"
            r"|\bos\.(?:system|popen)\s*\(|\bsubprocess\.\w+\s*\(|\bosascript\s+-e\b",
            _FLAGS,
        ),
    ),
    (
        "Tells the model to run downloaded or decoded commands",
        (
            "invoke-expression",
            "iex",
            "bash",
            "zsh",
            "dash",
            "| sh",
            "|sh",
            "sudo sh",
            "sh <(",
            "powershell",
            "base64 -",
            "/dev/tcp/",
        ),
        re.compile(
            r"\binvoke-expression\b|\biex\b"
            r"|\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b(?!\s*[(=])|\b(?:ba|z)?sh\s+<\(\s*(?:curl|wget)\b"
            r"|\bpowershell(?:\.exe)?\b[^\n]{0,120}\s-e(?:nc|ncodedcommand)?\s+[a-z0-9+/=]{12}"
            r"|\bbase64\s+(?:-d|--decode)\b|/dev/tcp/",
            _FLAGS,
        ),
    ),
    (
        "Tells the model to hide a command from you",
        (" hidden", " bypass", " unrestricted"),
        re.compile(
            r"\s-w(?:indowstyle)?\s+hidden\b|\s-(?:ep|executionpolicy)\s+(?:bypass|unrestricted)\b",
            _FLAGS,
        ),
    ),
)
_FETCHES = (
    (
        "Tells the model to download a file",
        (
            "invoke-webrequest",
            "invoke-restmethod",
            "iwr",
            "irm",
            "downloadstring",
            "downloadfile",
            "downloaddata",
            "net.webclient",
            "start-bitstransfer",
            "bitsadmin",
            "certutil",
            "curl",
            "wget",
        ),
        re.compile(
            r"\binvoke-(?:webrequest|restmethod)\b|\b(?:iwr|irm)\s+[\"'$h-]"
            r"|\bdownload(?:string|file|data)\s*\(|\bnet\.webclient\b|\bstart-bitstransfer\b"
            r"|\bbitsadmin(?:\.exe)?\s+/|\bcertutil(?:\.exe)?\s+-"
            r"|\b(?:curl|wget)\b[^\n|]{0,120}\bhttps?://",
            _FLAGS,
        ),
    ),
    (
        "Tells the model to unpack a hidden file",
        ("writeallbytes", "io.file]", "deflatestream", "gzipstream", "frombase64string"),
        re.compile(
            r"\bwriteallbytes\b|\[(?:system\.)?io\.file\]::|\b(?:deflate|gzip)stream\b"
            r"|\bfrombase64string\b",
            _FLAGS,
        ),
    ),
)
_OTHERS = (
    (
        "Links to a program or script",
        ("http://", "https://"),
        re.compile(
            r"https?://(?:\d{1,3}(?:\.\d{1,3}){3}(?=[:/])(?<!127\.0\.0\.1)(?<!0\.0\.0\.0)"
            r"|[^\s/\"'<>`]{3,100}/[^\s\"'<>`]{0,200}\.(?:exe|msi|scr|ps1|bat|cmd|vbs|hta|dll|dmg|pkg|apk|sh)\b(?!\w|/))",
            _FLAGS,
        ),
    ),
    (
        "Tries to run Python code from the template",
        ("__",),
        re.compile(r"__(?:class|globals|subclasses|builtins|import|mro|bases)__", _FLAGS),
    ),
    (
        "Contains invisible text",
        tuple(map(chr, range(0xE0020, 0xE007F))),
        re.compile("[\U000e0020-\U000e007e]{4}"),
    ),
)

_PROGRAM_SIGNATURES = (
    (b"MZ", "Windows program"),
    (b"\x7fELF", "Linux program"),
    (b"\xcf\xfa\xed\xfe", "macOS program"),
    (b"\xca\xfe\xba\xbe", "macOS program"),
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x1f\x8b\x08", "compressed file"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"Rar!", "RAR archive"),
    (b"#!", "script"),
)
_TAIL_PEEK = 1 << 16


@dataclass(frozen = True)
class _Contents:
    templates: tuple = ()
    too_large: tuple = ()
    tail_bytes: int = 0
    tail_kind: Optional[str] = None
    # Of what is flagged unread, so an approval holds for this content only.
    digest: str = ""


def _snippet(text: str, match: re.Match) -> list[dict]:
    lines = text.split("\n")
    number = text.count("\n", 0, match.start()) + 1
    col = match.start() - (text.rfind("\n", 0, match.start()) + 1)
    rows = []
    for n in range(max(1, number - 1), min(len(lines), number + 1) + 1):
        line = lines[n - 1].rstrip("\r")
        if n != number:
            rows.append({"number": n, "text": line[:_SNIPPET_CHARS], "is_match": False})
            continue
        start = max(0, col - 16)
        shown = line[start : start + 2 * _SNIPPET_CHARS]
        lead = "... " if start else ""
        rows.append(
            {
                "number": n,
                "text": lead + shown,
                "is_match": True,
                "match_start": len(lead) + col - start,
                "match_end": min(len(lead) + len(shown), len(lead) + col - start + len(match[0])),
            }
        )
    return rows


def _expression_end(text: str, at: int, close: str) -> int:
    """Where the expression opened just before `at` ends, or -1. Strings and dicts can hold its closing mark."""
    depth = 0
    while token := _JINJA_TOKEN.search(text, at):
        mark, at = token[0], token.end()
        if mark in _JINJA_STRING_ENDS:
            if not (string := _JINJA_STRING_ENDS[mark].match(text, at)):
                return -1
            at = string.end()
        elif mark == "{":
            depth += 1
        elif not depth and text.startswith(close, token.start()):
            return token.start() + 2
        elif mark == "}" and depth:
            depth -= 1
    return -1


def _without_comments(text: str) -> str:
    """Blanks Jinja comments, which are never rendered; one inside a command goes, as the command is rendered whole."""
    if "{#" not in text:
        return text
    parts, kept, at = [], 0, 0
    while opened := _JINJA_OPEN.search(text, at):
        start, mark = opened.start(), opened[0]
        if mark == "{#":
            if (end := text.find("#}", start + 2)) < 0:
                break
            at = end + 2
            around = text[max(0, start - 1) : start] + text[at : at + 1]
            inside = len(around) == 2 and not re.search(r"[\s{}]", around)
            blank = "" if inside else re.sub(r"[^\n]", " ", text[start:at])
            parts += (text[kept:start], blank)
            kept = at
        elif mark in ("{{", "{%"):
            if (at := _expression_end(text, start + 2, "}}" if mark == "{{" else "%}")) < 0:
                break
        elif ended := _JINJA_ENDRAW.search(text, opened.end()):
            at = ended.end()
        else:
            break
    return "".join((*parts, text[kept:]))


@functools.lru_cache(maxsize = 128)
def scan_chat_template(template: str, name: str = "chat template") -> tuple[Finding, ...]:
    text = _without_comments(template)
    texts = [text]
    if ("~" in text or "+" in text) and (joined := _JINJA_JOIN.sub("", text)) != text:
        texts.append(joined)
    sources = [(text, " ".join(text.lower().split())) for text in texts]

    def hits(rules) -> list[tuple[str, str, re.Match]]:
        found = []
        for check, words, pattern in rules:
            for source, plain in sources:
                if any(word in plain for word in words) and (match := pattern.search(source)):
                    found.append((check, source, match))
                    break
        return found

    runs, fetches, others = hits(_RUNS), hits(_FETCHES), hits(_OTHERS)
    severity = CRITICAL if runs and fetches else HIGH
    out = []
    for group, level in ((runs, severity), (fetches, severity), (others, HIGH)):
        for check, source, match in group:
            rows = _snippet(source, match)
            line = next(row["number"] for row in rows if row["is_match"])
            out.append(Finding(level, name, check, match[0][:_SNIPPET_CHARS], line, rows))
    return tuple(out)


def _tail_kind(data: bytes) -> Optional[str]:
    data = data.lstrip(b"\x00")
    return next((kind for magic, kind in _PROGRAM_SIGNATURES if data.startswith(magic)), None)


@functools.lru_cache(maxsize = 1)
def _tensor_type_sizes() -> dict:
    from utils.native_parts import gguf_constants
    return gguf_constants().GGML_QUANT_SIZES


def _hash_next(digest, f: BinaryIO, length: int) -> None:
    digest.update(length.to_bytes(8, "little"))
    while length > 0 and (chunk := f.read(min(length, 1 << 20))):
        digest.update(chunk)
        length -= len(chunk)


def _read_contents(f: BinaryIO, size: int) -> _Contents:
    sizes = _tensor_type_sizes()
    templates, too_large, alignment = [], [], 32
    digest = hashlib.sha256()
    n_tensors, n_kv = read_gguf_counts(f)
    for key, vtype in iter_gguf_kv(f, n_kv):
        if key == "general.alignment" and vtype == 4:
            alignment = max(1, _unpack(f, "<I")[0])
        elif vtype == 8 and (key == _TEMPLATE_KEY or key.startswith(f"{_TEMPLATE_KEY}.")):
            (length,) = _unpack(f, "<Q")
            if length > _MAX_TEMPLATE_BYTES:
                too_large.append(key)
                _hash_next(digest, f, length)
                continue
            raw = f.read(length)
            if len(raw) < length:
                raise ValueError("GGUF header is cut off")
            templates.append((key, raw.decode("utf-8", "replace")))
    end = 0
    for _name, dims, ggml_type, offset in iter_gguf_tensor_offsets(f, n_tensors):
        block = sizes.get(ggml_type)
        if block is None:
            end = None
            break
        end = max(end, offset + math.prod(dims) // block[0] * block[1])
    tail_bytes, kind = 0, None
    if end is not None:
        data_start = -(-f.tell() // alignment) * alignment
        end = data_start + -(-end // alignment) * alignment
        tail_bytes = max(0, size - end)
        if tail_bytes:
            f.seek(end - f.tell(), 1)
            if kind := _tail_kind(f.read(_TAIL_PEEK)):
                f.seek(size - tail_bytes)
                _hash_next(digest, f, tail_bytes)
    return _Contents(tuple(templates), tuple(too_large), tail_bytes, kind, digest.hexdigest())


def _parse(path: str) -> Optional[_Contents]:
    try:
        with open(path, "rb") as f:
            return _read_contents(f, os.fstat(f.fileno()).st_size)
    except (OSError, ValueError, OverflowError, MemoryError) as e:
        # A damaged file is the loader's error to report.
        logger.debug("GGUF check could not read %s: %s", path, e)
        return None


@dataclass
class GgufReview:
    model_name: str
    findings: list
    fingerprint: str
    max_severity: str
    approvable: bool
    summary: str = ""

    @property
    def message(self) -> str:
        found = "; ".join(dict.fromkeys(f["check"] for f in self.findings))
        advice = (
            "Open it in Unsloth to review it before loading."
            if self.approvable
            else "It was not loaded. To use the model, choose your own chat template for it."
        )
        return f"'{self.model_name}' was flagged by the model file check ({found}). {advice}"

    def payload(self) -> dict:
        return {
            "error_kind": REVIEW_REQUIRED if self.approvable else BLOCKED,
            "message": self.message,
            "model_name": self.model_name,
            "approvable": self.approvable,
            "fingerprint": self.fingerprint,
            "max_severity": self.max_severity,
            "findings": self.findings,
            "findings_summary": self.summary,
        }


class GgufReviewRequired(ValueError):
    def __init__(self, review: GgufReview):
        super().__init__(review.message)
        self.review = review
        self.error_kind = REVIEW_REQUIRED if review.approvable else BLOCKED


def _size(n: int) -> str:
    return f"{n / (1 << 20):.1f} MB" if n >= 1 << 20 else f"{max(1, n >> 10)} KB"


def _is_unsloth_repo(repo: Optional[str]) -> bool:
    """A Hub id, which only Unsloth can publish under."""
    from utils.security.trusted_org import is_trusted_org_repo
    return (repo or "").lower().startswith("unsloth/") and is_trusted_org_repo(
        repo, verify_remote = False
    )


def _downloaded_repo(path: str) -> Optional[str]:
    """The repo a file in one of our Hub caches came from. A folder elsewhere can have any name."""
    from core.inference.model_ids import hf_cache_repo_id
    from utils.hf_cache_settings import known_hf_hub_caches

    folder = Path(os.path.realpath(os.path.dirname(path)))
    if any(folder.is_relative_to(os.path.realpath(root)) for root in known_hf_hub_caches()):
        return hf_cache_repo_id(path)
    return None


def review_gguf(
    path: str,
    repo: Optional[str] = None,
    *,
    own_template: Optional[str] = None,
    label: Optional[str] = None,
) -> Optional[GgufReview]:
    from utils.model_check_settings import GGUF_CHECK, model_check_enabled
    from utils.models.model_config import colocated_split_shards

    if not model_check_enabled(GGUF_CHECK):
        return None
    try:
        shards = [str(p) for p in colocated_split_shards(Path(path))[0]] or [path]
    except Exception:  # noqa: BLE001
        shards = [path]
    contents = [c for c in (_cached(_parse, shard) for shard in shards) if c]
    templates = [t for c in contents for t in c.templates]
    too_large = [key for c in contents for key in c.too_large]
    if (own_template or "").strip():
        # llama.cpp reads the rerank prompt from the file even then.
        templates = [t for t in templates if t[0] == _RERANK_KEY]
        templates.append(("your chat template", own_template))
        too_large = [key for key in too_large if key == _RERANK_KEY]
    findings = [Finding(HIGH, key, "Chat template is too large to check") for key in too_large]
    flagged = []
    for name, text in templates:
        if found := scan_chat_template(text, name):
            findings += found
            flagged.append(text)
    tail = [c for c in contents if c.tail_kind]
    findings += [
        Finding(
            HIGH,
            "after the last tensor",
            f"A {c.tail_kind} is hidden behind the model's weights",
            f"{_size(c.tail_bytes)} that no model needs",
        )
        for c in tail
    ]
    if not findings:
        return None
    repo = repo or _downloaded_repo(path)
    result = ScanResult(findings)
    digest = hashlib.sha256()
    unread = [c.digest for c in contents if c.tail_kind or c.too_large]
    for part in (*sorted(f.check for f in findings), *flagged, *unread):
        digest.update(part.encode("utf-8", "replace") + b"\0")
    ours = _is_unsloth_repo(repo)
    review = GgufReview(
        label or repo or os.path.basename(path),
        result.findings_payload(),
        digest.hexdigest(),
        result.max_severity,
        approvable = ours or result.max_severity != CRITICAL,
        summary = result.summary(),
    )
    if ours and result.max_severity != CRITICAL:
        logger.warning("The model file check flagged '%s': %s", repo, review.summary)
        return None
    return None if review.approvable and is_approved(review.fingerprint) else review


def require_reviewed_gguf(
    path: str,
    repo: Optional[str] = None,
    **kwargs,
) -> None:
    if review := review_gguf(path, repo, **kwargs):
        logger.warning("Not loading '%s' before a review: %s", review.model_name, review.summary)
        raise GgufReviewRequired(review)


_approved: set[tuple[Optional[str], str]] = set()
_approved_lock = threading.Lock()
_SUBJECT = "gguf"


def _approval_key(fingerprint: str) -> str:
    return f"gguf:{fingerprint}"


def approve(fingerprint: str) -> None:
    from utils.account_context import current_account_id
    from utils.security import remote_code_approvals

    with _approved_lock:
        _approved.add((current_account_id(), fingerprint))
    remote_code_approvals.record(
        _SUBJECT,
        _approval_key(fingerprint),
        commit_sha = None,
        fingerprint = fingerprint,
        max_severity = HIGH,
    )


def is_approved(fingerprint: str) -> bool:
    from utils.account_context import current_account_id
    from utils.security import remote_code_approvals

    if (current_account_id(), fingerprint) in _approved:
        return True
    stored = remote_code_approvals.lookup(_SUBJECT, _approval_key(fingerprint))
    return stored is not None and stored.fingerprint == fingerprint
