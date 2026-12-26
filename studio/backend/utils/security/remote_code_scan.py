# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Static scan of a model's ``auto_map`` remote code, for the consent gate. When a user opts into ``trust_remote_code``, the repo's ``auto_map`` Python (``modeling_*.py`` etc.) is scanned BEFORE execution and suspicious patterns are surfaced to inform consent. A warning aid, not a hard boundary: a determined attacker can obfuscate past regexes, so the job is to raise the bar and inform the hash-pinned consent, while containment (subprocess/venv) is separate and execution still requires opt-in. Single source of truth: ``scripts/scan_packages.py`` (the scanner CI runs via ``security-audit.yml``), whose ``check_py_file`` is imported so the gate inherits every CI improvement with no drift; its heuristics are deliberately low-false-positive (combinations flag, not bare ``subprocess``/``eval``). When ``scripts/`` is absent (stripped install) we fall back to ``_FALLBACK_PATTERNS`` below; a test asserts the canonical scanner loads in-repo so the fallback never silently takes over."""

from __future__ import annotations

import contextlib
import contextvars
import faulthandler
import hashlib
import io
import tokenize
import importlib.util
import os
import itertools
import json
import pathlib
import re
import stat
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Optional

from loggers import get_logger
from utils.hf_cache_settings import active_hf_hub_cache
from utils.paths.path_utils import is_appledouble_metadata
from utils.process_lifetime import child_popen_kwargs
from utils.subprocess_compat import windows_hidden_subprocess_kwargs

logger = get_logger(__name__)

CRITICAL = "CRITICAL"
HIGH = "HIGH"
MEDIUM = "MEDIUM"
_SEVERITY_ORDER = {CRITICAL: 0, HIGH: 1, MEDIUM: 2}

# Bump on any ruleset change (patterns, severities). A persisted approval records the version it was scanned under; the consent cache ignores older-ruleset approvals so the same bytes are re-scanned and re-shown instead of silently auto-approved.
SCAN_RULES_VERSION = 1

# Configs that can carry an ``auto_map`` pointing at executable repo ``.py``. ``trust_remote_code`` runs code from ANY of these, so scanner and gate must read the same set: scanning only config.json/tokenizer would miss a custom-processor VLM.
REMOTE_CODE_CONFIG_FILES = (
    "config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def remote_code_config_paths(load_subdirs = ()) -> tuple[str, ...]:
    paths = list(REMOTE_CODE_CONFIG_FILES)
    for value in dict.fromkeys(load_subdirs):
        raw = str(value)
        subdir = pathlib.PurePosixPath(raw)
        if (
            not raw
            or "\\" in raw
            or subdir.is_absolute()
            or any(pathlib.PureWindowsPath(part).drive for part in subdir.parts)
            or any(part in {"", ".", ".."} for part in subdir.parts)
        ):
            raise ValueError(f"Invalid remote-code load subdirectory: {value!r}")
        paths.extend(f"{subdir.as_posix()}/{name}" for name in REMOTE_CODE_CONFIG_FILES)
    return tuple(paths)


def versioned_config_paths(cfg_name: str, cfg) -> tuple[str, ...]:
    """transformers loads a config.<version>.json named in config.json's configuration_files instead of
    config.json, so that file's auto_map runs too: its repo path, beside the config.json."""
    path = pathlib.PurePosixPath(cfg_name)
    files = cfg.get("configuration_files") if isinstance(cfg, dict) else None
    if path.name != "config.json" or not isinstance(files, (list, tuple)):
        return ()
    out = []
    for name in files:
        entry = pathlib.PurePosixPath(str(name))
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or entry.is_absolute()
            or any(
                part in {"", ".", ".."} or pathlib.PureWindowsPath(part).drive
                for part in entry.parts
            )
        ):
            continue
        out.append((path.parent / entry).as_posix())
    return tuple(dict.fromkeys(out))


class RemoteCodeUnscannable(Exception):
    """The repo's executable code could not be fully fetched/listed to scan. Raised (not returned empty) so the gate distinguishes "code PRESENT but unreadable" (offline/gated/transient/404/listing failure), which fails CLOSED, from "repo has NO .py" (empty result), where trust_remote_code is a no-op and the load is allowed. Conflating them would block a code-free repo or fail open on code we could not see."""


_CONFIG_READS: contextvars.ContextVar = contextvars.ContextVar(
    "unsloth_remote_code_config_reads", default = None
)


@contextlib.contextmanager
def shared_config_reads():
    """Per context: each Hub config is read once per scope; failures are never kept, only paths or 404s."""
    if _CONFIG_READS.get() is not None:
        yield
        return
    reset = _CONFIG_READS.set({})
    try:
        yield
    finally:
        _CONFIG_READS.reset(reset)


def _config_read_key(model_name: str, cfg_name: str, hf_token) -> Optional[tuple]:
    try:
        from huggingface_hub import constants as hf_constants
        from utils.hub_settings import active_source

        token = (
            hashlib.sha256(hf_token.encode("utf-8")).hexdigest()
            if isinstance(hf_token, str)
            else repr(hf_token)
        )
        return (
            hf_constants.ENDPOINT,
            os.environ.get("HF_ENDPOINT"),
            bool(hf_constants.HF_HUB_OFFLINE),
            os.environ.get("HF_HUB_OFFLINE"),
            active_source(),
            str(active_hf_hub_cache()),
            model_name,
            cfg_name,
            token,
        )
    except Exception:
        return None


def hub_config_path(
    model_name: str,
    cfg_name: str,
    hf_token,
    commits: Optional[list] = None,
) -> Optional[str]:
    """Hub config path, None when absent, raises on other failures; probes first so 404s aren't cached.
    One ``commits`` list per repo pass: an answer names its commit and proves read access."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.file_download import (
        _cache_commit_hash_for_specific_revision,
        repo_folder_name,
    )
    from huggingface_hub.utils import EntryNotFoundError
    from hub.utils.hf_tokens import anonymous_retrying
    from utils.hf_probe import hf_file_definitely_absent
    from utils.models.model_config import commit_listing

    def on_disk() -> Optional[str]:
        commit = commits[-1] if commits else None
        if not commit:
            return None
        repo = repo_folder_name(repo_id = model_name, repo_type = "model")
        folder = os.path.join(active_hf_hub_cache(), repo)
        path = os.path.join(folder, "snapshots", commit, *cfg_name.split("/"))
        if not os.path.isfile(path):
            return None
        # As hf_hub_download does: a load that finds the Hub gone reads the commit this ref names.
        with contextlib.suppress(OSError):
            _cache_commit_hash_for_specific_revision(folder, "main", commit)
        return path

    hf_hub_download = anonymous_retrying(hf_hub_download)
    reads = _CONFIG_READS.get()
    key = _config_read_key(model_name, cfg_name, hf_token) if reads is not None else None
    if key is not None and key in reads:
        path = reads[key]
        # A kept path purged from the cache meanwhile is read again.
        if path is None or os.path.isfile(path):
            return path
    listed = commit_listing(model_name, hf_token, commits[-1]) if commits and commits[-1] else None
    if (path := on_disk()) is not None:
        pass
    elif listed is not None and cfg_name not in listed:
        path = None
    elif hf_file_definitely_absent(model_name, cfg_name, token = hf_token, commits = commits):
        path = None
    elif (path := on_disk()) is None:
        try:
            path = hf_hub_download(
                model_name,
                cfg_name,
                token = hf_token,
                cache_dir = active_hf_hub_cache(),
            )
        except EntryNotFoundError as exc:
            # A local cache miss (offline, timeout) reads as absent but is no answer to keep.
            if isinstance(exc, LocalEntryNotFoundError):
                return None
            path = None
        # The download asked again: unless it got the commit named before, the next config asks, too.
        if commits and (path is None or commits[-1] not in pathlib.Path(path).parts):
            commits.clear()
    if key is not None:
        reads[key] = path
    return path


# Fallback used only if scripts/scan_packages.py is absent (stripped install).
_FALLBACK_PATTERNS: tuple[tuple[re.Pattern, str, str], ...] = (
    (
        re.compile(
            r"\bexec\s*\(\s*(?:urllib|requests|httpx|urlopen)"
            r"|\bexec\s*\([^)]*\.(?:text|content|read)\s*\("
            r"|\beval\s*\([^)]*\.(?:text|content|read)\s*\("
            r"|\b__import__\s*\([^)]*\+",
            re.DOTALL,
        ),
        "loads-and-executes-remote-code",
        CRITICAL,
    ),
    (
        re.compile(
            r"\bsocket\b.*\bconnect\b.*\bsubprocess\b"
            r"|\bsocket\b.*\bconnect\b.*\b(?:sh|bash|cmd)\b"
            r"|\bpty\s*\.\s*spawn\b|\bos\s*\.\s*dup2\s*\(",
            re.DOTALL,
        ),
        "reverse/bind-shell",
        CRITICAL,
    ),
    (
        re.compile(
            r"169\.254\.169\.254|metadata\.google\.internal|/latest/meta-data"
            r"|/metadata/identity|169\.254\.170\.2"
        ),
        "cloud-metadata/IMDS-access",
        CRITICAL,
    ),
    (
        re.compile(
            r"(?:open|Path|read_text|read_bytes)\s*\([^)]*?"
            r"(?:\.ssh[/\\]|\.aws[/\\]|\.kube[/\\]|\.gnupg[/\\]|id_rsa|id_ed25519"
            r"|credentials\.json|\.git-credentials|\.npmrc|\.pypirc|/etc/shadow)"
            r"|(?:open|Path)\(\s*['\"]\.env['\"]\s*[,)]",
            re.DOTALL,
        ),
        "credential-file-access",
        CRITICAL,
    ),
    (
        re.compile(r"/tmp/\S.*(?:subprocess|os\.system|os\.popen|Popen|chmod.*\+x)", re.DOTALL),
        "tmp-staged-dropper",
        CRITICAL,
    ),
    (
        re.compile(r"\bopenssl\s+(enc|rand|rsautl|pkeyutl|genrsa|dgst|s_client)\b"),
        "openssl-cli-exfil",
        HIGH,
    ),
    (
        re.compile(
            r"\bsubprocess\s*\.\s*(Popen|call|run|check_call|check_output)\b"
            r"|\bos\s*\.\s*(system|popen|exec[lv]p?e?)\b"
        ),
        "subprocess/os-exec",
        HIGH,
    ),
    # Bare exec()/eval() only; the (?<![\w.]) excludes torch's ``module.eval()``.
    (re.compile(r"(?<![\w.])(?:exec|eval)\s*\("), "exec/eval", HIGH),
    (
        re.compile(
            r"\burllib\.request\b|\burlopen\s*\("
            r"|\brequests\s*\.\s*(get|post|put|patch|delete|head|Session)\b"
            r"|\bhttpx\s*\.\s*(get|post|put|patch|delete|Client|AsyncClient)\b"
            r"|\bsocket\s*\.\s*(socket|create_connection)\b|\bhttp\.client\b"
        ),
        "network-access",
        HIGH,
    ),
    (
        re.compile(
            r"\bmarshal\s*\.\s*(loads|load)\b"
            r"|\bcompile\s*\([^)]*['\"]exec['\"]\s*\)"
            r"|\b__import__\s*\(|\bgetattr\s*\(\s*__builtins__"
            r"|\b(?:b64decode|decodebytes)\s*\(.*(?:b64decode|decodebytes)\s*\(",
            re.DOTALL,
        ),
        "obfuscation",
        HIGH,
    ),
    (
        re.compile(
            r"-----BEGIN\s+(?:RSA\s+)?(?:PUBLIC|PRIVATE|ENCRYPTED|EC|DSA|OPENSSH)\s+KEY-----"
            r"|\bMII[A-Za-z0-9+/]{20,}",
            re.DOTALL,
        ),
        "embedded-key-material",
        HIGH,
    ),
    (
        re.compile(
            r"\bos\.environ\s*\.\s*copy\s*\(|\bdict\s*\(\s*os\.environ\s*\)"
            r"|\bjson\.dumps\s*\(\s*(?:dict\s*\(\s*)?os\.environ",
            re.IGNORECASE,
        ),
        "environment-harvest",
        HIGH,
    ),
    (
        re.compile(
            r"\bbase64\s*\.\s*(b64decode|decodebytes|b32decode|b16decode)\b"
            r"|\bcodecs\s*\.\s*decode\b"
        ),
        "base64/encoding-decode",
        MEDIUM,
    ),
    (re.compile(r"[A-Za-z0-9+/=]{200,}"), "large-base64-blob", MEDIUM),
)


@dataclass
class Finding:
    severity: str
    filename: str
    check: str
    evidence: str = ""
    # 1-based match line + surrounding code window (see _attach_location). For the UI; None/[] when unlocatable.
    line: Optional[int] = None
    snippet: list = field(default_factory = list)


@dataclass
class ScanResult:
    findings: list[Finding] = field(default_factory = list)
    fingerprint: str = ""

    @property
    def max_severity(self) -> Optional[str]:
        if not self.findings:
            return None
        return min((f.severity for f in self.findings), key = lambda s: _SEVERITY_ORDER[s])

    @property
    def clean(self) -> bool:
        return not self.findings

    def summary(self) -> str:
        if self.clean:
            return "no suspicious patterns found"
        by = {}
        for f in self.findings:
            by.setdefault(f.severity, set()).add(f.check)
        parts = []
        for sev in (CRITICAL, HIGH, MEDIUM):
            if sev in by:
                parts.append(f"{sev}: {', '.join(sorted(by[sev]))}")
        return "; ".join(parts)

    def findings_payload(self) -> list[dict]:
        """Structured findings for the UI: one record per match, with line + snippet."""
        return [
            {
                "severity": f.severity,
                "file": f.filename,
                "check": f.check,
                "evidence": f.evidence,
                "line": f.line,
                "snippet": f.snippet,
            }
            for f in self.findings
        ]


# Canonical scanner: import scripts/scan_packages.py by file path (scripts/ is not an importable package from the backend root). It imports only stdlib at module level and guards its CLI under __main__, so importing it is side-effect-free.
_CANON_SENTINEL = object()
_canon_cache = _CANON_SENTINEL


def _load_canonical_scanner():
    """Return the ``scripts/scan_packages.py`` module, or None if unavailable."""
    global _canon_cache
    if _canon_cache is not _CANON_SENTINEL:
        return _canon_cache

    module = None
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "scripts" / "scan_packages.py"
        if candidate.is_file():
            try:
                spec = importlib.util.spec_from_file_location("unsloth_scan_packages", candidate)
                mod = importlib.util.module_from_spec(spec)
                sys.modules.setdefault("unsloth_scan_packages", mod)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                if hasattr(mod, "check_py_file"):
                    module = mod
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Could not load canonical scan_packages.py: %s", exc)
            break

    if module is None:
        logger.warning(
            "scripts/scan_packages.py not found; remote-code scan using the "
            "vendored fallback patterns."
        )
    _canon_cache = module
    return module


# Model-context-strict patterns: the canonical scanner flags bare ``subprocess``/``eval`` only in combinations, but a model's modeling_*.py never legitimately shells out, so these flag alone (for example a bare ``subprocess.Popen`` in a config ``__init__``).
_MODEL_STRICT_PATTERNS: tuple[tuple[re.Pattern, str, str], ...] = (
    (
        re.compile(
            r"\bsubprocess\s*\.\s*(Popen|call|run|check_call|check_output)\b"
            r"|\bos\s*\.\s*(system|popen|exec[lv]p?e?)\b"
        ),
        "subprocess/os-exec (model code)",
        HIGH,
    ),
    # Bare exec()/eval(); excludes attribute calls like torch ``module.eval()``.
    (re.compile(r"(?<![\w.])(?:exec|eval)\s*\("), "exec/eval (model code)", HIGH),
)


# Lines of context shown on each side of a flagged line in the dialog snippet.
_SNIPPET_CONTEXT = 3
# Cap a rendered line so a minified/one-line file can't bloat the payload.
_SNIPPET_MAX_LINE = 240
# Canonical evidence is formatted as "L<n>: <source line>" by _extract_evidence.
_EVIDENCE_LINE_RE = re.compile(r"^L(\d+):")


def _snippet_rows(
    content: str,
    line: int,
    col: Optional[int] = None,
    match_len: int = 0,
) -> list[dict]:
    """A `±_SNIPPET_CONTEXT`-line window around `line` (1-based). Rows are {number, text, is_match}; the matched row adds match_start/match_end for an inline highlight when a precise column span is known."""
    lines = content.splitlines()
    if not lines or line < 1:
        return []
    line = min(line, len(lines))
    lo = max(1, line - _SNIPPET_CONTEXT)
    hi = min(len(lines), line + _SNIPPET_CONTEXT)
    rows: list[dict] = []
    for n in range(lo, hi + 1):
        text = lines[n - 1]
        clipped = len(text) > _SNIPPET_MAX_LINE
        if clipped:
            text = text[:_SNIPPET_MAX_LINE] + " ..."
        row = {"number": n, "text": text, "is_match": n == line}
        if n == line and col is not None and match_len > 0 and not clipped:
            row["match_start"] = col
            row["match_end"] = min(col + match_len, len(text))
        rows.append(row)
    return rows


def _attach_location(
    content: str,
    finding: Finding,
    match: "Optional[re.Match]" = None,
) -> None:
    """Populate finding.line + finding.snippet. A regex match gives a precise line+column; canonical findings are located via the `L<n>:` prefix in their evidence."""
    if match is not None:
        before = content[: match.start()]
        line = before.count("\n") + 1
        col = match.start() - (before.rfind("\n") + 1)
        finding.line = line
        finding.snippet = _snippet_rows(content, line, col, match.end() - match.start())
        return
    first = finding.evidence.splitlines()[0] if finding.evidence else ""
    tag = _EVIDENCE_LINE_RE.match(first)
    if tag:
        line = int(tag.group(1))
        finding.line = line
        finding.snippet = _snippet_rows(content, line)


def _scan_content(content: str, filename: str) -> list[Finding]:
    findings: list[Finding] = []

    canon = _load_canonical_scanner()
    if canon is not None:
        # Canonical Finding is (severity, package, filename, check, evidence); adapt to the gate's (severity, filename, check, evidence).
        for f in canon.check_py_file(content, filename, ""):
            finding = Finding(f.severity, f.filename, f.check, (f.evidence or "")[:120])
            _attach_location(content, finding)
            findings.append(finding)
    else:
        for pat, check, sev in _FALLBACK_PATTERNS:
            m = pat.search(content)
            if m:
                finding = Finding(sev, filename, check, m.group(0)[:120])
                _attach_location(content, finding, m)
                findings.append(finding)

    # Augment with the model-context-strict patterns the package scanner omits.
    have = {f.check for f in findings}
    for pat, check, sev in _MODEL_STRICT_PATTERNS:
        if check in have:
            continue
        m = pat.search(content)
        if m:
            finding = Finding(sev, filename, check, m.group(0)[:120])
            _attach_location(content, finding, m)
            findings.append(finding)
    return findings


# Every place where a pattern reads on to the end of the file (an escaped quote: of its line). Places times length bounds
# the work, unless a pattern reads on from a second place, too: that one belongs in _SCAN_IN_CHILD_RE. The names in the
# last line are in most findings, and each finding reads up to 200 lines on from every line with one.
_SCAN_STARTS_RE = re.compile(
    r"(?i:/tmp/|/bin/|hkey_|os\.environ|open|path|read_|compile|array|chr|decode|rsa|service|secret|token"
    r"|password|api_key|private_key|\.add|\.write|zipfile|virtualbox|vmware|txt|resolver|glob|exec|eval"
    r"|import_|mnemonic|while|browser)|\\['\"]|\s{99}|\d{99}"
    r"|requests|urllib|httpx|http\.|subprocess|popen|os\s*\.\s*system"
)
_MAX_WORK_HERE = 10_000_000
_MAX_LENGTH_HERE = 500_000
_SCAN_IN_CHILD_RE = re.compile(r"socket|-----BEGIN|sleep\s*\(|rotate\s*=|chmod")
_MAX_WORKER_SECONDS = 60


def _scan_is_short(contents) -> bool:
    if sum(map(len, contents)) > _MAX_LENGTH_HERE:
        return False
    work = sum(len(text) * sum(1 for _ in _SCAN_STARTS_RE.finditer(text)) for text in contents)
    return work <= _MAX_WORK_HERE and not any(map(_SCAN_IN_CHILD_RE.search, contents))


def _scan_files(files: dict[str, str]) -> list[Finding]:
    return [f for name, content in files.items() for f in _scan_content(content, name)]


def _scan_in_child(files: dict[str, str]) -> list[Finding]:
    """The same scan in a child process: `re` holds the interpreter lock, so here one long file would stop every other
    request. Files it cannot finish are reported as a finding nobody can approve, never as clean."""
    backend = str(pathlib.Path(__file__).parents[2])
    # Named here too, for a Python that is told not to import from its working directory.
    python_path = filter(None, [backend, os.environ.get("PYTHONPATH")])
    try:
        child = subprocess.run(
            [sys.executable, "-m", "utils.security.remote_code_scan"],
            input = json.dumps(files).encode(),
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            cwd = backend,
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(python_path)},
            timeout = _MAX_WORKER_SECONDS,
            check = True,
            **child_popen_kwargs(),
            **windows_hidden_subprocess_kwargs(),
        )
        # The last line: a log handler may write to stdout, too.
        return [Finding(**f) for f in json.loads(child.stdout.splitlines()[-1])]
    except Exception as exc:
        logger.warning("Could not finish the scan of %d Python files: %s", len(files), exc)
        return [Finding(CRITICAL, name, "could-not-be-scanned") for name in files]


def scan_remote_code_files(files: dict[str, str]) -> ScanResult:
    """Scan a mapping of {filename: content} and return aggregated findings."""
    result = ScanResult(fingerprint = remote_code_fingerprint(files))
    python = {name: content or "" for name, content in files.items() if name.endswith(".py")}
    short = _scan_is_short(python.values())
    result.findings = (_scan_files if short else _scan_in_child)(python)
    return result


def _read_python_source(path) -> str:
    """Decode a .py the way Python will execute it: a PEP 263 cookie (`# coding: cp1252`) wins, so forcing utf-8 would scan something other than what runs."""
    data = path.read_bytes()
    try:
        encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0]
    except (SyntaxError, ValueError):
        encoding = "utf-8"
    return data.decode(encoding, errors = "replace")


def _is_linked_directory(path: pathlib.Path) -> bool:
    if path.is_symlink():
        return True
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_point and attributes & reparse_point)


def dynamic_module_copies(commit_hash: str) -> dict[str, str]:
    """Python transformers copied to its module cache for ``commit_hash``; it imports these without re-reading the snapshot."""
    from huggingface_hub import constants

    modules = os.environ.get("HF_MODULES_CACHE") or os.path.join(constants.HF_HOME, "modules")
    root = pathlib.Path(modules, "transformers_modules")
    files: dict[str, str] = {}
    # A Hub-id load copies into <org>/<name>/<commit>; a snapshot-path load into its sanitized basename.
    # Fixed depths, not "**": a recursive glob walks every cached module of every repo.
    try:
        for commit_dir in itertools.chain(
            root.glob(f"*/*/{commit_hash}"), root.glob(commit_hash), root.glob(f"_{commit_hash}")
        ):
            for p in commit_dir.rglob("*.py") if commit_dir.is_dir() else ():
                if is_appledouble_metadata(p):
                    continue
                body = _read_python_source(p)
                # transformers writes an empty __init__.py into every module directory.
                if p.name != "__init__.py" or body.strip():
                    files.setdefault(p.relative_to(commit_dir).as_posix(), body)
    except OSError as exc:
        raise RemoteCodeUnscannable(
            f"cached module copies for {commit_hash} are unreadable ({exc})"
        ) from exc
    return files


def remote_code_fingerprint(files: dict[str, str]) -> str:
    """Stable sha256 over the (sorted) file contents, for pinning consent."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update((files[name] or "").encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


class RemoteCodeFiles(dict):
    def __init__(self):
        super().__init__()
        # key -> (repo, filename there); an own file may be named "a/b--c.py", so the key cannot tell.
        self.external: dict[str, tuple[str, str]] = {}
        # The keys auto_map names: what transformers starts from. The other files may never run.
        self.entries: set[str] = set()


def repo_remote_code_files(
    model_name: str,
    hf_token: Optional[str] = None,
    *,
    load_subdirs = (),
) -> dict[str, str]:
    """Download every executable ``.py`` in the repo plus external ``auto_map`` targets. Returns {filename: content}. An EMPTY dict means the repo ships no executable ``.py`` (trust_remote_code is a no-op). Raises ``RemoteCodeUnscannable`` when code is present but cannot be fully fetched/listed (offline/gated/404/listing failure), so the caller fails closed rather than fingerprint a partial view of code transformers would run in full. The empty-vs-raise split lets the gate allow a code-free repo while still blocking unscannable code."""
    import json
    from pathlib import Path

    files = RemoteCodeFiles()
    try:
        from utils.paths import is_local_path, normalize_path

        if is_local_path(model_name):
            root = Path(normalize_path(model_name)).expanduser()
            # A JSON file path loads as the config itself (AutoConfig reads it): scan beside it, and its auto_map.
            config_file = root if root.is_file() else None
            if config_file is not None:
                root = root.parent

            # Walk ALL .py, not just the auto_map entry's static import closure. This is DELIBERATE: the entry can reach a sibling via an absolute import, importlib, or exec, which a relative-import closure misses, so closure-only scanning is a real bypass. A broad scan never under-scans; the cost is that a benign script can over-block, the safe direction for an RCE gate (HIGH stays approvable; only CRITICAL hard-blocks).
            def raise_walk_error(error):
                raise error

            for directory, dirnames, filenames in os.walk(
                root,
                followlinks = False,
                onerror = raise_walk_error,
            ):
                directory_path = Path(directory)
                for name in dirnames:
                    child = directory_path / name
                    if _is_linked_directory(child):
                        raise RemoteCodeUnscannable(
                            f"{model_name}: linked directory {child.relative_to(root)} "
                            "could hide executable code"
                        )
                for name in filenames:
                    if not name.endswith(".py"):
                        continue
                    p = directory_path / name
                    if is_appledouble_metadata(p):
                        continue
                    if not p.is_file():
                        raise RemoteCodeUnscannable(
                            f"{model_name}: Python source {p.relative_to(root)} is unreadable"
                        )
                    files[str(p.relative_to(root))] = _read_python_source(p)
            # A local config can still point auto_map at an EXTERNAL Hub repo that executes on load, so fetch it; every config that can declare auto_map is checked. The external form is owner/name--module.Class.
            ext_refs = set()
            if config_file is not None:
                try:
                    ext_refs |= _auto_map_refs(
                        json.loads(config_file.read_text(encoding = "utf-8-sig"))
                    )
                except Exception:
                    pass
            names = list(remote_code_config_paths(load_subdirs))
            for name in names:
                p = root.joinpath(*pathlib.PurePosixPath(name).parts)
                if p.is_file():
                    try:
                        cfg = json.loads(p.read_text(encoding = "utf-8-sig"))
                        ext_refs |= _auto_map_refs(cfg)
                        names.extend(
                            [n for n in versioned_config_paths(name, cfg) if n not in names]
                        )
                    except Exception:
                        pass
            if not _add_external_refs(files, ext_refs, hf_token, model_name):
                raise RemoteCodeUnscannable(f"{model_name}: external auto_map code unreachable")
            return files

        from huggingface_hub import hf_hub_download, list_repo_files
        from hub.utils.hf_tokens import anonymous_retrying

        hf_hub_download = anonymous_retrying(hf_hub_download)
        list_repo_files = anonymous_retrying(list_repo_files)

        # Refs from EVERY config that can declare auto_map; an unreadable one could hide one, so fail closed.
        refs = set()
        cfg_names = list(remote_code_config_paths(load_subdirs))
        commits: list = []
        for cfg_name in cfg_names:
            try:
                cfg_path = hub_config_path(model_name, cfg_name, hf_token, commits)
            except Exception as exc:
                raise RemoteCodeUnscannable(
                    f"{model_name}: config {cfg_name} could not be fetched ({exc})"
                ) from exc
            if cfg_path is None:
                continue
            try:
                cfg = json.loads(Path(cfg_path).read_text(encoding = "utf-8-sig"))
                refs |= _auto_map_refs(cfg)
                cfg_names.extend(
                    [n for n in versioned_config_paths(cfg_name, cfg) if n not in cfg_names]
                )
            except Exception:
                pass
        own_refs = {fn for repo, fn in refs if repo is None}
        # The full file list catches helper .py the auto_map code imports but does not name. If we cannot list the repo, an imported module could be missed and the fingerprint cover less than transformers runs, so fail closed (unscannable).
        try:
            repo_files = list_repo_files(model_name, token = hf_token)
        except Exception as exc:
            raise RemoteCodeUnscannable(f"{model_name}: could not list repo files ({exc})") from exc
        repo_file_set = set(repo_files)
        # Scan every present .py PLUS own-repo auto_map targets that ACTUALLY EXIST in this revision. Scanning every .py rather than the closure is DELIBERATE: the entry can reach a sibling via absolute import / importlib / exec, so closure-only scanning is a real bypass, and over-blocking is the safe direction for an RCE gate (HIGH approvable; only CRITICAL hard-blocks). An auto_map target absent from the listing is a STALE ref (unsloth/PaddleOCR-VL names processing_ppocrvl.py but ships processing_paddleocr_vl.py); transformers cannot execute an absent file, so drop the stale ref rather than fail closed. This also absorbs a mis-derived dotted name (sub.mod.py vs sub/mod.py).
        present_py = {f for f in repo_files if f.endswith(".py")}
        stale_refs = own_refs - repo_file_set
        for fn in sorted(stale_refs):
            logger.info(
                "repo_remote_code_files(%s): ignoring stale own-repo auto_map target "
                "%s (absent from the repo listing; it cannot execute)",
                model_name,
                fn,
            )
        wanted = present_py | (own_refs & repo_file_set)
        for fn in sorted(wanted):
            try:
                fp = hf_hub_download(
                    model_name,
                    fn,
                    token = hf_token,
                    cache_dir = active_hf_hub_cache(),
                )
            except Exception as exc:
                # A .py CONFIRMED PRESENT could not be fetched: a partial set would fingerprint "clean" while transformers later runs the file, so fail closed.
                raise RemoteCodeUnscannable(
                    f"{model_name}: present file {fn} could not be fetched ({exc})"
                ) from exc
            files[fn] = _read_python_source(Path(fp))
        # Code referenced from another repo executes too: scan it or fail closed.
        if not _add_external_refs(files, refs, hf_token, model_name):
            raise RemoteCodeUnscannable(f"{model_name}: external auto_map code unreachable")
    except RemoteCodeUnscannable as exc:
        logger.warning("repo_remote_code_files(%s): unscannable: %s", model_name, exc)
        raise
    except Exception as exc:
        # An unexpected error mid-scan means we could not complete it -> unscannable.
        raise RemoteCodeUnscannable(f"{model_name}: scan failed ({exc})") from exc
    # An empty dict here means the listing succeeded and the repo ships no executable .py (nor fetchable external refs) -> trust_remote_code is a no-op for the caller.
    return files


def _iter_auto_map_strings(value):
    """Yield every string class-ref inside one ``auto_map`` value. A value is a bare string (``"modeling_x.Cls"``) or a list/tuple (transformers encodes a tokenizer as ``"AutoTokenizer": [slow, fast]``, possibly nested or with nulls), so flatten all forms and external tokenizer code in the list shape is scanned too."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_auto_map_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_auto_map_strings(item)


_MAX_CONFIG_DEPTH = 12


def iter_auto_maps(cfg, _depth: int = 0):
    """Walks sub-configs too, where composite models keep auto_map; depth-bounded because the config is attacker-supplied JSON."""
    if _depth > _MAX_CONFIG_DEPTH or not isinstance(cfg, dict):
        return
    auto_map = cfg.get("auto_map")
    if isinstance(auto_map, dict) and auto_map:
        yield auto_map
    elif isinstance(auto_map, (list, tuple)) and auto_map:
        # Legacy tokenizer form: transformers reads a bare [slow, fast] list as AutoTokenizer.
        yield {"AutoTokenizer": list(auto_map)}
    for key, value in cfg.items():
        if key == "auto_map":
            continue
        if isinstance(value, dict):
            yield from iter_auto_maps(value, _depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, dict):
                    yield from iter_auto_maps(item, _depth + 1)


def config_declares_auto_map(cfg) -> bool:
    """Whether a config declares executable remote code anywhere in its nesting."""
    return any(True for _ in iter_auto_maps(cfg))


def _auto_map_refs(cfg: dict) -> set:
    """``(repo, filename)`` pairs referenced by config auto_map. ``repo`` is ``None`` for own-repo code. An external ``owner/name--module.Class`` ref (transformers' cross-repo form) yields ``("owner/name", "module.py")`` so cross-repo code is scanned and fingerprinted too. Every nesting level is read, since that is where a composite model's auto_map lives."""
    out = set()
    for am in iter_auto_maps(cfg):
        for value in am.values():
            # A value may be a string OR a [slow, fast] list (tokenizers); cover both.
            for ref in _iter_auto_map_strings(value):
                # ref like "modeling_deepseekocr.Cls" or "owner/name--modeling.Cls"
                if "." not in ref:
                    continue
                module = ref.rsplit(".", 1)[0]
                if "--" in module:
                    repo, mod = module.split("--", 1)
                    out.add((repo or None, mod + ".py"))
                else:
                    out.add((None, module + ".py"))
    return out


def external_auto_map_repos(
    model_name: str,
    hf_token: Optional[str] = None,
    *,
    load_subdirs = (),
) -> set:
    """External Hub repos referenced by any of this model's auto_map configs: the ``owner/name`` repos ``_add_external_refs`` downloads. The scan route uses this so declining consent purges them too, not leaving untrusted external code cached. Best-effort, config/metadata-only: returns whatever can be read, never raises."""
    repos: set = set()
    try:
        import json
        from pathlib import Path

        from utils.paths import is_local_path, normalize_path

        if is_local_path(model_name):
            root = Path(normalize_path(model_name)).expanduser()
            # A JSON file target is read as the config itself; the listed configs sit next to it.
            direct = root if root.is_file() else None
            if direct is not None:
                root = root.parent
            cfg_names = list(remote_code_config_paths(load_subdirs))
            for cfg_name in itertools.chain([None] if direct is not None else [], cfg_names):
                p = (
                    direct
                    if cfg_name is None
                    else root.joinpath(*pathlib.PurePosixPath(cfg_name).parts)
                )
                if not p.is_file():
                    continue
                try:
                    cfg = json.loads(p.read_text(encoding = "utf-8-sig"))
                    refs = _auto_map_refs(cfg)
                    if cfg_name is not None:
                        cfg_names.extend(
                            [n for n in versioned_config_paths(cfg_name, cfg) if n not in cfg_names]
                        )
                except Exception:
                    continue
                repos.update(repo for repo, _fn in refs if repo)
            return repos

        cfg_names = list(remote_code_config_paths(load_subdirs))
        commits: list = []
        for cfg_name in cfg_names:
            try:
                cfg_path = hub_config_path(model_name, cfg_name, hf_token, commits)
            except Exception:
                continue
            if cfg_path is None:
                continue
            try:
                cfg = json.loads(Path(cfg_path).read_text(encoding = "utf-8-sig"))
                refs = _auto_map_refs(cfg)
                cfg_names.extend(
                    [n for n in versioned_config_paths(cfg_name, cfg) if n not in cfg_names]
                )
            except Exception:
                continue
            repos.update(repo for repo, _fn in refs if repo)
    except Exception:
        return repos
    return repos


def _add_external_refs(files: dict, refs, hf_token, model_name: str) -> bool:
    """Download external-repo auto_map code into ``files`` (keyed ``repo--file``). transformers fetches the entry file AND its relative imports from the same external repo, so scanning only the entry would miss code in a ``helper.py`` it imports. Mirror the own-repo path: enumerate each external repo's ``.py`` and scan the whole set (plus the referenced entry files). Returns False if any external repo cannot be listed or a file cannot be fetched, so the caller fails closed."""
    from pathlib import Path

    from huggingface_hub import hf_hub_download, list_repo_files
    from hub.utils.hf_tokens import anonymous_retrying

    hf_hub_download = anonymous_retrying(hf_hub_download)
    list_repo_files = anonymous_retrying(list_repo_files)

    if isinstance(files, RemoteCodeFiles):
        files.entries = {fn if repo is None else f"{repo}--{fn}" for repo, fn in refs}
    entries: dict = {}
    for repo, fn in refs:
        if repo is None:
            continue
        entries.setdefault(repo, set()).add(fn)

    for repo, entry_files in entries.items():
        try:
            repo_files = list_repo_files(repo, token = hf_token)
        except Exception as exc:
            logger.warning(
                "repo_remote_code_files(%s): external repo %s unlistable (%s); failing closed",
                model_name,
                repo,
                exc,
            )
            return False
        # The loader's executable closure is every present .py plus any referenced entry file. With a non-empty listing, an entry ref absent from present_py is stale and is dropped; with an EMPTY listing staleness cannot be proven, so keep fetching and fail closed. Never under-scan. A PRESENT file that cannot be fetched still fails closed below.
        repo_file_set = set(repo_files)
        present_py = {f for f in repo_files if f.endswith(".py")}
        if repo_file_set:
            for fn in sorted(set(entry_files) - repo_file_set):
                logger.info(
                    "repo_remote_code_files(%s): ignoring stale external auto_map target "
                    "%s:%s (absent from the repo listing; it cannot execute)",
                    model_name,
                    repo,
                    fn,
                )
            wanted = present_py | (set(entry_files) & repo_file_set)
        else:
            wanted = present_py | set(entry_files)
        for fn in sorted(wanted):
            try:
                fp = hf_hub_download(
                    repo,
                    fn,
                    token = hf_token,
                    cache_dir = active_hf_hub_cache(),
                )
            except Exception as exc:
                logger.warning(
                    "repo_remote_code_files(%s): external %s:%s unscannable (%s)",
                    model_name,
                    repo,
                    fn,
                    exc,
                )
                return False
            files[f"{repo}--{fn}"] = _read_python_source(Path(fp))
            if isinstance(files, RemoteCodeFiles):
                files.external[f"{repo}--{fn}"] = (repo, fn)
    return True


if __name__ == "__main__":
    # Ends the process even if Studio is gone by then and a pattern holds the interpreter.
    faulthandler.dump_traceback_later(_MAX_WORKER_SECONDS, exit = True)
    print("\n" + json.dumps([asdict(f) for f in _scan_files(json.load(sys.stdin.buffer))]))
