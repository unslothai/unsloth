#!/usr/bin/env python3
# coding: utf-8
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""CPU-only notebook validator CLI; never imports torch or unsloth at module load."""

from __future__ import annotations

import argparse
import ast
import dataclasses
import functools
import json
import os
import pathlib
import shutil
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterable, Iterator


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    """Atomic write (see scripts/scan_packages.py::update_req_file). A crash between mkstemp and os.replace leaves the prior file intact, so a half-downloaded cache file cannot poison later runs."""
    path.parent.mkdir(parents = True, exist_ok = True)
    dirpath = str(path.parent) or "."
    fd, tmp_path = tempfile.mkstemp(prefix = ".nb_val.", dir = dirpath)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PYPI_CACHE_DIR = DATA_DIR / "pypi_cache"

COLAB_PIP_FREEZE_URL = (
    "https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt"
)
COLAB_FALLBACK_FILE = DATA_DIR / "colab_pip_freeze.gpu.txt"

# The image's Python, from the os-info oracle; an unreadable snapshot replays every requirement.
_COLAB_OS_INFO_FILE = DATA_DIR / "colab_os_info.gpu.txt"
# Keep the prerelease suffix: pip skips `python_full_version >= "3.13.0"` on 3.13.0rc1.
_COLAB_PYTHON_RE = re.compile(
    r"^Python\s+(\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?)",
    re.MULTILINE,
)
_PYTHON_RELEASE_RE = re.compile(r"\d+(?:\.\d+)*")


# Follows `lint --colab-pin` so Python version and package snapshot come from the same capture.
_COLAB_ORACLE_DIR: pathlib.Path = DATA_DIR


def _set_colab_oracle_dir(directory: pathlib.Path) -> None:
    global _COLAB_ORACLE_DIR
    _COLAB_ORACLE_DIR = directory
    _colab_python_version.cache_clear()


@functools.lru_cache(maxsize = 1)
def _colab_python_version() -> str | None:
    try:
        text = (_COLAB_ORACLE_DIR / _COLAB_OS_INFO_FILE.name).read_text(encoding = "utf-8")
    except OSError:
        return None
    match = _COLAB_PYTHON_RE.search(text)
    return match.group(1) if match else None


def _marker_environment(colab: dict[str, str]) -> dict[str, str] | None:
    """The environment PEP 508 markers are evaluated against, or None to skip them: only the Colab image, the one environment this can name, since anything else replays every requirement."""
    if not colab:
        return None
    full = _colab_python_version()
    if not full:
        return None
    release = _PYTHON_RELEASE_RE.match(full).group(0)
    suffix = full[len(release) :]  # `rc1`, `.dev3`; `python_version` never carries one
    parts = release.split(".")
    return {
        "python_version": ".".join(parts[:2]),
        "python_full_version": (release if len(parts) > 2 else f"{release}.0") + suffix,
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
        # A top-level requirement selects no extra, so `extra == "..."` markers are false.
        "extra": "",
    }


# Marker.evaluate fills omitted fields from the running process, so pin them all here.
_MARKER_VARIABLES = frozenset(
    {
        "os_name",
        "sys_platform",
        "platform_machine",
        "platform_python_implementation",
        "platform_release",
        "platform_system",
        "platform_version",
        "python_version",
        "python_full_version",
        "implementation_name",
        "implementation_version",
        "extra",
    }
)


def _requirement_applies(raw: str, environment: dict[str, str] | None) -> bool:
    """False only when the requirement carries a marker that is false for `environment`. pip skips such a requirement, so replaying its bounds moves a version the cell never touches; anything unjudgeable (unparseable marker, no `packaging`, no environment) is replayed."""
    if environment is None or ";" not in raw:
        return True
    marker_text = raw.split(";", 1)[1].strip()
    if not marker_text:
        return True
    try:
        return _marker_truth(marker_text, environment) is not False
    except Exception:
        return True


def _marker_variables(text: str) -> set[str]:
    """The marker fields a term references, string literals excluded: `sys_platform ==
    'platform_release'` references one variable, not two."""
    bare = re.sub(r"\"[^\"]*\"|'[^']*'", " ", text)
    return set(re.findall(r"[A-Za-z_]\w*", bare)) & _MARKER_VARIABLES


def _split_marker(text: str) -> tuple[list[str], list[str]]:
    """A marker's top-level terms and the `and`/`or` between them, quotes and parens intact."""
    terms: list[str] = []
    operators: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        joiner = re.match(r"(and|or)\b", text[i:], re.IGNORECASE) if not depth else None
        if joiner is not None and (i == 0 or text[i - 1].isspace()):
            terms.append("".join(buf))
            buf = []
            operators.append(joiner.group(1).lower())
            i += joiner.end()
            continue
        buf.append(ch)
        i += 1
    terms.append("".join(buf))
    return terms, operators


def _marker_truth(text: str, environment: dict[str, str]) -> bool | None:
    """Three-valued marker evaluation: True, False, or unknown. An unanswerable field makes its own TERM unknown, not the whole marker: a decisive `python_version < '3.0' and implementation_name == 'cpython'` stays false on a 3.13 image."""
    text = text.strip()
    if not text:
        return None
    terms, operators = _split_marker(text)
    if len(terms) > 1:
        values = [_marker_truth(term, environment) for term in terms]
        groups: list[list[bool | None]] = [[values[0]]]
        for operator, value in zip(operators, values[1:]):
            if operator == "and":
                groups[-1].append(value)
            else:
                groups.append([value])
        folded = [
            False
            if any(v is False for v in group)
            else (True if all(v is True for v in group) else None)
            for group in groups
        ]
        if any(v is True for v in folded):
            return True
        return False if all(v is False for v in folded) else None
    term = terms[0].strip()
    if term.startswith("(") and term.endswith(")"):
        return _marker_truth(term[1:-1], environment)
    named = _marker_variables(term)
    if not named or named - environment.keys():
        return None  # nothing to judge on, or a field the oracle cannot answer for
    from packaging.markers import Marker

    return bool(Marker(term).evaluate(environment))


COLAB_ORACLE_FILES: dict[str, str] = {
    "pip-freeze.gpu.txt": "colab_pip_freeze.gpu.txt",
    "apt-list-gpu.txt": "colab_apt_list.gpu.txt",
    "os-info-gpu.txt": "colab_os_info.gpu.txt",
}
# The pip oracle and the os-info Python line are strict; other oracle drift is advisory.
COLAB_STRICT_ORACLE = "pip-freeze.gpu.txt"
COLAB_STRICT_ORACLE_KEYS: dict[str, frozenset[str]] = {
    "os-info-gpu.txt": frozenset({"python"}),
}
COLAB_ORACLE_BASE_URL = "https://raw.githubusercontent.com/googlecolab/backend-info/main/"
# ----- Compat tables. PRs add rows as new releases land. ----- #

# Lockstep only; torchcodec 0.12+ ABI-stable on torch>=2.11, see rule_inst_004_torchcodec_torch
TORCHCODEC_ABI_STABLE_TORCH = "2.11"
TORCHCODEC_ABI_STABLE_CODEC = "0.12"

# Mirrors import_fixes._TORCH_TORCHCODEC_MINORS; test_torchcodec_torch_compat asserts equality.
TORCH_TORCHCODEC: dict[str, set[str]] = {
    "2.11": {"0.11"},
    "2.10": {"0.10"},
    "2.9": {"0.8", "0.9"},
    "2.8": {"0.6", "0.7"},
    "2.7": {"0.3", "0.4", "0.5"},
    "2.6": {"0.2"},
    "2.5": {"0.1"},
}

PEFT_TORCHAO_FLOOR: list[dict[str, str]] = [
    {"trigger_peft": "0.19", "torchao_floor": "0.16.0"},
]

GIT_PLUS_ALLOWLIST = (
    "github.com/SparkAudio/Spark-TTS",
    "github.com/state-spaces/mamba",
    "github.com/Dao-AILab/causal-conv1d",
    "github.com/unslothai/unsloth-zoo",
    "github.com/unslothai/unsloth",
)
# ----- Findings ----- #


@dataclasses.dataclass
class Finding:
    rule: str
    file: str
    cell: int | None = None
    line: int | None = None
    severity: str = "error"  # error | warning
    message: str = ""
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ----- Notebook walking ----- #


def iter_notebooks(
    notebooks_dir: pathlib.Path, include_templates: bool = False
) -> Iterator[pathlib.Path]:
    """Yield user-facing .ipynb files under nb/ and kaggle/. include_templates=True also walks original_template/ (for convert)."""
    subs = ("nb", "kaggle")
    if include_templates:
        subs = ("nb", "kaggle", "original_template")
    candidates = []
    for sub in subs:
        d = notebooks_dir / sub
        if d.is_dir():
            for p in sorted(d.glob("*.ipynb")):
                candidates.append(p)
    seen = set()
    for p in candidates:
        if p.resolve() in seen:
            continue
        seen.add(p.resolve())
        yield p


def load_notebook(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding = "utf-8"))


def cell_source(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return src


def code_cells(nb: dict[str, Any]) -> list[tuple[int, str]]:
    out = []
    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") == "code":
            out.append((i, cell_source(c)))
    return out


# Anchored on `!` so a pip string in Python is not a cell; `-mpip` counts (no \b before p).
_PIP_CELL_RE = re.compile(
    r"^[ \t]*!.*(?:\b(?:uv\s+)?pip|-m(?:uv\s+)?pip)\s+(?:install|uninstall)\b",
    re.MULTILINE,
)


def install_cells(nb: dict[str, Any]) -> list[tuple[int, str]]:
    """Heuristic: any code cell that contains a `pip install`, `pip uninstall` or `uv pip install` shell command, or a top-line `%%capture` magic."""
    out = []
    for i, src in code_cells(nb):
        first = src.lstrip().splitlines()[:1]
        if first and first[0].strip().startswith("%%capture"):
            out.append((i, src))
            continue
        # Glued, since a `\` continuation can split the `!` from the pip call.
        if any(_PIP_CELL_RE.search(line) for _, line in _glue_line_continuations(src)):
            out.append((i, src))
    return out


# The Colab oracle applies only to notebooks that run on Colab.
def target_environment(notebook_name: str) -> str:
    parts = pathlib.PurePath(notebook_name).parts
    base = parts[-1] if parts else notebook_name
    parent = parts[-2] if len(parts) >= 2 else ""
    if parent == "kaggle" or base.startswith("Kaggle-"):
        return "kaggle"
    if base.startswith("AMD-") or "_AMD_" in base:
        return "amd"
    if base.startswith("HuggingFace Course-") or base.startswith("HuggingFace_Course-"):
        return "colab"  # HF Course notebooks still run on Colab.
    if "DGX_Spark" in base:
        return "dgx_spark"
    return "colab"


# ----- Pip-freeze parsing ----- #

PINNED_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*==\s*([^\s;#]+)")


def parse_pip_freeze(path: pathlib.Path) -> dict[str, str]:
    """Return {name_lower: version_str_with_local_version}."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding = "utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        m = PINNED_RE.match(line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def normalise_version(v: str) -> str:
    """Strip +cu128 / +cpu / -dev local-version metadata."""
    return re.split(r"[+\-]", v, maxsplit = 1)[0]


def version_minor(v: str) -> str:
    parts = normalise_version(v).split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]


# PEP 440 orders every one of these below the plain release.
_PRERELEASE_RE = re.compile(r"(?:a|b|c|rc|alpha|beta|pre|preview|dev)\d*$", re.IGNORECASE)


def _split_prerelease(version: str) -> tuple[str, bool]:
    """`(release core, is a prerelease)`, hyphenated PEP 440 spellings included.

    PEP 440 spells one prerelease `2.11.0rc1`, `2.11.0-rc1` and `2.11.0.rc1`, and cutting at the
    hyphen read the last two as a plain `2.11.0` above the ABI floor they sit below."""
    text = str(version).split("+", 1)[0].strip().lower()
    text = re.sub(r"[-_.]?(a|b|c|rc|alpha|beta|pre|preview|dev)[-_.]?(\d*)$", r"\1\2", text)
    match = _PRERELEASE_RE.search(text)
    if match is None:
        return text, False
    return text[: match.start()].rstrip("-_."), True


def _is_prerelease(version: str) -> bool:
    """Does this version sort below the release with the same numbers?"""
    return _split_prerelease(version)[1]


def at_least(version: str, floor: str) -> bool:
    """`version >= floor` with PEP 440's prerelease ordering.

    Dotted digits alone read `2.11.0rc1` as 2.11.0.1, above `2.11`, which approved a pairing
    outside the ABI-stable contract."""
    # Split the suffix first, or 2.11.0rc1 compares as 2.11.0.1.
    core, prerelease = _split_prerelease(version)
    order = cmp_versions(core, floor)
    if order != 0:
        return order > 0
    return not prerelease


_PRERELEASE_ORDER = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "c": 3,
    "rc": 3,
    "pre": 3,
    "preview": 3,
}


def _prerelease_key(version: str) -> tuple[int, int]:
    """Prerelease sorts below its release; its suffix digits must not count as an extra component."""
    core, is_pre = _split_prerelease(version)
    if not is_pre:
        return (len(_PRERELEASE_ORDER) + 1, 0)
    match = _PRERELEASE_RE.search(str(version).split("+", 1)[0].strip().lower())
    if match is None:
        return (len(_PRERELEASE_ORDER) + 1, 0)
    text = match.group(0)
    digits = re.search(r"\d+$", text)
    phase = text[: digits.start()] if digits else text
    return (_PRERELEASE_ORDER.get(phase, 0), int(digits.group(0)) if digits else 0)


def cmp_versions(a: str, b: str) -> int:
    """Return -1/0/+1, PEP 440 order over the release core and its prerelease suffix."""

    def to_tuple(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in re.findall(r"\d+", normalise_version(_split_prerelease(v)[0])))

    ta, tb = to_tuple(a), to_tuple(b)
    # PEP 440 zero-pads the shorter release, so 0.11 == 0.11.0.
    width = max(len(ta), len(tb))
    ta = ta + (0,) * (width - len(ta))
    tb = tb + (0,) * (width - len(tb))
    # The suffix only breaks a tie on the release core.
    ka, kb = ta + _prerelease_key(a), tb + _prerelease_key(b)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


# ----- Install-cell parsing ----- #


@dataclasses.dataclass
class PipInvocation:
    tool: str  # "pip" | "uv-pip"
    flags: set[str]  # {'--no-deps', '--upgrade', '--force-reinstall', ...}
    packages: list[str]  # raw package specifiers (e.g. 'transformers==5.5.0')
    raw: str
    line_no: int = 0
    action: str = "install"  # "install" | "uninstall"
    conditional: bool = False  # the fallback side of an `||`: runs only if the left failed


# `python -m pip` parses as bare pip; in step with unsloth_nb_pip_magic.py::_PY_M_PIP.
_INTERPRETER_RE = r"""(?:
        (?:python[0-9.]*|py)
      | ["']?\{\s*sys\.executable\s*\}["']?
      | "(?:[^"]*[/\\])python[0-9.]*(?:\.exe)?"
      | '(?:[^']*[/\\])python[0-9.]*(?:\.exe)?'
      | \S*[/\\]python[0-9.]*(?:\.exe)?
    )"""
# `-m uv pip` too: unsloth_nb_pip_magic rewrites `(pip|uv)` after the module flag.
PIP_LINE_RE = re.compile(
    # Interpreter options may precede -m. `!\s*!` covers bash negation and IPython `!!`.
    r"^\s*!(?:\s*!)*\s*(?P<tool>(?:uv\s+)?pip|"
    + _INTERPRETER_RE
    # -W/-X take an operand; -h, -V, -? and -c end option parsing, so nothing after is an option.
    + r"(?:\s+-[WX]\s*\S+|\s+--check-hash-based-pycs\s+\S+|\s+-(?![hVc?])[A-Za-z]\w*)*"
    # `-m` may be attached: `python -mpip`.
    + r"\s+-m\s*(?:uv\s+)?pip)\s+"
    r"(?P<action>install|uninstall)\b(?P<rest>.*)$",
    re.IGNORECASE | re.VERBOSE,
)
NON_PKG_FLAG_TAKES_VAL = {
    "-r",
    "--requirement",
    "-c",
    "--constraint",
    "-i",
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "-e",
    "--editable",
    "--target",
    "--prefix",
}


def parse_pip_line(line: str, line_no: int = 0) -> PipInvocation | None:
    m = PIP_LINE_RE.match(line)
    if not m:
        return None
    # Do not read a plain `python3 -m pip` as uv because "uv" appears in the interpreter path.
    tool = "uv-pip" if re.search(r"(?:^|\s)uv\s+pip\b", m.group("tool"), re.IGNORECASE) else "pip"
    rest = m.group("rest")
    rest = re.split(r"(?<!\S)#", rest, maxsplit = 1)[0]
    try:
        tokens = shlex.split(rest, posix = True)
    except ValueError:
        rest_safe = re.sub(r"\{[^}]+\}", "PLACEHOLDER", rest)
        try:
            tokens = shlex.split(rest_safe, posix = True)
        except ValueError:
            return None
    flags: set[str] = set()
    packages: list[str] = []
    skip_next = False
    for t in tokens:
        if skip_next:
            skip_next = False
            continue
        if t in NON_PKG_FLAG_TAKES_VAL:
            flags.add(t)
            skip_next = True
            continue
        if t.startswith("-"):
            flags.add(t)
            continue
        if t in ("install", "uninstall"):
            continue
        packages.append(t)
    return PipInvocation(
        tool = tool,
        flags = flags,
        packages = packages,
        raw = line,
        line_no = line_no,
        action = m.group("action").lower(),
    )


def _glue_line_continuations(text: str) -> list[tuple[int, str]]:
    """Return (logical_line_no, joined_text) for each logical line, treating a trailing backslash as a continuation. Logical line numbers point at the first physical line of each logical line."""
    out: list[tuple[int, str]] = []
    buf = ""
    start = 0
    for i, raw in enumerate(text.splitlines(), start = 1):
        if buf == "":
            start = i
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
        else:
            buf += raw
            out.append((start, buf))
            buf = ""
    if buf:
        out.append((start, buf))
    return out


# Exec prefixes run the command after them (`env FOO=1 pip ...`). Bare `time` is bash's reserved
# word; only an explicit path reaches GNU time.
_GNU_TIME = "/usr/bin/time"
_SHELL_EXEC_PREFIXES = frozenset({"command", "env", "exec", "nohup", "time", "sudo", _GNU_TIME})
# Resolved in-process by bash; after any other prefix, `exec` is just an argument.
_SHELL_RESOLVED_PREFIXES = frozenset({"command", "exec", "time"})
# External programs, so an absolute path names the same one.
_PATH_QUALIFIED_PREFIXES = frozenset({"env", "nohup", "sudo"})
_PREFIX_TERMINAL_FLAGS = frozenset({"--help", "--version"})
# Options that turn a prefix into a lookup rather than an execution (validate, list).
_PREFIX_LOOKUP_FLAGS: dict[str, frozenset[str]] = {
    "command": frozenset({"-v", "-V"}),
    "sudo": frozenset({"-v", "--validate", "-l", "--list", "-V", "-h"}),
}
# `PATH+=:/opt/bin cmd` is an assignment prefix too.
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_]\w*\+?=")
# Options taking a separate operand; env's split-string operand is the command it runs.
_ENV_SPLIT_STRING_FLAGS = frozenset({"-S", "--split-string"})


def _env_split_string(raw: str) -> str:
    """One shell word off an `env -S` operand, with `\\_` restored to the separator it is.

    GNU env splits the operand on whitespace and documents `\\_` as a space; verified with
    coreutils 9.4, where `env -S 'printf [%s][%s] a\\_b'` prints `[a][b]` exactly as a plain space
    does. bash keeps that backslash inside double quotes, so unescaping the operand as an ordinary
    shell word rebuilt `pip install_git+...` and no invocation was seen at all."""
    return _split_first_word(raw.replace("\\_", " "))[0]


_PREFIX_OPERAND_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "sudo": frozenset(
        {
            "-u",
            "--user",
            "-g",
            "--group",
            "-p",
            "--prompt",
            "-C",
            "--close-from",
            "-r",
            "--role",
            "-t",
            "--type",
            "-U",
            "--other-user",
            "-h",
            "--host",
            "-D",
            "--chdir",
            "-R",
            "--chroot",
            "-T",
            "--command-timeout",
        }
    ),
    "exec": frozenset({"-a"}),
    # Bash's reserved `time` takes none of GNU time's options.
    "time": frozenset(),
    _GNU_TIME: frozenset({"-f", "--format", "-o", "--output"}),
    "command": frozenset(),
    "nohup": frozenset(),
    "builtin": frozenset(),
}


def _split_first_word(text: str) -> tuple[str, str]:
    """One shell word off the front, plus the RAW remainder.

    A shell word may contain whitespace, so `str.split` cut `env TOKEN="a b" pip install ...` into
    `env` / `TOKEN="a` / `b" pip ...` and read the fragment as the executable. The word comes back
    unquoted, for comparing against prefix names; the remainder verbatim, since everything
    downstream re-parses the original text."""
    index, length = 0, len(text)
    while index < length and text[index].isspace():
        index += 1
    word: list[str] = []
    quote = ""
    depth = 0  # open `$(` nesting
    # Track `${ }` too: bash keeps `TOKEN=${TOKEN:-a b}` as one word.
    brace = 0
    # Inside an open case an unbalanced `)` ends the arm pattern, not the substitution.
    case_depth = 0
    backtick = False
    while index < length:
        ch = text[index]
        if quote:
            if ch == "\\" and quote == '"' and index + 1 < length:
                index += 1
                word.append(text[index])
            elif ch == quote:
                quote = ""
            else:
                word.append(ch)
        elif ch == "\\" and index + 1 < length:
            index += 1
            word.append(text[index])
        elif backtick:
            if ch == "`":
                backtick = False
            word.append(ch)
        elif brace:
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            word.append(ch)
        elif depth:
            # A substitution's whitespace and quotes belong to the word.
            if ch in "'\"":
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                if not (case_depth and depth == 1):
                    depth -= 1  # otherwise it is an arm pattern and the word continues
            elif ch.isalpha() and not text[index - 1 : index].isalnum():
                keyword = _LEADING_WORD_RE.match(text, index)
                if keyword is not None:
                    if keyword.group(0) == "case":
                        case_depth += 1
                    elif keyword.group(0) == "esac" and case_depth:
                        case_depth -= 1
            word.append(ch)
        elif ch in "'\"":
            quote = ch
        elif ch == "`":
            backtick = True
            word.append(ch)
        elif ch == "$" and text[index + 1 : index + 2] == "(":
            depth += 1
            word.append(ch)
            index += 1
            word.append(text[index])
        elif ch == "$" and text[index + 1 : index + 2] == "{":
            brace += 1
            word.append(ch)
            index += 1
            word.append(text[index])
        elif ch.isspace():
            break
        else:
            word.append(ch)
        index += 1
    return "".join(word), text[index:].strip()


def _strip_exec_prefixes(text: str, seen: list[str] | None = None) -> tuple[str, bool]:
    """Drop `env -u VAR`, `sudo -u root`, `nohup`, `A=1` ... and return the command they run.

    Positional, not pattern-matched: each prefix's options and operands are consumed in order, so
    the executable is whatever word is left, even when an operand is spelled `pip`. `seen` collects
    the prefix names in order, for the caller that has to know which ran: `command exec pip ...`
    hands the shell over exactly as `exec pip` does."""
    prefixed = False
    while True:
        word, rest = _split_first_word(text)
        if not word:
            break
        if _ENV_ASSIGNMENT_RE.match(word):
            prefixed = True
            text = rest
            continue
        if _REDIRECTION_RE.match(word):
            # A redirection may precede the command name.
            prefixed = True
            text = _split_first_word(rest)[1] if _REDIRECTION_RE.fullmatch(word) else rest
            continue
        name = word.lower()
        if name.endswith("/time"):
            name = _GNU_TIME  # an explicit path runs the BINARY, which takes GNU's options
        elif "/" in name and name.rsplit("/", 1)[1] in _PATH_QUALIFIED_PREFIXES:
            # Path-qualified external prefixes only; command and exec are builtins.
            name = name.rsplit("/", 1)[1]
        if name not in _SHELL_EXEC_PREFIXES:
            break
        if seen is not None:
            seen.append(name)
        prefixed = True
        operand_flags = _PREFIX_OPERAND_FLAGS.get(name, frozenset())
        while rest:
            token, tail = _split_first_word(rest)
            if token == "--":
                rest = tail  # end of options; what follows is the command
                break
            if token == "-" or not token.startswith("-"):
                break
            if name == "env" and token.startswith("-S") and len(token) > 2:
                # env -S takes a mandatory operand, so an attached `-S'pip install'` is valid.
                raw = rest[: len(rest) - len(tail)].strip()
                rest = f"{_env_split_string(raw[2:])} {tail}".strip()
                break
            if token.startswith("--split-string=") and name == "env":
                raw = rest[: len(rest) - len(tail)].strip()
                rest = f"{_env_split_string(raw.partition('=')[2])} {tail}".strip()
                break
            if token in _PREFIX_TERMINAL_FLAGS or token in _PREFIX_LOOKUP_FLAGS.get(
                name, frozenset()
            ):
                # `env --help` and `command -v` do not run their operands.
                return text, prefixed
            if "=" in token and token.startswith("--"):
                rest = tail  # `--unset=NAME` carries its operand inline
                continue
            if name == "env" and token in _ENV_SPLIT_STRING_FLAGS:
                # env -S's operand is the command; following ARGs are appended to it.
                trailing = _split_first_word(tail)[1]
                raw = tail[: len(tail) - len(trailing)]
                rest = f"{_env_split_string(raw)} {trailing}".strip()
                break
            if token in operand_flags:
                _, rest = _split_first_word(tail)
            else:
                rest = tail
        text = rest
    return text, prefixed


_LEADING_WORD_RE = re.compile(r"[A-Za-z_]\w*")
_SHELL_TEST_KEYWORDS = frozenset({"if", "while", "until", "for", "case"})
_SHELL_BODY_KEYWORDS = frozenset({"then", "elif", "else", "do"})
_SHELL_KEYWORDS = _SHELL_TEST_KEYWORDS | _SHELL_BODY_KEYWORDS | {"fi", "done", "esac"}


def _unquoted_arm_close(text: str) -> int | None:
    """Index of the `)` that closes a case-arm pattern, or None when there is none.

    Shell quoting decides: `"x")` is a pattern, while the `)` in `pip install "a)b"` and in a `$(
    )` substitution belongs to the command."""
    quote = ""
    depth = 0
    opened = False
    index = -1
    escaped = False
    for index, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote != "'":
            escaped = True  # `x\\)y)` matches a literal `)`, so only the second one closes
            continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
            opened = True
        elif ch == ")":
            if depth:
                depth -= 1
            elif opened:
                # A `(` closed before this bracket means a substitution, not an arm label.
                return None
            elif index:
                return index
            else:
                return None
    return None


def _final_bracket_closes_substitution(text: str) -> bool:
    """True when the last character closes a `$( )`, `<( )` or `>( )` opened in `text`.

    That `)` is part of the command and must survive the grouping-bracket strip; a `)` or `}` that
    closes a plain group, or one left over from a group that spanned a separator, is not."""
    if not text.endswith(")"):
        return False
    quote = ""
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            i += 1
            continue
        if text.startswith("$(", i) or (ch in "<>" and text[i + 1 : i + 2] == "("):
            depth += 1
            i += 2
            continue
        if ch == "(" and depth:
            depth += 1  # a nested plain group inside a substitution
        elif ch == ")" and depth:
            depth -= 1
            if depth == 0 and i == len(text) - 1:
                return True
        i += 1
    return False


# Function headers need empty parens; a body runs only when called, so it is conditional.
_FUNCTION_NAME_RE = re.compile(r"(?:function\s+)?[A-Za-z_]\w*")
_FUNCTION_DEF_RE = re.compile(
    r"(?:function\s+[A-Za-z_]\w*\s*(?:\(\s*\))?|[A-Za-z_]\w*\s*\(\s*\))\s*"
)


def _unwrap_shell_group(command: str) -> tuple[str, bool]:
    """`( pip install x )` -> `("pip install x", False)`, `then pip install x` -> `(..., True)`.

    A grouped or compound command still runs, so leaving the bracket or keyword on hides it from
    PIP_LINE_RE. The flag says the keyword made it conditional, which only a body word does: `if
    pip install ...` is the test and is reached whenever the line is."""
    stripped = command.strip()
    bang = stripped.startswith("!")
    # `! false` negates while `!false` names a command.
    spaced = bang and stripped[1:2].isspace()
    if bang:
        stripped = stripped[1:].lstrip()
    # Keep the `)` that closes a `$( )`; `{` opens a group only as its own token ({sys.executable}
    # is one word). Strip a function header so the body is read.
    definition = _FUNCTION_DEF_RE.match(stripped)
    if definition is not None:
        stripped = stripped[definition.end() :].lstrip()

    def _open_groups(text: str) -> str:
        while text:
            if text[0] == "(":
                text = text[1:].lstrip()
            elif text[0] == "{" and (len(text) == 1 or text[1].isspace()):
                text = text[1:].lstrip()
            else:
                break
        return text.strip()

    stripped = _open_groups(stripped)
    while stripped[-1:] in (")", "}") and not _final_bracket_closes_substitution(stripped):
        stripped = stripped[:-1].rstrip()
    conditional = definition is not None  # the body runs only when the function is called
    while True:
        # Any whitespace: `then\tpip` is the same command to the shell.
        parts = stripped.split(maxsplit = 1)
        if not parts or parts[0].lower() not in _SHELL_KEYWORDS:
            break
        conditional = conditional or parts[0].lower() in _SHELL_BODY_KEYWORDS
        # A keyword can precede a group: `if (pip install ...); then`.
        stripped = _open_groups(parts[1].strip()) if len(parts) > 1 else ""
        # Or a definition: `then f(){ pip install ...; }`.
        behind = _FUNCTION_DEF_RE.match(stripped)
        if behind is not None:
            definition = behind
            conditional = True
            stripped = _open_groups(stripped[behind.end() :].lstrip())
    # A case arm label: only the matching arm runs, so the command is conditional.
    close = _unquoted_arm_close(stripped)
    if close is not None:
        stripped = stripped[close + 1 :].strip()
        conditional = True
    stripped, _prefixed = _strip_exec_prefixes(stripped)
    if not (bang and stripped):
        return stripped, conditional
    return (f"! {stripped}" if spaced else f"!{stripped}"), conditional


# `${name:-word}` expands word only on one branch, so substitutions in it are conditional.
_CONDITIONAL_EXPANSION_RE = re.compile(r"\$\{[A-Za-z_]\w*(?:\[[^\]]*\])?:?[-+=?]")


def _conditional_expansion_spans(command: str) -> list[tuple[int, int]]:
    """Half-open ranges covering the word of every branching `${ }` expansion."""
    spans: list[tuple[int, int]] = []
    for match in _CONDITIONAL_EXPANSION_RE.finditer(command):
        depth, j = 1, match.end()
        quote = ""
        while j < len(command) and depth:
            ch = command[j]
            # `\}` and `'}'` are literal text in the default word, not the closer.
            if ch == "\\" and quote != "'" and j + 1 < len(command):
                j += 2
                continue
            if quote:
                if ch == quote:
                    quote = ""
            elif ch in "\"'":
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        spans.append((match.end(), j))
    return spans


def _substitution_bodies(command: str, conditional: bool = False) -> list[str]:
    """The insides of every substitution in `command`, in the order the shell runs them.

    `$( )`, backticks and `<( )` / `>( )` all run when the command runs, so a pip call in one is an
    install like any other; single quotes and an escaped `$` make the text literal. `conditional`
    selects only the bodies bash may SKIP, inside a branching `${name:-word}`, so the two calls
    together cover every body exactly once."""
    spans = _conditional_expansion_spans(command)

    def in_branch(index: int) -> bool:
        return any(start <= index < end for start, end in spans)

    bodies: list[str] = []
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if ch == "\\" and quote != "'":
            i += 2  # escaped: `\\$(` is a literal dollar
            continue
        if quote == "'":
            if ch == "'":
                quote = ""  # single quotes make the text literal, so nothing runs in there
            i += 1
            continue
        if ch in "\"'":
            quote = "" if ch == quote else (quote or ch)
            i += 1
            continue
        # `$( )` and backticks expand inside double quotes; `<( )` and `>( )` do not.
        opens = command.startswith("$(", i) or (
            not quote and ch in "<>" and command[i + 1 : i + 2] == "("
        )
        if opens:
            depth, j = 1, i + 2
            inner_quote = ""
            # Inside an open case the `)` delimits the arm rather than closing the substitution.
            case_depth = 0
            while j < len(command) and depth:
                inner = command[j]
                if inner == "\\" and inner_quote != "'":
                    j += 2
                    continue
                if inner_quote:
                    if inner == inner_quote:
                        inner_quote = ""
                elif inner in "\"'":
                    inner_quote = inner
                elif inner == "(":
                    depth += 1
                elif inner == ")":
                    if not (case_depth and depth == 1):
                        depth -= 1  # otherwise it is an arm pattern; the body stays open
                elif inner.isalpha() and not command[j - 1 : j].isalnum():
                    word = _LEADING_WORD_RE.match(command, j)
                    if word is not None:
                        if word.group(0) == "case":
                            case_depth += 1
                        elif word.group(0) == "esac" and case_depth:
                            case_depth -= 1
                j += 1
            if in_branch(i) == conditional:
                bodies.append(command[i + 2 : j - 1 if depth == 0 else j])
            i = j
        elif ch == "`":
            # The first unescaped backtick closes it; nested ones are written escaped.
            j = i + 1
            while j < len(command):
                if command[j] == "\\":
                    j += 2
                    continue
                if command[j] == "`":
                    break
                j += 1
            if j >= len(command):
                break
            # Unescape one level, as the shell does inside backticks.
            if in_branch(i) == conditional:
                bodies.append(command[i + 1 : j].replace("\\`", "`").replace("\\\\", "\\"))
            i = j + 1
        else:
            i += 1
    return [body.strip() for body in bodies if body.strip()]


def _piece_is_pip(piece: str) -> bool:
    """`!` only leads the first piece and is re-added to the rest, so normalise it first."""
    # Strip the bang first so `!env X=1 pip ...` matches the env prefix.
    stripped = _strip_exec_prefixes(piece.strip().lstrip("!").strip())[0].strip()
    return bool(stripped) and bool(PIP_LINE_RE.match("!" + stripped))


_REDIRECTION_RE = re.compile(r"^\d*(?:>>|>&|&>|<<<|<<|<>|>|<)")
_EXEC_LONE_FLAGS = frozenset({"-c", "-l"})


def _command_execs(command: str) -> bool:
    """Does this command hand the shell over to `exec`?

    `exec NAME` replaces the shell, so no later command in the list can run; treating it as an
    ordinary prefix replayed both installs in `exec pip install a; pip install b`. With NO utility,
    `exec >/tmp/log` only makes the redirections permanent and hands nothing over."""
    seen: list[str] = []
    rest = _strip_exec_prefixes(command.lstrip("!").strip(), seen)[0]
    if "exec" not in seen:
        return False
    # `env exec` looks for a program called exec, so only in-process prefixes keep the builtin.
    if any(name not in _SHELL_RESOLVED_PREFIXES for name in seen[: seen.index("exec")]):
        return False
    while rest:
        word, tail = _split_first_word(rest)
        if not word:
            break
        if word in _EXEC_LONE_FLAGS:
            rest = tail
            continue
        if word == "-a":
            rest = _split_first_word(tail)[1]
            continue
        if _REDIRECTION_RE.match(word):
            rest = _split_first_word(tail)[1] if _REDIRECTION_RE.fullmatch(word) else tail
            continue
        return True  # a utility to hand the shell over to
    return False


def _command_ends_shell(command: str) -> bool:
    """Does this command end the shell, so that nothing after it in the list can run?

    `exec NAME` replaces it and `exit` terminates it; recognising only the first reported `exit 0;
    pip install git+...` as a reachable install."""
    # `{ exit; }` runs in the same shell and ends the line; `( exit )` is a subshell and does not.
    opened = command.lstrip("!").strip()
    while True:
        if opened.startswith("{") and (len(opened) == 1 or opened[1].isspace()):
            opened = opened[1:].lstrip()
            continue
        word, rest = _split_first_word(opened)
        if word.lower() in _SHELL_BODY_KEYWORDS:
            opened = rest.lstrip()
            continue
        break
    if _command_execs(opened):
        return True
    seen: list[str] = []
    rest = _strip_exec_prefixes(opened, seen)[0]
    # Same rule as exec: `env exit 0` looks for a program called exit.
    if any(name not in _SHELL_RESOLVED_PREFIXES for name in seen):
        return False
    return _split_first_word(rest)[0] == "exit"


# `true` and `:` always succeed, so an `&&` after one is always reached.
_ALWAYS_SUCCEEDS = frozenset({"true", ":"})


def _piece_always_succeeds(piece: str) -> bool:
    """Is this piece a command whose exit status is documented as always zero?"""
    return _piece_success_model(piece) is True


def _piece_success_model(
    piece: str,
    functions: "dict[str, bool | None] | None" = None,
    notebook_bang: bool = True,
) -> bool | None:
    """True when the piece certainly succeeds, False when it certainly fails, else None.

    `!` inverts the pipeline's status, so `! false` succeeds and the `&&` behind it always runs,
    while `! pip install x` fails under the replay's model of pip succeeding."""
    text = _unwrap_shell_group(piece)[0]  # `( ... )` exits with its last command's status
    # Only the first command carries the notebook bang; elsewhere `!` is bash negation.
    if notebook_bang and text.startswith("!"):
        text = text[1:].lstrip()
    text, negations = _strip_negations(text)
    stripped = _strip_exec_prefixes(text)[0].strip()
    word = _split_first_word(stripped)[0] if stripped else ""
    if word in _ALWAYS_SUCCEEDS or _piece_is_pip(stripped):
        model: bool | None = True
    elif word == "false":
        model = False
    elif word in ("return", "exit") and _split_first_word(stripped)[1].strip().isdigit():
        # `return 0` makes the call succeed; a bare return carries an unknown previous status.
        model = _split_first_word(stripped)[1].strip() == "0"
    elif functions is not None and word in functions:
        # A call exits with its body's status.
        model = functions[word]
    else:
        model = None
    if model is None or not negations % 2:
        return model
    return not model


def _strip_negations(text: str) -> tuple[str, int]:
    """The command behind bash's `!` reserved words, and how many there were."""
    negations = 0
    while True:
        word, rest = _split_first_word(text)
        if word != "!":
            break
        negations += 1
        text = rest.strip()
    return text, negations


def _pipeline_negations(piece: str, notebook_bang: bool = True) -> int:
    """How many `!` lead this pipeline. Bash negates the WHOLE pipeline's status.

    `! true | false` succeeds: the pipeline exits with `false` and the `!` turns that around.
    Reading the negation as the first command's alone discarded it at the pipe."""
    text = _unwrap_shell_group(piece)[0]
    if notebook_bang and text.startswith("!"):
        text = text[1:].lstrip()
    return _strip_negations(text)[1]


def _piece_assumes_pip(piece: str) -> bool:
    """Is this piece's success the REPLAY's assumption about pip, not a documented outcome?

    `true` cannot fail; a pip install can. Modelling both as certain success removed the reachable
    `else` of `if pip install x; then :; else pip install git+...; fi`."""
    text = _unwrap_shell_group(piece)[0]
    if text.startswith("!"):
        text = text[1:].lstrip()
    while True:
        word, rest = _split_first_word(text)
        if word != "!":
            break
        text = rest.strip()
    stripped = _strip_exec_prefixes(text)[0].strip()
    return _piece_is_pip(stripped) and _split_first_word(stripped)[0] not in _ALWAYS_SUCCEEDS


def _close_group(
    assured: list[bool],
    prev_ops: list[str],
    last_ok: list[bool | None],
    models: list[bool | None],
    pending: str,
    notebook_bang: bool = True,
) -> None:
    """Fold a closing group's success into the list that contains it.

    A group exits with its LAST command's status, so `(pip install x) && pip install y` reaches y
    as the ungrouped form does; discarding the inner state marked y conditional. The pending text
    is the command still in hand, which no separator has flushed."""
    if _unwrap_shell_group(pending)[0].strip():
        # Fold through the group's own list: `(false && pip install x)` short-circuits.
        last_ok[-1] = _left_hand_status(models, prev_ops, pending, None, notebook_bang)
    inner_model = last_ok.pop()
    inner = inner_model is True
    assured.pop()
    models.pop()
    prev_ops.pop()
    if prev_ops[-1] == "&&":
        assured[-1] = assured[-1] and inner
    else:
        assured[-1] = assured[-1] or inner
    # Three-valued: `{ false; } || pip install x` always reaches the install.
    models[-1] = (
        inner_model if prev_ops[-1] == "" else _fold_status(models[-1], prev_ops[-1], inner_model)
    )


def _fold_pending(
    assured: list[bool],
    prev_ops: list[str],
    pending: str,
    notebook_bang: bool = True,
    spoken_for: bool = False,
    negations: int = 0,
) -> None:
    """Fold the command in hand into the list, unless a group already spoke for it.

    After `(pip install x)` closes, the level ALREADY carries the group's status and the text in
    hand is the bare bracket, which folded as an unknown command. `spoken_for` is the same case
    with the brackets still around a body: `_close_group` has folded `(false && true)` as the
    failure it is, and reprocessing read its last lexical `true`."""
    if spoken_for or not _unwrap_shell_group(pending)[0].strip():
        return
    # `!` negates the whole pipeline's status.
    piece = _negated(_piece_success_model(pending, None, notebook_bang), negations)
    _fold_and_or(assured, prev_ops, piece is True)


def _negated(status: bool | None, negations: int) -> bool | None:
    """Turn a status around once per `!`. An unknown one stays unknown."""
    if status is None or not negations % 2:
        return status
    return not status


def _fold_and_or(assured: list[bool], prev_ops: list[str], piece_is_pip: bool) -> None:
    """Fold the piece just read into "is this and-or list assumed to have succeeded?".

    `A || B` succeeds when EITHER side did, so a pip install on the left carries the list. `A && B`
    needs both, so an intervening command not modelled as succeeding breaks the chain: a failing
    probe in `pip install torch && probe && pip install torchcodec` leaves the last install
    unreachable."""
    if prev_ops[-1] == "||":
        assured[-1] = assured[-1] or piece_is_pip
    elif prev_ops[-1] == "&&":
        assured[-1] = assured[-1] and piece_is_pip
    else:
        assured[-1] = piece_is_pip


def _fold_status(left: bool | None, op: str, right: bool | None) -> bool | None:
    """Exit status of left OP right; operators are left-associative, so the folded left list decides."""
    if op == "&&":
        if left is None:
            return False if right is False else None  # `? && false` fails either way
        return right if left else False  # a failed left skips right and keeps the failure
    if left is None:
        return True if right is True else None  # `? || true` succeeds either way
    return True if left else right  # a succeeded left skips right and keeps the success


def _left_hand_status(
    models: list[bool | None],
    prev_ops: list[str],
    pending: str,
    functions: "dict[str, bool | None] | None" = None,
    notebook_bang: bool = True,
    spoken_for: bool = False,
) -> bool | None:
    """Folds the piece into the level's running status, so each operator sees everything to its left."""
    if spoken_for or not _unwrap_shell_group(pending)[0].strip():
        # A group just closed; the level already carries its status.
        return models[-1]
    piece = _piece_success_model(pending, functions, notebook_bang)
    models[-1] = piece if prev_ops[-1] == "" else _fold_status(models[-1], prev_ops[-1], piece)
    return models[-1]


def _function_name(header: str) -> str:
    """`setup() {` / `function setup {` -> `setup`."""
    words = header.replace("(", " ").replace(")", " ").split()
    return words[1] if words[:1] == ["function"] else words[0]


def _for_list_is_nonempty(text: str) -> bool:
    """Does `for NAME in WORDS` iterate at least once, readably?

    Only a LITERAL list answers: `$LIST` and a glob may both expand to nothing, while `for x in a
    b` runs, so its body is reached as surely as a bare command."""
    # Shell whitespace: `for x\tin\ta` is the same loop.
    match = re.search(r"\sin\s", text)
    if match is None:
        return False
    words = text[match.end() :].split()
    if not words or not any(words):
        return False
    # Quoting decides meaning: '*' is one literal, a bare * is a glob that may match nothing.
    return not any(_word_may_vanish(word) for word in words)


def _word_may_vanish(word: str) -> bool:
    """Can this word expand, given quotes? Only unquoted text can glob; double quotes still expand $."""
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in "\"'":
            close = word.find(ch, i + 1)
            if close == -1:
                close = len(word)
            segment = word[i + 1 : close]
            if ch == '"' and any(c in segment for c in ("$", "`")):
                return True
            i = close + 1
            continue
        if ch in "$`*?[":
            return True
        i += 1
    return False


def _invoked_name(piece: str) -> str:
    """Word a piece runs, keeping env/nohup/command prefixes: they look up executables, not functions."""
    text = piece.lstrip("!").strip()
    while text[:1] in ("(", "{"):
        text = text[1:].lstrip()
    header = _FUNCTION_DEF_RE.match(text)
    if header is not None:
        text = text[header.end() :].lstrip().lstrip("({").lstrip()
    while True:
        word, rest = _split_first_word(text)
        # Assignments, redirections and reserved `time` still call the function; exec wrappers do not.
        if (
            word.lower() in _SHELL_BODY_KEYWORDS
            or word == "time"
            or _ENV_ASSIGNMENT_RE.match(word)
            or _REDIRECTION_RE.match(word)
        ):
            text = rest.lstrip()
            continue
        return word


def _behind_keywords(text: str) -> str:
    """Strip compound-statement keywords like then so a function definition behind them is still seen."""
    text = text.lstrip("!").strip().lstrip("({").lstrip()
    while True:
        parts = text.split(maxsplit = 1)
        if not parts or parts[0].lower() not in _SHELL_KEYWORDS:
            return text
        text = parts[1].strip() if len(parts) > 1 else ""


def _leading_shell_keywords(piece: str) -> list[str]:
    """The compound-statement words this piece opens with, in order.

    `_unwrap_shell_group` strips them, so their state is read off the RAW piece first, or a body
    spanning a separator keeps only its first command."""
    text = piece.strip()
    if text.startswith("!"):
        text = text[1:].lstrip()
    text = text.lstrip("({").lstrip()
    # A compound may open inside a definition header line.
    definition = _FUNCTION_DEF_RE.match(text)
    if definition is not None:
        text = text[definition.end() :].lstrip().lstrip("({").lstrip()
    words: list[str] = []
    while True:
        parts = text.split(maxsplit = 1)
        if not parts or parts[0].lower() not in _SHELL_KEYWORDS:
            return words
        words.append(parts[0].lower())
        text = parts[1].strip() if len(parts) > 1 else ""


def _split_chained(line: str) -> list[tuple[str, bool]]:
    """One shell line -> `(command, conditional)` per command. Only the first keeps the `!`.

    `pip uninstall -y x && pip install x==1` is two commands with two actions; read as one, the
    reinstall lands in the uninstall's package list. Scanned rather than split on a pattern, since
    a PEP 508 marker puts a quoted `;` inside one argument and a backslash escapes the next
    character outside single quotes.

    A `||` fallback is flagged conditional rather than dropped: it can still run, and the rules
    that must see every install path have to keep seeing it. The tail ends at an `&&` or a `;`, the
    lists being left-associative, and each group keeps its own, so a command is conditional when
    any level above it is in one. A single `&` or `|` runs both sides and opens no tail, while `>&`
    and `&>` are redirections. An unquoted `#` starting a word ends the scan."""
    out: list[tuple[str, bool]] = []
    buf: list[str] = []
    quote = ""
    # One flag per open group; an inner list cannot clear an outer fallback tail.
    tails = [False]
    # Per open group: does it hold a function body? Survives separators inside the body.
    def_levels = [False]
    # A body is conditional until its function is called later in the line, so keep ownership.
    def_names: list[str | None] = [None]
    owners: list[str | None] = []
    nodef: list[bool] = []
    assumed: list[bool] = []
    # Bash requires definition before call, so one left-to-right pass has the status in hand.
    func_status: dict[str, bool | None] = {}
    instances: dict[str, list[str]] = {}
    definitions = 0
    # Per level: is the last flushed command modelled as succeeding (the group's exit status).
    last_ok: list[bool | None] = [None]
    # Per level: has this and-or list already run pip (`A && B` is unconditional only then).
    list_has_pip = [False]
    # Per level: the operator joining the piece in hand to the list before it.
    prev_ops = [""]
    # Per level: folded status of the list to the left; three-valued, only certain failure counts.
    list_models: list[bool | None] = [None]
    buf_conditional = False
    # True when a `(`/`{` opened a grouping; a `$( )` close is inside a word.
    groupings: list[bool] = []
    # Per level: open case statements, whose arm patterns end in an unbalanced `)`.
    case_depths: list[int] = [0]
    grouping_closed = False
    # A group closed with nothing flushed since: do not fold the text in hand again.
    closed_pending = False
    # A leading `!` belongs to the whole pipeline, so it outlives the first pipe.
    pipe_negations = 0
    in_pipeline = False
    func_parens = False
    # Per level: tail made unconditional only by the pip-succeeds assumption (report, never cut).
    assumed_tail = [False]
    # Operators inside a legacy backtick substitution belong to the inner command.
    in_backtick = False
    i = 0

    def in_sub() -> bool:
        return in_backtick or not all(groupings)

    # `exec` under `|` or `&` runs in a subshell, so the list continues.
    seps: list[str] = []

    def flush(separator: str = "") -> None:
        nonlocal buf, closed_pending
        text = "".join(buf)
        last_ok[-1] = _piece_success_model(text, func_status, not out)
        out.append((text, buf_conditional))
        seps.append(separator)
        owners.append(next((name for name in reversed(def_names) if name), None))
        # Without the definition: calling a function makes its body reachable, not unguarded.
        nodef.append(any(tails))
        assumed.append(any(assumed_tail))
        buf = []
        closed_pending = False

    while i < len(line):
        ch = line[i]
        in_substitution = in_sub()
        if not quote and ch.isalpha() and not (buf and buf[-1].isalnum()):
            # Tracked before dispatch: the substitution branch swallows characters whole.
            keyword = _LEADING_WORD_RE.match(line, i)
            if keyword is not None:
                if keyword.group(0) == "case":
                    case_depths[-1] += 1
                elif keyword.group(0) == "esac" and case_depths[-1]:
                    case_depths[-1] -= 1
        if ch == "\\" and quote != "'" and i + 1 < len(line):
            buf.append(ch)
            buf.append(line[i + 1])
            i += 2
        elif ch == "`" and quote != "'":
            # Backticks expand in double quotes too, so check them before the quote branch.
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
        elif quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            i += 1
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
            i += 1
        elif ch in ")}" and in_substitution and not (ch == ")" and case_depths[-1]):
            grouping_closed = groupings.pop() if groupings else True
            if len(case_depths) > 1:
                case_depths.pop()
            if len(tails) > 1:
                tails.pop()
                if len(assumed_tail) > 1:
                    assumed_tail.pop()
                if len(def_levels) > 1:
                    def_levels.pop()
                    closing = def_names.pop()
                    if closing:
                        # Record the group's status before the pop loses it.
                        func_status[closing.split("#")[0]] = last_ok[-1]
                _close_group(list_has_pip, prev_ops, last_ok, list_models, "".join(buf), not out)
                closed_pending = True
            buf.append(ch)
            i += 1
        elif ch == "#" and (
            i == 0
            or line[i - 1].isspace()
            or line[i - 1] in ";&|"
            or (line[i - 1] in ")}" and grouping_closed)
        ):
            break  # an operator, or a bracket that closed a grouping, ends a word
        elif in_substitution:
            buf.append(ch)  # its separators are its own; the body is split on its own later
            i += 1
        elif line.startswith("||", i):
            # Only an unknown left side opens a `||` tail, and the left side is the whole list.
            left_model = _left_hand_status(
                list_models, prev_ops, "".join(buf), func_status, not out, closed_pending
            )
            left_model = _negated(left_model, pipe_negations)
            if pipe_negations % 2:
                list_models[-1] = left_model
            _fold_pending(
                list_has_pip, prev_ops, "".join(buf), not out, closed_pending, pipe_negations
            )
            pipe_negations, in_pipeline = 0, False
            prev_ops[-1] = "||"
            flush("||")
            tails[-1] = left_model is not False
            buf_conditional = any(tails) or any(def_levels)
            i += 2
        elif line.startswith("&&", i):
            # `A && B` runs B only if A succeeded; B is unconditional only if a pip command is to its left
            # (modelled as succeeding), so `nvidia-smi && pip install ...` stays conditional.
            left_and = _left_hand_status(
                list_models, prev_ops, "".join(buf), func_status, not out, closed_pending
            )
            left_and = _negated(left_and, pipe_negations)
            if pipe_negations % 2:
                list_models[-1] = left_and
            _fold_pending(
                list_has_pip, prev_ops, "".join(buf), not out, closed_pending, pipe_negations
            )
            pipe_negations, in_pipeline = 0, False
            prev_ops[-1] = "&&"
            # Relies on pip-succeeds: fine for reporting an install, never for making anything unreachable.
            assumed_tail[-1] = assumed_tail[-1] or _piece_assumes_pip("".join(buf))
            flush("&&")
            # A certain-success left side reaches the tail too (`true && ...`).
            tails[-1] = not (list_has_pip[-1] or left_and is True)
            buf_conditional = any(tails) or any(def_levels)
            i += 2
        elif (
            ch == ";"
            or (
                ch in "&|"
                # `>&`, `<&`, `&>` and `>|` are redirections, not separators.
                and not (
                    ch == "&" and (line[i - 1 : i] in ("<", ">") or line[i + 1 : i + 2] == ">")
                )
                and not (ch == "|" and line[i - 1 : i] == ">")
            )
        ):
            # A group exits with its list's folded status, not its last lexical command's.
            folded = _left_hand_status(
                list_models, prev_ops, "".join(buf), func_status, not out, closed_pending
            )
            if ch == "|":
                if not in_pipeline:
                    # `a | ! b` is a syntax error, so only the head carries a negation.
                    pipe_negations = _pipeline_negations("".join(buf), not out)
                    in_pipeline = True
            else:
                folded = _negated(folded, pipe_negations)
                list_models[-1] = folded
                pipe_negations, in_pipeline = 0, False
            flush(ch if ch in "&|" else ";")
            last_ok[-1] = folded
            tails[-1] = False
            list_has_pip[-1] = False
            list_models[-1] = None
            assumed_tail[-1] = False
            prev_ops[-1] = ""  # a new and-or list starts here
            buf_conditional = any(tails) or any(def_levels)
            i += 1
        else:
            # `f()` is a function header, not a group.
            if (
                ch == "("
                and _FUNCTION_NAME_RE.fullmatch(_behind_keywords("".join(buf)))
                and line[i + 1 :].lstrip().startswith(")")
            ):
                func_parens = True
            if ch == ")" and func_parens:
                func_parens = False  # the header's own bracket, matching the skip above
            elif ch in "({":
                # `$(`, `<(`, `>(` run commands; `${ }` expands a word and runs nothing.
                groupings.append(
                    not (
                        (ch == "(" and buf and buf[-1] in "$<>")
                        or (ch == "{" and buf and buf[-1] == "$")
                    )
                )
                # An uncalled function body stays conditional through every later command in it.
                tails.append(False)
                assumed_tail.append(False)
                header = _FUNCTION_DEF_RE.fullmatch(_behind_keywords("".join(buf)))
                def_levels.append(ch == "{" and header is not None)
                if ch == "{" and header:
                    # One key per definition: `f(){ a; }; f; f(){ b; }` calls the first body.
                    name = _function_name(header.group(0))
                    definitions += 1
                    key = f"{name}#{definitions}"
                    instances.setdefault(name, []).append(key)
                    def_names.append(key)
                else:
                    def_names.append(None)
                list_has_pip.append(False)
                list_models.append(None)
                prev_ops.append("")
                last_ok.append(None)
                case_depths.append(0)
                if not "".join(buf).strip():
                    buf_conditional = any(tails) or any(
                        def_levels
                    )  # the group opens before the command
            elif ch in ")}" and not (ch == ")" and case_depths[-1]):
                grouping_closed = groupings.pop() if groupings else True
                if len(case_depths) > 1:
                    case_depths.pop()
                if len(tails) > 1:
                    # The command in hand belongs to the closing level; the pop affects only what follows.
                    tails.pop()
                    if len(assumed_tail) > 1:
                        assumed_tail.pop()
                    if len(def_levels) > 1:
                        def_levels.pop()
                        closing = def_names.pop()
                        if closing:
                            func_status[closing.split("#")[0]] = last_ok[-1]
                    _close_group(
                        list_has_pip, prev_ops, last_ok, list_models, "".join(buf), not out
                    )
                    closed_pending = True
            if ch not in ")}":
                grouping_closed = False
            buf.append(ch)
            i += 1
    flush()
    (head, head_conditional), *rest = out
    head_text, head_keyword = _unwrap_shell_group(head)
    # Keep empty pieces until after the zip, or later pairs slide by one.
    commands = [(head_text, head_conditional or head_keyword)]
    # The keyword flag alone; the piece's own flag would double-count a called definition.
    kw_flags = [head_keyword]
    for piece, flag in rest:
        text, keyword = _unwrap_shell_group(piece.strip())
        # Keep the space so `! false` is not read as a command `!false`.
        commands.append(
            (f"!{' ' if text.startswith('!') else ''}{text}" if text else "", flag or keyword)
        )
        kw_flags.append(keyword)
    # `echo $(pip install x)` runs the install, so inner substitutions are commands too.
    ordered: list[tuple[str, bool]] = []
    # An unconditional exec or exit makes every later outer command unreachable.
    handed_over = False
    seps = seps + [""] * (len(out) - len(seps))
    # One flag per open compound: True once its body has started.
    body_levels: list[bool] = []
    # Per open compound: its test's modelled result; a never-true test makes the body unreachable.
    test_models: list[bool | None] = []
    # Per open compound: did every arm so far certainly fail, and was each known (for elif/else).
    arms_failed: list[bool] = []
    arms_known: list[bool] = []
    # Per open compound: opener word, whether the arm is reached, and whether pip-success was assumed.
    openers: list[str] = []
    arm_reached: list[bool] = []
    cond_assumed: list[bool] = []
    # The condition folded with pip's status unknown, to tell whether the assumption decided it.
    cond_models: list[bool | None] = []
    body_entries: dict[str, list[tuple[int, bool]]] = {}
    # Per body, names it invokes unconditionally; reached only once the body is, so transitive.
    body_invokes: dict[str, set[tuple[str, int]]] = {}
    called: set[tuple[str, int]] = set()
    maybe_called: set[tuple[str, int]] = set()
    # Open-compound depth at an unconditional break/continue; loop-local, unlike exit.
    broke_at: int | None = None
    # `return` ends the body, not the shell; a call resolves against the definition in force then.
    returned: set[str] = set()
    def_last_index: dict[str, int] = {}
    # Functions whose body ends the shell; applied when the call is resolved.
    ends_shell: set[str] = set()
    call_at: dict[str, int] = {}
    for index, ((piece, flag), (text, command_flag), separator) in enumerate(
        zip(out, commands, seps)
    ):
        if handed_over:
            break
        keywords = _leading_shell_keywords(piece)
        # A case selector runs before any arm, so a substitution in it is unconditional.
        opens_case = "case" in keywords
        for keyword in keywords:
            if keyword == "case":
                # Everything until esac sits in some arm, so the level is active from the word itself.
                body_levels.append(True)
                test_models.append(None)
                arms_failed.append(False)
                arms_known.append(False)
                openers.append("case")
                arm_reached.append(False)
                cond_assumed.append(False)
                cond_models.append(None)
            elif keyword in _SHELL_TEST_KEYWORDS:
                body_levels.append(False)  # the test itself runs whenever the line does
                test_models.append(None)
                arms_failed.append(True)  # no arm has run yet
                arms_known.append(True)
                openers.append(keyword)
                arm_reached.append(True)
                cond_assumed.append(False)
                cond_models.append(None)
            elif keyword in _SHELL_BODY_KEYWORDS:
                if body_levels:
                    body_levels[-1] = True
                    if keyword in ("then", "do"):
                        model = test_models[-1]
                        if openers[-1] == "until" and model is not None:
                            model = not model
                        if not arm_reached[-1]:
                            model = None
                        elif model is False and cond_assumed[-1]:
                            # False only via the pip-succeeds assumption; `if ! pip install x` can run its body.
                            model = None
                        if openers[-1] in ("if", "until", "while"):
                            arms_known[-1] = (
                                arms_known[-1] and model is not None and not cond_assumed[-1]
                            )
                            arms_failed[-1] = arms_failed[-1] and model is False
                        test_models[-1] = model
                        cond_models[-1] = model
                    elif keyword == "else":
                        # `else` runs exactly when every arm failed.
                        test_models[-1] = (
                            True if arms_failed[-1] else (False if arms_known[-1] else None)
                        )
                        cond_models[-1] = test_models[-1]
                    elif keyword == "elif":
                        # An elif test is reached only when every earlier arm failed.
                        arm_reached[-1] = arms_failed[-1]
                        body_levels[-1] = False
                        openers[-1] = "if"
                        cond_assumed[-1] = False
                        test_models[-1] = True if arms_failed[-1] else None
                        cond_models[-1] = test_models[-1]
                else:
                    # Keep stacks in step, or the matching fi pops an unpushed level (IndexError).
                    body_levels.append(True)
                    test_models.append(None)
                    arms_failed.append(False)
                    arms_known.append(False)
                    openers.append("")
                    arm_reached.append(False)
                    cond_assumed.append(False)
                    cond_models.append(None)
            elif body_levels:
                body_levels.pop()  # fi / done / esac
                test_models.pop()
                arms_failed.pop()
                arms_known.pop()
                openers.pop()
                arm_reached.pop()
                cond_assumed.pop()
                cond_models.pop()
        # Once body starts: if true runs, if false never runs, others may; else inverts false.
        active = [model for level, model in zip(body_levels, test_models) if level]
        if any(model is False for model in active):
            continue  # this branch can never be taken, so nothing in it runs
        if broke_at is not None:
            if len(body_levels) < broke_at:
                broke_at = None  # the loop closed; what follows `done` runs again
            else:
                continue  # still inside the loop the `break` jumped out of
        # A then/else/arm flag means conditional only if the branch is not known to be taken.
        # An elif after certain failures is a test, which runs whenever the statement does.
        reached_test = bool(body_levels) and not body_levels[-1] and arm_reached[-1]
        certain_branch = reached_test or (bool(active) and all(model is True for model in active))
        piece_conditional = (
            flag
            or (command_flag and not certain_branch)
            or any(model is not True for model in active)
        )
        # The case selector shares a piece with the first arm.
        selector = (
            zip(body_levels[:-1], test_models[:-1]) if opens_case else zip(body_levels, test_models)
        )
        sub_conditional = (
            flag or command_flag or any(model is not True for level, model in selector if level)
        )
        for inner in _substitution_bodies(piece):
            for inner_text, inner_flag in _split_chained(f"!{inner}"):
                # A substitution inherits the parent's functions; record the call for the reachability walk.
                if sub_conditional or inner_flag:
                    maybe_called.add((_invoked_name(inner_text), index))
                else:
                    called.add((_invoked_name(inner_text), index))
                ordered.append((inner_text, sub_conditional or inner_flag))
        # `${READY:-$(pip install ...)}` may run, never certainly.
        for inner in _substitution_bodies(piece, conditional = True):
            for inner_text, _ in _split_chained(f"!{inner}"):
                maybe_called.add((_invoked_name(inner_text), index))
                ordered.append((inner_text, True))
        if text:
            # Never-true test: body unreachable, not conditional; fold pieces until then/do.
            if body_levels and not body_levels[-1]:
                model = (
                    _for_list_is_nonempty(text) or None
                    if openers[-1] == "for"
                    else _piece_success_model(text)
                )
                opens_here = bool(keywords) and keywords[0] in _SHELL_TEST_KEYWORDS | {"elif"}
                joiner = seps[index - 1] if index and not opens_here else ""
                test_models[-1] = (
                    model
                    if joiner not in ("&&", "||")
                    else _fold_status(test_models[-1], joiner, model)
                )
                # Only while the pip-success assumption still decides the condition.
                unassumed = None if _piece_assumes_pip(text) else model
                cond_models[-1] = (
                    unassumed
                    if joiner not in ("&&", "||")
                    else _fold_status(cond_models[-1], joiner, unassumed)
                )
                cond_assumed[-1] = cond_models[-1] is not test_models[-1]
            # Only the raw first word calls a function; env/nohup/command look for an executable.
            invoked = _invoked_name(piece)
            # The flag with the definition entered; on a header piece command_flag is the definition.
            header_match = _FUNCTION_DEF_RE.match(piece.lstrip("!").strip())
            header_piece = header_match is not None
            header_span = (
                len(piece) - len(piece.lstrip("!").strip()) + header_match.end()
                if header_match
                else 0
            )
            entered = bool(
                nodef[index]
                or (kw_flags[index] and not certain_branch and not header_piece)
                or any(model is not True for model in active)
            )
            owner = owners[index]
            if owner is not None:
                # Keyed by definition, not name: a call uses the definition in force at that point.
                def_last_index[owner] = index
                if owner in returned:
                    continue  # the body already returned; nothing after it in this function runs
                body_entries.setdefault(owner, []).append((len(ordered), entered))
                if not entered:
                    body_invokes.setdefault(owner, set()).add((invoked, index))
                    if invoked == "return":
                        returned.add(owner)
                    elif (
                        not assumed[index]
                        and separator not in ("|", "&")
                        and _command_ends_shell(
                            # Strip the header to see the terminator; raw body, since unwrapping strips exec.
                            piece[header_span:] if header_piece else piece
                        )
                    ):
                        ends_shell.add(owner)
            elif not piece_conditional:
                called.add((invoked, index))
                if separator not in ("|", "&"):
                    # `f | cat` runs f in a subshell, so its terminator does not end the parent.
                    call_at.setdefault(invoked, len(ordered))
            ordered.append((text, piece_conditional))
            # Use the raw piece: unwrapping strips exec. An unreached exec hands nothing over.
            handed_over = (
                not piece_conditional
                and not assumed[index]  # only certainly-reached terminators cut the list
                and separator not in ("|", "&")  # a subshell; the parent shell carries on
                and _command_ends_shell(piece)
            )
            if (
                not piece_conditional
                and body_levels
                and _split_first_word(_strip_exec_prefixes(text.lstrip("!").strip())[0].strip())[0]
                in ("break", "continue")
            ):
                # break leaves the innermost loop, not the enclosing if; outside a loop bash ignores it.
                loop = [n for n, word in enumerate(openers) if word in ("while", "until", "for")]
                if loop:
                    # `break n` leaves n enclosing loops; a count past the nesting leaves all.
                    _, _, level = (
                        _strip_exec_prefixes(text.lstrip("!").strip())[0].strip().partition(" ")
                    )
                    depth = int(level.strip()) if level.strip().isdigit() else 1
                    broke_at = loop[max(len(loop) - depth, 0)] + 1

    # A body is conditional until called; walk calls to a fixpoint, reaching only prior defs.
    def _definition_in_force(name: str, at: int) -> str | None:
        """The definition of `name` complete before position `at`, or None."""
        best = None
        for key in instances.get(name, ()):
            end = def_last_index.get(key)
            if end is not None and end < at and (best is None or end > def_last_index[best]):
                best = key
        return best

    reached: set[str] = set()
    pending_calls = [
        key for name, at in called if (key := _definition_in_force(name, at)) is not None
    ]
    reached.update(pending_calls)
    while pending_calls:
        for callee, at in body_invokes.get(pending_calls.pop(), ()):
            key = _definition_in_force(callee, at)
            if key is not None and key not in reached:
                reached.add(key)
                pending_calls.append(key)
    # A maybe-call (inside ${X:-$(f)}) reaches the body without making it certain.
    soft = {
        key
        for name, at in maybe_called
        if (key := _definition_in_force(name, at)) is not None and key not in reached
    }
    soft_pending = list(soft)
    reached |= soft
    while soft_pending:
        for callee, at in body_invokes.get(soft_pending.pop(), ()):
            key = _definition_in_force(callee, at)
            if key is not None and key not in reached:
                reached.add(key)
                soft.add(key)
                soft_pending.append(key)
    # An uncalled body is unreachable, not conditional.
    unreached: set[int] = set()
    for name, entries in body_entries.items():
        for position, entered in entries:
            if name in soft:
                ordered[position] = (ordered[position][0], True)
            elif name in reached:
                ordered[position] = (ordered[position][0], entered)
            else:
                unreached.add(position)
    cut = min(
        (
            call_at[key.split("#")[0]]
            for key in reached & ends_shell
            if key.split("#")[0] in call_at
        ),
        default = None,
    )
    if cut is not None:
        del ordered[cut + 1 :]
        unreached = {position for position in unreached if position <= cut}
    if unreached:
        return [entry for n, entry in enumerate(ordered) if n not in unreached]
    return ordered


def unconditional_pip_invocations(install_cell: str) -> Iterator[PipInvocation]:
    """The commands that certainly run.

    Anything asking what the cell leaves installed wants this one. `iter_pip_invocations` yields
    the `||` fallbacks too, for the rules that must see every path a notebook could take."""
    for inv in iter_pip_invocations(install_cell):
        if not inv.conditional:
            yield inv


def iter_pip_invocations(install_cell: str) -> Iterator[PipInvocation]:
    for line_no, line in _glue_line_continuations(install_cell):
        for command, conditional in _split_chained(line):
            inv = parse_pip_line(command, line_no)
            if inv is not None:
                inv.conditional = conditional
                yield inv


SPEC_RE = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)(?:\[[^\]]*\])?(?P<rest>.*)$")
OP_VERSION_RE = re.compile(r"(==|>=|<=|!=|~=|>|<)\s*([0-9][^,;\s]*)")


@dataclasses.dataclass
class SpecParts:
    name: str
    pins: list[tuple[str, str]]  # list of (op, version)
    raw: str


def parse_spec(spec: str) -> SpecParts | None:
    spec = spec.strip().strip('"').strip("'")
    if not spec or spec.startswith("-") or "://" in spec:
        return None
    m = SPEC_RE.match(spec)
    if not m:
        return None
    name = m.group("name").lower()
    rest = m.group("rest")
    pins = OP_VERSION_RE.findall(rest)
    return SpecParts(name = name, pins = pins, raw = spec)


def _canonical_project(name: str) -> str:
    """PEP 503 name normalization: any run of `-`, `_` or `.` is one `-`, lowercased.

    `huggingface.hub`, `huggingface_hub` and `huggingface-hub` are one project to pip, and the
    snapshot is keyed the last way, so folding only `_` judged a version the cell had removed."""
    return re.sub(r"[-_.]+", "-", name).lower()


def explicit_pin(spec: SpecParts) -> str | None:
    for op, ver in spec.pins:
        if op == "==":
            return ver
    return None


# ----- PyPI metadata cache ----- #
def pypi_metadata(name: str, version: str) -> dict[str, Any] | None:
    PYPI_CACHE_DIR.mkdir(parents = True, exist_ok = True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{name.lower()}__{version}")
    path = PYPI_CACHE_DIR / f"{safe}.json"
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout = 10) as r:
            data = json.loads(r.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None
    _atomic_write_bytes(path, json.dumps(data).encode("utf-8"))
    return data


def transitive_constraint(name: str, version: str, target: str) -> tuple[str | None, list[str]]:
    """Return (raw_specifier_string_or_None, list_of_(op,version) tuples) for the constraint that `name==version` places on `target`."""
    md = pypi_metadata(name, version)
    if not md:
        return None, []
    info = md.get("info", {}) or {}
    requires = info.get("requires_dist") or []
    target_l = target.lower()
    for req in requires:
        head = req.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9._-]+)\s*\(?([^)]*)?\)?\s*$", head)
        if not m:
            continue
        if m.group(1).lower() != target_l:
            continue
        spec = (m.group(2) or "").strip()
        return spec, OP_VERSION_RE.findall(spec)
    return None, []


def constraint_satisfied(version: str, ops: list[tuple[str, str]]) -> bool:
    if not ops:
        return True
    for op, v in ops:
        c = cmp_versions(version, v)
        if op == "==":
            if c != 0:
                return False
        elif op == ">=":
            if c < 0:
                return False
        elif op == "<=":
            if c > 0:
                return False
        elif op == ">":
            if c <= 0:
                return False
        elif op == "<":
            if c >= 0:
                return False
        elif op == "!=":
            if c == 0:
                return False
    return True


# ----- Resolved set ----- #
def resolved_set(install_cell: str, colab: dict[str, str]) -> dict[str, str]:
    """Merge install-cell constraints with Colab pip-freeze (cell wins). Resolution order per package: (1) exact `==V` pin, (2) upper-bound `<=V` (pip picks the highest allowed = V), (3) Colab fallback. Lower-bound `>=V` is intentionally NOT reflected (it does not lower an already-higher Colab version); R-INST-003 models that via `_install_cell_lower_bound`."""
    out = dict(colab)
    pinned: set[str] = set()
    upper_bounds: dict[str, str] = {}
    environment = _marker_environment(colab)
    covered_by_string = _string_literal_lines(install_cell)
    foreign_lines = _foreign_body_lines(install_cell)
    source_lines = install_cell.splitlines()
    for inv in unconditional_pip_invocations(install_cell):
        if inv.line_no in foreign_lines:
            continue  # inside a file or shell magic body; nothing here executed it
        if inv.line_no in covered_by_string and not source_lines[
            inv.line_no - 1
        ].lstrip().startswith(("!", "%")):
            continue  # the "command" sits inside a Python string; nothing executed it
        if _is_dry_run(inv):
            continue
        if inv.action == "uninstall":
            # Uninstall removes the package and its accumulated bound, or a reinstall inherits it.
            for raw in inv.packages:
                sp = parse_spec(raw)
                if sp is None:
                    continue
                # PEP 503: pop both the written and canonical spellings.
                for key in {sp.name, _canonical_project(sp.name)}:
                    out.pop(key, None)
                    pinned.discard(key)
                    upper_bounds.pop(key, None)
            continue
        for raw in inv.packages:
            sp = parse_spec(raw)
            if sp is None or not _requirement_applies(raw, environment):
                continue
            for op, ver in sp.pins:
                if op == "==":
                    out[sp.name] = ver
                    pinned.add(sp.name)
                elif op == "<=" and sp.name not in pinned:
                    if sp.name not in upper_bounds or cmp_versions(ver, upper_bounds[sp.name]) < 0:
                        upper_bounds[sp.name] = ver
    for name, ub in upper_bounds.items():
        if name in pinned:
            continue
        existing = out.get(name)
        if existing is None or cmp_versions(existing, ub) > 0:
            out[name] = ub
    return out


# ----- Rules ----- #
# Case-insensitive: pip normalises `Git+https://`.
_GIT_SOURCE_RE = re.compile(r"""git\+[^\s'"]+""", re.IGNORECASE)


def _git_source_repository(source: str) -> str:
    return _split_git_source(source)[0]


def _split_git_source(source: str) -> tuple[str, str]:
    """`git+https://user@github.com/Org/Repo.git@ref` -> `(github.com/org/repo, ref)`.

    Matched as a path, not a substring: an arbitrary repository can carry
    `github.com/unslothai/unsloth` inside its own path, which a substring test reads as permission."""
    # Quotes and brackets are shell syntax, never part of a repository path.
    source = source.strip().rstrip(")}`\"'")
    remainder = source.split("+", 1)[1] if "+" in source else source
    remainder = remainder.split("://", 1)[-1]
    host, _, path = remainder.partition("/")
    host = host.rsplit("@", 1)[-1]  # drop any credentials
    path = path.split("#", 1)[0].split("?", 1)[0]
    # The last `@` is the revision delimiter, so `repo@fake/../../x@main` cannot pass.
    path, _, revision = path.rpartition("@") if "@" in path else (path, "", "")
    path = path.rstrip("/")
    # Case-insensitive `.git` strip, since host and path are lowered below.
    if path.lower().endswith(".git"):
        path = path[: -len(".git")]
    # Resolve `.` and `..` as a URL client does, or traversal reads as an allowlisted prefix.
    segments: list[str] = []
    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    return "/".join([host.lower(), *(segment.lower() for segment in segments)]), revision


# Immutable revisions: a full commit SHA or a `vX.Y.Z` release tag. Branches stay volatile.
_PINNED_REVISION_RE = re.compile(r"[0-9a-f]{40}|v\d+\.\d+\.\d+")


def _git_source_is_allowed(source: str) -> bool:
    """Exact host/org/repo match; pip's subdirectory lives in the URL fragment, so no prefix."""
    repository, revision = _split_git_source(source)
    if _PINNED_REVISION_RE.fullmatch(revision):
        return True
    return any(repository == allowed.lower() for allowed in GIT_PLUS_ALLOWLIST)


def rule_inst_001_git_plus(install_cell: str, file: str, cell_idx: int) -> list[Finding]:
    """Every pip command on the line, conditional ones included.

    The question is whether the cell can reach a `git+` source at all, so a fallback, a `(...)`
    group and an `if ...; then` body all count, which `unconditional_pip_invocations` would drop.
    The command still has to be pip: a `git+` in an `echo` installs nothing.

    Each source is read twice, from the command text and from the arguments shlex made of it:
    `"git+"https://...` is one argument to pip and two words to a text scan."""
    findings: list[Finding] = []
    for line_no, line in _glue_line_continuations(install_cell):
        sources: list[str] = []
        for command, _ in _split_chained(line):
            inv = parse_pip_line(command, line_no)
            if inv is None:
                continue
            sources += _GIT_SOURCE_RE.findall(command)
            sources += [arg for arg in inv.packages if arg.lower().startswith("git+")]
        # Per source, not per line: one allowlisted repo must not clear a prohibited one.
        if not sources or all(_git_source_is_allowed(source) for source in sources):
            continue
        findings.append(
            Finding(
                rule = "R-INST-001",
                file = file,
                cell = cell_idx,
                line = line_no,
                severity = "error",
                message = "install line uses `git+` (volatile, not pinned to a release)",
                hint = f"replace with a `pip install foo==X.Y.Z` from PyPI or pin a commit SHA or vX.Y.Z tag; allow-list is {GIT_PLUS_ALLOWLIST}",
            )
        )
    return findings


def _removed_by_cell(
    install_cell: str,
    name: str,
    environment: dict[str, str] | None = None,
) -> bool:
    """Did this cell uninstall `name`, rather than simply never mention it?

    `resolved_set` drops an uninstalled package and the rules read that as "no resolution data, say
    nothing", but removing what a `--no-deps` install needs is the state they exist to catch."""
    wanted = _canonical_project(name)
    removed = False
    foreign_lines = _foreign_body_lines(install_cell)
    for inv in unconditional_pip_invocations(install_cell):
        if inv.line_no in foreign_lines:
            continue  # inside a file or shell magic body; nothing here executed it
        for raw in inv.packages:
            sp = parse_spec(raw)
            if sp is None or _canonical_project(sp.name) != wanted:
                continue
            if _is_dry_run(inv):
                continue  # `--dry-run` reports what pip WOULD do and changes nothing
            if inv.action == "install" and not _requirement_applies(raw, environment):
                continue  # pip skips a requirement its marker excludes, so nothing is put back
            # Replayed in order: `pip uninstall x; pip install x` leaves x installed.
            removed = inv.action == "uninstall"
    return removed


def rule_inst_002_no_deps_transitive(
    install_cell: str, colab: dict[str, str], file: str, cell_idx: int
) -> list[Finding]:
    findings: list[Finding] = []
    res = resolved_set(install_cell, colab)
    environment = _marker_environment(colab)
    for inv in unconditional_pip_invocations(install_cell):
        if "--no-deps" not in inv.flags:
            continue
        for raw in inv.packages:
            sp = parse_spec(raw)
            if sp is None or not _requirement_applies(raw, environment):
                continue
            v = explicit_pin(sp)
            if v is None:
                continue
            for target in (
                "tokenizers",
                "torchao",
                "accelerate",
                "datasets",
                "huggingface-hub",
                "huggingface_hub",
            ):
                spec_str, ops = transitive_constraint(sp.name, v, target)
                if not ops:
                    continue
                resolved_target = res.get(target.replace("_", "-"), res.get(target))
                if resolved_target is None:
                    if not _removed_by_cell(install_cell, target, environment):
                        continue
                    findings.append(
                        Finding(
                            rule = "R-INST-002",
                            file = file,
                            cell = cell_idx,
                            line = inv.line_no,
                            severity = "error",
                            message = f"`--no-deps {sp.name}=={v}` requires `{target}` {spec_str}, and this cell uninstalls it",
                            hint = f"drop the `pip uninstall {target}` or reinstall it inside {sp.name}'s window",
                        )
                    )
                    continue
                if not constraint_satisfied(resolved_target, ops):
                    findings.append(
                        Finding(
                            rule = "R-INST-002",
                            file = file,
                            cell = cell_idx,
                            line = inv.line_no,
                            severity = "error",
                            message = f"`--no-deps {sp.name}=={v}` leaves transitive `{target}` unpinned: resolved {resolved_target} violates {sp.name}'s requirement {spec_str!r}",
                            hint = f'add `"{target}>={ops[0][1]},<={ops[-1][1]}"` (or the exact window from the metadata) to the same install line',
                        )
                    )
    return findings


_CELL_BOUNDARY = "# __notebook_cell_boundary__"

_NON_EXECUTED_CELL_MAGICS = frozenset(
    {
        "writefile",
        "file",
        "html",
        "javascript",
        "js",
        "svg",
        "latex",
        "ruby",
        "perl",
        "cython",
    }
)

_SHELL_CELL_MAGICS = frozenset({"bash", "sh"})

_NON_PYTHON_CELL_MAGICS = _NON_EXECUTED_CELL_MAGICS | _SHELL_CELL_MAGICS | frozenset({"script"})


def _is_non_shell_magic(line: str) -> bool:
    magic = re.match(r"%%\s*([A-Za-z_][\w-]*)(.*)", line.lstrip())
    if not magic:
        return False
    name = magic.group(1).lower()
    if name in _NON_EXECUTED_CELL_MAGICS:
        return True
    if name == "script":
        tokens = [tok for tok in magic.group(2).split() if not tok.startswith("-")]
        while tokens:
            head = tokens[0]
            if head.rsplit("/", 1)[-1] == "env" or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", head):
                tokens = tokens[1:]
            else:
                break
        exe = tokens[0].rsplit("/", 1)[-1].lower() if tokens else ""
        return exe not in _SHELL_CELL_MAGICS
    return False


def _foreign_body_lines(install_cell: str) -> set[int]:
    """Lines inside a non-shell cell magic body, where a `pip install` is file or markup
    content a later script may run, not a command this notebook executes."""
    lines = install_cell.splitlines()
    has_boundary = any(line.strip() == _CELL_BOUNDARY for line in lines)
    covered: set[int] = set()
    foreign_body = False
    for line_no, line in enumerate(lines, start = 1):
        if line.strip() == _CELL_BOUNDARY:
            foreign_body = False
            continue
        if foreign_body:
            if not has_boundary and line.lstrip().startswith(("!", "%")):
                foreign_body = False  # a later cell starts (boundary-less merges only)
            else:
                covered.add(line_no)
                continue
        if _is_non_shell_magic(line):
            foreign_body = True
    return covered


def _python_stream(install_cell: str) -> list[str]:
    """The install cell read as Python: shell and magic lines become `pass` at their indent."""
    lines = install_cell.splitlines()
    has_boundary = any(line.strip() == _CELL_BOUNDARY for line in lines)
    python, continued, foreign_body = [], False, False
    for line in lines:
        if line.strip() == _CELL_BOUNDARY:
            foreign_body = False
            python.append(line)
            continue
        if foreign_body:
            if not has_boundary and line.lstrip().startswith(("!", "%")):
                foreign_body = False  # a later cell starts (boundary-less merges only)
            else:
                python.append("")  # file or shell content, never executed as Python
                continue
        # Shell and magic lines become `pass` at their indent; their continuations disappear.
        if continued:
            python.append("")
        elif line.lstrip().startswith(("!", "%")):
            python.append(line[: len(line) - len(line.lstrip())] + "pass")
            magic = re.match(r"%%\s*([A-Za-z_][\w-]*)", line.lstrip())
            if magic and magic.group(1).lower() in _NON_PYTHON_CELL_MAGICS:
                foreign_body = True
        else:
            python.append(line)
            continue
        continued = line.rstrip().endswith("\\")
    return python


def _constant_truthiness(node) -> bool | None:
    """True/False for a literal test (`False`, `0`, `not True`), or None when not literal."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _constant_truthiness(node.operand)
        return None if inner is None else not inner
    return None


@functools.lru_cache(maxsize = 64)
def _install_tree(install_cell: str):
    return _parse_python_stream(_python_stream(install_cell))


def _dead_code_lines(install_cell: str) -> set[int]:
    """Lines in a branch Python always skips (`if False:` body, `if True:` orelse,
    `while False:` body).

    A name bound to a literal earlier in the same block (`upgrade = False`, then
    `if upgrade:`) is as settled as the literal itself, so it marks the same lines dead.
    The sanitized parse keeps this working when a later non-Python cell would otherwise
    fail the whole-stream parse."""
    tree = _install_tree(install_cell)
    if tree is None:
        return set()
    dead: set[int] = set()
    try_types = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

    def mark(stmts: list) -> None:
        for stmt in stmts:
            dead.update(range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1))

    def truth(test, env: dict[str, bool]) -> bool | None:
        settled = _constant_truthiness(test)
        if settled is not None:
            return settled
        if isinstance(test, ast.Name):
            return env.get(test.id)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = truth(test.operand, env)
            return None if inner is None else not inner
        return None

    def literal_of(stmt) -> tuple[str, bool | None] | None:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name, value = stmt.targets[0].id, stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            name, value = stmt.target.id, stmt.value
        else:
            return None
        return name, bool(value.value) if isinstance(value, ast.Constant) else None

    def invalidate(node, env: dict[str, bool]) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                env.pop(sub.id, None)

    def visit_block(stmts: list, env: dict[str, bool]) -> None:
        for stmt in stmts:
            visit_stmt(stmt, env)

    def visit_stmt(stmt, env: dict[str, bool]) -> None:
        bound = literal_of(stmt)
        if bound is not None:
            name, settled = bound
            if settled is None:
                env.pop(name, None)
            else:
                env[name] = settled
            return
        if isinstance(stmt, ast.AugAssign):
            invalidate(stmt.target, env)  # `legacy |= True` rewrites the cached value
            return
        if isinstance(stmt, (ast.Assign, ast.Delete)):
            for target in stmt.targets:  # unpacking writes settle nothing here
                invalidate(target, env)
            return
        if isinstance(stmt, ast.If):
            invalidate(stmt.test, env)
            settled = truth(stmt.test, env)
            if settled is True:
                mark(stmt.orelse)
                visit_block(stmt.body, env)  # guaranteed to run, so its writes stand
            elif settled is False:
                mark(stmt.body)
                visit_block(stmt.orelse, env)
            else:
                body_env = dict(env)
                else_env = dict(env)
                visit_block(stmt.body, body_env)
                visit_block(stmt.orelse, else_env)
                env.clear()
                for name, value in body_env.items():
                    if name in else_env and else_env[name] == value:
                        env[name] = value
            return
        if isinstance(stmt, ast.While):
            invalidate(stmt.test, env)
            settled = truth(stmt.test, env)
            if settled is False:
                mark(stmt.body)
            else:
                visit_block(stmt.body, dict(env))
                for sub in stmt.body:
                    invalidate(sub, env)
            if settled is not True:
                # `while True:` orelse runs on break-out paths too, so it is never dead.
                visit_block(stmt.orelse, dict(env))
                for sub in stmt.orelse:
                    invalidate(sub, env)
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            invalidate(stmt.target, env)  # the loop variable holds the last item, if any ran
            visit_block(stmt.body, dict(env))
            for sub in stmt.body:
                # A write in the body may run, so no cached value for it survives the loop.
                invalidate(sub, env)
            visit_block(stmt.orelse, dict(env))
            for sub in stmt.orelse:
                invalidate(sub, env)
            return
        if isinstance(stmt, try_types):
            body_env = dict(env)
            visit_block(stmt.body, body_env)
            for sub in stmt.body:
                invalidate(sub, env)
            for handler in stmt.handlers:
                visit_block(handler.body, dict(env))
                for sub in handler.body:
                    invalidate(sub, env)
            visit_block(stmt.orelse, body_env)
            for sub in stmt.orelse:
                invalidate(sub, env)
            visit_block(stmt.finalbody, env)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit_block(stmt.body, {})
            return
        if isinstance(stmt, ast.ClassDef):
            visit_block(stmt.body, dict(env))
            return
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                env.pop(alias.asname or alias.name.split(".", 1)[0], None)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                visit_stmt(child, dict(env))
            elif isinstance(child, ast.ExceptHandler):
                visit_block(child.body, dict(env))
            elif type(child).__name__ == "match_case":
                visit_block(child.body, dict(env))
        invalidate(stmt, env)

    visit_block(tree.body, {})
    return dead


def _string_literal_lines(install_cell: str) -> set[int]:
    """Lines covered by a Python string literal, where `; pip install ...` is text, not a command.

    The sanitized parse blanks only the lines it cannot read, so a later non-Python
    cell keeps the spans of readable Python cells instead of dropping the whole set."""
    tree = _install_tree(install_cell)
    if tree is None:
        return set()
    covered: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            covered.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return covered


def _parse_python_stream(python_lines: list[str]):
    """Parse the Python stream, blanking offending non-Python lines to `pass` in place.

    Replacing only the line the parser rejects keeps every later line (and its line
    number) reachable, unlike truncating the stream at the first bad cell.
    """
    lines = list(python_lines)
    for _attempt in range(len(lines) + 1):
        try:
            return ast.parse("\n".join(lines))
        except SyntaxError as exc:
            if exc.lineno is None or not 1 <= exc.lineno <= len(lines):
                return None
            index = exc.lineno - 1
            indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
            if lines[index].strip() == "pass":
                return None
            lines[index] = indent + "pass"
    return None


def _is_lazy_function(node) -> bool:
    """A generator or coroutine body runs nothing on a bare call: creation only."""
    if isinstance(node, ast.AsyncFunctionDef):
        return True
    stack = list(node.body)
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue  # a nested body's yields belong to that body, not this one
        stack.extend(ast.iter_child_nodes(child))
    return False


def _execution_order_by_line(
    install_cell: str, lines: list[int]
) -> dict[int, list[tuple[int, ...]] | None]:
    """Every execution-order path each pip line runs at, or None when it never runs.

    A module-level line runs at its own line. A line inside a helper body runs once per
    call-site path that reaches it (module call, then each inner call), so replaying
    invocations in lexicographic path order matches runtime order; a helper whose only
    calls are dead or absent never runs its installs at all. Unparseable cells keep
    source order.
    """
    tree = _install_tree(install_cell)
    if tree is None:
        return {line: [(line,)] for line in lines}
    dead_lines = _dead_code_lines(install_cell)

    def call_sites(stmts: list) -> list[tuple[str, int]]:
        sites: list[tuple[str, int]] = []

        def visit(node) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.lineno not in dead_lines
            ):
                sites.append((node.func.id, node.lineno))
            for child in ast.iter_child_nodes(node):
                visit(child)

        for stmt in stmts:
            visit(stmt)
        return sites

    functions = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    by_name: dict[str, list] = {}
    for node in functions:
        by_name.setdefault(node.name, []).append(node)
    # A name defined twice reaches only the definition in force at each call, which a
    # name-only lookup cannot tell apart, and a generator or coroutine body runs nothing
    # on a bare call, so installs in either sort of body credit nothing here.
    ambiguous = {name for name, defs in by_name.items() if len(defs) > 1}
    ambiguous.update(node.name for node in functions if _is_lazy_function(node))
    paths_by_name: dict[str, list[tuple[int, ...]]] = {}
    work: list[tuple[str, tuple[int, ...], tuple[str, ...]]] = []
    for name, line in call_sites(tree.body):
        if name in ambiguous:
            continue
        path = (line,)
        paths_by_name.setdefault(name, []).append(path)
        work.append((name, path, (name,)))
    sites_by_id = {id(node): call_sites(node.body) for node in functions}
    index = 0
    while index < len(work) and index < 500:
        name, path, chain = work[index]
        index += 1
        for node in by_name.get(name, []):
            for callee, line in sites_by_id[id(node)]:
                if callee in chain or callee in ambiguous:
                    continue
                next_path = path + (line,)
                known = paths_by_name.setdefault(callee, [])
                if next_path in known:
                    continue
                known.append(next_path)
                work.append((callee, next_path, chain + (callee,)))
    orders: dict[int, list[tuple[int, ...]] | None] = {}
    for line in lines:
        enclosing = None
        for node in functions:
            if node.lineno <= line <= (node.end_lineno or node.lineno) and (
                enclosing is None
                or (node.end_lineno or node.lineno) - node.lineno
                < (enclosing.end_lineno or enclosing.lineno) - enclosing.lineno
            ):
                enclosing = node
        if enclosing is None:
            orders[line] = [(line,)]
        elif enclosing.name in paths_by_name:
            orders[line] = [path + (line,) for path in paths_by_name[enclosing.name]]
        else:
            orders[line] = None
    return orders


def _guard_data(install_cell: str) -> tuple[dict[int, frozenset], set[int]]:
    """Branch guards by line plus the If node ids they use, from one shared parse.

    The ids are only meaningful against this parse's nodes, so a caller comparing
    guards against If suites must take both halves from here."""
    tree = _install_tree(install_cell)
    if tree is None:
        return {}, set()
    if_ids = {id(node) for node in ast.walk(tree) if isinstance(node, ast.If)}
    try_types = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
    guards_by_line: dict[int, frozenset] = {}

    def visit(node, guards: frozenset) -> None:
        lineno = getattr(node, "lineno", None)
        if lineno is not None:
            guards_by_line.setdefault(lineno, guards)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                visit(stmt, frozenset())  # guards inside a helper are relative to its body
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.If):
            visit(node.test, guards)
            for stmt in node.body:
                visit(stmt, guards | {(id(node), "body")})
            for stmt in node.orelse:
                visit(stmt, guards | {(id(node), "orelse")})
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            visit(node.target, guards)
            visit(node.iter, guards)
            for stmt in node.body:
                visit(stmt, guards | {(id(node), "body")})
            for stmt in node.orelse:
                visit(stmt, guards | {(id(node), "orelse")})
        elif isinstance(node, ast.While):
            visit(node.test, guards)
            for stmt in node.body:
                visit(stmt, guards | {(id(node), "body")})
            for stmt in node.orelse:
                visit(stmt, guards | {(id(node), "orelse")})
        elif isinstance(node, try_types):
            for stmt in node.body:
                visit(stmt, guards | {(id(node), "body")})
            for handler in node.handlers:
                visit(handler, guards | {(id(handler), "handler")})
            for stmt in node.orelse:
                visit(stmt, guards | {(id(node), "orelse")})
            for stmt in node.finalbody:
                visit(stmt, guards | {(id(node), "final")})
        elif isinstance(node, ast.Match):
            visit(node.subject, guards)
            for case in node.cases:
                visit(case, guards | {(id(case), "case")})
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, guards)

    for stmt in tree.body:
        visit(stmt, frozenset())
    return guards_by_line, if_ids


def _install_cell_lower_bound(
    install_cell: str,
    target: str,
    environment: dict[str, str] | None = None,
) -> str | None:
    """Return the highest lower bound any install line places on `target` (treating `==V` as both bounds), or None. Used by R-INST-003 so a `torchao>=0.16.0` line satisfies the floor without a `==` pin."""
    best: str | None = None
    covered_by_string = _string_literal_lines(install_cell)
    foreign_lines = _foreign_body_lines(install_cell)
    dead_lines = _dead_code_lines(install_cell)
    source_lines = install_cell.splitlines()
    invocations = list(unconditional_pip_invocations(install_cell))
    orders = _execution_order_by_line(install_cell, [inv.line_no for inv in invocations])
    sequenced = []
    for inv in invocations:
        paths = orders.get(inv.line_no, [(inv.line_no,)])
        if paths is None:
            continue  # inside a helper nothing calls, so this install never runs
        for path in paths:
            sequenced.append((path, inv.line_no, inv))
    sequenced.sort(key = lambda item: (item[0], item[1]))
    guard_map, if_ids = _guard_data(install_cell)

    def _entry_guard(path: tuple[int, ...], line: int) -> frozenset:
        guards: set = set()
        for call_line in path[:-1]:
            guards |= guard_map.get(call_line, frozenset())
        guards |= guard_map.get(line, frozenset())
        return frozenset(guards)

    def _guards_conflict(first: frozenset, second: frozenset) -> bool:
        # Only an If's two suites are alternatives. A Try body and its finally suite, or a
        # loop body and its else suite, run in sequence, so their installs replay in order.
        return any(
            node_id == other_id
            and node_id in if_ids
            and {branch, other_branch} == {"body", "orelse"}
            for node_id, branch in first
            for other_id, other_branch in second
        )

    def _independent_guards(first: frozenset, second: frozenset) -> bool:
        first_ids = {node_id for node_id, _branch in first if node_id in if_ids}
        second_ids = {node_id for node_id, _branch in second if node_id in if_ids}
        return bool(first_ids and second_ids and first_ids.isdisjoint(second_ids))

    def _closes_nested_guard(first: frozenset, second: frozenset) -> bool:
        first_map = {node_id: branch for node_id, branch in first if node_id in if_ids}
        second_map = {node_id: branch for node_id, branch in second if node_id in if_ids}
        return bool(
            second_map
            and len(second_map) < len(first_map)
            and all(first_map.get(node_id) == branch for node_id, branch in second_map.items())
        )

    # Invocations in mutually exclusive branches are alternative outcomes of one
    # decision, not sequential installs: replay each branch from the same base and
    # merge its outcomes instead of letting the last suite overwrite the first.
    branch_base: str | None = None
    branch_outcomes: list[str | None] = []
    branch_guard: frozenset | None = None
    group_active = False
    for _order, _line, inv in sequenced:
        if inv.line_no in foreign_lines:
            continue  # inside a file or shell magic body; nothing here executed it
        if inv.line_no in dead_lines:
            continue  # Python always skips this branch, so the install never executes
        if inv.line_no in covered_by_string and not source_lines[
            inv.line_no - 1
        ].lstrip().startswith(("!", "%")):
            continue  # the "command" sits inside a Python string; nothing executed it
        if _is_dry_run(inv):
            continue  # pip makes no environment changes, so it places no floor on anything
        entry_guard = _entry_guard(_order, inv.line_no)
        if group_active:
            if not entry_guard:
                outcomes = branch_outcomes + [best]
                best = (
                    None
                    if any(outcome is None for outcome in outcomes)
                    else min(outcomes, key = functools.cmp_to_key(cmp_versions))
                )
                group_active = False
                branch_outcomes = []
                branch_guard = None
                branch_base = None
            elif _guards_conflict(branch_guard or frozenset(), entry_guard):
                branch_outcomes.append(best)
                best = branch_base
                branch_guard = entry_guard
            elif _independent_guards(branch_guard or frozenset(), entry_guard):
                # A second, unrelated decision supersedes the first one's outcomes:
                # merge and close that group before replaying this invocation's branch.
                outcomes = branch_outcomes + [best]
                best = (
                    None
                    if any(outcome is None for outcome in outcomes)
                    else min(outcomes, key = functools.cmp_to_key(cmp_versions))
                )
                branch_base = best
                branch_outcomes = []
                branch_guard = entry_guard
            elif _closes_nested_guard(branch_guard or frozenset(), entry_guard):
                # Leaving an inner decision for the shared suffix after it: merge the
                # inner outcomes first, so the suffix supersedes them on this path.
                # The outer decision's base stays in place: entering its other branch
                # still restores the installation the outer decision started from.
                outcomes = branch_outcomes + [best]
                best = (
                    None
                    if any(outcome is None for outcome in outcomes)
                    else min(outcomes, key = functools.cmp_to_key(cmp_versions))
                )
                branch_outcomes = []
                branch_guard = entry_guard
            else:
                branch_guard = entry_guard
        elif entry_guard:
            group_active = True
            branch_base = best
            branch_outcomes = []
            branch_guard = entry_guard
        if inv.action == "uninstall":
            # The cell removed it, so no earlier line still floors it. An interpolation that
            # resolves to the target removes it just the same, quoted or (when the value is a
            # clean single argument) unquoted.
            removes = False
            for raw in inv.packages:
                if (sp := parse_spec(raw)) is not None and sp.name == target:
                    removes = True
                variable = re.fullmatch(r"\{\s*([A-Za-z_]\w*)\s*\}?", raw.strip())
                if variable is not None:
                    quoted = _placeholder_is_quoted(inv.raw, variable.group(1))
                    literals = _interpolated_literals(
                        install_cell,
                        variable.group(1),
                        inv.line_no,
                        at_line = _order[0] if len(_order) > 1 else None,
                    )
                    if literals and any(
                        (named := parse_spec(literal)) is not None
                        and named.name == target
                        and (quoted or not any(char in literal for char in "<>&|;$`'\" \t\n(){}"))
                        for literal in literals
                    ):
                        removes = True
            if removes:
                best = None
            continue
        # One invocation is one resolution, so its packages are aggregated before any of them
        # replaces an earlier line: an unreadable argument beside an explicit target spec in the
        # same command cannot supersede that spec, and a bounded range floors at its own lower
        # bound when its cap excludes whatever an earlier line installed.
        floors: list[str] = []
        exacts: list[str] = []
        caps: list[tuple[str, bool]] = []
        unknown = False
        inv_best = best
        alt_outcomes: list[list[str | None]] = []
        for raw in inv.packages:
            # The closing brace is optional: the tokeniser eats it as brace expansion when unquoted.
            variable = re.fullmatch(r"\{\s*([A-Za-z_]\w*)\s*\}?", raw.strip())
            if variable is not None:
                # Quoting is required to establish a floor (an unquoted `>=` redirects), but an
                # unquoted expansion can still replace one: resolve it too, invalidating on any
                # alternative the shell would not pass through as a single clean argument.
                quoted = _placeholder_is_quoted(inv.raw, variable.group(1))
                literals = _interpolated_literals(
                    install_cell,
                    variable.group(1),
                    inv.line_no,
                    at_line = _order[0] if len(_order) > 1 else None,
                )
                if literals is None or not literals:
                    unknown = True  # installs an unknown spec, which may be the target
                    continue

                def _is_target_literal(literal: str) -> bool:
                    if (sp := parse_spec(literal)) is not None and sp.name == target:
                        return True
                    archived = _archive_requirement(literal)
                    return archived is not None and _canonical_project(archived[0]) == (
                        _canonical_project(target)
                    )

                if not any(_is_target_literal(literal) for literal in literals):
                    continue  # the interpolated packages are not the target
                if len(literals) == 1:
                    # One readable spec: aggregate it with the invocation's other
                    # arguments instead of replaying it against the floor on its own,
                    # so a bare sibling cannot clear a floor this spec establishes.
                    literal = literals[0]
                    archived = _archive_requirement(literal)
                    if archived is not None and _canonical_project(archived[0]) == (
                        _canonical_project(target)
                    ):
                        if not _requirement_applies(literal, environment):
                            continue  # the archive marker excludes this environment
                        if not quoted and any(char in literal for char in "<>&|;$`'\" \t\n(){}"):
                            unknown = True
                        elif archived[1] is not None:
                            exacts.append(archived[1])
                        else:
                            unknown = True
                        continue
                    sp = parse_spec(literal)
                    if (
                        sp is None
                        or sp.name != target
                        or not _requirement_applies(literal, environment)
                    ):
                        continue
                    if not quoted and any(char in literal for char in "<>&|;$`'\" \t\n(){}"):
                        unknown = True  # unquoted, the shell redirects or splits it
                        continue
                    if not sp.pins and _discards_installed(inv.flags):
                        unknown = True  # unbounded forced reinstall resolves elsewhere
                        continue
                    exact_ver = explicit_pin(sp)
                    if exact_ver is not None:
                        exacts.append(exact_ver)
                        continue
                    floor_ver = _spec_lower_bound(literal, target, environment)
                    if floor_ver is not None:
                        floors.append(floor_ver)
                    cap = _spec_upper_bound(literal, target, environment)
                    if cap is not None:
                        caps.append(cap)
                    continue
                # Replay each alternative against the previous installation, then merge: an
                # exact-pin branch replaces the old floor on its path even when a sibling
                # branch only floors it, and a branch installing something else (or nothing,
                # by marker) leaves the previous installation standing.
                outcomes: list[str | None] = []
                for literal in literals:
                    archived = _archive_requirement(literal)
                    if archived is not None and _canonical_project(archived[0]) == (
                        _canonical_project(target)
                    ):
                        if not _requirement_applies(literal, environment):
                            outcomes.append(inv_best)  # marker excludes this environment
                        elif not quoted and any(char in literal for char in "<>&|;$`'\" \t\n(){}"):
                            outcomes.append(None)
                        else:
                            outcomes.append(archived[1])
                        continue
                    sp = parse_spec(literal)
                    if (
                        sp is None
                        or sp.name != target
                        or not _requirement_applies(literal, environment)
                    ):
                        outcomes.append(inv_best)
                        continue
                    if not quoted and any(char in literal for char in "<>&|;$`'\" \t\n(){}"):
                        outcomes.append(None)  # unquoted, the shell redirects or splits it
                        continue
                    if not sp.pins and _discards_installed(inv.flags):
                        outcomes.append(None)  # unbounded forced reinstall resolves elsewhere
                        continue
                    exact_ver = explicit_pin(sp)
                    if exact_ver is not None:
                        outcomes.append(exact_ver)
                        continue
                    floor_ver = _spec_lower_bound(literal, target, environment)
                    cap = _spec_upper_bound(literal, target, environment)
                    if floor_ver is not None:
                        if _discards_installed(inv.flags):
                            # Discarding the installed candidate re-picks from wherever pip
                            # looks now, so only this spec's own floor is guaranteed.
                            outcomes.append(floor_ver)
                        elif (
                            cap is not None
                            and inv_best is not None
                            and _cap_excludes(cap, inv_best)
                        ):
                            outcomes.append(floor_ver)
                        elif inv_best is None or cmp_versions(floor_ver, inv_best) > 0:
                            outcomes.append(floor_ver)
                        else:
                            outcomes.append(inv_best)
                    elif cap is not None:
                        outcomes.append(
                            None
                            if _discards_installed(inv.flags)
                            or (inv_best is not None and _cap_excludes(cap, inv_best))
                            else inv_best
                        )
                    else:
                        outcomes.append(inv_best)
                alt_outcomes.append(outcomes)
                continue
            if not _requirement_applies(raw, environment):
                continue  # pip skips this requirement, so nothing here touches the floor
            bare = parse_spec(raw)
            if (
                bare is not None
                and bare.name == target
                and not bare.pins
                and _discards_installed(inv.flags)
            ):
                # An unbounded forced reinstall (bare name plus --force-reinstall) resolves
                # from wherever pip looks now, e.g. a --no-index wheelhouse, not the floor.
                unknown = True
            ver = _spec_lower_bound(raw, target, environment)
            if ver is not None:
                (exacts if _spec_is_exact_pin(raw, target, environment) else floors).append(ver)
            cap = _spec_upper_bound(raw, target, environment)
            if cap is not None:
                caps.append(cap)
            archived = _archive_requirement(raw)
            if (
                archived is not None
                and _canonical_project(archived[0]) == _canonical_project(target)
                and _requirement_applies(raw, environment)
            ):
                # A wheel or archive installs its own version, replacing earlier lines like a pin.
                if archived[1] is not None:
                    exacts.append(archived[1])
                else:
                    unknown = True
        if exacts:
            # An exact pin in this resolution replaces whatever an earlier line installed.
            aggregated = exacts[-1]
        elif floors or caps:
            if _discards_installed(inv.flags):
                # Discarding the installed candidate re-picks from wherever pip looks
                # now (e.g. a --no-index wheelhouse), so an earlier floor no longer
                # stands. An ordinary --upgrade keeps a satisfying install instead.
                aggregated = max(floors, key = functools.cmp_to_key(cmp_versions)) if floors else None
            elif inv_best is not None and any(_cap_excludes(cap, inv_best) for cap in caps):
                aggregated = max(floors, key = functools.cmp_to_key(cmp_versions)) if floors else None
            elif floors:
                ver = max(floors, key = functools.cmp_to_key(cmp_versions))
                aggregated = (
                    ver if inv_best is None or cmp_versions(ver, inv_best) > 0 else inv_best
                )
            else:
                aggregated = inv_best
        elif unknown:
            aggregated = None
        else:
            aggregated = inv_best
        sibling_constraints = bool(floors or exacts)
        for outcomes in alt_outcomes:
            if aggregated == inv_best and not sibling_constraints:
                aggregated = (
                    None
                    if any(outcome is None for outcome in outcomes)
                    else min(outcomes, key = functools.cmp_to_key(cmp_versions))
                )
            else:
                # Each alternative must also satisfy this invocation's sibling specs, so
                # combine it with the aggregated floor before merging the paths.
                combined: list[str | None] = []
                for outcome in outcomes:
                    if outcome is None:
                        combined.append(aggregated)
                    elif inv_best is not None and cmp_versions(outcome, inv_best) == 0:
                        # This alternative left the previous installation unchanged, so it
                        # constrains nothing beside the sibling specs already aggregated.
                        combined.append(aggregated)
                    elif aggregated is None or cmp_versions(outcome, aggregated) > 0:
                        combined.append(outcome)
                    else:
                        combined.append(aggregated)
                aggregated = (
                    None
                    if any(item is None for item in combined)
                    else min(combined, key = functools.cmp_to_key(cmp_versions))
                )
        best = aggregated
    if group_active:
        outcomes = branch_outcomes + [best]
        if len(outcomes) > 1:
            best = (
                None
                if any(outcome is None for outcome in outcomes)
                else min(outcomes, key = functools.cmp_to_key(cmp_versions))
            )
    return best


def _spec_lower_bound(raw: str, target: str, environment: dict[str, str] | None) -> str | None:
    sp = parse_spec(raw)
    if sp is None or sp.name != target or not _requirement_applies(raw, environment):
        return None  # pip skips an excluded requirement, so it satisfies no floor
    # A strict `>` endpoint still bounds the landing version from below.
    floors = [ver for op, ver in sp.pins if op in ("==", ">=", "~=", ">")]
    return max(floors, key = functools.cmp_to_key(cmp_versions)) if floors else None


def _spec_is_exact_pin(raw: str, target: str, environment: dict[str, str] | None) -> bool:
    sp = parse_spec(raw)
    return (
        sp is not None
        and sp.name == target
        and explicit_pin(sp) is not None
        and _requirement_applies(raw, environment)
    )


def _spec_upper_bound(
    raw: str, target: str, environment: dict[str, str] | None
) -> tuple[str, bool] | None:
    """The most restrictive cap a spec places on `target`, as (version, inclusive), or None."""
    sp = parse_spec(raw)
    if sp is None or sp.name != target or not _requirement_applies(raw, environment):
        return None
    caps = [(ver, op == "<=") for op, ver in sp.pins if op in ("<=", "<")]
    for op, ver in sp.pins:
        if op == "~=":
            # A compatible release also ceilings: ~=0.10.0 admits 0.10.x only, so it excludes
            # whatever an earlier floor installed above that range.
            implied = _compatible_release_ceiling(ver)
            if implied is not None:
                caps.append((implied, False))
    if not caps:
        return None

    def by_restrictiveness(left: tuple[str, bool], right: tuple[str, bool]) -> int:
        by_version = cmp_versions(left[0], right[0])
        if by_version:
            return by_version
        return (left[1] > right[1]) - (left[1] < right[1])  # on a tie, `<` restricts more

    return min(caps, key = functools.cmp_to_key(by_restrictiveness))


def _cap_excludes(cap: tuple[str, bool], floor: str) -> bool:
    """Whether no version at or above `floor` satisfies the cap (version, inclusive)."""
    version, inclusive = cap
    return cmp_versions(version, floor) < 0 if inclusive else cmp_versions(version, floor) <= 0


def _placeholder_is_quoted(raw_line: str, variable: str) -> bool:
    """Whether every `{variable}` in the shell line sits inside quotes, so `>` in its value cannot redirect."""
    occurrences = list(re.finditer(r"\{\s*" + re.escape(variable) + r"\s*\}", raw_line))
    if not occurrences:
        return False
    for match in occurrences:
        before = raw_line[: match.start()].rstrip()
        after = raw_line[match.end() :].lstrip()
        if not before or not after or before[-1] not in "\"'" or after[0] != before[-1]:
            return False
    return True


def _interpolated_literals(
    install_cell: str,
    variable: str,
    before_line: int,
    at_line: int | None = None,
) -> list[str] | None:
    """The string literals `pip install "{_torchao}"` can expand to, or None when they cannot be read.

    Every binding before the install must be a plain assignment of a string literal, or a conditional choosing
    between literals; anything else, a parameter or import binding included, could hold any value, so it
    guarantees nothing. At least one binding must be guaranteed to reach the install (a skipped conditional
    assignment leaves whatever an earlier cell bound), and only bindings from the last guaranteed assignment
    onward can reach it, since that assignment overwrites every earlier one. An empty list means no binding
    in the merged stream reaches the install at all."""
    python = _python_stream(install_cell)
    tree = _parse_python_stream(python)
    if tree is None:
        # A later non-Python cell (%%file and friends) must not invalidate bindings that were
        # already readable at an earlier install, so retry on the stream up to that install.
        try:
            tree = ast.parse("\n".join(python[:before_line]))
        except SyntaxError:
            return None
    # Only a parameter of a scope enclosing the install shadows its binding; an unrelated
    # function's parameter of the same name is never read here.
    enclosing = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        and node.lineno <= before_line <= (node.end_lineno or node.lineno)
    ]
    if any(
        arg is not None and arg.arg == variable
        for fn in enclosing
        for arg in [
            *fn.args.posonlyargs,
            *fn.args.args,
            *fn.args.kwonlyargs,
            fn.args.vararg,
            fn.args.kwarg,
        ]
    ):
        return None  # a helper parameter shadows any global literal at the call site

    try_types = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

    def line_guards(body: list) -> frozenset:
        """Conditions that must hold for the install line to run within `body`, as (node id, branch) pairs."""
        guards: set = set()

        def contains(section: list) -> bool:
            return any(s.lineno <= before_line <= (s.end_lineno or s.lineno) for s in section)

        def visit(node) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return  # a nested scope's lines are judged in that scope, not this one
            sections: list[tuple[tuple, list]] = []
            if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                sections = [
                    ((id(node), "body"), node.body),
                    ((id(node), "orelse"), node.orelse),
                ]
            elif isinstance(node, try_types):
                sections = [
                    ((id(node), "body"), node.body),
                    ((id(node), "orelse"), node.orelse),
                    ((id(node), "final"), node.finalbody),
                ] + [((id(handler), "handler"), handler.body) for handler in node.handlers]
            elif isinstance(node, ast.Match):
                sections = [((id(case), "case"), case.body) for case in node.cases]
            for key, section in sections:
                if contains(section):
                    guards.add(key)
                    for stmt in section:
                        visit(stmt)
                    return
            for child in ast.iter_child_nodes(node):
                visit(child)

        for stmt in body:
            visit(stmt)
        return frozenset(guards)

    def scoped_bindings(
        body: list,
        install_guards: frozenset,
        upto_line: int | None = None,
    ) -> tuple[list, list]:
        upto = before_line if upto_line is None else upto_line
        found: list = []
        stores: list = []

        def visit(node, guards: frozenset) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return  # a nested scope's assignments do not reach the install
            if isinstance(node, (ast.Import, ast.ImportFrom)) and node.lineno <= upto:
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound == variable or bound == "*":
                        # An import can rebind it to a value no literal here names.
                        stores.append((node.lineno, guards, install_guards))
                return
            if isinstance(node, ast.ExceptHandler) and node.name == variable:
                stores.append((node.lineno, guards, install_guards))
            if (
                isinstance(node, ast.Assign)
                and node.lineno <= upto
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == variable
            ):
                found.append((node.value, guards, install_guards, node.lineno))
            if (
                isinstance(node, ast.Name)
                and node.id == variable
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.lineno <= upto
            ):
                stores.append((node.lineno, guards, install_guards))
            if isinstance(node, ast.If):
                visit(node.test, guards)
                for stmt in node.body:
                    visit(stmt, guards | {(id(node), "body")})
                for stmt in node.orelse:
                    visit(stmt, guards | {(id(node), "orelse")})
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                visit(node.target, guards)
                visit(node.iter, guards)
                for stmt in node.body:
                    visit(stmt, guards | {(id(node), "body")})
                for stmt in node.orelse:
                    visit(stmt, guards | {(id(node), "orelse")})
            elif isinstance(node, ast.While):
                visit(node.test, guards)
                for stmt in node.body:
                    visit(stmt, guards | {(id(node), "body")})
                for stmt in node.orelse:
                    visit(stmt, guards | {(id(node), "orelse")})
            elif isinstance(node, try_types):
                for stmt in node.body:
                    visit(stmt, guards | {(id(node), "body")})
                for handler in node.handlers:
                    visit(handler, guards | {(id(handler), "handler")})
                for stmt in node.orelse:
                    visit(stmt, guards | {(id(node), "orelse")})
                for stmt in node.finalbody:
                    visit(stmt, guards | {(id(node), "final")})
            elif isinstance(node, ast.Match):
                visit(node.subject, guards)
                for case in node.cases:
                    visit(case, guards | {(id(case), "case")})
            else:
                for child in ast.iter_child_nodes(node):
                    visit(child, guards)

        for stmt in body:
            visit(stmt, frozenset())
        return found, stores

    values, stores = scoped_bindings(tree.body, line_guards(tree.body))
    innermost_function = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.lineno <= before_line <= (node.end_lineno or before_line) and (
            innermost_function is None
            or (node.end_lineno or before_line) - node.lineno
            < (innermost_function.end_lineno or before_line) - innermost_function.lineno
        ):
            innermost_function = node
    function_values: list = []
    call_lines: list[int] = []
    if innermost_function is not None:
        function_values, function_stores = scoped_bindings(
            innermost_function.body, line_guards(innermost_function.body)
        )
        values += function_values
        stores += function_stores
        if any(
            isinstance(node, ast.Nonlocal) and variable in node.names
            for node in ast.walk(innermost_function)
        ):
            return None  # reads an enclosing binding this lookup does not name
        if not function_values:
            # A free read with no local binding resolves in an enclosing scope first,
            # captured or not, so a binding there hides every module literal.
            for ancestor in enclosing:
                if ancestor is innermost_function or not isinstance(
                    ancestor, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    continue
                anc_values, anc_stores = scoped_bindings(
                    ancestor.body,
                    line_guards(ancestor.body),
                    upto_line = ancestor.end_lineno or before_line,
                )
                if anc_values or anc_stores:
                    return None
        if (
            sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == innermost_function.name
            )
            > 1
        ):
            return []  # redefined before the call, so this body may never be the one that runs
        if _is_lazy_function(innermost_function):
            return []  # a bare call creates the generator or coroutine without running it

        dead_lines = _dead_code_lines(install_cell)

        def call_sites(stmts: list) -> list[tuple[str, int]]:
            sites: list[tuple[str, int]] = []

            def visit(node) -> None:
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
                ):
                    return
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.lineno not in dead_lines
                ):
                    sites.append((node.func.id, node.lineno))
                for child in ast.iter_child_nodes(node):
                    visit(child)

            for stmt in stmts:
                visit(stmt)
            return sites

        # A helper body runs only when called. It is reachable when a module-level call
        # names it, or a call from an already reachable helper does; a call inside an
        # uncalled or dead body never executes. Each site keeps the outermost module
        # call line that reaches it, which is where its globals are read.
        reached_sites = [(name, line, line) for name, line in call_sites(tree.body)]
        reached = {name for name, _line, _outer in reached_sites}
        outer_by_name: dict[str, list[int]] = {}
        for name, _line, outer in reached_sites:
            outer_by_name.setdefault(name, []).append(outer)
        seen_defs: set[int] = set()
        queue = list(reached)
        while queue:
            callee = queue.pop()
            for node in ast.walk(tree):
                if (
                    not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    or node.name != callee
                    or id(node) in seen_defs
                ):
                    continue
                seen_defs.add(id(node))
                for name, line in call_sites(node.body):
                    for outer in list(outer_by_name.get(callee, [])):
                        reached_sites.append((name, line, outer))
                        known = outer_by_name.setdefault(name, [])
                        if outer not in known:
                            known.append(outer)
                    if name not in reached:
                        reached.add(name)
                        queue.append(name)
        if innermost_function.name not in reached:
            return []
        call_lines = [
            outer for name, _line, outer in reached_sites if name == innermost_function.name
        ]
        if not function_values and call_lines:
            # A helper reads the global at call time, declared or not, so bindings after
            # its definition and before (or at) the reaching call being replayed reach
            # the install, not just the ones above the definition line.
            values, module_stores = scoped_bindings(
                tree.body,
                line_guards(tree.body),
                upto_line = max(
                    [before_line, at_line] if at_line is not None else [before_line] + call_lines
                ),
            )
            stores = module_stores + function_stores

    if_ids = {id(node) for node in ast.walk(tree) if isinstance(node, ast.If)}

    def conflicts(guards: frozenset, install_guards: frozenset) -> bool:
        # Only an If's two suites are mutually exclusive; a Try body and its else suite (or a
        # loop's) both run on the successful path, so their bindings can reach each other.
        opposed = {
            (nid, "orelse" if branch == "body" else "body")
            for nid, branch in install_guards
            if branch in ("body", "orelse") and nid in if_ids
        }
        return bool(guards & opposed)

    def guaranteed_suites() -> set[tuple[int, str]]:
        """Suites a settled guard always runs, so bindings there carry no condition."""
        suites: set[tuple[int, str]] = set()

        def settled(test, env: dict[str, bool]) -> bool | None:
            lit = _constant_truthiness(test)
            if lit is not None:
                return lit
            if isinstance(test, ast.Name):
                return env.get(test.id)
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                inner = settled(test.operand, env)
                return None if inner is None else not inner
            return None

        def invalidate(node, env: dict[str, bool]) -> None:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    env.pop(sub.id, None)

        def visit_block(stmts: list, env: dict[str, bool]) -> None:
            for stmt in stmts:
                visit(stmt, env)

        def visit(stmt, env: dict[str, bool]) -> None:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                if isinstance(stmt.value, ast.Constant):
                    env[stmt.targets[0].id] = bool(stmt.value.value)
                else:
                    env.pop(stmt.targets[0].id, None)
                return
            if isinstance(stmt, ast.AugAssign):
                invalidate(stmt.target, env)
                return
            if isinstance(stmt, ast.If):
                invalidate(stmt.test, env)
                outcome = settled(stmt.test, env)
                if outcome is True:
                    suites.add((id(stmt), "body"))
                    visit_block(stmt.body, env)
                elif outcome is False:
                    suites.add((id(stmt), "orelse"))
                    visit_block(stmt.orelse, env)
                else:
                    visit_block(stmt.body, dict(env))
                    visit_block(stmt.orelse, dict(env))
                return
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                invalidate(stmt.target, env)
                visit_block(stmt.body, dict(env))
                visit_block(stmt.orelse, dict(env))
                return
            if isinstance(stmt, try_types):
                visit_block(stmt.body, dict(env))
                for handler in stmt.handlers:
                    visit_block(handler.body, dict(env))
                visit_block(stmt.orelse, dict(env))
                visit_block(stmt.finalbody, dict(env))
                return
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_block(stmt.body, {})
                return
            if isinstance(stmt, ast.ClassDef):
                visit_block(stmt.body, dict(env))
                return
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    visit(child, dict(env))
                elif isinstance(child, ast.ExceptHandler):
                    visit_block(child.body, dict(env))
                elif type(child).__name__ == "match_case":
                    visit_block(child.body, dict(env))

        visit_block(tree.body, {})
        return suites

    # A binding in the branch opposite the install's own branch can never reach it, and
    # neither can a binding or store in a branch Python always skips. A suite a settled
    # guard always runs leaves its bindings unconditional.
    dead_lines = _dead_code_lines(install_cell)
    values = [entry for entry in values if entry[3] not in dead_lines]
    stores = [entry for entry in stores if entry[0] not in dead_lines]
    pairs = guaranteed_suites()
    if pairs:
        values = [(v, guards - pairs, ig, line) for v, guards, ig, line in values]
        stores = [(line, guards - pairs, ig) for line, guards, ig in stores]
    values = [entry for entry in values if not conflicts(entry[1], entry[2])]
    # A helper's globals are read at its reaching call, so a write by any helper called
    # up to that call (not just up to the install's definition line) replaces the value.
    reaching_line = max(
        [before_line, at_line] if at_line is not None else [before_line] + call_lines
    )

    # A call reaches a helper's global write only when the call itself can run: at module
    # level, or inside a helper some reachable call invokes. A call parked in a helper
    # nothing calls never executes, so it invalidates nothing.
    def _call_sites(node) -> list:
        sites: list = []

        def visit_call(n, scope) -> None:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for stmt in n.body:
                    visit_call(stmt, n.name)
                return
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                sites.append((n.func.id, scope, n.lineno))
            for child in ast.iter_child_nodes(n):
                visit_call(child, scope)

        visit_call(node, None)
        return sites

    call_sites = _call_sites(tree)
    reachable_helpers = {name for name, scope, _line in call_sites if scope is None}
    settled_helpers = False
    while not settled_helpers:
        settled_helpers = True
        for name, scope, _line in call_sites:
            if scope in reachable_helpers and name not in reachable_helpers:
                reachable_helpers.add(name)
                settled_helpers = False
    # A helper called before the install that writes the variable as a global replaces its
    # value with one no literal here names.
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(
            isinstance(inner, ast.Global) and variable in inner.names for inner in ast.walk(node)
        ):
            continue
        if not any(
            isinstance(inner, ast.Name)
            and inner.id == variable
            and isinstance(inner.ctx, ast.Store)
            for inner in ast.walk(node)
        ):
            continue
        if any(
            called == node.name
            and line <= reaching_line
            and scope != node.name
            and (scope is None or scope in reachable_helpers)
            for called, scope, line in call_sites
        ):
            return None
    guaranteed = [line for _, guards, install_guards, line in values if guards <= install_guards]
    # An if/else whose suites both assign also reaches the install on every path, from the
    # earlier of its two branch assignments onward.
    branch_first: dict[tuple[int, str], int] = {}
    for _, guards, entry_guards, line in values:
        for nid, branch in guards:
            if nid in if_ids and guards - {(nid, branch)} <= entry_guards:
                key = (nid, branch)
                branch_first[key] = min(line, branch_first.get(key, line))
    exhaustive = [
        min(branch_first[(nid, "body")], branch_first[(nid, "orelse")])
        for nid, _branch in branch_first
        if (nid, "body") in branch_first and (nid, "orelse") in branch_first
    ]
    covering = guaranteed + exhaustive
    if values and not covering:
        return None  # every known binding can be skipped, so an earlier cell's value may reach the install
    cutoff = max(covering) if covering else 0
    # An unknown write (an import, `+=`, a loop target) only reaches the install when no
    # guaranteed literal assignment at or after it overwrites the name first: writes before
    # the cutoff are superseded by that assignment, writes from it onward are not.
    reaching_stores = [
        entry for entry in stores if entry[0] >= cutoff and not conflicts(entry[1], entry[2])
    ]
    reaching_values = [entry for entry in values if entry[3] >= cutoff]
    if len(reaching_stores) > len(reaching_values):
        return None  # bound some other way too, such as `+=`, a loop or an unpacking
    literals: list[str] = []
    pending = [value for value, _, _, line in values if line >= cutoff]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.IfExp):
            pending += [node.body, node.orelse]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.append(node.value)
        else:
            return None
    for literal in literals:
        head = literal.split(";", 1)[0].strip().strip('"').strip("'")
        pieces = head.split()
        if not pieces:
            return None
        left, sep, right = head.partition("@")
        if sep and _PEP508_NAME_RE.fullmatch(left.strip()):
            if len(right.strip().split()) == 1 and _archive_requirement(literal) is not None:
                continue
            return None
        # Whitespace inside one requirement (`>=0.16.0, <0.18.0`) is fine; a second package
        # name means several requirements, and a later pin may not belong to the target.
        if any(piece[0] not in "<>=~!," for piece in pieces[1:]):
            return None
    return literals


def _compatible_release_ceiling(version: str) -> str | None:
    """Upper bound of ~=version: drop the last component and increment what remains (PEP 440)."""
    parts = normalise_version(version).split(".")
    if len(parts) < 2:
        return None
    head = parts[:-1]
    try:
        head[-1] = str(int(head[-1]) + 1)
    except ValueError:
        return None
    return ".".join(head)


_PEP508_NAME_RE = re.compile(r"[A-Za-z0-9._-]+(?:\s*\[[^\]]*\])?")

# pip accepts archive URLs/paths; PEP 427 puts the version in the filename's second field.
_ARCHIVE_RE = re.compile(
    r"(?P<name>[A-Za-z0-9._-]+?)-(?P<version>\d[^-]*?)(?:-.*)?\.(?:whl|tar\.gz|zip)$",
    re.IGNORECASE,
)


def _archive_requirement(argument: str) -> tuple[str, str | None] | None:
    """`(project, version)` for a direct archive install, or None when it is not one.

    The version is None when the target is named but its archive does not encode one, as in
    `torchcodec @ https://.../v0.13.0.zip`: the package is replaced, by something this cannot name."""
    named, sep, reference = argument.partition("@")
    if sep and _PEP508_NAME_RE.fullmatch(named.strip()):
        # Strip a PEP 508 marker from a named direct ref; `;` is legal in a bare path.
        reference = reference.split(";", 1)[0]
        argument = reference.strip()
        named = named.strip().split("[", 1)[0].replace("_", "-").lower()
    else:
        named = ""
    lowered = argument.lower().split("#", 1)[0].split("?", 1)[0]
    if "://" not in argument and not lowered.endswith((".whl", ".tar.gz", ".zip")):
        return None
    leaf = argument.split("#", 1)[0].split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    leaf = urllib.parse.unquote(leaf)  # a URL spells the local tag `%2Bcu130`
    match = _ARCHIVE_RE.match(leaf)
    if match is None:
        return (named, None) if named else None
    project = match.group("name").replace("_", "-").lower()
    return (named or project), match.group("version")


def cmp_releases(a: str, b: str) -> int:
    """Pads release segments as PEP 440 does, so 0.11.0 equals 0.11 rather than sorting above it."""
    left = [int(part) for part in re.findall(r"\d+", normalise_version(a))]
    right = [int(part) for part in re.findall(r"\d+", normalise_version(b))]
    width = max(len(left), len(right))
    left += [0] * (width - len(left))
    right += [0] * (width - len(right))
    return (left > right) - (left < right)


def _exclusion_covers_minor(version: str, exclusion: str) -> bool:
    """Only a wildcard exclusion like !=0.11.* rules out a whole minor; !=0.11 or !=0.11.1.* do not."""
    wanted = normalise_version(exclusion).split(".")
    if not wanted or wanted[-1] != "*":
        return False
    wanted = wanted[:-1]
    return len(wanted) <= 2 and normalise_version(version).split(".")[: len(wanted)] == wanted


def _version_is_excluded(version: str, exclusion: str) -> bool:
    """True when `!=exclusion` rules `version` out. A trailing `.*` is a prefix match."""
    wanted = normalise_version(exclusion).split(".")
    if wanted and wanted[-1] == "*":
        wanted = wanted[:-1]
        return normalise_version(version).split(".")[: len(wanted)] == wanted
    return cmp_releases(version, exclusion) == 0


def _window_names_one_minor(
    floor: str | None,
    ceiling: str | None,
    cap: str | None = None,
) -> bool:
    """True when the window above `floor` cannot leave the minor `floor` is in.

    A window lands on the newest release it admits, which it names only when there is one minor to
    land in: `>=0.10,<0.11` qualifies, `>=0.10,<0.12` does not."""
    if floor is None:
        return False
    if cap is not None and version_minor(cap) == version_minor(floor):
        return True
    if ceiling is None:
        return False
    next_minor = _compatible_release_ceiling(f"{version_minor(floor)}.0")
    return next_minor is not None and cmp_releases(ceiling, next_minor) <= 0


def _spec_window(
    pins: list[tuple[str, str]],
) -> tuple[str | None, str | None, str | None, str | None, list[str], bool]:
    """`(exact, floor, cap, ceiling, exclusions, floor_excludes_itself)` for one requirement.

    `cap` is an inclusive `<=`, which names the version pip lands on; `ceiling` is an exclusive `<`
    or the one `~=` implies, which does not. A `>` floor comes back with the flag set, since the
    endpoint it names is the one version pip will not install."""
    exact = floor = cap = ceiling = None
    floor_excludes_itself = False
    exclusions: list[str] = []
    for op, ver in pins:
        if op == "==":
            exact = ver
        elif op == "!=":
            exclusions.append(ver)
        elif op in (">=", ">", "~="):
            if floor is None or cmp_releases(ver, floor) > 0:
                floor = ver
                floor_excludes_itself = op == ">"
            elif cmp_releases(ver, floor) == 0 and op == ">":
                floor_excludes_itself = True
        elif op == "<=":
            if cap is None or cmp_versions(ver, cap) < 0:
                cap = ver
        elif op == "<":
            if ceiling is None or cmp_versions(ver, ceiling) < 0:
                ceiling = ver
        if op == "~=":
            implied = _compatible_release_ceiling(ver)
            if implied is not None and (ceiling is None or cmp_versions(implied, ceiling) < 0):
                ceiling = implied
    return exact, floor, cap, ceiling, exclusions, floor_excludes_itself


# Flags that make pip resolve from the index instead of keeping what is installed.
_RESOLVE_ANYWAY_LONG = frozenset({"--upgrade", "--force-reinstall", "--ignore-installed"})
_RESOLVE_ANYWAY_SHORT = frozenset({"U", "I"})


def _is_dry_run(inv: "PipInvocation") -> bool:
    """`--dry-run` means pip changes nothing: "Don't actually install anything, just print what would
    be" (https://pip.pypa.io/en/stable/cli/pip_install/).

    Both readers have to honour it: `_effective_version` alone was not enough, since `resolved_set`
    had already seeded the version from the same command's pins."""
    return "--dry-run" in inv.flags


def _forces_resolution(flags: set[str]) -> bool:
    """Any flag that forces pip to re-resolve; short options bundle (-Uq), so compare letters."""
    if flags & _RESOLVE_ANYWAY_LONG:
        return True
    return any(
        not flag.startswith("--") and flag.startswith("-") and set(flag[1:]) & _RESOLVE_ANYWAY_SHORT
        for flag in flags
    )


_DISCARD_INSTALLED_LONG = frozenset({"--force-reinstall", "--ignore-installed"})


def _discards_installed(flags: set[str]) -> bool:
    """Flags that throw the installed candidate away before resolving. An ordinary
    `--upgrade` keeps it when it still satisfies the requirement (a wheelhouse holding
    only an older release leaves a satisfying install unchanged), so only these
    replace an earlier floor with the new spec's own bound."""
    if flags & _DISCARD_INSTALLED_LONG:
        return True
    return any(
        not flag.startswith("--") and flag.startswith("-") and "I" in set(flag[1:])
        for flag in flags
    )


def _highest_minor_below(ceiling: str) -> str:
    """The newest minor an exclusive `<ceiling` can still land on: `<0.11` -> `0.10`.

    pip resolves a bounded window to the newest candidate it admits; which patch is not derivable
    offline, and the rules only compare minors. Only a ceiling ON a minor boundary excludes that
    whole minor, so `<0.10.5` still lands on 0.10. The major is carried rather than assumed to be
    0, or torch's `2.N` windows read as `0.N`."""
    parts = [p for p in re.split(r"[.]", ceiling.strip()) if p.isdigit()]
    if len(parts) < 2:
        return ""
    major, minor = int(parts[0]), int(parts[1])
    if any(int(p) for p in parts[2:]):
        return f"{major}.{minor}"
    if minor >= 1:
        return f"{major}.{minor - 1}"
    return ""


def _effective_version(
    install_cell: str,
    target: str,
    resolved: str | None,
    environment: dict[str, str] | None = None,
) -> tuple[str | None, bool]:
    """`resolved` walked forward through the cell's own requirements, in invocation order.

    resolved_set() keeps only `==` and `<=` and applies them at once, but order decides between
    them: without this, R-INST-004's own `torchcodec>=0.12.0` remedy could not clear the error it
    offers.

    Each requirement is a window. An install moves the version into it when it falls outside and
    leaves it alone when it does not, as pip does. It moves to the window's floor, or to an
    inclusive `<=` when the move is downwards, and moving down names a version only when the window
    holds one minor, the granularity the callers compare on. A `>` floor names the one version pip
    will not install, so it too needs a ceiling pinning the minor. Anything that cannot say where
    the install lands clears the version rather than keeping a stale one, and a bound on an absent
    package leaves it absent unless it carries a floor.

    Returns `(version, exact)`. An open floor moves the version up without naming it, since pip
    takes the newest release above it, so it comes back inexact and may only be used where every
    version at or above it gives the same answer."""
    current = resolved
    exact_known = True
    covered_by_string = _string_literal_lines(install_cell)
    foreign_lines = _foreign_body_lines(install_cell)
    source_lines = install_cell.splitlines()
    for inv in unconditional_pip_invocations(install_cell):
        if inv.line_no in foreign_lines:
            continue  # inside a file or shell magic body; nothing here executed it
        if inv.line_no in covered_by_string and not source_lines[
            inv.line_no - 1
        ].lstrip().startswith(("!", "%")):
            continue  # the "command" sits inside a Python string; nothing executed it
        if "--dry-run" in inv.flags:
            # A resolution probe leaves the environment unchanged.
            continue
        # pip intersects repeated arguments into one requirement, so treat them as one window.
        pins: list[tuple[str, str]] = []
        named = False
        replaced_unnamed = False
        for raw in inv.packages:
            if not _requirement_applies(raw, environment):
                continue  # pip skips it, so its bounds never move anything
            # Before parse_spec, which reads `./x-1.0.whl` as a project called `.`.
            archive = _archive_requirement(raw)
            if archive is not None:
                if archive[0] == target:
                    named = True
                    if archive[1] is None:
                        replaced_unnamed = True  # installed, by something with no version here
                    else:
                        pins.append(("==", archive[1]))
                continue
            sp = parse_spec(raw)
            if sp is None or sp.name != target:
                continue
            named = True
            pins.extend(sp.pins)
        if not named:
            continue
        if inv.action == "uninstall":
            current = None  # removed; a later install can put it back
            continue
        if not pins and not replaced_unnamed and _forces_resolution(inv.flags):
            current, exact_known = None, True
            continue
        if replaced_unnamed:
            current, exact_known = None, True
            continue
        exact, floor, cap, ceiling, exclusions, exclusive_floor = _spec_window(pins)
        landing = floor if _window_names_one_minor(floor, ceiling, cap) else None
        if landing is not None and _split_prerelease(landing)[1]:
            # `~=0.12.0rc1` admits stable 0.12 too, so name the minor, but only where the window admits it.
            core = _split_prerelease(landing)[0]
            if (cap is None or cmp_versions(core, cap) <= 0) and (
                ceiling is None or cmp_versions(core, ceiling) < 0
            ):
                landing = core
        if landing is None and ceiling is not None:
            below = _highest_minor_below(ceiling)
            if below and (floor is None or cmp_versions(below, floor) >= 0):
                landing = below
        # Every specifier applies, so an inclusive cap the exclusive ceiling excludes is not the landing.
        cap_exact = True
        if cap is not None and ceiling is not None and cmp_versions(cap, ceiling) >= 0:
            cap, cap_exact = landing, landing is not None
        if exact is not None:
            current, exact_known = exact, True
        elif current is None or _forces_resolution(inv.flags):
            forced_off = current is not None  # got here by --upgrade over an installed one
            # `--upgrade` takes the newest admitted version, not the installed one. Absent: `<=V` names it,
            # a floor bounds it, and an exclusive ceiling names nothing.
            if cap is not None:
                current, exact_known = cap, cap_exact
            elif landing is not None and floor is not None:
                # pip takes the newest release a bounded window admits.
                current, exact_known = landing, True
            elif floor is not None:
                # A >V bound does not admit V itself; an inexact floor is read only by checks that hold above it.
                current, exact_known = floor, False
            elif (
                forced_off
                and landing is not None
                and cmp_versions(version_minor(current), landing) == 0
            ):
                # An upgrade with a ceiling cannot leave the installed minor.
                current, exact_known = landing, True
            elif forced_off:
                current, exact_known = None, True
        elif floor is not None and (
            cmp_versions(floor, current) > 0
            or (exclusive_floor and cmp_versions(floor, current) == 0)
        ):
            if cap is not None:
                current, exact_known = cap, cap_exact  # `<=V` allows V, so V is what pip picks
            elif landing is not None:
                current, exact_known = landing, True  # the window pins the minor
            else:
                current, exact_known = floor, False
        elif cap is not None and cmp_versions(current, cap) > 0:
            current, exact_known = cap, cap_exact  # `<=V` allows V, so V is what pip picks
        elif ceiling is not None and cmp_versions(current, ceiling) >= 0:
            current, exact_known = landing, True
        if current is not None and any(_version_is_excluded(current, ver) for ver in exclusions):
            # Only an exclusion covering the whole minor removes the landing; check it against the window.
            if (
                landing is not None
                and (cap is None or cmp_versions(landing, cap) <= 0)
                and (ceiling is None or cmp_versions(landing, ceiling) < 0)
                and (floor is None or cmp_versions(landing, floor) >= 0)
                and not any(_exclusion_covers_minor(landing, ver) for ver in exclusions)
                and not (
                    cap is not None
                    and cmp_versions(landing, cap) == 0
                    and any(_version_is_excluded(cap, ver) for ver in exclusions)
                )
            ):
                current, exact_known = landing, True
            else:
                current, exact_known = None, True
    return current, exact_known if current is not None else True


def rule_inst_003_peft_torchao(
    install_cell: str, colab: dict[str, str], file: str, cell_idx: int
) -> list[Finding]:
    findings: list[Finding] = []
    res = resolved_set(install_cell, colab)
    peft_v = res.get("peft")
    if not peft_v:
        return findings
    torchao_explicit = _install_cell_lower_bound(
        install_cell, "torchao", _marker_environment(colab)
    )
    torchao_resolved = torchao_explicit or res.get("torchao")
    for floor in PEFT_TORCHAO_FLOOR:
        if cmp_versions(peft_v, floor["trigger_peft"]) >= 0:
            if (
                torchao_resolved is None
                or cmp_versions(torchao_resolved, floor["torchao_floor"]) < 0
            ):
                findings.append(
                    Finding(
                        rule = "R-INST-003",
                        file = file,
                        cell = cell_idx,
                        severity = "error",
                        message = f"resolved peft=={peft_v} requires torchao>={floor['torchao_floor']}; install cell asserts torchao={torchao_resolved or '(none)'}",
                        hint = f'add `!pip install --no-deps --upgrade "torchao>={floor["torchao_floor"]}"` to the install cell',
                    )
                )
    return findings


def _codec_works_above(torch_floor: str, codec_minor: str) -> bool:
    """Is there ANY torch minor at or above `torch_floor` this codec minor can pair with?

    A floor is normally too weak to judge, since the row that applies depends on where pip lands,
    but not when every candidate is excluded: `torch>=2.11` with `torchcodec==0.10` fails on 2.11
    and on everything past it, whichever release pip picks."""
    if at_least(codec_minor, TORCHCODEC_ABI_STABLE_CODEC):
        return True
    return any(
        cmp_versions(row, torch_floor) >= 0 and codec_minor in minors
        for row, minors in TORCH_TORCHCODEC.items()
    )


def rule_inst_004_torchcodec_torch(
    install_cell: str, colab: dict[str, str], file: str, cell_idx: int
) -> list[Finding]:
    findings: list[Finding] = []
    res = resolved_set(install_cell, colab)
    environment = _marker_environment(colab)
    torch_v, torch_exact = _effective_version(install_cell, "torch", res.get("torch"), environment)
    codec_v, codec_exact = _effective_version(
        install_cell, "torchcodec", res.get("torchcodec"), environment
    )
    if not torch_v or not codec_v:
        return findings
    # torchcodec 0.12+ ABI-stable on torch>=2.11; an inexact prerelease floor admits the final.
    codec_clears_abi = at_least(codec_v, TORCHCODEC_ABI_STABLE_CODEC) or (
        not codec_exact and cmp_versions(version_minor(codec_v), TORCHCODEC_ABI_STABLE_CODEC) >= 0
    )
    if at_least(torch_v, TORCHCODEC_ABI_STABLE_TORCH) and codec_clears_abi:
        return findings  # ABI-stable pairing, not locked to one torch minor
    t_minor = version_minor(torch_v)
    c_minor = version_minor(codec_v)
    allowed = TORCH_TORCHCODEC.get(t_minor)
    if allowed is None:
        if not at_least(torch_v, TORCHCODEC_ABI_STABLE_TORCH):
            return findings  # torch older than the table — don't flag
        if not codec_exact and not at_least(c_minor, TORCHCODEC_ABI_STABLE_CODEC):
            return findings  # a newer codec above this floor would be ABI-stable and fine
        findings.append(
            Finding(
                rule = "R-INST-004",
                file = file,
                cell = cell_idx,
                severity = "error",
                message = f"torch=={torch_v} (minor {t_minor}) is incompatible with torchcodec=={codec_v} (minor {c_minor}); torchcodec <{TORCHCODEC_ABI_STABLE_CODEC} is built against a single older torch minor",
                hint = f"pin `torchcodec>={TORCHCODEC_ABI_STABLE_CODEC}.0` (the ABI-stable line, which targets torch >={TORCHCODEC_ABI_STABLE_TORCH})",
            )
        )
        return findings
    if not torch_exact:
        # The row depends on which torch the floor resolves to, unless no release above it fits.
        if codec_exact and not _codec_works_above(t_minor, c_minor):
            findings.append(
                Finding(
                    rule = "R-INST-004",
                    file = file,
                    cell = cell_idx,
                    severity = "error",
                    message = f"torch>={torch_v} is incompatible with torchcodec=={codec_v} (minor {c_minor}) at every torch minor the floor admits",
                    hint = f"pin `torchcodec>={TORCHCODEC_ABI_STABLE_CODEC}.0` (the ABI-stable line, which targets torch >={TORCHCODEC_ABI_STABLE_TORCH})",
                )
            )
        return findings
    if not codec_exact and cmp_versions(c_minor, sorted(allowed)[-1]) <= 0:
        return findings
    if c_minor not in allowed:
        findings.append(
            Finding(
                rule = "R-INST-004",
                file = file,
                cell = cell_idx,
                severity = "error",
                message = f"torch=={torch_v} (minor {t_minor}) is incompatible with torchcodec=={codec_v} (minor {c_minor}); compatible minors: {sorted(allowed)}",
                hint = f"pin `torchcodec=={sorted(allowed)[-1]}` (or remove the explicit pin and let pip resolve)",
            )
        )
    return findings


def rule_inst_005_transformers_tokenizers(
    install_cell: str, colab: dict[str, str], file: str, cell_idx: int
) -> list[Finding]:
    """Fires only when transformers is installed with `--no-deps` (otherwise pip resolves tokenizers transitively and flagging would be a false positive). Targets the PR #261b/#264 pattern: `--no-deps transformers==X` next to a Colab `tokenizers` outside transformers's window."""
    findings: list[Finding] = []
    res = resolved_set(install_cell, colab)
    tf = res.get("transformers")
    tok = res.get("tokenizers")
    if not tf:
        return findings
    tokenizers_removed = tok is None and _removed_by_cell(
        install_cell, "tokenizers", _marker_environment(colab)
    )
    if tok is None and not tokenizers_removed:
        return findings
    environment = _marker_environment(colab)
    transformers_line_no_deps = False
    for inv in unconditional_pip_invocations(install_cell):
        for raw in inv.packages:
            sp = parse_spec(raw)
            if sp is None or sp.name != "transformers":
                continue
            if explicit_pin(sp) is None or not _requirement_applies(raw, environment):
                continue
            if "--no-deps" in inv.flags:
                transformers_line_no_deps = True
                break
        if transformers_line_no_deps:
            break
    if not transformers_line_no_deps:
        return findings
    spec_str, ops = transitive_constraint("transformers", tf, "tokenizers")
    if not ops:
        return findings
    if tokenizers_removed:
        findings.append(
            Finding(
                rule = "R-INST-005",
                file = file,
                cell = cell_idx,
                severity = "error",
                message = f"`--no-deps transformers=={tf}` requires tokenizers {spec_str}, and this cell uninstalls it",
                hint = "drop the `pip uninstall tokenizers` or reinstall it inside the window",
            )
        )
        return findings
    if not constraint_satisfied(tok, ops):
        findings.append(
            Finding(
                rule = "R-INST-005",
                file = file,
                cell = cell_idx,
                severity = "error",
                message = f"`--no-deps transformers=={tf}` skips pip's transitive resolver; resolved tokenizers={tok} violates {spec_str}",
                hint = f'pin `"tokenizers{spec_str}"` (or the matching window) on the same `--no-deps` line',
            )
        )
    return findings


_RE_DOUBLE_BANG = re.compile(r"^[ \t]*!{2,}\s*pip\b", re.MULTILINE)


def rule_inst_006_double_bang(install_cell: str, file: str, cell_idx: int) -> list[Finding]:
    findings: list[Finding] = []
    for m in _RE_DOUBLE_BANG.finditer(install_cell):
        line_no = install_cell.count("\n", 0, m.start()) + 1
        findings.append(
            Finding(
                rule = "R-INST-006",
                file = file,
                cell = cell_idx,
                line = line_no,
                severity = "warning",
                message = "double-bang `!!pip` runs in a subshell; almost always a typo for `!pip`",
                hint = "use a single `!`",
            )
        )
    return findings


# ----- AST-level rules over user-facing cells ----- #
class _APIScanner(ast.NodeVisitor):
    """Scan user-facing code cells for known deprecated patterns. R-API-001 (`for_training`/`for_inference`) is intentionally absent: those helpers are still live as of 2026-05 (PR #221 removed them cosmetically, not as a deprecation). R-API-004 catches actual removals dynamically."""

    def __init__(self, file: str, cell_idx: int):
        self.file = file
        self.cell_idx = cell_idx
        self.findings: list[Finding] = []

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == "SFTConfig":
            for kw in node.keywords:
                if (
                    kw.arg == "optim"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "adamw_torch_fused"
                ):
                    self.findings.append(
                        Finding(
                            rule = "R-API-003",
                            file = self.file,
                            cell = self.cell_idx,
                            line = kw.value.lineno,
                            severity = "warning",
                            message = "`optim='adamw_torch_fused'` is suboptimal under Unsloth's memory-efficient training",
                            hint = 'use `optim="adamw_8bit"` (or `"paged_adamw_8bit"` for GRPO)',
                        )
                    )
        self.generic_visit(node)


def scan_user_cells(nb: dict[str, Any], file: str) -> list[Finding]:
    findings: list[Finding] = []
    install_idxs = {i for i, _ in install_cells(nb)}
    for i, src in code_cells(nb):
        if i in install_idxs:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        scanner = _APIScanner(file = file, cell_idx = i)
        scanner.visit(tree)
        findings.extend(scanner.findings)
    return findings


# ----- DONT_UPDATE_EXCEPTIONS coverage ----- #
POLICY_CLAUSES_DEFAULT = [
    (
        "torchao-floor",
        re.compile(r"torchao>=0\.16\.0"),
        lambda cell: bool(re.search(r"\bpeft\b", cell)),
    ),
    (
        "tokenizers-window",
        re.compile(r"tokenizers>=0\.22\.0,<=0\.23\.0"),
        lambda cell: bool(re.search(r"--no-deps[^\n]*transformers==", cell)),
    ),
]


def extract_policy_clauses(update_script: pathlib.Path) -> list[tuple[str, re.Pattern[str], Any]]:
    """Best-effort scan of update_all_notebooks.py for canonical phrases; falls back to POLICY_CLAUSES_DEFAULT (which we use directly today). The permissive regexes avoid false positives on template rewords."""
    return list(POLICY_CLAUSES_DEFAULT)


def rule_l12_exceptions_coverage(notebooks_dir: pathlib.Path) -> list[Finding]:
    findings: list[Finding] = []
    update_script = notebooks_dir / "update_all_notebooks.py"
    exceptions = _extract_dont_update_exceptions(update_script)
    clauses = extract_policy_clauses(update_script)
    for name in exceptions:
        path = notebooks_dir / "nb" / name
        if not path.is_file():
            continue
        nb = load_notebook(path)
        for idx, cell in install_cells(nb):
            # install_cells is a text heuristic; `!echo "pip install x"` runs no pip.
            if not any(True for _ in iter_pip_invocations(cell)):
                continue
            for cid, pat, applies in clauses:
                if not applies(cell):
                    continue
                if not pat.search(cell):
                    findings.append(
                        Finding(
                            rule = "R-EXC-001",
                            file = str(path),
                            cell = idx,
                            severity = "error",
                            message = f"DONT_UPDATE_EXCEPTIONS notebook missing policy clause `{cid}` (pattern {pat.pattern!r})",
                            hint = f"add the matching install line; the regenerator can't reach this notebook",
                        )
                    )
    return findings


def _extract_dont_update_exceptions(update_script: pathlib.Path) -> list[str]:
    if not update_script.is_file():
        return []
    src = update_script.read_text(encoding = "utf-8")
    m = re.search(r"DONT_UPDATE_EXCEPTIONS\s*=\s*\[(.*?)\]", src, re.DOTALL)
    if not m:
        return []
    out: list[str] = []
    for line in m.group(1).splitlines():
        m2 = re.match(r'\s*"([^"]+\.ipynb)"', line)
        if m2:
            out.append(m2.group(1))
    return out


# ----- Drift ----- #
def cmd_drift(args: argparse.Namespace) -> int:
    nbdir = pathlib.Path(args.notebooks_dir).resolve()
    update_script = nbdir / "update_all_notebooks.py"
    if not update_script.is_file():
        print(f"FAIL: {update_script} not found", file = sys.stderr)
        return 2
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd = nbdir).decode().strip()
    subprocess.run(
        ["git", "-C", str(nbdir), "stash", "--include-untracked"],
        check = False,
        capture_output = True,
    )
    # try/finally so the stash pop runs even on SystemExit or KeyboardInterrupt.
    findings: list[Finding] = []
    rc: int
    try:
        try:
            proc = subprocess.run(
                [sys.executable, str(update_script)],
                cwd = nbdir,
                capture_output = True,
                text = True,
                timeout = 600,
            )
        except subprocess.TimeoutExpired:
            print(
                "FAIL: update_all_notebooks.py timed out (>600s)",
                file = sys.stderr,
            )
            rc = 2
        else:
            if proc.returncode != 0:
                print(
                    f"FAIL: update_all_notebooks.py exited {proc.returncode}",
                    file = sys.stderr,
                )
                sys.stderr.write(proc.stderr[-2000:])
                rc = 2
            else:
                diff_proc = subprocess.run(
                    ["git", "-C", str(nbdir), "diff", "--stat"],
                    capture_output = True,
                    text = True,
                )
                if diff_proc.stdout.strip():
                    for line in diff_proc.stdout.splitlines():
                        findings.append(
                            Finding(
                                rule = "R-DRIFT-001",
                                file = line.strip(),
                                severity = "error",
                                message = "generator-vs-checked-in drift",
                                hint = "run `python update_all_notebooks.py` and commit the diff",
                            )
                        )
                rc = 0 if not findings else 1
    finally:
        subprocess.run(
            ["git", "-C", str(nbdir), "checkout", "."],
            check = False,
            capture_output = True,
        )
        subprocess.run(
            ["git", "-C", str(nbdir), "stash", "pop"],
            check = False,
            capture_output = True,
        )
    _emit(findings)
    return rc


# ----- Convert ----- #
def cmd_convert(args: argparse.Namespace) -> int:
    nbdir = pathlib.Path(args.notebooks_dir).resolve()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents = True, exist_ok = True)
    converter = HERE / "notebook_to_python.py"
    if not converter.is_file():
        print(f"FAIL: {converter} not found", file = sys.stderr)
        return 2
    notebooks = list(iter_notebooks(nbdir, include_templates = True))
    failed: list[Finding] = []
    BATCH = 32
    for i in range(0, len(notebooks), BATCH):
        chunk = notebooks[i : i + BATCH]
        proc = subprocess.run(
            [sys.executable, str(converter), "-o", str(out), *map(str, chunk)],
            capture_output = True,
            text = True,
        )
        if proc.returncode != 0:
            for nb in chunk:
                failed.append(
                    Finding(
                        rule = "R-CONV-001",
                        file = str(nb),
                        severity = "error",
                        message = "notebook_to_python.py failed for this notebook",
                        hint = proc.stderr[-200:].strip(),
                    )
                )
    print(f"converted {len(notebooks) - len(failed)}/{len(notebooks)} notebooks to {out}")
    _emit(failed)
    return 0 if not failed else 1


# ----- Lint (combined) ----- #
def cmd_lint(args: argparse.Namespace) -> int:
    nbdir = pathlib.Path(args.notebooks_dir).resolve()
    colab_path = pathlib.Path(args.colab_pin).resolve() if args.colab_pin else COLAB_FALLBACK_FILE
    _set_colab_oracle_dir(colab_path.parent)
    colab = parse_pip_freeze(colab_path)
    if not colab:
        print(
            f"WARN: Colab pip-freeze empty / missing at {colab_path}; using empty oracle",
            file = sys.stderr,
        )

    findings: list[Finding] = []
    notebooks = list(iter_notebooks(nbdir))
    for path in notebooks:
        try:
            nb = load_notebook(path)
        except (json.JSONDecodeError, OSError) as e:
            findings.append(
                Finding(
                    rule = "R-CONV-002",
                    file = str(path),
                    severity = "error",
                    message = f"notebook unreadable: {e}",
                )
            )
            continue
        rel = str(path.relative_to(nbdir))
        env = target_environment(rel)
        oracle = colab if env == "colab" else {}
        cells = install_cells(nb)
        for idx, cell in cells:
            findings += rule_inst_001_git_plus(cell, rel, idx)
            findings += rule_inst_006_double_bang(cell, rel, idx)
        # Install steps may span cells, so merge before resolving. Every code cell joins the
        # merge, so a rebinding in a Python-only cell between install cells resolves too.
        # The boundary line keeps a cell magic body in its own cell for the Python reads.
        merged = f"\n{_CELL_BOUNDARY}\n".join(c for _, c in code_cells(nb))
        # Compat rules replay only unconditional invocations; R-INST-001 already saw conditional ones.
        if not any(True for _ in unconditional_pip_invocations(merged)):
            merged = ""
        if env == "colab" and merged:
            first_cell = cells[0][0] if cells else None
            findings += rule_inst_003_peft_torchao(merged, oracle, rel, first_cell)
            findings += rule_inst_004_torchcodec_torch(merged, oracle, rel, first_cell)
            findings += rule_inst_005_transformers_tokenizers(merged, oracle, rel, first_cell)
            if not args.no_pypi:
                findings += rule_inst_002_no_deps_transitive(merged, oracle, rel, first_cell)
        findings += scan_user_cells(nb, rel)
    _emit(findings)
    return 0 if not any(f.severity == "error" for f in findings) else 1


# ----- Exceptions coverage ----- #
def cmd_exceptions(args: argparse.Namespace) -> int:
    findings = rule_l12_exceptions_coverage(pathlib.Path(args.notebooks_dir).resolve())
    _emit(findings)
    return 0 if not findings else 1


# ----- API surface scan ----- #


def cmd_api(args: argparse.Namespace) -> int:
    surface_path = pathlib.Path(args.surface).resolve()
    if not surface_path.is_file():
        print(
            f"FAIL: {surface_path} not found; run dump-api-surface first",
            file = sys.stderr,
        )
        return 2
    surface = json.loads(surface_path.read_text())
    converted = pathlib.Path(args.converted_dir).resolve()
    findings: list[Finding] = []
    fast_models = (
        set(surface.get("FastVisionModel", []))
        | set(surface.get("FastLanguageModel", []))
        | set(surface.get("FastModel", []))
    )
    for py in sorted(converted.glob("*.py")):
        try:
            tree = ast.parse(py.read_text(encoding = "utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                base = node.func.value
                if isinstance(base, ast.Name) and base.id in (
                    "FastVisionModel",
                    "FastLanguageModel",
                    "FastModel",
                ):
                    surface_set = set(surface.get(base.id, []))
                    if surface_set and node.func.attr not in surface_set:
                        findings.append(
                            Finding(
                                rule = "R-API-004",
                                file = str(py.name),
                                line = node.lineno,
                                severity = "error",
                                message = f"`{base.id}.{node.func.attr}` is not in the live API surface for the pinned unsloth tag",
                                hint = "check the unsloth changelog for a renamed/removed API",
                            )
                        )
    _emit(findings)
    return 0 if not findings else 1


# ----- Orchestrator ----- #
def cmd_all(args: argparse.Namespace) -> int:
    rcs: list[int] = []
    rcs.append(cmd_drift(argparse.Namespace(notebooks_dir = args.notebooks_dir)))
    rcs.append(
        cmd_lint(
            argparse.Namespace(
                notebooks_dir = args.notebooks_dir,
                colab_pin = args.colab_pin,
                no_pypi = args.no_pypi,
            )
        )
    )
    rcs.append(cmd_exceptions(argparse.Namespace(notebooks_dir = args.notebooks_dir)))
    return 0 if all(rc == 0 for rc in rcs) else 1


def _fetch_oracle(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout = 15) as r:
            return r.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        print(f"FAIL: could not fetch {url}: {e}", file = sys.stderr)
        return None


# The R-INST rules seed on these, so a truncated payload is refused.
_COLAB_PIP_REQUIRED = frozenset(
    {"torch", "torchcodec", "peft", "torchao", "transformers", "tokenizers"}
)


def _oracle_payload_is_usable(upstream_name: str, data: bytes) -> bool:
    """Does a freshly fetched oracle still carry what a rule reads out of it?"""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    parsed = _COLAB_ORACLE_PARSERS[upstream_name](text)
    if upstream_name == COLAB_STRICT_ORACLE and not _COLAB_PIP_REQUIRED <= parsed.keys():
        return False
    return all(
        _strict_key_usable(upstream_name, key, parsed)
        for key in COLAB_STRICT_ORACLE_KEYS.get(upstream_name, frozenset())
    )


def cmd_refresh_colab(args: argparse.Namespace) -> int:
    """Pull the latest Colab pip-freeze.gpu.txt and write to disk. --all refreshes every oracle file into --snapshot-dir instead, which is how a colab-diff drift report is acknowledged in one command."""
    if args.all:
        snapshot_dir = pathlib.Path(args.snapshot_dir).resolve()
        # Fetch all before writing, so a transient failure cannot leave mixed generations.
        payloads: dict[str, bytes] = {}
        skipped: list[str] = []
        for upstream_name, snapshot_name in COLAB_ORACLE_FILES.items():
            rule_bearing = (
                upstream_name == COLAB_STRICT_ORACLE or upstream_name in COLAB_STRICT_ORACLE_KEYS
            )
            data = _fetch_oracle(COLAB_ORACLE_BASE_URL + upstream_name)
            reason = None
            if data is None:
                reason = "could not be fetched"
            elif rule_bearing and not _oracle_payload_is_usable(upstream_name, data):
                # A payload the rules cannot read would leave both diff sides equally empty.
                reason = "carries no key the rules can read"
            if reason is None:
                payloads[snapshot_name] = data
                continue
            if rule_bearing:
                print(
                    f"FAIL: refresh-colab --all: {upstream_name} {reason}; "
                    "no snapshot was written",
                    file = sys.stderr,
                )
                return 2
            # Advisory oracle: keep the stale snapshot on a transient upstream failure.
            print(f"::notice::skipping {upstream_name}: {reason}")
            skipped.append(upstream_name)
        snapshot_dir.mkdir(parents = True, exist_ok = True)
        # Atomic: copy aside first; restoring by rewrite needs the space the failure lacked.
        preserved: dict[str, pathlib.Path] = {}
        for name in payloads:
            live = snapshot_dir / name
            if live.is_file():
                keep = snapshot_dir / f".{name}.rollback"
                shutil.copy2(live, keep)
                preserved[name] = keep
        written: list[str] = []
        try:
            for snapshot_name, data in payloads.items():
                _atomic_write_bytes(snapshot_dir / snapshot_name, data)
                written.append(snapshot_name)
        except OSError as e:
            for snapshot_name in written:
                keep = preserved.get(snapshot_name)
                if keep is not None:
                    os.replace(keep, snapshot_dir / snapshot_name)
                else:
                    (snapshot_dir / snapshot_name).unlink(missing_ok = True)
            print(
                f"FAIL: refresh-colab --all could not write the snapshot set ({e}); "
                "the committed one was restored",
                file = sys.stderr,
            )
            return 2
        finally:
            for keep in preserved.values():
                keep.unlink(missing_ok = True)
        for snapshot_name in written:
            size = len(payloads[snapshot_name])
            print(f"wrote {size} bytes to {snapshot_dir / snapshot_name}")
        if skipped:
            print(f"left as committed: {', '.join(skipped)}")
        return 0
    out = pathlib.Path(args.out).resolve()
    out.parent.mkdir(parents = True, exist_ok = True)
    data = _fetch_oracle(COLAB_PIP_FREEZE_URL)
    if data is None:
        return 2
    _atomic_write_bytes(out, data)
    print(f"wrote {len(data)} bytes to {out}")
    return 0


def _parse_pip_lines(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9._-]+)\s*==\s*(.+?)\s*(;.*)?$", line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def _parse_apt_lines(text: str) -> dict[str, str]:
    """`pkg/release,now ver arch [installed[,automatic]]` -> {pkg: ver}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == "Listing...":
            continue
        m = re.match(r"^([^/\s]+)/\S+\s+(\S+)\s+\S+\s+\[installed", line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def _parse_os_lines(text: str) -> dict[str, str]:
    """Free-form `<tool> <version>` lines -> {tool_lower: rest}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0].lower()] = parts[1]
        else:
            out[parts[0].lower()] = ""
    return out


_COLAB_ORACLE_PARSERS = {
    "pip-freeze.gpu.txt": _parse_pip_lines,
    "apt-list-gpu.txt": _parse_apt_lines,
    "os-info-gpu.txt": _parse_os_lines,
}


def _diff_oracle(
    upstream: dict[str, str], snapshot: dict[str, str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Return (new, removed, changed). new/removed are (key, value); changed is (key, old, new)."""
    new = sorted((k, upstream[k]) for k in upstream.keys() - snapshot.keys())
    removed = sorted((k, snapshot[k]) for k in snapshot.keys() - upstream.keys())
    changed = sorted(
        (k, snapshot[k], upstream[k])
        for k in upstream.keys() & snapshot.keys()
        if upstream[k] != snapshot[k]
    )
    return new, removed, changed


# Expected value shape per oracle key, so a reformat cannot quietly disable markers.
_STRICT_KEY_VALUE_RE: dict[tuple[str, str], "re.Pattern[str]"] = {
    # Matches what _COLAB_PYTHON_RE reads, prerelease included.
    ("os-info-gpu.txt", "python"): re.compile(
        r"^\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\s|$)"
    ),
}


def _strict_key_usable(oracle: str, key: str, parsed: dict[str, str]) -> bool:
    """Is the key present AND holding a value its consumer can actually read?"""
    if key not in parsed:
        return False
    pattern = _STRICT_KEY_VALUE_RE.get((oracle, key))
    return pattern is None or pattern.search(parsed[key]) is not None


def cmd_colab_diff(args: argparse.Namespace) -> int:
    """Diff each Colab oracle file against its committed snapshot and print NEW/REMOVED/CHANGED. Advisory (rc=0) by default; --strict makes drift in the rule-bearing oracle (COLAB_STRICT_ORACLE) rc=1 so the daily cron fails loudly on upstream rotation."""
    snapshot_dir = pathlib.Path(args.snapshot_dir).resolve()
    any_diff = False
    strict_diff = False
    for upstream_name, snapshot_name in COLAB_ORACLE_FILES.items():
        url = COLAB_ORACLE_BASE_URL + upstream_name
        snap_path = snapshot_dir / snapshot_name
        try:
            with urllib.request.urlopen(url, timeout = 15) as r:
                upstream_text = r.read().decode("utf-8", errors = "replace")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if upstream_name == COLAB_STRICT_ORACLE or upstream_name in COLAB_STRICT_ORACLE_KEYS:
                # Not compared does not mean no drift.
                any_diff = True
                strict_diff = True
                print(f"::error::colab-diff: could not fetch {url}: {e}")
            else:
                print(f"::warning::colab-diff: could not fetch {url}: {e}")
            continue
        if not snap_path.exists():
            # Check strict keys before the continue, or --strict passes on a missing snapshot.
            strict_file = upstream_name == COLAB_STRICT_ORACLE
            strict_keys = COLAB_STRICT_ORACLE_KEYS.get(upstream_name, frozenset())
            if strict_file or strict_keys:
                any_diff = True
                strict_diff = True
                print(f"::error::colab-diff: no committed snapshot at {snap_path}")
                if strict_keys:
                    print(f"  (rule-bearing key(s) unavailable: {', '.join(sorted(strict_keys))})")
            else:
                print(f"::warning::colab-diff: no committed snapshot at {snap_path}; skipping")
            continue
        snapshot_text = snap_path.read_text(encoding = "utf-8", errors = "replace")
        parser = _COLAB_ORACLE_PARSERS[upstream_name]
        upstream = parser(upstream_text)
        snapshot = parser(snapshot_text)
        new, removed, changed = _diff_oracle(upstream, snapshot)
        n = len(new) + len(removed) + len(changed)
        print(
            f"\n=== {upstream_name}: "
            f"upstream={len(upstream)} snapshot={len(snapshot)} "
            f"diff={n} (new={len(new)} removed={len(removed)} changed={len(changed)}) ==="
        )
        strict_keys = COLAB_STRICT_ORACLE_KEYS.get(upstream_name, frozenset())
        # Strict keys must be present in both, not merely equal.
        missing_keys = sorted(
            k
            for k in strict_keys
            if not _strict_key_usable(upstream_name, k, upstream)
            or not _strict_key_usable(upstream_name, k, snapshot)
        )
        if missing_keys:
            any_diff = True
            strict_diff = True
            print(
                f"::error::colab-diff: {upstream_name} has no readable "
                f"{', '.join(missing_keys)} value; its parser needs updating"
            )
        if not n:
            if not missing_keys:
                print("  no drift")
            continue
        any_diff = True
        drifted_strict_keys = sorted(
            strict_keys.intersection(
                [k for k, _ in new] + [k for k, _ in removed] + [k for k, _, _ in changed]
            )
        )
        if upstream_name == COLAB_STRICT_ORACLE:
            strict_diff = True
        elif drifted_strict_keys:
            strict_diff = True
            print(f"  (rule-bearing key drifted: {', '.join(drifted_strict_keys)})")
        # Every pip-oracle package is rule-bearing, so name --full in the elision.
        cap_new = len(new) if args.full else 50
        cap_removed = len(removed) if args.full else 50
        cap_changed = len(changed) if args.full else 80
        for k, v in new[:cap_new]:
            print(f"  NEW      {k}=={v}")
        if len(new) > cap_new:
            print(f"  ...and {len(new) - cap_new} more new entries (--full to list them)")
        for k, v in removed[:cap_removed]:
            print(f"  REMOVED  {k} (was {v})")
        if len(removed) > cap_removed:
            print(
                f"  ...and {len(removed) - cap_removed} more removed entries (--full to list them)"
            )
        for k, old, ver in changed[:cap_changed]:
            print(f"  CHANGED  {k}: {old} -> {ver}")
        if len(changed) > cap_changed:
            print(
                f"  ...and {len(changed) - cap_changed} more changed entries (--full to list them)"
            )
    if strict_diff and args.strict:
        print(
            "\n::error::A rule-bearing Colab oracle drifted from its committed "
            "snapshot; run `notebook_validator.py refresh-colab --all "
            "--snapshot-dir scripts/data` to acknowledge.",
            file = sys.stderr,
        )
        return 1
    if any_diff:
        print(
            "\n::notice::Colab oracle drifted; run `notebook_validator.py "
            "refresh-colab --all --snapshot-dir scripts/data` at your convenience."
        )
    return 0


# ----- Helpers ----- #


def _emit(findings: list[Finding]) -> None:
    n_err = sum(1 for f in findings if f.severity == "error")
    n_warn = sum(1 for f in findings if f.severity == "warning")
    for f in findings:
        print(json.dumps(f.to_dict(), separators = (",", ":")))
    print(f"# total: {n_err} errors, {n_warn} warnings", file = sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog = "notebook_validator")
    sub = p.add_subparsers(dest = "cmd", required = True)

    pa = sub.add_parser("drift")
    pa.add_argument("--notebooks-dir", required = True)

    pa = sub.add_parser("convert")
    pa.add_argument("--notebooks-dir", required = True)
    pa.add_argument("--out", required = True)

    pa = sub.add_parser("lint")
    pa.add_argument("--notebooks-dir", required = True)
    pa.add_argument("--colab-pin", default = None)
    pa.add_argument(
        "--no-pypi",
        action = "store_true",
        help = "skip rules that require live PyPI metadata fetches",
    )

    pa = sub.add_parser("exceptions")
    pa.add_argument("--notebooks-dir", required = True)

    pa = sub.add_parser("api")
    pa.add_argument("--converted-dir", required = True)
    pa.add_argument("--surface", required = True)

    pa = sub.add_parser("all")
    pa.add_argument("--notebooks-dir", required = True)
    pa.add_argument("--colab-pin", default = None)
    pa.add_argument("--no-pypi", action = "store_true")

    pa = sub.add_parser("refresh-colab")
    pa.add_argument("--out", default = str(COLAB_FALLBACK_FILE))
    pa.add_argument(
        "--all",
        action = "store_true",
        help = "refresh every oracle file into --snapshot-dir, not just pip-freeze",
    )
    pa.add_argument("--snapshot-dir", default = str(DATA_DIR))

    pa = sub.add_parser("colab-diff")
    pa.add_argument("--snapshot-dir", default = str(DATA_DIR))
    pa.add_argument(
        "--strict",
        action = "store_true",
        help = f"exit 1 on {COLAB_STRICT_ORACLE} drift (default: advisory; exit 0)",
    )
    pa.add_argument(
        "--full",
        action = "store_true",
        help = "print every drifted entry instead of capping each list",
    )

    args = p.parse_args(argv)
    return {
        "drift": cmd_drift,
        "convert": cmd_convert,
        "lint": cmd_lint,
        "exceptions": cmd_exceptions,
        "api": cmd_api,
        "all": cmd_all,
        "refresh-colab": cmd_refresh_colab,
        "colab-diff": cmd_colab_diff,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
