# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO reward library: ``rewards/<name>/REWARD.md`` folders and the rule-reward evaluator.

Rule rewards are pure data, so an imported one runs no user code. ``kind: python`` rewards are a
Python function in the body, run by ``python_rewards`` in a sandboxed worker, never in this process.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import threading
import time
import unicodedata
import zipfile
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Optional

import yaml

try:
    import re._constants as _sre
    import re._parser as _sre_parse
except ImportError:  # pragma: no cover  (Python < 3.11)
    import sre_constants as _sre
    import sre_parse as _sre_parse

try:  # regex takes a per-call timeout; a user pattern must not stall a GRPO step or the server
    import regex as _rx
except ImportError:  # pragma: no cover
    _rx = None

MAX_REWARD_MD_BYTES = 64 * 1024
MAX_REWARDS_PER_ROOT = 500
MAX_REWARD_ZIP_BYTES = MAX_REWARD_MD_BYTES * MAX_REWARDS_PER_ROOT
MAX_PATTERN_CHARS = 2_000
# regex compiles {n} repeats by unrolling them, nested counts multiplying.
MAX_PATTERN_EXPANSION = 10_000
RULE_TYPES = ("regex", "exact_match", "numeric", "json_schema", "length")
NORMALIZERS = ("strip", "lower", "remove_commas", "remove_currency", "collapse_spaces")
# GSM8K-style answers often carry a unit sign ("$18"); it must not decide the score.
_CURRENCY_RE = re.compile(r"[$\u00a2-\u00a5\u20a0-\u20bf]")

_BUNDLED_ROOT = Path(__file__).with_name("bundled_rewards")
_MANAGED_DIR = "rewards"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_LOCK = threading.RLock()


class RewardError(ValueError):
    pass


class RewardNotFoundError(RewardError):
    pass


class RewardExistsError(RewardError):
    pass


def normalize_reward_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", str(name or "")).strip().lower()
    if not _NAME_RE.fullmatch(name):
        raise RewardError(
            "Reward names use lowercase letters, digits and hyphens (max 64 characters)."
        )
    return name


def _user_root() -> Path:
    # account_path refuses a library swapped for a link out of the account's workspace.
    from utils.paths.storage_roots import account_path
    try:
        return account_path(_MANAGED_DIR)
    except ValueError as exc:
        raise RewardError("The reward library is a link outside this account's workspace.") from exc


def _split_markdown(raw: str) -> tuple[dict, dict]:
    if len(raw.encode("utf-8")) > MAX_REWARD_MD_BYTES:
        raise RewardError("REWARD.md exceeds the 64 KB limit.")
    raw = raw.replace("\r\n", "\n")
    if not raw.startswith("---"):
        raise RewardError("REWARD.md must start with YAML frontmatter.")
    parts = raw.split("\n---", 1)
    if len(parts) != 2:
        raise RewardError("REWARD.md YAML frontmatter is not closed.")
    head, body = parts[0][3:], parts[1]
    try:
        meta = yaml.load(head, Loader = _NoAliasLoader) or {}
        # A Python body is code, not YAML.
        if isinstance(meta, dict) and meta.get("kind") == "python":
            return meta, {"code": body.lstrip("-").strip("\n")}
        rule = yaml.load(body.lstrip("-\n"), Loader = _NoAliasLoader) or {}
    except (yaml.YAMLError, RecursionError) as exc:  # deep [[[ nesting overflows the composer
        raise RewardError("REWARD.md contains invalid YAML.") from exc
    if not isinstance(meta, dict) or not isinstance(rule, dict):
        raise RewardError("REWARD.md frontmatter and body must both be mappings.")
    return meta, rule


class _NoAliasLoader(yaml.SafeLoader):
    """Aliases let a few hundred bytes expand without bound. A merge key (<<) of an inline mapping
    still parses; one that merges an alias is refused with the alias."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent):
            raise RewardError(
                "REWARD.md cannot use YAML aliases (*name), including merge keys built on them."
            )
        return super().compose_node(parent, index)


def _number(value: Any, field: str) -> float:
    try:
        # An integer past the float range raises instead of reading as infinite.
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        finite = numeric and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise RewardError(f"{field} must be a finite number.")
    return float(value)


def _validate_extract(extract: Any) -> Optional[dict]:
    if extract is None:
        return None
    if not isinstance(extract, dict):
        raise RewardError("extract must be a mapping.")
    # Two steps (or a misspelled one) would score a different text than the rule says.
    if len(extract) != 1 or not ("between" in extract or "regex" in extract):
        raise RewardError("extract takes exactly one of 'between' or 'regex'.")
    if "between" in extract:
        pair = extract["between"]
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(p, str) and p for p in pair)
        ):
            raise RewardError("extract.between takes two non-empty strings.")
        return {"between": pair}
    _compile(extract["regex"])
    return {"regex": extract["regex"]}


# Names TRL passes to rewards itself, or schema keys it reinterprets; a column cannot use them.
_TRL_REWARD_ARGS = frozenset(
    {"prompt", "prompts", "completion", "completions", "completion_ids", "trainer_state"}
    | {"chosen", "rejected", "messages", "label", "image", "images"}
)

MATCH_TIMEOUT_S = 1.0
# One score's regex calls (extract, match, stripped retry) share MATCH_TIMEOUT_S between them.
_MATCH_DEADLINE: ContextVar[Optional[float]] = ContextVar("reward_match_deadline", default = None)


def _expanded_size(parsed) -> int:
    total = 0
    for op, av in parsed:
        count = 1
        if op in (_sre.MAX_REPEAT, _sre.MIN_REPEAT, getattr(_sre, "POSSESSIVE_REPEAT", None)):
            low, high, av = av
            count = max(low if high == _sre.MAXREPEAT else high, 1)
        stack, inner = [av], 0
        while stack:
            item = stack.pop()
            if isinstance(item, _sre_parse.SubPattern):
                inner += _expanded_size(item)
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        total += count * max(inner, 1)
        if total > MAX_PATTERN_EXPANSION:
            break
    return total


def _check_expansion(pattern: str) -> None:
    try:
        size = _expanded_size(_sre_parse.parse(pattern, re.DOTALL | re.MULTILINE))
    except re.error as exc:
        raise RewardError(f"Invalid regex: {exc}") from exc
    except RecursionError as exc:  # a few hundred nested groups overflow the parser
        raise RewardError("Regex groups are nested too deeply.") from exc
    if size > MAX_PATTERN_EXPANSION:
        raise RewardError("Regex repeat counts are too large; use * or + for long runs.")


def _match(
    pattern: str,
    text: str,
    fullmatch: bool = False,
    explanation: Optional[dict] = None,
):
    if _rx is None:
        raise RewardError(_NO_REGEX_MODULE)
    _check_expansion(pattern)
    deadline = _MATCH_DEADLINE.get()
    timeout = MATCH_TIMEOUT_S if deadline is None else deadline - time.monotonic()
    if timeout <= 0:
        if explanation is not None:
            explanation["reason"] = "regex_timeout"
        return None
    try:
        compiled = _rx.compile(pattern, _rx.DOTALL | _rx.MULTILINE)
        if fullmatch:
            return compiled.fullmatch(text, timeout = timeout)
        return compiled.search(text, timeout = timeout)
    except TimeoutError:
        if explanation is not None:
            explanation["reason"] = "regex_timeout"
        return None
    except RecursionError:  # a deeper call stack than validation had
        return None


_NO_REGEX_MODULE = "Regex rules need the 'regex' package, which bounds each match; it is missing from this install."


def _compile(pattern: Any) -> re.Pattern:
    if _rx is None:
        raise RewardError(_NO_REGEX_MODULE)
    if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_PATTERN_CHARS:
        raise RewardError(f"pattern must be a non-empty string under {MAX_PATTERN_CHARS} chars.")
    _check_expansion(pattern)
    try:
        compiled = re.compile(pattern, re.DOTALL | re.MULTILINE)
        # Scoring runs on regex, whose parser overflows on shallower nesting than re's.
        _rx.compile(pattern, _rx.DOTALL | _rx.MULTILINE)
    except (re.error, _rx.error) as exc:
        raise RewardError(f"Invalid regex: {exc}") from exc
    except RecursionError as exc:
        raise RewardError("Regex groups are nested too deeply.") from exc
    return compiled


# Weighted and summed in preview and training; a bound keeps every total finite.
MAX_SCORE = 1_000_000.0


def _score_number(value: Any, field: str) -> float:
    number = _number(value, field)
    if abs(number) > MAX_SCORE:
        raise RewardError(f"{field} must be between -{MAX_SCORE:,.0f} and {MAX_SCORE:,.0f}.")
    return number


def _validate_score(score: Any, keys: Iterable[str]) -> dict:
    if not isinstance(score, dict):
        raise RewardError("score must be a mapping.")
    # A misspelled key would silently score 0.0 for the one it meant.
    unknown = [str(k) for k in score if k not in keys]
    if unknown:
        raise RewardError(f"score.{unknown[0]} is not a score key; use {', '.join(keys)}.")
    return {k: _score_number(score.get(k, 0.0), f"score.{k}") for k in keys}


def validate_rule(rule: dict) -> dict:
    kind = rule.get("type")
    if kind not in RULE_TYPES:
        raise RewardError(f"type must be one of {', '.join(RULE_TYPES)}.")
    out: dict[str, Any] = {"type": kind}
    if kind == "regex":
        _compile(rule.get("pattern"))
        out["pattern"] = rule["pattern"]
        mode = rule.get("mode", "fullmatch")
        if mode not in ("fullmatch", "search"):
            raise RewardError("regex mode must be 'fullmatch' or 'search'.")
        out["mode"] = mode
        if rule.get("extract") is not None:
            out["extract"] = _validate_extract(rule["extract"])
        out["score"] = _validate_score(rule.get("score", {}), ("match", "miss"))
    elif kind in ("exact_match", "numeric"):
        out["extract"] = _validate_extract(rule.get("extract"))
        column = rule.get("compare_to", "answer")
        column = column.strip() if isinstance(column, str) else column
        if not isinstance(column, str) or not column:
            raise RewardError("compare_to must name a dataset column.")
        if column in _TRL_REWARD_ARGS:
            raise RewardError(
                f"compare_to cannot be '{column}': TRL reserves that name. Map the column as "
                "the answer role and compare to 'answer' instead."
            )
        # GRPO prompt rendering drops tools and template kwargs, and the dataset loses every
        # _studio_ column (Studio writes its own there), before rewards run.
        if column in ("tools", "chat_template_kwargs") or column.startswith("_studio_"):
            raise RewardError(f"compare_to cannot be '{column}': Studio uses that column itself.")
        out["compare_to"] = column
        out["reference_extract"] = _validate_extract(rule.get("reference_extract"))
        out["missing"] = _score_number(rule.get("missing", 0.0), "missing")
        if kind == "exact_match":
            norms = rule.get("normalize", ["strip"])
            if not isinstance(norms, list) or any(n not in NORMALIZERS for n in norms):
                raise RewardError(f"normalize takes a list of {', '.join(NORMALIZERS)}.")
            out["normalize"] = norms
            out["score"] = _validate_score(rule.get("score", {}), ("match", "miss"))
        else:
            bands = rule.get("bands")
            if not isinstance(bands, list) or not bands:
                raise RewardError("numeric needs a non-empty bands list.")
            if not all(isinstance(b, dict) for b in bands):
                raise RewardError("Each numeric band needs 'within' and 'score'.")
            out["bands"] = sorted(
                (
                    {
                        "within": _number(b.get("within"), "bands.within"),
                        "score": _score_number(b.get("score"), "bands.score"),
                    }
                    for b in bands
                ),
                key = lambda b: b["within"],
            )
            # The compared error is never negative, so such a band never matches.
            if out["bands"][0]["within"] < 0:
                raise RewardError("bands.within can't be negative.")
            out["else"] = _score_number(rule.get("else", 0.0), "else")
    elif kind == "json_schema":
        out["extract"] = _validate_extract(rule.get("extract"))
        schema = rule.get("schema", {})
        if not isinstance(schema, dict):
            raise RewardError("schema must be a mapping.")
        # Only type and required are enforced; silently dropping others would reward wrong output.
        unsupported = sorted(str(k) for k in schema if k not in ("type", "required"))
        if unsupported:
            raise RewardError(
                f"schema supports only type and required (got {', '.join(unsupported)})."
            )
        schema_type = schema.get("type", "object")
        if not isinstance(schema_type, str) or schema_type not in _JSON_TYPES:
            raise RewardError(f"schema.type must be one of {', '.join(_JSON_TYPES)}.")
        # Strings only: str() of a nested YAML alias expands it exponentially.
        required = schema.get("required", [])
        if (
            not isinstance(required, list)
            or len(required) > 64
            or not all(isinstance(k, str) and len(k) <= 256 for k in required)
        ):
            raise RewardError("schema.required takes up to 64 key names.")
        out["schema"] = {"type": schema_type, "required": list(required)}
        out["score"] = _validate_score(rule.get("score", {}), ("match", "miss"))
    elif kind == "length":
        max_chars = _number(rule.get("max_chars"), "max_chars")
        if max_chars < 0:
            raise RewardError("max_chars can't be negative.")
        if not max_chars.is_integer():
            raise RewardError("max_chars must be a whole number.")
        out["max_chars"] = int(max_chars)
        out["score"] = _validate_score(rule.get("score", {}), ("over", "under"))
    for key in ("extract", "reference_extract"):
        if rule.get(key) is not None and key not in out:
            raise RewardError(f"{kind} rules take no {key}.")
    unknown = [str(k) for k in rule if k not in out and k not in ("extract", "reference_extract")]
    if unknown:
        raise RewardError(f"{kind} rules take no {unknown[0]}.")
    return out


def parse_reward_markdown(raw: str, folder_name: Optional[str] = None) -> dict:
    meta, rule = _split_markdown(raw)
    # str() on a YAML alias tree expands it exponentially, so check the type first.
    if not isinstance(meta.get("name") or "", str):
        raise RewardError("name must be a string.")
    name = normalize_reward_name(meta.get("name") or folder_name or "")
    if folder_name and name != folder_name:
        raise RewardError(f"Frontmatter name '{name}' does not match folder '{folder_name}'.")
    kind = meta.get("kind", "rule")
    if kind not in ("rule", "python"):
        raise RewardError("kind must be 'rule' or 'python'.")
    description = meta.get("description", "")
    if not isinstance(description, str):
        raise RewardError("description must be a string.")
    if kind == "python":
        entry = meta.get("entry", "reward")
        return {
            "name": name,
            "kind": kind,
            "description": description.strip(),
            "entry": entry,
            "code": validate_python(rule["code"], entry),
            "rule": None,
        }
    return {
        "name": name,
        "kind": kind,
        "description": description.strip(),
        "rule": validate_rule(rule),
    }


_FENCE_RE = re.compile(r"^```(?:python|py)?[ \t]*\n(.*?)\n```[ \t]*$", re.DOTALL)


def validate_python(code: Any, entry: Any) -> str:
    """Syntax and shape only; the code itself never runs in this process."""
    if not isinstance(entry, str) or not entry.isidentifier():
        raise RewardError("entry must be the name of a Python function.")
    if not isinstance(code, str):
        raise RewardError("A Python reward needs code in the body.")
    fenced = _FENCE_RE.match(code.strip())
    code = (fenced.group(1) if fenced else code).strip("\n")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise RewardError(f"Python syntax error on line {exc.lineno}: {exc.msg}") from exc
    defs = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry
    ]
    if not defs:
        raise RewardError(f"The code does not define a top-level function named '{entry}'.")
    if isinstance(defs[-1], ast.AsyncFunctionDef):
        raise RewardError(f"'{entry}' is async; rewards are called directly, so use a plain def.")
    return code + "\n"


def render_reward_markdown(spec: dict) -> str:
    kind = spec.get("kind", "rule")
    meta = {"name": spec["name"], "kind": kind, "description": spec.get("description", "")}
    if kind == "python":
        meta["entry"] = spec["entry"]
    head = yaml.safe_dump(meta, sort_keys = False, allow_unicode = True)
    if kind == "python":
        return f"---\n{head}---\n```python\n{spec['code']}```\n"
    body = yaml.safe_dump(spec["rule"], sort_keys = False, allow_unicode = True)
    return f"---\n{head}---\n{body}"


def _roots() -> tuple[tuple[str, Path], ...]:
    try:
        return (("user", _user_root()), ("bundled", _BUNDLED_ROOT))
    except RewardError:
        return (("bundled", _BUNDLED_ROOT),)


def _read_root(source: str, root: Path) -> list[dict]:
    records: list[dict] = []
    if not root.is_dir():
        return records
    for child in sorted(root.iterdir())[:MAX_REWARDS_PER_ROOT]:
        manifest = child / "REWARD.md"
        if (
            child.is_symlink()
            or not child.is_dir()
            or not manifest.is_file()
            or manifest.is_symlink()
        ):
            continue
        record = {"name": child.name, "source": source, "valid": True, "error": None}
        try:
            record.update(parse_reward_markdown(manifest.read_text(encoding = "utf-8"), child.name))
        except (RewardError, OSError, UnicodeDecodeError) as exc:
            record.update(
                {"valid": False, "error": str(exc), "kind": "rule", "description": "", "rule": None}
            )
        records.append(record)
    return records


def list_rewards() -> list[dict]:
    with _LOCK:
        seen: set[str] = set()
        out: list[dict] = []
        for source, root in _roots():
            for record in _read_root(source, root):
                record["shadowed"] = record["name"] in seen
                seen.add(record["name"])
                out.append(record)
        return out


def get_reward(name: str) -> dict:
    name = normalize_reward_name(name)
    for record in list_rewards():
        if record["name"] == name and not record["shadowed"]:
            if not record["valid"]:
                raise RewardError(f"Reward '{name}' is invalid: {record['error']}")
            return record
    raise RewardNotFoundError(f"Reward '{name}' was not found.")


def _name_taken(name: str) -> bool:
    # A bundled name counts: saving it shadows the bundled reward, so that needs overwrite.
    return any((root / name / "REWARD.md").exists() for _, root in _roots())


def import_reward(raw: str, *, overwrite: bool = False) -> dict:
    spec = parse_reward_markdown(raw)
    target = _user_root() / spec["name"]
    with _LOCK:
        # Re-importing the reward in use (an exported bundled one) changes nothing: writing it
        # would only shadow the bundled copy.
        if (same := _same_as_saved(spec)) is not None:
            return same
        if target.is_symlink() or (target / "REWARD.md").is_symlink():
            raise RewardError(f"'{spec['name']}' is a link; remove it before importing.")
        if not overwrite and _name_taken(spec["name"]):
            raise RewardExistsError(f"A reward named '{spec['name']}' already exists.")
        root = target.parent
        if (
            not target.exists()
            and root.is_dir()
            and sum(1 for _ in root.iterdir()) >= MAX_REWARDS_PER_ROOT
        ):
            # The listing reads only the first MAX_REWARDS_PER_ROOT entries, so more would vanish.
            raise RewardError(f"The reward library is full ({MAX_REWARDS_PER_ROOT} rewards).")
        # Re-render from the parsed spec: only validated fields reach disk (defaults can grow it).
        text = render_reward_markdown(spec)
        if len(text.encode("utf-8")) > MAX_REWARD_MD_BYTES:
            raise RewardError(
                f"REWARD.md is larger than {MAX_REWARD_MD_BYTES // 1024} KB once saved."
            )
        created = not target.exists()
        target.mkdir(parents = True, exist_ok = True)
        tmp = target / f".REWARD.md.{os.getpid()}.tmp"
        try:
            tmp.write_text(text, encoding = "utf-8")
            os.replace(tmp, target / "REWARD.md")
        except BaseException:
            tmp.unlink(missing_ok = True)
            if created:
                shutil.rmtree(target, ignore_errors = True)
            raise
    return {**spec, "source": "user", "valid": True, "error": None, "shadowed": False}


# A reward folder is a few entries: its directory, REWARD.md, and macOS's __MACOSX copies.
_MAX_ZIP_ENTRIES = 4 * MAX_REWARDS_PER_ROOT


def _zip_markdowns(data: bytes) -> list[tuple[str, Optional[str]]]:
    """Every REWARD.md in a ZIP, bounded in count and inflated size, with its folder name when
    it sits one folder deep (``name/REWARD.md``)."""
    if len(data) > MAX_REWARD_ZIP_BYTES:
        raise RewardError(f"The ZIP is larger than {MAX_REWARD_ZIP_BYTES // (1024 * 1024)} MB.")
    # ZipFile reads the whole central directory up front: bound it from the end record first.
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 22 - 0xFFFF))
    if end < 0 or len(data) < end + 22:
        raise RewardError("The file is not a valid ZIP archive.")
    entries, directory_size = struct.unpack_from("<HI", data, end + 10)
    if entries > _MAX_ZIP_ENTRIES or directory_size > _MAX_ZIP_ENTRIES * 512:
        raise RewardError(f"The ZIP holds more than {_MAX_ZIP_ENTRIES} files.")
    # The end record's count can lie: walk the records ZipFile will read, as it finds them.
    at, records = end - directory_size, 0
    if at < 0:
        raise RewardError("The file is not a valid ZIP archive.")
    while at < end:
        if records == _MAX_ZIP_ENTRIES:
            raise RewardError(f"The ZIP holds more than {_MAX_ZIP_ENTRIES} files.")
        if data[at : at + 4] != b"PK\x01\x02" or at + 46 > end:
            raise RewardError("The file is not a valid ZIP archive.")
        name, extra, comment = struct.unpack_from("<HHH", data, at + 28)
        at += 46 + name + extra + comment
        records += 1
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        entries = archive.infolist()
    except (zipfile.BadZipFile, NotImplementedError, ValueError) as exc:
        raise RewardError("The file is not a valid ZIP archive.") from exc
    out: list[tuple[str, Optional[str]]] = []
    total = 0
    with archive:
        for info in entries:
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in info.filename:
                raise RewardError(f"'{info.filename}' points outside the archive.")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise RewardError(f"'{info.filename}' is a link; links cannot be imported.")
            if info.is_dir() or path.name != "REWARD.md" or path.parts[0] == "__MACOSX":
                continue
            if len(out) >= MAX_REWARDS_PER_ROOT:
                raise RewardError(f"The ZIP holds more than {MAX_REWARDS_PER_ROOT} rewards.")
            try:
                # The header's size can lie, so cap the bytes actually inflated.
                with archive.open(info) as handle:
                    raw = handle.read(MAX_REWARD_MD_BYTES + 1)
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RewardError(f"'{info.filename}' is not UTF-8 text.") from exc
            # A damaged member fails in whatever its codec raises (zlib.error, LZMAError, EOFError...).
            except Exception as exc:
                raise RewardError(f"'{info.filename}' could not be read from the ZIP.") from exc
            total += len(raw)
            if len(raw) > MAX_REWARD_MD_BYTES or total > MAX_REWARD_ZIP_BYTES:
                raise RewardError(f"'{info.filename}' exceeds the 64 KB limit.")
            out.append((text, path.parts[0] if len(path.parts) == 2 else None))
    if not out:
        raise RewardError("The ZIP contains no REWARD.md files.")
    return out


def import_reward_zip(data: bytes, *, overwrite: bool = False) -> list[dict]:
    """Import every reward in a ZIP, or none: each one is parsed and checked before any write."""
    specs = []
    for text, folder in _zip_markdowns(data):
        spec = parse_reward_markdown(text, folder)
        if any(s["name"] == spec["name"] for s in specs):
            raise RewardError(f"The ZIP holds '{spec['name']}' twice.")
        specs.append(spec)
    with _LOCK:
        # Identical to the one in use: left alone, as import_reward does.
        unchanged = {s["name"]: same for s in specs if (same := _same_as_saved(s)) is not None}
        written = _write_imported_specs([s for s in specs if s["name"] not in unchanged], overwrite)
        by_name = {**unchanged, **{r["name"]: r for r in written}}
        return [by_name[s["name"]] for s in specs]


def _same_as_saved(spec: dict) -> Optional[dict]:
    try:
        current = get_reward(spec["name"])
    except RewardError:
        return None
    return current if render_reward_markdown(current) == render_reward_markdown(spec) else None


def _write_imported_specs(specs: list[dict], overwrite: bool) -> list[dict]:
    with _LOCK:
        root = _user_root()
        clashes = [s["name"] for s in specs if _name_taken(s["name"])]
        if clashes and not overwrite:
            raise RewardExistsError(f"Already in your library: {', '.join(clashes)}.")
        added = sum(1 for s in specs if not (root / s["name"]).exists())
        existing = sum(1 for _ in root.iterdir()) if root.is_dir() else 0
        if existing + added > MAX_REWARDS_PER_ROOT:
            raise RewardError(f"The reward library is full ({MAX_REWARDS_PER_ROOT} rewards).")
        texts = []
        for spec in specs:
            target = root / spec["name"]
            if target.is_symlink() or (target / "REWARD.md").is_symlink():
                raise RewardError(f"'{spec['name']}' is a link; remove it before importing.")
            texts.append(render_reward_markdown(spec))
            if len(texts[-1].encode("utf-8")) > MAX_REWARD_MD_BYTES:
                raise RewardError(f"'{spec['name']}' is larger than 64 KB once saved.")
        # Each write is atomic, but the batch is not: a later failure restores the earlier ones.
        before = []
        for spec in specs:
            target = root / spec["name"]
            saved = target / "REWARD.md"
            before.append(
                (target, target.exists(), saved.read_bytes() if saved.is_file() else None)
            )
        imported = []
        try:
            for text in texts:
                imported.append(import_reward(text, overwrite = True))
        except BaseException:
            for target, existed, old in before[: len(imported)]:
                if not existed:
                    shutil.rmtree(target, ignore_errors = True)
                elif old is None:
                    (target / "REWARD.md").unlink(missing_ok = True)
                else:
                    tmp = target / f".REWARD.md.{os.getpid()}.restore"
                    tmp.write_bytes(old)
                    os.replace(tmp, target / "REWARD.md")
            raise
        return imported


def delete_reward(name: str) -> None:
    name = normalize_reward_name(name)
    target = _user_root() / name
    with _LOCK:
        if not (target / "REWARD.md").is_file() or target.is_symlink():
            raise RewardNotFoundError(
                f"No user reward named '{name}'; bundled rewards cannot be deleted."
            )
        shutil.rmtree(target)


def export_reward(name: str) -> str:
    return render_reward_markdown(get_reward(name))


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(
            m.get("content", "")
            if isinstance(m, dict) and isinstance(m.get("content"), str)
            else ""
            for m in completion
        )
    if isinstance(completion, dict):
        content = completion.get("content")
        return content if isinstance(content, str) else ""
    return ""


def _extract(
    text: str,
    extract: Optional[dict],
    explanation: Optional[dict] = None,
) -> Optional[str]:
    if extract is None:
        return text
    if "between" in extract:
        start, end = extract["between"]
        i = text.rfind(start)
        if i < 0:
            return None
        j = text.find(end, i + len(start))
        return text[i + len(start) : j] if j >= 0 else None
    match = _match(extract["regex"], text, explanation = explanation)
    if not match:
        return None
    return match.group(1) if match.groups() else match.group(0)


def _normalize(value: str, norms: list[str]) -> str:
    # strip runs last whatever its position: removing "$" from "$ 72" leaves a space behind.
    for norm in norms:
        if norm == "lower":
            value = value.lower()
        elif norm == "remove_commas":
            value = value.replace(",", "")
        elif norm == "remove_currency":
            value = _CURRENCY_RE.sub("", value)
        elif norm == "collapse_spaces":
            value = " ".join(value.split())
    return value.strip() if "strip" in norms else value


def _to_float(value: str) -> Optional[float]:
    from core.training.grpo import extract_answer, parse_number
    try:
        number = float(_CURRENCY_RE.sub("", value.replace(",", "")).strip())
    except ValueError:
        # "1/2", "72 clips", "\\boxed{72}", a Unicode minus: read as rl_method GRPO reads them.
        return parse_number(extract_answer(value))
    return number if math.isfinite(number) else None


_JSON_TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")


def _json_matches(
    text: str,
    schema: dict,
    explanation: Optional[dict] = None,
) -> bool:
    from core.inference.relaxed_json import _reject_constant

    # No \s* before the body: with .*? it backtracks quadratically on an unclosed fence.
    fenced = re.search(r"```(?:json)?(.*?)```", text, re.DOTALL)
    try:
        # NaN / Infinity are not JSON (RFC 8259 section 6); json.loads accepts them by default.
        value = json.loads(fenced.group(1) if fenced else text, parse_constant = _reject_constant)
    except (ValueError, TypeError, RecursionError):
        _explain(explanation, reason = "invalid_json")
        return False
    kind = schema["type"]
    # bool is an int subclass, so it is excluded from number and integer by hand.
    if kind == "null":
        ok = value is None
    elif kind in ("number", "integer"):
        ok = isinstance(value, int) and not isinstance(value, bool)
        # 1e999 parses to inf without passing through parse_constant.
        ok = ok or (isinstance(value, float) and math.isfinite(value))
        # An int may be past float range, so only a float is asked whether it is whole.
        ok = ok and (kind == "number" or isinstance(value, int) or value.is_integer())
    else:
        ok = isinstance(
            value, {"object": dict, "array": list, "string": str, "boolean": bool}[kind]
        )
    if not ok:
        _explain(explanation, reason = "wrong_json_type")
        return False
    missing = [key for key in schema["required"] if not isinstance(value, dict) or key not in value]
    if missing:
        _explain(explanation, reason = "missing_json_keys", missing_keys = missing)
    return not missing


def _explain(explanation: Optional[dict], **values: Any) -> None:
    if explanation is not None:
        explanation.update(values)


def reference_text(value: Any) -> Optional[str]:
    """A dataset cell as reward reference text. A float column (any decimal in it, or a blank
    read as NaN) stores 72 as 72.0, so whole floats print as ints and NaN is missing."""
    if isinstance(value, (dict, list)):
        # {"ground_truth": "4"}, SQuAD's {"text": [...]}, a list of accepted answers.
        from core.training.grpo import _answer_text
        value = _answer_text(value) or None
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def score_rule(
    rule: dict,
    text: str,
    reference: Any = None,
    *,
    explanation: Optional[dict] = None,
) -> float:
    """Score one reply; ``explanation`` (if given) collects the values this evaluation used."""
    token = _MATCH_DEADLINE.set(time.monotonic() + MATCH_TIMEOUT_S)
    try:
        return _score_rule(rule, text, reference, explanation)
    finally:
        _MATCH_DEADLINE.reset(token)


def _score_rule(rule: dict, text: str, reference: Any, explanation: Optional[dict]) -> float:
    def done(score: float, reason: str, **values: Any) -> float:
        if explanation is not None:
            # A deeper cause (regex_timeout, missing_json_keys) set during the evaluation wins.
            explanation.setdefault("reason", reason)
            explanation.update(values)
        return score

    kind = rule["type"]
    if kind == "regex":
        if rule.get("extract"):
            text = _extract(text, rule["extract"], explanation)
            if text is None:
                return done(rule["score"]["miss"], "missing_response", response = None)
        if rule["mode"] == "fullmatch":
            # Stripped as a fallback only: a pattern may require boundary whitespace itself.
            hit = _match(rule["pattern"], text, fullmatch = True, explanation = explanation)
            if not hit and text != text.strip():
                hit = _match(rule["pattern"], text.strip(), fullmatch = True, explanation = explanation)
                if hit:
                    text = text.strip()  # the explanation shows the text that matched
        else:
            hit = _match(rule["pattern"], text, explanation = explanation)
        if hit and explanation is not None:
            # The stripped retry matched, so the timeout its first attempt recorded no longer holds.
            explanation.pop("reason", None)
        return done(
            rule["score"]["match" if hit else "miss"],
            "matched" if hit else "not_matched",
            response = text,
            pattern = rule["pattern"],
            mode = rule["mode"],
        )
    if kind == "length":
        over = len(text) > rule["max_chars"]
        return done(
            rule["score"]["over" if over else "under"],
            "over_limit" if over else "within_limit",
            characters = len(text),
            limit = rule["max_chars"],
        )
    if kind == "json_schema":
        part = _extract(text, rule["extract"], explanation)
        hit = part is not None and _json_matches(part, rule["schema"], explanation)
        return done(
            rule["score"]["match" if hit else "miss"],
            "missing_response" if part is None else "matched" if hit else "not_matched",
            response = part,
            json_type = rule["schema"]["type"],
            required_keys = rule["schema"]["required"],
        )
    part = _extract(text, rule["extract"], explanation)
    reference = reference_text(reference)
    _explain(explanation, response = part, comparison_column = rule["compare_to"])
    if part is None or reference is None:
        return done(rule["missing"], "missing_response" if part is None else "missing_reference")
    if rule.get("reference_extract"):
        had_reason = explanation is not None and "reason" in explanation
        extracted = _extract(reference, rule["reference_extract"], explanation)
        _explain(explanation, reference_fallback = extracted is None)
        if extracted is None and not had_reason and explanation is not None:
            # The whole reference is used instead, so a timeout here doesn't decide the score.
            explanation.pop("reason", None)
        reference = reference if extracted is None else extracted
    _explain(explanation, reference = reference)
    if kind == "exact_match":
        answer = _normalize(part, rule["normalize"])
        expected = _normalize(reference, rule["normalize"])
        return done(
            rule["score"]["match" if answer == expected else "miss"],
            "matched" if answer == expected else "not_matched",
            normalized_response = answer,
            normalized_reference = expected,
            normalizers = rule["normalize"],
        )
    guess, truth = _to_float(part), _to_float(reference)
    if guess is None or truth is None:
        return done(
            rule["missing"],
            "invalid_response_number" if guess is None else "invalid_reference_number",
        )
    error = abs(guess - truth) if truth == 0 else abs(guess / truth - 1.0)
    # Two finite numbers can still overflow their relative error; a string stays JSON-safe.
    _explain(explanation, error = str(error), error_kind = "absolute" if truth == 0 else "relative")
    for band in rule["bands"]:
        if error <= band["within"] + 1e-12:
            return done(band["score"], "within_tolerance", tolerance = band["within"])
    return done(rule["else"], "outside_tolerance")


# A rendered prompt's assistant prefill, under a name no dataset column (reward reference) takes.
PREFILL_COLUMN = "_studio_prefill"
# The structured turns of a prompt rendered to text, for Python rewards (make_python_reward_funcs).
PROMPT_TURNS_COLUMN = "_studio_prompt_turns"
# The row's tool schemas, which GRPO rendering drops, for Python rewards.
TOOLS_COLUMN = "_studio_tools"


def _reward_text_and_reference(rule: dict, completion: Any, i: int, kwargs: dict) -> tuple:
    """Completion ``i`` with its prompt's prefill, and its row's compare_to cell."""
    column = rule.get("compare_to")
    references = kwargs.get(column) if column else None
    ref = references[i] if isinstance(references, (list, tuple)) and i < len(references) else None
    text = completion_text(completion)
    prefills = kwargs.get(PREFILL_COLUMN)
    if isinstance(prefills, (list, tuple)) and i < len(prefills) and prefills[i]:
        text = prefills[i] + text
    return text, ref


def make_reward_func(spec: dict) -> Callable[..., list[float]]:
    """A TRL reward function; its __name__ becomes the rewards/<name>/mean log key."""
    rule = spec["rule"]

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        return [
            float(score_rule(rule, *_reward_text_and_reference(rule, completion, i, kwargs)))
            for i, completion in enumerate(completions or [])
        ]

    reward.__name__ = spec["name"].replace("-", "_")
    return reward


# Try it's sample when there is no dataset row yet.
_SAMPLE_ROW = {"prompt": "What is 48 + 24?", "answer": "72"}


def preview_scores(
    specs: list[dict],
    text: str,
    row: Optional[dict] = None,
    mapping: Optional[dict] = None,
    reference: Optional[str] = None,
    system_prompt: Optional[str] = None,
    *,
    explain: bool = False,
    owner: Optional[str] = None,
    python_isolation: str = "required",
) -> tuple[list[dict], Optional[dict]]:
    """Scores ``text`` as training would for ``row`` (one raw dataset row): the same row
    conversion and the same reward functions. ``reference`` overrides the answer cell.
    With ``explain``, each rule result also says why the rule scored what it did. Also returns
    the isolation the Python rewards ran under (None if none did); a Python reward that fails
    carries its own ``error`` and the rest still score."""
    from core.training.rl import grpo_reward_inputs, reward_keep_columns

    if row is None:
        # No dataset yet: the reference (None is a missing one) stands in for every compare_to
        # column. "*" (a Python reward reads the whole row) is not a column.
        keep = [c for c in reward_keep_columns(specs) if c != "*"]
        row = {**_SAMPLE_ROW, **dict.fromkeys(keep, reference)}
        mapping = None
    try:
        prompts, kwargs = grpo_reward_inputs(row, specs, mapping, system_prompt, reference)
    except ValueError as exc:
        raise RewardError(str(exc)) from exc
    completion = [{"role": "assistant", "content": text}]
    python = [s for s in specs if s.get("kind") == "python"]
    python_scores: dict = {}
    python_errors: dict = {}
    isolation = None
    if python:
        from core.training.python_rewards import PythonRewardError, preview_python_scores
        try:
            python_scores, isolation, python_errors = preview_python_scores(
                python, prompts, [completion], kwargs, owner = owner, mode = python_isolation
            )
        except PythonRewardError as exc:
            # No worker (no sandbox, a busy preview): every Python reward shares the reason.
            python_errors = {s["name"]: str(exc) for s in python}
    results = []
    for spec in specs:
        if spec.get("kind") == "python":
            results.append(
                {
                    "name": spec["name"],
                    "score": python_scores.get(spec["name"]),
                    "error": python_errors.get(spec["name"]),
                }
            )
            continue
        # The text and reference make_reward_func would score for this one completion.
        scored, ref = _reward_text_and_reference(spec["rule"], completion, 0, kwargs)
        explanation = {} if explain else None
        result = {
            "name": spec["name"],
            "score": float(score_rule(spec["rule"], scored, ref, explanation = explanation)),
            "error": None,
        }
        if explain:
            result["explanation"] = explanation
        results.append(result)
    return results, isolation
