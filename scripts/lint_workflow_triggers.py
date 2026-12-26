#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse dangerous GitHub Actions trigger patterns at PR time.

Bans patterns behind the TanStack compromise:

1.  `pull_request_target` -- runs a fork's workflow against the base
    repo's secrets/permissions; use `pull_request` instead.
2.  `workflow_run` chained to a PR-triggered workflow -- same trust
    boundary problem one hop later (poisoned artifacts/caches run with
    elevated permissions).
3.  Cache keys shared between PR-triggered and publish/release/push
    workflows -- a fork PR could poison a cache the publish workflow
    restores. Partition the key namespaces.

Exit codes: 0 = no findings, 1 = findings (listed on stderr).
Run from repo root: python3 scripts/lint_workflow_triggers.py
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path, PurePosixPath

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required. Install with 'pip install pyyaml'", file = sys.stderr)
    sys.exit(2)

yaml.SafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

REPO_ROOT = Path(__file__).resolve().parents[1]
ENC = "utf-8"

DEFAULT_WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

BANNED_TRIGGERS: tuple[str, ...] = ("pull_request_target",)
RESTRICTED_TRIGGERS: tuple[str, ...] = ("workflow_run",)
PUBLISH_WORKFLOW_STEMS: tuple[str, ...] = ("release-desktop",)

LINT_SCRIPT_NAME = "lint_workflow_triggers.py"


def _normalise_on(on_field):
    if isinstance(on_field, str):
        return {on_field}
    if isinstance(on_field, list):
        return set(on_field)
    if isinstance(on_field, dict):
        return set(on_field.keys())
    return set()


def _load_workflow(path: Path):
    try:
        return yaml.safe_load(path.read_text(encoding = "utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to parse {path}: {exc}", file = sys.stderr)
        sys.exit(2)


def _mappings(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _mappings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _mappings(item)


def _parse(path: Path):
    try:
        return yaml.safe_load(path.read_text(ENC))
    except Exception:
        return None


def _extract_cache_keys(path: Path) -> list[str]:
    """Read the parsed YAML: a text scan misses valid spellings, which is a security bypass."""
    doc = _parse(path)
    keys: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("key")
        if isinstance(value, (str, int, float)):
            text = str(value).strip()
            if text:
                keys.append(text)
    return keys


def _extract_restore_key_prefixes(path: Path) -> list[str]:
    doc = _parse(path)
    prefixes: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("restore-keys")
        if isinstance(value, str):
            prefixes.extend(line.strip() for line in value.splitlines())
        elif isinstance(value, list):
            prefixes.extend(str(item).strip() for item in value)
    return [p for p in prefixes if p]


def _local_uses(path: Path) -> list[str]:
    doc = _parse(path)
    out: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("uses")
        if isinstance(value, str) and value.strip().startswith("./"):
            out.append(value.strip())
    return out


def _call_sites(path: Path, target: str) -> list[dict]:
    """`target` is a repo-relative path or the last component of a `uses: ./...` reference."""
    doc = _parse(path)
    sites: list = []
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    scoped = (
        [(str(jid), job) for jid, job in jobs.items()] if isinstance(jobs, dict) else [("", doc)]
    )
    for job_id, container in scoped:
        for mapping in _mappings(container):
            value = mapping.get("uses")
            if not isinstance(value, str):
                continue
            ref = value.strip()
            if not ref.startswith("./"):
                continue
            # Compare the full local ref: two actions may share a directory name.
            full = ref[2:].rstrip("/") if ref.startswith("./") else ref.rstrip("/")
            segments = full.split("/")
            if ".github" in segments[1:]:
                full = "/".join(segments[segments.index(".github") :])
            if "/" in target:
                if full != target and PurePosixPath(full).parent.as_posix() != target:
                    continue
            else:
                stem = full.split("/")[-1]
                if stem != target and PurePosixPath(stem).stem != PurePosixPath(target).stem:
                    continue
            with_ = mapping.get("with")
            # Keep the caller's job scope: a delegated value names a step in that job.
            sites.append(
                (
                    with_ if isinstance(with_, dict) else {},
                    (path.as_posix(), job_id),
                )
            )
    return sites


_STEP_OUTPUT = re.compile(r"\$\{\{\s*steps\.([A-Za-z_][\w-]*)\.outputs\.([A-Za-z_][\w-]*)\s*\}\}")

_CACHE_STEP_OUTPUTS = frozenset({"cache-primary-key", "cache-matched-key", "key"})


def _recovered_outputs(text: str) -> set:
    """Tracked per output: a recoverable output must not certify an unreadable one."""
    assigned: dict = {}
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        for name, value in re.findall(r"^([A-Za-z_]\w*)=[\"']?([^\"'\n]*)", stripped):
            head = value.split("$", 1)[0]
            if head and "%" not in head:
                assigned[name] = head

    def _head(value: str) -> str:
        expanded = re.sub(
            r"\$\{?([A-Za-z_]\w*)\}?",
            lambda m: assigned.get(m.group(1), "$"),
            value,
        )
        return expanded.split("$", 1)[0]

    found: set = set()
    for line in text.splitlines():
        stripped = line.split("#", 1)[0]
        if "GITHUB_OUTPUT" not in stripped:
            continue
        for name, value in re.findall(r"\b([A-Za-z_][\w-]*)=([^\s'\"]*)", stripped):
            if not value or "%" in value:
                continue
            # `printf 'key=%s\n'` gives the value `%s`, which has no literal head.
            if _head(value):
                found.add(name)
    return found


_CACHE_KEY_OUTPUTS = ("cache-primary-key", "cache-matched-key", "key")


def _cache_withs(node):
    """A `key: release-key` on an unrelated action writes no cache."""
    for mapping in _mappings(node):
        uses = str(mapping.get("uses") or "").strip()
        if not uses:
            continue
        with_ = mapping.get("with")
        if not isinstance(with_, dict):
            continue
        action = uses.split("@")[0].casefold()
        if action.startswith("actions/cache") or uses.startswith("./"):
            yield with_


def _scoped_cache_keys(path: Path) -> list:
    """Returns (job id, key) pairs: step ids, as in `${{ steps.probe.outputs.key }}`, are unique only within a job."""
    doc = _parse(path)
    out = []
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    if isinstance(jobs, dict):
        for job_id, job in jobs.items():
            for mapping in _cache_withs(job):
                key = mapping.get("key")
                if key is not None and not isinstance(key, (dict, list)):
                    out.append((str(job_id), str(key)))
        return out
    for mapping in _cache_withs(doc):
        key = mapping.get("key")
        if key is not None and not isinstance(key, (dict, list)):
            out.append(("", str(key)))
    return out


def _producer_steps(path: Path) -> dict:
    """`echo 'key=safe-key' >> "$GITHUB_OUTPUT"` must not vouch for another step or job."""
    out: dict = {}
    doc = _parse(path)
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    scopes = []
    if isinstance(jobs, dict):
        scopes = [(str(jid), job) for jid, job in jobs.items()]
    else:
        scopes = [("", doc)]
    for job_id, scope in scopes:
        for mapping in _mappings(scope):
            step_id = mapping.get("id")
            if not isinstance(step_id, str):
                continue
            ident = (path.as_posix(), job_id, step_id)
            with_ = mapping.get("with")
            uses_value = str(mapping.get("uses") or "")
            if (
                isinstance(with_, dict)
                and with_.get("key") is not None
                and uses_value.strip().split("@")[0].casefold().startswith("actions/cache")
            ):
                # Only actions/cache echoes its key input; a local action may emit its own key.
                out[ident] = set(_CACHE_STEP_OUTPUTS)
                continue
            body = mapping.get("run")
            if isinstance(body, str):
                out[ident] = _recovered_outputs(body)
                continue
            uses = mapping.get("uses")
            if not isinstance(uses, str) or not uses.strip().startswith("./"):
                continue
            # Walk up to .github: actions sit one level deeper than workflows.
            root = path.parent
            for parent in path.parents:
                if parent.name == ".github":
                    root = parent.parent
                    break
            candidates = []
            for target in _local_ref_candidates(uses, root):
                candidates += [target / "action.yml", target / "action.yaml", target]
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                text = candidate.read_text(ENC)
                out[ident] = _local_action_outputs(candidate, text)
                break
    return out


def _local_action_outputs(action: Path, text: str) -> set:
    """A readable output must not certify an unreadable neighbour."""
    doc = _parse(action)
    outputs = doc.get("outputs") if isinstance(doc, dict) else None
    inner = _producer_steps(action)
    inner_by_id: dict = {}
    for ident, names in inner.items():
        inner_by_id.setdefault(ident[2], set()).update(names)
    if isinstance(outputs, dict):
        recovered: set = set()
        for name, spec in outputs.items():
            value = spec.get("value") if isinstance(spec, dict) else None
            match = _STEP_OUTPUT.search(str(value or ""))
            if match is None:
                if _recovered_outputs(text) or _extract_cache_keys(action):
                    recovered.add(str(name))
                continue
            if match.group(2) in inner_by_id.get(match.group(1), set()):
                recovered.add(str(name))
        return recovered
    return (
        set(_CACHE_STEP_OUTPUTS)
        if (_extract_cache_keys(action) or _recovered_outputs(text))
        else set()
    )


def _delegation_is_read(
    expression: str,
    producers: dict,
    scope = None,
) -> bool:
    """`${{ needs.build.outputs.key }}` names no followable step, so it is not evidence."""
    match = _STEP_OUTPUT.search(expression or "")
    if match is None:
        return False
    step_id, output = match.group(1), match.group(2)
    if scope is not None:
        return output in producers.get((scope[0], scope[1], step_id), set())
    # Without a scope, every step of that id must have the output (conservative).
    seen = [names for ident, names in producers.items() if ident[2] == step_id]
    return bool(seen) and all(output in names for names in seen)


def _resolved_inputs(
    caller_paths: list,
    target: str,
    _depth: int = 0,
) -> dict:
    """`key: ${{ steps.pip-cache.outputs.key }}` delegates; `name: ${{ matrix.cache_name }}` is unresolved."""
    values: dict = {}
    sites: list = []
    for pth in caller_paths:
        sites.extend(_call_sites(pth, target))
    if not sites:
        return {}
    names = {str(name) for site, _scope in sites for name in site}
    forwarded_inputs: dict = {}
    for name in names:
        literals: set = set()
        delegated: set = set()
        omitted = 0
        dynamic = 0
        for site, site_scope in sites:
            if name not in site:
                # A declared default can settle only an omitted input.
                omitted += 1
                continue
            literal = str(site[name]).strip().strip("'\"")
            if re.fullmatch(r"[A-Za-z0-9][\w.-]*", literal):
                literals.add(literal)
            elif _DELEGATED_KEY.fullmatch(literal):
                delegated.add((literal, site_scope))
            else:
                forwarded = _INPUT_KEY.fullmatch(literal)
                if forwarded is not None and site_scope is not None:
                    forwarded_inputs.setdefault(name, set()).add((forwarded.group(1), site_scope))
                    continue
                # No default can settle an explicit unexpandable value.
                dynamic += 1
        for wrapper_input, wrapper_scope in forwarded_inputs.get(name, ()):
            # Resolve against the wrapper's callers, one level only; deeper stays unresolved.
            outer = (
                {}
                if _depth
                else _resolved_inputs(
                    caller_paths, _target_name(Path(wrapper_scope[0])), _depth + 1
                )
            ).get(wrapper_input)
            if outer and outer[1] and outer[0]:
                literals |= outer[0]
            else:
                dynamic += 1
        values[name] = (
            literals,
            dynamic == 0 and omitted == 0,
            omitted,
            dynamic,
            delegated,
        )
    return values


def _literal_prefix(key: str) -> str:
    return re.split(r"\$\{\{", key, maxsplit = 1)[0].strip().strip("'\"")


_RUNNER_OS_VALUES = ("Linux", "Windows", "macOS")
_RUNNER_OS_EXPR = re.compile(r"\$\{\{\s*runner\.os\s*\}\}")

_DELEGATED_KEY = re.compile(r"\$\{\{\s*(steps|needs)\.[^}]*\}\}")

# inputs.X is not delegation: resolve it against the call sites.
_INPUT_KEY = re.compile(r"\$\{\{\s*inputs\.([A-Za-z_][\w-]*)\s*\}\}")


def _prefix_candidates(key: str) -> list[str]:
    """Without expansion, `${{ runner.os }}-shared-abc` has no literal head."""
    keys = (
        [_RUNNER_OS_EXPR.sub(v, key) for v in _RUNNER_OS_VALUES]
        if _RUNNER_OS_EXPR.search(key)
        else [key]
    )
    return [h for h in (_literal_prefix(k) for k in keys) if h]


def _is_truncated(key: str) -> bool:
    keys = (
        [_RUNNER_OS_EXPR.sub(v, key) for v in _RUNNER_OS_VALUES]
        if _RUNNER_OS_EXPR.search(key)
        else [key]
    )
    return any("${{" in k for k in keys)


def _prefix_compatible(
    pr_head: str,
    publish_prefix: str,
    truncated: bool = True,
) -> bool:
    """`pip-v2-${{ runner.os }}-abc` can start with a prefix longer than `pip-v2-`."""
    if pr_head.startswith(publish_prefix):
        return True
    return truncated and publish_prefix.startswith(pr_head)


def _shell_output_keys(text: str) -> list:
    out = []
    for line in text.splitlines():
        # Strip comments: `# echo key=...` must not certify an unreadable producer.
        stripped = line.split("#", 1)[0]
        if "GITHUB_OUTPUT" not in stripped:
            continue
        for value in re.findall(r"\bkey=([A-Za-z0-9][A-Za-z0-9._-]*)", stripped):
            if "$" not in value and value not in out:
                out.append(value)
    return out


def _shell_built_key_prefixes(
    text: str,
    inputs: set | None = None,
    all_literal: bool = True,
) -> list[str]:
    """The YAML may show only `${{ steps.probe.outputs.key }}`; the shell builds the namespace."""
    heads: list[str] = []
    # An unrelated `key=` here may over-collect: a false rejection, not a bypass.
    if "GITHUB_OUTPUT" not in text:
        return []
    pattern = re.compile(
        r"""(?:^|[\s;(])(?:[A-Za-z_]*_)?(?:key|prefix|KEY|PREFIX)\s*=\s*["']?"""
        r"""([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""",
        re.M,
    )
    for m in pattern.finditer(text):
        heads.append(m.group(1))
    for m in re.finditer(
        r"""echo\s+["']?(?:key|prefix)=([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""", text
    ):
        heads.append(m.group(1))
    for value in sorted(inputs or ()):
        substituted = re.sub(r"\$\{\s*[\w-]+\s*\}|\$\{\{\s*inputs\.[\w-]+\s*\}\}", value, text)
        for found in pattern.findall(substituted) + re.findall(
            r"""echo\s+["']?(?:key|prefix)=([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""",
            substituted,
        ):
            if found not in heads:
                heads.append(found)
    if inputs and all_literal:
        return [f"{h}{v}-" for h in heads for v in sorted(inputs)] + [
            h for h in heads if any(h.startswith(v) for v in inputs)
        ]
    # Keep broad heads, or an unresolved call site's namespace is lost.
    return heads + [f"{h}{v}-" for h in heads for v in sorted(inputs or ())]


def _target_name(path: Path) -> str:
    directory = path.parent if path.name.startswith("action.") else path
    for parent in path.parents:
        if parent.name == ".github":
            try:
                return directory.relative_to(parent.parent).as_posix()
            except ValueError:
                break
    return directory.name


def _namespaces_by_target(callers: list, targets: list) -> dict:
    out: dict = {}
    for target in targets:
        resolved = _resolved_inputs(callers, _target_name(target))
        # A default settles only omission, not a passed unexpandable value.
        for field, value in _declared_defaults(target).items():
            entry = resolved.get(field, (set(), True, 0, 0, set()))
            vals, _ok, _omitted, dynamic, delegated = entry
            resolved[field] = (vals | {value}, dynamic == 0, 0, dynamic, delegated)
        out[target] = {f: (p[0], p[1], p[4]) for f, p in resolved.items()}
    return out


def _expand_key(
    key: str,
    namespaces: dict,
    producers: dict | None = None,
    scope = None,
) -> tuple:
    """`key: prefix-${{ inputs.name }}` with `name: shared` must expand to `prefix-shared`."""
    out = {key.strip()}
    complete = True
    delegated_inputs: set = set()
    for _ in range(6):
        nxt: set = set()
        changed = False
        for k in out:
            match = _INPUT_KEY.search(k)
            if match is None:
                nxt.add(k)
                continue
            entry = namespaces.get(match.group(1), (set(), False, set()))
            values, resolved = entry[0], entry[1]
            delegated = entry[2] if len(entry) > 2 else set()
            if not values:
                nxt.add(k)
                readable = bool(delegated) and all(
                    _delegation_is_read(expr, producers or {}, expr_scope)
                    for expr, expr_scope in delegated
                )
                if resolved and readable:
                    delegated_inputs.add(match.group(1))
                else:
                    # Delegating settles the key only if the producer's namespace was recovered.
                    complete = False
                continue
            changed = True
            if not resolved:
                # Keep the raw key, or the unexpandable caller is silently dropped.
                complete = False
                nxt.add(k)
            for value in sorted(values):
                nxt.add(k[: match.start()] + value + k[match.end() :])
        out = nxt
        if not changed:
            break
    expanded: set = set()
    for k in out:
        if _RUNNER_OS_EXPR.search(k):
            expanded.update(_RUNNER_OS_EXPR.sub(v, k) for v in _RUNNER_OS_VALUES)
        else:
            expanded.add(k)
    # Strip delegated residue first, so mixed keys are still reported.
    for k in expanded:
        residue = k
        for name in delegated_inputs:
            residue = re.sub(r"\$\{\{\s*inputs\." + re.escape(name) + r"\s*\}\}", "", residue)
        if "${{" in residue:
            complete = False
            break
    return sorted(expanded), complete


def _input_namespaces(callers: list, targets: list) -> dict:
    """For shell-head narrowing only: merging targets can only widen namespaces, which is safe here."""
    merged: dict = {}
    for target in targets:
        resolved = _resolved_inputs(callers, _target_name(target))
        defaults = _declared_defaults(target)
        for field, value in defaults.items():
            entry = resolved.get(field, (set(), True, 0, 0, set()))
            vals, _ok, _omitted, dynamic = entry[0], entry[1], entry[2], entry[3]
            resolved[field] = (vals | {value}, dynamic == 0, 0, dynamic, entry[4])
        for field, pair in resolved.items():
            vals, ok = merged.get(field, (set(), True))
            merged[field] = (vals | pair[0], ok and pair[1])
    return merged


def _expand_input_key(key: str, namespaces: dict) -> list[str]:
    """`cache_key: shared-key` collides with a literal `shared-key`, so expand inputs."""
    match = _INPUT_KEY.fullmatch(key.strip())
    if match is None:
        return [key]
    values, resolved = namespaces.get(match.group(1), (set(), False))
    if not values:
        return [key]
    # Keep the raw key, or an unresolved caller's namespace is lost.
    return sorted(values) if resolved else sorted(values) + [key]


def _declared_defaults(path: Path) -> dict:
    doc = _parse(path)
    out: dict = {}
    if not isinstance(doc, dict):
        return out
    declared = doc.get("inputs")
    if not isinstance(declared, dict):
        on = doc.get(True) if True in doc else doc.get("on")
        call = on.get("workflow_call") if isinstance(on, dict) else None
        declared = call.get("inputs") if isinstance(call, dict) else None
    if isinstance(declared, dict):
        for name, spec in declared.items():
            if isinstance(spec, dict) and spec.get("default") is not None:
                out[str(name)] = str(spec["default"])
    return out


def _local_ref_candidates(ref: str, root: Path) -> list:
    """Jobs may check the repo out into a subdirectory."""
    ref = ref.strip()
    if ref.startswith("./"):
        ref = ref[2:]
    ref = ref.rstrip("/")
    out = [root / ref]
    parts = ref.split("/")
    if ".github" in parts[1:]:
        out.append(root / "/".join(parts[parts.index(".github") :]))
    return out


def _pr_reachable_action_dirs(workflows_dir: Path, pr_paths: list) -> set:
    root = workflows_dir.parent
    dirs: set = set()
    seen: set = set()
    queue = [pth for pth in pr_paths]
    while queue:
        pth = queue.pop()
        if pth in seen:
            continue
        seen.add(pth)
        for ref in _local_uses(pth):
            for cand in _local_ref_candidates(ref, root.parent):
                if cand.is_file() and cand.suffix in (".yml", ".yaml"):
                    dirs.add(cand)
                    queue.append(cand)
                    break
                found = False
                for action in (cand / "action.yml", cand / "action.yaml"):
                    if action.is_file():
                        dirs.add(action)
                        queue.append(action)
                        found = True
                if found:
                    break
    return dirs


def _on_field(yaml_doc):
    # PyYAML parses a bare `on:` key as True.
    on = yaml_doc.get(True) if isinstance(yaml_doc, dict) else None
    if on is None and isinstance(yaml_doc, dict):
        on = yaml_doc.get("on")
    return on


def _trigger_set(yaml_doc) -> set[str]:
    return _normalise_on(_on_field(yaml_doc))


# Accept only a plain invocation of this script; fail closed on wrappers.
_PYTHON_BASENAME = re.compile(r"python(3(\.\d+)?)?")
_SAFE_OPTS = ("-u", "-E", "-s", "-S", "-B", "-O", "-OO", "-q")
LINT_SCRIPT_PATH = f"scripts/{LINT_SCRIPT_NAME}"
_OPTS_WITH_VALUE = ("-X", "-W", "--check-hash-based-pycs")
_SHELL_OPERATORS = ("|", "&", ";", ">", "<", "`", "$(")


def _is_trusted_python(token: str) -> bool:
    """A relative `./python3` resolves inside the checkout, where a PR can add one."""
    if any(op in token for op in _SHELL_OPERATORS):
        return False
    path = PurePosixPath(token)
    if not _PYTHON_BASENAME.fullmatch(path.name):
        return False
    return token == path.name or token.startswith(("/usr/", "/bin/", "/opt/"))


def _classify_lint_line(line: str) -> tuple[bool, str | None]:
    try:
        tokens = shlex.split(line.strip())
    except ValueError:
        return False, None
    if not tokens or not _is_trusted_python(tokens[0]):
        return False, None

    args, i = tokens[1:], 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] in _OPTS_WITH_VALUE:
            value = args[i + 1] if i + 1 < len(args) else ""
            if any(op in value for op in _SHELL_OPERATORS):
                return False, None
            i += 2
        elif args[i] in _SAFE_OPTS:
            i += 1
        else:
            return False, None

    rest = args[i:]
    if not rest or rest[0] not in (LINT_SCRIPT_PATH, f"./{LINT_SCRIPT_PATH}"):
        return False, None
    if len(rest) == 1:
        return True, None

    trailing = " ".join(rest[1:])
    if any(op in tok for tok in rest[1:] for op in _SHELL_OPERATORS):
        return False, (
            f"its lint command is chained, piped or backgrounded ({trailing}), "
            "so the step's exit status need not be the lint's"
        )
    return False, (
        f"its lint command passes {trailing}, so it does not gate the live "
        "workflows with its own checks on"
    )


def _lint_step_report(run: str) -> tuple[bool, list[str]]:
    lines = [line for line in run.splitlines() if line.strip() and not line.strip().startswith("#")]
    mentions = [line for line in lines if LINT_SCRIPT_NAME in line]
    if not mentions:
        return False, []

    problems = [p for _, p in map(_classify_lint_line, mentions) if p]
    enforcing = any(ok for ok, _ in map(_classify_lint_line, mentions))
    if enforcing and len(lines) > 1:
        return False, problems + [
            "its lint step runs other shell besides the lint command, so the "
            "lint need not execute (a function body or here-document is not a "
            "call)"
        ]
    return enforcing, problems


# Shell templates can wrap the command and hide its status.
SAFE_SHELLS: tuple[str, ...] = ("bash", "sh")

UNSAFE_ENV_KEYS: tuple[str, ...] = (
    "BASH_ENV",
    "ENV",
    "PATH",
    # `sitecustomize.py` on PYTHONPATH is imported before the script runs.
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
)


def _effective_run_setting(yaml_doc, job: dict, step: dict, key: str) -> str | None:
    if step.get(key):
        return str(step[key])
    for scope in (job, yaml_doc):
        defaults = scope.get("defaults") if isinstance(scope, dict) else None
        run = defaults.get("run") if isinstance(defaults, dict) else None
        if isinstance(run, dict) and run.get(key):
            return str(run[key])
    return None


def _effective_env(yaml_doc, job: dict, step: dict) -> dict:
    merged = {}
    for scope in (yaml_doc, job, step):
        env = scope.get("env") if isinstance(scope, dict) else None
        if isinstance(env, dict):
            merged.update(env)
    return merged


def _pull_request_config_problem(yaml_doc) -> str | None:
    on = _on_field(yaml_doc)
    if not isinstance(on, dict) or "pull_request" not in on:
        return None
    pr = on["pull_request"]
    if pr is None or isinstance(pr, dict):
        return None
    return (
        f"its 'pull_request' value is {pr!r}, which is not a valid event "
        "configuration, so GitHub will not load the workflow at all"
    )


def _lint_steps(yaml_doc) -> list[tuple[dict, dict, bool, list[str]]]:
    jobs = yaml_doc.get("jobs") if isinstance(yaml_doc, dict) else None
    if not isinstance(jobs, dict):
        return []
    found = []
    for job in jobs.values():
        steps = job.get("steps") if isinstance(job, dict) else None
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            enforcing, problems = _lint_step_report(str(step.get("run") or ""))
            if not (enforcing or problems):
                continue
            if job.get("container") is not None:
                enforcing = False
                problems.append(
                    "its lint job runs in a 'container:', a PR-selected image "
                    "that controls the shell and environment"
                )
            shell = _effective_run_setting(yaml_doc, job, step, "shell")
            if shell is not None and shell not in SAFE_SHELLS:
                enforcing = False
                problems.append(
                    f"its lint step runs under shell {shell!r}, which can wrap "
                    "the command and drop its exit status"
                )
            unsafe_env = sorted(
                k for k in _effective_env(yaml_doc, job, step) if k in UNSAFE_ENV_KEYS
            )
            if unsafe_env:
                enforcing = False
                problems.append(
                    f"its lint step sets {' + '.join(unsafe_env)}, which can "
                    "redirect the step before the lint runs"
                )
            workdir = _effective_run_setting(yaml_doc, job, step, "working-directory")
            if workdir is not None:
                enforcing = False
                problems.append(
                    f"its lint step runs in working-directory {workdir!r}, so "
                    "the command resolves to a different file than this "
                    "repository's script"
                )
            found.append((job, step, enforcing, problems))
    return found


def _pull_request_restrictions(yaml_doc) -> list[str]:
    on = _on_field(yaml_doc)
    pr = on.get("pull_request") if isinstance(on, dict) else None
    return sorted(pr) if isinstance(pr, dict) else []


def _is_truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() not in ("", "false")


def main() -> int:
    # Do not let abbreviated options bypass the gate.
    parser = argparse.ArgumentParser(description = __doc__, allow_abbrev = False)
    parser.add_argument(
        "--workflows-dir",
        type = Path,
        default = DEFAULT_WORKFLOWS_DIR,
        help = "Override the workflows directory (used by tests).",
    )
    parser.add_argument(
        "--require-host",
        action = "store_true",
        default = None,
        help = "Require a workflow that runs this script on unfiltered "
        "`pull_request`. Defaults on for the live tree, off for a "
        "fixture directory.",
    )
    parser.add_argument(
        "--no-require-host",
        dest = "require_host",
        action = "store_false",
        help = "Skip the host-wiring check.",
    )
    args = parser.parse_args()
    workflows_dir = args.workflows_dir

    require_host = args.require_host
    if require_host is None:
        require_host = workflows_dir.resolve() == DEFAULT_WORKFLOWS_DIR.resolve()

    findings: list[str] = []
    workflows = sorted(list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml")))
    pr_triggered: list[tuple[Path, list[str]]] = []
    publish_triggered: list[tuple[Path, list[str]]] = []
    publish_restore_prefixes: list[tuple[Path, list[str]]] = []
    unfiltered_hosts: list[Path] = []

    for path in workflows:
        doc = _load_workflow(path)
        triggers = _trigger_set(doc)

        for t in BANNED_TRIGGERS:
            if t in triggers:
                findings.append(
                    f"{path.name}: BANNED trigger '{t}' (TanStack "
                    "compromise pattern: fork PRs run in base-repo context). Switch to "
                    "'pull_request' and use a deploy-on-merge workflow for "
                    "any privileged step."
                )

        for t in RESTRICTED_TRIGGERS:
            if t in triggers:
                text = path.read_text(encoding = "utf-8")
                if "lint:workflow_triggers-allow-workflow_run" not in text:
                    findings.append(
                        f"{path.name}: RESTRICTED trigger '{t}' requires an "
                        "explicit `# lint:workflow_triggers-allow-workflow_run` "
                        "comment somewhere in the file, with a justification."
                    )

        lint_steps = _lint_steps(doc)
        if lint_steps:
            problems = []
            restrictions = _pull_request_restrictions(doc)
            if restrictions:
                problems.append(
                    f"its 'pull_request' trigger is narrowed by "
                    f"{' + '.join(restrictions)}, so a PR adding that skips "
                    "this workflow for its own PR"
                )
            config_problem = _pull_request_config_problem(doc)
            if config_problem:
                problems.append(config_problem)
            if any(
                _is_truthy(job.get("continue-on-error"))
                or _is_truthy(step.get("continue-on-error"))
                for job, step, _, _ in lint_steps
            ):
                problems.append(
                    "its lint step is continue-on-error, so findings cannot fail the run"
                )
            if any(
                job.get("if") is not None or step.get("if") is not None
                for job, step, _, _ in lint_steps
            ):
                problems.append(
                    "its lint step is gated by an 'if:' condition, so the gate "
                    "can be skipped while the run still succeeds"
                )
            if any(job.get("needs") is not None for job, _, _, _ in lint_steps):
                problems.append(
                    "its lint job declares 'needs:', so a skipped prerequisite "
                    "skips the gate without failing the run"
                )
            for _, _, _, step_problems in lint_steps:
                problems.extend(step_problems)
            if problems:
                findings.append(
                    f"{path.name}: runs {LINT_SCRIPT_NAME} but "
                    + ", and ".join(problems)
                    + ". The gate must run, and be able to fail, on every PR."
                )
            elif "pull_request" in triggers and any(enforcing for _, _, enforcing, _ in lint_steps):
                unfiltered_hosts.append(path)

        if "pull_request" in triggers:
            pr_triggered.append((path, _extract_cache_keys(path)))
        is_dispatch_only = "workflow_dispatch" in triggers and not (
            "push" in triggers or "pull_request" in triggers
        )
        if path.stem in PUBLISH_WORKFLOW_STEMS or is_dispatch_only:
            publish_triggered.append((path, _extract_cache_keys(path)))
            publish_restore_prefixes.append((path, _extract_restore_key_prefixes(path)))

    if require_host and not unfiltered_hosts:
        findings.append(
            f"no workflow runs {LINT_SCRIPT_NAME} on an unfiltered "
            "'pull_request' trigger, so this gate does not cover every PR. "
            "Restore the workflow-trigger-lint workflow."
        )

    pr_workflow_paths = [pth for pth, _ in pr_triggered]
    pr_reachable = sorted(_pr_reachable_action_dirs(workflows_dir, pr_workflow_paths))
    pr_callers = pr_workflow_paths + pr_reachable
    composite_keys: list[str] = []
    shell_built: set = set()
    shell_literals: set = set()
    for pth in pr_workflow_paths:
        text = pth.read_text(ENC)
        built = _shell_built_key_prefixes(text)
        composite_keys.extend(built)
        shell_built.update(built)
        shell_literals.update(_shell_output_keys(text))
    for action_path in pr_reachable:
        composite_keys.extend(_extract_cache_keys(action_path))
        resolved = _resolved_inputs(pr_callers, _target_name(action_path))
        names, all_literal = resolved.get("name", (set(), False))[:2]
        built = _shell_built_key_prefixes(action_path.read_text(ENC), names, all_literal)
        composite_keys.extend(built)
        shell_literals.update(_shell_output_keys(action_path.read_text(ENC)))
        # A shell-built value is a truncated head even with no `${{` left in it.
        shell_built.update(built)

    for action_path in sorted(
        _pr_reachable_action_dirs(workflows_dir, [pth for pth, _ in publish_triggered])
    ):
        publish_triggered.append((action_path, _extract_cache_keys(action_path)))
        publish_restore_prefixes.append((action_path, _extract_restore_key_prefixes(action_path)))

    # Composite keys too: an exact match was the original cache-poisoning shape.
    input_namespaces = _input_namespaces(pr_callers, pr_reachable)
    publish_callers = [pth for pth, _ in publish_triggered]
    publish_reachable = sorted(_pr_reachable_action_dirs(workflows_dir, publish_callers))
    publish_namespaces = _input_namespaces(publish_callers, publish_reachable)
    publish_shell: set = set()
    # (path, key) is not unique across jobs, so keep every scope.
    pub_scope_list: dict = {}
    for pth in publish_callers + publish_reachable:
        for jid, key in _scoped_cache_keys(pth):
            pub_scope_list.setdefault((pth.as_posix(), key), []).append((pth.as_posix(), jid))
        text = pth.read_text(ENC)
        publish_shell.update(_shell_built_key_prefixes(text))
        publish_shell.update(_shell_output_keys(text))
    publish_producers: dict = {}
    for pth in publish_callers + publish_reachable:
        publish_producers.update(_producer_steps(pth))
    pr_by_target = _namespaces_by_target(pr_callers, pr_reachable)
    publish_by_target = _namespaces_by_target(publish_callers, publish_reachable)

    pr_sites = [
        ({}, k, (pth.as_posix(), jid))
        for pth, _keys in pr_triggered
        for jid, k in _scoped_cache_keys(pth)
    ]
    pr_sites += [({}, k, None) for k in sorted(shell_built | shell_literals)]
    for target, namespace in pr_by_target.items():
        pr_sites += [
            (namespace, k, (target.as_posix(), jid)) for jid, k in _scoped_cache_keys(target)
        ]

    pr_keys: set = set()
    pr_undecided: list = []
    pr_producers: dict = {}
    for pth in pr_workflow_paths + list(pr_reachable):
        pr_producers.update(_producer_steps(pth))
    for namespace, key, scope in pr_sites:
        literals, complete = _expand_key(key, namespace, pr_producers, scope)
        pr_keys.update(k for k in literals if "${{" not in k)
        if not complete and not (
            _DELEGATED_KEY.fullmatch(key.strip())
            and _delegation_is_read(key.strip(), pr_producers, scope)
        ):
            pr_undecided.append((key, _prefix_candidates(key)))
    pr_raw_unresolved = {raw.strip() for raw, _heads in pr_undecided}

    for pub_path, pub_keys in publish_triggered:
        # Use this target's inputs, not the merged view; an empty namespace leaves a dispatch input undecidable.
        pub_ns = publish_by_target.get(pub_path, {})
        for raw in pub_keys:
            scopes = pub_scope_list.get((pub_path.as_posix(), raw)) or [None]
            pub_scope = next(
                (
                    sc
                    for sc in scopes
                    if sc is None
                    or not _DELEGATED_KEY.fullmatch(raw.strip())
                    or not _delegation_is_read(raw.strip(), publish_producers, sc)
                ),
                scopes[0],
            )
            literals, complete = _expand_key(raw, pub_ns, publish_producers, pub_scope)
            if _DELEGATED_KEY.fullmatch(raw.strip()):
                read = _delegation_is_read(raw.strip(), publish_producers, pub_scope)
                literals = sorted(publish_shell) if read else [raw.strip()]
                complete = read
            # Identical spellings around an unexpandable expression collide at run time.
            if not complete and raw.strip() in pr_raw_unresolved:
                findings.append(
                    f"{pub_path.name}: cache key {raw.strip()!r} is spelled identically "
                    "in a PR-triggered workflow. Neither value can be resolved here, "
                    "but two identical keys resolve identically at run time, so a fork "
                    "PR could write the entry this workflow restores. Add a unique "
                    "suffix (e.g. '-publish-only')."
                )
                continue
            for k in literals:
                if k in pr_keys:
                    findings.append(
                        f"{pub_path.name}: cache key {k!r} is also declared in a "
                        "PR-triggered workflow. A fork PR could poison this cache "
                        "and the publish workflow would restore it on next run. "
                        "Add a unique suffix (e.g. '-publish-only') to partition "
                        "the namespaces."
                    )
                    continue
                if "${{" in k:
                    if _DELEGATED_KEY.fullmatch(k.strip()) and _delegation_is_read(
                        k.strip(), publish_producers, pub_scope
                    ):
                        continue
                    # Publish keys with no literal head fail closed.
                    heads = [h for h in _prefix_candidates(k) if h]
                    reported = False
                    for literal in sorted(pr_keys):
                        if not heads or any(literal.startswith(h) for h in heads):
                            findings.append(
                                f"{pub_path.name}: cache key {k!r} cannot be shown not "
                                f"to collide with the PR-written key {literal!r}, "
                                "because this check cannot resolve the publish key's "
                                "value. Give it a unique suffix (e.g. "
                                "'-publish-only'), or make it literal."
                            )
                            reported = True
                            break
                    if reported:
                        continue
                    for raw_pr, pr_heads in pr_undecided:
                        fixed = [h for h in pr_heads if h]
                        if (
                            not heads
                            or not fixed
                            or any(h.startswith(f) or f.startswith(h) for h in heads for f in fixed)
                        ):
                            findings.append(
                                f"{pub_path.name}: cache key {k!r} and the PR-reachable "
                                f"key {raw_pr!r} can both resolve to the same value, "
                                "and neither can be resolved here. Give the publish key "
                                "a unique suffix (e.g. '-publish-only'), or make one of "
                                "them literal."
                            )
                            break
                    continue
                # Fail closed: an unsettled PR key may still match this publish key.
                for raw_pr, heads in pr_undecided:
                    fixed = [h for h in heads if h]
                    if not fixed or any(k.startswith(h) for h in fixed):
                        findings.append(
                            f"{pub_path.name}: cache key {k!r} cannot be shown not to "
                            f"collide with the PR-reachable key {raw_pr!r}, whose value "
                            "this check cannot resolve. Give the publish key a unique "
                            "suffix (e.g. '-publish-only'), or make the PR key literal."
                        )
                        break

    # restore-keys matches by prefix: a publish run can adopt a PR entry.
    pr_heads: set = set()
    truncated_heads: set = set()
    undecidable_pr_keys: list[str] = []
    for k in list(pr_keys) + composite_keys:
        cands = _prefix_candidates(k)
        if cands:
            pr_heads.update(cands)
            if _is_truncated(k) or k in shell_built:
                truncated_heads.update(cands)
        elif _INPUT_KEY.fullmatch(k.strip()):
            # inputs.X is caller-supplied: a PR caller can write that namespace.
            field = _INPUT_KEY.fullmatch(k.strip()).group(1)
            vals, resolved = input_namespaces.get(field, (set(), False))
            heads = [h for v in sorted(vals) for h in _prefix_candidates(v)]
            pr_heads.update(heads)
            truncated_heads.update(
                h for v in sorted(vals) if _is_truncated(v) for h in _prefix_candidates(v)
            )
            if not resolved:
                undecidable_pr_keys.append(k)
        elif _DELEGATED_KEY.fullmatch(k.strip()):
            continue
        else:
            undecidable_pr_keys.append(k)

    for pub_path, prefixes in publish_restore_prefixes:
        for prefix in prefixes:
            prefix_ns = publish_by_target.get(pub_path, {})
            expanded_prefixes, _ok = _expand_key(prefix, prefix_ns)
            pub_heads = [
                head for candidate in expanded_prefixes for head in _prefix_candidates(candidate)
            ]
            if not pub_heads:
                findings.append(
                    f"{pub_path.name}: restore-keys entry {prefix!r} begins with an "
                    "expression, so what it can restore is not decidable here. Give it a "
                    "literal prefix."
                )
                continue
            for pub_head in pub_heads:
                hit = next(
                    (
                        h
                        for h in sorted(pr_heads)
                        if _prefix_compatible(h, pub_head, h in truncated_heads)
                    ),
                    None,
                )
                if hit is not None:
                    findings.append(
                        f"{pub_path.name}: restore-keys prefix {pub_head!r} matches "
                        f"{hit!r}, a cache key namespace a PR-triggered workflow writes. "
                        "A prefix restore takes the newest matching entry, so this "
                        "publish workflow could adopt a cache a pull request produced "
                        "even though no key is equal. Partition the namespaces, or drop "
                        "the restore-keys fallback on the publish side."
                    )
                    break
            else:
                for k in undecidable_pr_keys:
                    findings.append(
                        f"{pub_path.name}: restore-keys prefix {prefix!r} cannot be "
                        f"compared against PR cache key {k!r}, which begins with an "
                        "expression this check cannot expand, so whether the prefix "
                        "reaches that namespace is undecidable. Give the PR key a "
                        "literal prefix."
                    )
                    break

    if findings:
        print("Workflow trigger lint failed with the following issues:", file = sys.stderr)
        for f in findings:
            print(f"  - {f}", file = sys.stderr)
        return 1

    print(
        f"OK: scanned {len(workflows)} workflow file(s); "
        f"no pull_request_target, no unjustified workflow_run, "
        f"no PR/publish cache-key collision."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
