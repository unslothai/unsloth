# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    path = ROOT / relative
    if not path.exists():
        path = ROOT / "unsloth_repo" / relative
    return path.read_text(encoding = "utf-8")


def test_preset_interface_includes_load_config():
    policy = _read("studio/frontend/src/features/chat/presets/preset-policy.ts")
    assert "loadConfig?: PresetLoadConfig" in policy


def test_preset_save_captures_load_config():
    sheet = _read("studio/frontend/src/features/chat/chat-settings-sheet.tsx")
    assert "capturePresetLoadConfig()" in sheet
    assert "applyPresetLoadConfig" in sheet


def test_preset_apply_restores_load_config():
    sheet = _read("studio/frontend/src/features/chat/chat-settings-sheet.tsx")
    assert "if (p.loadConfig)" in sheet
    assert "applyPresetLoadConfig(p.loadConfig)" in sheet


def test_persisted_preset_serializes_load_config():
    storage = _read("studio/frontend/src/features/chat/utils/chat-settings-storage.ts")
    assert "normalizePresetLoadConfig(item.loadConfig)" in storage
    api = _read("studio/frontend/src/features/chat/api/chat-settings-api.ts")
    assert "loadConfig?: Record<string, unknown>" in api


def test_capture_reads_gguf_loaded_context():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    assert "store.loadedContextLength" in source
    assert "effectiveContextLength" in source


def test_apply_skips_missing_load_config():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    assert "if (config == null)" in source
    # The preset starts from the runtime config (#19154), which carries selectedGpuIds.
    assert "const current = currentRuntimePerModelConfig();" in source
    assert "...current," in source
    assert (
        "selectedGpuIds"
        not in source.split("export function applyPresetLoadConfig", 1)[1].split("\nexport ", 1)[0]
    )
    runtime = _read(
        "studio/frontend/src/features/model-picker/model-config/apply-per-model-config.ts"
    )
    assert "selectedGpuIds: s.selectedGpuIds," in runtime
    sheet = _read("studio/frontend/src/features/chat/chat-settings-sheet.tsx")
    assert "if (p.loadConfig)" in sheet


def test_hydration_does_not_replay_preset_load_config():
    store = _read("studio/frontend/src/features/chat/stores/chat-runtime-store.ts")
    assert "applyPresetLoadConfig(activeDefinition.loadConfig)" not in store


def test_capture_coalesces_default_load_knobs():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    assert "coalesceDefaultLoadKnobs" in source
    assert "DEFAULT_MAX_SEQ_LENGTH" in source


def test_backend_chat_preset_accepts_load_config():
    routes = _read("studio/backend/routes/chat_history.py")
    assert "class ChatPresetLoadConfig" in routes
    assert "loadConfig: Optional[ChatPresetLoadConfig]" in routes


def test_preset_load_config_carries_parallel_slots():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    assert '| "nParallel"' in source
    assert "nParallel: snapshot.nParallel ?? null" in source
    assert "nParallel: config.nParallel ?? null" in source
    assert "N_PARALLEL_MAX, Math.round(partial.nParallel)" in source
    routes = _read("studio/backend/routes/chat_history.py")
    assert (
        "nParallel: Optional[int] = Field(default = None, ge = PARALLEL_MIN, le = PARALLEL_MAX)"
        in routes
    )


def test_preset_load_config_carries_reasoning_budget():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    assert '| "reasoningBudget"' in source
    assert '| "reasoningBudgetMessage"' in source
    assert "reasoningBudget: capturesReasoning ? snapshot.reasoningBudget : -1" in source
    assert "? snapshot.reasoningBudgetMessage" in source
    routes = _read("studio/backend/routes/chat_history.py")
    # bool subclasses int, so a lax parse would take `true` as 1.
    assert "reasoningBudget: NotABoolean" in routes
    assert "reasoningBudgetMessage: Optional[str]" in routes


def test_diffusion_suppresses_reasoning_without_dropping_gguf_context():
    """Folding diffusion into isGguf would drop the GGUF context length."""
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    capture = source[source.index("export function capturePresetLoadConfig") :]
    capture = capture[: capture.index("\n}")]
    gguf_test = capture[capture.index("const isGguf") : capture.index("const capturesReasoning")]
    assert (
        "loadedIsDiffusion" not in gguf_test
    ), "a diffusion GGUF is still a GGUF; its resolved context has to capture"
    assert "const capturesReasoning = isGguf && !store.loadedIsDiffusion" in capture


def test_preset_summary_marks_a_budget_message():
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    body = source[source.index("export function formatPresetLoadConfigSummary") :]
    body = body[: body.index("\n}")]
    assert "config.reasoningBudgetMessage" in body, (
        "a message-only preset summarises to null, so the Preset section shows no "
        "load settings at all for a config that is not default"
    )
    assert (
        "${config.reasoningBudgetMessage}" not in body
    ), "the message is free prose up to 8 KiB; the summary takes a marker only"


def _balanced(
    source: str,
    open_at: int,
    opener: str = "(",
    closer: str = ")",
) -> str:
    depth = 0
    for index in range(open_at, len(source)):
        if source[index] == opener:
            depth += 1
        elif source[index] == closer:
            depth -= 1
            if depth == 0:
                return source[open_at + 1 : index]
    raise AssertionError(f"unbalanced {opener} at {open_at}")


_TOP_LEVEL_DECLARATION = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:function|const|class)\s+(\w+)", re.MULTILINE
)


def _component_body(source: str, name: str) -> str:
    """A module-wide search lets a sibling mask a repointed selector."""
    starts = [(match.start(), match.group(1)) for match in _TOP_LEVEL_DECLARATION.finditer(source)]
    for index, (offset, declared) in enumerate(starts):
        if declared == name:
            end = starts[index + 1][0] if index + 1 < len(starts) else len(source)
            return source[offset:end]
    raise AssertionError(f"no top-level declaration of {name}; was the component renamed?")


def _store_selectors(source: str) -> list:
    out, needle = [], "useChatRuntimeStore("
    start = source.find(needle)
    while start != -1:
        out.append(_balanced(source, start + len(needle) - 1))
        start = source.find(needle, start + 1)
    return out


def _without_comments(source: str) -> str:
    out, index, quote = [], 0, None
    while index < len(source):
        char = source[index]
        if quote is not None:
            out.append(char)
            if char == "\\":
                out.append(source[index + 1 : index + 2])
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
            out.append(char)
        elif source.startswith("//", index):
            index = source.find("\n", index)
            if index == -1:
                break
            continue
        elif source.startswith("/*", index):
            end = source.find("*/", index + 2)
            index = len(source) if end == -1 else end + 2
            out.append(" ")
            continue
        else:
            out.append(char)
        index += 1
    return "".join(out)


_RESERVED = frozenset(
    "await break case catch class const continue debugger default delete do else export extends "
    "finally for function if import in instanceof let new return super switch this throw try "
    "typeof var void while with yield".split()
)
_LITERAL_NAMES = frozenset({"null", "undefined", "true", "false"})
_TOKEN = re.compile(
    r"\s*(?:(?P<string>'[^'\\\n]*'|\"[^\"\\\n]*\")"
    r"|(?P<number>\d+(?:\.\d+)?(?![\w$.]))"
    r"|(?P<name>[A-Za-z_$][\w$]*)"
    r"|(?P<op>\?\?|\?\.(?!\d)|===|!==|==|!=|<=|>=|&&|\|\||[-?:()\[\].,<>!]))"
)
_COLLAPSING = frozenset({"===", "!==", "==", "!=", "<", ">", "<=", ">=", "&&", "||", "!", "?"})
_UNARY_AFTER = _COLLAPSING | {None, ":", "(", ",", "??"}


def _tokens(expression: str):
    """Anything outside this subset is refused, so nothing can bind, write or hide a read."""
    raw, index, end = [], 0, len(expression.rstrip())
    while index < end:
        match = _TOKEN.match(expression, index)
        if match is None:
            return None
        if match.group(match.lastgroup) == "?.":
            return None
        raw.append((match.lastgroup, match.group(match.lastgroup)))
        index = match.end()
    out, stack = [], []
    index = 0
    while index < len(raw):
        kind, text = raw[index]
        previous = out[-1] if out else (None, None)
        member = previous[1] == "."
        if kind == "name" and text in _RESERVED and not member:
            return None
        if text == "-":
            following = raw[index + 1] if index + 1 < len(raw) else (None, None)
            if previous[1] not in _UNARY_AFTER or following[0] != "number":
                return None
            out.append(("number", "-" + following[1]))
            index += 2
            continue
        if text == "[":
            if index + 2 >= len(raw) or raw[index + 2][1] != "]" or raw[index + 1][0] != "string":
                return None
            key = raw[index + 1][1][1:-1]
            if previous[0] != "name" and previous[1] != ")":
                return None
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", key):
                return None
            out += [("op", "."), ("name", key)]
            index += 3
            continue
        if text == "(":
            callee = previous[0] == "name" and previous[1] not in _LITERAL_NAMES
            stack.append("call" if callee or previous[1] == ")" else "group")
            out.append((stack[-1], "("))
        elif text == ")":
            if not stack:
                return None
            out.append((stack.pop(), ")"))
        elif text == "," and (not stack or stack[-1] != "call"):
            return None
        else:
            out.append((kind, text))
        index += 1
    return out if not stack else None


def _unwrapped(tokens: list) -> list:
    while tokens and tokens[0] == ("group", "("):
        depth = 0
        for index, (kind, text) in enumerate(tokens):
            depth += text == "(" and kind in ("call", "group")
            depth -= text == ")" and kind in ("call", "group")
            if depth == 0:
                break
        if index != len(tokens) - 1:
            return tokens
        tokens = tokens[1:-1]
    return tokens


def _top_level(tokens: list):
    depth = 0
    for index, (kind, text) in enumerate(tokens):
        if kind in ("call", "group"):
            depth += 1 if text == "(" else -1
        elif depth == 0:
            yield index, text


def _paths(tokens: list, guards: tuple = ()) -> list:
    tokens = _unwrapped(tokens)
    marks = [index for index, text in _top_level(tokens) if text in ("?", ":")]
    if not marks or tokens[marks[0]][1] != "?":
        return [(tokens, guards)]
    open_questions = 0
    for index in marks:
        open_questions += 1 if tokens[index][1] == "?" else -1
        if open_questions == 0:
            condition = tokens[: marks[0]]
            return _paths(tokens[marks[0] + 1 : index], guards + ((condition, True),)) + _paths(
                tokens[index + 1 :], guards + ((condition, False),)
            )
    return [([], guards)]


def _value(token):
    kind, text = token
    if kind == "number":
        return float(text)
    if kind == "string":
        return ("string", text[1:-1])
    return text if kind == "name" and text in _LITERAL_NAMES else None


def _pinned(guard: list, taken: bool, access: list):
    """Only strict ===/!== pins a value; zero pins nothing, as === 0 also takes -0."""
    guard = _unwrapped(guard)
    if taken:
        if any(text == "||" for _, text in _top_level(guard)):
            return None
        cuts = [-1] + [index for index, text in _top_level(guard) if text == "&&"] + [len(guard)]
        conjuncts = [_unwrapped(guard[a + 1 : b]) for a, b in zip(cuts, cuts[1:])]
    else:
        conjuncts = [guard]
    operator = "===" if taken else "!=="
    size = len(access)
    for conjunct in conjuncts:
        if len(conjunct) != size + 2:
            continue
        if conjunct[:size] == access and conjunct[size] == ("op", operator):
            literal = conjunct[size + 1]
        elif conjunct[2:] == access and conjunct[1] == ("op", operator):
            literal = conjunct[0]
        else:
            continue
        value = _value(literal)
        if value is not None and value != 0.0:
            return value
    return None


def _reads_field(arm: list, access: list) -> bool:
    """A call on the field is trusted, since source cannot see inside it."""
    if any(text in _COLLAPSING for _, text in arm):
        return False
    size = len(access)
    for index in range(len(arm) - size + 1):
        if arm[index : index + size] != access:
            continue
        before = arm[index - 1][1] if index else None
        after = arm[index + size] if index + size < len(arm) else None
        if before == ".":
            continue
        if after is None or after[1] in (",", "??") or after == ("call", ")"):
            return True
    return False


def _selector_reads(selector: str, field: str) -> bool:
    """Zustand re-renders on the result: every path must return the field or a pinned literal."""
    selector = _without_comments(selector)
    plain = re.match(r"\s*\(?\s*([A-Za-z_$][\w$]*)\s*\)?\s*(?::[^=]*)?=>", selector)
    destructured = re.match(r"\s*\(?\s*\{([^}]*)\}\s*\)?\s*(?::[^=]*)?=>", selector)
    if plain is not None:
        access = [("name", plain.group(1)), ("op", "."), ("name", field)]
        body = selector[plain.end() :]
    elif destructured is not None:
        locals_ = {}
        for entry in destructured.group(1).split(","):
            name, _, alias = entry.partition(":")
            locals_[name.strip()] = alias.strip() or name.strip()
        if field not in locals_:
            return False
        access = [("name", locals_[field])]
        body = selector[destructured.end() :]
    else:
        return False
    body = body.strip().removesuffix(",").strip()
    if body.startswith("{"):
        # A line break straight after `return` returns undefined.
        match = re.fullmatch(r"\{\s*return(?![\w$])[ \t]*(?=[^\s;}])([^;{}]*?)\s*;?\s*\}", body)
        if match is None:
            return False
        body = match.group(1)
    tokens = _tokens(body)
    if not tokens:
        return False
    return all(
        _reads_field(arm, access)
        or (
            len(arm) == 1
            and _value(arm[0]) is not None
            and any(_pinned(guard, taken, access) == _value(arm[0]) for guard, taken in guards)
        )
        for arm, guards in _paths(tokens)
    )


def _memo_dependency_lists(source: str) -> dict:
    out = {}
    for match in re.finditer(r"const\s+([A-Za-z_$][\w$]*)\s*=\s*useMemo\(", source):
        body = _balanced(source, match.end() - 1)
        bracket = body.rfind("[")
        if bracket != -1:
            names = _balanced(body, bracket, "[", "]")
            out[match.group(1)] = [name.strip() for name in names.split(",") if name.strip()]
    return out


SELECTOR_CASES = [
    ("(s) => s.reasoningBudget", True),
    ("(store) => store.reasoningBudget", True),
    ("(s: RuntimeState) => s.reasoningBudget", True),
    ("s => s.reasoningBudget", True),
    ("(s) => (s.reasoningBudget)", True),
    ('(s) => s["reasoningBudget"]', True),
    ("(s) => s.reasoningBudget /* the effective one */", True),
    ("(s) => s.reasoningBudget ?? s.fallback", True),
    ("(s) => formatBudget(s.reasoningBudget)", True),
    ("(s) => formatBudget(s.reasoningBudget, 2)", True),
    ("(s) => String(s.reasoningBudget)", True),
    ("(s) => { return s.reasoningBudget; }", True),
    ("(s) => { return s.enabled ? s.reasoningBudget : s.reasoningBudget }", True),
    ("(s) => s.reasoningBudget,", True),
    # The `??` arm is accepted by the contract, not proved.
    (
        "(s) => s.reasoningBudget === s.loadedReasoningBudget "
        "? (s.loadedReasoningBudgetRequested ?? s.reasoningBudget) : s.reasoningBudget",
        True,
    ),
    ("({ reasoningBudget }) => reasoningBudget", True),
    ("({ reasoningBudget: budget }) => budget", True),
    ("({ reasoningBudget, loaded }) => (loaded ? reasoningBudget : reasoningBudget)", True),
    ("({ loadedReasoningBudget }) => loadedReasoningBudget", False),
    ("({ reasoningBudget, other }) => other", False),
    ("(s) => s.reasoningBudgetMessage", False),
    ("(s) => s.reasoningBudgets", False),
    ("(s) => other.s.reasoningBudget", False),
    ("({ reasoningBudget }) => s.other.reasoningBudget", False),
    ('(s) => "s.reasoningBudget"', False),
    ("{ budget: state.reasoningBudget }", False),
    ("(s) => s.enabled ? s.reasoningBudget : s.fallback", False),
    ("(s) => s.mode ? s.on ? s.reasoningBudget : s.q : s.reasoningBudget", False),
    ("(s) => s.mode ? s.on ? s.reasoningBudget : s.reasoningBudget : s.reasoningBudget", True),
    ("(s) => s.reasoningBudget ? s.other : s.other", False),
    ("(s) => s.reasoningBudget > 0 ? s.other : null", False),
    ("(s) => s.reasoningBudget !== null ? s.other : null", False),
    ("(s) => (s.enabled ? s.other : s.reasoningBudget).toString()", False),
    ("(s) => String(s.enabled ? s.reasoningBudget : s.nBatch)", False),
    ("(s) => s.reasoningBudget.length", False),
    ("(s) => s.reasoningBudget.toString()", False),
    ("(s) => (s.reasoningBudget).length", False),
    ("(s) => s.other?.format(s.reasoningBudget)", False),
    ("(s) => s.reasoningBudget === -1 ? -1 : s.reasoningBudget", True),
    ("(s) => -1 === s.reasoningBudget ? -1 : s.reasoningBudget", True),
    ("(s) => s.reasoningBudget !== null ? s.reasoningBudget : null", True),
    ("(s) => s.reasoningBudget === 'x' ? \"x\" : s.reasoningBudget", True),
    ('(s) => s.reasoningBudget === -1 && s.mode === "x" ? -1 : s.reasoningBudget', True),
    ("({ reasoningBudget: b }) => b === -1 ? -1 : b", True),
    ("(s) => s.reasoningBudget === -1 ? 0 : s.reasoningBudget", False),
    ("(s) => s.reasoningBudget != null ? s.reasoningBudget : null", False),
    ("(s) => s.reasoningBudget == 0 ? 0 : s.reasoningBudget", False),
    ("(s) => !(s.reasoningBudget === -1) ? -1 : s.reasoningBudget", False),
    ('(s) => s.reasoningBudget === -1 || s.mode === "x" ? -1 : s.reasoningBudget', False),
    ("(s) => s.reasoningBudget === -1 && s.on || s.x ? -1 : s.reasoningBudget", False),
    ("(s) => (s.reasoningBudget === -1) === false ? -1 : s.reasoningBudget", False),
    ("(s) => defaults.reasoningBudget === -1 ? -1 : s.reasoningBudget", False),
    ("(s) => s.reasoningBudget === 0 ? 0 : s.reasoningBudget", False),
    ("(s) => s.reasoningBudget > 0", False),
    ("(s) => !s.reasoningBudget", False),
    ("(s) => s.enabled && s.reasoningBudget", False),
    ("(s) => s.reasoningBudget || -1", False),
    ("(s) => { return\ns.reasoningBudget; }", False),
    ("(s) => { if (s.enabled) return s.reasoningBudget; return s.reasoningBudget; }", False),
    ("(s) => { const v = s.reasoningBudget; return v; }", False),
    ("(s) => { switch (s.mode) { default: return s.reasoningBudget; } }", False),
    ("(s) => (s = other).reasoningBudget", False),
    ("(s) => ((s) => s.reasoningBudget)(other)", False),
    ("(s) => (s.reasoningBudget, s.other)", False),
    ("(s) => `${s.reasoningBudget}`", False),
    ("(s) => /x/.test(s.name) ? s.other : s.reasoningBudget", False),
    ('(s) => s.reasoningBudget === "a\\nb" ? "a\\nb" : s.reasoningBudget', False),
    ("(s) => s.reasoningBudget / 1", False),
    ("(s) => s.reasoningBudget === 1e3 ? 1e3 : s.reasoningBudget", False),
    ("(s) => ({ budget: s.reasoningBudget })", False),
    ("(s) => [s.reasoningBudget][0]", False),
    ("(s) => s.reasoningBudget, shallow", False),
]


def test_the_subscription_predicate_accepts_refactors_and_rejects_non_subscriptions():
    for selector, expected in SELECTOR_CASES:
        assert _selector_reads(selector, "reasoningBudget") is expected, selector


def test_preset_sheet_reacts_to_a_reasoning_budget_change():
    sheet = _read("studio/frontend/src/features/chat/chat-settings-sheet.tsx")
    # Comments are stripped first: a commented-out selector is still a call to a text scan.
    panel = _without_comments(_component_body(sheet, "ChatSettingsPanel"))
    selectors = _store_selectors(panel)
    assert selectors, "ChatSettingsPanel makes no useChatRuntimeStore() call"
    dependency_lists = _memo_dependency_lists(panel)
    capturing = ("hasUnsavedPresetChanges", "currentLoadSummary")
    for memo in capturing:
        assert memo in dependency_lists, (
            f"no `const {memo} = useMemo(...)` with a dependency list in the sheet; if it was "
            "renamed, rename it here too, and check it still captures the preset config"
        )

    for field in ("reasoningBudget", "reasoningBudgetMessage"):
        assert any(_selector_reads(text, field) for text in selectors), (
            f"no useChatRuntimeStore selector returns a value derived from {field}, so a "
            "change to it does not re-render the component whose memos capture it. If one "
            "does, it is spelled outside what _selector_reads reads (see its docstring): "
            f"write it as `(s) => s.{field}` or a ternary over it"
        )
        for memo in capturing:
            assert field in dependency_lists[memo], (
                f"{memo} captures {field} through capturePresetLoadConfig() but does not list "
                f"it as a dependency, so it keeps a value computed before {field} changed"
            )


def _object_fields(body: str) -> dict[str, str]:
    fields, depth, quote, start, index = {}, 0, None, 0, 0
    padded = body + ","
    while index < len(padded):
        char = padded[index]
        if quote is not None:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            entry = padded[start:index].strip()
            start = index + 1
            if entry:
                key, value = entry.split(":", 1) if ":" in entry else (entry, entry)
                fields[key.strip()] = value.strip()
        index += 1
    return fields


def _conjuncts(tokens: list):
    tokens = _unwrapped(tokens)
    if not tokens:
        return None
    parts, start = [], 0
    for index, text in _top_level(tokens):
        if text in ("||", "?"):
            return None
        if text == "&&":
            left = _conjuncts(tokens[start:index])
            if left is None:
                return None
            parts.extend(left)
            start = index + 1
    if start:
        right = _conjuncts(tokens[start:])
        return None if right is None else parts + right
    return [tokens]


def _pair(lhs: list, op: str, rhs: list) -> tuple[list, list]:
    rev = {">=": "<=", "<=": ">="}.get(op, op)
    return (lhs + [("op", op)] + rhs, rhs + [("op", rev)] + lhs)


def _is_fixed_layers_expr(expr: str) -> bool:
    tokens = _tokens(expr)
    parts = _conjuncts(tokens) if tokens else None
    if not parts:
        return False
    norm = [[(k, f'"{v[1:-1]}"' if k == "string" else v) for k, v in part] for part in parts]
    gguf = [("name", "isGguf")]
    mode = [("name", "snapshot"), ("op", "."), ("name", "gpuMemoryMode")]
    layers = [("name", "snapshot"), ("op", "."), ("name", "gpuLayers")]
    manual_forms = _pair(mode, "===", [("string", '"manual"')])
    nonneg_forms = _pair(layers, ">=", [("number", "0")])
    not_null_forms = _pair(layers, "!=", [("name", "null")]) + _pair(
        layers, "!=", [("name", "undefined")]
    )
    not_strict_null = _pair(layers, "!==", [("name", "null")])
    not_strict_undef = _pair(layers, "!==", [("name", "undefined")])

    def is_coalesced_nonneg(part: list) -> bool:
        ops = [(i, t) for i, t in _top_level(part) if t in (">=", "<=")]
        if len(ops) != 1:
            return False
        index, op = ops[0]
        raw_side, raw_zero = (
            (part[:index], part[index + 1 :]) if op == ">=" else (part[index + 1 :], part[:index])
        )
        side = _unwrapped(raw_side)
        if _unwrapped(raw_zero) != [("number", "0")] or len(side) == len(raw_side):
            return False
        return (
            len(side) == len(layers) + 2
            and side[: len(layers)] == layers
            and side[-2] == ("op", "??")
            and side[-1][0] == "number"
            and float(side[-1][1]) < 0
        )

    remaining = list(norm)
    for predicate in (lambda p: p == gguf, lambda p: p in manual_forms):
        match = next((i for i, p in enumerate(remaining) if predicate(p)), None)
        if match is None:
            return False
        remaining.pop(match)
    if len(remaining) == 1:
        return is_coalesced_nonneg(remaining[0])
    if len(remaining) == 2:
        return any(p in not_null_forms for p in remaining) and any(
            p in nonneg_forms for p in remaining
        )
    if len(remaining) == 3:
        return (
            any(p in not_strict_null for p in remaining)
            and any(p in not_strict_undef for p in remaining)
            and any(p in nonneg_forms for p in remaining)
        )
    return False


FIXED_LAYERS_CASES = [
    ('isGguf && snapshot.gpuMemoryMode === "manual" && (snapshot.gpuLayers ?? -1) >= 0', True),
    ("isGguf && snapshot.gpuMemoryMode === 'manual' && (snapshot.gpuLayers ?? -1) >= 0", True),
    ('(snapshot.gpuLayers ?? -1) >= 0 && "manual" === snapshot.gpuMemoryMode && isGguf', True),
    ('isGguf && snapshot.gpuMemoryMode === "manual" && 0 <= (snapshot.gpuLayers ?? -2)', True),
    (
        'isGguf && snapshot.gpuMemoryMode === "manual" && snapshot.gpuLayers != null && snapshot.gpuLayers >= 0',
        True,
    ),
    (
        'isGguf && snapshot.gpuMemoryMode === "manual" && snapshot.gpuLayers !== null && snapshot.gpuLayers !== undefined && snapshot.gpuLayers >= 0',
        True,
    ),
    ("isGguf", False),
    ('isGguf && snapshot.gpuMemoryMode === "manual"', False),
    ('isGguf && snapshot.gpuMemoryMode !== "manual" && (snapshot.gpuLayers ?? -1) >= 0', False),
    ('isGguf && snapshot.gpuMemoryMode === "manual" && (snapshot.gpuLayers ?? -1) < 0', False),
    ('isGguf && snapshot.gpuMemoryMode === "manual" && (snapshot.gpuLayers ?? 0) >= 0', False),
    ('isGguf && snapshot.gpuMemoryMode === "manual" && snapshot.gpuLayers >= 0', False),
    ('isGguf && snapshot.gpuMemoryMode === "manual" && snapshot.gpuLayers ?? -1 >= 0', False),
    ('isGguf && snapshot.gpuMemoryMode === "manual" || (snapshot.gpuLayers ?? -1) >= 0', False),
    ('snapshot.gpuMemoryMode === "manual" && (snapshot.gpuLayers ?? -1) >= 0', False),
    (
        'isGguf && snapshot.gpuMemoryMode === "manual" && (snapshot.gpuLayers ?? -1) >= 0 ? true : false',
        False,
    ),
]


def test_fixed_layers_predicate_accepts_refactors_and_rejects_broken_guards():
    for expr, expected in FIXED_LAYERS_CASES:
        assert _is_fixed_layers_expr(expr) is expected, expr


def test_a_preset_records_a_self_sizing_load_s_pin_and_not_its_window():
    """Only a pinned window is stored; an unpinned one is reached again on replay."""
    source = _read("studio/frontend/src/features/chat/presets/preset-load-config.ts")
    body = source[source.index("export function capturePresetLoadConfig") :]
    body = body[: body.index("\n}\n")]
    assert "requestableContextLength(\n    capturedContextLength(" in body, body
    assert "isServedByLlamaCpp({\n    loadedIsGguf: store.loadedIsGguf," in body, body
    assert not re.search(r"LlamaCpp\(\{[^}]*?(\w+): (?!store\.[\w.]*\1,)", body), body
    assert (
        "isServedByMlx(\n    isGguf,\n    platform.deviceType,\n    platform.chatOnlyReason,\n"
        "    platform.mlxInference,\n  )" in body
    ), body
    compare = source[source.index("function toComparablePerModelConfig(") :]
    compare = compare[: compare.index("\n}\n")]
    assert "const pin = savedContextPin(config);" in compare, compare
    assert "customContextLength: pin,\n    maxSeqLength: null," in compare, compare
    rule = source[source.index("function requestableContextLength(") :]
    rule = rule[: rule.index("\n}\n")]
    assert "Math.min(MAX_SEQ_LENGTH_MAX, Math.max(CONTEXT_LENGTH_MIN," in rule, rule
    assert source.count("requestableContextLength(") == 3, source
    clean = _without_comments(body)
    needle = "capturedContextLength("
    assert clean.count(needle) == 1, body
    call_args = _balanced(clean, clean.index(needle) + len(needle) - 1).strip()
    assert call_args.startswith("{"), body
    obj = _balanced(call_args, 0, "{", "}")
    assert call_args == "{" + obj + "}", body
    fields = _object_fields(obj)
    assert _tokens(fields.get("loadedContextLength", "")) == _tokens(
        "store.loadedContextLength"
    ), body
    assert _tokens(fields.get("controlPin", "")) == _tokens("snapshot.customContextLength"), body
    # Without a pin only a fixed layer count of a GGUF keeps its window: preset-keeps-auto-context.test.ts.
    assert _is_fixed_layers_expr(fields.get("fixedLayers", "")), body
    assert "maxSeqLength: isMlx ? null : normalizeMaxSeqLength(" in body, body
