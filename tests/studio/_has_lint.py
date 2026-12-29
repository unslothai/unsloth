# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lints built CSS: no new non-subject :has() rules, like X:has(...) Y, or [class*=...]."""

from __future__ import annotations

import re
from pathlib import Path

ALLOWLIST = Path(__file__).resolve().parent / "has_subject_allowlist.txt"
RECURSE = (":is(", ":where(", ":not(", ":matches(", ":-webkit-any(", ":-moz-any(")

SELECTORS_JS = """(text) => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(text);
  const out = [];
  const walk = (list) => {
    for (const r of list) {
      if (typeof r.selectorText === 'string' && /:has\\(|\\[class/.test(r.selectorText)) out.push(r.selectorText);
      if (r.cssRules && r.cssRules.length) walk(r.cssRules);
    }
  };
  walk(sheet.cssRules);
  return out;
}"""


def _split_top(text: str, sep: str = ",") -> list[str]:
    parts, depth, bracket, quote, cur, i = [], 0, 0, "", [], 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            cur.append(text[i : i + 2])
            i += 2
            continue
        if quote:
            quote = "" if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c == "[":
            bracket += 1
        elif c == "]":
            bracket -= 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == sep and depth == 0 and bracket == 0:
            parts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _matching(text: str, start: int) -> int:
    depth, quote, i = 1, "", start
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if quote:
            quote = "" if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(text)


CLASS_ATTRIBUTE = re.compile(r"\[\s*class\s*[*^$~|]?=")


def _scan(selector: str, class_attribute: bool = False) -> tuple[bool, bool]:
    bad, has_here, any_has = False, False, False
    i, bracket, quote = 0, 0, ""
    s = selector.strip()
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if quote:
            quote = "" if c == quote else quote
            i += 1
            continue
        if c in "\"'":
            quote = c
        elif c == "[":
            bracket += 1
            if class_attribute and CLASS_ATTRIBUTE.match(s, i):
                has_here = any_has = True
        elif c == "]":
            bracket -= 1
        elif bracket == 0 and s.startswith(":has(", i):
            if not class_attribute:
                has_here = any_has = True
            i = _matching(s, i + 5) + 1
            continue
        elif bracket == 0 and any(s.startswith(p, i) for p in RECURSE):
            open_at = s.index("(", i) + 1
            close = _matching(s, open_at)
            for inner in _split_top(s[open_at:close]):
                inner_bad, inner_has = _scan(inner, class_attribute)
                bad = bad or inner_bad
                has_here = has_here or inner_has
                any_has = any_has or inner_has
            i = close + 1
            continue
        elif bracket == 0 and c == "(":
            # Other functional pseudo-class args are not selectors, so skip them whole.
            i = _matching(s, i + 1) + 1
            continue
        elif bracket == 0 and (c in ">+~" or c.isspace()):
            j = i
            while j < len(s) and (s[j].isspace() or s[j] in ">+~"):
                j += 1
            if j < len(s) and has_here:
                bad = True
            has_here = False
            i = j
            continue
        i += 1
    return bad, any_has


def non_subject_has(selector_list: str) -> bool:
    return any(_scan(sel)[0] for sel in _split_top(selector_list))


def non_subject_class_attribute(selector_list: str) -> bool:
    return any(_scan(sel, class_attribute = True)[0] for sel in _split_top(selector_list))


def class_attribute_offenders(selectors: list[str]) -> list[str]:
    return [s for s in dict.fromkeys(selectors) if non_subject_class_attribute(s)]


def offenders(selectors: list[str]) -> list[str]:
    seen, out = set(), []
    for sel in selectors:
        if sel not in seen and non_subject_has(sel):
            seen.add(sel)
            out.append(sel)
    return out


def allowlist() -> set[str]:
    if not ALLOWLIST.exists():
        return set()
    return {
        ln.rstrip("\n")
        for ln in ALLOWLIST.read_text(encoding = "utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    }


def write_allowlist(found: list[str]) -> None:
    head = (
        "# Non-subject :has() selectors main shipped when the gate's :has() lint was added (see _has_lint.py).\n"
        "# Being rewritten as data attributes; delete lines as they go. One selector per line, as Chromium\n"
        "# serializes it from the production build. Regenerate: LONG_THREAD_HAS_LINT_WRITE=1.\n"
    )
    ALLOWLIST.write_text(head + "\n".join(sorted(set(found))) + "\n", encoding = "utf-8")


def _branches(selector: str) -> set[str]:
    # The CSS build can serialize the same rules separately or inside a single :is().
    if selector.startswith(":is(") and _matching(selector, 4) == len(selector) - 1:
        return {s for s in _split_top(selector[4:-1]) if non_subject_has(s)}
    return {selector}


def check(found: list[str]) -> tuple[list[str], list[str]]:
    allow = allowlist()
    branches = {s: _branches(s) for s in allow.union(found)}
    permitted = {part for s in allow for part in branches[s]}
    present = {part for s in found for part in branches[s]}
    new = [s for s in found if not branches[s] <= permitted]
    stale = sorted(s for s in allow if not branches[s] <= present)
    return new, stale
