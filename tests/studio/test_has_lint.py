# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The long-chat gate's static lint for non-subject :has() rules."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _has_lint as lint  # noqa: E402


@pytest.mark.parametrize(
    "selector, bad",
    [
        (".a:has(.b)", False),
        (".a .b:has(.c)", False),
        (".a:has(.b)::after", False),
        (".a:has(.b), .c", False),
        ('[data-a="b c"]:has(.d)', False),
        (".x:not(:has(.y))", False),
        (".a:has(.b) .c", True),
        (".a:has(> .b) > .c", True),
        (".a:has(.b) + .c", True),
        (".x:not(:has(.y)) .z", True),
        (".c, .a:has(.b) .d", True),
        # Tailwind group-has-* compiles to this
        (r".group-has-\[\:checked\]\:x:is(:where(.group):has(:checked) *)", True),
        (
            ":is([data-wallpaper-workspace], [data-chat-content-root]):has(> .chat-wallpaper[data-ready]) .thread-bottom-fade",
            True,
        ),
        (".hub-readme-prose :is(p, div):has(> a:nth-of-type(2) > img) img", True),
        (".hub-readme-prose :is(p, div):has(> a:nth-of-type(2) > img)", False),
        # arithmetic and attribute values are not combinators
        (".a:has(.b):nth-child(2n+1)", False),
        (".a:has(.b):nth-of-type(3n + 2)", False),
        (".a:has(.b):nth-last-child(-n+3)", False),
        (".a:has(.b) :nth-child(2n+1)", True),
        ('[data-x="a>b"]:has(.c)', False),
        ('[data-x="a ~ b"]:has(.c)', False),
        ('.a:has(.b)[data-x="1+2"]', False),
        ('.a:has([data-x="p > q"]) > .c', True),
        (".a:has(.b):is(:nth-child(2n+1), .c)", False),
    ],
)
def test_non_subject_has(selector, bad):
    assert lint.non_subject_has(selector) is bad


@pytest.mark.parametrize(
    "selector, bad",
    [
        ('.a [class*="b"]', False),
        ('.a [class*="b"]:hover::after', False),
        ('.a:not([class*="b"]), .c', False),
        ('.a .b:not(.dark [class*="c"])', False),
        (r".\[\&_svg\:not\(\[class\*\=\'size-\'\]\)\]\:size-4 svg:not([class*='size-'])", False),
        ('[data-class="b"] .c', False),
        ('[data-x="[class*=b]"] .c', False),
        ('[class*="b"] .c', True),
        ('.a[class^="b"] > .c', True),
        ('[class="b"] + .c', True),
        (".c, [class~='b'] .d", True),
        (":is(.a, .b) button:not([class*=':size-3'], [data-x]) svg", True),
        (
            'html[data-glass] [class*="hover:x"]:is(:hover, .y) [class*="hover:x"]',
            True,
        ),
        ('.a:has([class*="b"]) .c', False),
    ],
)
def test_non_subject_class_attribute(selector, bad):
    assert lint.non_subject_class_attribute(selector) is bad
    assert lint.class_attribute_offenders([selector, selector]) == ([selector] if bad else [])


def test_new_rules_fail_and_gone_rules_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(lint, "ALLOWLIST", tmp_path / "allow.txt")
    lint.write_allowlist([".a:has(.b) .c", ".old:has(.x) .y"])
    assert lint.allowlist() == {".a:has(.b) .c", ".old:has(.x) .y"}
    found = lint.offenders([".a:has(.b) .c", ".a:has(.b) .c", ".n:has(.m) > .k", ".ok:has(.z)"])
    assert found == [".a:has(.b) .c", ".n:has(.m) > .k"]
    assert lint.check(found) == ([".n:has(.m) > .k"], [".old:has(.x) .y"])


def test_a_list_and_its_members_written_apart_are_the_same_rules(tmp_path, monkeypatch):
    """The build turns ``:is(A, B)`` into two rules, or two rules into one."""
    monkeypatch.setattr(lint, "ALLOWLIST", tmp_path / "allow.txt")
    apart = [".a:has(.b) .c", ".d:has(> .e):hover > .f", ".ok:hover"]
    known = lint.offenders(apart)
    assert known == apart[:2]
    lint.write_allowlist(known)
    for whole in (
        f":is({', '.join(apart)})",
        ", ".join(apart),
        f":is(:is({apart[0]}, {apart[1]}), {apart[2]})",
    ):
        assert lint.check(lint.offenders([whole])) == ([], [])
    assert lint.check(lint.offenders([f":is({', '.join(apart)}, .new:has(.x) .y)"])) == (
        [".new:has(.x) .y"],
        [],
    )
    # Only a selector that is nothing but the list: here the rest belongs to every member.
    assert lint.offenders([":is(.a:has(.b), .c) .d"]) == [":is(.a:has(.b), .c) .d"]


def test_allowlist_is_well_formed():
    allow = lint.allowlist()
    assert allow, "has_subject_allowlist.txt is empty or missing"
    assert all(
        lint.non_subject_has(s) for s in allow
    ), "allowlist holds a selector the lint would not flag"
    assert (
        set(lint.offenders(sorted(allow))) == allow
    ), "allowlist holds a list the lint reads member by member"
