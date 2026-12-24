# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RFC 9535 JSONPath, on Windows in place of jsonpath_rust_bindings, which Smart App Control can refuse. A recipe must not
depend on the system, so "As the library" marks where this follows that library and not the RFC."""

from __future__ import annotations

import importlib.machinery
import json
import math
import re
import sys
import types
from functools import lru_cache

_LIBRARY = "jsonpath_rust_bindings"
_NOTHING = object()
_LARGEST = 2**53 - 1
_NAME = re.compile(
    r"[A-Za-z_\x80-\ud7ff\ue000-\U0010ffff][A-Za-z0-9_\x80-\ud7ff\ue000-\U0010ffff]*"
)
_INTEGER = re.compile(r"0|-?[1-9][0-9]*")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_STRING = re.compile(
    r""""(?:[^"\\\x00-\x1f]|\\(?:["bfnrt/\\]|u[0-9A-Fa-f]{4}))*"|'(?:[^'\\\x00-\x1f]|\\(?:['bfnrt/\\]|u[0-9A-Fa-f]{4}))*'"""
)
_FUNCTION = re.compile(r"([a-z][a-z0-9_]*)\(")
_WORD = re.compile(r"(?:true|false|null)(?![A-Za-z0-9_])")
_COMPARISON = re.compile(r"==|!=|<=|>=|<|>")
_SPACE = re.compile(r"[ \t\n\r]*")
_END_SIGN = re.compile(r"\\.|\[\^?\]?(?:\\.|\[[^\]]*\]|[^\]\\])*\]|\$", re.S)
_CLASS_NAME = re.compile(r"\[:(\^?)([a-z]+):\]")
_SETS = re.compile(r"&&|--|~~|\[[^\]]*\[")
_MULTI_LINE = re.compile(r"(?<!\\)\(\?[a-zA-Z]*m")
_PATTERN_SECONDS = 5


# As the library: a tuple is one node, or none if the path is not there. A list is a search, also with one node or none.
def _children(node):
    if isinstance(node, dict):
        node = list(node.values())
    return node if isinstance(node, list) and node else ()


def _matching(node, test):
    return (
        [each for each in _children(node) if test(each)] if isinstance(node, (dict, list)) else ()
    )


def _item(node, index):
    return tuple(node[index : index + 1 or None]) if isinstance(node, list) else ()


def _slice(node, start, stop, step):
    if not isinstance(node, list):
        return ()
    return [] if step == 0 else node[start:stop:step]


def _with_descendants(node):
    yield node
    for child in _children(node):
        yield from _with_descendants(child)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    return a == b


def _equal(a, b):
    if _number(a) and _number(b):
        return abs(float(a) - float(b)) < sys.float_info.epsilon  # As the library.
    return _same(a, b)


def _less(a, b):
    if _number(a) and _number(b):
        return float(a) < float(b)
    return isinstance(a, str) and isinstance(b, str) and a < b


_COMPARE = {
    "==": _equal,
    "!=": lambda a, b: not _equal(a, b),
    "<": _less,
    ">": lambda a, b: _less(b, a),
    "<=": lambda a, b: _less(a, b) or _equal(a, b),
    ">=": lambda a, b: _less(b, a) or _equal(a, b),
}


@lru_cache(maxsize = 256)
def _pattern(text, whole):
    import regex

    if whole:
        text = ("" if text.startswith("^") else "^") + text + ("" if text.endswith("$") else "$")
    # As the library: a word boundary, where JSON reads a backspace.
    text = text.replace("\b", r"\b")
    # Python's $ also matches before a final newline, the library's only with (?m).
    if not _MULTI_LINE.search(text):
        text = _END_SIGN.sub(lambda part: r"\Z" if part[0] == "$" else part[0], text)
    # As the library: [:alpha:] is ASCII only, and a set may hold others, as [a-z&&[^b]]. Only V1 reads those.
    text = _CLASS_NAME.sub(r"[\1\\p{ASCII}&&[:\2:]]", text)
    try:
        return regex.compile(text, regex.V1 if _SETS.search(text) else regex.V0)
    except regex.error:
        return None


def _finds(whole):
    def function(texts, patterns):
        text, pattern = _one(texts), _one(patterns)
        if not isinstance(text, str) or not isinstance(pattern, str):
            return False
        compiled = _pattern(pattern, whole)
        try:
            return (
                compiled is not None and compiled.search(text, timeout = _PATTERN_SECONDS) is not None
            )
        except TimeoutError:
            raise ValueError(f"the pattern {pattern!r} takes too long") from None

    return function


def _one(nodes):
    return nodes[0] if nodes and isinstance(nodes, tuple) else _NOTHING


def _length(nodes):
    if isinstance(nodes, list):
        return len(nodes)  # As the library.
    value = _one(nodes)
    return len(value) if isinstance(value, (str, list, dict)) else _NOTHING


def _with_two(ask, first = object):
    def function(left, right):
        both = [*left, *right]
        return (
            len(both) == 2
            and isinstance(both[0], first)
            and isinstance(both[1], list)
            and ask(both[0], lambda value: any(_same(value, each) for each in both[1]))
        )

    return function


_FUNCTIONS = {
    "length": ("value", 1, _length),
    "count": ("value", 1, lambda nodes: _NOTHING if nodes == () else len(nodes)),
    "value": ("nodes", 1, lambda nodes: tuple(nodes) if len(nodes) == 1 else ()),
    "match": ("logical", 2, _finds(whole = True)),
    "search": ("logical", 2, _finds(whole = False)),
    "in": ("logical", 2, _with_two(lambda value, there: there(value))),
    "nin": ("logical", 2, _with_two(lambda value, there: not there(value))),
    "any_of": ("logical", 2, _with_two(lambda values, there: any(map(there, values)), list)),
    "none_of": ("logical", 2, _with_two(lambda values, there: not any(map(there, values)), list)),
    "subset_of": ("logical", 2, _with_two(lambda values, there: all(map(there, values)), list)),
}


class _Parser:
    def __init__(self, text):
        self.text, self.at = text, 0

    def fail(self, wanted):
        raise ValueError(
            f"not a JSONPath: expected {wanted} at position {self.at} of {self.text!r}"
        )

    def take(self, token):
        if not self.text.startswith(token, self.at):
            return False
        self.at += len(token)
        return True

    def need(self, token):
        if not self.take(token):
            self.fail(repr(token))

    def read(self, pattern):
        found = pattern.match(self.text, self.at)
        if found:
            self.at = found.end()
        return found

    def space(self):
        self.read(_SPACE)

    def query(self):
        self.need("$")
        steps, _ = self.segments()
        self.space()
        if self.at != len(self.text):
            self.fail("the end")
        return lambda document: steps(document, document)

    def segments(self):
        steps, single = [], True
        while True:
            start = self.at
            self.space()
            deep = self.take("..")
            if deep or not self.take("."):
                if self.take("["):
                    selectors, one = self.bracket()
                elif deep:
                    selectors, one = self.shorthand()
                else:
                    self.at = start
                    break
            else:
                selectors, one = self.shorthand()
            single = single and one and not deep
            steps.append((deep, selectors))

        def run(document, node):
            nodes, several = [node], False
            for deep, selectors in steps:
                if deep:
                    if not several and not isinstance(nodes[0], (dict, list)):
                        return ()
                    nodes = [below for each in nodes for below in _with_descendants(each)]
                    several = True
                found = [pick(document, each) for pick in selectors for each in nodes]
                if not several:
                    found = [each for each in found if each != ()]
                    if not found:
                        return ()
                    several = len(found) > 1 or isinstance(found[0], list)
                nodes = [each for some in found for each in some]
            return nodes if several else tuple(nodes)

        return run, single

    def shorthand(self):
        if self.take("*"):
            return [lambda document, node: _children(node)], False
        name = self.read(_NAME)
        if not name:
            self.fail("a name")
        return [_member(name[0])], True

    def bracket(self):
        selectors, single = [], True
        while True:
            self.space()
            selector, one = self.selector()
            selectors.append(selector)
            single = single and one
            self.space()
            if self.take("]"):
                return selectors, single and len(selectors) == 1
            self.need(",")

    def selector(self):
        if self.take("*"):
            return (lambda document, node: _children(node)), False
        if self.take("?"):
            self.space()
            test = self.either()
            return (
                lambda document, node: _matching(node, lambda each: test(document, each))
            ), False
        if self.text.startswith(("'", '"'), self.at):
            return _member(self.string()), True
        start = self.integer()
        after = self.at
        self.space()
        if not self.take(":"):
            self.at = after
            if start is None:
                self.fail("a selector")
            return (lambda document, node: _item(node, start)), True
        self.space()
        stop = self.integer()
        after = self.at
        self.space()
        step = None
        if self.take(":"):
            self.space()
            step = self.integer()
        else:
            self.at = after
        return (lambda document, node: _slice(node, start, stop, step)), False

    def integer(self):
        found = self.read(_INTEGER)
        if found and abs(int(found[0])) > _LARGEST:
            self.fail("a smaller number")
        return int(found[0]) if found else None

    def string(self):
        found = self.read(_STRING)
        if not found:
            self.fail("a text in quotes")
        text = found[0][1:-1]
        if found[0][0] == "'":
            text = re.sub(
                r"""\\(.)|(")""", lambda m: "'" if m[1] == "'" else m[2] and '\\"' or m[0], text
            )
        text = json.loads(f'"{text}"')
        if any("\ud800" <= letter <= "\udfff" for letter in text):
            self.fail("whole characters")
        return text

    def either(self):
        return self.chain("||", self.both, any)

    def both(self):
        return self.chain("&&", self.test, all)

    def chain(self, sign, part, combine):
        parts = [part()]
        while True:
            start = self.at
            self.space()
            if not self.take(sign):
                self.at = start
                return (
                    parts[0]
                    if len(parts) == 1
                    else lambda *at: combine(each(*at) for each in parts)
                )
            self.space()
            parts.append(part())

    def test(self):
        denied = self.take("!")
        if denied:
            self.space()
        if self.take("("):
            self.space()
            inner = self.either()
            self.space()
            self.need(")")
        else:
            kind, single, left = self.operand()
            start = self.at
            self.space()
            sign = None if denied else self.read(_COMPARISON)
            if sign:
                self.space()
                left = self.as_value(kind, single, left)
                right, compare = self.as_value(*self.operand()), _COMPARE[sign[0]]
                return lambda *at: compare(left(*at), right(*at))
            self.at = start
            if kind == "literal":
                self.fail("a comparison")
            # As the library: an empty text, list or object is not there; length and count never are.
            inner = {
                "logical": left,
                "nodes": lambda *at: _there(left(*at)),
                "value": lambda *at: False,
            }[kind]
        return (lambda *at: not inner(*at)) if denied else inner

    def as_value(self, kind, single, run):
        if kind in ("literal", "value"):
            return run
        if kind != "nodes" or not single:
            self.fail("one value")
        return lambda *at: _one(run(*at))

    def operand(self):
        if self.take("@"):
            run, single = self.segments()
            return "nodes", single, run
        if self.take("$"):
            run, single = self.segments()
            return "nodes", single, lambda document, node: run(document, document)
        name = self.read(_FUNCTION)
        if name:
            return self.call(name[1])
        if self.text.startswith(("'", '"'), self.at):
            literal = self.string()
        else:
            found = self.read(_WORD) or self.read(_NUMBER)
            if not found:
                self.fail("a value")
            literal = json.loads(found[0])
            if isinstance(literal, int) and abs(literal) > _LARGEST:
                self.fail("a smaller number")
        return "literal", True, lambda *at: literal

    def call(self, name):
        if name not in _FUNCTIONS:
            self.fail("a function of RFC 9535")
        gives, wanted, function = _FUNCTIONS[name]
        arguments = []
        for index in range(wanted):
            self.space()
            if index:
                self.need(",")
                self.space()
            kind, _, run = self.operand()
            if kind != "nodes" and name in ("count", "value"):
                self.fail("a query")
            arguments.append(run if kind == "nodes" else self.as_nodes(kind, run))
        self.space()
        self.need(")")
        return gives, True, lambda *at: function(*(run(*at) for run in arguments))

    def as_nodes(self, kind, run):
        if kind == "logical":
            self.fail("a value or a query")
        return lambda *at: tuple(value for value in [run(*at)] if value is not _NOTHING)


def _there(nodes):
    return bool(nodes) and all(node or not isinstance(node, (str, list, dict)) for node in nodes)


def _member(name):
    return lambda document, node: (node[name],) if isinstance(node, dict) and name in node else ()


@lru_cache(maxsize = 1024)
def _parse(query):
    return _Parser(query).query()


def _as_json(value):
    if isinstance(value, dict):
        return {key: _as_json(value[key]) for key in sorted(value, key = str)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_as_json(each) for each in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


class Finder:
    def __init__(self, data):
        self._data = _as_json(data)

    def find(self, query):
        return [types.SimpleNamespace(data = found) for found in _parse(query)(self._data)]


def use_python_jsonpath_on_windows() -> None:
    if sys.platform == "win32" and _LIBRARY not in sys.modules:
        module = types.ModuleType(_LIBRARY)
        module.__spec__ = importlib.machinery.ModuleSpec(_LIBRARY, None)
        module.Finder = Finder
        sys.modules[_LIBRARY] = module
