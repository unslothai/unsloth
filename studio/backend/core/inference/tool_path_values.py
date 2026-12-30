# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Walks a script with the values it spells out, without running it, taking every branch."""

import ast
import collections
import dataclasses
import functools
import itertools
import math
import types
from typing import NamedTuple

_MAX_STEPS = 40_000
_MAX_UNUSED_STEPS = 5000
_MAX_CALLS = 12
_MAX_ROWS = 96
_MAX_VALUES = 32
_MAX_ITEMS = 5000
_MAX_TEXT_CHARS = 1 << 16

_UNKNOWN, _MISSING, _OTHERS = object(), object(), object()
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_LIST_OPS = (ast.Add, ast.Mult, ast.Sub, ast.BitOr, ast.BitAnd, ast.BitXor)
_QUIET_BASES = frozenset({"", "object", "ABC", "Enum", "NamedTuple", "BaseModel"})
_COPIES = frozenset("list tuple set frozenset deque sorted reversed iter tqdm".split())
_CHANGES = frozenset("append insert pop remove clear reverse __setitem__".split())
_MAPS = frozenset({"map", "imap", "imap_unordered", "filter"})
_TEXT_CHANGES = frozenset(
    "replace strip lstrip rstrip removeprefix removesuffix lower upper".split()
)
_YES_OR_NO = frozenset(
    "exists lexists isfile isdir islink ismount is_file is_dir is_symlink realpath".split()
)


class _Spent(Exception):
    pass


class _OneOf(tuple):
    __slots__ = ()


class _Named(_OneOf):
    """Paths spelled where a branch or an index picks one: Allow opens each for writing."""

    __slots__ = ()


class _Pairs(tuple):
    __slots__ = ()


class _Items(NamedTuple):
    values: tuple = ()
    ordered: bool = True
    # False when some of the values may not be in the list.
    whole: bool = True


class _Obj:
    """`_Walk.state` holds the contents, so branches can differ."""

    outer = cls = None
    bases = fields = ()

    def __init__(self, kind, **about):
        self.kind, self.shared = kind, {}
        self.__dict__.update(about)


@dataclasses.dataclass(frozen = True)
class _Func:
    node: ast.AST
    frame: _Obj
    owner: "_Obj | None" = None
    defaults: tuple = ()
    bound: object = None

    def marked(self, name) -> bool:
        return name in [_name_of(d) for d in getattr(self.node, "decorator_list", ())]


def _name_of(func) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _options(value) -> tuple:
    return value if isinstance(value, _OneOf) else (value,)


def _not_none(value):
    """A call that needs a path would fail on `None`."""
    if not isinstance(value, _OneOf) or None not in value:
        return value
    kept = [v for v in value if v is not None]
    return kept[0] if len(kept) == 1 else type(value)(kept)


def _mro(cls) -> list:
    order = [cls]
    for base in cls.bases:
        for item in _mro(base):
            order = [c for c in order if c is not item] + [item]
    return order


def _names_a_path(value) -> bool:
    if isinstance(value, str):
        return bool(_gate._ABSOLUTE_HINT_RE.search(value))
    return isinstance(value, tuple) and any(map(_names_a_path, value))


def _literal_call(node) -> bool:
    parts = [*node.args, *(kw.value for kw in node.keywords)]
    return isinstance(node.func, ast.Name) and all(isinstance(p, ast.Constant) for p in parts)


def _as_code(value, original = None):
    if isinstance(value, _Pairs):
        keys, held = [_as_code(k) for k, _ in value], [_as_code(v) for _, v in value]
        return ast.Dict(keys = keys, values = held)
    if isinstance(value, tuple):
        return ast.List(elts = [_as_code(v) for v in value])
    if isinstance(value, str) or original is None:
        return ast.Constant(value = value if isinstance(value, str) else None)
    return original


def _with_values(node, row) -> ast.Call:
    func, (receiver, *row) = node.func, row
    if isinstance(receiver, str):
        text = _as_code(receiver)
        # `path.replace(new)` moves a file, `text.replace(old, new)` does not.
        if func.attr == "replace" and len(row) == 1:
            text = ast.Call(ast.Name("Path"), [text], [])
        func = ast.Attribute(text, func.attr)
    args, keywords = [], []
    for arg, raw in zip(node.args, row):
        if isinstance(arg, ast.Starred) and isinstance(raw, tuple):
            args.extend(_as_code(value, arg.value) for value in raw)
        else:
            args.append(arg if isinstance(arg, ast.Starred) else _as_code(raw, arg))
    for kw, raw in zip(node.keywords, row[len(node.args) :]):
        if kw.arg is None and isinstance(raw, _Pairs) and all(isinstance(k, str) for k, _ in raw):
            keywords.extend(ast.keyword(k, _as_code(v, kw.value)) for k, v in raw)
        else:
            keywords.append(ast.keyword(kw.arg, _as_code(raw, kw.value)))
    return ast.Call(func, args, keywords)


class _Walk:
    def __init__(self, tree, ctors, joins):
        self.tree, self.ctors, self.joins = tree, ctors, joins
        self.folds = frozenset(
            (*ctors, *joins, "join", "joinpath", "format", "glob", "rglob", "iglob")
        ) | (_gate._tools._PATH_NAME_REWRITES | _gate._tools._PATH_PASSTHROUGH_ATTRS)
        self.state: "dict | None" = {}
        self.got: dict = {}
        self.ranks: dict = {}
        self.steps, self.room, self.partial = 0, 4096, False
        self.made: "dict[ast.AST, _Func]" = {}
        self.objects: list = []
        self.active: list = []
        self.begun, self.wide = {}, False
        self.named: "dict[ast.AST, set]" = {}
        self.ran: set = set()
        self.trying = False
        self.raised: list = []
        # Per file call: {the values it got: [(are they certain, the guarded calls around it)]}.
        self.rows = collections.defaultdict(lambda: collections.defaultdict(set))
        self.sent = collections.defaultdict(set)
        self.maybe, self.links = False, frozenset()
        self.frame, self.now = self._new("frame", {}), self._begun()

    def _begun(self):
        now = types.SimpleNamespace(guarded = False, skipping = False, leaving = False, loop = None)
        now.handed, now.given = False, set()
        now.ends, now.returns, now.yields = [], [], []
        return now

    def calls(self) -> "tuple[list, list]":
        try:
            self._block(self.tree.body)
            self.state = self.state if self.state is not None else self._joined(self.raised)
            self._run_unasked()
        except _Spent:
            self.partial = True
        handed, unsure = [], []
        for node, rows in self.rows.items():
            for row in self._kept(rows) if len(rows) > _MAX_ROWS else rows:
                # With one candidate a guard only decides whether it is used, as for a literal path.
                sure = any(
                    c and all(len(self.sent[n]) < 2 for n in links) for c, links in rows[row]
                )
                (handed if sure else unsure).append(_with_values(node, row))
        if self.partial:
            texts = [
                self._on_Constant(n) for n in ast.walk(self.tree) if isinstance(n, ast.Constant)
            ]
            texts = (
                t for t in texts if isinstance(t, str) and "\n" not in t and self._rank(t) == 0
            )
            texts = (t for t in texts if _gate._looks_absolute(t) or ".." in t)
            for text in itertools.islice(texts, _MAX_VALUES):
                unsure.append(ast.Call(ast.Name("open"), [_as_code(text)], []))
        return handed, unsure

    def _run_unasked(self) -> None:
        """What a decorator, `with` or a base class from elsewhere calls, then what may be unused."""
        left = [(node, func) for node, func in self.made.items() if node not in self.ran]
        for node, func in left:
            owner, asked = func.owner, node.decorator_list or node.name[:2] == "__"
            if asked or owner and any(cls.asked for cls in _mro(owner)):
                selves = [o for o in self.objects if owner and owner in _mro(o.cls)]
                for this in selves or [owner and self._new("object", {}, cls = owner)]:
                    self._call(dataclasses.replace(func, bound = this), [], {}, True)
        partial, self.maybe = self.partial, True
        self.steps = max(self.steps, _MAX_STEPS - _MAX_UNUSED_STEPS)
        try:
            for node, func in left:
                if node not in self.ran:
                    this = func.owner and self._new("object", {}, cls = func.owner)
                    self._call(dataclasses.replace(func, bound = this), [], {}, True)
        except _Spent:
            pass
        self.partial = partial

    def _new(self, kind, held, **about) -> _Obj:
        made = _Obj(kind, **about)
        self.state[made] = held
        return made

    def _list(self, values, ordered, whole) -> _Obj:
        return self._new("list", self._filled(values, ordered, whole))

    def _filled(self, values, ordered, whole) -> _Items:
        self.partial = self.partial or len(values) > _MAX_ITEMS
        return _Items(tuple(values)[:_MAX_ITEMS], ordered, whole)

    def _tuple(self, values):
        """Deep nesting becomes a list, since comparing nested tuples can take forever."""
        inner = [value for value in values if isinstance(value, tuple)]
        self._step(sum(map(len, inner)) // 64)
        if len(values) > _MAX_ITEMS or any(isinstance(v, tuple) for part in inner for v in part):
            return self._list(values, True, True)
        return tuple(values)

    def _merge(self, held, new) -> None:
        old = self.state[held]
        self._step(len(old) // 256)
        if _OTHERS in new:
            old = {k: self._one_of(v, new[_OTHERS]) for k, v in old.items()}
            new = {**new, _OTHERS: old.get(_OTHERS, new[_OTHERS])}
        self.state[held] = {**old, **new}

    def _either(self, acts):
        """Each alternative starts from the same state."""
        before, found, states = self.state, [], []
        for act in acts:
            self.state = dict(before)
            found.append(act())
            states.append(self.state)
        same = all(state == before for state in states)
        self.state = before if same else self._joined(states)
        return self._one_of(*found)

    def _perhaps(self, act):
        """For what may not run, or not to its end."""
        before = dict(self.state)
        found = act()
        if self.state != before:
            self.state = self._joined([before, self.state])
        return found

    def _on_each(self, holders, act):
        before = dict(self.state)
        found = self._one_of(*map(act, holders))
        if len(holders) > 1:
            self.state = self._joined([before, self.state])
        return found

    def _rank(self, value) -> int:
        if isinstance(value, _Obj):
            return 0
        if not isinstance(value, (str, tuple)):
            return 2
        if value not in self.ranks:
            own, parts = 2, value
            if isinstance(value, str):
                own = _gate._approval_rank(value)
                parts = filter(_gate._looks_absolute, (w.strip("\"'") for w in value.split()[1:]))
            self.ranks[value] = min([own, *map(self._rank, parts)])
        return self.ranks[value]

    # Per rank, so harmless values cannot crowd out one that needs approval.
    def _kept(self, values) -> list:
        ranked: "list[list]" = [[], [], []]
        for value in values:
            ranked[self._rank(value)].append(value)
        return [value for values in ranked for value in values[:_MAX_VALUES]]

    def _rows(self, columns) -> list:
        """Every combination or, if they are too many, some with each value, paths first."""
        columns = [*map(tuple, columns)]
        if math.prod(map(len, columns)) <= _MAX_ROWS:
            return list(itertools.product(*columns))
        columns = [sorted(column, key = self._rank) for column in columns]
        longest = min(_MAX_ROWS, max(map(len, columns)))
        rows = itertools.islice(itertools.product(*columns), _MAX_ROWS)
        return [tuple(c[i % len(c)] for c in columns) for i in range(longest)] + list(rows)

    def _one_of(self, *values):
        found = {(type(v), v): v for value in values for v in _options(value)}
        options = list(found.values())
        if len(options) > _MAX_ROWS:
            options = [*self._kept(options), _UNKNOWN]
        return options[0] if len(options) == 1 else _OneOf(options) if options else _UNKNOWN

    def _joined(self, states) -> "dict | None":
        first, *rest = [s for s in states if s is not None] or [None]
        out = dict(first) if rest else first
        for state in rest:
            self._step(len(state) // 64)
            for obj, held in state.items():
                mine = out.setdefault(obj, held)
                if mine is held or mine == held:
                    continue
                if obj.kind == "list":
                    values = dict.fromkeys((*mine.values, *held.values))
                    out[obj] = self._filled(values, False, False)
                    continue
                self._step(len(held) // 64)
                out[obj] = both = dict(mine)
                differ = [k for k, v in held.items() if mine.get(k, _MISSING) is not v]
                for key in (*differ, *(mine.keys() - held.keys())):
                    options = self._one_of(mine.get(key, _MISSING), held.get(key, _MISSING))
                    if obj.kind == "frame":
                        options = self._one_of(*(v for v in _options(options) if v is not _MISSING))
                    both[key] = options
        return out

    def _items(self, value) -> "_Items | None":
        found = _Items(value) if isinstance(value, tuple) else None
        if isinstance(value, _OneOf):
            parts = [part for part in map(self._items, value) if part]
            values = dict.fromkeys(v for part in parts for v in part.values)
            found = _Items(tuple(values), False, False) if parts else None
        elif isinstance(value, _Obj) and value.kind == "list":
            found = self.state[value]
        elif isinstance(value, _Obj) and value.kind == "dict":
            found = _Items(tuple(self._unopened(key) for key in self.state[value]))
        self._step(len(found.values) // 64 if found else 0)
        return found

    def _unopened(self, key):
        return _UNKNOWN if key is _OTHERS else key

    def _truth(self, value) -> "bool | None":
        if value is _UNKNOWN or isinstance(value, _OneOf):
            return None
        items = self._items(value)
        if items is None:
            return True if isinstance(value, (_Obj, _Func)) else bool(value)
        return bool(items.values) if items.whole else None

    def _picked(self, value, at, default):
        if self.wide and isinstance(at, _OneOf):
            # Later turns may look up what this one finds.
            at = _UNKNOWN
        if isinstance(value, _OneOf) or isinstance(at, _OneOf):
            pairs = self._rows((_options(value), _options(at)))
            return self._one_of(*(self._picked(v, i, default) for v, i in pairs))
        if isinstance(value, _Obj) and value.kind == "dict":
            held = self.state[value]
            if at is _UNKNOWN:
                return self._one_of(*held.values())
            found = held.get(at, held.get(_OTHERS, _MISSING))
            return self._one_of(*(default if v is _MISSING else v for v in _options(found)))
        if isinstance(value, str) and isinstance(at, (int, slice)):
            return value[at]
        items = self._items(value)
        if items is None:
            return _UNKNOWN
        if isinstance(at, slice):
            part = items.values[at]
            if not items.ordered and len(part) < len(items.values):
                return self._list(items.values if part else (), False, False)
            return self._list(part, *items[1:])
        if not isinstance(at, int) or not items.ordered or not items.whole:
            return self._one_of(*items.values)
        return items.values[at] if -len(items.values) <= at < len(items.values) else _UNKNOWN

    # A state of None means this point isn't reached.

    def _step(self, cost = 1) -> None:
        self.steps += cost
        if self.steps > _MAX_STEPS:
            raise _Spent

    def _block(self, body) -> None:
        for node in body:
            if self.state is None:
                return
            self._step()
            if self.trying:
                self._step(len(self.state) // 32)
                self.raised.append(dict(self.state))
            try:
                act = getattr(self, "_do_" + type(node).__name__, None)
                if act is None:
                    self._children(node)
                else:
                    act(node)
            except _Spent:
                raise
            except Exception:  # noqa: BLE001 - one line it can't follow doesn't cost the others
                self.partial = True

    def _children(self, node) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._value(child)

    def _do_FunctionDef(self, node) -> None:
        for decorator in node.decorator_list:
            self._value(decorator)
        self._bind(ast.Name(node.name), self._function(node))

    _do_AsyncFunctionDef = _do_FunctionDef

    def _function(self, node) -> _Func:
        spec, inside = node.args, self.frame.kind == "class"
        names = [p.arg for p in (*spec.posonlyargs, *spec.args)]
        pairs = [*zip(reversed(names), reversed(spec.defaults))]
        pairs += zip([p.arg for p in spec.kwonlyargs], spec.kw_defaults)
        defaults = tuple((name, self._value(value)) for name, value in pairs if value)
        frame, owner = (self.frame.outer, self.frame) if inside else (self.frame, None)
        func = _Func(node, frame, owner, defaults)
        if not isinstance(node, ast.Lambda):
            self.made[node] = func
        return func

    def _do_ClassDef(self, node) -> None:
        bases = [v for v in map(self._value, node.bases) if isinstance(v, _Obj)]
        made = self._new("class", {}, outer = self.frame, bases = bases)
        made.asked = len(bases) < len({*map(_name_of, node.bases)} - _QUIET_BASES)
        made.fields = [_name_of(s.target) for s in node.body if isinstance(s, ast.AnnAssign)]
        self.frame = made
        try:
            self._block(node.body)
        finally:
            self.frame = made.outer
        self._bind(ast.Name(node.name), made)

    def _names(self, node) -> set:
        if node not in self.named:
            parts = (part.id for part in ast.walk(node) if isinstance(part, ast.Name))
            self.named[node] = set(parts)
        return self.named[node]

    def _do_Assign(self, node) -> None:
        value, used = self._value(node.value), self._names(node.value)
        if used & self.now.given:
            self.now.given.update(*map(self._names, node.targets))
        if value is _UNKNOWN and not self.now.handed:
            # `path = clean(path)` may well leave it as it was.
            same = [t for t in node.targets if isinstance(t, ast.Name) and t.id in used]
            value = self._one_of(value, *map(self._value, same))
        for target in node.targets:
            self._bind(target, value)

    def _do_AnnAssign(self, node) -> None:
        if node.value is not None:
            self._do_Assign(ast.Assign([node.target], node.value))

    def _do_Assert(self, node) -> None:
        self._value(node.test)
        if node.msg is not None:
            self._guarded_value(node.msg)

    def _do_AugAssign(self, node) -> None:
        held = _options(self._value(node.target))
        shared = all(isinstance(v, _Obj) and v.kind in ("list", "dict") for v in held)
        if shared and isinstance(node.op, (ast.Add, ast.BitOr)):
            # Other names for the same list or dict see the change too.
            more = [self._value(node.value)]
            self._on_each(held, lambda each: self._method(each, "update", more, {}))
        else:
            self._do_Assign(ast.Assign([node.target], ast.BinOp(node.target, node.op, node.value)))

    def _do_Delete(self, node) -> None:
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                holders, at = self._holders(target.value), self._value(target.slice)
                self._on_each(holders, lambda held: self._method(held, "pop", [at], {}))

    def _do_Global(self, node) -> None:
        for name in node.names:
            home, everywhere = self.frame, isinstance(node, ast.Global)
            while home.outer and (everywhere or home is self.frame or name not in self.state[home]):
                home = home.outer
            self.frame.shared[name] = home

    _do_Nonlocal = _do_Global

    def _holders(self, node) -> list:
        return [v for v in _options(self._value(node)) if isinstance(v, _Obj)]

    def _bind(self, target, value) -> None:
        if isinstance(target, ast.Name):
            self._merge(self.frame.shared.get(target.id, self.frame), {target.id: value})
        elif isinstance(target, ast.Starred):
            self._bind(target.value, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            rows = [self._spread(target.elts, self._items(v)) for v in _options(value)]
            for part, column in zip(target.elts, zip(*rows)):
                self._bind(part, self._one_of(*column))
        elif isinstance(target, ast.Attribute):
            holders = [o for o in self._holders(target.value) if o.kind in ("class", "object")]
            self._on_each(holders, lambda held: self._merge(held, {target.attr: value}))
        elif isinstance(target, ast.Subscript):
            holders, at = self._holders(target.value), self._value(target.slice)
            self._on_each(holders, lambda held: self._method(held, "__setitem__", [at, value], {}))

    def _spread(self, targets, items) -> list:
        if items is None:
            return [_UNKNOWN] * len(targets)
        values, exact = items.values, items.ordered and items.whole
        star = next((i for i, t in enumerate(targets) if isinstance(t, ast.Starred)), None)
        if not exact:
            rest = self._list(values, False, False)
            return [rest if i == star else self._one_of(*values) for i in range(len(targets))]
        if star is not None:
            end = max(star, len(values) - len(targets) + star + 1)
            values = (*values[:star], self._list(values[star:end], True, True), *values[end:])
        return [*values, *[_UNKNOWN] * len(targets)][: len(targets)]

    def _do_Return(self, node) -> None:
        self.now.returns.append(self._value(node.value) if node.value else None)
        self.now.leaving = self.now.leaving or self.now.guarded and self.now.loop is not None
        self._leave(self.now.ends)

    def _do_Raise(self, node) -> None:
        self._children(node)
        self.raised.append(self.state)
        self.state = None

    def _do_Break(self, node) -> None:
        self._leave(self.now.loop[isinstance(node, ast.Continue)])

    _do_Continue = _do_Break

    def _leave(self, ends) -> None:
        self.now.skipping = self.now.skipping or self.now.guarded and self.now.loop is not None
        ends.append(self.state)
        self.state = None

    def _do_If(self, node) -> None:
        self._value(node.test)
        self._branches(self.state, [node.body, node.orelse], [])

    def _do_Match(self, node) -> None:
        self._value(node.subject)
        self._branches(self.state, [*(case.body for case in node.cases), []], [])

    def _branches(self, before, bodies, ends) -> None:
        guarded = self.now.guarded
        self.now.guarded = True
        for body in bodies:
            self.state = dict(before)
            self._block(body)
            ends.append(self.state)
        # What follows a `continue` that may be taken is as uncertain as the branch itself.
        self.now.guarded = guarded or self.now.skipping
        self.state = self._joined(ends)
        if self.state is not None and not self.now.handed:
            names = self.state[self.frame]
            new = {k: _Named(v) for k, v in names.items() if type(v) is _OneOf}
            new = {k: v for k, v in new.items() if v != before[self.frame].get(k)}
            self.state[self.frame] = {**names, **new}

    def _do_Try(self, node) -> None:
        exits = [(left, len(left)) for left in (self.now.ends, *(self.now.loop or ()))]
        outer = self.trying, self.raised
        self.trying, self.raised = True, []
        self._block(node.body)
        starts = self.raised
        self.trying, self.raised = outer
        if self.state is not None:
            starts.append(dict(self.state))
            self._block(node.orelse)
        start = self._joined(starts)
        self.raised += [start] if self.trying else []
        self._branches(start, [handler.body for handler in node.handlers], [self.state])
        if node.finalbody:
            # `return`, `break` and errors pass through here too.
            after = self.state
            for left, count in exits:
                if len(left) > count:
                    self.state = dict(self._joined(left[count:]))
                    self._block(node.finalbody)
                    left[count:] = [self.state]
            self.state = dict(start)
            self._block(node.finalbody)
            self.raised += [self.state] if self.trying else []
            self.state = after
            self._block(node.finalbody)

    _do_TryStar = _do_Try

    def _do_With(self, node) -> None:
        leave: list = []
        for item in node.items:
            value = self._value(item.context_expr)
            enter = self._attribute(value, "__enter__")
            if isinstance(self._attribute(value, "__exit__"), _Func):
                held = ast.Name(f"with {len(leave)} {id(node)}")
                self._bind(held, value)
                nothing = [ast.Constant(None)] * 3
                leave.append(ast.Expr(ast.Call(ast.Attribute(held, "__exit__"), nothing, [])))
            value = self._call(enter, [], {}, False) if isinstance(enter, _Func) else value
            if item.optional_vars is not None:
                self._bind(item.optional_vars, value)
        names = [_name_of(getattr(item.context_expr, "func", None)) for item in node.items]
        quiet = "suppress" in names or "raises" in names
        if quiet or leave:
            handlers = [ast.ExceptHandler(None, None, [])] if quiet else []
            self._do_Try(ast.Try(node.body, handlers, [], leave[::-1]))
        else:
            self._block(node.body)

    _do_AsyncWith = _do_With

    def _do_For(self, node) -> None:
        value = self._value(node.iter)
        self.now.given |= self._names(node.target)
        items, changed = self._items(value), {}

        def look():
            now = self._items(value)
            if now != items:
                changed.update(dict.fromkeys((*items.values, *now.values)))

        def turn(item):
            look()
            self._bind(node.target, item)
            self._block(node.body)

        left, seen, wide = self._repeat(items, turn, None), 0, self.wide
        for again in range(3):
            if self.state is not None:
                look()
            if len(changed) == seen:
                break
            seen, self.wide = len(changed), wide or again > 0
            found = (self._one_of(*changed),) if again else (*changed,)
            left += self._repeat(_Items(found, False, False), turn, None)
        self.wide = wide
        self._finish(node, left)

    _do_AsyncFor = _do_For

    def _do_While(self, node) -> None:
        def test():
            return self._truth(self._value(node.test))

        self._finish(node, self._repeat(None, lambda _item: self._block(node.body), test))

    def _finish(self, node, left) -> None:
        if self.state is not None:
            self._block(node.orelse)
        self.state = self._joined([self.state, *left])

    def _repeat(self, items, turn, test) -> list:
        """Runs the turns and returns the states a `break` left with."""
        outer = self.now.loop, self.now.guarded, self.now.skipping, self.room
        self.now.loop, self.now.skipping, ends = ([], []), False, []
        begin, last, stopped = dict(self.state), None, False
        room = max(2, min(_MAX_ROWS, self.room))
        # What one turn leaves for the next shows by the third.
        rounds = [_UNKNOWN] * (room if test else 3)
        if items is not None:
            # A library call may have filled a list that looks empty here.
            rounds = [*items.values] or [_UNKNOWN]
            if len(rounds) > room:
                first = self._kept(rounds)[: room - 1]
                taken = set(map(id, first))
                rounds = [*first, self._one_of(*(v for v in rounds if id(v) not in taken))]
                items = items._replace(ordered = False)
            if not items.ordered:
                # Any turn may follow any other.
                rounds.append(rounds[0])
            self.now.guarded = self.now.guarded or not items.whole
        if test is None and not (items and items.whole and items.values):
            ends.append(dict(self.state))
        self.room //= max(1, len(rounds) if items else 3)
        for index, item in enumerate(rounds):
            if test is not None:
                truth = test()
                if truth is not True:
                    ends.append(dict(self.state))
                if (
                    truth is False
                    and index
                    or index > 2
                    and (truth is None or index > 2 * len(self.state))
                ):
                    stopped = truth is False
                    break
                last = dict(self.state)
            turn(item)
            self.state = self._joined([self.state, *self.now.loop[1]])
            self.now.loop[1].clear()
            if self.state is None and (items is None or items.ordered and items.whole):
                break
            self.state = dict(begin) if self.state is None else self.state
            if items and not items.ordered:
                # Any turn may be the last. Lists only grow, so the final one holds them all.
                ends.append({o: held for o, held in self.state.items() if o.kind != "list"})
        if test is not None and not stopped and self.state not in (None, last):
            wide, self.wide = self.wide, True
            for _again in range(2):
                self._widen(begin)
                test()
                turn(_UNKNOWN)
                self.state = self._joined([begin, self.state, *self.now.loop[1]])
            self.wide = wide
        self.state, left = self._joined([self.state, *ends]), self.now.loop[0]
        self.now.loop, self.now.guarded, self.now.skipping, self.room = outer
        self.now.skipping = self.now.skipping or self.now.leaving
        self.now.guarded = self.now.guarded or self.now.skipping
        return left

    def _widen(self, begin) -> None:
        """For any later turn: a list that changed may give any value it ever held."""
        now, self.state = self.state, self._joined([begin, self.state])
        for place, held in [*self.state.items()]:
            if place.kind == "list" or held == now[place]:
                continue
            self.state[place] = held = dict(held)
            for name, value in held.items():
                if value != now[place].get(name):
                    held[name] = self._mixed(value)

    def _mixed(self, value):
        items = isinstance(value, _OneOf) and self._items(value)
        return self._list(items.values, False, False) if items else value

    def _value(self, node):
        self._step()
        act = getattr(self, "_on_" + type(node).__name__, None)
        if act is None:
            self._children(node)
        self.got[id(node)] = found = act(node) if act else _UNKNOWN
        return found

    def _guarded_value(self, node):
        guarded, self.now.guarded = self.now.guarded, True
        try:
            return self._perhaps(lambda: self._value(node))
        finally:
            self.now.guarded = guarded

    def _on_Constant(self, node):
        text = node.value
        text = text.decode("latin-1") if isinstance(text, bytes) else text
        elsewhere = isinstance(text, str) and _gate._windows_folder_elsewhere(text)
        return _UNKNOWN if elsewhere else text

    def _on_Name(self, node):
        home = self.frame.shared.get(node.id, self.frame)
        while home is not None:
            if node.id in self.state[home]:
                return self.state[home][node.id]
            home = home.outer
        return _UNKNOWN

    def _on_Attribute(self, node):
        return self._attribute(self._value(node.value), node.attr)

    def _attribute(self, owner, name):
        if isinstance(owner, _OneOf):
            return self._either([functools.partial(self._attribute, o, name) for o in owner])
        if not isinstance(owner, _Obj) or owner.kind not in ("class", "object"):
            return _UNKNOWN
        cls, found = owner.cls or owner, []
        for place in (owner, *_mro(cls)):
            options = _options(self.state[place].get(name, _MISSING))
            found += [self._bound(v, owner, cls) for v in options if v is not _MISSING]
            if _MISSING not in options:
                break
        return self._one_of(*found)

    def _bound(self, value, owner, cls):
        if not isinstance(value, _Func) or value.owner is None or value.marked("staticmethod"):
            return value
        if value.marked("classmethod"):
            return dataclasses.replace(value, bound = cls)
        if owner is cls:
            return value
        value = dataclasses.replace(value, bound = owner)
        is_property = value.marked("property") or value.marked("cached_property")
        return self._call(value, [], {}, False) if is_property else value

    def _on_Lambda(self, node):
        return self._function(node)

    def _on_Await(self, node):
        return self._value(node.value)

    _on_Starred = _on_Await

    def _on_NamedExpr(self, node):
        value = self._value(node.value)
        self._bind(node.target, value)
        return value

    def _on_Yield(self, node):
        self.now.yields.append(self._value(node.value) if node.value else _UNKNOWN)
        self.now.ends.append(dict(self.state))
        return _UNKNOWN

    def _on_YieldFrom(self, node):
        items = self._items(self._value(node.value))
        self.now.yields += items.values if items else [_UNKNOWN]
        return _UNKNOWN

    def _on_IfExp(self, node):
        self._value(node.test)
        return self._one_of(self._guarded_value(node.body), self._guarded_value(node.orelse))

    def _on_BoolOp(self, node):
        found, stop = [], isinstance(node.op, ast.Or)
        for index, part in enumerate(node.values):
            value = self._guarded_value(part) if index else self._value(part)
            truth = self._truth(value)
            if truth is None or truth is stop or part is node.values[-1]:
                found.append(value)
            if truth is stop:
                break
        return self._one_of(*found)

    def _on_UnaryOp(self, node):
        value = self._value(node.operand)
        known = isinstance(node.op, ast.USub) and isinstance(value, int)
        return -value if known else _UNKNOWN

    def _on_Slice(self, node):
        ends = [None if e is None else self._value(e) for e in (node.lower, node.upper, node.step)]
        known = all(end is None or isinstance(end, int) for end in ends)
        return slice(*ends) if known else _UNKNOWN

    def _on_Subscript(self, node):
        value, at = self._value(node.value), self._value(node.slice)
        found = self._picked(value, at, _UNKNOWN)
        named = at is _UNKNOWN and isinstance(found, _OneOf) and not self.now.handed
        return _Named(found) if named else found

    def _on_Tuple(self, node):
        found: list = []
        ordered = whole = True
        for part in node.elts:
            value = self._value(part)
            if isinstance(part, ast.Starred):
                items = self._items(value) or _Items((), False, False)
                ordered, whole = ordered and items.ordered, whole and items.whole
                found += items.values
            else:
                found.append(value)
        if isinstance(node, ast.Tuple) and ordered and whole:
            return self._tuple(found)
        return self._list(found, ordered and not isinstance(node, ast.Set), whole)

    _on_List = _on_Set = _on_Tuple

    def _on_Dict(self, node):
        made = self._new("dict", {})
        for key, value in zip(node.keys, node.values):
            name, value = key and self._value(key), self._value(value)
            if key is None:
                self._update(made, value)
            else:
                self._method(made, "__setitem__", [name, value], {})
        return made

    def _update(self, held, value) -> None:
        dicts = [v if isinstance(v, _Obj) and v.kind == "dict" else None for v in _options(value)]
        new = [self.state[v] if v else {_OTHERS: _UNKNOWN} for v in dicts]
        self._either([functools.partial(self._merge, held, more) for more in new])

    def _on_ListComp(self, node):
        found: list = []
        frame, flags = self.frame, [True, not isinstance(node, ast.SetComp)]
        self.frame = self._new("frame", {}, outer = frame)

        def level(rest):
            if not rest:
                if isinstance(node, ast.DictComp):
                    found.append((self._value(node.key), self._value(node.value)))
                else:
                    found.append(self._value(node.elt))
                return
            loop, *rest = rest

            def turn(item):
                self._bind(loop.target, item)
                for test in loop.ifs:
                    self._value(test)
                self.now.guarded = self.now.guarded or bool(loop.ifs)
                self._perhaps(lambda: level(rest)) if loop.ifs else level(rest)

            items = self._items(self._value(loop.iter))
            self.now.given |= self._names(loop.target)
            flags[0] = flags[0] and bool(items and items.whole and not loop.ifs)
            flags[1] = flags[1] and bool(items and items.ordered)
            self._repeat(items, turn, None)

        try:
            level(node.generators)
        finally:
            self.frame = frame
        if not isinstance(node, ast.DictComp):
            whole, ordered = flags
            return self._list(found if whole else dict.fromkeys(found), whole and ordered, whole)
        made = self._new("dict", {})
        for key, value in found:
            self._method(made, "__setitem__", [key, value], {})
        return made

    _on_SetComp = _on_DictComp = _on_ListComp

    def _on_GeneratorExp(self, node):
        return self._perhaps(lambda: self._on_ListComp(node))

    def _on_BinOp(self, node):
        left, right = self._value(node.left), self._value(node.right)
        a, b = self._items(left), self._items(right)
        kinds = {getattr(value, "kind", "") for value in (left, right)}
        if isinstance(node.op, _LIST_OPS) and (a or b) and "dict" not in kinds:
            a, b = a or _Items((), False, False), b or _Items((), False, False)
            exact = isinstance(node.op, ast.Add)
            joined = exact and a.ordered and b.ordered, exact and a.whole and b.whole
            return self._list(a.values + b.values, *joined)
        return self._text(node)

    def _on_JoinedStr(self, node):
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                self._value(part.value)
        return self._text(node)

    def _text(self, node):
        pieces, stack = {}, [*ast.iter_child_nodes(node)]
        while stack:
            part = stack.pop()
            options = _options(_not_none(self.got.get(id(part), _UNKNOWN)))
            if any(isinstance(v, str) for v in options):
                pieces[id(part)] = options
            else:
                stack.extend(ast.iter_child_nodes(part))
        found = []
        for row in self._rows(pieces.values()):
            self._step()
            known = {part: text for part, text in zip(pieces, row) if isinstance(text, str)}
            self._step(sum(map(len, known.values())) // 4096)
            text = _gate._folded_path(node, None, self.ctors, self.joins, known)
            whole = text and "\x00" not in text and "\x02" not in text
            whole = whole and len(text) <= _MAX_TEXT_CHARS
            found.append(text if whole else _UNKNOWN)
        text = self._one_of(*found)
        named = isinstance(text, _OneOf) and all(type(v) is not _OneOf for v in pieces.values())
        return _Named(text) if named else text

    def _on_Call(self, node):
        func = node.func
        receiver = self._value(func.value) if isinstance(func, ast.Attribute) else _UNKNOWN
        callee = self._attribute(receiver, func.attr) if receiver is not _UNKNOWN else _UNKNOWN
        callee = callee if isinstance(func, ast.Attribute) else self._value(func)
        given = [self._value(part) for part in (*node.args, *(k.value for k in node.keywords))]
        own = [c for c in _options(callee) if self._is_callable(c)]
        ways, maybe, links = self._signatures(node, given), self.maybe, self.links
        if not own and getattr(receiver, "kind", "") not in ("list", "dict"):
            self._record(node, [receiver if isinstance(receiver, (str, _OneOf)) else None, *given])
        elif own and self.now.guarded:
            self.sent[node].add(tuple(tuple(self._plain(v, 3)[0]) for v in given))
            self.links = links | {node}
        self.maybe = maybe or len(_options(callee)) > 1 or len(ways) > 1
        try:
            if own:
                return self._either(
                    [functools.partial(self._invoke, c, *w) for w in ways for c in own]
                )
            return self._either(
                [functools.partial(self._outside, node, receiver, *w) for w in ways]
            )
        finally:
            self.maybe, self.links = maybe, links

    def _is_callable(self, value) -> bool:
        return isinstance(value, _Func) or isinstance(value, _Obj) and value.kind == "class"

    def _signatures(self, node, given) -> list:
        spread = [isinstance(a, ast.Starred) for a in node.args] + [
            not k.arg for k in node.keywords
        ]
        ways, size = [], len(node.args)
        for row in self._rows([_options(v) if s else (v,) for s, v in zip(spread, given)]):
            args, named, opaque = [], {}, False
            for value, star in zip(row[:size], spread):
                items = self._items(value) if star else _Items((value,))
                exact = items is not None and items.ordered and items.whole
                opaque = opaque or not exact
                args += items.values if exact else [value] if items is None else []
            for value, keyword in zip(row[size:], node.keywords):
                known = isinstance(value, _Obj) and value.kind == "dict"
                held = self.state[value] if known else {_OTHERS: _UNKNOWN}
                held = {keyword.arg: value} if keyword.arg else held
                opaque = opaque or _OTHERS in held
                named.update((k, v) for k, v in held.items() if isinstance(k, str))
            ways.append((args, named, opaque))
        return ways

    def _invoke(self, callee, args, named, opaque):
        if isinstance(callee, _Func):
            return self._call(callee, args, named, opaque)
        made = self._new("object", {}, cls = callee)
        self.objects.append(made)
        start = self._attribute(made, "__init__")
        if isinstance(start, _Func):
            self._call(start, args, named, opaque)
        else:
            fields = [name for cls in reversed(_mro(callee)) for name in cls.fields]
            self.state[made] = {**dict(zip(fields, args)), **named}
        return made

    def _call(self, func, args, named, opaque):
        node, again = func.node, self.active.count(func.node)
        if again > 3 or len(self.active) >= _MAX_CALLS:
            self.partial = self.partial or again < 4
            return _UNKNOWN
        args = args if func.bound is None else [func.bound, *args]
        held = self._parameters(func, args, named, opaque)
        if not again:
            self.begun[node] = dict(self.state), held
        elif again > 1:
            # Stand for every deeper call, the second for what the first one collected.
            begin, first = self.begun[node]
            self._widen(begin)
            held = {k: self._mixed(self._one_of(first.get(k, v), v)) for k, v in held.items()}
        self.ran.add(node)
        self.active.append(node)
        wide, self.wide = self.wide, self.wide or again > 1
        frame, now = self.frame, self.now
        self.frame, self.now = self._new("frame", held, outer = func.frame), self._begun()
        self.now.handed = any(self._holds_a_path(value, 3) for value in held.values())
        self.now.given.update(held)
        try:
            if isinstance(node, ast.Lambda):
                return self._value(node.body)
            start = dict(self.state)
            self._block(node.body)
            if self.now.returns and self.state is not None:
                self.now.returns.append(None)
            self.state = self._joined([self.state, *self.now.ends]) or start
            if self.now.yields:
                self.state = self._joined([start, self.state])
                return self._list(self.now.yields, len(self.now.yields) < 2, True)
            return self._one_of(*self.now.returns)
        finally:
            self.active.pop()
            self.frame, self.now, self.wide = frame, now, wide

    def _holds_a_path(self, value, depth) -> bool:
        if isinstance(value, str):
            return _names_a_path(value)
        if isinstance(value, _Obj) and value.kind == "dict":
            parts = self.state[value].values()
        else:
            parts = value if isinstance(value, _OneOf) else (self._items(value) or [()])[0]
        self._step(len(parts) // 16)
        return depth > 0 and any(self._holds_a_path(part, depth - 1) for part in parts)

    def _parameters(self, func, args, named, opaque) -> dict:
        spec = func.node.args
        names = [p.arg for p in (*spec.posonlyargs, *spec.args)]
        by_name = {p.arg for p in (*spec.args, *spec.kwonlyargs)}
        missing = {} if opaque else dict(func.defaults)
        held = {name: missing.get(name, _UNKNOWN) for name in (*names, *by_name)}
        held.update(zip(names, args))
        held.update((k, v) for k, v in named.items() if k in by_name)
        if spec.vararg:
            held[spec.vararg.arg] = _UNKNOWN if opaque else self._tuple(args[len(names) :])
        if spec.kwarg:
            rest = {k: v for k, v in named.items() if k not in by_name}
            rest.update({_OTHERS: _UNKNOWN} if opaque else {})
            held[spec.kwarg.arg] = self._new("dict", rest)
        return held

    def _outside(self, node, receiver, args, named, _opaque):
        name, holders = _name_of(node.func), [v for v in _options(receiver) if isinstance(v, _Obj)]
        if holders:
            return self._on_each(holders, lambda held: self._method(held, name, args, named))
        if name in _MAPS and args:
            rows = self._zipped(args[1:2] if name == "filter" else args[1:])
            found: list = []

            def run(callee):
                self._repeat(
                    rows, lambda row: found.append(self._invoke(callee, [*row], {}, False)), None
                )

            for callee in filter(self._is_callable, _options(args[0])):
                if rows and rows.values:
                    self._perhaps(lambda: run(callee))
            if rows and not found:
                # `map(str, paths)`: a call from elsewhere may well leave them as they were.
                found = [self._one_of(_UNKNOWN, *row) for row in rows.values]
            return self._list(found, *rows[1:]) if name != "filter" and rows else _UNKNOWN
        ways = [(value, args[index + 1 :], named) for index, value in enumerate(args)]
        ways += [(value, [], {}) for key, value in named.items() if key != "target"]
        if "target" in named:
            items, options = self._items(named.get("args", ())), named.get("kwargs")
            options = self.state[options] if isinstance(options, _Obj) else {}
            options = {k: v for k, v in options.items() if isinstance(k, str)}
            ways.append((named["target"], items.values if items else (), options))
        for value, following, options in ways:
            for callee in filter(self._is_callable, _options(value)):
                self._perhaps(lambda: self._invoke(callee, following, options, False))
        if name in self.folds:
            return self._text(node)
        if name in ("encode", "decode", "as_posix"):
            return receiver
        if name in _TEXT_CHANGES and (name != "replace" or len(args) == 2):
            texts = [*_options(receiver), *args]
            if all(isinstance(t, str) for t in texts):
                longest = max(map(len, _options(receiver))) + 1
                if longest * (len(texts[-1]) + 1) <= _MAX_TEXT_CHARS * 16:
                    return self._one_of(*(getattr(t, name)(*args) for t in _options(receiver)))
            return self._one_of(receiver, _UNKNOWN)
        if name == "shuffle" and args and isinstance(args[0], _Obj):
            return self._method(args[0], name, [], {})
        return self._one_of(*(self._built(name, v, args, named) for v in _options([*args, ()][0])))

    def _built(self, name, first, args, named):
        if name in ("str", "fspath", "fsencode", "fsdecode"):
            return first if isinstance(first, str) else _UNKNOWN
        if name == "dict":
            made = self._new("dict", {})
            if args:
                self._update(made, first)
            self.state[made] = {**self.state[made], **named}
            return made
        if name == "defaultdict":
            return self._new("dict", {_OTHERS: self._list((), False, False)})
        if name == "range":
            known = args and all(isinstance(end, int) for end in args)
            numbers = range(*args) if known else ()
            if len(numbers) > _MAX_ROWS * 8:
                return self._list((*numbers[: _MAX_ROWS * 8], _UNKNOWN), False, False)
            return tuple(numbers) if known else _UNKNOWN
        if name == "zip":
            rows = self._zipped(args)
            return self._list(*rows) if rows else _UNKNOWN
        items = self._items(first)
        if items is None:
            return _UNKNOWN
        values, ordered, whole = items
        if name == "len":
            return len(values) if whole else _UNKNOWN
        if name == "enumerate":
            start = args[1] if len(args) > 1 else named.get("start", 0)
            exact = ordered and whole and isinstance(start, int)
            rows = [(start + i if exact else _UNKNOWN, value) for i, value in enumerate(values)]
            return self._list(rows, ordered, whole)
        if name not in _COPIES:
            return _UNKNOWN
        values = values[::-1] if name == "reversed" else values
        mixed = name in ("sorted", "set", "frozenset") and len(values) > 1
        return self._list(values, ordered and not mixed, whole)

    def _zipped(self, lists) -> "_Items | None":
        columns = [self._items(value) for value in lists]
        known = [column for column in columns if column is not None]
        if not known:
            return None
        size = min(len(column.values) for column in known)
        whole = all(column.whole for column in known)
        rows = [
            self._tuple(
                [
                    self._picked(value, i, _UNKNOWN) if column else _UNKNOWN
                    for value, column in zip(lists, columns)
                ]
            )
            for i in range(size)
        ]
        return _Items(tuple(rows), True, whole)

    def _method(self, held, name, args, named):
        first, *rest = args or [_UNKNOWN]
        if held.kind == "dict":
            return self._dict_method(held, name, first, rest, named)
        if held.kind != "list":
            return _UNKNOWN
        items = self.state[held]
        values, exact = [*items.values], items.ordered and items.whole
        name = {"add": "append", "popleft": "pop", "discard": "remove"}.get(name, name)
        if name == "__setitem__" and isinstance(first, slice):
            more = self._items(rest[0]) or _Items()
            self.state[held] = self._filled((*values, *more.values), False, False)
        elif name in ("extend", "update"):
            more = self._items(first) or _Items((), False, False)
            joined = items.ordered and more.ordered, items.whole and more.whole
            self.state[held] = self._filled((*values, *more.values), *joined)
        elif name in ("sort", "shuffle"):
            self.state[held] = items._replace(ordered = len(values) < 2)
        elif name == "copy":
            return self._list(*items)
        elif name == "append" or name in _CHANGES and exact and _UNKNOWN not in args:
            try:
                found = getattr(values, name)(*args)
            except (IndexError, TypeError, ValueError):
                return _UNKNOWN
            self.state[held] = self._filled(values, *items[1:])
            return _UNKNOWN if found is None else found
        elif name in _CHANGES:
            values += args[1:] if name in ("insert", "__setitem__") else ()
            self.state[held] = self._filled(values, False, False)
            return self._one_of(*values) if name == "pop" else _UNKNOWN
        return _UNKNOWN

    def _dict_method(self, held, name, key, rest, named):
        pairs = [(self._unopened(k), v) for k, v in self.state[held].items()]
        if name == "__setitem__":
            self._merge(held, {key if isinstance(key, (str, int)) else _OTHERS: rest[0]})
        elif name in ("get", "pop", "setdefault"):
            found = self._picked(held, key, rest[0] if rest else _UNKNOWN)
            if name == "pop":
                self.state[held] = {k: v for k, v in self.state[held].items() if k != key}
            elif name == "setdefault" and isinstance(key, str):
                self._merge(held, {key: found})
            return found
        elif name == "update":
            if key is not _UNKNOWN:
                self._update(held, key)
            self._merge(held, named)
        elif name == "copy":
            return self._new("dict", self.state[held])
        views = {"items": pairs, "values": [v for _k, v in pairs], "keys": [k for k, _v in pairs]}
        return self._list(views[name], True, True) if name in views else _UNKNOWN

    def _plain(self, value, depth) -> "tuple[list, bool]":
        if isinstance(value, _OneOf):
            parts = [self._plain(v, depth) for v in value]
            return [v for found, _exact in parts for v in found], all(e for _f, e in parts)
        if isinstance(value, str):
            return [value], True
        items = self._items(value)
        if items is None or not depth:
            return [None], True
        self._step(len(items.values) // 4)
        exact = items.whole and (items.ordered or len(items.values) < 2)
        values = items.values
        if isinstance(value, _Obj) and value.kind == "dict":
            values = [v for pair in self.state[value].items() for v in pair]
            values = [None if v is _OTHERS or v is _MISSING else v for v in values]
        parts = [self._plain(v, depth - 1) for v in values]
        rows = self._rows([found for found, _exact in parts])
        if isinstance(value, _Obj) and value.kind == "dict":
            rows = [_Pairs(zip(row[::2], row[1::2])) for row in rows]
        return rows, exact and all(e for _f, e in parts)

    def _record(self, node, parts) -> None:
        # Trying a list of places does not ask.
        tried = _name_of(node.func) in _YES_OR_NO and self._names(node) & self.now.given
        if tried or _literal_call(node):
            return
        parts = [_not_none(value) for value in parts]
        named = sum(isinstance(value, _Named) for value in parts) == 1
        ways = [1 if named and isinstance(v, _Named) else len(_options(v)) for v in parts]
        parts = [self._plain(value, 3) for value in parts]
        rows = self._rows([found for found, _exact in parts])
        certain = max(ways) == 1 and (named or len(rows) == 1)
        certain = certain and not self.maybe and all(exact for _found, exact in parts)
        links = self.links | {node} if self.now.guarded else self.links
        for row in filter(_names_a_path, rows):
            self.sent[node].add(row)
            self.rows[node][row].add((certain, links))


def calls_with_values(tree, ctors, joins) -> "tuple[list, list]":
    if all(_literal_call(node) for node in _gate._tree_nodes(tree) if isinstance(node, ast.Call)):
        return [], []
    return _Walk(tree, ctors, joins).calls()


from . import tool_path_approval as _gate  # noqa: E402
