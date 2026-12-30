# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import bisect
import contextlib
import itertools

# Per name and rank, so harmless values cannot crowd out one that needs approval.
_MAX_VALUES = 32
_MAX_ITEMS = 5000
_MAX_DEPTH = 3
_MAX_TEXT_CHARS = 1 << 16
_MAX_LOOK_BACK = 64
_MAX_RUNS_PER_STEP = 10

_START = (0, 0)
_OMITTED = object()
_NEVER = (float("inf"), 0)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFS = (*_FUNCTIONS, ast.ClassDef)
_SCOPES = (*_DEFS, ast.Lambda, *_COMPREHENSIONS)
_ASSIGNS = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_BRANCHES = (ast.If, ast.IfExp, ast.BoolOp, ast.Try, ast.Match)
_WITHS = (ast.With, ast.AsyncWith)
_LEAVES = (ast.Constant, ast.Name, ast.expr_context, ast.operator, ast.cmpop, ast.unaryop)
_SAME_ITEMS = frozenset({"list", "tuple", "set", "frozenset", "sorted", "reversed", "iter", "tqdm"})
_EVERY = frozenset({"range", "len", "enumerate", "keys", "sorted", "reversed", "list"})
_MIXES = frozenset({"sorted", "set", "frozenset"})
_MOVES_ITEMS = frozenset("sort reverse shuffle insert append extend".split())
_DROPS_ITEMS = frozenset({"pop", "remove", "clear", "popitem"})
_TAKES_ITEMS = frozenset({"items", "values", "get", "pop", "popleft"})
_MAPS = frozenset({"map", "imap", "imap_unordered", "filter"})
_YES_OR_NO = frozenset(
    "exists lexists isfile isdir islink ismount is_file is_dir is_symlink realpath".split()
)


class _Pairs(tuple):
    __slots__ = ()


class _Update(_Pairs):
    __slots__ = ()


class _Mixed(tuple):
    __slots__ = ()


# Maybe the text in this place: enough to ask, but not to open it for writing.
class _Maybe(str):
    __slots__ = ()


class _PathText(str):
    __slots__ = ()


def _identity(value):
    # Plain equality ignores order and uncertainty markers.
    return type(value), tuple(map(_identity, value)) if isinstance(value, tuple) else value


class _Scope:
    def __init__(self, node, outer):
        self.node = node
        self.outer = outer
        self.is_class = isinstance(node, ast.ClassDef)
        self.runner = outer.runner if isinstance(node, _COMPREHENSIONS) else self
        self.takes_self = (
            isinstance(node, _FUNCTIONS)
            and outer.is_class
            and "staticmethod" not in [getattr(d, "id", "") for d in node.decorator_list]
        )
        self.names: "set[str]" = set()
        self.hidden: dict = {}
        # name -> {source: (position, values)}; names filled together have lists that line up.
        self.held: dict = {}
        self.defaults: dict = {}
        self.rows: list = []
        self.calls: dict = {}
        self.indices: dict = {}
        self.readers: dict = {}
        self.steps: list = []
        self.loops: list = []


def _begin(node) -> "tuple[int, int]":
    return node.lineno, node.col_offset


def _end(node) -> "tuple[int, int]":
    return node.end_lineno, node.end_col_offset


def _name_of(func) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _parameters(node) -> "list[str]":
    return [p.arg for p in (*node.args.posonlyargs, *node.args.args)]


def _rows(columns) -> list:
    return [
        tuple(values[min(i, len(values) - 1)] if values else None for values in columns)
        for i in range(max(map(len, columns), default = 0))
    ]


def _items(value) -> tuple:
    if isinstance(value, _Pairs):
        return tuple(key for key, _held in value)
    return value if isinstance(value, tuple) else ()


def _maybe(value):
    if isinstance(value, tuple):
        return type(value)(map(_maybe, value))
    return _Maybe(value) if isinstance(value, str) else value


def _is_maybe(value) -> bool:
    return isinstance(value, _Maybe) or isinstance(value, tuple) and any(map(_is_maybe, value))


def _is_text(items) -> bool:
    return bool(items) and all(type(item) is str for item in items)


def _placed(value) -> tuple:
    return tuple(map(_maybe, value)) if isinstance(value, _Mixed) else _items(value)


def _positionals(values):
    rows = [_placed(v) if isinstance(v, tuple) else (None,) for v in values or [None]]
    return list(map(list, itertools.zip_longest(*rows, fillvalue = _OMITTED)))


def _keywords(values):
    mappings = [dict(v) if isinstance(v, _Pairs) else {None: None} for v in values or [None]]
    keys = dict.fromkeys(k for mapping in mappings for k in mapping)
    if len(keys) * len(mappings) > _MAX_ITEMS:
        return {None: [None]}
    return {k: [mapping.get(k, _OMITTED) for mapping in mappings] for k in keys}


def _merged_pairs(entries):
    merged = {}
    for name, value in entries:
        if name is None:
            merged = {k: _maybe(v) for k, v in merged.items()}
        merged[name] = value
    return _Pairs(merged.items())


def _updated(base, edits, optional) -> list:
    columns = {key: {value: None} for key, value in base}
    for edit, guarded in zip(edits, optional):
        for key, value in edit if isinstance(edit, _Update) else ():
            if key is None:
                columns = {k: dict.fromkeys(map(_maybe, held)) for k, held in columns.items()}
            if not guarded:
                columns[key] = {}
            columns.setdefault(key, {_OMITTED: None}).setdefault(value)
    rows = [
        _Pairs((k, v) for k, v in zip(columns, row) if v is not _OMITTED)
        for row in _rows([list(held) for held in columns.values()]) or [()]
    ]
    return list(map(_maybe, rows)) if len(rows) > 1 else rows


def _dictionary(keys, row):
    size = len(keys)
    entries = zip(row[:size], row[size:])
    if None not in keys:
        return _Pairs(entries)
    return _merged_pairs(
        pair
        for key, (name, value) in zip(keys, entries)
        for pair in (value if key is None and isinstance(value, _Pairs) else ((name, value),))
    )


def _index(node):
    if isinstance(node, ast.Slice):
        ends = (node.lower, node.upper, node.step)
        return slice(*(None if end is None else ast.literal_eval(end) for end in ends))
    return ast.literal_eval(node)


def _all_held(values) -> list:
    held = [[x for _k, x in v] if isinstance(v, _Pairs) else _items(v) for v in values]
    return list(itertools.chain.from_iterable(held))


def _picked(
    values,
    index,
    in_turn = False,
    missing = None,
) -> list:
    try:
        at = _index(index)
    except ValueError:
        held = _all_held(values)
        return held if in_turn or len(held) == 1 else list(map(_maybe, held))
    out: list = []
    for value in values:
        if isinstance(value, _Mixed):
            if isinstance(at, slice):
                count = len(value[at])
                out.append(value if count == len(value) else _maybe(value) if count else ())
            else:
                out += _placed(value)
            continue
        try:
            out.append(
                dict(value).get(at, missing) if isinstance(value, _Pairs) else _items(value)[at]
            )
        except (IndexError, TypeError):
            out.append(None)
    return out


def _spread(targets, items) -> list:
    star = next((i for i, t in enumerate(targets) if isinstance(t, ast.Starred)), len(targets))
    after = len(targets[star + 1 :])
    middle = [items[star : len(items) - after]] if star < len(targets) else []
    got = [*items[:star], *middle, *(items[len(items) - after :] if after else ())]
    return got + [None] * (len(targets) - len(got))


def _too_big(value) -> bool:
    left, level = _MAX_ITEMS, [value]
    for _depth in range(_MAX_DEPTH + 1):
        level = [item for held in level if isinstance(held, tuple) for item in held]
        left -= len(level)
        if not level or left < 0:
            break
    return bool(level)


def _zipped(row) -> tuple:
    if not any(isinstance(v, tuple) for v in row):
        return ()
    lists = [_items(v) if isinstance(v, tuple) else itertools.repeat(None) for v in row]
    rows = tuple(zip(*lists))
    return _maybe(rows) if any(isinstance(v, _Mixed) for v in row) else rows


def _names_a_path(value) -> bool:
    if isinstance(value, str):
        return bool(_gate._ABSOLUTE_HINT_RE.search(value))
    return isinstance(value, tuple) and any(map(_names_a_path, value))


def _as_code(value, original = None):
    if isinstance(original, ast.Starred):
        return ast.Starred(_as_code(value, original.value))
    if isinstance(value, _Pairs):
        keys, held = [_as_code(k) for k, _ in value], [_as_code(v) for _, v in value]
        return ast.Dict(keys = keys, values = held)
    if isinstance(value, tuple):
        return ast.List(elts = [_as_code(v) for v in value])
    if isinstance(value, str) or original is None:
        return ast.Constant(value = value if isinstance(value, str) else None)
    return original


def _skips_items(loop) -> bool:
    if isinstance(loop, ast.comprehension):
        return bool(loop.ifs)
    stack = [(child, True) for child in loop.body]
    while stack:
        node, own = stack.pop()
        if isinstance(node, ast.Return) or own and isinstance(node, (ast.Continue, ast.Break)):
            return True
        if not isinstance(node, (ast.expr, *_DEFS)):
            own = own and not isinstance(node, _LOOPS)
            stack.extend((child, own) for child in ast.iter_child_nodes(node))
    return False


def _literal_call(node) -> bool:
    return (
        isinstance(node.func, ast.Name)
        and all(isinstance(arg, ast.Constant) for arg in node.args)
        and all(isinstance(kw.value, ast.Constant) for kw in node.keywords)
    )


class _Values:
    def __init__(self, tree, ctors, joins, aliases):
        self._ctors, self._joins = ctors, joins
        self._path_objects = ctors | {"joinpath"}
        self._aliases = aliases
        self._folds = frozenset(
            (*ctors, *joins, "join", "joinpath", "format", "glob", "rglob", "iglob")
        ) | (_gate._tools._PATH_NAME_REWRITES | _gate._tools._PATH_PASSTHROUGH_ATTRS)
        self._ranks: dict = {}
        self._folded_from: dict = {}
        self._seen: dict = {}
        self._scopes = {tree: _Scope(tree, None)}
        self._changed: dict = {}
        self._shrunk: dict = {}
        self._conditional = set()
        self._unclear = set()
        self._collect(tree)
        self._handed: list = []
        self._unsure: list = []
        self._filling: tuple = (None, False)
        classes = [scope.node.name for scope in self._scopes.values() if scope.is_class]
        self._quiet_bases = {*classes, "", "object", "ABC", "Enum", "NamedTuple", "BaseModel"}
        self._run = {scope: None for scope in self._scopes.values() if self._runs_unasked(scope)}
        self._waiting = dict(self._run)
        self._follow()

    def _runs_unasked(self, scope) -> bool:
        node = scope.node
        if not isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            return True
        bases = scope.outer.node.bases if scope.outer.is_class else ()
        marked = getattr(node, "decorator_list", ()) or getattr(node, "name", "")[:2] == "__"
        return bool(marked) or any(_name_of(base) not in self._quiet_bases for base in bases)

    def _collect(self, tree) -> None:
        outside, changes = [], []
        stack = [(tree, self._scopes[tree], _START, False)]
        while stack:
            node, scope, stop, conditional = stack.pop()
            if isinstance(node, _LEAVES):
                continue
            steps, inner = scope.runner.steps, scope
            if isinstance(node, _SCOPES):
                inner = self._scopes[node] = _Scope(node, scope)
                conditional = False
            conditional = conditional or isinstance(node, _BRANCHES)
            loops = scope.runner.loops
            if isinstance(node, _LOOPS) and not (
                loops and loops[-1][0] < _begin(node) < loops[-1][1]
            ):
                loops.append((_begin(node), _end(node)))
            if isinstance(node, _DEFS):
                self._bound(ast.Name(node.name, ast.Store()), scope, _begin(node), stop)
                steps.append((_begin(node), self._define, node, scope))
            elif isinstance(node, ast.Lambda):
                steps.append((_begin(node), self._define, node, scope))
                self._returned(node.body, inner, _end(node))
            elif isinstance(node, _COMPREHENSIONS):
                for loop in node.generators:
                    self._bound(loop.target, inner, _begin(node), _end(node))
                    steps.append((_begin(node), self._loop, loop, inner))
            elif isinstance(node, _ASSIGNS):
                targets, value = getattr(node, "targets", None) or [node.target], node.value
                if isinstance(node, ast.AugAssign):
                    value = ast.BinOp(left = node.target, op = node.op, right = value)
                if value is None:
                    scope.names.add(_name_of(node.target))
                    continue
                for target in targets:
                    self._bound(target, scope, _end(node), stop)
                step, names = ast.Assign(targets, value), {_name_of(t) for t in targets}
                if conditional:
                    self._conditional.add(step)
                step.grows = any(getattr(piece, "id", None) in names for piece in ast.walk(value))
                steps.append((_end(node), self._assign, step, scope))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                self._bound(node.target, scope, _end(node.target), _end(node.body[-1]))
                steps.append((_end(node.target), self._loop, node, scope))
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                target, at = node.optional_vars, _end(node.optional_vars)
                self._bound(target, scope, at, stop)
                steps.append((at, self._assign, ast.Assign([target], node.context_expr), scope))
            elif isinstance(node, (ast.Return, ast.Yield)) and node.value is not None:
                given = ast.Set([node.value]) if isinstance(node, ast.Yield) else node.value
                self._returned(given, scope.runner, _end(node))
            elif isinstance(node, ast.Call):
                steps.append((_end(node), self._pass_on, node, scope))
                if conditional:
                    self._conditional.add(node)
                called, lists = _name_of(node.func), (getattr(node.func, "value", None), *node.args)
                if called in _MOVES_ITEMS or called in _DROPS_ITEMS:
                    changes += [(part, scope, _end(node), called in _DROPS_ITEMS) for part in lists]
            elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
                if not (
                    isinstance(node.ctx, ast.Store)
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                ):
                    changes.append((node.value, scope, _end(node), True))
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                outside.append((scope, node.names))
            elif isinstance(node, ast.arg):
                scope.names.add(node.arg)
            for field, value in ast.iter_fields(node):
                if isinstance(value, ast.AST):
                    stack.append((value, inner, stop, conditional))
                elif isinstance(value, list) and value and isinstance(value[-1], ast.AST):
                    around = scope if field in ("decorator_list", "bases") else inner
                    block = isinstance(value[-1], ast.stmt) and not isinstance(node, _WITHS)
                    last = _end(value[-1]) if block else stop
                    stack.extend(
                        (child, around, last, conditional) for child in value if child is not None
                    )
        for scope, names in outside:
            scope.names.difference_update(names)
        for part, scope, at, drops in sorted(changes, key = lambda change: change[2]):
            home = self._home(scope, part.id) if isinstance(part, ast.Name) else None
            for lines in (self._changed, self._shrunk)[: 1 + drops]:
                lines.setdefault((home, _name_of(part)), []).append(at)
        for scope in self._scopes.values():
            # A call passes its values on before the assignment around it reads what comes back.
            scope.steps.sort(key = lambda step: (step[0], step[1] != self._pass_on))
            for stretches in (scope.loops, *scope.hidden.values()):
                stretches.sort()

    def _bound(self, target, scope, begin, stop) -> None:
        for piece in ast.walk(target):
            if isinstance(piece, ast.Name) and isinstance(piece.ctx, ast.Store):
                scope.names.add(piece.id)
                scope.hidden.setdefault(piece.id, []).append((begin, stop))

    def _returned(self, value, scope, at) -> None:
        scope.names.add("return")
        step = ast.Assign([ast.Name("return", ast.Store())], value)
        scope.steps.append((at, self._assign, step, scope))

    def _follow(self) -> None:
        left = _MAX_RUNS_PER_STEP * sum(1 + len(s.steps) for s in self._scopes.values())
        while self._waiting and left > 0:
            scope = next(iter(self._waiting))
            del self._waiting[scope]
            left -= 1 + len(scope.steps)
            self._seen = {}
            for at, act, node, inner in scope.steps:
                with contextlib.suppress(Exception):
                    act(node, inner, at)

    def _define(self, node, scope, at) -> None:
        made = self._scopes[node]
        if isinstance(node, _DEFS):
            self._put(scope, node.name, node, at, [made])
        if made.is_class:
            return
        if made.takes_self:
            self._put_self(made, scope)
        spec = node.args
        pairs = [*zip(reversed(_parameters(node)), reversed(spec.defaults))]
        pairs += zip([p.arg for p in spec.kwonlyargs], spec.kw_defaults)
        made.defaults = {name: self._values(value, scope) for name, value in pairs if value}

    def _assign(self, node, scope, at) -> None:
        looped = self._loop_end(scope.runner, at) >= at
        self._filling = node, looped and getattr(node, "grows", False)
        try:
            values = self._values(node.value, scope)
        finally:
            self._filling = None, False
        for target in node.targets:
            self._bind(target, values, node, scope, at)

    def _loop(self, node, scope, at) -> None:
        items = [item for value in self._values(node.iter, scope) for item in _items(value)]
        if len(items) > 1 and _skips_items(node):
            items = list(map(_maybe, items))
        self._bind(node.target, self._kept(items), node, scope, at)

    def _bind(self, target, values, source, scope, at) -> None:
        if isinstance(target, ast.Name):
            home = self._home(scope, target.id)
            self._put(home, target.id, source, at if home is scope else _START, values)
        elif isinstance(target, ast.Attribute):
            for owner in self._scopes_in(target.value, scope):
                if owner.is_class:
                    self._put(owner, target.attr, source, _START, values)
        elif isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
            key = target.slice.value
            if isinstance(key, str):
                self._bind(
                    target.value,
                    [_Update(((key, v),)) for v in values or [None]],
                    source,
                    scope,
                    at,
                )
            elif isinstance(key, int):
                self._bind(target.value, [_Mixed((v,)) for v in values], source, scope, at)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(values) > 3 * _MAX_VALUES:
                values = self._kept(values)
            parts = [t.value if isinstance(t, ast.Starred) else t for t in target.elts]
            columns = zip(*(_spread(target.elts, _placed(value)) for value in values))
            for part, column in zip(parts, columns):
                self._bind(part, list(column), source, scope, at)

    def _home(self, scope, name: str) -> "_Scope":
        first = scope
        while scope.outer and (name not in scope.names or (scope.is_class and scope is not first)):
            scope = scope.outer
        return scope

    def _put(self, scope, name: str, source, at, values) -> None:
        values = [None if _too_big(value) else value for value in values]
        if len(values) > 3 * _MAX_VALUES:
            values = self._kept(values)
        held = scope.held.setdefault(name, {})
        previous = held.get(source)
        if previous != (at, values) or any(
            _identity(a) != _identity(b) for a, b in zip(previous[1], values) if a is not b
        ):
            held[source] = at, values
            self._waiting.update(scope.readers.get(name, {}))

    def _put_self(self, method, owner) -> None:
        for name in _parameters(method.node)[:1]:
            self._put(method, name, owner, _START, [owner])

    def _rank(self, value) -> int:
        if not isinstance(value, (str, tuple)):
            return 2
        if value not in self._ranks:
            own, parts = 2, value
            if isinstance(value, str):
                own = _gate._approval_rank(value)
                parts = filter(_gate._looks_absolute, (w.strip("\"'") for w in value.split()[1:]))
            self._ranks[value] = min([own, *map(self._rank, parts)])
        return self._ranks[value]

    # Of the last loop that starts before here.
    def _loop_end(self, runner, at) -> "tuple[int, int]":
        index = bisect.bisect_right(runner.loops, (at, _NEVER))
        return runner.loops[index - 1][1] if index else (-1, 0)

    def _reach(self, runner, at) -> "tuple[int, int]":
        return max(at, self._loop_end(runner, at))

    def _kept(self, values) -> list:
        count, out = [0, 0, 0], []
        for value in values:
            rank = self._rank(value)
            count[rank] += 1
            if count[rank] <= _MAX_VALUES:
                out.append(value)
        return out

    def _read(
        self,
        home,
        name: str,
        scope,
        since,
        until,
        at = _START,
    ) -> list:
        home.readers.setdefault(name, {})[scope.runner] = None
        out: list = []
        updates, optional, filled = [], [], []
        filling, grows = self._filling
        for source, (filled_at, values) in home.held.get(name, {}).items():
            # `text += more` in a loop builds on what was there before it, or it would never end.
            fed_back = source is filling or grows and getattr(source, "grows", False)
            if since <= filled_at <= until and not fed_back:
                if isinstance(source, (ast.For, ast.AsyncFor)) and len(values) > 1:
                    # After the loop only the last item is left.
                    values = list(map(_maybe, values)) if at > _end(source.body[-1]) else values
                if values and isinstance(values[0], _Update):
                    updates.append(values)
                    optional.append(
                        source in self._conditional
                        or self._loop_end(home.runner, filled_at) >= filled_at
                    )
                else:
                    out += values
                    filled.append(source)
        if len(filled) > 1 and not self._conditional.isdisjoint(filled):
            out = list(map(_maybe, out))
        if updates:
            rows = _rows((out or [_Pairs()], *updates))
            out = []
            for base, *edits in rows:
                out += _updated(base, edits, optional) if isinstance(base, _Pairs) else [base]
        key = None if home.is_class else home, name
        if self._is_among(self._changed.get(key), since, until):
            out = [_Mixed(value) if type(value) is tuple else value for value in out]
        if self._is_among(self._shrunk.get(key), since, until):
            out = [_maybe(value) if isinstance(value, (_Mixed, _Pairs)) else value for value in out]
        if len(out) > 3 * _MAX_VALUES:
            out = list(map(_maybe, self._kept(out)))
        return out

    def _is_among(self, lines, since, until) -> bool:
        first = bisect.bisect_left(lines or (), since)
        return first < len(lines or ()) and lines[first] <= until

    def _member(self, owner, name: str, scope) -> list:
        todo, visited, out, several = [owner], set(), [], False
        while todo:
            cls = todo.pop(0)
            if cls in visited:
                continue
            visited.add(cls)
            found = self._read(cls, name, scope, _START, _NEVER)
            for value in found:
                if isinstance(value, _Scope) and value.takes_self:
                    self._put_self(value, owner)
            out += found
            if out and not several:
                break
            bases = [v for b in cls.node.bases for v in self._scopes_in(b, cls.outer)]
            todo += [v for v in bases if v.is_class]
            several = several or len(cls.node.bases) > 1
        # Instances share a scope, and the order of several bases isn't followed.
        return list(map(_maybe, out)) if len(set(out)) > 1 else out

    def _window(self, node, scope) -> tuple:
        home, at = self._home(scope, node.id), _begin(node)
        hidden = home.hidden.get(node.id, ())
        last = bisect.bisect_right(hidden, (at, _NEVER))
        near = reversed(hidden[max(0, last - _MAX_LOOK_BACK) : last])
        since = next((begin for begin, stop in near if at <= stop), _START)
        return home, since, self._reach(home, at) if home is scope.runner else _NEVER

    def _filled_by(self, part, scope) -> set:
        found: set = set()
        for piece in ast.walk(part):
            if isinstance(piece, ast.Name):
                home, since, until = self._window(piece, scope)
                held = home.held.get(piece.id, {}).items()
                found |= {(home, source) for source, (at, _v) in held if since <= at <= until}
            elif isinstance(piece, ast.Attribute):
                found.add(piece)
        return found

    def _roots(
        self,
        part,
        scope,
        depth = 0,
    ) -> set:
        roots: set = set()
        for found in self._filled_by(part, scope) if depth <= _MAX_DEPTH else ():
            home, source = found if isinstance(found, tuple) else (None, None)
            over = getattr(source, "iter", None)
            if over is not None or source == "args" and len(home.rows) > 1:
                roots.add(found)
            value = over or getattr(source, "value", None)
            if isinstance(value, ast.expr):
                roots |= self._roots(value, home, depth + 1)
        return roots

    def _in_turn(self, node, scope) -> bool:
        if not isinstance(node.slice, ast.Name):
            return False
        loops = self._filled_by(node.slice, scope)
        for _home, loop in loops:
            over = getattr(loop, "iter", None)
            while isinstance(over, ast.Call) and _name_of(over.func) in _EVERY:
                over = over.args[0] if len(over.args) == 1 else getattr(over.func, "value", None)
            if over is None or _skips_items(loop) or ast.dump(over) != ast.dump(node.value):
                return False
        return bool(loops)

    def _scopes_in(self, node, scope) -> "list[_Scope]":
        return [v for v in self._values(node, scope) if isinstance(v, _Scope)]

    def _values(self, node, scope) -> list:
        known = self._seen.get(id(node))
        if known is None:
            self._seen[id(node)] = []
            known = self._evaluated(node, scope)
            known = known if any(value is not None for value in known) else []
            self._seen[id(node)] = known
        return known

    def _evaluated(self, node, scope) -> list:
        if isinstance(node, ast.Constant):
            text = node.value
            if isinstance(text, bool):
                return [text]
            known = isinstance(text, str) and not _gate._windows_folder_elsewhere(text)
            return [text] if known else []
        if isinstance(node, ast.Call):
            return self._made_by_call(node, scope)
        if isinstance(node, ast.Name):
            home, since, until = self._window(node, scope)
            at = _begin(node) if home is scope.runner else _START
            return self._read(home, node.id, scope, since, until, at)
        if isinstance(node, ast.Attribute):
            owners = self._scopes_in(node.value, scope)
            found = [v for o in owners if o.is_class for v in self._member(o, node.attr, scope)]
            return list(map(_maybe, found)) if len(set(owners)) > 1 < len(set(found)) else found
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if not node.elts:
                return [()]
            rows = _rows(self._columns(node.elts, scope).values())
            stars = [isinstance(e, ast.Starred) for e in node.elts]
            out = []
            for row in rows:
                known = all(type(v) is tuple for s, v in zip(stars, row) if s)
                kind = tuple if known and not isinstance(node, ast.Set) else _Mixed
                items = (_items(v) if s else (v,) for s, v in zip(stars, row))
                out.append(kind(itertools.chain.from_iterable(items)))
            return out
        if isinstance(node, ast.Dict):
            if not node.keys:
                return [_Pairs()]
            parts = [*node.keys, *node.values]
            columns = self._columns(parts, scope)
            rows = _rows([columns[p] for p in parts])
            return [_dictionary(node.keys, row) for row in rows]
        if isinstance(node, ast.Subscript):
            return _picked(self._values(node.value, scope), node.slice, self._in_turn(node, scope))
        if isinstance(node, ast.IfExp):
            branches = self._values(node.body, scope) + self._values(node.orelse, scope)
            return list(map(_maybe, branches))
        if isinstance(node, ast.BoolOp):
            out = []
            stop = isinstance(node.op, ast.Or)
            for row in _rows(self._columns(node.values, scope).values()):
                for i, value in enumerate(row):
                    if value is None or _is_maybe(value):
                        out.extend(map(_maybe, row[i:]))
                        break
                    if bool(value) == stop or i == len(row) - 1:
                        out.append(value)
                        break
            return out
        if isinstance(node, (ast.NamedExpr, ast.Await, ast.Starred)):
            return self._values(node.value, scope)
        if isinstance(node, ast.Lambda):
            return [self._scopes[node]]
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            inner, loops = self._scopes[node], node.generators
            mixed = isinstance(node, ast.SetComp) or len(loops) > 1 or loops[0].ifs
            over = self._values(loops[0].iter, inner)
            mixed = mixed or len(over) > 1 or any(isinstance(v, _Mixed) for v in over)
            return [(_Mixed if mixed else tuple)(self._values(node.elt, inner))]
        return self._texts(node, scope) if isinstance(node, (ast.BinOp, ast.JoinedStr)) else []

    def _made_by_call(self, node, scope) -> list:
        func, name = node.func, _name_of(node.func)
        called = self._values(func, scope)
        own = [v for v in called if isinstance(v, _Scope)]
        if own:
            back = [[v] if v.is_class else self._given_back(v, node, scope) for v in own]
            found = list(itertools.chain.from_iterable(back))
            return list(map(_maybe, found)) if len(set(called)) > 1 else found
        given = [self._values(argument, scope) for argument in node.args]
        first = given[0] if given else []
        if name in ("str", "fspath"):
            return [v if isinstance(v, str) else None for v in first]
        if name in _SAME_ITEMS:
            lists = [_items(v) if isinstance(v, tuple) else None for v in first]
            whole = len(lists) == 1 and all(map(_is_text, lists))
            if name == "sorted" and not node.keywords and whole:
                return [tuple(sorted(v)) for v in lists]
            if name in _MIXES:
                return [v and _Mixed(v) for v in lists]
            return [type(v)(v[::-1]) if v and name == "reversed" else v for v in lists]
        if name == "enumerate":
            return [
                (_Mixed if isinstance(v, _Mixed) else tuple)((None, item) for item in _items(v))
                for v in first
            ]
        if name == "zip":
            return [_zipped(row) for row in _rows(given)]
        if isinstance(func, ast.Attribute) and name in _TAKES_ITEMS:
            held = self._values(func.value, scope)
            if name not in ("items", "values"):
                if not node.args or not any(isinstance(v, _Pairs) for v in held):
                    return [] if name == "get" else list(map(_maybe, _all_held(held)))
                mappings = [v if isinstance(v, _Pairs) else None for v in held]
                found = _picked(mappings, node.args[0], missing = _OMITTED)
                defaults = given[1] if len(given) > 1 else []
                return [
                    default if value is _OMITTED else value
                    for value, default in _rows((found, defaults))
                ]
            return [
                tuple(v if name == "items" else (item for _k, item in v))
                if isinstance(v, _Pairs)
                else None
                for v in held
            ]
        return self._texts(node, scope) if name in self._folds else []

    def _given_back(self, callee, node, scope) -> list:
        values = self._read(callee, "return", scope, _START, _NEVER)
        if len(callee.rows) < 2 and len(values) < 2:
            return values
        sent = [callee.indices.get(key) for key in callee.calls.get(node, ())] or [None]
        sources = callee.held.get("return", ())
        if len(sources) == 1 and len(values) == len(callee.rows) and None not in sent:
            expr = next(iter(sources)).value
            if self._per_argument(expr, callee):
                return [values[i] for i in sent]
        return list(map(_maybe, values))

    def _per_argument(
        self,
        expr,
        scope,
        depth = 0,
    ) -> bool:
        if depth > _MAX_DEPTH:
            return False
        if isinstance(expr, ast.Name):
            sources = self._filled_by(expr, scope)
            if len(sources) != 1:
                return False
            home, source = next(iter(sources))
            if home is not scope:
                return False
            return source == "args" or (
                isinstance(source, ast.Assign)
                and self._per_argument(source.value, scope, depth + 1)
            )
        if isinstance(expr, ast.Constant):
            return True
        if expr in self._folded_from:
            return all(self._per_argument(p, scope, depth + 1) for p in self._folded_from[expr])
        if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
            return self._per_argument(expr.value, scope, depth + 1)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if (
                expr.func.attr in ("get", "pop")
                and expr.args
                and isinstance(expr.args[0], ast.Constant)
            ):
                return all(
                    self._per_argument(p, scope, depth + 1)
                    for p in (expr.func.value, *expr.args[1:])
                )
        return False

    def _columns(self, parts, scope):
        return self._combine_loops({part: self._values(part, scope) for part in parts}, scope)

    def _combine_loops(self, pieces, scope):
        if sum(len(values) > 1 for values in pieces.values()) < 2:
            return pieces
        groups = {}
        for part, values in pieces.items():
            sources = self._filled_by(part, scope) if len(values) > 1 else ()
            source = next(iter(sources)) if len(sources) == 1 else None
            loop = source[1] if isinstance(source, tuple) else None
            key = (
                source
                if loop == "args" or isinstance(loop, (ast.For, ast.AsyncFor, ast.comprehension))
                else None
            )
            groups.setdefault(key, {})[part] = values
        if len(groups) - (None in groups) < 2:
            return pieces
        order = [part for group in groups.values() for part in group]
        choices = itertools.product(
            *(_rows(group.values()) or [(None,) * len(group)] for group in groups.values())
        )
        roots = [self._roots(next(iter(group)), scope) for key, group in groups.items() if key]
        # Loops over parts of one batch don't meet the parts of another.
        shared = len(set().union(*roots)) < sum(map(len, roots))
        combined = {part: [] for part in pieces}
        for row in itertools.islice(choices, max(1, _MAX_ITEMS // len(order))):
            for part, value in zip(order, itertools.chain.from_iterable(row)):
                combined[part].append(_maybe(value) if shared else value)
        return combined

    def _texts(self, node, scope) -> list:
        pieces, stack = {}, list(ast.iter_child_nodes(node))
        while stack:
            part = stack.pop()
            joined = isinstance(part, (ast.BinOp, ast.JoinedStr, ast.Constant))
            values = [] if joined or not isinstance(part, ast.expr) else self._values(part, scope)
            texts = [v if isinstance(v, str) else None for v in values]
            if any(text is not None for text in texts):
                pieces[part] = texts
            else:
                stack.extend(ast.iter_child_nodes(part))
        self._folded_from[node] = tuple(pieces)
        path_object = (
            isinstance(node, ast.Call)
            and _name_of(node.func) in self._path_objects
            or isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
        )
        out: list = []
        for row in _rows(self._combine_loops(pieces, scope).values()) or [()]:
            known = {id(part): text for part, text in zip(pieces, row) if text is not None}
            try:
                text = _gate._folded_path(node, None, self._ctors, self._joins, known)
            except Exception:  # noqa: BLE001
                text = None
            whole = text and "\x00" not in text and "\x02" not in text
            if whole and path_object:
                text = _PathText(text)
            text = _maybe(text) if any(map(_is_maybe, row)) else text
            out.append(text if whole and len(text) <= _MAX_TEXT_CHARS else None)
        return out

    def _pass_on(self, node, scope, at) -> None:
        args: "list[list]" = []
        named: "dict[str | None, list]" = {}
        parts = [*node.args, *(kw.value for kw in node.keywords)]
        columns = self._columns(parts, scope)
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                args.extend(_positionals(columns[argument]))
            else:
                args.append(columns[argument])
        for keyword in node.keywords:
            values = columns[keyword.value]
            if keyword.arg is not None:
                named[keyword.arg] = values
            else:
                for key, column in _keywords(values).items():
                    if key in named:
                        column = [a if b is _OMITTED else b for a, b in _rows((named[key], column))]
                    named[key] = column
        called = self._values(node.func, scope)
        own = any(isinstance(v, _Scope) for v in called)
        adds = isinstance(node.func, ast.Attribute) and node.func.attr in ("append", "add")
        if adds and args and not own:
            self._bind(node.func.value, [_Mixed((v,)) for v in args[0]], node, scope, at)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "update" and not own:
            base = [v for values in args for v in values if isinstance(v, _Pairs)] or [_Pairs()]
            changes = [
                _Update((*pairs, *zip(named, row)))
                for pairs, *row in _rows((base, *named.values()))
            ]
            self._bind(node.func.value, changes, node, scope, at)
        if own:
            self._hand_any(called, args, named, node, scope)
            return
        for name, values in named.items():
            positional = _positionals(named.get("args", [()])) if name == "target" else []
            options = _keywords(named.get("kwargs", [_Pairs()])) if name == "target" else {}
            self._hand_any(values, positional, options, node, scope)
        for index, values in enumerate(args):
            if not any(isinstance(v, _Scope) for v in values):
                continue
            rest = args[index + 1 :]
            if _name_of(node.func) in _MAPS:
                if _name_of(node.func) != "map":
                    rest = rest[:1]
                mapped = itertools.chain.from_iterable(map(_zipped, _rows(rest)))
                rest = list(zip(*mapped))
                if not rest:
                    continue
            self._hand_any(values, rest, named, node, scope)

    def _hand_any(self, values, args, named, node, scope) -> None:
        callees = dict.fromkeys(v for v in values if isinstance(v, _Scope))
        if callees and len(set(values)) > 1:
            # Which of them gets which values isn't certain.
            self._unclear.add(node)
        for callee in callees:
            self._hand(callee, args, named, node, scope)

    # With a single candidate a branch only decides whether it is used, as for a path written out.
    def _is_unclear(self, node, rows) -> bool:
        return node in self._unclear or node in self._conditional and len(set(rows)) > 1

    def _hand(self, callee, args, named, node, scope) -> None:
        if callee.is_class:
            made = [v for v in self._member(callee, "__init__", scope) if isinstance(v, _Scope)]
            for function in made:
                self._hand(function, args, named, node, scope)
            if not made:
                body = [s for s in callee.node.body if isinstance(s, ast.AnnAssign)]
                for name, values in (
                    *zip((_name_of(s.target) for s in body), args),
                    *named.items(),
                ):
                    if self._is_unclear(node, values):
                        values = list(map(_maybe, values))
                    self._put(callee, name, node, _START, values)
            return
        spec = callee.node.args
        fields = _parameters(callee.node)[1 if callee.takes_self else 0 :]
        explicit = {p.arg for p in (*spec.args, *spec.kwonlyargs)}
        given = dict(zip(fields, args))
        given.update((k, v) for k, v in named.items() if k in explicit)
        if spec.vararg is not None:
            tail = args[len(fields) :]
            given[spec.vararg.arg] = [
                tuple(v for v in row if v is not _OMITTED)
                for row in _rows(tail) or [(None,) * len(tail)]
            ]
        names = [*fields, *(p.arg for p in (*spec.kwonlyargs, spec.vararg) if p)]
        for name in names:
            if name not in given and (None not in named or name not in explicit):
                given[name] = callee.defaults.get(name, [])
                continue
            values = given.get(name, [_OMITTED])
            if _OMITTED in values:
                defaults = callee.defaults.get(name, ())
                default = defaults[0] if len(defaults) == 1 else None
                unknown = named.get(None, []) if name in explicit else []
                given[name] = [
                    v if v is not _OMITTED else default if opaque is _OMITTED else None
                    for v, opaque in _rows((values, unknown or [_OMITTED]))
                ]
        if spec.kwarg is not None:
            extra = {key: values for key, values in named.items() if key not in explicit}
            options = _rows(extra.values()) or [(None,) * len(extra)]
            given[spec.kwarg.arg] = [
                _Pairs((k, v) for k, v in zip(extra, row) if v is not _OMITTED) for row in options
            ]
            names.append(spec.kwarg.arg)
        sent = _rows([given.get(name, []) for name in names]) or [(None,) * len(names)]
        if self._is_unclear(node, sent):
            sent = list(map(_maybe, sent))
        keys = tuple(map(_identity, sent))
        previous = callee.calls.get(node)
        if previous == keys:
            return
        callee.calls[node] = keys
        if previous is None:
            unique = {_identity(row): row for row in callee.rows}
        else:
            live = set(itertools.chain.from_iterable(callee.calls.values()))
            unique = {key: callee.rows[i] for key, i in callee.indices.items() if key in live}
        unique.update(zip(keys, sent))
        rows = callee.rows = self._kept(unique.values())
        callee.indices = {_identity(row): index for index, row in enumerate(rows)}
        if callee not in self._run:
            self._run[callee] = self._waiting[callee] = None
        for index, name in enumerate(names):
            self._put(callee, name, "args", _START, [row[index] for row in rows])

    def calls(self) -> "tuple[list, list]":
        for scope in self._run:
            self._seen = {}
            for _at, _act, node, inner in scope.steps:
                if isinstance(node, ast.Call) and _name_of(node.func) not in _YES_OR_NO:
                    with contextlib.suppress(Exception):
                        self._write_out(node, inner)
        return self._handed, self._unsure

    def _mode_at(self, node, columns) -> int:
        name = _name_of(node.func)
        if isinstance(node.func, ast.Name):
            name = self._aliases.get(name, name)
        if name not in _gate._PY_MODE_CALLS:
            return 0
        for i, keyword in enumerate(node.keywords, len(node.args) + 1):
            if keyword.arg == "mode":
                return i
            if keyword.arg is None and any(
                isinstance(v, _Pairs) and any(k == "mode" for k, _ in v) for v in columns[i]
            ):
                return i
        at = 1 if columns[0] else 2
        return at if at <= len(node.args) else 0

    def _is_sure(self, columns, parts, at: int, scope) -> bool:
        modes = [dict(v).get("mode", "r") if isinstance(v, _Pairs) else v for v in columns[at]]
        # An unknown mode counts as writing.
        writes = any(_gate._mode_arg_writes(_as_code(mode)) for mode in modes)
        if not writes:
            return True
        if any(map(_is_maybe, modes)):
            return False
        if len(set(modes)) < 2:
            return True
        source = self._filled_by(parts[at], scope)
        if isinstance(parts[at], ast.Call) and self._per_argument(parts[at], scope):
            source = {(scope, "args")}
        paths = [c for i, c in enumerate(columns) if i != at and len(set(c)) > 1]
        beside = [self._filled_by(part, scope) for i, part in enumerate(parts) if i != at and part]
        together = len(source) == 1 and all(source <= other for other in beside if other)
        return together and all(len(c) == len(modes) for c in paths)

    def _write_out(self, node, scope) -> None:
        func = node.func
        if _literal_call(node) or self._scopes_in(func, scope):
            return
        receiver = self._values(func.value, scope) if isinstance(func, ast.Attribute) else []
        parts = [*node.args, *(k.value for k in node.keywords)]
        columns = [receiver, *(self._values(part, scope) for part in parts)]
        at = self._mode_at(node, columns)
        target = func.value if receiver else None
        sure = not at or self._is_sure(columns, [target, *parts], at, scope)
        sure = sure and not any(
            isinstance(part, ast.Starred) and any(isinstance(v, _Mixed) for v in column)
            for part, column in zip(parts, columns[1:])
        )
        if at and not sure:
            columns[at] = ["w"]
        elif at:
            columns[at] = [str(mode) if isinstance(mode, str) else mode for mode in columns[at]]
        rows = {_identity(row): row for row in _rows(columns) if any(map(_names_a_path, row))}
        sure = sure and not self._is_unclear(node, rows)
        for row in rows.values():
            calls = self._handed if sure and not _is_maybe(row) else self._unsure
            calls.append(self._with_values(node, parts, row))

    def _with_values(self, node, parts, row) -> ast.Call:
        first, *row = row
        func = node.func
        if isinstance(first, str):
            text = _as_code(first)
            # `path.replace(new)` moves a file, `text.replace(old, new)` does not.
            if func.attr == "replace" and len(parts) == 1:
                text = ast.Call(ast.Name("Path"), [text], [])
            func = ast.Attribute(text, func.attr)
        args = []
        for arg, raw in zip(node.args, row):
            if isinstance(arg, ast.Starred) and type(raw) is tuple:
                args.extend(_as_code(item, arg.value) for item in raw)
            else:
                args.append(_as_code(raw, arg))
        keywords = []
        for kw, raw in zip(node.keywords, row[len(node.args) :]):
            if (
                kw.arg is None
                and isinstance(raw, _Pairs)
                and all(isinstance(k, str) for k, _ in raw)
            ):
                keywords.extend(ast.keyword(k, _as_code(v, kw.value)) for k, v in raw)
            else:
                keywords.append(ast.keyword(kw.arg, _as_code(raw, kw.value)))
        return ast.Call(func, args, keywords)


def calls_with_values(tree, ctors, joins, aliases) -> "tuple[list, list]":
    if all(_literal_call(node) for node in _gate._tree_nodes(tree) if isinstance(node, ast.Call)):
        return [], []
    return _Values(tree, ctors, joins, aliases).calls()


from . import tool_path_approval as _gate  # noqa: E402
