# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import time

import pytest

from core.inference import tool_path_approval
from core.inference.tools import _host_path_operands, is_high_risk_tool_call

_FILE = "/media/alice/notes.txt"
_FOLDER = "/media/alice/photos"
_READ = "def read(p):\n    return open(p).read()\n"

_ASKS = [
    _READ + f"print(read('{_FILE}'))",
    _READ + f"print(read(p = '{_FILE}'))",
    _READ + f"target = '{_FILE}'\nprint(read(target))",
    _READ + f"print(read(**{{'p': '{_FILE}'}}))",
    _READ + f"print(read(*['{_FILE}']))",
    _READ + f"def main(path):\n    print(read(path))\nmain('{_FILE}')",
    _READ + f"import sys\nread(sys.argv[1] if len(sys.argv) > 1 else '{_FILE}')",
    f"def after():\n    return '{_FILE}'\np = 'a.txt'\nwhile p:\n    print(open(p).read())\n    p = after()",
    f"def read():\n    print(open(p).read())\nfor p in ['{_FILE}']:\n    read()",
    _READ + f"p = 'a.txt'\nread(p)\nread('b.txt')\nread('{_FILE}')",
    _READ + "".join(f"read('/usr/share/{i}')\n" for i in range(30)) + f"read('{_FILE}')",
    f"def read(p = '{_FILE}'):\n    return open(p).read()\nread()",
    f"def read(*, p = '{_FILE}'):\n    return open(p).read()\nread()",
    f"def read(p = None):\n    p = p or '{_FILE}'\n    return open(p).read()\nread()",
    f"def read(*paths):\n    for p in paths:\n        print(open(p).read())\nread('{_FILE}')",
    f"def main():\n    go('{_FOLDER}')\ndef go(folder):\n    print(open(folder + '/a').read())\nmain()",
    f"def main(folder):\n    def read(n):\n        return open(f'{{folder}}/{{n}}').read()\n    read('a')\nmain('{_FOLDER}')",
    f"read = lambda p: open(p).read()\nprint(read('{_FILE}'))",
    f"import asyncio\nasync def read(p):\n    return open(p).read()\nasyncio.run(read('{_FILE}'))",
    f"def save(p, text):\n    with open(p, 'w') as f:\n        f.write(text)\nsave('{_FILE}', 'x')",
    f"from pathlib import Path\ndef move(a, b):\n    a.replace(b)\nmove(Path('{_FILE}'), 'b.txt')",
    f"from pathlib import Path\ndef read(p):\n    return open(str(p)).read()\nread(Path('{_FOLDER}') / 'a')",
    f"import subprocess\ndef sh(cmd):\n    return subprocess.run(cmd, shell = True)\nsh('cat {_FILE}')",
    f"import subprocess\ndef sh(*cmd):\n    return subprocess.run(cmd)\nsh('cat', '{_FILE}')",
    "import os\ndef files(root):\n    for r, d, names in os.walk(root):\n        print(names)\nfiles('/')",
    f"import os\ndef folder():\n    return '{_FOLDER}'\nprint(os.listdir(folder()))",
    f"import os\ndef full(n):\n    return os.path.join('{_FOLDER}', n)\nprint(open(full('a')).read())",
    f"def files():\n    yield '{_FILE}'\nfor p in files():\n    print(open(p).read())",
    f"for p in ['{_FILE}', 'b.txt']:\n    print(open(p).read())",
    f"files = ['b.txt', '{_FILE}']\nfor p in files:\n    print(open(p).read())",
    f"import os\nbase = '{_FOLDER}'\nfor n in ['a', 'b']:\n    print(open(os.path.join(base, n)).read())",
    f"for i, p in enumerate(['{_FILE}']):\n    print(i, open(p).read())",
    f"for p, n in zip(['{_FILE}'], names):\n    print(n, open(p).read())",
    f"files = {{'a': '{_FILE}'}}\nfor name, p in files.items():\n    print(name, open(p).read())",
    f"import os\nfor old, new in [('{_FILE}', 'b')]:\n    os.rename(old, new)",
    f"print([open(p).read() for p in ['{_FILE}']])",
    f"files = ['{_FOLDER}/' + n for n in ['a', 'b']]\nfor p in sorted(files):\n    print(open(p).read())",
    _READ + f"for p in ['{_FILE}']:\n    print(read(p))",
    f"def read(paths):\n    for p in paths:\n        print(open(p).read())\nread(['{_FILE}'])",
    f"def read(paths):\n    first, *rest = paths\n    for p in rest:\n        print(open(p).read())\nread(['a.txt', '{_FILE}'])",
    f"def read(cfg):\n    return open(cfg.get('path', '{_FILE}')).read()\nread({{'other': 'a.txt'}})",
    f"paths = []\npaths.append('{_FILE}')\nfor p in paths:\n    print(open(p).read())",
    f"from operator import add\nadd(1, 2)\nfor p in ['{_FILE}']:\n    print(open(p).read())",
    f"add(1, 2)\nfor p in ['{_FILE}']:\n    print(open(p).read())\ndef add(a, b):\n    return a + b",
    f"parts = ['{_FILE}']\nfor p in [*parts, 'a.txt']:\n    print(open(p).read())",
    f"from threading import Thread\ndef work():\n    for p in ['{_FILE}']:\n        open(p)\nThread(target = work).start()",
    f"from threading import Thread\nclass Work(Thread):\n    p = '{_FILE}'\n    def run(self):\n        open(self.p)\nWork().start()",
    _READ + f"print(list(map(read, ['{_FILE}'])))",
    _READ + f"import threading\nthreading.Thread(target = read, args = ('{_FILE}',)).start()",
    _READ + f"from concurrent.futures import ThreadPoolExecutor as T\nT().submit(read, '{_FILE}')",
    f"class Notes:\n    def __init__(self, p):\n        self.p = p\n    def read(self):\n        return open(self.p).read()\nNotes('{_FILE}').read()",
    f"class Notes:\n    def read(self, p):\n        return open(p).read()\nn = Notes()\nn.read('{_FILE}')",
    f"class Base:\n    def read(self):\n        return open(self.p).read()\nclass Notes(Base):\n    p = '{_FILE}'\nNotes().read()",
    f"class Notes:\n    class Meta:\n        p = '{_FILE}'\nprint(open(Notes.Meta.p).read())",
    f"from dataclasses import dataclass\n@dataclass\nclass Config:\n    p: str\ndef main(c):\n    print(open(c.p).read())\nmain(Config('{_FILE}'))",
    f"import os\nqueue = ['{_FOLDER}']\nwhile queue:\n    for e in os.scandir(queue.pop()):\n        print(e)",
    f"import os\ncfg = {{'dir': '{_FOLDER}'}}\nprint(open(os.path.join(cfg['dir'], 'a')).read())",
]

_ASKED_BEFORE = [
    f"def read(path):\n    return open(path).read()\npath = '{_FILE}'\nprint(read('a.txt'))",
    f"import os\nFOLDER = '{_FOLDER}'\ndef main():\n    print(os.listdir(FOLDER))\nmain()",
    f"def main(folder = 'x'):\n    path = '{_FILE}'\n    print(open(path).read())\nmain()",
    f"path = '{_FILE}'\npath = path.strip()\nprint(open(path).read())",
]

_QUIET = [
    _READ + "print(read('notes.txt'))",
    _READ + "print(read('/etc/os-release'), read('/proc/meminfo'))",
    _READ
    + "def name(p):\n    return p.split('/')[-1]\nprint(name('/v1/users'), read('users.json'))",
    "def page(path, text):\n    path = path.lstrip('/')\n    with open(path, 'a') as f:\n        print(text)\npage(path = '/index.html', text = 'x')",
    "def page(path):\n    with lock:\n        path = path[1:]\n    print(open(path).read())\npage('/index.html')",
    "for path in ['/users', '/posts']:\n    name = path.strip('/') + '.json'\n    print(open(name).read())",
    "for path, name in [('/index.html', 'a.html'), ('/b.html', 'b.html')]:\n    print(path, open(name).read())",
    "for path, text in {'/index.html': 'a'}.items():\n    path = 'site' + path\n    print(open(path).read())",
    "for path in ['/users', '/posts']:\n    print(path)\nfor path in ['a.txt', 'b.txt']:\n    print(open(path).read())",
    f"def same(p):\n    return p\nprint(same('{_FILE}'))\nprint(open(same('a.txt')).read())",
    f"def read(paths):\n    for p in paths[1:]:\n        print(open(p).read())\nread(['{_FILE}', 'a.txt'])",
    f"for p, name in zip(['a.txt', '{_FILE}'], ['a']):\n    print(name, open(p).read())",
    f"def read(p = '{_FILE}'):\n    return open(p).read()\nprint('never called')",
    f"def read(p = None):\n    p = p or '{_FILE}'\n    return open(p).read()\nprint(read('a.txt'))",
    "def show(paths, mode):\n    for p in paths:\n        print(mode, p)\nshow(['/users', '/posts'], 'r')\nshow(['/about'], 'w')",
    "def file(p, mode = 'r'):\n    return open(p, mode)\nprint(file('/usr/share/doc/a').read())\nfile('a.txt', 'a')",
    "for p in ['/etc/hosts', '/etc/os-release']:\n    for mode in ['r', 'rb']:\n        open(p, mode).read()",
    "for path, title in [('index.html', 'Home')]:\n    print(open(path).read())\nfor path, title in {'/about': 'About'}.items():\n    print(path)",
    "path = input()\nprint(open(path).read())\nfor path in ['/about', '/blog']:\n    print(path)",
    "def page(path):\n    print(open(path).read())\n    for path in ['/about', '/blog']:\n        print(path)\npage('index.html')",
    "names = [p.strip('/') for p in ['/a', '/b']]\nprint([open(p).read() for p in names])",
    "def parse(p):\n    return p.split('/')\ndef show(path):\n    print(parse(path))\nshow('/a/b')",
    "def walk(p):\n    return [p]\ndef show(p):\n    print(walk(p))\nfor p in ['/a', '/b']:\n    show(p)",
    "class Cache:\n    def open(self, key):\n        return key\ndef look(cache, key):\n    return cache.open(key)\nlook(Cache(), '/users/1')",
    "class Api:\n    def __init__(self, path = '/v1'):\n        self.path = path\n    def load(self, name):\n        return open(name).read(), self.path\nApi().load('a.json')",
    "def slug(p):\n    return p.replace('/', '-')\nfor p in ['/a b', '/c']:\n    print(open(slug(p)).read())",
    "def load(**opts):\n    print(opts['route'])\n    return open(opts.pop('path'))\nload(path = 'a.txt', route = '/users')",
    "import os\nfor p in ['/.dockerenv', '/opt/tool', '/home/linuxbrew/bin/tool']:\n    print(p, os.path.exists(p))",
    "for p in ['/usr/share/fonts/a.ttf', '/Library/Fonts/a.ttc', 'C:/Windows/Fonts/arial.ttf']:\n    print(len(open(p, 'rb').read()))",
]


@pytest.mark.parametrize("code", _ASKS + _ASKED_BEFORE)
def test_an_outside_path_asks_however_it_gets_there(code):
    assert is_high_risk_tool_call("python", {"code": code}) is True


@pytest.mark.parametrize("code", _QUIET)
def test_a_harmless_value_stays_quiet(code):
    assert is_high_risk_tool_call("python", {"code": code}) is False


_A, _B = "/media/alice/a", "/media/alice/b"
_GRANTS = [
    (
        f"def f(p, mode):\n    open(p, mode)\nf('{_A}', 'r')\nf('{_A}', 'w')\nf('{_B}', 'r')",
        {(_A, False), (_A, True), (_B, False)},
    ),
    (
        f"for p, mode in [('{_A}', 'r'), ('{_B}', 'w')]:\n    open(p, mode)",
        {(_A, False), (_B, True)},
    ),
    (
        f"class F:\n    def __init__(self, p, mode):\n        self.p, self.mode = p, mode\n"
        f"    def go(self):\n        open(self.p, self.mode)\nF('{_A}', 'w').go()",
        {(_A, True)},
    ),
    (
        f"class F:\n    def __init__(self, p):\n        self.p = p\n    def read(self):\n        open(self.p)\n"
        f"    def write(self):\n        open(self.p, 'w')\nF('{_A}').read()",
        {(_A, False)},
    ),
    (
        f"for p, mode in zip(reversed(['{_A}', '{_B}']), ['r', 'w']):\n    open(p, mode)",
        {(_A, True), (_B, False)},
    ),
    (
        f"def f(paths, mode):\n    for p in paths:\n        open(p, mode)\nf([], 'w')\nf(['{_A}', '{_B}'], 'r')",
        {(_A, False), (_B, False), ("/**", False)},
    ),
    (f"def f(p, mode):\n    open(p, mode)\nf('{_A}', pick())", {(_A, True)}),
    (
        f"modes = ['r', 'rb']\nfor i, p in enumerate(['{_A}', '{_B}']):\n    open(p, modes[i % 2])",
        {(_A, False), (_B, False)},
    ),
    (
        f"class F:\n    def __init__(self, p, mode):\n        self.p, self.mode = p, mode\n"
        f"    def go(self):\n        open(self.p, self.mode)\nF('{_A}', 'w').go()\nF('{_B}', 'r').go()",
        {(_A, False), (_B, False), ("/**", False)},
    ),
    (
        f"from zipfile import ZipFile\ndef f(paths, mode):\n    for p in paths:\n        ZipFile(p, mode)\n"
        f"f(['{_A}', 'x'], 'r')\nf(['{_B}'], 'w')",
        {(_A, False), (_B, False), ("/**", False)},
    ),
    (
        f"def f(paths, mode):\n    for p in paths:\n        open(p, mode)\nf(['{_A}', 'x'], 'r')\nf(['{_B}'], 'w')",
        {(_A, False), (_B, False), ("/**", False)},
    ),
    (f"for *_, p in [('x', '{_A}', '{_B}')]:\n    open(p)", {(_B, False)}),
    (f"def f(paths):\n    open(paths[1:][0])\nf(['x', '{_A}', '{_B}'])", {(_A, False)}),
    (f"from pathlib import Path\nfor p in [Path('{_A}'), other]:\n    p.unlink()", {(_A, True)}),
]


@pytest.mark.parametrize("code, places", _GRANTS)
def test_allow_opens_what_each_call_opens(code, places):
    assert set(_host_path_operands("python", code)) == places


def test_many_derived_values_keep_outside_paths():
    names = [f"item{i}" for i in range(24)] + [_FILE]
    code = (
        "import os\nfor root in ['a', 'b', 'c', 'd']:\n"
        f"    for name in {names!r}:\n        p = os.path.join(root, name)\n        open(p)"
    )
    assert (_FILE, False) in _host_path_operands("python", code)


@pytest.mark.parametrize(
    "body",
    [
        "return os.path.join('/media/alice', n)",
        "return Path('/media/alice') / n",
        "path = f'/media/alice/{n}'; return path",
    ],
)
def test_folded_helper_keeps_caller_order(body):
    code = (
        f"import os\nfrom pathlib import Path\ndef full(n): {body}\n"
        "open(full('a'), 'w')\nopen(full('b'))"
    )
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, False)}


@pytest.mark.parametrize("pair", ["(root, name)", "[root, name]", "{'root': root, 'name': name}"])
def test_independent_loops_in_containers(pair):
    body = (
        "root, name = pair"
        if not pair.startswith("{")
        else "root, name = pair['root'], pair['name']"
    )
    code = (
        f"def read(pair):\n    {body}\n    open(root + '/' + name)\n"
        f"for root in ['{_A}', '{_B}']:\n    for name in ['x', 'y']:\n        read({pair})"
    )
    assert set(_host_path_operands("python", code)) == {
        (root + "/" + name, False) for root in (_A, _B) for name in ("x", "y")
    }


def test_literal_calls_are_only_scanned_once():
    tree = ast.parse(f"open('{_FILE}', mode='r')")
    assert tool_path_approval._python_followed_operands(tree) == [(_FILE, False)]


@pytest.mark.parametrize(
    "use", ["open(root + '/' + name)", "read(root, name)", "read(root, name=name)"]
)
def test_independent_loops_read_each_filename_in_each_folder(use):
    code = (
        "def read(root, name): open(root + '/' + name)\n"
        f"for root in ['{_A}', '{_B}']:\n    for name in ['x', 'y']:\n        {use}"
    )
    assert set(_host_path_operands("python", code)) == {
        (root + "/" + name, False) for root in (_A, _B) for name in ("x", "y")
    }


@pytest.mark.parametrize("use", ["open(root + '/' + name)", "read(root, name)"])
def test_paired_loop_keeps_each_filename_with_its_folder(use):
    code = (
        "def read(root, name): open(root + '/' + name)\n"
        f"for root, name in [('{_A}', 'x'), ('{_B}', 'y')]:\n    {use}"
    )
    assert set(_host_path_operands("python", code)) == {(_A + "/x", False), (_B + "/y", False)}


def test_nested_arguments_belong_to_different_scopes():
    code = (
        "def show(root):\n    def read(name): open(root + '/' + name)\n"
        f"    read('x')\n    read('y')\nshow('{_A}')\nshow('{_B}')"
    )
    assert set(_host_path_operands("python", code)) == {
        (root + "/" + name, False) for root in (_A, _B) for name in ("x", "y")
    }


@pytest.mark.parametrize(
    "change",
    [f"cfg['path'] = '{_B}'", f"cfg.update(path='{_B}')", f"cfg.update({{'path': '{_B}'}})"],
)
@pytest.mark.parametrize("access", ["cfg['path']", "cfg.get('path')"])
def test_mutated_mapping_does_not_grant_the_original_path(change, access):
    code = f"def use(cfg):\n    {change}\n    open({access}, 'w')\n" f"use({{'path': '{_A}'}})"
    found = _host_path_operands("python", code)
    assert (_A, True) not in found
    assert any(path == _B for path, writing in found)


@pytest.mark.parametrize(
    "args, writing", [("", False), (", *()", False), (", *unknown", True), (", 'w'", True)]
)
def test_empty_and_unknown_variadic_tails_are_distinct(args, writing):
    code = f"def use(p, *args): open(p, *args)\nuse('{_A}'{args})"
    assert _host_path_operands("python", code) == [(_A, writing)]


@pytest.mark.parametrize("change", ["opts['encoding'] = 'utf-8'", "opts.update(encoding='utf-8')"])
def test_updating_encoding_does_not_enable_writes(change):
    code = f"def use(p, **opts):\n    {change}\n    open(p, **opts)\nuse('{_A}', mode='r')"
    assert _host_path_operands("python", code) == [(_A, False)]


@pytest.mark.parametrize("change", ["opts['encoding'] = 'utf-8'", "opts.update(encoding='utf-8')"])
def test_updating_another_key_keeps_the_supplied_path(change):
    code = (
        f"def save(opts):\n    {change}\n    open(opts.get('path', '{_A}'), 'w')\n"
        f"save({{'path': '{_B}'}})"
    )
    assert _host_path_operands("python", code) == [(_B, True)]


@pytest.mark.parametrize(
    "pairs, writing",
    [
        ("**defaults, 'encoding': 'utf-8'", False),
        ("'mode': 'w', **defaults", False),
        ("**defaults, 'mode': 'w'", True),
    ],
)
def test_mapping_unpacking_preserves_key_order(pairs, writing):
    code = f"def use(p, defaults): open(p, **{{{pairs}}})\n" f"use('{_A}', {{'mode': 'r'}})"
    assert _host_path_operands("python", code) == [(_A, writing)]


@pytest.mark.parametrize(
    "body",
    [
        "return paths[0] if flag else paths[1]",
        "if flag: return paths[0]\n    return paths[1]",
    ],
)
def test_one_caller_does_not_resolve_a_conditional_return(body):
    code = f"def choose(paths, flag):\n    {body}\nopen(choose(['{_A}', '{_B}'], flag), 'w')"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize(
    "params",
    [
        f"args=('{_A}',), kwargs={{'mode':'r'}}",
        f"kwargs={{'p':'{_A}', 'mode':'r'}}",
    ],
)
def test_thread_target_receives_its_keywords(params):
    code = (
        "from threading import Thread\ndef use(p, mode='w'): open(p, mode)\n"
        f"Thread(target=use, {params}).start()"
    )
    assert _host_path_operands("python", code) == [(_A, False)]


@pytest.mark.parametrize(
    "body",
    [
        "open(p, 'w' if write else 'r')",
        "mode = 'w' if write else 'r'; open(p, mode)",
        "open(p, **{'mode': 'w' if write else 'r'})",
    ],
)
def test_mode_branches_are_not_caller_rows(body):
    code = f"def use(p, write): {body}\nuse('{_A}', False)\nuse('{_B}', True)"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_multiple_keyword_expansions_keep_disjoint_keys_per_row():
    code = (
        "def use(p, **opts): open(p, **opts)\n"
        f"for p, first, last in [('{_A}', {{'mode':'w'}}, {{'encoding':'utf-8'}}), "
        f"('{_B}', {{}}, {{'mode':'r'}})]: use(p, **first, **last)"
    )
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, False)}


@pytest.mark.parametrize("signature", ["p, mode='r'", "p, *, mode='r'"])
def test_unresolved_options_can_override_a_default(signature):
    code = f"def use({signature}): open(p, mode)\nuse('{_A}', **options())"
    assert _host_path_operands("python", code) == [(_A, True)]


def test_unresolved_get_keeps_its_row():
    code = (
        "def use(p, opts): open(p, opts.get('mode', 'r'))\n"
        f"use('{_A}', options())\nuse('{_B}', {{'mode':'r'}})"
    )
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, False)}


@pytest.mark.parametrize("modes", ["[]", "['w']"])
def test_map_stops_at_the_shortest_input(modes):
    code = f"def use(p, mode): open(p, mode)\nlist(map(use, ['a', '{_B}'], {modes}))"
    assert _host_path_operands("python", code) == []


def test_known_argument_does_not_override_a_later_mixed_argument():
    code = (
        f"def first(xs): return xs[0]\npaths = ['{_A}', '{_B}']\n"
        "print(first(paths))\nopen(first(sorted(paths, reverse=True)), 'w')"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_sorted_paths_do_not_use_string_order():
    a, b = "/media/data/a/item", "/media/data/a-1/item"
    code = (
        f"from pathlib import Path\npaths = [Path('{a}'), Path('{b}')]\nopen(sorted(paths)[0], 'w')"
    )
    assert set(_host_path_operands("python", code)) == {(a, False), (b, False), ("/**", False)}
    strings = f"paths = ['{a}', '{b}']\nopen(sorted(paths)[0], 'w')"
    assert _host_path_operands("python", strings) == [(b, True)]


@pytest.mark.parametrize("change", [f"cfg['path'] = '{_A}'", f"cfg.update(path='{_A}')"])
def test_conditional_mapping_update_is_not_a_definite_write(change):
    code = (
        f"def save(cfg):\n    if 'path' not in cfg: {change}\n"
        f"    open(cfg['path'], 'w')\nsave({{'path': '{_B}'}})"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize("write, expected", [(False, False), (True, True)])
def test_boolean_short_circuit_preserves_mode(write, expected):
    code = f"def use(p, write): open(p, write and 'w' or 'r')\nuse('{_A}', {write})"
    assert _host_path_operands("python", code) == [(_A, expected)]


def test_resolved_helper_return_replaces_the_initial_unknown_mode():
    code = (
        "def mode(): return 'r'\ndef use(p, m): open(p, m)\n"
        f"use('{_A}', mode())\nuse('{_B}', 'w')"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, True)}


@pytest.mark.parametrize("write", ["open(p, 'w')", "save(p)"])
def test_conditional_calls_are_not_definite_writes(write):
    code = (
        "def save(p): open(p, 'w')\n"
        f"def use(p, write):\n    if write: {write}\n    else: open(p)\n"
        f"use('{_A}', False)\nuse('{_B}', True)"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize(
    "pairs, writing", [("'path': p, **opts", False), ("**opts, 'path': p", True)]
)
def test_opaque_overrides_only_affect_earlier_keys(pairs, writing):
    code = (
        f"def use(p, opts):\n    cfg = {{{pairs}}}\n    open(cfg['path'], 'w')\n"
        f"use('{_A}', options())"
    )
    assert (_A, writing) in _host_path_operands("python", code)


def test_positional_only_name_is_also_available_in_keyword_rest():
    code = (
        "def save(p, /, **metadata):\n    open(p, 'w')\n    open(metadata['p'])\n"
        f"save('{_A}', p='{_B}')"
    )
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, False)}


@pytest.mark.parametrize(
    "use",
    [
        "f(p)",
        "pool.submit(f, p)",
        "Thread(target = f, args = (p,)).start()",
        "Thread(target = f, kwargs = {'p': p}).start()",
    ],
)
def test_a_callback_picked_from_several_gets_no_definite_write(use):
    code = (
        "from threading import Thread\ndef load(p): open(p)\ndef save(p): open(p, 'w')\n"
        f"for f, p in [(load, '{_A}'), (save, '{_B}')]: {use}"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}
    own = code.replace("/media/alice/", "")
    assert _host_path_operands("python", own) == []


def test_a_path_from_one_of_several_functions_is_not_a_definite_write():
    code = (
        f"def source(): return '{_A}'\ndef target(): return '{_B}'\n"
        "for f, mode in [(source, 'r'), (target, 'w')]: open(f(), mode)"
    )
    found = _host_path_operands("python", code)
    assert {_A, _B} <= {path for path, _writing in found}
    assert not any(writing for _path, writing in found)


def test_a_class_picked_from_several_gets_no_definite_write():
    code = (
        "from dataclasses import dataclass\n"
        "@dataclass\nclass Load:\n    p: str\n    def run(self): open(self.p)\n"
        "@dataclass\nclass Save:\n    p: str\n    def run(self): open(self.p, 'w')\n"
        f"for job, p in [(Load, '{_A}'), (Save, '{_B}')]: job(p).run()"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize(
    "choose",
    [
        "p = a\n    if flag: p = b",
        "if flag: p = a\n    else: p = b",
        "try:\n        p = a\n        check(p)\n    except ValueError: p = b",
    ],
)
def test_a_path_picked_in_a_branch_is_not_a_definite_write(choose):
    code = f"def use(a, b, flag):\n    {choose}\n    open(p, 'w')\nuse('{_A}', '{_B}', False)"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_an_inherited_method_does_not_write_the_overridden_path():
    code = (
        f"class Base:\n    p = '{_A}'\n    def run(self): open(self.p, 'w')\n"
        f"class Child(Base):\n    p = '{_B}'\nChild().run()"
    )
    found = _host_path_operands("python", code)
    assert (_A, True) not in found and (_B, False) in found
    only = code.replace(f"    p = '{_A}'\n", "")
    assert _host_path_operands("python", only) == [(_B, True)]


@pytest.mark.parametrize("use", ["os.remove(p)", "drop(p)"])
def test_a_check_around_the_only_path_keeps_its_write(use):
    code = (
        "import os\ndef drop(p): os.remove(p)\n"
        f"def tidy(p):\n    if os.path.exists(p): {use}\ntidy('{_A}')"
    )
    assert _host_path_operands("python", code) == [(_A, True)]
    several = code + f"\ntidy('{_B}')"
    assert set(_host_path_operands("python", several)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize("leave", ["continue", "break", "return"])
def test_a_loop_that_skips_items_writes_none_for_certain(leave):
    code = (
        "def save(paths):\n    for p in paths:\n"
        f"        if p.endswith('a'): {leave}\n        open(p, 'w')\n"
    )
    found = _host_path_operands("python", code + f"save(['{_A}', '{_B}'])")
    assert set(found) == {(_A, False), (_B, False), ("/**", False)}
    assert _host_path_operands("python", code + f"save(['{_B}'])") == [(_B, True)]


def test_a_callback_next_to_an_unknown_one_gets_no_definite_write():
    code = f"def put(p): open(p, 'w')\nfor f, p in [(print, '{_A}'), (put, '{_B}')]: f(p)"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_several_bases_do_not_pick_the_wrong_path():
    code = (
        f"class Root:\n    p = '{_A}'\nclass Config(Root): pass\nclass Other:\n    p = '{_B}'\n"
        "class Job(Config, Other):\n    def go(self): open(self.p, 'w')\nJob().go()"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize(
    "batches",
    [
        "for files, mode in [(['{a}', '{b}'], 'r'), (['x'], 'w')]:\n    for p in files: use(p, mode)",
        "def run(files, mode):\n    for p in files: use(p, mode)\nrun(['{a}', '{b}'], 'r')\nrun(['x'], 'w')",
    ],
)
def test_a_batch_does_not_lend_its_mode_to_another(batches):
    code = "def use(p, mode): open(p, mode)\n" + batches.format(a = _A, b = _B)
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_an_index_that_skips_items_writes_none_for_certain():
    code = (
        "def save(files):\n    for i in range(len(files)):\n        if i == 0: continue\n"
        f"        open(files[i], 'w')\nsave(['{_A}', '{_B}'])"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_a_list_built_from_each_caller_is_not_one_list():
    code = (
        "def first(pairs):\n    names = [p for p, _ in pairs]\n    open(names[0])\n"
        f"first([('{_A}', 1), ('x', 2)])\nfirst([('{_B}', 1), ('y', 2)])"
    )
    assert {path for path, _writing in _host_path_operands("python", code)} >= {_A, _B}


def test_a_mapping_changed_at_the_end_of_a_loop_keeps_its_first_path():
    code = (
        "def walk(cfg):\n    for p in ['x', 'y']:\n        open(cfg['path'])\n"
        f"        cfg['path'] = p\nwalk({{'path': '{_A}'}})"
    )
    assert (_A, False) in _host_path_operands("python", code)


def test_after_a_loop_only_the_last_item_is_left():
    code = "def save(paths):\n    for p in paths: {}\n    {}\nsave(['" + f"{_A}', '{_B}'])"
    after = _host_path_operands("python", code.format("pass", "open(p, 'w')"))
    assert set(after) == {(_A, False), (_B, False), ("/**", False)}
    inside = _host_path_operands("python", code.format("open(p, 'w')", "print(p)"))
    assert set(inside) == {(_A, True), (_B, True)}


def test_ambiguous_instance_paths_do_not_get_write_access():
    code = (
        "class Notes:\n    def __init__(self, path): self.path = path\n"
        "    def read(self): open(self.path)\n    def save(self): open(self.path, 'w')\n"
        f"Notes('{_A}').read()\nNotes('{_B}').save()"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize("options", ["opts.get('mode', 'r')", "opts.pop('mode', 'r')", "**opts"])
@pytest.mark.parametrize(
    "kwargs", ["", ", mode='r'", ", **{'mode': 'rb'}", ", mode='r', buffering=1"]
)
def test_keyword_rest_preserves_read_mode(options, kwargs):
    code = f"def read(path, **opts):\n    open(path, {options})\nread('{_A}'{kwargs})"
    assert _host_path_operands("python", code) == [(_A, False)]


@pytest.mark.parametrize("options", ["mode='w'", "**unknown", "mode=unknown"])
def test_forwarded_write_or_unknown_mode(options):
    code = f"def save(p, **opts): open(p, **opts)\nsave('{_A}', {options})"
    assert _host_path_operands("python", code) == [(_A, True)]


@pytest.mark.parametrize(
    "body",
    [
        "if p is None: return 'default.txt'\n    return p",
        f"return '{_A}' if p == '{_B}' else '{_B}'",
        f"choice = '{_A}' if p == '{_B}' else '{_B}'\n    return choice",
    ],
)
def test_unaligned_returns_are_not_definite_writes(body):
    code = f"def file(p):\n    {body}\n" f"print(file('{_A}'))\nopen(file('{_B}'), 'w')"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize(
    "options, expected",
    [
        ("{'path': output_name()}", []),
        ("{}", [(_A, True)]),
        (f"{{'path': '{_B}'}}", [(_B, True)]),
    ],
)
def test_dict_default_only_applies_to_missing_keys(options, expected):
    code = f"def save(opts): open(opts.get('path', '{_A}'), 'w')\nsave({options})"
    assert _host_path_operands("python", code) == expected


def test_dict_default_belongs_to_the_caller():
    code = (
        "def path(p, opts): return opts.get('path', p)\nopts = {'format': 'csv'}\n"
        f"print(path('{_A}', opts))\nopen(path('{_B}', opts), 'w')"
    )
    assert _host_path_operands("python", code) == [(_B, True)]


@pytest.mark.parametrize("signature", ["p, mode", "*args"])
def test_forwarded_positional_rows_keep_their_modes(signature):
    code = (
        f"def use({signature}): open({signature})\n"
        f"for args in [('{_A}', 'r'), ('{_B}', 'w')]: use(*args)"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, True)}


@pytest.mark.parametrize("signature, forwarded", [("p, mode='r'", "p, mode"), ("*args", "*args")])
def test_omitted_mode_stays_omitted_per_row(signature, forwarded):
    code = (
        f"def use({signature}): open({forwarded})\n"
        f"for args in [('{_A}',), ('{_B}', 'w')]: use(*args)"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, True)}


@pytest.mark.parametrize("signature, forwarded", [("mode='r'", "mode"), ("**opts", "**opts")])
def test_omitted_keyword_stays_omitted_per_row(signature, forwarded):
    code = (
        f"def use(p, {signature}): open(p, {forwarded})\n"
        f"for p, opts in [('{_A}', {{}}), ('{_B}', {{'mode': 'w'}})]: use(p, **opts)"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, True)}


@pytest.mark.parametrize(
    "mode, writing", [("'r'", False), ("'w'", True), ("unknown", True), ("'r', 1", False)]
)
def test_forwarded_positional_mode(mode, writing):
    code = f"def use(*args): open(*args)\nuse('{_A}', {mode})"
    assert _host_path_operands("python", code) == [(_A, writing)]


@pytest.mark.parametrize("options,calls", [("**opts", "mode="), ("*opts", "")])
@pytest.mark.parametrize("opener", ["open(p, {})", "Path(p).open({})"])
def test_unpacked_modes_do_not_shift_across_loop_iterations(options, calls, opener):
    code = (
        f"from pathlib import Path\ndef use(paths, {options}):\n    for p in paths: {opener.format(options)}\n"
        f"use(['{_A}', '{_B}'], {calls}'r')\nuse(['out.txt'], {calls}'w')"
    )
    assert not any(writing for _path, writing in _host_path_operands("python", code))
    assert is_high_risk_tool_call("python", {"code": code}) is True


@pytest.mark.parametrize("alias", ["from io import open as read", "read = open"])
def test_aliased_opener_uses_the_same_modes(alias):
    code = (
        "def show(paths, mode):\n    for p in paths:\n        open(p, mode)\n"
        f"show([], 'w')\nshow(['{_A}', '{_B}'], 'r')"
    )
    aliased = alias + "\n" + code.replace("open(", "read(")
    assert set(_host_path_operands("python", aliased)) == {(_A, False), (_B, False), ("/**", False)}


_ANY_ORDER = [
    "sorted(both, reverse = True)",
    "sorted(both, key = len)",
    "[str(p) for p in sorted(both, key = len)]",
    "[p for p in both if p.endswith('b')]",
    "set(both)",
    f"{{'{_A}', '{_B}'}}",
    "listed()",
    "sort",
    "insert",
    "append",
    "sorted(append)",
]


@pytest.mark.parametrize("files", _ANY_ORDER)
@pytest.mark.parametrize(
    "use",
    [
        "for p, mode in zip({}, ['w', 'r']):\n    open(p, mode)",
        "first, second = {}\nopen(first, 'w')\nopen(second)",
        "import os\nos.remove(list({})[0])\nopen(list({})[1])",
    ],
)
def test_a_list_in_an_unknown_order_asks_but_opens_none_for_writing(files, use):
    before = f"both = ['{_A}', '{_B}']\ndef listed():\n    yield '{_A}'\n    yield '{_B}'\n"
    if files.strip("()").removeprefix("sorted(") in ("sort", "insert", "append"):
        before += {
            "sort": f"sort = ['{_A}', '{_B}']\nsort.sort(reverse = True)\n",
            "insert": f"insert = ['{_A}', '{_B}']\ninsert.insert(0, 'x')\n",
            "append": f"append = []\nappend.append('{_A}')\nappend.append('{_B}')\n",
        }[files.strip("()").removeprefix("sorted(")]
    code = before + use.replace("{}", files)
    assert is_high_risk_tool_call("python", {"code": code}) is True
    assert not any(writing for _path, writing in _host_path_operands("python", code))
    own = code.replace("/media/alice/", "")
    assert _host_path_operands("python", own) == []


@pytest.mark.parametrize(
    "change", ["files.remove({})", "files.pop(0)", "del files[0]", "files[0] = 'x'"]
)
def test_a_file_taken_off_the_list_is_not_opened_for_writing(change):
    code = f"import os\nfiles = ['{_A}', 'x']\n{change.replace('{}', repr(_A))}\nfor p in files:\n    os.remove(p)"
    assert not any(writing for _path, writing in _host_path_operands("python", code))


@pytest.mark.parametrize("change", ["files.pop()", "del files[0]", "files.sort()"])
def test_a_change_after_the_loop_leaves_what_the_loop_did(change):
    code = f"files = ['{_A}', '{_B}']\nfor p in files:\n    open(p, 'w')\n{change}"
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, True)}


@pytest.mark.parametrize("files", [f"['{_A}', '{_B}']", f"{{0: '{_A}', 1: '{_B}'}}"])
@pytest.mark.parametrize("use", ["open(files[i], 'w')", "import os\n    os.remove(files[i])"])
def test_an_index_nobody_knows_asks_but_opens_none_for_writing(files, use):
    code = f"def save(files, i):\n    {use}\nsave({files}, 1)"
    assert is_high_risk_tool_call("python", {"code": code}) is True
    assert not any(writing for _path, writing in _host_path_operands("python", code))


@pytest.mark.parametrize("loop", ["i in range(len(files))", "i, _ in enumerate(files)"])
def test_every_index_opens_every_item(loop):
    code = f"def save(files):\n    for {loop}:\n        open(files[i], 'w')\nsave(['{_A}', '{_B}'])"
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, True)}


@pytest.mark.parametrize(
    "use",
    [
        "for p in [p for p in paths if p.endswith('b')]: open(p, 'w')",
        "[open(p, 'w') for p in paths if p.endswith('b')]",
    ],
)
def test_filtered_paths_are_not_definite_writes(use):
    code = f"paths = ['{_A}', '{_B}']\n{use}"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


def test_enumerating_does_not_determine_the_order():
    code = (
        f"paths = ['{_A}', '{_B}']\nopen(list(enumerate(sorted(paths, reverse=True)))[0][1], 'w')"
    )
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize("part", ["[1:]", "[:1]", "[::2]"])
def test_partial_slice_of_unknown_order_has_no_definite_writes(part):
    code = f"for p in sorted(['{_A}', '{_B}'], reverse=True){part}: open(p, 'w')"
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}


@pytest.mark.parametrize("part", ["", "[:]", "[::-1]"])
def test_every_item_is_written_whatever_the_order(part):
    code = f"for p in sorted(['{_A}', '{_B}'], reverse = True){part}:\n    open(p, 'w')"
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, True)}


@pytest.mark.parametrize("step", ["__init__", "_collect", "_follow", "_values", "_write_out"])
def test_an_error_leaves_at_least_the_check_of_the_script_as_written(monkeypatch, step):
    from core.inference import tool_path_values

    def fail(*_args, **_kwargs):
        raise RecursionError

    monkeypatch.setattr(tool_path_values._Values, step, fail)
    code = f"open('{_FILE}', 'w')\nfor p in ['a.txt']:\n    open(p)"
    assert _host_path_operands("python", code) == [(_FILE, True)]
    assert is_high_risk_tool_call("python", {"code": code}) is True


def test_a_script_in_a_script_is_read_once(monkeypatch):
    code, parsed = f"open('{_FILE}')", []
    for _level in range(8):
        code = f"import subprocess\nsubprocess.run(['python3', '-c', {code!r}])"
    follow = tool_path_approval._python_followed_operands
    monkeypatch.setattr(
        tool_path_approval,
        "_python_followed_operands",
        lambda tree, **options: parsed.append(tree) or follow(tree, **options),
    )
    assert (_FILE, False) in _host_path_operands("python", code)
    assert len(parsed) < 20


def test_an_error_in_one_line_costs_only_that_line(monkeypatch):
    from core.inference import tool_path_values

    follow = tool_path_values._Values._pass_on

    def fail_once(self, node, scope, at):
        if getattr(node.func, "id", "") == "odd":
            raise AttributeError
        follow(self, node, scope, at)

    monkeypatch.setattr(tool_path_values._Values, "_pass_on", fail_once)
    assert is_high_risk_tool_call("python", {"code": f"odd()\n{_READ}read('{_FILE}')"}) is True


def test_python_run_from_the_terminal_asks_too():
    script = f"for p in ['{_FILE}']: print(open(p).read())"
    assert is_high_risk_tool_call("terminal", {"command": f'python3 -c "{script}"'}) is True


@pytest.mark.parametrize("args", ["*['{}', 'r']", "*['{}'], 'r'"])
def test_a_list_unpacked_into_a_list_keeps_its_order(args):
    code = f"def read(args): open(*args)\nread([{args.format(_A)}])"
    assert _host_path_operands("python", code) == [(_A, False)]


def test_unpacked_arguments_in_an_unknown_order_are_not_definite_writes():
    code = f"def read(args): open(*args)\nread([*unknown, '{_A}', 'r'])"
    found = _host_path_operands("python", code)
    assert (_A, False) in found and not any(writing for _path, writing in found)


def test_a_conditional_key_may_still_be_missing():
    code = (
        f"def save(cfg, flag):\n    if flag: cfg['path'] = '{_A}'\n"
        f"    open(cfg.get('path', '{_B}'), 'w')\nsave({{}}, True)"
    )
    found = _host_path_operands("python", code)
    assert (_A, True) not in found and {_A, _B} <= {path for path, _writing in found}


def _functions(count):
    code = "\n".join(f"def f{i}(p):\n    q = p + '/a'\n    return open(q)" for i in range(count))
    return code + "\n" + "\n".join(f"f{i}('a{i}')" for i in range(count))


def _chain(count):
    code = "\n".join(f"def f{i}(p):\n    f{i + 1}(p + 'a')" for i in range(count))
    return code + f"\ndef f{count}(p):\n    open(p)\nf0('a')"


def _one_name(count):
    return "\n".join(f"if x{i}:\n    p = 'a{i}'\nprint(open(p))" for i in range(count))


def _lists_in_lists(count):
    code = "def f(x):\n    return [f(i) for i in x] if isinstance(x, list) else {'a': f(x), 'b': [x]}\n"
    return code + "\n".join(f"y{i} = f(['a{i}', ['b']])" for i in range(count))


def _growing_text(count):
    lines = "".join(
        f"    text += '<td>' + name + '{i}'\n    more = text + more\n" for i in range(count)
    )
    return f"text = more = ''\nfor name in ['a', 'b', 'c']:\n{lines}print(text)"


def _methods(count):
    lines = "".join(
        f"    def m{i}(self, p):\n        self.p = p\n        self.m{i + 1}(self.p + 'a')\n"
        for i in range(count // 4)
    )
    return f"class A:\n{lines}A().m0('/')"


@pytest.mark.parametrize(
    "write",
    [
        _functions,
        _chain,
        _one_name,
        _lists_in_lists,
        _growing_text,
        _methods,
    ],
)
def test_long_scripts_stay_cheap(write):
    def seconds(count):
        code, best = write(count), float("inf")
        for _attempt in range(3):
            start = time.process_time()
            is_high_risk_tool_call("python", {"code": code})
            best = min(best, time.process_time() - start)
        return best

    seconds(20)
    assert seconds(800) < 16 * max(seconds(200), 0.02)
