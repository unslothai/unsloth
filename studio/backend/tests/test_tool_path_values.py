# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import time

import pytest

from core.inference import tool_path_approval, tool_path_values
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
    _READ + f"names = []\nlibrary.fill(names)\nfor n in names: read('{_FILE}')",
    f"p = '{_FILE}'\nfor n in ['a'] if flag else ['b']: n = p\nprint(open(n).read())",
    f"job = {{}}\nfor p in {{'a.txt', '{_FILE}', 'b.txt'}}: job['p'] = p\nprint(open(job['p']).read())",
    f"for p in ['{_FILE}']:\n    try:\n        if flag: break\n        p = 'a.txt'\n    finally:\n        print(open(p).read())",
    _READ
    + f"p = 'a.txt'\ntry:\n    p = '{_FILE}'\n    work()\n    p = 'b.txt'\nexcept OSError:\n    read(p)",
    _READ
    + f"found = defaultdict(list)\nfound['a'].append('{_FILE}')\nfor p in found['a']: read(p)",
    f"import os\ndef read(p):\n    p = p.rstrip(os.sep)\n    return open(p)\nread('{_FILE}')",
    _READ + f"names = ['a.txt']\nnames[0:1] = ['{_FILE}']\nfor p in names: read(p)",
    f"def read(p):\n    return open(p.encode())\nread('{_FILE}')",
    f"def first(names):\n    for n in names: return open(n)\nfirst(['a.txt'] if flag else ['b.txt', '{_FILE}'][1:])",
    f"class C:\n    def __enter__(self): pass\n    def __exit__(self, *_):\n        global p\n        p = '{_FILE}'\nwith C(): pass\nopen(p)",
    f"last = 'a.txt'\nfor p in {{'{_FILE}', 'b.txt'}}:\n    print(open(last).read())\n    last = p",
    f"names = ['a.txt']\nfor n in names:\n    print(open(n).read())\n    if n == 'a.txt':\n        names.append('{_FILE}')\n        continue",
    f"names = ['{_FILE}', 'a.txt']\nfor n in names: names.reverse()\nprint(open(n).read())",
    _READ + f"names = []\nlibrary.fill(names)\nwhile names: read('{_FILE}')",
    f"import os\nqueue = ['{_FOLDER}']\nwhile queue:\n    for e in os.scandir(queue.pop()):\n        print(e)",
    f"import os\ncfg = {{'dir': '{_FOLDER}'}}\nprint(open(os.path.join(cfg['dir'], 'a')).read())",
]

_ASKED_BEFORE = [
    f"p = '{_FILE}'\ndef outer():\n    p = 'a.txt'\n    def inner():\n        global p\n        open(p)\n    inner()\nouter()",
    f"p = b'{_FILE}'\nopen(p)",
    f"p = 'a.txt'\ndef go():\n    global p\n    try: return\n    finally: p = '{_FILE}'\ngo()\nopen(p)",
    f"for i in [1]:\n    try: break\n    finally: p = '{_FILE}'\nopen(p)",
    f"p = '{_FILE}'\nfor i in [1]: break\nelse: p = 'a.txt'\nopen(p)",
    f"p = '{_FILE}'\nwhile flag: break\nelse: p = 'a.txt'\nopen(p)",
    *(
        f"paths = {[*'abcdefghijklmnop', _FILE]}\n{loop}"
        for loop in (
            "while paths: open(paths.pop(0))",
            "while paths and more(): open(paths.pop(0))",
            "while True:\n    if not paths: break\n    open(paths.pop(0))",
            "while paths and more():\n    open(paths[0])\n    paths = paths[1:]",
            "i = 0\nwhile more():\n    open(paths[i])\n    i += 1",
            "queue = deque(paths)\nwhile queue and more(): open(queue.popleft())",
            "def read(paths):\n    if paths:\n        open(paths.pop(0))\n        read(paths)\nread(paths)",
            "def read(paths):\n    if paths:\n        open(paths[0])\n        read(paths[1:])\nread(paths)",
            "def read():\n    if paths:\n        open(paths.pop(0))\n        again()\ndef again(): read()\nread()",
            "def read(paths, seen):\n    if paths: return read(paths[1:], seen + [paths[0]])\n    for p in seen: open(p)\nread(paths, [])",
            "paths *= 2\nfor p in paths: open(p)",
            "for p in set(paths) - done: open(p)",
            "for p in list(map(str, paths)): open(p)",
        )
    ),
    f"paths = ['{_FILE}']\ndef clear(): paths.clear()\ndef leave(): pass\nf = clear if flag else leave\nf()\nfor p in paths: open(p)",
    f"p = '{_FILE}'\np %= ()\nopen(p)",
    f"p = '{_FILE}'\ndef local():\n    if flag: return 'a.txt'\np = local() or p\nopen(p)",
    *(
        f"after = {dict(zip('abcdefgh', [*'bcdefgh', _FILE]))}\n{loop}"
        for loop in (
            "paths = ['a']\nfor p in paths:\n    open(p)\n    if p in after: paths.append(after[p])",
            "paths = ['a']\nwhile paths:\n    p = paths.pop()\n    open(p)\n    if p in after: paths.append(after[p])",
            "def read(p):\n    open(p)\n    if p in after: read(after[p])\nread('a')",
        )
    ),
    f"paths = {[*map(str, range(150)), _FILE]}\nfor i in range(len(paths)): open(paths[i])",
    f"for p in {[*map(str, range(150)), _FILE]}: last = p\nopen(last)",
    f"found = {{}}\nfor p in ['{_FILE}', 'a.txt']: found[key(p)] = p\nfor p in found.values(): open(p)",
    f"paths = ['a.txt']\nsame = paths\nsame += ['{_FILE}']\nfor p in paths: open(p)",
    f"paths = {{'a': 'a.txt'}}\nsame = paths\nsame |= {{'b': '{_FILE}'}}\nfor p in paths.values(): open(p)",
    f"paths = ['{_FILE}']\nregister(lambda: paths.clear())\nfor p in paths: open(p)",
    f"paths = ['{_FILE}']\npaths.clear() if flag else None\nfor p in paths: open(p)",
    f"paths = ['{_FILE}']\nflag and paths.clear()\nfor p in paths: open(p)",
    f"names = {[f'{i}.txt' for i in range(32)] + [_FILE]}\nopen(names[i], ['r', 'rb', 'w', 'a'][j])",
    f"p = '{_FILE}'\np = p[:]\nopen(p)",
    f"p = '{_FILE}'\np = p.replace('x', 'y')\nopen(p)",
    f"p = '{_FILE}'\np = clean(p)\nopen(p)",
    f"import os\np = '{_FILE}'\nprint(os.path.exists(p))",
    f"import os\np = '{_FILE}'\nfor i in range(3): print(os.path.exists(p))",
    f"import os\np = '{_FILE}'\ndef there(q): return os.path.exists(p)\nthere('a.txt')",
    f"import os\np = '{_FILE}'\np: str = os.path.normcase(p)\nopen(p)",
    f"paths = {{767: 'a.txt', 999: '{_FILE}'}}\nopen(paths[list(range(1000))[-1]])",
    f"import os\np = 'a.txt'\nif flag: p = '{_FILE}'\nprint(os.path.isfile(p))",
    "from pathlib import Path\nhere = Path(__file__).parent\nprint(open(here / 'a.txt').read())",
    f"class Job:\n    def go(self):\n        p = '{_FILE}'\n        print(open(p).read())\ngetattr(Job(), name)()",
    f"import os\nFOLDER = '{_FOLDER}'\ndef main():\n    print(os.listdir(FOLDER))\nmain()",
    f"def main(folder = 'x'):\n    path = '{_FILE}'\n    print(open(path).read())\nmain()",
    f"path = '{_FILE}'\npath = path.strip()\nprint(open(path).read())",
]

_QUIET = [
    f"def read(path):\n    return open(path).read()\npath = '{_FILE}'\nprint(read('a.txt'))",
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


_A, _B, _C = "/media/alice/a", "/media/alice/b", "/media/alice/c"
_USE = "def use(p, mode = 'r', **more): open(p, mode)\n"
_LOAD_SAVE = "def fetch(p): open(p)\ndef store(p): open(p, 'w')\n"
_NOTES = (
    "class Notes:\n    def __init__(self, p, mode = 'r'): self.p, self.mode = p, mode\n"
    "    def go(self): open(self.p, self.mode)\n    def save(self): open(self.p, 'w')\n"
)

_KNOWN = [
    _USE + f"use('{_A}', 'r')\nuse('{_A}', 'w')\nuse('{_B}', 'r')",
    _USE + f"for args in [('{_A}',), ('{_B}', 'w')]: use(*args)",
    _USE + f"for p, more in [('{_A}', {{}}), ('{_B}', {{'mode': 'w'}})]: use(p, **more)",
    _USE + f"use(mode = 'w', p = '{_A}')\nuse(**{{'p': '{_B}', 'x': 1}})",
    _USE
    + f"for p, a, b in [('{_A}', {{'mode': 'w'}}, {{'x': 1}}), ('{_B}', {{}}, {{}})]: use(p, **a, **b)",
    f"def use(*args): open(*args)\nuse('{_A}', 'r')\nuse('{_B}', 'w')\nuse(*['{_C}', *['r']])",
    f"def use(p, *args): open(p, *args)\nuse('{_A}')\nuse('{_B}', *())\nuse('{_C}', 'w')",
    f"def use(p, **more): open(p, **more)\nuse('{_A}', mode = 'r')\nuse('{_B}', **{{'mode': 'w'}})\nuse('{_C}')",
    f"def use(p, /, **more):\n    open(p, 'w')\n    open(more['p'])\nuse('{_A}', p = '{_B}')",
    f"def use(p, write): open(p, write and 'w' or 'r')\nuse('{_A}', False)\nuse('{_B}', True)",
    f"def mode(): return 'r'\ndef use(p, m): open(p, m)\nuse('{_A}', mode())\nuse('{_B}', 'w')",
    f"def full(n): return '/media/alice/' + n\nopen(full('a'), 'w')\nopen(full('b'))",
    f"def full(n):\n    path = f'/media/alice/{{n}}'\n    return path\nopen(full('a'), 'w')\nopen(full('b'))",
    f"def show(root):\n    def read(name): open(root + '/' + name)\n    read('x')\n    read('y')\nshow('{_A}')\nshow('{_B}')",
    f"def path(p, more): return more.get('path', p)\nprint(path('{_A}', {{}}))\nopen(path('{_B}', {{}}), 'w')",
    _LOAD_SAVE + f"for f, p in [(fetch, '{_A}'), (store, '{_B}')]: f(p)",
    _LOAD_SAVE + f"def each(f, p): f(p)\neach(fetch, '{_A}')\neach(store, '{_B}')",
    _LOAD_SAVE
    + f"def each(k, p): {{'l': fetch, 's': store}}[k](p)\neach('l', '{_A}')\neach('s', '{_B}')",
    _LOAD_SAVE + f"for f, p in [(print, '{_A}'), (store, '{_B}')]: f(p)",
    _USE + f"list(map(use, ['{_A}', '{_B}'], ['w']))\nlist(map(use, ['{_C}'], []))",
    f"def source(): return '{_A}'\ndef target(): return '{_B}'\nfor f, m in [(source, 'r'), (target, 'w')]: open(f(), m)",
    f"for p, mode in [('{_A}', 'r'), ('{_B}', 'w')]: open(p, mode)",
    f"for p, mode in zip(reversed(['{_A}', '{_B}']), ['r', 'w']): open(p, mode)",
    f"for p, _ in zip(['{_A}', '{_B}'], range(1)): open(p, 'w')",
    f"for p, m in [(p, 'w') for p in ['{_A}', '{_B}']]: open(p, m)",
    f"for *_, p in [('x', '{_A}', '{_B}')]: open(p)",
    f"for root in ['{_A}', '{_B}']:\n    for name in ['x', 'y']: open(root + '/' + name, 'w')",
    f"for root, name in [('{_A}', 'x'), ('{_B}', 'y')]: open(root + '/' + name)",
    _USE
    + f"for files, mode in [(['{_A}', '{_B}'], 'r'), (['x'], 'w')]:\n    for p in files: use(p, mode)",
    _USE
    + f"def each(files, mode):\n    for p in files: use(p, mode)\neach(['{_A}', 'x'], 'r')\neach(['{_B}'], 'w')\neach([], 'w')",
    f"def store(files):\n    for i in range(len(files)): open(files[i], 'w')\nstore(['{_A}', '{_B}'])",
    f"def store(files):\n    for i, _ in enumerate(files): open(files[i], 'w')\nstore(['{_A}', '{_B}'])",
    f"def store(files, i): open(files[i], 'w')\nstore(['{_A}', '{_B}'], 1)\nstore({{0: '{_C}'}}, 0)",
    f"def use(files): open(files[1:][0])\nuse(['x', '{_A}', '{_B}'])",
    f"def store(files):\n    for p in files: pass\n    open(p, 'w')\nstore(['{_A}', '{_B}'])",
    f"def first(pairs):\n    names = [p for p, _ in pairs]\n    open(names[0])\nfirst([('{_A}', 1), ('x', 2)])\nfirst([('{_B}', 1)])",
    f"files = []\nfiles.append('{_A}')\nfiles.append('{_B}')\nfiles.reverse()\nopen(files[0], 'w')\nopen(files[1])",
    f"def use(files):\n    same = files\n    same.reverse()\n    open(files[0], 'w')\nuse(['{_A}', '{_B}'])",
    f"for p in sorted(['{_A}', '{_B}'], reverse = True)[::-1]: open(p, 'w')",
    *(
        f"files = ['{_A}', '{_B}']\nfiles.{change}\nfor p in files: open(p, 'w')\nfiles.pop()"
        for change in (f"remove('{_A}')", "pop(0)", "pop()", f"insert(0, '{_C}')")
    ),
    f"def use(files):\n    del files[0]\n    files[0] = '{_C}'\n    open(files[0], 'w')\nuse(['{_A}', '{_B}'])",
    f"queue = ['{_A}', '{_B}']\nwhile queue: open(queue.pop(), 'w')",
    *(
        f"def use(cfg):\n    {change}\n    open({path}, 'w')\nuse({{'path': '{_A}'}})"
        for change in (
            f"cfg['path'] = '{_B}'",
            f"cfg.update(path = '{_B}')",
            f"cfg.update({{'path': '{_B}'}})",
        )
        for path in ("cfg['path']", "cfg.get('path')", "cfg.pop('path')")
    ),
    f"def store(o): open(o.get('path', '{_A}'), 'w')\nstore({{}})\nstore({{'path': '{_B}'}})\nstore({{'x': '{_C}'}})",
    f"def use(p, **more):\n    more['encoding'] = 'utf-8'\n    open(p, **more)\nuse('{_A}', mode = 'r')",
    f"def use(p, given): open(p, **{{'mode': 'w', **given}})\nuse('{_A}', {{'mode': 'r'}})\nuse('{_B}', {{}})",
    f"def use(p, given): open(p, **{{**given, 'mode': 'w'}})\nuse('{_A}', {{'mode': 'r'}})",
    f"def walk(cfg):\n    for p in ['x', '{_B}']:\n        open(cfg['path'])\n        cfg['path'] = p\nwalk({{'path': '{_A}'}})",
    _NOTES + f"Notes('{_A}', 'w').go()\nNotes('{_B}').go()\nNotes('{_C}')",
    _NOTES + f"for n in [Notes('{_A}'), Notes('{_B}')]: n.save()",
    f"class Base:\n    p = '{_A}'\n    def run(self): open(self.p, 'w')\nclass Child(Base):\n    p = '{_B}'\nChild().run()",
    f"class Root:\n    p = '{_A}'\nclass Config(Root): pass\nclass Other:\n    p = '{_B}'\n"
    "class Job(Config, Other):\n    def go(self): open(self.p, 'w')\nJob().go()",
    f"class Root:\n    p = '{_A}'\nclass Left(Root): pass\nclass Right(Root):\n    p = '{_B}'\n"
    "class Job(Left, Right):\n    def go(self): open(self.p, 'w')\nJob().go()",
    f"class Notes:\n    root = '/media'\n    @property\n    def p(self): return self.root + '/alice/a'\n"
    "    @classmethod\n    def go(cls, n): open(cls.root + n)\n    @staticmethod\n    def store(p): open(p, 'w')\n"
    f"open(Notes().p)\nNotes.go('/alice/b')\nNotes().store('{_C}')",
]


@pytest.mark.parametrize("code", _KNOWN)
def test_a_script_that_spells_everything_out_gets_exactly_what_it_opens(code):
    opened = set()

    def fake_open(
        p,
        mode = "r",
        **_options,
    ):
        opened.add((p, "w" in mode))
        return io.StringIO()

    exec(code, {"open": fake_open, "__name__": "script"})  # noqa: S102
    outside = {(path, writing) for path, writing in opened if path.startswith("/")}
    assert set(_host_path_operands("python", code)) == outside


_ALL = f"['{_A}', '{_B}']"
# Which file is opened, or how, can't be read: it asks, and Allow opens none of them for writing.
_UNSURE = [
    f"def use(p, write): {{}}\nuse('{_A}', False)\nuse('{_B}', True)".replace("{}", body)
    for body in (
        "open(p, 'w' if write else 'r')",
        "mode = 'w' if write else 'r'; open(p, mode)",
        "open(p, **{'mode': 'w' if write else 'r'})",
        "\n    if write: open(p, 'w')\n    else: open(p)",
    )
] + [
    _LOAD_SAVE + f"def use(p, write):\n    if write: store(p)\nuse('{_A}', 1)\nuse('{_B}', 0)",
    _LOAD_SAVE + f"f = fetch if flag else store\nfor p in {_ALL}: f(p)",
    f"def pick(paths):\n    if flag: return paths[0]\n    return paths[1]\nopen(pick({_ALL}), 'w')",
    f"def pick(paths): return paths[0] if flag else paths[1]\nopen(pick({_ALL}), 'w')",
    f"def pick(p): return '{_A}' if p == '{_B}' else '{_B}'\nopen(pick('{_B}'), 'w')",
    f"def store(a, b):\n    p = a\n    if flag: p = b\n    open(p, 'w')\nstore(*{_ALL})",
    f"def store(a, b):\n    if flag: p = a\n    else: p = b\n    open(p, 'w')\nstore(*{_ALL})",
    f"def store(a, b):\n    try: p = check(a)\n    except ValueError: p = a\n    else: p = b\n    open(p, 'w')\nstore(*{_ALL})",
    f"def store(cfg):\n    if flag: cfg['p'] = '{_A}'\n    open(cfg['p'], 'w')\nstore({{'p': '{_B}'}})",
    f"def store(cfg):\n    if flag: cfg['p'] = '{_A}'\n    open(cfg.get('p', '{_B}'), 'w')\nstore({{}})",
    f"def store(files, i): open(files[i], 'w')\nstore({_ALL}, pick())",
    f"def store(files): open(files[pick()], 'w')\nstore({{0: '{_A}', 1: '{_B}'}})",
    *(
        f"def store(paths):\n    for p in paths:\n        if check(p): {leave}\n        open(p, 'w')\nstore({_ALL})"
        for leave in ("continue", "break", "return")
    ),
    f"def store(files):\n    for i in range(len(files)):\n        if check(i): continue\n        open(files[i], 'w')\nstore({_ALL})",
    f"for p in [p for p in {_ALL} if check(p)]: open(p, 'w')",
    f"[open(p, 'w') for p in {_ALL} if check(p)]",
    *(
        f"for p in sorted({_ALL}, key = len){part}: open(p, 'w')"
        for part in ("[1:]", "[:1]", "[::2]")
    ),
    f"open(list(enumerate(sorted({_ALL})))[0][1], 'w')",
    *(
        f"both = {_ALL}\n{change}\n{use}"
        for change, files in (
            ("files = sorted(both)", "files"),
            ("files = set(both)", "files"),
            ("both.sort(key = len)", "both"),
            ("import random\nrandom.shuffle(both)", "both"),
            (f"files = {{'{_A}', '{_B}'}}", "files"),
        )
        for use in (
            f"for p, mode in zip({files}, ['w', 'r']): open(p, mode)",
            f"first, second = {files}\nopen(first, 'w')\nopen(second)",
            f"open(list({files})[0], 'w')",
        )
    ),
]


@pytest.mark.parametrize("code", _UNSURE)
def test_what_is_left_open_asks_but_opens_none_for_writing(code):
    assert set(_host_path_operands("python", code)) == {(_A, False), (_B, False), ("/**", False)}
    assert is_high_risk_tool_call("python", {"code": code}) is True
    assert _host_path_operands("python", code.replace("/media/alice/", "")) == []


_TIDY = (
    "import os\ndef drop(p): os.remove(p)\ndef tidy(p):\n    if os.path.exists(p): {}\n"
    f"tidy('{_A}')"
)


@pytest.mark.parametrize(
    "code, places",
    [
        (_USE + f"use('{_A}', pick())", {(_A, True)}),
        (_USE + f"use('{_A}', **options())", {(_A, True)}),
        (f"def use(p, *args): open(p, *args)\nuse('{_A}', *unknown)", {(_A, True)}),
        (f"def use(p, **more): open(p, **more)\nuse('{_A}', **unknown)", {(_A, True)}),
        (f"def use(p, o): open(p, o.get('mode', 'r'))\nuse('{_A}', options())", {(_A, True)}),
        (f"def use(p, o): open({{**o, 'p': p}}['p'], 'w')\nuse('{_A}', options())", {(_A, True)}),
        (
            f"def use(p, o): open({{'p': p, **o}}['p'], 'w')\nuse('{_A}', options())",
            {(_A, False), ("/**", False)},
        ),
        (f"def store(o): open(o.get('path', '{_A}'), 'w')\nstore({{'path': pick()}})", set()),
        (f"from pathlib import Path\nfor p in [Path('{_A}'), other]: p.unlink()", {(_A, True)}),
        (_TIDY.format("os.remove(p)"), {(_A, True)}),
        (_TIDY.format("drop(p)"), {(_A, True)}),
        (_TIDY.format("drop(p)") + f"\ntidy('{_B}')", {(_A, False), (_B, False), ("/**", False)}),
        (
            "from threading import Thread\ndef use(p, mode = 'w'): open(p, mode)\n"
            f"Thread(target = use, args = ('{_A}',), kwargs = {{'mode': 'r'}}).start()\n"
            f"Thread(target = use, kwargs = {{'p': '{_B}'}}).start()",
            {(_A, False), (_B, True)},
        ),
        *(
            (
                f"{alias}\ndef use(p, m): fopen(p, m)\nuse('{_A}', 'r')\nuse('{_B}', 'w')",
                {(_A, False), (_B, True)},
            )
            for alias in ("from io import open as fopen", "fopen = open")
        ),
    ],
)
def test_what_can_only_partly_be_read(code, places):
    assert set(_host_path_operands("python", code)) == places


def test_harmless_values_do_not_crowd_out_the_one_that_asks():
    names = [f"item{i}" for i in range(300)] + [_FILE]
    code = f"import os\nfor root in 'a b c d'.split():\n    for n in {names!r}: open(os.path.join(root, n))"
    assert (_FILE, False) in _host_path_operands("python", code)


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


@pytest.mark.parametrize("step", ["__init__", "_block", "_value", "_record", "calls"])
def test_an_error_leaves_at_least_the_check_of_the_script_as_written(monkeypatch, step):
    def fail(*_args, **_kwargs):
        raise RecursionError

    monkeypatch.setattr(tool_path_values._Walk, step, fail)
    code = f"open('{_FILE}', 'w')\nfor p in ['a.txt']: open(p)"
    assert (_FILE, True) in _host_path_operands("python", code)


@pytest.mark.parametrize("cut", ["error", "steps"])
def test_a_script_it_cannot_finish_asks_for_the_paths_it_names(monkeypatch, cut):
    if cut == "steps":
        monkeypatch.setattr(tool_path_values, "_MAX_STEPS", 3)
    else:
        monkeypatch.setattr(tool_path_values._Walk, "_on_BinOp", lambda *_args: 1 / 0)
    code = f"p = 'a' + 'b'\ndef read(p): open(p)\nread('{_FILE}' + '')"
    for script in (code, code.replace(f"'{_FILE}' + ''", f"b'{_FILE}' + b''")):
        assert _host_path_operands("python", script) == [(_FILE, False)]
        assert _host_path_operands("python", script.replace(_FILE, "notes.txt")) == []


def test_python_run_from_the_terminal_asks_too():
    script = f"for p in ['{_FILE}']: print(open(p).read())"
    assert is_high_risk_tool_call("terminal", {"command": f'python3 -c "{script}"'}) is True


@pytest.mark.parametrize(
    "code",
    [
        f"p = '{_A}'\nif flag: p = '{_B}'\nopen(p, 'w')",
        f"try:\n    p = '{_A}'\n    work()\nexcept OSError:\n    p = '{_B}'\nopen(p, 'w')",
        f"def main():\n    files = {{'a': '{_A}', 'b': '{_B}'}}\n    open(files[key], 'w')\nmain()",
    ],
)
def test_either_path_a_branch_picks_is_writable(code):
    assert set(_host_path_operands("python", code)) == {(_A, True), (_B, True)}


@pytest.mark.parametrize(
    "line",
    [
        "[drop() for _ in [1] if flag]",
        "{1: drop() for _ in [1] if flag}",
        "later = (drop() for _ in [1])",
        "later = map(lambda _: drop(), [1])",
        "later = filter(lambda _: drop(), [1])",
        "def later():\n    yield 1\n    drop()\nnext(later())",
        "assert True, drop()",
        "class A:\n    @property\n    def x(self): drop()\nclass B: x = 1\n(A() if flag else B()).x",
        "for i, _ in enumerate([1], 1): i or drop()",
        "for i, _ in enumerate([1], start = 1): i or drop()",
    ],
)
def test_what_may_not_run_does_not_hide_a_path(line):
    code = f"paths = ['{_FILE}']\ndef drop(): paths.clear()\n{line}\nfor p in paths: open(p)"
    assert (_FILE, False) in _host_path_operands("python", code)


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


def _replaced_text(count):
    return "p = 'aaaaaaaaaa'\n" + "p = p.replace('', p)\n" * count + "open(p)"


def _doubled_lists(count):
    return "x = y = ['a']\n" + "x.extend(x)\ny = [*y, *y]\n" * count + "open(x[0])"


def _nested_tuples(count):
    return "x = 'a'\n" + "x = (x, x)\nif flag: y = x\n" * count + "open(x[0])"


def _names_and_loops(count):
    names = "".join(f"v{i} = 'a{i}'\n" for i in range(count))
    return names + "for p in {'a', 'b', 'c'}: v0 = p\n" * count + "print(open(v0))"


@pytest.mark.parametrize(
    "write",
    [
        _functions,
        _chain,
        _one_name,
        _lists_in_lists,
        _growing_text,
        _methods,
        _names_and_loops,
        _replaced_text,
        _doubled_lists,
        _nested_tuples,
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
