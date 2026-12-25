# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Every name one unsloth module imports from another exists there. Many of these imports run inside functions that only
a GPU load or a multi-GPU launch reaches, so a function that moved or was removed shows nowhere else before a user does.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_CAUGHT = ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")


def _targets(node):
    return {
        n.id
        for child in ast.iter_child_nodes(node)
        if not isinstance(child, (ast.stmt, ast.excepthandler))
        for n in ast.walk(child)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _defined(tree):
    """(names a module binds at its top level, its star imports)."""
    names, stars, todo = set(), [], list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, _SCOPES):
            names.add(node.name)
            continue
        if isinstance(node, ast.Import):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.names[0].name == "*":
                stars.append(node)
            names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.stmt):
            names |= _targets(node)
        todo += [
            n for n in ast.iter_child_nodes(node) if isinstance(n, (ast.stmt, ast.excepthandler))
        ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
    return names, stars


class _Package:
    def __init__(self, root, package):
        self.root, self.package, self.modules = root, package, {}

    def module(self, name):
        """(tree, names, star imports, is a package), or None."""
        if name not in self.modules:
            path = self.root.joinpath(*name.split("."))
            is_package = path.is_dir()
            path = path / "__init__.py" if is_package else path.with_suffix(".py")
            self.modules[name] = None
            if path.is_file():
                tree = ast.parse(path.read_text(encoding = "utf-8"))
                self.modules[name] = (tree, *_defined(tree), is_package)
        return self.modules[name]

    def source(self, name, is_package, node):
        """The absolute module `node` imports from, in module `name`."""
        if not node.level:
            return node.module
        parts = name.split(".")
        parts = parts[: len(parts) - node.level + (1 if is_package else 0)]
        return ".".join(parts + ([node.module] if node.module else []))

    def inside(self, name):
        return name.split(".")[0] == self.package

    def has(
        self,
        module,
        name,
        seen = (),
    ):
        found = self.module(module)
        if found is None or module in seen:
            return False
        _, names, stars, is_package = found
        if name in names or "__getattr__" in names:
            return True
        if is_package and (
            self.module(f"{module}.{name}") or self.root.joinpath(*module.split("."), name).is_dir()
        ):
            return True
        sources = [self.source(module, is_package, star) for star in stars]
        return any(not self.inside(s) or self.has(s, name, (*seen, module)) for s in sources)

    def missing(self):
        out, checked = [], 0
        for path in sorted((self.root / self.package).rglob("*.py")):
            parts = path.relative_to(self.root).with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            tree, _, _, is_package = self.module(name)
            optional = {
                id(inner)
                for node in ast.walk(tree)
                if isinstance(node, ast.Try)
                and any(
                    h.type is None or any(c in ast.unparse(h.type) for c in _CAUGHT)
                    for h in node.handlers
                )
                for stmt in node.body
                for inner in ast.walk(stmt)
            }
            strings = None
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or id(node) in optional:
                    continue
                source = self.source(name, is_package, node)
                if not self.inside(source):
                    continue
                for alias in node.names:
                    checked += 1
                    if alias.name == "*" or self.has(source, alias.name):
                        continue
                    if strings is None:
                        strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
                    if source not in strings:  # a module this file registers in sys.modules itself
                        out.append(
                            f"{path.relative_to(self.root)}:{node.lineno}: {alias.name} is not in {source}"
                        )
        return out, checked


def test_every_name_imported_between_unsloth_modules_exists():
    missing, checked = _Package(ROOT, "unsloth").missing()
    assert checked > 1000
    assert not missing, "\n".join(missing)


def test_a_removed_function_is_reported(tmp_path):
    package = tmp_path / "pkg"
    (package / "sub").mkdir(parents = True)
    (package / "__init__.py").write_text("from .a import *\n")
    (package / "a.py").write_text(
        "try:\n    kept = 1\nexcept Exception:\n    pass\nif kept:\n    def also():\n        local = 1\n"
    )
    (package / "sub" / "__init__.py").write_text("")
    (package / "sub" / "b.py").write_text(
        "def load():\n"
        "    from ..a import also, gone, kept, local\n"
        "    from .. import kept, sub\n"
        "    from . import b, absent\n"
        "    try:\n        from ..a import optional\n    except ImportError:\n        optional = None\n"
    )
    missing, checked = _Package(tmp_path, "pkg").missing()
    assert missing == [
        f"{Path('pkg/sub/b.py')}:2: gone is not in pkg.a",
        f"{Path('pkg/sub/b.py')}:2: local is not in pkg.a",
        f"{Path('pkg/sub/b.py')}:4: absent is not in pkg.sub",
    ]
