# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Every name one unsloth module imports from another, or from the installed unsloth_zoo, exists there, and the other way
round. Many of these imports run inside functions that only a GPU load or a multi-GPU launch reaches, so a function that
moved or was removed shows nowhere else before a user does."""

import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_CAUGHT = ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")


def _targets(node):
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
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


def _open(tree):
    """A module that fills or replaces itself while it runs: its names cannot be read."""
    text = ast.unparse(tree)
    return "globals().update(" in text or "sys.modules[__name__] =" in text


class _Package:
    """`roots`: the folder that holds each package. Names `package` imports from any of them are looked up."""

    def __init__(self, package, **roots):
        self.package, self.roots, self.modules = package, roots, {}

    def path(self, name):
        parts = name.split(".")
        return self.roots[parts[0]].joinpath(*parts)

    def module(self, name):
        """(tree, names, star imports, is a package), or None."""
        if name not in self.modules:
            path = self.path(name)
            is_package = path.is_dir()
            path = path / "__init__.py" if is_package else path.with_suffix(".py")
            self.modules[name] = None
            if path.is_file():
                tree = ast.parse(path.read_text(encoding = "utf-8"))
                names, stars = _defined(tree)
                if _open(tree):
                    names.add("__getattr__")
                self.modules[name] = (tree, names, stars, is_package)
        return self.modules[name]

    def source(self, name, is_package, node):
        """The absolute module `node` imports from, in module `name`."""
        if not node.level:
            return node.module
        parts = name.split(".")
        parts = parts[: len(parts) - node.level + (1 if is_package else 0)]
        return ".".join(parts + ([node.module] if node.module else []))

    def inside(self, name):
        return name is not None and name.split(".")[0] in self.roots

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
            self.module(f"{module}.{name}") or self.path(f"{module}.{name}").is_dir()
        ):
            return True
        sources = [self.source(module, is_package, star) for star in stars]
        return any(not self.inside(s) or self.has(s, name, (*seen, module)) for s in sources)

    def missing(self):
        out, checked, root = [], 0, self.roots[self.package]
        for path in sorted((root / self.package).rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            if (
                "_vendored" in parts
            ):  # parts of other projects, without the branches Unsloth does not use
                continue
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
                if isinstance(node, ast.Import) and id(node) not in optional:
                    for alias in node.names:
                        if self.inside(alias.name) and not (
                            self.module(alias.name) or self.path(alias.name).is_dir()
                        ):
                            out.append(
                                f"{path.relative_to(root)}:{node.lineno}: there is no {alias.name}"
                            )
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
                            f"{path.relative_to(root)}:{node.lineno}: {alias.name} is not in {source}"
                        )
        return out, checked


def _installed(package):
    """The folder that holds an installed package, or None. Nothing is imported."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    places = list(spec.submodule_search_locations or ()) if spec else []
    folder = Path(places[0]) if places else None
    return folder.parent if folder and (folder / "__init__.py").is_file() else None


@pytest.mark.parametrize("package", ["unsloth", "unsloth_zoo"])
def test_every_name_imported_between_unsloth_modules_exists(package):
    zoo = _installed("unsloth_zoo")
    if package == "unsloth_zoo" and zoo is None:
        pytest.skip("unsloth_zoo is not installed")
    roots = {"unsloth": ROOT, **({"unsloth_zoo": zoo} if zoo else {})}
    missing, checked = _Package(package, **roots).missing()
    assert checked > 1000
    assert not missing, "\n".join(missing)


def test_a_removed_function_is_reported(tmp_path):
    package = tmp_path / "pkg"
    (package / "sub").mkdir(parents = True)
    (package / "__init__.py").write_text("from .a import *\n")
    (package / "a.py").write_text(
        "try:\n    kept = 1\nexcept Exception:\n    pass\nif kept:\n    def also(): pass\n"
    )
    (package / "sub" / "__init__.py").write_text("")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "__init__.py").write_text("here = 1\n")
    (tmp_path / "other" / "filled.py").write_text("globals().update(vars(object))\n")
    (package / "sub" / "b.py").write_text(
        "def load():\n"
        "    from ..a import also, gone, kept\n"
        "    from .. import kept, sub\n"
        "    from . import b, absent\n"
        "    from other import here, removed\n"
        "    from other.filled import anything\n"
        "    import other.filled, other.moved\n"
        "    try:\n        from ..a import optional\n    except ImportError:\n        optional = None\n"
    )
    missing, checked = _Package("pkg", pkg = tmp_path, other = tmp_path).missing()
    assert missing == [
        f"{Path('pkg/sub/b.py')}:2: gone is not in pkg.a",
        f"{Path('pkg/sub/b.py')}:4: absent is not in pkg.sub",
        f"{Path('pkg/sub/b.py')}:5: removed is not in other",
        f"{Path('pkg/sub/b.py')}:7: there is no other.moved",
    ]
