# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_REQS = ROOT / "tests/studio/rag_upload_requirements.txt"
STUDIO_REQS = ROOT / "studio/backend/requirements/studio.txt"
HNSW_REQS = ROOT / "studio/hnsw_prebuilt.txt"


def _pins(path):
    pins = {}
    for line in path.read_text(encoding = "utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;#]+)", line.strip())
        if m:
            pins[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return pins


def _hnsw_catalog_pins():
    return _pins(HNSW_REQS)


def _is_ci_check(node):
    return any(isinstance(n, ast.Constant) and n.value == "CI" for n in ast.walk(node))


def _ci_imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.If) and _is_ci_check(node.test):
            for stmt in node.body:
                if isinstance(stmt, ast.Import):
                    found.update(alias.name.split(".")[0] for alias in stmt.names)
    return found


def _ci_imports_by_test():
    tests = sorted((ROOT / "studio/backend/tests").glob("test_rag_*.py"))
    return {t.name: _ci_imports(t) for t in tests}


def test_the_scan_finds_the_hnsw_tier_imports():
    found = _ci_imports_by_test()
    assert "usearch" in found.get("test_rag_vec_ann.py", set())


def test_every_ci_only_rag_import_is_pinned_for_the_upload_harness():
    upload, studio = _pins(UPLOAD_REQS), {**_hnsw_catalog_pins(), **_pins(STUDIO_REQS)}
    missing, drifted = [], []
    for test, modules in _ci_imports_by_test().items():
        for module in sorted(modules):
            name = re.sub(r"[-_.]+", "-", module).lower()
            if name not in upload:
                missing.append(f"{test}: {module}")
            elif name in studio and studio[name] != upload[name]:
                drifted.append(f"{module}: upload {upload[name]} vs studio {studio[name]}")
    assert not missing, f"not in {UPLOAD_REQS.name}: {missing}"
    assert not drifted, f"pin differs from studio.txt / the HNSW catalog: {drifted}"


def test_the_hnsw_catalog_pins_are_read():
    assert _hnsw_catalog_pins() == {"usearch": "2.26.6", "numkong": "7.8.6"}


_DISTRIBUTIONS = {
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "docx": "python-docx",
    "fitz": "pymupdf",
    "jwt": "pyjwt",
    "markdown_it": "markdown-it-py",
    "yaml": "pyyaml",
}
_LOCAL_ROOTS = (ROOT / "studio/backend", ROOT / "studio/backend/tests", ROOT / "tests/_shared")


def _harness_tests():
    tests = sorted((ROOT / "studio/backend/tests").glob("test_rag_*.py"))
    return [*tests, ROOT / "studio/backend/tests/test_conversation_archive.py"]


def _is_local(module):
    return any((r / module).is_dir() or (r / f"{module}.py").is_file() for r in _LOCAL_ROOTS)


def _optional_import_nodes(tree):
    optional = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(
            isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError")
            for h in node.handlers
        ):
            for stmt in node.body:
                optional.update(id(n) for n in ast.walk(stmt))
    return optional


def _third_party_imports(path):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    optional = _optional_import_nodes(tree)
    found = set()
    for node in ast.walk(tree):
        if id(node) in optional:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top not in sys.stdlib_module_names and not _is_local(top):
                found.add(top)
    return found


def test_the_import_scan_reads_function_local_imports():
    assert "PIL" in _third_party_imports(ROOT / "studio/backend/tests/test_rag_extract_text.py")


def test_every_rag_harness_import_is_installed_by_the_upload_requirements():
    upload = _pins(UPLOAD_REQS)
    missing = sorted(
        f"{test.name}: {module}"
        for test in _harness_tests()
        for module in _third_party_imports(test)
        if re.sub(r"[-_.]+", "-", _DISTRIBUTIONS.get(module, module)).lower() not in upload
    )
    assert not missing, f"not in {UPLOAD_REQS.name}: {missing}"


def _harness_backend_modules():
    """Backend code whose missing wheel reads as "no result", not an import error."""
    backend = ROOT / "studio/backend"
    return [
        *sorted((backend / "core/rag").rglob("*.py")),
        backend / "core/inference/template_capabilities.py",
    ]


# Loading a real embedding model: the harness stubs embeddings and installs no ML stack.
_EMBEDDING_STACK = {"sentence_transformers", "torch", "transformers"}


def test_every_backend_import_the_harness_runs_is_installed():
    # #24768: without jinja2, the captioner's chat template check made the caption come back empty.
    upload = _pins(UPLOAD_REQS)
    missing = sorted(
        f"{path.relative_to(ROOT).as_posix()}: {module}"
        for path in _harness_backend_modules()
        for module in _third_party_imports(path) - _EMBEDDING_STACK
        if re.sub(r"[-_.]+", "-", _DISTRIBUTIONS.get(module, module)).lower() not in upload
    )
    assert not missing, f"not in {UPLOAD_REQS.name}: {missing}"


def _import_time_nodes(tree):
    """Imports that run when the module loads: none inside a function, for type checkers, or optional."""
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            todo.extend(node.orelse)
        elif isinstance(node, ast.Try) and _optional_import_nodes(node):
            todo.extend([*node.orelse, *node.finalbody])
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            blocks = (ast.stmt, ast.excepthandler, ast.match_case)
            todo.extend(n for n in ast.iter_child_nodes(node) if isinstance(n, blocks))


def _local_module(name):
    for root in _LOCAL_ROOTS:
        base = root.joinpath(*name.split("."))
        for path in (base / "__init__.py", base.with_suffix(".py")):
            if path.is_file():
                return path
    return None


def _import_chain(starts):
    """Each third-party module that loading ``starts`` needs, with the first file that asks for it."""
    needed, seen, todo = {}, set(), [(path, "") for path in starts]
    while todo:
        path, package = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in _import_time_nodes(ast.parse(path.read_text(encoding = "utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1]) if node.level else ""
                base = ".".join(filter(None, (base, node.module)))
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            for name in filter(None, names):
                top = name.split(".")[0]
                if top not in sys.stdlib_module_names and not _is_local(top):
                    needed.setdefault(top, path.relative_to(ROOT).as_posix())
                    continue
                pieces = name.split(".")
                for end in range(1, len(pieces) + 1):
                    module = ".".join(pieces[:end])
                    found = _local_module(module)
                    if found is not None:
                        is_package = found.name == "__init__.py"
                        todo.append((found, module if is_package else module.rpartition(".")[0]))
    return needed


def test_everything_the_harness_loads_is_installed():
    # #26115: a route imported uvicorn, so every upload test that loads the routes stopped at import.
    upload = _pins(UPLOAD_REQS)
    needed = _import_chain([*_harness_tests(), ROOT / "studio/backend/tests/conftest.py"])
    assert "fastapi" in needed
    missing = sorted(
        f"{path}: {module}"
        for module, path in needed.items()
        if re.sub(r"[-_.]+", "-", _DISTRIBUTIONS.get(module, module)).lower() not in upload
    )
    assert not missing, f"not in {UPLOAD_REQS.name}: {missing}"
