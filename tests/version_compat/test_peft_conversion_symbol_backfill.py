# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import importlib
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest

from tests.version_compat._fetch import NETWORK_ERRORS, fetch_text, read_url


def _load_import_fixes():
    """Load by path: importing unsloth runs _gpu_init.py, which needs NumPy."""
    path = Path(__file__).resolve().parents[2] / "unsloth" / "import_fixes.py"
    spec = importlib.util.spec_from_file_location("unsloth_import_fixes_for_backfill_tests", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


F = _load_import_fixes()


@pytest.fixture()
def fake_modules():
    saved = {n: sys.modules.get(n) for n in F._PEFT_CONVERSION_SYMBOLS}
    for name in F._PEFT_CONVERSION_SYMBOLS:
        mod = types.ModuleType(name)
        mod.__file__ = f"<fake {name}>"
        mod.something_else = object()
        sys.modules[name] = mod
    try:
        yield {n: sys.modules[n] for n in F._PEFT_CONVERSION_SYMBOLS}
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_the_missing_names_are_added(fake_modules):
    assert F._backfill_missing_conversion_symbols() is True
    for name, symbols in F._PEFT_CONVERSION_SYMBOLS.items():
        for symbol in symbols:
            assert hasattr(fake_modules[name], symbol), f"{name}.{symbol}"


def test_the_transformers_package_keeps_no_stub(fake_modules):
    """A stub on the package attribute outlives the restore and answers later lookups with None."""
    parent = types.ModuleType("transformers")
    saved = sys.modules.get("transformers")
    sys.modules["transformers"] = parent
    try:
        F._backfill_missing_conversion_symbols()
    finally:
        if saved is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = saved
    for name in F._PEFT_CONVERSION_SYMBOLS:
        attached = vars(parent).get(name.rpartition(".")[2])
        assert attached is None, f"{name}: {getattr(attached, '__file__', attached)}"


def test_the_real_module_is_not_replaced(fake_modules):
    before = {n: m for n, m in fake_modules.items()}
    F._backfill_missing_conversion_symbols()
    for name, mod in before.items():
        assert sys.modules[name] is mod, "the module object must survive"
        assert hasattr(mod, "something_else"), "its own exports must survive"


def test_a_complete_module_is_untouched(fake_modules):
    sentinels = {}
    for name, symbols in F._PEFT_CONVERSION_SYMBOLS.items():
        for symbol in symbols:
            sentinels[(name, symbol)] = object()
            setattr(fake_modules[name], symbol, sentinels[(name, symbol)])

    assert F._backfill_missing_conversion_symbols() is False
    for (name, symbol), value in sentinels.items():
        assert getattr(fake_modules[name], symbol) is value, "an existing symbol was overwritten"


def test_it_is_idempotent(fake_modules):
    assert F._backfill_missing_conversion_symbols() is True
    assert F._backfill_missing_conversion_symbols() is False


def test_a_module_blocked_by_another_drift_is_retried(monkeypatch):
    names = list(F._PEFT_CONVERSION_SYMBOLS)
    blocked, unblocker = names[0], names[-1]
    assert blocked != unblocker, "this test needs two modules to order"

    saved = {n: sys.modules.get(n) for n in names}
    for name in names:
        sys.modules.pop(name, None)

    real_import = importlib.import_module
    attempts = {"blocked": 0}

    def fake_import(name, *a, **kw):
        if name == blocked:
            attempts["blocked"] += 1
            other = sys.modules.get(unblocker)
            if other is None or any(
                not hasattr(other, s) for s in F._PEFT_CONVERSION_SYMBOLS[unblocker]
            ):
                raise ImportError(f"cannot import name from {unblocker}")
            mod = types.ModuleType(name)
            mod.__file__ = f"<fake {name}>"
            sys.modules[name] = mod
            return mod
        if name == unblocker:
            mod = types.ModuleType(name)
            mod.__file__ = f"<fake {name}>"
            sys.modules[name] = mod
            return mod
        return real_import(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    try:
        assert F._backfill_missing_conversion_symbols() is True
        assert attempts["blocked"] >= 2, "the blocked module was never retried"
        for symbol in F._PEFT_CONVERSION_SYMBOLS[blocked]:
            assert hasattr(sys.modules[blocked], symbol), f"{blocked}.{symbol} never backfilled"
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_the_retry_stops_when_a_module_stays_unimportable(monkeypatch):
    names = list(F._PEFT_CONVERSION_SYMBOLS)
    saved = {n: sys.modules.get(n) for n in names}
    for name in names:
        sys.modules.pop(name, None)

    calls = {"n": 0}

    def always_fails(name, *a, **kw):
        calls["n"] += 1
        raise ImportError("nope")

    monkeypatch.setattr(importlib, "import_module", always_fails)
    try:
        assert F._backfill_missing_conversion_symbols() is False
        assert calls["n"] == len(names)
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _peft_converter_source():
    import os
    import urllib.error
    import urllib.request

    base = "https://raw.githubusercontent.com/huggingface/peft/main/src/peft/utils/"
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    def fetch(url):
        request = urllib.request.Request(url)
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            return read_url(request, 15).decode("utf-8", errors = "replace")
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                pytest.skip(f"GitHub fetch failed ({exc.code}) for {url}")
            return None
        except NETWORK_ERRORS as exc:
            pytest.skip(f"GitHub fetch failed ({exc}) for {url}")

    flat = fetch(base + "transformers_weight_conversion.py")
    if flat is not None:
        return flat

    pkg = base + "transformers_weight_conversion/"
    init = fetch(pkg + "__init__.py")
    if init is not None:
        # `seen` stops cycles.
        sources = [init]
        # A child's relative imports resolve against ITS package, so carry the dotted prefix.
        pending = _resolved_relative_targets("", init)
        seen = set()
        while pending:
            child = pending.pop(0)
            if child in seen:
                continue
            seen.add(child)
            path = child.replace(".", "/")
            for candidate, package in (
                (f"{pkg}{path}.py", child.rpartition(".")[0]),
                (f"{pkg}{path}/__init__.py", child),
            ):
                text = fetch(candidate)
                if text is None:
                    continue
                sources.append(text)
                pending.extend(_resolved_relative_targets(package, text))
                break
        return "\n\n".join(src if src.endswith("\n") else src + "\n" for src in sources)

    module = "peft.utils.transformers_weight_conversion"
    if importlib.util.find_spec("peft") is None:
        pytest.skip("peft is not installed and upstream could not be read")
    try:
        import inspect
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if (exc.name or "") in (module, "peft.utils", "peft"):
            pytest.skip("this peft has no weight converter")
        raise
    # If the converter becomes a package, getsource sees only __init__, so read children too.
    sources = [inspect.getsource(loaded)]
    for path in getattr(loaded, "__path__", ()) or ():
        import pkgutil
        for info in pkgutil.iter_modules([path]):
            try:
                sources.append(inspect.getsource(importlib.import_module(f"{module}.{info.name}")))
            except Exception:
                continue
    return "\n".join(sources)


_CONVERTER_MODULE = "peft.utils.transformers_weight_conversion"


def _resolved_relative_targets(package, src):
    parts = package.split(".") if package else []
    resolved = []
    for level, name in _relative_import_targets(src):
        if level == 0:
            resolved.append(name)
            continue
        drop = level - 1
        if drop > len(parts):
            continue
        base = parts[: len(parts) - drop] if drop else parts
        resolved.append(".".join([*base, name]))
    return resolved


def _relative_import_targets(src):
    import ast

    targets = []

    def visit(body) -> None:
        for node in body:
            if (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and (node.module or "").startswith(_CONVERTER_MODULE)
            ):
                inner = (node.module or "")[len(_CONVERTER_MODULE) :].lstrip(".")
                if inner:
                    targets.append((0, inner))
                targets.extend(
                    (0, f"{inner}.{a.name}" if inner else a.name)
                    for a in node.names
                    if a.name != "*"
                )
                continue
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(_CONVERTER_MODULE + "."):
                        targets.append((0, a.name[len(_CONVERTER_MODULE) + 1 :]))
                continue
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.module:
                    targets.append((node.level, node.module))
                    # `from .sub import core` imports sub.core even if sub/__init__ does not re-export it.
                    targets.extend(
                        (node.level, f"{node.module}.{alias.name}")
                        for alias in node.names
                        if alias.name != "*"
                    )
                else:
                    targets.extend((node.level, alias.name) for alias in node.names)
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Import)):
                continue
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                visit(node.body if isinstance(node.test, ast.UnaryOp) else node.orelse)
                continue
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                child = getattr(node, field, None)
                if not isinstance(child, list):
                    continue
                for item in child:
                    if isinstance(item, ast.stmt):
                        visit([item])
                    else:
                        visit(getattr(item, "body", []))

    visit(ast.parse(src).body)
    return list(dict.fromkeys(targets))


def _is_type_checking(test) -> bool:
    import ast

    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test = test.operand
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _transformers_imports(src):
    import ast

    out = {}

    def visit(body) -> None:
        for node in body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
                out.setdefault(node.module, set()).update(a.name for a in node.names)
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("transformers"):
                        out.setdefault(alias.name, set())
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                visit(node.body if isinstance(node.test, ast.UnaryOp) else node.orelse)
                continue
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                child = getattr(node, field, None)
                if not isinstance(child, list):
                    continue
                for item in child:
                    if isinstance(item, ast.stmt):
                        visit([item])
                    else:
                        visit(getattr(item, "body", []))

    visit(ast.parse(src).body)
    return out


def test_both_import_spellings_are_parsed():
    src = (
        "from transformers.core_model_loading import Concatenate, ConversionOps\n"
        "from transformers.utils import (\n    logging,\n    is_torch_available,\n)\n"
        "import os\n"
        "from peft.utils import something\n"
    )
    assert _transformers_imports(src) == {
        "transformers.core_model_loading": {"Concatenate", "ConversionOps"},
        "transformers.utils": {"logging", "is_torch_available"},
    }


def test_only_imports_that_run_at_module_load_are_collected():
    src = (
        "from typing import TYPE_CHECKING\n"
        "from transformers.core_model_loading import ConversionOps\n"
        "if TYPE_CHECKING:\n"
        "    from transformers.annotations import OnlyForTypes\n"
        "if not TYPE_CHECKING:\n"
        "    from transformers.runtime import AtRuntime\n"
        "try:\n"
        "    from transformers.optional import MaybeThere\n"
        "except ImportError:\n"
        "    from transformers.fallback import Instead\n"
        "def later():\n"
        "    from transformers.lazy import NotAtImport\n"
        "    class Inner:\n"
        "        from transformers.innerclass import NorThis\n"
        "class Holder:\n"
        "    from transformers.classbody import AtClassCreation\n"
    )
    assert _transformers_imports(src) == {
        "transformers.core_model_loading": {"ConversionOps"},
        "transformers.runtime": {"AtRuntime"},
        "transformers.optional": {"MaybeThere"},
        "transformers.fallback": {"Instead"},
        "transformers.classbody": {"AtClassCreation"},
    }


def test_the_package_layout_is_fetched_when_the_module_layout_is_gone(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    tried = []

    def fake_urlopen(request, timeout = None):
        tried.append(request.full_url)
        if request.full_url.endswith("transformers_weight_conversion.py"):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)
        return io.BytesIO(b"from transformers.core_model_loading import ConversionOps\n")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    src = _peft_converter_source()
    assert "ConversionOps" in src
    assert len(tried) == 2 and tried[1].endswith("transformers_weight_conversion/__init__.py")


def test_a_package_split_is_followed_more_than_one_level(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": "from .core import build\n",
        "transformers_weight_conversion/core.py": (
            "from .ops import apply\nfrom transformers.core_model_loading import ConversionOps\n"
        ),
        "transformers_weight_conversion/ops.py": "from transformers.deep import TwoLevelsDown\n",
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {
        "transformers.core_model_loading": {"ConversionOps"},
        "transformers.deep": {"TwoLevelsDown"},
    }


def test_the_package_walk_survives_a_circular_relative_import(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": "from .a import x\n",
        "transformers_weight_conversion/a.py": "from .b import y\n",
        "transformers_weight_conversion/b.py": (
            "from .a import x\nfrom transformers.utils import logging\n"
        ),
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {"transformers.utils": {"logging"}}


def test_a_relative_import_under_an_import_time_block_is_followed(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from .typing_only import Never\n"
            "try:\n"
            "    from .core import build\n"
            "except ImportError:\n"
            "    from .fallback import build\n"
        ),
        "transformers_weight_conversion/core.py": (
            "from transformers.core_model_loading import ConversionOps\n"
        ),
        "transformers_weight_conversion/fallback.py": "from transformers.legacy import Old\n",
        "transformers_weight_conversion/typing_only.py": (
            "from transformers.never_runs import NotThis\n"
        ),
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {
        "transformers.core_model_loading": {"ConversionOps"},
        "transformers.legacy": {"Old"},
    }


def test_a_nested_package_resolves_relative_imports_from_its_own_path(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": "from .sub.core import build\n",
        "transformers_weight_conversion/sub/core.py": "from .ops import apply\n",
        "transformers_weight_conversion/sub/ops.py": ("from transformers.nested import DeepOne\n"),
        "transformers_weight_conversion/ops.py": ("from transformers.wrong_level import NotThis\n"),
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {
        "transformers.nested": {"DeepOne"},
    }


def test_an_unrecoverable_conversion_map_fails_on_use(caplog):
    stand_in = F._UnavailableConversionPatternMap()

    copied = stand_in.copy()
    assert isinstance(copied, F._UnavailableConversionPatternMap), "a plain copy is silent again"

    copied["mixtral"] = "mixtral"
    assert copied.get("mixtral") == "mixtral"
    assert copied["mixtral"] == "mixtral"

    with pytest.raises(RuntimeError):
        copied.get("qwen3_moe", None)
    with pytest.raises(RuntimeError):
        copied["qwen3_moe"]

    # peft calls _convert_peft_config_moe for any mapped type; for non-MoE None is correct.
    assert copied.get("llama", None) is None
    assert copied.get("gemma3", "fallback") == "fallback"
    with pytest.raises(KeyError):
        copied["llama"]


def test_an_unrecoverable_map_is_what_the_backfill_actually_installs(fake_modules, monkeypatch):
    monkeypatch.setattr(F, "_recover_conversion_pattern_map", lambda _real: None)
    assert F._backfill_missing_conversion_symbols() is True
    installed = getattr(
        fake_modules["transformers.conversion_mapping"], "_MODEL_TO_CONVERSION_PATTERN"
    )
    assert isinstance(
        installed, F._UnavailableConversionPatternMap
    ), "an empty dict here is the silent mis-conversion this exists to stop"

    monkeypatch.setattr(F, "_recover_conversion_pattern_map", lambda _real: {"qwen3_moe": "qwen3"})
    delattr(fake_modules["transformers.conversion_mapping"], "_MODEL_TO_CONVERSION_PATTERN")
    assert F._backfill_missing_conversion_symbols() is True
    recovered = getattr(
        fake_modules["transformers.conversion_mapping"], "_MODEL_TO_CONVERSION_PATTERN"
    )
    assert recovered == {"qwen3_moe": "qwen3"}
    assert not isinstance(recovered, F._UnavailableConversionPatternMap)


def test_a_re_exporting_package_is_followed_to_its_implementation(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": (
            "from .core import build_peft_weight_mapping\nfrom . import ops\n"
        ),
        "transformers_weight_conversion/core.py": (
            "from transformers.core_model_loading import ConversionOps\n"
        ),
        "transformers_weight_conversion/ops.py": "from transformers.utils import logging\n",
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {
        "transformers.core_model_loading": {"ConversionOps"},
        "transformers.utils": {"logging"},
    }


def test_the_symbol_list_matches_what_peft_imports():
    # Not importorskip: pytest 8 to 9.0 also swallows ImportErrors raised inside the converter.
    imports = _transformers_imports(_peft_converter_source())
    known = F._PEFT_CONVERSION_SYMBOLS
    for module, imported in imports.items():
        assert module in known, (
            f"peft imports from {module}, which is not in _PEFT_CONVERSION_SYMBOLS, "
            f"so its ImportError is neither recognised nor backfilled"
        )
        assert imported <= set(known[module]), (
            f"{module}: peft imports {imported - set(known[module])}, " f"which we do not backfill"
        )


def test_the_backfill_runs_from_the_guard():
    import inspect
    src = inspect.getsource(F)
    assert "_backfill_missing_conversion_symbols() or patched_any" in src


def test_the_model_type_map_is_recovered_not_emptied(fake_modules):
    real = fake_modules["transformers.conversion_mapping"]
    real._RENAMED_CONVERSION_PATTERN = {
        "qwen3_moe": "qwen2_moe",
        "deepseek_v3": "qwen2_moe",
        "minimax": "mixtral",
        "mixtral": "mixtral",
    }

    assert F._backfill_missing_conversion_symbols() is True

    recovered = real._MODEL_TO_CONVERSION_PATTERN
    assert recovered["qwen3_moe"] == "qwen2_moe"
    assert (
        recovered is not real._RENAMED_CONVERSION_PATTERN
    ), "peft mutates its copy; hand it one of ours"


def test_no_recoverable_map_says_so(fake_modules, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        assert F._backfill_missing_conversion_symbols() is True
    assert fake_modules["transformers.conversion_mapping"]._MODEL_TO_CONVERSION_PATTERN == {}
    assert "fused MoE" in caplog.text


def test_a_non_string_dict_is_not_mistaken_for_the_map(fake_modules):
    real = fake_modules["transformers.conversion_mapping"]
    real._cache = {"llama": object()}
    F._backfill_missing_conversion_symbols()
    assert real._MODEL_TO_CONVERSION_PATTERN == {}


def test_a_called_symbol_refuses_rather_than_answering_wrongly(fake_modules):
    F._backfill_missing_conversion_symbols()
    core = fake_modules["transformers.core_model_loading"]
    with pytest.raises(RuntimeError, match = "would silently mis-convert"):
        core.rename_source_key("k", [], [], "prefix", {})


def test_a_class_valued_symbol_stays_a_class(fake_modules):
    F._backfill_missing_conversion_symbols()
    core = fake_modules["transformers.core_model_loading"]
    assert isinstance(core.WeightRenaming, type)
    with pytest.raises(RuntimeError, match = "would silently mis-convert"):
        core.WeightRenaming("a", "b")


def test_a_type_check_against_a_placeholder_raises_rather_than_missing():
    placeholder = F._unsupported_conversion_symbol(
        "transformers.core_model_loading.WeightConverter", donor_value = type
    )
    with pytest.raises(RuntimeError, match = "would silently mis-convert"):
        isinstance(object(), placeholder)


def test_a_placeholder_can_still_be_subclassed():
    """peft subclasses Concatenate at module top, so class creation must work."""
    placeholder = F._unsupported_conversion_symbol(
        "transformers.core_model_loading.Concatenate", donor_value = type
    )

    class Mine(placeholder):
        pass

    assert issubclass(Mine, placeholder)


def test_the_import_only_symbols_still_come_from_the_stub(fake_modules):
    F._backfill_missing_conversion_symbols()
    core = fake_modules["transformers.core_model_loading"]

    class Mine(core.ConversionOps):
        pass

    assert issubclass(Mine, core.ConversionOps)


def test_the_operation_classes_are_treated_as_runtime(fake_modules):
    F._backfill_missing_conversion_symbols()
    core = fake_modules["transformers.core_model_loading"]
    for name in ("Concatenate", "MergeModulelist", "Transpose"):
        with pytest.raises(RuntimeError, match = "would silently mis-convert"):
            getattr(core, name)(dim = 1)


def test_every_runtime_symbol_is_one_we_backfill():
    known = {f"{m}.{s}" for m, syms in F._PEFT_CONVERSION_SYMBOLS.items() for s in syms}
    assert F._PEFT_CONVERSION_RUNTIME_SYMBOLS <= known


def test_a_class_body_import_is_seen():
    src = "class Converter:\n    from transformers.core_model_loading import Concatenate\n"
    assert _transformers_imports(src) == {"transformers.core_model_loading": {"Concatenate"}}


def test_a_package_split_still_reads_the_implementation(tmp_path, monkeypatch):
    import importlib
    import sys
    import types

    pkg = types.ModuleType("zz_conv_pkg")
    pkg.__path__ = [str(tmp_path)]
    (tmp_path / "__init__.py").write_text("from .impl import Converter\n")
    (tmp_path / "impl.py").write_text(
        "from transformers.core_model_loading import Concatenate\nclass Converter: pass\n"
    )
    child = types.ModuleType("zz_conv_pkg.impl")
    monkeypatch.setitem(sys.modules, "zz_conv_pkg", pkg)
    monkeypatch.setitem(sys.modules, "zz_conv_pkg.impl", child)

    import inspect
    import pkgutil

    sources = []
    for path in pkg.__path__:
        for info in pkgutil.iter_modules([path]):
            sources.append((tmp_path / f"{info.name}.py").read_text())
    joined = "\n".join(sources)
    assert _transformers_imports(joined) == {
        "transformers.core_model_loading": {"Concatenate"},
    }, "the child module's imports were not read"


def test_the_fetcher_walks_a_package():
    import inspect
    src = inspect.getsource(_peft_converter_source)
    assert "__path__" in src and "iter_modules" in src


def test_a_fused_moe_type_that_does_not_say_moe_still_refuses():
    stand_in = F._UnavailableConversionPatternMap().copy()
    stand_in["mixtral"] = "mixtral"

    for model_type in (
        "deepseek_v3",
        "dots1",
        "longcat_flash",
        "minimax",
        "minimax_m2",
        "mellum",
        "qwen3_next",
        "solar_open",
        "flex_olmo",
        "deepseek_v2",
        "deepseek_v32",
    ):
        assert "moe" not in model_type, f"{model_type} would pass on the name alone"
        with pytest.raises(RuntimeError):
            stand_in.get(model_type, None)
        with pytest.raises(RuntimeError):
            stand_in[model_type]

    with pytest.raises(RuntimeError):
        stand_in.get("some_new_moe", None)
    assert stand_in.get("llama", None) is None


def test_the_moe_snapshot_matches_the_installed_transformers():
    try:
        from transformers.conversion_mapping import _MODEL_TO_CONVERSION_PATTERN as real
    except Exception:
        pytest.skip("this transformers ships no conversion map to compare against")

    live = {k: v for k, v in real.items() if v in ("mixtral", "qwen2_moe")}
    missing = {k: v for k, v in live.items() if F._PEFT_MOE_CONVERSION_PATTERNS.get(k) != v}
    assert not missing, f"fused MoE model types missing from the snapshot: {sorted(missing)}"


def test_the_snapshot_covers_the_types_unsloth_registers_itself():
    source = (
        Path(__file__).resolve().parents[2] / "unsloth" / "models" / "longcat_lsa.py"
    ).read_text(encoding = "utf-8")
    assert 'LONGCAT_LSA_MODEL_TYPE = "longcat_flash_lsa"' in source
    assert 'table.setdefault(LONGCAT_LSA_MODEL_TYPE, table["longcat_flash"])' in source
    assert (
        F._PEFT_MOE_CONVERSION_PATTERNS["longcat_flash_lsa"]
        == (F._PEFT_MOE_CONVERSION_PATTERNS["longcat_flash"])
    )


def test_an_unrelated_string_dictionary_is_not_installed_as_the_map(fake_modules):
    real = fake_modules["transformers.conversion_mapping"]
    real._DOC_ALIASES = {f"key_{i}": f"value_{i}" for i in range(50)}
    real._RENAMED = {
        "qwen3_moe": "qwen2_moe",
        "deepseek_v3": "qwen2_moe",
        "minimax": "mixtral",
    }

    assert F._backfill_missing_conversion_symbols() is True
    recovered = real._MODEL_TO_CONVERSION_PATTERN
    assert recovered["deepseek_v3"] == "qwen2_moe", "the larger unrelated dict won"
    assert "key_0" not in recovered


def test_only_an_unrelated_dictionary_leaves_the_map_unrecovered(fake_modules):
    real = fake_modules["transformers.conversion_mapping"]
    real._DOC_ALIASES = {f"key_{i}": f"value_{i}" for i in range(50)}

    assert F._backfill_missing_conversion_symbols() is True
    installed = real._MODEL_TO_CONVERSION_PATTERN
    assert isinstance(installed, F._UnavailableConversionPatternMap)
    with pytest.raises(RuntimeError):
        installed.get("deepseek_v3", None)


def test_a_parent_relative_import_resolves_above_its_own_package(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": "from .sub.core import build\n",
        "transformers_weight_conversion/sub/core.py": "from ..ops import apply\n",
        "transformers_weight_conversion/ops.py": "from transformers.parent import UpOne\n",
        "transformers_weight_conversion/sub/ops.py": (
            "from transformers.wrong_level import NotThis\n"
        ),
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {"transformers.parent": {"UpOne"}}


def test_a_relative_import_above_the_package_root_is_dropped(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    pages = {
        "transformers_weight_conversion/__init__.py": (
            "from ...elsewhere import gone\nfrom .core import build\n"
        ),
        "transformers_weight_conversion/core.py": "from transformers.here import Kept\n",
    }

    def fake_urlopen(request, timeout = None):
        for suffix, body in pages.items():
            if request.full_url.endswith(suffix):
                return io.BytesIO(body.encode())
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _transformers_imports(_peft_converter_source()) == {"transformers.here": {"Kept"}}


def test_a_moe_named_model_that_is_not_fused_still_loads():
    stand_in = F._UnavailableConversionPatternMap()
    for model_type in ("qwen3_5_moe_text", "granitemoehybrid", "granitemoeshared"):
        assert stand_in.get(model_type) is None, model_type
        assert stand_in.get(model_type, "fallback") == "fallback", model_type


def test_a_not_fused_class_name_alias_loads_in_its_own_case():
    stand_in = F._UnavailableConversionPatternMap()
    for alias in ("Qwen3OmniMoeThinkerModel", "Qwen3OmniMoeThinkerForConditionalGeneration"):
        assert alias in F._PEFT_MOE_NAMED_NOT_FUSED, alias
        assert stand_in.get(alias) is None, alias


def test_a_fused_moe_model_is_still_refused():
    stand_in = F._UnavailableConversionPatternMap()
    for model_type in ("qwen3_moe", "minimax", "deepseek_v3", "olmoe"):
        with pytest.raises(RuntimeError, match = "conversion map"):
            stand_in.get(model_type)


def test_a_fused_class_name_alias_is_refused_in_its_own_case():
    """Some fused entries are keyed by class name, so the snapshot lookup must not lowercase."""
    stand_in = F._UnavailableConversionPatternMap()
    assert F._PEFT_MOE_CONVERSION_PATTERNS["UnlimitedOcrTextModel"] == "qwen2_moe"
    with pytest.raises(RuntimeError, match = "conversion map"):
        stand_in.get("UnlimitedOcrTextModel")


def test_an_unknown_moe_name_is_still_refused():
    stand_in = F._UnavailableConversionPatternMap()
    with pytest.raises(RuntimeError):
        stand_in.get("some_future_moe_model")


# peft rewrites only these families, not types on bases copied from them.
_PEFT_FUSED_FAMILIES = ("mixtral", "qwen2_moe")


def test_a_type_on_a_copied_base_pattern_still_loads():
    """kolibri1 maps to bienenelfe1, a copy of qwen2_moe that peft has no rewrite for."""
    stand_in = F._UnavailableConversionPatternMap()
    for model_type in ("kolibri1", "kolibri1_1"):
        assert stand_in.get(model_type) is None
    with pytest.raises(RuntimeError, match = "conversion map"):
        stand_in.get("glm_moe_dsa")


def test_the_not_fused_list_matches_upstream():
    src = _fetch_conversion_mapping_source()
    if src is None:
        pytest.skip("upstream conversion map unavailable")
    import re

    pairs = dict(re.findall(r'"([\w.]+)":\s*"([\w.]+)"', src))
    named = {k: v for k, v in pairs.items() if "moe" in k.lower() or "mixtral" in k.lower()}
    if not named:
        pytest.skip("upstream map shape changed")
    # A type fused in an earlier transformers stays in the snapshot.
    not_fused = {k for k, v in named.items() if v not in _PEFT_FUSED_FAMILIES}
    not_fused -= set(F._PEFT_MOE_CONVERSION_PATTERNS)
    assert not_fused == set(F._PEFT_MOE_NAMED_NOT_FUSED), (
        f"upstream MoE-named non-fused types moved: "
        f"{not_fused ^ set(F._PEFT_MOE_NAMED_NOT_FUSED)}"
    )


def _fetch_conversion_mapping_source():
    return fetch_text("huggingface/transformers", "main", "src/transformers/conversion_mapping.py")


def test_the_fused_snapshot_matches_upstream():
    src = _fetch_conversion_mapping_source()
    if src is None:
        pytest.skip("upstream conversion map unavailable")
    import re

    pairs = dict(re.findall(r'"([\w.]+)":\s*"([\w.]+)"', src))
    fused = {k for k, v in pairs.items() if v in _PEFT_FUSED_FAMILIES}
    if not fused:
        pytest.skip("upstream map shape changed")
    missing = fused - set(F._PEFT_MOE_CONVERSION_PATTERNS)
    assert not missing, f"fused MoE types missing from the snapshot: {sorted(missing)}"


def test_a_fromlist_child_module_is_queued_too():
    targets = _relative_import_targets("from .sub import core, HELPER\n")
    assert (1, "sub") in targets, "the package itself is still followed"
    assert (1, "sub.core") in targets, "the child module was never queued"
    assert (1, "sub.HELPER") in targets, "a symbol costs one fetch that finds nothing"


def test_a_star_import_queues_only_the_package():
    assert _relative_import_targets("from .sub import *\n") == [(1, "sub")]


def test_a_module_form_transformers_import_is_a_dependency():
    imports = _transformers_imports(
        "import transformers.core_model_loading\nimport os\nimport transformers.utils as tu\n"
    )
    assert imports == {"transformers.core_model_loading": set(), "transformers.utils": set()}


def test_a_module_form_import_inside_a_function_is_still_ignored():
    assert _transformers_imports("def f():\n    import transformers.core_model_loading\n") == {}


def test_an_absolute_import_of_a_child_is_queued():
    src = f"from {_CONVERTER_MODULE}.core import build\n"
    assert (0, "core") in _relative_import_targets(src)
    assert _resolved_relative_targets("", src) == ["core", "core.build"]


def test_an_absolute_import_from_the_package_root_is_queued():
    src = f"from {_CONVERTER_MODULE} import core\n"
    assert _resolved_relative_targets("", src) == ["core"]


def test_a_module_form_absolute_child_import_is_queued():
    src = f"import {_CONVERTER_MODULE}.core\n"
    assert _resolved_relative_targets("", src) == ["core"]


def test_an_unrelated_absolute_import_is_not_queued():
    assert _relative_import_targets("from peft.tuners.lora import Linear\n") == []


def test_an_import_in_a_module_level_match_case_is_collected():
    src = (
        "import sys\n"
        "match sys.version_info[0]:\n"
        "    case 3:\n"
        "        from transformers.core_model_loading import Loader\n"
        "    case _:\n"
        "        from transformers.utils import logging\n"
    )
    assert _transformers_imports(src) == {
        "transformers.core_model_loading": {"Loader"},
        "transformers.utils": {"logging"},
    }


def test_an_import_in_a_match_case_inside_a_function_is_still_ignored():
    assert (
        _transformers_imports(
            "def f(x):\n"
            "    match x:\n"
            "        case 1:\n"
            "            from transformers.utils import logging\n"
        )
        == {}
    )


def test_the_two_base_patterns_are_in_the_snapshot():
    for name in ("mixtral", "qwen2_moe"):
        assert F._PEFT_MOE_CONVERSION_PATTERNS.get(name) == name
    stand_in = F._UnavailableConversionPatternMap()
    assert stand_in._is_moe("mixtral"), "the hint alone never saw this one"
    assert stand_in._is_moe("qwen2_moe")


@pytest.mark.parametrize("model_type", sorted(F._PEFT_MOE_NAMED_NOT_CONVERTED))
def test_a_moe_named_type_outside_the_map_is_not_refused(model_type):
    """PEFT skips types outside the map, so refusing would break an ordinary load."""
    stand_in = F._UnavailableConversionPatternMap()
    assert stand_in.get(model_type) is None
    assert stand_in.get(model_type, "fallback") == "fallback"


def test_the_unconverted_list_is_still_outside_the_upstream_map():
    src = _fetch_conversion_mapping_source()
    if src is None:
        pytest.skip("upstream conversion map unavailable")
    import re

    keys = set(re.findall(r'"([\w.]+)":\s*"[\w.]+"', src))
    if not keys:
        pytest.skip("upstream map shape changed")
    gained = keys & set(F._PEFT_MOE_NAMED_NOT_CONVERTED)
    assert not gained, f"now in the upstream map, so no longer safe to skip: {sorted(gained)}"


def test_the_moe_aware_map_wins_over_the_inert_donor():
    """The MoE-aware map must install first, or fused MoE adapters load unconverted."""
    src = inspect.getsource(F.fix_peft_transformers_weight_conversion_import)
    mine = src.index("_backfill_missing_conversion_symbols()")
    general = src.index("_backfill_missing_peft_symbols(_submodule)")
    assert mine < general, "the inert donor now runs first and wins the symbol"


def test_the_general_pass_does_not_overwrite_an_installed_stand_in():
    donor = F._PEFT_STUB_BUILDERS["transformers.conversion_mapping"]()
    assert isinstance(getattr(donor, "_MODEL_TO_CONVERSION_PATTERN", None), dict)
    src = inspect.getsource(F._backfill_missing_peft_symbols)
    assert "not hasattr(mod, s)" in src, "the general pass no longer gates on absence"
