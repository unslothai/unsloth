# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import functools
import os
import pathlib
import subprocess
import sys
import textwrap
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_INIT = _ROOT / "unsloth" / "__init__.py"
_SOURCE = _INIT.read_text(encoding = "utf-8")

_BROKEN_TF = "raise ImportError(\"cannot import name 'runtime_version' from 'google.protobuf'\")\n"


def _fake_tensorflow(tmp_path):
    """Transformers' _tf_available needs a find_spec hit and an installed version >= 2, hence METADATA."""
    site = tmp_path / "fakesite"
    package = site / "tensorflow"
    package.mkdir(parents = True)
    (package / "__init__.py").write_text(_BROKEN_TF, encoding = "utf-8")
    dist = site / "tensorflow-2.20.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tensorflow\nVersion: 2.20.0\n",
        encoding = "utf-8",
    )
    return site


def _working_tensorflow(tmp_path):
    site = tmp_path / "worksite"
    package = site / "tensorflow"
    package.mkdir(parents = True)
    (package / "__init__.py").write_text('__version__ = "2.20.0"\n', encoding = "utf-8")
    dist = site / "tensorflow-2.20.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tensorflow\nVersion: 2.20.0\n",
        encoding = "utf-8",
    )
    return site


# An inherited USE_TORCH=1 forces _tf_available False.
_BACKEND_ENV = ("USE_TF", "USE_FLAX", "USE_TORCH", "FORCE_TF_AVAILABLE")


def _run(
    code,
    site = None,
    **env,
):
    path = [str(_ROOT)] + ([str(site)] if site is not None else [])
    if os.environ.get("PYTHONPATH"):
        path.append(os.environ["PYTHONPATH"])
    clean = {k: v for k, v in os.environ.items() if k not in _BACKEND_ENV}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output = True,
        text = True,
        env = dict(clean, PYTHONPATH = os.pathsep.join(path), **env),
        timeout = 900,
    )


@functools.cache
def _unsloth_is_importable():
    return _run("import unsloth").returncode == 0


def _needs_unsloth():
    if not _unsloth_is_importable():
        pytest.skip("unsloth is not importable in this environment")


_V4_ONLY = ("_tf_available", "_flax_available", "USE_TF")


@functools.cache
def _v4_names():
    """Transformers 5.x dropped these v4-only names, so reading one there raises AttributeError."""
    out = _run(
        """
        from transformers.utils import import_utils
        for name in {names!r}:
            print("HAS", name, hasattr(import_utils, name))
        """.format(names = _V4_ONLY),
    )
    if out.returncode != 0:
        return {}
    found = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "HAS" and parts[1] in _V4_ONLY:
            found[parts[1]] = parts[2] == "True"
    return found


def _needs_v4_flag(name):
    if not _v4_names().get(name, False):
        pytest.skip(f"transformers here has no import_utils.{name} (5.x dropped TF/Flax)")


def _exec_guard(modules, environ):
    scope = {
        "os": types.SimpleNamespace(environ = environ),
        "sys": types.SimpleNamespace(modules = modules),
    }
    exec(ast.unparse(_guard_block()), scope)


def _guard_block():
    for node in ast.parse(_SOURCE).body:
        if not isinstance(node, ast.If):
            continue
        if "transformers" in ast.unparse(node.test) and "sys.modules" in ast.unparse(node.test):
            return node
    return None


def test_the_backends_are_opted_out_of_before_transformers_loads():
    block = _guard_block()
    assert block is not None, "the opt-out block is gone"
    environ = {}
    _exec_guard({}, environ)
    assert environ.get("USE_TF") == "0"
    assert environ.get("USE_FLAX") == "0"
    # It has to sit above every `transformers` import here, or it is a no-op.
    first_import = min(
        (
            node.lineno
            for node in ast.walk(ast.parse(_SOURCE))
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers")
        ),
        default = 10**9,
    )
    assert block.lineno < first_import


@pytest.mark.parametrize("value", ["1", "true", "YES", "On"])
def test_an_explicit_choice_is_never_overwritten(value):
    environ = {"USE_TF": value, "USE_FLAX": value}
    _exec_guard({}, environ)
    assert environ["USE_TF"] == value
    assert environ["USE_FLAX"] == value


@pytest.mark.parametrize("value", ["AUTO", "auto", "Auto"])
def test_auto_is_overwritten_because_transformers_reads_it_as_enabled(value):
    """Transformers reads AUTO as enabled, so setdefault would not do."""
    environ = {"USE_TF": value, "USE_FLAX": value}
    _exec_guard({}, environ)
    assert environ["USE_TF"] == "0"
    assert environ["USE_FLAX"] == "0"


def test_force_tf_available_alone_counts_as_an_opt_in():
    """USE_TF=1 also disables PyTorch, so FORCE_TF_AVAILABLE is what a real user sets."""
    environ = {"FORCE_TF_AVAILABLE": "1"}
    _exec_guard({}, environ)
    assert environ.get("USE_TF") != "0", environ


def test_a_value_that_means_off_is_normalised_rather_than_preserved():
    environ = {"USE_TF": "0", "USE_FLAX": "false"}
    _exec_guard({}, environ)
    assert environ["USE_TF"] == "0"
    assert environ["USE_FLAX"] == "0"


@pytest.mark.parametrize("value", ["0", "1"])
def test_transformers_reads_the_variable_from_the_environment(value):
    _needs_v4_flag("USE_TF")
    env = dict(os.environ, USE_TF = value)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from transformers.utils import import_utils; print(import_utils.USE_TF)",
        ],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
    )
    if out.returncode != 0:
        pytest.skip(f"transformers not importable here: {out.stderr.strip()[:200]}")
    assert out.stdout.strip() == value


def test_the_variables_are_written_even_once_transformers_is_loaded():
    """Harmless after a full import, but a partial import needs them; the branch can't tell."""
    environ = {}
    _exec_guard({"transformers": object()}, environ)
    assert environ == {"USE_TF": "0", "USE_FLAX": "0"}


def test_the_environment_branch_honours_an_already_imported_backend():
    for modules, expected in (
        ({}, {"USE_TF": "0", "USE_FLAX": "0"}),
        ({"tensorflow": object()}, {"USE_FLAX": "0"}),
        ({"jax": object()}, {"USE_TF": "0"}),
        ({"flax": object()}, {"USE_TF": "0"}),
        ({"tensorflow": object(), "flax": object()}, {}),
    ):
        environ = {}
        _exec_guard(dict(modules), environ)
        assert environ == expected, modules


def test_a_broken_backend_still_loses_when_transformers_came_first(tmp_path):
    _needs_unsloth()
    out = _run(
        """
        import transformers
        from transformers.utils import import_utils
        assert getattr(import_utils, "_tf_available", None) is not False, \\
            "the fake tensorflow was not detected"
        import sys, unsloth
        print("TF_LOADED", "tensorflow" in sys.modules)
        print("TF_AVAILABLE", getattr(import_utils, "_tf_available", "ABSENT"))
        """,
        site = _fake_tensorflow(tmp_path),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "TF_LOADED False" in out.stdout, out.stdout
    if _v4_names().get("_tf_available"):
        assert "TF_AVAILABLE False" in out.stdout, out.stdout
    else:
        assert "TF_AVAILABLE ABSENT" in out.stdout, out.stdout


def test_the_environment_path_still_covers_the_transformers_not_loaded_case(tmp_path):
    _needs_unsloth()
    # getattr because Transformers 5.x has no USE_TF flag.
    out = _run(
        """
        import unsloth, os, sys
        from transformers.utils import import_utils
        print("ENV_USE_TF", os.environ.get("USE_TF"))
        print("USE_TF", getattr(import_utils, "USE_TF", "ABSENT"))
        print("TF_LOADED", "tensorflow" in sys.modules)
        """,
        site = _fake_tensorflow(tmp_path),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "ENV_USE_TF 0" in out.stdout, out.stdout
    assert "TF_LOADED False" in out.stdout, out.stdout
    if _v4_names().get("USE_TF"):
        assert "USE_TF 0" in out.stdout, out.stdout


def _run_env_branch(tmp_path, preamble, site, **env):
    """Leaving TF on needs a genuine tf.keras."""
    guard = tmp_path / "env_guard.py"
    guard.write_text(ast.unparse(_guard_block()), encoding = "utf-8")
    return _run(
        f"""
        import os, sys
        {preamble}
        assert "transformers" not in sys.modules, "the env-var branch needs it absent"
        exec(open({str(guard)!r}).read())
        print("ENV_USE_TF", os.environ.get("USE_TF"))
        print("ENV_USE_FLAX", os.environ.get("USE_FLAX"))
        """,
        site = site,
        **env,
    )


def test_an_imported_backend_is_not_opted_out_when_transformers_comes_later(tmp_path):
    site = _working_tensorflow(tmp_path)
    out = _run_env_branch(tmp_path, "import tensorflow", site)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "ENV_USE_TF None" in out.stdout, out.stdout
    assert "ENV_USE_FLAX 0" in out.stdout, out.stdout
    if _v4_names().get("_tf_available"):
        probe = _run(
            """
            from transformers.utils import import_utils
            print("TF_AVAILABLE", getattr(import_utils, "_tf_available", "ABSENT"))
            """,
            site = site,
        )
        assert probe.returncode == 0, probe.stderr[-3000:]
        assert "TF_AVAILABLE True" in probe.stdout, probe.stdout


def test_a_broken_uninvolved_backend_is_still_opted_out(tmp_path):
    out = _run_env_branch(tmp_path, "", _fake_tensorflow(tmp_path))
    assert out.returncode == 0, out.stderr[-3000:]
    assert "ENV_USE_TF 0" in out.stdout, out.stdout
    assert "ENV_USE_FLAX 0" in out.stdout, out.stdout


def _run_guard(tmp_path, preamble, **env):
    _needs_v4_flag("_tf_available")
    guard = tmp_path / "guard.py"
    guard.write_text(ast.unparse(_guard_block()), encoding = "utf-8")
    return _run(
        f"""
        import os, sys, types, transformers
        from transformers.utils import import_utils
        print("BEFORE", import_utils._tf_available)
        {preamble}
        exec(open({str(guard)!r}).read())
        print("AFTER", import_utils._tf_available)
        """,
        site = _fake_tensorflow(tmp_path),
        **env,
    )


def test_an_explicit_opt_in_keeps_the_backend(tmp_path):
    out = _run_guard(tmp_path, "", FORCE_TF_AVAILABLE = "1")
    assert out.returncode == 0, out.stderr[-3000:]
    assert "BEFORE True" in out.stdout and "AFTER True" in out.stdout, out.stdout


def test_a_backend_already_in_use_is_left_alone(tmp_path):
    out = _run_guard(tmp_path, 'sys.modules["tensorflow"] = types.ModuleType("tensorflow")')
    assert out.returncode == 0, out.stderr[-3000:]
    assert "BEFORE True" in out.stdout and "AFTER True" in out.stdout, out.stdout


def test_the_cached_flag_is_cleared_against_a_real_transformers(tmp_path):
    out = _run_guard(tmp_path, "")
    assert out.returncode == 0, out.stderr[-3000:]
    assert "BEFORE True" in out.stdout and "AFTER False" in out.stdout, out.stdout


def test_an_opt_in_that_was_consumed_and_restored_still_counts(tmp_path):
    out = _run_guard(
        tmp_path,
        'del os.environ["FORCE_TF_AVAILABLE"]',
        FORCE_TF_AVAILABLE = "1",
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "BEFORE True" in out.stdout and "AFTER True" in out.stdout, out.stdout


def test_transformers_5x_has_neither_flag_and_nothing_raises():
    import_utils = types.ModuleType("transformers.utils.import_utils")
    modules = {
        "transformers": types.ModuleType("transformers"),
        "transformers.utils.import_utils": import_utils,
    }
    _exec_guard(modules, {})
    assert not hasattr(import_utils, "_tf_available")
    assert not hasattr(import_utils, "_flax_available")


@pytest.mark.parametrize(
    "case",
    [
        test_an_explicit_opt_in_keeps_the_backend,
        test_a_backend_already_in_use_is_left_alone,
        test_the_cached_flag_is_cleared_against_a_real_transformers,
        test_an_opt_in_that_was_consumed_and_restored_still_counts,
        test_transformers_reads_the_variable_from_the_environment,
    ],
)
def test_the_v4_only_cases_skip_on_transformers_5x(monkeypatch, tmp_path, case):
    monkeypatch.setattr(sys.modules[__name__], "_v4_names", dict)
    kwargs = {"tmp_path": tmp_path} if "tmp_path" in case.__code__.co_varnames else {"value": "0"}
    with pytest.raises(pytest.skip.Exception) as caught:
        case(**kwargs)
    assert "5.x dropped TF/Flax" in str(caught.value)


def test_a_partly_imported_transformers_still_gets_the_variables():
    environ = {}
    _exec_guard({"transformers": types.ModuleType("transformers")}, environ)
    assert environ == {"USE_TF": "0", "USE_FLAX": "0"}


@pytest.mark.parametrize(
    "case",
    [
        ({"USE_TF": "1"}, {"USE_TF": "1", "USE_FLAX": "0"}),
        ({"FORCE_TF_AVAILABLE": "yes"}, {"FORCE_TF_AVAILABLE": "yes", "USE_FLAX": "0"}),
        ({"USE_FLAX": "ON"}, {"USE_FLAX": "ON", "USE_TF": "0"}),
        ({"USE_TF": "AUTO"}, {"USE_TF": "0", "USE_FLAX": "0"}),
    ],
)
def test_the_partial_window_write_still_obeys_every_opt_in(case):
    environ, expected = dict(case[0]), case[1]
    _exec_guard({"transformers": types.ModuleType("transformers")}, environ)
    assert environ == expected


def test_the_partial_window_write_leaves_an_imported_backend_alone():
    for modules, expected in (
        ({"tensorflow": object()}, {"USE_FLAX": "0"}),
        ({"jax": object()}, {"USE_TF": "0"}),
        ({"tensorflow": object(), "flax": object()}, {}),
    ):
        environ = {}
        _exec_guard(dict(modules, transformers = types.ModuleType("transformers")), environ)
        assert environ == expected, modules


def test_a_cached_opt_in_also_blocks_the_partial_window_write():
    import_utils = types.ModuleType("transformers.utils.import_utils")
    import_utils.USE_JAX = "1"
    import_utils.FORCE_TF_AVAILABLE = "1"
    environ = {}
    _exec_guard(
        {"transformers": object(), "transformers.utils.import_utils": import_utils},
        environ,
    )
    assert environ == {}


def test_the_subprocess_environment_drops_every_backend_variable(monkeypatch):
    # Spelled out, so shortening `_BACKEND_ENV` fails here.
    names = ("USE_TF", "USE_FLAX", "USE_TORCH", "FORCE_TF_AVAILABLE")
    for name in names:
        monkeypatch.setenv(name, "1")
    out = _run(
        """
        import os
        for name in {names!r}:
            print("ENV", name, os.environ.get(name))
        """.format(names = names),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    for name in names:
        assert f"ENV {name} None" in out.stdout, out.stdout


def test_the_flags_are_cleared_only_when_the_backend_is_unused():
    import_utils = types.ModuleType("transformers.utils.import_utils")
    import_utils._tf_available = True
    import_utils._flax_available = True
    modules = {"transformers": object(), "transformers.utils.import_utils": import_utils}
    _exec_guard(modules, {})
    assert import_utils._tf_available is False
    assert import_utils._flax_available is False
    import_utils._flax_available = True
    _exec_guard(dict(modules, jax = object()), {})
    assert import_utils._flax_available is True
    import_utils._flax_available = True
    _exec_guard(modules, {"USE_FLAX": "yes"})
    assert import_utils._flax_available is True
    for _var in ("USE_TF", "FORCE_TF_AVAILABLE"):
        import_utils._tf_available = True
        _exec_guard(modules, {_var: "1"})
        assert import_utils._tf_available is True, _var
    import_utils._tf_available = True
    _exec_guard(dict(modules, tensorflow = object()), {})
    assert import_utils._tf_available is True


def test_the_snapshot_transformers_kept_counts_as_an_opt_in():
    """USE_FLAX is stored as USE_JAX in the snapshot."""
    import_utils = types.ModuleType("transformers.utils.import_utils")
    modules = {"transformers": object(), "transformers.utils.import_utils": import_utils}
    for flag, cached in (
        ("_tf_available", "USE_TF"),
        ("_tf_available", "FORCE_TF_AVAILABLE"),
        ("_flax_available", "USE_JAX"),
    ):
        setattr(import_utils, flag, True)
        setattr(import_utils, cached, "1")
        _exec_guard(modules, {})
        assert getattr(import_utils, flag) is True, cached
        delattr(import_utils, cached)


def test_the_default_snapshot_is_not_an_opt_in():
    import_utils = types.ModuleType("transformers.utils.import_utils")
    import_utils._tf_available = True
    import_utils._flax_available = True
    import_utils.USE_TF = "AUTO"
    import_utils.FORCE_TF_AVAILABLE = "AUTO"
    import_utils.USE_JAX = "AUTO"
    _exec_guard({"transformers": object(), "transformers.utils.import_utils": import_utils}, {})
    assert import_utils._tf_available is False
    assert import_utils._flax_available is False


def test_the_snapshot_is_overwritten_while_import_utils_is_mid_body():
    """Lines 102-104 of import_utils copy the variables; lines 264 / 355 set the flags."""
    import_utils = types.ModuleType("transformers.utils.import_utils")
    import_utils.USE_TF = "AUTO"
    import_utils.FORCE_TF_AVAILABLE = "AUTO"
    import_utils.USE_JAX = "AUTO"
    _exec_guard({"transformers": object(), "transformers.utils.import_utils": import_utils}, {})
    assert import_utils.USE_TF == "0"
    assert import_utils.USE_JAX == "0"
    for modules, environ, kept in (
        ({"tensorflow": object()}, {}, "USE_TF"),
        ({"jax": object()}, {}, "USE_JAX"),
        ({}, {"USE_TF": "1"}, "USE_TF"),
        ({}, {"FORCE_TF_AVAILABLE": "1"}, "USE_TF"),
        ({}, {"USE_FLAX": "1"}, "USE_JAX"),
    ):
        import_utils.USE_TF = import_utils.USE_JAX = "AUTO"
        _exec_guard(
            dict(
                modules,
                **{"transformers": object(), "transformers.utils.import_utils": import_utils},
            ),
            dict(environ),
        )
        assert getattr(import_utils, kept) == "AUTO", (modules, environ)


def test_a_broken_backend_loses_inside_the_real_import_utils_window(tmp_path):
    _needs_v4_flag("USE_TF")
    out = _run(
        """
        import ast, pathlib, sys, types
        from transformers.utils import import_utils as real

        source = pathlib.Path(real.__file__).read_text(encoding = "utf-8")
        head, tail = source.split("\\n_torch_available = False", 1)
        tail = "\\n_torch_available = False" + tail
        assert "USE_TF = os.environ" in head and "_tf_available = False" in tail

        # Republish Transformers as a package that has only got as far as the top
        # of `import_utils`, keeping the real __path__ so its own imports resolve.
        package = pathlib.Path(real.__file__).parent
        for name in [n for n in sys.modules if n == "transformers" or n.startswith("transformers.")]:
            del sys.modules[name]
        for name, path in (("transformers", package.parent), ("transformers.utils", package)):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
        window = types.ModuleType("transformers.utils.import_utils")
        window.__file__ = str(real.__file__)
        window.__package__ = "transformers.utils"
        sys.modules["transformers.utils.import_utils"] = window
        exec(compile(head, real.__file__, "exec"), window.__dict__)
        print("WINDOW", window.USE_TF, hasattr(window, "_tf_available"))

        block = None
        for node in ast.parse(pathlib.Path({root!r}, "unsloth", "__init__.py").read_text()).body:
            if isinstance(node, ast.If) and "sys.modules" in ast.unparse(node.test):
                block = node
                break
        import os
        exec(compile(ast.unparse(block), "<guard>", "exec"), {{"os": os, "sys": sys}})

        exec(compile(tail, real.__file__, "exec"), window.__dict__)
        print("TF", window.__dict__["_tf_available"])
        """.format(root = str(_ROOT)),
        site = _fake_tensorflow(tmp_path),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "WINDOW AUTO False" in out.stdout, out.stdout
    assert "TF False" in out.stdout, out.stdout
