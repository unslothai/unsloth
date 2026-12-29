# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""torch 2.13 / 2.14's Triton torch.bmm keeps the stock kernel when Triton's driver cannot be built (pytorch#196977)."""

import importlib.util
import inspect
import logging
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_FILE = Path(__file__).resolve().parents[1] / "unsloth" / "torch_native_fallback.py"


def _load():
    spec = importlib.util.spec_from_file_location("_torch_native_fallback_under_test", _FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Driver:
    def __init__(self, error = None):
        self.error, self.asked = error, 0

    @property
    def active(self):
        self.asked += 1
        if self.error is not None:
            raise self.error
        return object()


def _registry(fixed_upstream = False):
    """The parts of torch 2.13 / 2.14's torch/_native/registry.py that the fix uses."""

    def old(
        dsl_name,
        op_symbol,
        dispatch_key,
        cond,
        impl,
        *,
        unconditional_override = False,
    ):
        pass

    def new(
        dsl_name,
        op_symbol,
        dispatch_key,
        cond,
        impl,
        *,
        try_initialize_runtime = None,
    ):
        pass

    def node(
        dsl,
        cond,
        unconditional = False,
    ):
        return SimpleNamespace(dsl_name = dsl, cond_fn = cond, unconditional_override = unconditional)

    matches = lambda a, b: a == b
    registry = types.ModuleType("torch._native.registry")
    registry.register_op_override = new if fixed_upstream else old
    registry._filter_state = object()
    registry._graphs = {
        ("bmm", "CUDA"): [
            node("triton", matches),
            node("cutedsl", matches),
            node("triton", matches, True),
        ],
        ("topk", "CUDA"): [node("cutedsl", matches)],
    }
    registry.rebuilt = []
    registry._cleanup_and_reregister_graph = lambda op, key, graph, *, filter_state = None: (
        registry.rebuilt.append((op, key, filter_state))
    )
    registry.matches = matches
    return registry


@pytest.fixture
def setup(monkeypatch):
    def make(error = None, **kw):
        registry, driver = _registry(**kw), _Driver(error)
        native = types.ModuleType("torch._native")
        native.registry = registry
        runtime = types.ModuleType("triton.runtime")
        runtime.driver = driver
        triton = types.ModuleType("triton")
        triton.runtime = runtime
        torch = types.ModuleType("torch")
        torch._native = native
        torch.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        for name, module in {
            "torch": torch,
            "torch._native": native,
            "torch._native.registry": registry,
            "triton": triton,
            "triton.runtime": runtime,
        }.items():
            monkeypatch.setitem(sys.modules, name, module)
        return _load(), registry, driver, torch

    return make


def test_a_failed_driver_declines_only_the_conditional_triton_kernel_and_is_asked_once(
    setup, caplog
):
    error = subprocess.CalledProcessError(1, ["gcc"])
    module, registry, driver, _ = setup(error)
    assert module.fix_torch_native_triton_fallback() is True
    triton, cutedsl, unconditional = registry._graphs[("bmm", "CUDA")]
    assert registry.rebuilt == [("bmm", "CUDA", registry._filter_state)]
    assert cutedsl.cond_fn is registry.matches and unconditional.cond_fn is registry.matches
    assert driver.asked == 0, "nothing is probed at import"
    with caplog.at_level(logging.WARNING):
        assert triton.cond_fn(1, 2) is False and driver.asked == 0, "nor for another shape"
        assert [triton.cond_fn(1, 1) for _ in range(3)] == [False] * 3
    assert driver.asked == 1
    assert len(caplog.records) == 1 and "standard kernel" in caplog.records[0].getMessage()


def test_a_refusal_of_the_starting_process_is_not_asked_again(setup, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TRITON_REFUSED", "1")
    module, registry, driver, _ = setup()
    module.fix_torch_native_triton_fallback()
    condition = registry._graphs[("bmm", "CUDA")][0].cond_fn
    assert condition(1, 1) is False and driver.asked == 0


def test_a_driver_that_is_built_at_its_first_attribute_is_asked_for_one(setup):
    """Triton 3.2 to 3.4: `driver.active` is a proxy, and reading it alone builds nothing."""

    class Proxy:
        def __getattr__(self, name):
            raise RuntimeError("Failed to find C compiler.")

    module, *_ = setup()
    sys.modules["triton.runtime"].driver = SimpleNamespace(active = Proxy())
    assert module._driver_ready() is False


def test_a_working_driver_keeps_the_kernel_and_says_nothing(setup, caplog):
    module, registry, driver, _ = setup()
    module.fix_torch_native_triton_fallback()
    condition = registry._graphs[("bmm", "CUDA")][0].cond_fn
    with caplog.at_level(logging.WARNING):
        assert [condition(1, 1) for _ in range(3)] == [True] * 3
    assert driver.asked == 1 and not caplog.records


@pytest.mark.parametrize(
    "cc, error, says",
    [
        ("/no/such/cc", FileNotFoundError(2, "cc"), "CC='/no/such/cc'"),
        (sys.executable, subprocess.CalledProcessError(1, ["cc"]), "failed; reinstall it"),
        (sys.executable, OSError(28, "No space left on device"), "No space left on device"),
    ],
)
def test_the_message_names_the_actual_cause(monkeypatch, tmp_path, cc, error, says):
    module = _load()
    (tmp_path / "Python.h").touch()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CC", cc)
    monkeypatch.setattr(module.sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    assert says in module._what_is_missing(error)


@pytest.mark.parametrize(
    "tool, user, compiler, header, command",
    [
        ("apt-get", 1000, False, True, "sudo apt update && sudo apt install gcc"),
        ("apt-get", 0, False, True, "apt update && apt install gcc"),
        (
            "apt-get",
            1000,
            False,
            False,
            "sudo apt update && sudo apt install gcc python{0}.{1}-dev",
        ),
        ("apt-get", 1000, True, False, "sudo apt update && sudo apt install python{0}.{1}-dev"),
        ("dnf", 1000, False, False, "sudo dnf install gcc python{0}.{1}-devel"),
        ("zypper", 1000, False, False, "sudo zypper install gcc python{0}{1}-devel"),
        ("pacman", 1000, False, True, "sudo pacman -S gcc"),
        ("pacman without lists", 1000, False, True, "sudo pacman -Syu gcc"),
        (None, 1000, False, True, "install gcc"),
    ],
)
def test_one_line_has_the_command_of_this_linux(
    setup, monkeypatch, caplog, tmp_path, tool, user, compiler, header, command
):
    lists = [] if tool == "pacman without lists" else ["core.db"]
    there = {tool and tool.split()[0], "gcc" if compiler else None}
    if header:
        (tmp_path / "Python.h").touch()
    module, _, driver, _ = setup(RuntimeError("Failed to find C compiler."))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv("UNSLOTH_TRITON_REFUSED", raising = False)
    monkeypatch.setattr(module.os, "geteuid", lambda: user, raising = False)
    monkeypatch.setattr(module.shutil, "which", lambda name: name if name in there else None)
    monkeypatch.setattr("glob.glob", lambda path: lists)
    monkeypatch.setattr(module.sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    with caplog.at_level(logging.WARNING):
        assert [module._driver_ready() for _ in range(3)] == [False] * 3
    (record,) = caplog.records
    command = command.format(*sys.version_info)
    message = record.getMessage()
    assert message.startswith("Unsloth: Training is up to 5 times slower: ")
    if user and header and not compiler:
        command += " (without administrator rights: pip install ziglang)"
    assert message.endswith(
        f". Install {'it' if compiler else 'one'}: {command}, then start again."
    )


def test_a_zig_that_could_not_be_downloaded_is_a_missing_compiler(
    setup, monkeypatch, caplog, tmp_path
):
    (tmp_path / "Python.h").touch()
    module, *_ = setup(subprocess.CalledProcessError(1, ["unsloth-zig-cc"]))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CC", "/env/bin/unsloth-zig-cc")
    monkeypatch.delenv("UNSLOTH_TRITON_REFUSED", raising = False)
    monkeypatch.setattr(module.shutil, "which", lambda name: name if "zig" in name else None)
    monkeypatch.setattr(module.sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: None)
    with caplog.at_level(logging.WARNING):
        assert module._driver_ready() is False
    assert "no C compiler was found. Install one: " in caplog.text


def test_a_wrong_cc_is_named_before_the_missing_headers(setup, monkeypatch, caplog, tmp_path):
    module, *_ = setup(FileNotFoundError(2, "cc"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CC", "/no/such/cc")
    monkeypatch.delenv("UNSLOTH_TRITON_REFUSED", raising = False)
    monkeypatch.setattr(module.sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    with caplog.at_level(logging.WARNING):
        assert module._driver_ready() is False
    (record,) = caplog.records
    assert "CC='/no/such/cc' is not a program" in record.getMessage()


def test_a_registry_of_another_shape_is_left_alone_and_never_raises(setup):
    """A nightly may change these private names."""
    for graphs in (None, {}, {"bmm": []}, {("bmm", "CUDA"): [object()]}):
        module, registry, _, _ = setup()
        registry._graphs = graphs
        assert module.fix_torch_native_triton_fallback() is False
    for name in (
        "_graphs",
        "register_op_override",
        "_cleanup_and_reregister_graph",
        "_filter_state",
    ):
        module, registry, _, _ = setup()
        delattr(registry, name)
        assert module.fix_torch_native_triton_fallback() is False


def test_out_of_memory_is_raised_and_not_remembered(setup):
    module, registry, driver, torch = setup()
    module.fix_torch_native_triton_fallback()
    condition = registry._graphs[("bmm", "CUDA")][0].cond_fn
    for error in (MemoryError(), torch.OutOfMemoryError("CUDA out of memory")):
        driver.error = error
        with pytest.raises(type(error)):
            condition(1, 1)
    driver.error = None
    assert condition(1, 1) is True


def test_a_torch_with_the_upstream_fix_and_a_second_call_change_nothing(setup):
    module, registry, _, _ = setup(fixed_upstream = True)
    assert module.fix_torch_native_triton_fallback() is False
    assert registry.rebuilt == []
    module, registry, _, _ = setup()
    assert module.fix_torch_native_triton_fallback() is True
    assert module.fix_torch_native_triton_fallback() is False
    assert len(registry.rebuilt) == 1


def test_a_torch_without_native_kernels_is_left_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch._native", None)
    assert _load().fix_torch_native_triton_fallback() is False


def test_many_threads_at_once_ask_once_and_agree(setup, caplog):
    import threading
    import time

    module, registry, driver, _ = setup()

    class Slow(_Driver):
        @property
        def active(self):
            self.asked += 1
            time.sleep(0.2)
            raise RuntimeError("no compiler")

    slow = sys.modules["triton.runtime"].driver = Slow()
    module.fix_torch_native_triton_fallback()
    condition = registry._graphs[("bmm", "CUDA")][0].cond_fn
    start, answers = threading.Barrier(16), []

    def call():
        start.wait()
        answers.append(condition(1, 1))

    threads = [threading.Thread(target = call) for _ in range(16)]
    with caplog.at_level(logging.WARNING):
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert answers == [False] * 16
    assert slow.asked == 1 and len(caplog.records) == 1


def test_nothing_is_changed_where_torch_registered_no_triton_kernel(setup):
    """Mac, CPU builds, Windows without the ``triton`` distribution, and torch 2.12 (its nodes have no condition)."""
    module, registry, _, _ = setup()
    registry._graphs = {
        ("topk", "CUDA"): [SimpleNamespace(dsl_name = "cutedsl", unconditional_override = False)]
    }
    assert module.fix_torch_native_triton_fallback() is False
    registry._graphs = {
        ("bmm", "CUDA"): [SimpleNamespace(dsl_name = "triton", unconditional_override = False)]
    }
    assert module.fix_torch_native_triton_fallback() is False
    assert registry.rebuilt == []


def _real_registry():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    registry = pytest.importorskip("torch._native.registry")
    if "try_initialize_runtime" in inspect.signature(registry.register_op_override).parameters:
        pytest.skip(f"torch {torch.__version__} has the upstream fix")
    if not hasattr(registry._OverrideNode, "__dataclass_fields__") or (
        "cond_fn" not in registry._OverrideNode.__dataclass_fields__
    ):
        pytest.skip(f"torch {torch.__version__} has no such kernel")


_REAL = """
import importlib.util, json, sys, torch
from triton.runtime import driver
class Driver(type(driver)):
    @property
    def active(self):
        if not {works}:
            raise RuntimeError("no compiler")
        return self
driver.__class__ = Driver
from torch._native import registry
runs = []
def launch(a, b, *args, **kwargs):
    runs.append(1)
    return a * b
registry.register_op_override("triton", "aten", "bmm", "CPU", lambda a, b, *x, **k: a.shape[2] == 1, launch)
registry._cleanup_and_reregister_graph("bmm", "CPU", registry._graphs[("bmm", "CPU")])
if {fix}:
    spec = importlib.util.spec_from_file_location("fix", {file!r})
    module = sys.modules["fix"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.fix_torch_native_triton_fallback()
torch.manual_seed(0)
a, b = torch.randn(2, 8, 1), torch.randn(2, 1, 16)
"""


def _real(
    body,
    fix = True,
    works = True,
):
    code = _REAL.format(works = works, fix = fix, file = str(_FILE)) + body
    done = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.splitlines()[-1]


def test_disabling_and_enabling_through_torchs_own_switch_still_works():
    _real_registry()
    body = """
from torch.backends import python_native
def used():
    runs.clear()
    assert torch.allclose(torch.bmm(a, b), a * b)
    return bool(runs)
got = [used()]
python_native.triton.disable(); got.append(used())
python_native.triton.enable(); got.append(used())
with python_native.triton.disabled(): got.append(used())
got.append(used())
print(json.dumps(got))
"""
    assert _real(body) == "[true, false, true, false, true]"
    assert _real(body, works = False) == "[false, false, false, false, false]"


def test_a_switch_the_user_turned_off_before_stays_off():
    _real_registry()
    body = """
from torch.backends import python_native
python_native.triton.disable()
for node in registry._graphs[("bmm", "CPU")]: node.cond_fn = lambda a, b, *x, **k: True
assert module.fix_torch_native_triton_fallback()
torch.bmm(a, b)
print(len(runs))
"""
    assert _real(body) == "0"


def test_torch_compile_makes_the_same_graphs_as_without_the_fix():
    """The first driver check falls inside a traced router (torch 2.13), then a matmul in a compiled function."""
    _real_registry()
    body = """
import torch._dynamo
from torch._dynamo.utils import counters
eager = torch._dynamo.disable(lambda a, b: torch.bmm(a, b), recursive = False)
@torch.compile(backend = "eager")
def nested(a, b): return eager(a + 1, b).sum()
@torch.compile(backend = "aot_eager")
def whole(a, b): return (a @ b).sum()
a.requires_grad_()
for _ in range(4):
    nested(a, b).backward(); whole(a, b).backward()
print(json.dumps([dict(counters["stats"]), sum(counters["graph_break"].values()), len(counters["recompiles"]), len(runs)]))
"""
    assert _real(body, fix = True) == _real(body, fix = False)


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.parametrize("compiler", ["fails", "absent"])
def test_real_torch_and_triton_with_a_compiler_that_fails_or_is_absent(tmp_path, fix, compiler):
    """torch's own router and Triton's own driver build, with the outer-product override put on the CPU key."""
    _real_registry()
    if os.name == "nt":
        pytest.skip("runs a POSIX shell as the compiler")
    cc = tmp_path / "cc"
    if compiler == "fails":
        cc.write_text(
            '#!/bin/sh\necho "fatal error: Python.h: No such file or directory" >&2\nexit 1\n'
        )
        cc.chmod(0o755)
    code = f"""
import importlib.util, torch
import triton
from triton.backends import backends
for name, backend in backends.items():
    backend.driver.is_active = staticmethod(lambda name = name: name == "nvidia")
def launch(a, b, *args, **kwargs):
    from triton.runtime import driver
    driver.active
    return a * b
# not triton_utils: it registers nothing on a CPU build of torch
from torch._native import registry
registry.register_op_override("triton", "aten", "bmm", "CPU", lambda a, b, *x, **k: a.shape[2] == 1, launch)
registry._cleanup_and_reregister_graph("bmm", "CPU", registry._graphs[("bmm", "CPU")])
if {fix}:
    spec = importlib.util.spec_from_file_location("fix", {str(_FILE)!r})
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.fix_torch_native_triton_fallback()
a, b = torch.randn(2, 8, 1), torch.randn(2, 1, 16)
print("EQUAL", torch.equal(torch.bmm(a, b), a * b), torch.equal(a @ b, a * b))
"""
    env = {**os.environ, "CC": str(cc), "TRITON_CACHE_DIR": str(tmp_path / "cache")}
    env["TRITON_LIBCUDA_PATH"] = str(
        tmp_path
    )  # without a GPU driver Triton would stop before the compiler
    done = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    if fix:
        assert done.returncode == 0, done.stderr[-3000:]
        assert "EQUAL True True" in done.stdout
    else:
        assert done.returncode != 0
        assert "CalledProcessError" in done.stderr or "FileNotFoundError" in done.stderr
