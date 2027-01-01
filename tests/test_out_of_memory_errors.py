# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib
import os
import pathlib
import subprocess
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._decode_graphs as G
import unsloth.out_of_memory as O
from tests._card_errors import BROKEN_CARD, FULL_CARD, driver_error, full_card_errors
from unsloth.out_of_memory import is_out_of_memory, out_of_memory_errors

PACKAGE = pathlib.Path(unsloth.__file__).parent


def _which(error):
    try:
        raise error
    except out_of_memory_errors() as caught:
        assert caught is error
        return "full"
    except Exception:
        return "other"


@FULL_CARD
def test_a_full_card_is_recognized(full_card):
    error = full_card_errors()[full_card]
    assert is_out_of_memory(error) and _which(error) == "full"


def test_other_errors_are_not():
    errors = [driver_error(what) for what in BROKEN_CARD]
    errors += [RuntimeError("shape mismatch"), ValueError("CUDA out of memory"), KeyError("x")]
    errors += [
        RuntimeError("Triton Error [CUDA]: out of resource: shared memory"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 8 bytes."),
        RuntimeError("the sandbox of this reward function ran out of memory"),
        MemoryError("out of memory"),
    ]
    for error in errors:
        assert not is_out_of_memory(error) and _which(error) == "other", error
    assert is_out_of_memory(None) is False


def test_other_texts_of_a_full_card():
    for text in (
        "Triton Error [CUDA]: out of memory",
        "Triton Error [HIP]: out of memory",
        "HIP error: out of memory",
        "MPS backend out of memory (MPS allocated: 1 GB)",
        "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
        "CUDA driver error: Code: 2, CUDA_ERROR_OUT_OF_MEMORY",
        "hipErrorOutOfMemory",
    ):
        assert is_out_of_memory(RuntimeError(text)), text


def _failed_compile(inner):
    from torch._dynamo.exc import BackendCompilerFailed
    def inductor(graph, inputs):
        pass

    try:
        return BackendCompilerFailed(inductor, inner, None)
    except TypeError:  # torch 2.6
        return BackendCompilerFailed(inductor, inner)


@FULL_CARD
def test_a_failed_compile_is_left_to_its_own_handlers(full_card, monkeypatch):
    import unsloth.models._block_compile as B

    error = _failed_compile(full_card_errors()[full_card])
    assert _which(error) == "other"

    def compiled(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch, "compile", lambda *args, **kwargs: compiled)
    monkeypatch.setattr(B, "_install_cpp_wrapper_param_fix", lambda: True)
    monkeypatch.setattr(B, "_CPP_WRAPPER_BROKEN", [])
    monkeypatch.setattr(B, "_CPP_WRAPPER_PROBED", {})
    assert B._cpp_wrapper_probe(torch.device("cpu")) == B._CPP_WRAPPER_PROBE_OOM


@FULL_CARD
def test_prefix_grouper_raises_what_the_compile_wrapped(full_card, monkeypatch):
    P = pytest.importorskip("unsloth.utils.prefix_grouper_kernel")
    inner = full_card_errors()[full_card]

    def run(*args, **kwargs):
        raise _failed_compile(inner)

    monkeypatch.setattr(P, "_small_smem_skip_reason", lambda q: None)
    monkeypatch.setattr(P, "get_block_mask", lambda *args, **kwargs: None)
    monkeypatch.setattr(P, "_run_flex", run)
    q = torch.zeros(1, 1, 2, 2)
    with pytest.raises(type(inner)) as raised:
        P._checked_first_call(q, q, q, None, 1, False, None, 2, 2, (0,) * 8)
    assert raised.value is inner


def test_an_error_raised_while_handling_a_full_card_is_judged_by_itself():
    with pytest.raises(KeyError):
        try:
            raise driver_error("out of memory")
        except RuntimeError:
            try:
                raise KeyError("x")
            except out_of_memory_errors():
                pytest.fail("a KeyError is no full card")


def test_a_generator_and_a_thread_judge_their_own_error():
    from concurrent.futures import ThreadPoolExecutor
    def generator():
        try:
            yield 1
            raise driver_error("out of memory")
        except out_of_memory_errors():
            yield "full"

    with ThreadPoolExecutor(1) as pool:
        try:
            raise KeyError("x")
        except KeyError:
            assert list(generator()) == [1, "full"]
            assert pool.submit(_which, driver_error("out of memory")).result() == "full"
            assert pool.submit(_which, ValueError("x")).result() == "other"
            assert out_of_memory_errors() == (O._OUT_OF_MEMORY,)


def test_the_check_adds_no_graph_break_and_no_recompile():
    from torch._dynamo.testing import CompileCounter

    def step(x):
        try:
            return x.sin() + 1
        except out_of_memory_errors():
            raise
        except Exception:
            return x

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(step, backend = counter, fullgraph = True)
    for _ in range(3):
        x = torch.randn(4)
        assert torch.equal(compiled(x), step(x))
    assert counter.frame_count == 1


class _Kernel:
    loads = []

    def __init__(self):
        self.module = None

    def _init_handles(self):
        if self.module is None:
            error = self.loads.pop(0)
            if error is not None:
                raise error
            self.module = "loaded"


@pytest.fixture
def triton_loads(monkeypatch):
    compiler = types.ModuleType("triton.compiler")
    compiler.CompiledKernel = type("CompiledKernel", (_Kernel,), {"loads": []})
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.compiler", compiler)
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    O.load_triton_kernels_on_a_full_card()
    once = compiler.CompiledKernel._init_handles
    O.load_triton_kernels_on_a_full_card()
    assert compiler.CompiledKernel._init_handles is once
    return compiler.CompiledKernel, emptied


FULL = "Triton Error [CUDA]: out of memory"


def test_a_triton_kernel_loads_again_on_a_full_card(triton_loads):
    CompiledKernel, emptied = triton_loads
    CompiledKernel.loads[:] = [RuntimeError(FULL), None]
    kernel = CompiledKernel()
    for _ in range(3):
        kernel._init_handles()
    assert kernel.module == "loaded" and len(emptied) == 1


def test_a_card_that_stays_full_ends_the_load(triton_loads, monkeypatch):
    CompiledKernel, emptied = triton_loads
    CompiledKernel.loads[:] = [RuntimeError(FULL)] * 3
    with pytest.raises(RuntimeError, match = "out of memory"):
        CompiledKernel()._init_handles()
    assert len(CompiledKernel.loads) == 1 and len(emptied) == 1
    # Freed memory is not recorded into a CUDA graph.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match = "out of memory"):
        CompiledKernel()._init_handles()
    assert not CompiledKernel.loads and len(emptied) == 1


def test_a_kernel_that_did_not_load_is_not_taken_for_loaded(triton_loads):
    CompiledKernel, _ = triton_loads
    CompiledKernel.loads[:] = [RuntimeError(FULL)] * 2 + [None]
    kernel = CompiledKernel()
    kernel._run = (
        "launcher"  # Triton 3.5+ sets it before the load and tries no second one while it is there
    )
    with pytest.raises(RuntimeError, match = "out of memory"):
        kernel._init_handles()
    assert kernel._run is None
    kernel._init_handles()
    assert kernel.module == "loaded"


def test_without_cuda_the_cards_own_error_is_raised(triton_loads, monkeypatch):
    CompiledKernel, emptied = triton_loads
    error = torch.cuda.OutOfMemoryError("XPU out of memory.")
    CompiledKernel.loads[:] = [error]

    def no_cuda():
        raise RuntimeError("no CUDA in this build")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", no_cuda)
    with pytest.raises(torch.cuda.OutOfMemoryError) as raised:
        CompiledKernel()._init_handles()
    assert raised.value is error and not emptied


def test_other_load_errors_are_raised_at_once(triton_loads):
    CompiledKernel, emptied = triton_loads
    CompiledKernel.loads[:] = [RuntimeError("Triton Error [CUDA]: device kernel image is invalid")]
    with pytest.raises(RuntimeError, match = "image is invalid"):
        CompiledKernel()._init_handles()
    assert not emptied


def test_the_retry_of_unsloth_zoo_is_not_wrapped_again(triton_loads):
    CompiledKernel, _ = triton_loads

    def zoo_retry(self):
        pass

    zoo_retry._unsloth_loads_again = True
    CompiledKernel._init_handles = zoo_retry
    O.load_triton_kernels_on_a_full_card()
    assert CompiledKernel._init_handles is zoo_retry


def test_tritons_own_kernel_class_is_covered():
    compiler = pytest.importorskip("triton.compiler")
    assert compiler.CompiledKernel._init_handles._unsloth_loads_again


def _files_with_a_stand_in():
    text = "# loaded by its path, without the package"
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if text in source and "out_of_memory import" in source:
            yield path.relative_to(PACKAGE.parent).with_suffix("").as_posix().replace("/", ".")


@pytest.mark.parametrize("name", list(_files_with_a_stand_in()))
def test_an_installed_file_uses_the_shared_test(name):
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        if (error.name or "").startswith("unsloth"):
            raise
        pytest.skip(str(error))
    used = [
        vars(module)[n] for n in ("is_out_of_memory", "out_of_memory_errors") if hasattr(module, n)
    ]
    if name == "unsloth.models.inkling2":  # imported inside its function
        assert (
            not used
            and importlib.util.resolve_name("..out_of_memory", module.__package__) == O.__name__
        )
        return
    assert used and all(f is getattr(O, f.__name__) for f in used)


def test_the_light_stand_in_of_bitsandbytes_does_not_import_unsloth():
    """Studio's image server runs it: `import unsloth` would patch its transformers."""
    code = """
import sys, types
package = types.ModuleType("bitsandbytes")
package.__path__ = [sys.argv[1]]
sys.modules["bitsandbytes"] = package
from bitsandbytes import _quantize as Q
assert not Q.triton_failed(RuntimeError("Triton Error [CUDA]: out of memory"))
assert Q.triton_failed(RuntimeError("no compiler"))
assert "unsloth" not in sys.modules
"""
    env = {**os.environ, "UNSLOTH_BNB_SHIM_LIGHT": "1"}
    shim = str(PACKAGE / "bnb_shim" / "bitsandbytes")
    done = subprocess.run(
        [sys.executable, "-c", code, shim], env = env, capture_output = True, text = True
    )
    assert done.returncode == 0, done.stderr


def _generate(error, calls):
    def generate():
        calls.append(G.enabled())
        if len(calls) == 1:
            raise error
        return "answer"

    return generate


@FULL_CARD
def test_generate_tries_again_on_a_full_card(full_card, monkeypatch):
    monkeypatch.setattr(G, "graphable", lambda model: True)
    monkeypatch.setattr(G, "_OOM_WARNED", True)
    calls = []
    generate = _generate(full_card_errors()[full_card], calls)
    with G.generate_scope():
        out = G.generate_with_fallback(torch.nn.Linear(1, 1), generate, True, (), {})
    assert out == "answer" and len(calls) == 2 and calls[1] is False


@pytest.mark.parametrize("what", BROKEN_CARD)
def test_generate_raises_a_broken_card_unchanged(what, monkeypatch):
    monkeypatch.setattr(G, "graphable", lambda model: True)
    error, calls = driver_error(what), []
    with G.generate_scope(), pytest.raises(RuntimeError) as raised:
        G.generate_with_fallback(torch.nn.Linear(1, 1), _generate(error, calls), True, (), {})
    assert raised.value is error and len(calls) == 1


def _names_pytorchs_error(node):
    return any(
        isinstance(n, ast.Attribute) and n.attr == "OutOfMemoryError" for n in ast.walk(node)
    )


def test_no_place_looks_for_pytorchs_error_alone():
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "out_of_memory.py":
            continue
        source = path.read_text(encoding = "utf-8")
        if "OutOfMemoryError" not in source:
            continue
        tree = ast.parse(source)
        # The stand-in of a file loaded by its path, without the package.
        stand_ins = {
            id(n)
            for f in ast.walk(tree)
            if isinstance(f, ast.FunctionDef) and f.name == "is_out_of_memory"
            for n in ast.walk(f)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                bad = _names_pytorchs_error(node.type)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance":
                bad = id(node) not in stand_ins and _names_pytorchs_error(node.args[1])
            else:
                continue
            if bad:
                found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not found, (
        f"{', '.join(found)}: torch.OutOfMemoryError misses the errors of the driver and cuBLAS. Write "
        "`except out_of_memory_errors():` or `if is_out_of_memory(error):`, both from unsloth/out_of_memory.py."
    )
