"""Constants the int8 activation quantization caches must not be built inside a graphed block (cudagraph trees
then find an untracked live block in their pool), and a cudagraph tree runtime error turns block graphs off
instead of demoting the block's compile mode. CPU only."""

import math

import pytest
import torch

from unsloth.kernels import int8_lora as IL
from unsloth.models import _block_compile as bc


@pytest.fixture
def clean_consts(monkeypatch):
    monkeypatch.setattr(IL, "_HADAMARD", {})
    monkeypatch.setattr(IL, "_SM75_CONST", {})


def _reference(dtype):
    m = torch.ones((1, 1), dtype = torch.float64)
    while m.shape[0] < IL.GROUP:
        m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
    return m.to(dtype)


def test_hadamard_cached_outside_graph_pool(clean_consts):
    h = IL._hadamard_pm1(torch.device("cpu"), torch.bfloat16)
    assert torch.equal(h.double(), _reference(torch.float64))
    assert IL._hadamard_pm1("cpu", torch.bfloat16) is h
    assert IL._hadamard_pm1("cpu", torch.bfloat16) is h
    assert {id(v) for v in IL._HADAMARD.values()} == {id(h)}


def test_hadamard_not_cached_inside_graph_pool(clean_consts, monkeypatch):
    monkeypatch.setattr(IL, "_in_graph_pool", lambda device: True)
    h = IL._hadamard_pm1(torch.device("cpu"), torch.bfloat16)
    assert torch.equal(h.double(), _reference(torch.float64))
    assert IL._HADAMARD == {}
    c = IL._sm75_const("c", torch.device("cpu"), torch.float32, 256)
    assert torch.equal(c, torch.full((256,), math.sqrt(IL.GROUP)))
    hs = IL._sm75_const("h", torch.device("cpu"), torch.float16)
    assert torch.allclose(hs.double(), _reference(torch.float64) / IL.GROUP)
    assert IL._SM75_CONST == {} and IL._HADAMARD == {}


def test_in_graph_pool_false_on_cpu():
    assert IL._in_graph_pool(torch.device("cpu")) is False


@pytest.mark.parametrize("cublas", [False, True])
def test_weight_quantization_warms_activation_consts(clean_consts, monkeypatch, cublas):
    """The first activation quantization runs inside the first graphed block: its constants must exist by then."""
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(IL, "_in_graph_pool", lambda device: False)
    monkeypatch.setattr(IL, "_arch", lambda device: type("A", (), {"cublas": cublas})())
    monkeypatch.setattr(IL, "_ROCM", False)
    built = []

    def fake_hadamard(device, dtype):
        built.append(("H", device, dtype))
        return IL._HADAMARD.setdefault((device, dtype), torch.ones(IL.GROUP, IL.GROUP, dtype = dtype))

    monkeypatch.setattr(IL, "_hadamard_pm1", fake_hadamard)
    monkeypatch.setattr(
        IL, "_sm75_const", lambda kind, device, dtype, n = 0: built.append((kind, device, dtype, n))
    )
    IL._warm_activation_consts(dev, 4096)
    assert ("H", dev, torch.bfloat16) in built and ("H", dev, torch.float16) in built
    sm75 = {b for b in built if b[0] != "H"}
    if cublas:
        assert ("c", dev, torch.float32, 4096) in sm75
        assert {("h", dev, torch.bfloat16, 0), ("hT", dev, torch.float16, 0)} <= sm75
    else:
        assert sm75 == set()


def test_warm_skipped_on_cpu_and_inside_graph_pool(clean_consts, monkeypatch):
    IL._warm_activation_consts(torch.device("cpu"), 256)
    assert IL._HADAMARD == {}
    monkeypatch.setattr(IL, "_in_graph_pool", lambda device: True)
    IL._warm_activation_consts(torch.device("cuda", 0), 256)
    assert IL._HADAMARD == {}


def test_quantize_weight_rows_calls_warm(monkeypatch):
    seen = []
    monkeypatch.setattr(IL, "_warm_activation_consts", lambda device, K: seen.append((device, K)))
    w = torch.randn(8, IL.GROUP * 2)
    IL.quantize_weight(w)
    assert seen == [(w.device, IL.GROUP * 2)]


def _raise_from(filename, exc):
    code = compile("def boom(e):\n    raise e\n", filename, "exec")
    ns = {}
    exec(code, ns)
    try:
        ns["boom"](exc)
    except Exception as e:
        return e
    raise AssertionError("unreachable")


def test_cudagraph_tree_error_classified():
    def pool():
        return RuntimeError(
            "Detected 1 tensor(s) in the cudagraph pool not tracked as outputs. "
            "All live allocations must be tracked for correctness."
        )

    for name in (
        "/x/site-packages/torch/_inductor/cudagraph_trees.py",
        "C:\\py\\Lib\\site-packages\\torch\\_inductor\\cudagraph_trees.py",
    ):
        assert bc._cudagraph_tree_error(_raise_from(name, pool()))
    assert not bc._cudagraph_tree_error(_raise_from("/x/torch/_dynamo/convert_frame.py", pool()))
    assert not bc._cudagraph_tree_error(pool())  # never raised: no traceback


def test_cudagraph_tree_error_excludes_compile_failures_and_oom():
    class BackendCompilerFailed(RuntimeError):
        pass

    name = "/x/torch/_inductor/cudagraph_trees.py"
    assert not bc._cudagraph_tree_error(_raise_from(name, BackendCompilerFailed("x")))
    assert not bc._cudagraph_tree_error(_raise_from(name, torch.OutOfMemoryError("oom")))
