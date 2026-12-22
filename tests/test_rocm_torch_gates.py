# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm gates in these files go through is_rocm_torch (torch.version.hip, with the +rocm version tag as a fallback)."""

import ast
import importlib.util
import pathlib
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]

# A raw torch.version.hip read here is a regression. An inlined `_is_rocm_torch` helper may read it.
_GUARDED = (
    "unsloth/bnb_shim/__init__.py",
    "unsloth/bnb_shim/bitsandbytes/_quantize.py",
    "unsloth/bnb_shim/bitsandbytes/cextension.py",
    "unsloth/bnb_shim/bitsandbytes/optim/optimizer.py",
    "unsloth/kernels/adam8bit_blockwise.py",
    "unsloth/kernels/fp8.py",
    "unsloth/kernels/int4_packed.py",
    "unsloth/kernels/int8_lora.py",
    "unsloth/kernels/large_head_attention.py",
    "unsloth/kernels/multi_lora.py",
    "unsloth/kernels/nf4_gemm_rows.py",
    "unsloth/kernels/nf4_quantize.py",
    "unsloth/kernels/nvfp4.py",
    "unsloth/kernels/qat_int4.py",
    "unsloth/kernels/triton_launch.py",
    "unsloth/kernels/utils.py",
    "unsloth/models/_block_compile.py",
    "unsloth/models/_uma_safetensors.py",
    "unsloth/models/_windows_safetensors.py",
    "unsloth/models/float8_training.py",
    "unsloth/models/onthefly_quant.py",
    "unsloth/optimizers/muon.py",
    "unsloth/optimizers/state_offload.py",
    "unsloth/parallel_auto.py",
    "unsloth/utils/prefix_grouper_kernel.py",
)
_HELPERS = {"is_rocm_torch", "_is_rocm_torch"}


def _raw_hip_reads(path):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    allowed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _HELPERS:
            allowed |= {id(n) for n in ast.walk(node)}
    lines = []
    for node in ast.walk(tree):
        if id(node) in allowed:
            continue
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "hip"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "version"
        ):
            lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "hip"
        ):
            lines.append(node.lineno)
    return sorted(lines)


def test_guarded_files_never_read_version_hip_directly():
    raw = {p: _raw_hip_reads(ROOT / p) for p in _GUARDED}
    assert not any(raw.values()), f"use unsloth.rocm_build.is_rocm_torch: {raw}"


def _torch_version_str_calls(path):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    helpers = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in _HELPERS]
    return sorted(
        node.lineno
        for helper in helpers
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "str"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Attribute)
        and node.args[0].attr == "__version__"
        and getattr(node.args[0].value, "id", None) == "torch"
    )


def _kernel_files():
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "unsloth").rglob("*.py")
        if "kernels" in p.relative_to(ROOT / "unsloth").parts[:1]
        or "@triton.jit" in p.read_text(encoding = "utf-8")
    )


def test_every_kernel_file_is_guarded():
    raw = {p: lines for p in _kernel_files() if (lines := _raw_hip_reads(ROOT / p))}
    assert not raw, f"use unsloth.rocm_build.is_rocm_torch: {raw}"


def test_rocm_helpers_never_str_a_torch_version():
    calls = {p: _torch_version_str_calls(ROOT / p) for p in _GUARDED}
    assert not any(calls.values()), f"read torch.version.__version__ (plain str) instead: {calls}"


def test_the_raw_read_check_can_fail(tmp_path):
    p = tmp_path / "x.py"
    p.write_text(
        "import torch\n"
        "a = torch.version.hip is None\n"
        "b = getattr(torch.version, 'hip', None)\n"
        "def _is_rocm_torch(torch):\n"
        "    return torch.version.hip or str(torch.__version__)\n"
        "c = str(torch.__version__)\n",
        encoding = "utf-8",
    )
    assert _raw_hip_reads(p) == [2, 3]
    assert _torch_version_str_calls(p) == [5]


def _load(rel):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_"), ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _torch(hip, version):
    return types.SimpleNamespace(version = types.SimpleNamespace(hip = hip), __version__ = version)


def test_is_rocm_torch_sees_sdk_wheels_without_version_hip():
    helpers = [
        _load("unsloth/rocm_build.py").is_rocm_torch,
        _load("unsloth/models/_uma_safetensors.py")._is_rocm_torch,
        _load("unsloth/models/_windows_safetensors.py")._is_rocm_torch,
        _load("unsloth/models/float8_training.py")._is_rocm_torch,
        _load("unsloth/optimizers/muon.py")._is_rocm_torch,
        _load("unsloth/bnb_shim/bitsandbytes/cextension.py")._is_rocm_torch,
        _load("unsloth/bnb_shim/__init__.py")._is_rocm_torch,
    ]
    for is_rocm in helpers:
        assert is_rocm(_torch(None, "2.11.0+rocm7.14.0"))
        assert is_rocm(_torch("7.1.0", "2.9.0"))
        assert not is_rocm(_torch(None, "2.11.0+cu130"))
        assert not is_rocm(_torch(None, "2.11.0"))


def test_is_rocm_torch_traces_under_fullgraph():
    # Called from compiled code (fp8 gates, routers): torch.__version__ is a TorchVersion whose C str() Dynamo
    # cannot trace, so the version-tag fallback must read the plain-str torch.version.__version__.
    import torch
    helpers = [
        _load("unsloth/rocm_build.py").is_rocm_torch,
        _load("unsloth/models/_uma_safetensors.py")._is_rocm_torch,
        _load("unsloth/models/_windows_safetensors.py")._is_rocm_torch,
    ]
    for is_rocm in helpers:
        torch._dynamo.reset()

        def fn(x):
            return x + int(is_rocm(torch))

        x = torch.zeros(2)
        assert torch.equal(torch.compile(fn, backend = "eager", fullgraph = True)(x), fn(x))


def test_nf4_quantize_takes_the_ieee_path_on_rocm_tagged_builds():
    # _EXACT selects PTX inline asm at import; a +rocm build with torch.version.hip unset must not take it.
    import os

    source = (ROOT / "unsloth/kernels/nf4_quantize.py").read_text(encoding = "utf-8")
    line = next(l for l in source.splitlines() if l.startswith("_EXACT = "))
    env = {"torch": _torch(None, "2.11.0+rocm7.14.0"), "os": os}
    env["is_rocm_torch"] = _load("unsloth/rocm_build.py").is_rocm_torch
    exec(line, env)
    assert env["_EXACT"] is False
    env["torch"] = _torch(None, "2.11.0+cu130")
    exec(line, env)
    assert env["_EXACT"] is (os.environ.get("TRITON_INTERPRET", "0") != "1")


def test_adam8bit_takes_the_ieee_path_on_rocm_tagged_builds():
    import os

    source = (ROOT / "unsloth/kernels/adam8bit_blockwise.py").read_text(encoding = "utf-8")
    line = next(l for l in source.splitlines() if l.startswith("_EXACT = "))
    env = {"torch": _torch(None, "2.11.0+rocm7.14.0"), "os": os}
    env["is_rocm_torch"] = _load("unsloth/rocm_build.py").is_rocm_torch
    exec(line, env)
    assert env["_EXACT"] is False
    env["torch"] = _torch(None, "2.11.0+cu130")
    exec(line, env)
    assert env["_EXACT"] is (os.environ.get("TRITON_INTERPRET", "0") != "1")


def test_muon_gates_recognise_rocm_tagged_builds(monkeypatch):
    # A +rocm wheel with torch.version.hip unset must still take the ROCm branch in Muon's CUDA-only gates.
    import torch

    muon = _load("unsloth/optimizers/muon.py")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.14.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "NVIDIA A100-SXM4-40GB")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(muon, "_on_cuda", lambda Y: True)
    monkeypatch.setattr(muon, "_capturing", lambda device: False)
    monkeypatch.setattr(muon, "_half_gram_kernel", lambda: object())
    muon._HALF_GRAM_ROWS_BY_DEVICE.clear()

    dev = torch.device("cuda", 0)
    assert muon._per_matrix_device(dev) is False
    assert muon._ns_dtype(dev, None) == torch.bfloat16
    assert muon._gram_stack_bytes(dev, 512, 2048, torch.bfloat16) == 0
    assert muon._gram_gpu_planned_rows(dev) is None
    assert muon._fused_apply_ok(dev, [torch.zeros(1024, 1024)]) is False
    with torch.no_grad():
        assert (
            muon._use_half_gram(torch.empty(2048, 2056, dtype = torch.bfloat16), torch.bfloat16)
            is False
        )
    opt = muon.UnslothMuon([torch.nn.Parameter(torch.zeros(4, 4))])
    monkeypatch.setattr(muon, "_graph_device", lambda device: True)
    reached = []
    monkeypatch.setattr(muon, "_graph_enabled", lambda: (reached.append(True), False)[1])
    t = torch.zeros(4, 4)
    assert opt._graph_step({}, [t], [t], [t], 1e-3) is False
    assert reached == []

    # Same gates with a CUDA build take the CUDA branch.
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    muon._HALF_GRAM_ROWS_BY_DEVICE.clear()
    assert muon._per_matrix_device(dev) is True
    assert muon._ns_dtype(dev, None) == torch.float16
    assert muon._gram_stack_bytes(dev, 512, 2048, torch.bfloat16) > 0
    assert muon._gram_gpu_planned_rows(dev) is not None
    assert muon._fused_apply_ok(dev, [torch.zeros(1024, 1024)]) is True
    with torch.no_grad():
        assert (
            muon._use_half_gram(torch.empty(2048, 2056, dtype = torch.bfloat16), torch.bfloat16)
            is True
        )
    assert opt._graph_step({}, [t], [t], [t], 1e-3) is False
    assert reached == [True]
