# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""When Triton cannot build its C helper, `import unsloth` turns it off once; everywhere else nothing changes."""

import json
import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F

import unsloth  # noqa: F401
from unsloth import _triton_off as off

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Only _triton_off.py's own question about the card is answered: CPU torch has no such attribute.
IMPORT = """
import importlib.machinery, json, os, sys, types, torch
real = getattr(torch._C, "_cuda_getDeviceCount", None)
def pretend(name):
    if name == "_cuda_getDeviceCount" and sys._getframe(1).f_code.co_filename.endswith("_triton_off.py"):
        return lambda: 1
    raise AttributeError(name)
if real is not None:
    real_count = real
    torch._C._cuda_getDeviceCount = lambda: (
        1 if sys._getframe(1).f_code.co_filename.endswith("_triton_off.py") else real_count()
    )
else:
    torch._C.__getattr__ = pretend
if %(refused)r:
    from importlib.machinery import ExtensionFileLoader
    load = ExtensionFileLoader.create_module
    def create_module(self, spec):
        if %(refused)r in spec.name:
            raise ImportError("DLL load failed while importing " + spec.name + ": An Application Control policy "
                "has blocked this file.", name = spec.name, path = spec.origin)
        return load(self, spec)
    ExtensionFileLoader.create_module = create_module
from torch.utils import _triton as torch_triton
torch_triton.has_triton_package()  # torch keeps the answer
if %(works)r:
    from triton.runtime import driver
    driver.set_active(types.SimpleNamespace())
if %(refused)r == "cuda_utils":
    from triton.backends.nvidia.driver import CudaDriver
    CudaDriver.is_active = staticmethod(lambda: True)  # so that Triton compiles and loads the helper without a card
if %(installed)r:
    # Windows for the module that tries refused libraries again, without its waits.
    real_find = importlib.machinery.PathFinder.find_spec
    class Windows:
        platform = "win32"
        def __getattr__(self, name): return getattr(sys, name)
    class Finder:
        def find_spec(self, name, path = None, target = None):
            if name != "unsloth._windows_refused_libraries": return None
            spec = real_find(name, path, target)
            run = spec.loader.exec_module
            def exec_module(module):
                run(module)
                module.sys, module.WAITS = Windows(), (0.0,)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Finder())
if %(gptqmodel)r:
    import gptqmodel.kernels
import unsloth
from unsloth import _triton_off, torch_native_fallback
from unsloth.kernels import cross_entropy_loss, fast_lora
torch_native_fallback._driver_ready()  # as torch 2.13 / 2.14 ask at the first torch.bmm on a card
from unsloth.models import llama, qwen3
import unsloth_zoo.fused_losses.fused_linear as fused_linear
kernels = [llama.fast_rms_layernorm, llama.fast_rope_embedding, qwen3.fast_qk_norm_rope, fast_lora.swiglu_fg_kernel,
           fast_lora.geglu_exact_backward_kernel, cross_entropy_loss.Fast_CrossEntropyLoss]
from unsloth.models import vision
large_heads = vision._patch_large_head_attention(None)  # the Gemma loader calls it after the import
print("R " + json.dumps({"off": _triton_off.IS_OFF, "from": sorted({k.__module__ for k in kernels}),
    "hidden": sys.modules["triton"] is None, "zoo": fused_linear._HAS_TRITON,
    "torch": torch_triton.has_triton_package(), "large_heads": large_heads,
    "told": os.environ.get("UNSLOTH_TRITON_REFUSED"),
    **({"gptqmodel": gptqmodel.kernels.answers()} if %(gptqmodel)r else {})}))
"""


def _import(
    tmp_path,
    works,
    refused = "",
    before = False,
    gptqmodel = False,
):
    env = {k: v for k, v in os.environ.items() if k not in off._SWITCHES}
    env.update(
        CC = "/bin/false" if not refused else os.environ.get("CC", "gcc"),
        TRITON_CACHE_DIR = str(tmp_path),
        TRITON_INTERPRET = "0",
    )
    env.pop(off.REFUSED_ENV, None)
    if before:
        env[off.REFUSED_ENV] = "1"
    env.update(UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = ROOT)
    if refused == "cuda_utils":
        # Triton gives up without a libcuda to link its helper to, before the refused load.
        subprocess.run(
            [env["CC"], "-shared", "-x", "c", os.devnull, "-o", str(tmp_path / "libcuda.so.1")],
            check = True,
        )
        env["TRITON_LIBCUDA_PATH"] = str(tmp_path)
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            IMPORT
            % {
                "works": works,
                "refused": refused,
                "installed": bool(refused),
                "gptqmodel": gptqmodel,
            },
        ],
        env = env,
        capture_output = True,
        text = True,
        cwd = tmp_path,
    )
    line = [x for x in p.stdout.splitlines() if x.startswith("R ")]
    assert line, p.stderr[-3000:]
    if before:
        return json.loads(line[0][2:]), p.stderr
    warnings = sum("Triton cannot" in x for x in p.stderr.splitlines())
    assert (
        not warnings or f"Triton cannot {'load' if refused else 'build its C helper'}" in p.stderr
    )
    if refused and warnings:
        assert "Windows Smart App Control blocked" in p.stderr
    return json.loads(line[0][2:]), warnings


@pytest.mark.skipif(sys.platform != "linux", reason = "CC is only read on Linux")
def test_import_without_a_compiler(tmp_path):
    pytest.importorskip("triton")
    state, warnings = _import(tmp_path, works = False)
    assert state == {
        "off": True,
        "from": ["unsloth._triton_off"],
        "hidden": True,
        "zoo": False,
        "large_heads": False,
        "torch": False,
        "told": None,
    }
    assert warnings == 1


@pytest.mark.skipif(sys.platform != "linux", reason = "CC is only read on Linux")
@pytest.mark.parametrize("works", [False, True])
def test_gptqmodel_imported_first_hears_of_it(tmp_path, works):
    """It notes at import whether Triton works, under these names, and crashed at the first forward."""
    pytest.importorskip("triton")
    (tmp_path / "gptqmodel").mkdir()
    (tmp_path / "gptqmodel" / "__init__.py").write_text("")
    (tmp_path / "gptqmodel" / "kernels.py").write_text(
        "import triton\n"
        "_TRITON_DEQUANT_AVAILABLE = TRITON_AVAILABLE = _STE_TRITON_AVAILABLE = triton_available = True\n"
        "_NPU_AVAILABLE = PARO_TRITON_AUTOTUNE = True\n"
        "def triton_mxfp4_available(): return TRITON_AVAILABLE\n"
        "def answers():\n"
        "    off = [_TRITON_DEQUANT_AVAILABLE, TRITON_AVAILABLE, _STE_TRITON_AVAILABLE, triton_available]\n"
        "    return [*off, triton_mxfp4_available(), _NPU_AVAILABLE, PARO_TRITON_AUTOTUNE]\n"
    )
    state, _ = _import(tmp_path, works = works, gptqmodel = True)
    assert state["off"] is not works
    assert state["gptqmodel"] == [works] * 5 + [True, True]


@pytest.mark.skipif(sys.platform != "linux", reason = "the refusal is simulated")
def test_import_with_a_refused_triton(tmp_path):
    pytest.importorskip("triton")
    state, warnings = _import(tmp_path, works = False, refused = "libtriton")
    assert state == {
        "off": True,
        "from": ["unsloth._triton_off"],
        "hidden": True,
        "zoo": False,
        "large_heads": False,
        "torch": False,
        "told": "1",
    }
    assert warnings == 1


@pytest.mark.skipif(sys.platform != "linux", reason = "the refusal is simulated")
def test_import_with_a_refused_helper(tmp_path):
    """Smart App Control blocks the helper Triton compiled on this computer: Triton goes on with the one in Python."""
    pytest.importorskip("triton")
    state, warnings = _import(tmp_path, works = False, refused = "cuda_utils")
    assert not state["off"] and not state["hidden"] and state["zoo"] and state["torch"]
    assert "unsloth._triton_off" not in state["from"] and state["told"] is None
    assert warnings == 0


def test_a_refusal_of_the_starting_process_is_not_asked_again(tmp_path):
    pytest.importorskip("triton")
    state, said = _import(tmp_path, works = True, before = True)
    assert state["off"] and state["hidden"] and not state["zoo"] and not state["torch"]
    assert state["from"] == ["unsloth._triton_off"]
    assert said.count("Windows refused it earlier") == 1 and "Triton cannot" not in said


@pytest.mark.skipif(sys.platform != "linux", reason = "CC is only read on Linux")
def test_import_with_a_working_driver_changes_nothing(tmp_path):
    pytest.importorskip("triton")
    state, warnings = _import(tmp_path, works = True)
    assert not state["off"] and not state["hidden"] and state["zoo"] and state["torch"]
    assert "unsloth._triton_off" not in state["from"] and state["told"] is None
    assert warnings == 0


def test_only_a_real_card_is_judged(monkeypatch):
    # A test that pretends to have a card must not switch the kernels off.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", lambda: 0, raising = False)
    monkeypatch.setattr(off, "_driver_ready", lambda: pytest.fail("no card, nothing to judge"))
    assert not off.switch_off()


@pytest.mark.skipif(sys.platform != "linux", reason = "writes a POSIX shell shim")
@pytest.mark.parametrize("compiler", ["gcc", "clang", None])
def test_triton_builds_with_ziglang_only_where_no_compiler_is(tmp_path, monkeypatch, compiler):
    pytest.importorskip("triton")
    from unsloth import _linux_cc

    seen = []
    zig = tmp_path / "zig"
    zig.write_text("#!/bin/sh\necho zig $*\n")
    zig.chmod(0o755)
    monkeypatch.setenv("CC", "")  # monkeypatch restores CC, even if the code under test sets it
    monkeypatch.delenv("CC")
    monkeypatch.delenv(_linux_cc.USER_CC_FALLBACK_ENV, raising = False)
    monkeypatch.setattr(_linux_cc.shutil, "which", lambda name: name if name == compiler else None)
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: str(zig))
    monkeypatch.setattr(_linux_cc, "_shim_dirs", lambda: [str(tmp_path / "bin")])
    monkeypatch.setattr(off, "_libcuda_is_linked_later", lambda: False)
    monkeypatch.setattr(off, "_driver_ready", lambda: seen.append(os.environ.get("CC")) or True)
    assert off._does_not_work() is False
    if compiler:
        assert seen == [None], "a machine with a compiler is left alone"
    else:
        done = subprocess.run([seen[0], "x.c"], capture_output = True, text = True)
        assert done.stdout.strip() == "zig cc x.c"


def test_out_of_memory_is_not_taken_for_a_missing_compiler(monkeypatch):
    pytest.importorskip("triton")
    from unsloth import torch_native_fallback as tnf

    class Driver:
        @property
        def active(self):
            raise MemoryError

    import triton.runtime

    monkeypatch.setattr(triton.runtime, "driver", Driver())
    monkeypatch.setitem(tnf._DRIVER, "ready", None)
    monkeypatch.setattr(off, "_real_card", lambda: True)
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    with pytest.raises(MemoryError):
        off.switch_off()
    assert not off.IS_OFF and sys.modules["triton"] is not None


@pytest.mark.parametrize("root", [True, False])
def test_an_unlinked_libcuda_is_left_to_the_ldconfig_repair(monkeypatch, root):
    driver = pytest.importorskip("triton.backends.nvidia.driver")

    def unlinked():
        raise AssertionError("libcuda.so cannot found!")

    monkeypatch.setattr(driver, "libcuda_dirs", unlinked)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(os, "geteuid", lambda: 0 if root else 1000, raising = False)
    assert off._libcuda_is_linked_later() is root
    if root:
        monkeypatch.setattr(off, "_real_card", lambda: True)
        monkeypatch.setattr(off, "_driver_ready", lambda: pytest.fail("judged before the repair"))
        monkeypatch.setenv("TRITON_INTERPRET", "0")
        assert not off.switch_off()


def _grads(out, *inputs):
    torch.manual_seed(3)
    return torch.autograd.grad((out.float() * torch.randn(out.shape)).sum(), inputs)


@pytest.mark.parametrize("gemma", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_layernorm(gemma, dtype):
    x = (torch.randn(2, 5, 64) * 3).to(dtype).requires_grad_(True)
    w = torch.rand(64).to(dtype).requires_grad_(True)
    out = off.rms_layernorm(types.SimpleNamespace(weight = w, variance_epsilon = 1e-6), x, gemma)
    h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim = True) + 1e-6)
    ref = (h * (1 + w.float()) if gemma else h * w.float()).to(dtype)
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol = 4 * torch.finfo(dtype).eps, atol = 1e-6)
    for a, b in zip(_grads(out, x, w), _grads(ref, x, w)):
        torch.testing.assert_close(a, b, rtol = 1e-2, atol = 2e-2)


def test_layernorm():
    layer, x = torch.nn.LayerNorm(32), torch.randn(2, 3, 32)
    torch.testing.assert_close(off.layernorm(layer, x), layer(x))


@pytest.mark.parametrize("indexed", [False, True])
def test_rope(indexed):
    q, k = (torch.randn(2, 4, 6, 8, requires_grad = True) for _ in range(2))
    angle = torch.arange(32).float()[:, None] / 10 ** (torch.arange(4).float() / 4)
    angle = torch.cat((angle, angle), -1)
    ids = torch.stack((torch.arange(6), torch.arange(6) + 9)) if indexed else None
    out = off.rope_embedding(q, k, angle.cos(), angle.sin(), ids)
    cos, sin = (t[ids][:, None] if indexed else t[:6] for t in (angle.cos(), angle.sin()))
    ref = [x * cos + torch.cat((-x[..., 4:], x[..., :4]), -1) * sin for x in (q, k)]
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(_grads(out[0], q)[0], _grads(ref[0], q)[0])


def test_rope_takes_a_table_of_one_position():
    x, table = torch.randn(1, 2, 1, 8), torch.rand(1, 1, 1, 8)
    out = off.rope_embedding(x, x, table, table)[0]
    torch.testing.assert_close(out, x * table + torch.cat((-x[..., 4:], x[..., :4]), -1) * table)


def test_rope_with_position_ids_keeps_full_precision():
    x, table = torch.randn(1, 2, 6, 8), torch.rand(6, 8, dtype = torch.bfloat16)
    out = off.rope_embedding(x, x, table, table, torch.arange(6)[None])[0]
    y = table.float()
    torch.testing.assert_close(out, x * y + torch.cat((-x[..., 4:], x[..., :4]), -1) * y)


@pytest.mark.parametrize("activation", [F.silu, F.gelu, lambda x: F.gelu(x, approximate = "tanh")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_glu(activation, dtype):
    forward, backward = off._glu(activation)
    e, g, dw = (torch.randn(6, 16, dtype = dtype) for _ in range(3))
    tolerance = dict(rtol = 8 * torch.finfo(dtype).eps, atol = 4 * torch.finfo(dtype).eps)
    x, y = (t.clone().float().requires_grad_(True) for t in (e, g))
    h = activation(x) * y
    de, dg = torch.autograd.grad(h, (x, y), dw.float())
    torch.testing.assert_close(forward(e, g), h.detach().to(dtype), **tolerance)
    # Same places as the kernels: h over DW, the gradient of g over e, the gradient of e over g.
    result = backward(dw, e, g)
    assert result[0] is dw and result[1] is e and result[2] is g
    for a, b in ((dw, h.detach()), (e, dg), (g, de)):
        torch.testing.assert_close(a, b.to(dtype), **tolerance)


@pytest.mark.parametrize("cap,scale", [(0, 0), (30.0, 0), (0, 0.5)])
def test_cross_entropy(cap, scale):
    x, y = torch.randn(7, 50, requires_grad = True), torch.randint(0, 50, (7,))
    y[2] = -100
    z = x * (scale or 1)
    z = cap * torch.tanh(z / cap) if cap else z
    ref = -z.log_softmax(-1)[torch.arange(7), y.clamp_min(0)] * (y != -100)
    out = off.CrossEntropyLoss.apply(x, y, cap, scale)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(_grads(out, x)[0], _grads(ref, x)[0])
