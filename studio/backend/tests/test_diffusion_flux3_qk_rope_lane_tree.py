# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The FLUX.3 Q / K kernel adds its 32 lane partials in torch's warp shuffle order (l + 16, 8, 4, 2, 1) on every
Triton: 3.7+ lowers ``tl.sum`` to that butterfly, 3.5 / 3.6 do not, so there the pairs are explicit. CPU only."""

from __future__ import annotations

import inspect
import re

import pytest

from core.inference import diffusion_flux3_qk_rope as qr


@pytest.mark.parametrize(
    "version,tree",
    [
        ("3.2.0", True),
        ("3.5.1", True),
        ("3.6.0", True),
        ("3.6.0+git1234", True),
        ("3.7.0", False),
        ("3.7.1", False),
        ("3.8.0", False),
        ("4.0.0", False),
        ("garbage", False),
    ],
)
def test_lane_tree_only_before_triton_3_7(version, tree):
    assert qr.explicit_lane_tree(version) is tree


def test_launch_passes_the_once_per_process_choice():
    src = inspect.getsource(qr.launch)
    assert "TREE = lane_tree()," in src
    assert hasattr(qr.explicit_lane_tree, "cache_info") and hasattr(qr.lane_tree, "cache_info")


@pytest.mark.parametrize("old_triton", [True, False])
@pytest.mark.parametrize("hip", [None, "7.1"])
def test_rocm_takes_the_explicit_tree_on_any_triton(monkeypatch, old_triton, hip):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(qr, "explicit_lane_tree", lambda version = None: old_triton)
    from torch.torch_version import TorchVersion

    # Studio also reads ROCm from the "+rocm" tag: set both, so a ROCm host can fake a CUDA build and back
    tag = "+cu130" if hip is None else "+rocm7.1"
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(
        torch,
        "__version__",
        TorchVersion(str(torch.__version__).split("+")[0] + tag),
        raising = False,
    )
    qr.lane_tree.cache_clear()
    try:
        assert qr.lane_tree() is (old_triton or hip is not None)
    finally:
        qr.lane_tree.cache_clear()


def test_tree_branch_is_torch_pairing_and_plain_branch_is_tl_sum():
    src = inspect.getsource(qr._kernel)
    tree, plain = src.split("if TREE:", 1)[1].split("\n            else:\n", 1)
    halves = re.findall(r"tl\.reshape\((?:acc|part), \[ROWS, 2, (\d+)\]\)", tree)
    assert halves == ["16", "8", "4", "2", "1"]
    assert tree.count("tl.split(tl.permute(") == 5 and "tl.sum" not in tree
    assert "total = tl.sum(acc, axis = 1)" in plain
    assert "total = total + tl.sum(acc, axis = 1)" in plain


def _compile_ttgir(
    arch,
    x_dtype,
    w_dtype,
    dim,
    tree = None,
):
    """``tree=None``: what ``launch`` passes on this Triton."""
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip(reason = "Triton compiler API not available")
    kernel = qr._kernel()
    consts = {"D": dim, "ROWS": qr._ROWS, "G": max(1, dim // 128)}
    if "TREE" in kernel.arg_names:
        consts["TREE"] = qr.explicit_lane_tree() if tree is None else tree
    if "RN" in kernel.arg_names:
        consts["RN"] = qr.exact_rounding_ptx()
    sig = {}
    for name in kernel.arg_names:
        if name in consts:
            sig[name] = "constexpr"
        elif name.endswith("_ptr"):
            sig[name] = "*fp32"
        else:
            sig[name] = "fp32" if name == "eps" else "i32"
    sig.update(x_ptr = f"*{x_dtype}", out_ptr = f"*{x_dtype}", w_ptr = f"*{w_dtype}")
    if "constexprs" in inspect.signature(ASTSource.__init__).parameters:
        src = ASTSource(
            kernel,
            sig,
            constexprs = {(kernel.arg_names.index(k),): v for k, v in consts.items()},
        )
    else:
        src = ASTSource(kernel, sig, constants = consts)
    try:
        compiled = triton.compile(
            src,
            target = GPUTarget("cuda", arch, 32),
            options = {"num_warps": qr._WARPS, "enable_fp_fusion": False},
        )
    except Exception as exc:  # noqa: BLE001
        # every Triton 3.x targets sm_80, and a kernel source error is a failure on any arch
        if arch == 80 or type(exc).__name__ == "CompilationError":
            raise
        pytest.skip(reason = f"this Triton cannot target sm_{arch}: {type(exc).__name__}")
    return compiled.asm["ttgir"]


def _reduce_layouts(ttgir):
    """Blocked layout of every ``tt.reduce`` input: (sizePerThread, threadsPerWarp, warpsPerCTA)."""
    defs = {}
    for name, body in re.findall(r"^#(\w+) = #(?:ttg|triton_gpu)\.blocked<\{(.*)\}>", ttgir, re.M):
        defs[name] = tuple(
            tuple(int(v) for v in re.search(rf"{key} = \[([\d, ]+)\]", body).group(1).split(","))
            for key in ("sizePerThread", "threadsPerWarp", "warpsPerCTA")
        )
    return [
        defs[name]
        for name in re.findall(
            r"\}\) : \(tensor<\d+x32xf32, #(\w+)>\) -> tensor<\d+xf32, #(?:ttg|triton_gpu)\.slice<\{dim = 1",
            ttgir,
        )
    ]


@pytest.mark.parametrize("arch", [80, 90, 120])
@pytest.mark.parametrize(
    "x_dtype,w_dtype,dim",
    [
        ("bf16", "fp32", 128),
        ("fp16", "fp32", 128),
        ("bf16", "bf16", 128),
        ("fp16", "fp16", 64),
        ("bf16", "bf16", 256),
    ],
)
def test_compiled_lane_sum_is_torch_shuffle_order(arch, x_dtype, w_dtype, dim):
    """As launched on this Triton: either no reduce at all (explicit pairs) or one lane butterfly per warp of data.

    Fails before the change on Triton 3.5 / 3.6 (threadsPerWarp [16, 2], warpsPerCTA [1, 4])."""
    ttgir = _compile_ttgir(arch, x_dtype, w_dtype, dim)
    for size, threads, warps in _reduce_layouts(ttgir):
        assert (size[1], threads[1], warps[1]) == (1, 32, 1), (size, threads, warps)
    assert ttgir.count('"tt.reduce"') == len(_reduce_layouts(ttgir))


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_tree_variant_compiles_without_reduce(dim):
    ttgir = _compile_ttgir(80, "bf16", "fp32", dim, True)
    assert '"tt.reduce"' not in ttgir
    plain = _compile_ttgir(80, "bf16", "fp32", dim, False)
    assert plain.count('"tt.reduce"') == max(1, dim // 128)
