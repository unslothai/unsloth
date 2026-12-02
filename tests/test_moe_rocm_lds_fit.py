# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MoE fallback and UNSLOTH_MOE_DISABLE_AUTOTUNE configs must fit the ROCm LDS; ROCm is simulated."""

import importlib
import inspect
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
pytest.importorskip("pandas")  # grouped_gemm kernels/tuning.py imports it

from torch_version_tag import drop_rocm_tag  # noqa: E402

GFX1151_LDS = 65536
F32, BF16, F16 = torch.float32, torch.bfloat16, torch.float16
SHAPES = [(512, 256), (2048, 768), (1024, 352), (2880, 2880)]
DTYPES = [(BF16, None), (F16, None), (F32, BF16), (F32, None)]

# gfx1151 metadata.shared in bytes, from offline Triton 3.6 / 3.8 compiles.
COMPILED = {
    ("fwd", 2, 2, (64, 128, 128, 3)): 98304,
    ("dX", 2, 2, (64, 64, 256, 4)): 122880,
    ("dX", 2, 2, (128, 128, 64, 3)): 98304,
    ("fwd", 2, 2, (128, 128, 64, 3)): 65536,
    ("fwd", 2, 2, (128, 64, 64, 4)): 73728,
    ("dW", 2, 2, (256, 128, 32, 2)): 82944,
    (
        "fwd",
        4,
        4,
        (64, 64, 16, 1),
    ): 16384,
    ("dX", 4, 4, (64, 16, 32, 2)): 8192,
}


@pytest.fixture
def ac(monkeypatch):
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", ROOT / "unsloth" / "kernels" / "moe"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


class _Utils:
    def __init__(self, lds):
        self.lds = lds

    def get_device_properties(self, index):
        return {"max_shared_mem": self.lds}


def _rocm(
    ac,
    monkeypatch,
    lds = GFX1151_LDS,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (11, 5))
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    driver = types.SimpleNamespace(active = types.SimpleNamespace(utils = _Utils(lds)))
    monkeypatch.setattr(ac.triton.runtime, "driver", driver)


def _tiles(c):
    return (c.BLOCK_SIZE_M, c.BLOCK_SIZE_N, c.BLOCK_SIZE_K, c.num_warps, c.num_stages)


def _pick(ac, which, n, k, act, weight):
    fn = ac._get_heuristic_configs if which == "heuristic" else ac._get_default_configs
    return fn(n_dim = n, k_dim = k, dtype = act, weight_dtype = weight)


def _gemms(hidden, inter):
    return [(2 * inter, hidden), (hidden, inter)]


def test_estimate_bounds_compiled_lds(ac):
    for (kind, a, w, (m, n, k, s)), compiled in COMPILED.items():
        c = types.SimpleNamespace(BLOCK_SIZE_M = m, BLOCK_SIZE_N = n, BLOCK_SIZE_K = k, num_stages = s)
        est = ac._estimate_smem(kind, c, a, w, ac._ROCM_LDS)
        assert compiled <= est <= compiled + 1024, (kind, a, w, (m, n, k, s), est, compiled)


@pytest.mark.parametrize("which", ["heuristic", "default"])
@pytest.mark.parametrize("act,weight", DTYPES)
def test_rocm_configs_fit_lds(ac, monkeypatch, which, act, weight):
    _rocm(ac, monkeypatch)
    seen = weight or act
    for hidden, inter in SHAPES:
        for n, k in _gemms(hidden, inter):
            for kind, c in zip(("fwd", "dX", "dW"), _pick(ac, which, n, k, act, weight)):
                need = ac._estimate_smem(kind, c, act.itemsize, seen.itemsize, ac._ROCM_LDS)
                assert need <= GFX1151_LDS, (which, kind, act, weight, n, k, _tiles(c), need)
                assert n % c.BLOCK_SIZE_N == 0 and k % c.BLOCK_SIZE_K == 0
                assert min(c.BLOCK_SIZE_M, c.BLOCK_SIZE_N, c.BLOCK_SIZE_K) >= 16


def test_rocm_bf16_picks(ac, monkeypatch):
    # The heuristic matches the tuned gfx1151 dX / dW winner at real dims (64x64x128 s3).
    _rocm(ac, monkeypatch)
    heuristic = [_tiles(c) for c in _pick(ac, "heuristic", 512, 512, BF16, None)]
    assert heuristic == [(64, 64, 128, 8, 3), (64, 64, 128, 8, 3), (64, 64, 128, 8, 3)]
    default = [_tiles(c) for c in _pick(ac, "default", 512, 512, BF16, None)]
    assert default == [(128, 128, 64, 8, 3), (64, 128, 64, 8, 3), (64, 128, 64, 8, 3)]


def test_rocm_disable_autotune_and_tuning_failure_fit(ac, monkeypatch):
    _rocm(ac, monkeypatch)
    monkeypatch.setattr(ac, "load_cached_config", lambda *a, **k: None)
    monkeypatch.setattr(ac, "save_cached_config", lambda *a, **k: None)

    def tune(*a, **k):
        raise RuntimeError("tuning failed")

    monkeypatch.setattr(ac, "_run_moe_autotuning", tune)
    for env in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_MOE_DISABLE_AUTOTUNE", env)
        ac.clear_cache()
        configs = ac.get_or_autotune_moe_kernels(
            num_experts = 16, hidden_dim = 512, intermediate_dim = 256, top_k = 4, dtype = BF16
        )
        for kind, c in zip(("fwd", "dX", "dW"), configs):
            assert ac._estimate_smem(kind, c, 2, 2, ac._ROCM_LDS) <= GFX1151_LDS, (
                env,
                kind,
                _tiles(c),
            )


def test_rocm_cache_reload_keeps_tuned_configs(ac, monkeypatch):
    # Tuned on this card: the conservative LDS model would drop 128x64x64 s4 to 3 stages.
    _rocm(ac, monkeypatch)
    from unsloth.kernels.moe.grouped_gemm.kernels.tuning import KernelConfigForward

    def tuned():
        return KernelConfigForward(
            BLOCK_SIZE_M = 128, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 64, num_warps = 8, num_stages = 4
        )

    out = ac._fit_configs_to_smem((tuned(), tuned(), tuned()), BF16, None, fit_rocm = False)
    assert all(_tiles(c) == (128, 64, 64, 8, 4) for c in out)
    fitted = ac._fit_configs_to_smem((tuned(), tuned(), tuned()), BF16)
    assert _tiles(fitted[0]) == (128, 64, 64, 8, 3)


def test_rocm_unknown_lds_keeps_configs(ac, monkeypatch):
    _rocm(ac, monkeypatch, lds = 0)
    assert ac._device_smem_per_block() is None
    assert [_tiles(c) for c in _pick(ac, "default", 512, 512, BF16, None)] == [
        (128, 128, 64, 8, 3)
    ] * 3


@pytest.mark.parametrize(
    "capability,smem", [((8, 0), 166912), ((8, 9), 101376), ((9, 0), 232448), ((7, 5), 65536)]
)
def test_nvidia_never_takes_the_rocm_model(ac, monkeypatch, capability, smem):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    monkeypatch.setattr(ac, "_device_smem_per_block", lambda *a, **k: smem)
    called = []
    monkeypatch.setattr(ac, "_estimate_lds_rocm", lambda *a, **k: called.append(a) or 0)
    for which in ("heuristic", "default"):
        for hidden, inter in SHAPES:
            for n, k in _gemms(hidden, inter):
                _pick(ac, which, n, k, BF16, None)
                _pick(ac, which, n, k, F32, BF16)
    assert not called


def _compile_lds(fn, ptr_types, consts, num_warps, num_stages):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    params = list(inspect.signature(fn.fn).parameters)
    signature, constexprs = {}, {}
    for i, p in enumerate(params):
        if p in ptr_types:
            signature[p] = ptr_types[p]
        elif p in ("NUM_TOKENS", "NUM_SMS"):
            signature[p] = "i32"
        else:
            signature[p] = "constexpr"
            constexprs[(i,)] = consts.get(p, inspect.signature(fn.fn).parameters[p].default)
    attrs = {(i,): [["tt.divisibility", 16]] for i, p in enumerate(params) if p in ptr_types}
    kernel = triton.compile(
        ASTSource(fn, signature, constexprs, attrs),
        target = GPUTarget("hip", "gfx1151", 32),
        options = dict(num_warps = num_warps, num_stages = num_stages),
    )
    return kernel.metadata.shared


def test_picked_configs_compile_within_gfx1151_lds(ac, monkeypatch):
    if tuple(int(x) for x in triton.__version__.split(".")[:2]) < (3, 6):
        pytest.skip("the LDS model is measured on Triton 3.6 and 3.8")
    try:
        from unsloth.kernels.moe.grouped_gemm.kernels import backward, forward
    except Exception as e:  # pragma: no cover - depends on the installed Triton
        pytest.skip(f"kernels unimportable: {e}")
    names = {F32: "*fp32", BF16: "*bf16"}
    real_driver = triton.runtime.driver
    _rocm(ac, monkeypatch)
    picked = set()
    for which in ("heuristic", "default"):
        for act, weight in ((BF16, None), (F32, BF16)):
            for n, k in ((512, 512), (512, 256), (1536, 2048)):
                for kind, c in zip(("fwd", "dX", "dW"), _pick(ac, which, n, k, act, weight)):
                    picked.add((kind, act, weight or act, n, k, _tiles(c)))
    monkeypatch.setattr(ac.triton.runtime, "driver", real_driver)
    for kind, act, weight, n, k, (m, bn, bk, warps, stages) in sorted(picked, key = str):
        consts = dict(
            NUM_EXPERTS = 16, TOPK = 4, N = n, K = k, BLOCK_SIZE_M = m, BLOCK_SIZE_N = bn, BLOCK_SIZE_K = bk,
            PERMUTE_X = True, PERMUTE_Y = False, EXPERTS_POW2 = 16,
        )  # fmt: skip
        a, w = names[act], names[weight]
        if kind == "fwd":
            fn, ptrs = forward._grouped_gemm_forward_kernel, dict(
                x_ptr = a, w_ptr = w, y_ptr = a, m_sizes_ptr = "*i32", gather_indices_ptr = "*i64", topk_weights_ptr = a
            )  # fmt: skip
        elif kind == "dX":
            fn, ptrs = backward._grouped_gemm_dX_kernel, dict(
                dY_ptr = a, w_ptr = w, dX_ptr = a, gather_indices_ptr = "*i64", m_sizes_ptr = "*i32"
            )  # fmt: skip
        else:
            fn, ptrs = backward._grouped_gemm_dW_per_expert_kernel, dict(
                x_ptr = a, dY_ptr = a, dW_ptr = a, m_sizes_ptr = "*i32", gather_indices_ptr = "*i64"
            )  # fmt: skip
            stages = 1 if act == F32 else stages
        try:
            lds = _compile_lds(fn, ptrs, consts, warps, stages)
        except Exception as e:
            if (
                "hip" in str(e).lower() or "amd" in str(e).lower()
            ):  # pragma: no cover - no AMD backend
                pytest.skip(f"no Triton AMD backend: {type(e).__name__}: {e}")
            raise
        tile = types.SimpleNamespace(
            BLOCK_SIZE_M = m, BLOCK_SIZE_N = bn, BLOCK_SIZE_K = bk, num_stages = stages
        )
        est = ac._estimate_smem(kind, tile, act.itemsize, weight.itemsize, ac._ROCM_LDS)
        assert lds <= est <= GFX1151_LDS, (kind, act, weight, n, k, (m, bn, bk, stages), lds, est)
