# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import inspect
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
pytest.importorskip("pandas")

from torch_version_tag import drop_rocm_tag  # noqa: E402

GFX1151_LDS = 65536
GFX950_LDS = 163840
F32, BF16, F16 = torch.float32, torch.bfloat16, torch.float16
SHAPES = [(512, 256), (2048, 768), (1024, 352), (2880, 2880)]
DTYPES = [(BF16, None), (F16, None), (F32, BF16), (F32, None)]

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

# Triton 3.8 metadata.shared on gfx950 (N 1536, K 2048, permute_x). Async copy keeps num_stages buffers with padded
# rows: bf16 dX 64x64x256 x4 is 4 x (64 * 64 + 64 * 256) x 2 B = 163840 plus 8624 B of padding = 172464 B.
GFX950_COMPILED = {
    ("fwd", 2, 2, (64, 128, 128, 3)): 148208,
    ("fwd", 2, 2, (128, 128, 64, 3)): 99056,
    ("fwd", 4, 2, (64, 64, 128, 3)): 147456,
    ("fwd", 4, 2, (64, 128, 128, 3)): 196608,
    ("fwd", 4, 2, (128, 128, 64, 3)): 147456,
    ("dX", 2, 2, (64, 64, 256, 3)): 129328,
    ("dX", 2, 2, (64, 64, 256, 4)): 172464,
    ("dX", 2, 2, (128, 128, 64, 3)): 151984,
    ("dX", 4, 2, (64, 64, 256, 3)): 153536,
    ("dX", 4, 2, (64, 64, 256, 4)): 204736,
    ("dX", 4, 2, (64, 128, 64, 3)): 150464,
    ("dX", 4, 2, (128, 128, 64, 3)): 248768,
    ("dW", 2, 2, (64, 64, 256, 3)): 85952,
    ("dW", 2, 2, (64, 64, 256, 4)): 128960,
    ("dW", 2, 2, (128, 128, 64, 3)): 100288,
    ("dW", 4, 2, (64, 64, 256, 1)): 65536,
    ("dW", 4, 2, (128, 128, 64, 1)): 32768,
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
    def __init__(
        self,
        lds,
        arch = None,
    ):
        self.lds = lds
        self.arch = arch

    def get_device_properties(self, index):
        props = {"max_shared_mem": self.lds}
        if self.arch is not None:
            props["arch"] = self.arch
        return props


def _rocm(
    ac,
    monkeypatch,
    lds = GFX1151_LDS,
    arch = None,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (11, 5))
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising = False)
    driver = types.SimpleNamespace(active = types.SimpleNamespace(utils = _Utils(lds, arch)))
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


@pytest.mark.parametrize("arch", [None, "gfx1151", "gfx942:sramecc+:xnack-", "gfx1201"])
def test_rocm_bf16_picks(ac, monkeypatch, arch):
    _rocm(ac, monkeypatch, arch = arch)  # 64 KiB cards keep the register-staged model
    heuristic = [_tiles(c) for c in _pick(ac, "heuristic", 512, 512, BF16, None)]
    assert heuristic == [(64, 64, 128, 8, 3), (64, 64, 128, 8, 3), (64, 64, 128, 4, 3)]
    default = [_tiles(c) for c in _pick(ac, "default", 512, 512, BF16, None)]
    assert default == [(128, 128, 64, 8, 3), (64, 128, 64, 8, 3), (64, 128, 64, 4, 3)]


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
    assert [_tiles(c)[:3] + _tiles(c)[4:] for c in _pick(ac, "default", 512, 512, BF16, None)] == [
        (128, 128, 64, 3)
    ] * 3


def test_gfx950_picks_fit_compiled_lds(ac, monkeypatch):
    """The 64 KiB model (num_stages - 1 buffers) under-counted gfx950 by up to 1.5x: bf16 dX 64x64x256 x4
    compiles to 172464 B, over the whole 160 KiB LDS, and was accepted at an estimated 122880 B."""
    _rocm(ac, monkeypatch, lds = GFX950_LDS, arch = "gfx950:sramecc+:xnack-")
    for which in ("heuristic", "default"):
        for act, weight in ((BF16, None), (F32, BF16)):
            for kind, c in zip(("fwd", "dX", "dW"), _pick(ac, which, 1536, 2048, act, weight)):
                stages = 1 if kind == "dW" and act == F32 else c.num_stages
                key = (kind, act.itemsize, (weight or act).itemsize, _tiles(c)[:3] + (stages,))
                compiled = GFX950_COMPILED[key]
                assert compiled <= GFX950_LDS, (which, key, compiled)
    heuristic = [_tiles(c) for c in _pick(ac, "heuristic", 1536, 2048, BF16, None)]
    # Only the over-LDS dX tile shrinks; the fitting dW 4-stage tile (128960 B) stays.
    assert heuristic == [(64, 128, 128, 8, 3), (64, 64, 256, 8, 3), (64, 64, 256, 4, 4)]


def test_gfx950_estimate_bounds_compiled_lds(ac):
    for (kind, a, w, (m, n, k, s)), compiled in GFX950_COMPILED.items():
        c = types.SimpleNamespace(BLOCK_SIZE_M = m, BLOCK_SIZE_N = n, BLOCK_SIZE_K = k, num_stages = s)
        est = ac._estimate_smem(kind, c, a, w, ("rocm", 16))
        assert compiled <= est, (kind, a, w, (m, n, k, s), est, compiled)
        if not (
            kind == "dW" and a == 4
        ):  # float32 dW runs one stage: loose by design, as on gfx1151
            assert est <= compiled * 1.1 + 1024, (kind, a, w, (m, n, k, s), est, compiled)


@pytest.mark.parametrize(
    "arch,lds,env,model",
    [
        ("gfx1151", GFX1151_LDS, None, 0),
        ("gfx942:sramecc+:xnack-", GFX1151_LDS, None, 0),
        ("gfx950:sramecc+:xnack-", GFX950_LDS, None, 16),
        ("gfx1250", 327680, None, 8),
        (None, GFX1151_LDS, None, 0),
        (None, GFX950_LDS, None, 8),  # unknown arch past 64 KiB: the conservative async model
        ("gfx950", GFX950_LDS, "0", 0),
        ("gfx942", GFX1151_LDS, "1", 8),
    ],
)
def test_rocm_lds_model_by_arch(ac, monkeypatch, arch, lds, env, model):
    _rocm(ac, monkeypatch, lds = lds, arch = arch)
    if env is not None:
        monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", env)
    assert ac._rocm_lds_model(None, lds) == ("rocm", model)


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


def _compile_lds(
    fn,
    ptr_types,
    consts,
    num_warps,
    num_stages,
    arch = "gfx1151",
):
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
        target = GPUTarget("hip", arch, 64 if arch.startswith("gfx9") else 32),
        options = dict(num_warps = num_warps, num_stages = num_stages),
    )
    return kernel.metadata.shared


@pytest.mark.parametrize(
    "arch,lds,shapes",
    [
        ("gfx1151", GFX1151_LDS, ((512, 512), (512, 256), (1536, 2048))),
        ("gfx950", GFX950_LDS, ((1536, 2048),)),
    ],
)
def test_picked_configs_compile_within_lds(ac, monkeypatch, arch, lds, shapes):
    if tuple(int(x) for x in triton.__version__.split(".")[:2]) < (3, 6):
        pytest.skip("the LDS model is measured on Triton 3.6 and 3.8")
    try:
        from unsloth.kernels.moe.grouped_gemm.kernels import backward, forward
    except Exception as e:  # pragma: no cover
        pytest.skip(f"kernels unimportable: {e}")
    names = {F32: "*fp32", BF16: "*bf16"}
    real_driver = triton.runtime.driver
    _rocm(ac, monkeypatch, lds = lds, arch = arch)
    model = ac._rocm_lds_model(None, lds)
    picked = set()
    for which in ("heuristic", "default"):
        for act, weight in ((BF16, None), (F32, BF16)):
            for n, k in shapes:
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
            shared = _compile_lds(fn, ptrs, consts, warps, stages, arch)
        except Exception as e:
            if "hip" in str(e).lower() or "amd" in str(e).lower():  # pragma: no cover
                pytest.skip(f"no Triton AMD backend: {type(e).__name__}: {e}")
            raise
        tile = types.SimpleNamespace(
            BLOCK_SIZE_M = m, BLOCK_SIZE_N = bn, BLOCK_SIZE_K = bk, num_stages = stages
        )
        est = ac._estimate_smem(kind, tile, act.itemsize, weight.itemsize, model)
        assert shared <= est <= lds, (
            arch,
            kind,
            act,
            weight,
            n,
            k,
            (m, bn, bk, stages),
            shared,
            est,
        )
