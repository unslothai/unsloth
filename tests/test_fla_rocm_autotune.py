# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
import types

import pytest

U = pytest.importorskip("unsloth.models._utils")
_REAL_MEASURED_HERE = U._fla_rocm_configs_measured_here
_REAL_DEVICE_MEASURED = getattr(U, "_fla_rocm_device_measured", None)


class _Config:
    pre_hook = None

    def __init__(self, num_warps, num_stages, **kwargs):
        self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages

    def __repr__(self):
        return f"Config({self.kwargs}, {self.num_warps}, {self.num_stages})"


def _configs():
    return [_Config(w, s, BV = bv) for w in (2, 4, 8) for s in (1, 2) for bv in (32, 64)]


@pytest.fixture
def fake_fla(monkeypatch):
    class CachedAutotuner:
        def __init__(
            self,
            kernel_name,
            keep = None,
        ):
            self.kernel_name = kernel_name
            self.configs = _configs()
            self.keep = keep

        def prune_configs(self, kwargs):
            return [c for c in self.configs if self.keep is None or self.keep(c)]

    mod = types.ModuleType("fla.ops.utils.cache")
    mod.CachedAutotuner = CachedAutotuner
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", mod)
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE", raising = False)
    monkeypatch.setattr(U, "_fla_rocm_configs_measured_here", lambda: True)
    monkeypatch.setattr(U, "_fla_rocm_device_measured", lambda index: True, raising = False)
    return CachedAutotuner


DHU = "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"


def test_rocm_narrows_listed_kernel_to_its_config(fake_fla, monkeypatch):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    U.patch_fla_rocm_autotune()
    U.patch_fla_rocm_autotune()
    picked = fake_fla(DHU).prune_configs({})
    assert [(c.kwargs, c.num_warps, c.num_stages) for c in picked] == [({"BV": 32}, 4, 1)]


def test_rocm_narrows_the_zoo_precompile_list_too(fake_fla, monkeypatch):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    original = fake_fla.prune_configs

    def prune_configs(self, kwargs):
        configs = original(self, kwargs)
        self._unsloth_to_compile = configs
        return configs

    fake_fla.prune_configs = prune_configs
    U.patch_fla_rocm_autotune()
    tuner = fake_fla(DHU)
    picked = tuner.prune_configs({})
    assert len(picked) == 1 and tuner._unsloth_to_compile == picked
    other = fake_fla("some_other_fla_kernel")
    assert len(other.prune_configs({})) == len(other._unsloth_to_compile) == len(_configs())


def test_rocm_keeps_full_autotune_when_unlisted_or_pruned(fake_fla, monkeypatch):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    U.patch_fla_rocm_autotune()
    assert len(fake_fla("some_other_fla_kernel").prune_configs({})) == len(_configs())
    no_bv32 = fake_fla(DHU, keep = lambda c: c.kwargs["BV"] == 64)
    assert len(no_bv32.prune_configs({})) == 6


@pytest.mark.parametrize("device, env", [("cuda", None), ("hip", "1"), ("xpu", None)])
def test_cuda_and_opt_out_keep_full_autotune(fake_fla, monkeypatch, device, env):
    monkeypatch.setattr(U, "DEVICE_TYPE", device)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_FLA_AUTOTUNE", env)
    U.patch_fla_rocm_autotune()
    assert not getattr(fake_fla.prune_configs, "_unsloth_rocm_narrow", False)
    assert len(fake_fla(DHU).prune_configs({})) == len(_configs())


def test_cdna_keeps_full_autotune(fake_fla, monkeypatch):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    monkeypatch.setattr(U, "_fla_rocm_configs_measured_here", lambda: False)
    U.patch_fla_rocm_autotune()
    assert len(fake_fla(DHU).prune_configs({})) == len(_configs())


def test_listed_configs_exist_in_fla(monkeypatch):
    pytest.importorskip("fla.ops.utils.cache")
    import gc
    import importlib

    for mod in (
        "fla.ops.common.chunk_delta_h",
        "fla.ops.common.chunk_o",
        "fla.ops.gated_delta_rule.wy_fast",
        "fla.ops.gated_delta_rule.chunk_fwd",
        "fla.ops.utils.cumsum",
        "fla.modules.l2norm",
    ):
        try:
            importlib.import_module(mod)
        except Exception:
            pass
    from fla.ops.utils.cache import CachedAutotuner

    found = {}
    for obj in gc.get_objects():
        if issubclass(type(obj), CachedAutotuner) and obj.kernel_name in U._FLA_ROCM_CONFIGS:
            found[obj.kernel_name] = U._fla_rocm_preferred(obj, obj.configs) is not None
    if not found:
        pytest.skip("fla not injected here: zoo vendors it only on a CUDA / ROCm host")
    assert all(found.values()), found


class _Operand:
    def __init__(self, index):
        self.device = U.torch.device("cuda", index)


@pytest.mark.parametrize("archs", [("gfx1151", "gfx942"), ("gfx942", "gfx1151")])
def test_mixed_host_narrows_per_launch_device(fake_fla, monkeypatch, archs):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    monkeypatch.setattr(U, "_fla_rocm_configs_measured_here", _REAL_MEASURED_HERE)
    if _REAL_DEVICE_MEASURED is not None:
        monkeypatch.setattr(U, "_fla_rocm_device_measured", _REAL_DEVICE_MEASURED)
        monkeypatch.setattr(U, "_FLA_ROCM_ARCH_MEASURED", {})
    monkeypatch.setattr(U.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(U.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        U.torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(gcnArchName = archs[index] + ":xnack-"),
    )
    U.patch_fla_rocm_autotune()
    narrowed = {arch: arch.startswith("gfx115") for arch in archs}
    for index, arch in enumerate(archs):
        kept = fake_fla(DHU).prune_configs({"q": _Operand(index)})
        assert (len(kept) == 1) == narrowed[arch], (index, arch, kept)
    kept = fake_fla(DHU).prune_configs({})
    assert (len(kept) == 1) == narrowed[archs[0]]


def _vendored_fla_cache(monkeypatch):
    import importlib.util
    from pathlib import Path

    zoo = pytest.importorskip("unsloth_zoo")
    triton = pytest.importorskip("triton")
    path = Path(zoo.__file__).parent / "_vendored/fla/ops/utils/cache.py"
    if not path.exists():
        pytest.skip("this unsloth_zoo does not vendor fla")
    spec = importlib.util.spec_from_file_location("fla.ops.utils.cache", path)
    cache = importlib.util.module_from_spec(spec)
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", cache)
    spec.loader.exec_module(cache)
    cache.FLA_CACHE_MODE = cache.FlaCacheMode.DISABLED
    return cache, triton


def _hip_host(
    monkeypatch,
    archs,
    current = 0,
):
    monkeypatch.setattr(U, "DEVICE_TYPE", "hip")
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE", raising = False)
    monkeypatch.setattr(U, "_FLA_ROCM_ARCH_MEASURED", {}, raising = False)
    monkeypatch.setattr(U, "_FLA_ROCM_DEVICE_ARCH", {}, raising = False)
    monkeypatch.setattr(U.torch.cuda, "device_count", lambda: len(archs))
    monkeypatch.setattr(U.torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(
        U.torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(gcnArchName = archs[index] + ":xnack-"),
    )


def _dhu_tuner(cache, triton, monkeypatch, reuse):
    class Kernel:
        @staticmethod
        def fn():
            pass

        def run(self, q, T, **meta):
            return meta["BV"]

    Kernel.fn.__name__ = DHU
    configs = [triton.Config({"BV": bv}, num_warps = 4, num_stages = 1) for bv in (32, 64)]
    tuner = cache.CachedAutotuner(Kernel(), ["q", "T"], configs, ["T"], None, None)
    tuner.cache_results = False
    benched = []

    def bench(*args, config, **kwargs):
        benched.append(config.kwargs["BV"])
        return -config.kwargs["BV"]

    monkeypatch.setattr(tuner, "_bench", bench)
    if reuse:
        # unsloth_zoo's compile_fla_no_autotune: the first winner answers every key.
        class ReuseBestCache(dict):
            def __contains__(self, key):
                return len(self) > 0 or super().__contains__(key)

            def __getitem__(self, key):
                if not super().__contains__(key) and len(self) > 0:
                    return next(iter(self.values()))
                return super().__getitem__(key)

        tuner.cache = ReuseBestCache()
    return tuner, benched


def _on(index):
    return types.SimpleNamespace(device = U.torch.device("cuda", index), dtype = U.torch.bfloat16)


@pytest.mark.parametrize("reuse", [False, True], ids = ["triton", "zoo_reuse_fast_path"])
@pytest.mark.parametrize(
    "archs", [("gfx1151", "gfx942"), ("gfx942", "gfx1151"), ("gfx950", "gfx1151")]
)
def test_mixed_host_shared_tuner_keeps_each_arch_winner(monkeypatch, archs, reuse):
    cache, triton = _vendored_fla_cache(monkeypatch)
    _hip_host(monkeypatch, archs)
    U.patch_fla_autotuner_fast_path() if reuse else U.patch_fla_rocm_autotune()
    expected = {i: 32 if arch.startswith("gfx115") else 64 for i, arch in enumerate(archs)}
    for order in ((0, 1), (1, 0)):
        tuner, benched = _dhu_tuner(cache, triton, monkeypatch, reuse)
        for rep in range(2):
            for index in order:
                assert tuner.run(q = _on(index), T = 512) == expected[index], (order, index)
                assert tuner.best_config.kwargs["BV"] == expected[index]
            if rep == 0:
                first = list(benched)
        # Older Triton also times the single narrowed gfx115x config, so 2 or 3 benchmarks.
        assert benched == first and benched.count(64) == 1 and len(benched) in (2, 3)
        assert tuner.run(q = _on(order[0]), T = 1024) == expected[order[0]]


@pytest.mark.parametrize("archs", [("gfx1151",), ("gfx1151", "gfx1151"), ("gfx942", "gfx942")])
def test_single_arch_host_keeps_the_shared_tuner(monkeypatch, archs):
    cache, triton = _vendored_fla_cache(monkeypatch)
    _hip_host(monkeypatch, archs)
    stock = cache.CachedAutotuner.run
    U.patch_fla_rocm_autotune()
    assert cache.CachedAutotuner.run is stock
    U.patch_fla_autotuner_fast_path()
    run = cache.CachedAutotuner.run
    assert getattr(run, "_unsloth_fast_path", False) and not getattr(
        run, "_unsloth_per_arch", False
    )
    assert run.__wrapped__ is stock
    tuner, _ = _dhu_tuner(cache, triton, monkeypatch, reuse = True)
    tuner.run(q = _on(0), T = 512)
    assert "_unsloth_arch_tuners" not in tuner.__dict__


def test_fast_path_installed_after_per_arch_dispatch_stays_inside_it(monkeypatch):
    cache, triton = _vendored_fla_cache(monkeypatch)
    _hip_host(monkeypatch, ("gfx942", "gfx1151"))
    stock = cache.CachedAutotuner.run
    U.patch_fla_rocm_autotune()
    U.patch_fla_autotuner_fast_path()
    U.patch_fla_autotuner_fast_path()
    run = cache.CachedAutotuner.run
    assert run._unsloth_per_arch and run.__wrapped__._unsloth_fast_path
    assert run.__wrapped__.__wrapped__ is stock


def test_positional_operand_narrows_by_its_own_device(monkeypatch):
    cache, triton = _vendored_fla_cache(monkeypatch)
    _hip_host(monkeypatch, ("gfx942", "gfx1151"), current = 1)
    U.patch_fla_rocm_autotune()
    tuner, _ = _dhu_tuner(cache, triton, monkeypatch, reuse = False)
    assert tuner.run(_on(0), T = 512) == 64


@pytest.mark.parametrize("archs", [("gfx942", "gfx1151"), ("gfx1151", "gfx942")])
def test_mixed_host_arch_tuners_restore_their_own_buffers(monkeypatch, archs):
    # restore_value=['cache'] (fla's conv decode update): each architecture copy must save and restore
    # through its own state, or interleaved cold tunes write one launch's buffer into the other's.
    cache, triton = _vendored_fla_cache(monkeypatch)
    _hip_host(monkeypatch, archs)
    U.patch_fla_rocm_autotune()

    class Kernel:
        @staticmethod
        def fn():
            pass

    configs = [triton.Config({"BV": bv}, num_warps = 4, num_stages = 1) for bv in (32, 64)]
    tuner = cache.CachedAutotuner(Kernel(), ["q", "cache"], configs, ["q"], None, ["cache"])
    a = U._fla_rocm_arch_tuner(tuner, (), {"q": _on(0)})
    b = U._fla_rocm_arch_tuner(tuner, (), {"q": _on(1)})
    assert a is not b and a is not tuner and b is not tuner
    buf_a, buf_b = U.torch.tensor([10.0]), U.torch.tensor([20.0])
    a.pre_hook({"q": _on(0), "cache": buf_a})
    b.pre_hook({"q": _on(1), "cache": buf_b})
    buf_a += 1
    buf_b += 1
    a.post_hook({"q": _on(0), "cache": buf_a}, None)
    b.post_hook({"q": _on(1), "cache": buf_b}, None)
    assert (buf_a.item(), buf_b.item()) == (10.0, 20.0)
    assert not getattr(tuner, "restore_copies", {})
