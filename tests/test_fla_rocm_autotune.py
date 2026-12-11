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
        if isinstance(obj, CachedAutotuner) and obj.kernel_name in U._FLA_ROCM_CONFIGS:
            found[obj.kernel_name] = U._fla_rocm_preferred(obj, obj.configs) is not None
    if not found:
        pytest.skip("fla not injected here: zoo vendors it only on a CUDA / ROCm host")
    assert all(found.values()), found


class _Operand:
    def __init__(self, index):
        self.device = U.torch.device("cuda", index)


@pytest.mark.parametrize("archs", [("gfx1151", "gfx942"), ("gfx942", "gfx1151")])
def test_mixed_host_narrows_per_launch_device(fake_fla, monkeypatch, archs):
    # Device 0's arch must not decide pruning for a launch on device 1, in either order.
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
    # No tensor operand: the current device decides.
    kept = fake_fla(DHU).prune_configs({})
    assert (len(kept) == 1) == narrowed[archs[0]]
