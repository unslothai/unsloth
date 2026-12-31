# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import pathlib
import sys
import types

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

triton = pytest.importorskip("triton")
import unsloth  # noqa: E402, F401
from unsloth.utils import prefix_grouper_hf  # noqa: E402
from unsloth.utils.prefix_grouper_hf import use_fla_autotuner  # noqa: E402


def _kernel_module():
    module = types.ModuleType("tree_gated_delta_rule")
    source = """
import triton
import triton.language as tl

@triton.autotune(
    configs = [triton.Config({}, num_warps = w, num_stages = s) for w in (2, 4, 8) for s in (2, 3, 4)],
    key = ["K", "V"],
)
@triton.jit
def recompute_w_u_fwd_kernel(x, K: tl.constexpr, V: tl.constexpr):
    pass

@triton.autotune(
    configs = [triton.Config({}, num_warps = 4, num_stages = s) for s in (2, 3, 4)], key = ["K", "V"]
)
@triton.jit
def prepare_wy_repr_bwd_kernel(x, K: tl.constexpr, V: tl.constexpr):
    pass

@triton.autotune(
    configs = [triton.Config({}, num_warps = 4, num_stages = s) for s in (2, 3, 4)], key = ["K", "V"]
)
@triton.jit
def chunk_bwd_kernel_dv_local(x, K: tl.constexpr, V: tl.constexpr):
    pass

@triton.autotune(
    configs = [
        triton.Config({"BK": 32, "BV": 32}, num_warps = 2, num_stages = 3),
        triton.Config({"BK": 64, "BV": 64}, num_warps = 4, num_stages = 4),
    ],
    key = ["K", "V"],
)
@triton.jit
def chunk_fwd_kernel_o(x, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    pass

@triton.heuristics({"HAS_SCALE": lambda args: args["scale"] is not None})
@triton.autotune(configs = [triton.Config({}, num_warps = w) for w in (1, 2, 4, 8)], key = ["H"])
@triton.jit
def chunk_local_cumsum_scalar_kernel(x, scale, H: tl.constexpr, HAS_SCALE: tl.constexpr):
    pass

@triton.jit
def not_tuned(x):
    pass
"""
    # Triton reads a kernel's source from its file.
    return module, source


@pytest.fixture
def kernels(tmp_path):
    module, source = _kernel_module()
    path = tmp_path / "tree_gated_delta_rule.py"
    path.write_text(source)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


@pytest.fixture
def fla_cache(monkeypatch):
    import unsloth_zoo

    path = pathlib.Path(unsloth_zoo.__file__).parent / "_vendored/fla/ops/utils/cache.py"
    spec = importlib.util.spec_from_file_location("fla.ops.utils.cache", path)
    cache = importlib.util.module_from_spec(spec)
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", cache)
    spec.loader.exec_module(cache)
    return cache


@pytest.mark.skipif(torch.version.hip is not None, reason = "the measured configs are NVIDIA's")
def test_trl_delta_rule_kernels_compile_the_measured_config(kernels, fla_cache, monkeypatch):
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE_PRUNE", raising = False)
    monkeypatch.delenv("UNSLOTH_FLA_FULL_AUTOTUNE", raising = False)
    if not hasattr(fla_cache, "_measured_pick"):
        pytest.skip("this unsloth_zoo has no measured configs")
    monkeypatch.setattr(fla_cache, "_operand_device", lambda *a: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 6))
    monkeypatch.setattr(prefix_grouper_hf, "_launch_card", lambda operands: (8, 6))
    tuner, plain = kernels.recompute_w_u_fwd_kernel, kernels.not_tuned
    assert use_fla_autotuner(use_fla_autotuner(kernels)) is kernels
    assert type(tuner) is fla_cache.CachedAutotuner and kernels.not_tuned is plain
    tuner.nargs = {}
    for width, configs in ((128, 1), (64, 9)):
        kept = tuner.prune_configs({"K": width, "V": width})
        assert len(kept) == configs
    assert (tuner.prune_configs({"K": 128, "V": 128})[0].num_warps, len(tuner.configs)) == (4, 9)


@pytest.mark.skipif(torch.version.hip is not None, reason = "the measured configs are NVIDIA's")
@pytest.mark.parametrize("full", ["0", "1"])
def test_every_layer_launches_the_settled_config(kernels, fla_cache, monkeypatch, full):
    if not hasattr(fla_cache, "_measured_pick"):
        pytest.skip("this unsloth_zoo has no measured configs")
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE_PRUNE", raising = False)
    monkeypatch.setenv("UNSLOTH_FLA_FULL_AUTOTUNE", full)
    monkeypatch.setattr(fla_cache, "_operand_device", lambda *a: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 6))
    monkeypatch.setattr(prefix_grouper_hf, "_launch_card", lambda operands: (8, 6))
    timed_kernels = (
        "prepare_wy_repr_bwd_kernel",
        "chunk_bwd_kernel_dv_local",
        "chunk_fwd_kernel_o",
    )
    timed, launched = [], []

    def bench(self, *args, config, **kwargs):
        timed.append(config.num_stages)
        return [1.0 / config.num_stages]

    monkeypatch.setattr(triton.runtime.autotuner.Autotuner, "_bench", bench)

    def launch(
        self,
        *args,
        warmup = False,
        **kwargs,
    ):
        if not warmup:
            launched.append((self.__name__, kwargs["num_warps"], kwargs["num_stages"]))

    monkeypatch.setattr(triton.runtime.jit.JITFunction, "run", launch)
    use_fla_autotuner(kernels)
    x = torch.zeros(1)
    for _layer in range(3):
        kernels.chunk_local_cumsum_scalar_kernel[(1,)](x, scale = 1.0, H = 16)
        kernels.recompute_w_u_fwd_kernel[(1,)](x, K = 128, V = 128)
        for name in timed_kernels:
            getattr(kernels, name)[(1,)](x, K = 128, V = 128)
    if full == "1":
        assert len(timed) == 4 + 9 + 3 + 3 + 2
    else:
        assert timed == [2, 3, 4] * 2 + [3, 4]  # timed_kernels, once
        layer = [("chunk_local_cumsum_scalar_kernel", 1, 3), ("recompute_w_u_fwd_kernel", 4, 3)]
        layer += [(name, 4, 4) for name in timed_kernels]
        assert launched == layer * 3


@pytest.mark.skipif(torch.version.hip is not None, reason = "the measured configs are NVIDIA's")
def test_each_card_has_its_own_picks(kernels, fla_cache, monkeypatch):
    if not hasattr(fla_cache, "_measured_pick"):
        pytest.skip("this unsloth_zoo has no measured configs")
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE_PRUNE", raising = False)
    monkeypatch.delenv("UNSLOTH_FLA_FULL_AUTOTUNE", raising = False)
    card = [None]
    monkeypatch.setattr(fla_cache, "_operand_device", lambda *a: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: card[0])
    monkeypatch.setattr(prefix_grouper_hf, "_launch_card", lambda operands: card[0])
    name = "chunk_bwd_kernel_dv_local"
    picks = {(8, 6): {name: None}, (8, 9): {name: ({}, 4, 2)}, (12, 0): {}}
    monkeypatch.setattr(prefix_grouper_hf, "_TRL_PICKS", picks)
    tuner = use_fla_autotuner(kernels).chunk_bwd_kernel_dv_local
    tuner.nargs = {}

    def stages(size = 128):
        return [c.num_stages for c in tuner.prune_configs({"K": size, "V": size})]

    # Timed, TRL's own pick, fla's table, and a card without measurements; twice, as cards can alternate.
    for _ in range(2):
        for card[0], left in (
            ((8, 6), [2, 3, 4]),
            ((8, 9), [2]),
            ((12, 0), [3]),
            ((9, 0), [2, 3, 4]),
        ):
            assert stages() == left
    card[0] = (8, 9)
    assert stages(64) == [2, 3, 4]
    monkeypatch.setenv("UNSLOTH_FLA_FULL_AUTOTUNE", "1")
    assert stages() == [2, 3, 4]


def test_amd_cards_tune_as_before(kernels, fla_cache, monkeypatch):
    monkeypatch.setattr("unsloth.import_fixes._is_rocm_torch", lambda torch: True)
    kind = type(kernels.recompute_w_u_fwd_kernel)
    assert kind is not fla_cache.CachedAutotuner
    assert use_fla_autotuner(kernels) is kernels
    assert type(kernels.recompute_w_u_fwd_kernel) is kind


def test_without_fla_trl_tunes_as_before(kernels, monkeypatch):
    monkeypatch.setitem(sys.modules, "fla", None)
    kind = type(kernels.recompute_w_u_fwd_kernel)
    assert use_fla_autotuner(kernels) is kernels
    assert type(kernels.recompute_w_u_fwd_kernel) is kind
