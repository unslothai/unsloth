# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""What the short Triton launch needs on ROCm, checked without a GPU."""

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
from unsloth.kernels import triton_launch  # noqa: E402


def test_rocm_keys_see_the_storage_size(monkeypatch):
    # Triton on ROCm compiles 32 bit offsets for a storage below 2 GiB: a view of a larger one needs its own entry.
    small = torch.empty(8, device = "meta")
    large = torch.empty((1 << 31) + 64, dtype = torch.uint8, device = "meta")[:32].view(torch.float32)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda self: 0)
    monkeypatch.setattr(triton_launch, "_HIP", True)
    assert triton_launch._tensor_key(small) != triton_launch._tensor_key(large)
    monkeypatch.setattr(triton_launch, "_HIP", False)
    assert triton_launch._tensor_key(small) == triton_launch._tensor_key(large)


def test_rocm_needs_triton_3_6(monkeypatch):
    versions = {"3.5.1": False, "3.6.0+rocm7.13.0": True, "3.8.0": True, "4.0": True, "?": False}
    for version, ok in versions.items():
        monkeypatch.setattr(triton, "__version__", version, raising = False)
        assert triton_launch._launcher_known() is ok


def test_rocm_callers_go_through_launch(monkeypatch):
    # relaunch() skips the key, and with it the storage size.
    monkeypatch.setattr(triton_launch, "_ENABLED", True)
    monkeypatch.setattr(triton_launch, "_hooks_set", lambda: False)
    monkeypatch.setattr(triton_launch, "_HIP", True)
    assert triton_launch.relaunch((None, ()), (1,), 0, ()) is False


class _Kernel:
    """Stands in for a compiled Triton kernel: counts Triton's own launches and the short ones."""

    def __init__(self, arg_names):
        self.arg_names = arg_names
        self.function = self.packed_metadata = None
        self.own = self.short = 0

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.own += 1
            return self

        return launch

    def run(self, *args):
        self.short += 1


@pytest.mark.parametrize("hip", [True, False], ids = ["rocm", "cuda"])
def test_a_chain_of_4bit_layers_stays_on_the_short_launch(monkeypatch, hip):
    nf4 = pytest.importorskip("unsloth.kernels.nf4")
    kernel = _Kernel(nf4._nf4_dequant_kernel.arg_names)
    monkeypatch.setattr(nf4, "_nf4_dequant_kernel", kernel)
    monkeypatch.setattr(nf4, "_config_for", lambda *a: (4, 4, True, False, 0))
    monkeypatch.setattr(triton_launch, "_HIP", hip)
    monkeypatch.setattr(triton_launch, "_ENABLED", True)
    monkeypatch.setattr(triton_launch, "_CACHE", {})
    monkeypatch.setattr(triton_launch, "_raw_stream", lambda index: 0)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda self: 0)
    layers, steps = 12, 3
    code = torch.zeros(16)
    weights = [(torch.zeros(64 * 32, 1, dtype = torch.uint8), torch.zeros(64)) for _ in range(layers)]
    out = torch.empty(64, 64)
    for _ in range(steps):
        for W, absmax in weights:
            rerun = nf4.dequantize_nf4_planned(W, absmax, None, None, None, code, 64, 1, out)
            # On ROCm a plan would never run, only keep the weight's memory after the model moves.
            assert (rerun is None) is hip
    assert (kernel.own, kernel.short) == (1, layers * steps - 1)
