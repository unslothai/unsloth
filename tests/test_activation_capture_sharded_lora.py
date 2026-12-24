# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tensor-parallel and FSDP2 runs shard LoRA weights; the one capturing rank must not reduce them alone."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

_SRC = Path(__file__).resolve().parents[1] / "unsloth" / "activation_capture.py"
_spec = importlib.util.spec_from_file_location("activation_capture_sharded_under_test", _SRC)
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)


@pytest.fixture
def mesh(tmp_path):
    pytest.importorskip("torch.distributed.tensor")
    if dist.is_initialized() or not dist.is_gloo_available():
        pytest.skip("needs its own gloo process group")
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group("gloo", store = dist.HashStore(), rank = 0, world_size = 1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_sharded_adapters_are_skipped(mesh):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    def sharded(shape, placement):
        return SimpleNamespace(
            weight = torch.nn.Parameter(DTensor.from_local(torch.ones(shape), mesh, [placement]))
        )

    plain = (SimpleNamespace(weight = torch.ones(2, 8)), SimpleNamespace(weight = torch.ones(4, 2)))
    capture = SimpleNamespace(
        _lora_modules = {
            0: [
                ("q_proj", sharded((2, 8), Replicate()), sharded((4, 2), Shard(0))),
                ("k_proj", *plain),
            ]
        }
    )
    norms = ac.ActivationCapture._compute_lora_norms(capture)
    assert list(norms[0]) == ["k_proj"]
    assert norms[0]["k_proj"] == pytest.approx((plain[1].weight @ plain[0].weight).norm().item())
