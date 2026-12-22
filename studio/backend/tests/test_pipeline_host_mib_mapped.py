# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unloading a model does not free its file-mapped weights twice: ``MemAvailable`` already counts them."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_memory as dm  # noqa: E402


def test_mapped_weights_of_the_outgoing_model_are_not_credited_twice(tmp_path):
    n = 4 << 20
    path = tmp_path / "w.bin"
    path.write_bytes(b"\0" * n)
    mapped, held = torch.nn.Linear(1, 1, bias = False), torch.nn.Linear(1, 1, bias = False)
    mapped.weight = torch.nn.Parameter(
        torch.from_file(str(path), shared = False, size = n, dtype = torch.uint8), requires_grad = False
    )
    held.weight = torch.nn.Parameter(torch.ones(2 * n, dtype = torch.uint8), requires_grad = False)
    pipe = types.SimpleNamespace(components = {"text_encoder": mapped, "transformer": held})
    from core.inference.video_load_host_ram import mapped_host_mib

    if not mapped_host_mib(pipe.components):
        pytest.skip("no /proc/self/maps")
    assert dm.pipeline_host_mib(pipe) == 8
