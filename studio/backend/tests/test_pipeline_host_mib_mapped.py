# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


def test_a_checkpoint_mapped_whole_counts_only_the_weights_still_in_it(tmp_path):
    """MiniMax-H3's file is one storage; pinning copies some of its layers out."""
    n = 1 << 20
    path = tmp_path / "w.bin"
    path.write_bytes(b"\0" * (8 * n))
    whole = torch.from_file(str(path), shared = False, size = 8 * n, dtype = torch.uint8)
    layers = torch.nn.ModuleList(torch.nn.Linear(1, 1, bias = False) for _ in range(8))
    for i, layer in enumerate(layers):
        view = whole[i * n : (i + 1) * n]
        layer.weight = torch.nn.Parameter(view if i == 0 else view.clone(), requires_grad = False)
    from core.inference.video_load_host_ram import mapped_host_mib

    if not mapped_host_mib([layers]):
        pytest.skip("no /proc/self/maps")
    assert mapped_host_mib([layers]) == 1
    assert dm.pipeline_host_mib(types.SimpleNamespace(components = {"transformer": layers})) == 7


def test_weights_that_share_bytes_of_the_file_count_once(tmp_path):
    from core.inference.video_load_host_ram import mapped_host_mib

    n = 1 << 20
    path = tmp_path / "w.bin"
    path.write_bytes(b"\0" * (8 * n))
    whole = torch.from_file(str(path), shared = False, size = 8 * n, dtype = torch.uint8)
    square = whole[: 4 * n].view(4, n)

    def mib(*views):
        mod = torch.nn.Module()
        for i, view in enumerate(views):
            mod.register_buffer(f"w{i}", view)
        return mapped_host_mib([mod])

    if not mib(whole):
        pytest.skip("no /proc/self/maps")
    assert mib(whole[:n], whole[: 3 * n], whole[2 * n : 5 * n], whole.view(8, n)[:5]) == 5
    assert mib(square.t(), square[:, : n // 2], square[:, n // 2 :]) == 4
    assert mib(whole[:n].expand(6, n), whole[:0]) == 1


def test_idle_staging_memory_of_the_outgoing_model_is_credited(monkeypatch):
    """Unpinned streaming leaves torch's pinned pool full; the unload empties it."""
    held = torch.nn.Linear(1, 1, bias = False)
    held.weight = torch.nn.Parameter(torch.ones(8 << 20, dtype = torch.uint8), requires_grad = False)
    pipe = types.SimpleNamespace(components = {"transformer": held})
    stats = {"allocated_bytes.current": 2698 << 20, "active_bytes.current": 131 << 20}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "host_memory_stats", lambda: stats, raising = False)
    assert dm.pipeline_host_mib(pipe) == 8 + 2567
    assert dm.pipeline_host_mib(None) == 0

    def unsupported():
        raise RuntimeError("no host stats")

    monkeypatch.setattr(torch.cuda, "host_memory_stats", unsupported, raising = False)
    assert dm.pipeline_host_mib(pipe) == 8
