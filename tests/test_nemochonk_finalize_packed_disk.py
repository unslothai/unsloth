# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from torch import nn

pytest.importorskip("transformers.modeling_layers")
pytest.importorskip("unsloth_zoo.block_swap_disk")
pytest.importorskip("unsloth_zoo.mxfp4_dequant")

from unsloth_zoo import block_swap_disk  # noqa: E402
from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam  # noqa: E402

from unsloth.models.nemochonk.modeling import NemoChonkExperts  # noqa: E402


class _MemoryStore:
    """Minimal aligned-read backing store matching block_swap_disk.read_bytes."""

    def __init__(self, blob: bytes) -> None:
        self._blob = bytearray(blob)

    def read(self, offset: int, buf: torch.Tensor) -> None:
        n = buf.numel()
        end = min(offset + n, len(self._blob))
        if end > offset:
            buf[: end - offset].copy_(
                torch.frombuffer(self._blob[offset:end], dtype = torch.uint8)
            )


def _spill(param: nn.Parameter, payload: torch.Tensor, store: _MemoryStore, offset: int) -> block_swap_disk.DiskRef:
    hold = block_swap_disk.placeholder_like(payload)
    ref = block_swap_disk.DiskRef(
        store, offset, payload.nbytes, payload.shape, payload.dtype, placeholder = hold
    )
    param.data = hold
    param._unsloth_disk = ref
    return ref


def _make_experts(blocks_bytes: torch.Tensor, scales_bytes: torch.Tensor) -> NemoChonkExperts:
    mod = NemoChonkExperts.__new__(NemoChonkExperts)
    nn.Module.__init__(mod)
    for name in ("gate_up", "down"):
        mod.register_parameter(
            f"{name}_blocks", nn.Parameter(blocks_bytes.clone(), requires_grad = False)
        )
        mod.register_parameter(
            f"{name}_scales", nn.Parameter(scales_bytes.clone(), requires_grad = False)
        )
    return mod


def _payloads():
    torch.manual_seed(0)
    blocks = torch.randint(1, 255, (2, 4, 2, 16), dtype = torch.uint8)
    scales = torch.randint(1, 255, (2, 4, 2), dtype = torch.uint8)
    return blocks, scales


def test_finalize_packed_carries_blocks_ref_and_restores_scales():
    blocks, scales = _payloads()
    down_blocks = torch.randint(1, 255, blocks.shape, dtype = torch.uint8)
    down_scales = torch.randint(1, 255, scales.shape, dtype = torch.uint8)
    # Non-zero, non-ALIGN-aligned offsets exercise read_bytes offset slicing.
    prefix = bytes(17)
    blob = (
        prefix
        + blocks.reshape(-1).numpy().tobytes()
        + scales.reshape(-1).numpy().tobytes()
        + down_blocks.reshape(-1).numpy().tobytes()
        + down_scales.reshape(-1).numpy().tobytes()
    )
    store = _MemoryStore(blob)
    gate_blocks_off = len(prefix)
    gate_scales_off = gate_blocks_off + blocks.nbytes
    down_blocks_off = gate_scales_off + scales.nbytes
    down_scales_off = down_blocks_off + down_blocks.nbytes

    mod = _make_experts(blocks, scales)
    mod._parameters["down_blocks"].data = down_blocks.clone()
    mod._parameters["down_scales"].data = down_scales.clone()
    gate_ref = _spill(mod._parameters["gate_up_blocks"], blocks, store, gate_blocks_off)
    _spill(mod._parameters["gate_up_scales"], scales, store, gate_scales_off)
    down_ref = _spill(mod._parameters["down_blocks"], down_blocks, store, down_blocks_off)
    _spill(mod._parameters["down_scales"], down_scales, store, down_scales_off)
    mod._parameters["gate_up_blocks"]._is_hf_initialized = True
    mod._parameters["gate_up_blocks"]._unsloth_pp_placeholder = True

    mod.finalize_packed()

    for name, ref, expected_scales in (
        ("gate_up", gate_ref, scales),
        ("down", down_ref, down_scales),
    ):
        proj = mod._parameters[f"{name}_proj"]
        assert isinstance(proj, Mxfp4ExpertParam)
        assert block_swap_disk.disk_ref(proj) is ref
        assert proj._unsloth_disk is ref
        assert proj.ds_shape == proj._original_shape
        assert torch.equal(proj.mxfp4_scales, expected_scales)
        assert all(st > 0 for st in proj.mxfp4_scales.stride())
        assert f"{name}_blocks" not in mod._parameters
        assert f"{name}_scales" not in mod._parameters
    gate_up = mod._parameters["gate_up_proj"]
    assert gate_up._is_hf_initialized is True
    assert gate_up._unsloth_pp_placeholder is True
    # Idempotent on second call.
    assert mod.finalize_packed() is mod


def test_finalize_packed_blocks_only_spilled_keeps_ram_scales():
    blocks, scales = _payloads()
    store = _MemoryStore(blocks.reshape(-1).numpy().tobytes())
    mod = _make_experts(blocks, scales)
    blocks_ref = _spill(mod._parameters["gate_up_blocks"], blocks, store, 0)

    mod.finalize_packed()

    gate_up = mod._parameters["gate_up_proj"]
    assert block_swap_disk.disk_ref(gate_up) is blocks_ref
    assert torch.equal(gate_up.mxfp4_scales, scales)


def test_finalize_packed_scales_only_spilled_restores_scales_without_disk_ref():
    blocks, scales = _payloads()
    store = _MemoryStore(scales.reshape(-1).numpy().tobytes())
    mod = _make_experts(blocks, scales)
    _spill(mod._parameters["gate_up_scales"], scales, store, 0)

    mod.finalize_packed()

    gate_up = mod._parameters["gate_up_proj"]
    assert getattr(gate_up, "_unsloth_disk", None) is None
    assert torch.equal(gate_up.data, blocks)
    assert torch.equal(gate_up.mxfp4_scales, scales)


def test_finalize_packed_non_spilled_leaves_disk_ref_unset():
    blocks, scales = _payloads()
    mod = _make_experts(blocks, scales)

    mod.finalize_packed()

    gate_up = mod._parameters["gate_up_proj"]
    assert getattr(gate_up, "_unsloth_disk", None) is None
    assert torch.equal(gate_up.data, blocks)
    assert torch.equal(gate_up.mxfp4_scales, scales)


@pytest.mark.parametrize("stack,target", [("gate_up", "blocks"), ("gate_up", "scales"), ("down", "blocks")])
def test_finalize_packed_rewritten_spilled_tensor_raises_without_deleting_params(stack, target):
    blocks, scales = _payloads()
    store = _MemoryStore(blocks.reshape(-1).numpy().tobytes() + scales.reshape(-1).numpy().tobytes())
    mod = _make_experts(blocks, scales)
    for name in ("gate_up", "down"):
        _spill(mod._parameters[f"{name}_blocks"], blocks, store, 0)
        _spill(mod._parameters[f"{name}_scales"], scales, store, blocks.nbytes)
    mod._parameters[f"{stack}_{target}"].data = (blocks if target == "blocks" else scales).clone()

    with pytest.raises(RuntimeError, match = "rewritten before training started"):
        mod.finalize_packed()
    for name in ("gate_up", "down"):
        assert f"{name}_blocks" in mod._parameters
        assert f"{name}_scales" in mod._parameters
        assert f"{name}_proj" not in mod._parameters
