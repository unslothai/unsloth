# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")
block_swap = pytest.importorskip("unsloth_zoo.block_swap")
disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _nemochonk_reference as reference  # noqa: E402
from _roomy_host import pin_roomy_host  # noqa: E402

from unsloth.models.nemochonk import register_nemochonk  # noqa: E402
from unsloth.models.nemochonk.convert import convert_checkpoint  # noqa: E402

RAW = ("gate_up_blocks", "gate_up_scales", "down_blocks", "down_scales")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    if disk.disk_tier_reason() is not None:
        pytest.skip(reason = f"no disk tier here: {disk.disk_tier_reason()}")
    pin_roomy_host(monkeypatch)
    (tmp_path / "spill").mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path / "spill"))
    for key in ("DISK", "DISK_INPLACE", "HOST_LIMIT"):
        monkeypatch.delenv(f"UNSLOTH_OFFLOAD_{key}", raising = False)
    monkeypatch.setattr(disk, "_SPILL", [])
    params = reference.params()
    params["vocab_size"] = 256
    released, converted = str(tmp_path / "released"), str(tmp_path / "converted")
    reference.make(released, params)
    convert_checkpoint(released, converted)
    register_nemochonk()
    return converted


def _load(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype = torch.float32).eval()


def _load_on_disk(path, monkeypatch):
    # Host RAM holds none of the layers, so the load spills all of them.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    with block_swap.load_layers_to_host(1024) as state:
        model = _load(path)
    assert state.disk and sorted(state.disk) == sorted(state.indices)
    return model


def _from_disk(ref):
    data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
    return data.view(ref.dtype).view(ref.shape).clone()


def test_a_load_that_spills_the_experts_equals_one_in_ram(checkpoint, monkeypatch):
    want, model = _load(checkpoint), _load_on_disk(checkpoint, monkeypatch)
    expected, stacks = dict(want.named_parameters()), 0
    for name, p in model.named_parameters():
        ref = disk.disk_ref(p)
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            assert ref is not None, name
            assert torch.equal(p.mxfp4_scales, expected[name].mxfp4_scales), name
            assert p.mxfp4_scales.device == p.device and p.ds_shape == expected[name].ds_shape
            stacks += 1
        if ref is not None:
            p.data = _from_disk(ref)
        assert torch.equal(p.data, expected[name].data), name
    assert stacks
    ids = torch.arange(24)[None]
    with torch.no_grad():
        assert torch.equal(model(ids).logits, want(ids).logits)


@pytest.mark.parametrize("bad", RAW[1:])
def test_a_stack_that_cannot_be_read_leaves_the_module_whole(checkpoint, monkeypatch, bad):
    from unsloth.models.nemochonk.modeling import NemoChonkExperts

    with monkeypatch.context() as patch:
        patch.setattr(NemoChonkExperts, "finalize_packed", lambda self: self)
        model = _load_on_disk(checkpoint, monkeypatch)
    experts = next(m for m in model.modules() if isinstance(m, NemoChonkExperts))
    raw = {name: experts._parameters[name] for name in RAW}
    ref = raw[bad]._unsloth_disk
    if bad.endswith("_scales"):

        class Unreadable:
            def read(self, *args):
                raise OSError("disk read failed")

        raw[bad]._unsloth_disk = disk.DiskRef(
            Unreadable(), ref.offset, ref.nbytes, ref.shape, ref.dtype, ref.placeholder
        )
    else:
        raw[bad].data = torch.ones_like(raw[bad])
    with pytest.raises((OSError, RuntimeError), match = "disk read failed|was rewritten"):
        experts.finalize_packed()
    assert all(experts._parameters.get(name) is raw[name] for name in RAW)
