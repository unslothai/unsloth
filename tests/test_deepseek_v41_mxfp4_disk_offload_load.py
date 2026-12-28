# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests", "_shared"))
from transformers5_loading import require_core_model_loading

from tests.test_deepseek_v41_ep_mxfp4_load_gloo import VOCAB, _config, _load

SWAPPED = 4


def _write_checkpoint(dsv41, path):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = dsv41.DeepseekV41ForCausalLM(_config(dsv41)).float()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.uint8:
                lo, hi = (122, 127) if name.endswith("_scales") else (0, 256)
                p.copy_(torch.randint(lo, hi, p.shape, dtype = torch.uint8, generator = g))
            elif p.ndim == 1:
                p.add_(torch.randn(p.shape, generator = g) * 0.1)
    # Not save_pretrained: unsloth_zoo's MXFP4 save patch, once installed, rewrites what it saves.
    os.makedirs(path)
    model.config.save_pretrained(path)
    weights = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    save_file(weights, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})


@pytest.fixture(autouse = True)
def _disk_env(tmp_path, monkeypatch):
    disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
    pytest.importorskip("unsloth_zoo.block_swap")
    if disk.disk_tier_reason() is not None:
        pytest.skip(reason = f"no disk tier here: {disk.disk_tier_reason()}")
    require_core_model_loading()
    # The runner's own free RAM must not decide placement; see tests/_roomy_host.py.
    from tests._roomy_host import pin_roomy_host

    pin_roomy_host(monkeypatch)
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    for key in (
        "UNSLOTH_OFFLOAD_DISK",
        "UNSLOTH_OFFLOAD_DISK_INPLACE",
        "UNSLOTH_OFFLOAD_HOST_LIMIT",
    ):
        monkeypatch.delenv(key, raising = False)
    disk._SPILL[:] = []
    yield
    disk._SPILL[:] = []


def test_mxfp4_experts_spilled_at_load_stay_on_the_disk_tier(tmp_path, monkeypatch):
    from unsloth_zoo import block_swap
    from unsloth_zoo import block_swap_disk as disk
    from unsloth.models.deepseek_v41 import modeling as dsv41

    path = str(tmp_path / "ckpt")
    _write_checkpoint(dsv41, path)
    reference = _load(dsv41, path)
    # Host RAM holds none of the swapped layers, so the load spills them to disk.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "64KB")
    with block_swap.load_layers_to_host(SWAPPED, placement = "spread") as state:
        model = _load(dsv41, path)
    assert len(state.indices) == SWAPPED and sorted(state.disk) == sorted(state.indices)

    want = dict(reference.named_parameters())
    names = {id(m): n for n, m in model.named_modules()}
    stacks = 0
    for i in state.indices:
        prefix = names[id(state.layers[i])] + "."
        for name, p in state.layers[i].named_parameters():
            # BlockSwap refuses a layer unless each weight is on disk or small enough for RAM.
            on_disk = getattr(p, "_unsloth_disk", None) is not None and disk.disk_ref(p) is not None
            assert on_disk or block_swap._stays_in_ram(p), prefix + name
            if type(p).__name__ == "Mxfp4ExpertParam":
                assert on_disk, prefix + name
                # Scales are read back: block swap moves them to the GPU beside the layer.
                assert torch.equal(p.mxfp4_scales, want[prefix + name].mxfp4_scales), prefix + name
                stacks += 1
    assert stacks

    for name, p in model.named_parameters():
        if getattr(p, "_unsloth_disk", None) is None:
            continue
        ref = disk.disk_ref(p)
        buf, owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
        p.data = buf.view(ref.dtype).view(ref.shape).clone()
        del owner
    for name, p in model.named_parameters():
        assert torch.equal(p.data, want[name].data), name
    ids = torch.randint(0, VOCAB, (1, 16), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, reference(input_ids = ids).logits)


@pytest.mark.parametrize("bad", ["gate_up_scales", "down_blocks", "down_scales"])
def test_a_stack_that_cannot_be_read_leaves_the_module_whole(tmp_path, monkeypatch, bad):
    from unsloth_zoo import block_swap
    from unsloth_zoo import block_swap_disk as disk
    from unsloth.models.deepseek_v41 import modeling as dsv41

    path = str(tmp_path / "ckpt")
    _write_checkpoint(dsv41, path)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "64KB")
    cls = dsv41._DeepseekV41Experts
    with monkeypatch.context() as patch, block_swap.load_layers_to_host(SWAPPED) as state:
        patch.setattr(cls, "finalize_packed", lambda self: self)
        _load(dsv41, path)
    experts = next(
        m for i in state.indices for m in state.layers[i].modules() if isinstance(m, cls)
    )
    raw = dict(experts._parameters)
    ref = raw[bad]._unsloth_disk
    if bad.endswith("_scales"):
        # The spill file ends before these bytes.
        raw[bad]._unsloth_disk = disk.DiskRef(
            ref.store, 1 << 40, ref.nbytes, ref.shape, ref.dtype, ref.placeholder
        )
    else:
        raw[bad].data = torch.ones_like(raw[bad])
    with pytest.raises((OSError, RuntimeError)):
        experts.finalize_packed()
    assert set(experts._parameters) == set(raw)
    assert all(experts._parameters[name] is p for name, p in raw.items())
