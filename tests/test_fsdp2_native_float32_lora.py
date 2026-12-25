# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""LoRA weights that native FSDP2 keeps in float32 are Replicate DTensors. Unsloth's compiled LoRA forward reads
lora_A.weight without calling lora_A: it must see the plain local tensor, and the gradient must reach the DTensor."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch.distributed.tensor", reason = "DTensor lives there since torch 2.5")


class _LoraLinear(torch.nn.Module):
    def __init__(self, direct):
        super().__init__()
        self.direct, self.fail, self.outer = direct, False, None
        self.base_layer = torch.nn.Linear(6, 4, bias = False).requires_grad_(False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(6, 2, bias = False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias = False)})

    def forward(self, x):
        a, b = self.lora_A["default"], self.lora_B["default"]
        if self.fail:
            raise RuntimeError("stopped inside")
        if self.direct == "both":  # a call of the factor in between must not end the views
            a(x)
        delta = x @ a.weight.t() @ b.weight.t() if self.direct else b(a(x))
        return self.base_layer(x) + delta


@pytest.fixture(scope = "module")
def mesh(tmp_path_factory):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if dist.is_initialized():
        pytest.skip("a process group of another test is up")
    path = tmp_path_factory.mktemp("group") / "store"
    dist.init_process_group("gloo", init_method = path.as_uri(), rank = 0, world_size = 1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


@pytest.mark.parametrize("direct", [False, True, "both"], ids = ["called", "read", "both"])
def test_kept_float32_lora_weights_are_plain_in_the_forward(mesh, direct):
    from torch.distributed.tensor import DTensor
    from unsloth.models import fsdp2_native as native

    torch.manual_seed(0)
    model = _LoraLinear(direct)
    reference = _LoraLinear(direct)
    reference.load_state_dict(model.state_dict())
    kept = [model.lora_A["default"].weight, model.lora_B["default"].weight]
    for p in kept:
        p._unsloth_fsdp2_float32_replicate = True
    assert native._replicate_float32_kept(model, mesh, set(kept)) == 2
    x = torch.randn(3, 6)

    model.fail = True
    with pytest.raises(RuntimeError, match = "stopped inside"):
        model(x)
    model.fail = False
    for _ in range(2):  # the second forward builds its own views
        out, want = model(x), reference(x)
        assert type(out) is torch.Tensor and torch.equal(out, want)
        out.square().sum().backward()
        want.square().sum().backward()
    for name in ("lora_A", "lora_B"):
        owner = getattr(model, name)["default"]
        assert isinstance(owner.weight, DTensor), "a view outlived the forward"
        grad = getattr(reference, name)["default"].weight.grad
        assert torch.allclose(owner.weight.grad.to_local(), grad)
