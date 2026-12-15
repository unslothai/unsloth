# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""modules_to_save on packed GGUF linears: PEFT copies the module and unfreezes it, so the uint8 blocks are
decoded first (a leaf linear, a biased linear, and a composite block holding several)."""

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _packed_linear(
    rows,
    cols,
    seed,
    bias = False,
):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    raw[:, 0:2] = np.array([0.01], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    b = torch.linspace(-1, 1, rows) if bias else None
    return gp.UnslothGGUFLinear.from_packed(
        packed, t, cols, rows, bias = b, compute_dtype = torch.float32
    )


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = _packed_linear(64, 64, 2)
        self.down = _packed_linear(64, 64, 3, bias = True)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = _packed_linear(64, 64, 0)
        self.o = _packed_linear(64, 64, 1, bias = True)
        self.mlp = _Mlp()

    def forward(self, x):
        return self.mlp(self.o(self.q(x)))


@pytest.mark.parametrize("modules_to_save", (["o"], ["mlp"]))
def test_modules_to_save_decodes_packed_linears_and_trains(modules_to_save):
    peft = pytest.importorskip("peft")
    model = _Model()
    x = torch.randn(4, 64, generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        before = model(x)
    config = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q"], modules_to_save = modules_to_save
    )
    peft_model = peft.get_peft_model(model, config)
    with torch.no_grad():
        after = peft_model(x)
    # Decoding is exact: the wrapped model still computes what the packed one did.
    torch.testing.assert_close(after, before, rtol = 0, atol = 1e-5)
    wrapper = peft_model.base_model.model.get_submodule(modules_to_save[0])
    trained = wrapper.modules_to_save["default"]
    params = dict(trained.named_parameters())
    assert params and all(p.is_floating_point() and p.requires_grad for p in params.values())
    assert not any(isinstance(m, gp.UnslothGGUFLinear) for m in trained.modules())
    assert not any(gp._GGUF_PACKED_STATE in m.__dict__ for m in trained.modules())
    # Untouched linears keep their blocks.
    assert isinstance(peft_model.base_model.model.q.base_layer, gp.UnslothGGUFLinear)
    loss = peft_model(x).square().mean()
    loss.backward()
    assert all(p.grad is not None for p in params.values())


def test_modules_to_save_on_dense_model_is_untouched():
    peft = pytest.importorskip("peft")
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    weight = model[1].weight
    peft_model = peft.get_peft_model(
        model, peft.LoraConfig(r = 2, target_modules = ["0"], modules_to_save = ["1"])
    )
    assert peft_model.base_model.model[1].original_module.weight is weight


def test_modules_to_save_decodes_packed_expert_stacks(tmp_path, monkeypatch):
    from tests.test_gguf_packed_expert_merge_export import _EXPERTS, _load_packed

    if gp.gguf_packed_supported() is not None:
        pytest.skip(reason = "packed GGUF loading needs a newer transformers")
    pytest.importorskip("transformers.models.qwen3_moe")
    peft = pytest.importorskip("peft")
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "")
    model = _load_packed(tmp_path)
    experts = model.get_submodule(_EXPERTS)
    assert getattr(experts.down_proj, "packed_format", None) == "gguf"
    ids = torch.tensor([[1, 5, 9, 2]])
    # Packed experts run in 16-bit (see the load warning); the decoded stacks match a fully decoded model.
    reference = _load_packed(tmp_path)
    assert gp.densify_gguf_packed_model(reference) == 2
    with torch.no_grad():
        before = reference(ids).logits
    config = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"], modules_to_save = ["experts"]
    )
    lora = peft.get_peft_model(model, config)
    with torch.no_grad():
        after = lora(ids).logits
    torch.testing.assert_close(after, before, rtol = 0, atol = 1e-5)
    wrapper = lora.base_model.model.get_submodule(_EXPERTS)
    trained = dict(wrapper.modules_to_save["default"].named_parameters())
    assert {"gate_up_proj", "down_proj"} <= set(trained)
    for p in trained.values():
        assert getattr(p, "packed_format", None) is None
        assert p.is_floating_point() and p.requires_grad
    lora(ids).logits.square().mean().backward()
    assert all(p.grad is not None for p in trained.values())
