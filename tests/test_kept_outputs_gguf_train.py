# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""A tiny packed GGUF MoE model under torch's checkpoint, eager and compiled: replays take the experts' and the packed
linears' outputs from host RAM, and every gradient is the one of a full replay. CPU: a device seam of CPU copies."""

import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("unsloth_zoo.kept_outputs")
from test_gguf_packed_expert_shared_graph import _load, _supported

from unsloth.kernels import dequant_cache
from unsloth.models import _utils
from unsloth.models import gguf_packed as gp
from unsloth_zoo import kept_outputs as KO
from unsloth_zoo.temporary_patches import moe_frozen_experts as FE


class _Host:
    def usable(self, t):
        return True

    def capturing(self):
        return False

    def take(self, t):
        return torch.empty(t.numel() * t.element_size(), dtype = torch.uint8), None, 0

    def give(self, *a):
        pass

    def to_host(self, t, host, ready):
        host.copy_(t)

    def to_card(self, host, device, after):
        return host.clone(), None

    def wait(self, device, event):
        pass

    def free_vram(self, device):
        return 1 << 40

    def peak_over_now(self, device):
        return 0

    def free_ram(self):
        return 1 << 40


@pytest.fixture
def model(tmp_path, monkeypatch):
    _supported()
    if FE._OP is None or not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"):
        pytest.skip("needs custom ops and a saved-tensor hook getter")
    monkeypatch.setattr(KO, "_DEVICE", _Host())
    monkeypatch.setattr(KO, "LINEAR_MIN_INPUTS", 1)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setenv(
        "UNSLOTH_MOE_FROZEN_EXPERTS_OP", "1"
    )  # by default only on Linux with one NVIDIA card
    KO.reset_kept_outputs()
    FE.FROZEN_EXPERTS_STATS.clear()
    m = _load(tmp_path).train()
    yield m
    KO.reset_kept_outputs()


def _step(model, seed = 0):
    x = torch.randn(1, 16, 256, generator = torch.Generator().manual_seed(seed)).requires_grad_()
    ids = torch.arange(16)[None]
    rope = model.model.rotary_emb(x, ids)
    h = x
    for layer in model.model.layers:
        h = checkpoint(layer, h, position_embeddings = rope, position_ids = ids, use_reentrant = False)
        h = h[0] if isinstance(h, tuple) else h
    h.square().mean().backward()
    return h.detach(), x.grad


@pytest.mark.parametrize("compiled", [False, True])
def test_replays_take_expert_outputs(model, compiled):
    n = len(model.model.layers)
    want = _step(model)
    if compiled:
        from unsloth_zoo.temporary_patches.utils import UNSLOTH_DECODE_COMPILE
        UNSLOTH_DECODE_COMPILE[0] = True
        for layer in model.model.layers:
            layer.mlp.forward = torch.compile(layer.mlp.forward, backend = "aot_eager")
    try:
        for _ in range(3):
            KO.step_begin(1)
            got = _step(model)
    finally:
        if compiled:
            UNSLOTH_DECODE_COMPILE[0] = False
    assert KO.KEPT_OUTPUT_STATS["taken_experts"] >= n, (
        dict(KO.KEPT_OUTPUT_STATS),
        dict(FE.FROZEN_EXPERTS_STATS),
    )
    assert all(torch.allclose(a, b, rtol = 1e-4, atol = 1e-6) for a, b in zip(got, want))


def test_a_packed_linear_takes_its_output(monkeypatch):
    if not dequant_cache.GGUF_OPS_SYMBOLIC:
        pytest.skip("needs the packed product as an op")
    from unsloth.kernels import gguf_reference as ref

    monkeypatch.setattr(KO, "_DEVICE", _Host())
    monkeypatch.setattr(KO, "LINEAR_MIN_INPUTS", 1)
    monkeypatch.setattr(dequant_cache, "KEEPING", [True])
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    # The op's kernels are CUDA's; its eager body also runs here.
    monkeypatch.setattr(
        gp, "_keeps_output", lambda module, packed: dequant_cache.keeps_linear(module.in_features)
    )
    KO.reset_kept_outputs()
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    g = torch.Generator().manual_seed(0)

    def linear(n_out, n_in, permute):
        blocks = torch.randint(
            0, 256, (n_out * n_in // elems, size), dtype = torch.uint8, generator = g
        )
        blocks[:, :2] = torch.tensor([0.01], dtype = torch.float16).view(torch.uint8)
        perm = torch.randperm(n_in, generator = g) if permute else None
        return gp.UnslothGGUFLinear.from_packed(
            blocks.reshape(n_out, -1),
            t,
            n_in,
            n_out,
            input_permutation = perm,
            compute_dtype = torch.float32,
        )

    up, down = linear(256, 64, False).train(), linear(64, 256, True).train()
    a = torch.nn.Parameter(torch.randn(64, 4, generator = g))
    b = torch.nn.Parameter(torch.randn(4, 64, generator = g))
    calls = []
    real = dequant_cache._gguf_mm
    monkeypatch.setattr(dequant_cache, "_gguf_mm", lambda *x: calls.append(x[-1]) or real(*x))

    def block(x):
        h = x + x @ a @ b
        return x + down(torch.tanh(up(h)))

    def step(x):
        a.grad = b.grad = None
        x = h = x.clone().requires_grad_()
        for _ in range(3):
            h = checkpoint(block, h, use_reentrant = False)
        h.square().mean().backward()
        return h.detach(), x.grad, a.grad, b.grad

    x = torch.randn(8, 64, generator = g)
    want = step(x)
    for _ in range(3):
        calls.clear()
        KO.step_begin(1)
        got = step(x)
    assert (
        KO.KEPT_OUTPUT_STATS["taken_linear"] >= 3 and KO.KEPT_OUTPUT_STATS["taken_linear_wide"] >= 3
    )
    assert calls.count(False) == 6  # the first pass only
    assert all(torch.equal(p, q) for p, q in zip(got, want))
    KO.reset_kept_outputs()


class _Swap:
    blocks = (0,)


@pytest.fixture
def fresh_state(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setattr(KO, "LINEARS", [True])  # as any earlier offloaded load leaves it
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    KO.reset_kept_outputs()
    yield
    KO.reset_kept_outputs()


def test_only_training_steps_of_offloaded_models_keep(fresh_state, monkeypatch, tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    _utils.patch_gradient_accumulation_fix(Trainer)
    config = LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    seen = []

    def train(swap, fail = False):
        model = LlamaForCausalLM(config)
        if swap is not None:
            model._unsloth_block_swap = swap

        def hook(*_):
            seen.append(dequant_cache.KEEPING[0])
            if fail:
                raise RuntimeError("stop")

        model.register_forward_pre_hook(hook)
        row = {"input_ids": list(range(8)), "labels": list(range(8))}
        args = TrainingArguments(
            output_dir = str(tmp_path),
            max_steps = 3,
            per_device_train_batch_size = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
        )
        seen.clear()
        trainer = Trainer(model = model, args = args, train_dataset = [row] * 3)
        if fail:
            with pytest.raises(RuntimeError, match = "stop"):
                trainer.train()
        else:
            trainer.train()
        assert dequant_cache.KEEPING == [False]
        return set(seen)

    assert train(None) == {False} and KO._STATE.steps == 0
    swap = _Swap()
    assert train(swap) == {True} and KO._STATE.steps == 3
    assert train(swap, fail = True) == {True}
    assert train(None) == {False} and KO._STATE.steps == 0
    monkeypatch.setattr(dequant_cache, "_KEPT", None)  # an older unsloth_zoo
    assert train(_Swap()) == {False}


def test_other_calls_keep_their_path(monkeypatch):
    # No `shape`: reading it would guard compiled layers on their ggml type.
    module = types.SimpleNamespace(training = True, in_features = 4096)
    packed = types.SimpleNamespace(is_cuda = True)
    monkeypatch.setattr(dequant_cache, "GGUF_OPS_SYMBOLIC", True)
    monkeypatch.setattr(KO, "LINEARS", [True])
    assert not gp._keeps_output(module, packed)
    monkeypatch.setattr(dequant_cache, "KEEPING", [True])
    assert gp._keeps_output(module, packed)
    module.training = False
    assert not gp._keeps_output(module, packed)
