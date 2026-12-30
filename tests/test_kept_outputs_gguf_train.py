# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os
import sys
import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("unsloth_zoo.kept_outputs")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    monkeypatch.setenv("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "1")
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
    assert calls.count(False) == 6
    assert all(torch.equal(p, q) for p, q in zip(got, want))
    KO.reset_kept_outputs()


class _Swap:
    blocks = (0,)


@pytest.fixture
def fresh_state(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setattr(KO, "LINEARS", [True])
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    KO.reset_kept_outputs()
    yield
    KO.reset_kept_outputs()


def test_only_training_steps_of_offloaded_or_packed_models_keep(fresh_state, monkeypatch, tmp_path):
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

    def train(
        swap,
        fail = False,
        packed = False,
    ):
        model = LlamaForCausalLM(config)
        if packed:
            model.frozen = torch.nn.Parameter(torch.zeros(8), requires_grad = False)
            model.frozen.packed_format = "gguf"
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
    monkeypatch.setattr(KO, "LINEARS", [False])  # no layer was ever offloaded
    assert train(None, packed = True) == {True} and KO._STATE.steps == 3
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "0")
    assert train(None, packed = True) == {False} and KO._STATE.steps == 0
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setattr(dequant_cache, "_KEPT", None)
    assert train(_Swap()) == {False}


class _Compiled(torch.nn.Module):
    def forward(self, x):
        return x

    forward._unsloth_block_compiled = True


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("offloaded", [False, True])
@pytest.mark.parametrize("faster", [True, False])
def test_the_trial_decides_for_a_chain_of_packed_layers(monkeypatch, faster, offloaded, compiled):
    if not dequant_cache.GGUF_OPS_SYMBOLIC:
        pytest.skip("needs the packed product as an op")
    from unsloth.kernels import gguf_reference as ref

    monkeypatch.setattr(KO, "_DEVICE", _Host())
    monkeypatch.setattr(KO, "LINEAR_MIN_INPUTS", 1)
    monkeypatch.setattr(KO, "LINEARS", [offloaded])
    if offloaded:
        from unsloth.models import _decode_promote
        swap = _Swap()
        monkeypatch.setattr(_decode_promote, "_live_swap", lambda model: swap)
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": False, "others": []})
    monkeypatch.setattr(KO, "_swap_used", lambda: 0)
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(dequant_cache, "KEEPING", [False])
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    monkeypatch.setattr(
        gp, "_keeps_output", lambda module, packed: dequant_cache.keeps_linear(module.in_features)
    )
    monkeypatch.setattr(gp, "_reuse_recompute_weight", KO.replaying)
    now, begin = [0.0], KO.step_begin
    monkeypatch.setattr(KO, "step_begin", lambda tokens: begin(tokens, clock = lambda: now[0]))
    KO.reset_kept_outputs()
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for n_out, n_in in ((256, 64), (64, 256)) * 3:
        blocks = torch.zeros(n_out * n_in // elems, size, dtype = torch.uint8)
        model.layers.append(
            gp.UnslothGGUFLinear.from_packed(
                blocks.reshape(n_out, -1), t, n_in, n_out, compute_dtype = torch.float32
            )
        )
    model.train()
    decodes = []
    for name in ("_effective_weight", "_packed_matmul"):
        real = getattr(gp, name)
        monkeypatch.setattr(
            gp, name, lambda *a, _real = real, **k: decodes.append(1) or _real(*a, **k)
        )

    def taken():
        return sum(n for kind, n in KO.KEPT_OUTPUT_STATS.items() if kind.startswith("taken_"))

    def step():
        """(outputs taken, weights decoded)"""
        decodes.clear()
        before, h = taken(), torch.ones(4, 64, requires_grad = True)
        for layer in model.layers:
            h = checkpoint(layer, h, use_reentrant = False)
        h.sum().backward()
        return taken() - before, len(decodes)

    if compiled:
        model.block = _Compiled()
    n = len(model.layers)
    assert step() == (0, 2 * n)
    trainer = types.SimpleNamespace(model = model, args = None)
    counted = 0
    for _ in range(40):
        dequant_cache.KEEPING[0] = _utils._kept_outputs_step(
            trainer, {"input_ids": torch.zeros(1, 8)}
        )
        ran, phase = step(), KO._STATE.phase
        if compiled:  # a layer would compile again
            assert dequant_cache.KEEPING == [True]
        elif phase in ("warmup", "plain", "off"):
            # As without the feature, but for the untimed first steps, which count the outputs.
            assert dequant_cache.KEEPING[0] == (phase == "warmup")
            assert ran == ((0, 3 * n) if phase == "warmup" else (0, 2 * n))
            counted += phase == "warmup"
        now[0] += 1.0 if not ran[0] else 0.8 if faster else 1.2
    assert counted == (0 if compiled else 2) and len(KO._STATE.plain_s) == 3
    assert KO._STATE.phase == ("on" if faster else "off")
    assert dequant_cache.KEEPING == [faster or compiled]
    assert ran == ((n, 2 * n) if faster else (0, (3 if compiled else 2) * n))
    KO.reset_kept_outputs()


def test_other_calls_keep_their_path(monkeypatch):
    module = types.SimpleNamespace(training = True, in_features = 4096)
    packed = types.SimpleNamespace(is_cuda = True)
    monkeypatch.setattr(dequant_cache, "GGUF_OPS_SYMBOLIC", True)
    monkeypatch.setattr(KO, "LINEARS", [True])
    assert not gp._keeps_output(module, packed)
    monkeypatch.setattr(dequant_cache, "KEEPING", [True])
    assert gp._keeps_output(module, packed)
    module.training = False
    assert not gp._keeps_output(module, packed)


@pytest.mark.parametrize("offloaded", [False, True])
def test_a_trial_with_nothing_to_keep_leaves_the_page_locked_ram(monkeypatch, offloaded):
    from unsloth.models import _decode_promote

    freed, now, begin = [], [0.0], KO.step_begin
    swap = _Swap() if offloaded else None
    monkeypatch.setattr(_decode_promote, "_live_swap", lambda model: swap)
    monkeypatch.setattr(KO, "LINEARS", [offloaded])
    monkeypatch.setattr(KO, "_free_pool", lambda: freed.append(1))
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "step_begin", lambda tokens: begin(tokens, clock = lambda: now[0]))
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": False, "others": []})
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    KO.reset_kept_outputs()
    model = torch.nn.Linear(2, 2)
    if not offloaded:
        model.frozen = torch.nn.Parameter(torch.zeros(8), requires_grad = False)
        model.frozen.packed_format = "gguf"
    trainer, phases, keeps = types.SimpleNamespace(model = model, args = None), [], []
    for i in range(12):
        keeps.append(_utils._kept_outputs_step(trainer, {"input_ids": torch.zeros(1, 8)}))
        phases.append(KO._STATE.phase)
        # The one linear that decodes is in a layer that is no longer replayed from step 2 on.
        KO._STATE.recount = i == 1
        KO._STATE.layer = KO.collections.Counter(linear = 100 * (i < 2))
        now[0] += 1.0
    assert "plain" in phases and phases[-1] == "off" and "fill" not in phases and not freed
    assert offloaded or keeps == [True] * 3 + [False] * 9
    KO.reset_kept_outputs()


def test_no_trial_for_a_packed_model_that_runs_in_int8(monkeypatch):
    from unsloth.kernels import gguf_reference as ref

    monkeypatch.setattr(KO, "LINEARS", [False])
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": False, "others": []})
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]

    def linear(int8):
        m = gp.UnslothGGUFLinear.from_packed(
            torch.zeros(64, 64 // elems * size, dtype = torch.uint8),
            t,
            64,
            64,
            compute_dtype = torch.float32,
        )
        m.__dict__["_unsloth_gguf_int8_ok"] = int8
        return m

    def steps(model, settles = None):
        KO.reset_kept_outputs()
        trainer = types.SimpleNamespace(model = model, args = None)
        for i in range(4):
            _utils._kept_outputs_step(trainer, {"input_ids": torch.zeros(1, 8)})
            if i == 0 and settles is not None:  # after the trial's hook, as the trainer does
                for m in model.layers:
                    m.__dict__["_unsloth_gguf_int8_ok"] = settles
        return KO._STATE.steps

    def model(int8):
        m = torch.nn.Module()
        # One linear stays out of int8 for accuracy, and the head is never replayed.
        m.layers = torch.nn.ModuleList([linear(int8) for _ in range(30)] + [linear(False)])
        m.lm_head = linear(False)
        return m

    assert steps(model(True)) == 0
    assert steps(model(False)) == 4
    assert steps(model(False), settles = True) == 0
    KO.reset_kept_outputs()


@pytest.mark.parametrize("why", ["fits", "slow to page-lock"])
def test_filling_ram_costs_a_packed_model_at_most_one_step(monkeypatch, why):
    taken, freed, now, begin = [], [], [0.0], KO.step_begin
    gib, block = 1 << 30, torch.zeros(1, dtype = torch.uint8)

    class Device(_Host):
        def take(self, t):
            taken.append(t)
            return block, None, 0

    monkeypatch.setattr(KO, "_DEVICE", Device())
    monkeypatch.setattr(KO, "LINEARS", [False])
    monkeypatch.setattr(KO, "_free_pool", lambda: freed.append(1))
    monkeypatch.setattr(KO, "_swap_used", lambda: 0)
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "step_begin", lambda tokens: begin(tokens, clock = lambda: now[0]))
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": False, "others": []})
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    clock = [0.0]
    locking = 0.6 if why == "slow to page-lock" else 0.001
    slow = types.SimpleNamespace(
        perf_counter = lambda: clock.append(clock[-1] + locking) or clock[-1]
    )
    monkeypatch.setattr(_utils, "time", slow)
    KO.reset_kept_outputs()
    model = torch.nn.Module()
    model.frozen = torch.nn.Parameter(torch.zeros(8), requires_grad = False)
    model.frozen.packed_format = "gguf"
    trainer, phases, asked = types.SimpleNamespace(model = model, args = None), [], []
    for _ in range(8):
        on = _utils._kept_outputs_step(trainer, {"input_ids": torch.zeros(1, 8)})
        state = KO._STATE
        phases.append(state.phase)
        taken.clear()
        if on:  # what keep() does in the first pass
            state.layer = KO.collections.Counter(linear = gib)
            state.used = type(state.used)(linear = 4 * gib)
            if state.phase in ("fill", "kept"):
                state.limit = {"linear": 5 * gib}
                for i in range(20):
                    KO._DEVICE.take(i)
        asked.append(len(taken))
        now[0] += 1.0
    if why == "fits":
        assert asked[5] == 20 and phases[5:7] == ["fill", "kept"] and not freed
    else:
        # The step takes 1 s: after two blocks of 0.6 s no more are asked for, and the trial is over.
        assert asked[5:] == [2, 0, 0] and phases[5:] == ["fill", "off", "off"] and freed
    KO.reset_kept_outputs()
