# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The int8 LoRA base leaves the Linear alone that writes the first token's huge activation."""

import multiprocessing
import sys

import pytest
import torch

if (
    getattr(multiprocessing.current_process(), "_inheriting", False)
    and not torch.cuda.is_available()
):
    # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("conftest.py")))

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from unsloth.kernels import int8_lora
from unsloth.models import float8_training as f8t
from tests.test_int8_lora_nf4_auto import _nf4_linear

LAYERS, SPIKE = 16, 3


def _model(spike = SPIKE, scale = 3000.0):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    if spike is not None:
        with torch.no_grad():
            model.model.layers[spike].mlp.down_proj.weight.mul_(scale)
    targets = ["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = targets, lora_dropout = 0.5)
    )


def _down(model, i):
    return model.base_model.model.model.layers[i].mlp.down_proj


@pytest.fixture(autouse = True)
def _open(monkeypatch):
    monkeypatch.setattr(int8_lora, "MIN_HIDDEN", 0)
    monkeypatch.setattr(int8_lora, "min_hidden", lambda device = None: 0)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_EXACT", raising = False)


def test_the_int8_base_skips_the_writer_of_the_huge_activation(capsys):
    model = _model()
    converted = f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert len(converted) == 5 * LAYERS - 1
    assert not any(f"layers.{SPIKE}.mlp.down_proj" in name for name in converted)
    assert "_unsloth_fp8_lora" not in _down(model, SPIKE).base_layer.__dict__
    assert "_unsloth_fp8_lora" in _down(model, SPIKE + 1).base_layer.__dict__
    assert f"model.layers.{SPIKE}.mlp.down_proj stays out of int8" in capsys.readouterr().out


def test_the_switch_rounds_it_too(monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_EXACT", "0")
    converted = f8t.enable_fp8_lora(_model(), f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert len(converted) == 5 * LAYERS


def test_a_model_without_such_a_layer_converts_whole():
    converted = f8t.enable_fp8_lora(_model(spike = None), f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert len(converted) == 5 * LAYERS


def test_one_probe_per_model_that_leaves_no_trace(monkeypatch):
    model = _model().train()
    calls, probe = [], f8t._probe_first_token
    monkeypatch.setattr(f8t, "_probe_first_token", lambda m: calls.append(1) or probe(m))
    hooks = sum(len(m._forward_hooks) for m in model.modules())
    rng = torch.get_rng_state()
    exact = f8t.int8_exact_linears(model)
    assert exact == {id(_down(model, SPIKE).base_layer)} == f8t.int8_exact_linears(model)
    assert calls == [1]
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and torch.is_grad_enabled()
    assert hooks == sum(len(m._forward_hooks) for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


def _never(*args, **kwargs):
    raise AssertionError("no probe expected here")


def test_the_probe_runs_in_eval_and_undoes_everything_when_the_forward_raises():
    model = _model().train()
    model.gradient_checkpointing_enable()
    _down(model, 5).eval()
    modes = [m.training for m in model.modules()]
    hooks = [list(m._forward_hooks) for m in model.modules()]
    rng, seen = torch.get_rng_state(), []

    def fail(module, args, output):
        seen.append(any(m.training for m in model.modules()) or torch.is_grad_enabled())
        torch.rand(3)
        raise RuntimeError("unusual forward")

    handle = model.base_model.model.model.layers[-1].register_forward_hook(fail)
    assert f8t.int8_exact_linears(model) == frozenset()
    handle.remove()
    assert seen == [False]
    assert modes == [m.training for m in model.modules()]
    assert torch.equal(rng, torch.get_rng_state())
    assert hooks == [list(m._forward_hooks) for m in model.modules()]


def test_the_probe_compiles_nothing():
    model, compiled = _model(), []

    def backend(gm, example_inputs):
        compiled.append(gm)
        return gm

    for layer in model.base_model.model.model.layers:
        layer.forward = torch.compile(layer.forward, backend = backend)
    assert f8t.int8_exact_linears(model) == {id(_down(model, SPIKE).base_layer)}
    assert compiled == []


def test_the_probe_does_not_import_the_block_compiler(monkeypatch):
    # Its import hooks DDP: one rank alone doing so would wait for the others forever.
    monkeypatch.delitem(sys.modules, "unsloth.models._block_compile", raising = False)
    model = _model()
    assert f8t.int8_exact_linears(model) == {id(_down(model, SPIKE).base_layer)}
    assert "unsloth.models._block_compile" not in sys.modules


def test_no_probe_when_no_mlp_output_has_lora_or_the_model_is_not_a_decoder(monkeypatch):
    base = _model().unload()
    attention = peft.get_peft_model(base, peft.LoraConfig(r = 4, target_modules = ["q_proj"]))
    monkeypatch.setattr(f8t, "_probe_first_token", _never)
    assert f8t.int8_exact_linears(attention) == frozenset()
    assert f8t._INT8_EXACT not in f8t._fp8_lora_owner(attention).__dict__
    monkeypatch.undo()
    seq2seq = _model()
    seq2seq.config.is_encoder_decoder = True
    assert f8t._probe_first_token(seq2seq) is None


def test_a_4bit_run_that_stays_4bit_is_not_probed(monkeypatch):
    model = _model()
    _down(model, SPIKE).base_layer = _nf4_linear(out = 128, inp = 256)
    for owner in (model, model.get_base_model()):
        owner._unsloth_int8_lora_auto = True
        owner._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 36)
    monkeypatch.setattr(f8t, "int8_lora_auto_min_tokens", lambda *args: 1024)
    monkeypatch.setattr(f8t, "_probe_first_token", _never)
    monkeypatch.setattr(f8t, "int8_exact_linears", _never)
    assert f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True) == []
    ids = {"input_ids": torch.zeros(1, 8, dtype = torch.long)}
    assert f8t.settle_int8_lora_auto(model, ids) == f8t.INT8_LORA_NF4_OFF


def test_without_a_probe_the_layers_a_4bit_checkpoint_keeps_are_used(monkeypatch):
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: True)
    model = _model()
    assert f8t.int8_exact_linears(model) == frozenset()  # a 16-bit model names none
    model = _model()
    _down(model, 0).base_layer = _nf4_linear(out = 128, inp = 256)
    kept = {id(_down(model, i).base_layer) for i in range(1, LAYERS)}
    assert f8t.int8_exact_linears(model) == kept


def test_the_exact_layer_is_no_4bit_candidate(monkeypatch):
    model = _model()
    for i in (SPIKE, SPIKE + 1):
        _down(model, i).base_layer = _nf4_linear(out = 128, inp = 256)
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    exact = _down(model, SPIKE).base_layer
    f8t._fp8_lora_owner(model).__dict__[f8t._INT8_EXACT] = {id(exact): "x"}
    assert f8t._nf4_int8_candidates(model) == [_down(model, SPIKE + 1).base_layer]


QWEN3 = (
    [14, 35, 13312] + [1.0] * 22 + [40, 40, 9216]
)  # Qwen3-1.7B, measured; the last block takes it out again
LLAMA = [5.6, 420] + [1.35] * 24 + [11, 306]  # Llama-3.2-3B, measured
FLAT = [1.0] * 28


@pytest.mark.parametrize(
    "rows, picked",
    [
        ([QWEN3] * 6, [2]),
        ([LLAMA] * 6, [1]),
        ([FLAT] * 6, []),
        ([[14, 30, 12] + [3.0] * 25] * 6, []),
        ([FLAT] + [QWEN3] * 5, [2]),  # one odd special token
        ([QWEN3] + [FLAT] * 5, []),
        ([[1.0, 900.0, 800.0] + [1.0] * 13] * 6, [1, 2]),
        ([[1.0, 900.0]] * 6, []),
        ([[1.0, float("nan")] + [1.0] * 14] * 6, []),
    ],
)
def test_what_counts_as_a_huge_activation(rows, picked):
    assert f8t._int8_spike_blocks(rows) == picked


def _rank(rank, path, sharded):
    """Rank 0 leaves the layer out, rank 1 rounds it (as if its card had decided otherwise): DDP does not care."""
    import os

    import torch.distributed as dist

    os.environ.update(RANK = str(rank), LOCAL_RANK = str(rank), WORLD_SIZE = "2")
    os.environ["UNSLOTH_INT8_LORA_EXACT"] = "1" if rank == 0 or sharded else "0"
    int8_lora.MIN_HIDDEN = 0
    int8_lora.min_hidden = lambda device = None: 0
    if sharded:
        f8t._parallel_layout_requested = lambda: True
    dist.init_process_group("gloo", init_method = f"file://{path}", rank = rank, world_size = 2)
    try:
        model = _model().train()
        converted = f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)
        assert len(converted) == 5 * LAYERS - (rank == 0 and not sharded)
        ddp = torch.nn.parallel.DistributedDataParallel(model)
        with torch.autocast("cpu", dtype = torch.bfloat16):
            ids = torch.arange(1, 9)[None] + rank
            ddp(input_ids = ids, labels = ids).loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None for g in grads)
        mine = torch.cat([g.flatten() for g in grads])
        both = [torch.empty_like(mine) for _ in range(2)]
        dist.all_gather(both, mine)
        assert torch.equal(both[0], both[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("sharded", [False, True])
def test_two_ranks_train_even_when_they_pick_differently(tmp_path, sharded):
    torch.multiprocessing.start_processes(
        _rank, (str(tmp_path / "store"), sharded), nprocs = 2, start_method = "spawn"
    )
