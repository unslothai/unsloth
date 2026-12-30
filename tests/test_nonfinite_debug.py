# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import string
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "unsloth" / "utils" / "nonfinite_debug.py"
    spec = importlib.util.spec_from_file_location("_unsloth_nonfinite_debug", path)
    module = importlib.util.module_from_spec(spec)
    # Registered: torch 2.6 Dynamo re-imports a traced hook's module by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


nfd = _load()


def _stock_llama():
    """transformers' own Llama: an Unsloth load earlier in the process swaps the layers of the shared one."""
    name = "transformers.models.llama._stock_modeling_llama"
    if name not in sys.modules:
        origin = importlib.util.find_spec("transformers.models.llama.modeling_llama").origin
        spec = importlib.util.spec_from_file_location(name, origin)
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


def _tiny_llama(poison_layer = 2, gradient_checkpointing = False):
    from transformers import LlamaConfig

    LlamaForCausalLM = _stock_llama().LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        # O(1) activations, so a 1e38 weight overflows fp32 (at 0.02 RMSNorm hides it as zeros).
        initializer_range = 1.0,
    )
    model = LlamaForCausalLM(config).float()
    if poison_layer is not None:
        with torch.no_grad():
            model.model.layers[poison_layer].mlp.down_proj.weight.mul_(1e38)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    return model


def _hook_count(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def _step(model):
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    return loss


def test_reports_first_nonfinite_module(capsys):
    model = _tiny_llama()
    tracker = nfd.NonFiniteTracker(model)
    loss = _step(model)
    assert not torch.isfinite(loss)
    report = tracker.resolve(step = 7)
    assert report == {
        "phase": "forward",
        "step": 7,
        "module": "model.layers.2.mlp",
        "leaf": "model.layers.2.mlp.down_proj",
    }
    assert "step 7" in capsys.readouterr().out
    assert _hook_count(model) == 0
    _step(model)
    assert tracker.resolve(step = 8) is None


def test_embedding_overflow_is_not_blamed_on_the_next_block():
    model = _tiny_llama(poison_layer = None)
    with torch.no_grad():
        model.model.embed_tokens.weight.fill_(float("inf"))
    tracker = nfd.NonFiniteTracker(model)
    _step(model)
    report = tracker.resolve(step = 1)
    assert report["phase"] == "forward"
    assert (report["module"], report["leaf"]) == ("model", "model.embed_tokens")


def test_top_level_lm_head_overflow_is_a_forward_hit():
    model = _tiny_llama(poison_layer = None)
    with torch.no_grad():
        model.lm_head.weight.mul_(1e38)
    tracker = nfd.NonFiniteTracker(model)
    _step(model)
    report = tracker.resolve(step = 1)
    assert report == {"phase": "forward", "step": 1, "module": "lm_head", "leaf": None}


def test_loss_only_nonfinite_is_reported_at_the_root(monkeypatch):
    import transformers.loss.loss_utils as lu

    # Stock loss is 0 / 0 on no labels; Unsloth's patched loss returns 0.
    monkeypatch.setitem(lu.LOSS_MAPPING, "ForCausalLM", lu.ForCausalLMLoss)
    model = _tiny_llama(poison_layer = None)
    tracker = nfd.NonFiniteTracker(model)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    loss = model(input_ids = ids, labels = torch.full_like(ids, -100)).loss
    assert not torch.isfinite(loss)
    report = tracker.resolve(step = 1)
    assert report == {"phase": "forward", "step": 1, "module": "LlamaForCausalLM", "leaf": None}


def test_healthy_model_reports_nothing():
    model = _tiny_llama(poison_layer = None)
    tracker = nfd.NonFiniteTracker(model)
    assert torch.isfinite(_step(model))
    assert tracker.resolve(step = 1) is None
    assert _hook_count(model) > 0
    tracker.remove()
    assert _hook_count(model) == 0


def test_gradient_checkpointing_recompute_is_ignored():
    model = _tiny_llama(gradient_checkpointing = True)
    tracker = nfd.NonFiniteTracker(model)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    loss = model(input_ids = ids, labels = ids).loss
    after_forward = len(tracker.forward_events)
    loss.backward()
    assert len(tracker.forward_events) == after_forward
    assert tracker.resolve(step = 1)["module"] == "model.layers.2.mlp"


def test_eval_passes_are_ignored():
    model = _tiny_llama()
    tracker = nfd.NonFiniteTracker(model)
    model.eval()
    with torch.no_grad():
        ids = torch.randint(0, 128, (1, 8))
        model(input_ids = ids)
    assert tracker.forward_events == []
    assert tracker.resolve(step = 1) is None


class _InfGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * float("inf")


class _Block(torch.nn.Module):
    def __init__(self, poison = False):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.poison = poison

    def forward(self, x):
        x = self.linear(x)
        return _InfGrad.apply(x) if self.poison else x


def test_backward_reports_first_nonfinite_output_gradient():
    torch.manual_seed(0)
    model = torch.nn.Sequential(_Block(), _Block(poison = True), _Block())
    model.train()
    tracker = nfd.NonFiniteTracker(model)
    model(torch.randn(2, 4)).sum().backward()
    report = tracker.resolve(step = 3)
    # Block "1" turns the gradient it passes upstream into inf; block "0" is the first to see it.
    assert report == {"phase": "backward", "step": 3, "module": "0", "leaf": None}


def test_raise_mode():
    model = _tiny_llama()
    tracker = nfd.NonFiniteTracker(model, mode = "raise")
    _step(model)
    with pytest.raises(FloatingPointError, match = "model.layers.2.mlp"):
        tracker.resolve(step = 1)


def test_env_parsing(monkeypatch):
    for value in ("", "0", "false", "off"):
        monkeypatch.setenv("UNSLOTH_DEBUG_NONFINITE", value)
        assert nfd.nonfinite_debug_mode() is None
    monkeypatch.delenv("UNSLOTH_DEBUG_NONFINITE")
    assert nfd.nonfinite_debug_mode() is None
    monkeypatch.setenv("UNSLOTH_DEBUG_NONFINITE", "1")
    assert nfd.nonfinite_debug_mode() == "log"
    monkeypatch.setenv("UNSLOTH_DEBUG_NONFINITE", "raise")
    assert nfd.nonfinite_debug_mode() == "raise"


def _trainer(model, tmp_path):
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    ids = torch.randint(0, 128, (4, 16), generator = torch.Generator().manual_seed(2)).tolist()
    dataset = Dataset.from_dict({"input_ids": ids, "labels": ids})
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        max_steps = 2,
        use_cpu = True,
        report_to = [],
        logging_strategy = "no",
        save_strategy = "no",
        learning_rate = 0.0,
    )
    return Trainer(model = model, args = args, train_dataset = dataset)


def test_off_registers_no_hooks(monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_DEBUG_NONFINITE", raising = False)
    model = _tiny_llama()
    trainer = _trainer(model, tmp_path)
    before = _hook_count(model)
    assert nfd.install_nonfinite_debug(trainer) is None
    assert _hook_count(model) == before
    assert not any("NonFinite" in type(c).__name__ for c in trainer.callback_handler.callbacks)


def test_trainer_reports_step(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("UNSLOTH_DEBUG_NONFINITE", "1")
    model = _tiny_llama()
    trainer = _trainer(model, tmp_path)
    tracker = nfd.install_nonfinite_debug(trainer)
    assert tracker is not None and _hook_count(model) > 0
    assert nfd.install_nonfinite_debug(trainer) is None
    trainer.train()
    assert tracker.report["module"] == "model.layers.2.mlp"
    assert tracker.report["step"] == 1
    assert "step 1: first non-finite output" in capsys.readouterr().out


def _rl_template():
    tree = ast.parse((ROOT / "unsloth" / "models" / "rl.py").read_text(encoding = "utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "RLTrainer_replacement" for t in node.targets
        ):
            return node.value.value
    raise AssertionError("RLTrainer_replacement not found")


def test_wired_into_sft_and_rl_trainers():
    tree = ast.parse((ROOT / "unsloth" / "trainer.py").read_text(encoding = "utf-8"))
    wrapper = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_backwards_compatible_trainer"
    )
    assert "install_nonfinite_debug" in ast.unparse(wrapper)
    # GRPO and other generated RL trainers skip _backwards_compatible_trainer, so the template calls it too.
    template = _rl_template()
    assert "install_nonfinite_debug(self)" in template
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    assert "_unsloth_exc" not in fields


def test_raising_forward_unwinds_root_depth():
    model = _tiny_llama(poison_layer = None)
    tracker = nfd.NonFiniteTracker(model)
    with pytest.raises(Exception):
        model(input_ids = torch.full((1, 4), 10_000))
    assert tracker.root_depth == 0


def test_healthy_train_removes_hooks_and_retrain_reattaches(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_DEBUG_NONFINITE", "1")
    model = _tiny_llama(poison_layer = None)
    before = _hook_count(model)
    trainer = _trainer(model, tmp_path)
    tracker = nfd.install_nonfinite_debug(trainer)
    trainer.train()
    assert tracker.report is None
    assert _hook_count(model) == before
    seen = []
    trainer.add_callback(
        type(
            "Probe",
            (nfd_callback_base(),),
            {"on_step_end": lambda self, *a, **k: seen.append(_hook_count(model))},
        )()
    )
    trainer.train()
    assert seen and all(n > before for n in seen)
    assert _hook_count(model) == before


def nfd_callback_base():
    from transformers import TrainerCallback
    return TrainerCallback


def test_fullgraph_compiled_region_reports_at_its_boundary():
    torch._dynamo.reset()
    model = _tiny_llama()
    for layer in model.model.layers:
        layer.forward = torch.compile(layer.forward, backend = "eager", fullgraph = True)
    tracker = nfd.NonFiniteTracker(model)
    loss = _step(model)
    assert not torch.isfinite(loss)
    report = tracker.resolve(step = 3)
    assert report == {
        "phase": "forward",
        "step": 3,
        "module": "model.layers.2.mlp",
        "leaf": "model.layers.2.mlp.down_proj",
    }
    torch._dynamo.reset()


def test_dtensor_output_is_checked_on_its_local_shard(tmp_path):
    dist = torch.distributed
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo unavailable")
    pytest.importorskip("torch.distributed.tensor")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method = (tmp_path / "pg").as_uri(), rank = 0, world_size = 1)
    try:
        mesh = init_device_mesh("cpu", (1,))

        class ToDTensor(torch.nn.Module):
            def forward(self, x):
                return DTensor.from_local(x, mesh, [Shard(0)])

        model = torch.nn.Sequential(torch.nn.Linear(4, 4), ToDTensor()).train()
        with torch.no_grad():
            model[0].weight.fill_(float("nan"))
        tracker = nfd.NonFiniteTracker(model)
        model(torch.randn(2, 4))
        report = tracker.resolve(step = 1)
        assert report["module"] == "0"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fullgraph", [True, False])
def test_whole_model_compile_names_the_module(fullgraph):
    torch._dynamo.reset()
    model = torch.nn.Sequential(
        torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()), torch.nn.Linear(8, 2)
    ).train()
    tracker = nfd.NonFiniteTracker(model, mode = "raise")
    compiled = torch.compile(model, backend = "eager", fullgraph = fullgraph, dynamic = True)
    x = torch.randn(3, 8, requires_grad = True)
    compiled(x).sum().backward()
    assert x.grad is not None
    assert tracker.resolve(step = 1) is None
    with torch.no_grad():
        model[0][0].weight.fill_(float("inf"))
    compiled(x).sum().backward()
    with pytest.raises(FloatingPointError, match = r"`0` \(first leaf: 0\.0\)"):
        tracker.resolve(step = 2)
    torch._dynamo.reset()


class _NaNGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * float("nan")


class _NaNGradLeaf(torch.nn.Module):
    def forward(self, x):
        return _NaNGrad.apply(x)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("fullgraph", [True, False])
def test_backward_nonfinite_inside_compiled_region_reports_upstream(fullgraph, backend):
    torch._dynamo.reset()
    block = torch.nn.Sequential(
        torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()),
        _NaNGradLeaf(),
        torch.nn.Linear(8, 2),
    )
    model = torch.nn.Sequential(
        torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()), block
    ).train()
    tracker = nfd.NonFiniteTracker(model)
    block.forward = torch.compile(block.forward, backend = backend, fullgraph = fullgraph)
    model(torch.randn(3, 8)).sum().backward()
    assert tracker.resolve(step = 1) == {"phase": "backward", "step": 1, "module": "0", "leaf": None}
    torch._dynamo.reset()
