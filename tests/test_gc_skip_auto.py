# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import ast, functools, logging, os
import pytest
import torch
from source_segments import top_level_code
from real_accelerator import has_real_cuda

transformers = pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM
from tests._card_errors import FULL_CARD, full_card_errors, the_test_itself

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
GC_KWARGS = os.path.join(HERE, "unsloth", "_gc_kwargs.py")
DEQUANT_CACHE = os.path.join(HERE, "unsloth", "kernels", "dequant_cache.py")
RESIDUAL_WIDTH = os.path.join(HERE, "unsloth", "models", "_residual_width.py")
NAMES = (
    "_skip_aware_flag",
    "skip_checkpointing",
    "_gc_keep_layers_env",
    "_gc_keep_max_bytes",
    "_AutoCheckpointSkip",
    "_forget_forward_without_backward",
    "_inside_training_step",
    "attention_used_in_training",
    "usable_cuda_bytes",
    "_memory_fraction",
    "_size_auto_checkpoint_skip_for_trainer",
    "_local_numel",
    "_foreign_cuda_bytes",
    "_shares_host_memory",
    "_default_checkpoint_skip_allowed",
    "_mark_checkpoint_skips",
    "_mark_layer_kept",
    "checkpoint_skip_pending",
    "_retry_step_on_oom",
    "_give_back_after_oom",
    "_copied_layers_after_oom",
    "_note_micro_batch",
    "_copied_layers_to_ram",
    "_host_promotion_swapper",
    "_input_tokens",
    "_layer_devices",
    "_graphs_after_oom",
    "_graphs_stay",
    "_OOM_SEEN",
    "_holds_graph_pool",
    "_held_grad_marks",
    "_grad_marks",
    "graph_pool_room",
    "_gguf_int8_after_oom",
    "_gguf_int8_can_leave",
    "_set_grads_aside",
    "_add_grads_back",
    "_rows_alone_after_oom",
    "_checkpoint_calls_start_over",
    "_step_draws_random",
    "_before_oom_retry",
    "_drop_partial_grads",
    "_oom_retry_covers",
    "_step_runs_once",
    "_step_state",
    "_restore_step_state",
    "_pipeline_stand_in",
    "_stores_shared_kv",
    "_fsdp2_sharded",
)


@functools.cache
def _vllm_engine_loaded():
    """Exec only this function: running the whole file under a fake name registers a second optimizer hook."""
    import sys

    src = open(DEQUANT_CACHE, encoding = "utf-8").read()
    (node,) = [
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "vllm_engine_loaded"
    ]
    ns = {"os": os, "sys": sys}
    exec(ast.get_source_segment(src, node), ns)
    return ns["vllm_engine_loaded"]


def _vllm_case(monkeypatch, case):
    """vllm_imported is the module only; vllm_engine is an in-process engine."""
    import sys

    for name in ("vllm", "vllm.distributed.parallel_state"):
        monkeypatch.delitem(sys.modules, name, raising = False)
    if case in ("vllm_imported", "vllm_engine"):
        monkeypatch.setitem(sys.modules, "vllm", type(sys)("vllm"))
        state = type(sys)("vllm.distributed.parallel_state")
        state._WORLD = object() if case == "vllm_engine" else None
        monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", state)


@functools.cache
def _residual_stream_width():
    ns = {"__name__": "residual_width"}
    exec(open(RESIDUAL_WIDTH, encoding = "utf-8").read(), ns)
    return ns["residual_stream_width"]


def _load():
    src = open(UTILS, encoding = "utf-8").read() + "\n" + open(GC_KWARGS, encoding = "utf-8").read()
    ns = {
        "torch": torch,
        "os": os,
        "functools": functools,
        "math": __import__("math"),
        "collections": __import__("collections"),
        "_PAIRED_FORWARD_TRAINERS": ("DPOTrainer", "ORPOTrainer", "CPOTrainer"),
        "_MULTI_FORWARD_TRAINERS": ("GRPOTrainer", "RLOOTrainer", "PPOTrainer", "OnlineDPOTrainer"),
        "logger": logging.getLogger("test_gc_skip_auto"),
        "find_decoder_layers": lambda m: list(_base(m).model.layers),
        "_vllm_engine_loaded": _vllm_engine_loaded(),
        "is_rocm_torch": lambda torch_mod: "rocm" in str(torch.version.__version__),
        "residual_stream_width": _residual_stream_width(),
        "spare_gpu_bytes": lambda free, *args, **kwargs: free,
        "warn_if_too_large": lambda trainer: None,
        "_FLEX_PREFERRED_MODELS": (),
        **the_test_itself(),
    }
    code = top_level_code(src, NAMES)
    for _, function in code:
        exec(function, ns)
    return ns, {name for name, _ in code}


def _base(model):
    return getattr(model, "base", model)


def _model(layers = 6, device = "cpu"):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 256,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    model = Qwen3ForCausalLM(config).float().to(device).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model.max_seq_length = 64
    return model


def _checkpointed(model):
    return [bool(layer.gradient_checkpointing) for layer in model.model.layers]


def test_zero_env_changes_nothing(monkeypatch):
    ns, found = _load()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "0")
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: True
    model = _model()
    hooks = dict(model._forward_pre_hooks)
    assert ns["skip_checkpointing"](model, 0) == []
    assert _checkpointed(model) == [True] * 6
    assert dict(model._forward_pre_hooks) == hooks
    assert not hasattr(model, "_unsloth_auto_skip")


@pytest.mark.parametrize(
    "value, expected", [("3", 3), ("max", "max"), ("auto", "auto"), ("0", 0), ("x", 0), ("", None)]
)
def test_env_parsing(monkeypatch, value, expected):
    ns, found = _load()
    assert "_gc_keep_layers_env" in found, "UNSLOTH_GC_KEEP_LAYERS is not implemented"
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", value)
    assert ns["_gc_keep_layers_env"]() == expected


def test_env_count_applies_when_argument_is_zero(monkeypatch):
    ns, found = _load()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "2")
    model = _model()
    assert ns["skip_checkpointing"](model, 0) == [2, 5]
    assert _checkpointed(model) == [True, True, False, True, True, False]


def _step(model, ids):
    model.zero_grad(set_to_none = True)
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    return loss.detach(), {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
    }


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_plans_after_first_step_and_keeps_gradients():
    ns, found = _load()
    assert "_AutoCheckpointSkip" in found, 'checkpoint_skip_layers = "auto" is not implemented'
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()

    reference = _model(device = "cuda")
    ref = [_step(reference, ids) for _ in range(3)]

    model = _model(device = "cuda")
    hooks = dict(model._forward_pre_hooks)
    assert ns["skip_checkpointing"](model, "auto") == []
    planner = model._unsloth_auto_skip
    first = _step(model, ids)
    assert _checkpointed(model) == [True] * 6
    assert planner.layer_bytes and planner.layer_bytes > 0
    second = _step(model, ids)
    third = _step(model, ids)
    assert planner.kept == [0, 1, 2, 3, 4, 5]
    assert _checkpointed(model) == [False] * 6
    assert model._unsloth_auto_skip is planner and planner.sizing is not None
    assert (
        len(model._forward_pre_hooks) == len(hooks) + 1
        and not model.model.layers[-1]._forward_hooks
    )
    for (loss, grads), (ref_loss, ref_grads) in zip((first, second, third), ref):
        assert torch.equal(loss, ref_loss)
        assert grads.keys() == ref_grads.keys()
        for name in grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 0, atol = 0, msg = name)


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_keeps_everything_checkpointed_without_headroom(monkeypatch):
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    model = _model(device = "cuda")
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    total = torch.cuda.get_device_properties(0).total_memory
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 20, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    _step(model, ids)
    _step(model, ids)
    assert planner.kept == []
    assert _checkpointed(model) == [True] * 6


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_plans_under_non_reentrant_checkpointing_and_keeps_gradients():
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    reference = _model(device = "cuda")
    reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    ref = [_step(reference, ids) for _ in range(3)]
    model = _model(device = "cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    first = _step(model, ids)
    assert planner.non_reentrant and planner.layer_bytes and planner.layer_bytes > 0
    assert _checkpointed(model) == [True] * 6  # the measured layer is checkpointed again
    second = _step(model, ids)
    third = _step(model, ids)
    assert planner.kept == [0, 1, 2, 3, 4, 5]
    assert _checkpointed(model) == [False] * 6
    for (loss, grads), (ref_loss, ref_grads) in zip((first, second, third), ref):
        assert torch.equal(loss, ref_loss)
        assert grads.keys() == ref_grads.keys()
        for name in grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 0, atol = 0, msg = name)


def _gemma3n(device = "cpu"):
    modeling = pytest.importorskip("transformers.models.gemma3n.modeling_gemma3n")
    Gemma3nTextConfig, Gemma3nForCausalLM = modeling.Gemma3nTextConfig, modeling.Gemma3nForCausalLM

    torch.manual_seed(0)
    config = Gemma3nTextConfig(
        vocab_size = 128,
        vocab_size_per_layer_input = 128,
        hidden_size = 64,
        hidden_size_per_layer_input = 8,
        intermediate_size = 128,
        num_hidden_layers = 6,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_kv_shared_layers = 2,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"] * 2,
        sliding_window = 16,
        activation_sparsity_pattern = [0.0] * 6,
        laurel_rank = 4,
        max_position_embeddings = 128,
    )
    config._attn_implementation = "eager"  # Unsloth runs Gemma 3n eager
    model = Gemma3nForCausalLM(config).float().to(device).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model.max_seq_length = 64
    return model


def _assert_same_step(step, ref):
    (loss, grads), (ref_loss, ref_grads) = step, ref
    assert torch.equal(loss, ref_loss)
    assert grads.keys() == ref_grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], ref_grads[name], rtol = 0, atol = 0, msg = name)


def test_kv_writer_layers_stay_checkpointed(monkeypatch):
    ns, found = _load()
    assert "_stores_shared_kv" in found, "store_full_length_kv layers are not excluded"
    ids = torch.randint(0, 128, (2, 24), generator = torch.Generator().manual_seed(1))
    ref = _step(_gemma3n(), ids)

    model = _gemma3n()
    writers = [i for i, layer in enumerate(model.model.layers) if ns["_stores_shared_kv"](layer)]
    assert writers == [2, 3]
    # Unexcluded, 3 would keep writer 3 and checkpoint reader 4, and backward would raise.
    assert ns["skip_checkpointing"](model, 3) == [0, 1, 5]
    _assert_same_step(_step(model, ids), ref)

    model = _gemma3n()
    assert ns["skip_checkpointing"](model, "max") == [0, 1, 4, 5]
    assert _checkpointed(model) == [False, False, True, True, False, False]
    _assert_same_step(_step(model, ids), ref)

    model = _gemma3n()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "3")
    assert ns["skip_checkpointing"](model, 0) == [0, 1, 5]


def test_pipeline_stages_never_keep_kv_writer_layers():
    from types import SimpleNamespace

    ns, found = _load()
    layers = _gemma3n().model.layers
    planner = SimpleNamespace(
        model = SimpleNamespace(),
        _pp_stage = lambda: SimpleNamespace(owned_layers = dict(enumerate(layers))),
    )
    planner._stage_eligible = functools.partial(ns["_AutoCheckpointSkip"]._stage_eligible, planner)
    multi = {"stages": [(0, [0, 1, 2]), (1, [3, 4, 5])]}
    assert planner._stage_eligible(multi) == [[0, 1], [4, 5]]
    assert ns["_AutoCheckpointSkip"]._mark_stage_layers(planner, multi, [1, 2]) == [1, 4, 5]


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_never_keeps_kv_writer_layers():
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 24), generator = torch.Generator().manual_seed(1)).cuda()
    model = _gemma3n(device = "cuda")
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    for _ in range(3):
        _step(model, ids)
    assert planner.kept == [0, 1, 4, 5]
    assert _checkpointed(model) == [False, False, True, True, False, False]


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_backs_off_without_checkpointing():
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    model = _model(device = "cuda")
    model.gradient_checkpointing_disable()
    ns["skip_checkpointing"](model, "auto")
    _step(model, ids)
    _step(model, ids)
    assert not hasattr(model, "_unsloth_auto_skip")


def test_auto_without_cuda_says_so_once(monkeypatch, capsys):
    ns, found = _load()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = _model()
    assert ns["skip_checkpointing"](model, "auto") == []
    assert ns["skip_checkpointing"](model, "auto") == []
    out = capsys.readouterr().out
    assert out.count("needs a CUDA GPU") == 1, out
    assert _checkpointed(model) == [True] * 6
    assert not hasattr(model, "_unsloth_auto_skip")


def _small_card_margin(ns):
    """The 5% card margin exceeds the faked few-GB headroom on cards over ~60 GB."""
    cls = ns["_AutoCheckpointSkip"]
    cls._card_margin = lambda self, device: self.MARGIN


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_ignores_allocation_spike_before_first_step():
    ns, found = _load()
    _small_card_margin(ns)
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    model = _model(device = "cuda")
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip

    ns["usable_cuda_bytes"] = lambda device: 3 << 30
    spike = torch.empty(2 << 30, dtype = torch.uint8, device = "cuda")
    del spike
    _step(model, ids)
    _step(model, ids)
    assert planner.kept == [0, 1, 2, 3, 4, 5]
    assert _checkpointed(model) == [False] * 6


def _big_model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 32000,
        hidden_size = 1024,
        intermediate_size = 4096,
        num_hidden_layers = 6,
        num_attention_heads = 8,
        num_key_value_heads = 4,
        head_dim = 128,
    )
    model = Qwen3ForCausalLM(config).float().cuda().train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model.max_seq_length = 64
    return model


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
@pytest.mark.parametrize("optimizer_stepped", [True, False])
def test_auto_reserves_optimizer_state_only_when_not_allocated(optimizer_stepped):
    ns, found = _load()
    _small_card_margin(ns)
    ids = torch.randint(0, 32000, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    model = _big_model()
    numel = sum(p.numel() for p in model.parameters())
    assert numel * 8 > (1 << 30)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-5)

    ns["usable_cuda_bytes"] = lambda device: numel * 8 + int(1.6 * (1 << 30))
    model(input_ids = ids, labels = ids).loss.backward()
    if optimizer_stepped:
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    model(input_ids = ids, labels = ids).loss.backward()
    if optimizer_stepped:
        assert planner.kept == [0, 1, 2, 3, 4, 5]
    else:
        assert planner.kept == []
    del optimizer, model
    torch.cuda.empty_cache()


def test_auto_with_model_off_cuda_on_a_cuda_host_installs_nothing(monkeypatch, capsys):
    from torch.optim import optimizer as torch_optimizer

    ns, found = _load()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    global_hooks = dict(getattr(torch_optimizer, "_global_optimizer_pre_hooks", {}))
    model = _model()
    hooks = dict(model._forward_pre_hooks)
    assert ns["skip_checkpointing"](model, "auto") == []
    assert ns["skip_checkpointing"](model, "auto") == []
    out = capsys.readouterr().out
    assert out.count("needs a CUDA GPU") == 1, out
    assert not hasattr(model, "_unsloth_auto_skip")
    assert dict(model._forward_pre_hooks) == hooks
    assert not model.model.layers[-1]._forward_hooks
    assert dict(getattr(torch_optimizer, "_global_optimizer_pre_hooks", {})) == global_hooks


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_reserves_state_for_params_the_optimizer_has_not_seen():
    ns, found = _load()
    _small_card_margin(ns)
    ids = torch.randint(0, 32000, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    model = _big_model()
    numel = sum(p.numel() for p in model.parameters())

    model.unused = torch.nn.Parameter(torch.zeros(1 << 27, device = "cuda"))
    assert model.unused.numel() * 8 >= (1 << 30)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-5)
    ns["usable_cuda_bytes"] = lambda device: numel * 4 + int(1.6 * (1 << 30))
    model(input_ids = ids, labels = ids).loss.backward()
    assert model.unused.grad is None
    optimizer.step()
    optimizer.zero_grad(set_to_none = True)
    assert model.unused not in optimizer.state
    model(input_ids = ids, labels = ids).loss.backward()

    assert planner.kept == []
    del optimizer, model
    torch.cuda.empty_cache()


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
def test_auto_does_not_scale_persistent_grads_by_sequence_length():
    ns, found = _load()
    _small_card_margin(ns)
    model = _big_model()
    numel = sum(p.numel() for p in model.parameters())
    model.max_seq_length = 1024
    short = torch.randint(0, 32000, (1, 64), generator = torch.Generator().manual_seed(1)).cuda()
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-5)

    usable = numel * 4 * 6
    ns["usable_cuda_bytes"] = lambda device: usable
    model(input_ids = short, labels = short).loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none = True)
    model(input_ids = short, labels = short).loss.backward()
    assert planner.layer_rows == 64

    assert planner.kept == [0, 1, 2, 3, 4, 5]
    del optimizer, model
    torch.cuda.empty_cache()


class _FakeLayer(torch.nn.Module):
    def __init__(
        self,
        cost,
        memory,
        trainable = False,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad = False)
        if trainable:
            self.adapter = torch.nn.Parameter(torch.zeros(1))  # its gradient marks a backward
        self.gradient_checkpointing = True
        self.cost, self.memory = cost, memory

    def forward(self, hidden):
        if torch.is_grad_enabled():
            self.memory["allocated"] += self.cost
        return hidden


class _FakeModel(torch.nn.Module):
    def __init__(
        self,
        costs,
        memory,
        attn = "sdpa",
        trainable = False,
    ):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(_FakeLayer(c, memory, trainable) for c in costs)
        self.config = type("Config", (), {"_attn_implementation": attn})()
        self.max_seq_length = 16

    def forward(self, hidden):
        return hidden


def _fake_cuda(monkeypatch, ns, usable):
    memory = {"allocated": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device = None: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: memory["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: memory["allocated"])
    ns["usable_cuda_bytes"] = lambda device: usable
    return memory


def _fake_step(model, rows):
    hidden = torch.zeros(1, rows, 4)
    model(hidden)
    with torch.no_grad():
        for layer in model.model.layers:
            layer(hidden)
    for layer in reversed(model.model.layers):
        layer(hidden)


def test_auto_sizes_by_the_most_expensive_layer_type(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    costs = [gib, gib // 8] * 4
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    model = _FakeModel(costs, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.layer_bytes == gib

    assert len(planner.kept) == 3
    monkeypatch.undo()


class _PinsInReplay(_FakeLayer):
    EXPERTS = 3 << 30
    fail = False

    def __init__(
        self,
        cost,
        memory,
        experts = True,
    ):
        super().__init__(cost, memory)
        self.mlp = torch.nn.Module()
        if experts:
            self.mlp.experts = torch.nn.Module()

    def forward(self, hidden):
        from unsloth_zoo.gradient_checkpointing import in_gradient_checkpoint_recompute

        if self.fail:
            raise RuntimeError("stopped")
        self.memory.setdefault("replay", []).append(in_gradient_checkpoint_recompute())
        if torch.is_grad_enabled() and in_gradient_checkpoint_recompute():
            self.memory["allocated"] += self.EXPERTS
        return super().forward(hidden)


@pytest.mark.parametrize("old_zoo", [False, True])
def test_auto_does_not_count_experts_only_a_recompute_holds(monkeypatch, old_zoo):
    from unsloth_zoo import gradient_checkpointing as zoo_gc

    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    model = _FakeModel([0], memory)
    model.model.layers = torch.nn.ModuleList(_PinsInReplay(gib, memory) for _ in range(6))
    state = zoo_gc._GC_RECOMPUTE_TLS
    if old_zoo and hasattr(state, "as_kept"):
        monkeypatch.delattr(state, "as_kept")
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    model(hidden)
    with torch.no_grad():
        for layer in model.model.layers:
            layer(hidden)
    memory["replay"].clear()
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 1)
    seen = []
    for layer in reversed(model.model.layers):
        with zoo_gc._gradient_checkpoint_recompute_marker():
            layer(hidden)
            seen.append((state.active, getattr(state, "as_kept", False)))
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: -1)
    assert memory["replay"] == [False] * 6 and seen == [(True, False)] * 6
    assert not state.active and planner.layer_bytes == gib
    monkeypatch.undo()


def test_a_layer_without_experts_is_still_measured_as_a_recompute(monkeypatch):
    from unsloth_zoo import gradient_checkpointing as zoo_gc

    ns, found = _load()
    memory = _fake_cuda(monkeypatch, ns, usable = 100 << 30)
    model = _FakeModel([0], memory)
    model.model.layers = torch.nn.ModuleList(
        _PinsInReplay(1 << 30, memory, experts = i == 1) for i in range(3)
    )
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    model(hidden)
    with torch.no_grad():
        for layer in model.model.layers:
            layer(hidden)
    memory["replay"].clear()
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 1)
    for layer in model.model.layers:
        with zoo_gc._gradient_checkpoint_recompute_marker():
            layer(hidden)
    assert memory["replay"] == [True, False, True] and planner.measured == {0, 1, 2}
    monkeypatch.undo()


def test_a_measured_layer_that_fails_leaves_the_checkpoint_state_alone(monkeypatch):
    from unsloth_zoo import gradient_checkpointing as zoo_gc

    ns, found = _load()
    memory = _fake_cuda(monkeypatch, ns, usable = 10 << 30)
    model = _FakeModel([0], memory)
    model.model.layers = torch.nn.ModuleList(_PinsInReplay(1 << 30, memory) for _ in range(2))
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    hidden = torch.zeros(1, 16, 4)
    model(hidden)
    with torch.no_grad():
        for layer in model.model.layers:
            layer(hidden)
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 1)
    model.model.layers[1].fail = True
    with pytest.raises(RuntimeError, match = "stopped"):
        with zoo_gc._gradient_checkpoint_recompute_marker():
            model.model.layers[1](hidden)
    state = zoo_gc._GC_RECOMPUTE_TLS
    assert not state.active and not getattr(state, "as_kept", False)
    model.model.layers[1].fail = False
    # The retried step's no-grad forward, then an evaluation: neither may end the failed measurement.
    with torch.no_grad():
        model.model.layers[1](hidden)
    assert not state.active and not planner.measured
    model.model.layers[1].eval()(hidden)
    assert not state.active and not planner.measured
    model.model.layers[1].train()(hidden)
    assert not state.active and planner.measured == {1}
    monkeypatch.undo()


class _HybridLayer(_FakeLayer):
    def __init__(self, cost, memory, kind, names_kind):
        super().__init__(cost, memory)
        if names_kind == "submodule":
            self.add_module("linear_attn" if kind else "self_attn", torch.nn.Identity())
        else:
            setattr(self, names_kind, "linear_attention" if kind else "full_attention")

    def forward(self, hidden):
        if not self.gradient_checkpointing:
            self.memory["allocated"] += self.cost
        return hidden


@pytest.mark.parametrize("names_kind", ["attention_type", "layer_type", "block_type", "submodule"])
def test_auto_measures_every_mixer_of_a_hybrid_decoder(monkeypatch, names_kind):
    """transformers >= 5.23 runs layer hooks outside the checkpoint, so each mixer kind is measured."""
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    model = _FakeModel([0], memory)
    kinds = [1, 1, 1, 0] * 2
    model.model.layers = torch.nn.ModuleList(
        _HybridLayer(gib if kind else gib // 8, memory, kind, names_kind) for kind in kinds
    )
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    model(hidden)
    for layer in model.model.layers:
        layer(hidden)
    assert planner.non_reentrant and memory["allocated"] == gib + gib // 8
    model(hidden)
    assert planner.layer_bytes == gib and planner.held[8] == 6.25 * gib
    assert len(planner.kept) == (7 if names_kind == "attention_type" else 8)
    assert {3, 7} <= set(planner.kept)
    monkeypatch.undo()


class _FlagOffInsideLayer(_FakeLayer):
    """DeepSeek-V4.1: the layer's own checkpoint runs it with its flag off, and puts the flag back after."""

    def __call__(self, hidden):
        if not self.gradient_checkpointing:
            return super().__call__(hidden)
        self.gradient_checkpointing = False
        held = self.memory["allocated"]
        try:
            return super().__call__(hidden)
        finally:
            self.gradient_checkpointing = True
            self.memory["allocated"] = held


@pytest.mark.parametrize("checkpointing", [True, False])
def test_auto_plans_for_layers_whose_flag_is_off_while_they_run(monkeypatch, checkpointing):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 100 * gib)
    model = _FakeModel([0], memory)
    model.model.layers = torch.nn.ModuleList(_FlagOffInsideLayer(gib, memory) for _ in range(4))
    for layer in model.model.layers:
        layer.gradient_checkpointing = checkpointing
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    model(hidden)
    for layer in model.model.layers:
        layer(hidden)
    model(hidden)
    if checkpointing:
        assert planner.non_reentrant and planner.layer_bytes == gib
        assert planner.kept == [0, 1, 2, 3]
        assert _checkpointed(model) == [False] * 4
    else:
        assert not planner.kept
    monkeypatch.undo()


def _hybrid_planned(
    monkeypatch,
    ns,
    usable,
    card,
    peak,
    retries,
    costs = (1, 8, 8, 8) * 2,
    other = 0,
    any_host = True,
):
    """Costs are in eighths of a GiB, one kind per cost."""
    gib = 1 << 30
    if any_host:
        monkeypatch.setattr(
            ns["_AutoCheckpointSkip"], "_may_fill", staticmethod(lambda device: True)
        )
    memory = _fake_cuda(monkeypatch, ns, usable = int(usable * gib))
    _fake_card(monkeypatch, int(card * gib), peak, other = other)
    model = _FakeModel([0], memory)
    model.model.layers = torch.nn.ModuleList(
        _HybridLayer(c * gib // 8, memory, c, "block_type") for c in costs
    )
    for layer, c in zip(model.model.layers, costs):
        layer.block_type = f"kind_{c}"
        layer.adapter = torch.nn.Parameter(torch.zeros(1))
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    planner.retries = retries
    model(hidden)
    for layer in model.model.layers:
        layer(hidden)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: memory["allocated"])
    model(hidden)
    return model, planner


def _next_forward(
    model,
    planner,
    rows = 16,
    stepped = True,
):
    _backward(model)
    if stepped and planner.sizing is not None:
        planner.sizing["stepped"] = True
    model(torch.zeros(1, rows, 4))
    return len(planner.kept)


def test_auto_fills_free_memory_only_where_a_failed_step_runs_again(monkeypatch):
    gib = 1 << 30
    kept = {}
    for name, retries in (("custom loop", None), ("no", 0), ("mostly", 1), ("always", 2)):
        ns, _ = _load()
        _, planner = _hybrid_planned(monkeypatch, ns, 7, 20, [0], retries)
        kept[name] = len(planner.kept)
        assert planner.held[kept[name]] <= (4.88 if retries == 2 else 3.41) * gib
        monkeypatch.undo()
    assert kept == {"custom loop": 5, "no": 5, "mostly": 5, "always": 6}


@pytest.mark.parametrize("why", ["windows", "wsl", "shared_host"])
def test_auto_does_not_fill_a_card_that_never_reports_out_of_memory(monkeypatch, why):
    import platform, sys, types

    ns, _ = _load()
    if why == "shared_host":
        ns["_shares_host_memory"] = lambda device: True
    elif why == "wsl":
        release = "6.6.87.2-microsoft-standard-WSL2"
        monkeypatch.setattr(platform, "release", lambda: release)
    else:
        monkeypatch.setattr(sys, "platform", "win32")
    _, planner = _hybrid_planned(monkeypatch, ns, 7, 20, [0], 2, any_host = False)
    assert planner.sizing["full"] is None and len(planner.kept) == 5
    monkeypatch.undo()


def _gpu(
    monkeypatch,
    total,
    hip = None,
    carveout = None,
    system = "linux",
    version = "2.10.0",
    **props,
):
    import platform, sys
    from unsloth_zoo import integrated_device

    release = "6.6.87.2-microsoft-standard-WSL2" if system == "wsl" else "6.14.0-1015-nvidia"
    monkeypatch.setattr(sys, "platform", "win32" if system == "win32" else "linux")
    monkeypatch.setattr(platform, "release", lambda: release)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.version, "__version__", version)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for name in ("_amdgpu_sysfs_vram_total", "_windows_hidden_memory"):
        monkeypatch.setattr(integrated_device, name, lambda *a, **k: carveout)
    found = type("Props", (), {"total_memory": total, **props})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: found)


GIB = 1 << 30
SPARK = {"name": "NVIDIA GB10", "is_integrated": 1}
APU = {"gcnArchName": "gfx1151", "is_integrated": 1}


@pytest.mark.parametrize(
    "gpu, shared",
    [
        (dict(SPARK), True),
        (dict(name = "NVIDIA Jetson AGX Orin"), True),  # a wheel without the flag
        # On Windows and WSL, host programs do not lower CUDA's free memory.
        (dict(SPARK, name = "NVIDIA RTX Spark N1X", system = "win32", carveout = 64 * GIB), False),
        (dict(SPARK, name = "NVIDIA RTX Spark N1X", system = "wsl"), False),
        (dict(name = "NVIDIA GeForce RTX 5090", is_integrated = 0), False),
        (dict(name = "NVIDIA H100 80GB HBM3", is_integrated = 0), False),
        (dict(APU, hip = "7.2", carveout = 2 * GIB), True),
        (dict(APU, hip = "7.2", carveout = 2 * GIB, system = "win32"), True),
        (dict(APU, hip = "7.2", carveout = 96 * GIB), False),
        (dict(APU, hip = "7.2"), False),
        (dict(APU, version = "2.9.1+rocm7.10.0"), False),
        (dict(gcnArchName = "gfx1201", is_integrated = 0, hip = "7.2"), False),
    ],
)
def test_shares_host_memory_on_each_kind_of_gpu(monkeypatch, gpu, shared):
    ns, _ = _load()
    _gpu(monkeypatch, 120 * GIB, **gpu)
    assert ns["_shares_host_memory"](torch.device("cuda", 0)) is shared
    assert ns["_shares_host_memory"](torch.device("cuda")) is shared
    assert ns["_shares_host_memory"](torch.device("cpu")) is False
    monkeypatch.undo()


@pytest.mark.parametrize("spark, kept", [(True, 5), (False, 6)])
def test_auto_leaves_room_on_a_dgx_spark_and_still_fills_a_discrete_card(monkeypatch, spark, kept):
    ns, _ = _load()
    real, cuda = ns["_shares_host_memory"], torch.device("cuda", 0)
    ns["_shares_host_memory"] = lambda device: real(cuda)  # the fake model's tensors are on the CPU
    memory = _fake_cuda(monkeypatch, ns, usable = 7 * GIB)
    _fake_card(monkeypatch, 20 * GIB, [0])
    _gpu(monkeypatch, 20 * GIB, **dict(SPARK, is_integrated = int(spark)))
    model = _FakeModel([0], memory)
    costs = (1, 8, 8, 8) * 2
    model.model.layers = torch.nn.ModuleList(
        _HybridLayer(c * GIB // 8, memory, c, "block_type") for c in costs
    )
    for layer, c in zip(model.model.layers, costs):
        layer.block_type = f"kind_{c}"
        layer.adapter = torch.nn.Parameter(torch.zeros(1))
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(1, 16, 4)
    planner.retries = 2
    model(hidden)
    for layer in model.model.layers:
        layer(hidden)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: memory["allocated"])
    model(hidden)
    assert len(planner.kept) == kept and planner.shared_host is spark
    foreign = [2 * GIB]
    ns["_foreign_cuda_bytes"] = lambda device: foreign[0]
    optimizer = torch.optim.SGD([model.model.layers[0].adapter], lr = 0.0)
    _backward(model)
    optimizer.step()
    model(hidden)
    assert (len(planner.kept) > 0) is spark and (planner.sizing is not None) is spark
    monkeypatch.undo()


def test_auto_corrects_the_count_once_from_the_real_peak(monkeypatch, capsys):
    gib = 1 << 30
    for left, kept in ((1.0, 6), (2.1, 7), (3.2, 8), (0.4, 5)):
        ns, _ = _load()
        peak = [gib]
        model, planner = _hybrid_planned(monkeypatch, ns, 7, 20, peak, 2)
        assert len(planner.kept) == 6 and ns["checkpoint_skip_pending"]()
        peak[0] = int((20 - left) * gib)
        assert _next_forward(model, planner) == kept, left
        assert not ns["checkpoint_skip_pending"]()
        # Free memory never lets it grow a second time; a peak inside the margin still shrinks it.
        assert _next_forward(model, planner) == kept
        peak[0] = int(19.9 * gib)
        assert _next_forward(model, planner) < kept
        monkeypatch.undo()
    assert "now keeps 8 of 8 decoder layers" in capsys.readouterr().out


def test_auto_corrects_accumulating_runs_only_after_an_optimizer_step(monkeypatch):
    gib = 1 << 30
    ns, _ = _load()
    peak = [gib]
    model, planner = _hybrid_planned(monkeypatch, ns, 7, 20, peak, 1)
    model.max_seq_length = 64
    usual = planner.count_for(1, 20)
    peak[0] = 16 * gib
    assert _next_forward(model, planner, stepped = False) == 5
    assert _next_forward(model, planner) == 8
    assert planner.count_for(1, 16) == 8 and planner.count_for(1, 20) == usual < 8
    monkeypatch.undo()


@pytest.mark.parametrize(
    "second",
    ["same", "accumulates", "layerwise", "token_budget", "GRPOTrainer", "quiet GRPOTrainer"],
)
def test_a_second_trainer_keeps_the_rest_of_the_memory_only_if_it_retries_too(monkeypatch, second):
    import types

    gib = 1 << 30
    ns, _ = _load()
    peak = [gib]
    model, planner = _hybrid_planned(monkeypatch, ns, 7, 20, peak, 2)
    peak[0] = int(16.8 * gib)
    assert _next_forward(model, planner) == 8
    planner.quiet = second.startswith("quiet")
    name = second.split()[-1] if second.endswith("GRPOTrainer") else "SFTTrainer"
    trainer = type(name, (), {"training_step": lambda self: None})()
    trainer.model = model
    trainer.args = types.SimpleNamespace(
        gradient_accumulation_steps = 4 if second == "accumulates" else 1,
        optim = "galore_adamw_layerwise" if second == "layerwise" else "adamw_torch",
        per_device_train_batch_size = 1,
        max_length = 16,
    )
    if second == "token_budget":
        trainer._unsloth_token_budget_splits = 0
    ns["_size_auto_checkpoint_skip_for_trainer"](trainer)
    ns["_retry_step_on_oom"](type(trainer).training_step)(trainer)
    marked = sum("_unsloth_skip_checkpoint" in layer.__dict__ for layer in model.model.layers)
    assert marked == len(planner.kept) == (8 if second == "same" else 5)
    monkeypatch.undo()


def test_auto_ignores_an_old_peak_when_it_corrects(monkeypatch):
    gib = 1 << 30
    ns, _ = _load()
    model, planner = _hybrid_planned(monkeypatch, ns, 7, 20, [int(19.9 * gib)], 2)
    assert _next_forward(model, planner) == 6
    monkeypatch.undo()


def test_auto_never_keeps_fewer_layers_than_one_size_for_all_did(monkeypatch):
    """The old plan charged every layer as the last: int((0.75 * headroom - margin) / last layer)."""
    import random

    rng, gib = random.Random(0), 1 << 30
    more = 0
    for case in range(60):
        costs = [rng.choice((1, 2, 4, 8)) for _ in range(rng.randint(2, 12))]
        costs.insert(1, costs[0])  # the first layer itself is not measured
        usable, retries = rng.uniform(1.5, 16), rng.choice((None, 0, 1, 2))
        ns, _ = _load()
        model, planner = _hybrid_planned(monkeypatch, ns, usable, 20, [0], retries, costs)
        headroom = usable * gib - (planner.sizing["step"] + planner.sizing["optimizer"])
        held = lambda n: sum(sorted(costs)[:n]) * gib / 8
        extra = sum(set(costs)) * gib / 8 - costs[-1] * gib / 8
        old = min(
            len(costs), max(0, int((0.75 * (headroom + extra) - gib) // (costs[-1] * gib / 8)))
        )
        while old and held(old) > headroom - gib:
            old -= 1
        assert len(planner.kept) >= old, (costs, usable, retries)
        assert held(len(planner.kept)) <= max(0, headroom - gib) + 1
        more += len(planner.kept) > old
        monkeypatch.undo()
    assert more > 10


def test_keep_max_gb_caps_what_the_layers_really_hold(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", "2.3")
    ns, _ = _load()
    peak = [1 << 30]
    model, planner = _hybrid_planned(monkeypatch, ns, 20, 24, peak, 2)
    assert len(planner.kept) == 4 and planner.held[4] == 2.25 * (1 << 30)
    peak[0] = 2 << 30
    assert _next_forward(model, planner) == 4
    monkeypatch.undo()


def test_auto_after_out_of_memory_recomputes_one_step_then_keeps_fewer(monkeypatch):
    gib = 1 << 30
    ns, _ = _load()
    model, planner = _hybrid_planned(monkeypatch, ns, 9, 20, [gib], 2)
    failed = len(planner.kept)
    assert failed == 8
    assert planner.checkpoint_all() and planner.kept == []
    model(torch.zeros(1, 16, 4))
    assert planner.kept == [] and planner.sizing is not None
    kept = _next_forward(model, planner)
    assert 0 < kept < failed and _next_forward(model, planner) == kept
    assert not planner.checkpoint_all()
    assert _next_forward(model, planner) == 0 and planner.sizing is None
    monkeypatch.undo()


def test_a_retried_step_fed_embeddings_can_set_the_new_peak(monkeypatch):
    gib = 1 << 30
    ns, _ = _load()
    peak = [gib]
    model, planner = _hybrid_planned(monkeypatch, ns, 9, 20, peak, 2)
    assert planner.checkpoint_all()
    model(torch.zeros(1, 16, 4))
    peak[0] = 20 * gib - gib // 2
    _next_forward(model, planner)
    monkeypatch.undo()


@pytest.mark.parametrize(
    "name, accumulation, distributed, level",
    [
        ("SFTTrainer", 1, False, 2),
        ("SFTTrainer", 4, False, 1),
        ("SFTTrainer", 1, True, 0),
        ("UnslothGRPOTrainer", 1, False, 0),
    ],
)
def test_the_trainer_says_how_safely_a_step_runs_again(
    monkeypatch, name, accumulation, distributed, level
):
    ns, _ = _load()
    monkeypatch.setattr(
        ns["_AutoCheckpointSkip"], "_single_process", staticmethod(lambda: not distributed)
    )
    trainer = type(name, (), {})()
    trainer.args = type("Args", (), {"gradient_accumulation_steps": accumulation})()
    if name.startswith("Unsloth"):
        ns["_MULTI_FORWARD_TRAINERS"] = ("GRPOTrainer",)
    assert ns["_oom_retry_covers"](trainer) == level


class _OomTrainer:
    error = "allocator"

    def __init__(
        self,
        model,
        where,
        always = False,
    ):
        self.model, self.where, self.always, self.steps = model, where, always, 0
        self.layer = model.model.layers[2]

    def _full(self, *_):
        if self.always or not all(_checkpointed(self.model)):
            raise full_card_errors()[self.error]

    def training_step(self, ids):
        self.steps += 1
        if self.where == "forward":
            handle = self.layer.register_forward_pre_hook(self._full)
        else:
            handle = self.layer.input_layernorm.weight.register_hook(self._full)
        try:
            loss = self.model(input_ids = ids, labels = ids).loss
            loss.backward()
        finally:
            handle.remove()
        return loss.detach()


def _oom_case(
    ns,
    where,
    name = "SFTTrainer",
    kept = 6,
    always = False,
):
    model = _model()
    planner = ns["_AutoCheckpointSkip"](model, model.model.layers, model.model.layers[-1])
    model._unsloth_auto_skip = planner
    planner._apply(kept)
    trainer = type(name, (_OomTrainer,), {})(model, where, always)
    return (
        model,
        planner,
        trainer,
        functools.partial(ns["_retry_step_on_oom"](type(trainer).training_step), trainer),
    )


def _reference_grads(ids, micro_batches = 1):
    model = _model()
    for _ in range(micro_batches):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
    return loss.detach(), {n: p.grad for n, p in model.named_parameters()}


@FULL_CARD
@pytest.mark.parametrize("where", ["forward", "backward"])
def test_oom_with_kept_layers_retries_the_step_once_with_every_layer_recomputed(
    monkeypatch, capsys, where, full_card
):
    monkeypatch.setattr(_OomTrainer, "error", full_card)
    import sys, types

    ns, found = _load()
    zoo_gc = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    zoo_gc.CURRENT_GC_INDEX, zoo_gc.BACKWARD_PASS = 3, False
    zoo_gc.FIRST_PASS, zoo_gc.LAST_GC_INDEX = False, 6
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo_gc)
    if "unsloth_zoo" in sys.modules:
        monkeypatch.setattr(
            sys.modules["unsloth_zoo"], "gradient_checkpointing", zoo_gc, raising = False
        )
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, where)
    loss = step(ids)
    assert trainer.steps == 2 and _checkpointed(model) == [True] * 6 and planner.kept == []
    assert capsys.readouterr().out.count("Unsloth: Out of memory") == 1
    _assert_same_step(
        (loss, {n: p.grad for n, p in model.named_parameters()}), _reference_grads(ids)
    )
    assert (zoo_gc.CURRENT_GC_INDEX, zoo_gc.BACKWARD_PASS) == (0, True)
    model.zero_grad(set_to_none = True)
    step(ids)
    assert trainer.steps == 3 and capsys.readouterr().out == ""


def _graphs(
    monkeypatch,
    held,
    replays = lambda tokens, room: True,
):
    import sys, types

    module = types.ModuleType("unsloth.models._block_compile")
    module.held, module.asked = [held], []
    module.graph_pool_bytes = lambda device = None: module.held[0]
    module.driver = [0]
    module.graph_driver_bytes = lambda device = None: module.driver[0]
    module.kept_layers_replay = lambda tokens, room = None: (
        module.asked.append((tokens, room)) or replays(tokens, room)
    )
    module.drop_graphs_after_oom = lambda: module.held.__setitem__(0, 0) or True
    module.training_pass_ended = lambda: None
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", module)
    return module


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_oom_gives_back_kept_layers_once_and_then_the_graph_pool(monkeypatch, where):
    ns, found = _load()
    pool = 5 << 30
    graphs = _graphs(monkeypatch, pool)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))

    def case(fails):
        graphs.held[0] = pool
        model, planner, trainer, step = _oom_case(ns, where)
        full, left = trainer._full, [fails]

        def _full(*args):
            if left[0]:
                left[0] -= 1
                raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

        trainer._full = _full
        loss = step(ids)
        assert trainer.steps == 1 + fails
        grads = {n: p.grad for n, p in model.named_parameters()}
        _assert_same_step((loss, grads), _reference_grads(ids))
        return model, planner, left, step

    model, planner, left, step = case(1)
    assert _checkpointed(model) == [True] * 6 and graphs.held == [pool]
    planner.oom_seen, left[0] = True, 1
    planner._apply(6)
    model.zero_grad()
    step(ids)
    assert graphs.held == [0] and _checkpointed(model) == [False] * 6
    model = case(2)[0]
    assert _checkpointed(model) == [True] * 6 and graphs.held == [0]


@pytest.mark.parametrize("where", ["forward", "backward"])
@pytest.mark.parametrize("plan", ["kept", "nothing kept", "no planner"])
@pytest.mark.parametrize("held", [False, True])
def test_oom_gives_the_graph_pool_back_whatever_the_plan_and_the_held_gradients(
    monkeypatch, where, plan, held
):
    ns, found = _load()
    graphs = _graphs(monkeypatch, 5 << 30)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(
        ns, where, kept = 6 if plan == "kept" else 0, always = True
    )
    if plan == "no planner":
        del model._unsloth_auto_skip
    given = []

    def drop():
        given.append(trainer.steps)
        graphs.held[0] = trainer.always = False
        return True

    graphs.drop_graphs_after_oom = drop
    if held:
        model(input_ids = ids, labels = ids).loss.backward()
        trainer.__dict__[ns["_OOM_SEEN"]] = True
    loss = step(ids)
    assert given == [trainer.steps - 1] == [2 if plan == "kept" else 1]
    _assert_same_step(
        (loss, {n: p.grad for n, p in model.named_parameters()}),
        _reference_grads(ids, 2 if held else 1),
    )


def test_layers_kept_beside_the_graph_pool_are_counted_without_its_memory(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    model = _FakeModel([gib // 2] * 8, memory, trainable = True)
    model.max_seq_length = 32
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    hidden = torch.zeros(1, 16, 4)
    model(hidden[:, :, 0])
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            for layer in model.model.layers:
                layer(hidden)
    model(hidden[:, :, 0])
    longer = next(n for n in range(17, 64) if planner.count_for(1, n) < 6)
    short, long = planner.count_for(1, 16), planner.count_for(1, longer)
    assert short == 8 and long == 5
    room = planner.pool_room()
    graphs = _graphs(monkeypatch, 2 * gib, lambda tokens, room: tokens <= 16)
    assert planner.count_for(1, 16) == 8 and graphs.asked[-1] == (16, room)
    assert planner.count_for(1, longer) < long
    counts = planner.count_for(1, 16), planner.count_for(1, longer)
    graphs.driver[0] = gib
    assert planner.pool_room() < room
    assert planner.count_for(1, 16) == 8 and planner.count_for(1, longer) < counts[1]
    graphs.held[0] = graphs.driver[0] = 0
    assert (planner.count_for(1, 16), planner.count_for(1, longer)) == (short, long)
    s = planner.sizing
    longest = planner._terms(*s["target"])[0] + s["optimizer"] + s["margin"]
    assert planner.held[-1] * room / 16 * planner.POOL_SHARE + longest == pytest.approx(s["usable"])


def _planned_beside_graphs(
    monkeypatch,
    usable,
    pool = 0,
    driver = 0,
):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = usable * gib)
    graphs = _graphs(monkeypatch, pool * gib, lambda tokens, room: False)
    graphs.driver[0] = driver * gib
    model = _FakeModel([gib // 2] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    hidden = torch.zeros(1, 16, 4)
    model(hidden[:, :, 0])
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            for layer in model.model.layers:
                layer(hidden)
    model(hidden[:, :, 0])
    return model, planner, graphs


def test_a_longest_batch_that_never_fits_leaves_the_pool_to_the_ones_that_come(monkeypatch):
    model, planner, graphs = _planned_beside_graphs(monkeypatch, 12)
    assert planner.pool_room() > 0
    planner.sizing["target"] = (1, 4096)  # max_seq_length of a vision notebook whose rows are short
    gib = 1 << 30
    assert planner._terms(1, 4096)[0] > planner.sizing["usable"]
    assert planner.pool_room() == 0
    planner.backward_seen = True
    model(torch.zeros(1, 16))
    assert planner.longest_seen == (1, 16)
    assert planner.pool_room() == float("inf")
    graphs.driver[0] = 11 * gib
    assert planner.pool_room() < 16


@pytest.mark.parametrize("why", ["out of memory", "too many lengths"])
def test_layers_are_kept_again_once_the_graphs_are_gone(monkeypatch, why):
    model, planner, graphs = _planned_beside_graphs(monkeypatch, 12)
    before = planner.count_for(1, 16)

    def step():
        planner.backward_seen = True
        model(torch.zeros(1, 16))
        return planner.last_forward[1]

    def gone():
        graphs.held[0] = graphs.driver[0] = 0
        return True

    graphs.held[0], graphs.driver[0] = 6 << 30, 1 << 30
    assert step() < before
    planner.checkpoint_all()  # the first failure: fewer layers
    assert step() == 0 and step() < before
    if why == "out of memory":
        trainer = type("SFTTrainer", (), {})()
        trainer.model, graphs.drop_graphs_after_oom = model, gone
        ns = planner.checkpoint_all.__func__.__globals__
        ns["_before_oom_retry"](trainer, ns["_step_state"](trainer), "graphs")
        assert step() == 0  # the failed step again
    else:
        gone()
    assert step() == planner.applied == before and not planner.oom_seen


def test_graphs_of_an_earlier_run_are_taken_off_the_plan_once(monkeypatch):
    planner = _planned_beside_graphs(monkeypatch, 14)[1]
    alone, beside = planner.count_for(1, 16), planner._count_beside(1, 16, 5 << 30)
    assert alone > beside > 0
    planner = _planned_beside_graphs(monkeypatch, 9, pool = 4, driver = 1)[1]
    assert planner.count_for(1, 16) == beside


@pytest.mark.parametrize("held", [0, 4])
@pytest.mark.parametrize("what", ["out of memory", "peak inside the margin"])
def test_a_full_card_drops_as_many_layers_beside_graphs_as_without(monkeypatch, held, what):
    model, planner, graphs = _planned_beside_graphs(monkeypatch, 14)
    gib, s = 1 << 30, planner.sizing
    graphs.held[0], graphs.driver[0] = held * gib, held * gib // 4
    kept = planner.count_for(1, 16)
    planner.last_forward = ((1, 16), kept)
    if what == "out of memory":
        planner.checkpoint_all()
    else:
        s["full"], s["corrected"], planner.peak_seen = None, True, 0
        total = 24 * gib
        peak = total - s["margin"] + gib // 4
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device = None: peak)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: total)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (0, total))
        planner._fit_to_peak()
    assert kept // 2 <= planner.count_for(1, 16) < kept


@pytest.mark.parametrize("writers", [0, 1])
def test_kept_layers_beside_one_that_always_recomputes_do_not_use_the_pool(monkeypatch, writers):
    """Gemma 3n's K/V writers stay checkpointed, so its kept layers run without graphs."""
    monkeypatch.setattr(
        _FakeLayer, "self_attn", property(lambda self: self.__dict__.get("attn")), raising = False
    )
    install = _FakeModel.__init__

    def _with_writers(self, *args, **kwargs):
        install(self, *args, **kwargs)
        for layer in list(self.model.layers)[:writers]:
            layer.__dict__["attn"] = type("Attention", (), {"store_full_length_kv": True})()

    monkeypatch.setattr(_FakeModel, "__init__", _with_writers)
    model, planner, graphs = _planned_beside_graphs(monkeypatch, 12)
    graphs.kept_layers_replay = lambda tokens, room = None: True
    alone = planner.count_for(1, 16)
    assert alone == planner.sizing["eligible"] == 8 - writers
    graphs.held[0] = 5 << 30
    assert (planner.count_for(1, 16) == alone) is not bool(writers)


def test_graph_memory_of_the_driver_is_not_another_process(monkeypatch):
    model, planner, graphs = _planned_beside_graphs(monkeypatch, 14)
    gib, used = 1 << 30, [0]
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device = None: (24 * gib - used[0], 24 * gib)
    )
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.0)
    planner.foreign = 0
    graphs.driver[0] = used[0] = 3 * gib
    planner.forwards += 1
    optimizer.step()
    assert planner.sizing is not None
    used[0] += 3 * gib
    planner.forwards += 1
    optimizer.step()
    assert planner.sizing is None


def test_the_pool_is_unlimited_where_it_can_hold_the_longest_batch(monkeypatch):
    planner = _planned_beside_graphs(monkeypatch, 14)[1]
    s = planner.sizing
    fixed = planner._terms(*s["target"])[0] + s["optimizer"] + s["margin"]
    enough = fixed + planner.POOL_SHARE * planner.held[-1]
    s["usable"] = enough + 1
    assert planner.pool_room() == float("inf")
    s["usable"] = enough - (1 << 20)
    assert 15 < planner.pool_room() < 16


def test_oom_retry_with_accumulated_gradients_never_adds_a_micro_batch_twice():
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "forward")
    model(input_ids = ids, labels = ids).loss.backward()
    loss = step(ids)
    assert trainer.steps == 2
    grads = {n: p.grad for n, p in model.named_parameters()}
    _assert_same_step((loss, grads), _reference_grads(ids, 2))
    # A backward that already added to held gradients cannot be undone.
    model, planner, trainer, step = _oom_case(ns, "backward")
    model(input_ids = ids, labels = ids).loss.backward()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == 1


class _Swap:
    def __init__(self, copied = 3):
        self.calls, self._host_promoted = [], list(range(copied))
        self._unsloth_host_promoted_now, self._unsloth_host_promotion_keep = True, 1 << 30
        self._unsloth_measured_promotion = {"done": True, "after": 2, "seen": 8, "tokens": 64}

    def promote_host_to_vram(self, budgets):
        raise AssertionError("not inside a retry")

    def reset(self):
        self.calls.append("reset")

    def demote_host_promotions(self):
        moved = len(self.__dict__.pop("_host_promoted", []))
        self.calls.append(moved)
        return moved, moved << 28


def _longer_batch(ns, where, swap, **case):
    import types

    model, planner, trainer, step = _oom_case(ns, where, kept = 0, **case)
    del model._unsloth_auto_skip
    model._unsloth_block_swap = swap
    trainer.state = types.SimpleNamespace(global_step = 8)

    def full(*_):
        if swap is not None and swap.__dict__.get("_host_promoted"):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    trainer._full = full
    return model, trainer, step


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_a_longer_batch_sends_the_copied_layers_back_to_ram_and_runs_again(capsys, where):
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    swap = _Swap()
    model, trainer, step = _longer_batch(ns, where, swap)
    loss = step(ids)
    assert trainer.steps == 2 and swap.calls == ["reset", 3]
    _assert_same_step(
        (loss, {n: p.grad for n, p in model.named_parameters()}), _reference_grads(ids)
    )
    out = capsys.readouterr().out
    assert "3 host RAM layers (0.75 GiB)" in out and "as many as still fit" in out
    plan = swap._unsloth_measured_promotion
    assert not swap._unsloth_host_promoted_now and not hasattr(swap, "_unsloth_host_promotion_keep")
    assert (plan["done"], plan["after"], plan["oom_seen"]) == (False, 9, True)
    plan["done"], swap._host_promoted = True, [0]
    trainer.state.global_step = 20
    model.zero_grad(set_to_none = True)
    step(ids)
    assert trainer.steps == 4 and swap.calls == ["reset", 3, "reset", 1]
    assert plan["done"] and "where they stay" in capsys.readouterr().out


def _accumulates(
    ns,
    where,
    fails_at,
    micro_batches = 3,
    copied = 3,
    dropout = 0.0,
    needs = None,
):
    import types

    swap = _Swap(copied)
    model, trainer, step = _longer_batch(ns, where, swap)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = micro_batches)
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = dropout
    ran, inner = [], trainer._full

    def full(*a):
        if needs is not None:
            if ran[-1] == int(batches[fails_at][0, 0]) and needs(swap):
                raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        elif len(ran) == fails_at + 1:
            inner(*a)

    trainer._full, trainer._metrics = full, {"train": {"loss": []}}

    def training_step(self, ids):
        ran.append(int(ids[0, 0]))
        self._metrics["train"]["loss"].append(ran[-1])
        return type(self).training_step(self, ids)

    run = ns["_retry_step_on_oom"](training_step)
    batches = [
        torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(i))
        for i in range(micro_batches)
    ]
    torch.manual_seed(5)
    losses = [run(trainer, ids) for ids in batches]
    grads = {n: p.grad for n, p in model.named_parameters()}
    return swap, trainer, ran, [int(b[0, 0]) for b in batches], losses, grads


@pytest.mark.parametrize("fails_at", [1, 2])
@pytest.mark.parametrize("where", ["forward", "backward"])
def test_a_later_micro_batch_runs_the_whole_accumulation_step_again(capsys, where, fails_at):
    ns, found = _load()
    swap, trainer, ran, ids, losses, grads = _accumulates(ns, where, fails_at, dropout = 0.5)
    assert ran == ids[: fails_at + 1] * 2 + ids[fails_at + 1 :] and swap.calls == ["reset", 3]
    assert trainer._metrics["train"]["loss"] == ids
    assert "from its first micro-batch" in capsys.readouterr().out
    assert "_unsloth_earlier_micro_batches" not in trainer.__dict__
    _, _, ran, _, expected, reference = _accumulates(ns, where, 9, copied = 0, dropout = 0.5)
    assert ran == ids
    torch.testing.assert_close(losses, expected)
    _assert_same_step((losses[-1], grads), (expected[-1], reference))


@pytest.mark.parametrize("fails_at", [0, 1, 2])
@pytest.mark.parametrize("where", ["forward", "backward"])
def test_graph_pool_and_copied_layers_can_both_be_in_the_way(monkeypatch, where, fails_at):
    ns, found = _load()
    graphs, passes = _graphs(monkeypatch, 1 << 30), []
    graphs.training_pass_ended = lambda: passes.append(1)
    needs = lambda swap: graphs.held[0] or swap.__dict__.get("_host_promoted")
    swap, trainer, ran, ids, losses, grads = _accumulates(ns, where, fails_at, needs = needs)
    assert graphs.held == [0] and swap.calls == ["reset", 3]
    assert len(passes) == len(ran) - 2
    _, _, _, _, expected, reference = _accumulates(ns, where, 9, copied = 0)
    torch.testing.assert_close(losses, expected)
    _assert_same_step((losses[-1], grads), (expected[-1], reference))


def _two_failures(monkeypatch, body = lambda trainer, i: None):
    import types

    ns, found = _load()
    graphs, swap = _graphs(monkeypatch, 1 << 30), _Swap()
    model, trainer, step = _longer_batch(ns, "backward", swap)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = 3)
    ran, trainer._metrics = [], {"train": {"loss": []}}

    def full(*_):
        if graphs.held[0] or ran[-1] == 1 and swap.__dict__.get("_host_promoted"):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    def training_step(self, i, ids):
        ran.append(i)
        self._metrics["train"]["loss"].append(i)
        body(self, i)
        return type(self).training_step(self, ids)

    trainer._full, run = full, ns["_retry_step_on_oom"](training_step)
    for i in range(3):
        run(trainer, i, torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(i)))
    return graphs, model, trainer, ran


def test_the_state_of_the_first_micro_batch_outlives_its_own_retry(monkeypatch):
    _, _, trainer, ran = _two_failures(monkeypatch)
    assert ran == [0, 0, 1, 0, 1, 2]
    assert trainer._metrics["train"]["loss"] == [0, 1, 2]


def test_a_second_failure_of_the_whole_step_adds_no_micro_batch_twice(monkeypatch):
    import sys, types

    pack = types.ModuleType("unsloth.models.varlen_pack")
    pack.ADDS_TO_GRADS, pack.HELD_GRADS, pack.TOGETHER = "_adds", "_held", "_together"
    pack.step_starts = lambda trainer: None

    def restore_held_grads(trainer, marks):
        if trainer.__dict__.pop("_held", None) is None:
            return marks
        return {id(p): (p.grad, p.grad._version) for p in trainer.model.parameters()}

    pack.restore_held_grads = restore_held_grads
    monkeypatch.setitem(sys.modules, "unsloth.models.varlen_pack", pack)
    tries = []

    def body(trainer, i):
        tries.append(i)
        if tries == [0, 0, 1, 0, 1]:
            if trainer.__dict__["_adds"]:
                trainer.__dict__["_held"] = True
            sys.modules["unsloth.models._block_compile"].held[0] = 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    _, model, _, ran = _two_failures(monkeypatch, body)
    assert ran == [0, 0, 1, 0, 1, 0, 1, 2]
    other = _model()
    for i in range(3):
        ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(i))
        other(input_ids = ids, labels = ids).loss.backward()
    for (name, p), q in zip(model.named_parameters(), other.parameters()):
        assert torch.equal(p.grad, q.grad), name


def test_kept_layers_are_still_planned_after_the_copied_layers_left():
    ns, found = _load()
    swap, gib = _Swap(), 1 << 30
    model, trainer, step = _longer_batch(ns, "forward", swap)
    planner = ns["_AutoCheckpointSkip"](model, model.model.layers, model.model.layers[-1])
    model._unsloth_auto_skip = planner
    planner.sizing = dict(
        usable = 8 * gib, optimizer = 0, margin = gib, step = gib, persistent = 0, rows = 16, batch = 2,
        exponent = 1, eligible = 6, mixed = False, target = (2, 64), cap = None,
    )  # fmt: skip
    planner.layer_bytes = planner.usual = gib
    planner.extra, planner.held = 0, [i * gib for i in range(7)]
    planner._apply(0)
    planner.backward_seen = True
    model.register_forward_pre_hook(planner._resize_pre_hook, with_kwargs = True)
    step(torch.randint(0, 128, (2, 16)))
    assert swap.calls == ["reset", 3]
    assert planner.sizing is not None and planner.dynamic


def test_a_first_step_that_fails_still_waits_for_the_optimizer_state():
    ns, found = _load()
    swap = _Swap()
    model, trainer, step = _longer_batch(ns, "forward", swap)
    trainer.state.global_step = 0
    plan = swap._unsloth_measured_promotion = {"tokens": 64, "seen": 0, "after": 2}
    step(torch.randint(0, 128, (2, 16)))
    assert (plan["done"], plan["after"]) == (False, 2)


def test_steps_with_enough_memory_change_nothing(monkeypatch):
    ns, found = _load()
    for name in ("_copied_layers_after_oom", "_copied_layers_to_ram", "_before_oom_retry"):
        monkeypatch.setitem(ns, name, lambda *_, name = name: pytest.fail(name))
    before = dict(_Swap()._unsloth_measured_promotion)
    swap, trainer, ran, ids, _, _ = _accumulates(ns, "forward", 9)
    assert ran == ids and swap.calls == [] and swap._unsloth_measured_promotion == before
    assert swap._host_promoted == [0, 1, 2] and swap._unsloth_host_promotion_keep == 1 << 30
    assert "_unsloth_earlier_micro_batches" not in trainer.__dict__


@pytest.mark.parametrize("case", ["no copies", "GRPOTrainer", "joined", "still full"])
def test_copied_layers_stay_where_a_second_try_cannot_help(monkeypatch, case):
    import sys, types

    ns, found = _load()
    joined = types.ModuleType("unsloth.models._merged_accumulation")
    joined.runs_joined = lambda trainer: case == "joined"
    monkeypatch.setitem(sys.modules, "unsloth.models._merged_accumulation", joined)
    swap = _Swap(copied = 0 if case == "no copies" else 3)
    name = case if case == "GRPOTrainer" else "SFTTrainer"
    model, trainer, step = _longer_batch(ns, "forward", swap, name = name)
    if case in ("no copies", "still full"):

        def full(*_):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

        trainer._full = full
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(torch.randint(0, 128, (2, 16)))
    assert trainer.steps == (2 if case == "still full" else 1)
    assert swap.calls == (["reset", 3] if case == "still full" else [])


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_oom_retry_leaves_no_trace_of_the_failed_attempt(where):
    from collections import defaultdict

    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))

    def run(fails):
        model, planner, trainer, step = _oom_case(ns, where)
        for layer in model.model.layers:
            layer.self_attn.attention_dropout = 0.5
        norm = model.model.embed_tokens.norm = torch.nn.BatchNorm1d(64)
        model.model.embed_tokens.register_forward_hook(
            lambda module, args, out: norm(out.flatten(0, 1)).view_as(out)
        )
        trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        trainer._stored_metrics = defaultdict(lambda: defaultdict(list))
        trainer._metrics["train"]["entropy"].append(0.5)
        trainer._total_train_tokens = 100

        def training_step(self, ids):
            self._total_train_tokens += ids.numel()
            self._metrics["train"]["num_tokens"] = [self._total_train_tokens]
            self._metrics["train"]["entropy"].append(0.7)
            self._stored_metrics["train"]["rewards/chosen"].append(0.9)
            self.model.train()
            return type(self).training_step(self, ids)

        if not fails:
            trainer._full = lambda *_: None
        model.eval()
        torch.manual_seed(7)
        loss = ns["_retry_step_on_oom"](training_step)(trainer, ids)
        assert trainer.steps == (2 if fails else 1)
        grads = {n: p.grad for n, p in model.named_parameters()}
        metrics = (trainer._metrics, trainer._stored_metrics, trainer._total_train_tokens)
        return (loss, grads), metrics, torch.get_rng_state(), norm.state_dict()

    (got, logged, after, stats), (want, wanted, end, once) = run(True), run(False)
    _assert_same_step(got, want)
    assert logged == wanted and logged[2] == 100 + ids.numel()
    assert torch.equal(after, end)
    assert stats["num_batches_tracked"] == 1 and all(torch.equal(stats[k], once[k]) for k in once)


@pytest.mark.parametrize(
    "case, steps", [("none_kept", 1), ("grpo", 1), ("no_planner", 1), ("does_not_help", 2)]
)
def test_oom_that_a_retry_cannot_help_is_raised(case, steps):
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(
        ns,
        "forward",
        name = "GRPOTrainer" if case == "grpo" else "SFTTrainer",
        kept = 0 if case == "none_kept" else 6,
        always = True,
    )
    if case == "no_planner":
        del model._unsloth_auto_skip
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == steps


@pytest.mark.parametrize("case", ["adamw_torch", "galore_adamw_layerwise", "lomo", "in_backward"])
def test_oom_is_raised_when_the_backward_already_updated_weights(case):
    import types

    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "backward")
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = 1, optim = case)
    if case == "in_backward":
        trainer._unsloth_updates_in_backward = True  # optimizers/auto_fit.py
    if case == "adamw_torch":
        step(ids)
        assert trainer.steps == 2 and planner.retries == planner.RETRY_ALWAYS
        return
    updates = dict.fromkeys(model.parameters(), 0)

    def update(p):
        updates[p] += 1
        p.grad = None

    for p in updates:
        p.register_post_accumulate_grad_hook(update)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == 1 and planner.retries == planner.RETRY_NO
    assert max(updates.values()) == 1


def test_oom_inside_a_layer_major_window_reaches_the_window(monkeypatch):
    import sys, types

    ns, found = _load()
    window = types.ModuleType("unsloth.models._layer_major_ga")
    window._TLS = types.SimpleNamespace(passthrough = True)
    monkeypatch.setitem(sys.modules, "unsloth.models._layer_major_ga", window)
    cache = _with_cache(monkeypatch, held = 3)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "forward")
    trainer.state = types.SimpleNamespace(global_step = 0)
    others = {p: torch.ones_like(p) for p in model.parameters()}
    for p, grad in others.items():
        p.grad = grad
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == 1 and cache.held == 3 and len(planner.kept) == 6
    assert all(p.grad is grad for p, grad in others.items())


def test_oom_retry_recounts_the_offloaded_layers_without_a_plan(monkeypatch):
    import sys, types

    ns, found = _load()
    zoo_gc = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    zoo_gc.CURRENT_GC_INDEX, zoo_gc.BACKWARD_PASS = 3, False
    zoo_gc.FIRST_PASS, zoo_gc.LAST_GC_INDEX = True, 3
    package = types.ModuleType("unsloth_zoo")
    package.gradient_checkpointing = zoo_gc
    monkeypatch.setitem(sys.modules, "unsloth_zoo", package)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo_gc)
    cache = _with_cache(monkeypatch, held = 3)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "forward", kept = 0)

    def full(*_):
        if cache.held:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    trainer._full, trainer.state = full, types.SimpleNamespace(global_step = 0)
    step(ids)
    assert trainer.steps == 2
    assert (zoo_gc.CURRENT_GC_INDEX, zoo_gc.LAST_GC_INDEX, zoo_gc.FIRST_PASS) == (0, 0, True)


def test_oom_in_the_first_step_gives_the_measured_layers_back():
    ns, found = _load()
    model, planner, trainer, step = _oom_case(ns, "forward", kept = 0)
    planner.kept, planner.non_reentrant = None, True
    planner._uncheck_probes(after = 0)
    assert not all(_checkpointed(model))
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    step(ids)
    assert trainer.steps == 2 and _checkpointed(model) == [True] * 6
    assert not hasattr(model, "_unsloth_auto_skip")


class _DequantCache:
    def __init__(self, held):
        import collections
        self.held, self.STATS, self._DISABLED = held, collections.Counter(), False

    def cached_count(self):
        return self.held

    def clear_dequant_cache(
        self,
        oom = False,
        release = False,
    ):
        self.held = 0
        self.STATS["oom_clears"] += oom


def _with_cache(monkeypatch, held):
    import sys

    cache = _DequantCache(held)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.dequant_cache", cache)
    return cache


def test_the_real_dequant_cache_has_what_the_retry_uses():
    names = {
        n.name if isinstance(n, ast.FunctionDef) else t.id
        for n in ast.parse(open(DEQUANT_CACHE, encoding = "utf-8").read()).body
        if isinstance(n, (ast.FunctionDef, ast.Assign))
        for t in (n.targets if isinstance(n, ast.Assign) else [n])
        if isinstance(n, ast.FunctionDef) or isinstance(t, ast.Name)
    }
    assert {"cached_count", "clear_dequant_cache", "STATS", "_DISABLED"} <= names


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_oom_retry_empties_the_dequant_cache_before_the_second_try(monkeypatch, where):
    ns, found = _load()
    cache = _with_cache(monkeypatch, held = 3)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, where)
    held = []
    trainer._full = lambda *_: (held.append(cache.held), _OomTrainer._full(trainer)) and None
    step(ids)
    assert trainer.steps == 2 and held[0] == 3 and set(held[1:]) == {0} and planner.kept == []
    assert not cache._DISABLED


@pytest.mark.parametrize("planner_left", ["none", "nothing_kept"])
def test_oom_retries_without_kept_layers_when_the_dequant_cache_holds_weights(
    monkeypatch, capsys, planner_left
):
    ns, found = _load()
    cache = _with_cache(monkeypatch, held = 3)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "backward", kept = 0)
    if planner_left == "none":
        del model._unsloth_auto_skip

    def full(*_):
        if cache.held:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    trainer._full, trainer.state = full, type("State", (), {"global_step": 0})()
    loss = step(ids)
    assert trainer.steps == 2 and capsys.readouterr().out.count("decoded 4-bit weights") == 1
    _assert_same_step(
        (loss, {n: p.grad for n, p in model.named_parameters()}), _reference_grads(ids)
    )
    assert not cache._DISABLED
    # No retry once a backward may have changed the first micro-batch's gradients.
    cache.held = 3
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == 3
    model.zero_grad(set_to_none = True)
    trainer.state.global_step = 1
    step(ids)
    assert trainer.steps == 5 and cache._DISABLED
    trainer._full, trainer.state.global_step = _OomTrainer._full.__get__(trainer), 2
    trainer.always = True
    with pytest.raises(torch.cuda.OutOfMemoryError):
        step(ids)
    assert trainer.steps == 6


def test_a_step_that_starts_without_gradients_costs_no_gradient_list(monkeypatch):
    ns, found = _load()
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    model, planner, trainer, step = _oom_case(ns, "forward")
    trainer._full = lambda *_: None
    trainer.state = type("State", (), {"global_step": 0})()
    marks = []
    real = planner.grad_marks
    planner.grad_marks = lambda: marks.append(1) or real()
    monkeypatch.setitem(
        ns, "_give_back_after_oom", lambda *_: pytest.fail("looked for memory without an OOM")
    )
    for trainer.state.global_step in range(3):
        step(ids)
        model.zero_grad(set_to_none = True)
    assert marks == [] and trainer.steps == 3
    step(ids)
    assert marks == [1]


def test_every_trainer_gets_the_oom_retry():
    source = open(UTILS, encoding = "utf-8").read()
    retry = source.index("Trainer.training_step = _retry_step_on_oom(Trainer.training_step)")
    assert retry < source.index("Trainer.training_step = _unsloth_training_step_settling_int8_auto")


def _plan_with_inputs(
    monkeypatch,
    where,
    input_bytes,
    layers = 8,
):
    import sys, types

    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 20 * gib)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    zoo_gc = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    zoo_gc.OFFLOAD_GENERATION, zoo_gc.OFFLOAD_SLOT_META = (
        3,
        [(2, 0, 0, 7 * gib, None, None)],
    )
    if where == "unrecorded":
        # None, not delitem: a re-import rebinds the package attribute, which undo() does not restore.
        monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", None)
    else:
        monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo_gc)
    model = _FakeModel([gib] * layers, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    hidden = torch.zeros(1, 16, 4)
    model(hidden)
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            if where == "resident":
                memory["allocated"] += input_bytes
            else:
                zoo_gc.OFFLOAD_SLOT_META.append(
                    (3, 0, index, input_bytes, (1, 16, 4), torch.bfloat16)
                )
            layer(hidden)
    for layer in reversed(model.model.layers):
        layer(hidden)
    model(hidden)
    return planner


def _zoo_gc_modules():
    import sys
    package = sys.modules.get("unsloth_zoo")
    return (
        sys.modules.get("unsloth_zoo.gradient_checkpointing"),
        getattr(package, "gradient_checkpointing", None),
    )


def test_auto_budgets_offloaded_checkpoint_inputs_as_resident(monkeypatch):
    zoo_gc_before = _zoo_gc_modules()
    half = 1 << 29
    resident = len(_plan_with_inputs(monkeypatch, "resident", half).kept)
    monkeypatch.undo()
    offloaded = len(_plan_with_inputs(monkeypatch, "offloaded", half).kept)
    monkeypatch.undo()
    unrecorded = len(_plan_with_inputs(monkeypatch, "unrecorded", half).kept)
    monkeypatch.undo()
    assert all(a is b for a, b in zip(_zoo_gc_modules(), zoo_gc_before))
    # (20 GB usable - 8 GB recomputed - 4 GB inputs) * 0.75 - 1 = 5 layers of 1 GB.
    assert resident == offloaded == 5
    assert unrecorded == 8


def _fake_looped_step(monkeypatch, model, rows, order):
    hidden = torch.zeros(1, rows, 4)
    layers = model.model.layers
    model(hidden)
    with torch.no_grad():
        for i in order:
            layers[i](hidden)
    with monkeypatch.context() as m:
        m.setattr(torch._C, "_current_graph_task_id", lambda: 0)
        for i in reversed(order):
            layers[i](hidden)


@pytest.mark.parametrize(
    "looped, usable_gib, cap_gb, kept, note, repeat",
    [
        # No cap: the looped layers' 6 GB fits 7 GB free minus margin, so the call-blind plan stays.
        (
            True,
            14,
            None,
            [0, 1, 2, 3, 4, 5],
            "est. 6.0 GB held with looped layers counted per call; fits free VRAM",
            1,
        ),
        (
            True,
            12,
            None,
            [0, 1, 2, 3, 5],
            "est. 4.5 GB held with looped layers counted per call; fits free VRAM",
            1,
        ),
        (False, 14, None, [0, 1, 2, 3, 4, 5], None, 1),
        (False, 12, None, [0, 1, 2, 3, 4, 5], None, 1),
        (
            True,
            14,
            "3",
            [1, 3, 5],
            "est. 2.5 GB held with looped layers counted per call; within the cap",
            1,
        ),
        (False, 14, "3", [0, 1, 2, 3, 4, 5], None, 1),
        # Two forwards before planning call every layer twice, which is not a loop.
        (False, 14, "3", [0, 1, 2, 3, 4, 5], None, 2),
        (
            True,
            20,
            "3",
            [1, 3, 5],
            "est. 2.5 GB held with looped layers counted per call; within the cap",
            2,
        ),
    ],
)
def test_auto_counts_every_call_of_a_looped_layer(
    monkeypatch, capsys, looped, usable_gib, cap_gb, kept, note, repeat
):
    ns, found = _load()
    gib = 1 << 30
    if cap_gb is None:
        monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", cap_gb)
    memory = _fake_cuda(monkeypatch, ns, usable = usable_gib * gib)
    _fake_card(monkeypatch, 16 * gib, [0])
    layer = gib // 2
    model = _FakeModel([layer] * 6, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    order = ([0, 1] + [2, 3, 4] * 3 + [5] if looped else list(range(6))) * repeat
    _fake_looped_step(monkeypatch, model, 16, order)
    model(torch.zeros(1, 16, 4))
    assert planner.kept == kept
    calls = {i: order.count(i) for i in range(6)}
    held = sum(calls[i] for i in planner.kept) * layer / repeat
    out = capsys.readouterr().out
    assert (note in out) if note else ("counted per call" not in out), out
    if cap_gb is not None and looped:
        assert held <= float(cap_gb) * gib
        assert planner.calls == calls
    monkeypatch.undo()


@pytest.mark.parametrize(
    "model_type, attn, triton, exponent",
    [
        (None, "sdpa", True, 1),
        (None, "flash_attention_2", True, 1),
        (None, "eager", True, 2),
        ("gpt_oss", "eager", True, 1),
        ("gpt_oss", "eager", False, 2),
    ],
)
def test_auto_scales_eager_attention_quadratically(monkeypatch, model_type, attn, triton, exponent):
    monkeypatch.delenv("UNSLOTH_ENABLE_FLEX_ATTENTION", raising = False)
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "0" if triton else "1")
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    model = _FakeModel([gib // 16] * 8, memory, attn = attn)
    model.config.model_type = model_type
    model.max_seq_length = 64
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    scale = 4**exponent
    step = 8 * (gib // 16)
    budget = (12 * gib - step * scale) * 0.75 - gib
    assert len(planner.kept) == min(8, int(budget // (gib // 16 * scale)))

    assert len(planner.kept) == (8 if exponent == 1 else 2)
    monkeypatch.undo()


def test_auto_planner_does_not_keep_an_unplanned_model_alive(monkeypatch):
    import gc, weakref
    from torch.optim import optimizer as torch_optimizer

    ns, found = _load()
    global_hooks = dict(getattr(torch_optimizer, "_global_optimizer_pre_hooks", {}))
    memory = _fake_cuda(monkeypatch, ns, usable = 1 << 30)
    model = _FakeModel([1] * 4, memory)
    ns["skip_checkpointing"](model, "auto")
    assert model._unsloth_auto_skip is not None
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None, "the global optimizer hook kept the model alive"
    assert dict(getattr(torch_optimizer, "_global_optimizer_pre_hooks", {})) == global_hooks
    monkeypatch.undo()


@pytest.mark.parametrize("path", ["llama.py", "vision.py"])
def test_full_finetuning_early_return_applies_checkpoint_skip(path):
    src = open(os.path.join(HERE, "unsloth", "models", path), encoding = "utf-8").read()
    mod = ast.parse(src)
    fn = next(
        f
        for cls in mod.body
        if isinstance(cls, ast.ClassDef)
        for f in cls.body
        if isinstance(f, ast.FunctionDef) and f.name == "get_peft_model"
    )
    branches = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        and any(
            token in ast.get_source_segment(src, node.test)
            for token in ("UNSLOTH_ENABLE_FULL_FINETUNING", "_is_full_finetuning")
        )
        and isinstance(node.body[-1], ast.Return)
    ]
    assert branches, f"full finetuning early return not found in {path}"
    for branch in branches:
        calls = [
            c
            for stmt in branch.body
            for c in ast.walk(stmt)
            if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "skip_checkpointing"
        ]
        assert calls and any(
            getattr(a, "id", None) == "checkpoint_skip_layers" for c in calls for a in c.args
        ), f"{path}: full finetuning returns before checkpoint_skip_layers is applied"


def test_auto_sizes_for_the_trainer_batch_not_the_first_one(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    trainer = type("SFTTrainer", (), {})()
    trainer.model = model
    trainer.args = type("Args", (), {"per_device_train_batch_size": 4, "max_length": None})()
    ns["_size_auto_checkpoint_skip_for_trainer"](trainer)
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))

    assert planner.target_batch == 4
    assert len(planner.kept) == 2
    monkeypatch.undo()


def test_auto_ignores_gradients_on_another_gpu(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 5 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    model.max_seq_length = 64
    # "meta" stands in for cuda:1.
    model.tower = torch.nn.Parameter(torch.empty(gib // 8, device = "meta"))
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model.tower.grad = torch.empty(gib // 8, device = "meta")
    model(torch.zeros(1, 16, 4))

    assert len(planner.kept) == 5
    monkeypatch.undo()


def test_auto_still_plans_when_the_probe_layer_moves_to_host(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self.device.type != "meta"))
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip

    model.model.layers[-1].to("meta")
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.kept is not None and len(planner.kept) > 0
    monkeypatch.undo()


def test_auto_never_scales_below_the_measured_length(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 64)
    model(torch.zeros(1, 64, 4))

    assert len(planner.kept) == 2
    monkeypatch.undo()


def _trainable_head(model, numel):
    # Expanded: numel elements of bookkeeping without allocating them.
    model.head = torch.nn.Parameter(torch.zeros(1).expand(numel))
    return model.head


@pytest.mark.parametrize("accumulating", [True, False])
def test_auto_counts_resident_accumulated_grads_once(monkeypatch, accumulating):
    ns, found = _load()
    gib = 1 << 30
    numel = gib // 8
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib - (gib // 2 if accumulating else 0))
    model = _FakeModel([gib // 16] * 8, memory)
    head = _trainable_head(model, numel)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    head.grad = torch.zeros(1).expand(numel)
    memory["allocated"] += gib // 2
    if not accumulating:
        planner._optimizer_pre_hook(torch.optim.SGD([head], lr = 0.1), (), {})
        head.grad = None
        memory["allocated"] -= gib // 2
    model(torch.zeros(1, 16, 4))

    assert len(planner.kept) == 2
    monkeypatch.undo()


def test_auto_reserves_the_foreach_optimizer_workspace(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    numel = gib // 8
    memory = _fake_cuda(monkeypatch, ns, usable = 3 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    head = _trainable_head(model, numel)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    head.grad = torch.zeros(1).expand(numel)
    memory["allocated"] += gib // 2
    optimizer = torch.optim.AdamW([head])
    planner._optimizer_pre_hook(optimizer, (), {})
    optimizer.state[head] = {"step": torch.tensor(1.0)}
    head.grad = None
    memory["allocated"] -= gib // 2
    model(torch.zeros(1, 16, 4))

    assert len(planner.kept) == 2
    monkeypatch.undo()


def test_explicit_value_removes_an_earlier_auto_planner(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "0")
    ns["skip_checkpointing"](model, 0)
    assert not hasattr(model, "_unsloth_auto_skip") and planner.handles == []
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.kept is None
    monkeypatch.undo()


def test_auto_reserves_pending_state_only_on_the_planned_card(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 3 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    # "meta" stands in for cuda:1, where the tower's AdamW state lives.
    model.tower = torch.nn.Parameter(torch.empty(gib, device = "meta"))
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))

    assert len(planner.kept) == 8
    monkeypatch.undo()


def test_counts_apply_only_to_checkpointable_layers():
    ns, found = _load()
    model = _FakeModel([1] * 6, {"allocated": 0})
    for i in (1, 3, 5):
        model.model.layers[i] = torch.nn.Linear(4, 4)
    assert ns["skip_checkpointing"](model, 3) == [0, 2, 4]


@pytest.mark.skipif(not has_real_cuda(), reason = "the auto planner sizes CUDA memory")
@pytest.mark.parametrize("mode", ["fullgraph", "dynamic"])
def test_auto_planner_stays_out_of_compiled_regions(mode, monkeypatch):
    from torch._dynamo.utils import counters
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

    # torch.compile refuses the Transformers >= 5.25 wrapper.
    forward = Qwen3Attention.forward
    if forward.__globals__["__name__"].startswith("kernels."):
        monkeypatch.setattr(Qwen3Attention, "forward", forward.__wrapped__)

    class Wrapped(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.config = base.config
            self.max_seq_length = base.max_seq_length

        def forward(self, input_ids):
            hidden = self.base.model(input_ids = input_ids, use_cache = False).last_hidden_state
            return self.base.lm_head(hidden).float().logsumexp(-1).mean()

    ns, _ = _load()
    base = _model(layers = 4, device = "cuda")
    model = Wrapped(base)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(
        model,
        backend = "aot_eager",
        fullgraph = mode == "fullgraph",
        dynamic = True if mode == "dynamic" else None,
    )
    try:
        for seq in (8, 12, 16) if mode == "dynamic" else (8, 8, 8):
            ids = torch.randint(0, 128, (2, seq), device = "cuda")
            if mode == "dynamic":
                torch._dynamo.mark_dynamic(ids, 1)
            compiled(ids).backward()
            model.zero_grad(set_to_none = True)
        assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
        assert planner.started is None and planner.kept is None
        assert _checkpointed(base) == [True] * 4
    finally:
        planner.remove()
        torch._dynamo.reset()


def test_unset_env_plans_auto_by_default_quietly(monkeypatch, capsys):
    ns, found = _load()
    assert "_default_checkpoint_skip_allowed" in found, "no default for checkpoint_skip_layers"
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: True
    model = _FakeModel([gib // 16] * 8, memory)
    assert ns["skip_checkpointing"](model, 0) == []
    planner = model._unsloth_auto_skip
    assert planner.quiet
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 8
    out = capsys.readouterr().out
    assert (
        'checkpoint_skip_layers = "auto" keeps' not in out and "UNSLOTH_GC_KEEP_LAYERS = 0" in out
    ), out
    monkeypatch.undo()


def test_unset_env_stays_off_where_the_default_does_not_apply(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: False
    model = _FakeModel([gib // 16] * 8, memory)
    assert ns["skip_checkpointing"](model, 0) == []
    assert not hasattr(model, "_unsloth_auto_skip")
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: True
    model._unsloth_block_swap = type("Swap", (), {"indices": [0]})()
    assert ns["skip_checkpointing"](model, 0) == []
    assert not hasattr(model, "_unsloth_auto_skip")
    monkeypatch.undo()


@pytest.mark.parametrize(
    "case", ["clean", "world", "local_world", "vllm_imported", "vllm_engine", "standby", "no_cuda"]
)
def test_default_applies_to_one_process_on_one_cuda_gpu_without_vllm(monkeypatch, case):
    ns, found = _load()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: case != "no_cuda")
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "UNSLOTH_VLLM_STANDBY"):
        monkeypatch.delenv(key, raising = False)
    _vllm_case(monkeypatch, case)
    if case == "world":
        monkeypatch.setenv("WORLD_SIZE", "2")
    if case == "local_world":
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    if case == "standby":
        monkeypatch.setenv("UNSLOTH_VLLM_STANDBY", "1")
    assert ns["_default_checkpoint_skip_allowed"]() == (case in ("clean", "vllm_imported"))


def test_auto_resizes_for_each_batch_shape(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2 and planner.sizing is not None
    assert ns["checkpoint_skip_pending"]()
    flags = lambda: [bool(layer.gradient_checkpointing) for layer in model.model.layers]
    for batch, kept in ((1, 8), (4, 2), (8, 0), (1, 8)):
        _backward(model)
        model(torch.zeros(batch, 16, 4))
        assert len(planner.kept) == kept, (batch, planner.kept)
        assert flags().count(False) == kept
    assert (
        planner.count_for(4, 8) == planner.count_for(4, 16) == 2
    )  # never sized below the measured length
    assert not ns["checkpoint_skip_pending"]()
    ns["skip_checkpointing"](model, 3)
    _backward(model)
    model(torch.zeros(8, 16, 4))
    assert flags().count(False) == 3 and not hasattr(model, "_unsloth_auto_skip")
    monkeypatch.undo()


@pytest.mark.parametrize(
    "model_type, field", [("nemochonk", "num_residual_streams"), ("deepseek_v41_text", "hc_mult")]
)
def test_residual_streams_are_not_counted_as_tokens(monkeypatch, model_type, field):
    """Hidden is [batch, tokens, streams, hidden]; streams must not be read as tokens."""
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    model = _FakeModel([gib // 2] * 4, memory)
    model.config.model_type, model.config.hidden_size = model_type, 4
    setattr(model.config, field, 4)
    ns["skip_checkpointing"](model, "auto")
    planner, hidden = model._unsloth_auto_skip, torch.zeros(2, 16, 4, 4)
    model(hidden[:, :, 0])
    with torch.no_grad():
        for layer in model.model.layers:
            layer(hidden)
    for layer in reversed(model.model.layers):
        layer(hidden)
    model(hidden[:, :, 0])
    assert (planner.layer_batch, planner.layer_rows) == (2, 16)
    assert planner.kept == [0, 1, 2, 3]
    monkeypatch.undo()


def test_a_packed_row_split_by_document_is_counted_as_the_model_got_it(monkeypatch):
    """Packed documents run one per row, but sizing must use the packed row as the model got it."""
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    model = _FakeModel([gib // 2] * 4, memory, trainable = True)
    model._unsloth_packed_rows_per_document = True
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    model(torch.zeros(1, 40, 4))
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            for layer in model.model.layers:
                layer(torch.zeros(4, 16, 4))
    model(torch.zeros(1, 40, 4))
    assert (planner.layer_batch, planner.layer_rows) == (1, 40)
    assert planner._scale(1, 40) == 1.0 and planner._scale(1, 80) == 2.0
    assert planner.kept == [0, 1, 2, 3]
    monkeypatch.undo()


def test_rows_the_model_packs_inside_are_counted_by_their_tokens(monkeypatch):
    """DPO hands over padded rows and the layers get one packed row: eight short rows are not eight long ones."""
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    model = _FakeModel([gib // 2] * 4, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    model(torch.zeros(8, 6, 4))
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            for layer in model.model.layers:
                layer(torch.zeros(1, 40, 4))
    model(torch.zeros(8, 5, 4))
    assert (planner.layer_batch, planner.layer_rows) == (1, 40)
    assert planner._scale(8, 5) == planner._scale(8, 4) == 1.0 and planner._scale(8, 10) == 2.0
    monkeypatch.undo()


@pytest.mark.parametrize("reentrant", [True, False])
def test_every_document_group_of_a_packed_row_is_counted(monkeypatch, reentrant):
    ns, found = _load()
    cell = 1 << 20
    memory = _fake_cuda(monkeypatch, ns, usable = 6 * 1024 * cell)
    model = _FakeModel([0] * 8, memory, trainable = True)
    model._unsloth_packed_rows_per_document = True
    model.max_seq_length = 1024
    ns["skip_checkpointing"](model, "auto")
    planner, layers = model._unsloth_auto_skip, model.model.layers

    def forward(cells):
        model(torch.zeros(1, 1024, 4))
        model._unsloth_on_relayout(cells)

    def run(group, order):
        for layer in order:
            layer.cost = cell * group[0] * group[1]
            held = memory["allocated"]
            layer(torch.zeros(*group, 4))
            if layer.gradient_checkpointing:
                memory["allocated"] = held

    groups = [(1, 1000), (12, 2)]
    forward(1024)
    with torch.set_grad_enabled(not reentrant):
        for group in groups:
            run(group, layers)
    with torch.no_grad():  # a reference model's pass is not what a kept layer holds
        forward(4096)
    if reentrant:
        for group in reversed(groups):
            run(group, reversed(layers))
    forward(1024)
    assert planner.layer_bytes == 1024 * cell
    assert (planner.layer_batch, planner.layer_rows) == (1, 1024)
    usual = len(planner.kept)
    assert 0 < usual < 6

    # Same row length, but 8 x 512 and 505 x 1 cells hold over four times as much.
    _backward(model)
    forward(4601)
    assert planner.last_forward == ((1, 4601), 0) and planner.kept == []
    _backward(model)
    forward(1024)
    assert len(planner.kept) == usual
    monkeypatch.undo()


def _backward(model):
    (sum(layer.adapter.sum() for layer in model.model.layers) * 0).backward()


def test_two_training_forwards_before_a_backward_keep_the_planned_count(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 8
    model(torch.zeros(1, 16, 4))  # no backward in between
    assert len(planner.kept) == 2 and planner.sizing is None
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2
    monkeypatch.undo()


def test_grpo_family_trainers_keep_the_default_off_and_never_resize(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    ns["_MULTI_FORWARD_TRAINERS"] = ("GRPOTrainer",)
    for quiet in (True, False):
        model = _FakeModel([gib // 16] * 8, memory, trainable = True)
        ns["_AutoCheckpointSkip"].install(model, quiet = quiet)
        planner = model._unsloth_auto_skip
        trainer = type("UnslothGRPOTrainer", (), {})()
        trainer.model = model
        trainer.args = type("Args", (), {"per_device_train_batch_size": 4, "max_length": None})()
        ns["_size_auto_checkpoint_skip_for_trainer"](trainer)
        if quiet:
            assert not hasattr(model, "_unsloth_auto_skip") and planner.handles == []
            continue
        _fake_step(model, rows = 16)
        model(torch.zeros(1, 16, 4))
        assert len(planner.kept) == 2 and planner.sizing is None
    monkeypatch.undo()


def test_another_process_growing_ends_the_resizing(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    foreign = [0]
    ns["_foreign_cuda_bytes"] = lambda device: foreign[0]
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.sizing is not None and len(planner.kept) == 8
    optimizer = torch.optim.SGD([model.model.layers[0].adapter], lr = 0.0)
    foreign[0] = 2 * gib
    _backward(model)
    optimizer.step()
    assert planner.sizing is None and planner.kept == []
    assert [bool(layer.gradient_checkpointing) for layer in model.model.layers] == [True] * 8
    monkeypatch.undo()


def test_shared_memory_growth_shrinks_the_budget_instead(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    foreign = [0]
    ns["_foreign_cuda_bytes"] = lambda device: foreign[0]
    ns["_shares_host_memory"] = lambda device: True
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.sizing is not None and len(planner.kept) == 8
    usable = planner.sizing["usable"]
    optimizer = torch.optim.SGD([model.model.layers[0].adapter], lr = 0.0)
    foreign[0] = 2 * gib
    _backward(model)
    optimizer.step()
    assert planner.sizing is not None and planner.sizing["usable"] == usable - 2 * gib
    assert planner.foreign == 2 * gib
    model(torch.zeros(1, 16, 4))
    want = planner.count_for(1, 16)
    assert len(planner.kept) == want and 0 < want <= 8
    foreign[0] = 2 * gib + (1 << 20)
    _backward(model)
    optimizer.step()
    assert planner.sizing["usable"] == usable - 2 * gib
    model(torch.zeros(1, 16, 4))
    foreign[0] = 64 * gib
    _backward(model)
    optimizer.step()
    assert planner.planned == 0 and planner.applied == 0 and planner.kept == []
    model(torch.zeros(1, 16, 4))
    assert planner.sizing is not None and planner.kept == [] and planner.planned == 0
    monkeypatch.undo()


def test_auto_resize_waits_for_an_unrelated_forward(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    with torch.no_grad():
        model(torch.zeros(1, 16, 4))
    model.eval()
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2 and planner.forwards == 0
    monkeypatch.undo()


def test_default_declines_a_decoder_layout_it_cannot_find(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib)

    def missing(model):
        raise RuntimeError("could not locate decoder layers")

    ns["find_decoder_layers"] = missing
    model = _FakeModel([gib // 16] * 2, memory)
    assert ns["_AutoCheckpointSkip"].install(model, quiet = True) is None
    with pytest.raises(RuntimeError):
        ns["_AutoCheckpointSkip"].install(model, quiet = False)
    monkeypatch.undo()


def test_auto_replacing_auto_clears_the_old_marks(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert [bool(layer.gradient_checkpointing) for layer in model.model.layers] == [False] * 8
    ns["skip_checkpointing"](model, "auto")
    assert [bool(layer.gradient_checkpointing) for layer in model.model.layers] == [True] * 8
    monkeypatch.undo()


def test_a_step_without_an_eager_resize_falls_back_to_the_plan(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    ns["_foreign_cuda_bytes"] = lambda device: 0
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    optimizer = torch.optim.SGD([layer.adapter for layer in model.model.layers], lr = 0.0)
    _backward(model)
    optimizer.step()
    model(torch.zeros(1, 16, 4))
    _backward(model)
    optimizer.step()  # an eager re-size ran here; marks return to the plan after backward
    assert planner.forwards == 1 and len(planner.kept) == 2 and planner.sizing is not None
    _backward(model)
    optimizer.step()  # no training forward reached the hook
    assert len(planner.kept) == 2 and planner.sizing is None
    monkeypatch.undo()


@pytest.mark.parametrize("then", ["zero", "count", "auto"])
def test_a_stopped_plan_is_cleared_by_a_later_setting(monkeypatch, then):
    # A stopped planner still owns its marks, so a later setting must clear them.
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    model(torch.zeros(1, 16, 4))  # no backward in between: falls back to the planned 2
    assert planner.sizing is None and len(planner.kept) == 2
    flags = lambda: [bool(layer.gradient_checkpointing) for layer in model.model.layers]
    if then == "zero":
        monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "0")
        ns["skip_checkpointing"](model, 0)
        assert flags() == [True] * 8
    elif then == "count":
        assert ns["skip_checkpointing"](model, 1) == [7]
        assert flags().count(False) == 1
    else:
        ns["skip_checkpointing"](model, "auto")
        assert flags() == [True] * 8
    monkeypatch.undo()


def test_default_plan_without_a_trainable_decoder_weight_and_no_room(monkeypatch):
    # With no trainable decoder weight and no room, the quiet default must not raise.
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = gib)
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: True
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, 0)
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.kept == [] and planner.sizing is None
    assert [bool(layer.gradient_checkpointing) for layer in model.model.layers] == [True] * 8
    monkeypatch.undo()


def test_backward_restores_the_planned_marks_between_forwards(monkeypatch):
    # Marks return to the plan after backward, so a compiled forward skipping the hook never inherits them.
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    flags = lambda: [bool(layer.gradient_checkpointing) for layer in model.model.layers].count(
        False
    )
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert flags() == 8
    _backward(model)
    assert flags() == 2 and planner.sizing is not None
    model(torch.zeros(1, 16, 4))
    assert flags() == 8
    monkeypatch.undo()


def test_trainer_torch_compile_keeps_the_fixed_plan(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    trainer = type("SFTTrainer", (), {})()
    trainer.model = model
    trainer.args = type(
        "Args", (), {"per_device_train_batch_size": 4, "max_length": None, "torch_compile": True}
    )()
    ns["_size_auto_checkpoint_skip_for_trainer"](trainer)
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2 and planner.sizing is None
    monkeypatch.undo()


@pytest.mark.parametrize("case", ["torchrun", "torchrun_off", "vllm_imported", "vllm_engine"])
def test_default_applies_under_torchrun_when_planning_checks_ddp(monkeypatch, case):
    ns, found = _load()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("UNSLOTH_VLLM_STANDBY", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS_DDP", raising = False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    if case == "torchrun_off":
        monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS_DDP", "0")
    _vllm_case(monkeypatch, case)
    assert ns["_default_checkpoint_skip_allowed"](distributed_ok = True) == (
        case in ("torchrun", "vllm_imported")
    )
    assert ns["_default_checkpoint_skip_allowed"]() is False


def _ddp_planner(
    monkeypatch,
    plain_ddp,
    swapped = False,
):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS_DDP", raising = False)
    monkeypatch.delenv("UNSLOTH_VLLM_STANDBY", raising = False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    model = _FakeModel([gib // 16] * 8, memory)
    assert ns["skip_checkpointing"](model, 0) == []
    planner = model._unsloth_auto_skip
    assert planner.quiet
    votes = []
    cls = ns["_AutoCheckpointSkip"]
    monkeypatch.setattr(cls, "_single_process", staticmethod(lambda: False))
    monkeypatch.setattr(cls, "_plain_ddp", lambda self: plain_ddp)
    monkeypatch.setattr(
        cls, "_agree_across_ranks", lambda self, count, device: votes.append(count) or count
    )
    if swapped:
        model._unsloth_block_swap = type("Swap", (), {"indices": []})()
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    return planner, votes


def test_unset_env_plans_under_plain_ddp_with_one_agreement(monkeypatch):
    planner, votes = _ddp_planner(monkeypatch, plain_ddp = True)
    assert len(planner.kept) == 8 and len(votes) == 1 and votes[0] >= 8, (planner.kept, votes)
    monkeypatch.undo()


def test_unset_env_under_ddp_votes_zero_when_this_rank_cannot_keep(monkeypatch):
    planner, votes = _ddp_planner(monkeypatch, plain_ddp = True, swapped = True)
    assert planner.kept == [] and votes == [0], (planner.kept, votes)
    monkeypatch.undo()


def _layout_planner(
    monkeypatch,
    layout,
    stages_per_rank = 1,
    stage_index = 0,
):
    import types

    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    for key in (
        "UNSLOTH_GC_KEEP_LAYERS",
        "UNSLOTH_GC_KEEP_LAYERS_DDP",
        "UNSLOTH_GC_KEEP_LAYERS_TP",
        "UNSLOTH_GC_KEEP_LAYERS_CP",
        "UNSLOTH_GC_KEEP_LAYERS_PP",
        "UNSLOTH_GC_KEEP_LAYERS_FSDP2",
        "UNSLOTH_GC_KEEP_LAYERS_EP",
        "UNSLOTH_VLLM_STANDBY",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    model = _FakeModel([gib // 16] * 8, memory)
    assert ns["skip_checkpointing"](model, 0) == []
    planner = model._unsloth_auto_skip
    assert planner.quiet
    votes = []
    cls = ns["_AutoCheckpointSkip"]
    stage = types.SimpleNamespace(
        schedule = "1f1b",
        n_microbatches = 4,
        num_stages = 2,
        stage_index = stage_index,
        stages_per_rank = stages_per_rank,
    )
    monkeypatch.setattr(cls, "_single_process", staticmethod(lambda: False))
    monkeypatch.setattr(cls, "_plain_ddp", lambda self: False)
    monkeypatch.setattr(cls, "_distributed_layout", lambda self: layout)
    monkeypatch.setattr(cls, "_pp_stage", lambda self: stage if layout == "pp" else None)
    monkeypatch.setattr(
        cls, "_agree_across_ranks", lambda self, count, device: votes.append(count) or count
    )
    return planner, votes, model


def _layout_step(planner, model, layout):
    _fake_step(model, rows = 16)
    if layout == "pp":
        model(torch.zeros(1, 16, 4))  # a later micro-batch: no plan before the optimizer step
        assert planner.kept is None
        planner.stepped = True
    model(torch.zeros(1, 16, 4))


@pytest.mark.parametrize("layout", ["tp", "pp", "fsdp2", "ep"])
def test_unset_env_plans_under_tensor_pipeline_parallel_and_fsdp2(monkeypatch, layout):
    planner, votes, model = _layout_planner(monkeypatch, layout)
    _layout_step(planner, model, layout)
    assert len(planner.kept) == 8 and len(votes) == 1 and votes[0] >= 8, (planner.kept, votes)
    monkeypatch.undo()


@pytest.mark.parametrize("layout", ["tp", "pp", "fsdp2", "ep"])
def test_per_layout_kill_switch_keeps_every_layer_and_runs_no_collective(monkeypatch, layout):
    planner, votes, model = _layout_planner(monkeypatch, layout)
    monkeypatch.setenv(f"UNSLOTH_GC_KEEP_LAYERS_{layout.upper()}", "0")
    _layout_step(planner, model, layout)
    assert planner.kept == [] and votes == [], (planner.kept, votes)
    monkeypatch.undo()


def test_pipeline_stage_sizes_kept_layers_for_its_in_flight_micro_batches(monkeypatch):
    """Stage 0 holds 2 micro-batches, stage 1 holds 1: (2 - 0.5) * 0.75 - 1 = 0.125 GiB."""
    kept = {}
    for index in (0, 1):
        planner, votes, model = _layout_planner(monkeypatch, "pp", stage_index = index)
        monkeypatch.setitem(
            type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30
        )
        _layout_step(planner, model, "pp")
        kept[index] = list(planner.kept)
        monkeypatch.undo()
    assert len(kept[0]) == 1 and len(kept[1]) == 2, kept


def test_pipeline_stage_sizes_for_the_schedule_its_steps_ran(monkeypatch):
    """1F1B can fall back to GPipe, where the last stage holds all micro-batches."""
    planner, votes, model = _layout_planner(monkeypatch, "pp", stage_index = 1)
    stage = planner._pp_stage()
    stage._shapes = {(1, 16, 8, True, "gpipe"): None}
    monkeypatch.setitem(type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30)
    _layout_step(planner, model, "pp")
    assert planner.kept == [], planner.kept
    monkeypatch.undo()
    planner, votes, model = _layout_planner(monkeypatch, "pp", stage_index = 1)
    planner._pp_stage()._shapes = {(1, 16, 8, True, "1f1b"): None}
    monkeypatch.setitem(type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30)
    _layout_step(planner, model, "pp")
    assert len(planner.kept) == 2, planner.kept
    monkeypatch.undo()


@pytest.mark.parametrize("layout", ["tp", "pp", "fsdp2", "ep"])
def test_card_margin_applies_under_tensor_pipeline_parallel_and_fsdp2(monkeypatch, layout):
    """Margin is max(1 GiB, 5% of the card) (#20298)."""
    import types

    kept = {}
    for total in (8 << 30, 40 << 30):
        planner, votes, model = _layout_planner(monkeypatch, layout, stage_index = 1)
        monkeypatch.setitem(
            type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: types.SimpleNamespace(total_memory = total),
        )
        _layout_step(planner, model, layout)
        kept[total] = list(planner.kept)
        monkeypatch.undo()
    assert len(kept[8 << 30]) >= 1 and kept[40 << 30] == [], kept


def test_pipeline_step_that_holds_more_rows_keeps_fewer_layers_for_that_step(monkeypatch):
    """A short last batch can make 1F1B run as GPipe (m < stages)."""
    import collections

    planner, votes, model = _layout_planner(monkeypatch, "pp", stage_index = 1)
    stage = planner._pp_stage()
    stage._shapes = collections.OrderedDict({(1, 16, 8, True, "1f1b"): None})
    monkeypatch.setitem(type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30)
    _layout_step(planner, model, "pp")
    assert len(planner.kept) == 2 and planner.pp_rows == 1, (planner.kept, planner.pp_rows)
    stage._shapes[(1, 16, 3, True, "gpipe")] = None
    model(torch.zeros(1, 16, 4))
    assert planner.kept == [] and planner.applied == 0, planner.kept
    stage._shapes.move_to_end((1, 16, 8, True, "1f1b"))
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2, planner.kept
    monkeypatch.undo()


@pytest.mark.parametrize("hooked", [True, False])
def test_pipeline_driver_passes_plan_on_every_stage(monkeypatch, hooked):
    """`hooked`: the last stage, whose trainer calls the model."""

    def one_pass(planner, model, microbatches, rows):
        if hooked:
            planner._model_pre_hook(model, (), {})  # the trainer's own call, before the pass
        planner.pipeline_pass(microbatches, rows, (rows, 16))

    planner, votes, model = _layout_planner(monkeypatch, "pp")
    monkeypatch.setitem(type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30)
    one_pass(planner, model, 2, 1)
    _fake_step(model, rows = 16)
    planner.stepped = True
    one_pass(planner, model, 2, 1)
    # As stage 0 above with 2 micro-batches in flight: 0.125 GiB keeps one layer.
    assert len(planner.kept) == 1 and len(votes) == 1, (planner.kept, votes)
    if hooked:
        planner._pp_step_pre_hook(model, ())
    one_pass(planner, model, 4, 1)  # twice the rows: that pass keeps none
    assert planner.kept == [], planner.kept
    one_pass(planner, model, 1, 2)
    assert len(planner.kept) == 1, planner.kept
    monkeypatch.undo()


def test_a_scheduled_step_after_a_driver_trainer_sizes_itself_again(monkeypatch):
    """SFT after DPO on one split model: the sizes of the last DPO pass must not switch the planner's hooks off."""
    import types

    from unsloth.models import pp_env

    planner, votes, model = _layout_planner(monkeypatch, "pp")
    planner.pipeline_pass(4, 1, (1, 16))
    planner.started = None
    planner._model_pre_hook(model, (torch.zeros(1, 16, 4),), {})
    assert planner.started is None  # inside the driver's pass only the pass itself plans

    class Reached(Exception):
        pass

    def prepare(inputs):
        raise Reached

    stage = types.SimpleNamespace(_unsloth_pp_driver = types.SimpleNamespace(keeper = planner))
    monkeypatch.setattr(pp_env, "_note_trained", lambda stage: None)
    trainer = types.SimpleNamespace(
        _unsloth_pipeline_parallel = stage, optimizer = None, _prepare_inputs = prepare
    )
    with pytest.raises(Reached):
        pp_env._pp_training_step(trainer, model, {})
    planner._model_pre_hook(model, (torch.zeros(1, 16, 4),), {})
    assert planner.pp_pass is None and planner.started is not None
    monkeypatch.undo()


def test_unset_env_keeps_every_layer_with_several_pipeline_stages_per_rank(monkeypatch):
    planner, votes, model = _layout_planner(monkeypatch, "pp", stages_per_rank = 2)
    _layout_step(planner, model, "pp")
    assert planner.kept == [], planner.kept
    monkeypatch.undo()


def test_unset_env_outside_plain_ddp_keeps_every_layer_and_runs_no_collective(monkeypatch):
    planner, votes = _ddp_planner(monkeypatch, plain_ddp = False)
    assert planner.kept == [] and votes == [], (planner.kept, votes)
    monkeypatch.undo()


def _fake_card(
    monkeypatch,
    total,
    peak,
    other = 0,
):
    props = type("Props", (), {"total_memory": total})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device = None: peak[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (total - other, total))


@pytest.mark.parametrize("total_gib, kept", [(20, 2), (40, 0)])
def test_auto_margin_is_five_percent_of_the_card(monkeypatch, total_gib, kept):
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 2 * gib + (1 << 20))
    _fake_card(monkeypatch, total_gib * gib, [0])
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.sizing["margin"] == max(gib, total_gib * gib // 20)
    assert len(planner.kept) == kept
    monkeypatch.undo()


def test_auto_keeps_fewer_layers_when_training_peaks_inside_the_margin(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    total, other = 20 * gib, gib // 2
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    peak = [6 * gib]
    _fake_card(monkeypatch, total, peak, other = other)
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 2 and planner.planned == 2
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 8
    peak[0] = total - other - gib // 4
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert planner.planned == 0 and len(planner.kept) < 8
    kept = len(planner.kept)
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == kept
    flags = [bool(layer.gradient_checkpointing) for layer in model.model.layers]
    assert flags.count(False) == kept
    monkeypatch.undo()


def test_auto_ignores_a_peak_from_before_the_plan(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    total = 20 * gib
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    peak = [total - gib // 4]
    _fake_card(monkeypatch, total, peak)
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    for _ in range(2):
        _backward(model)
        model(torch.zeros(1, 16, 4))
        assert len(planner.kept) == 8 and planner.planned == 8
    monkeypatch.undo()


def test_auto_caps_a_saturated_planning_forward_that_peaks_inside_the_margin(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    total, other = 20 * gib, gib // 2
    memory = _fake_cuda(monkeypatch, ns, usable = 8 * gib + (1 << 20))
    peak = [6 * gib]
    _fake_card(monkeypatch, total, peak, other = other)
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == 8
    peak[0] = total - other - gib // 4
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) < 8, planner.kept
    monkeypatch.undo()


@pytest.mark.parametrize("fraction, kept", [(None, 0), (0.2, 2)])
def test_auto_margin_is_five_percent_of_the_fraction_capped_memory(monkeypatch, fraction, kept):
    """Margin is 5% of the capped memory, not the card's, floored at 1 GiB."""
    ns, found = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 2 * gib + (1 << 20))
    _fake_card(monkeypatch, 40 * gib, [0])
    if fraction is not None:
        monkeypatch.setattr(
            torch.cuda,
            "get_per_process_memory_fraction",
            lambda device = None: fraction,
            raising = False,
        )
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.sizing["margin"] == (2 * gib if fraction is None else gib)
    assert len(planner.kept) == kept, planner.kept
    monkeypatch.undo()


@pytest.mark.parametrize("layout", ["tp", "pp", "fsdp2", "ep"])
def test_card_margin_follows_the_fraction_cap_under_tensor_pipeline_parallel_and_fsdp2(
    monkeypatch, layout
):
    import types

    planner, votes, model = _layout_planner(monkeypatch, layout, stage_index = 1)
    monkeypatch.setitem(type(planner).plan.__globals__, "usable_cuda_bytes", lambda device: 2 << 30)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(total_memory = 40 << 30),
    )
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device = None: 0.2, raising = False
    )
    _layout_step(planner, model, layout)
    assert len(planner.kept) >= 1, planner.kept
    monkeypatch.undo()


def test_auto_fits_to_a_peak_inside_the_margin_of_the_fraction_cap(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    total = 40 * gib
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    peak = [2 * gib]
    _fake_card(monkeypatch, total, peak)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device = None: 0.2, raising = False
    )
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    planner.target_batch = 4
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    planned = planner.planned
    assert planned >= 1, planner.kept
    peak[0] = 8 * gib - gib // 4
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert planner.planned < planned, (planner.planned, planned)
    monkeypatch.undo()


def _planned(
    monkeypatch,
    ns,
    usable,
    costs,
    rows = 16,
    target_batch = None,
):
    memory = _fake_cuda(monkeypatch, ns, usable = usable)
    model = _FakeModel(costs, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    if target_batch is not None:
        planner.target_batch = target_batch
    _fake_step(model, rows = rows)
    model(torch.zeros(1, rows, 4))
    return model, planner


@pytest.mark.parametrize(
    "cap, kept_long, kept_short, kept_next",
    [("0.0625", 0, 1, 0), ("0.1875", 0, 3, 2), ("0.25", 1, 4, 2)],
)
def test_oom_in_the_backward_of_a_short_batch_is_retried(
    monkeypatch, capsys, cap, kept_long, kept_short, kept_next
):
    """The marks return to the longest batch's plan after the last layer's gradient; that plan may keep nothing."""
    import types

    ns, _ = _load()
    gib = 1 << 30
    monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", cap)
    model, planner = _planned(monkeypatch, ns, 4 * gib + (1 << 20), [gib // 16] * 8, target_batch = 4)
    assert len(planner.kept) == kept_long
    _backward(model)
    model.zero_grad()
    kept, trainer = [], type("SFTTrainer", (), {})()
    trainer.model, trainer.state = model, types.SimpleNamespace(global_step = 5)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = 1)

    def training_step(self):
        model(torch.zeros(1, 16, 4))
        kept.append(len(planner.kept))

        def full_card(grad):
            if kept[-1]:
                raise torch.cuda.OutOfMemoryError()

        hook = model.model.layers[5].adapter.register_hook(full_card)
        try:
            _backward(model)
        finally:
            hook.remove()

    ns["_retry_step_on_oom"](training_step)(trainer)
    assert kept == [kept_short, 0]
    assert ("then keeping fewer" in capsys.readouterr().out) == (kept_next > 0)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == kept_next
    monkeypatch.undo()


@pytest.mark.parametrize(
    "cap, kept_long, kept_short",
    [(None, 2, 8), ("0.25", 1, 4), ("0.0625", 0, 1), ("0", 0, 0), ("100", 2, 8)],
)
def test_keep_max_gb_caps_the_auto_budget(monkeypatch, cap, kept_long, kept_short):
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    if cap is not None:
        monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", cap)
    model, planner = _planned(monkeypatch, ns, 4 * gib + (1 << 20), [gib // 16] * 8, target_batch = 4)
    assert len(planner.kept) == kept_long, planner.kept
    assert planner.sizing is not None and planner.count_for(1, 16) == kept_short
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == kept_short, planner.kept
    monkeypatch.undo()


def test_keep_max_gb_percent_is_a_share_of_the_card(monkeypatch):
    ns, found = _load()
    gib = 1 << 30
    props = type("Props", (), {"total_memory": 16 * gib})()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", "1.5625%")  # 0.25 GiB of 16 GiB
    model, planner = _planned(monkeypatch, ns, 10 * gib, [gib // 16] * 8)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
    assert ns["_gc_keep_max_bytes"]() == gib // 4
    planner.remove()
    planner.unmark()
    model, planner = _planned(monkeypatch, ns, 10 * gib, [gib // 16] * 8)
    assert len(planner.kept) == 4, planner.kept
    monkeypatch.undo()


def test_keep_max_gb_invalid_value_is_ignored(monkeypatch, caplog):
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", "lots")
    with caplog.at_level(logging.WARNING):
        model, planner = _planned(monkeypatch, ns, 10 * gib, [gib // 16] * 8)
    assert len(planner.kept) == 8
    assert "UNSLOTH_GC_KEEP_MAX_GB" in caplog.text
    monkeypatch.undo()


def test_keep_max_gb_leaves_explicit_counts_alone(monkeypatch):
    ns, found = _load()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", "0")
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "3")
    model = _model(layers = 6)
    assert len(ns["skip_checkpointing"](model, 0)) == 3
    monkeypatch.undo()


@pytest.mark.parametrize("cap", [None, "0.25"])
def test_default_plan_prints_its_decision_once(monkeypatch, capsys, cap):
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    if cap is not None:
        monkeypatch.setenv("UNSLOTH_GC_KEEP_MAX_GB", cap)
    ns["_default_checkpoint_skip_allowed"] = lambda **kwargs: True
    memory = _fake_cuda(monkeypatch, ns, usable = 10 * gib)
    model = _FakeModel([gib // 16] * 8, memory)
    ns["skip_checkpointing"](model, 0)
    planner = model._unsloth_auto_skip
    assert planner.quiet
    for _ in range(3):
        _fake_step(model, rows = 16)
        model(torch.zeros(1, 16, 4))
    lines = [l for l in capsys.readouterr().out.splitlines() if "decoder layers" in l]
    assert len(lines) == 1, lines
    line = lines[0]
    kept = 8 if cap is None else 4
    assert f"keeps {kept} of 8" in line and "GB budget" in line, line
    assert "UNSLOTH_GC_KEEP_MAX_GB" in line and "UNSLOTH_GC_KEEP_LAYERS = 0" in line, line
    assert ("capped by UNSLOTH_GC_KEEP_MAX_GB" in line) == (cap is not None), line
    monkeypatch.undo()


@pytest.mark.parametrize("other_gib", [0, 3, 6])
def test_auto_plan_leaves_room_for_other_processes_on_a_shared_card(monkeypatch, other_gib):
    ns, found = _load()
    gib = 1 << 30
    total = 12 * gib
    memory = _fake_cuda(monkeypatch, ns, usable = 0)
    del ns["usable_cuda_bytes"]
    exec(
        "def usable_cuda_bytes(device):\n"
        "    free, total = torch.cuda.mem_get_info(device)\n"
        "    return max(0, int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)))\n",
        ns,
    )
    real_usable = ns["usable_cuda_bytes"]
    _fake_card(monkeypatch, total, [0], other = other_gib * gib)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device = None: (total - other_gib * gib - memory["allocated"], total),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: memory["allocated"])
    model = _FakeModel([gib // 4] * 16, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    step = 16 * (gib // 4)
    kept_bytes = len(planner.kept) * (gib // 4)
    margin = planner.sizing["margin"] if planner.sizing else gib
    assert step + kept_bytes + margin <= total - other_gib * gib, (len(planner.kept), other_gib)
    monkeypatch.undo()


def test_auto_plan_counts_what_windows_allows_on_an_rtx_spark(monkeypatch):
    gib = 1 << 30
    kept = []
    for limit in (None, 9 * gib, 7 * gib):
        ns, found = _load()
        memory = _fake_cuda(monkeypatch, ns, usable = 112 * gib)
        if limit is not None:
            ns["spare_gpu_bytes"] = lambda free, device = None, cached = False: min(free, limit)
        model = _FakeModel([gib // 4] * 16, memory)
        ns["skip_checkpointing"](model, "auto")
        _fake_step(model, rows = 16)
        model(torch.zeros(1, 16, 4))
        kept.append(len(model._unsloth_auto_skip.kept))
        monkeypatch.undo()
    assert kept[0] == 16 and kept[0] > kept[1] > kept[2], kept


@pytest.mark.parametrize("peak_gib, kept", [(10, 6), (18.5, 5), (19.75, None)])
def test_auto_looped_plan_grows_only_into_measured_room(monkeypatch, peak_gib, kept):
    """Layers 2..4 run 3 times: call-blind keeps 6 (6 GB), the first plan 5; the measured peak then decides."""
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    peak = [0]
    _fake_card(monkeypatch, 20 * gib, peak)
    model = _FakeModel([gib // 2] * 6, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_looped_step(monkeypatch, model, 16, [0, 1] + [2, 3, 4] * 3 + [5])
    model(torch.zeros(1, 16, 4))
    assert planner.kept == [0, 1, 2, 3, 5] and planner.planned == 5
    # The margin is 1 GB of the 20 GB card.
    peak[0] = int(peak_gib * gib)
    _backward(model)
    model(torch.zeros(1, 16, 4))
    if kept is None:
        assert planner.planned < 5 and len(planner.kept) < 5
    else:
        assert planner.planned == kept and len(planner.kept) == kept
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert len(planner.kept) == planner.planned <= 6
    monkeypatch.undo()


@pytest.mark.parametrize("room_gib, grows", [(1.5, False), (3, True)])
def test_auto_looped_growth_charges_each_added_layer(monkeypatch, room_gib, grows):
    """Spacing 4 layers swaps a cheap one for two costly: real growth 1.95 GB exceeds the 1.5 GB bound."""
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    peak = [0]
    _fake_card(monkeypatch, 20 * gib, peak)
    cheap, costly = gib // 20, gib // 2
    model = _FakeModel([costly, cheap, costly, costly, costly, cheap], memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_looped_step(monkeypatch, model, 16, [0, 1] + [2, 3, 4] * 3 + [5])
    model(torch.zeros(1, 16, 4))
    s = planner.sizing
    assert planner._spaced(3) == [1, 3, 5] and planner._spaced(4) == [0, 2, 3, 5]
    # The estimate fits exactly 3 kept layers; the call-blind count allows all 6.
    planner.FRACTION = 2.0
    activation_peak, per_layer = planner._terms(*s["target"])
    assert per_layer == costly
    s["usable"] += int(2.5 * gib) - planner._loop_free(activation_peak)
    planner._apply(3)
    planner.planned = 3
    planner.last_forward = (s["target"], 3)
    assert planner.count_for(*s["target"]) == 3
    peak[0] = 20 * gib - s["margin"] - int(room_gib * gib)
    _backward(model)
    model(torch.zeros(1, 16, 4))
    if grows:
        assert planner.planned >= 4 and len(planner.kept) == planner.planned
        # A longer forward than the measured one spends none of the measured room.
        longer = planner.count_for(1, 20)
        measured = s.pop("loop_room"), s.pop("loop_slack")
        assert longer == planner.count_for(1, 20)
        s["loop_room"], s["loop_slack"] = measured
    else:
        assert planner.planned == 3 and len(planner.kept) == 3
    monkeypatch.undo()


def test_auto_first_planned_forward_owns_its_measured_room(monkeypatch):
    """The room is measured at 16 tokens, so a 20-token forward plans from the estimate alone."""
    ns, found = _load()
    gib = 1 << 30
    monkeypatch.delenv("UNSLOTH_GC_KEEP_MAX_GB", raising = False)
    memory = _fake_cuda(monkeypatch, ns, usable = 12 * gib)
    peak = [0]
    _fake_card(monkeypatch, 20 * gib, peak)
    model = _FakeModel([gib // 2] * 6, memory, trainable = True)
    model.max_seq_length = 20
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    _fake_looped_step(monkeypatch, model, 20, [0, 1] + [2, 3, 4] * 3 + [5])
    model(torch.zeros(1, 16, 4))
    assert planner.last_forward[0] == (1, 16)
    s = planner.sizing
    peak[0] = 20 * gib - s["margin"] - 3 * gib
    _backward(model)
    model(torch.zeros(1, 16, 4))
    assert s["loop_room"][2] == (1, 16)
    longer = planner.count_for(1, 20)
    s.pop("loop_room"), s.pop("loop_slack")
    assert longer == planner.count_for(1, 20)
    monkeypatch.undo()


@pytest.mark.parametrize("stopped", [False, True])
def test_a_stopped_step_does_not_count_the_room_it_never_reached(monkeypatch, stopped):
    ns, _ = _load()
    gib, peak = 1 << 30, [0]
    model, planner = _hybrid_planned(monkeypatch, ns, 7, 20, peak, 1)
    peak[0] = 8 * gib
    assert _next_forward(model, planner) == 8
    before = _next_forward(model, planner, rows = 48)
    peak[0] = 19 * gib // 2 if stopped else 16 * gib
    if stopped:
        for _ in range(2):  # both train() wrappers call it
            ns["_forget_forward_without_backward"](model)
        model(torch.zeros(1, 48, 4))
        assert planner.sizing is not None and len(planner.kept) == before
    peak[0] = 16 * gib
    assert _next_forward(model, planner, rows = 48) == before + 1
    monkeypatch.undo()


def test_starting_a_run_does_not_hide_its_first_chunked_loss(monkeypatch):
    ns, _ = _load()
    gib = 1 << 30
    memory = _fake_cuda(monkeypatch, ns, usable = 4 * gib + (1 << 20))
    model = _FakeModel([gib // 16] * 8, memory, trainable = True)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    ns["_forget_forward_without_backward"](model)
    _fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.sizing is not None
    model(torch.zeros(1, 16, 4))
    assert planner.sizing is None
    monkeypatch.undo()
