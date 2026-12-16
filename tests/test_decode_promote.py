# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util, os, types

import pytest
import torch

PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_decode_promote.py",
)
GIB = 2**30


@pytest.fixture
def mod(monkeypatch):
    spec = importlib.util.spec_from_file_location("decode_promote_under_test", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.delenv("UNSLOTH_DECODE_PROMOTE", raising = False)
    monkeypatch.setattr(m, "_on_cuda", lambda t: True)
    # Stubbed: loaded outside the package; the real check is covered by test_replayable_is_the_decode_graphs_check.
    monkeypatch.setattr(m, "_replayable", lambda kwargs: kwargs.get("streamer") is None)
    cuda = types.SimpleNamespace(free = 4 * GIB, allocated = 10 * GIB, calls = [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cuda.calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (cuda.free, 16 * GIB))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: cuda.allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: 0)
    monkeypatch.setattr(m, "_usable_bytes", lambda model, device: cuda.free, raising = False)
    m.cuda = cuda
    return m


class _Swapper:
    def __init__(
        self,
        disk = 3,
        per = GIB // 2,
    ):
        self.blocks = [types.SimpleNamespace(disk = object()) for _ in range(disk)]
        self._disk_tier = object()
        self.per = per
        self.budgets = []

    def promote_disk_to_vram(
        self,
        budgets,
        reversible = False,
    ):
        assert reversible
        (budget,) = budgets.values()
        self.budgets.append(budget)
        n = 0
        for b in self.blocks:
            if b.disk is not None and budget >= self.per:
                b.disk, budget, n = None, budget - self.per, n + 1
        if n:
            self.__dict__.setdefault("_vram_demotable", []).extend(range(n))
        return n, n * self.per

    def demote_vram_promotions(self):
        undo = self.__dict__.get("_vram_demotable") or []
        n = len(undo)
        undo.clear()
        for b in self.blocks[:n]:
            b.disk = object()
        return n, n * self.per


class _Model(torch.nn.Module):
    def __init__(
        self,
        swapper,
        layer_types = None,
    ):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self._unsloth_block_swap = swapper
        self.config = types.SimpleNamespace(
            num_hidden_layers = 4,
            num_key_value_heads = 2,
            num_attention_heads = 8,
            hidden_size = 256,
            head_dim = 32,
            layer_types = layer_types
            or ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        )
        self.generation_config = types.SimpleNamespace(
            max_new_tokens = None, max_length = 20, num_beams = 1, num_return_sequences = 1
        )

    def forward(self, x):
        return self.linear(x)


def _generate(log, fail = 0):
    state = {"fail": fail}

    def generate(self, *args, **kwargs):
        swapper = self._unsloth_block_swap
        log.append(0 if swapper is None else sum(b.disk is None for b in swapper.blocks))
        if state["fail"]:
            state["fail"] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        self(torch.zeros(1, 2))
        return "tokens"

    return generate


def test_disk_layers_move_for_a_generate_and_back_at_train(mod):
    sw = _Swapper()
    model = _Model(sw)
    log = []
    gen = mod.generate_with_decode_promote(_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log == [3]
    assert model._unsloth_decode_promoted is True
    model.eval()
    assert sum(b.disk is None for b in sw.blocks) == 3
    model.train()
    assert (
        sum(b.disk is None for b in sw.blocks) == 0
        and "_unsloth_decode_promoted" not in model.__dict__
    )


def test_short_generates_kill_switch_and_no_disk_layers_pass_through(mod, monkeypatch):
    log = []
    ids = torch.zeros(1, 10, dtype = torch.long)
    sw = _Swapper()
    gen = mod.generate_with_decode_promote(_generate(log))
    assert gen(_Model(sw), input_ids = ids, max_new_tokens = 2) == "tokens"
    assert sw.budgets == [] and log == [0]
    monkeypatch.setenv("UNSLOTH_DECODE_PROMOTE", "0")
    assert gen(_Model(sw), input_ids = ids, max_new_tokens = 64) == "tokens"
    assert sw.budgets == []
    monkeypatch.delenv("UNSLOTH_DECODE_PROMOTE")
    model = _Model(None)
    assert gen(model, input_ids = ids, max_new_tokens = 64) == "tokens"
    assert mod.cuda.calls == []


def test_an_out_of_memory_generate_is_retried_without_promotion_once(mod, capsys):
    sw = _Swapper()
    model = _Model(sw)
    log = []
    gen = mod.generate_with_decode_promote(_generate(log, fail = 1))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log == [3, 0]  # the failed call ran with three layers promoted, the retry with none
    assert "ran out of memory" in capsys.readouterr().out
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log[-1] == 0 and len(sw.budgets) == 1


def test_an_out_of_memory_without_promotion_is_not_swallowed(mod):
    sw = _Swapper(per = 8 * GIB)
    model = _Model(sw)
    gen = mod.generate_with_decode_promote(_generate([], fail = 1))
    with pytest.raises(torch.OutOfMemoryError):
        gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32)


def test_headroom_follows_the_measured_working_set_by_shape(mod):
    sw = _Swapper(disk = 0)
    model = _Model(sw)
    ids = torch.zeros(2, 100, dtype = torch.long)
    assert mod._working_set(model, (2, 128)) == mod._FLOOR_BYTES
    model.__dict__[mod._WS] = {(2, 128): 3 * GIB}
    assert mod._working_set(model, (2, 128)) == 3 * GIB
    assert mod._working_set(model, (4, 128)) == 6 * GIB
    assert mod._working_set(model, (1, 16)) == mod._FLOOR_BYTES
    model.__dict__[mod._WS] = {(4, 32): GIB // 4}
    assert mod._working_set(model, (4, 32)) == mod._FLOOR_BYTES
    assert mod._bucket(100) == 128 and mod._bucket(128) == 128 and mod._bucket(129) == 256
    assert mod._rows(model, {"num_return_sequences": 8}, 2) == 16
    del ids


def test_kv_cache_counts_every_attention_layer_at_full_length(mod):
    model = _Model(_Swapper())
    per_token_layer = 2 * 2 * 32 * 2
    assert mod._kv_bytes(model, rows = 3, tokens = 100) == 3 * 100 * per_token_layer
    model.config.layer_types = [
        "sliding_attention",
        "full_attention",
        "full_attention",
        "linear_attention",
    ]
    model.config.sliding_window = 10
    assert mod._kv_bytes(model, rows = 1, tokens = 100) == per_token_layer * (100 + 100 + 100)


def test_demote_for_training_is_cheap_without_promotions(mod):
    sw = _Swapper()
    model = _Model(sw)
    assert mod.demote_for_training(model) == (0, 0)
    assert mod.demote_for_training(_Model(None)) == (0, 0)


def _inference_generate(log, fail = 0):
    inner = _generate(log, fail)

    def generate(self, *args, **kwargs):
        was = self.training
        self.eval()
        output = inner(self, *args, **kwargs)
        self.train(was)
        return output

    return generate


def test_an_out_of_memory_retry_starts_from_the_training_state(mod, monkeypatch):
    monkeypatch.setattr(mod, "_checkpointing_mode", lambda: lambda model, refresh = False: "unsloth")
    restored = []

    def for_training(model, use_gradient_checkpointing = True):
        restored.append((use_gradient_checkpointing, model.training))
        model.train()

    sw = _Swapper()
    model = _Model(sw)
    model.train()
    log = []
    gen = mod.generate_with_decode_promote(
        _inference_generate(log, fail = 1), for_training = for_training
    )
    assert gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert log == [3, 0] and restored == [("unsloth", False)] and model.training


def test_an_eval_loop_keeps_its_promotions_recoverable(mod):
    sw = _Swapper()
    model = _Model(sw)
    model.eval()
    log = []
    gen = mod.generate_with_decode_promote(_generate(log, fail = 0))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log == [3] and not any(b.disk is not None for b in sw.blocks)
    # Too little room beside the kept layers for the larger generate: they go back first.
    mod.cuda.free = GIB // 4
    assert gen(model, input_ids = torch.zeros(8, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert log == [3, 0] and all(b.disk is not None for b in sw.blocks)
    mod.cuda.free = 4 * GIB
    gen = mod.generate_with_decode_promote(_generate(log, fail = 0))
    gen(model, input_ids = ids, max_new_tokens = 32)
    gen = mod.generate_with_decode_promote(_generate(log, fail = 1))
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log[-3:] == [3, 3, 0] and all(b.disk is not None for b in sw.blocks)


def test_an_out_of_memory_with_caller_state_is_not_retried(mod):
    sw = _Swapper()
    model = _Model(sw)
    log = []
    gen = mod.generate_with_decode_promote(_generate(log, fail = 1))
    with pytest.raises(torch.OutOfMemoryError):
        gen(
            model,
            input_ids = torch.zeros(1, 10, dtype = torch.long),
            max_new_tokens = 32,
            streamer = object(),
        )
    assert log == [3] and all(b.disk is not None for b in sw.blocks) and mod._DISABLED[0]


def test_replayable_is_the_decode_graphs_check():
    from unsloth.models import _decode_promote, _generic_decode_graphs

    assert not _decode_promote._replayable({"streamer": object()})
    assert _decode_promote._replayable({"max_new_tokens": 4})
    assert _generic_decode_graphs.replayable is not None


def test_an_out_of_memory_retry_samples_as_the_failed_attempt_started(mod):
    sw = _Swapper()
    model = _Model(sw)
    draws = []
    state = {"fail": 1}

    def generate(self, *args, **kwargs):
        draws.append(torch.rand(4))
        if state["fail"]:
            state["fail"] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "tokens"

    torch.manual_seed(0)
    gen = mod.generate_with_decode_promote(generate)
    assert gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert len(draws) == 2 and torch.equal(draws[0], draws[1])


def test_a_generate_left_alone_first_puts_kept_layers_back(mod, monkeypatch):
    sw = _Swapper()
    model = _Model(sw)
    model.eval()
    log = []
    gen = mod.generate_with_decode_promote(_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert log == [3]
    assert gen(model, input_ids = torch.zeros(8, 10, dtype = torch.long), max_new_tokens = 2) == "tokens"
    assert log == [3, 0]
    gen(model, input_ids = ids, max_new_tokens = 32)
    monkeypatch.setenv("UNSLOTH_DECODE_PROMOTE", "0")
    gen(model, input_ids = ids, max_new_tokens = 32)
    assert log == [3, 0, 3, 0]


def test_kv_bytes_reads_per_layer_head_dim_of_heterogeneous_configs(mod):
    # Gemma 4 keeps head_dim per layer; reading it globally raises.
    transformers = pytest.importorskip("transformers")
    cls = getattr(transformers, "Gemma4TextConfig", None)
    if cls is None:
        pytest.skip(
            reason = "Gemma 4 configs arrive in transformers 5.x; older releases have no per-layer head_dim to read"
        )
    config = cls()
    per_layer = getattr(config, "per_layer_config", None)
    if per_layer is None:
        pytest.skip(
            reason = "per_layer_config arrived after the first Gemma 4 releases; nothing heterogeneous to read here"
        )
    want = sum(
        2 * per_layer[i].num_key_value_heads * per_layer[i].head_dim * 2 * 100
        for i in range(config.num_hidden_layers)
    )
    model = types.SimpleNamespace(config = config)
    assert mod._kv_bytes(model, rows = 2, tokens = 100) == 2 * want


def test_promotion_budget_stays_under_the_loads_max_memory(monkeypatch):
    # The load's max_memory cap, not the card's free memory, bounds what a generate may promote.
    pytest.importorskip("unsloth.models._utils")
    import unsloth.models._utils as utils

    spec = importlib.util.spec_from_file_location("decode_promote_cap_under_test", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (12 * GIB, 16 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 2 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 2 * GIB)
    monkeypatch.setattr(utils, "_memory_fraction", lambda device: 1.0)
    sw = _Swapper(disk = 8)
    model = _Model(sw)
    model._unsloth_offload_max_memory = {0: 4 * GIB}
    m._promote(model, sw, 0, need = GIB)
    assert sw.budgets == [4 * GIB - 2 * GIB - GIB]


def test_kv_bytes_reads_per_layer_configs_on_any_transformers(mod):
    class Heterogeneous:
        num_hidden_layers = 3
        num_attention_heads = 8
        hidden_size = 2048
        layer_types = ["sliding_attention", "linear_attention", "full_attention"]
        per_layer_config = [
            types.SimpleNamespace(num_key_value_heads = 4, head_dim = 256),
            types.SimpleNamespace(num_key_value_heads = 4, head_dim = 256),
            types.SimpleNamespace(num_key_value_heads = 1, head_dim = 512),
        ]

        def __getattr__(self, name):
            if name in ("head_dim", "num_key_value_heads"):
                raise ValueError(f"{name} is per layer")
            raise AttributeError(name)

    model = types.SimpleNamespace(config = Heterogeneous())
    per_token = 2 * 4 * 256 * 2 + 2 * 1 * 512 * 2
    assert mod._kv_bytes(model, rows = 3, tokens = 10) == 3 * 10 * per_token


def test_kv_bytes_counts_global_head_dim_without_per_layer_configs(mod):
    # Gemma 4 on transformers before per_layer_config: full layers read global_head_dim / num_global_key_value_heads.
    config = types.SimpleNamespace(
        num_hidden_layers = 3,
        num_attention_heads = 8,
        num_key_value_heads = 4,
        head_dim = 256,
        global_head_dim = 512,
        num_global_key_value_heads = 1,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"],
    )
    per_token = 2 * (2 * 4 * 256 * 2) + 2 * 1 * 512 * 2
    assert mod._kv_bytes(types.SimpleNamespace(config = config), rows = 1, tokens = 10) == 10 * per_token
