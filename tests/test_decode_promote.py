# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib, gc, importlib.util, os, types, weakref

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
    monkeypatch.setenv("UNSLOTH_DECODE_EXPERT_CACHE", "1")  # unset: only with an NVIDIA card
    spec = importlib.util.spec_from_file_location("decode_promote_under_test", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.delenv("UNSLOTH_DECODE_PROMOTE", raising = False)
    monkeypatch.setattr(m, "_on_cuda", lambda t: True)
    # Stubbed: the module is loaded outside the package.
    monkeypatch.setattr(m, "_replayable", lambda kwargs: kwargs.get("streamer") is None)
    # Stubbed: only the models of the Llama decode loop have cache rows.
    monkeypatch.setattr(m, "_cache_rows", lambda *args: None, raising = False)
    monkeypatch.setattr(m, "_eager_redos", lambda generic = True: 0, raising = False)
    monkeypatch.setattr(m, "_more_room_later", contextlib.nullcontext, raising = False)
    monkeypatch.setattr(m, "_drop_graphs", lambda model: None, raising = False)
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
    assert log == [3, 0]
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
    # Too little room for the larger generate: the kept layers go back first.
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
    # Gemma 4 before per_layer_config: full layers read global_head_dim and num_global_key_value_heads.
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


class _HostSwapper:
    _disk_tier = None

    def __init__(
        self,
        layers = 4,
        per = GIB // 2,
    ):
        self.card = [False] * layers
        self.per = per
        self.budgets = []
        self.blocks = [
            types.SimpleNamespace(
                disk = None, compressed = lambda: False, in_vram = lambda i = i: self.card[i]
            )
            for i in range(layers)
        ]

    def promote_host_to_vram(
        self,
        budgets,
        reversible = False,
    ):
        (budget,) = budgets.values()
        self.budgets.append(budget)
        moved = []
        for i, on_card in enumerate(self.card):
            if not on_card and budget >= self.per:
                self.card[i], budget = True, budget - self.per
                moved.append(i)
        key = "_host_decode_promoted" if reversible else "_host_promoted"
        self.__dict__.setdefault(key, []).extend(moved)
        return len(moved), len(moved) * self.per

    def demote_host_promotions(self, reversible = False):
        keys = (
            ("_host_decode_promoted",)
            if reversible
            else ("_host_promoted", "_host_decode_promoted")
        )
        moved = [i for key in keys for i in self.__dict__.pop(key, ())]
        for i in moved:
            self.card[i] = False
        return len(moved), len(moved) * self.per


def _host_generate(log, fail = 0):
    state = {"fail": fail}

    def generate(self, *args, **kwargs):
        log.append(sum(log.swapper.card))
        if state["fail"]:
            state["fail"] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        self(torch.zeros(1, 2))
        return "tokens"

    return generate


class _Log(list):
    def __init__(self, swapper):
        super().__init__()
        self.swapper = swapper


def test_host_ram_layers_move_for_a_generate_and_back_at_train(mod, capsys):
    sw = _HostSwapper()
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    for _ in range(2):
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
        model.train()
        assert not any(sw.card) and "_unsloth_decode_promoted" not in model.__dict__
    assert log == [4, 4]
    assert capsys.readouterr().out.count("host RAM layers") == 1


def test_a_generate_keeps_the_training_steps_copies(mod):
    sw = _HostSwapper()
    sw.promote_host_to_vram({0: GIB})
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    assert gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert log == [4]
    mod.demote_for_training(model)
    assert sw.card == [True, True, False, False]


def test_an_out_of_memory_beside_host_ram_layers_is_retried_without_them(mod):
    sw = _HostSwapper()
    model, log = _Model(sw), _Log(sw)
    run, fails = _host_generate(log), [True, False, True, False, False]

    def generate(self, *args, **kwargs):
        if fails.pop(0):
            log.append(sum(sw.card))
            raise torch.OutOfMemoryError("CUDA out of memory")
        return run(self, *args, **kwargs)

    gen = mod.generate_with_decode_promote(generate)
    ids = torch.zeros(1, 10, dtype = torch.long)
    for _ in range(3):
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    # The second generate keeps the larger working set free; failing beside that one too ends it.
    kv = mod._kv_bytes(model, 1, 10 + 32)
    floors = (mod._HOST_FLOOR_BYTES, mod._FLOOR_BYTES)
    assert sw.budgets == [4 * GIB - int((floor + kv) * mod._MARGIN) for floor in floors]
    assert log == [4, 0, 4, 0, 0]


class _LiftSwapper(_HostSwapper):
    """The slots two layers stream through are free too once all layers are on the card."""

    lifted = False

    def lift(self, budgets):
        (budget,) = budgets.values()
        if self.lifted or budget + 2 * self.per < self.per * len(self.card):
            return 0, 0
        self.lifted, self.card = True, [True] * len(self.card)
        return len(self.card), self.per * len(self.card)

    def unlift(self):
        moved, self.lifted, self.card = len(self.card), False, [False] * len(self.card)
        return moved


def test_all_layers_that_fit_with_the_slots_are_lifted_until_training(mod, capsys):
    sw = _LiftSwapper(layers = 8)
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    for _ in range(2):
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
        assert sw.lifted
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
        mod.cuda.calls.clear()
        model.train()
        # empty_cache returns memory to the card, as GRPO sizes mini-batches by the card's free bytes.
        assert not sw.lifted and mod.cuda.calls == ["empty_cache"]
        model.train()
        assert mod.cuda.calls == ["empty_cache"]
    assert log == [8] * 4 and sw.budgets == []
    assert capsys.readouterr().out.count("host RAM layers") == 1


def test_layers_training_copied_are_lifted_too_when_all_are_on_the_card(mod, capsys):
    """A layer that is only copied still records a stream event in each step, which no decode graph can hold."""

    class Swapper(_LiftSwapper):
        def lift(self, budgets):
            self.lifted = True
            return len(self.card), 0

        def unlift(self):
            self.lifted = False
            return len(self.card)

    sw = Swapper(layers = 3)
    sw.promote_host_to_vram({0: 2 * GIB})
    model, seen = _Model(sw), []

    def generate(self, *args, **kwargs):
        seen.append(sw.lifted)
        self(torch.zeros(1, 2))
        return "tokens"

    gen = mod.generate_with_decode_promote(generate)
    ids = torch.zeros(1, 10, dtype = torch.long)
    for _ in range(2):
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
        model.train()
        assert not sw.lifted and all(sw.card)
    assert seen == [True, True]
    assert "host RAM layers" not in capsys.readouterr().out


def test_layers_that_do_not_all_fit_are_lent_what_there_is(mod):
    sw = _LiftSwapper(layers = 12)
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    assert gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert log == [6] and not sw.lifted


class _RoomSwapper(_LiftSwapper):
    def __init__(self, layers):
        super().__init__(layers = layers)
        for block in self.blocks:
            block.nbytes = lambda: self.per

    def _can_lift(self):
        return not self.lifted

    def _pool_sizes(self):
        return [("cuda", self.per)] * 2


@pytest.mark.parametrize("short, lifted", [(0, True), (1, False), (None, False)])
def test_a_rollout_is_asked_once_for_the_bytes_the_layers_lack(mod, short, lifted):
    sw = _RoomSwapper(layers = 12)
    model, log, asked = _Model(sw), _Log(sw), []

    def make_room(missing):
        asked.append(missing)
        if short is None:
            return False
        mod.cuda.free += missing - short
        return True

    sw.__dict__["_unsloth_make_room"] = make_room
    gen = mod.generate_with_decode_promote(_host_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    # 12 layers of 0.5 GiB beside two slots; 4 GiB are free, less what the generate itself needs.
    assert len(asked) == 1 and GIB < asked[0] < 2 * GIB
    assert sw.lifted is lifted and (log[0] == 12) is lifted


@pytest.mark.parametrize("home, lifted", [("cuda:0", True), (None, False)])
def test_ids_in_host_ram_run_on_the_card_of_the_offloaded_layers(mod, monkeypatch, home, lifted):
    monkeypatch.setattr(mod, "_on_cuda", lambda tensor: tensor.is_cuda)
    sw = _LiftSwapper(layers = 8)
    for block in sw.blocks:
        block.home = home
    seen, lift = [], sw.lift
    sw.lift = lambda budgets: seen.extend(budgets) or lift(budgets)
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert sw.lifted is lifted and seen == ([torch.device(home)] if lifted else [])
    assert mod.streams_layers(model) is not lifted


def test_nobody_is_asked_when_the_layers_fit(mod):
    sw = _RoomSwapper(layers = 8)
    model, log = _Model(sw), _Log(sw)
    sw.__dict__["_unsloth_make_room"] = lambda missing: pytest.fail("not needed")
    gen = mod.generate_with_decode_promote(_host_generate(log))
    gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32)
    assert sw.lifted


def test_unsloth_zoo_still_has_what_the_shortfall_reads():
    block_swap = pytest.importorskip("unsloth_zoo.block_swap")
    if not hasattr(block_swap.BlockSwap, "lift"):
        pytest.skip("this unsloth_zoo does not lift layers")
    assert hasattr(block_swap.BlockSwap, "_can_lift") and hasattr(
        block_swap.BlockSwap, "_pool_sizes"
    )


class _Growing:
    """Fake card for a Qwen3 8B decode loop: 36 layers, 4 answers, 16 KiB of KV per row and layer."""

    LAYERS, ROW = 36, 2 * 4 * 8 * 128 * 2

    def __init__(
        self,
        monkeypatch,
        free,
        kept = 0,
    ):
        from unsloth.models import _decode_graphs, _decode_promote

        self.G, self.P = _decode_graphs, _decode_promote
        self.free, self.sw = int(free * GIB), _LiftSwapper(layers = 19, per = GIB // 8)
        attns = [types.SimpleNamespace() for _ in range(self.LAYERS)]
        self.layers = [types.SimpleNamespace(self_attn = attn) for attn in attns]
        self.attn = attns[0]
        if kept:
            self.rows(kept)
        self.model = _Model(self.sw)
        self.model.config.model_type = "qwen3"
        for name, value in dict(
            num_hidden_layers = 36,
            num_key_value_heads = 8,
            num_attention_heads = 32,
            hidden_size = 4096,
            head_dim = 128,
            layer_types = None,
        ).items():
            setattr(self.model.config, name, value)
        monkeypatch.setattr(self.P, "_decode_layers", lambda model: self.layers)
        monkeypatch.setattr(self.P, "_usable_bytes", lambda model, device: self.free)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
        monkeypatch.setattr(self.G, "MAX_LEN_HINT", 98 + 1024)

    def rows(self, n):
        for attn in (layer.self_attn for layer in self.layers):
            paged = torch.empty((n, 2, 4, 8, 128), dtype = torch.float16, device = "meta")
            attn.paged_attention, attn.attention = paged, torch.empty((4, 32, 1, n), device = "meta")
            attn._unsloth_graph_buffers = {(4, torch.float16, "cuda"): (paged, attn.attention)}

    def grow(self, kv_len):
        self.past = [
            tuple(
                kv[: kv_len - 1].permute(1, 2, 0, 3)
                for kv in layer.self_attn.paged_attention.unbind(1)
            )
            for layer in self.layers
        ]
        grew = self.P.before_cache_growth(self.model, self.layers, self.sw, kv_len, self.past)
        rows = {layer.self_attn.paged_attention.shape[0] for layer in self.layers}
        return grew, rows

    def lift(self, working = 1 << 29):
        """What generate() does before the prefill of 98 tokens + 1024 new ones."""
        first, last, kept = self.P._cache_rows(self.model, 4, 98, 1024)
        self.sw.__dict__[self.P._CALL] = (working, kept + last)
        need, lift_need = (
            int((working + self.P._kv_bytes(self.model, 4, n)) * self.P._MARGIN)
            for n in (last, first)
        )
        self.P._promote(self.model, self.sw, 0, need, lift_need)
        return need / GIB, lift_need / GIB


def test_layers_are_lifted_when_the_first_cache_fits(monkeypatch):
    """768 cache rows fit beside every layer; 1280 do not."""
    card = _Growing(monkeypatch, free = 3.2)
    need, lift_need = card.lift()
    assert round(lift_need, 2) == round((0.5 + 768 * 36 * card.ROW / GIB) * 1.1, 2) == 1.01
    assert round(need, 2) == round((0.5 + 1280 * 36 * card.ROW / GIB) * 1.1, 2) == 1.32
    assert card.sw.lifted
    # Rows an earlier generate left allocated are not needed twice.
    kept = _Growing(monkeypatch, free = 2.8, kept = 768)
    assert kept.P._cache_rows(kept.model, 4, 98, 1024) == (0, 512, 768)
    kept.lift()
    assert kept.sw.lifted


@pytest.mark.parametrize("free, stays", [(1.0, True), (0.6, False)])
def test_a_growing_cache_takes_the_lifted_layers_memory_only_when_it_must(monkeypatch, free, stays):
    card = _Growing(monkeypatch, free = 3.2)
    card.lift()
    card.rows(768)
    card.free = int(free * GIB)
    assert card.grow(767) == (False, {768}) and card.sw.lifted
    unlift = card.sw.unlift

    def give_back():
        card.free += 17 * card.sw.per  # 19 layers less the 2 slots they stream through
        return unlift()

    monkeypatch.setattr(card.sw, "unlift", give_back)
    assert card.grow(768) == (True, {1280}) and card.sw.lifted is stays
    # No view of the old cache may remain, or both caches would stay in memory.
    assert all(kv.shape == (4, 8, 767, 128) for layer in card.past for kv in layer)
    for layer, (keys, _) in zip(card.layers, card.past):
        assert keys.untyped_storage().nbytes() == layer.self_attn.paged_attention.nbytes
    if stays:
        return
    # The generate then streams, with as many layers on the card as the full cache leaves room for.
    (budget,) = card.sw.budgets
    room = int((GIB // 2 + (512 * 36 + 768) * card.ROW) * card.P._MARGIN)
    assert budget == card.free - room and sum(card.sw.card) == budget // card.sw.per > 0


@pytest.mark.parametrize("lifted", [True, False])
def test_running_out_of_memory_while_the_cache_grows_loses_no_token(monkeypatch, lifted):
    card = _Growing(monkeypatch, free = 3.2 if lifted else 2.4)
    card.lift()
    assert card.sw.lifted is lifted and any(card.sw.card)
    card.rows(768)
    real, calls = card.G.resize_decode_buffers, []

    def resize(attn, *args, **kwargs):
        calls.append(any(card.sw.card))
        if len(calls) == 6:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(attn, *args, **kwargs)

    monkeypatch.setattr(card.G, "resize_decode_buffers", resize)
    assert card.grow(768) == (True, {1280})
    assert calls == [True] * 6 + [False] * 31 and not any(card.sw.card)


@pytest.mark.parametrize("training", [False, True])
def test_one_repeated_generate_is_enough_to_plan_for_the_full_cache(mod, monkeypatch, training):
    # The decode graphs' fallback repeats a generate by itself: the next one must not fail again.
    sw = _LiftSwapper(layers = 8)
    model, log, redos = _Model(sw), _Log(sw), []
    monkeypatch.setattr(mod, "_eager_redos", lambda generic = True: len(redos))
    monkeypatch.setattr(mod, "_cache_rows", lambda *args: (0, 10**6, 0))
    monkeypatch.setattr(mod, "_held_rows", lambda model: 0)
    run = _host_generate(log)

    def generate(self, *args, **kwargs):
        if len(log) == 1:
            redos.append(1)
        output = run(self, *args, **kwargs)
        if (
            training
        ):  # unsloth_fast_generate returns to training itself, which gives the layers back.
            mod.demote_for_training(self)
        return output

    gen = mod.generate_with_decode_promote(generate)
    for _ in range(3):
        gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32)
        model.train()
    full = mod._kv_bytes(model, 1, 10**6)
    budget = 4 * GIB - int((mod._FLOOR_BYTES + full) * mod._MARGIN)
    assert log == [8, 8, budget // sw.per] and sw.budgets == [budget]


@pytest.mark.parametrize("lifted, reason", [(False, "block swap"), (True, None)])
def test_decode_graphs_take_a_lifted_model(lifted, reason):
    from unsloth.models import _decode_graphs

    layers = torch.nn.ModuleList([torch.nn.Identity()])
    layers._unsloth_block_swap = types.SimpleNamespace(lifted = lifted)
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(model_type = "llama")
    assert _decode_graphs._eligible(model, layers) == reason


def test_an_older_zoo_leaves_host_ram_layers_alone(mod):
    class Old(_HostSwapper):
        def promote_host_to_vram(self, budgets):
            raise AssertionError("no way to give these copies back apart from the training step's")

    sw = Old()
    model, log = _Model(sw), _Log(sw)
    gen = mod.generate_with_decode_promote(_host_generate(log))
    assert gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32) == "tokens"
    assert log == [0] and mod.cuda.calls == []


def test_the_swap_a_trainer_re_plan_installed_is_the_one_used(mod, monkeypatch):
    # The re-plan names the swap on the PEFT wrapper and layer list; generate() runs on the inner model.
    block_swap = pytest.importorskip("unsloth_zoo.block_swap")
    live, removed = _HostSwapper(), _HostSwapper()
    removed.blocks = []
    for stale in (removed, None):
        model, log = _Model(stale), _Log(live)
        layers = types.SimpleNamespace(_unsloth_block_swap = live)
        monkeypatch.setattr(block_swap, "offload_active", lambda: True)
        monkeypatch.setattr(block_swap, "find_decoder_layers", lambda m: layers)
        gen = mod.generate_with_decode_promote(_host_generate(log))
        assert (
            gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32)
            == "tokens"
        )
        assert log == [4]
        mod.demote_for_training(model)
        assert not any(live.card)


class _Experts:
    spare = prompt_peak = 0

    def __init__(self):
        self.prompts = []

    def prepare(self, tokens):
        self.prompts.append(tokens)


class _ExpertSwapper(_LiftSwapper):
    _experts = None
    has_stacks = True

    def lift_experts(self, budgets):
        if not self.has_stacks or self._experts is not None:
            return 0
        self._experts = _Experts()
        return len(self.card)

    def unlift(self):
        if self._experts is None:
            return super().unlift()
        self._experts = None
        return len(self.card)


def test_routed_experts_are_read_until_training_when_the_layers_do_not_all_fit(mod, capsys):
    sw = _ExpertSwapper(layers = 12)
    model, seen = _Model(sw), []
    gen = mod.generate_with_decode_promote(
        lambda self, *a, **k: seen.append(sw._experts) or "tokens"
    )
    for length in (10, 300):
        assert (
            gen(model, input_ids = torch.zeros(2, length, dtype = torch.long), max_new_tokens = 32)
            == "tokens"
        )
    assert seen[0] is seen[1] is sw._experts and seen[0].prompts == [600]
    assert callable(seen[0].spare) and not sw.lifted and sw.budgets == []
    assert mod.cached_experts(model) is sw._experts
    model.train()
    assert sw._experts is None and mod.cached_experts(model) is None
    assert (
        capsys.readouterr().out.count("experts each token is routed to in 12 offloaded layers") == 1
    )


class _LendingSwapper(_ExpertSwapper):
    def lift_experts(
        self,
        budgets,
        lend = False,
    ):
        n = super().lift_experts(budgets)
        if n:
            self._experts.asked, self._experts.calls = lend, []
            self._experts.lending = lambda on, calls = self._experts.calls: calls.append(on)
            self._experts.rest = lambda calls = self._experts.calls: calls.append("rest")
        return n


@pytest.mark.parametrize("rows, new, on", [(4, 256, True), (2, 256, False), (4, 63, False)])
def test_long_generates_of_several_rows_borrow_the_layers_on_the_card(mod, rows, new, on):
    sw = _LendingSwapper(layers = 12)
    model = _Model(sw)
    seen = []
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: seen.append(sw._experts) or "x")
    gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = new)
    assert seen[0].asked is on and seen[0].calls == [on] + ["rest"] * on
    gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 256)
    assert seen[1] is seen[0] and seen[0].calls[-1] is False


@pytest.mark.parametrize(
    "rows, top_k, experts, lends",
    [
        (4, 4, 64, False),
        (5, 4, 64, True),
        (16, 8, 128, True),
        (17, 8, 128, False),
        (32, 8, None, True),
    ],
)
def test_no_copies_of_experts_no_step_can_read_in_place(
    mod, monkeypatch, rows, top_k, experts, lends
):
    routed = pytest.importorskip("unsloth_zoo.temporary_patches.moe_routed")
    pytest.importorskip("unsloth_zoo.offloaded_experts")
    monkeypatch.setattr(routed, "nf4_slot_limit", lambda count: count)
    sw = _LendingSwapper(layers = 12)
    model = _Model(sw)
    text = types.SimpleNamespace(num_local_experts = experts, num_experts_per_tok = top_k)
    model.config.text_config = types.SimpleNamespace(**{**vars(model.config), **vars(text)})
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: "tokens")
    gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = 256)
    assert sw._experts.asked is lends and sw._experts.calls[0] is lends


def test_a_generate_in_the_range_gets_its_loan_after_one_outside_it(mod, monkeypatch):
    routed = pytest.importorskip("unsloth_zoo.temporary_patches.moe_routed")
    pytest.importorskip("unsloth_zoo.offloaded_experts")
    monkeypatch.setattr(routed, "nf4_slot_limit", lambda count: count)
    sw = _LendingSwapper(layers = 12)
    model = _Model(sw)
    model.config.num_experts, model.config.num_experts_per_tok = 64, 4
    seen = []
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: seen.append(sw._experts) or "x")
    for rows in (4, 4, 8, 4, 8):
        gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = 256)
    assert [e.asked for e in seen] == [False, False, True, True, True]
    assert seen[0] is seen[1] and seen[2] is seen[3] is seen[4]
    assert seen[4].calls == [True, "rest", False, True, "rest"]


@pytest.mark.parametrize("name", ["num_experts", "num_local_experts", "num_experts_per_tok"])
def test_sizes_that_differ_by_layer_keep_the_old_way(mod, name):
    pytest.importorskip("transformers.integrations.heterogeneity")
    pytest.importorskip("unsloth_zoo.offloaded_experts")
    from transformers import Qwen3MoeConfig

    sizes = dict(num_hidden_layers = 4, num_experts = 64, num_experts_per_tok = 4)
    same = types.SimpleNamespace(config = Qwen3MoeConfig(**sizes))
    assert not mod._reads_in_place(same, 4, {})
    mixed = Qwen3MoeConfig(**sizes, per_layer_config = {1: {name: 32}})
    assert mod._reads_in_place(types.SimpleNamespace(config = mixed), 4, {})


@pytest.mark.parametrize("top_k, experts", [(4, 64), (8, 128), (10, 512)])
def test_a_chain_of_layers_is_lent_exactly_when_the_reader_leaves_experts_in_place(
    mod, monkeypatch, top_k, experts
):
    routed = pytest.importorskip("unsloth_zoo.temporary_patches.moe_routed")
    offloaded = pytest.importorskip("unsloth_zoo.offloaded_experts")
    if not hasattr(offloaded.OffloadedExperts, "_placed_tables"):
        pytest.skip("this unsloth_zoo reads no experts in place")
    monkeypatch.setattr(
        routed, "prepare_stacked_nf4", lambda m: {k: {"w": m[k]} for k in ("gate_up", "down")}
    )
    monkeypatch.setattr(routed, "placed_nf4", lambda state, table: state)
    monkeypatch.setenv("UNSLOTH_MOE_ROUTED_KERNEL", "1")
    layers = []
    for _ in range(12):
        m = {k: torch.zeros(1) for k in ("gate_up", "down")}
        e = types.SimpleNamespace(module = m, experts = experts, params = list(m.values()))
        e.source, e.home = [object(), object()], "cpu"
        layers.append([e])
    reader = types.SimpleNamespace(layers = layers, tables = {})
    config = types.SimpleNamespace(num_experts = experts, num_experts_per_tok = top_k)
    model, placed = types.SimpleNamespace(config = config), 0
    for rows in range(1, 80):
        tables = offloaded.OffloadedExperts._placed_tables(reader, rows * top_k)
        assert mod._reads_in_place(model, rows, {}) is (tables is not None)
        placed += len(tables or ()) == len(layers)
    assert 0 < placed < 79


@pytest.mark.parametrize("why", ["disk", "cards"])
def test_disk_layers_and_several_cards_do_not_borrow(mod, why):
    sw = _LendingSwapper(layers = 12)
    if why == "disk":
        sw.blocks[3].disk = object()
    else:
        sw.blocks[3].home = torch.device("cuda", 1)
    seen = []
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: seen.append(sw._experts) or "x")
    gen(_Model(sw), input_ids = torch.zeros(4, 10, dtype = torch.long), max_new_tokens = 256)
    assert seen[0].asked is False and seen[0].calls == [False]


def test_the_ram_of_borrowed_layers_goes_back_before_the_next_generate(mod):
    sw = _LendingSwapper(layers = 12)
    model, seen = _Model(sw), []
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: seen.append(sw._experts) or "x")
    ids = torch.zeros(4, 10, dtype = torch.long)
    gen(model, input_ids = ids, max_new_tokens = 256)
    sw.lent_ram_is_needed = lambda: False
    gen(model, input_ids = ids, max_new_tokens = 256)
    sw.lent_ram_is_needed = lambda: len(seen) == 2
    gen(model, input_ids = ids, max_new_tokens = 256)
    assert seen[1] is seen[0] and seen[2] is not seen[1]


def test_borrowed_layers_come_back_after_an_error_and_an_interrupt(mod):
    sw = _LendingSwapper(layers = 12)
    model, calls = _Model(sw), []

    def generate(self, *args, **kwargs):
        calls.append(sw._experts.calls)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        mod.generate_with_decode_promote(generate)(
            model, input_ids = torch.zeros(4, 10, dtype = torch.long), max_new_tokens = 256
        )
    assert calls[0] == [True, "rest"]


@pytest.mark.parametrize("keyword", [False, True])
def test_an_export_after_a_generate_reads_whole_layers(monkeypatch, keyword):
    from unsloth import save

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    sw, seen = _ExpertSwapper(layers = 12), []
    sw.lift_experts({})
    model = _Model(sw)
    export = save._model_parallel_refuses_save("save_pretrained_merged")(
        lambda model: seen.append(sw._experts)
    )
    export(model = model) if keyword else export(model)
    assert seen == [None]


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth.save import patch_saving_functions

    config = LlamaConfig(
        vocab_size = 8,
        hidden_size = 8,
        intermediate_size = 8,
        num_hidden_layers = 1,
        num_attention_heads = 1,
    )
    return patch_saving_functions(LlamaForCausalLM(config))


def test_save_pretrained_of_a_whole_model_after_a_generate_reads_whole_layers(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model = _tiny_llama()
    model._unsloth_block_swap = sw = _ExpertSwapper(layers = 12)
    sw.lift_experts({})
    model.save_pretrained(tmp_path)
    assert sw._experts is None


@pytest.mark.parametrize("method", ["save_pretrained", "push_to_hub"])
def test_a_tensor_parallel_save_has_whole_layers_before_the_gather(monkeypatch, method):
    from unsloth import save
    from unsloth.models import tp_replica

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model, seen = _tiny_llama(), []
    model._unsloth_block_swap = sw = _ExpertSwapper(layers = 12)
    sw.lift_experts({})
    monkeypatch.setattr(save, "_is_unsloth_tensor_parallel", lambda model: True)
    monkeypatch.setattr(tp_replica, "collective_applies", lambda model: True)
    monkeypatch.setattr(tp_replica, "tp_collective", lambda *a, **k: seen.append(sw._experts))
    getattr(model, method)("name")
    assert seen == [None]


def test_save_pretrained_says_what_to_do_with_offloaded_gguf_experts(tmp_path):
    model = _tiny_llama()
    weight = torch.nn.Parameter(torch.empty(0), requires_grad = False)
    weight.packed_format = "gguf"
    model.experts = weight
    with pytest.raises(ValueError, match = "Use save_pretrained_merged"):
        model.save_pretrained(tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "platform, hip, value, on",
    [
        ("linux", None, None, True),
        ("linux", None, "0", False),
        ("linux", "7.2", None, False),
        ("win32", None, None, True),
        ("win32", None, "0", False),
        ("win32", "7.2", None, False),
        ("win32", "7.2", "1", True),
        ("darwin", None, None, False),
        ("linux", "7.2", "1", True),
    ],
)
def test_the_expert_cache_is_on_by_default_only_where_it_is_measured(
    mod, monkeypatch, platform, hip, value, on
):
    monkeypatch.setattr(mod.sys, "platform", platform)
    monkeypatch.setattr(mod.torch.version, "hip", hip, raising = False)
    if value is None:
        monkeypatch.delenv("UNSLOTH_DECODE_EXPERT_CACHE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DECODE_EXPERT_CACHE", value)
    assert mod._expert_cache_on() is on


@pytest.mark.parametrize("off", ["env", "no stacks", "all fit"])
def test_whole_layers_serve_the_generate_otherwise(mod, monkeypatch, off):
    sw = _ExpertSwapper(layers = 8 if off == "all fit" else 12)
    sw.has_stacks = off != "no stacks"
    if off == "env":
        monkeypatch.setenv("UNSLOTH_DECODE_EXPERT_CACHE", "0")
    model, seen = _Model(sw), []
    gen = mod.generate_with_decode_promote(
        lambda self, *a, **k: seen.append(sw._experts) or "tokens"
    )
    gen(model, input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32)
    assert (
        seen == [None]
        and sw.lifted is (off == "all fit")
        and (sw.budgets != []) is (off != "all fit")
    )


def test_a_larger_generate_takes_the_cache_first(mod, monkeypatch):
    sw = _ExpertSwapper(layers = 12)
    model = _Model(sw)
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: "tokens")
    ids = torch.zeros(1, 10, dtype = torch.long)
    gen(model, input_ids = ids, max_new_tokens = 32)
    reader, dropped, usable = sw._experts, [], mod._usable_bytes
    reader.drop_cache = lambda: dropped.append(1)
    # The cache holds the card; without it the generate fits again.
    monkeypatch.setattr(mod, "_usable_bytes", lambda *a: usable(*a) if dropped else 0)
    gen(model, input_ids = ids, max_new_tokens = 32)
    assert dropped == [1] and sw._experts is reader


@pytest.mark.parametrize("free, back", [(3, True), (2, False)])
def test_all_layers_return_when_a_smaller_generate_follows_a_large_one(
    mod, monkeypatch, free, back
):
    sw = _ExpertSwapper(layers = 12)
    model, usable = _Model(sw), mod._usable_bytes
    gen = mod.generate_with_decode_promote(lambda self, *a, **k: "tokens")
    ids = torch.zeros(1, 10, dtype = torch.long)
    gen(model, input_ids = ids, max_new_tokens = 32)
    reader = sw._experts
    rows = types.SimpleNamespace(numel = lambda: GIB // 4, itemsize = 1)
    layer = types.SimpleNamespace(experts = 8, row_bytes = [GIB // 16], cache = [rows])
    reader.layers, reader.scratch_stacks = [[layer]] * 12, {"cuda": 1}
    need = int(mod._floor_bytes(sw) * mod._MARGIN)
    monkeypatch.setattr(
        mod,
        "_usable_bytes",
        lambda *a: usable(*a) + 2 * GIB if sw._experts is None else free * GIB + need,
    )
    gen(model, input_ids = ids, max_new_tokens = 32)
    assert sw.lifted is back and sw._experts is (None if back else reader)


class _CountingSwapper(_ExpertSwapper):
    fragmented = False

    def __init__(self):
        super().__init__(layers = 12)
        self.copied = 0

    def lift(self, budgets):
        if self.fragmented:
            self.copied += self.per
            return 0, 0
        host, nbytes = super().lift(budgets)
        self.copied += nbytes
        return host, nbytes

    def lift_experts(self, budgets):
        made = super().lift_experts(budgets)
        if made:
            rows = types.SimpleNamespace(numel = lambda: 5 * GIB // 24, itemsize = 1)
            layer = types.SimpleNamespace(experts = 8, row_bytes = [GIB // 16], cache = [rows])
            self._experts.layers, self._experts.scratch_stacks = [[layer]] * 12, {"cuda": 1}
        return made

    def usable(self, *args):
        return int((2 if self.lifted else 5 if self._experts else 7) * GIB)


@pytest.fixture
def alternating(mod, monkeypatch):
    sw, clock = _CountingSwapper(), [0.0]
    monkeypatch.setattr(mod, "_usable_bytes", sw.usable)
    monkeypatch.setattr(mod, "_kv_bytes", lambda model, rows, tokens: rows * GIB)
    now = lambda: clock[0] + sw.copied / (6 * GIB)
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter = now))
    model, lasts = _Model(sw), [0.0]

    def generate(self, *args, **kwargs):
        clock[0] += lasts[0]
        return "tokens"

    gen = mod.generate_with_decode_promote(generate)

    def run(rows, seconds = 0.5):
        lasts[0] = seconds
        gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = 32)
        return sw.lifted and all(sw.card)

    run.sw, run.model = sw, model
    return run


def test_alternating_large_and_small_generates_copy_the_layers_once(alternating):
    assert [alternating(rows) for rows in (4, 1) * 5] == [False, True] + [False] * 8
    assert alternating.sw.copied == 6 * GIB


def test_all_layers_stay_for_the_small_generates_after_a_return(alternating):
    assert [alternating(rows) for rows in (4, 1, 1, 1, 1)] == [False] + [True] * 4
    assert alternating.sw.copied == 6 * GIB


def test_layers_return_again_once_small_generates_pay_for_the_copy(alternating):
    for rows in (4, 1, 4):
        alternating(rows)
    assert [alternating(1, 3.0), alternating(4), alternating(1, 3.0)] == [False] * 3
    assert [alternating(1, 3.0), alternating(1), alternating(1)] == [False, True, True]
    assert alternating.sw.copied == 12 * GIB


def test_a_return_that_fails_is_not_tried_at_every_generate(alternating):
    alternating(4)
    alternating.sw.fragmented = True
    first = alternating.sw._experts
    alternating(1)
    second = alternating.sw._experts
    assert second is not None and second is not first
    alternating(1)
    assert alternating.sw._experts is second


@pytest.mark.parametrize("failures", [1, 2])
def test_a_generate_that_runs_out_of_memory_beside_the_experts_keeps_fewer_of_them(
    mod, monkeypatch, failures
):
    sw = _ExpertSwapper(layers = 12)
    model, seen, asked, dropped = _Model(sw), [], [], []
    monkeypatch.setattr(
        mod, "_more_room_later", lambda on: asked.append(on) or contextlib.nullcontext()
    )
    monkeypatch.setattr(mod, "_drop_graphs", dropped.append)
    monkeypatch.setattr(mod, "_rng_state", lambda device: "start")
    states = []
    monkeypatch.setattr(mod, "_set_rng_state", states.append)

    def generate(self, *args, **kwargs):
        seen.append(None if sw._experts is None else sw._experts.spare("cuda"))
        if len(seen) <= failures:
            raise torch.OutOfMemoryError("card full")
        return "tokens"

    gen = mod.generate_with_decode_promote(generate)
    ids = torch.zeros(1, 10, dtype = torch.long)
    assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    # Each time with more memory left free, at last with whole layers.
    assert seen[1] < seen[0] and (seen[2:] == [None]) is (failures == 2)
    assert asked == [True, False] and dropped == [model]
    assert states == ["start"] * failures and mod._DISABLED[0] is (failures == 2)


@pytest.mark.parametrize(
    "tokens, takes, kept, rows",
    [(32, 1.5, 1.75, 2), (32, 0.1, None, 2), (4, 1.5, 1.25, 2), (32, 1.5, 1.75, 4)],
    ids = [
        "what it took and a little more",
        "never under the small reserve",
        "too few tokens to tell",
        "borrowed stacks are back before the count",
    ],
)
def test_the_next_generate_leaves_free_what_the_last_one_took_beside_the_experts(
    mod, monkeypatch, tokens, takes, kept, rows
):
    sw = _LendingSwapper(layers = 12)
    model, free, room = _Model(sw), [0], []
    monkeypatch.setattr(mod, "_card_free", lambda device: free[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    monkeypatch.setattr(mod, "_kv_bytes", lambda model, rows, length: rows * length * 1024)
    monkeypatch.setattr(
        mod,
        "_expert_cache_room",
        lambda model, rows, prompt_len, new_tokens, floor: room.append(floor) or (lambda device: 0),
    )
    hooks = []
    model.register_forward_hook = lambda hook: hooks.append(hook) or types.SimpleNamespace(
        remove = lambda: None
    )

    def generate(self, input_ids, **kwargs):
        experts, device = sw._experts, sw._experts.spare.__self__.device
        experts.slots, experts.per_slot, experts.stats = {device: 10}, {device: GIB // 10}, {}
        experts.first = types.SimpleNamespace(experts = 8, spill = [])
        experts.rest = lambda: experts.slots.update({device: 0})
        free[0] = 4 * GIB
        experts.spare(device)
        for i in range(tokens):
            free[0] = 3 * GIB - int(takes * GIB * min(1, (i + 1) / 16)) - rows * i * 1024
            hooks[-1](self, None, None)
        return torch.zeros(rows, input_ids.shape[-1] + tokens)

    gen = mod.generate_with_decode_promote(generate)
    for _ in range(2):
        gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = 64)
        model.train()
    assert room[0] == mod._FLOOR_BYTES
    want = mod._HOST_FLOOR_BYTES if kept is None else kept * GIB
    assert abs(room[1] - want) < GIB // 1000
    mod._after_out_of_memory(sw)
    assert mod._beside_floor(sw, rows) == 2 * mod._FLOOR_BYTES


@pytest.mark.parametrize("held", [None, "streamer", "past_key_values", "stopping_criteria"])
def test_a_repeated_generate_samples_the_same_tokens_and_keeps_nothing(mod, monkeypatch, held):
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, StoppingCriteriaList
    from unsloth.models import _decode_graphs, _decode_promote as real

    for name in ("_drop_graphs", "_more_room_later", "_replayable"):
        monkeypatch.setattr(mod, name, getattr(real, name))
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 16, num_hidden_layers = 2,
        num_attention_heads = 2, num_key_value_heads = 2, eos_token_id = None, pad_token_id = 0,
    )  # fmt: skip
    model = LlamaForCausalLM(config).eval()
    ids = torch.randint(1, 64, (2, 6))
    options = dict(input_ids = ids, max_new_tokens = 16, do_sample = True)
    torch.manual_seed(1)
    want = model.generate(**options)

    model._unsloth_block_swap = _ExpertSwapper(layers = 12)
    calls, failed, forward = [0], [], model.model.forward

    def fails_once(*args, **kwargs):
        calls[0] += 1
        out = forward(*args, **kwargs)
        if calls[0] == 6:
            failed.append(weakref.ref(out.last_hidden_state))
            raise torch.OutOfMemoryError("card full")
        return out

    model.model.forward = fails_once
    generate = lambda self, **kwargs: _decode_graphs.generate_with_fallback(
        self, type(self).generate.__get__(self), False, (), kwargs
    )
    caller = {
        "streamer": types.SimpleNamespace(put = lambda value: None, end = lambda: None),
        "past_key_values": DynamicCache(),
        "stopping_criteria": StoppingCriteriaList([lambda ids, scores, **kwargs: False]),
    }
    if held is not None:
        options[held] = caller[held]
    if held == "streamer":
        options["input_ids"] = ids[:1]
    torch.manual_seed(1)
    run = mod.generate_with_decode_promote(generate)
    if held is None:
        assert torch.equal(run(model, **options), want) and calls[0] == 6 + 16
    else:
        with pytest.raises(torch.OutOfMemoryError):
            run(model, **options)
        assert calls[0] == 6
    gc.collect()
    assert failed[0]() is None and not model._forward_hooks
    assert _decode_graphs.MORE_ROOM == [False]


@pytest.mark.parametrize("rows", [2, 4], ids = ["own", "borrowed"])
def test_every_layer_of_a_chain_keeps_its_cached_experts_in_later_rounds(mod, monkeypatch, rows):
    offloaded = pytest.importorskip("unsloth_zoo.offloaded_experts")
    if not hasattr(offloaded.OffloadedExperts, "rest"):
        pytest.skip("this unsloth_zoo borrows no layers")
    import numpy as np

    # The real reader in host RAM, with every size 1,024 times smaller.
    for name in ("_FLOOR_BYTES", "_HOST_FLOOR_BYTES", "_BESIDE_SPARE"):
        monkeypatch.setattr(mod, name, getattr(mod, name) // 1024)
    monkeypatch.setattr(mod, "_kv_bytes", lambda *args: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    cpu, card, taken, rounds = torch.device("cpu"), 4 * GIB // 1024, [0], []

    def reader():
        experts = offloaded.OffloadedExperts.__new__(offloaded.OffloadedExperts)
        experts.__dict__.update(
            np = np, blocks = [], stacks = [], lent = [], streams = {}, whole_bytes = {}, views = [],
            tables = {}, scratch_stacks = {}, borrowed = False, cached = False, top_k = 0,
            prompt_peak = 0, slots = {cpu: 0}, layers = [], stats = {"bytes": 0},
        )  # fmt: skip
        for _ in range(12):
            e = offloaded._Layer()
            e.module, e.experts, e.row_bytes, e.home = torch.nn.Identity(), 256, [2048], cpu
            e.lent, e.slot, e.cache, e.spill = False, np.full(256, -1), [], []
            e.owner = np.full(0, -1)
            experts.layers.append([e])
        experts.first = experts.layers[0][0]
        experts._placed_tables = lambda routes: []
        return experts

    class Swapper(_ExpertSwapper):
        def lift_experts(
            self,
            budgets,
            lend = False,
        ):
            if self._experts is None:
                self._experts = reader()
            return len(self.card)

    def free(*args):
        held = [t for (e,) in sw._experts.layers for t in e.cache] if sw._experts else []
        return card - sum(t.numel() * t.itemsize for t in held) - taken[0]

    monkeypatch.setattr(mod, "_card_free", free)
    monkeypatch.setattr(mod, "_usable_bytes", free)

    def generate(self, input_ids, **kwargs):
        taken[0] = 0
        sw._experts.make_cache(routes = 32)
        assert sw._experts.borrowed is (rows == 4)
        for i in range(32):
            taken[0] = min(i, 16) * 2**16
            self(torch.zeros(1, 2))
        rounds.append([len(e.owner) for (e,) in sw._experts.layers])
        taken[0] = 0
        return torch.zeros(rows, 10 + 32)

    sw = Swapper(layers = 12)
    model = _Model(sw)
    gen = mod.generate_with_decode_promote(generate)
    for _ in range(3):
        gen(model, input_ids = torch.zeros(rows, 10, dtype = torch.long), max_new_tokens = 64)
        model.train()
    assert min(rounds[0]) > 64 and min(rounds[1]) >= min(rounds[0]) and rounds[2] == rounds[1]


def test_layers_on_disk_always_keep_the_large_reserve(mod):
    sw = _ExpertSwapper(layers = 12)
    sw._disk_tier = object()
    for taken in (0, 4 * GIB):
        sw.__dict__[mod._BESIDE] = {2: taken}
        assert mod._beside_floor(sw, 2) == mod._FLOOR_BYTES


@pytest.mark.parametrize("why", ["experts in host RAM", "experts on disk", "no expert cache"])
def test_a_generic_redo_plans_only_the_cache_of_experts_in_host_ram(mod, monkeypatch, why):
    sw = _Swapper() if why == "no expert cache" else _ExpertSwapper(layers = 12)
    if why == "experts on disk":
        sw._disk_tier = object()
    redos = [0]
    monkeypatch.setattr(mod, "_eager_redos", lambda generic = True: redos[0] if generic else 0)

    def generate(self, *args, **kwargs):
        redos[0] += 1
        return "tokens"

    ids = torch.zeros(1, 10, dtype = torch.long)
    mod.generate_with_decode_promote(generate)(_Model(sw), input_ids = ids, max_new_tokens = 32)
    assert not mod._DISABLED[0]
    assert ("_unsloth_decode_floor" in sw.__dict__) is (why == "experts in host RAM")


def test_the_first_reserve_is_small_for_one_row_and_larger_for_more(mod):
    sw = _HostSwapper(layers = 4)
    # The first answer of a chat keeps the cache it had, several rows leave room for recording their graphs.
    assert mod._beside_floor(sw, 1) == mod._HOST_FLOOR_BYTES
    assert mod._beside_floor(sw, 8) == mod._FLOOR_BYTES
    mod._after_out_of_memory(sw)
    assert mod._beside_floor(sw, 1) == mod._beside_floor(sw, 8) == 2 * mod._FLOOR_BYTES
    # Once measured, only the bytes taken count.
    sw.__dict__[mod._BESIDE] = {1: GIB, 8: GIB // 8}
    assert mod._beside_floor(sw, 1) == GIB + mod._BESIDE_SPARE
    assert mod._beside_floor(sw, 8) == mod._HOST_FLOOR_BYTES
    assert mod._beside_floor(sw, 4) == 2 * mod._FLOOR_BYTES


def test_the_redo_of_the_generic_decode_graphs_counts_too(monkeypatch):
    from unsloth.models import _decode_graphs, _decode_promote, _generic_decode_graphs

    before = _decode_promote._eager_redos()
    monkeypatch.setattr(
        _generic_decode_graphs, "EAGER_REDOS", _generic_decode_graphs.EAGER_REDOS + 1
    )
    monkeypatch.setattr(_decode_graphs, "EAGER_REDOS", _decode_graphs.EAGER_REDOS + 1)
    assert _decode_promote._eager_redos() == before + 2


def test_an_error_the_caller_retries_with_more_room_is_not_redone_eagerly():
    from unsloth.models import _decode_graphs, _decode_promote, _generic_decode_graphs as generic

    model, calls = torch.nn.Linear(2, 2), []

    def generate(*args, **kwargs):
        calls.append(1)
        raise torch.OutOfMemoryError("card full")

    assert generic.redoable(model, {}, graphed = True)
    with _decode_promote._more_room_later(True):
        assert not generic.redoable(model, {}, graphed = True)
        with pytest.raises(torch.OutOfMemoryError):
            _decode_graphs.generate_with_fallback(model, generate, True, (), {})
    assert calls == [1] and _decode_graphs.MORE_ROOM == [False]
    _decode_promote._drop_graphs(model)  # nothing recorded: nothing to do


def test_a_model_that_runs_its_experts_past_their_module_generates_again_with_whole_layers(
    mod, capsys
):
    sw = _ExpertSwapper(layers = 12)
    model, seen = _Model(sw), []

    def generate(self, *args, **kwargs):
        seen.append(sw._experts is not None)
        if seen[-1]:
            sw.has_stacks = False  # BlockSwap declines from here on
            error = RuntimeError("past the module")
            error._unsloth_needs_whole_layers = True
            raise error
        return "tokens"

    gen = mod.generate_with_decode_promote(generate)
    ids = torch.zeros(1, 10, dtype = torch.long)
    for _ in range(2):
        assert gen(model, input_ids = ids, max_new_tokens = 32) == "tokens"
    assert seen == [True, False, False]
    # Not an out-of-memory: moving layers into spare memory stays on, with its usual margin.
    assert not mod._DISABLED[0] and "_unsloth_decode_floor" not in sw.__dict__
    assert "with whole layers" in capsys.readouterr().out


def test_other_errors_beside_the_experts_are_raised(mod):
    sw = _ExpertSwapper(layers = 12)

    def generate(self, *args, **kwargs):
        raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match = "something else"):
        mod.generate_with_decode_promote(generate)(
            _Model(sw), input_ids = torch.zeros(1, 10, dtype = torch.long), max_new_tokens = 32
        )


class _Recorder:
    """Stands in for the CUDA backend: a graph is the list of ops run while it was open."""

    def __init__(self):
        self.open, self.log = None, []

    def current_device(self):
        return 0

    def new_graph(self):
        ops = []
        return types.SimpleNamespace(ops = ops, replay = lambda: self.log.extend(ops))

    def begin_on(self, graph, pool, card):
        self.open = graph.ops

    def end_on(self, graph):
        assert self.open is graph.ops
        self.open = None

    def capturing(self):
        return self.open is not None

    def device(self, index):
        import contextlib
        return contextlib.nullcontext()


def test_a_captured_step_is_cut_where_it_copies_experts(monkeypatch):
    from unsloth.models import _generic_decode_graphs as GG

    backend = _Recorder()
    monkeypatch.setattr(GG, "_BACKEND", backend)
    experts, copied = types.SimpleNamespace(cut = None), []

    def step():
        for layer in range(2):
            backend.open.append(f"route {layer}")
            experts.cut(
                lambda layer = layer: (copied.append(layer), backend.log.append(f"copy {layer}"))
            )
            backend.open.append(f"experts {layer}")
        return "logits"

    segments, out = GG._record_between_fills(None, step, experts)
    assert out == "logits" and copied == [0, 1] and experts.cut is None and backend.open is None
    backend.log.clear()
    segments.replay()
    assert copied == [0, 1, 0, 1]
    assert backend.log == ["route 0", "copy 0", "experts 0", "route 1", "copy 1", "experts 1"]


def test_a_failed_capture_ends_its_graph(monkeypatch):
    from unsloth.models import _generic_decode_graphs as GG

    backend = _Recorder()
    monkeypatch.setattr(GG, "_BACKEND", backend)
    experts = types.SimpleNamespace(cut = None)

    def step():
        experts.cut(lambda: (_ for _ in ()).throw(ValueError("copy failed")))

    with pytest.raises(ValueError, match = "copy failed"):
        GG._record_between_fills(None, step, experts)
    assert backend.open is None and experts.cut is None


def test_a_reader_that_cannot_be_cut_keeps_the_step_eager(monkeypatch):
    from unsloth.models import _generic_decode_graphs as GG

    backend = _Recorder()
    backend.device_type = "cpu"
    monkeypatch.setattr(GG, "_BACKEND", backend)
    monkeypatch.setattr(GG, "_cache_reason", lambda cache: None)
    monkeypatch.setattr(GG, "_window_reason", lambda cache, n: None)
    monkeypatch.setattr(GG.KV, "needs_growth", lambda cache, n: False)
    model = torch.nn.Module()
    model._unsloth_block_swap = types.SimpleNamespace(blocks = [0], _experts = object())
    ids = torch.zeros(1, 1, dtype = torch.long)
    with torch.no_grad():
        for _ in range(2):  # the first forward is the prefill
            assert GG.decode_step(model, lambda **k: None, {"input_ids": ids}) is None
    assert any("cannot cut a graph" in reason for reason in GG.stats(model)["refusals"])


def test_experts_on_several_cards_keep_the_first_step_eager(monkeypatch):
    pytest.importorskip("triton")  # the step imports unsloth.kernels
    from unsloth.models import _generic_decode_graphs as GG

    backend = _Recorder()
    backend.device_type = "cpu"
    monkeypatch.setattr(GG, "_BACKEND", backend)
    monkeypatch.setattr(GG, "_cache_reason", lambda cache: None)
    monkeypatch.setattr(GG, "_window_reason", lambda cache, n: None)
    monkeypatch.setattr(GG.KV, "needs_growth", lambda cache, n: False)

    def fingerprint(model, state):
        state.others = (1,)
        return ("two cards",)

    monkeypatch.setattr(GG, "_fingerprint", fingerprint)
    model = torch.nn.Module()
    experts = types.SimpleNamespace(cut = None, serial = 1, many = lambda tokens: False)
    model._unsloth_block_swap = types.SimpleNamespace(blocks = [0], _experts = experts)
    ids = torch.zeros(1, 1, dtype = torch.long)
    with torch.no_grad():
        for _ in range(2):  # the first forward is the prefill
            assert GG.decode_step(model, lambda **k: None, {"input_ids": ids}) is None
    assert any("several cards" in reason for reason in GG.stats(model)["refusals"])


@pytest.mark.parametrize(
    "steps, room, enabled, expected",
    [(64, 26, "1", True), (4, 26, "1", False), (64, 80, "1", False), (64, 26, "0", False)],
)
def test_park_for_busy_expert_cache(mod, monkeypatch, steps, room, enabled, expected):
    sw = _ExpertSwapper(layers = 36)
    model, asked = _Model(sw), []
    unit = 36 * 1703936
    monkeypatch.setenv("UNSLOTH_PARK_FOR_EXPERT_CACHE", enabled)
    monkeypatch.setattr(mod, "_expert_cache_room", lambda *a: lambda d: room * unit)
    sw._unsloth_make_room = lambda n, **kw: asked.append((n, kw["max_bytes"]))
    monkeypatch.setattr(_Experts, "cached", False, raising = False)
    monkeypatch.setattr(_Experts, "first", types.SimpleNamespace(experts = 256), raising = False)
    monkeypatch.setattr(_Experts, "layers", [[_Experts.first]], raising = False)
    monkeypatch.setattr(_Experts, "per_slot", {"cuda": unit}, raising = False)
    monkeypatch.setattr(_Experts, "stats", {"bytes": 0}, raising = False)

    def generate(self, **kwargs):
        sw._experts.stats["bytes"] += (256 + steps * 12) * unit
        return "tokens"

    gen = mod.generate_with_decode_promote(generate)
    for i in range(2):
        assert not asked
        assert (
            gen(model, input_ids = torch.zeros(4, 128, dtype = torch.long), max_new_tokens = 128)
            == "tokens"
        )
        mod.demote_for_training(model)
    assert asked == ([(16 * unit, steps * unit)] if expected else [])
