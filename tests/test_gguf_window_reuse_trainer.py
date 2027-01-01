# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import itertools
import types

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
layer_major_stats = pytest.importorskip("unsloth_zoo.block_swap_layer_major").layer_major_stats

import unsloth  # noqa: F401
from unsloth.kernels import dequant_cache
from unsloth.kernels import gguf_reference as ref
from unsloth.models import _layer_major_ga as ga
from unsloth.models import _merged_accumulation as merge
from unsloth.models import _utils, gguf_packed

_utils.patch_gradient_accumulation_fix(transformers.Trainer)
CPU = torch.device("cpu")
WINDOW = dequant_cache._WindowGGUF
Q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
LAYERS, STEPS, LENGTHS = (
    4,
    5,
    (70, 100, 20),
)
ROWS = None


@pytest.fixture(autouse = True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _pack(weight):
    out, columns = weight.shape
    blocks = weight.detach().float().numpy().reshape(-1, 32)
    scale = (np.abs(blocks).max(1, keepdims = True) / 127).astype(np.float16)
    codes = np.clip(np.round(blocks / np.maximum(scale, 1e-7)), -127, 127).astype(np.int8)
    raw = np.concatenate([scale.view(np.uint8), codes.view(np.uint8)], 1)
    return torch.from_numpy(raw.reshape(out, ref.row_bytes(Q8_0, columns)).copy())


class _OneSlot:
    def __init__(
        self,
        layers,
        fail = None,
    ):
        self.indices, self.total = list(range(len(layers))), len(layers)
        self._tot = {"stall_ms": 0.0, "compute_ms": 0.0}
        self.fail, self.holds, self.addresses = fail, 0, []
        self.home, self.slots = [], {}
        seen = set()
        for layer in layers:
            own = {}
            for name, module in layer.named_modules():
                if isinstance(module, gguf_packed.UnslothGGUFLinear) and id(module) not in seen:
                    seen.add(id(module))
                    own[name] = (module.weight_packed, module.weight_packed.data)
                    self.slots.setdefault(name, torch.empty_like(module.weight_packed.data))
            self.home.append(own)

    def hold(self, index):
        self.holds += 1
        if self.fail is not None:
            self.fail(self, index)
        for name, (packed, home) in self.home[index].items():
            self.slots[name].copy_(home)
            packed.data = self.slots[name]
        self.addresses.append(self.home[index]["self_attn.o_proj.base_layer"][0].data_ptr())

    def unhold(self, index):
        for name, (packed, home) in self.home[index].items():
            packed.data = home
            self.slots[name].fill_(77)

    def _harvest(self):
        self._tot["stall_ms"] += 50.0
        self._tot["compute_ms"] += 100.0


def _model(dora):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = 256,
        max_position_embeddings = 256,
        use_cache = False,
    )
    config._attn_implementation = "eager"
    model = transformers.LlamaForCausalLM(config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, linear in list(parent.named_children()):
                if isinstance(linear, torch.nn.Linear):
                    packed = gguf_packed.UnslothGGUFLinear.from_packed(
                        _pack(linear.weight), Q8_0, linear.in_features, linear.out_features
                    )
                    setattr(parent, name, packed)
    model.model.layers[2].mlp.up_proj = model.model.layers[1].mlp.up_proj
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj"]
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, init_lora_weights = False, use_dora = dora, target_modules = names),
    )
    model.enable_input_require_grads()
    model.get_base_model()._unsloth_gguf_packed = model._unsloth_gguf_packed = True
    return model


def _collator():
    lengths = itertools.cycle(LENGTHS)

    def collate(rows):
        ids = torch.stack([r["input_ids"] for r in rows])[:, : next(lengths)]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

    return collate


def _train(
    tmp_path,
    monkeypatch,
    mode,
    reuse,
    dora = False,
    fail = None,
    peak = None,
    join = "0",
):
    windows = []

    class Window(WINDOW):
        def __init__(self, *args):
            super().__init__(*args)
            windows.append(self)

    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", mode)
    # One joined batch would take these steps before a window can.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_MERGE_MICRO_BATCHES", join)
    monkeypatch.setattr(dequant_cache, "_WINDOW_GGUF", None)
    monkeypatch.setattr(dequant_cache, "_WINDOW_GGUF_ENABLED", reuse)
    monkeypatch.setattr(dequant_cache, "_WindowGGUF", Window)
    monkeypatch.setattr(_utils, "_kept_outputs_step", lambda *args: True)
    monkeypatch.setattr(ga, "_peak_probe_end", lambda start: peak or {CPU: 0})
    monkeypatch.setattr(ga, "_usable_cuda_bytes", lambda device: 1 << 33)
    model = _model(dora)
    layers = model.get_base_model().model.layers
    swap = layers._unsloth_block_swap = _OneSlot(layers, fail)
    generator = torch.Generator().manual_seed(1)
    rows = [
        {"input_ids": torch.randint(0, 256, (max(LENGTHS),), generator = generator)}
        for _ in range(ROWS or STEPS * 6)
    ]
    trainer = transformers.Trainer(
        model = model,
        args = transformers.TrainingArguments(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 3,
            max_steps = STEPS,
            learning_rate = 1e-2,
            logging_steps = 1,
            report_to = [],
            save_strategy = "no",
            use_cpu = True,
            bf16 = True,
            optim = "adamw_torch",
            disable_tqdm = True,
        ),
        train_dataset = rows,
        data_collator = _collator(),
    )
    try:
        trainer.train()
    finally:
        assert dequant_cache._WINDOW_GGUF is None
        assert not any(w.entries or w.used for w in windows)
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    return weights, [h["loss"] for h in trainer.state.log_history if "loss" in h], swap, windows


def _same(a, b):
    assert a[1] == b[1]
    assert a[0].keys() == b[0].keys() and all(torch.equal(a[0][n], b[0][n]) for n in a[0])


@pytest.mark.parametrize("dora", [False, True])
def test_layers_that_share_a_slot_train_the_same(tmp_path, monkeypatch, dora):
    standard = _train(tmp_path, monkeypatch, "0", True, dora)
    before = _train(tmp_path, monkeypatch, "auto", False, dora)
    dequant_cache.STATS.clear()
    after = _train(tmp_path, monkeypatch, "auto", True, dora)
    _same(standard, before)
    _same(standard, after)
    assert not standard[3] and not before[3] and len(after[3]) == STEPS - 2
    assert len(set(after[2].addresses)) == 1
    assert dequant_cache.STATS["gguf_window_hits"] >= 7 * LAYERS * len(after[3])


JOINED, TWO, APART, LAYERWISE = "joined 3", "joined 2, 1 apart", "apart", "layer by layer"


@pytest.mark.parametrize(
    "fits,mode,slow,windows,paths",
    [
        (3, "auto", True, "run", [JOINED] * 5),
        (2, "auto", False, "run", [TWO] * 5),  # the copies hide: windows could not win
        # Two timed steps, then the windows' own two steps before the first window.
        (2, "auto", True, "run", [TWO] * 2 + [APART] * 2 + [LAYERWISE] * 3),
        (2, "auto", True, "short epochs", [TWO] * 2 + [APART] * 2 + [TWO] + [LAYERWISE] * 3),
        (2, "1", True, "run", [TWO] * 2 + [LAYERWISE] * 3),
        (2, "1", True, "are slower", [TWO] * 2 + [LAYERWISE] * 3 + [TWO] * 2),
        (2, "0", True, "are off", [TWO] * 5),
        (2, "auto", True, "copy as often", [TWO] * 5),
        (2, "auto", True, "do not fit", [TWO] * 2 + [APART] * 4 + [TWO] * 2),
        (2, "auto", True, "refuse", [TWO] * 2 + [APART] * 3 + [TWO] * 2),
        (1, "auto", True, "run", [APART] * 2 + [LAYERWISE] * 3),
    ],
)
def test_the_path_of_each_step(tmp_path, monkeypatch, fits, mode, slow, windows, paths):
    """Joined batches first; windows only where the link sets their pace and windows copy less often."""
    seen, joined, count = [], [], [layer_major_stats()["windows"]]
    clock = itertools.count(1)
    monkeypatch.setitem(globals(), "STEPS", len(paths))
    if windows == "short epochs":  # the fifth step has two micro-batches: one joined batch
        monkeypatch.setitem(globals(), "ROWS", 4 * 6 + 4)
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {CPU: 100 << 30})
    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, n: (80 if n <= fits else 97) << 30
    )
    # Each reading of the block swap's copy time is an hour after the last one, or it never moves.
    monkeypatch.setattr(merge, "_copy_ms", lambda state: next(clock) * 3.6e6 if slow else 0)
    monkeypatch.setattr(ga, "_instance_overrides", lambda trainer: None)
    monkeypatch.setattr(ga, "_untrusted_forward_hooks", lambda model: None)
    # Only the windows' own check has a measured peak: a dict without this estimate.
    monkeypatch.setattr(
        ga,
        "_fits",
        lambda m, l, s, peak = None, r = False: (
            not (windows == "copy as often" and len(s) == 3)
            and (windows != "do not fit" or peak == {CPU: 80 << 30}),
            1,
        ),
    )
    run_group, harvest, end = merge._run_group, _OneSlot._harvest, ga._timing_step_end

    def _run_group(trainer, inner, model, group, *args):
        joined.append(len(group))
        return run_group(trainer, inner, model, group, *args)

    def _harvest(self):
        harvest(self)
        self._tot["stall_ms"] -= 50.0 if windows == "refuse" else 0.0

    def _timing_step_end(trainer):
        end(trainer)
        state = trainer.__dict__.get("_unsloth_layer_major_timing")
        if state is not None and state["end"] is not None:
            state["end"] = state["t"] + (3600 if windows == "are slower" else 0)

    def on_step_end(self, args, state, control, **kwargs):
        ran = layer_major_stats()["windows"]
        assert ran == count[0] or not joined
        seen.append(
            LAYERWISE if ran > count[0] else {(): APART, (3,): JOINED, (2,): TWO}[tuple(joined)]
        )
        count[0] = ran
        joined.clear()

    monkeypatch.setattr(merge, "_run_group", _run_group)
    monkeypatch.setattr(_OneSlot, "_harvest", _harvest)
    monkeypatch.setattr(ga, "_timing_step_end", _timing_step_end)
    monkeypatch.setattr(transformers.PrinterCallback, "on_step_end", on_step_end, raising = False)
    trained = _train(tmp_path, monkeypatch, mode, True, join = "1")
    assert seen == paths
    if paths[-1] == LAYERWISE:
        # The same steps apart instead of layer by layer, after the same joined ones.
        draws = torch.get_rng_state()
        seen.clear()
        monkeypatch.setattr(merge, "_WINDOW_STEPS", 99)
        monkeypatch.setattr(ga, "_plan", lambda *args: (None, None, None))
        _same(trained, _train(tmp_path, monkeypatch, mode, True, join = "1"))
        assert seen == [APART if path == LAYERWISE else path for path in paths]
        assert torch.equal(draws, torch.get_rng_state())


@pytest.mark.parametrize("seconds,stays", [(7.0, True), (8.3, False)])
def test_one_disturbed_step_does_not_keep_slower_windows(monkeypatch, seconds, stays):
    """Another process slows one of the two timed steps on a fast link: the windows get a try, then must beat the other step."""
    kept = pytest.importorskip("unsloth_zoo.kept_outputs")
    monkeypatch.setattr(_utils._dequant_cache, "_KEPT", kept)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", "auto")
    copied = iter([23.5e3, 27.3e3])
    monkeypatch.setattr(merge, "_copy_ms", lambda state: next(copied))
    state = {"windows": True, "links": [], "ran": 0, "without": 0}
    merge._look_at_link(state, {"copy": 0.0}, 24.0)
    merge._look_at_link(state, {"copy": 23.5e3}, 7.2)
    assert state["windows"]
    trainer = types.SimpleNamespace(
        _unsloth_layer_major_ran = 3, _unsloth_layer_major_timing = {"win": [seconds] * 3}
    )
    trial = kept._STATE
    assert merge._left_to_windows(trainer, state) is stays
    # The kept outputs' trial starts over with the joined steps.
    assert (kept._STATE is trial) is stays


def _fail_in(step_holds, error):
    def fail(swap, index):
        if swap.holds == step_holds:
            raise error("test")

    return fail


@pytest.mark.parametrize("hold", [3, LAYERS + 2])
def test_a_rolled_back_window_keeps_nothing(tmp_path, monkeypatch, hold):
    standard = _train(tmp_path, monkeypatch, "0", True)
    rolled = _train(
        tmp_path, monkeypatch, "auto", True, fail = _fail_in(hold, torch.OutOfMemoryError)
    )
    _same(standard, rolled)
    assert len(rolled[3]) == 1


@pytest.mark.parametrize("hold", [3, LAYERS + 2])
def test_an_error_in_a_window_keeps_nothing(tmp_path, monkeypatch, hold):
    with pytest.raises(ValueError):
        _train(tmp_path, monkeypatch, "auto", True, fail = _fail_in(hold, ValueError))


def test_a_model_on_two_cards_keeps_nothing(tmp_path, monkeypatch):
    peak = {CPU: 0, torch.device("meta"): 0}
    assert not _train(tmp_path, monkeypatch, "auto", True, peak = peak)[3]


def test_compiled_code_takes_the_old_path(monkeypatch):
    linear = _model(False).get_base_model().model.layers[0].mlp.down_proj.base_layer
    x = torch.randn(200, linear.in_features).bfloat16()
    window = WINDOW(CPU, 1 << 30)
    counters = torch._dynamo.utils.counters
    counters.clear()
    compiled = torch.compile(linear, backend = "eager")
    with torch.no_grad():
        want = compiled(x)
        frames = dict(counters["stats"])
        window.begin()
        try:
            assert torch.equal(compiled(x), want) and not window.entries
            assert torch.equal(linear(x), want) and len(window.entries) == 1
        finally:
            window.finish()
    assert dict(counters["stats"]) == frames and not counters["graph_break"]


def test_callers_do_not_write_into_the_kept_weight(monkeypatch):
    monkeypatch.setattr(dequant_cache, "_WINDOW_GGUF", None)
    linear = _model(False).get_base_model().model.layers[0].mlp.down_proj.base_layer
    x = torch.randn(200, linear.in_features).bfloat16()
    window = WINDOW(CPU, 1 << 30)
    with torch.no_grad():
        want = linear(x)
        window.begin()
        try:
            linear(x).add_(1)
            linear.weight.zero_()
            state, delta = (
                linear.mxfp4_quant_state(),
                torch.ones(200, linear.out_features).bfloat16(),
            )
            state.matmul(x, state.packed, delta = delta).add_(1)
            state.dgrad_accum(delta, state.packed, torch.zeros_like(x))
            assert torch.equal(linear(x), want) and len(window.entries) == 1
            assert not delta.sub(1).any()
        finally:
            window.finish()
