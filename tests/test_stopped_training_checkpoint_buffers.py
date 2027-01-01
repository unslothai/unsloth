# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from __future__ import annotations

import functools
import gc
import os
import re
import sys
import traceback
import types
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import unsloth  # noqa: F401
from unsloth.models import _utils, rl
from unsloth.models.loader_utils import _release_traceback_locals
from unsloth.out_of_memory import is_out_of_memory
from unsloth_zoo import gradient_checkpointing as zoo_gc

from tests._card_errors import driver_error


def _wrapped(run, reset):
    source = open(rl.__file__, encoding = "utf-8").read()
    body = source[source.index("def prepare_for_training_mode(f):") :]
    body = body[: re.search(r"\n    return wrapper\n", body).end()]
    scope = dict(functools = functools, os = os, _unsloth_reset_stray_compile_cache = lambda self: None)
    scope["reset_unsloth_gradient_checkpointing_buffers"] = reset
    scope["_inside_training_step"] = _utils._inside_training_step
    scope.update(torch = torch, _unsloth_release_traceback_locals = _release_traceback_locals)
    scope["_unsloth_is_out_of_memory"] = is_out_of_memory
    exec(body, scope)
    return scope["prepare_for_training_mode"](run)


def _trainer():
    return types.SimpleNamespace(model = None, args = types.SimpleNamespace())


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError, SystemExit])
@pytest.mark.parametrize(
    "resets, wanted",
    [
        ([None], 1),
        ([RuntimeError("reset failed")], 1),
        ([KeyboardInterrupt(), None], 2),
        ([KeyboardInterrupt()] * 3, 3),
    ],
)
def test_a_stopped_run_frees_the_buffers_and_keeps_its_error(monkeypatch, error, resets, wanted):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    stop, calls = error("stopped"), []

    def reset():
        calls.append(1)
        outcome = resets[len(calls) - 1]
        if outcome is not None:
            raise outcome

    def run(self):
        raise stop

    trainer = _trainer()
    with pytest.raises(error) as caught:
        _wrapped(run, reset)(trainer)
    assert caught.value is stop and len(calls) == wanted
    assert not hasattr(trainer, "_unsloth_training_completed")


def test_several_processes_do_not_wait_for_the_gpu_after_an_error(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    calls = []

    def run(self):
        raise RuntimeError("one rank failed")

    with pytest.raises(RuntimeError, match = "one rank failed"):
        _wrapped(run, lambda: calls.append(1))(_trainer())
    assert calls == []


def test_a_finished_run_resets_once(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    calls, trainer = [], _trainer()
    assert _wrapped(lambda self: "metrics", lambda: calls.append(1))(trainer) == "metrics"
    assert calls == [1] and trainer._unsloth_training_completed


@pytest.mark.parametrize("unfinished", [0, 7])
def test_the_next_run_starts_an_unfinished_count_again(monkeypatch, unfinished):
    calls = []
    monkeypatch.setattr(zoo_gc, "CURRENT_GC_INDEX", unfinished, raising = False)
    monkeypatch.setattr(
        zoo_gc, "reset_unsloth_gradient_checkpointing_buffers", lambda: calls.append(1)
    )
    # The entry every Trainer.train() passes, plain Transformers included.
    _utils._unsloth_reset_stray_compile_cache(types.SimpleNamespace(model = types.SimpleNamespace()))
    assert len(calls) == (unfinished > 0)


def _stopped(trainer):
    def run(self):
        raise RuntimeError("inner run failed")

    with pytest.raises(RuntimeError, match = "inner run failed"):
        _wrapped(run, zoo_gc.reset_unsloth_gradient_checkpointing_buffers)(trainer)


@pytest.mark.parametrize("inner", [_utils._unsloth_reset_stray_compile_cache, _stopped])
@pytest.mark.parametrize("step", ["training_step", "_unsloth_training_step", "on_step_end"])
def test_a_run_inside_a_step_keeps_the_buffers_of_the_outer_backward(monkeypatch, inner, step):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    calls = []
    monkeypatch.setattr(zoo_gc, "CURRENT_GC_INDEX", 7, raising = False)
    monkeypatch.setattr(
        zoo_gc, "reset_unsloth_gradient_checkpointing_buffers", lambda: calls.append(1)
    )
    trainer = types.SimpleNamespace(model = types.SimpleNamespace(), args = types.SimpleNamespace())
    scope = {}
    exec(f"def {step}(run, trainer):\n    run(trainer)\n", scope)
    scope[step](inner, trainer)
    assert len(calls) == (step == "on_step_end")


def test_transformers_steps_are_recognised_by_name():
    from transformers import Trainer

    step = Trainer.training_step
    names = [step.__code__.co_name]
    while hasattr(step, "__wrapped__"):
        step = step.__wrapped__
        names.append(step.__code__.co_name)
    assert any("training_step" in name for name in names)


def _stopped_step(
    error,
    seen,
    cause = None,
):
    def forward():
        hidden = torch.ones(4)
        seen.append(weakref.ref(hidden))
        if cause is not None:
            try:
                raise cause
            except type(cause):
                raise error
        raise error

    def run(self):
        loss = torch.ones(2)
        seen.append(weakref.ref(loss))
        forward()

    return run


def _depth(error):
    return len(list(traceback.walk_tb(error.__traceback__)))


@pytest.mark.parametrize(
    "error, world, freed",
    [
        (KeyboardInterrupt(), "1", True),
        (torch.OutOfMemoryError("CUDA out of memory"), "1", True),
        (driver_error("out of memory"), "1", True),
        (ValueError("a mistake in a callback"), "1", False),
        (torch.OutOfMemoryError("CUDA out of memory"), "2", False),
    ],
)
def test_a_kept_traceback_does_not_keep_the_stopped_step(monkeypatch, error, world, freed):
    monkeypatch.setenv("WORLD_SIZE", world)
    seen = []
    try:
        _wrapped(_stopped_step(error, seen), lambda: None)(_trainer())
    except BaseException as caught:
        assert caught is error
    assert _depth(error) == 4 and len(seen) == 2
    assert [ref() is None for ref in seen] == [freed, freed]


def test_an_error_that_replaced_another_frees_both(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    error, cause, seen = KeyboardInterrupt(), RuntimeError("first"), []
    with pytest.raises(KeyboardInterrupt):
        _wrapped(_stopped_step(error, seen, cause), lambda: None)(_trainer())
    assert error.__context__ is cause and all(ref() is None for ref in seen)


@pytest.mark.parametrize("name", ["last_exc", "last_value"])
def test_the_next_run_frees_what_the_last_error_holds(monkeypatch, name):
    for key in ("last_exc", "last_value"):
        monkeypatch.setattr(sys, key, None, raising = False)
    error, seen = ValueError("a mistake in a callback"), []
    try:
        _stopped_step(error, seen)(None)
    except ValueError:
        pass
    monkeypatch.setattr(sys, name, error, raising = False)
    assert all(ref() is not None for ref in seen)
    _utils._unsloth_reset_stray_compile_cache(types.SimpleNamespace(model = types.SimpleNamespace()))
    assert all(ref() is None for ref in seen) and getattr(sys, name) is error and _depth(error) == 3


class _Stops(torch.nn.Module):
    def forward(self, hidden):
        raise KeyboardInterrupt


@pytest.mark.parametrize("hooked", [False, True])
@pytest.mark.parametrize("shown", [False, True])
def test_the_graph_before_the_stopped_module_goes(hooked, shown):
    module, seen = _Stops(), []
    if hooked:
        module.register_forward_pre_hook(lambda module, args: None)

    def run():
        hidden = torch.ones(4, requires_grad = True) * 2
        seen.append(weakref.ref(hidden))
        module(hidden)

    with pytest.raises(KeyboardInterrupt) as caught:
        run()
    error = caught.value
    if shown:
        for frame, _ in traceback.walk_tb(error.__traceback__):
            frame.f_locals
    assert seen[0]() is not None
    _release_traceback_locals(error)
    assert seen[0]() is None


def test_a_closure_of_the_user_still_works():
    kept = torch.ones(4, requires_grad = True) * 2

    def reward():
        if kept.sum() > 0:
            raise KeyboardInterrupt
        return kept

    with pytest.raises(KeyboardInterrupt) as caught:
        reward()
    _release_traceback_locals(caught.value)
    with pytest.raises(KeyboardInterrupt):
        reward()


class _Root(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, seen):
        ctx.mark = _Stops()
        seen.append(weakref.ref(ctx.mark))
        return hidden.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _stopped_with_graph(run, kept = None):
    seen = []

    def step():
        hidden = _Root.apply(torch.ones(4, requires_grad = True), seen)
        if kept is not None:
            kept.append(hidden)
        run(hidden)

    with pytest.raises(KeyboardInterrupt) as caught:
        step()
    assert seen[0]() is not None
    _release_traceback_locals(caught.value)
    gc.collect()
    return seen[0]() is None


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, hidden):
        return hidden + self.linear(hidden)


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("stage", ["trace", "backend", "guards"])
def test_a_stop_while_torch_compiles_a_layer_frees_the_graph_before_it(monkeypatch, stage, held):
    from torch._dynamo import guards, output_graph

    torch._dynamo.reset()
    stopped = []

    def stop():
        stopped.append(1)
        raise KeyboardInterrupt

    def backend(graph, inputs):
        return graph if stopped or stage != "backend" else stop()

    def stops_at(owner, name, call):
        real, calls = getattr(owner, name), []

        def counted(*args, **kwargs):
            calls.append(1)
            return stop() if len(calls) == call else real(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    if stage == "trace":
        stops_at(output_graph.SubgraphTracer, "create_graph_input", 1)
    elif stage == "guards":
        stops_at(guards.GuardBuilder, "get_guard_manager", 12)
    block, kept = _Block(), [] if held else None
    layer = torch.compile(block.forward, backend = backend)
    assert _stopped_with_graph(layer, kept) is not held
    assert not held or kept[0].grad_fn is not None
    assert stopped and torch.equal(layer(torch.ones(4)), block(torch.ones(4)))


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("reentrant", [False, True])
@pytest.mark.parametrize("stop_at", [1, 2, 3])
def test_a_stop_in_a_checkpointed_layer_frees_the_graph_before_it(stop_at, reentrant, held):
    calls = []

    class Layer(torch.nn.Module):
        def forward(self, hidden):
            hidden = hidden.sin()
            calls.append(1)
            if len(calls) == stop_at:
                raise KeyboardInterrupt
            return hidden.exp()

    layer = Layer()
    layer.register_forward_pre_hook(lambda module, args: None)

    def run(hidden):
        for _ in range(2):
            hidden = checkpoint(layer, hidden, use_reentrant = reentrant)
        hidden.sum().backward()

    kept = [] if held else None
    assert _stopped_with_graph(run, kept) is not held
    assert not held or kept[0].grad_fn is not None


@pytest.mark.parametrize("error", [KeyboardInterrupt, ValueError])
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("verdict", ["plain", "measure"])
@pytest.mark.parametrize("checkpointed", ["every layer", "the first layers", "no layer"])
def test_a_stop_in_a_compiled_block_frees_the_layers_before_it(
    monkeypatch, checkpointed, verdict, held, error
):
    """While a GPU run still times its first steps, each call of a block goes through functions of our own."""
    from unsloth.models import _block_compile as blocks

    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    measured = []
    monkeypatch.setattr(blocks, "_auto_observe", lambda *args: verdict)
    monkeypatch.setattr(blocks, "_auto_measure", lambda call, hidden: call())
    monkeypatch.setattr(blocks, "_quiet_probe", lambda: False)
    monkeypatch.setitem(blocks._CUDAGRAPH_STATE["auto"], "phase", "probe")
    measure = blocks._measure_saved
    monkeypatch.setattr(
        blocks, "_measure_saved", lambda *args: measured.append(1) or measure(*args)
    )

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear, self.stops = torch.nn.Linear(4, 4), False

        def forward(self, hidden_states):
            hidden_states = hidden_states + self.linear(hidden_states)
            if self.stops:
                raise error
            return hidden_states

    blocks._wrap(ToyDecoderLayer, {})
    activations, kept, layers = [], [] if held else None, [ToyDecoderLayer() for _ in range(6)]
    layers[4].stops = True
    count = {"every layer": 6, "the first layers": 3, "no layer": 0}[checkpointed]

    def step():
        hidden = torch.ones(1, 2, 4, requires_grad = True) * 2
        activations.append(weakref.ref(hidden))
        for index, layer in enumerate(layers):
            if index < count:
                hidden = checkpoint(layer, hidden, use_reentrant = False)
            else:
                hidden = layer(hidden)
            activations.append(weakref.ref(hidden))
            if held and index == 3:
                kept.append(hidden)

    with pytest.raises(error) as caught:
        step()
    assert measured and len(activations) == 5
    _release_traceback_locals(caught.value)
    gc.collect()
    if held:
        assert kept[0].grad_fn is not None
    else:
        assert all(ref() is None for ref in activations)
    layers[4].stops = False
    assert layers[4](torch.ones(1, 2, 4, requires_grad = True)).requires_grad


@pytest.mark.parametrize("module, freed", [("unsloth.models.any", True), ("my_script", False)])
def test_a_function_made_for_one_call_lets_go_of_the_graph_only_if_it_is_ours(module, freed):
    source = """
def run(hidden, weight):
    values = dict(rows = (hidden, 1))
    def call():
        if stops:
            raise KeyboardInterrupt
        return values
    def frozen():
        return weight
    made.extend([call, frozen])
    call()
"""
    scope = dict(__name__ = module, made = [], stops = True)
    exec(source, scope)
    weight = torch.nn.Parameter(torch.ones(1))
    assert _stopped_with_graph(lambda hidden: scope["run"](hidden, weight)) is freed
    scope["stops"] = False
    call, frozen = scope["made"]
    assert frozen() is weight
    if not freed:
        assert call()["rows"][0].grad_fn is not None


def test_tensors_in_frames_of_the_user_keep_their_graph():
    kept = torch.ones(4, requires_grad = True) * 2

    def step(batch):
        raise ValueError

    with pytest.raises(ValueError) as caught:
        step(dict(hidden = kept))
    _release_traceback_locals(caught.value)
    assert kept.grad_fn is not None


def test_an_input_of_a_failed_torch_call_stays_trainable(monkeypatch):
    monkeypatch.setattr(sys, "last_exc", None, raising = False)
    kept = torch.ones(4, requires_grad = True) * 2
    with pytest.raises(RuntimeError) as caught:
        torch.nn.Linear(3, 3)(kept)
    monkeypatch.setattr(sys, "last_value", caught.value, raising = False)
    _utils._unsloth_reset_stray_compile_cache(types.SimpleNamespace(model = types.SimpleNamespace()))
    assert kept.requires_grad and kept.grad_fn is not None


def _keeping_layers():
    planner = _utils._AutoCheckpointSkip(None, [])
    planner.sizing, planner.planned, planner.applied, planner.forward_count = (
        dict(target = (1, 8192)),
        20,
        20,
        20,
    )
    planner.count_for = lambda batch, tokens: 20 if tokens > 4096 else 28
    planner._fit_to_peak = planner._recount_offload = lambda: None
    planner._apply = lambda count: setattr(planner, "applied", count)
    planner.backward_seen = True
    trainer, layer = _trainer(), torch.nn.Identity()
    trainer.model = types.SimpleNamespace(_unsloth_auto_skip = planner)
    return trainer, planner, lambda n: planner._resize_pre_hook(layer, (torch.ones(1, n),), {})


@pytest.mark.parametrize(
    "error, backward",
    [
        (KeyboardInterrupt(), False),
        (
            torch.OutOfMemoryError("CUDA out of memory"),
            False,
        ),
        (ValueError("a mistake in compute_loss"), False),
        (ValueError("a mistake in a callback"), True),
    ],
)
def test_the_plan_that_keeps_layers_adapts_again_after_a_stop(monkeypatch, error, backward):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    trainer, planner, forward = _keeping_layers()

    def stopped(self):
        forward(8192)
        planner.backward_seen = backward
        raise error

    def train(run):
        wrapped = _wrapped(run, lambda: None)
        wrapped.__globals__["_unsloth_reset_stray_compile_cache"] = (
            _utils._unsloth_reset_stray_compile_cache
        )
        wrapped(trainer)

    with pytest.raises(type(error)):
        train(stopped)
    train(lambda self: forward(2048))
    assert planner.sizing is not None and planner.applied == 28


def test_a_nested_run_leaves_the_outer_step_waiting_for_its_backward():
    trainer, planner, forward = _keeping_layers()

    def training_step():
        forward(8192)
        _utils._unsloth_reset_stray_compile_cache(trainer)

    training_step()
    assert not planner.backward_seen


def _tiny_model(kind):
    import transformers

    torch.manual_seed(0)
    if kind == "whisper":
        sizes = dict(d_model = 16, encoder_layers = 2, decoder_layers = 2, num_mel_bins = 8)
        sizes.update(encoder_attention_heads = 2, decoder_attention_heads = 2)
        sizes.update(encoder_ffn_dim = 16, decoder_ffn_dim = 16, vocab_size = 64)
        sizes.update(max_source_positions = 10, max_target_positions = 16)
        sizes.update(pad_token_id = 0, bos_token_id = 1, eos_token_id = 2)
        sizes.update(decoder_start_token_id = 1, suppress_tokens = None, begin_suppress_tokens = None)
        model = transformers.WhisperForConditionalGeneration(transformers.WhisperConfig(**sizes))
        row = dict(input_features = torch.ones(8, 20).tolist(), labels = [5, 6, 7, 8])
        return model, row, model.model.decoder.layers
    sizes = dict(vocab_size = 64, hidden_size = 16, intermediate_size = 16, num_hidden_layers = 2)
    sizes.update(hidden_dropout_prob = 0.0, attention_probs_dropout_prob = 0.0)
    config = transformers.BertConfig(num_attention_heads = 2, num_labels = 3, **sizes)
    model = transformers.BertForSequenceClassification(config)
    return model, dict(input_ids = [5, 6, 7, 8], labels = 1), model.bert.encoder.layer


@pytest.fixture
def plain(monkeypatch, tmp_path):
    """A plain transformers Trainer, and a kernel that keeps the last error."""
    import transformers

    monkeypatch.delenv("WORLD_SIZE", raising = False)
    # By hand: after a failed test pytest deletes these itself, and monkeypatch would stop on that.
    names = ("last_exc", "last_value")
    before = {name: getattr(sys, name, None) for name in names}
    sys.last_exc = sys.last_value = None

    class Run:
        def __init__(self, kind):
            self.model, row, layers = _tiny_model(kind)
            self.rows, self.steps, self.stops, self.seen = [row] * 8, 0, None, []
            layers[0].register_forward_hook(self._root)
            layers[1].register_forward_pre_hook(self._stop)

        def _root(self, module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not hidden.requires_grad:
                return output
            hidden = _Root.apply(hidden, self.seen)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        def _stop(self, module, args):
            self.steps += 1
            if self.stops is not None and self.steps == 2:
                raise self.stops

        def trainer(
            self,
            steps = 3,
            **kwargs,
        ):
            args = transformers.TrainingArguments(
                output_dir = str(tmp_path),
                per_device_train_batch_size = 2,
                max_steps = steps,
                logging_steps = 1,
                report_to = "none",
                save_strategy = "no",
                use_cpu = True,
                disable_tqdm = True,
            )
            sets = dict(train_dataset = self.rows, eval_dataset = self.rows[:2])
            return transformers.Trainer(model = self.model, args = args, **sets, **kwargs)

        def stop(self, trainer, error):
            self.stops, self.steps = error, 0
            with pytest.raises(type(error)) as caught:
                trainer.train()
            self.stops = None
            sys.last_exc = sys.last_value = caught.value
            return self.held()

        def held(self):
            gc.collect()
            return self.seen[-1]() is not None

    yield Run
    for name in names:
        if before[name] is None:
            vars(sys).pop(name, None)
        else:
            setattr(sys, name, before[name])


_STOPS = [
    (KeyboardInterrupt(), False),
    (torch.OutOfMemoryError("CUDA out of memory"), False),
    (driver_error("out of memory"), False),
    (ValueError("a mistake in compute_loss"), True),
]


@pytest.mark.parametrize("error, held", _STOPS)
@pytest.mark.parametrize("kind", ["whisper", "classifier"])
def test_a_plain_trainer_frees_a_stopped_step(plain, kind, error, held):
    from transformers import TrainerCallback

    error = type(error)(*error.args)
    run = plain(kind)
    trainer = run.trainer()
    assert run.stop(trainer, error) is held
    # The stopped trainer stays usable.
    assert trainer.evaluate()["eval_loss"] > 0
    assert len(trainer.predict(run.rows[:2]).label_ids) == 2
    stopped = run.seen[-1]
    at_start = []

    class Look(TrainerCallback):
        def on_train_begin(self, *args, **kwargs):
            at_start.append(stopped() is None)

    trainer.add_callback(Look())
    assert trainer.train().global_step == 3
    assert at_start == [True]


def test_a_plain_trainer_leaves_an_error_to_the_debugger(plain):
    run = plain("classifier")
    run.stop(run.trainer(), ValueError("a mistake"))
    frames = [frame for frame, _ in traceback.walk_tb(sys.last_exc.__traceback__)]
    assert any("inputs" in frame.f_locals for frame in frames)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), ValueError("a mistake")])
def test_a_plain_trainer_in_a_callback_leaves_the_outer_run_alone(plain, monkeypatch, error):
    from transformers import TrainerCallback

    def losses(trainer):
        trainer.train()
        return [row["loss"] for row in trainer.state.log_history if "loss" in row]

    alone = losses(plain("classifier").trainer())
    inner, resets = plain("whisper"), []

    class Nested(TrainerCallback):
        def on_step_end(self, *args, **kwargs):
            inner.stop(inner.trainer(), error)
            inner.trainer(steps = 1).train()

    monkeypatch.setattr(
        zoo_gc, "reset_unsloth_gradient_checkpointing_buffers", lambda: resets.append(1)
    )
    assert losses(plain("classifier").trainer(callbacks = [Nested()])) == alone
    assert resets == []


def test_a_plain_trainer_without_a_stop_cleans_nothing(plain, monkeypatch):
    from unsloth.models import loader_utils

    calls = []
    monkeypatch.setattr(loader_utils, "_release_traceback_locals", calls.append)
    monkeypatch.setattr(
        zoo_gc, "reset_unsloth_gradient_checkpointing_buffers", lambda: calls.append("reset")
    )
    run = plain("classifier")
    trainer = run.trainer()
    trainer.train()
    trainer.evaluate()
    trainer.train()
    assert calls == []
