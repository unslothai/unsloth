# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import functools
import inspect
import os
import random
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pytest.importorskip("unsloth_zoo")
unsloth = pytest.importorskip("unsloth")

from unsloth.models import _layer_major_ga as ga
from unsloth.models import _merged_accumulation as merge

torch.set_num_threads(min(4, torch.get_num_threads()))
GIB = 1024**3
_TIME_BEGIN = merge._time_begin


class _Swap:
    def __init__(self):
        self.indices, self.total, self.resets = [1, 2], 4, 0
        self._tot = {"stall_ms": 0.0, "compute_ms": 0.0, "copy_ms": 0.0}

    def _harvest(self):
        pass

    def reset(self):
        self.resets += 1


def _model(dropout = 0.0, moe = False):
    torch.manual_seed(0)
    sizes = dict(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = 256,
        max_position_embeddings = 256,
        pad_token_id = 0,
    )
    if moe:
        cfg = transformers.Qwen3MoeConfig(
            **sizes, moe_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2, head_dim = 16
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    else:
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**sizes))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        lora_dropout = dropout,
        init_lora_weights = False,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = peft.get_peft_model(model, lora)
    model.enable_input_require_grads()
    return model


class _Data(torch.utils.data.Dataset):
    def __init__(self, n = 48):
        g = torch.Generator().manual_seed(1)
        self.rows = [
            torch.randint(3, 256, (8 + int(torch.randint(0, 24, (1,), generator = g)),), generator = g)
            for _ in range(n)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {"input_ids": self.rows[i]}


def _collate(rows):
    rows = [torch.as_tensor(r["input_ids"]) for r in rows]
    n = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), n, dtype = torch.long)
    mask = torch.zeros(len(rows), n, dtype = torch.long)
    for k, r in enumerate(rows):
        ids[k, : len(r)], mask[k, : len(r)] = r, 1
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


@pytest.fixture
def room(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", "0")
    monkeypatch.delenv(merge._ENV, raising = False)
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {torch.device("cpu"): 100 * GIB})
    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: count * GIB)
    monkeypatch.setattr(merge, "_time_begin", lambda state, step: None)
    # CPU training wraps the instance's step to trim the heap; a GPU run has no such wrapper.
    monkeypatch.setattr(ga, "_instance_overrides", lambda trainer: None)
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)
    assert transformers.Trainer.training_step._unsloth_merged_accumulation


def _train(
    tmp_path,
    on,
    monkeypatch,
    steps = 4,
    accumulate = 4,
    batch = 1,
    model = None,
    swap = None,
    base = None,
    resume = None,
    data = None,
    collate = None,
    packed = True,
    **extra,
):
    monkeypatch.setenv(merge._ENV, "1" if on else "0")
    model = model or _model()
    swap = swap or _Swap()
    layers = next(m for m in model.modules() if isinstance(m, torch.nn.ModuleList))
    layers._unsloth_block_swap = swap
    if packed:
        layers[0].register_buffer("codes", torch.zeros(1, dtype = torch.uint8), persistent = False)
    calls = []
    model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: calls.append(tuple(a[0].shape)) if model.training else None
    )
    ga_hooks = ga._untrusted_forward_hooks
    monkeypatch.setattr(ga, "_untrusted_forward_hooks", lambda m: None)
    kwargs = extra.pop("trainer_kwargs", {})
    args = transformers.TrainingArguments(
        output_dir = str(tmp_path / f"out{on}"),
        per_device_train_batch_size = batch,
        gradient_accumulation_steps = accumulate,
        max_steps = steps,
        learning_rate = 1e-3,
        logging_steps = extra.pop("logging", 1),
        report_to = [],
        save_strategy = extra.pop("save_strategy", "no"),
        use_cpu = True,
        seed = 0,
        optim = extra.pop("optim", "sgd"),
        disable_tqdm = True,
        include_num_input_tokens_seen = True,
        **extra,
    )
    T = type("T", (base or transformers.Trainer,), {})
    trainer = T(
        model = model,
        args = args,
        train_dataset = data or _Data(),
        data_collator = collate or _collate,
        **kwargs,
    )
    trainer.train(resume_from_checkpoint = resume)
    monkeypatch.setattr(ga, "_untrusted_forward_hooks", ga_hooks)
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    return weights, trainer, calls, swap


def _close(
    a,
    b,
    rtol = 1e-4,
):
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol = rtol, atol = 1e-6, msg = k)


def _logs(trainer, eval_too = False):
    return [
        {
            k: v
            for k, v in entry.items()
            if k in ("loss", "learning_rate", "epoch", "step", "num_input_tokens_seen", "eval_loss")
        }
        for entry in trainer.state.log_history
        if "loss" in entry or eval_too and "eval_loss" in entry
    ]


def _same_logs(
    a,
    b,
    eval_too = False,
):
    a, b = _logs(a, eval_too), _logs(b, eval_too)
    assert len(a) == len(b) and (a or eval_too)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        assert x == pytest.approx(y, rel = 1e-4)


@pytest.mark.parametrize("batch,accumulate,shapes", [(1, 4, (4,)), (2, 4, (8,)), (1, 3, (3,))])
def test_one_batch_trains_the_same(room, tmp_path, monkeypatch, capsys, batch, accumulate, shapes):
    w0, t0, c0, _ = _train(tmp_path, False, monkeypatch, batch = batch, accumulate = accumulate)
    assert (
        len(c0) == 4 * accumulate and "micro-batches of each step as" not in capsys.readouterr().out
    )
    w1, t1, c1, _ = _train(tmp_path, True, monkeypatch, batch = batch, accumulate = accumulate)
    assert [c[0] for c in c1] == list(shapes) * 4
    assert capsys.readouterr().out.count("micro-batches of each step as 1 batch") == 1
    _close(w0, w1)
    _same_logs(t0, t1)
    assert t0.state.global_step == t1.state.global_step == 4


@pytest.mark.parametrize(
    "fits,groups", [(8, [8]), (4, [4, 4]), (3, [3, 3, 2]), (2, [2] * 4), (1, [1] * 8)]
)
def test_as_many_as_fit(room, tmp_path, monkeypatch, capsys, fits, groups):
    # The margin takes 6.25 of the 100 GiB.
    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, count: (90 if count <= fits else 97) * GIB
    )
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, accumulate = 8, steps = 2)
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, accumulate = 8, steps = 2)
    assert [c[0] for c in calls] == groups * 2
    _close(w0, w1)
    _same_logs(t0, t1)
    out = capsys.readouterr().out
    assert ("GiB more GPU memory" in out) == (fits == 1)


@pytest.mark.parametrize("failing_call", [1, 2, 4])
def test_out_of_memory_repeats_the_step_the_users_way(
    room, tmp_path, monkeypatch, capsys, failing_call
):
    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, count: (90 if count <= 2 else 97) * GIB
    )
    count = [0]

    class Fails(transformers.Trainer):
        pass

    real = merge._run_group

    def run_group(trainer, inner, model, group, *args):
        count[0] += 1
        loss = real(trainer, inner, model, group, *args)
        if count[0] == failing_call:  # after the backward: its gradients are already there
            raise torch.OutOfMemoryError("CUDA out of memory")
        return loss

    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, data = _Data())
    monkeypatch.setattr(merge, "_run_group", run_group)
    w1, t1, calls, swap = _train(tmp_path, True, monkeypatch, data = _Data())
    assert count[0] == failing_call and swap.resets == 1
    assert "your own batch size" in capsys.readouterr().out
    _close(w0, w1)
    if failing_call == 1:
        assert all(torch.equal(w0[k], w1[k]) for k in w0)
    _same_logs(t0, t1)


@pytest.fixture
def pool(monkeypatch):
    """The real smart checkpointing with small buffers; its card and streams are the CPU."""
    from unsloth_zoo import gradient_checkpointing as pool

    class Slots(pool._PerDeviceSlots):
        def __getitem__(self, index):  # a CPU tensor's device has no index
            return super().__getitem__(index or 0)

        def __setitem__(self, index, value):
            super().__setitem__(index or 0, value)

    class Stream:
        wait_stream = wait_event = record_event = lambda self, *args: None

    values = dict(
        INITIAL_CPU_BUFFER_SIZE = 16,
        INITIAL_GPU_BUFFER_SIZE = 16,
        INITIAL_CPU_BUFFER_COUNT = 2,
        MINIMUM_SIZE = 0,
        CPU_INDEX = 0,
        CPU_BUFFERS = [torch.empty(16) for _ in range(2)],
        GPU_BUFFERS = Slots(1, lambda index: torch.empty(16)),
        GPU_BUFFERS_B = None,
        USE_DOUBLE_BUFFER = False,
        EXTRA_STREAMS = Slots(1, lambda index: Stream()),
        NEXT_BUFFER_SLOT = Slots(1, None),
        BACKWARD_PASS = True,
        FIRST_PASS = True,
        LAST_GC_INDEX = 0,
        CURRENT_GC_INDEX = 0,
        USE_UNSLOTH_GC = True,
        _keeps_on_device = lambda *args: False,
        _double_buffer_disabled = lambda: True,
        _compute_stream = lambda index: Stream(),
        torch_gpu_stream = lambda stream: contextlib.nullcontext(),
        _pinned_memory_disabled = lambda: True,
    )
    for name, value in values.items():
        monkeypatch.setattr(pool, name, value, raising = False)
    pool.NEXT_BUFFER_SLOT[0] = 0
    pool._reset_cpu_slots()
    yield pool
    pool._reset_cpu_slots()


def _smart_model(pool):
    model = _model()
    layers = next(m for m in model.modules() if isinstance(m, torch.nn.ModuleList))
    for module in model.modules():
        if hasattr(module, "_gradient_checkpointing_func"):
            module._gradient_checkpointing_func = functools.partial(
                pool.unsloth_offloaded_gradient_checkpoint, use_reentrant = True
            )
    return model, layers


def _held_bytes(pool):
    buffers = [b for b in (*pool.CPU_BUFFERS, *pool.GPU_BUFFERS) if b is not None]
    return sum(b.untyped_storage().nbytes() for b in buffers)


@pytest.mark.parametrize("where", ["forward", "backward", "later step"])
def test_a_failed_join_gives_its_checkpoint_buffers_back(room, tmp_path, monkeypatch, pool, where):
    """They kept the joined size for the rest of the run, and the failed forward's layers stayed counted."""
    held = []

    class Looks(transformers.TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            assert pool.LAST_GC_INDEX == 4 and pool.CURRENT_GC_INDEX == 0
            held.append(_held_bytes(pool))

    def train(on, failing_call = None):
        pool.reset_unsloth_gradient_checkpointing_buffers()
        held.clear()
        model, layers = _smart_model(pool)
        real, calls = layers[2].self_attn.forward, [0]

        def forward(*args, **kwargs):  # each batch calls it twice: the second call is the replay
            calls[0] += 1
            if calls[0] == failing_call:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(*args, **kwargs)

        layers[2].self_attn.forward = forward
        found = _train(
            tmp_path, on, monkeypatch, model = model, trainer_kwargs = {"callbacks": [Looks()]}
        )
        return *found, max(held[1:])

    w0, t0, _, _, apart = train(False)
    *_, joined = train(True)
    failing_call = {"forward": 1, "backward": 2, "later step": 3}[where]
    w1, t1, _, swap, again = train(True, failing_call)
    assert swap.resets == 1
    assert again <= apart < joined / 3
    _close(w0, w1)
    if where != "later step":
        assert all(torch.equal(w0[k], w1[k]) for k in w0)
    _same_logs(t0, t1)


@pytest.mark.parametrize("case", ["no error", "another error", "live graph", "older zoo"])
def test_checkpoint_buffers_are_left_alone(room, tmp_path, monkeypatch, pool, case):
    reset, resets = pool.reset_unsloth_gradient_checkpointing_buffers, []
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, model = _smart_model(pool)[0])
    reset()
    if case == "older zoo":
        monkeypatch.delattr(pool, "reset_unsloth_gradient_checkpointing_buffers")
    else:
        monkeypatch.setattr(
            pool, "reset_unsloth_gradient_checkpointing_buffers", lambda: resets.append(1)
        )
    x = torch.randn(4, 64, requires_grad = True)
    if case == "live graph":
        outer = pool.unsloth_offloaded_gradient_checkpoint(lambda t: t * t, x, use_reentrant = True)
    model, layers = _smart_model(pool)
    real, calls = layers[2].self_attn.forward, []

    def forward(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2 and case != "no error":
            message = "another error" if case == "another error" else "CUDA out of memory"
            raise (ValueError if case == "another error" else torch.OutOfMemoryError)(message)
        return real(*args, **kwargs)

    layers[2].self_attn.forward = forward
    w1, t1, _, swap = _train(tmp_path, True, monkeypatch, model = model)
    assert not resets and swap.resets == (case != "no error")
    _close(w0, w1)
    _same_logs(t0, t1)
    if case == "live graph":
        outer.sum().backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())


@pytest.mark.parametrize("error", [None, KeyboardInterrupt, ValueError])
@pytest.mark.parametrize("live", [True, False])
def test_a_plain_training_keeps_the_gradients_of_a_graph_from_before(
    room, tmp_path, monkeypatch, pool, live, error
):
    empty, x = _held_bytes(pool), torch.randn(4, 64, requires_grad = True)
    if live:
        outer = pool.unsloth_offloaded_gradient_checkpoint(lambda t: t * t, x, use_reentrant = True)
    model, layers = _smart_model(pool)
    real, calls = layers[2].self_attn.forward, []

    def forward(*args, **kwargs):
        calls.append(1)
        if error is not None and len(calls) == 3:
            raise error("stopped")
        return real(*args, **kwargs)

    layers[2].self_attn.forward = forward
    with contextlib.nullcontext() if error is None else pytest.raises(error):
        _train(tmp_path, False, monkeypatch, model = model)
    if live:
        outer.sum().backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())
    elif error is KeyboardInterrupt:
        assert _held_bytes(pool) <= empty and pool.CURRENT_GC_INDEX == 0


@pytest.mark.parametrize("graph", ["finished", "pending", "retained"])
def test_checkpoint_buffers_of_a_live_graph_stay(pool, graph):
    empty = _held_bytes(pool)
    x = torch.randn(4, 64, requires_grad = True)
    loss = pool.unsloth_offloaded_gradient_checkpoint(lambda t: t * t, x, use_reentrant = True).sum()
    if graph != "pending":
        loss.backward(retain_graph = graph == "retained")
    merge._checkpoint_buffers_again()
    if graph == "finished":
        assert _held_bytes(pool) <= empty and pool.LAST_GC_INDEX == 0
    else:
        loss.backward()
        torch.testing.assert_close(x.grad, (2 if graph == "pending" else 4) * x.detach())


def test_a_short_last_step_and_epochs(room, tmp_path, monkeypatch):
    kw = dict(steps = -1, num_train_epochs = 2, data = _Data(10))
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, **kw)
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, **kw)
    assert [c[0] for c in calls] == [4, 4, 2] * 2
    _close(w0, w1)
    _same_logs(t0, t1)


def test_checkpoints_from_before_resume(room, tmp_path, monkeypatch):
    whole, t0, _, _ = _train(
        tmp_path, False, monkeypatch, steps = 4, save_strategy = "steps", save_steps = 2
    )
    old = str(tmp_path / "outFalse" / "checkpoint-2")
    resumed, t1, calls, _ = _train(tmp_path, True, monkeypatch, steps = 4, resume = old)
    assert [c[0] for c in calls] == [4, 4]
    _close(whole, resumed)
    assert _logs(t0)[-1] == pytest.approx(_logs(t1)[-1], rel = 1e-4)


class _Substep(transformers.TrainerCallback):
    def on_substep_end(self, args, state, control, **kwargs):
        pass


def _with_z_loss():
    model = _model()
    model.config.z_loss_coefficient = 0.01
    return model


def _with_a_backward_hook():
    model = _model()
    layer = model.get_base_model().model.layers[1]
    layer.register_full_backward_hook(lambda module, inputs, outputs: None)
    return model


class _OwnLoss(transformers.Trainer):
    def compute_loss(self, *args, **kwargs):
        return super().compute_loss(*args, **kwargs)


@pytest.mark.parametrize(
    "kw,reason",
    [
        (lambda: dict(model = _model(dropout = 0.1)), "dropout"),
        (lambda: dict(base = _OwnLoss), "overrides"),
        (lambda: dict(trainer_kwargs = dict(callbacks = [_Substep()])), "on_substep_end"),
        (lambda: dict(label_smoothing_factor = 0.1), "label smoothing"),
        (
            lambda: dict(
                collate = lambda rows: {**_collate(rows), "pixel_values": torch.zeros(1, 3)}
            ),
            "images",
        ),
        (lambda: dict(model = _with_z_loss()), "z_loss_coefficient"),
        (lambda: dict(model = _with_a_backward_hook()), "a backward hook on"),
    ],
)
def test_what_keeps_them_apart(room, tmp_path, monkeypatch, capsys, kw, reason):
    calls = []
    monkeypatch.setattr(merge, "_run_group", lambda *a: calls.append(1))
    try:
        _train(tmp_path, True, monkeypatch, steps = 1, **kw())
    except (TypeError, ValueError):
        pass  # this text model takes no images: the verdict comes before its forward
    out = capsys.readouterr().out
    assert not calls and "micro-batches of each step apart" in out and reason in out


def _router_model(token_share = False):
    """`token_share`: Zoo weighs the router loss by tokens (True), nobody does (False), as installed (None)."""
    model = _model(moe = True)
    model.config.output_router_logits = True
    model.get_base_model().router_aux_loss_coef = 300.0
    # Checkpointed layers hand their router logits on without a gradient.
    model.gradient_checkpointing_disable()
    if token_share:
        pytest.importorskip("unsloth_zoo.cpu.ops").patch_cpu_router_aux_ga(model)
    weighed = merge._router_loss_scope(model)[1] is not None
    assert weighed or not token_share
    if weighed and token_share is False:
        pytest.skip("Zoo weighs the router loss of this class already")
    return model


@pytest.mark.parametrize("fits,shapes", [(4, [4]), (2, [2, 2]), (3, [3, 1])])
@pytest.mark.parametrize("token_share", [False, True])
def test_the_router_loss_is_summed_over_the_micro_batches(
    room, tmp_path, monkeypatch, token_share, fits, shapes
):
    monkeypatch.setattr(merge, "_sizes", lambda n: [fits])
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, model = _router_model(token_share))
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, model = _router_model(token_share))
    assert [c[0] for c in calls] == shapes * 4
    _close(w0, w1, rtol = 1e-3)
    _same_logs(t0, t1)
    monkeypatch.setattr(
        merge,
        "_router_loss_per_micro_batch",
        lambda original, group, parts: lambda *a: (
            parts.append([original(*a)] * len(group)) or sum(parts[-1])
        ),
    )
    w2, t2, _, _ = _train(tmp_path, True, monkeypatch, model = _router_model(token_share))
    with pytest.raises(AssertionError):
        _close(w0, w2, rtol = 1e-3)
    with pytest.raises(AssertionError):
        _same_logs(t0, t2)


def _copied(model, swap):
    swap._host_promoted = [0]
    swap.promote_host_to_vram = lambda budgets: (0, 0)
    swap.demote_host_promotions = lambda: (len(swap.__dict__.pop("_host_promoted")), 1 << 28)
    model._unsloth_block_swap = swap
    return dict(model = model, swap = swap)


@pytest.mark.parametrize("token_share", [False, True])
def test_a_joined_batch_runs_again_apart_when_a_later_micro_batch_is_full(
    room, tmp_path, monkeypatch, token_share
):
    monkeypatch.setattr(merge, "_sizes", lambda n: [3])
    w0, t0, _, _ = _train(tmp_path, True, monkeypatch, model = _router_model(token_share), steps = 2)
    model, rows, hooks = _router_model(token_share), [], []

    def full(grad):
        hooks.pop().remove()
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    def forward(module, args, out):
        rows.append(len(args[0]))
        if rows == [3, 1]:
            first = next(p for p in model.parameters() if p.requires_grad)
            hooks.append(first.register_hook(full))

    model.get_input_embeddings().register_forward_hook(forward)
    w1, t1, _, _ = _train(tmp_path, True, monkeypatch, steps = 2, **_copied(model, _Swap()))
    assert rows == [3, 1] + [1] * 4 + [3, 1]
    _close(w0, w1)
    _same_logs(t0, t1)


def test_a_running_joined_batch_leaves_the_measured_time_alone():
    trainer, seen = types.SimpleNamespace(), []
    state = trainer.__dict__[merge._STATE] = {"joined": 1.5, "pad": 0}
    group = [_collate([_Data()[i]]) for i in (0, 1)]
    model = _model()
    trainer.model = model

    def inner(trainer, *_):
        seen.append(merge.runs_joined(trainer))

    assert not merge.runs_joined(trainer)
    merge._run_group(trainer, inner, model, group, state, None, (), {})
    assert seen == [True] and not merge.runs_joined(trainer)
    assert state["joined"] == 1.5


@pytest.mark.parametrize("stops", [False, True])
def test_no_micro_batch_is_kept_after_training(room, tmp_path, monkeypatch, stops):
    monkeypatch.setattr(merge, "_sizes", lambda n: [2])
    trainers, seen = [], []

    class Seen(transformers.Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            trainers.append(self)

    class Step(transformers.TrainerCallback):
        def on_step_end(self, *args, **kwargs):
            seen.append(len(trainers[0].__dict__["_unsloth_earlier_micro_batches"][1]))
            if stops:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt) if stops else contextlib.nullcontext():
        _train(
            tmp_path, True, monkeypatch, steps = 2, base = Seen,
            trainer_kwargs = {"callbacks": [Step()]}, **_copied(_model(), _Swap()),
        )  # fmt: skip
    assert seen == ([4] if stops else [4, 4])
    for name in ("_unsloth_earlier_micro_batches", "_unsloth_last_micro_step"):
        assert name not in trainers[0].__dict__


@pytest.mark.parametrize("masked", [True, False])
def test_the_router_loss_of_a_joined_batch(masked):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func as fn

    g = torch.Generator().manual_seed(0)
    rows = [_Data()[i]["input_ids"] for i in range(6)]
    group = [_collate([{"input_ids": r} for r in rows[i : i + 2]]) for i in (0, 2, 4)]
    gates = [
        tuple(torch.randn(s["input_ids"].numel(), 8, generator = g) for _ in range(3)) for s in group
    ]
    masks = [s["attention_mask"] if masked else None for s in group]
    want = sum(fn(x, 8, 2, m) for x, m in zip(gates, masks))
    if masked:
        joined = merge.merge_micro_batches(group)
        width = joined["input_ids"].shape[1] + 5  # a compiled model pads the joined batch further
        mask = torch.nn.functional.pad(joined["attention_mask"], (0, 5))
        gate = tuple(
            torch.cat(
                [
                    torch.nn.functional.pad(
                        x[k].view(2, -1, 8), (0, 0, 0, width - s["input_ids"].shape[1]), value = 3.0
                    ).reshape(-1, 8)
                    for x, s in zip(gates, group)
                ]
            )
            for k in range(3)
        )
    else:
        mask, gate = None, tuple(torch.cat([x[k] for x in gates]) for k in range(3))
    calls = []
    got = merge._router_loss_per_micro_batch(fn, group, calls)(gate, 8, 2, mask)
    torch.testing.assert_close(got, want)
    assert len(calls) == 1 and len(calls[0]) == 3
    with pytest.raises(merge.NotMergeable):
        merge._router_loss_per_micro_batch(fn, group[:2], [])(gate, 8, 2, mask)


def _replace_scaler(monkeypatch, model, other):
    from unsloth.models import pp_native

    owner, name = model.get_base_model(), "unsloth_ga_scale_aux_loss"
    for fn in (owner.__dict__.get("forward"), type(owner).forward):
        while fn is not None:
            fn = getattr(fn, "__func__", fn)
            if name in fn.__code__.co_freevars:
                cell = fn.__closure__[fn.__code__.co_freevars.index(name)]
                monkeypatch.setattr(cell, "cell_contents", other)
            elif name in fn.__code__.co_names:
                monkeypatch.setitem(fn.__globals__, name, other)
            fn = getattr(fn, "__wrapped__", None)
    assert pp_native._forward_aux_scaler(owner) is other


def test_another_zoo_weighs_the_router_loss_its_own_way(room, tmp_path, monkeypatch, capsys):
    share = pytest.importorskip("unsloth_zoo.fused_losses.aux_loss")
    assert merge._router_loss_scope(_router_model(True))[1] is vars(share)
    right = share.unsloth_ga_scale_aux_loss
    others = {
        "no count": lambda aux, *a, **k: aux / 4,
        "another product": lambda *a, **k: right(*a, **k) ** 2,
    }
    for name, other in others.items():
        model = _router_model(True)
        with monkeypatch.context() as m:
            _replace_scaler(m, model, other)
            assert merge._router_loss_scope(model) is None, name
            _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 1, model = model)
            assert [c[0] for c in calls] == [1] * 4 and "a router loss" in capsys.readouterr().out
    with monkeypatch.context() as m:
        model = _router_model(True)
        m.delattr(share, "_local_count")
        assert merge._router_loss_scope(model) is None


def test_a_weight_under_an_unknown_name():
    model = _router_model()
    owner, plain = model.get_base_model(), type(model.get_base_model()).forward

    def scale_the_aux(x):
        return x / 4

    def forward(self, *args, **kwargs):
        out = plain(self, *args, **kwargs)
        out.loss = out.loss + scale_the_aux(out.aux_loss)
        return out

    forward.__wrapped__ = plain
    owner.forward = forward.__get__(owner)
    assert merge._router_loss_scope(model) is None


def test_the_router_metric_keeps_its_mean():
    trainer = type("T", (), {"_metrics": {"train": {"aux_loss": [2.0, 9.0]}}})()
    merge._spread_router_metric(trainer, 3)
    assert trainer._metrics["train"]["aux_loss"] == [2.0, 3.0, 3.0, 3.0]


def test_a_router_loss_out_of_reach_keeps_them_apart(room, tmp_path, monkeypatch, capsys):
    models = [_router_model() for _ in range(3)]
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, model = models.pop())
    monkeypatch.setattr(
        merge, "_router_loss_scope", lambda model: ({merge._ROUTER_LOSS: None}, None)
    )
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, model = models.pop())
    assert [c[0] for c in calls] == [4] + [1] * 16
    assert "computes elsewhere): this step starts again" in capsys.readouterr().out
    _close(w0, w1, rtol = 0)
    _same_logs(t0, t1)
    monkeypatch.setattr(merge, "_router_loss_scope", lambda model: None)
    _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 1, model = models.pop())
    assert [c[0] for c in calls] == [1] * 4 and "a router loss" in capsys.readouterr().out


def test_only_with_layers_in_ram(room, tmp_path, monkeypatch, capsys):
    swap = _Swap()
    swap.indices = []
    _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 1, swap = swap)
    assert [c[0] for c in calls] == [1] * 4 and "offload_layers" not in capsys.readouterr().out


@pytest.mark.parametrize("on,left", [(True, 13), (False, 10)])
def test_layers_that_move_to_the_card_leave_room_for_the_batch(
    room, tmp_path, monkeypatch, on, left
):
    """Promotion keeps 10 GiB free for one micro-batch; four of them as one batch need 3 GiB more."""
    from unsloth.models import _utils

    cpu, budgets = torch.device("cpu"), []
    monkeypatch.setattr(_utils, "_offload_free_bytes", lambda model, devices: {cpu: 100 * GIB})

    class Swap(_Swap):
        _unsloth_host_promoted_now = False

        def promote_host_to_vram(self, free):
            budgets.append(free[cpu] // GIB)
            return 0, 0

    swap, model = Swap(), _model()
    swap._unsloth_host_promotion_keep = 10 * GIB
    model._unsloth_block_swap = swap
    for _ in range(2):
        _, _, calls, _ = _train(tmp_path, on, monkeypatch, model = model, swap = swap, steps = 2)
        assert calls[0][0] == (4 if on else 1)
        assert swap._unsloth_host_promotion_keep == 10 * GIB
    assert budgets == [100 - left] * 2


class _Growing(_Swap):
    def __init__(
        self,
        room = 8,
        fails = None,
    ):
        super().__init__()
        self.room, self.fails, self.asked = room, fails, []

    def host_bytes(self):
        return len(self.indices) * 2 * GIB

    def more_layers(self, layers, reserve, free):
        left, picks = min(free.values()), []
        for i in (0, 3):
            if left < reserve and i not in self.indices and len(picks) * 2 < self.room:
                picks, left = [*picks, i], left + 2 * GIB
        return picks, dict.fromkeys(free, left)

    def extend(self, layers, picks):
        if self.fails:
            raise self.fails
        self.indices = sorted([*self.indices, *picks])
        return picks


@pytest.mark.parametrize(
    "need,auto,swap,per_step,in_ram",
    [
        # 100 GiB are free, 6.25 of them the margin; the key is the number of micro-batches.
        ({2: 95, 3: 200, 4: 200}, True, {}, [2, 2], 3),
        ({2: 90, 3: 95, 4: 95}, True, {}, [4], 3),
        ({2: 95, 3: 97, 4: 97}, True, {}, [4], 4),
        ({2: 90, 3: 200, 4: 200}, True, {}, [2, 2], 2),
        ({2: 90, 3: 90, 4: 90}, True, {}, [4], 2),
        ({2: 95, 3: 95, 4: 95}, False, {}, [1] * 4, 2),
        ({2: 95, 3: 95, 4: 95}, True, {"fails": RuntimeError("no RAM")}, [1] * 4, 2),
        ({2: 95, 3: 95, 4: 95}, True, {"room": 0}, [1] * 4, 2),
    ],
)
def test_more_layers_in_ram_for_a_larger_batch(
    room, tmp_path, monkeypatch, capsys, need, auto, swap, per_step, in_ram
):
    from unsloth.models import _utils

    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, count: need.get(count, 80) * GIB
    )
    monkeypatch.setattr(
        _utils, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * 2 * GIB
    )
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: 100 * GIB)
    model, swap = _model(), _Growing(**swap)
    monkeypatch.setattr(
        merge,
        "_usable",
        lambda model, layers: {torch.device("cpu"): (96 + 2 * len(swap.indices)) * GIB},
    )
    if auto:
        model._unsloth_offload_layers_auto = 2
    w0, _, _, _ = _train(tmp_path, False, monkeypatch, steps = 2)
    w1, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 2, model = model, swap = swap)
    assert [c[0] for c in calls] == per_step * 2 and len(swap.indices) == in_ram
    assert ("more layers" in capsys.readouterr().out) == (in_ram > 2)
    _close(w0, w1)


def test_a_run_stops_when_a_layer_lost_its_weights_in_the_move(room, tmp_path, monkeypatch):
    from unsloth.models import _utils
    from unsloth.models._int8_lora_offload import LayersLeftInRam

    class Loses(_Growing):
        def extend(self, layers, picks):
            next(
                p for p in layers[picks[0]].parameters() if not p.requires_grad
            ).data = torch.empty(0)
            raise ValueError("no host RAM")

    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: 95 * GIB)
    monkeypatch.setattr(_utils, "_auto_offload_host_bytes", lambda layers, picks: GIB)
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: 100 * GIB)
    model, swap = _model(), Loses()
    monkeypatch.setattr(merge, "_usable", lambda *args: {torch.device("cpu"): 100 * GIB})
    model._unsloth_offload_layers_auto = 2
    with pytest.raises(LayersLeftInRam, match = "no room to take 1 layers back"):
        _train(tmp_path, True, monkeypatch, steps = 2, model = model, swap = swap)


@pytest.mark.parametrize(
    "why", ["out of memory", "slower", "rows", "field", "second run", "joined"]
)
def test_layers_return_when_the_larger_batch_does_not_come(room, tmp_path, monkeypatch, why):
    from unsloth.models import _utils

    need = {2: 95, 3: 97, 4: 97}
    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, count: need.get(count, 80) * GIB
    )
    monkeypatch.setattr(
        _utils, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * 2 * GIB
    )
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: 100 * GIB)
    back = []

    class Swap(_Growing):
        blocks = property(lambda self: [types.SimpleNamespace(sizes = {"cuda:0": 2 * GIB})] * 4)

        def promote_host_to_vram(self, budgets):
            back.append((step[0], budgets))
            self.__dict__.setdefault("_host_promoted", []).append(0)

    step, model, swap = [0], _model(), Swap()
    model._unsloth_offload_layers_auto = 2
    monkeypatch.setattr(
        merge,
        "_usable",
        lambda model, layers: {torch.device("cpu"): (96 + 2 * len(swap.indices)) * GIB},
    )

    class Counts(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            step[0] = state.global_step

    real = merge._run_group
    if why == "out of memory":
        monkeypatch.setattr(
            merge, "_run_group", lambda *a: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA"))
        )
    elif why == "slower":

        def turn_off(trainer, inner, model, group, state, *args):
            state["next"] = 0
            return real(trainer, inner, model, group, state, *args)

        monkeypatch.setattr(merge, "_run_group", turn_off)
    elif why == "rows":
        monkeypatch.setattr(merge, "_PAD_TOKENS", 0)
    elif why == "field":
        monkeypatch.setattr(
            merge,
            "_check",
            lambda samples: (_ for _ in ()).throw(merge.NotMergeable("a field"))
            if swap.indices == [0, 1, 2, 3]
            else None,
        )
    kwargs = dict(trainer_kwargs = {"callbacks": [Counts()]}, steps = 7)
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, **kwargs)
    if why == "second run":
        assert back == []
        step[0] = 0
        monkeypatch.setattr(merge, "_blocker", lambda *args: "a reason")
        _train(tmp_path, True, monkeypatch, model = model, swap = swap, **kwargs)
    assert swap.indices == [0, 1, 2, 3]
    first = {"out of memory": 1, "slower": 1, "rows": 4, "field": 4, "second run": 0}.get(why)
    assert back == ([] if first is None else [(first, {"cuda:0": 4 * GIB})])
    assert not swap.__dict__.get("_host_promoted")


class _Returning(_Growing):
    def __init__(
        self,
        slots = 0,
        **kw,
    ):
        super().__init__(**kw)
        self.slots, self.back, self.refuses = slots, [], False

    blocks = property(lambda self: [types.SimpleNamespace(sizes = {"cuda:0": 2 * GIB})] * 4)

    def more_layers(self, layers, reserve, free):
        picks, left = super().more_layers(layers, reserve, free)
        return picks, {d: n - self.slots * GIB for d, n in left.items()}

    def promote_host_to_vram(self, budgets):
        self.back.append(budgets.get("cuda:0", 0) / GIB)
        self._host_vram_promoted_bytes = budgets.get("cuda:0", 0)
        self.__dict__.setdefault("_host_promoted", []).append(0)


@pytest.fixture
def returning(room, monkeypatch):
    from unsloth.models import _utils

    need = {2: 90, 4: 95}
    monkeypatch.setattr(
        merge, "_step_bytes", lambda trainer, model, count: need.get(count, 80) * GIB
    )
    monkeypatch.setattr(
        _utils, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * 2 * GIB
    )
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: 100 * GIB)

    def make(**kw):
        model, swap = _model(), _Returning(**kw)
        model._unsloth_offload_layers_auto = 2
        monkeypatch.setattr(
            merge,
            "_usable",
            lambda *args: {torch.device("cpu"): (96 + 2 * len(swap.indices)) * GIB},
        )
        return model, swap, need

    return make


@pytest.mark.parametrize("why", ["out of memory", "nearly full", "slower", "fit check"])
def test_the_batch_that_fitted_before_the_move_runs_again(returning, tmp_path, monkeypatch, why):
    model, swap, need = returning()
    run_group, first = merge._run_group, [4]
    kw = dict(steps = 5)
    if why == "out of memory":

        def run(trainer, inner, model, group, *args):
            if len(group) == 4:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return run_group(trainer, inner, model, group, *args)

        monkeypatch.setattr(merge, "_run_group", run)
        first = [1] * 4
    elif why == "nearly full":
        monkeypatch.setattr(
            merge, "_look_at_room", lambda state, _: state["size"] == 4 and state.update(next = 2)
        )
    elif why == "fit check":
        extend = swap.extend

        def extend_and_lose(*args):
            need[4] = 200
            return extend(*args)

        swap.extend, first = extend_and_lose, [2, 2]
    else:
        clock = [0.0]
        monkeypatch.setattr(merge, "_CONTROL_MIN_STEPS", 2)
        monkeypatch.setattr(merge, "_compile_epoch", lambda: 0)
        monkeypatch.setattr(merge, "_time_begin", _TIME_BEGIN)
        monkeypatch.setattr(merge, "time", types.SimpleNamespace(perf_counter = lambda: clock[0]))
        model.get_input_embeddings().register_forward_hook(
            lambda m, a, o: clock.__setitem__(0, clock[0] + (9 if a[0].shape[0] == 4 else 1))
        )
        first, kw["data"] = [4, 4] + [1] * 8, _Data()
        kw["data"].rows = [row[:8] for row in kw["data"].rows]
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, **kw)
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, model = model, swap = swap, **kw)
    assert [c[0] for c in calls] == first + [2] * (2 if why == "slower" else 8)
    assert swap.back == [2.0]
    _close(w0, w1)
    _same_logs(t0, t1)


class _Shrinking(_Returning):
    lifted = True

    def unlift(self):
        self.lifted = False

    def shrink(self, layers, less):
        if self.lifted or self.refuses:
            return []
        self.back.append(list(less))
        self.indices = [i for i in self.indices if i not in less]
        return less

    def demote_host_promotions(self):
        self.back.append("to RAM")
        self.__dict__.pop("_host_promoted")


@pytest.mark.parametrize("lost,out", [(0, True), (0.4, True), (1, False), ("refuses", False)])
@pytest.mark.parametrize("smaller", [False, True])
def test_a_failed_batch_leaves_the_swap_as_it_was_before_the_move(
    returning, tmp_path, monkeypatch, capsys, smaller, lost, out
):
    """Layers that only returned as copies stayed in the swap: more slots, no kept activations, 10% slower steps."""
    model, _, need = returning()
    swap = _Shrinking()
    if lost == "refuses":
        swap.refuses, lost = True, 0
    if not smaller:
        need[2] = 200
    monkeypatch.setattr(
        merge,
        "_usable",
        lambda *args: {
            torch.device("cpu"): (96 + 2 * len(swap.indices) - (lost if failed else 0)) * GIB
        },
    )
    run_group, failed, seen = merge._run_group, [], []

    def run(trainer, inner, model, group, *args):
        if len(group) == 4:
            failed.append(len(swap.indices))
            swap.__dict__["_host_promoted"] = [0]
            raise torch.OutOfMemoryError("CUDA out of memory")
        return run_group(trainer, inner, model, group, *args)

    monkeypatch.setattr(merge, "_run_group", run)
    plan = {"tokens": 4 * 64, "done": True, "after": 2, "seen": 64}
    monkeypatch.setattr(merge, "_int8_again", lambda model, bases: seen.append(bases))
    monkeypatch.setattr(merge, "_int8_bases", lambda layers, picks: ["a base"])
    layers = model.get_base_model().model.layers
    layers[0].__dict__["_unsloth_skip_checkpoint"] = True
    swap.__dict__[merge._MEASURED_PLAN] = plan
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, steps = 4)
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 4)
    _close(w0, w1)
    _same_logs(t0, t1)
    assert failed == [3] and [c[0] for c in calls][-1] == (2 if smaller else 1)
    assert swap.back[0] == "to RAM" and len(swap.back) == 2
    assert swap.back[1] == [0] if out else isinstance(swap.back[1], float)  # as copies in the swap
    assert swap.indices == ([1, 2] if out else [0, 1, 2])
    assert ("_unsloth_skip_checkpoint" in layers[0].__dict__) == out
    assert seen == ([["a base"]] if out else [])
    assert ("moved 1 layers back to the GPU" in capsys.readouterr().out) == out


def _moved(
    returning,
    monkeypatch,
    plan = None,
):
    """A swap whose larger batch is given up, and what its next step needs."""
    from unsloth.models import _utils

    model, _, _ = returning()
    swap, layers = _Shrinking(), model.get_base_model().model.layers
    swap.__dict__["_unsloth_host_promotion_run"] = object()
    if plan is not None:
        swap.__dict__[merge._MEASURED_PLAN] = plan
    layers[0].__dict__["_unsloth_skip_checkpoint"] = True
    free = {"now": 96}
    monkeypatch.setattr(
        merge,
        "_usable",
        lambda *args: {torch.device("cpu"): (free["now"] + 2 * len(swap.indices)) * GIB},
    )
    monkeypatch.setattr(_utils, "_gguf_planner_view", lambda model: contextlib.nullcontext())
    trainer = types.SimpleNamespace(model = model)
    state = {"swapper": swap, "layers": layers, "size": 0}
    assert merge._move_layers_for_a_larger_batch(state, trainer, model, layers, swap, 4, 2)
    assert swap.indices == [0, 1, 2]
    return trainer, state, free


@pytest.mark.parametrize("before,lost,out", [(3, 0, True), (3, 2, False), (0, 3, True)])
def test_the_optimizer_state_of_a_resumed_run_is_not_free_memory(
    returning, monkeypatch, before, lost, out
):
    """Counted twice, it hid memory that another process took since."""
    held = [before * GIB]
    monkeypatch.setattr(merge, "_optimizer_bytes", lambda trainer: held[0])
    trainer, state, free = _moved(returning, monkeypatch)
    held[0], free["now"] = 3 * GIB, 96 - lost
    merge._moved_layers_back(trainer, state)
    assert state["swapper"].indices == ([1, 2] if out else [0, 1, 2])


@pytest.mark.parametrize("plan", [None, {"tokens": 64, "done": True, "after": 2, "seen": 64}])
def test_layers_sent_to_ram_again_are_counted_again(returning, monkeypatch, plan):
    """Without the measured plan, the estimate of the first step was never repeated."""
    trainer, state, _ = _moved(returning, monkeypatch, plan)
    merge._moved_layers_back(trainer, state)
    assert ("_unsloth_host_promotion_run" in state["swapper"].__dict__) == (plan is not None)
    assert plan is None or (plan["done"], plan["after"]) == (False, None)


@pytest.mark.parametrize("kept,marked", [(None, True), ([0, 3], True), ([3], False)])
def test_a_planner_that_chose_again_keeps_its_choice(returning, monkeypatch, kept, marked):
    trainer, state, _ = _moved(returning, monkeypatch)
    if kept is not None:
        trainer.model._unsloth_auto_skip = types.SimpleNamespace(kept = kept)
    merge._moved_layers_back(trainer, state)
    assert ("_unsloth_skip_checkpoint" in state["layers"][0].__dict__) == marked


def test_a_failed_batch_gives_its_page_locked_memory_back(monkeypatch):
    """torch kept 3.7 GiB for copies of a size that the smaller batches never ask for."""
    from unsloth_zoo import saved_attention

    done = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: done.append("copies done"))
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: done.append("freed"), raising = False)
    monkeypatch.setattr(
        saved_attention, "release_saved_attention_host_pool", lambda: done.append("pool")
    )
    for full in (False, True):
        merge._apart_again(
            types.SimpleNamespace(), {"swapper": _Swap()}, {"counters": {}, "full": full}, _model()
        )
        assert done == (["pool", "copies done", "freed"] if full else [])


def test_the_measured_room_follows_the_smaller_batch(returning, monkeypatch):
    _, swap, _ = returning()
    plan = {"tokens": 400, "done": True, "after": 3, "seen": 400}
    swap._unsloth_host_promotion_keep = 25 * GIB
    swap.__dict__[merge._MOVED] = dict(
        layers = [1], held = 4 * GIB, more = 2 * GIB, size = 2, steps = 1, now = 0, before = 0, pool = 0
    )  # fmt: skip
    state = dict(
        size = 2, swapper = swap, keep = 10 * GIB, planned = (plan, 4), devices = [], layers = None, moved = True
    )
    trainer = types.SimpleNamespace(model = None, **{merge._STATE: state})
    merge._plan_step(trainer, [None], None)
    assert state["planned"] == (plan, 2) and plan["tokens"] == 200 and not plan["done"]
    assert plan["after"] is None and swap._unsloth_host_promotion_keep == 20 * GIB
    assert swap.back == [2.0]


def test_only_as_many_return_as_the_free_memory_holds(returning, tmp_path, monkeypatch):
    model, swap, need = returning()
    need.update({2: 200, 4: 97})
    usable, taken = merge._usable, [0]
    monkeypatch.setattr(
        merge, "_usable", lambda *args: {d: n - taken[0] * GIB for d, n in usable(*args).items()}
    )
    monkeypatch.setattr(merge, "_optimizer_bytes", lambda trainer: GIB // 2)

    def fail(*args):
        taken[0] = 104 - 80 - 1
        raise torch.OutOfMemoryError("CUDA")

    monkeypatch.setattr(merge, "_run_group", fail)
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 2)
    assert len(swap.indices) == 4 and swap.back == [1.5]


@pytest.mark.parametrize("done", [False, True])
def test_the_failed_batch_does_not_count_as_the_peak(monkeypatch, done):
    seen = []
    monkeypatch.setattr(merge, "_cards", lambda state: ["cuda:0"])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", seen.append)
    state = {"swapper": _Swap(), "planned": ({"tokens": 8, "done": done}, 4)}
    merge._apart_again(types.SimpleNamespace(), state, {"counters": {}}, _model())
    assert seen == ([] if done else ["cuda:0"])


def test_the_slots_of_a_larger_pool_are_not_given_twice(returning, tmp_path, monkeypatch):
    model, swap, need = returning(slots = 1)
    need.update({2: 200, 4: 96})
    monkeypatch.setattr(
        merge, "_run_group", lambda *a: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA"))
    )
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 2)
    assert len(swap.indices) == 4 and swap.back == [3.0]


def test_a_second_run_keeps_the_room_for_its_own_batch(returning, tmp_path, monkeypatch):
    model, swap, need = returning()
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 2)
    assert swap.back == [] and len(swap.indices) == 3
    need.update({1: 100.5, 2: 200, 4: 200})
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 2)
    assert swap.back == [0.5]


@pytest.mark.parametrize("why", ["accumulation 1", "turned off"])
def test_layers_return_in_a_second_run_that_joins_nothing(returning, tmp_path, monkeypatch, why):
    model, swap, _ = returning()
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 2)
    assert swap.back == [] and len(swap.indices) == 3
    on, n = (True, 1) if why == "accumulation 1" else (False, 4)
    _, _, calls, _ = _train(
        tmp_path, on, monkeypatch, model = model, swap = swap, steps = 2, accumulate = n
    )
    assert swap.back == [2.0] and [c[0] for c in calls] == [1] * 2 * n


def test_layers_return_when_the_masters_have_no_room(returning, tmp_path, monkeypatch, capsys):
    from unsloth.models import _qat_lora_merged_experts as masters

    model, swap, _ = returning()

    def refuses(model):
        raise MemoryError("no host RAM for the masters")

    monkeypatch.setattr(masters, "place_masters_for_offload", refuses)
    layers = model.get_base_model().model.layers
    for layer in layers:
        layer.__dict__["_unsloth_skip_checkpoint"] = True
    _train(tmp_path, True, monkeypatch, model = model, swap = swap, steps = 3)
    assert swap.back == [2.0] and "no host RAM for the masters" in capsys.readouterr().out
    assert [i for i in range(4) if "_unsloth_skip_checkpoint" not in layers[i].__dict__] == [0]


@pytest.mark.parametrize("error", [RuntimeError("no RAM"), None])
def test_int8_weights_are_made_again_when_no_layer_moves(returning, tmp_path, monkeypatch, error):
    from unsloth.models import gguf_packed

    model, swap, _ = returning(fails = error)
    if error is None:
        swap.extend = lambda layers, picks: []
    mlp = model.get_base_model().model.layers[0].mlp
    here, in_ram, seen = mlp.up_proj, mlp.down_proj, []
    here._unsloth_gguf_int8_ok = in_ram._unsloth_gguf_int8_ok = True
    in_ram._unsloth_gguf_packed_home = "cuda:0"
    monkeypatch.setattr(
        gguf_packed,
        "_drop_gguf_int8",
        lambda bases: [setattr(m, "_unsloth_gguf_int8_ok", False) for m in bases],
    )
    monkeypatch.setattr(
        gguf_packed,
        "prepare_gguf_int8",
        lambda m: seen.append([x.__dict__.get("_unsloth_gguf_int8_ok") for x in (here, in_ram)]),
    )
    _train(tmp_path, True, monkeypatch, steps = 1, model = model, swap = swap)
    assert [None, False] in seen


@pytest.fixture
def real_swap(returning, monkeypatch):
    """The BlockSwap of unsloth_zoo, with 2 micro-batches too large for the card until it has 4 layers."""
    block_swap = pytest.importorskip("unsloth_zoo.block_swap")

    class Anything:
        def __init__(self, *args, **kwargs):
            pass

        def query(self):
            return True

        def elapsed_time(self, other):
            return 0.0

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(block_swap, "_host_memory", lambda: (64 * GIB, 32 * GIB))
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    for name in ("Stream", "Event", "current_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, Anything)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 0)
    model, _, need = returning()
    need[2] = 95
    # Next to the real sizes of these layers, 2 GiB each would never pay.
    monkeypatch.setattr("unsloth.models._utils._auto_offload_host_bytes", lambda *args: 1)
    monkeypatch.setattr(merge, "_usable", lambda *args: {torch.device("cpu"): 100 * GIB})
    layers = model.get_base_model().model.layers
    swap = block_swap.BlockSwap(layers, [1, 2], prefetch_depth = 1, device = torch.device("cpu"))
    swap.more_layers = lambda layers, reserve, free: ([0, 3], dict.fromkeys(free, reserve))
    yield block_swap, model, layers, swap
    swap.remove()


@pytest.mark.parametrize("where", ["_check_host_fit", "pack", "_new_slot"])
def test_an_error_while_moving_leaves_no_layer_half_moved(real_swap, tmp_path, monkeypatch, where):
    block_swap, model, layers, swap = real_swap
    before = {n: p.detach().clone() for n, p in layers[0].named_parameters() if not p.requires_grad}
    owner = {"pack": block_swap._Block, "_new_slot": block_swap.BlockSwap}.get(where, block_swap)
    real, calls, handles = getattr(owner, where), [], list(swap.handles)

    def fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == (1 if where == "_check_host_fit" else 2):
            raise ValueError("no host RAM")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, where, fails)
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, steps = 2)
    w1, t1, sizes, _ = _train(tmp_path, True, monkeypatch, steps = 2, model = model, swap = swap)
    assert calls and [c[0] for c in sizes] == [1] * 8
    assert swap.indices == [1, 2] and swap.handles == handles
    now = dict(layers[0].named_parameters())
    assert all(torch.equal(now[n], p) for n, p in before.items())
    _close(w0, w1, rtol = 0)
    _same_logs(t0, t1)


@pytest.mark.parametrize("zoo", ["now", "before shrink"])
def test_runs_after_a_failed_batch_with_the_real_swap(real_swap, tmp_path, monkeypatch, zoo):
    """An evaluation follows the failed step, and the same process trains twice."""
    block_swap, model, layers, swap = real_swap
    if zoo == "before shrink":
        monkeypatch.delattr(block_swap.BlockSwap, "shrink", raising = False)
    elif not hasattr(swap, "shrink"):
        pytest.skip("this unsloth_zoo cannot shrink")
    failed, weight = [], layers[0].mlp.up_proj.weight.detach().clone()
    monkeypatch.setattr(
        merge, "_usable", lambda *args: {torch.device("cpu"): (96 + 2 * len(swap.indices)) * GIB}
    )

    def run(trainer, inner, model, group, *args):
        failed.append(list(swap.indices))
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(merge, "_run_group", run)
    kw = dict(steps = 3, eval_strategy = "steps", eval_steps = 1)
    kw["trainer_kwargs"] = {"eval_dataset": _Data()}
    plain = _model()
    for count in (1, 2):
        w0, t0, _, _ = _train(tmp_path, False, monkeypatch, model = plain, **kw)
        w1, t1, sizes, _ = _train(tmp_path, True, monkeypatch, model = model, swap = swap, **kw)
        assert {c[0] for c in sizes} == {1}
        assert swap.indices == ([1, 2] if zoo == "now" else [0, 1, 2, 3])
        assert zoo != "now" or torch.equal(layers[0].mlp.up_proj.weight, weight)
        _close(w0, w1, rtol = 0)
        _same_logs(t0, t1, eval_too = True)
        assert failed == [[0, 1, 2, 3]] * count


def test_no_layers_move_beyond_the_free_ram(room, tmp_path, monkeypatch):
    from unsloth.models import _utils

    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: (80 + 5 * count) * GIB)
    monkeypatch.setattr(
        _utils, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * 2 * GIB
    )
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: GIB)
    model, swap = _model(), _Growing()
    model._unsloth_offload_layers_auto = 2
    _train(tmp_path, True, monkeypatch, steps = 1, model = model, swap = swap)
    assert swap.indices == [1, 2]


def test_a_run_that_goes_back_leaves_the_room_of_one_micro_batch(room, tmp_path, monkeypatch):
    swap, seen = _Swap(), []
    swap._unsloth_host_promotion_keep = 10 * GIB

    def run_group(*args):
        seen.append(swap._unsloth_host_promotion_keep // GIB)
        raise torch.OutOfMemoryError("CUDA out of memory")

    class Look(transformers.TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            seen.append(swap._unsloth_host_promotion_keep // GIB)

    monkeypatch.setattr(merge, "_run_group", run_group)
    _train(tmp_path, True, monkeypatch, swap = swap, steps = 3, trainer_kwargs = dict(callbacks = [Look()]))
    assert seen == [13, 13, 10, 10]


def test_16_bit_layers_are_left_to_the_windows(room, tmp_path, monkeypatch, capsys):
    _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 1, packed = False)
    assert [c[0] for c in calls] == [1] * 4 and "offload_layers" not in capsys.readouterr().out


def test_too_little_room_left_makes_the_batches_smaller(room, tmp_path, monkeypatch, capsys):
    def look(state, before):
        if state["size"] == 4:
            state["next"] = 2

    monkeypatch.setattr(merge, "_look_at_room", look)
    w0, _, _, _ = _train(tmp_path, False, monkeypatch, steps = 3)
    w1, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 3)
    assert [c[0] for c in calls] == [4, 2, 2, 2, 2]
    _close(w0, w1)


def test_a_short_run_stays_as_one_batch(tmp_path, monkeypatch, capsys, room):
    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", "0")
    monkeypatch.setattr(ga, "_instance_overrides", lambda trainer: None)
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {torch.device("cpu"): 100 * GIB})
    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: count * GIB)
    monkeypatch.setattr(merge, "_compile_epoch", lambda: 0)
    clock = [0.0]
    monkeypatch.setattr(merge, "time", types.SimpleNamespace(perf_counter = lambda: clock[0]))
    monkeypatch.setattr(merge, "_copy_ms", lambda state: 0.0)
    real = merge._run_group

    def run_group(*args):
        clock[0] += 9.0
        return real(*args)

    monkeypatch.setattr(merge, "_run_group", run_group)
    _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 5)
    assert [c[0] for c in calls] == [4] * 5
    assert "apart from here on" not in capsys.readouterr().out


@pytest.mark.parametrize("merged,stays", [(1.0, True), (3.96, False), (9.0, False)])
def test_one_batch_that_is_not_faster_is_given_up(
    tmp_path, monkeypatch, capsys, room, merged, stays
):
    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", "0")
    monkeypatch.setattr(ga, "_instance_overrides", lambda trainer: None)
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {torch.device("cpu"): 100 * GIB})
    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: count * GIB)
    monkeypatch.setattr(merge, "_CONTROL_MIN_STEPS", 2)
    monkeypatch.setattr(merge, "_compile_epoch", lambda: 0)
    clock = [0.0]
    monkeypatch.setattr(merge, "time", types.SimpleNamespace(perf_counter = lambda: clock[0]))
    real = merge._run_group

    def run_group(*args):
        clock[0] += merged
        return real(*args)

    monkeypatch.setattr(merge, "_run_group", run_group)

    class Apart(transformers.Trainer):
        pass

    embed = _model()
    embed.get_input_embeddings().register_forward_hook(
        lambda m, a, o: clock.__setitem__(0, clock[0] + (1.0 if a[0].shape[0] == 1 else 0))
    )
    data = _Data()
    data.rows = [row[:8] for row in data.rows]
    _, _, calls, _ = _train(tmp_path, True, monkeypatch, steps = 7, model = embed, data = data)
    head = [4, 4] + [1] * 8
    assert [c[0] for c in calls] == head + ([4] * 3 if stays else [1] * 12)
    assert ("was not 2% faster" in capsys.readouterr().out) != stays


def test_the_link_alone_can_settle_the_timing(monkeypatch):
    state = {
        "timing": {"on": True, "merged": [], "apart": [], "controls": 0},
        "n": 4,
        "devices": [],
    }
    rows = [{"input_ids": torch.zeros(1, 8)} for _ in range(4)]
    monkeypatch.setattr(merge, "_compile_epoch", lambda: 0)
    monkeypatch.setattr(merge.time, "perf_counter", lambda: 4.0)
    for copy, on in ((900.0, True), (1100.0, False)):  # 4 s against 4 x 0.9 or 4 x 1.1 s of copies
        monkeypatch.setattr(merge, "_copy_ms", lambda s, c = copy: c)
        state["timing"]["on"] = True
        merge._time_end(
            None,
            state,
            {
                "t": 0.0,
                "epoch": 0,
                "copy": 0.0,
                "samples": rows,
                "groups": [rows],
                "control": False,
            },
        )
        assert state["timing"]["on"] is on


def test_groups_follow_the_padding():
    def rows(*lengths):
        return [{"input_ids": torch.zeros(1, n, dtype = torch.long)} for n in lengths]

    sizes = lambda *lengths, size = 4: [len(g) for g in merge._groups(rows(*lengths), size)]
    assert sizes(1000, 200, 900, 1000) == [4]
    assert sizes(8000, 100, 100, 100) == [1, 3]
    assert sizes(100, 100, 8000, 8000) == [2, 2]
    packed = [
        {**r, "packed_seq_lengths": torch.tensor([r["input_ids"].shape[1]])}
        for r in rows(8000, 100)
    ]
    assert [len(g) for g in merge._groups(packed, 2)] == [2]


def test_int8_only_where_each_micro_batch_alone_would_use_it():
    from unsloth.kernels import int8_lora

    least = int8_lora._MIN_ROWS
    rows = lambda *lengths: [{"input_ids": torch.zeros(1, n, dtype = torch.long)} for n in lengths]
    used = lambda *lengths: len(lengths) * max(lengths) >= least * merge._int8_rows(rows(*lengths))
    assert not used(least // 2, least // 2, least // 2, least // 2)
    assert used(least, least + 5)
    assert not used(least + 5, least - 5)
    assert int8_lora.JOINED == [1]


@pytest.mark.parametrize("tokens,int8", [(1024, False), (2047, False), (2048, True), (2600, True)])
def test_a_chain_of_packed_gguf_layers_keeps_its_kernel(monkeypatch, tokens, int8):
    from unsloth.kernels import int8_lora
    from unsloth.models import gguf_packed

    monkeypatch.setattr(int8_lora, "_MIN_ROWS", 2048)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gguf_packed.GgufInt8PackedState, "_codes", lambda self: (None, None))
    chain = []
    for _ in range(6):
        state = object.__new__(gguf_packed.GgufInt8PackedState)
        state.module, state.fp16_only = torch.nn.Module(), False
        chain.append(state)
    group = [{"input_ids": torch.zeros(1, tokens, dtype = torch.long)} for _ in range(4)]
    decide = lambda rows: [s._int8(torch.empty(1, rows, 8, dtype = torch.bfloat16)) for s in chain]
    apart = decide(tokens)
    seen = []

    def inner(trainer, model, merged, items):
        seen.append(decide(merged["input_ids"].numel()))
        with monkeypatch.context() as m:
            m.setattr(gguf_packed, "_compiling", lambda: True)
            seen.append(decide(merged["input_ids"].numel()))
        for s in chain:
            s.module.__dict__["_unsloth_gguf_packed_home"] = torch.device("cuda")
        seen.append(decide(merged["input_ids"].numel()))

    monkeypatch.setattr(merge, "_router_loss_on", lambda *a: False)
    for sample in group:
        sample["labels"] = sample["input_ids"]
    merge._run_group(types.SimpleNamespace(), inner, None, group, {"pad": 0}, 1, (), {})
    assert apart == seen[0] == [int8] * 6
    assert seen[1] == seen[2] == [True] * 6
    assert int8_lora.JOINED == [1]


def _trl_collator(**kwargs):
    trl = pytest.importorskip("trl.trainer.sft_trainer")
    cls = getattr(trl, "DataCollatorForLanguageModeling", None)
    if cls is None or "padding_free" not in inspect.signature(cls).parameters:
        pytest.skip("this TRL has no padding-free collator")
    return cls(pad_token_id = 0, **kwargs)


@pytest.mark.parametrize("padding_free", [False, True])
@pytest.mark.parametrize("per", [1, 2])
def test_joined_batches_are_what_the_collator_builds(padding_free, per):
    collator = _trl_collator(padding_free = padding_free)
    g = torch.Generator().manual_seed(0)
    rows = []
    for n in (9, 30, 17, 5, 21, 21, 40, 3):
        ids = torch.randint(3, 256, (n,), generator = g).tolist()
        rows.append({"input_ids": ids, "labels": [-100] * 2 + ids[2:]})
    parts = [collator(rows[i : i + per]) for i in range(0, len(rows), per)]
    if padding_free and "cu_seq_lens_q" not in parts[0]:
        if per > 1 or "attention_mask" not in parts[0]:
            with pytest.raises(merge.NotMergeable):
                merge.merge_micro_batches(parts)
            return
        collator = _trl_collator(padding_free = False)
    joined, whole = merge.merge_micro_batches(parts), collator(rows)
    assert joined.keys() == whole.keys()
    for key, value in whole.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(joined[key], value) and joined[key].dtype == value.dtype, key
        else:
            assert joined[key] == value, key


def test_flattened_rows_beside_a_mask_stay_apart():
    def row(*lengths, left = 0):
        n = left + sum(lengths)
        positions = [torch.zeros(left, dtype = torch.long)] + [torch.arange(k) for k in lengths]
        ids, mask = torch.ones(1, n, dtype = torch.long), torch.ones(1, n, dtype = torch.long)
        mask[0, :left] = 0
        return dict(
            input_ids = ids, labels = ids, attention_mask = mask, position_ids = torch.cat(positions)[None]
        )  # fmt: skip

    with pytest.raises(merge.NotMergeable, match = "document lengths"):
        merge.merge_micro_batches([row(6), row(4, 3)])
    joined = merge.merge_micro_batches([row(6), row(4, left = 3)])
    assert joined["position_ids"].tolist() == [[0, 1, 2, 3, 4, 5, 0], [0, 0, 0, 0, 1, 2, 3]]


def test_unsloth_document_lengths_are_joined():
    parts = []
    for own in ([4, 3], [6]):
        n = sum(own)
        ids = torch.arange(1, n + 1)[None]
        position_ids = torch.cat([torch.arange(k) for k in own])[None]
        parts.append(
            dict(
                input_ids = ids,
                labels = ids.clone(),
                position_ids = position_ids,
                packed_seq_lengths = torch.tensor(own),
            )
        )
    out = merge.merge_micro_batches(parts)
    assert out["packed_seq_lengths"].tolist() == [4, 3, 6] and out["input_ids"].shape == (1, 13)
    assert out["labels"][0, 7] == -100 and out["position_ids"][0, 7] == 0
    assert parts[1]["labels"][0, 0] == 1  # the micro-batch itself is untouched
    parts[1]["packed_seq_lengths"] = torch.tensor([5])
    with pytest.raises(merge.NotMergeable):
        merge.merge_micro_batches(parts)


@pytest.mark.parametrize(
    "peak,reserved,retries,size",
    [
        (9.0, 9.5, 0, 4),
        (9.6, 9.7, 0, 2),
        (9.0, 9.9, 0, 2),
        (9.0, 9.5, 3, 2),
    ],
)
def test_a_nearly_full_card_takes_fewer_micro_batches(monkeypatch, peak, reserved, retries, size):
    from unsloth.models import _utils

    card = torch.device("cuda:0")
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: 8 * GIB)
    for name, value in dict(
        memory_allocated = 2.0, max_memory_allocated = peak, memory_reserved = reserved
    ).items():
        monkeypatch.setattr(torch.cuda, name, lambda device, value = value: int(value * GIB))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"num_alloc_retries": retries})
    state = {"n": 4, "size": 4, "devices": [card], "timing": {}}
    merge._look_at_room(state, {card: (0, 0)})
    assert state.get("next", 4) == size


def test_going_back_gives_the_room_to_the_layers_again(monkeypatch):
    card, got = torch.device("cuda:0"), []
    swapper = type("S", (), {"promote_host_to_vram": lambda self, b: got.append(b) or (0, 0)})()
    trainer = type("T", (), {"model": None})()
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {card: 14 * GIB})
    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: count * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 10 * GIB)
    plan = {"tokens": 400, "done": False}
    state = {"swapper": swapper, "layers": None, "planned": (plan, 4)}
    merge._layers_back_for_apart(trainer, state)
    assert plan["tokens"] == 100 and not got
    merge._layers_back_for_apart(trainer, {**state, "planned": ({"done": True, "tokens": 400}, 4)})
    assert got == [{card: int(7.5 * GIB)}]


@pytest.mark.parametrize("size,left", [(8, 10), (4, 20), (3, 30), (0, 80)])
def test_forward_passes_left_count_joined_batches(monkeypatch, size, left):
    from unsloth.models import _block_compile

    trainer = types.SimpleNamespace(
        state = types.SimpleNamespace(max_steps = 12, global_step = 2),
        args = types.SimpleNamespace(gradient_accumulation_steps = 8),
    )
    trainer.__dict__[merge._STATE] = {"size": size, "n": 8}
    monkeypatch.setattr(_block_compile, "_TRAINER", [lambda: trainer])
    assert _block_compile._forwards_left() == left


def test_unknown_fields_are_refused():
    rows = [
        {"input_ids": torch.ones(1, 4), "labels": torch.ones(1, 4), "weights": torch.ones(1)}
        for _ in range(2)
    ]
    with pytest.raises(merge.NotMergeable, match = "weights"):
        merge.merge_micro_batches(rows)
    for r in rows:
        r.pop("weights")
    rows[1]["input_ids"] = rows[1]["labels"] = torch.ones(1, 5)
    with pytest.raises(merge.NotMergeable, match = "attention_mask"):
        merge.merge_micro_batches(rows)


def test_rows_of_very_different_lengths_are_not_timed(room, tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", "0")
    monkeypatch.setattr(ga, "_instance_overrides", lambda trainer: None)
    monkeypatch.setattr(merge, "_usable", lambda model, layers: {torch.device("cpu"): 100 * GIB})
    monkeypatch.setattr(merge, "_step_bytes", lambda trainer, model, count: count * GIB)
    monkeypatch.setattr(merge, "_PAD_TOKENS", -1)
    monkeypatch.setattr(merge, "_compile_epoch", lambda: 0)
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch)
    w1, t1, calls, _ = _train(tmp_path, True, monkeypatch)
    assert [c[0] for c in calls] == [1] * 16
    _close(w0, w1, rtol = 0)
    _same_logs(t0, t1)


@pytest.mark.parametrize("call", [1, 2])
@pytest.mark.parametrize(
    "name",
    """_start _keep_room_at_first_step _check _blocker _fitting_size _groups _control_step _counters _announce _time_begin _time_end _peaks
    _look_at_room _run_group merge_micro_batches _int8_rows _router_loss_on _router_loss_scope _joined_router_loss
    _router_loss_per_micro_batch _spread_router_metric _clean _sync _compile_epoch _copy_ms
    _substep_callback _apart_again_part""".split(),
)
def test_no_error_of_merging_reaches_the_training(room, tmp_path, monkeypatch, capsys, name, call):
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch, model = _router_model(None), steps = 5)
    model, seen = _router_model(None), []
    monkeypatch.setattr(merge, "_time_begin", _TIME_BEGIN)
    if name == "_apart_again_part":
        swap = _Swap()
        swap.reset = lambda: 1 / 0
        name = "_run_group"
    else:
        swap = None
    real = getattr(merge, name)

    def broken(*args, **kwargs):
        seen.append(1)
        if len(seen) >= call:
            raise ZeroDivisionError("broken on purpose")
        return real(*args, **kwargs)

    monkeypatch.setattr(merge, name, broken)
    w1, t1, _, _ = _train(tmp_path, True, monkeypatch, model = model, steps = 5, swap = swap)
    out = capsys.readouterr().out
    if call == 2 and name in ("_start", "_blocker", "_fitting_size", "_keep_room_at_first_step"):
        assert len(seen) == 1
    else:
        assert len(seen) >= call and "ZeroDivisionError" in out, out
    _close(w0, w1, rtol = 1e-3)
    _same_logs(t0, t1)


def test_another_micro_batch_than_the_joined_one(room, tmp_path, monkeypatch, capsys):
    w0, t0, _, _ = _train(tmp_path, False, monkeypatch)
    step, count = transformers.Trainer.training_step, []

    def training_step(self, model, inputs, *args, **kwargs):
        count.append(1)
        return step(self, model, dict(inputs) if len(count) == 3 else inputs, *args, **kwargs)

    with monkeypatch.context() as m:
        training_step._unsloth_merged_accumulation = True
        m.setattr(transformers.Trainer, "training_step", training_step)
        w1, t1, calls, _ = _train(tmp_path, True, monkeypatch)
    assert [c[0] for c in calls] == [4] + [1] * 16
    assert "got another micro-batch" in capsys.readouterr().out
    _close(w0, w1, rtol = 0)
    _same_logs(t0, t1)


def test_an_error_of_the_model_is_still_the_users(room, tmp_path, monkeypatch, capsys):
    model = _model()

    def refuse(module, args):
        raise ValueError("the user's own error")

    model.get_base_model().model.layers[2].register_forward_pre_hook(refuse)
    with pytest.raises(ValueError, match = "the user's own error"):
        _train(tmp_path, True, monkeypatch, model = model)


_FUZZ = int(os.environ.get("UNSLOTH_MERGED_FUZZ", "24"))


def _flat(rows, padding = 0):
    rows = [torch.as_tensor(r["input_ids"]) for r in rows]
    ids = torch.cat(rows)[None]
    labels = ids.clone()
    labels[0, torch.tensor([0] + [len(r) for r in rows[:-1]]).cumsum(0)] = -100
    return {
        "input_ids": ids,
        "labels": labels,
        "position_ids": torch.cat([torch.arange(len(r)) for r in rows])[None],
        "packed_seq_lengths": torch.tensor([len(r) for r in rows]),
    }


def _documents_apart(module, args, kwargs):
    lengths = kwargs.pop("packed_seq_lengths", None)
    if lengths is not None:
        blocks = torch.block_diag(*[torch.ones(n, n).tril() for n in lengths.tolist()]).bool()
        kwargs["attention_mask"] = torch.zeros(blocks.shape, dtype = torch.float64).masked_fill(
            ~blocks, torch.finfo(torch.float64).min
        )[None, None]
    return args, kwargs


def _fuzz_case(seed):
    r = random.Random(seed)
    accumulate, batch = r.randint(2, 8), r.choice([1, 1, 1, 2, 3])
    longest = r.choice([12, 40, 120])
    n = accumulate * batch * r.randint(1, 4) + r.randint(0, accumulate * batch - 1)
    kind = r.choice(["rows", "rows", "router", "router weighed", "packed"])
    case = dict(
        accumulate = accumulate, batch = batch, kind = kind, longest = longest, rows = n,
        epochs = r.choice([1, 1, 2]), steps = r.choice([-1, -1, 1, 2, 3, 7]),
        logging = r.choice([1, 1, 2, 3]), saving = r.choice([0, 1, 2]), evaluating = r.choice([0, 0, 1, 2]),
        size = r.choice([0, 2, 3, 4, 8]), pad = r.choice([4, 30, 1000]), controls = r.choice([2, 50]),
        clock = r.choice(["fast", "slow", "random"]), copies = r.choice([None, 0.1, 0.9, 5.0]),
        compiles = r.choice([0.0, 0.0, 0.5, 1.0]), tight = r.choice([0.0, 0.0, 0.2]),
        memory = r.choice([0.0, 0.0, 0.15]), resume = r.random() < 0.4, workers_seed = seed,
    )  # fmt: skip
    return case, r


@pytest.mark.parametrize("seed", range(_FUZZ))
def test_any_run_trains_the_same(room, tmp_path, monkeypatch, seed):
    case, r = _fuzz_case(seed)
    monkeypatch.setattr(merge, "_time_begin", _TIME_BEGIN)
    monkeypatch.setattr(merge, "_PAD_TOKENS", case["pad"])
    monkeypatch.setattr(merge, "_CONTROL_MIN_STEPS", case["controls"])
    sizes = merge._sizes
    monkeypatch.setattr(
        merge, "_sizes", lambda n: [s for s in sizes(n) if s <= case["size"]] or sizes(n)[-1:]
    )
    clock, copied, epoch = [0.0], [0.0], [0]

    def tick(merged):
        clock[0] += {"fast": 0.1 if merged else 1.0, "slow": 9.0 if merged else 1.0}.get(
            case["clock"], r.random()
        )
        copied[0] += 1000 * (case["copies"] or 0) * r.random()
        epoch[0] += r.random() < case["compiles"]

    monkeypatch.setattr(merge, "time", types.SimpleNamespace(perf_counter = lambda: clock[0]))
    monkeypatch.setattr(merge, "_compile_epoch", lambda: epoch[0])
    monkeypatch.setattr(
        merge, "_copy_ms", lambda state: None if case["copies"] is None else copied[0]
    )

    def look(state, before):
        if r.random() < case["tight"]:
            smaller = [s for s in merge._sizes(state["n"]) if s < state["size"]]
            state["next"] = smaller[0] if smaller else 0

    monkeypatch.setattr(merge, "_look_at_room", look)
    run_group, joined = merge._run_group, []

    def group(trainer, inner, model, samples, *args):
        joined.append(len(samples))
        failing = r.random() < case["memory"]
        if failing and r.random() < 0.5:
            raise torch.OutOfMemoryError("CUDA out of memory")
        loss = run_group(trainer, inner, model, samples, *args)
        if failing:
            raise torch.OutOfMemoryError("CUDA out of memory")
        tick(True)
        return loss

    monkeypatch.setattr(merge, "_run_group", group)
    g = torch.Generator().manual_seed(seed)

    def rows(n):
        data = _Data(1)
        data.rows = [
            torch.randint(
                3, 256, (int(torch.randint(3, case["longest"], (1,), generator = g)),), generator = g
            )
            for _ in range(n)
        ]
        return data

    train, evaluate = rows(case["rows"]), rows(3)
    if case["kind"] == "packed":
        import unsloth.trainer
        if not hasattr(unsloth.trainer, "_forward_accepts_packing_kwargs"):
            monkeypatch.setattr(
                unsloth.trainer, "_forward_accepts_packing_kwargs", lambda *a: True, raising = False
            )

    def model():
        if case["kind"].startswith("router"):
            made = _router_model("weighed" in case["kind"] or None)
        else:
            made = _model()
            if case["kind"] == "packed":
                made.config._attn_implementation = "sdpa"  # eager rounds its softmax to float32
                made.get_base_model().model.register_forward_pre_hook(
                    _documents_apart, with_kwargs = True
                )
        return made.double()

    def run(
        on,
        resume = None,
        steps = case["steps"],
    ):
        return _train(
            tmp_path / str(resume), on, monkeypatch, steps = steps, accumulate = case["accumulate"],
            batch = case["batch"], model = model(), data = train, resume = resume,
            collate = _flat if case["kind"] == "packed" else None, num_train_epochs = case["epochs"],
            save_strategy = "steps" if case["saving"] else "no", save_steps = case["saving"] or 500,
            eval_strategy = "steps" if case["evaluating"] else "no", eval_steps = case["evaluating"] or None,
            logging = case["logging"], per_device_eval_batch_size = 2, optim = "adamw_torch",
            adam_epsilon = 1e-4,  # the default turns the last digits of a gradient near zero into whole steps
            trainer_kwargs = dict(eval_dataset = evaluate if case["evaluating"] else None),
        )  # fmt: skip

    w0, t0, calls0, _ = run(False)
    w1, t1, calls1, _ = run(True)
    assert t0.state.global_step == t1.state.global_step
    _close(w0, w1, rtol = 1e-5)
    _same_logs(t0, t1, eval_too = True)
    if case["saving"] and case["resume"] and t0.state.global_step > case["saving"]:
        apart, joined_ = (
            str(tmp_path / "None" / f"out{on}" / f"checkpoint-{case['saving']}")
            for on in (False, True)
        )
        w2, t2, _, _ = run(False, resume = apart)
        w3, t3, _, _ = run(True, resume = apart)
        w4, t4, _, _ = run(False, resume = joined_)
        for w, t in ((w3, t3), (w4, t4)):
            _close(w0, w, rtol = 1e-5)
            _close(w2, w, rtol = 1e-5)
            _same_logs(t2, t, eval_too = True)
    if "UNSLOTH_MERGED_FUZZ" in os.environ:
        print("FUZZ", seed, case, "steps", t1.state.global_step, "joined", joined)
