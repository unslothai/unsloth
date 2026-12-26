# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""clip_grad_norm_'s in place multiply folded into the multi-tensor 8-bit AdamW launch (deferred clipping in the
bitsandbytes stand-in): weights and every state tensor bit for bit against multiplying the gradients first, for
float32 / float16 / bfloat16 weights, 8-bit and 32-bit state, clamped (1.0) and active coefficients, NaN / inf /
subnormal gradients and non-finite norms; and through transformers' Trainer, deferred (engaged) vs
UNSLOTH_DEFER_GRAD_CLIP=0, with gradient accumulation."""

import os

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU"),
    pytest.mark.skipif(torch.version.hip is not None, reason = "deferral is off on ROCm"),
]


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    # Bit for bit against bitsandbytes, which lets a second moment encode to zero (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


def _shim():
    import unsloth  # noqa: F401
    from unsloth.optimizers.own_8bit import _stand_in
    return _stand_in()


def _counts():
    """CLIP_DEFERRED / CLIP_FOLDED summed over every loaded copy of the stand-in (the forced stand-in loads it a
    second time as bitsandbytes' own module)."""
    import sys

    _shim()
    mods = {
        id(m): m
        for name, m in list(sys.modules.items())
        if name.endswith("bitsandbytes.optim.optimizer") and hasattr(m, "CLIP_FOLDED")
    }
    return (
        sum(m.CLIP_DEFERRED[0] for m in mods.values()),
        sum(m.CLIP_FOLDED[0] for m in mods.values()),
    )


def _dtypes():
    # evaluated at collection: no CUDA query on a host without it (the module is skipped there)
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    return [torch.float32, torch.float16] + ([torch.bfloat16] if bf16 else [])


SHAPES = [(257,), (4097,), (33, 129), (65549,), (300, 1031)]


def _build(dtype, seed):
    import bitsandbytes as bnb

    g = torch.Generator().manual_seed(seed)
    params = [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.02).to(dtype).cuda()) for s in SHAPES
    ]
    groups = [
        {"params": params[:3], "weight_decay": 0.01},
        {"params": params[3:], "weight_decay": 0.0, "lr": 3e-4},
    ]
    return params, bnb.optim.AdamW8bit(groups, lr = 1e-3, betas = (0.9, 0.95), eps = 1e-8)


def _grads(params, step, special):
    g = torch.Generator().manual_seed(1000 + step)
    out = []
    for i, p in enumerate(params):
        x = torch.randn(p.shape, generator = g) * (10.0 ** (i - 2))
        if special and i == 1:
            x.view(-1)[:4] = torch.tensor([1e-39, -3e-41, 5e-45, 0.0])  # float32 subnormals
        if special and i == 2 and step == 3:
            x.view(-1)[7] = float("nan")
            x.view(-1)[9] = float("inf")
        out.append(x.to(p.dtype).cuda())
    return out


def _state(params, opt):
    out = [p.detach().clone() for p in params]
    for p in params:
        for k, v in sorted(opt.state[p].items()):
            if torch.is_tensor(v):
                out.append(v.detach().clone())
    return out


def _run(
    dtype,
    defer,
    coefs,
    special,
    scale_dtype = None,
):
    S = _shim()
    params, opt = _build(dtype, 0)
    folded = _counts()[1]
    states = []
    for step, coef in enumerate(coefs):
        for p, g in zip(params, _grads(params, step, special)):
            p.grad = g
        grads = [p.grad for p in params]
        if coef == "norm":
            # torch's coefficient from the real total norm (gradient-dtype norms, as clip_grad_norm_)
            norm = torch.nn.utils.get_total_norm(grads)
            scale = torch.clamp(1.0 / (norm + 1e-6), max = 1.0)
            if scale_dtype is not None:
                scale = scale.to(scale_dtype)
        else:
            scale = torch.tensor(coef, dtype = scale_dtype or dtype, device = "cuda")
        if defer and step > 0:
            opt.__dict__[S._PENDING_CLIP] = S._PendingClip(
                scale, [(p, p.grad, p.grad._version) for p in params]
            )
        else:
            torch._foreach_mul_(grads, scale)
        opt.step()
        states.append(
            _state(params, opt)
        )  # every step: a later NaN step would hide an earlier difference
    torch.cuda.synchronize()
    return states, _counts()[1] - folded


@pytest.mark.parametrize("dtype", _dtypes(), ids = str)
@pytest.mark.parametrize("special", [False, True], ids = ["plain", "special"])
@pytest.mark.parametrize("scale_dtype", [None, torch.float32], ids = ["norm_dtype", "fp32_scale"])
def test_folded_clip_bitwise_equal(dtype, special, scale_dtype):
    # norm_dtype: the coefficient in the gradients' dtype, as clip_grad_norm_ computes it from their norms;
    # fp32_scale: a float32 coefficient on lower precision gradients (mixed dtype parameters)
    coefs = [1.0, 1.0, "norm", 0.3712345, "norm", 1.0, 0.0, float("nan"), 0.5]
    ref, _ = _run(dtype, False, coefs, special, scale_dtype)
    got, folded = _run(dtype, True, coefs, special, scale_dtype)
    assert folded == len(coefs) - 1
    assert len(ref) == len(got) == len(coefs)
    for step, (r, g) in enumerate(zip(ref, got)):
        for a, b in zip(r, g):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), step


def test_replaced_or_changed_grads_fall_back():
    S = _shim()
    params, opt = _build(torch.float32, 0)
    for p, g in zip(params, _grads(params, 0, False)):
        p.grad = g
    opt.step()
    scale = torch.tensor(0.25, device = "cuda")
    for p, g in zip(params, _grads(params, 1, False)):
        p.grad = g
    before = [p.grad.clone() for p in params]
    folded = _counts()[1]
    # a different set of gradients than the clip saw: multiplied now, not folded
    opt.__dict__[S._PENDING_CLIP] = S._PendingClip(
        scale, [(p, p.grad, p.grad._version) for p in params[1:]]
    )
    # multiplied now (versions moved): reported, so a clip recorded before it is not deferred
    assert S.flush_pending_clip(opt) is True
    assert _counts()[1] == folded
    assert torch.equal(params[0].grad, before[0])
    for p, b in zip(params[1:], before[1:]):
        assert torch.equal(p.grad, b * 0.25)
    # changed in place since the clip (zero_grad(set_to_none = False) after a skipped step): dropped
    before = [p.grad.clone() for p in params]
    opt.__dict__[S._PENDING_CLIP] = S._PendingClip(
        scale, [(p, p.grad, p.grad._version) for p in params]
    )
    params[0].grad.add_(0)
    assert S.flush_pending_clip(opt) is False
    for p, b in zip(params, before):
        assert torch.equal(p.grad, b)
    # replaced (zero_grad after a skipped step): dropped
    opt.__dict__[S._PENDING_CLIP] = S._PendingClip(
        scale, [(p, p.grad, p.grad._version) for p in params]
    )
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    assert _counts()[1] == folded


SKIPPED = []  # per optimizer step of the last _train: GradScaler skipped it


def _train(
    tmp_path,
    defer,
    ga,
    callbacks = None,
    fp16 = False,
    inf_at = None,
    inner_clip = None,
    zoo = False,
    loop_override = False,
):
    import unsloth  # noqa: F401
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    S = _shim()
    os.environ["UNSLOTH_DEFER_GRAD_CLIP"] = "1" if defer else "0"
    # TrainingArguments(fp16 = True) leaves ACCELERATE_MIXED_PRECISION=fp16 in the process environment, which a later
    # fp16 = False run would inherit (a GradScaler it did not ask for, unscaled twice by an inner clip)
    mixed_env = os.environ.get("ACCELERATE_MIXED_PRECISION")
    os.environ["ACCELERATE_MIXED_PRECISION"] = "fp16" if fp16 else "no"
    torch.manual_seed(0)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(512, 256)
            self.l1 = torch.nn.Linear(256, 1024)
            self.l2 = torch.nn.Linear(1024, 256)
            self.norm = torch.nn.LayerNorm(256)
            self.head = torch.nn.Linear(256, 512, bias = False)

        def forward(
            self,
            input_ids,
            labels = None,
            **kw,
        ):
            h = self.norm(self.l2(torch.nn.functional.gelu(self.l1(self.emb(input_ids)))))
            logits = self.head(h).float()
            loss = torch.nn.functional.cross_entropy(logits.view(-1, 512), labels.view(-1))
            self.calls = getattr(self, "calls", 0) + 1
            if self.calls == inf_at:
                loss = loss * float("inf")  # GradScaler skips this step
            return {"loss": loss, "logits": logits}

    model = Tiny().cuda()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 512, (64, 32), generator = g)
    ds = Dataset.from_dict({"input_ids": ids.tolist(), "labels": ids.roll(1, 1).tolist()})
    args = TrainingArguments(
        output_dir = str(tmp_path / f"out_{defer}_{ga}_{fp16}"),
        fp16 = fp16,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = ga,
        max_steps = 6,
        learning_rate = 1e-3,
        optim = "adamw_8bit",
        max_grad_norm = 0.05,
        logging_steps = 1,
        report_to = "none",
        save_strategy = "no",
        seed = 0,
        dataloader_num_workers = 0,
        remove_unused_columns = False,
    )
    deferred, folded = _counts()

    class ClipsInStep(Trainer):
        def training_step(self, *a, **k):
            loss = super().training_step(*a, **k)
            # a clip of its own: never deferred, as total_norm of the Trainer's clip reads its result
            if hasattr(self, "_clip_grad_norm"):
                self._clip_grad_norm(self.model)  # the stock helper, called from custom code
            else:
                self.accelerator.clip_grad_norm_(self.model.parameters(), inner_clip)
            return loss

    class OwnLoop(Trainer):
        def _inner_training_loop(self, *a, **k):
            # an override (calling the stock loop) may read or clip the gradients: never deferred
            return super()._inner_training_loop(*a, **k)

    cls = OwnLoop if loop_override else Trainer if inner_clip is None else ClipsInStep
    if zoo:
        from unsloth_zoo.fast_grad_params import enable_fast_grad_params
        enable_fast_grad_params(model)
    from transformers import TrainerCallback

    class SkipLog(TrainerCallback):
        # on_step_end runs after zero_grad: it reads no gradients, so it leaves deferral on
        def on_step_end(
            self,
            args,
            state,
            control,
            optimizer = None,
            **kw,
        ):
            SKIPPED.append(bool(getattr(optimizer, "step_was_skipped", False)))

    SKIPPED.clear()
    callbacks = list(callbacks or []) + [SkipLog()]
    try:
        trainer = cls(model = model, args = args, train_dataset = ds, callbacks = callbacks)
        assert (trainer.accelerator.scaler is not None) == fp16, (
            fp16,
            trainer.accelerator.mixed_precision,
        )
        trainer.train()
    finally:
        if mixed_env is None:
            os.environ.pop("ACCELERATE_MIXED_PRECISION", None)
        else:
            os.environ["ACCELERATE_MIXED_PRECISION"] = mixed_env
    torch.cuda.synchronize()
    out = [p.detach().clone() for p in model.parameters()]
    opt = trainer.optimizer.optimizer
    for p in model.parameters():
        out += [v.detach().clone() for k, v in sorted(opt.state[p].items()) if torch.is_tensor(v)]
    norms = [h["grad_norm"] for h in trainer.state.log_history if "grad_norm" in h]
    d, f = _counts()
    return out, norms, d - deferred, f - folded


@pytest.mark.parametrize("ga", [1, 2])
def test_trainer_deferred_clip_bitwise_equal(tmp_path, ga):
    old = os.environ.get("UNSLOTH_DEFER_GRAD_CLIP")
    try:
        ref, ref_norms, d0, f0 = _train(tmp_path, False, ga)
        got, norms, d1, f1 = _train(tmp_path, True, ga)
    finally:
        if old is None:
            os.environ.pop("UNSLOTH_DEFER_GRAD_CLIP", None)
        else:
            os.environ["UNSLOTH_DEFER_GRAD_CLIP"] = old
    assert (d0, f0) == (0, 0)
    # the first step builds the plans unclipped-deferred; every later one folds the multiply in
    assert d1 == f1 == 5, (d1, f1)
    assert norms == ref_norms
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _with_defer(fn):
    old = os.environ.get("UNSLOTH_DEFER_GRAD_CLIP")
    try:
        return fn()
    finally:
        if old is None:
            os.environ.pop("UNSLOTH_DEFER_GRAD_CLIP", None)
        else:
            os.environ["UNSLOTH_DEFER_GRAD_CLIP"] = old


def test_trainer_grad_scaler_skipped_step_drops_deferred_scale(tmp_path):
    ref, ref_norms, _, _ = _with_defer(lambda: _train(tmp_path, False, 1, fp16 = True, inf_at = 3))
    got, norms, d1, f1 = _with_defer(lambda: _train(tmp_path, True, 1, fp16 = True, inf_at = 3))
    skipped = list(SKIPPED)
    # the first step builds the plans (not deferred); a skipped step's deferred scale is dropped, never folded later
    assert skipped[2], skipped
    assert d1 == len(skipped) - 1 and f1 == d1 - sum(skipped[1:]), (d1, f1, skipped)
    assert [str(x) for x in norms] == [str(x) for x in ref_norms]
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_gradient_readers_after_the_step_disable_deferral(tmp_path):
    from transformers import TrainerCallback

    seen = []

    class ReadsGrads(TrainerCallback):
        def on_optimizer_step(
            self,
            args,
            state,
            control,
            model = None,
            **kw,
        ):
            seen.append(1)

    _, _, d, f = _with_defer(lambda: _train(tmp_path, True, 1, callbacks = [ReadsGrads()]))
    assert seen and (d, f) == (0, 0)

    # assigned on the instance: transformers calls it, the class method is the stock one
    instance = TrainerCallback()
    instance.on_pre_optimizer_step = lambda *a, **k: seen.append(2)
    _, _, d, f = _with_defer(lambda: _train(tmp_path, True, 1, callbacks = [instance]))
    assert 2 in seen and (d, f) == (0, 0)

    def post_hook(optimizer, args, kwargs):
        return None

    from torch.optim.optimizer import register_optimizer_step_post_hook

    handle = register_optimizer_step_post_hook(post_hook)
    try:
        _, _, d, f = _with_defer(lambda: _train(tmp_path, True, 1))
    finally:
        handle.remove()
    assert (d, f) == (0, 0)


def test_clip_inside_training_step_is_not_deferred(tmp_path):
    ref, ref_norms, _, _ = _with_defer(lambda: _train(tmp_path, False, 1, inner_clip = 0.02))
    got, norms, d, f = _with_defer(lambda: _train(tmp_path, True, 1, inner_clip = 0.02))
    # only the Trainer's own clip is deferred, and its norm is the one after the inner clip's multiply
    assert d == f == 5, (d, f)
    assert norms == ref_norms
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_pending_clip_keeps_no_gradient_alive():
    import gc
    import weakref

    S = _shim()
    p = torch.nn.Parameter(torch.zeros(1024, device = "cuda"))
    p.grad = torch.ones_like(p)
    alive = weakref.ref(p.grad)
    pending = S._PendingClip(torch.tensor(0.5, device = "cuda"), [(p, p.grad, p.grad._version)])
    p.grad = None  # zero_grad after a step GradScaler skipped
    gc.collect()
    assert alive() is None
    p.grad = torch.ones_like(p)
    assert (
        pending.records
        and pending.take(type("O", (), {"param_groups": [{"params": [p]}]})()) is None
    )


def test_installed_clip_still_compiles_fullgraph():
    import torch.nn.utils.clip_grad as clip_grad

    _run(torch.float32, True, [1.0, 0.5], False)  # a multi-tensor launch installs the deferral
    if not getattr(clip_grad._clip_grads_with_norm_, "_unsloth_deferring_clip", False):
        pytest.skip("deferral not installed on this torch")
    p = torch.nn.Parameter(torch.ones(8, device = "cuda"))
    p.grad = torch.full_like(p, 2.0)

    def f(p, norm):
        torch.nn.utils.clip_grads_with_norm_([p], 1.0, norm)
        return p.grad + 1

    torch._dynamo.reset()
    out = torch.compile(f, backend = "eager", fullgraph = True)(p, torch.tensor(4.0, device = "cuda"))
    assert torch.allclose(out, torch.full_like(out, 1.0 + 2.0 / (4.0 + 1e-6)))


def test_overridden_training_loop_is_not_deferred(tmp_path):
    ref, ref_norms, _, _ = _with_defer(lambda: _train(tmp_path, False, 1, loop_override = True))
    got, norms, d, f = _with_defer(lambda: _train(tmp_path, True, 1, loop_override = True))
    assert (d, f) == (0, 0)
    assert norms == ref_norms
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_unsloth_zoo_fast_grad_clip_wrapper_still_folds(tmp_path):
    fast_grad = pytest.importorskip("unsloth_zoo.fast_grad_params")
    if not hasattr(fast_grad, "enable_fast_grad_params"):
        pytest.skip("unsloth_zoo without fast_grad_params")

    def clips():
        return dict(getattr(fast_grad, "FAST_GRAD_CALLS", {})).get("clip", 0)

    before = clips()
    ref, ref_norms, _, _ = _with_defer(lambda: _train(tmp_path, False, 1, zoo = True))
    if clips() == before:
        pytest.skip("fast_grad_params did not take the clip on this Trainer")
    before = clips()
    got, norms, d, f = _with_defer(lambda: _train(tmp_path, True, 1, zoo = True))
    assert clips() > before  # the deferred run went through the zoo wrapper too
    assert d == f == 5, (d, f)
    assert norms == ref_norms
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _stand_in_of(opt):
    """The copy of the stand-in whose Optimizer8bit `opt` is (the forced stand-in loads two); installed bitsandbytes
    routes its step through Unsloth's copy."""
    import sys

    stand_in = _shim()
    base = next(c for c in type(opt).__mro__ if c.__name__ == "Optimizer8bit")
    S = sys.modules.get(base.__module__)
    return S if hasattr(S, "_defer_target") else stand_in


def _fake_trainer(optimizer):
    from types import SimpleNamespace
    return SimpleNamespace(
        accelerator = SimpleNamespace(distributed_type = SimpleNamespace(value = "NO")),
        callback_handler = SimpleNamespace(callbacks = []),
        optimizer = optimizer,
    )


def test_defer_target_declines_unknown_wrappers_and_promoting_scalars():
    from accelerate.optimizer import AcceleratedOptimizer
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    # accelerate's wrapper needs an initialized AcceleratorState, also when this test runs alone
    if not AcceleratorState._shared_state:
        Accelerator()
    params, opt = _build(torch.float32, 0)
    S = _stand_in_of(opt)
    for p, g in zip(params, _grads(params, 0, False)):
        p.grad = g
    opt.step()  # builds the multi-tensor plans
    for p, g in zip(params, _grads(params, 1, False)):
        p.grad = g
    norm = torch.nn.utils.get_total_norm([p.grad for p in params])
    assert S._defer_target(_fake_trainer(opt), params, norm) is not None

    wrapped = AcceleratedOptimizer(opt, device_placement = False)
    assert S._defer_target(_fake_trainer(wrapped), params, norm) is not None
    # a pre-step hook on the wrapper runs before the routed step
    wrapped.__dict__["_optimizer_step_pre_hooks"] = {0: lambda *a: None}
    assert S._defer_target(_fake_trainer(wrapped), params, norm) is None
    del wrapped.__dict__["_optimizer_step_pre_hooks"]
    # transformers 5.x builds the LR scheduler on accelerate's wrapper: torch's step counter sits on it
    torch.optim.lr_scheduler.LambdaLR(wrapped, lambda step: 1.0)
    assert getattr(vars(wrapped).get("step"), "_wrapped_by_lr_sched", False)
    assert S._defer_target(_fake_trainer(wrapped), params, norm) is not None
    # any other step set on the wrapper may read the gradients first, even one dressed as the counter
    counter = vars(wrapped)["step"]

    def own_step(*a, **k):
        return AcceleratedOptimizer.step(wrapped, *a, **k)

    own_step._wrapped_by_lr_sched = True
    own_step.__wrapped__ = AcceleratedOptimizer.step
    wrapped.step = own_step
    assert S._defer_target(_fake_trainer(wrapped), params, norm) is None
    wrapped.step = counter

    class Wrapper(torch.optim.Optimizer):
        def __init__(self, inner):
            self.optimizer = inner
            self.param_groups = inner.param_groups
            self.defaults = inner.defaults
            self.state = inner.state

        def step(self, closure = None):
            return self.optimizer.step(closure)

    assert S._defer_target(_fake_trainer(Wrapper(opt)), params, norm) is None

    # a 0-dim low precision gradient against a float32 coefficient: torch multiplies in float32
    scalar = torch.nn.Parameter(torch.tensor(0.5, dtype = torch.float16, device = "cuda"))
    scalar.grad = torch.tensor(3.0, dtype = torch.float16, device = "cuda")
    opt.param_groups[0]["params"].append(scalar)
    try:
        assert S._defer_target(_fake_trainer(opt), params + [scalar], norm.float()) is None
    finally:
        opt.param_groups[0]["params"].pop()


def test_decorated_step_is_not_the_routed_step():
    import functools

    params, opt = _build(torch.float32, 0)
    S = _stand_in_of(opt)
    routed = type(opt).step

    @functools.wraps(routed)
    def decorated(self, closure = None):
        for p in self.param_groups[0]["params"]:
            if p.grad is not None:
                p.grad.add_(1)  # reads and changes the gradients before the routed step
        return routed(self, closure)

    assert S._unwrapped(routed)
    assert not S._unwrapped(decorated)


def test_decorator_around_lr_counter_declines():
    import functools

    params, opt = _build(torch.float32, 0)
    S = _stand_in_of(opt)
    for p, g in zip(params, _grads(params, 0, False)):
        p.grad = g
    opt.step()
    for p, g in zip(params, _grads(params, 1, False)):
        p.grad = g
    norm = torch.nn.utils.get_total_norm([p.grad for p in params])
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    counter = vars(opt)["step"]
    assert S._defer_target(_fake_trainer(opt), params, norm) is not None

    # decorated after the scheduler: functools.wraps copies the counter's flag onto code that changes the gradients
    @functools.wraps(counter)
    def decorated(*a, **k):
        for p in params:
            p.grad.add_(1)
        return counter(*a, **k)

    assert getattr(decorated, "_wrapped_by_lr_sched", False)
    opt.step = decorated
    assert S._defer_target(_fake_trainer(opt), params, norm) is None
    opt.step = counter
    assert S._defer_target(_fake_trainer(opt), params, norm) is not None
