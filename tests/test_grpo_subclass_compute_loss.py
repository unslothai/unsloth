# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import functools
import importlib
import os
import textwrap
import warnings
from collections import defaultdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402
import unsloth.models.rl_replacements as rl  # noqa: E402
from unsloth.models._grpo_subclass_loss import (  # noqa: E402
    grpo_subclass_compute_loss,
    grpo_subclass_logps_and_entropies,
)

H, V = 16, 40
EPS_LOW, EPS_HIGH = 0.4, 0.4


def _trl_at_least(minimum):
    from importlib.metadata import version

    from packaging.version import Version
    return Version(version("trl")) >= Version(minimum)


# TRL >= 1.15 scores via its fused lm_head: completion pads score 0, entropy keeps its gradient.
MODERN = _trl_at_least("1.15.0")


def _returns_aux_loss():
    return _trl_at_least("1.7.0")


class _Model(torch.nn.Module):
    """embed_tokens marks a backbone, so the scorer's left-padding mask scope reaches it."""

    def __init__(
        self,
        honours_flag = True,
        dtype = torch.float64,
    ):
        super().__init__()
        from transformers import Qwen3Config

        self.config = Qwen3Config(hidden_size = H, vocab_size = V, num_hidden_layers = 1)
        gen = torch.Generator().manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(V, H).to(dtype)
        self.embed_tokens.weight.data = torch.randn(V, H, generator = gen, dtype = dtype)
        self.mix = torch.nn.Linear(H, H, dtype = dtype)
        self.mix.weight.data = torch.randn(H, H, generator = gen, dtype = dtype) / H**0.5
        self.mix.bias.data = torch.zeros(H, dtype = dtype)
        self.lm_head = torch.nn.Linear(H, V, bias = False, dtype = dtype)
        self.lm_head.weight.data = torch.randn(V, H, generator = gen, dtype = dtype)
        self.honours_flag = honours_flag
        self.forwards = []
        self.keep_padding_mask = []

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids,
        attention_mask = None,
        logits_to_keep = 0,
        use_cache = None,
        **kwargs,
    ):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        h = torch.tanh(self.mix(self.embed_tokens(input_ids)))
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        hidden = self.honours_flag and os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
        self.forwards.append("hidden" if hidden else "logits")
        self.keep_padding_mask.append(getattr(self, "_unsloth_keep_padding_mask", False))
        return CausalLMOutputWithPast(logits = h if hidden else self.lm_head(h))


class _Accel:
    num_processes = 1
    scaler = None

    def unwrap_model(self, model, **kwargs):
        return getattr(model, "module", model)

    def reduce(
        self,
        tensor,
        reduction = "sum",
    ):
        return tensor

    def gather(self, tensor):
        return tensor


def _class_method_source(path, class_name, method):
    text = open(path, encoding = "utf-8").read()
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method), None)
    if fn is None:
        return None
    return "\n".join(text.split("\n")[fn.lineno - 1 : fn.end_lineno]) + "\n"


def _grpo_module():
    return importlib.import_module("trl.trainer.grpo_trainer")


def _gmpo_compute_loss():
    try:
        module = importlib.import_module("trl.experimental.gmpo.gmpo_trainer")
    except ModuleNotFoundError as error:
        # Only a TRL without GMPO skips: a broken transitive import must fail the test.
        if error.name not in {
            "trl.experimental",
            "trl.experimental.gmpo",
            "trl.experimental.gmpo.gmpo_trainer",
        }:
            raise
        pytest.skip("this TRL has no GMPOTrainer (added in TRL 1.15)")
    source = _class_method_source(module.__file__, "GMPOTrainer", "_compute_loss")
    namespace = dict(vars(module))
    exec(compile("class _GMPO:\n" + source, "<trl gmpo>", "exec"), namespace)
    return namespace["_GMPO"]._compute_loss


def _unsloth_compute_loss():
    stub = "def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):\n    pass\n"
    source = textwrap.dedent(rl.grpo_trainer_compute_loss("compute_loss", stub))
    assert source != stub
    namespace = dict(vars(rl))
    exec(compile(source, "<unsloth grpo compute_loss>", "exec"), namespace)
    return namespace["compute_loss"]


def _unsloth_scorer():
    grpo = _grpo_module()
    stock = _class_method_source(grpo.__file__, "GRPOTrainer", "_get_per_token_logps_and_entropies")
    if stock is None:
        return None
    source = textwrap.dedent(
        rl.grpo_trainer__get_per_token_logps_and_entropies(
            "_get_per_token_logps_and_entropies", stock
        )
    )
    import unsloth_zoo.rl_replacements as zoo_rl

    # The generated module inlines zoo's helpers next to rl_replacements' names.
    namespace = dict(vars(grpo))
    for module in (zoo_rl, rl):
        namespace.update({k: v for k, v in vars(module).items() if not k.startswith("__")})
    exec(compile(source, "<unsloth grpo scorer>", "exec"), namespace)
    return namespace["_get_per_token_logps_and_entropies"]


def _unsloth_legacy_scorer():
    stub = "def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):\n    pass\n"
    source = textwrap.dedent(rl.grpo_trainer__get_per_token_logps("_get_per_token_logps", stub))
    namespace = dict(vars(rl))
    exec(compile(source, "<unsloth legacy scorer>", "exec"), namespace)
    return namespace["_get_per_token_logps"]


def _reference_logps(
    self,
    model,
    input_ids,
    attention_mask,
    logits_to_keep,
    batch_size = None,
    compute_entropy = False,
    **kwargs,
):
    logits = model(
        input_ids = input_ids, attention_mask = attention_mask, logits_to_keep = logits_to_keep + 1
    ).logits
    logits = logits[:, :-1, :][:, -logits_to_keep:, :] / self.temperature
    targets = input_ids[:, -logits_to_keep:]
    logps = torch.log_softmax(logits, -1).gather(-1, targets[..., None]).squeeze(-1)
    entropies = None
    if compute_entropy:
        with torch.no_grad():
            p = torch.softmax(logits, -1)
            entropies = -(p * torch.log_softmax(logits, -1)).sum(-1)
    return logps, entropies, None


def _trainer(
    model,
    beta = 0.0,
    temperature = 0.7,
    ga = 2,
):
    t = SimpleNamespace()
    t.model = model
    t.temperature = temperature
    t.model_kwarg_keys = ("input_ids", "attention_mask", "logits_to_keep")
    t.accelerator = _Accel()
    t.args = SimpleNamespace(
        bf16 = False,
        fp16 = False,
        mixed_precision = "no",
        temperature = temperature,
        unsloth_grpo_mini_batch = None,
        unsloth_logit_chunk_multiplier = None,
    )
    t.processing_class = SimpleNamespace(pad_token_id = 0)
    t.top_entropy_quantile = 1.0
    t.epsilon_low, t.epsilon_high = EPS_LOW, EPS_HIGH
    t.beta = beta
    t.current_gradient_accumulation_steps = ga
    t._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return t


def _bind(cls, model, **kwargs):
    obj = cls.__new__(cls)
    obj.__dict__.update(vars(_trainer(model, **kwargs)))
    return obj


def _inputs(
    B = 4,
    P = 4,
    C = 6,
    seed = 1,
):
    gen = torch.Generator().manual_seed(seed)
    # Ids from 1: 0 is the pad id, which Unsloth's own scorer packs on.
    prompt_ids = torch.randint(1, V, (B, P), generator = gen)
    prompt_mask = torch.ones(B, P, dtype = torch.long)
    prompt_mask[0, :2] = 0
    prompt_ids = prompt_ids.masked_fill(prompt_mask == 0, 0)
    completion_ids = torch.randint(1, V, (B, C), generator = gen)
    completion_mask = torch.ones(B, C, dtype = torch.long)
    completion_mask[1, -3:] = 0
    completion_mask[2, 1:] = 0
    completion_ids = completion_ids.masked_fill(completion_mask == 0, 0)
    advantages = torch.tensor([1.3, -0.7, 0.4, -1.1], dtype = torch.float64)[:B]
    # Old policy differs enough that ratios fall on both sides of the log-space clip (+-0.4).
    old = torch.randn(B, C, generator = gen, dtype = torch.float64) * 0.5
    inputs = {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "advantages": advantages,
        "old_per_token_logps_offset": old,
    }
    return inputs


def _ids_and_mask(inputs):
    ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], 1)
    mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], 1)
    return ids, mask, inputs["completion_ids"].size(1)


def _with_old(
    inputs,
    model,
    temperature = 0.7,
    beta = 0.0,
):
    ids, mask, k = _ids_and_mask(inputs)
    with torch.no_grad():
        cur, _, _ = _reference_logps(SimpleNamespace(temperature = temperature), model, ids, mask, k)
    out = {k_: v for k_, v in inputs.items() if k_ != "old_per_token_logps_offset"}
    out["old_per_token_logps"] = cur + inputs["old_per_token_logps_offset"]
    if beta:
        out["ref_per_token_logps"] = cur + 0.3 * inputs["old_per_token_logps_offset"]
    return out, cur


def _oracle(cur_logps, inputs, beta, ga):
    """GMPO in float64 from the paper, independent of TRL's code."""
    mask = inputs["completion_mask"].double()
    adv = inputs["advantages"].double()
    log_r = cur_logps - inputs["old_per_token_logps"]
    rows = []
    for i in range(log_r.size(0)):
        terms = []
        for t in range(log_r.size(1)):
            if mask[i, t] == 0:
                continue
            x = log_r[i, t]
            clipped = x.clamp(-EPS_LOW, EPS_HIGH)
            # TRL's convention at A = 0 is to take the max branch.
            terms.append(torch.minimum(x, clipped) if adv[i] > 0 else torch.maximum(x, clipped))
        geo = (
            torch.exp(torch.stack(terms).mean())
            if terms
            else torch.tensor(1.0, dtype = torch.float64)
        )
        loss_i = -geo * adv[i]
        if beta:
            d = inputs["ref_per_token_logps"][i] - cur_logps[i]
            kl = torch.exp(d) - d - 1
            loss_i = loss_i + beta * (kl * mask[i]).sum() / mask[i].sum().clamp(min = 1.0)
        rows.append(loss_i)
    return torch.stack(rows).mean() / ga


def _user_compute_loss(self, model, inputs):
    ids, mask, k = _ids_and_mask(inputs)
    out = self._get_per_token_logps_and_entropies(model, ids, mask, k, compute_entropy = True)
    cm = inputs["completion_mask"].to(out[0].dtype)
    return -(out[0] * inputs["advantages"][:, None].to(out[0].dtype) * cm).sum() / cm.sum()


def _legacy_user_compute_loss(self, model, inputs):
    ids, mask, k = _ids_and_mask(inputs)
    logps = self._get_per_token_logps(model, ids, mask, k)
    cm = inputs["completion_mask"].to(logps.dtype)
    return -(logps * inputs["advantages"][:, None].to(logps.dtype) * cm).sum() / cm.sum()


def _classes(objective = None, scorer_overrides = None):
    gmpo = _gmpo_compute_loss() if objective is None else objective
    fused = _unsloth_compute_loss()

    def _trl_grpo_compute_loss(self, model, inputs):
        raise AssertionError(
            "the generated class's own _compute_loss must never run on the fused path"
        )

    body = {"compute_loss": fused, "_compute_loss": _trl_grpo_compute_loss}
    scorer = _unsloth_scorer()
    if scorer is not None:
        body["_get_per_token_logps_and_entropies"] = scorer
    if objective is _legacy_user_compute_loss:
        # Only TRL 0.18 / 0.19 carry it; the fused compute_loss prefers it when present.
        body["_get_per_token_logps"] = _unsloth_legacy_scorer()
    Fused = type("UnslothGRPOTrainerStandIn", (), body)
    Sub = type("GMPOTrainerStandIn", (Fused,), {"_compute_loss": gmpo, **(scorer_overrides or {})})
    return Fused, Sub, gmpo


def _needs_modern_scorer():
    if _unsloth_scorer() is None:
        pytest.skip("this TRL has no _get_per_token_logps_and_entropies")


def test_subclass_override_is_dispatched_plain_grpo_is_not():
    _needs_modern_scorer()
    Fused, Sub, gmpo = _classes(_user_compute_loss)
    model = _Model()
    assert grpo_subclass_compute_loss(_bind(Fused, model)) is None
    assert grpo_subclass_compute_loss(_bind(Sub, model)) is gmpo

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        return super(Wrapper, self).compute_loss(model, inputs, return_outputs, num_items_in_batch)

    Wrapper = type("Wrapper", (Sub,), {"compute_loss": compute_loss})
    assert grpo_subclass_compute_loss(_bind(Wrapper, model)) is gmpo
    Other = type("Other", (Fused,), {"log": lambda self, *a: None})
    assert grpo_subclass_compute_loss(_bind(Other, model)) is None


@pytest.mark.parametrize("beta", [0.0, 0.04])
@pytest.mark.parametrize("honours_flag", [True, False], ids = ["fused_route", "logits_route"])
def test_gmpo_loss_matches_trl_and_fp64_oracle(beta, honours_flag):
    _needs_modern_scorer()
    Fused, Sub, gmpo = _classes()
    model = _Model(honours_flag = honours_flag)
    raw = _inputs()
    inputs, _ = _with_old(raw, model, beta = beta)

    trl_trainer = _bind(Sub, model, beta = beta)
    trl_trainer._get_per_token_logps_and_entropies = lambda *a, **k: _reference_logps(
        trl_trainer, *a, **k
    )
    model.zero_grad()
    trl_loss = gmpo(trl_trainer, model, dict(inputs))
    trl_loss.backward()
    trl_grads = [p.grad.detach().clone() for p in (model.mix.weight, model.embed_tokens.weight)]

    ids, mask, k = _ids_and_mask(inputs)
    cur, _, _ = _reference_logps(trl_trainer, model, ids, mask, k)
    oracle = _oracle(cur.detach(), inputs, beta, ga = 2)
    assert abs(trl_loss.item() - oracle.item()) < 1e-12

    trainer = _bind(Sub, model, beta = beta)
    model.zero_grad()
    model.forwards.clear()
    loss = Sub.compute_loss(trainer, model, dict(inputs))
    loss.backward()
    grads = [p.grad.detach().clone() for p in (model.mix.weight, model.embed_tokens.weight)]

    route = "fused" if honours_flag else "logits"
    assert trainer._unsloth_grpo_subclass_loss_calls == 1
    assert trainer._unsloth_grpo_subclass_scorer == {route: 1}
    assert model.forwards == (["hidden"] if honours_flag else ["logits"])
    assert "_get_per_token_logps_and_entropies" not in trainer.__dict__
    assert abs(loss.item() - trl_loss.item()) < 1e-6, (loss.item(), trl_loss.item())
    assert abs(loss.item() - oracle.item()) < 1e-6
    for a, b in zip(grads, trl_grads):
        torch.testing.assert_close(a.double(), b.double(), atol = 1e-6, rtol = 1e-5)
    assert len(trainer._metrics["train"]["entropy"]) == 1
    assert "clip_ratio/region_mean" in trainer._metrics["train"]


@pytest.mark.parametrize("honours_flag", [True, False], ids = ["fused_route", "logits_route"])
def test_user_subclass_objective_trains_under_unsloth(honours_flag):
    _needs_modern_scorer()
    _, Sub, objective = _classes(_user_compute_loss)
    model = _Model(honours_flag = honours_flag)
    inputs, _ = _with_old(_inputs(), model)
    reference = _bind(Sub, model)
    reference._get_per_token_logps_and_entropies = lambda *a, **k: _reference_logps(
        reference, *a, **k
    )
    model.zero_grad()
    want = objective(reference, model, dict(inputs))
    want.backward()
    want_grads = [p.grad.detach().clone() for p in (model.mix.weight, model.embed_tokens.weight)]
    trainer = _bind(Sub, model)
    model.zero_grad()
    got = Sub.compute_loss(trainer, model, dict(inputs))
    got.backward()
    assert trainer._unsloth_grpo_subclass_scorer == {("fused" if honours_flag else "logits"): 1}
    assert abs(got.item() - want.item()) < 1e-6
    for p, w in zip((model.mix.weight, model.embed_tokens.weight), want_grads):
        torch.testing.assert_close(p.grad.double(), w.double(), atol = 1e-6, rtol = 1e-5)


def test_gmpo_differs_from_the_grpo_objective_the_fused_loss_computes():
    _gmpo_compute_loss()
    model = _Model()
    inputs, cur = _with_old(_inputs(), model)
    gmpo_value = _oracle(cur, inputs, beta = 0.0, ga = 2).item()
    mask = inputs["completion_mask"].double()
    ratio = torch.exp(cur - inputs["old_per_token_logps"])
    adv = inputs["advantages"][:, None]
    per_token = -torch.minimum(ratio * adv, ratio.clamp(1 - 0.2, 1 + 0.2) * adv)
    grpo_value = (((per_token * mask).sum(-1) / mask.sum(-1).clamp(min = 1.0)).mean() / 2).item()
    assert abs(gmpo_value - grpo_value) > 1e-2, (gmpo_value, grpo_value)


@pytest.mark.parametrize(
    "score_key,beta", [("old_per_token_logps", 0.0), ("ref_per_token_logps", 0.04)]
)
@pytest.mark.parametrize("honours_flag", [True, False], ids = ["fused_route", "logits_route"])
def test_rollout_scores_feed_the_subclass_objective(score_key, beta, honours_flag):
    """Rollout scores must have completion width, not the left-packed window, despite mixed prompt lengths."""
    _needs_modern_scorer()
    try:
        objective = _gmpo_compute_loss()
    except pytest.skip.Exception:
        objective = _user_compute_loss
    _, Sub, _ = _classes(objective)
    model = _Model(honours_flag = honours_flag)
    raw = _inputs()
    inputs = {k: v for k, v in raw.items() if k != "old_per_token_logps_offset"}
    trainer = _bind(Sub, model, beta = beta)
    ids, mask, width = _ids_and_mask(inputs)
    with torch.no_grad():
        scored = trainer._get_per_token_logps_and_entropies(model, ids, mask, width, batch_size = 2)[
            0
        ]
    assert scored.shape == inputs["completion_ids"].shape
    inputs[score_key] = scored
    model.zero_grad()
    loss = Sub.compute_loss(trainer, model, inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.mix.weight.grad).all()
    with torch.no_grad():
        current = trainer._get_per_token_logps_and_entropies(model, ids, mask, width)[0]
    cm = inputs["completion_mask"].bool()
    # Not exact: float64 matmuls batched differently may differ in the last bit on some CPUs.
    torch.testing.assert_close(current[cm], scored[cm], rtol = 0, atol = 1e-12)
    if objective is not _user_compute_loss:
        want = -inputs["advantages"].mean() / 2
        assert abs(loss.item() - want.item()) < 1e-12


def test_ddp_trainable_head_scores_from_logits(tmp_path):
    """Under DDP(find_unused_parameters=True) a trainable head used outside forward is marked ready twice."""
    _needs_modern_scorer()
    import torch.distributed as dist

    if not dist.is_available():
        pytest.skip("torch.distributed is unavailable")
    created = not dist.is_initialized()
    if created:
        dist.init_process_group(
            "gloo", init_method = f"file://{tmp_path / 'pg'}", rank = 0, world_size = 1
        )
    try:
        _, Sub, _ = _classes(_user_compute_loss)
        inputs, _ = _with_old(_inputs(), _Model())
        for frozen in (False, True):
            model = _Model(honours_flag = True)
            model.lm_head.weight.requires_grad_(not frozen)
            ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters = True)
            trainer = _bind(Sub, model)
            trainer.model_wrapped = ddp
            loss = Sub.compute_loss(trainer, ddp, dict(inputs))
            loss.backward()
            assert torch.isfinite(model.mix.weight.grad).all()
            assert trainer._unsloth_grpo_subclass_scorer == {("fused" if frozen else "logits"): 1}
    finally:
        if created:
            dist.destroy_process_group()


@pytest.mark.parametrize("prior", [None, "0", "1"])
def test_scorer_restores_the_callers_forward_mode(monkeypatch, prior):
    if prior is None:
        monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", prior)
    model = _Model()
    ids, mask, k = _ids_and_mask(_inputs())
    grpo_subclass_logps_and_entropies(_trainer(model), model, ids, mask, k)
    assert model.forwards == ["hidden"]
    assert os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES") == prior


def test_vllm_importance_sampling_correction_stays_live_for_subclass_objectives():
    """Keep vllm_importance_sampling_correction on, or subclass objectives hit KeyError."""
    grpo = _grpo_module()
    source = _class_method_source(grpo.__file__, "GRPOTrainer", "_generate_and_score_completions")
    if source is None or "vllm_importance_sampling_correction" not in source:
        pytest.skip("this TRL has no vLLM importance-sampling correction")
    rewritten = textwrap.dedent(
        rl.grpo_trainer__generate_and_score_completions("_generate_and_score_completions", source)
    )
    conditions = [
        node.test
        for node in ast.walk(ast.parse(rewritten))
        if isinstance(node, ast.If)
        and ast.unparse(node.test).endswith(
            "self.use_vllm and self.vllm_importance_sampling_correction"
        )
    ]
    assert len(conditions) >= 2
    Fused, Sub, _ = _classes(_user_compute_loss) if _unsloth_scorer() else (None, None, None)
    if Fused is None:
        pytest.skip("this TRL has no _get_per_token_logps_and_entropies")
    names = {"_unsloth_grpo_subclass_owner": grpo_subclass_compute_loss}
    for cls, want in ((Sub, True), (Fused, False)):
        trainer = _bind(cls, _Model())
        trainer.use_vllm = True
        trainer.vllm_importance_sampling_correction = True
        for test in conditions:
            got = eval(
                compile(ast.Expression(test), "<condition>", "eval"), names, {"self": trainer}
            )
            assert bool(got) is want, (cls.__name__, ast.unparse(test))


def test_subclass_scoring_methods_and_descriptors_are_honoured():
    _needs_modern_scorer()
    calls = []

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        calls.append(torch.is_grad_enabled())
        return super(Sub, self)._get_per_token_logps_and_entropies(*args, **kwargs)

    _, Sub, _ = _classes(
        _user_compute_loss,
        {"_get_per_token_logps_and_entropies": _get_per_token_logps_and_entropies},
    )
    model = _Model()
    inputs, _ = _with_old(_inputs(), model)
    trainer = _bind(Sub, model)
    Sub.compute_loss(trainer, model, dict(inputs)).backward()
    assert calls == [True]
    assert trainer._unsloth_grpo_subclass_scorer == {"fused": 1}

    def _scaled(self, model, inputs, scale):
        return scale * _user_compute_loss(self, model, inputs)

    _, Partial, _ = _classes(functools.partialmethod(_scaled, scale = 2.0))
    trainer = _bind(Partial, model)
    got = Partial.compute_loss(trainer, model, dict(inputs))
    want = _user_compute_loss(_bind(Sub, model), model, dict(inputs))
    assert abs(got.item() - 2.0 * want.item()) < 1e-9


@pytest.mark.parametrize("honours_flag", [True, False], ids = ["fused_capable", "logits_only"])
def test_sampling_candidates_are_scored_like_stock_trl(honours_flag):
    model = _Model(honours_flag = honours_flag)
    inputs = _inputs()
    ids, mask, k = _ids_and_mask(inputs)
    gen = torch.Generator().manual_seed(5)
    B, K = ids.size(0), 5
    support = torch.randint(0, V, (B, k, K), generator = gen)
    support[..., 0] = inputs["completion_ids"]
    support[..., 3:] = -1
    support[0, 0, 1:] = -1
    support[inputs["completion_mask"] == 0] = -1
    trainer = _trainer(model)
    logps, entropies = grpo_subclass_logps_and_entropies(
        trainer, model, ids, mask, k, batch_size = 3, compute_entropy = True, sampling_mask = support
    )[:2]
    assert trainer._unsloth_grpo_subclass_scorer == {"candidates": 2}

    logits = model(input_ids = ids, attention_mask = mask, logits_to_keep = k + 1).logits
    logits = logits[:, :-1][:, -k:] / trainer.temperature
    cand = logits.gather(-1, support.clamp(min = 0)).masked_fill(support < 0, -float("inf"))
    want = logits.gather(-1, inputs["completion_ids"][..., None]).squeeze(-1) - torch.logsumexp(
        cand, -1
    )
    cm = inputs["completion_mask"].bool()
    torch.testing.assert_close(logps[cm], want[cm], atol = 1e-10, rtol = 0)
    assert (logps[cm] <= 0).all() and (logps[0, 0] == 0)
    # The entropy stays that of the whole vocabulary, as in TRL's kernel.
    p = torch.softmax(logits, -1)
    torch.testing.assert_close(entropies[cm], -(p * torch.log_softmax(logits, -1)).sum(-1)[cm])
    (logps[cm].sum()).backward()
    assert torch.isfinite(model.mix.weight.grad).all()


def test_kept_set_reconstruction_is_refused_for_subclass_objectives(monkeypatch):
    _needs_modern_scorer()
    Fused, Sub, _ = _classes(_user_compute_loss)
    model = _Model()
    assert rl._unsloth_grpo_support_mismatch(_bind(Fused, model)) == []
    reasons = rl._unsloth_grpo_support_mismatch(_bind(Sub, model))
    assert any("overrides _compute_loss" in r for r in reasons), reasons

    import unsloth_zoo.rl_replacements as zoo_rl

    monkeypatch.setattr(
        zoo_rl, "grpo_truncated_support_kwargs", lambda trainer: {"top_k": 3}, raising = False
    )
    trainer = _bind(Sub, model)
    ids, mask, k = _ids_and_mask(_inputs())
    with pytest.warns(UserWarning, match = "overrides _compute_loss"):
        trainer._get_per_token_logps_and_entropies(model, ids, mask, k)
    assert trainer._unsloth_truncated_support_refused is True


def test_legacy_scorer_serves_subclass_objectives():
    legacy = _unsloth_legacy_scorer()
    Fused, Sub, objective = _classes(_legacy_user_compute_loss)
    model = _Model()
    inputs, _ = _with_old(_inputs(), model)
    ids, mask, k = _ids_and_mask(inputs)
    plain = _bind(Fused, model)
    assert legacy(plain, model, ids, mask, k) is None
    assert legacy(plain, model, ids, mask, k, 2) is None
    assert legacy(plain, model, ids, mask, k, compute_efficient = True) is None

    trainer = _bind(Sub, model)
    with torch.no_grad():
        got = legacy(trainer, model, ids, mask, k, 2)
        want = grpo_subclass_logps_and_entropies(_trainer(model), model, ids, mask, k)[0]
    assert got.shape == inputs["completion_ids"].shape
    torch.testing.assert_close(got, want, atol = 0, rtol = 0)

    reference = _bind(Sub, model)
    reference._get_per_token_logps = lambda *a, **kw: _reference_logps(reference, *a, **kw)[0]
    want_loss = objective(reference, model, dict(inputs))
    got_loss = Sub.compute_loss(trainer, model, dict(inputs))
    # The fused kernel scores in float32.
    assert abs(got_loss.item() - want_loss.item()) < 1e-6


def test_sample_weighting_stands_down_for_subclass_objectives(monkeypatch):
    _needs_modern_scorer()
    Fused, Sub, _ = _classes(_user_compute_loss)
    monkeypatch.setattr(rl, "_unsloth_grpo_sample_weight_mode", lambda: (True, False))
    rewards = torch.tensor([[1.0], [1.0], [0.0], [2.0]])
    cmask = torch.ones(4, 3)

    def state(cls):
        t = _bind(cls, _Model())
        t.args.loss_type = "dapo"
        t.num_generations = 2
        t.reward_weights = torch.ones(1)
        return t

    plain = rl._unsloth_grpo_sample_weight(state(Fused), "train", rewards, cmask, None, slice(0, 4))
    assert plain is not None
    with pytest.warns(UserWarning, match = "supplies its own _compute_loss"):
        assert (
            rl._unsloth_grpo_sample_weight(state(Sub), "train", rewards, cmask, None, slice(0, 4))
            is None
        )


@pytest.mark.parametrize("honours_flag", [True, False], ids = ["fused_route", "logits_route"])
def test_scorer_matches_trl_contract(honours_flag):
    inputs = _inputs()
    ids, mask, k = _ids_and_mask(inputs)
    model = _Model(honours_flag = honours_flag)
    trainer = _trainer(model)
    out = grpo_subclass_logps_and_entropies(
        trainer, model, ids, mask, k, batch_size = 3, compute_entropy = True
    )
    assert len(out) == (3 if _returns_aux_loss() else 2)
    logps, entropies = out[:2]
    assert logps.requires_grad
    assert entropies.requires_grad is MODERN

    logits = model(input_ids = ids, attention_mask = mask, logits_to_keep = k + 1).logits
    logits = logits[:, :-1][:, -k:] / trainer.temperature
    want = torch.log_softmax(logits, -1).gather(-1, inputs["completion_ids"][..., None]).squeeze(-1)
    p = torch.softmax(logits, -1)
    want_entropy = -(p * torch.log_softmax(logits, -1)).sum(-1)
    cm = inputs["completion_mask"].bool()
    torch.testing.assert_close(logps[cm].double(), want[cm], atol = 1e-6, rtol = 1e-6)
    torch.testing.assert_close(entropies[cm].double(), want_entropy[cm], atol = 1e-6, rtol = 1e-6)
    if MODERN:
        assert torch.count_nonzero(logps[~cm]) == 0
        assert torch.count_nonzero(entropies[~cm]) == 0
        (got,) = torch.autograd.grad(entropies[cm].sum(), model.mix.weight, retain_graph = True)
        (ref,) = torch.autograd.grad(want_entropy[cm].sum(), model.mix.weight)
        assert ref.abs().max() > 0
        torch.testing.assert_close(got.double(), ref, atol = 1e-5, rtol = 1e-4)
    with torch.no_grad():
        logps, entropies = grpo_subclass_logps_and_entropies(
            trainer, model, ids, mask, k, compute_entropy = True
        )[:2]
    assert not logps.requires_grad and not entropies.requires_grad


def test_trl_stock_scorer_parity_where_it_reads_logits():
    """TRL >= 1.15 scores through its fused lm_head, so stock parity only holds below it."""
    grpo = _grpo_module()
    stock_source = _class_method_source(
        grpo.__file__, "GRPOTrainer", "_get_per_token_logps_and_entropies"
    )
    if stock_source is None or "fused_lm_head=True" in stock_source:
        pytest.skip("TRL's scorer here does not read plain logits")
    ids, mask, _ = _ids_and_mask(_inputs())
    namespace = dict(vars(grpo))
    exec(compile("class _S:\n" + stock_source, "<trl stock>", "exec"), namespace)
    for honours_flag in (True, False):
        model = _Model(honours_flag = honours_flag)
        trainer = _trainer(model)
        out = grpo_subclass_logps_and_entropies(
            trainer, model, ids, mask, 5, batch_size = 2, compute_entropy = True
        )
        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
        try:
            ref = namespace["_S"]._get_per_token_logps_and_entropies(
                trainer, model, ids, mask, 5, batch_size = 2, compute_entropy = True
            )
        finally:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        assert len(ref) == len(out)
        torch.testing.assert_close(out[0].double(), ref[0].double(), atol = 1e-5, rtol = 1e-5)
        torch.testing.assert_close(out[1].double(), ref[1].double(), atol = 1e-5, rtol = 1e-5)


def test_head_projection_and_forward_run_in_scope(monkeypatch):
    """Head projection needs autocast; forward needs the left-padding mask (GPT-OSS drops it)."""
    import unsloth.models._fused_rl_logprobs as fused

    seen = []
    original = fused.score_hidden_states

    def spy(*args, **kwargs):
        seen.append(torch.is_autocast_enabled("cpu"))
        return original(*args, **kwargs)

    monkeypatch.setattr(fused, "score_hidden_states", spy)
    model = _Model()
    trainer = _trainer(model)
    trainer.args.bf16, trainer.args.mixed_precision = True, "bf16"
    ids, mask, k = _ids_and_mask(_inputs())
    grpo_subclass_logps_and_entropies(trainer, model, ids, mask, k)
    assert seen == [True]
    assert model.keep_padding_mask == [True]
    assert "_unsloth_keep_padding_mask" not in model.__dict__


def test_scorer_edge_inputs():
    model = _Model()
    ids, mask, k = _ids_and_mask(_inputs())
    trainer = _trainer(model, temperature = 0.7)
    want = grpo_subclass_logps_and_entropies(trainer, model, ids, mask, k)[0]
    unset = _trainer(model, temperature = 0.7)
    unset.temperature = None
    torch.testing.assert_close(
        grpo_subclass_logps_and_entropies(unset, model, ids, mask, k)[0], want
    )

    out = grpo_subclass_logps_and_entropies(trainer, model, ids, mask, 0, compute_entropy = True)
    assert out[0].shape == (ids.size(0), 0) and out[1].shape == (ids.size(0), 0)

    with pytest.raises(NotImplementedError, match = "pixel_values"):
        grpo_subclass_logps_and_entropies(trainer, model, ids, mask, 3, pixel_values = torch.zeros(1))
    grpo_subclass_logps_and_entropies(
        trainer, model, ids, mask, 3, pixel_values = None, num_images = None
    )


def test_gmpo_warns_that_it_ignores_the_vllm_correction():
    _needs_modern_scorer()
    _, Sub, _ = _classes()
    model = _Model()
    inputs, _ = _with_old(_inputs(), model)
    trainer = _bind(Sub, model)
    trainer.use_vllm = True
    trainer.vllm_importance_sampling_correction = True
    with pytest.warns(UserWarning, match = "does not apply the vLLM importance-sampling"):
        Sub.compute_loss(trainer, model, dict(inputs))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Sub.compute_loss(trainer, model, dict(inputs))


def test_old_logps_shortcuts_stand_down_for_subclass_losses(monkeypatch):
    _needs_modern_scorer()
    Fused, Sub, _ = _classes(_user_compute_loss)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "1")
    model = _Model()
    model.train(False)

    def _state(cls):
        t = _bind(cls, model)
        t.use_vllm = True
        t.vllm_importance_sampling_correction = True
        t.num_iterations = 2
        t.args = SimpleNamespace(
            gradient_accumulation_steps = 4,
            steps_per_generation = 1,
            loss_type = "dapo",
            bf16 = False,
            fp16 = False,
            mixed_precision = "no",
        )
        return t

    cmask = torch.ones(2, 3, dtype = torch.long)
    logps = torch.zeros(2, 3)
    sub = _state(Sub)
    assert rl._unsloth_grpo_old_logps_from_new(sub) is False
    assert rl._unsloth_grpo_old_logps_store(sub) is False
    with pytest.warns(UserWarning, match = "overrides _compute_loss"):
        assert rl._unsloth_grpo_rollout_logps_as_old(sub, logps, cmask) is False
    plain = _state(Fused)

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        rl._unsloth_grpo_rollout_logps_as_old(plain, logps, cmask)
    assert not any("overrides _compute_loss" in str(w.message) for w in caught)
