# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO concatenated_forward scored from hidden states (TRL < 0.29) must match TRL's own logits path: loss, every
metric and every gradient. CPU only: the rl_replacements helpers are lifted via ast and the zoo kernel is loaded by
path, so neither package import (which wants a GPU) runs."""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")

REPO = Path(__file__).resolve().parents[1]
SOURCE_PATH = REPO / "unsloth" / "models" / "rl_replacements.py"
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"

HELPERS = (
    "_unsloth_get_model_config",
    "_unsloth_text_configs",
    "_unsloth_get_final_logit_softcapping",
    "_unsloth_resolve_logit_scales",
    "_unsloth_grpo_returns_hidden_states",
    "_unsloth_forward_returns_hidden_states",
    "_unsloth_grpo_hidden_states_signal",
    "_unsloth_pref_returns_hidden_states",
    "_unsloth_gkd_dense_head",
    "_unsloth_global_module_hooks",
    "_unsloth_gkd_logit_transforms",
    "_unsloth_pref_logit_transforms",
    "_unsloth_stock_logps_hook",
    "_unsloth_dpo_chunked_head",
    "_unsloth_no_kv_cache_kwargs",
    "_unsloth_dpo_model_forward",
    "_unsloth_dpo_returns_hidden_states",
    "_unsloth_dpo_hidden_logps",
    "_unsloth_dpo_nll",
    "dpo_trainer_chunked_logprobs",
    "_unsloth_kto_hidden_logps",
    "kto_trainer_chunked_logprobs",
)
CONSTANTS = (
    "_DPO_VISION_KEYS",
    "_DPO_CF_FORWARD",
    "_DPO_CF_LOGPS",
    "_DPO_CF_START",
    "_DPO_CF_CHOSEN",
    "_DPO_CF_CE",
    "_DPO_CF_LD",
    "_KTO_FORWARD",
    "_KTO_LOGPS",
)
# Absent on older trees: not required here, so the WPO tests fail on behaviour instead.
OPTIONAL = ("_unsloth_dpo_lssp_kwargs", "_DPO_CF_WPO")


def _zoo_kernel():
    zoo = os.environ.get("UNSLOTH_ZOO_PATH")
    candidates = [Path(zoo)] if zoo else []
    spec = importlib.util.find_spec("unsloth_zoo")
    if spec is not None and spec.submodule_search_locations:
        candidates += [Path(p).parent for p in spec.submodule_search_locations]
    for root in candidates:
        path = root / "unsloth_zoo" / "fused_losses" / "chunked_logprob.py"
        if path.exists():
            break
    else:
        pytest.skip(reason = "unsloth_zoo has no fused_losses/chunked_logprob.py")
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    stub = types.ModuleType("unsloth_zoo.temporary_patches.common")
    stub.torch_compile_options = {}
    stub.CHUNK_ALIGN_ROWS = 1  # UNSLOTH_CE_CHUNK_ALIGN off (unsloth-zoo#1773)
    saved = {
        k: sys.modules.get(k)
        for k in ("unsloth_zoo", "unsloth_zoo.temporary_patches", stub.__name__)
    }
    sys.modules.setdefault("unsloth_zoo", types.ModuleType("unsloth_zoo"))
    sys.modules.setdefault(
        "unsloth_zoo.temporary_patches", types.ModuleType("unsloth_zoo.temporary_patches")
    )
    sys.modules[stub.__name__] = stub
    try:
        module_spec = importlib.util.spec_from_file_location("_zoo_chunked_logprob", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


def _helpers():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in HELPERS + OPTIONAL)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in CONSTANTS + OPTIONAL for t in n.targets)
        )
    ]
    ns = {
        "os": os,
        "re": re,
        "torch": torch,
        "inspect": inspect,
        "textwrap": textwrap,
        "detect_logit_transforms": None,
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), ns)
    missing = [n for n in HELPERS + CONSTANTS if n not in ns]
    assert not missing, missing
    kernel = _zoo_kernel()
    ns["_unsloth_masked_logprobs"] = kernel.unsloth_masked_logprobs
    ns["_unsloth_chunked_logprobs"] = kernel.unsloth_chunked_logprobs
    try:
        from unsloth_zoo.fused_losses.preference_loss import linear_mean_logits
    except Exception:
        linear_mean_logits = None
    ns["_unsloth_linear_mean_logits"] = linear_mean_logits
    try:
        from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
    except Exception:
        fused_linear_logprobs = None
    ns["_unsloth_fused_linear_logprobs"] = fused_linear_logprobs
    return ns


_STOCK = {}


def _stock_module(mod):
    """A fresh copy of TRL's module: importing unsloth (conftest does, for its import fixes) replaces the trainer
    classes in TRL's modules with Unsloth's generated ones, so re-execute TRL's own file under a sibling name."""
    if mod.__name__ not in _STOCK:
        import importlib.util

        spec = importlib.util.spec_from_file_location(mod.__name__ + "_stock", mod.__file__)
        fresh = importlib.util.module_from_spec(spec)
        # Registered, so datasets' dill pickles its map functions by reference, not by value with every global.
        sys.modules[spec.name] = fresh
        spec.loader.exec_module(fresh)
        _STOCK[mod.__name__] = fresh
    return _STOCK[mod.__name__]


def _stock(mod, name):
    return getattr(_stock_module(mod), name)


@pytest.fixture(scope = "module")
def env():
    import trl.import_utils as iu

    iu._mergekit_available = False  # a broken mergekit dist-info here would fail the trainer import
    import trl.trainer.dpo_trainer as dpo_mod

    if not hasattr(_stock(dpo_mod, "DPOTrainer"), "concatenated_forward"):
        pytest.skip(reason = "TRL >= 0.29 has no concatenated_forward")
    ns = _helpers()
    source = inspect.getsource(_stock(dpo_mod, "DPOTrainer").concatenated_forward)
    # Class-indented, as unsloth/models/rl.py hands it to RL_FUNCTIONS.
    patched = ns["dpo_trainer_chunked_logprobs"]("concatenated_forward", source)
    assert patched != source, "rewrite did not apply to the installed TRL"
    g = dict(vars(_stock_module(dpo_mod)))
    g.update({k: v for k, v in ns.items() if not k.startswith("__")})
    exec(compile(textwrap.dedent(patched), "<patched concatenated_forward>", "exec"), g)
    return dpo_mod, g["concatenated_forward"]


def _honour_hidden_states(model):
    """What Unsloth's forward does under UNSLOTH_RETURN_HIDDEN_STATES=1: the final hidden states as ``.logits``."""
    original = model.forward

    def forward(*args, **kwargs):
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = True
        out = original(*args, **kwargs)
        out.logits = out.hidden_states[-1]
        return out

    model.forward = forward
    return model


def _honour_hidden_states_no_logits(model):
    original = model.forward

    def forward(input_ids = None, **kwargs):
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(input_ids, **kwargs)
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("logits_to_keep", None)
        out = model.model(input_ids, **kwargs)
        return types.SimpleNamespace(logits = out.last_hidden_state)

    model.forward = forward
    return model


class _VocabAllocations:
    def __init__(self, vocab):
        from torch.utils._python_dispatch import TorchDispatchMode

        sizes = self.sizes = []

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(
                self,
                func,
                types_,
                args = (),
                kwargs = None,
            ):
                out = func(*args, **(kwargs or {}))
                for t in out if isinstance(out, (tuple, list)) else (out,):
                    if torch.is_tensor(t) and t.dim() >= 2 and t.shape[-1] == vocab:
                        sizes.append(t.numel())
                return out

        self.mode = Mode()

    def __enter__(self):
        self.mode.__enter__()
        return self

    def __exit__(self, *exc):
        return self.mode.__exit__(*exc)


def _dataset():
    from datasets import Dataset

    g = torch.Generator().manual_seed(0)
    words = "the of and to in is that for it as with was on be by this are from at or an".split()

    def text(n):
        return " ".join(words[i] for i in torch.randint(len(words), (n,), generator = g).tolist())

    return Dataset.from_list(
        [
            {"prompt": text(5 + i), "chosen": text(9 + 2 * i), "rejected": text(4 + 3 * i)}
            for i in range(4)
        ]
    )


def _completion_logps(trainer, model, batch):
    from trl.trainer.utils import flush_left

    cb = trainer.concatenated_inputs(batch, padding_value = 0)
    input_ids = torch.cat((cb["prompt_input_ids"], cb["completion_input_ids"]), dim = 1)
    attention_mask = torch.cat(
        (cb["prompt_attention_mask"], cb["completion_attention_mask"]), dim = 1
    )
    completion = torch.cat(
        (torch.zeros_like(cb["prompt_attention_mask"]), cb["completion_attention_mask"]), dim = 1
    )
    attention_mask, input_ids, completion = flush_left(attention_mask, input_ids, completion)
    logits = model(input_ids = input_ids, attention_mask = attention_mask).logits
    logps = torch.log_softmax(logits[:, :-1].double(), dim = -1)
    logps = logps.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    return logps, completion[:, 1:].bool()


def _trl1_ld_logps(trainer, model, batch):
    logps, mask = _completion_logps(trainer, model, batch)
    pos = mask.cumsum(dim = 1)
    lens = mask.sum(dim = 1)
    n = lens.shape[0] // 2
    shared = torch.minimum(lens[:n], lens[n:]).repeat(2).unsqueeze(1)
    front = (logps * (mask & (pos <= shared))).sum(dim = 1)
    rear = (logps * (mask & (pos > shared))).sum(dim = 1)
    out = front + trainer.args.ld_alpha * rear
    return out[:n], out[n:]


def _trl1_ld_trainer(cls):
    def concatenated_forward(
        self,
        model,
        batch,
        is_ref_model = False,
    ):
        out = cls.concatenated_forward(self, model, batch, is_ref_model = is_ref_model)
        if self.args.ld_alpha is not None and not is_ref_model:
            chosen, rejected = _trl1_ld_logps(self, model, batch)
            out["chosen_logps"] = chosen.to(out["chosen_logps"].dtype)
            out["rejected_logps"] = rejected.to(out["rejected_logps"].dtype)
        return out

    return type("TRL1LDDPOTrainer", (cls,), {"concatenated_forward": concatenated_forward})


def _run(
    dpo_mod,
    forward,
    cfg_kwargs,
    chunked,
    ref = "model",
    honour = True,
    peft_ref = False,
    dtype = torch.float32,
    grad_accum = 1,
    count_vocab = False,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype = dtype)
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}  # transformers 5 dropped it; stock TRL < 0.26 still writes to it
    tok = AutoTokenizer.from_pretrained(TINY)
    if cfg_kwargs.get("use_weighting"):
        # Near-uniform logits clamp every WPO weight to 1; sharpening them keeps the weights below 1.
        with torch.no_grad():
            model.get_output_embeddings().weight.mul_(30.0)
    ref_model = copy.deepcopy(model) if ref == "model" else None
    with torch.no_grad():  # a ref that differs from the policy, so the margins are not all zero
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if honour:
        wrap = _honour_hidden_states_no_logits if count_vocab else _honour_hidden_states
        wrap(model)
        if ref_model is not None:
            wrap(ref_model)
    cls = _stock(dpo_mod, "DPOTrainer")
    if chunked:
        cls = type(
            "PatchedDPOTrainer", (_stock(dpo_mod, "DPOTrainer"),), {"concatenated_forward": forward}
        )
    elif cfg_kwargs.get("ld_alpha") is not None:
        cls = _trl1_ld_trainer(cls)
    cfg = dpo_mod.DPOConfig(
        output_dir = str(REPO / ".pytest_dpo_chunked"),
        per_device_train_batch_size = 4,
        report_to = "none",
        use_cpu = True,
        max_length = 64,
        dataset_num_proc = None,
        **cfg_kwargs,
    )
    # In process: a worker pool would pickle the map function, whose globals hold torch's config module.
    cfg.dataset_num_proc = None
    trainer = cls(
        model = model, ref_model = ref_model, args = cfg, train_dataset = _dataset(), processing_class = tok
    )
    batch = next(iter(trainer.get_train_dataloader()))
    vocab = trainer.model.get_output_embeddings().weight.shape[0]
    counter = _VocabAllocations(vocab) if count_vocab else contextlib.nullcontext()
    rows = batch["prompt_input_ids"].shape[0]
    step = rows // grad_accum
    losses, metrics = [], {}
    with counter:
        for start in range(0, rows, step):
            micro = {k: v[start : start + step] for k, v in batch.items()}
            loss, metrics_ = trainer.get_batch_loss_metrics(
                trainer.model, micro, train_eval = "train"
            )
            (loss / grad_accum).backward()
            losses.append(loss.detach())
            for k, v in metrics_.items():
                metrics.setdefault(k, []).append(v)
    loss = torch.stack(losses).mean()
    metrics = {k: sum(v) / len(v) for k, v in metrics.items()}
    grads = {n: p.grad.clone() for n, p in trainer.model.named_parameters() if p.grad is not None}
    if count_vocab:
        lengths = [b.shape[1] for k, b in batch.items() if k.endswith("input_ids")]
        trainer._test_vocab_sizes = counter.sizes
        trainer._test_full_logits = 2 * step * (max(lengths) if lengths else 0) * vocab
    return trainer, loss.detach(), metrics, grads


CASES = {
    "sigmoid": {"loss_type": "sigmoid"},
    "ipo": {"loss_type": "ipo"},
    "hinge_rpo": {"loss_type": "hinge", "rpo_alpha": 0.5},
    "sigmoid_sft": {"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, 0.7]},
    "robust_ld": {"loss_type": "robust", "ld_alpha": 0.5},
    "precompute": {"loss_type": "sigmoid", "precompute_ref_log_probs": True},
}


@pytest.mark.parametrize("case", list(CASES))
def test_matches_trl(env, case):
    dpo_mod, forward = env
    kwargs = dict(CASES[case])
    if "ld_alpha" in kwargs and "ld_alpha" not in dpo_mod.DPOConfig.__dataclass_fields__:
        pytest.skip(reason = "this TRL has no ld_alpha field")
    if (
        isinstance(kwargs.get("loss_type"), list)
        and "loss_weights" not in dpo_mod.DPOConfig.__dataclass_fields__
    ):
        pytest.skip(reason = "this TRL has no multi-loss DPO")
    _, base_loss, base_metrics, base_grads = _run(dpo_mod, forward, kwargs, chunked = False)
    trainer, loss, metrics, grads = _run(dpo_mod, forward, kwargs, chunked = True)
    assert trainer._unsloth_dpo_chunked_calls >= 1
    assert torch.allclose(loss, base_loss, atol = 1e-5, rtol = 1e-5), (case, loss, base_loss)
    assert metrics.keys() == base_metrics.keys()
    for k in base_metrics:
        assert abs(metrics[k] - base_metrics[k]) <= 1e-5 + 1e-5 * abs(base_metrics[k]), (
            case,
            k,
            metrics[k],
            base_metrics[k],
        )
    assert grads.keys() == base_grads.keys()
    worst = max(
        (grads[n] - base_grads[n]).abs().max().item() / (base_grads[n].abs().max().item() + 1e-12)
        for n in grads
    )
    assert worst < 1e-4, (case, worst)
    print(
        f"{case}: loss {loss.item():.6f} vs {base_loss.item():.6f}, worst rel grad diff {worst:.2e}, calls {trainer._unsloth_dpo_chunked_calls}"
    )


@pytest.mark.parametrize("padding_free", [False, True])
def test_ld_dpo_counts_from_the_completion_start(env, padding_free):
    dpo_mod, forward = env
    if "ld_alpha" not in dpo_mod.DPOConfig.__dataclass_fields__:
        pytest.skip(reason = "this TRL has no ld_alpha field")
    cfg = {"loss_type": "sigmoid", "ld_alpha": 0.5, "padding_free": padding_free}
    trainer, _, _, _ = _run(dpo_mod, forward, cfg, chunked = True)
    assert (getattr(trainer, "_unsloth_dpo_chunked_calls", 0) == 0) == padding_free
    batch = next(iter(trainer.get_train_dataloader()))
    out = trainer.concatenated_forward(trainer.model, batch)
    with torch.no_grad():
        want = _trl1_ld_logps(trainer, trainer.model, batch)
    got = (out["chosen_logps"].double(), out["rejected_logps"].double())
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("hidden", [True, False])
@pytest.mark.parametrize("key", ["rpo_alpha", "sft"])
def test_nll_keeps_completion_token_id_zero(env, key, hidden):
    dpo_mod, forward = env
    if key == "sft" and "loss_weights" not in dpo_mod.DPOConfig.__dataclass_fields__:
        pytest.skip(reason = "this TRL has no multi-loss DPO")
    cfg = {"rpo_alpha": 0.5} if key == "rpo_alpha" else {"loss_type": ["sigmoid", "sft"]}
    trainer, _, _, _ = _run(dpo_mod, forward, cfg, chunked = True, honour = hidden)
    assert (getattr(trainer, "_unsloth_dpo_chunked_calls", 0) > 0) == hidden
    batch = next(iter(trainer.get_train_dataloader()))
    batch["chosen_input_ids"][batch["chosen_attention_mask"].bool()] = 0
    out = trainer.concatenated_forward(trainer.model, batch)
    with torch.no_grad():
        logps, mask = _completion_logps(trainer, trainer.model, batch)
        n = logps.shape[0] // 2
        want = -logps[:n][mask[:n]].mean()
    assert torch.isfinite(out["nll_loss"]), out["nll_loss"]
    torch.testing.assert_close(out["nll_loss"].double(), want, rtol = 1e-4, atol = 1e-4)


def test_forward_without_flag_keeps_trl_math(env):
    dpo_mod, forward = env
    _, base_loss, _, _ = _run(
        dpo_mod, forward, {"loss_type": "sigmoid"}, chunked = False, honour = False
    )
    trainer, loss, _, _ = _run(
        dpo_mod, forward, {"loss_type": "sigmoid"}, chunked = True, honour = False
    )
    assert getattr(trainer, "_unsloth_dpo_chunked_calls", 0) == 0
    assert (
        trainer._unsloth_dpo_chunked_fallbacks.get("forward returned logits, not hidden states", 0)
        >= 1
    )
    assert torch.allclose(loss, base_loss, atol = 1e-6)
    assert "UNSLOTH_RETURN_HIDDEN_STATES" not in os.environ


def _rel_grad_diff(grads, want):
    assert grads.keys() == want.keys()
    return max(
        (grads[n] - want[n]).abs().max().item() / (want[n].abs().max().item() + 1e-12) for n in want
    )


WPO_CASES = {
    "sigmoid": {"loss_type": "sigmoid"},
    "ipo_rpo": {"loss_type": "ipo", "rpo_alpha": 0.5},
}


@pytest.mark.parametrize("grad_accum", [1, 2])
@pytest.mark.parametrize("case", list(WPO_CASES))
def test_use_weighting_is_chunked_and_matches_trl(env, case, grad_accum):
    dpo_mod, forward = env
    kwargs = {"use_weighting": True, **WPO_CASES[case]}
    run = dict(count_vocab = True, grad_accum = grad_accum)
    _, oracle_loss, oracle_metrics, oracle_grads = _run(
        dpo_mod, forward, kwargs, chunked = False, dtype = torch.float64, **run
    )
    trl_trainer, trl_loss, trl_metrics, trl_grads = _run(
        dpo_mod, forward, kwargs, chunked = False, **run
    )
    trainer, loss, metrics, grads = _run(dpo_mod, forward, kwargs, chunked = True, **run)
    fallbacks = getattr(trainer, "_unsloth_dpo_chunked_fallbacks", {})
    assert getattr(trainer, "_unsloth_dpo_chunked_calls", 0) >= 2 * grad_accum, fallbacks
    assert not fallbacks, fallbacks
    full = trainer._test_full_logits
    assert max(trl_trainer._test_vocab_sizes) >= full
    assert max(trainer._test_vocab_sizes, default = 0) < full, (max(trainer._test_vocab_sizes), full)
    _, plain_loss, _, _ = _run(
        dpo_mod, forward, WPO_CASES[case], chunked = True, grad_accum = grad_accum
    )
    assert not torch.allclose(plain_loss, loss, atol = 1e-6, rtol = 1e-6)
    assert torch.allclose(loss, trl_loss, atol = 1e-5, rtol = 1e-5), (loss, trl_loss)
    assert metrics.keys() == trl_metrics.keys()
    for k in trl_metrics:
        assert abs(metrics[k] - trl_metrics[k]) <= 1e-5 + 1e-5 * abs(trl_metrics[k]), (
            k,
            metrics[k],
            trl_metrics[k],
        )
    assert _rel_grad_diff(grads, trl_grads) < 1e-4
    oracle_grads = {n: g.float() for n, g in oracle_grads.items()}
    err_loss = (loss.double() - oracle_loss).abs().item()
    trl_err_loss = (trl_loss.double() - oracle_loss).abs().item()
    assert err_loss <= 4 * trl_err_loss + 1e-6, (err_loss, trl_err_loss)
    err_grad = _rel_grad_diff(grads, oracle_grads)
    trl_err_grad = _rel_grad_diff(trl_grads, oracle_grads)
    assert err_grad <= 4 * trl_err_grad + 1e-5, (err_grad, trl_err_grad)
    w = "policy_weights"
    print(
        f"wpo {case} ga={grad_accum}: loss {loss.item():.8f} trl {trl_loss.item():.8f} fp64 {oracle_loss.item():.8f}"
        f" | grad rel err vs fp64 {err_grad:.2e} (trl fp32 {trl_err_grad:.2e}) | max vocab tensor"
        f" {max(trainer._test_vocab_sizes, default = 0)} vs TRL {max(trl_trainer._test_vocab_sizes)} (full {full})"
    )


def test_use_weighting_falls_back_without_the_kernel_statistic(env):
    dpo_mod, forward = env
    g = forward.__globals__["_unsloth_dpo_chunked_head"].__globals__
    saved = g["_unsloth_fused_linear_logprobs"]
    g["_unsloth_fused_linear_logprobs"] = lambda hidden, weight, targets, **kw: None
    try:
        _, base_loss, _, _ = _run(dpo_mod, forward, {"use_weighting": True}, chunked = False)
        trainer, loss, _, _ = _run(dpo_mod, forward, {"use_weighting": True}, chunked = True)
    finally:
        g["_unsloth_fused_linear_logprobs"] = saved
    assert getattr(trainer, "_unsloth_dpo_chunked_calls", 0) == 0
    assert "use_weighting needs full-vocabulary log-probs" in trainer._unsloth_dpo_chunked_fallbacks
    assert torch.allclose(loss, base_loss, atol = 1e-6)


_GLOBAL_HOOKS = {
    "forward": "register_module_forward_hook",
    "forward_pre": "register_module_forward_pre_hook",
    "full_backward": "register_module_full_backward_hook",
    "full_backward_pre": "register_module_full_backward_pre_hook",
}


@pytest.mark.parametrize("hook", list(_GLOBAL_HOOKS))
def test_global_module_hook_falls_back(env, hook):
    # torch's global module hooks apply to every module: the fused path never calls the head.
    from torch.nn.modules import module as module_hooks

    dpo_mod, forward = env
    _, base_loss, _, _ = _run(dpo_mod, forward, {}, chunked = False)
    trainer, _, _, _ = _run(dpo_mod, forward, {}, chunked = True)
    assert trainer._unsloth_dpo_chunked_calls > 0, "control: the fused path runs without hooks"
    handle = getattr(module_hooks, _GLOBAL_HOOKS[hook])(lambda *a: None)
    try:
        trainer, loss, _, _ = _run(dpo_mod, forward, {}, chunked = True)
    finally:
        handle.remove()
    assert getattr(trainer, "_unsloth_dpo_chunked_calls", 0) == 0
    assert "output head has hooks or a patched forward" in trainer._unsloth_dpo_chunked_fallbacks
    assert torch.allclose(loss, base_loss, atol = 1e-6)
    trainer, _, _, _ = _run(dpo_mod, forward, {}, chunked = True)
    assert trainer._unsloth_dpo_chunked_calls > 0, "removing the hook must restore the fused path"


TRL_TAGS = [
    "v0.18.2",
    "v0.19.1",
    "v0.20.0",
    "v0.21.0",
    "v0.22.2",
    "v0.23.1",
    "v0.24.0",
    "v0.25.1",
    "v0.26.2",
    "v0.27.2",
    "v0.28.0",
]


@pytest.mark.parametrize("tag", TRL_TAGS)
def test_rewrite_applies_across_trl(tag):
    repo = os.environ.get("TRL_HISTORY")
    if not repo or not Path(repo, ".git").exists():
        pytest.skip(reason = "set TRL_HISTORY to a huggingface/trl clone")
    text = subprocess.run(
        ["git", "-C", repo, "show", f"{tag}:trl/trainer/dpo_trainer.py"],
        capture_output = True,
        text = True,
        check = True,
    ).stdout
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "DPOTrainer"
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "concatenated_forward"
    )
    source = (
        "\n".join(text.splitlines()[fn.lineno - 1 - len(fn.decorator_list) : fn.end_lineno]) + "\n"
    )
    ns = _helpers()
    patched = ns["dpo_trainer_chunked_logprobs"]("concatenated_forward", source)
    assert patched != source
    compile(textwrap.dedent(patched), tag, "exec")
    assert patched.count("_unsloth_dpo_hidden") >= 5
    assert "_unsloth_dpo_chosen_mask," in patched
    assert "ignore_index=0" not in patched
    assert ns["dpo_trainer_chunked_logprobs"]("concatenated_forward", patched) == patched


def _trl_source(tag, paths, cls_name, fn_name):
    repo = os.environ.get("TRL_HISTORY")
    if not repo or not Path(repo, ".git").exists():
        pytest.skip(reason = "set TRL_HISTORY to a huggingface/trl clone")
    for path in paths:
        r = subprocess.run(
            ["git", "-C", repo, "show", f"{tag}:{path}"], capture_output = True, text = True
        )
        if r.returncode == 0 and f"class {cls_name}" in r.stdout:
            text = r.stdout
            break
    else:
        return None
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    fn = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if fn is None:
        return None
    return (
        "\n".join(text.splitlines()[fn.lineno - 1 - len(fn.decorator_list) : fn.end_lineno]) + "\n"
    )


KTO_PATHS = ("trl/experimental/kto/kto_trainer.py", "trl/trainer/kto_trainer.py")


@pytest.mark.parametrize("tag", TRL_TAGS + ["v0.29.1", "v1.0.0", "v1.5.0"])
def test_kto_rewrite_applies_across_trl(tag):
    source = _trl_source(tag, KTO_PATHS, "KTOTrainer", "forward")
    ns = _helpers()
    patched = ns["kto_trainer_chunked_logprobs"]("forward", source)
    assert patched != source
    compile(textwrap.dedent(patched), tag, "exec")
    assert "_unsloth_kto_hidden_logps(" in patched and "self.get_batch_logps(" in patched
    assert ns["kto_trainer_chunked_logprobs"]("forward", patched) == patched


@pytest.mark.parametrize("tag", ["v1.10.0", "v1.14.2", "v1.15.0"])
def test_kto_newer_trl_untouched(tag):
    source = _trl_source(tag, KTO_PATHS, "KTOTrainer", "forward")
    if source is None:
        return
    assert _helpers()["kto_trainer_chunked_logprobs"]("forward", source) == source


def _kto_run(
    cfg_kwargs,
    chunked,
    honour = True,
):
    import trl.import_utils as iu

    iu._mergekit_available = False
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        import trl.experimental.kto.kto_trainer as kto_mod
    except ImportError:
        import trl.trainer.kto_trainer as kto_mod
    ns = _helpers()
    stock_forward = getattr(_stock(kto_mod, "KTOTrainer"), "forward", None)
    if stock_forward is None:
        pytest.skip(reason = "installed KTOTrainer has no forward (TRL >= 1.10)")
    source = inspect.getsource(stock_forward)
    patched = ns["kto_trainer_chunked_logprobs"]("forward", source)
    if patched == source:
        # Skip because TRL >= 1.10 restructured KTO; the release-tag test covers the rewrite.
        pytest.skip(
            reason = "installed KTOTrainer.forward has no rewritable get_batch_logps call (TRL >= 1.10)"
        )
    g = dict(vars(_stock_module(kto_mod)))
    g.update({k: v for k, v in ns.items() if not k.startswith("__")})
    exec(compile(textwrap.dedent(patched), "<patched kto forward>", "exec"), g)

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype = torch.float32)
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}  # transformers 5 dropped it; stock TRL < 0.26 still writes to it
    tok = AutoTokenizer.from_pretrained(TINY)
    ref_model = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if honour:
        _honour_hidden_states(model)
        _honour_hidden_states(ref_model)
    cls = _stock(kto_mod, "KTOTrainer")
    if chunked:
        cls = type("PatchedKTOTrainer", (_stock(kto_mod, "KTOTrainer"),), {"forward": g["forward"]})
    rows = _dataset()
    ds = Dataset.from_list(
        [
            {
                "prompt": r["prompt"],
                "completion": r["chosen" if i % 2 else "rejected"],
                "label": bool(i % 2),
            }
            for i, r in enumerate(rows)
        ]
    )
    cfg = kto_mod.KTOConfig(
        output_dir = str(REPO / ".pytest_kto_chunked"),
        per_device_train_batch_size = 4,
        report_to = "none",
        use_cpu = True,
        max_length = 64,
        # TRL 0.29 dropped KTOConfig.max_prompt_length.
        **(
            {"max_prompt_length": 32}
            if "max_prompt_length" in kto_mod.KTOConfig.__dataclass_fields__
            else {}
        ),
        dataset_num_proc = None,
        **cfg_kwargs,
    )
    # In process: a worker pool would pickle the map function, whose globals hold torch's config module.
    cfg.dataset_num_proc = None
    trainer = cls(
        model = model, ref_model = ref_model, args = cfg, train_dataset = ds, processing_class = tok
    )
    batch = next(iter(trainer.get_train_dataloader()))
    loss, metrics = trainer.get_batch_loss_metrics(trainer.model, batch)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in trainer.model.named_parameters() if p.grad is not None}
    return trainer, loss.detach(), metrics, grads


@pytest.mark.parametrize("cfg", [{}, {"loss_type": "apo_zero_unpaired"}])
def test_kto_matches_trl(cfg):
    _, base_loss, base_metrics, base_grads = _kto_run(cfg, chunked = False)
    trainer, loss, metrics, grads = _kto_run(cfg, chunked = True)
    assert trainer._unsloth_dpo_chunked_calls >= 1
    assert torch.allclose(loss, base_loss, atol = 1e-5, rtol = 1e-5), (loss, base_loss)
    assert metrics.keys() == base_metrics.keys()
    for k in base_metrics:
        assert abs(metrics[k] - base_metrics[k]) <= 1e-4 + 1e-5 * abs(base_metrics[k]), (
            k,
            metrics[k],
            base_metrics[k],
        )
    worst = max(
        (grads[n] - base_grads[n]).abs().max().item() / (base_grads[n].abs().max().item() + 1e-12)
        for n in grads
    )
    assert worst < 1e-4, worst
    print(
        f"kto {cfg}: loss {loss.item():.6f} vs {base_loss.item():.6f}, worst rel grad diff {worst:.2e}"
    )


def test_stock_logps_hook_detects_overrides():
    hook = _helpers()["_unsloth_stock_logps_hook"]

    class Stock:
        def get_batch_logps(self):
            pass

        def concatenated_forward(self):
            pass

    class Patched(Stock):
        def concatenated_forward(self):
            return _unsloth_dpo_chunked_head  # noqa: F821  (only the name matters)

    class UserOverride(Patched):
        def get_batch_logps(self):
            pass

    class NoHook:
        def concatenated_forward(self):
            pass

    assert hook(Stock(), "concatenated_forward")
    assert hook(Patched(), "concatenated_forward")
    assert not hook(UserOverride(), "concatenated_forward")
    assert hook(NoHook(), "concatenated_forward")

    class MetricsOverride(Patched):
        def get_batch_loss_metrics(self):
            pass

    both = ("get_batch_logps", "get_batch_loss_metrics")
    assert hook(MetricsOverride(), "concatenated_forward")
    assert not hook(MetricsOverride(), "concatenated_forward", both)
    assert hook(Patched(), "concatenated_forward", both)

    class WrapsForwardAndHook(Patched):
        def concatenated_forward(self):
            return super().concatenated_forward()

        def get_batch_logps(self):
            pass

    assert not hook(WrapsForwardAndHook(), "concatenated_forward")

    class WrapsForward(Patched):
        def concatenated_forward(self):
            return super().concatenated_forward()

    stand_ins = both + ("concatenated_forward",)
    assert hook(WrapsForward(), "concatenated_forward")
    assert not hook(WrapsForward(), "concatenated_forward", stand_ins)
    assert hook(Patched(), "concatenated_forward", stand_ins)


def _unsloth_wrapper(module, name):
    import functools

    path = REPO / "unsloth" / "models" / f"{module}.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    ns = {"__name__": f"unsloth.models.{module}", "functools": functools}
    nodes = [n for n in tree.body if getattr(n, "name", None) == name]
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(path), "exec"), ns)
    return ns[name]


def test_stock_logps_hook_reads_through_the_sharded_reference_wrapper():
    """Taken for a user's override, this wrapper sent KTO back to full fp32 logits."""
    import functools

    wrap = _unsloth_wrapper("fsdp2_native", "_hold_reference_root")
    hook = _helpers()["_unsloth_stock_logps_hook"]
    hooks = ("get_batch_logps", "get_batch_loss_metrics", "forward")

    class Patched:
        def get_batch_logps(self):
            pass

        def get_batch_loss_metrics(self):
            return self.forward()

        def forward(self):
            return _unsloth_dpo_chunked_head(self)  # noqa: F821

    class Generated(Patched):
        pass

    for name in ("get_batch_loss_metrics", "forward"):
        setattr(Generated, name, wrap(getattr(Patched, name)))
        assert hook(Generated(), "forward", hooks), name

    class User(Generated):
        @functools.wraps(Generated.get_batch_loss_metrics)
        def get_batch_loss_metrics(self):
            return super().get_batch_loss_metrics()

    class WrappedUser(User):
        pass

    WrappedUser.get_batch_loss_metrics = wrap(User.get_batch_loss_metrics)
    assert not hook(User(), "forward", hooks)
    assert not hook(WrappedUser(), "forward", hooks)


def test_stock_logps_hook_reads_through_the_prefix_share_wrapper():
    # The prefix-share scoping wrapper must not count as a user override (ORPO / CPO keep the chunked head).
    import functools

    hook = _helpers()["_unsloth_stock_logps_hook"]
    hooks = ("get_batch_logps", "get_batch_loss_metrics", "concatenated_forward")

    class Stock:
        def get_batch_logps(self):
            pass

        def concatenated_forward(self):
            pass

    class Patched(Stock):
        def concatenated_forward(self):
            return _unsloth_dpo_chunked_head  # noqa: F821  (only the name matters)

    prefix_share_wrap = _unsloth_wrapper("dpo_prefix_share", "_wrap_method")

    class Wrapped(Patched):
        pass

    Wrapped.concatenated_forward = prefix_share_wrap(Patched.concatenated_forward)
    assert hook(Wrapped(), "concatenated_forward", hooks)

    class UserOverride(Wrapped):
        def get_batch_logps(self):
            pass

    assert not hook(UserOverride(), "concatenated_forward", hooks)

    class Monkeypatched(Patched):
        get_batch_logps = UserOverride.get_batch_logps
        concatenated_forward = Wrapped.concatenated_forward

    assert not hook(Monkeypatched(), "concatenated_forward", hooks)

    class CopiesTheMarker(Wrapped):
        @functools.wraps(Wrapped.concatenated_forward)
        def concatenated_forward(self):
            return super().concatenated_forward()

    assert CopiesTheMarker.concatenated_forward._unsloth_dpo_prefix_share
    assert not hook(CopiesTheMarker(), "concatenated_forward", hooks)

    class PlainWrapper(Patched):
        def concatenated_forward(self):
            return super().concatenated_forward()

    assert not hook(PlainWrapper(), "concatenated_forward", hooks)


def test_router_aux_loss_falls_back():
    ns = _helpers()

    class Trainer:
        aux_loss_enabled = True

    trainer = Trainer()
    assert ns["_unsloth_dpo_chunked_head"](trainer, None, {}) is None
    assert "router aux loss needs the stock forward" in trainer._unsloth_dpo_chunked_fallbacks


def test_kto_scores_the_common_length_when_the_model_truncates():
    ns = _helpers()
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 20, bias = False)
    hidden = torch.randn(2, 5, 8)
    labels = torch.randint(0, 20, (2, 7))
    labels[:, :2] = -100
    full, _ = ns["_unsloth_kto_hidden_logps"](
        None, (None, head, (0.0, 0.0, 0.0)), hidden, labels[:, :5], -100
    )
    clamped, stand_in = ns["_unsloth_kto_hidden_logps"](
        None, (None, head, (0.0, 0.0, 0.0)), hidden, labels, -100
    )
    torch.testing.assert_close(clamped, full)
    assert stand_in.shape[:2] == (2, 5)


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a second device for the head")
def test_kto_returns_on_the_hidden_state_device():
    # A dispatched model hands hidden states back on its input device while the head sits elsewhere.
    ns = _helpers()
    head = torch.nn.Linear(8, 20, bias = False).cuda()
    hidden = torch.randn(2, 5, 8)
    labels = torch.randint(0, 20, (2, 5))
    logps, stand_in = ns["_unsloth_kto_hidden_logps"](
        None, (None, head, (0.0, 0.0, 0.0)), hidden, labels, -100
    )
    assert logps.device == hidden.device and stand_in.device == hidden.device
