# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""DPO's hidden-state routes under tensor parallel with a vocab-parallel lm_head (2-rank CPU gloo): TRL 0.29 - 1.14's
rewritten ``_compute_loss`` and TRL < 0.29's rewritten ``concatenated_forward`` score each rank's vocab slice (no
full-logit gather) and match TRL's own body on an unsharded float64 copy: loss, every logged metric and the LoRA
gradients (``lm_head`` LoRA included)."""

import multiprocessing
import os

_CHILD = multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
)
if _CHILD:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    # The child imports the real package (the generated code finds tp_native through sys.modules) on the CPU.
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)

import ast  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import textwrap  # noqa: E402
import types  # noqa: E402
from collections import defaultdict  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if _CHILD:
    import unsloth.models.rl_replacements as rl  # noqa: E402
    import unsloth.models.tp_native  # noqa: E402,F401
from test_tp_native_oracle import QWEN3, build, tpn  # noqa: E402


def _trl_compute_loss_source():
    """TRL's own ``DPOTrainer._compute_loss``, read from its file; None outside TRL 0.29 - 1.14."""
    spec = importlib.util.find_spec("trl.trainer.dpo_trainer")
    if spec is None:
        return None
    text = open(spec.origin, encoding = "utf-8").read()
    if "add_fused_lm_head" in text:
        return None  # TRL >= 1.15 fuses the head itself
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == "_compute_loss":
            return textwrap.dedent(ast.get_source_segment(text, node, padded = True))
    return None  # TRL < 0.29 scores DPO in concatenated_forward


class _HiddenLM(torch.nn.Module):
    """Honours ``UNSLOTH_RETURN_HIDDEN_STATES`` as Unsloth's forwards do: ``.logits`` holds the final hidden states."""

    def __init__(self, peft_model):
        super().__init__()
        self.inner = peft_model

    @property
    def config(self):
        return tpn._unwrap(self.inner).config

    def get_output_embeddings(self):
        return tpn._unwrap(self.inner).get_output_embeddings()

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        use_cache = None,
        **kwargs,
    ):
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            body = tpn._unwrap(self.inner).model
            hidden = body(input_ids = input_ids, attention_mask = attention_mask).last_hidden_state
            return types.SimpleNamespace(logits = hidden)
        return types.SimpleNamespace(
            logits = self.inner(input_ids = input_ids, attention_mask = attention_mask).logits
        )


def _models(world, sharded):
    targets = ["q_proj", "v_proj", "down_proj", "lm_head"]
    policy = build(QWEN3, {}, target_modules = targets)
    ref = build(QWEN3, {}, seed = 5, target_modules = targets)
    for model in (policy, ref):
        with torch.no_grad():  # nonzero lora_B: the head adapter changes the logits
            for p in tpn._unwrap(model).get_output_embeddings().lora_B.parameters():
                p.normal_(0, 0.5)
    ref.requires_grad_(False)
    if sharded:
        from torch.distributed.device_mesh import init_device_mesh
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
        for model in (policy, ref):
            tpn.apply_tensor_parallel(
                model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True)
            )
            assert tpn.vocab_parallel_active(tpn._unwrap(model).get_output_embeddings())
    else:
        policy, ref = policy.double(), ref.double()
    return _HiddenLM(policy).train(), _HiddenLM(ref).eval()


class _Accelerator:
    device = torch.device("cpu")

    def unwrap_model(self, model):
        return model

    def gather_for_metrics(self, x):
        return x.reshape(-1) if torch.is_tensor(x) else x

    gather = gather_for_metrics


def _trainer(model, ref, loss_types, use_weighting):
    return types.SimpleNamespace(
        model = model,
        ref_model = ref,
        accelerator = _Accelerator(),
        beta = 0.1,
        ld_alpha = None,
        loss_types = loss_types,
        loss_weights = [1.0] * len(loss_types),
        precompute_ref_logps = False,
        f_divergence_type = "reverse_kl",
        f_alpha_divergence_coef = 1.0,
        label_smoothing = 0.0,
        use_weighting = use_weighting,
        aux_loss_enabled = False,
        use_liger_kernel = False,
        is_fsdp_enabled = False,
        args = types.SimpleNamespace(gradient_checkpointing_kwargs = None, discopop_tau = 0.05),
        _metrics = {"train": defaultdict(list), "eval": defaultdict(list)},
        _total_train_tokens = 0,
        _tp_size = 1,
        padding_free = False,
        is_encoder_decoder = False,
    )


def _inputs(vocab):
    gen = torch.Generator().manual_seed(3)
    input_ids = torch.randint(0, vocab, (4, 11), generator = gen)  # [chosen x2, rejected x2]
    completion_mask = torch.zeros_like(input_ids)
    for row, (start, end) in enumerate(((5, 11), (4, 9), (6, 11), (3, 10))):
        completion_mask[row, start:end] = 1
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 9:] = 0
    attention_mask[3, 10:] = 0
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "completion_mask": completion_mask,
    }


def _bind(source):
    import trl.trainer.dpo_trainer as dpo

    ns = dict(vars(dpo))
    ns.update({name: getattr(rl, name) for name in dir(rl) if name.startswith("_unsloth_")})
    exec(compile(source, "<dpo_compute_loss>", "exec"), ns)
    return ns["_compute_loss"]


def _grads(model):
    return {
        n: tpn._full(p.grad, p).detach().double().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def _case_compute_loss(rank, world, tmp, loss_types, use_weighting):
    source = _trl_compute_loss_source()
    new = rl.dpo_trainer_compute_loss_chunked("_compute_loss", source)
    assert "_unsloth_dpo_loss_stats" in new
    # Shared (adapter-off) reference: refuses a LoRA head; a separate ref_model does not.
    assert '_unsloth_dpo_chunked_head(self, self.model, inputs, "_compute_loss", ' in new
    for line in new.splitlines():
        if "_unsloth_dpo_chunked_head(self, self.model," in line:
            assert line.rstrip().endswith("True, True) if _unsloth_dpo_hidden else None"), line
        if "_unsloth_dpo_chunked_head(self, self.ref_model," in line:
            assert line.rstrip().endswith("True, False) if _unsloth_dpo_hidden else None"), line
    out = {}
    for side, body, sharded in (("ref", source, False), ("tp", new, True)):
        model, ref = _models(world, sharded)
        trainer = _trainer(model, ref, loss_types, use_weighting)
        start = dict(tpn.VOCAB_PARALLEL_CALLS)
        loss = _bind(body)(trainer, model, _inputs(model.config.vocab_size), False)
        loss.backward()
        out[side] = {
            "loss": loss.detach().double(),
            "grads": _grads(model),
            "metrics": {k: float(v[-1]) for k, v in trainer._metrics["train"].items()},
            "calls": {k: tpn.VOCAB_PARALLEL_CALLS[k] - start[k] for k in start},
            "chunked_calls": getattr(trainer, "_unsloth_dpo_chunked_calls", 0),
            "fallbacks": dict(getattr(trainer, "_unsloth_dpo_chunked_fallbacks", {})),
        }
    return out


def _case_concatenated(rank, world, tmp):
    """TRL < 0.29: ``_unsloth_dpo_hidden_logps`` (the rewritten concatenated_forward's scorer), any TRL."""
    out = {}
    tp_model, _ = _models(world, True)
    ref_model, _ = _models(world, False)
    trainer = _trainer(tp_model, None, ["sigmoid"], True)
    # Only callers that score through the vocab-parallel aware helpers admit the head.
    trainer.use_weighting = False
    out["kto_refused"] = rl._unsloth_dpo_chunked_head(trainer, tp_model, None, "forward") is None
    out["kto_fallbacks"] = dict(trainer._unsloth_dpo_chunked_fallbacks)
    trainer.use_weighting = True
    chunked = rl._unsloth_dpo_chunked_head(
        trainer, tp_model, None, "concatenated_forward", True, True
    )
    out["admitted"] = chunked is not None and tpn.vocab_parallel_active(chunked[1])
    # The policy's own reference pass projects after TRL restores the adapter: a LoRA head must not be admitted.
    out["shared_ref_refused"] = (
        rl._unsloth_dpo_chunked_head(trainer, tp_model, None, "_compute_loss", True, True, True)
        is None
    )
    out["shared_ref_fallbacks"] = dict(trainer._unsloth_dpo_chunked_fallbacks)
    head = tp_model.get_output_embeddings()
    head._hf_hook = object()  # accelerate's add_hook_to_module marker
    try:
        out["hf_hook_refused"] = (
            rl._unsloth_dpo_chunked_head(
                trainer, tp_model, None, "concatenated_forward", True, True
            )
            is None
        )
    finally:
        del head._hf_hook
    batch = _inputs(tp_model.config.vocab_size)
    labels, mask = batch["input_ids"][:, 1:], batch["completion_mask"][:, 1:].bool()
    start = dict(tpn.VOCAB_PARALLEL_CALLS)
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        hidden = tp_model(batch["input_ids"], batch["attention_mask"]).logits[:, :-1]
        ref_hidden = ref_model(batch["input_ids"], batch["attention_mask"]).logits[:, :-1]
    finally:
        os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
    logps, mean, lssp = rl._unsloth_dpo_hidden_logps(
        trainer, chunked, hidden, labels, mask, want_lssp = True
    )
    logps.sum().backward()
    out["calls"] = {k: tpn.VOCAB_PARALLEL_CALLS[k] - start[k] for k in start}
    z = ref_model.get_output_embeddings()(ref_hidden)
    logp_all = torch.log_softmax(z, -1)
    ref_logps = torch.where(mask, logp_all.gather(-1, labels.unsqueeze(-1)).squeeze(-1), 0.0)
    ref_logps.sum().backward()
    out["tp"] = (
        logps.detach().double(),
        mean.squeeze(-1).double(),
        lssp.double(),
        _grads(tp_model),
    )
    out["ref"] = (
        ref_logps.detach(),
        torch.where(mask, z.detach().mean(-1), 0.0),
        torch.where(mask, torch.logsumexp(2 * logp_all.detach(), -1), 0.0),
        _grads(ref_model),
    )
    return out


CASES = {"compute_loss": _case_compute_loss, "concatenated": _case_concatenated}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 300)
    )
    finished = False
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(case, world, **kwargs):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(900)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def _close(
    actual,
    expected,
    name,
    rtol = 1e-4,
):
    actual, expected = actual.double(), expected.double()
    atol = max(1e-6, rtol * float(expected.abs().max()))
    torch.testing.assert_close(actual, expected, rtol = rtol, atol = atol, msg = lambda m: f"{name}: {m}")


@pytest.mark.parametrize(
    "loss_types, use_weighting",
    [(["sigmoid", "sft"], False), (["sigmoid"], True)],
    ids = ["sigmoid_sft", "wpo"],
)
def test_dpo_compute_loss_scores_vocab_slices(loss_types, use_weighting):
    if _trl_compute_loss_source() is None:
        pytest.skip("needs TRL 0.29 - 1.14 (DPOTrainer._compute_loss without add_fused_lm_head)")
    results = _spawn("compute_loss", 2, loss_types = loss_types, use_weighting = use_weighting)
    for rank, res in enumerate(results):
        tp, ref = res["tp"], res["ref"]
        assert not tp["fallbacks"], tp["fallbacks"]
        assert tp["chunked_calls"] == 2  # policy and reference passes
        assert tp["calls"]["gather"] == 0 and tp["calls"]["weight_gather"] == 0, tp["calls"]
        assert tp["calls"]["log_probs"] == 2, tp["calls"]
        _close(tp["loss"], ref["loss"], f"rank {rank} loss")
        assert set(tp["metrics"]) == set(ref["metrics"])
        for key, value in ref["metrics"].items():
            assert tp["metrics"][key] == pytest.approx(value, rel = 1e-4, abs = 1e-5), key
        assert set(tp["grads"]) == set(ref["grads"]) and any("lm_head" in n for n in ref["grads"])
        for name, grad in ref["grads"].items():
            _close(tp["grads"][name], grad, f"rank {rank} {name}.grad")


def test_dpo_concatenated_forward_scores_vocab_slices():
    for rank, res in enumerate(_spawn("concatenated", 2)):
        assert res["kto_refused"], res["kto_fallbacks"]
        assert "output head is not a dense nn.Linear" in res["kto_fallbacks"], res["kto_fallbacks"]
        assert res["admitted"]
        assert res["shared_ref_refused"]
        assert res["hf_hook_refused"]
        assert (
            "vocab-parallel LoRA head on the shared reference pass" in res["shared_ref_fallbacks"]
        )
        assert res["calls"]["gather"] == 0 and res["calls"]["log_probs"] == 1, res["calls"]
        for i, name in enumerate(("logps", "mean_logits", "log_sum_sq_probs")):
            _close(res["tp"][i], res["ref"][i], f"rank {rank} {name}")
        assert set(res["tp"][3]) == set(res["ref"][3]) and res["ref"][3]
        for name, grad in res["ref"][3].items():
            _close(res["tp"][3][name], grad, f"rank {rank} {name}.grad")
