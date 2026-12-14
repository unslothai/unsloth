# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (2 gloo CPU ranks) with the optimizer stepped inside backward (UNSLOTH_AUTO_FIT_OPTIMIZER).

Native FSDP2 zero-fills the gradient of a weight a rank did not use so every rank reduce-scatters the same
tensors, and drops that gradient at the end of backward when no rank used it, so the optimizer skips the weight
as it does on one GPU. The in-backward optimizer steps each FSDP2 group as soon as its reduce-scatter ends, which
is before that vote: it stepped the synthetic zero gradient (weight decay, a moment update, one more Adam step),
so a branch or expert unused for a while trained differently from standard FSDP2 AdamW once it was used again.

* test_unused_branch_matches_standard_fsdp2: a toy model under fully_shard + Unsloth's zero fill.
* test_sft_trainer_unused_experts: FastLanguageModel + SFTTrainer full finetuning under torchrun, a tiny
  MoE whose router sends no token to some experts on any rank (transformers with per-expert modules)."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
STEPS = 4
WD = 0.1


def _load_auto_fit():
    spec = importlib.util.spec_from_file_location(
        "_fsdp2_unused_auto_fit", _ROOT / "unsloth/optimizers/auto_fit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(8, 8)
        self.b = torch.nn.Linear(8, 8)  # used only when `use_b`

    def forward(self, x, use_b):
        h = self.a(x)
        return h + self.b(x) if use_b else h


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.out = torch.nn.Linear(8, 1)

    def forward(self, x, use_b):
        return self.out(torch.tanh(self.block(x, use_b))).square().mean()


def _use_b(step, rank, case):
    if case == "never_then_all":
        return step >= 2  # unused on every rank for two steps, then used
    return step >= 2 or (step == 1 and rank == 0)  # one rank uses it at step 1: a real gradient


def _arm(native, af, rank, mode, case, clip):
    # clip: the clipping path runs (norms summed over the ranks in the same all-reduce as the vote) with a
    # max_grad_norm no gradient reaches, so both arms must agree exactly
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(0)
    model = _Toy()
    fully_shard(model.block)
    fully_shard(model)
    assert native._mark_expert_groups(model) >= 1
    base = torch.optim.AdamW(model.parameters(), lr = 1e-2, weight_decay = WD, foreach = True)
    opt = base
    if mode == "in_backward":
        opt = af.InBackwardOptimizer(
            base, max_grad_norm = 1e6 if clip else 0.0, model = model, clip = clip or "estimate"
        )
    for s in range(STEPS):
        x = torch.randn(4, 8, generator = torch.Generator().manual_seed(10 * s + rank))
        if mode == "in_backward":
            if opt.wants_measure():
                with opt.measuring():
                    model(x, _use_b(s, rank, case)).backward()
            with opt.armed():
                model(x, _use_b(s, rank, case)).backward()
            opt.step()
        else:
            loss = model(x, _use_b(s, rank, case))
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1e6)
            opt.step()
        opt.zero_grad(set_to_none = True)
    weights = {n: p.full_tensor().detach().clone() for n, p in model.named_parameters()}
    steps = {}
    for n, p in model.named_parameters():
        st = base.state.get(p, {})
        steps[n] = float(st["step"]) if "step" in st else None
    return weights, steps


def _toy_worker(rank, world, port, out, case, clip):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        af = _load_auto_fit()
        res = {m: _arm(native, af, rank, m, case, clip) for m in ("standard", "in_backward")}
        if rank == 0:
            (sw, ss), (iw, is_) = res["standard"], res["in_backward"]
            out.put(
                {
                    "diff": {n: float((sw[n] - iw[n]).abs().max()) for n in sw},
                    "standard_steps": ss,
                    "in_backward_steps": is_,
                    "skipped": int(native.FSDP2_UNUSED_SKIPPED[0]),
                }
            )
    except Exception as exc:
        out.put({"error": f"{type(exc).__name__}: {exc}"[:2000]})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "case, clip",
    [
        ("never_then_all", None),
        ("never_then_all", "estimate"),
        ("never_then_all", "lagged"),
        ("one_rank", None),
    ],
)
def test_unused_branch_matches_standard_fsdp2(case, clip):
    results = _spawn(_toy_worker, case, clip)
    assert len(results) == 1 and "error" not in results[0], results
    r = results[0]
    print("UNUSED_VOTE", case, clip, r)
    assert (
        r["skipped"] > 0 or case == "one_rank"
    ), r  # the vote really dropped a zero-filled gradient
    assert r["in_backward_steps"] == r["standard_steps"], r
    bad = {n: d for n, d in r["diff"].items() if d > 1e-6}
    assert not bad, r


_PROBE = r"""
import json, os, sys
from pathlib import Path

out, root, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import tokenizers, transformers, trl
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast, TrainerCallback
from unsloth.models import fsdp2_native

dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / "fixture"
if rank == 0 and not fixture.exists():
    torch.manual_seed(190)
    family = os.environ.get("PROBE_FAMILY", "mixtral")
    common = dict(
        vocab_size = 256, hidden_size = 64, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, num_experts_per_tok = 2, max_position_embeddings = 128,
        tie_word_embeddings = False, bos_token_id = 3, eos_token_id = 2, pad_token_id = None,
    )
    if family == "mixtral":
        cls, config = transformers.MixtralForCausalLM, transformers.MixtralConfig(num_local_experts = 8, **common)
    else:
        cls, config = transformers.Qwen3MoeForCausalLM, transformers.Qwen3MoeConfig(
            num_experts = 8, moe_intermediate_size = 32, decoder_sparse_step = 1, mlp_only_layers = [],
            norm_topk_prob = True, **common,
        )
    cls(config).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2",
                            model_input_names = ["input_ids", "attention_mask"]).save_pretrained(fixture)
dist.barrier()
torch.manual_seed(601)
model, tok = FastLanguageModel.from_pretrained(
    str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True,
)
if not any(n.endswith(".experts") and isinstance(m, torch.nn.ModuleList) for n, m in model.named_modules()):
    if rank == 0:
        (out / f"result_{mode}.json").write_text(json.dumps({"skip": "fused experts"}))
    dist.destroy_process_group()
    sys.exit(0)
STEP = [0]


def gate_hook(mod, args, output):
    # steps 0-1: every token on every rank goes to experts 0 and 1; from step 2 on to experts 2 and 3
    bias = torch.full((output.shape[-1],), -30.0, dtype = output.dtype)
    bias[[0, 1] if STEP[0] < 2 else [2, 3]] = 30.0
    return output + bias


for name, m in model.named_modules():
    if name.endswith(".gate") and isinstance(m, torch.nn.Linear) and m.out_features == 8:
        m.register_forward_hook(gate_hook)
rows = [dict(input_ids = [3, i + 8, 121, 33, i + 21, 44, 107, 2]) for i in range(40)]
args = trl.SFTConfig(
    output_dir = str(out / f"run_{mode}"), use_cpu = True, bf16 = False, fp16 = False, optim = "adamw_torch",
    max_steps = 4, per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
    dataset_num_proc = 1, lr_scheduler_type = "constant", warmup_steps = 0, learning_rate = 1e-3,
    weight_decay = 0.1, max_grad_norm = 0.0, report_to = "none", logging_steps = 1, save_strategy = "no",
    disable_tqdm = True, gradient_checkpointing = False, seed = 425,
)


class Cb(TrainerCallback):
    def on_step_begin(self, args, state, control, **kw):
        STEP[0] = state.global_step


trainer = trl.SFTTrainer(model = model, processing_class = tok, args = args,
                         train_dataset = Dataset.from_list(rows), callbacks = [Cb()])
assert fsdp2_native.is_native_fsdp2(model)
trainer.train()
wrapper = getattr(trainer, "_unsloth_in_backward_optimizer", None)
inner = fsdp2_native._inner_optimizer(trainer.optimizer)
weights = {n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
           for n, p in model.named_parameters()}
steps = {}
for n, p in model.named_parameters():
    st = inner.state.get(p, {})
    steps[n] = float(st["step"]) if "step" in st else None
res = dict(
    wrapper = type(wrapper).__name__ if wrapper is not None else None,
    hook_steps = getattr(wrapper, "hook_steps", None),
    fills = int(fsdp2_native.FSDP2_UNUSED_ZERO_FILLS[0]), skipped = int(fsdp2_native.FSDP2_UNUSED_SKIPPED[0]),
    steps = steps, losses = [h["loss"] for h in trainer.state.log_history if "loss" in h],
    transformers = transformers.__version__, torch = torch.__version__,
)
if wrapper is not None:
    names = {id(p): n for n, p in model.named_parameters()}
    res["fsdp_last"] = sorted(names.get(i, "?") for i in wrapper._fsdp_last)
    res["shared"] = sorted(names.get(i, "?") for i in wrapper._shared)
if rank == 0:
    torch.save(weights, out / f"weights_{mode}.pt")
    (out / f"result_{mode}.json").write_text(json.dumps(res))
dist.destroy_process_group()
"""


def _sft(tmp_path, mode, family):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(os.environ)
    for key in ("UNSLOTH_FSDP2_DCP_OPTIM", "UNSLOTH_TP_SIZE"):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_AUTO_FIT_OPTIMIZER = mode,
        PROBE_FAMILY = family,
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        ACCELERATE_USE_CPU = "true",
        GLOO_SOCKET_IFNAME = "lo",
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
    )
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), mode]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1500, cwd = tmp_path)
    result = tmp_path / f"result_{mode}.json"
    assert proc.returncode == 0 and result.is_file(), proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(result.read_text())


@pytest.mark.parametrize("family", ["mixtral", "qwen3_moe"])
def test_sft_trainer_unused_experts(tmp_path, family):
    # mixtral: transformers' loop runs only the experts that got tokens, so the others get no gradient and are
    # zero-filled. qwen3_moe: Unsloth's own forward runs every expert (an empty one gets a real zero gradient),
    # so nothing is zero-filled there and both optimizers step every expert.
    pytest.importorskip("trl")
    pytest.importorskip("transformers")
    std = _sft(tmp_path, "0", family)
    if "skip" in std:
        pytest.skip("transformers with fused experts: every expert always gets a gradient")
    ib = _sft(tmp_path, "in_backward", family)
    print("SFT_RESULTS", json.dumps({"std": std, "ib": ib}))
    assert std["wrapper"] is None and ib["wrapper"] == "InBackwardOptimizer", (std, ib)
    assert ib["hook_steps"] > 0, ib  # stepped inside backward
    assert (ib["fills"] > 0) == (family == "mixtral"), ib
    w_std, w_ib = (
        torch.load(tmp_path / "weights_0.pt"),
        torch.load(tmp_path / "weights_in_backward.pt"),
    )
    diff = {n: float((w_std[n] - w_ib[n]).abs().max()) for n in w_std}
    experts = {n: d for n, d in diff.items() if ".experts." in n}
    print(
        "SFT_UNUSED",
        json.dumps({"std": std, "ib": ib}),
        "max_diff",
        max(diff.values()),
        "experts",
        sorted(experts.items(), key = lambda kv: -kv[1])[:6],
    )
    never = [n for n in std["steps"] if any(f".experts.{e}." in n for e in (4, 5, 6, 7))]
    assert never
    if family == "mixtral":  # never routed to: standard FSDP2 AdamW never steps them
        assert all(std["steps"][n] is None for n in never), std["steps"]
    bad_steps = {
        n: (std["steps"][n], ib["steps"][n])
        for n in std["steps"]
        if std["steps"][n] != ib["steps"][n]
    }
    assert not bad_steps, sorted(bad_steps.items())[:8]
    bad = {n: d for n, d in diff.items() if d > 1e-4}
    assert not bad, sorted(bad.items(), key = lambda kv: -kv[1])[:8]
