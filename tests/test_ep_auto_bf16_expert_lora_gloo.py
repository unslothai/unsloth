# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel keeps the automatic bfloat16 expert LoRA (loader._auto_lora_dtype): the ranks decide together, the
split experts keep the tag, and the adapters are cast before DDP wraps the model. A cast after that leaves every rank
its own unreduced gradient of the other adapters (DDP's buckets keep the dtype they were built with)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
from pathlib import Path

out, root, optim, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
import unsloth
from unsloth import FastModel
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import tokenizers, transformers, trl
from datasets import Dataset
from transformers import PreTrainedTokenizerFast, TrainerCallback

dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / "fixture"
if rank == 0 and not fixture.exists():
    torch.manual_seed(190)
    transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        vocab_size = 128, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 24,
        num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1, mlp_only_layers = [],
        pad_token_id = 0, bos_token_id = 1, eos_token_id = 2, tie_word_embeddings = False,
    )).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t3"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
dist.barrier()
model, tok = FastModel.from_pretrained(
    str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    use_gradient_checkpointing = False, local_files_only = True,
)
model = FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = False,
    **(
        dict(target_modules = ["q_proj", "v_proj"], target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
        if int(transformers.__version__.split(".")[0]) >= 5  # fused expert stacks; one module per expert before
        else dict(target_modules = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"])
    ),
)
if tag:  # what get_peft_model does on a crowded card
    for name, p in model.named_parameters():
        if p.requires_grad and "lora_" in name:
            p._unsloth_auto_bf16_lora = True
grads = {}


class Grab(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == 0:
            grads.update({n: p.grad.float().clone() for n, p in model.named_parameters() if p.requires_grad})


rows = [dict(input_ids = [1] + [(7 * i + 3 * j) % 120 + 4 for j in range(11)]) for i in range(16)]
trainer = trl.SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), callbacks = [Grab()],
    args = trl.SFTConfig(
        output_dir = str(out / "run"), use_cpu = True, bf16 = False, fp16 = False, optim = optim, max_steps = 2,
        per_device_train_batch_size = 2, max_length = 64, dataset_num_proc = 1, learning_rate = 1e-2,
        report_to = "none", logging_steps = 1, save_strategy = "no", disable_tqdm = True, max_grad_norm = 0.0,
        gradient_checkpointing = False, seed = 425,
    ),
)
trainer.train()
from unsloth.models import ep_native
assert ep_native.is_expert_parallel(model)
dense = {n: g for n, g in grads.items() if ".experts." not in n}
apart = 0.0  # DDP's average is the same on both ranks
for n in sorted(dense):
    pair = [torch.zeros_like(dense[n]) for _ in range(2)]
    dist.all_gather(pair, dense[n])
    apart = max(apart, float((pair[0] - pair[1]).abs().max()))
torch.save(grads, out / f"grads_{optim}_{int(tag)}_{rank}.pt")
dtypes = sorted({(".experts." in n, str(p.dtype)) for n, p in model.named_parameters() if p.requires_grad})
(out / f"{optim}_{int(tag)}_{rank}.json").write_text(json.dumps(dict(apart = apart, dtypes = dtypes)))
"""


def _run(tmp_path, optim, tag):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")},
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        UNSLOTH_PARALLEL = "ep=2",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        WORLD_SIZE = "2",
        LOCAL_WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        OMP_NUM_THREADS = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cc"),
    )
    logs = [open(tmp_path / f"{optim}_{tag}_{rank}.log", "w+") for rank in range(2)]
    procs = [
        subprocess.Popen(
            [sys.executable, str(probe), str(tmp_path), str(_ROOT), optim, tag],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)),
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
            cwd = tmp_path,
        )
        for rank in range(2)
    ]
    try:
        codes = [p.wait(timeout = 600) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    text = ""
    for log in logs:
        log.seek(0)
        text += log.read()[-4000:]
        log.close()
    assert codes == [0, 0], text
    return [json.loads((tmp_path / f"{optim}_{tag}_{r}.json").read_text()) for r in range(2)]


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_tagged_adapters_train_in_bfloat16_and_stay_reduced(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    plain = _run(tmp_path, "adamw_torch", "0")
    auto = _run(tmp_path, "adamw_torch", "1")
    assert plain[0]["dtypes"] == [[False, "torch.float32"], [True, "torch.float32"]]
    assert auto[0]["dtypes"] == [[False, "torch.bfloat16"], [True, "torch.bfloat16"]]
    assert plain[0]["apart"] == 0.0 and auto[0]["apart"] == 0.0
    for rank in range(2):
        a = torch.load(tmp_path / f"grads_adamw_torch_0_{rank}.pt")
        b = torch.load(tmp_path / f"grads_adamw_torch_1_{rank}.pt")
        assert a.keys() == b.keys() and a
        off = sum(float((a[n] - b[n]).norm()) ** 2 for n in a) ** 0.5
        assert off < 0.02 * sum(float(a[n].norm()) ** 2 for n in a) ** 0.5
    # An optimizer without the rounding keeps float32 adapters.
    assert _run(tmp_path, "sgd", "1")[0]["dtypes"] == plain[0]["dtypes"]


@pytest.mark.parametrize(
    "mine, peers, expected",
    [
        ((True, (2, 8)), [(True, None)], True),  # this card is crowded
        ((True, None), [(True, (2, 8))], True),  # the other one is
        ((True, None), [(True, None)], False),
        ((True, (2, 8)), [(False, None)], False),  # the other card cannot use bfloat16
    ],
)
def test_expert_parallel_ranks_decide_together(monkeypatch, mine, peers, expected):
    torch = pytest.importorskip("torch")
    from unsloth.models import ep_native, loader, portable_resume

    votes = iter([[can for can, _ in peers], [crowded is None for _, crowded in peers]])
    seen = []
    monkeypatch.setattr(loader, "is_distributed", lambda: True)
    monkeypatch.setattr(ep_native, "ep_env_size", lambda: 2)
    monkeypatch.setattr(ep_native, "ep_env_mesh", lambda: None)
    monkeypatch.setattr(loader, "_auto_bf16_lora_state", lambda model, ep: seen.append(ep) or mine)
    monkeypatch.setattr(portable_resume, "_agree", lambda flag: all([flag, *next(votes)]))
    out = loader._auto_lora_dtype(object())
    assert (out == torch.bfloat16) is expected and seen == [2]
    assert next(votes, None) is None  # every rank took part in both votes


def test_other_distributed_ranks_keep_float32(monkeypatch):
    pytest.importorskip("torch")
    from unsloth.models import ep_native, loader

    monkeypatch.setattr(loader, "is_distributed", lambda: True)
    monkeypatch.setattr(ep_native, "ep_env_size", lambda: 1)
    monkeypatch.setattr(loader, "_auto_bf16_lora_state", lambda *a: pytest.fail("no vote"))
    assert loader._auto_lora_dtype(object()) is None


@pytest.mark.parametrize("sharded", [False, True])
def test_expert_adapters_are_split_once(monkeypatch, sharded):
    """A sharded per-expert load leaves the other ranks' experts, and their LoRA, on meta."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from unsloth.models import loader
    from unsloth.optimizers import bf16_stochastic_rounding as rounding

    def adapter(numel, meta = False):
        return SimpleNamespace(
            requires_grad = True,
            dtype = torch.float32,
            device = "meta" if meta else "cuda:0",
            is_meta = meta,
            is_cuda = not meta,
            numel = lambda: numel,
            element_size = lambda: 4,
        )

    local = {"mlp.experts.0.up_proj.lora_A.default.weight": adapter(100)}
    other = {"mlp.experts.1.up_proj.lora_A.default.weight": adapter(100, sharded)}
    model = SimpleNamespace(named_parameters = lambda: iter({**local, **other}.items()))
    free = 1000 if sharded else 600  # the whole load frees the other rank's 400 bytes at the split
    monkeypatch.delenv("UNSLOTH_AUTO_BF16_LORA", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 10000))
    monkeypatch.setattr(rounding, "bf16_stochastic_rounding_enabled", lambda: True)
    monkeypatch.setattr(rounding, "_float16_frozen_weights", lambda model: False)
    assert loader._auto_bf16_lora_state(model, 2) == (True, (400, 1000))


@pytest.mark.parametrize(
    "own, cast",
    [(None, True), ("AdamW", True), ("SGD", False), ("cls", False), ("scheduler", False)],
)
def test_the_callers_own_optimizer_decides_the_cast(own, cast):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from unsloth.models import ep_native

    model = torch.nn.Linear(2, 2)
    model.weight._unsloth_auto_bf16_lora = True
    trainer = SimpleNamespace(
        model = model,
        args = SimpleNamespace(optim = "adamw_torch", optim_args = None),
        optimizer = getattr(torch.optim, own)(model.parameters(), lr = 0.1)
        if own in ("AdamW", "SGD")
        else None,
        optimizer_cls_and_kwargs = (torch.optim.SGD, {}) if own == "cls" else None,
    )
    if own == "scheduler":
        trainer.optimizer = torch.optim.AdamW(model.parameters(), lr = 0.1)
        trainer.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(trainer.optimizer)
    ep_native._cast_auto_bf16_adapters(trainer)
    assert (model.weight.dtype == torch.bfloat16) is cast and model.bias.dtype == torch.float32
    assert not hasattr(model.weight, "_unsloth_auto_bf16_lora")


@pytest.mark.parametrize(
    "name",
    [
        "create_optimizer",
        "get_optimizer_cls_and_kwargs",
        "create_scheduler",
        "create_optimizer_and_scheduler",
    ],
)
@pytest.mark.parametrize("prebuilt", [False, True])
def test_an_overridden_factory_keeps_float32(name, prebuilt):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from transformers import Trainer

    from unsloth.models import ep_native
    from unsloth.optimizers.auto_fit import install_auto_fit_optimizer
    from unsloth.trainer import UnslothTrainer

    own = type("Own", (Trainer,), {name: lambda self, *args, **kwargs: None})
    for cls, dtype in (
        (Trainer, torch.bfloat16),
        (UnslothTrainer, torch.bfloat16),
        (own, torch.float32),
    ):
        trainer = object.__new__(cls)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.model.weight._unsloth_auto_bf16_lora = True
        trainer.args = SimpleNamespace(optim = "adamw_torch", optim_args = None)
        trainer.optimizer = trainer.lr_scheduler = trainer.optimizer_cls_and_kwargs = None
        if prebuilt:
            trainer.optimizer = torch.optim.AdamW(trainer.model.parameters())
        install_auto_fit_optimizer(
            trainer
        )  # Unsloth's own wrapper does not hide or fake an override
        ep_native._cast_auto_bf16_adapters(trainer)
        assert trainer.model.weight.dtype == dtype, (cls, name)
