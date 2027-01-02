# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""disable_adapter() must give the initial model after a residual LoRA init (PiSSA, OLoRA)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import unsloth  # noqa: F401
from peft import LoraConfig, get_peft_model

from unsloth.models import _fast_disable_adapter as F
from unsloth.models._utils import snapshot_residual_lora_init

_ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IDS = torch.tensor([[5, 17, 3, 44, 61, 9, 23, 70]])


def _tiny(init, **lora_kwargs):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 96,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    base = LlamaForCausalLM(config).float()
    with torch.no_grad():
        for p in base.parameters():
            p.mul_(8.0)
    with torch.no_grad():
        original = base(input_ids = IDS).logits.float()
    kwargs = dict(r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = TARGETS)
    kwargs.update(lora_kwargs)
    model = get_peft_model(base, LoraConfig(init_lora_weights = init, **kwargs))
    snapshot_residual_lora_init(model, init)  # what FastLanguageModel.get_peft_model runs
    return model, original


def _logits(model, disabled = False):
    with torch.no_grad():
        if disabled:
            with model.disable_adapter():
                return model(input_ids = IDS).logits.float()
        return model(input_ids = IDS).logits.float()


def _gap(a, b):
    return (a - b).abs().max().item()


@pytest.fixture(params = ["fast", "peft"])
def disable_path(request, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FAST_DISABLE_ADAPTER", "1" if request.param == "fast" else "0")
    return request.param


@pytest.mark.parametrize("init", ["pissa_niter_4", "olora"])
def test_residual_init_reference_is_initial_model(init, disable_path):
    model, original = _tiny(init)
    model.eval()
    policy = _logits(model)
    assert _gap(policy, original) < 1e-3
    for _ in range(3):  # first call runs PEFT's round trip, later ones the replay
        assert _gap(_logits(model, disabled = True), policy) < 1e-3
    assert _gap(_logits(model), policy) == 0.0


@pytest.mark.parametrize("init", ["pissa_niter_4", "olora"])
def test_trained_residual_init_restores_exactly(init, disable_path):
    model, original = _tiny(init, lora_dropout = 0.1)
    initial = _logits(model.eval())
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.add_(torch.randn_like(p) * 0.05)
    trained = _logits(model)
    assert _gap(trained, initial) > 1e-2
    params = {n: (p, p.requires_grad) for n, p in model.named_parameters()}
    model.train()  # dropout on: the reference must stay deterministic
    for _ in range(2):
        assert _gap(_logits(model, disabled = True), initial) < 1e-3
    assert all(
        params[n][0] is p and params[n][1] == p.requires_grad for n, p in model.named_parameters()
    )
    assert all(m.training for m in model.modules() if isinstance(m, torch.nn.Dropout))
    assert _gap(_logits(model.eval()), trained) == 0.0


@pytest.mark.parametrize("init", ["pissa_niter_4", "olora"])
def test_reference_keeps_the_initial_scale(init, disable_path):
    model, _ = _tiny(init)
    initial = _logits(model.eval())
    layers = [m for m in model.modules() if getattr(m, "_unsloth_initial_lora", None)]
    for layer in layers:
        layer.set_scale("default", 3.0)
    scaled = _logits(model)
    assert layers and _gap(scaled, initial) > 1e-1
    for _ in range(2):
        assert _gap(_logits(model, disabled = True), initial) < 1e-3
    with pytest.raises(RuntimeError):
        with model.disable_adapter():
            raise RuntimeError("abort")
    assert all(layer.scaling["default"] == 6.0 for layer in layers)
    assert _gap(_logits(model), scaled) == 0.0


def test_reference_between_policy_forward_and_backward(disable_path):
    model, _ = _tiny("pissa_niter_4")
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.05)

    def grads(with_reference):
        model.zero_grad(set_to_none = True)
        loss = model(input_ids = IDS).logits.float().logsumexp(-1).mean()
        if with_reference:
            _logits(model, disabled = True)
        loss.backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    plain, interleaved = grads(False), grads(True)
    assert plain and plain.keys() == interleaved.keys()
    assert all(torch.equal(plain[n], interleaved[n]) for n in plain)


def test_default_init_keeps_base_reference(disable_path):
    model, original = _tiny(True)
    assert not any(getattr(m, "_unsloth_initial_lora", None) for m in model.modules())
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.05)
    model.eval()
    assert _gap(_logits(model), original) > 1e-2
    for _ in range(2):
        assert _gap(_logits(model, disabled = True), original) == 0.0


def test_kill_switch_restores_adapters_off_reference(monkeypatch):
    model, original = _tiny("pissa_niter_4")
    model.eval()
    monkeypatch.setenv("UNSLOTH_REF_INITIAL_LORA", "0")
    assert _gap(_logits(model, disabled = True), original) > 1e-1
    monkeypatch.setenv("UNSLOTH_REF_INITIAL_LORA", "1")
    assert _gap(_logits(model, disabled = True), original) < 1e-3
    assert F.STATS["fast"] + F.STATS["peft"] > 0


_TRAIN = r"""
import json, os, sys
out, root, init = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
from unsloth import FastLanguageModel
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer
torch.set_num_threads(1)
V = 128
fixture = os.path.join(out, "tiny")
torch.manual_seed(0)
tiny = Qwen3ForCausalLM(Qwen3Config(
    vocab_size = V, hidden_size = 64, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
    head_dim = 16, intermediate_size = 128, max_position_embeddings = 64, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False))
with torch.no_grad():
    for p in tiny.parameters():
        p.mul_(8.0)
tiny.save_pretrained(fixture)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}
backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                        unk_token = "<unk>", model_input_names = ["input_ids", "attention_mask"]).save_pretrained(fixture)
data = Dataset.from_list([{"prompt": f"w{10 + k} w{20 + k}"} for k in range(4)])
result = {}
for name, Config, Trainer in (("grpo", GRPOConfig, GRPOTrainer), ("rloo", RLOOConfig, RLOOTrainer)):
    model, tok = FastLanguageModel.from_pretrained(fixture, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
                                             init_lora_weights = True if init == "default" else init,
                                             use_gradient_checkpointing = False, random_state = 0)
    if init != "default" and not any(getattr(m, "_unsloth_initial_lora", None) for m in model.modules()):
        # The CPU backend's get_peft_model takes no snapshot; the CUDA one does (FastLlamaModel.get_peft_model).
        from unsloth.models._utils import snapshot_residual_lora_init
        snapshot_residual_lora_init(model, init)
    kw = dict(output_dir = os.path.join(out, name), use_cpu = True, fp16 = False, bf16 = False, use_vllm = False,
              beta = 0.04, learning_rate = 0.0, num_generations = 2, max_completion_length = 6,
              per_device_train_batch_size = 2, max_steps = 2, logging_steps = 1, report_to = "none",
              save_strategy = "no", disable_tqdm = True, seed = 0)
    if "max_prompt_length" in Config.__dataclass_fields__:
        kw["max_prompt_length"] = 16
    trainer = Trainer(model = model, reward_funcs = lambda completions, **k: [float(len(c)) for c in completions],
                      processing_class = tok, args = Config(**kw), train_dataset = data)
    # The CPU route runs TRL's own trainers, which copy "default" into a frozen "ref" adapter (beta != 0). Drop it so
    # the reference is scored through disable_adapter(), the initial-LoRA path under test.
    if "ref" in getattr(model, "peft_config", {}):
        model.delete_adapter("ref")
    trainer.train()
    result[name] = {"kl": [float(h["kl"]) for h in trainer.state.log_history if "kl" in h],
                    "ref_adapter": "ref" in getattr(model, "peft_config", {})}
json.dump(result, open(os.path.join(out, "result.json"), "w"))
print("TRAIN_DONE")
"""


@pytest.mark.parametrize("init", ["default", "pissa_niter_4", "olora"])
def test_grpo_rloo_kl_is_zero_at_lr_zero(init, tmp_path):
    pytest.importorskip("trl")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _TRAIN, str(tmp_path), str(_ROOT), init],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "TRAIN_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    result = json.loads((tmp_path / "result.json").read_text())
    for name, row in result.items():
        assert row["kl"], (name, row)
        assert not row["ref_adapter"], (name, row)
        assert max(row["kl"]) < 1e-4, (init, name, row)


_FSDP2 = r"""
import os, socket, sys
sys.path.insert(0, sys.argv[1])
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = "0", WORLD_SIZE = "1")
import unsloth
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
from test_initial_lora_reference import _gap, _logits, _tiny
dist.init_process_group("gloo")
model, original = _tiny("olora")
with torch.no_grad():
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.add_(torch.randn_like(p) * 0.5)
_logits(model, disabled = True)  # a reference call before sharding must not pin an unsharded plan
for layer in model.base_model.model.model.layers:
    fully_shard(layer)
fully_shard(model)
model.eval()
policy = _logits(model)
ref = _logits(model, disabled = True)
print("GAP", _gap(ref, policy), _gap(_logits(model), policy))
dist.destroy_process_group()
"""


def test_fsdp2_keeps_residual_reference_not_policy(tmp_path):
    # FSDP2 re-sets parameters every forward, so a swap would score the trained policy as reference.
    from torch.distributed import fsdp

    if not hasattr(fsdp, "fully_shard") or not torch.distributed.is_gloo_available():
        pytest.skip("needs FSDP2 fully_shard and gloo")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _FSDP2, str(_ROOT)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    line = [l for l in proc.stdout.splitlines() if l.startswith("GAP ")]
    assert proc.returncode == 0 and line, proc.stdout[-3000:] + proc.stderr[-6000:]
    ref_vs_policy, restore = map(float, line[-1].split()[1:])
    assert ref_vs_policy > 1e-1, ref_vs_policy
    assert restore == 0.0, restore
