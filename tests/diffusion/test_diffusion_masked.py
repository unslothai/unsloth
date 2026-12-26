# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Masked-diffusion recipes reproduce each family's published loss code on the same batch and seed."""

import copy
import os
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

VOCAB = 97
MASK_ID = 90
EOS_ID = 3
PAD_ID = 5


class _Bidirectional(torch.nn.Module):
    """Every position sees the whole row, so a wrong mask or fill changes every logit."""

    def __init__(self, mask_token_id = MASK_ID):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(VOCAB, 16)
        self.mix = torch.nn.Linear(16, 16)
        self.head = torch.nn.Linear(16, VOCAB)
        self.config = SimpleNamespace(mask_token_id = mask_token_id, eos_token_id = EOS_ID)
        self.seen = []

    def forward(
        self,
        input_ids,
        attention_mask = None,
    ):
        self.seen.append((input_ids.clone(), attention_mask))
        h = self.embed(input_ids)
        h = h + self.mix(h.mean(dim = 1, keepdim = True))
        return SimpleNamespace(logits = self.head(torch.tanh(h)))


def _batch():
    # (prompt, response) lengths; right padded with a pad id distinct from EOS.
    shapes = [(4, 7), (6, 3), (3, 5)]
    length = max(p + r for p, r in shapes) + 2
    gen = torch.Generator().manual_seed(1)
    input_ids = torch.full((len(shapes), length), PAD_ID)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    prompt_lengths = []
    for i, (p, r) in enumerate(shapes):
        row = torch.randint(10, 80, (p + r,), generator = gen)
        row[-1] = EOS_ID
        input_ids[i, : p + r] = row
        attention_mask[i, : p + r] = 1
        labels[i, p : p + r] = row[p:]
        prompt_lengths.append(p)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }, torch.tensor(prompt_lengths)


def _eos_filled(inputs):
    return inputs["input_ids"].masked_fill(inputs["attention_mask"] == 0, EOS_ID)


def _profile(name):
    from unsloth.models.diffusion_profiles import diffusion_profiles
    return {p.name: p for p in diffusion_profiles()}[name]


# LLaDA GUIDELINES.md, "SFT" section, verbatim apart from names.
def _llada_reference(
    model,
    input_ids,
    prompt_length,
    mask_id,
    eps = 1e-3,
):
    b, l = input_ids.shape
    t = torch.rand(b, device = input_ids.device)
    p_mask = (1 - eps) * t + eps
    p_mask = p_mask[:, None].repeat(1, l)
    masked_indices = torch.rand((b, l), device = input_ids.device) < p_mask
    noisy_batch = torch.where(masked_indices, mask_id, input_ids)
    token_positions = torch.arange(noisy_batch.shape[1]).expand(
        noisy_batch.size(0), noisy_batch.size(1)
    )
    prompt_mask = token_positions < prompt_length.unsqueeze(1)
    noisy_batch[prompt_mask] = input_ids[prompt_mask]
    prompt_mask = prompt_mask.to(torch.int64)
    answer_lengths = torch.sum((1 - prompt_mask), dim = -1, keepdim = True)
    answer_lengths = answer_lengths.repeat(1, noisy_batch.shape[1])
    masked_indices = noisy_batch == mask_id
    logits = model(input_ids = noisy_batch).logits
    token_loss = (
        F.cross_entropy(logits[masked_indices], input_ids[masked_indices], reduction = "none")
        / p_mask[masked_indices]
    )
    return torch.sum(token_loss / answer_lengths[masked_indices]) / input_ids.shape[0]


# Dream src/trainer/fsdp_sft_trainer.py _compute_loss_and_backward + src/diffllm/gen_utils.q_sample,
# with the default config (time_reweighting "original", no token reweighting, treat_eos_as_one off).
def _dream_reference(model, input_ids, loss_mask, mask_id):
    t = torch.rand((input_ids.shape[0],), dtype = torch.float)
    u = torch.rand_like(input_ids, dtype = torch.float)
    t_mask = (u < t[:, None]) & loss_mask
    masked_input_ids = input_ids.masked_fill(t_mask, mask_id)
    logits = model(input_ids = masked_input_ids).logits
    shift_logits = torch.cat([logits[:, 0:1], logits[:, :-1]], dim = 1)
    loss = F.cross_entropy(shift_logits.reshape(-1, VOCAB), input_ids.reshape(-1), reduction = "none")
    loss = loss.masked_fill(~t_mask.reshape(-1), 0)
    loss = loss * (1 / t[:, None].float().expand(input_ids.size())).reshape(-1)
    return torch.sum(loss) / torch.sum(t_mask)


# Nemotron-Labs-Diffusion modeling_nemotron_labs_diffusion.py forward_process + bidirectional loss branch;
# the (sum, count) pair it returns is divided by the trainer, as global_loss_avg does on one rank.
def _nemotron_reference(
    model,
    input_ids,
    loss_mask,
    mask_id,
    eps = 1e-3,
):
    b, l = input_ids.shape
    t = torch.rand(b)
    p_mask = ((1 - eps) * t + eps)[:, None].expand(-1, l)
    masked_indices = torch.rand((b, l)) < p_mask
    masked_indices[loss_mask == 0] = 0
    noisy = torch.where(masked_indices, mask_id, input_ids)
    logits = model(input_ids = noisy).logits
    token_loss = (
        F.cross_entropy(logits[masked_indices], input_ids[masked_indices], reduction = "none")
        / p_mask[masked_indices]
    )
    return token_loss.sum() / masked_indices.sum()


def _ours(name, model, inputs, seed):
    torch.manual_seed(seed)
    loss, _, metrics = _profile(name).compute_loss(model, inputs, None)
    return loss, metrics


@pytest.mark.parametrize("name", ["llada", "llada_moe"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_llada_matches_guidelines_sft_loss(name, seed):
    inputs, prompt_lengths = _batch()
    model = _Bidirectional()
    torch.manual_seed(seed)
    reference = _llada_reference(model, _eos_filled(inputs), prompt_lengths, MASK_ID)
    loss, _ = _ours(name, model, inputs, seed)
    assert torch.allclose(loss, reference, atol = 0, rtol = 1e-6), (
        loss.item(),
        reference.item(),
        (loss - reference).item(),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dream_matches_official_sft_loss(seed):
    inputs, _ = _batch()
    model = _Bidirectional()
    loss_mask = (inputs["labels"] != -100) | (inputs["attention_mask"] == 0)
    torch.manual_seed(seed)
    reference = _dream_reference(model, _eos_filled(inputs), loss_mask, MASK_ID)
    loss, _ = _ours("dream", model, inputs, seed)
    assert torch.allclose(loss, reference, atol = 0, rtol = 1e-6), (
        loss.item(),
        reference.item(),
        (loss - reference).item(),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nemotron_matches_remote_forward_loss(seed):
    inputs, _ = _batch()
    model = _Bidirectional()
    loss_mask = (inputs["labels"] != -100) | (inputs["attention_mask"] == 0)
    torch.manual_seed(seed)
    reference = _nemotron_reference(model, _eos_filled(inputs), loss_mask, MASK_ID)
    loss, _ = _ours("nemotron_labs_diffusion", model, inputs, seed)
    assert torch.allclose(loss, reference, atol = 0, rtol = 1e-6), (
        loss.item(),
        reference.item(),
        (loss - reference).item(),
    )


@pytest.mark.parametrize("name", ["llada", "llada_moe", "dream", "nemotron_labs_diffusion"])
def test_prompt_stays_clean_and_padding_becomes_attended_eos(name):
    inputs, prompt_lengths = _batch()
    model = _Bidirectional()
    _ours(name, model, inputs, 0)
    noisy, attention_mask = model.seen[-1]
    assert attention_mask is None
    for i, p in enumerate(prompt_lengths.tolist()):
        assert torch.equal(noisy[i, :p], inputs["input_ids"][i, :p])
    padding = inputs["attention_mask"] == 0
    assert set(noisy[padding].tolist()) <= {EOS_ID, MASK_ID}
    assert PAD_ID not in noisy.tolist()


def test_unsupervised_batch_masks_every_attended_token_and_no_padding():
    inputs, _ = _batch()
    inputs.pop("labels")
    model = _Bidirectional()
    torch.manual_seed(0)
    _profile("llada").compute_loss(model, inputs, None)
    noisy, _ = model.seen[-1]
    assert not (noisy[inputs["attention_mask"] == 0] == MASK_ID).any()


class _DistributedLike(torch.nn.Module):
    """DDP / FSDP expose neither config nor Unsloth attributes; only forward reaches the module."""

    def __init__(self, inner):
        super().__init__()
        self.module = inner

    def forward(self, **kwargs):
        return self.module(**kwargs)


@pytest.mark.parametrize("name", ["llada", "dream", "nemotron_labs_diffusion"])
def test_loss_through_distributed_wrapper(name):
    inputs, _ = _batch()
    model = _Bidirectional()
    plain, _ = _ours(name, model, inputs, 0)
    wrapped, _ = _ours(name, _DistributedLike(model), inputs, 0)
    torch.testing.assert_close(wrapped, plain)


def test_row_without_response_gets_no_eos_targets():
    inputs, _ = _batch()
    inputs["labels"][1] = -100
    model = _Bidirectional()
    torch.manual_seed(0)
    _profile("llada").compute_loss(model, inputs, None)
    noisy, _ = model.seen[-1]
    assert not (noisy[1] == MASK_ID).any()


def test_mask_token_falls_back_to_family_default():
    inputs, _ = _batch()
    model = _Bidirectional(mask_token_id = None)
    _profile("llada_moe").prepare_model(model, None)
    assert model._unsloth_mask_token_id == 156895
    model = _Bidirectional(mask_token_id = None)
    _profile("llada").prepare_model(model, None)
    assert model._unsloth_mask_token_id == 126336


def test_all_masked_rows_absent_gives_zero_loss_with_grad():
    inputs, _ = _batch()
    inputs["labels"].fill_(-100)
    inputs["attention_mask"].fill_(1)
    model = _Bidirectional()
    loss, _ = _ours("dream", model, inputs, 0)
    assert loss.item() == 0.0 and loss.requires_grad


@pytest.mark.parametrize(
    "config, expected",
    [
        (dict(model_type = "llada", architectures = ["LLaDAModelLM"]), "llada"),
        (dict(model_type = "llada", architectures = ["LLaDAMoEModel"]), "llada_moe"),
        (dict(model_type = "Dream", architectures = ["DreamModel"]), "dream"),
        (
            dict(
                model_type = "nemotron_labs_diffusion", architectures = ["NemotronLabsDiffusionModel"]
            ),
            "nemotron_labs_diffusion",
        ),
        (dict(model_type = "nemotron", architectures = ["NemotronForCausalLM"]), None),
        (dict(model_type = "qwen3", architectures = ["Qwen3ForCausalLM"]), None),
    ],
)
def test_profile_routing(config, expected):
    from unsloth.models.diffusion_profiles import resolve_diffusion_profile
    profile = resolve_diffusion_profile(SimpleNamespace(**config))
    assert (profile.name if profile else None) == expected


def test_lora_targets_skip_output_head_router_and_experts():
    llada = _profile("llada").lora_target_modules
    assert re.fullmatch(llada, "model.transformer.blocks.3.ff_out")
    assert re.fullmatch(llada, "model.transformer.blocks.3.attn_out")
    assert not re.fullmatch(llada, "model.transformer.ff_out")
    moe = _profile("llada_moe").lora_target_modules
    assert re.fullmatch(moe, "model.layers.0.self_attn.o_proj")
    assert not re.fullmatch(moe, "model.layers.0.mlp.gate")
    assert not re.fullmatch(moe, "model.layers.0.mlp.experts.7.down_proj")


def test_rotary_buffers_rebuilt_from_rope_init_fn():
    from unsloth.models.diffusion_profiles import restore_rotary_buffers as _rebuild_rotary_buffers

    def init(config, device, **kwargs):
        return 1.0 / (config.rope_theta ** (torch.arange(0, 8, 2, dtype = torch.float32) / 8)), 1.0

    class Rotary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(rope_theta = 10000.0)
            self.rope_init_fn = init
            self.rope_kwargs = {}
            self.register_buffer("inv_freq", torch.zeros(4), persistent = False)
            self.original_inv_freq = torch.empty(4, device = "meta")

    model = torch.nn.Module()
    model.config = SimpleNamespace()
    model.rotary = Rotary()
    expected = init(model.rotary.config, "cpu")[0]
    assert _rebuild_rotary_buffers(model) == 1
    assert torch.equal(model.rotary.inv_freq, expected)
    assert torch.equal(model.rotary.original_inv_freq, expected)
    assert _rebuild_rotary_buffers(model) == 0 and torch.equal(model.rotary.inv_freq, expected)


def test_dream_generate_defaults_to_filled_model_generation_config():
    from unsloth.models.diffusion_masked import _default_diffusion_generate_config

    seen = {}

    class Dream:
        config = SimpleNamespace(
            mask_token_id = 151666, eos_token_id = 151643, pad_token_id = 151643, bos_token_id = 151643
        )
        generation_config = SimpleNamespace(
            mask_token_id = None, eos_token_id = 151643, pad_token_id = None, bos_token_id = None
        )

        def diffusion_generate(
            self,
            inputs = None,
            generation_config = None,
            **kwargs,
        ):
            seen["config"] = generation_config
            return inputs

    model = Dream()
    _default_diffusion_generate_config(model)
    _default_diffusion_generate_config(model)
    model.diffusion_generate("x", steps = 4)
    assert seen["config"].mask_token_id == 151666 and seen["config"].pad_token_id == 151643
    assert model.generation_config.mask_token_id is None
    explicit = SimpleNamespace(mask_token_id = 7)
    model.diffusion_generate("x", generation_config = explicit)
    assert seen["config"] is explicit


def test_mask_builder_signature_exposed_from_wrapper_closure():
    import inspect

    from unsloth.models import diffusion_masked

    def original(
        config,
        inputs_embeds,
        attention_mask,
        past_key_values,
        position_ids = None,
    ):
        return None

    def make(signature):
        def return_attention_mask(*args, **kwargs):
            return signature

        return return_attention_mask

    wrapper = make(inspect.signature(original))
    fake = SimpleNamespace(create_causal_mask = wrapper, create_sliding_window_causal_mask = None)
    import sys

    real = sys.modules.get("transformers.masking_utils")
    sys.modules["transformers.masking_utils"] = fake
    try:
        import transformers

        saved = getattr(transformers, "masking_utils", None)
        transformers.masking_utils = fake
        diffusion_masked._expose_mask_signatures()
    finally:
        sys.modules["transformers.masking_utils"] = real
        transformers.masking_utils = saved
    assert list(inspect.signature(wrapper).parameters)[:2] == ["config", "inputs_embeds"]


_REMOTE_CONFIG = """
from transformers import PretrainedConfig


class TinyRemoteConfig(PretrainedConfig):
    model_type = "tiny_remote_diffusion"
"""

_REMOTE_MODELING = """
import torch
from transformers import PreTrainedModel
from .configuration_tiny_remote import TinyRemoteConfig


class TinyRemoteModel(PreTrainedModel):
    config_class = TinyRemoteConfig

    def __init__(self, config):
        super().__init__(config)
        self.proj = torch.nn.Linear(4, 4, bias = False)
        self.post_init()

    def _init_weights(self, module):
        # 4.x-era hub init writes in place, blind to which weights the checkpoint already filled.
        if isinstance(module, torch.nn.Linear):
            module.weight.data.normal_(0.0, 1.0)

    def forward(self, x):
        return self.proj(x)
"""


def test_remote_class_keeps_checkpoint_weights(tmp_path):
    import json

    from safetensors.torch import save_file
    from transformers import AutoConfig

    from unsloth.models.diffusion_masked import MaskedDiffusionProfile

    (tmp_path / "configuration_tiny_remote.py").write_text(_REMOTE_CONFIG)
    (tmp_path / "modeling_tiny_remote.py").write_text(_REMOTE_MODELING)
    auto_map = {
        "AutoConfig": "configuration_tiny_remote.TinyRemoteConfig",
        "AutoModelForCausalLM": "modeling_tiny_remote.TinyRemoteModel",
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "tiny_remote_diffusion", "auto_map": auto_map})
    )
    weight = torch.arange(16, dtype = torch.float32).reshape(4, 4)
    save_file(
        {"proj.weight": weight}, str(tmp_path / "model.safetensors"), metadata = {"format": "pt"}
    )

    config = AutoConfig.from_pretrained(str(tmp_path), trust_remote_code = True)
    profile = MaskedDiffusionProfile(name = "tiny_remote_test", requires_remote_code = True)
    cls = profile.model_class(config, True)
    model = cls.from_pretrained(str(tmp_path), config = config, trust_remote_code = True)
    assert torch.equal(model.proj.weight.detach(), weight)
    assert cls.is_remote_code()


def test_converted_config_keeps_token_fields(monkeypatch, tmp_path):
    from transformers import TrainingArguments
    from trl import SFTConfig
    from unsloth.models.diffusion_trainer import DiffusionConfig, DiffusionTrainer

    seen = {}
    monkeypatch.setattr(
        DiffusionTrainer.__bases__[0],
        "__init__",
        lambda self, model, args, *a, **k: seen.update(args = args),
    )
    for args in (
        SFTConfig(output_dir = str(tmp_path), report_to = "none", hub_token = "hf_x"),
        TrainingArguments(output_dir = str(tmp_path), report_to = "none", hub_token = "hf_x"),
    ):
        DiffusionTrainer(model = None, args = args, diffusion_profile = _profile("dream"))
        assert isinstance(seen["args"], DiffusionConfig)
        assert seen["args"].eos_token is None and seen["args"].pad_token is None
        assert seen["args"].hub_token == "hf_x"

    ParallelismConfig = pytest.importorskip("accelerate.parallelism_config").ParallelismConfig
    parallelism = ParallelismConfig()
    args = SFTConfig(output_dir = str(tmp_path), report_to = "none", parallelism_config = parallelism)
    DiffusionTrainer(model = None, args = args, diffusion_profile = _profile("dream"))
    assert seen["args"].parallelism_config is parallelism


_TINY_TRAIN = r"""
import math, os, sys, torch
import unsloth
from datasets import Dataset
from unsloth import DiffusionConfig, DiffusionTrainer, FastModel

path, out = sys.argv[1], sys.argv[2]
device = os.environ.get("TINY_DEVICE", "cpu")
model, processor = FastModel.from_pretrained(path, trust_remote_code = True, dtype = torch.float32, device_map = {"": device})
assert getattr(model, "_unsloth_slow_diffusion", False), type(model)
import glob
from safetensors import safe_open
state, matched = model.state_dict(), 0
for shard in glob.glob(os.path.join(path, "*.safetensors")):
    with safe_open(shard, "pt") as f:
        for key in f.keys():
            # A GPU load defaults to 4-bit: packed linear weights cannot equal the checkpoint, the rest must.
            if key not in state or tuple(state[key].shape) != tuple(f.get_slice(key).get_shape()):
                continue
            assert torch.equal(f.get_tensor(key).to(state[key].dtype), state[key].detach().cpu()), key
            matched += 1
assert matched, "no checkpoint tensor matched the model's names"
tokenizer = getattr(processor, "tokenizer", processor)
for module in model.modules():
    if hasattr(module, "rope_init_fn") and isinstance(getattr(module, "inv_freq", None), torch.Tensor):
        assert module.inv_freq.abs().sum() > 0, "RoPE inv_freq left uninitialised"
model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, use_gradient_checkpointing = True)
before = {k: v.detach().clone() for k, v in model.named_parameters() if "lora_B" in k}
rows = [{"prompt": f"Question {i}: what is {i} plus {i}?", "completion": f" The answer is {2 * i}."} for i in range(4)] * 16
args = DiffusionConfig(
    output_dir = out, max_steps = 20, per_device_train_batch_size = 4, learning_rate = 2e-2, logging_steps = 1,
    report_to = [], save_strategy = "no", seed = 3407, use_cpu = device == "cpu", max_length = 64,
    bf16 = False, fp16 = False, dataset_num_proc = 1, gradient_checkpointing = True,
)
trainer = DiffusionTrainer(model = model, args = args, train_dataset = Dataset.from_list(rows), processing_class = tokenizer)
fixed = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))


def fixed_noise_ce():
    # Per-step losses are too noisy over 20 steps (1 / t weight, fresh noise); score one batch under one draw.
    torch.manual_seed(0)
    with torch.no_grad():
        return float(trainer.diffusion_profile.compute_loss(model, fixed, args)[2]["masked_ce"])


first = fixed_noise_ce()
trainer.train()
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
assert len(losses) == 20 and all(math.isfinite(x) for x in losses), losses
last = fixed_noise_ce()
assert last < first, (first, last)
after = {k: v for k, v in model.named_parameters() if k in before}
assert any(not torch.equal(before[k], after[k].detach()) for k in before)
model.save_pretrained(os.path.join(out, "adapter"))
tokenizer.save_pretrained(os.path.join(out, "adapter"))
reloaded, _ = FastModel.from_pretrained(os.path.join(out, "adapter"), trust_remote_code = True, dtype = torch.float32, device_map = {"": device})
saved = {k.replace(".default", ""): v for k, v in model.named_parameters() if "lora_B" in k}
loaded = {k.replace(".default", ""): v for k, v in reloaded.named_parameters() if "lora_B" in k}
assert saved.keys() == loaded.keys() and saved, (list(saved)[:3], list(loaded)[:3])
assert all(torch.equal(saved[k].detach().cpu(), loaded[k].detach().cpu()) for k in saved)
print("TINY_OK", trainer.diffusion_profile.name, round(first, 4), round(last, 4))
"""


# Real remote code, tiny random weights: UNSLOTH_DIFFUSION_TINY_DIR/<name> built from the published config and code.
_TINY = os.environ.get("UNSLOTH_DIFFUSION_TINY_DIR")


@pytest.mark.skipif(not _TINY, reason = "set UNSLOTH_DIFFUSION_TINY_DIR to tiny remote-code copies")
@pytest.mark.parametrize(
    "name",
    [
        "LLaDA-8B-Instruct",
        "LLaDA-MoE-7B-A1B-Instruct",
        "Dream-v0-Instruct-7B",
        "Nemotron-Labs-Diffusion-3B",
    ],
)
def test_tiny_remote_checkpoint_trains_and_reloads(name, tmp_path):
    import subprocess
    import sys

    # One process per family: LLaDA's remote config registers "llada" globally, shadowing LLaDA-MoE's.
    out = subprocess.run(
        [sys.executable, "-c", _TINY_TRAIN, os.path.join(_TINY, name), str(tmp_path)],
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "TINY_OK" in out.stdout


class _WithHead(_Bidirectional):
    def get_output_embeddings(self):
        return self.head


@pytest.mark.parametrize("name", ["llada", "dream", "nemotron_labs_diffusion"])
def test_hidden_state_loss_matches_dense_logits(name):
    from unsloth.models.diffusion_loss import fusable_head

    # The fused path swaps the head for its input and projects per chunk; it must equal the logits path.
    inputs, _ = _batch()
    fused, dense = _WithHead(), _Bidirectional()
    dense.load_state_dict(fused.state_dict())
    fused_loss, _ = _ours(name, fused, inputs, 3)
    dense_loss, _ = _ours(name, dense, inputs, 3)
    assert fusable_head(fused, fused) is fused.head
    assert "forward" not in vars(fused.head)  # the swap is undone
    torch.testing.assert_close(fused_loss, dense_loss, rtol = 1e-6, atol = 1e-6)
    fused_loss.backward()
    dense_loss.backward()
    for (n, a), b in zip(fused.named_parameters(), dense.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-6, msg = n)


def test_dream_zero_noise_level_is_finite(monkeypatch):
    # Dream draws t ~ U(0, 1) with no floor and weights by 1 / t: t = 0 masks nothing and must not give inf * 0.
    inputs, _ = _batch()
    monkeypatch.setattr(
        torch,
        "rand",
        lambda *a, **k: torch.zeros(*a, **{x: y for x, y in k.items() if x != "generator"}),
    )
    loss, metrics = _ours("dream", _Bidirectional(), inputs, 0)
    assert torch.isfinite(loss) and float(loss) == 0.0 and loss.requires_grad
    assert float(metrics["masked_fraction"]) == 0.0


def test_fused_head_rechecked_after_head_is_replaced():
    # A head wrapped after the first loss call (e.g. PEFT modules_to_save) must take the dense path.
    from unsloth.models.diffusion_loss import fusable_head

    model = _WithHead()
    assert fusable_head(model, model) is model.head
    model.head = torch.nn.Sequential(model.head)
    assert fusable_head(model, model) is None


def test_output_head_hook_installed_after_first_loss():
    from accelerate.hooks import ModelHook, add_hook_to_module

    class Softcap(ModelHook):
        def post_forward(self, module, output):
            return 0.5 * torch.tanh(output / 0.5)

    inputs, _ = _batch()
    fused, dense = _WithHead(), _Bidirectional()
    dense.load_state_dict(fused.state_dict())
    _ours("llada", fused, inputs, 3)
    for model in (fused, dense):
        add_hook_to_module(model.head, Softcap())
    forward = fused.head.forward

    loss, _ = _ours("llada", fused, inputs, 3)
    expected, _ = _ours("llada", dense, inputs, 3)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(fused.head.weight.grad, dense.head.weight.grad)
    assert fused.head.forward is forward


@pytest.mark.parametrize("kind", ["forward_hook", "forward_pre_hook", "instance_forward"])
def test_output_head_wrapped_after_first_loss_takes_the_dense_path(kind):
    from unsloth.models.diffusion_loss import fusable_head

    softcap = lambda out: 0.5 * torch.tanh(out / 0.5)
    inputs, _ = _batch()
    fused, dense = _WithHead(), _Bidirectional()
    dense.load_state_dict(fused.state_dict())
    _ours("llada", fused, inputs, 3)
    for model in (fused, dense):
        if kind == "forward_hook":
            model.head.register_forward_hook(lambda m, a, out: softcap(out))
        elif kind == "forward_pre_hook":
            model.head.register_forward_pre_hook(lambda m, a: (softcap(a[0]),))
        else:
            model.head.forward = lambda x, f = model.head.forward: softcap(f(x))
    forward = vars(fused.head).get("forward")
    assert fusable_head(fused, fused) is None

    loss, _ = _ours("llada", fused, inputs, 3)
    expected, _ = _ours("llada", dense, inputs, 3)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    for (n, a), b in zip(fused.named_parameters(), dense.parameters()):
        torch.testing.assert_close(a.grad, b.grad, msg = n)
    assert vars(fused.head).get("forward") is forward


def _window_trainer(model, world = 1):
    from collections import defaultdict
    from unsloth.models.diffusion_trainer import DiffusionTrainer

    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    trainer.diffusion_profile = _profile("nemotron_labs_diffusion")
    trainer.model, trainer._diffusion_metrics = model, defaultdict(list)
    trainer.args = SimpleNamespace(average_tokens_across_devices = True, world_size = world)
    trainer.accelerator = SimpleNamespace(num_processes = world, gather = lambda t: t.reshape(1))
    trainer._prepare_inputs = lambda inputs: inputs
    return trainer


def test_nemotron_accumulation_window_matches_one_batch():
    # Nemotron's forward returns (sum_loss, num_mask_tokens): one shared count per accumulation window.
    inputs, _ = _batch()
    rows = [{k: v[i : i + 1] for k, v in inputs.items()} for i in range(len(inputs["input_ids"]))]
    model, reference = _Bidirectional(), _Bidirectional()
    trainer = _window_trainer(model)
    torch.manual_seed(5)
    samples, count = trainer.get_batch_samples(iter(rows), len(rows), "cpu")
    masks = [s["_diffusion_masked_batch"][3] for s in samples]
    assert int(count) == sum(int(m.sum()) for m in masks) and len({int(m.sum()) for m in masks}) > 1
    total = sum(trainer.compute_loss(model, s, num_items_in_batch = count) for s in samples)
    total.backward()

    prepared = [
        None if parts[0] is None else torch.cat(parts)
        for parts in zip(*(s["_diffusion_masked_batch"] for s in samples))
    ]
    full = {**inputs, "_diffusion_masked_batch": tuple(prepared)}
    loss, _, _ = trainer.diffusion_profile.compute_loss(reference, full, None)
    loss.backward()
    torch.testing.assert_close(total, loss, rtol = 1e-6, atol = 1e-6)
    for (n, a), b in zip(model.named_parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-7, msg = n)
    assert trainer.compute_loss(model, samples[0]).item() == pytest.approx(
        trainer.diffusion_profile.compute_loss(model, samples[0], None)[0].item()
    )


def _ddp(model, tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "torch built without the gloo backend (needed for a one-rank CPU process group)"
        )
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
    return torch.nn.parallel.DistributedDataParallel(model)


@pytest.mark.parametrize("name", ["llada", "nemotron_labs_diffusion"])
def test_ddp_frozen_head_never_builds_full_logits(name, tmp_path, monkeypatch):
    import torch.distributed as dist
    from torch.utils._python_dispatch import TorchDispatchMode

    from unsloth.models import diffusion_loss

    # 16-row chunks, so a [B, T, V] tensor can only come from the dense logits route.
    monkeypatch.setattr(diffusion_loss, "_CHUNK_BYTES", 1)
    inputs, _ = _batch()
    rows = inputs["input_ids"].numel()

    class Watch(TorchDispatchMode):
        full = 0

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor) and t.dim() and t.shape[-1] == VOCAB:
                    Watch.full += t.numel() >= rows * VOCAB
            return out

    fused, dense = _WithHead(), _Bidirectional()
    dense.load_state_dict(fused.state_dict())
    for model in (fused, dense):
        model.head.requires_grad_(False)
    try:
        wrapped = _ddp(fused, tmp_path)
        with Watch():
            loss, _ = _ours(name, wrapped, inputs, 3)
            loss.backward()
        assert Watch.full == 0
        assert diffusion_loss.fusable_head(wrapped, fused) is fused.head
        assert "forward" not in vars(fused.head)

        expected, _ = _ours(name, dense, inputs, 3)
        expected.backward()
        torch.testing.assert_close(loss, expected, rtol = 1e-6, atol = 1e-6)
        for (n, a), b in zip(fused.named_parameters(), dense.parameters()):
            if b.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-6, msg = n)

        # A trainable head would get its gradient outside the forward DDP traced: keep logits.
        fused.head.requires_grad_(True)
        assert diffusion_loss.fusable_head(wrapped, fused) is None
    finally:
        dist.destroy_process_group()


def test_sharded_wrappers_keep_the_dense_route():
    from unsloth.models.diffusion_loss import fusable_head

    model = _WithHead()
    model.head.requires_grad_(False)
    for wrapper in ("FullyShardedDataParallel", "DeepSpeedEngine"):
        outer = type(wrapper, (torch.nn.Module,), {})()
        outer.module = model
        assert fusable_head(outer, model) is None


def test_every_evaluation_scores_the_same_noise(tmp_path):
    datasets = pytest.importorskip("datasets")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from unsloth.models.diffusion_trainer import DiffusionConfig, DiffusionTrainer

    config = Qwen3Config(
        vocab_size = VOCAB,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        eos_token_id = EOS_ID,
    )
    config.architectures, config.mask_token_id = ["LLaDAModelLM"], MASK_ID
    vocab = {f"w{i}": i for i in range(VOCAB)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "w0")),
        pad_token = f"w{PAD_ID}",
        eos_token = f"w{EOS_ID}",
    )
    row = list(range(10, 26))
    rows = datasets.Dataset.from_list([{"input_ids": row, "labels": row}] * 4)

    def make_trainer(**evaluation):
        torch.manual_seed(0)
        return DiffusionTrainer(
            model = Qwen3ForCausalLM(copy.deepcopy(config)),  # the trainer sets its pad token
            processing_class = tokenizer,
            train_dataset = rows,
            eval_dataset = rows,
            args = DiffusionConfig(
                output_dir = str(tmp_path),
                max_steps = 3,
                learning_rate = 1e-2,
                save_strategy = "no",
                use_cpu = True,
                bf16 = False,
                fp16 = False,
                report_to = "none",
                remove_unused_columns = False,
                dataset_kwargs = {"skip_prepare_dataset": True},
                **evaluation,
            ),
        )

    # Persistent workers draw from the random stream in the first evaluation only.
    trainer = make_trainer(dataloader_num_workers = 1, dataloader_persistent_workers = True)
    training_noise = torch.get_rng_state()
    losses = {trainer.evaluate()["eval_loss"] for _ in range(3)}
    assert len(losses) == 1  # nothing was trained in between
    trainer.predict(rows)
    assert torch.equal(torch.get_rng_state(), training_noise)

    trained = []
    for evaluation in ({}, dict(eval_strategy = "steps", eval_steps = 1, eval_on_start = True)):
        trainer = make_trainer(**evaluation)
        trainer.train()
        trained.append(torch.cat([p.detach().flatten() for p in trainer.model.parameters()]))
    assert torch.equal(*trained)  # evaluating does not change the training


def test_evaluation_keeps_the_stream_of_every_data_parallel_card(monkeypatch):
    import contextlib
    from unsloth.models.diffusion_trainer import DiffusionTrainer

    forked = []

    @contextlib.contextmanager
    def fork_rng(devices, device_type):
        forked.extend(devices)
        yield

    monkeypatch.setattr(torch.random, "fork_rng", fork_rng)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(DiffusionTrainer.__bases__[0], "evaluation_loop", lambda self: None)
    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    trainer.model = torch.nn.Linear(2, 2)
    trainer.args = SimpleNamespace(device = torch.device("cuda:0"), n_gpu = 2, seed = 0)
    trainer.evaluation_loop()
    assert {str(d) for d in forked} == {"cuda:0", "cuda:1"}
