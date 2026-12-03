# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's AsyncDistillationTrainer under Unsloth: the GA window token mean, a packed GGUF base's merged sync, and VLM
students whose text config is a copy. CPU only.

The fake trainer reproduces TRL v1.19.0 / main verbatim where it matters (the VLM text model lookup, the weight
manifest, `_streaming_iter`, the loss scaling), so the test runs on any installed TRL.
"""

import copy
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

import unsloth.models.rl as rl  # noqa: E402
from unsloth.kernels import gguf_reference as ref  # noqa: E402
from unsloth.models import gguf_packed as gp  # noqa: E402
from unsloth.models import gguf_packed_head as gph  # noqa: E402

from peft.tuners.lora import LoraLayer  # noqa: E402

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = "trl.experimental.async_distillation.async_distillation_trainer"
_Q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
_TRANSFORMERS_4 = int(transformers.__version__.split(".")[0]) < 5
_PACKED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def test_imports_this_tree():
    assert os.path.abspath(rl.__file__).startswith(_HERE), rl.__file__


# ---- TRL v1.19.0 / main, verbatim -------------------------------------------------------------------------------
@torch.no_grad()
def _merge_lora(module, weight):
    merged = weight
    for adapter in module.active_adapters:
        if adapter in module.lora_variant:  # e.g. DoRA
            merged = module.lora_variant[adapter].merge_safe(module, adapter, merged)
        elif adapter in module.lora_A or adapter in module.lora_embedding_A:
            merged = merged + module.get_delta_weight(adapter)
    return merged.to(weight.dtype)


def _iter_vllm_named_params(model):
    is_peft = hasattr(model, "peft_config")
    for name, param in model.named_parameters():
        if not is_peft and not param.requires_grad:
            continue
        name = name.removeprefix("module.").replace("_checkpoint_wrapped_module.", "")
        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
        if is_peft and model.prefix in name:
            continue
        if "original_module" in name or (
            "modules_to_save." in name and "modules_to_save.default." not in name
        ):
            continue
        name = name.replace("modules_to_save.default.", "")
        yield name, param


class AsyncDistillationTrainer(transformers.Trainer):
    def __init__(
        self,
        model,
        args = None,
        peft_config = None,
        lora_sync = False,
    ):
        PreTrainedModel = transformers.PreTrainedModel
        text_config = model.config.get_text_config()
        self._is_vlm = text_config is not model.config
        if self._is_vlm:
            text_model = next(
                module
                for module in model.modules()
                if isinstance(module, PreTrainedModel)
                and module is not model
                and module.config is text_config
            )
            model.requires_grad_(False)
            text_model.requires_grad_(True)
            model.get_output_embeddings().requires_grad_(True)
        if peft_config is not None:
            model = peft.get_peft_model(model, peft_config)
        self.model = model
        self.args = args or types.SimpleNamespace(gradient_accumulation_steps = 1)
        self.accelerator = types.SimpleNamespace(
            device = torch.device("cpu"), num_processes = 1, state = None, unwrap_model = lambda m: m
        )
        self.is_fsdp_enabled = False
        self._lora_sync = lora_sync
        if lora_sync:
            self.weight_transfer = None
        else:
            weight_names, weight_dtype_names, weight_shapes = [], [], []
            for name, param in _iter_vllm_named_params(model):
                weight_names.append(name)
                weight_dtype_names.append(str(param.dtype).split(".")[-1])
                weight_shapes.append(list(param.shape))
            self.weight_transfer = types.SimpleNamespace(
                _weight_update_info = {
                    "names": weight_names,
                    "dtype_names": weight_dtype_names,
                    "shapes": weight_shapes,
                    "packed": True,
                }
            )

    def _streaming_iter(self):
        device = self.accelerator.device
        model = self.accelerator.unwrap_model(self.model)
        lora_layers = {}
        if hasattr(model, "peft_config"):
            lora_layers = {
                module.get_base_layer().weight: module
                for module in model.modules()
                if isinstance(module, LoraLayer)
            }
        for name, param in _iter_vllm_named_params(model):
            if param in lora_layers:
                param = _merge_lora(lora_layers[param], param)
            if param.is_cpu:
                param = param.to(device)
            yield name, param.detach()

    def _compute_loss(self, unwrapped_model, inputs):
        # The backbone call of TRL's `_compute_loss` (the packed row, trailing padding already stripped).
        causal_lm = (
            unwrapped_model.get_base_model()
            if hasattr(unwrapped_model, "peft_config")
            else unwrapped_model
        )
        if self._is_vlm and _TRANSFORMERS_4:
            backbone = causal_lm.model
        else:
            backbone = causal_lm.base_model
        return backbone(
            input_ids = inputs["input_ids"], position_ids = inputs["position_ids"], use_cache = False
        ).last_hidden_state

    def scaled_loss(self, per_token_loss, inputs, gradient_accumulation_steps):
        # `_compute_loss`'s scaling: the micro-batch's summed divergence over its own token count.
        loss = per_token_loss.sum()
        global_n_tokens = inputs["global_n_tokens"][0]
        world_size = self.accelerator.num_processes
        tokens_per_rank = (global_n_tokens / world_size).clamp(min = 1.0)
        loss = loss / tokens_per_rank.to(torch.float32)
        loss = loss / gradient_accumulation_steps
        return loss


# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def fake_trl(monkeypatch):
    if (
        importlib.util.find_spec("trl") is None
        or importlib.util.find_spec("trl.experimental") is None
    ):
        pytest.skip(reason = "trl.experimental not installed: the patch is a no-op without it")
    package = types.ModuleType("trl.experimental.async_distillation")
    package.__spec__ = importlib.machinery.ModuleSpec(package.__name__, None, is_package = True)
    package.__path__ = []
    module = types.ModuleType(MODULE)
    module.__spec__ = importlib.machinery.ModuleSpec(MODULE, None)
    trainer_class = type("AsyncDistillationTrainer", (AsyncDistillationTrainer,), {})
    module.AsyncDistillationTrainer = trainer_class
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, MODULE, module)
    rl.patch_trl_async_distillation()
    rl.patch_trl_async_distillation()  # idempotent
    return trainer_class


# ---- GA window token mean ----------------------------------------------------------------------------------------


def _tiny():
    config = transformers.LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
    )
    return transformers.LlamaForCausalLM(config)


def _window(counts, num_processes = 1):
    # DataCollatorForRollout: `global_n_tokens = torch.full((num_processes,), float(n_trained_tokens))`.
    return [
        {"global_n_tokens": torch.full((num_processes,), float(n), dtype = torch.float32)}
        for n in counts
    ]


def _window_grad(
    trainer,
    counts,
    targets,
    theta0 = 0.0,
):
    batches, _ = trainer.get_batch_samples(iter(_window(counts)), len(counts), torch.device("cpu"))
    theta = torch.tensor(theta0, dtype = torch.float64, requires_grad = True)
    for inputs, target in zip(batches, targets):
        per_token = (theta - target) ** 2
        trainer.scaled_loss(per_token, inputs, len(counts)).backward()
    return float(theta.grad)


def test_ga_window_divides_by_the_window_total(fake_trl):
    trainer = fake_trl(_tiny(), lora_sync = True)
    counts = [1, 7]
    targets = [
        torch.full((1,), 3.0, dtype = torch.float64),
        torch.full((7,), -1.0, dtype = torch.float64),
    ]
    got = _window_grad(trainer, counts, targets)
    # fp64 oracle: d/dtheta of the token mean over the whole window, as SFT's num_items_in_batch normalises it.
    every = torch.cat(targets)
    oracle = float((2 * (0.0 - every)).mean())
    assert got == pytest.approx(oracle, abs = 1e-12)
    # TRL alone: the mean of per micro-batch means (1 token weighs as much as 7).
    per_micro = float(sum((2 * (0.0 - t)).mean() for t in targets) / len(targets))
    assert abs(got - per_micro) > 1.0
    # The trained-token metric (sum of global_n_tokens over the window) is unchanged.
    batches, _ = trainer.get_batch_samples(iter(_window(counts)), 2, torch.device("cpu"))
    assert sum(float(b["global_n_tokens"][0]) for b in batches) == sum(counts)


def test_ga_window_opt_out_and_single_micro_batch(fake_trl):
    trainer = fake_trl(_tiny(), lora_sync = True, unsloth_ga_token_mean = False)
    batches, _ = trainer.get_batch_samples(iter(_window([1, 7])), 2, torch.device("cpu"))
    assert [float(b["global_n_tokens"][0]) for b in batches] == [1.0, 7.0]
    trainer = fake_trl(_tiny(), lora_sync = True)
    batches, _ = trainer.get_batch_samples(iter(_window([5])), 1, torch.device("cpu"))
    assert float(batches[0]["global_n_tokens"][0]) == 5.0
    # Every rank's slice of a two-process batch takes the same window mean.
    batches, _ = trainer.get_batch_samples(
        iter(_window([2, 6], num_processes = 2)), 2, torch.device("cpu")
    )
    assert all(b["global_n_tokens"].tolist() == [4.0, 4.0] for b in batches)


# ---- packed GGUF merged sync -------------------------------------------------------------------------------------


def _q8_0_blocks(rows, cols, seed):
    elems, size = ref.GGML_BLOCK[_Q8_0]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    raw[:, 0:2] = np.array([0.002], dtype = np.float16).view(np.uint8)
    return torch.from_numpy(raw.reshape(rows, ref.row_bytes(_Q8_0, cols)).copy())


def _gguf_pair():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    packed = transformers.LlamaForCausalLM(config)
    torch.manual_seed(0)
    dense = transformers.LlamaForCausalLM(config)
    seed = 0
    for module, twin in zip(packed.modules(), dense.modules()):
        for child in _PACKED:
            linear = getattr(module, child, None)
            if not isinstance(linear, nn.Linear):
                continue
            seed += 1
            rows, cols = linear.out_features, linear.in_features
            blocks = _q8_0_blocks(rows, cols, seed)
            setattr(
                module,
                child,
                gp.UnslothGGUFLinear.from_packed(
                    blocks, _Q8_0, cols, rows, compute_dtype = torch.float32
                ),
            )
            weight = ref.dequantize_gguf(blocks, _Q8_0, (rows, cols), torch.float32)
            getattr(twin, child).weight = nn.Parameter(weight, requires_grad = False)
    # An untied quantized lm_head stays packed too (`UnslothGGUFOutputHead`).
    blocks = _q8_0_blocks(64, 64, 99)
    packed.lm_head = gph.UnslothGGUFOutputHead.from_packed(
        blocks, _Q8_0, 64, 64, compute_dtype = torch.float32
    )
    dense.lm_head.weight = nn.Parameter(
        ref.dequantize_gguf(blocks, _Q8_0, (64, 64), torch.float32), requires_grad = False
    )
    out = []
    for model in (packed, dense):
        lora = peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "v_proj", "down_proj"],
            init_lora_weights = False,
        )
        torch.manual_seed(1)
        out.append(peft.get_peft_model(model, lora))
    return out


def test_merged_sync_sends_the_dense_merged_twin(fake_trl):
    packed, dense = _gguf_pair()
    # What TRL alone would send: packed uint8 blocks under `.weight_packed` names, no LoRA deltas in them.
    trl_info = AsyncDistillationTrainer(packed).weight_transfer._weight_update_info
    assert "model.layers.0.self_attn.q_proj.weight_packed" in trl_info["names"]
    assert "lm_head.weight_packed" in trl_info["names"]
    assert "uint8" in trl_info["dtype_names"]
    trainer = fake_trl(packed)
    assert trainer._unsloth_gguf_merged_sync
    want = list(AsyncDistillationTrainer(dense)._streaming_iter())
    got = list(trainer._streaming_iter())
    assert [n for n, _ in got] == [n for n, _ in want]
    for (name, a), (_, b) in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape, name
        torch.testing.assert_close(a, b, rtol = 0, atol = 1e-6, msg = name)
    info = trainer.weight_transfer._weight_update_info
    assert info["names"] == [n for n, _ in want] and info["packed"] is True
    assert info["shapes"] == [list(t.shape) for _, t in want]
    assert set(info["dtype_names"]) == {"float32"}
    assert "lm_head.weight" in info["names"]


def test_adapter_sync_and_dense_students_are_left_alone(fake_trl):
    packed, dense = _gguf_pair()
    trainer = fake_trl(packed, lora_sync = True)
    assert "_streaming_iter" not in vars(trainer)
    trainer = fake_trl(dense)
    assert "_streaming_iter" not in vars(trainer)


# ---- VLM student with a copied text config -------------------------------------------------------------------------


def _vlm(copied):
    torch.manual_seed(0)
    config = transformers.Qwen2VLConfig(
        text_config = dict(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
            rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config = dict(depth = 1, embed_dim = 32, hidden_size = 32, num_heads = 4, mlp_ratio = 2),
    )
    model = transformers.Qwen2VLForConditionalGeneration(config)
    if copied:
        # Unsloth's loaders keep a config copy per level, so `config is text_config` finds no module.
        text_model = next(
            m
            for m in model.modules()
            if m is not model and getattr(m, "config", None) is config.get_text_config()
        )
        text_model.config = copy.deepcopy(text_model.config)
    return model


def _lora():
    return peft.LoraConfig(r = 4, target_modules = r".*language_model.*\.(q_proj|v_proj)")


def test_copied_text_config_vlm_raises_in_trl_alone():
    with pytest.raises(StopIteration):
        AsyncDistillationTrainer(_vlm(copied = True), lora_sync = True)


@pytest.mark.parametrize("use_peft", [False, True])
def test_copied_text_config_vlm_constructs(fake_trl, use_peft):
    model = _vlm(copied = True)
    if use_peft:
        model = peft.get_peft_model(model, _lora())
    before = {n for n, p in model.named_parameters() if p.requires_grad}
    trainer = fake_trl(model, lora_sync = True)
    assert trainer._is_vlm
    after = {n for n, p in model.named_parameters() if p.requires_grad}
    if use_peft:
        assert after == before
    else:
        # TRL's full fine-tune: the text model and lm_head, not the vision tower.
        assert any("language_model" in n for n in after) and not any("visual" in n for n in after)
    # The override is gone once TRL's init returns.
    assert "get_text_config" not in vars(
        model.config if not use_peft else model.base_model.model.config
    )


# ---- packed rows on a multimodal-RoPE VLM student ------------------------------------------------------------------


def _packed_row(
    model,
    lengths = (9, 7),
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 60, (1, sum(lengths)), generator = g)
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    return {"input_ids": ids, "position_ids": positions}, lengths


def _leak(trainer, model):
    # Max |hidden| difference of the second packed sequence against itself run alone.
    inputs, (first, second) = _packed_row(model)
    with torch.no_grad():
        packed = trainer._compute_loss(model, inputs)[0, first:]
        alone = trainer._compute_loss(
            model,
            {
                "input_ids": inputs["input_ids"][:, first:],
                "position_ids": inputs["position_ids"][:, first:],
            },
        )[0]
    return float((packed - alone).abs().max())


def test_vlm_packed_rows_attend_across_in_trl_alone():
    model = _vlm(copied = False).float()
    trainer = AsyncDistillationTrainer(model, lora_sync = True)
    assert _leak(trainer, model) > 1e-2


@pytest.mark.parametrize("use_peft", [False, True])
def test_vlm_packed_rows_stay_apart(fake_trl, use_peft):
    model = _vlm(copied = True).float()
    if use_peft:
        model = peft.get_peft_model(model, _lora())
    trainer = fake_trl(model, lora_sync = True)
    assert trainer._unsloth_packed_positions is rl._text_prepended_position_ids
    assert _leak(trainer, model) < 1e-4
    # Only inside the trainer's loss: a direct backbone call keeps its 2D position_ids.
    causal_lm = model.get_base_model() if use_peft else model
    backbone = causal_lm.model if _TRANSFORMERS_4 else causal_lm.base_model
    inputs, _ = _packed_row(model)
    seen = []
    hook = backbone.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs.get("position_ids")), with_kwargs = True
    )
    try:
        with torch.no_grad():
            backbone(**inputs, use_cache = False)
            trainer._compute_loss(model, inputs)
    finally:
        hook.remove()
    assert seen[0].dim() == 2 and seen[1].shape[0] == 4
    # A second trainer on the same student reuses the wrapped backbone.
    again = fake_trl(model, lora_sync = True)
    assert again._unsloth_packed_positions is rl._text_prepended_position_ids


def test_text_students_are_not_checked(fake_trl, monkeypatch):
    calls = []
    monkeypatch.setattr(rl, "_packing_honored", lambda *a, **k: calls.append(1) or True)
    trainer = fake_trl(_tiny(), lora_sync = True)
    assert calls == [] and getattr(trainer, "_unsloth_packed_positions", None) is None
