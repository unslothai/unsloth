# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FastModel trains every weight of a module in modules_to_save, also those the module owns itself."""

import peft
import pytest
import torch
import transformers

import unsloth  # noqa: F401  (must precede transformers)
from unsloth.models.vision import FastBaseModel


class _Bank(torch.nn.Module):
    """Stacked experts: weights of its own, no child with a .weight."""

    def __init__(self, dtype):
        super().__init__()
        self.up = torch.nn.Parameter(torch.randn(2, 8, 8, dtype = dtype))
        self.bias = torch.nn.Parameter(torch.zeros(2, 8, dtype = dtype))

    def forward(self, x):
        return x + torch.einsum("bi,eij->bj", x, self.up) + self.bias.sum(0)


class _Mixed(torch.nn.Module):
    """A gate that is a Linear beside a scale of its own."""

    def __init__(self, dtype):
        super().__init__()
        self.gate = torch.nn.Linear(8, 8, bias = False, dtype = dtype)
        self.scale = torch.nn.Parameter(torch.ones(8, dtype = dtype))

    def forward(self, x):
        return self.gate(x) * self.scale


class _Config(transformers.PretrainedConfig):
    model_type = "saved_copy_test"


class _Model(transformers.PreTrainedModel):
    config_class = _Config

    def __init__(self, config, dtype):
        super().__init__(config)
        self.embed = torch.nn.Embedding(8, 8, dtype = dtype)
        self.q_proj = torch.nn.Linear(8, 8, bias = False, dtype = dtype)
        self.experts = _Bank(dtype)
        self.router = _Mixed(dtype)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, ids):
        return self.router(self.experts(self.q_proj(self.embed(ids))))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_every_weight_of_a_saved_module_trains(dtype):
    torch.manual_seed(0)
    model = _Model(_Config(), dtype).requires_grad_(False)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["experts", "router"])
    model = peft.get_peft_model(model, config)
    # trust_remote_code skips the check that a trainer import patched the training loop.
    model = FastBaseModel.post_patch_model(
        model, use_gradient_checkpointing = False, trust_remote_code = True
    )
    saved = {n: p for n, p in model.named_parameters() if ".modules_to_save." in n}
    assert len(saved) == 4 and all(p.requires_grad for p in saved.values())
    assert not any(p.requires_grad for n, p in model.named_parameters() if "original_module" in n)
    if dtype == torch.float16:
        assert all(p.dtype == torch.float32 for p in saved.values())


STACKS = ("gate_up_proj", "down_proj")


def _moe(dtype = torch.bfloat16):
    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
    return transformers.Qwen3MoeForCausalLM(config).to(dtype)


def _stacked(model):
    experts = model.model.layers[0].mlp.experts
    if not all(isinstance(getattr(experts, name, None), torch.nn.Parameter) for name in STACKS):
        pytest.skip("this transformers keeps the experts as separate linear layers")
    return experts


def _train_experts(model):
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["mlp.experts"])
    model = peft.get_peft_model(model, config)
    return FastBaseModel.post_patch_model(
        model, use_gradient_checkpointing = False, trust_remote_code = True
    )


def _quantize(model, kind):
    for layer in model.model.layers:
        experts = layer.mlp.experts
        for name in STACKS:
            weight = getattr(experts, name).detach().float().contiguous()
            if kind == "fp8":
                scale = weight.abs().amax(-1, keepdim = True) / 448
                new = torch.nn.Parameter(
                    (weight / scale).to(torch.float8_e4m3fn), requires_grad = False
                )
                experts.register_parameter(
                    f"{name}_scale_inv", torch.nn.Parameter(scale, requires_grad = False)
                )
            else:
                bnb = pytest.importorskip("bitsandbytes")
                new = bnb.nn.Params4bit(
                    weight,
                    requires_grad = False,
                    quant_type = "nf4",
                    quant_storage = getattr(torch, kind),
                ).to("cpu")
                new._original_shape = weight.shape
            setattr(experts, name, new)
    return model


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", ["fp8", "uint8", "bfloat16"])
def test_quantized_expert_stacks_are_decoded_before_they_train(kind, dtype):
    model = _moe(dtype)
    model.config.dtype = dtype
    dense = _stacked(model).down_proj.detach().float().clone()
    model = _train_experts(_quantize(model, kind))
    saved = {n: p for n, p in model.named_parameters() if ".modules_to_save." in n}
    assert len(saved) == 4 and not any("_scale_inv" in n for n in saved)
    # state.dtype of a CPU-quantized stack is float32
    allowed = {torch.float32} if dtype == torch.float16 else {torch.float32, torch.bfloat16}
    assert all(type(p) is torch.nn.Parameter and p.dtype in allowed for p in saved.values())
    copy = next(p for n, p in saved.items() if "layers.0" in n and n.endswith("down_proj"))
    assert copy.shape == dense.shape
    assert (copy.detach().float() - dense).norm() < 0.15 * dense.norm()

    before = {n: p.detach().clone() for n, p in saved.items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    ids = torch.arange(12)[None]
    with torch.autocast("cpu", dtype = torch.bfloat16):
        model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()
    assert not any(torch.equal(before[n], p) for n, p in saved.items())


@pytest.mark.parametrize("where", ["evicted", "placeholder", "sharded"])
def test_a_stack_kept_elsewhere_is_refused(where):
    model = _moe()
    _stacked(model)
    param = _quantize(model, "fp8").model.layers[0].mlp.experts.down_proj
    if where == "evicted":
        param.data = param.data.new_empty(0)
    elif where == "placeholder":
        param.data = param.data.new_zeros(()).expand(param.shape)
    else:
        param._unsloth_fsdp2_preload = {}
    with pytest.raises(ValueError, match = "needs the whole `down_proj`"):
        _train_experts(model)


def test_a_merged_save_never_drops_trained_experts():
    from unsloth.save import _assert_merge_has_adapter_layers

    model = _moe()
    _stacked(model)
    model = _train_experts(model)
    _assert_merge_has_adapter_layers(model)  # not trained yet: the merge loses nothing
    with torch.no_grad():
        next(p for n, p in model.named_parameters() if n.endswith("default.down_proj")).add_(1)
    with pytest.raises(NotImplementedError, match = "merge_and_unload"):
        _assert_merge_has_adapter_layers(model)


def test_a_merged_save_sees_an_update_below_the_float16_step():
    from unsloth.save import _assert_merge_has_adapter_layers

    model = _moe(torch.float16)
    _stacked(model)
    model = _train_experts(model)
    copy = next(p for n, p in model.named_parameters() if n.endswith("default.down_proj"))
    before = copy.detach().clone()
    with torch.no_grad():
        copy.mul_(1 + 2**-14)
    assert not torch.equal(copy, before) and torch.equal(copy.half(), before.half())
    with pytest.raises(NotImplementedError, match = "merge_and_unload"):
        _assert_merge_has_adapter_layers(model)


def test_a_merged_save_still_takes_a_trained_head():
    from unsloth.save import _assert_merge_has_adapter_layers

    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["lm_head"])
    model = peft.get_peft_model(_moe(), config)
    with torch.no_grad():
        next(p for n, p in model.named_parameters() if n.endswith("default.weight")).add_(1)
    _assert_merge_has_adapter_layers(model)
