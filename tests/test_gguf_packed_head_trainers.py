# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Generated non-SFT trainers decode a packed GGUF lm_head once at init; SFT and GRPO keep it packed."""

import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from unsloth.models import gguf_packed as gp
from unsloth.models import gguf_packed_head as gph
from unsloth.models import rl
from tests.test_gguf_packed_lora import _new_gguf_path, _write_llama_gguf

pytest.importorskip("unsloth_zoo.fused_losses.packed_head")

_PARAMS = {
    "dpo_trainer": ("model", "ref_model", "args"),
    "gkd_trainer": ("model", "teacher_model", "args"),
    "grpo_trainer": ("model", "reward_funcs", "args"),
}


@pytest.mark.parametrize("trainer_file", ["sft_trainer", "iterative_sft_trainer"])
def test_sft_trainers_keep_the_packed_head(trainer_file):
    assert rl._densify_packed_head_check(trainer_file, "SFTTrainer", ("model", "args")) == ""


@pytest.mark.parametrize(
    "trainer_file, models",
    [
        ("dpo_trainer", "model, ref_model"),
        ("gkd_trainer", "model, teacher_model"),
        ("grpo_trainer", "model"),
    ],
)
def test_other_trainers_decode_it_before_init(trainer_file, models):
    check = rl._densify_packed_head_check(trainer_file, "XTrainer", _PARAMS[trainer_file])
    assert f"_unsloth_densify_packed_heads({models}, reason = " in check
    compile(check, "<generated>", "exec")


@pytest.fixture
def packed(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "1")
    with gp.gguf_packed_load():
        return AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )


def test_generated_check_decodes_the_head_the_preference_scorers_need(packed):
    from peft import LoraConfig, get_peft_model
    from unsloth.models.rl_replacements import _unsloth_gkd_dense_head

    head = packed.lm_head
    assert isinstance(head, gph.UnslothGGUFOutputHead)
    decoded = head.dequantize_weight(torch.float32)
    model = get_peft_model(packed, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    assert _unsloth_gkd_dense_head(model.get_base_model()) is None
    ids = torch.randint(0, 512, (2, 7), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        before = model(input_ids = ids).logits

    check = rl._densify_packed_head_check("dpo_trainer", "DPOTrainer", _PARAMS["dpo_trainer"])
    scope = {"model": model, "ref_model": None}
    exec(
        compile(
            "def init(model, ref_model):\n" + textwrap.indent(check, "    "), "<generated>", "exec"
        ),
        scope,
    )
    scope["init"](model, None)

    head = model.get_output_embeddings()
    assert type(head) is nn.Linear and head is packed.lm_head
    assert torch.equal(head.weight, decoded) and not head.weight.requires_grad
    assert _unsloth_gkd_dense_head(model.get_base_model()) is head
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids = ids).logits, before, rtol = 1e-5, atol = 1e-5)
    assert gph.densify_packed_output_heads(model) == 0  # idempotent


def _init(
    model,
    trainer_file = "grpo_trainer",
    args = None,
):
    check = rl._densify_packed_head_check(trainer_file, "XTrainer", _PARAMS[trainer_file])
    names = [n for n in ("model", "ref_model", "teacher_model") if n in _PARAMS[trainer_file]]
    scope = {}
    exec(f"def init({', '.join(names)}, args):\n" + textwrap.indent(check, "    "), scope)
    scope["init"](model, *[None] * (len(names) - 1), args)


@pytest.fixture
def kernels(monkeypatch):
    """A card with room that multiplies up to 8 rows as fast with the blocks, and up to 32 at all: a CPU has no kernels."""
    monkeypatch.setattr(gph, "_rows_read_packed", lambda *args: 32)
    monkeypatch.setattr(gph, "_rows_as_fast_packed", lambda *args: 8)
    monkeypatch.setattr(gph, "_card_is_short", lambda *args: False)


def test_grpo_scores_the_packed_head_without_decoding_it(packed, kernels, monkeypatch):
    from unsloth_zoo.rl_replacements import grpo_chunked_hidden_states_logprobs as score

    head, dense = packed.lm_head, nn.Linear(1, 1, bias = False)
    dense.weight = nn.Parameter(head.dequantize_weight(), requires_grad = False)
    decodes, decode = [], gp.UnslothGGUFLinear.dequantize_weight
    monkeypatch.setattr(
        gp.UnslothGGUFLinear,
        "dequantize_weight",
        lambda self, *args, **kwargs: decodes.append(self) or decode(self, *args, **kwargs),
    )
    _init(packed)
    assert packed.lm_head is head and isinstance(head, gph.UnslothGGUFOutputHead)
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(0, head.out_features, (2, 5), generator = generator)
    hidden = torch.randn(2, 5, head.in_features, generator = generator)
    got = []
    for weight in (head.unsloth_scoring_weight(), dense.weight):
        x = hidden.clone().requires_grad_()
        logps = score(x, weight, ids, temperature = 0.8)
        logps.square().sum().backward()
        got.append((logps.detach(), x.grad))
    torch.testing.assert_close(got[0][0], got[1][0], rtol = 1e-5, atol = 1e-5)
    assert (got[0][1] - got[1][1]).norm() < 1e-5 * got[1][1].norm()
    assert not decodes
    # Any other operator decodes it once for everyone who holds the weight.
    first, second = head.unsloth_scoring_weight(), head.unsloth_scoring_weight()
    assert first is second and torch.equal(first @ first.t(), dense.weight @ dense.weight.t())
    # Merges, saves and other losses read plain values.
    assert type(head.weight) is torch.Tensor and torch.equal(head.weight, dense.weight)
    # A later trainer that needs the dense head still gets it.
    _init(packed, "dpo_trainer")
    assert type(packed.lm_head) is nn.Linear and torch.equal(packed.lm_head.weight, dense.weight)


@pytest.mark.parametrize(
    "option",
    ["entropy_coef", "use_adaptive_entropy", "unsloth_distillation_coef", "use_liger_kernel"],
)
def test_options_that_need_the_whole_matrix_decode_it_once(packed, kernels, option):
    _init(packed, args = SimpleNamespace(**{option: 1}))
    assert type(packed.lm_head) is nn.Linear


def test_the_packed_head_of_grpo_can_be_turned_off(packed, kernels, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_PACKED_LM_HEAD", "0")
    _init(packed)
    assert type(packed.lm_head) is nn.Linear


def test_grpo_reads_the_head_where_it_scores_without_decoding_it(packed, kernels, monkeypatch):
    import inspect

    from unsloth.models import rl_replacements as rr
    from unsloth_zoo import rl_replacements as zoo_rr

    _init(packed)
    monkeypatch.setattr(
        gp.UnslothGGUFLinear, "dequantize_weight", lambda *args, **kwargs: pytest.fail("decoded")
    )
    assert not rr._unsloth_grpo_head_hooked(packed)
    # The check of a model's hidden states multiplies the blocks too.
    with torch.no_grad():
        out = packed(input_ids = torch.tensor([[1, 2, 3]]), output_hidden_states = True)
    states = out.hidden_states[-1]
    assert rl._grpo_hidden_states_reproduce_logits(packed, states, out.logits) is True
    assert rl._grpo_hidden_states_reproduce_logits(packed, states, -out.logits) is False
    assert rl._grpo_head_input_match_is_decisive(packed, states)
    # Each scorer binds its head once through the stand-in, never through the weight itself.
    for source in (
        inspect.getsource(rr.grpo_trainer__get_per_token_logps_and_entropies),
        inspect.getsource(zoo_rr.grpo_accumulated_loss),
    ):
        assert source.count("output_embeddings.weight") == 1 and "_head_weight()" in source


@pytest.mark.parametrize(
    "rows, accumulation, stays_packed", [(8, 1, True), (4, 2, True), (16, 1, False), (4, 4, False)]
)
def test_grpo_decodes_the_head_once_when_every_token_would_decode_it(
    packed, kernels, rows, accumulation, stays_packed
):
    # A rollout writes all rows of the accumulated batches at once.
    args = SimpleNamespace(
        per_device_train_batch_size = rows, gradient_accumulation_steps = accumulation
    )
    _init(packed, args = args)
    assert isinstance(packed.lm_head, gph.UnslothGGUFOutputHead) == stays_packed


@pytest.mark.parametrize("rows, stays_packed", [(16, True), (64, False)])
def test_a_card_short_of_memory_takes_the_slower_product(
    packed, kernels, rows, stays_packed, monkeypatch
):
    monkeypatch.setattr(gph, "_card_is_short", lambda *args: True)
    _init(packed, args = SimpleNamespace(per_device_train_batch_size = rows))
    assert isinstance(packed.lm_head, gph.UnslothGGUFOutputHead) == stays_packed


@pytest.mark.parametrize("free, short", [(4 << 30, False), (1 << 20, True)])
def test_a_card_is_short_when_the_16_bit_head_leaves_too_little_for_a_step(
    packed, free, short, monkeypatch
):
    from unsloth.models import _utils

    monkeypatch.setattr(
        _utils, "_offload_free_bytes", lambda model, devices: dict.fromkeys(devices, free)
    )
    for param in packed.parameters():
        param.requires_grad_(False)
    assert gph._card_is_short(packed, packed.lm_head, 1) == short
    packed._unsloth_block_swap = SimpleNamespace(indices = [0])  # layers already left the card
    assert gph._card_is_short(packed, packed.lm_head, 1)


def test_without_kernels_for_the_blocks_grpo_decodes_the_head_once(packed):
    _init(packed)
    assert type(packed.lm_head) is nn.Linear


def test_an_older_unsloth_zoo_gets_the_unpacked_head_as_before(packed, kernels, monkeypatch):
    from unsloth_zoo.fused_losses import packed_head as zoo_packed_head

    from unsloth.models import rl_replacements as rr

    for name in (
        "PackedHeadWeight",
        "packed_head_logprobs",
        "PACKED_HEAD_LOGPROB_STATS",
        "_LOGPROBS",
    ):
        monkeypatch.delattr(zoo_packed_head, name, raising = False)
    want = packed.lm_head.dequantize_weight()
    _init(packed)
    assert type(packed.lm_head) is nn.Linear and torch.equal(packed.lm_head.weight, want)
    assert not rr._unsloth_grpo_head_hooked(packed)


def test_a_rollout_step_reads_the_packed_head_in_one_product(packed, kernels, monkeypatch):
    x = torch.randn(4, 1, packed.lm_head.in_features)
    with torch.no_grad():
        want = packed.lm_head(x)
    _init(packed)
    products, product = [], gp._packed_matmul
    monkeypatch.setattr(gph, "_vocab_step", lambda in_features: 256)
    monkeypatch.setattr(
        gp, "_packed_matmul", lambda *args: products.append(args[3]) or product(*args)
    )
    with torch.no_grad():
        got = packed.lm_head(x)
        assert products == [(packed.lm_head.out_features, packed.lm_head.in_features)]
        packed.lm_head(x.expand(4, 9, -1))
    assert len(products) > 2  # more rows than the kernels take: by vocabulary chunk
    torch.testing.assert_close(got, want)
