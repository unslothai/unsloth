# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys
import textwrap

import pytest
import torch
from torch import nn

pytest.importorskip("gguf")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_offload_auto_adapter_replan as base  # noqa: E402
from test_offload_auto_optimizer_replan import _host_first  # noqa: E402

LOAD_SWAPPED = 2


@pytest.fixture
def gguf_model(tmp_path, monkeypatch):
    from test_gguf_packed_offload_auto import _needs_packed_loading, _write_llama_gguf
    from transformers import AutoModelForCausalLM

    from unsloth.models import gguf_packed as gp
    from unsloth.models import gguf_packed_head as gph

    _needs_packed_loading()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "1")
    with gp.gguf_packed_load():
        model = AutoModelForCausalLM.from_pretrained(
            str(tmp_path),
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    assert isinstance(model.lm_head, gph.UnslothGGUFOutputHead)
    return model


def _decode_for(model, trainer_file):
    from unsloth.models import rl

    check = rl._densify_packed_head_check(trainer_file, trainer_file, ("model", "args"))
    scope = {}
    exec("def init(model, args = None):\n" + textwrap.indent(check + "pass", "    "), scope)
    scope["init"](model)


def _loaded(
    hf_model,
    free_over_reserve = 0.0,
    layer_n = 1.0,
):
    """`free_over_reserve` and `layer_n` are multiples of `dense`, one fp32 head's bytes."""
    from peft import LoraConfig, get_peft_model

    head = hf_model.lm_head
    dense = head.in_features * head.out_features * 4
    model = get_peft_model(hf_model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model.max_seq_length = 64
    reserve = base._trainable_bytes(model, 2)
    layer_bytes = int(layer_n * dense)
    free = reserve + int(free_over_reserve * dense)
    ns, state = base._harness(layer_bytes, free - LOAD_SWAPPED * layer_bytes)
    swapper = ns["_new_block_swap"](base._layers(model), LOAD_SWAPPED, 2)
    base._layers(model)._unsloth_block_swap = hf_model._unsloth_block_swap = swapper
    model._unsloth_block_swap = swapper
    model._unsloth_offload_layers_optim = 2
    return ns, state, model, swapper, reserve, dense


def _start(ns, model, **kw):
    trainer = base._trainer(model, **{"batch_size": 2, **kw})
    trainer.args.optim = "adamw_8bit"
    return ns["_replan_auto_offload_safely"](trainer)


@pytest.mark.parametrize("room_to_restore", (True, False))
def test_a_decoded_head_moves_layers_out_before_step_0(gguf_model, capsys, room_to_restore):
    ns, state, model, loaded, reserve, dense = _loaded(
        gguf_model, free_over_reserve = 0.9, layer_n = 0.05 if room_to_restore else 1
    )
    moved = [] if room_to_restore else _host_first(ns, state, 1, dense)
    _decode_for(model, "sft_trainer")
    assert _start(ns, model) is loaded and not state.removed
    _decode_for(model, "dpo_trainer")
    assert type(gguf_model.lm_head) is nn.Linear
    state.free -= dense
    swapper = _start(ns, model)
    assert state.removed == [loaded] and state.free >= reserve
    assert {0, 1} < set(swapper.indices) and model._unsloth_block_swap is swapper
    assert bool(moved) is not room_to_restore and set(moved) <= set(swapper.indices)
    assert "re-planned" in capsys.readouterr().out


def test_a_resized_head_counts_as_decoded(gguf_model):
    gguf_model.lm_head.unsloth_densify()
    gguf_model.resize_token_embeddings(gguf_model.config.vocab_size + 16)
    ns, state, model, loaded, reserve, dense = _loaded(gguf_model, -0.1, 0.05)
    swapper = _start(ns, model)
    assert len(swapper.indices) > LOAD_SWAPPED and state.free >= reserve


def test_a_decoded_head_that_fits_moves_nothing(gguf_model):
    ns, state, model, loaded, reserve, dense = _loaded(gguf_model, 1, 0.05)
    _decode_for(model, "dpo_trainer")
    state.free -= dense
    assert _start(ns, model) is loaded and not state.removed


@pytest.mark.parametrize("fits", (True, False))
def test_grpo_keeps_the_head_packed_and_makes_room_for_its_loss(gguf_model, fits, monkeypatch):
    from unsloth.models import gguf_packed_head

    monkeypatch.setattr(
        gguf_packed_head, "_rows_read_packed", lambda *args: 8
    )  # a CPU has no kernels
    # The head stays packed, so nothing leaves the card for good: only the loss's peak must fit beside the layers.
    head = gguf_model.lm_head
    dense = head.in_features * head.out_features * 4
    room = 8 + (300 << 20) / dense if fits else 0.1
    ns, state, model, loaded, reserve, dense = _loaded(gguf_model, room, 0.05)
    _decode_for(model, "grpo_trainer")
    assert gguf_model.lm_head is head and type(head) is not nn.Linear
    swapper = _start(ns, model)
    if fits:
        assert swapper is loaded and not state.removed
    else:
        assert len(swapper.indices) > LOAD_SWAPPED


def test_the_head_and_the_real_batch_are_priced_together(gguf_model):
    ns, state, model, loaded, reserve, dense = _loaded(gguf_model, 1, 0.05)
    priced = []

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        flash_attention = None,
    ):
        priced.append(seq_len * batch_size)
        return int(extra_bytes) + max(0, seq_len * batch_size - 2 * 64) * dense // 640

    ns["estimate_training_reserve_bytes"] = estimate
    _decode_for(model, "dpo_trainer")
    state.free -= dense
    # A smaller batch than the load priced is priced as it is.
    assert _start(ns, model, batch_size = 1) is loaded and priced[0] == 64
    # One row more takes a tenth of a head: the step gets room for the three rows it runs.
    swapper = _start(ns, model, batch_size = 3)
    assert (
        3 * 64 in priced
        and len(swapper.indices) > LOAD_SWAPPED
        and state.free >= reserve + dense // 10
    )


def test_a_head_that_never_fits_warns_and_goes_on(gguf_model, capsys):
    ns, state, model, loaded, reserve, dense = _loaded(gguf_model, 0.9, 0.05)
    ns["auto_swap_indices"] = lambda layers, reserve, depth: (list(range(1, 8)), 2**30)
    _decode_for(model, "dpo_trainer")
    state.free -= dense
    assert len(_start(ns, model).indices) == base.N_LAYERS
    assert "1.00 GiB short" in capsys.readouterr().out
