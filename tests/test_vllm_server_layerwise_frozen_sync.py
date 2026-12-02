# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL >= 1.11 serves with vLLM's own server, which applies a weight update through its layerwise
reload: start_weight_update, the tensors, then finish_weight_update rebuilds every module it got a
tensor for from an empty buffer. A fused module (qkv_proj, gate_up_proj) that receives only some of
its shards keeps garbage in the others. With a q_proj / v_proj LoRA the frozen k_proj must therefore
be sent on every sync, or k turns to garbage on the server from the second sync on."""

import textwrap
import types
from contextlib import contextmanager, nullcontext

import pytest
import torch

from tests.test_grpo_move_model_to_vllm_sync import _TRL_SOURCE, _trainer
from tests.test_vllm_sync_skips_frozen_weights import (
    _Engine,
    _step,
    _tiny_llama_lora,
)

_FUSED = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))


def _fused_group(name):
    for group in _FUSED:
        for shard in group:
            if f".{shard}." in name:
                return name.replace(f".{shard}.", ".{}."), group
    return None, None


class _LayerwiseServer(_Engine):
    """Fake TRL >= 1.11 VLLMClient: a fused module updated with only some shards gets NaN (vLLM:
    torch.empty_like) in the rest; one that receives nothing keeps its old weights."""

    def __init__(self):
        super().__init__()
        self._updating_weights = False
        self.session = None
        self.partial = []

    @contextmanager
    def weight_update(self):
        self._start_weight_update()
        self._updating_weights = True
        try:
            yield
        finally:
            self._updating_weights = False
            self._finish_weight_update()

    def _start_weight_update(self):
        self.session = set()

    def _finish_weight_update(self):
        seen = {}
        for name in self.session:
            template, group = _fused_group(name)
            if template is not None:
                seen.setdefault((template, group), set()).add(name)
        for (template, group), got in seen.items():
            for shard in group:
                name = template.format(shard)
                if name not in got:
                    self.partial.append(name)
                    self.state[name] = torch.full_like(self.state[name], float("nan"))
        self.session = None

    def update_named_param(self, name, data):
        started = not self._updating_weights
        if started:
            self._start_weight_update()
        super().update_named_param(name, data)
        self.session.add(name)
        if started:
            self._finish_weight_update()


def _online_dpo_method():
    from unsloth.models.rl_replacements import online_dpo_trainer__move_model_to_vllm

    source = online_dpo_trainer__move_model_to_vllm("_move_model_to_vllm", _TRL_SOURCE)
    assert "weight_update()" in source
    namespace = {
        "nullcontext": nullcontext,
        "is_peft_model": lambda model: hasattr(model, "merge_adapter"),
    }
    exec(textwrap.dedent(source), namespace)
    return namespace["_move_model_to_vllm"]


def _server_trainer(model, client):
    trainer, _ = _trainer("server")
    trainer.model = model
    trainer.vllm_client = client
    return trainer


def _expected(model):
    """Every weight the server should hold: one full sync into a plain receiver."""
    import os

    receiver = _Engine()
    trainer = _server_trainer(model, receiver)
    os.environ["UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS"] = "1"
    try:
        _online_dpo_method()(trainer)
    finally:
        del os.environ["UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS"]
    return receiver.state


@pytest.mark.parametrize("target_modules", [("q_proj", "v_proj"), ("q_proj", "v_proj", "up_proj")])
def test_layerwise_server_keeps_fused_frozen_shard(target_modules):
    model = _tiny_llama_lora(target_modules)
    server = _LayerwiseServer()
    trainer = _server_trainer(model, server)
    method = _online_dpo_method()
    for _ in range(3):
        _step(model)
        method(trainer)
        assert server.partial == []
        want = _expected(model)
        assert sorted(server.state) == sorted(want)
        for name in want:
            assert torch.equal(server.state[name], want[name]), name


def test_layerwise_server_sends_every_tensor_each_sync():
    model = _tiny_llama_lora()
    server = _LayerwiseServer()
    trainer = _server_trainer(model, server)
    method = _online_dpo_method()
    method(trainer)
    full = len(server.loaded)
    _step(model)
    method(trainer)
    assert len(server.loaded) == 2 * full
    assert getattr(trainer, "_unsloth_vllm_frozen_sync", {"skipped": 0})["skipped"] == 0


def test_legacy_server_still_skips_frozen_weights():
    # TRL < 1.11 runs its own vllm-serve, whose update_named_param is a plain load_weights: a
    # missing shard keeps its old value there, so sending frozen weights once stays correct.
    model = _tiny_llama_lora()
    server = _Engine()
    trainer = _server_trainer(model, server)
    method = _online_dpo_method()
    method(trainer)
    full = len(server.loaded)
    _step(model)
    method(trainer)
    assert len(server.loaded) - full == 4
    assert trainer._unsloth_vllm_frozen_sync["skipped"] > 0
