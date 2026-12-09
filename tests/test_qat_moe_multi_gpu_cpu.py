# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CPU: QAT on 3-D MoE expert stacks under tensor / expert parallel and FSDP2 (one process, gloo world of 1)."""

import os
import types
import weakref

import pytest
import torch

from unsloth.models import _qat_lora_merged_experts as merged
from unsloth.models import fsdp2_save
from unsloth.models import qat_expert_stacks as qes
from unsloth.models import tp_native as tpn


class _Experts(torch.nn.Module):
    def __init__(
        self,
        experts = 4,
        hidden = 8,
    ):
        super().__init__()
        self.num_experts = experts
        self.gate_up_proj = torch.nn.Parameter(torch.randn(experts, hidden, hidden))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states


def _fake_quantize(monkeypatch):
    monkeypatch.setattr(qes, "_quantize_stack", lambda w, q, t: w * 2)


def test_writer_keeps_fake_quantizing_expert_stacks_after_an_fsdp2_torchao_export(monkeypatch):
    _fake_quantize(monkeypatch)
    model = torch.nn.Module()
    model.experts = _Experts()
    qes._install_hooks(model.experts, "gate_up_proj", object(), False)
    with fsdp2_save._module_tree_kept(model):
        assert qes.bake_trainable_expert_stacks(model) == 1
    assert set(model.experts.__dict__[qes._HOOKS]) == {
        "gate_up_proj"
    }  # the other ranks still have theirs


def test_host_master_merged_qat_stacks_stay_replicated_under_ep_and_tp():
    block = torch.nn.Module()
    block.experts = _Experts()
    assert tpn.expert_shard_problem(block, 2) is None  # control: a plain fused stack shards
    # merged QAT-LoRA with its master on the host: no buffer, the master lives in __dict__
    block.experts.__dict__[merged._PLAN] = {"gate_up_proj": object()}
    block.experts.__dict__[merged._MASTER + "gate_up_proj"] = torch.zeros(4, 8, 8)
    assert tpn.expert_shard_problem(block, 2) is not None


def test_refresh_reinstalls_r_after_fsdp2_puts_its_parameter_back(monkeypatch):
    owner = _Experts()
    wrapper = types.SimpleNamespace(merged = False, disable_adapters = False)
    state = merged._MergedStack(owner, "gate_up_proj", wrapper, object(), False)
    calls = []
    monkeypatch.setattr(state, "wanted_key", lambda: ("default", 1))
    monkeypatch.setattr(state, "follow_swap", lambda: False)
    monkeypatch.setattr(
        state,
        "quantized",
        lambda adapter, residual = False: calls.append(adapter) or torch.ones(4, 8, 8),
    )
    assert state.refresh() is True
    assert state.refresh() is False  # unchanged adapter and slot: no work
    # FSDP2 reshard -> unshard: its own parameter (the step-0 R) is back in the slot under the same key
    owner._parameters["gate_up_proj"] = torch.nn.Parameter(
        torch.zeros(4, 8, 8), requires_grad = False
    )
    assert state.refresh() is True and bool((owner.gate_up_proj == 1).all())
    assert len(calls) == 2


@pytest.fixture
def gloo_world():
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "this torch build has no gloo backend (the DTensor case needs a gloo world)"
        )
    if dist.is_initialized():
        yield
        return
    store = dist.HashStore()
    dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_full_finetune_qat_under_tp_quantizes_the_local_experts(monkeypatch, gloo_world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    _fake_quantize(monkeypatch)
    mesh = init_device_mesh("cpu", (1,))
    owner = _Experts()
    full = owner.gate_up_proj.detach().clone()
    owner.gate_up_proj = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]))
    qes._install_hooks(owner, "gate_up_proj", object(), False)
    seen = []

    def forward(hidden_states, top_k_index, top_k_weights):
        shard = types.SimpleNamespace(swaps = [(owner, "gate_up_proj")], frozen = {})
        with tpn._expert_locals(shard):
            seen.append(owner.gate_up_proj)
        return hidden_states

    owner.forward = forward
    owner(torch.zeros(2, 8), None, None)
    (w,) = seen
    assert not tpn._is_dtensor(w) and torch.equal(w, full * 2)
    assert "gate_up_proj" not in owner.__dict__  # nothing left shadowing the parameter


def test_fsdp2_torchao_export_never_writes_the_writers_live_expert_weights(monkeypatch):
    # A replicated (ignored_params) or aliased stack is the writer's own training parameter: the bake must not
    # overwrite it, while the export still reads the baked values.
    _fake_quantize(monkeypatch)
    model = torch.nn.Module()
    model.experts = _Experts()
    live = model.experts.gate_up_proj
    before = live.detach().clone()
    qes._install_hooks(model.experts, "gate_up_proj", object(), False)
    with fsdp2_save._module_tree_kept(model):
        qes.bake_trainable_expert_stacks(model)
        assert torch.equal(model.experts.state_dict()["gate_up_proj"], before * 2)
    assert model.experts.gate_up_proj is live and torch.equal(live, before)


def test_single_process_bake_still_writes_in_place(monkeypatch):
    _fake_quantize(monkeypatch)
    experts = _Experts()
    live = experts.gate_up_proj
    before = live.detach().clone()
    qes._install_hooks(experts, "gate_up_proj", object(), False)
    qes.bake_trainable_expert_stacks(experts)
    assert experts.gate_up_proj is live and torch.equal(live, before * 2)


def test_merged_stack_state_deepcopies():
    import copy

    owner = _Experts()
    state = merged._MergedStack(
        owner, "gate_up_proj", types.SimpleNamespace(merged = False), object(), False
    )
    state.installed = weakref.ref(owner.gate_up_proj)
    assert copy.deepcopy(state).installed is None


def test_writer_export_scope_does_not_reach_a_standalone_bake_on_another_thread(monkeypatch):
    # Another thread's bake must stay in place so its optimizer keeps updating the live parameter.
    import threading

    _fake_quantize(monkeypatch)
    entered, done = threading.Event(), threading.Event()
    errors = []

    def writer():
        try:
            with fsdp2_save._module_tree_kept(torch.nn.Module()):
                entered.set()
                assert done.wait(30)
        except BaseException as e:
            errors.append(e)
            entered.set()

    other = _Experts()
    original = other.gate_up_proj
    optimizer = torch.optim.SGD(other.parameters(), lr = 0.1)
    qes._install_hooks(other, "gate_up_proj", object(), False)
    thread = threading.Thread(target = writer)
    thread.start()
    try:
        assert entered.wait(30)
        assert qes.bake_trainable_expert_stacks(other) == 1
    finally:
        done.set()
        thread.join(30)
    assert not errors
    assert other.gate_up_proj is original  # baked in place, not swapped
    before = other.gate_up_proj.detach().clone()
    other.gate_up_proj.sum().backward()
    optimizer.step()
    assert torch.allclose(other.gate_up_proj.detach(), before - 0.1)


def test_writer_export_scope_bakes_into_copies_on_its_own_thread(monkeypatch):
    _fake_quantize(monkeypatch)
    model = torch.nn.Module()
    model.experts = _Experts()
    original = model.experts.gate_up_proj
    kept = original.detach().clone()
    qes._install_hooks(model.experts, "gate_up_proj", object(), False)
    with fsdp2_save._module_tree_kept(model):
        assert qes.bake_trainable_expert_stacks(model) == 1
        assert model.experts._parameters["gate_up_proj"] is not original
        assert torch.equal(model.experts._parameters["gate_up_proj"], kept * 2)
    assert model.experts.gate_up_proj is original and torch.equal(original, kept)


def test_torchao_export_estimate_counts_baked_expert_copies_in_full(monkeypatch, gloo_world):
    # Baked expert stacks count twice in full, the rest 1.5x.
    import contextlib
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    _fake_quantize(monkeypatch)
    mesh = init_device_mesh("cpu", (1,))
    model = torch.nn.Module()
    model.experts = _Experts()
    model.experts.gate_up_proj = torch.nn.Parameter(
        distribute_tensor(model.experts.gate_up_proj.detach(), mesh, [Shard(0)])
    )
    model.proj = torch.nn.Linear(8, 8, bias = False)
    model.proj.weight = torch.nn.Parameter(
        distribute_tensor(model.proj.weight.detach(), mesh, [Shard(0)])
    )
    qes._install_hooks(model.experts, "gate_up_proj", object(), False)
    expert_bytes = 4 * 8 * 8 * 4
    linear_bytes = 8 * 8 * 4

    seen = []

    @contextlib.contextmanager
    def gathered(model, **kwargs):
        yield True

    monkeypatch.setattr(fsdp2_save, "_dist", lambda: None)
    monkeypatch.setattr(fsdp2_save, "mesh_writer_rank", lambda model: 0)
    monkeypatch.setattr(fsdp2_save, "fsdp2_gathered", gathered)
    monkeypatch.setattr(
        fsdp2_save, "_host_ram_refusal", lambda method, need, what = None: seen.append(need)
    )
    fsdp2_save.fsdp2_export_on_writer(
        model,
        lambda: "exported",
        "save_pretrained_torchao",
        offload_to_cpu = True,
        offload_4bit = True,
        converts_in_place = True,
    )
    # Plus the bake's workspace for the largest stack (fsdp2_save._QAT_BAKE_WORKSPACE).
    workspace = fsdp2_save._QAT_BAKE_WORKSPACE * expert_bytes
    assert seen == [2 * expert_bytes + linear_bytes + linear_bytes // 2 + workspace]


def test_torchao_convert_device_is_per_thread():
    import threading

    from unsloth.models import _utils, fsdp2_save

    seen = []
    with fsdp2_save._torchao_convert_device(torch.device("meta")):
        worker = threading.Thread(target = lambda: seen.append(bool(_utils._TORCHAO_CONVERT_DEVICE)))
        worker.start()
        worker.join()
        assert _utils._TORCHAO_CONVERT_DEVICE[-1] == torch.device("meta")
    assert seen == [False] and not _utils._TORCHAO_CONVERT_DEVICE


def test_writer_estimate_counts_replicated_stacks_and_bake_workspace():
    from unsloth.models import fsdp2_save
    from unsloth.models.qat_expert_stacks import _HOOKS

    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.w = torch.nn.Parameter(torch.zeros(4, 16, 32, dtype = torch.bfloat16))
    model.experts.__dict__[_HOOKS] = {"w": (None, False)}
    stack = 4 * 16 * 32 * 2
    # A plain (replicated, e.g. FSDP2 ignored_params) stack is not gathered, yet the bake copies it in full.
    assert fsdp2_save._qat_bake_extra_bytes(model) == stack + fsdp2_save._QAT_BAKE_WORKSPACE * stack
    NVFP4FakeQuantizeConfig = type("NVFP4FakeQuantizeConfig", (), {})
    model.experts.__dict__[_HOOKS] = {"w": (NVFP4FakeQuantizeConfig(), False)}
    assert (
        fsdp2_save._qat_bake_extra_bytes(model)
        == stack + fsdp2_save._QAT_BAKE_WORKSPACE_FP4 * stack
    )
    # Host RAM check: a CPU-resident replicated stack bakes on the host; nothing does without CPU offload.
    assert (
        fsdp2_save._qat_bake_extra_bytes(model, host_offload = True)
        == stack + fsdp2_save._QAT_BAKE_WORKSPACE_FP4 * stack
    )
    model.experts.w = torch.nn.Parameter(
        torch.zeros(4, 16, 32, dtype = torch.bfloat16, device = "meta")
    )
    assert fsdp2_save._qat_bake_extra_bytes(model, host_offload = True) == 0
    assert fsdp2_save._qat_bake_extra_bytes(model, host_offload = False) == 0
