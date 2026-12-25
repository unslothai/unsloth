# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""modules_to_save = ["embed_tokens"] keeps the frozen original table in host RAM, in front of all other weights: a
pipeline stage must still find its GPU. The GPU weights are fake tensors, the table is offloaded by the real code."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("peft")


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(16, 8)
        self.config = SimpleNamespace(_name_or_path = "org/model")

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, new):
        self.embed_tokens = new


@pytest.fixture
def stage(tmp_path):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from unsloth.models._utils import offload_input_embeddings

    model = _Model()
    offload_input_embeddings(model, str(tmp_path))
    with FakeTensorMode():
        weight = torch.nn.Parameter(torch.empty(8, 8, device = "cuda:1"))
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].register_parameter("weight", weight)
    assert [p.device.type for p in model.parameters()] == ["cpu", "cuda"]
    return model


def test_a_stage_with_an_offloaded_table_runs_on_its_gpu(stage):
    from unsloth.models.pp_native import PipelineParallel

    device = PipelineParallel.device.fget
    assert device(SimpleNamespace(module = stage)) == torch.device("cuda:1")
    assert device(SimpleNamespace(module = _Model())) == torch.device("cpu")
    assert device(SimpleNamespace(module = _Model().to("meta"))) == torch.device("cpu")
    assert device(SimpleNamespace(module = torch.nn.Identity())) == torch.device("cpu")


def test_the_stages_mesh_is_made_for_the_gpus(stage, monkeypatch):
    import torch.distributed as dist
    from torch.distributed import device_mesh

    from unsloth.models.pp_native import _default_mesh

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(device_mesh, "init_device_mesh", lambda kind, *args, **kwargs: kind)
    assert _default_mesh(stage) == "cuda"
