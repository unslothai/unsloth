# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""packed_expert_loader keeps a compressed-tensors NVFP4 / MXFP8 checkpoint's routed experts packed when the
device_map offloads only an unrelated module (an lm_head on disk / cpu): the stacks match a plain load bitwise.
An offload covering an experts module still leaves the load to transformers (accelerate dispatches it before
the fill could read the shards). CPU only, fp32, tiny Qwen3-MoE."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

pytest.importorskip("transformers.core_model_loading")  # transformers 5 weight converters only
pytest.importorskip("compressed_tensors")

import test_ep_packed_checkpoint_load_gloo as ckpt_load  # noqa: E402
import test_ep_packed_experts_gloo as packed_ep  # noqa: E402

EXPERTS = ["model.layers.0.mlp.experts", "model.layers.1.mlp.experts"]


def _loader():
    _, _, loader = packed_ep._modules()
    if not loader.install_packed_expert_loading():
        pytest.skip("packed expert loading needs transformers 5 and a newer unsloth_zoo")
    return loader


@pytest.mark.parametrize(
    "device_map, offloads",
    [
        ({"model": 0, "lm_head": "cpu"}, False),
        ({"model": "cuda:0", "lm_head": "disk"}, False),
        ({"model.embed_tokens": "cpu", "model.layers": 0, "model.norm": 0, "lm_head": 0}, False),
        ({"": "cpu"}, False),  # nothing dispatched: the fill reads the shards on cpu
        ({"model": "cpu", "lm_head": "disk"}, False),  # cpu is the main device here, not an offload
        ({"model.layers.0": "cpu", "model": 0, "lm_head": 0}, True),
        ({"model.layers.1.mlp.experts": "disk", "model": "cpu"}, True),
        ({"model.layers.0.mlp.experts.gate_up_proj": "cpu", "": 0}, True),
        ({"model": "meta"}, True),
        ({"": "disk"}, True),
        ("auto", False),
        (None, False),
    ],
)
def test_only_an_offloaded_experts_module_counts(device_map, offloads):
    assert _loader()._offloads(device_map, EXPERTS) is offloads


def _load(path, **kwargs):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype = torch.float32, attn_implementation = "eager", **kwargs
    )
    model.config._attn_implementation = "eager"
    return model


def _expert_types(model):
    return {
        type(p).__name__
        for n, p in model.named_parameters()
        if ".experts." in n and n.rpartition(".")[2] in ckpt_load.STACKS
    }


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_an_unrelated_disk_offload_keeps_the_experts_packed(tmp_path, fmt):
    loader = _loader()
    packed_ep._zoo_backend()
    ckpt = str(tmp_path / "ckpt")
    ckpt_load._write_checkpoint(ckpt, fmt)
    want = _load(ckpt)
    kind = "Nvfp4ExpertParam" if fmt == "nvfp4" else "Mxfp8ExpertParam"
    assert _expert_types(want) == {kind}

    fills = [0]
    original = loader.finalize_packed_experts

    def finalize(model):
        n = original(model)
        fills[0] += n
        return n

    loader.finalize_packed_experts = finalize
    try:
        got = _load(
            ckpt,
            device_map = {"model": "cpu", "lm_head": "disk"},
            offload_folder = str(tmp_path / "offload"),
        )
    finally:
        loader.finalize_packed_experts = original
    assert fills[0] == len(EXPERTS)
    assert _expert_types(got) == {kind}
    have, ref = ckpt_load._stacks(got), ckpt_load._stacks(want)
    assert set(have) == set(ref)
    for name in ref:
        for a, b in zip(have[name], ref[name]):
            assert (a is None and b is None) or torch.equal(a, b), name
    ids = torch.arange(12).reshape(1, 12) % 128
    with torch.no_grad():
        torch.testing.assert_close(got(input_ids = ids).logits, want(input_ids = ids).logits)


def test_an_offloaded_experts_module_is_left_to_transformers(tmp_path):
    loader = _loader()
    packed_ep._zoo_backend()
    ckpt = str(tmp_path / "ckpt")
    ckpt_load._write_checkpoint(ckpt, "nvfp4")
    model = _load(
        ckpt,
        device_map = {
            "model.embed_tokens": "cpu",
            "model.layers.0": "disk",
            "model.layers.1": "cpu",
            "model.norm": "cpu",
            "model.rotary_emb": "cpu",
            "lm_head": "cpu",
        },
        offload_folder = str(tmp_path / "offload"),
    )
    assert loader._PLAN_ATTR not in model.__dict__
    assert not any(
        n.startswith(loader._PLACEHOLDER) for m in model.modules() for n in m._parameters
    )
    assert "Nvfp4ExpertParam" not in _expert_types(model)
