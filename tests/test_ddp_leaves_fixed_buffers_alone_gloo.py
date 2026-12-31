# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DDP copies every buffer from rank 0 at each step: packed weights kept as buffers never change."""

import importlib.util
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER = "_unsloth_qat_master_"


def _has(*names):
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    return pytest.mark.skipif(bool(missing), reason = f"requires {missing}")


class _Model(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.register_buffer("running_mean", torch.zeros(1))


def _gguf_linear():
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    blocks = torch.zeros(4, 68, dtype = torch.uint8)  # Q8_0: 34 bytes hold 32 weights
    layer = UnslothGGUFLinear.from_packed(blocks, 8, 64, 4, input_permutation = torch.arange(64))
    return layer, {"input_permutation", "input_inverse"}


def _compressed_tensors_embedding():
    from unsloth.import_fixes import _ct_prepare_packed_embeddings

    embedding = torch.nn.Embedding(16, 64)
    del embedding.weight
    names = {"weight_packed", "weight_scale"}
    for name in names:
        embedding.register_parameter(name, torch.nn.Parameter(torch.zeros(16, 32)))
    _ct_prepare_packed_embeddings(embedding, {embedding: names})
    return embedding, names


@pytest.mark.parametrize("make", [_gguf_linear, _compressed_tensors_embedding])
def test_packed_weights_in_buffers_are_left_out(make):
    from unsloth.models.loader_utils import _exclude_rope_inv_freq_from_ddp

    layer, names = make()
    assert names <= {name for name, _ in layer.named_buffers()}
    model = _exclude_rope_inv_freq_from_ddp(_Model(layer))
    ignored = set(model._ddp_params_and_buffers_to_ignore)
    assert {f"layer.{name}" for name in names} <= ignored
    assert "running_mean" not in ignored  # this one changes


@_has("torchao", "peft", "transformers")
@pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")
@pytest.mark.parametrize("places", ["device,device", "device,host", "host,device"])
def test_expert_masters_are_not_sent_and_the_ranks_agree(places):
    """Each rank decides from its own free memory where its unrounded expert weights are."""
    from tests._rendezvous_port import free_port

    env = dict(
        os.environ,
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
        WORLD_SIZE = "2",
        LOCAL_WORLD_SIZE = "2",
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]),
    )
    ranks = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), place],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)),
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        for rank, place in enumerate(places.split(","))
    ]
    try:
        outs = [p.communicate(timeout = 280)[0] for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    assert [p.returncode for p in ranks] == [0, 0], "\n".join(outs)[-6000:]


def _train_with(place):
    import datetime

    import torch.distributed as dist

    from tests.test_qat_lora_merged_expert_master_placement import _merged_model
    from unsloth.models.loader_utils import _exclude_rope_inv_freq_from_ddp

    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        from tests._roomy_host import pin_roomy_host
        pin_roomy_host(patch)
        model = _exclude_rope_inv_freq_from_ddp(_merged_model(patch, place))
    masters = {b.data_ptr() for n, b in model.named_buffers() if MASTER in n}
    assert len(masters) == (2 if place == "device" else 0)
    dist.init_process_group("gloo", timeout = datetime.timedelta(seconds = 60))
    sent, plain = [], dist._broadcast_coalesced

    def counted(group, tensors, *args, **kwargs):
        sent.extend(t for t in tensors if t.data_ptr() in masters)
        return plain(group, tensors, *args, **kwargs)

    dist._broadcast_coalesced = counted
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    ids = torch.arange(16).view(2, 8) + 16 * dist.get_rank()
    for _ in range(2):
        ddp(input_ids = ids, labels = ids).loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
    both = [torch.empty_like(grads) for _ in range(2)]
    dist.all_gather(both, grads)
    assert torch.equal(*both) and grads.abs().max() > 0
    assert not sent
    dist.barrier()
    os._exit(0)  # gloo's teardown can hang


if __name__ == "__main__":
    import _zoo_aggressive_cuda_spoof as spoof
    spoof.apply()  # `import unsloth` wants a GPU
    _train_with(sys.argv[1])
