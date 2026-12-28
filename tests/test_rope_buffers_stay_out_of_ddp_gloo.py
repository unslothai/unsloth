# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DDP copies rank 0's buffers by position; transformers 5.0 to 5.15 order the RoPE buffers by set order."""

import ast
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
_FREQUENCIES = {"full_attention": 1.0, "sliding_attention": 2.0}

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")


class _Rope(torch.nn.Module):
    def __init__(self, layer_types):
        super().__init__()
        for kind in layer_types:
            value = torch.full((4,), _FREQUENCIES[kind])
            self.register_buffer(f"{kind}_inv_freq", value, persistent = False)
            self.register_buffer(f"{kind}_original_inv_freq", value.clone(), persistent = False)


class _Model(torch.nn.Module):
    def __init__(
        self,
        layer_types,
        rank = 0,
    ):
        super().__init__()
        self.rotary_emb = _Rope(layer_types)
        self.proj = torch.nn.Linear(4, 4)
        self.register_buffer("running", torch.full((1,), float(rank)))


def _exclude(route):
    if route == "cpu":
        # Importing _cpu_init would switch this process to the CPU backend.
        source = (ROOT / "unsloth" / "_cpu_init.py").read_text(encoding = "utf-8")
        name = "_keep_rope_out_of_cpu_ddp"
        found = [n for n in ast.parse(source).body if getattr(n, "name", None) == name]
        assert source.count(f"    {name}(model)\n") == 2, "after a load and after get_peft_model"
        scope = {}
        exec(compile(ast.Module(found, []), "_cpu_init.py", "exec"), scope)
        return scope[name]
    from unsloth.models.loader_utils import _exclude_rope_inv_freq_from_ddp
    return _exclude_rope_inv_freq_from_ddp


@pytest.mark.parametrize("route", ["gpu", "cpu"])
def test_only_the_rope_frequencies_are_left_out(route):
    model = _Model(_FREQUENCIES)
    model._ddp_params_and_buffers_to_ignore = ["proj.bias"]
    _exclude(route)(model)
    _exclude(route)(model)
    names = [
        f"rotary_emb.{kind}_{name}"
        for kind in _FREQUENCIES
        for name in ("inv_freq", "original_inv_freq")
    ]
    assert model._ddp_params_and_buffers_to_ignore == ["proj.bias", *names]


@pytest.mark.parametrize("route", ["gpu", "cpu"])
def test_every_rank_keeps_the_frequencies_of_its_layer_types(route):
    from tests._rendezvous_port import free_port

    model = _Model(_FREQUENCIES)
    _exclude(route)(model)
    left_out = json.dumps(model._ddp_params_and_buffers_to_ignore)

    env = dict(
        os.environ,
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
        WORLD_SIZE = "2",
        CUDA_VISIBLE_DEVICES = "",
    )
    ranks = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), left_out],
            env = dict(env, RANK = str(rank)),
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        for rank in range(2)
    ]
    outs = [p.communicate(timeout = 300)[0] for p in ranks]
    assert [p.returncode for p in ranks] == [0, 0], "\n".join(outs)[-6000:]


if __name__ == "__main__":
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    dist.init_process_group("gloo")
    model = _Model(sorted(_FREQUENCIES, reverse = rank == 1), rank)
    model._ddp_params_and_buffers_to_ignore = json.loads(sys.argv[1])
    torch.nn.parallel.DistributedDataParallel(model)
    for kind, value in _FREQUENCIES.items():
        for name in ("inv_freq", "original_inv_freq"):
            got = getattr(model.rotary_emb, f"{kind}_{name}")
            assert (got == value).all(), (rank, kind, name, got)
    assert model.running.item() == 0.0, "other buffers still come from rank 0"
    dist.destroy_process_group()
