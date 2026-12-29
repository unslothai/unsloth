# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DDP copies rank 0's buffers by position; transformers 5.0 to 5.15 order the RoPE buffers by set order."""

import ast
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
_FREQUENCIES = {"full_attention": 1.0, "sliding_attention": 2.0}
_NAMES = [f"{kind}_{name}" for kind in _FREQUENCIES for name in ("inv_freq", "original_inv_freq")]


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

    def forward(self, x):
        return self.proj(x) + self.rotary_emb.sliding_attention_inv_freq


class _Renamed(torch.nn.Module):
    """As PeftModel: the modules get a prefix and unknown attributes come from the wrapped model."""

    def __init__(self, model):
        super().__init__()
        self.base_model = model

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base_model"), name)

    def forward(self, x):
        return self.base_model(x)


def _exclude(route):
    """By source: importing unsloth needs a GPU and unsloth_zoo."""
    scope = {"_frozen_tensor_subclass_names_for_ddp": lambda model: []}
    for path, name in (
        ("_rope_buffers.py", "keep_rope_out_of_ddp"),
        ("models/loader_utils.py", "_exclude_rope_inv_freq_from_ddp"),
    ):
        tree = ast.parse((ROOT / "unsloth" / path).read_text(encoding = "utf-8"))
        found = [n for n in tree.body if getattr(n, "name", None) == name]
        exec(compile(ast.Module(found, []), path, "exec"), scope)
    return scope["keep_rope_out_of_ddp" if route == "cpu" else "_exclude_rope_inv_freq_from_ddp"]


@pytest.mark.parametrize("route", ["gpu", "cpu"])
@pytest.mark.parametrize("reverse", [False, True])
def test_only_the_rope_frequencies_are_left_out_in_a_fixed_order(route, reverse):
    model = _Model(sorted(_FREQUENCIES, reverse = reverse))
    model._ddp_params_and_buffers_to_ignore = ["proj.bias"]
    for _ in range(2):
        assert _exclude(route)(model) is model
        assert set(model._ddp_params_and_buffers_to_ignore) == {
            "proj.bias",
            *(f"rotary_emb.{name}" for name in _NAMES),
        }
        assert len(model._ddp_params_and_buffers_to_ignore) == 1 + len(_NAMES)
        # The order FSDP1 broadcasts in.
        assert [n for n, _ in model.rotary_emb.named_buffers()] == _NAMES
    for kind, value in _FREQUENCIES.items():
        assert (getattr(model.rotary_emb, f"{kind}_inv_freq") == value).all()
    assert not model.rotary_emb.state_dict()


@pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")
@pytest.mark.parametrize("wrap", ["plain", "renamed"])
def test_every_rank_keeps_the_frequencies_of_its_layer_types(wrap):
    from tests._rendezvous_port import free_port

    env = dict(
        os.environ,
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
        WORLD_SIZE = "2",
        CUDA_VISIBLE_DEVICES = "",
    )
    ranks = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), wrap],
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
    model = _exclude("cpu")(_Model(sorted(_FREQUENCIES, reverse = rank == 1), rank))
    ddp = torch.nn.parallel.DistributedDataParallel(
        _Renamed(model) if sys.argv[1] == "renamed" else model
    )
    for _ in range(2):  # DDP copies buffers when it wraps the model and again before each forward
        ddp(torch.ones(2, 4)).sum().backward()
        for kind, value in _FREQUENCIES.items():
            for name in ("inv_freq", "original_inv_freq"):
                got = getattr(model.rotary_emb, f"{kind}_{name}")
                assert (got == value).all(), (rank, kind, name, got)
        assert model.running.item() == 0.0, "other buffers still come from rank 0"
    dist.destroy_process_group()
