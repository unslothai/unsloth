# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Sparse attention indexers (GLM-5, DeepSeek V3.2 / V4, MiniMax-M3, Qwen4) pick tokens with an integer top-k and get
no gradient. DDP without unused-parameter search waits for one, so two or more GPUs stopped on step 2."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")
torch = pytest.importorskip("torch")

DIST_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


@pytest.mark.skipif(
    sys.platform == "win32", reason = "torchrun needs libuv, absent from Windows wheels"
)
@pytest.mark.parametrize("mode", ["full", "lora"])
def test_two_ranks_train_past_step_2(tmp_path, mode):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if k not in DIST_ENV}
    env.update(CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", TMPDIR = str(tmp_path))
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2"]
    command += ["--master_addr", "127.0.0.1", "--master_port", str(free_port())]
    command += [
        str(Path(__file__).with_name("_ddp_token_selectors_worker.py")),
        mode,
        str(tmp_path),
    ]
    # Its own process group: a rank left waiting for its peer must not outlive the test.
    child = subprocess.Popen(
        command,
        env = env,
        text = True,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        start_new_session = True,
    )
    try:
        out, _ = child.communicate(timeout = 240)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
    assert child.returncode == 0 and out.count("RANK_OK") == 2, out[-4000:]


class _Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8)
        self.index_qk_proj = torch.nn.Linear(8, 8)


@pytest.mark.parametrize(
    "targets, on_indexer",
    [
        (["q_proj", "v_proj"], set()),
        (r".*\.(q_proj|v_proj)", set()),
        (["v_proj", "index_qk_proj"], {"index_qk_proj"}),
    ],
    ids = ["list", "regex", "named on purpose"],
)
def test_fast_model_explicit_targets_skip_the_indexer(monkeypatch, targets, on_indexer):
    """With every finetune_* flag on, FastModel gives an explicit list or regex to PEFT as it is."""
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo import peft_utils

    if not hasattr(peft_utils, "exclude_token_selectors"):
        pytest.skip("unsloth_zoo without exclude_token_selectors")
    # Not under test here: the CPU cache clean and the trainer patching after PEFT wraps the model.
    monkeypatch.setattr(vision, "clean_gpu_cache", lambda: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 32,
            hidden_size = 8,
            intermediate_size = 8,
            num_hidden_layers = 1,
            num_attention_heads = 1,
        )
    )
    model.model.layers[0].self_attn.indexer = _Indexer()
    model.max_seq_length = 32
    model = vision.FastBaseModel.get_peft_model(
        model, r = 4, target_modules = targets, use_gradient_checkpointing = False
    )
    wrapped = {n.split(".lora_A.")[0] for n, _ in model.named_parameters() if ".lora_A." in n}
    assert {n.rsplit(".", 1)[1] for n in wrapped if ".indexer." in n} == on_indexer, wrapped
    assert any(n.endswith("self_attn.v_proj") for n in wrapped), wrapped
