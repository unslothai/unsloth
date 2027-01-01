# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism on models as Unsloth's graphics card loader gives them: patched and compiled,
which the CPU loader and a model made from its config are not."""

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
if sys.platform == "win32" or not torch.distributed.is_available():
    pytest.skip("needs torch.distributed and gloo", allow_module_level = True)

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS))

from tests import pp_gloo_train as shared  # noqa: E402

LOADER = os.path.join(TESTS, "_gpu_loader_on_cpu.py")

CHECK = r"""
import json, sys
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastModel, context_parallel as cp
from unsloth.parallel_capabilities import check_layout
from unsloth.parallel_env import ParallelLayout
for family, path in json.loads(sys.argv[1]).items():
    for load in range(2):  # every load patches again
        model, _ = FastModel.from_pretrained(path, load_in_4bit = False, max_seq_length = 64, dtype = torch.float32)
        attention = cp._attention_modules(model)[0]
        layout = ParallelLayout(1, 1, 2, False, cp = 2, cp_backend = "ulysses")
        try:
            check_layout(layout, model = model, cells = False)
            cp._check_cp_model(model, 2, "ulysses")
            answer = "accepted" if attention.config._attn_implementation in ("sdpa", "eager") else "flex"
        except Exception as error:
            answer = f"{type(error).__name__}: {error}"
        print("RESULT", json.dumps([family, load, type(attention).__module__, answer]), flush = True)
"""


def _gpt_oss(path):
    from transformers import GptOssConfig, GptOssForCausalLM

    shared.checkpoint("llama", path)  # its tokenizer
    config = GptOssConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
        layer_types = ["sliding_attention", "full_attention"],
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
    )
    os.unlink(os.path.join(path, "model.safetensors"))
    GptOssForCausalLM(config).save_pretrained(path)


@pytest.mark.parametrize("float32", ["0", "1"])
def test_every_replaced_attention_is_accepted_after_the_loader(tmp_path, float32):
    paths = {}
    families = ["gemma3_text", "gemma3", "gemma2", "gpt_oss", "qwen3", "qwen3_vl", "llama"]
    if int(transformers.__version__.split(".")[0]) >= 5:
        families.append("qwen3_moe")  # refused with transformers 4, which has one module per expert
    for family in families:
        paths[family] = str(tmp_path / family)
        _gpt_oss(paths[family]) if family == "gpt_oss" else shared.checkpoint(family, paths[family])
    script = tmp_path / "check.py"
    script.write_text(CHECK, encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_FORCE_FLOAT32 = float32,
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
        PYTHONPATH = os.pathsep.join([shared.REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
    )
    run = subprocess.run(
        [sys.executable, LOADER, str(script), json.dumps(paths)],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    rows = [json.loads(x[7:]) for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert len(rows) == 2 * len(paths), run.stdout[-2000:] + run.stderr[-5000:]
    assert any(module.startswith("unsloth_compiled_module_") for _, _, module, _ in rows)
    assert not [row for row in rows if row[3] != "accepted"]


def _start(script, args, env, folder, log):
    with open(log, "w") as out:
        return subprocess.Popen(
            [sys.executable, LOADER, script, *args],
            env = env,
            cwd = folder,
            stdout = out,
            stderr = subprocess.STDOUT,
        )


@pytest.mark.parametrize(
    "family, packing",
    [
        ("gemma3_text", False),
        ("gemma3_text", True),
        ("gemma3", False),
        ("gemma4", False),
        ("gemma4", True),
        ("gpt_oss", False),
        ("qwen3_vl", False),
        ("qwen3_5", False),
    ],
)
def test_a_loaded_model_trains_as_one_process(tmp_path, family, packing):
    if family in ("gemma4", "qwen3_5"):
        pytest.importorskip(f"transformers.models.{family}")
    path = str(tmp_path / "model")
    _gpt_oss(path) if family == "gpt_oss" else shared.checkpoint(family, path)
    more = dict(
        trainer = "sft",
        start = _start,
        args = dict(
            {"packing": True, "max_length": 32} if packing else {},
            router_aux_loss_coef = 0.0,  # context parallelism asks for that on a mixture of experts
        ),
    )
    # The loader takes flex attention here, which has no backward on a CPU; the two ranks leave it by themselves.
    plain = {"attn_implementation": "eager" if family == "gpt_oss" else "sdpa"}
    [one] = shared.train(str(tmp_path), "one", path, load = plain, **more)
    two = shared.train(str(tmp_path), "two", path, "cp=2", 2, load = {"device_map": "cpu"}, **more)
    print(
        "LOSSES", one["loss"], [rank["loss"] for rank in two], [rank["exchanges"] for rank in two]
    )
    for rank in two:
        assert rank["exchanges"] > 0
        assert rank["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        for step, want in one["grads"].items():
            shared.close(rank["grads"][step], want, 1e-3, f"gradients of step {step}")
