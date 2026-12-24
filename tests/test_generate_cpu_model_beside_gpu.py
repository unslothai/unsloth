# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() on a model whose weights are on the CPU while the machine has a GPU (device_map = "cpu", or a
load that did not fit): the fused kernels cannot read host memory, so every part must run on the CPU.

One subprocess with a fake GPU loads tiny models on the CPU; any Triton or bitsandbytes CUDA launch raises.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("triton")

TESTS = pathlib.Path(__file__).resolve().parent
ARCHS = ("llama", "qwen2", "qwen3", "gemma", "gemma2", "cohere")
KINDS = ("16bit", "lora") + (
    ("4bit", "4bit_lora") if importlib.util.find_spec("bitsandbytes") is not None else ()
)

SCRIPT = r"""
import json, os, sys, tempfile
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/_shared", os.path.dirname(sys.argv[1])]
result = {}
try:
    import bitsandbytes.functional as bnb_functional
except Exception:
    bnb_functional = None
if bnb_functional is not None:
    class CudaKernel:
        restype = None
        def __call__(self, *args, **kwargs):
            raise RuntimeError("a CUDA kernel of bitsandbytes got a host pointer")
    for name in ("cdequantize_blockwise_fp32", "cdequantize_blockwise_fp16_nf4", "cdequantize_blockwise_bf16_nf4",
                 "cdequantize_blockwise_fp32_nf4", "cgemm_4bit_inference_naive_fp16", "cgemm_4bit_inference_naive_bf16"):
        setattr(bnb_functional.lib, name, CudaKernel())
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import torch
import unsloth
from unsloth import FastLanguageModel
import triton
from fake_gpu import FakeGPU
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

def launch(self, *args, **kwargs):
    raise ValueError("Pointer argument cannot be accessed from Triton (cpu tensor?)")
triton.runtime.jit.JITFunction.run = launch

vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"w{i}": i for i in range(3, 256)}}
prompt = [[1, 5, 9, 33, 7, 21, 44]]
new = dict(max_new_tokens = 6, min_new_tokens = 6, do_sample = False)

def save(arch, folder):
    config = AutoConfig.for_model(
        arch, vocab_size = 256, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256,
        bos_token_id = 1, eos_token_id = 2, pad_token_id = 0,
    )
    torch.manual_seed(3407)
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    words = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = words, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>", pad_token = "<unk>"
    ).save_pretrained(folder)

from unsloth.kernels import utils as kernels
from unsloth.models import gemma2, llama
from unsloth.utils import attention_dispatch

def gpu_attention(*args, **kwargs):
    raise RuntimeError("attention for a GPU got a host tensor")
installed = os.environ.get("FAKE_ATTENTION")
if installed == "flash_attn":
    attention_dispatch.HAS_FLASH_ATTENTION = True
    llama.HAS_FLASH_ATTENTION_SOFTCAPPING = gemma2.HAS_FLASH_ATTENTION_SOFTCAPPING = True
    attention_dispatch.flash_attn_func = attention_dispatch.flash_attn_varlen_func = gpu_attention
elif installed == "xformers":
    attention_dispatch.HAS_XFORMERS = True
    attention_dispatch.xformers_attention = gpu_attention

def run(folder, kind):
    fused = kernels._USE_NF4_KERNELS
    model, _ = FastLanguageModel.from_pretrained(
        folder, max_seq_length = 128, dtype = torch.bfloat16, load_in_4bit = "4bit" in kind, device_map = "cpu"
    )
    quantized = any("4bit" in type(m).__name__ for m in model.modules())
    if "lora" in kind:
        model = FastLanguageModel.get_peft_model(
            model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]
        )
        torch.manual_seed(3407)
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.data.normal_(std = 0.02)
    FastLanguageModel.for_inference(model)
    ids = torch.tensor(prompt)
    assert next(model.parameters()).is_cpu
    out = model.generate(
        input_ids = ids, attention_mask = torch.ones_like(ids), output_logits = True,
        return_dict_in_generate = True, **new
    )
    with torch.no_grad():  # the same positions in one forward: no cache, none of the decode kernels
        full = model(out.sequences[:, :-1].clone(), use_cache = False).logits[0, len(prompt[0]) - 1 :]
    error = (torch.cat(out.logits).float() - full.float()).abs().max().item()
    ids = ids.to("cuda")  # where the notebooks put the inputs
    assert ids.is_cuda
    moved = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), **new)
    pair = torch.tensor(prompt * 2)
    pair = model.generate(input_ids = pair, attention_mask = torch.ones_like(pair), **new)
    return dict(
        fused_kept = kernels._USE_NF4_KERNELS == fused,  # a failed launch turns them off for the process
        pair = pair[0].tolist() == pair[1].tolist() and pair.shape == (2, out.sequences.shape[1]),
        logit_error = error, same = moved.tolist() == out.sequences.tolist(), device = str(moved.device),
        quantized = quantized, spread = full.float().std().item(),
    )

with FakeGPU():
    for arch in sys.argv[3].split(","):
        folder = tempfile.mkdtemp(dir = sys.argv[2])
        save(arch, folder)
        for kind in sys.argv[4].split(","):
            try:
                result[f"{arch}-{kind}"] = run(folder, kind)
            except Exception as error:
                result[f"{arch}-{kind}"] = dict(error = f"{type(error).__name__}: {error}"[:300])
if bnb_functional is not None:
    # Outside FakeGPU: the batched kernel declines any call under a function mode.
    weight = torch.randn(64, 128)
    packed, state = bnb_functional.quantize_4bit(weight, quant_type = "nf4", compress_statistics = True)
    state.dtype = torch.bfloat16
    fused = kernels._USE_NF4_KERNELS
    x = torch.randn(2, 1, 128, dtype = torch.bfloat16)
    rows = kernels._gemv_rows(x, packed, state, None)
    result["rows"] = dict(declined = rows is None, fused_kept = kernels._USE_NF4_KERNELS == fused)
with open(sys.argv[2] + "/result.json", "w") as file:
    json.dump(result, file)
os._exit(0)
"""


def _generate(folder, archs, kinds, **switches):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        TORCHDYNAMO_DISABLE = "1",
        HF_HUB_OFFLINE = "1",
        **switches,
    )
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(TESTS), str(folder), ",".join(archs), ",".join(kinds)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    path = folder / "result.json"
    assert path.is_file(), done.stdout[-1500:] + done.stderr[-3000:]
    return json.loads(path.read_text())


def _check(got, kind):
    assert "error" not in got, got
    assert got["quantized"] == ("4bit" in kind)
    assert got["logit_error"] < 0.1 * got["spread"], got  # bfloat16 rounding
    assert got["fused_kept"]
    assert got["same"] and got["pair"] and got["device"] == "cpu"


@pytest.fixture(scope = "module")
def result(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("cpu_model"), ARCHS, KINDS)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("arch", ARCHS)
def test_generate_runs_on_the_cpu(result, arch, kind):
    _check(result[f"{arch}-{kind}"], kind)


@pytest.mark.skipif("4bit" not in KINDS, reason = "needs bitsandbytes")
@pytest.mark.parametrize(
    "switch",
    [
        {"UNSLOTH_BNB_TRITON": "0"},  # also every GPU before Volta
        {"UNSLOTH_TRITON_GEMV_EAGER": "0"},
        {"UNSLOTH_GEMV_MAX_ROWS": "4"},
        {"UNSLOTH_BNB_GEMM_4BIT": "1"},
    ],
    ids = lambda switch: next(iter(switch)),
)
def test_every_4bit_route_runs_on_the_cpu(tmp_path, switch):
    kinds = ("4bit", "4bit_lora")
    result = _generate(tmp_path, ("llama",), kinds, **switch)
    for kind in kinds:
        _check(result[f"llama-{kind}"], kind)
    assert result["rows"] == dict(declined = True, fused_kept = True)


FSDP_SCRIPT = r"""
import os, sys
from unittest import mock
sys.path[:0] = [sys.argv[2], os.path.dirname(sys.argv[2])]
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from unsloth.models._decode_promote import _runs_on_host

dist.init_process_group("gloo", init_method = "file://" + sys.argv[1], rank = 0, world_size = 1)
model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
assert _runs_on_host(model)
# torch 2.6 gives the mesh an NCCL group when it sees a GPU, and a CPU build has no NCCL.
with mock.patch.object(torch.cuda, "is_available", return_value = False):
    mesh = init_device_mesh("cpu", (1,))
fully_shard(model, mesh = mesh, offload_policy = CPUOffloadPolicy(pin_memory = False))
assert next(model.parameters()).device.type == "cpu"
assert not _runs_on_host(model)
"""


def test_fsdp_shards_kept_on_the_cpu_still_generate_on_the_gpu(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", FSDP_SCRIPT, str(tmp_path / "store"), str(TESTS)],
        env = dict(os.environ, CUDA_VISIBLE_DEVICES = ""),
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("installed", ["flash_attn", "xformers"])
def test_attention_packages_for_the_gpu_are_not_used(tmp_path, installed):
    result = _generate(tmp_path, ARCHS, ("16bit",), FAKE_ATTENTION = installed)
    for arch in ARCHS:
        _check(result[f"{arch}-16bit"], "16bit")
