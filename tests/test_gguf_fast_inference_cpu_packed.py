# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two GGUF requests that used to fail or be dropped silently.

1. `fast_inference = True` with `gguf_file`: vLLM is handed only the repo or folder name (`load_vllm` has no
   `gguf_file` argument), so it loaded the safetensors beside the GGUF or failed on a GGUF-only repo, and the
   training model shared those weights instead of the GGUF's.
2. `gguf_packed` on the CPU backend: the keyword reached transformers' model constructor and failed there with
   `__init__() got an unexpected keyword argument 'gguf_packed'` (also for `gguf_packed = False`) after the GGUF
   was read. `gguf_packed = True` now loads packed on CPU and trains like the dense load.
"""

import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _gguf_load():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_gguf_load_g153", ROOT / "unsloth" / "_gguf_load.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- 1. fast_inference with a GGUF


@pytest.mark.parametrize(
    "model_name, gguf_file",
    [
        pytest.param("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf", id = "gguf-repo"),
        pytest.param("unsloth/Qwen3-0.6B", "Qwen3-0.6B-Q4_K_M.gguf", id = "safetensors-repo"),
        pytest.param("/models/Qwen3-0.6B-Q4_K_M.GGUF", None, id = "local-gguf-path"),
    ],
)
def test_fast_inference_refuses_a_gguf(model_name, gguf_file):
    module = _gguf_load()
    with pytest.raises(NotImplementedError) as error:
        module.refuse_gguf_fast_inference(model_name, gguf_file, True)
    message = str(error.value)
    assert "fast_inference" in message and "vLLM" in message
    assert (repr(gguf_file) if gguf_file else repr(model_name)) in message
    assert "save_pretrained_merged" in message and "gguf_packed = True" in message


def test_fast_inference_without_gguf_and_gguf_without_fast_inference_pass():
    module = _gguf_load()
    module.refuse_gguf_fast_inference("unsloth/Qwen3-0.6B", None, True)
    module.refuse_gguf_fast_inference("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf", False)
    module.refuse_gguf_fast_inference("/models/x.gguf", None, False)


def test_both_gpu_loaders_refuse_before_vllm():
    loader = (ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
    call = 'refuse_gguf_fast_inference(model_name, kwargs.get("gguf_file"), fast_inference)'
    assert loader.count(call) == 2  # FastLanguageModel, FastModel
    first, second = loader.index(call), loader.rindex(call)
    # Each before its loader's vLLM setup, and after the gguf_packed check (which names its own refusals).
    assert (
        loader.index("check_gguf_packed_request(\n", 0)
        < first
        < loader.index("fast_inference_setup(model_name")
    )
    assert loader.rindex("check_gguf_packed_request(\n") < second
    assert second > loader.index("def from_pretrained(", first)


# ---------------------------------------------------------------- 2. gguf_packed on the CPU backend


_CPU_PROBE = r"""
import json, os, sys
if os.environ.get("PROBE_NO_TRITON") == "1":
    sys.modules["triton"] = None  # a CPU install without Triton (macOS has no Triton wheels)
import torch
mps = os.environ.get("PROBE_MPS") == "1"
if mps:
    # A Mac under UNSLOTH_FORCE_GPU_PATH=1: torch reports mps, unsloth_zoo picks the CPU backend.
    real = torch.accelerator.is_available, torch.accelerator.current_accelerator
    torch.accelerator.is_available = lambda: True
    torch.accelerator.current_accelerator = lambda *a, **k: torch.device("mps")
import unsloth
from unsloth import FastLanguageModel
out = {"device_type": unsloth.DEVICE_TYPE, "device_error": None}
if mps:
    # The GGUF path imports unsloth.device_type (cached), which used to raise "does not currently work on mps".
    # Resolve it under the fake mps, then hand torch back: no real device stands behind it here.
    try:
        import unsloth.device_type
    except Exception as e:
        out["device_error"] = f"{type(e).__name__}: {e}"
    finally:
        torch.accelerator.is_available, torch.accelerator.current_accelerator = real
ids = torch.randint(0, 512, (2, 32), generator = torch.Generator().manual_seed(0))
for packed in (True, False):
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            sys.argv[1], gguf_file = "tiny.gguf", max_seq_length = 64, load_in_4bit = False, gguf_packed = packed,
            dtype = torch.float32,
        )
        q = model.model.layers[0].self_attn.q_proj
        row = {"error": None, "inv_freq": model.model.rotary_emb.inv_freq.tolist(), "q_proj": type(q).__name__, "q_dtype": str(next(q.parameters()).dtype)}
        model = FastLanguageModel.get_peft_model(
            model, r = 8, lora_alpha = 16, random_state = 0,
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
        model.train()
        losses = []
        for _ in range(3):
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        row["losses"] = losses
        row["packed_after"] = sum(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules())
        if packed:
            # save_method = "lora": the adapter as a llama.cpp LoRA GGUF (the converter itself is stubbed out).
            import unsloth_zoo.llama_cpp
            calls = []
            try:
                import unsloth.save
                unsloth.save._unsloth_save_lora_gguf = lambda m, t, d, outtype, token = None: calls.append(outtype) or d
            except ImportError:
                pass
            def merged_path(*a, **k):
                raise RuntimeError("merged export")
            unsloth_zoo.llama_cpp.install_llama_cpp = merged_path
            try:
                model.save_pretrained_gguf(os.path.join(sys.argv[2], "lora"), tokenizer, save_method = "lora")
            except Exception as e:
                calls.append(f"{type(e).__name__}: {e}")
            row["lora_gguf"] = calls
            # A merged save writes dequantized weights, not the raw GGUF blocks.
            from safetensors.torch import load_file
            model.save_pretrained_merged(os.path.join(sys.argv[2], "merged"), tokenizer, save_method = "merged_16bit")
            merged = {}
            for name in os.listdir(os.path.join(sys.argv[2], "merged")):
                if name.endswith(".safetensors"):
                    merged.update(load_file(os.path.join(sys.argv[2], "merged", name)))
            row["merged_keys"] = sorted(k for k in merged if "layers.0.self_attn" in k)
        out[str(packed)] = row
    except Exception as e:
        out[str(packed)] = {"error": f"{type(e).__name__}: {e}"}
print("PROBE " + json.dumps(out))
"""


def _write_word_tokenizer(folder, vocab):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)}, unk_token = "t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps(
            {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "t1", "pad_token": "t2"}
        )
    )


@pytest.mark.parametrize(
    "triton, mps",
    [(True, False), (False, False), (False, True)],
    ids = ["triton", "no-triton", "macos-mps-no-triton"],
)
def test_cpu_backend_trains_gguf_packed_and_drops_false(tmp_path, triton, mps):
    """`gguf_packed = True` on the CPU backend keeps the quantized Linears packed (decoded by the pure torch
    reference) and trains LoRA on them like the dense load of the same file; it used to be refused. Without Triton
    (macOS) `unsloth.models` cannot import, so the packed module loads without its package __init__. On a Mac
    with only UNSLOTH_FORCE_GPU_PATH=1 torch reports mps; the CPU backend is selected and must stay selected when
    the packed module loads, instead of unsloth.device_type raising "does not currently work on mps"."""
    if mps and not hasattr(__import__("torch"), "accelerator"):
        pytest.skip(reason = "the mps spoof patches torch.accelerator, added in torch 2.6")
    pytest.importorskip("gguf")
    pytest.importorskip("tokenizers")
    import torch
    from tests.test_gguf_packed_lora import _HEAD_DIM, _VOCAB, _write_llama_gguf, gp

    folder = tmp_path / "repo"
    folder.mkdir()
    # Llama 3.1+ GGUFs keep their RoPE scaling only in rope_freqs.weight.
    base = 1.0 / 10000.0 ** (torch.arange(0, _HEAD_DIM, 2).float() / _HEAD_DIM)
    factors = gp._llama3_rope_factors(base, 8.0)
    _write_llama_gguf(
        folder / "tiny.gguf", rope_freqs = factors.numpy()
    )  # Q4_K / Q8_0 / Q6_K / IQ4_XS / Q5_0 / Q4_0 / Q5_K projections
    _write_word_tokenizer(folder, _VOCAB)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_CPU")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "0" if mps else "1",
            "UNSLOTH_CPU_THREADS": "2",
            "PROBE_NO_TRITON": "0" if triton else "1",
            "PROBE_MPS": "1" if mps else "0",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE, str(folder), str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    if probe is None:
        if "No module named 'unsloth_zoo.cpu" in out.stderr:
            pytest.skip("installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    if probe["device_type"] != "cpu":
        assert not mps, probe  # mps without MLX must reach the CPU backend
        pytest.skip(f"this host does not select the CPU backend ({probe['device_type']})")
    assert probe["device_error"] is None, probe
    packed, dense = probe["True"], probe["False"]
    assert dense["error"] is None and dense["q_proj"] == "Linear", probe
    if packed["error"] is not None and "transformers >=" in packed["error"]:
        pytest.skip(
            packed["error"]
        )  # packed GGUF loading needs a newer transformers on every backend
    if (
        packed["error"] is not None
        and "replaces the packed GGUF quantization config" in packed["error"]
    ):
        pytest.skip("the installed unsloth_zoo predates keeping a caller's GgufConfig on CPU")
    assert packed["error"] is None, probe
    assert packed["q_proj"] == "UnslothGGUFLinear" and packed["q_dtype"] == "torch.uint8", probe
    # 7 projections x 2 layers stay packed through training.
    assert packed["packed_after"] == 14, probe
    for row in (packed, dense):
        torch.testing.assert_close(torch.tensor(row["inv_freq"]), base / factors)
    assert packed["losses"] == pytest.approx(dense["losses"], rel = 1e-4), probe
    assert packed["losses"][-1] < packed["losses"][0], probe
    # An adapter export dequantizes nothing, so it also runs without Triton (it used to be refused there).
    assert packed["lora_gguf"] == ["f16"], probe
    from unsloth_zoo.cpu import loader as zoo_loader

    if "weight_packed" in inspect.getsource(zoo_loader._stream_merge_source):
        assert packed["merged_keys"] == sorted(
            f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"
        ), probe


_DEEPCOPY_PROBE = r"""
import copy, json, types
import torch
from unsloth import _cpu_init
model = torch.nn.Linear(1, 1, bias = False)
with torch.no_grad():
    model.weight.fill_(1.0)
model.save_pretrained_gguf = types.MethodType(
    lambda self, d, t = None, quantization_method = "q8_0", **k: self.weight.item(), model
)
_cpu_init._attach_cpu_lora_gguf(model)
clone = copy.deepcopy(model)
with torch.no_grad():
    clone.weight.fill_(2.0)
print("PROBE " + json.dumps([model.save_pretrained_gguf("out"), clone.save_pretrained_gguf("out")]))
"""


def test_cpu_merged_gguf_export_follows_deepcopy():
    """The CPU save_pretrained_gguf wrapper delegates merged exports to the instance it is called on, so a deepcopy
    with changed weights exports its own weights, not the original's.

    In a subprocess: importing unsloth._cpu_init installs the CPU backend for the whole process (its own
    unsloth.trainer module among it), which in this worker would replace the real unsloth.trainer for every
    later test."""
    pytest.importorskip("unsloth_zoo")
    if importlib.util.find_spec("unsloth._cpu_init") is None:
        pytest.skip("this unsloth has no CPU backend")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_CPU_THREADS": "2",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _DEEPCOPY_PROBE],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(ROOT),
        timeout = 600,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    assert probe is not None, out.stdout[-2000:] + out.stderr[-4000:]
    assert probe == [1.0, 2.0]


def test_the_deepcopy_check_leaves_this_process_trainer_alone():
    """The regression that moved the check above into a subprocess: nothing in this file imports unsloth._cpu_init
    here, so a later `import unsloth.trainer` in this worker still gets the file-backed module."""
    source = Path(__file__).read_text(encoding = "utf-8")
    body = source.split('_DEEPCOPY_PROBE = r"""', 1)[0]
    assert 'importorskip("unsloth._cpu_init")' not in body
    assert "from unsloth import _cpu_init" not in body
