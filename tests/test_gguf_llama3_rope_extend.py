# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Llama 3 GGUF loaded with max_seq_length past its window keeps its native llama3 RoPE.

Llama 3.1+ GGUFs keep their RoPE scaling only in `rope_freqs.weight`, which transformers drops, so the config
the loaders decide the window extension on says `default`. Both routes (GPU `FastLlamaModel`, CPU resolver)
picked automatic linear scaling there, and `restore_gguf_rope_freqs` then skipped the model because its type was
no longer default: every frequency was halved for a 2x window and the LoRA update moved by tens of percent.
The GGUF's scaling is now read before the decision, so the window widens over native llama3, as it does for a
llama3 safetensors checkpoint.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "_shared"))


def _fixture(folder, with_freqs = True):
    from tests.test_gguf_fast_inference_cpu_packed import _write_word_tokenizer
    from tests.test_gguf_packed_lora import _HEAD_DIM, _VOCAB, _write_llama_gguf, gp

    folder.mkdir(parents = True, exist_ok = True)
    base = 1.0 / 10000.0 ** (torch.arange(0, _HEAD_DIM, 2).float() / _HEAD_DIM)
    factors = gp._llama3_rope_factors(base, 8.0)
    _write_llama_gguf(folder / "tiny.gguf", rope_freqs = factors.numpy() if with_freqs else None)
    _write_word_tokenizer(folder, _VOCAB)
    return base, factors


def test_extension_decision_sees_the_gguf_llama3_scaling(tmp_path):
    pytest.importorskip("gguf")
    from transformers import AutoConfig
    from tests.test_gguf_packed_lora import gp
    from unsloth.models._rope_scaling import _extended_rope_scaling, load_rope_overrides

    _fixture(tmp_path / "llama3")
    _fixture(tmp_path / "plain", with_freqs = False)
    try:
        config = AutoConfig.from_pretrained(tmp_path / "llama3", gguf_file = "tiny.gguf")
        plain = AutoConfig.from_pretrained(tmp_path / "plain", gguf_file = "tiny.gguf")
    except Exception as error:
        pytest.skip(f"this transformers cannot read the fixture's config: {error}")
    assert config.max_position_embeddings == 256
    native = gp.gguf_native_rope_type(config, str(tmp_path / "llama3"), "tiny.gguf")
    assert native == "llama3"
    assert gp.gguf_native_rope_type(plain, str(tmp_path / "plain"), "tiny.gguf") is None
    assert gp.gguf_native_rope_type(config, str(tmp_path / "llama3"), None) is None
    # The config alone still reads as unscaled: without the GGUF's type the decision is linear.
    assert _extended_rope_scaling(config, 2.0)[0]["type"] == "linear"
    assert _extended_rope_scaling(config, 2.0, native) == (None, "llama3")
    assert load_rope_overrides(config, None, 512, native) == {"max_position_embeddings": 512}
    # A caller's scaling, and a config that names its own scaling, stay authoritative.
    explicit = load_rope_overrides(config, {"rope_type": "linear", "factor": 2.0}, 512, native)
    assert explicit["rope_scaling"]["rope_type"] == "linear"
    assert _extended_rope_scaling(plain, 2.0, None)[0]["type"] == "linear"


_CPU_PROBE = r"""
import json, sys, tempfile
import torch
import unsloth
from unsloth import FastLanguageModel
ids = torch.randint(5, 512, (2, 96), generator = torch.Generator().manual_seed(321))
out = {"device_type": unsloth.DEVICE_TYPE}

def run(folder, packed, msl, rope_scaling = None, reload_adapter = False):
    model, tokenizer = FastLanguageModel.from_pretrained(
        folder, gguf_file = "tiny.gguf", max_seq_length = msl, load_in_4bit = False, gguf_packed = packed,
        dtype = torch.float32, rope_scaling = rope_scaling,
    )
    rope = getattr(model.config, "rope_parameters", None) or getattr(model.config, "rope_scaling", None) or {}
    row = {"inv_freq": model.model.rotary_emb.inv_freq.float().tolist(), "window": model.config.max_position_embeddings,
           "rope_type": rope.get("rope_type", rope.get("type"))}
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, random_state = 3407,
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
    params = [p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    for p in params:
        if p.abs().sum() == 0:  # LoRA B starts at zero: give the first step a full gradient
            p.data.normal_(0, 0.02)
    start = torch.cat([p.detach().reshape(-1).clone() for p in params])
    opt = torch.optim.AdamW(params, lr = 5e-4)
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        opt.step()
        opt.zero_grad()
    row["update"] = (torch.cat([p.detach().reshape(-1) for p in params]) - start).tolist()
    if reload_adapter:
        with tempfile.TemporaryDirectory() as checkpoint:
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            reloaded, _ = FastLanguageModel.from_pretrained(
                checkpoint, gguf_file = "tiny.gguf", gguf_packed = packed, max_seq_length = msl,
                load_in_4bit = False, dtype = torch.float32,
            )
            row["reloaded_inv_freq"] = reloaded.get_base_model().model.rotary_emb.inv_freq.float().tolist()
            row["reloaded_window"] = reloaded.config.max_position_embeddings
    return row

for packed in (True, False):
    try:
        out[str(packed)] = {
            "native": run(sys.argv[1], packed, 256),
            "auto": run(sys.argv[1], packed, 512, reload_adapter = True),
            "linear": run(sys.argv[1], packed, 512, {"rope_type": "linear", "factor": 2.0}),
            "plain": run(sys.argv[2], packed, 512),
        }
    except Exception as e:
        out[str(packed)] = {"error": f"{type(e).__name__}: {e}"}
print("PROBE " + json.dumps(out))
"""


def _check_routes(rows, base, factors, packed):
    assert "error" not in rows, rows["error"]
    native, auto = rows["native"], rows["auto"]
    torch.testing.assert_close(torch.tensor(native["inv_freq"]), base / factors)
    # The bug: auto was linear (inv_freq halved, positions scaled), not native llama3.
    torch.testing.assert_close(
        torch.tensor(auto["inv_freq"]),
        base / factors,
        msg = lambda m: f"packed={packed} auto 512: {m}",
    )
    assert auto["rope_type"] == "llama3" and auto["window"] == 512, (packed, auto["rope_type"])
    reference = torch.tensor(native["update"])
    error = float((torch.tensor(auto["update"]) - reference).norm() / reference.norm())
    assert error < 1e-4, (packed, error)
    # Unchanged: an explicit linear request, and a GGUF without rope_freqs, still get linear.
    torch.testing.assert_close(torch.tensor(rows["linear"]["inv_freq"]), base / 2)
    torch.testing.assert_close(torch.tensor(rows["plain"]["inv_freq"]), base / 2)
    assert rows["linear"]["rope_type"] == rows["plain"]["rope_type"] == "linear"
    linear_error = (torch.tensor(rows["linear"]["update"]) - reference).norm() / reference.norm()
    assert float(linear_error) > 1e-2, linear_error  # the reference is sensitive to the RoPE


def test_cpu_route_keeps_native_llama3_past_the_window(tmp_path):
    pytest.importorskip("gguf")
    pytest.importorskip("tokenizers")
    base, factors = _fixture(tmp_path / "llama3")
    _fixture(tmp_path / "plain", with_freqs = False)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_GPU_PATH = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_THREADS = "2",
        HF_HUB_OFFLINE = "1",
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE, str(tmp_path / "llama3"), str(tmp_path / "plain")],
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
        pytest.skip(f"this host does not select the CPU backend ({probe['device_type']})")
    checked = []
    for packed in ("True", "False"):
        error = probe[packed].get("error") or ""
        if "transformers >=" in error or "predates" in error:
            continue  # packed GGUF loading needs a newer transformers: the dense load still runs
        _check_routes(probe[packed], base, factors, packed)
        auto = probe[packed]["auto"]
        assert auto["reloaded_window"] == auto["window"]
        assert auto["reloaded_inv_freq"] == auto["inv_freq"]
        checked.append(packed)
    if not checked:
        pytest.skip(probe["True"]["error"])


_GPU_PROBE = r"""
import json, sys
import torch
from unsloth import FastLanguageModel
from tests.test_gguf_packed_lora import gp

ids = torch.randint(5, 512, (2, 96), generator = torch.Generator().manual_seed(321)).cuda()

def run(folder, packed, msl, rope_scaling = None):
    model, _ = FastLanguageModel.from_pretrained(
        folder, gguf_file = "tiny.gguf", max_seq_length = msl, load_in_4bit = False, gguf_packed = packed,
        dtype = torch.float32, rope_scaling = rope_scaling,
    )
    rotary = model.model.rotary_emb
    rope = getattr(model.config, "rope_parameters", None) or getattr(model.config, "rope_scaling", None) or {}
    row = {"inv_freq": rotary.inv_freq.float().cpu().tolist(), "window": model.config.max_position_embeddings,
           "rope_type": rope.get("rope_type", rope.get("type")), "rotary": type(rotary).__name__}
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, random_state = 3407,
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
    params = [p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    for p in params:
        if p.abs().sum() == 0:  # LoRA B starts at zero: give the first step a full gradient
            p.data.normal_(0, 0.02)
    start = torch.cat([p.detach().reshape(-1).float().cpu() for p in params])
    opt = torch.optim.AdamW(params, lr = 5e-4)
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        opt.step()
        opt.zero_grad()
    end = torch.cat([p.detach().reshape(-1).float().cpu() for p in params])
    row["update"] = (end - start).tolist()
    del model, opt
    torch.cuda.empty_cache()
    return row

out = {}
for packed in (True, False):
    if packed and gp.gguf_packed_supported() is not None:
        continue
    out[str(packed)] = {
        "native": run(sys.argv[1], packed, 256),
        "auto": run(sys.argv[1], packed, 512),
        "linear": run(sys.argv[1], packed, 512, {"rope_type": "linear", "factor": 2.0}),
        "plain": run(sys.argv[2], packed, 512),
    }
print("PROBE " + json.dumps(out))
"""


def test_gpu_route_keeps_native_llama3_past_the_window(tmp_path):
    from real_accelerator import has_real_cuda

    if not has_real_cuda():
        pytest.skip("the GPU loader route needs a real CUDA device")
    pytest.importorskip("gguf")
    base, factors = _fixture(tmp_path / "llama3")
    _fixture(tmp_path / "plain", with_freqs = False)
    # A child process: FastLanguageModel patches transformers' Llama classes process wide, which would leak
    # into every later test of this pytest run that builds a stock Llama.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _GPU_PROBE, str(tmp_path / "llama3"), str(tmp_path / "plain")],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(ROOT),
        timeout = 900,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    assert probe is not None, out.stdout[-2000:] + out.stderr[-4000:]
    assert probe, "no route ran"
    for packed, rows in probe.items():
        # Linear scaling picks the position-dividing rotary class; native llama3 keeps the native one.
        assert rows["auto"]["rotary"] == rows["native"]["rotary"], rows["auto"]["rotary"]
        assert "Linear" not in rows["auto"]["rotary"], rows["auto"]["rotary"]
        _check_routes(rows, base, factors, packed)
