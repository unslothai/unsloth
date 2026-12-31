# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged exports onto the grid the base already sits on keep a LoRA smaller than half a step."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import unsloth  # noqa: F401
from unsloth.kernels.gguf_reference import GGML_BLOCK, dequantize_gguf
from unsloth.models import gguf_requant, lora_rounding

peft = pytest.importorskip("peft")
bnb = pytest.importorskip("bitsandbytes")


# bitsandbytes quantizes 8-bit weights only on a card.
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA card")


def _update(
    rows,
    cols,
    size,
    rank = 8,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    delta = torch.randn(rows, rank, generator = g) @ torch.randn(rank, cols, generator = g)
    return delta * (size / delta.norm())


def _share(new, base, delta):
    return float(((new - base) * delta).sum() / delta.square().sum())


def _blocks(ggml_type, rows, cols):
    weight = torch.randn(rows, cols, generator = torch.Generator().manual_seed(1)) * 0.02
    if ggml_type in gguf_requant.REQUANT_TYPES:
        return gguf_requant.quantize_rows(weight, ggml_type)
    block, size = GGML_BLOCK[ggml_type]
    packed = torch.randint(
        0, 256, (rows * cols // block, size), generator = torch.Generator().manual_seed(1)
    )
    packed = packed.to(torch.uint8)
    scale = torch.tensor([3e-4, 2e-4], dtype = torch.float16).view(torch.uint8)
    if ggml_type == 10:
        packed[:, 80:84] = scale
    else:
        packed[:, 108:110] = scale[:2]
    return packed.reshape(rows, -1)


@pytest.mark.parametrize("ggml_type", sorted(lora_rounding.GGUF_CODE_TYPES))
def test_gguf_rows_keep_a_small_lora(ggml_type):
    rows, cols = 96, 1024
    packed = _blocks(ggml_type, rows, cols)
    size = GGML_BLOCK[ggml_type][1]
    get, put = lora_rounding.GGUF_CODE_TYPES[ggml_type][3:]
    again = packed.reshape(-1, size).clone()
    put(again, get(again))
    assert torch.equal(again.reshape(rows, -1), packed)

    base = dequantize_gguf(packed, ggml_type, (rows, cols))
    zero = lora_rounding.merge_gguf_rows(packed, ggml_type, torch.zeros(rows, cols), "a")
    assert torch.equal(zero, packed)
    delta = _update(rows, cols, 0.005 * base.norm())
    merged = lora_rounding.merge_gguf_rows(packed, ggml_type, delta, "a")
    # With evenly spread codes, half of Q2_K's and a quarter of Q3_K's sit at an end of the grid, where one way is shut.
    kept = {10: 0.6, 11: 0.8}.get(ggml_type, 0.9)
    assert kept < _share(dequantize_gguf(merged, ggml_type, (rows, cols)), base, delta) < 1.1
    assert not torch.equal(
        lora_rounding.merge_gguf_rows(packed, ggml_type, delta, "another tensor"), merged
    )
    # The result does not depend on how many rows are merged at once.
    parts = [
        lora_rounding.merge_gguf_rows(packed[i : i + 7], ggml_type, delta[i : i + 7], "a", i)
        for i in range(0, rows, 7)
    ]
    assert torch.equal(torch.cat(parts), merged)


def test_a_large_lora_is_rounded_to_nearest():
    packed = _blocks(8, 96, 1024)
    base = dequantize_gguf(packed, 8, (96, 1024))
    for size, nearest in ((0.002, False), (0.05, True)):
        delta = _update(96, 1024, size * base.norm())
        assert lora_rounding.nearest_keeps_gguf(packed, 8, delta) == nearest
    codes = torch.randint(-127, 128, (64, 1024), generator = torch.Generator().manual_seed(5))
    codes, scale = codes.to(torch.int8), torch.full((64,), 0.1)
    delta = _update(64, 1024, 0.05 * (codes.float() * 0.1 / 127).norm())
    assert (
        lora_rounding.merge_bnb_8bit(codes, scale, lambda start, stop: delta[start:stop], "a")
        is None
    )


@pytest.mark.parametrize("ggml_type", [2, 8, 12, 13, 14])
def test_a_block_of_zeros_takes_the_lora(ggml_type):
    weight = torch.randn(96, 1024, generator = torch.Generator().manual_seed(1)) * 0.02
    weight[:, :256] = 0
    packed = gguf_requant.quantize_rows(weight, ggml_type)
    base = dequantize_gguf(packed, ggml_type, (96, 1024))
    delta = _update(96, 1024, 0.01 * base.norm())
    merged = lora_rounding.merge_gguf_rows(packed, ggml_type, delta, "a")
    merged = dequantize_gguf(merged, ggml_type, (96, 1024))
    assert 0.9 < _share(merged[:, :256], base[:, :256], delta[:, :256]) < 1.1


def test_a_zero_part_of_a_q6_k_block_takes_the_lora():
    weight = torch.randn(96, 1024, generator = torch.Generator().manual_seed(1)) * 0.02
    weight[:, :16] = 0
    packed = gguf_requant.quantize_rows(weight, 14)
    base = dequantize_gguf(packed, 14, (96, 1024))
    delta = torch.zeros(96, 1024)
    delta[:, :16] = 0.01
    merged = dequantize_gguf(lora_rounding.merge_gguf_rows(packed, 14, delta, "a"), 14, (96, 1024))
    assert _share(merged, base, delta) > 0.9


@pytest.mark.parametrize(
    "ggml_type", sorted(gguf_requant.REQUANT_TYPES.keys() & lora_rounding.GGUF_CODE_TYPES.keys())
)
def test_an_untrained_layer_is_not_quantized_again(ggml_type):
    packed = _blocks(ggml_type, 96, 1024)
    assert not lora_rounding.nearest_keeps_gguf(packed, ggml_type, torch.zeros(96, 1024))


def test_int8_rows_keep_a_small_lora():
    codes = torch.randint(-127, 128, (64, 1024), generator = torch.Generator().manual_seed(5))
    codes, scale = codes.to(torch.int8), torch.linspace(0.05, 0.2, 64)
    base = codes.float() * scale[:, None] / 127
    delta = _update(64, 1024, 0.002 * base.norm())
    merged, same = lora_rounding.merge_bnb_8bit(
        codes, scale, lambda start, stop: delta[start:stop], "a"
    )
    assert merged.dtype == torch.int8 and torch.equal(same, scale)
    assert 0.9 < _share(merged.float() * scale[:, None] / 127, base, delta) < 1.1


def test_a_zero_int8_row_takes_the_lora():
    codes = torch.randint(-127, 128, (64, 1024), generator = torch.Generator().manual_seed(5))
    codes, scale = codes.to(torch.int8), torch.full((64,), 0.1)
    codes[3], scale[3] = 0, 0
    base = codes.float() * scale[:, None] / 127
    delta = _update(64, 1024, 0.002 * base.norm())
    merged, new = lora_rounding.merge_bnb_8bit(
        codes, scale, lambda start, stop: delta[start:stop], "a"
    )
    got = merged.float() * new[:, None] / 127
    assert 0.98 < _share(got[3], base[3], delta[3]) < 1.02
    assert scale[3] == 0 and torch.equal(new[4:], scale[4:])


def test_an_int8_row_that_outgrows_its_scale_gets_a_new_one():
    codes = torch.zeros(4, 1024, dtype = torch.int8)
    codes[:, 0] = 127
    scale = torch.ones(4)
    delta = torch.full((4, 1024), 0.25 / 127)
    delta[1, 0] = 10 / 127
    merged, new = lora_rounding.merge_bnb_8bit(
        codes, scale, lambda start, stop: delta[start:stop], "a"
    )
    assert new.tolist() == pytest.approx([1, 137 / 127, 1, 1])
    got = merged.float() * new[:, None] / 127
    assert float(got[1, 0]) == pytest.approx(137 / 127, rel = 1e-2)
    assert _share(got, codes.float() * scale[:, None] / 127, delta) > 0.9


class _Tiny(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.q_proj = layer


def _dense(layer):
    from peft.utils.integrations import dequantize_bnb_weight
    return dequantize_bnb_weight(layer.weight, getattr(layer, "state", None)).float()


def _bnb_layer(kind, rows, cols):
    weight = torch.randn(rows, cols, generator = torch.Generator().manual_seed(2)) * 0.02
    if kind == "int8":
        layer = bnb.nn.Linear8bitLt(cols, rows, bias = False, has_fp16_weights = False)
        layer.weight = bnb.nn.Int8Params(weight, requires_grad = False, has_fp16_weights = False)
    else:
        layer = bnb.nn.Linear4bit(
            cols,
            rows,
            bias = False,
            quant_type = "nf4",
            compute_dtype = torch.float32,
            compress_statistics = kind == "nf4_double",
        )
        layer.weight = bnb.nn.Params4bit(
            weight, requires_grad = False, quant_type = "nf4", compress_statistics = kind == "nf4_double"
        )
    return layer.to("cuda" if torch.cuda.is_available() else "cpu")


def _wrapped(
    kind,
    relative,
    adapters = 1,
    dora = False,
    rows = 96,
    cols = 512,
):
    from peft import LoraConfig, get_peft_model

    layer = _bnb_layer(kind, rows, cols)
    if kind == "int8":
        layer(torch.zeros(1, cols, dtype = torch.float16, device = layer.weight.device))
    config = LoraConfig(r = 8, target_modules = ["q_proj"], init_lora_weights = False, use_dora = dora)
    tiny = _Tiny(layer)
    tiny.is_loaded_in_8bit, tiny.is_loaded_in_4bit = kind == "int8", kind != "int8"
    model = get_peft_model(tiny, config)
    names = ["default"]
    for i in range(1, adapters):
        model.add_adapter(f"extra{i}", copy.deepcopy(config))
        names.append(f"extra{i}")
    model.base_model.set_adapter(names)
    wrapped = model.base_model.model.q_proj
    base = _dense(wrapped.get_base_layer())
    with torch.no_grad():
        size = sum(wrapped.get_delta_weight(n) for n in names).norm()
        for n in names:
            wrapped.lora_B[n].weight *= relative * base.norm() / size
    return model, base, sum(wrapped.get_delta_weight(n) for n in names).float().detach()


@pytest.mark.parametrize("adapters", [1, 2])
@pytest.mark.parametrize("kind", ["nf4", "nf4_double", pytest.param("int8", marks = needs_cuda)])
def test_merge_and_unload_keeps_the_lora_on_a_bnb_base(monkeypatch, kind, adapters):
    relative = 0.002 if kind == "int8" else 0.01
    shares = {}
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        model, base, delta = _wrapped(kind, relative, adapters)
        merged = model.merge_and_unload().q_proj
        shares[mode] = _share(_dense(merged), base, delta)
        x = torch.randn(2, base.shape[1], device = base.device)
        want = x.half() if kind == "int8" else x
        torch.testing.assert_close(merged(want).float(), x @ _dense(merged).T, atol = 2e-2, rtol = 2e-2)
    assert shares["nearest"] < 0.6
    assert 0.9 < shares["auto"] < 1.1


@pytest.mark.parametrize("kind", ["nf4", "nf4_double", pytest.param("int8", marks = needs_cuda)])
def test_a_lora_beyond_the_old_scales_is_not_clipped(monkeypatch, kind):
    results = []
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        torch.manual_seed(3)
        model, base, delta = _wrapped(kind, 1.0)
        results.append(_dense(model.merge_and_unload().q_proj))
    assert torch.equal(*results)
    assert _share(results[1], base, delta) > 0.98


def test_merge_adapter_can_still_be_undone(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    model, base, _ = _wrapped("nf4", 0.01)
    model.merge_adapter()
    model.unmerge_adapter()
    layer = model.base_model.model.q_proj.get_base_layer()
    assert (_dense(layer) - base).norm() < 0.01 * base.norm()


def test_dora_merges_as_peft_does(monkeypatch):
    results = []
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        torch.manual_seed(3)
        model, _, _ = _wrapped("nf4", 0.01, dora = True)
        results.append(_dense(model.merge_and_unload().q_proj))
    assert torch.equal(*results)


_CPU_PROBE = r"""
import json, os, sys, types
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "tests")
from unsloth import _cpu_init

# Stands in for unsloth.kernels where Triton is missing (Windows, macOS), as the CPU backend does.
_cpu_init._gguf_packed_module()
import test_gguf_stream_merge as t

folder = Path(sys.argv[1])
model = t._packed_lora(folder)
called = []
model.save_pretrained_gguf = types.MethodType(lambda self, d, tok = None, **k: called.append(1) or ["old"], model)
_cpu_init._attach_cpu_lora_gguf(model)
paths = model.save_pretrained_gguf(str(folder / "out"), quantization_method = "q4_k_m")
_, merged = t._tensors(paths[0])
_, source = t._tensors(folder / "tiny.gguf")
same = [n for n in source if np.array_equal(np.asarray(source[n].data), np.asarray(merged[n].data))]
(folder / "bos").mkdir()
model_bos = t._packed_lora(folder / "bos", add_bos = True)
from tokenizers import Tokenizer, models, processors
from transformers import PreTrainedTokenizerFast
backend = Tokenizer(models.WordLevel({f"t{i}": i for i in range(t._VOCAB)}, unk_token = "t0"))
backend.post_processor = processors.TemplateProcessing(single = "t1 $A", special_tokens = [("t1", 1)])
tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, bos_token = "t1")
tokenizer.chat_template = template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
paths_bos = _cpu_init._cpu_stream_merged_gguf(model_bos, str(folder / "out_bos"), tokenizer, "q4_k_m", {})
field = t._tensors(paths_bos[0])[0].fields["tokenizer.chat_template"]
assert "bos_token" not in bytes(field.parts[field.data[0]]).decode()
assert tokenizer.chat_template == template
import shutil
real_usage, usage = shutil.disk_usage, type(shutil.disk_usage("."))(1 << 40, (1 << 40) - 1, 1)
shutil.disk_usage = lambda path: usage
try:
    model.save_pretrained_gguf(str(folder / "full"), quantization_method = "q4_k_m")
    raise SystemExit("a disk that is too small was not refused")
except RuntimeError as error:
    assert "merged GGUF needs" in str(error), error
shutil.disk_usage = real_usage
assert not called and not os.listdir(folder / "full")
other = model.save_pretrained_gguf(str(folder / "out2"), quantization_method = "q8_0")
print("PROBE " + json.dumps([[os.path.basename(p) for p in paths], len(source) - len(same), other, len(called), os.listdir(folder / "out")]))
"""


def test_cpu_export_merges_into_a_copy_of_the_gguf(tmp_path):
    """Subprocess: unsloth._cpu_init swaps the backend process-wide."""
    pytest.importorskip("gguf")
    from unsloth.models.gguf_packed import gguf_packed_supported

    if gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_FORCE_GPU_PATH = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_CPU_THREADS = "2",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root), str(root / "tests" / "_shared"), env.get("PYTHONPATH")])
    )
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 600,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, out.stdout[-2000:] + out.stderr[-4000:]
    names, changed, other, calls, files = json.loads(lines[0][6:])
    assert names == files == ["out.Q4_K_M.gguf"] and changed == 12
    assert other == ["old"] and calls == 1
